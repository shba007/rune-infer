// Workers the master cannot call: behind a router, only they can open a connection. Each keeps one
// WebSocket here. For every connection the master needs to it, it asks the worker to open another
// one, and the bytes pass through that. The rest of the master calls a local port and sees no difference.
import { randomBytes } from 'node:crypto'
import { type AddressInfo, createServer, type Server, type Socket } from 'node:net'
import { parseJson } from './body'
import { defaults } from './config'
import type { ClientSocket } from './live'
import { log } from './log'
import { admit, forget } from './workers'

const CONNECT_MS = defaults.registry.connect_timeout_seconds * 1000
const SILENT_MS = defaults.worker_lease_seconds * 1000

export const CONNECT_PATH = '/v1/workers/connect'
export const TUNNEL_PATH = '/v1/workers/tunnel/'

/** Connections asked for that the workers have not opened yet. */
const asked = new Map<string, (socket: ClientSocket) => void>()
const named = new Map<string, Tunnel>()

export class Tunnel {
  private readonly listener: Server
  private readonly listening: Promise<URL>
  /** Opened ahead of a request, so that an unreachable worker is known before anything is sent. */
  private readonly spare: ClientSocket[] = []
  private silence: NodeJS.Timeout | number
  private url?: string
  private queue: Promise<unknown>
  private closed = false

  constructor(
    private readonly control: ClientSocket,
    private readonly instance: string
  ) {
    this.listener = createServer((socket) => void this.carry(socket))
    this.listening = new Promise((resolve, reject) => {
      this.listener.once('error', reject)
      this.listener.listen(0, '127.0.0.1', () => {
        resolve(new URL(`http://127.0.0.1:${(this.listener.address() as AddressInfo).port}`))
      })
    })
    this.queue = this.listening
    this.silence = setTimeout(() => this.close(), SILENT_MS)
    control.on('message', (data) => {
      clearTimeout(this.silence)
      this.silence = setTimeout(() => this.close(), SILENT_MS)
      this.queue = this.queue
        .then(() => this.register(parseJson(data)))
        .catch((error: Error) => log('WARN', `A worker's registration failed: ${error.message}`))
    })
    control.on('close', () => this.close())
    control.on('error', () => this.close())
  }

  private async register(body: unknown) {
    if (this.closed) return
    const address = await this.listening
    const refusal = admit(body, this.instance, {
      address,
      taken: (url) => {
        const other = named.get(url)
        return other !== undefined && other !== this && other.instance !== this.instance
      },
      reserve: async () => void this.spare.push(await this.open()),
    })
    if ('error' in refusal) {
      this.control.send(JSON.stringify({ type: 'error', ...refusal.error }))
      return
    }
    this.url = refusal.url
    // The same worker on a new connection: the old one is dead, though it may not know yet.
    const earlier = named.get(this.url)
    named.set(this.url, this)
    if (earlier && earlier !== this) earlier.close()
    this.control.send(JSON.stringify({ type: 'registered' }))
  }

  private open(): Promise<ClientSocket> {
    return new Promise((resolve, reject) => {
      const id = randomBytes(24).toString('hex')
      const timer = setTimeout(() => {
        asked.delete(id)
        reject(new Error('The worker did not open a connection in time'))
      }, CONNECT_MS)
      asked.set(id, (socket) => {
        clearTimeout(timer)
        resolve(socket)
      })
      this.control.send(JSON.stringify({ type: 'open', id }))
    })
  }

  private async carry(local: Socket) {
    local.on('error', () => local.destroy())
    try {
      join(local, this.spare.shift() ?? (await this.open()))
    } catch {
      local.destroy()
    }
  }

  /** Stops new connections. Those already carrying a request finish it, or fail by themselves. */
  close() {
    if (this.closed) return
    this.closed = true
    clearTimeout(this.silence)
    this.listener.close()
    for (const socket of this.spare.splice(0)) socket.close()
    this.control.close()
    if (this.url && named.get(this.url) === this) {
      named.delete(this.url)
      forget(this.url, this.instance)
    }
  }
}

/** Passes bytes both ways, no faster than the slower side takes them. */
function join(local: Socket, remote: ClientSocket) {
  local.on('data', (chunk: Buffer) => {
    local.pause()
    remote.send(new Uint8Array(chunk), () => local.resume())
  })
  local.on('close', () => remote.close())
  remote.on('message', (data) => {
    if (local.write(data)) return
    remote.pause()
    local.once('drain', () => remote.resume())
  })
  remote.on('close', () => local.end())
  remote.on('error', () => local.destroy())
  if (local.destroyed) remote.close()
}

/** A connection the master asked for has arrived. */
export function accept(path: string, socket: ClientSocket) {
  const id = path.slice(TUNNEL_PATH.length)
  const waiting = asked.get(id)
  asked.delete(id)
  if (waiting) waiting(socket)
  else socket.close(1008, 'Not asked for')
}
