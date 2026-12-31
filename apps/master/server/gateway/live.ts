// Live audio: a WebSocket from the client, passed on to the worker that has the model. The master
// reads only the first message. A session is never moved to another worker, because it cannot be replayed.
import { connect } from 'node:net'
import { isObject } from './body'
import { defaults, settings } from './config'
import { log } from './log'
import { apiError, hasKey, type Reply, unauthorized } from './reply'
import { disconnect, isPrivate, type Lease, takeWorker } from './workers'

const PATH = '/v1/live/sessions'
const FRAME_SAMPLES = 3200
const FRAME_BYTES = FRAME_SAMPLES * 2
const { max_pending_frames, idle_timeout_seconds, io_timeout_seconds } = defaults.speech_dialogue
export const MAX_MESSAGE_BYTES = max_pending_frames * FRAME_BYTES * 2
const IDLE_MS = idle_timeout_seconds * 1000
const IO_MS = io_timeout_seconds * 1000

type Message = string | Uint8Array<ArrayBuffer>

/** The part of the server's own socket that is used here. */
export interface ClientSocket {
  readonly bufferedAmount: number
  on(event: 'message', listener: (data: Buffer, binary: boolean) => void): void
  on(event: 'close', listener: (code: number, reason: Buffer) => void): void
  on(event: 'error', listener: (error: Error) => void): void
  send(data: Message, sent?: () => void): void
  close(code?: number, reason?: string): void
  pause(): void
  resume(): void
}

/** Why this upgrade is refused, or undefined when it is not. */
export function refuseLive(path: string, headers: Record<string, string>): Reply | undefined {
  if (path !== PATH) return apiError(404, 'not_found', 'There is no WebSocket here')
  if (!hasKey(headers, settings.apiKey)) return unauthorized()
  if (headers['x-rune-master-relay'] !== undefined) {
    return apiError(400, 'relay_loop', 'A master cannot relay to another master')
  }
  if (headers['x-rune-local-only'] !== undefined) {
    return apiError(400, 'local_only_unavailable', 'A master cannot run models on this device')
  }
  if (headers['x-rune-sensitive'] !== undefined && headers['x-rune-sensitive'] !== '1') {
    return apiError(400, 'invalid_sensitive_constraint', 'x-rune-sensitive must occur once with value 1')
  }
  return undefined
}

function requestedModel(first: Message): string | undefined {
  if (typeof first !== 'string') return undefined
  try {
    const event: unknown = JSON.parse(first)
    if (!isObject(event) || event.type !== 'session.start' || !isObject(event.session)) return undefined
    return typeof event.session.model === 'string' ? event.session.model : undefined
  } catch {
    return undefined
  }
}

/** Sends messages in order, and calls `stuck` when the other side stops taking them. */
class Outlet {
  private readonly queue: Message[] = []
  private target?: { readonly bufferedAmount: number; send(data: Message): void }
  private busy = false
  private atEnd?: () => void

  constructor(
    private readonly stuck: () => void,
    private readonly empty: () => void = () => {}
  ) {}

  get length() {
    return this.queue.length
  }

  push(message: Message) {
    this.queue.push(message)
    void this.run()
  }

  open(target: NonNullable<Outlet['target']>) {
    this.target = target
    void this.run()
  }

  /** Runs `action` once everything before it has been sent. */
  end(action: () => void) {
    this.atEnd = action
    void this.run()
  }

  private async run() {
    const { target } = this
    if (this.busy || !target) return
    this.busy = true
    while (this.queue.length) {
      const deadline = performance.now() + IO_MS
      while (target.bufferedAmount > MAX_MESSAGE_BYTES * 2) {
        if (performance.now() > deadline) return this.stuck()
        await new Promise((resolve) => setTimeout(resolve, 10))
      }
      target.send(this.queue.shift()!)
    }
    this.busy = false
    this.empty()
    this.atEnd?.()
  }
}

/** Whether anything answers there at all. A failed WebSocket does not say. */
const answers = ({ address: url }: Lease) =>
  new Promise<boolean>((resolve) => {
    const host = url.hostname.replace(/^\[|\]$/g, '')
    const socket = connect({ host, port: Number(url.port || (url.protocol === 'https:' ? 443 : 80)), timeout: IO_MS })
    const settle = (answered: boolean) => {
      socket.destroy()
      resolve(answered)
    }
    socket.on('connect', () => settle(true))
    socket.on('timeout', () => settle(false))
    socket.on('error', () => settle(false))
  })

const mayBeSent = (code: number) => code === 1000 || (code >= 3000 && code <= 4999)

export function relayLive(client: ClientSocket, sensitive: boolean) {
  let worker: Lease | undefined
  let upstream: WebSocket | undefined
  let started = false
  let ended = false

  const end = (code?: number, reason?: string) => {
    if (ended) return
    ended = true
    clearTimeout(timer)
    worker?.release()
    upstream?.close()
    client.close(code, reason)
  }
  const fail = (code: string, message: string) => {
    if (ended) return
    client.send(JSON.stringify({ type: 'error', error: { type: 'invalid_request_error', code, message } }))
    end(1011, code)
  }
  const stuck = () => end(1013, 'Too slow')
  const toWorker = new Outlet(stuck, () => client.resume())
  const toClient = new Outlet(stuck)
  let timer = setTimeout(() => end(1008, 'Send session.start first'), IDLE_MS)
  toClient.open(client)

  const start = (first: Message) => {
    clearTimeout(timer)
    const model = requestedModel(first)
    worker = model
      ? takeWorker(model, (url, { live_speech_to_speech: live }) => live === true && (!sensitive || isPrivate(url)))
      : undefined
    if (!worker) return fail('model_unavailable', 'Send session.start with a model available on a worker')
    const lease = worker
    const address = new URL(PATH, lease.address)
    address.protocol = address.protocol.replace('http', 'ws')
    const socket = new WebSocket(address, {
      headers: { authorization: `Bearer ${lease.apiKey}`, 'x-rune-master-relay': '1' },
      // Node takes headers here, but its types follow the browser.
    } as unknown as string[])
    upstream = socket
    socket.binaryType = 'arraybuffer'
    let open = false
    const unavailable = () => {
      if (ended) return
      fail('worker_unavailable', "Could not open the selected worker's live session")
      void answers(lease).then((answered) => answered || disconnect(lease))
    }
    timer = setTimeout(unavailable, IO_MS)
    socket.addEventListener('open', () => {
      open = true
      clearTimeout(timer)
      toWorker.open(socket)
    })
    socket.addEventListener('message', ({ data }) => {
      if (!ended) toClient.push(typeof data === 'string' ? data : new Uint8Array(data))
    })
    socket.addEventListener('close', ({ code, reason }) => {
      if (!open) return unavailable()
      toClient.end(() => {
        // Ending without a goodbye means that the worker was lost.
        if (code === 1006) fail('worker_disconnected', 'The worker disconnected during the live session')
        else if (code === 1005) end()
        else end(code, reason)
      })
    })
  }

  client.on('message', (data, binary) => {
    if (ended) return
    if (data.length > MAX_MESSAGE_BYTES) return end(1009, 'Message too large')
    const message = binary ? new Uint8Array(data) : data.toString()
    toWorker.push(message)
    if (toWorker.length >= max_pending_frames) client.pause()
    if (!started) {
      started = true
      start(message)
    }
  })
  client.on('close', (code, reason) => {
    if (ended) return
    toWorker.end(() => {
      if (mayBeSent(code)) upstream?.close(code, reason.toString())
      end()
    })
    if (!upstream) end()
  })
  client.on('error', (error) => {
    log('WARN', `A live session ended early: ${error.message}`)
    end()
  })
}
