import { subscribe } from 'node:diagnostics_channel'
import type { IncomingMessage } from 'node:http'
import type { Socket } from 'node:net'
import { type ClientSocket, MAX_MESSAGE_BYTES, refuseLive, relayLive } from '../gateway/live'
import { settings } from '../gateway/config'
import { apiError, hasKey, type Reply, unauthorized } from '../gateway/reply'
import { accept, CONNECT_PATH, Tunnel, TUNNEL_PATH } from '../gateway/tunnel'

/** A worker's registration names every model it has. */
const MAX_WORKER_BYTES = 8 * 1024 * 1024

const fromWorker = (path: string) => path === CONNECT_PATH || path.startsWith(TUNNEL_PATH)

function refuseWorker(headers: Record<string, string>): Reply | undefined {
  if (!hasKey(headers, settings.registrationKey)) return unauthorized()
  if (!headers['x-rune-worker-instance']) return apiError(400, 'missing_instance', 'Worker instance required')
  return undefined
}

interface UpgradeServer {
  shouldUpgradeCallback?: (request: IncomingMessage) => boolean
}

// Some HTTP clients offer HTTP/2 with every request, which Node would hand to the WebSocket code
// as well. Nitro does not give out its server, but the first connection does.
const onlyWebSockets = (message: unknown) => {
  const { server } = (message as { socket: Socket & { server?: UpgradeServer } }).socket
  if (server) server.shouldUpgradeCallback = ({ headers }) => headers.upgrade?.toLowerCase() === 'websocket'
}

export default defineNitroPlugin(({ h3App }) => {
  subscribe('net.server.socket', onlyWebSockets)
  h3App.options.websocket = {
    hooks: {
      upgrade({ url, headers }: Request) {
        const path = new URL(url).pathname
        const given = Object.fromEntries(headers)
        const refusal = fromWorker(path) ? refuseWorker(given) : refuseLive(path, given)
        // Without a content type, which crossws would write in a form that nobody can read.
        if (refusal) return new Response(Buffer.from(refusal.body as string), { status: refusal.status })
      },
      open(peer: { websocket: unknown; request: Request }) {
        const socket = peer.websocket as ClientSocket
        const { pathname } = new URL(peer.request.url)
        const { headers } = peer.request
        if (pathname === CONNECT_PATH) new Tunnel(socket, headers.get('x-rune-worker-instance')!)
        else if (pathname.startsWith(TUNNEL_PATH)) accept(pathname, socket)
        else relayLive(socket, headers.has('x-rune-sensitive'))
      },
    },
    serverOptions: { maxPayload: Math.max(MAX_MESSAGE_BYTES, MAX_WORKER_BYTES) },
  } as typeof h3App.options.websocket
})
