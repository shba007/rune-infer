import { type IncomingMessage, type OutgoingHttpHeaders, request as httpRequest } from 'node:http'
import { request as httpsRequest } from 'node:https'
import { defaults } from './config'

const CONNECT_MS = defaults.registry.connect_timeout_seconds * 1000

/** Nothing was sent, so another place may try the request. */
export class Unreachable extends Error {}

export interface Upstream {
  response: IncomingMessage
  close: () => void
}

/**
 * Sends one POST and waits for the answer to start, however long that takes. `fetch` is not used:
 * it gives up after five quiet minutes, and does not say whether the request was delivered.
 */
export function post(url: URL, headers: OutgoingHttpHeaders, body: Buffer, signal: AbortSignal): Promise<Upstream> {
  return new Promise((resolve, reject) => {
    const secure = url.protocol === 'https:'
    // A connection of its own: a kept one may have closed unnoticed, which looks like a lost request.
    const request = (secure ? httpsRequest : httpRequest)(url, {
      method: 'POST',
      agent: false,
      headers: { ...headers, 'content-length': body.length },
    })
    const close = () => {
      signal.removeEventListener('abort', close)
      request.destroy()
    }
    let connected = false
    const timer = setTimeout(() => request.destroy(new Error('The connection took too long')), CONNECT_MS)
    request.on('socket', (socket) => {
      socket.once(secure ? 'secureConnect' : 'connect', () => {
        connected = true
        clearTimeout(timer)
      })
    })
    request.on('error', (error) => {
      clearTimeout(timer)
      signal.removeEventListener('abort', close)
      reject(connected ? error : new Unreachable(error.message, { cause: error }))
    })
    request.on('response', (response) => {
      // Whoever reads the body sees the error. Without a reader it must not end the process.
      response.on('error', () => {})
      resolve({ response, close })
    })
    if (signal.aborted) {
      close()
      return
    }
    signal.addEventListener('abort', close)
    request.end(body)
  })
}

export const isEventStream = (response: IncomingMessage) =>
  response.headers['content-type']?.startsWith('text/event-stream') ?? false

const lostEvent = (code: string, message: string) =>
  Buffer.from(`event: error\ndata: ${JSON.stringify({ error: { message, type: 'server_error', code } })}\n\n`)

export const WORKER_LOST = lostEvent('worker_disconnected', 'The worker disconnected before the response finished')
export const PROVIDER_LOST = lostEvent(
  'provider_disconnected',
  'The provider disconnected before the response finished'
)

/** Passes server-sent events on whole, so that a lost connection cannot leave half of one behind. */
export async function* wholeEvents(source: AsyncIterable<Buffer>, lost: Buffer): AsyncGenerator<Buffer> {
  let held: Buffer[] = []
  let tail: Buffer = Buffer.alloc(0)
  try {
    for await (const chunk of source) {
      const window = Buffer.concat([tail, chunk])
      const end = Math.max(lastEnd(window, '\n\n'), lastEnd(window, '\n\r\n')) - tail.length
      if (end > 0) {
        yield Buffer.concat([...held, chunk.subarray(0, end)])
        held = [chunk.subarray(end)]
        tail = chunk.subarray(end).subarray(-2)
      } else {
        held.push(chunk)
        tail = window.subarray(-2)
      }
    }
  } catch {
    yield lost
    return
  }
  const rest = Buffer.concat(held)
  if (rest.length) yield rest
}

const lastEnd = (buffer: Buffer, mark: string) => {
  const at = buffer.lastIndexOf(mark)
  return at < 0 ? -1 : at + mark.length
}

const COMMENT = Buffer.from(':\n\n')

/** Adds a comment to a quiet stream now and then, so that nothing on the way closes it as unused. */
export async function* keptAlive(events: AsyncIterable<Buffer>, ms: number): AsyncGenerator<Buffer> {
  const source = events[Symbol.asyncIterator]()
  let next = source.next()
  for (;;) {
    let timer: NodeJS.Timeout | number | undefined
    const quiet = new Promise<undefined>((resolve) => (timer = setTimeout(resolve, ms)))
    const result = await Promise.race([next, quiet]).finally(() => clearTimeout(timer))
    if (!result) yield COMMENT
    else if (result.done) return
    else {
      yield result.value
      next = source.next()
    }
  }
}
