import type { IncomingHttpHeaders, IncomingMessage, ServerResponse } from 'node:http'
import { readBody } from './body'
import { defaults, settings } from './config'
import type { Entry } from './history'

export class BodyTooLarge extends Error {}

/** A proxy adds to the end of the list, so only the last entry is not the visitor's own claim. */
function visitor({ headers, socket }: IncomingMessage): string {
  const named = settings.clientIpHeader ? [headers[settings.clientIpHeader]].flat().join() : ''
  return named.split(',').at(-1)!.trim() || (socket.remoteAddress ?? '')
}

/** One request from a client. */
export class Incoming {
  readonly method: string
  readonly path: string
  /** With the question mark, or empty. */
  readonly query: string
  readonly headers: IncomingHttpHeaders
  readonly address: string
  /** Aborted when the client goes away before the answer is complete. */
  readonly signal: AbortSignal
  /** The entry in the request history, for requests that are kept there. */
  entry?: Entry

  constructor(
    private readonly request: IncomingMessage,
    response: ServerResponse
  ) {
    const url = request.url ?? '/'
    const mark = url.indexOf('?')
    this.method = request.method ?? 'GET'
    this.path = mark < 0 ? url : url.slice(0, mark)
    this.query = mark < 0 ? '' : url.slice(mark)
    this.headers = request.headers
    this.address = visitor(request)
    const gone = new AbortController()
    response.on('close', () => {
      if (!response.writableFinished) gone.abort()
    })
    this.signal = gone.signal
  }

  async body(): Promise<Buffer> {
    const body = await readBody(this.request, defaults.relay_max_body_bytes)
    if (!body) throw new BodyTooLarge()
    return body
  }
}
