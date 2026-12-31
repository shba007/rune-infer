import { createHash, timingSafeEqual } from 'node:crypto'
import type { IncomingHttpHeaders, OutgoingHttpHeaders, ServerResponse } from 'node:http'
import { pipeline } from 'node:stream/promises'
import { promisify } from 'node:util'
import { gzip } from 'node:zlib'
import type { Incoming } from './request'

export interface Reply {
  status: number
  headers: OutgoingHttpHeaders
  body?: string | Buffer | AsyncIterable<Buffer>
  /** Set when a worker may already be running the request, so nothing else may. */
  delivered?: boolean
  /** The worker's own headers, whose measurements the client does not get. */
  measured?: IncomingHttpHeaders
  /** Frees what an unread body holds. Safe to call twice. */
  close?: () => void
}

export const json = (value: unknown, status = 200, headers: OutgoingHttpHeaders = {}): Reply => ({
  status,
  headers: { 'content-type': 'application/json', ...headers },
  body: JSON.stringify(value),
})

export const empty = (status: number, headers: OutgoingHttpHeaders = {}): Reply => ({ status, headers })

export const apiError = (
  status: number,
  code: string,
  message: string,
  { param = null, type }: { param?: string | null; type?: string } = {}
): Reply =>
  json(
    { error: { message, type: type ?? (status < 500 ? 'invalid_request_error' : 'server_error'), param, code } },
    status
  )

export const unauthorized = () => apiError(401, 'invalid_api_key', 'An authorized API key is required')

const SMALL = 1024
const zip = promisify(gzip)

/** The dashboard reads its state every two seconds, which is a lot to send across the internet as it is. */
export async function compressed({ headers }: Incoming, reply: Reply): Promise<Reply> {
  if (typeof reply.body !== 'string' || reply.body.length < SMALL) return reply
  if (!String(headers['accept-encoding']).includes('gzip')) return reply
  return {
    ...reply,
    headers: { ...reply.headers, 'content-encoding': 'gzip', vary: 'accept-encoding' },
    body: await zip(reply.body),
  }
}

const digest = (value: string) => createHash('sha256').update(value).digest()

export function hasKey(headers: IncomingHttpHeaders, expected: string | undefined): boolean {
  if (!expected) return false
  const { authorization } = headers
  const offered = [authorization?.startsWith('Bearer ') ? authorization.slice(7) : undefined, headers['x-api-key']]
  return offered.some((key) => typeof key === 'string' && timingSafeEqual(digest(key), digest(expected)))
}

export async function send(response: ServerResponse, reply: Reply) {
  try {
    if (response.destroyed) return
    response.writeHead(reply.status, reply.headers)
    if (reply.body === undefined || typeof reply.body === 'string' || Buffer.isBuffer(reply.body)) {
      response.end(reply.body)
      return
    }
    // The client learns the status before a slow model writes its first word.
    response.flushHeaders()
    await pipeline(reply.body, response)
  } finally {
    reply.close?.()
  }
}
