import { randomBytes } from 'node:crypto'
import { isObject, parseJson } from './body'
import { defaults, settings } from './config'
import { apiError, empty, hasKey, type Reply, unauthorized } from './reply'
import type { Incoming } from './request'

const COOKIE = 'rune_dashboard'
const SESSION_SECONDS = defaults.dashboard_session_seconds
const MAX_FAILURES = 10
const FAILURE_WINDOW_MS = 60_000

/** Each token with the time it ends. The public API never accepts these. */
const sessions = new Map<string, number>()
const failures = new Map<string, { count: number; until: number }>()

const tokenOf = (request: Incoming) =>
  request.headers.cookie
    ?.split(';')
    .map((pair) => pair.trim())
    .find((pair) => pair.startsWith(`${COOKIE}=`))
    ?.slice(COOKIE.length + 1)

export const signedIn = (request: Incoming) => (sessions.get(tokenOf(request) ?? '') ?? 0) > Date.now()

/** Whether the dashboard page itself sent the request, and not another site. */
export function sameOrigin({ headers }: Incoming): boolean {
  if (headers['x-rune-dashboard'] !== '1') return false
  if ((headers['sec-fetch-site'] ?? 'same-origin') !== 'same-origin') return false
  return headers.origin === undefined || headers.origin.replace(/^https?:\/\//, '') === headers.host
}

function cookie(request: Incoming, token: string, maxAge?: number): Reply {
  const secure = request.headers.origin?.startsWith('https://') ? '; Secure' : ''
  const lifetime = maxAge === undefined ? '' : `; Max-Age=${maxAge}`
  return empty(204, {
    'set-cookie': `${COOKIE}=${token}; Path=/dashboard/api; HttpOnly; SameSite=Strict${secure}${lifetime}`,
  })
}

export async function signIn(request: Incoming): Promise<Reply> {
  const now = Date.now()
  const failed = failures.get(request.address)
  if (failed && failed.until > now && failed.count >= MAX_FAILURES) {
    const reply = apiError(429, 'too_many_attempts', 'Too many failed sign-ins. Try again in a minute.')
    reply.headers['retry-after'] = String(Math.ceil((failed.until - now) / 1000))
    return reply
  }
  if (!hasKey(request.headers, settings.masterKey)) {
    for (const [address, entry] of failures) if (entry.until <= now) failures.delete(address)
    const entry = failures.get(request.address) ?? { count: 0, until: now + FAILURE_WINDOW_MS }
    entry.count++
    failures.set(request.address, entry)
    return unauthorized()
  }
  const body = parseJson(await request.body())
  if (!isObject(body) || typeof body.remember !== 'boolean') {
    return apiError(400, 'invalid_request', 'Say whether to remember this sign-in')
  }
  sessions.delete(tokenOf(request) ?? '')
  for (const [token, until] of sessions) if (until <= now) sessions.delete(token)
  // Every session lasts equally long, so the first one is also the first to end.
  if (sessions.size >= defaults.dashboard_max_sessions) sessions.delete(sessions.keys().next().value!)
  const token = randomBytes(32).toString('hex')
  sessions.set(token, now + SESSION_SECONDS * 1000)
  return cookie(request, token, body.remember ? SESSION_SECONDS : undefined)
}

export function signOut(request: Incoming): Reply {
  sessions.delete(tokenOf(request) ?? '')
  return cookie(request, '', 0)
}
