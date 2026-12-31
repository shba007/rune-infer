import type { IncomingMessage, OutgoingHttpHeaders, ServerResponse } from 'node:http'
import { settings } from './config'
import { begin, finish, listHistory, track } from './history'
import { log, requestScope } from './log'
import { manage } from './manage'
import { capabilities, describeModel, listModels, resolveRoute } from './models'
import { apiError, compressed, empty, hasKey, json, type Reply, send, unauthorized } from './reply'
import { BodyTooLarge, Incoming } from './request'
import { infer, isOperation } from './route'
import { sameOrigin, signedIn, signIn, signOut } from './sessions'
import { showTrace } from './trace'
import { deregister, listWorkers, register } from './workers'

const DASHBOARD = '/dashboard/api'
const MANAGEMENT = '/v1/dashboard/'

const CORS: OutgoingHttpHeaders = { 'access-control-allow-origin': '*', 'access-control-expose-headers': '*' }
const PREFLIGHT: OutgoingHttpHeaders = {
  ...CORS,
  'access-control-allow-methods': '*',
  // Browsers do not count the authorization header as part of the star.
  'access-control-allow-headers': 'authorization, *',
}

/** Whether the gateway answers this path. The dashboard pages answer the others. */
export const owns = (path: string) => path === '/health' || path.startsWith('/v1/') || path.startsWith(`${DASHBOARD}/`)

/** Whether the path shows or changes the master itself, which takes the master key. */
const isOwners = (path: string) =>
  path.startsWith(MANAGEMENT) || path === '/v1/workers' || path === '/v1/telemetry' || path.startsWith('/v1/telemetry/')

/** Read-only calls that the API and the signed-in dashboard share. */
function read(path: string): Reply | undefined {
  if (path === '/v1/models') return listModels()
  if (path === '/v1/workers') return listWorkers()
  if (path === '/v1/telemetry') return listHistory()
  const [, traced] = /^\/v1\/telemetry\/(\d+)\/trace$/.exec(path) ?? []
  return traced ? showTrace(Number(traced)) : undefined
}

async function dashboard(request: Incoming): Promise<Reply> {
  if (!sameOrigin(request)) return empty(403)
  const path = request.path.slice(DASHBOARD.length)
  if (path === '/session' && request.method === 'POST') return signIn(request)
  if (path === '/session' && request.method === 'DELETE') return signOut(request)
  if (!signedIn(request)) return unauthorized()
  if (path.startsWith(MANAGEMENT)) return manage(request, path.slice(MANAGEMENT.length))
  if (request.method === 'GET') {
    if (path === '/session') return empty(204)
    const reply = read(path)
    if (reply) return reply
  }
  return apiError(404, 'not_found', 'The dashboard has no such call')
}

function modelId(path: string): string | undefined {
  try {
    return decodeURIComponent(path.slice('/v1/models/'.length))
  } catch {
    return undefined
  }
}

async function api(request: Incoming): Promise<Reply | undefined> {
  const { method, path } = request
  if (path === '/health') return json({ status: 'ok', mode: 'master' })
  if (path === '/v1/workers/register' && method === 'POST') return register(request)
  if (path === '/v1/workers/register' && method === 'DELETE') return deregister(request)
  // The two keys open separate calls, so a client can never reach what the owner manages.
  if (!hasKey(request.headers, isOwners(path) ? settings.masterKey : settings.apiKey)) return unauthorized()
  if (path.startsWith(MANAGEMENT)) return manage(request, path.slice(MANAGEMENT.length))
  if (path === '/v1/routes/resolve' && method === 'POST') return resolveRoute(request)
  if (method === 'GET') {
    if (path === '/v1/capabilities') return capabilities(request)
    if (path.startsWith('/v1/models/')) return describeModel(modelId(path) ?? '')
    const reply = read(path)
    if (reply) return reply
  }
  const operation = path.slice('/v1/'.length)
  if (method === 'POST' && isOperation(operation)) request.entry = begin(path)
  return request.entry ? requestScope.run(request.entry.id, infer, operation, request) : infer(operation, request)
}

export async function gateway(message: IncomingMessage, response: ServerResponse) {
  const request = new Incoming(message, response)
  const isDashboard = request.path.startsWith(`${DASHBOARD}/`)
  let reply: Reply | undefined
  try {
    if (isDashboard) reply = await dashboard(request)
    else if (request.method === 'OPTIONS') reply = empty(200, PREFLIGHT)
    else reply = await api(request)
  } catch (error) {
    if (error instanceof BodyTooLarge) {
      reply = apiError(413, 'invalid_body', 'Request body exceeds the relay limit')
      // The client may still be sending, and nobody will read the rest.
      reply.headers.connection = 'close'
    } else if (!request.signal.aborted) {
      log('ERROR', `${request.method} ${request.path}: ${(error as Error).stack}`)
      reply = apiError(500, 'internal_error', 'The master could not handle this request')
    }
  }
  try {
    if (reply && !request.signal.aborted) {
      if (request.entry) reply = track(request.entry, reply)
      Object.assign(reply.headers, isDashboard ? { 'cache-control': 'no-store' } : CORS)
      await send(response, isDashboard ? await compressed(request, reply) : reply)
    }
  } catch (error) {
    // Its connection is closed, which is how the client learns that the answer is incomplete.
    if (!request.signal.aborted) log('WARN', `${request.path} ended early: ${(error as Error).message}`)
  } finally {
    reply?.close?.()
    if (request.entry) finish(request.entry, reply?.status ?? 499, request.signal.aborted)
  }
}
