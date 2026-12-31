// Ordered placement of one request. Each model, in the caller's order, is tried on every worker
// that has it and then in the cloud, until one gives a final answer. A response that has started,
// or a request lost after delivery, is never sent again.
import type { IncomingHttpHeaders, OutgoingHttpHeaders } from 'node:http'
import { isObject, parseJson, readForm, withMembers } from './body'
import { cloudChat } from './cloud'
import { settings } from './config'
import { log } from './log'
import { availableModels, modelUnavailable } from './models'
import { isEventStream, post, Unreachable, WORKER_LOST, wholeEvents } from './relay'
import { apiError, type Reply } from './reply'
import type { Incoming } from './request'
import { traceRequest } from './trace'
import { blockedReason, disconnect, isPrivate, type Lease, takeWorker } from './workers'

const CHAT = 'chat/completions'
const OPERATIONS = new Set([
  CHAT,
  'embeddings',
  'rerank',
  'moderations',
  'inference',
  'images/generations',
  'images/edits',
  'videos/generations',
  'images/detections',
  'images/segmentations',
  'images/classifications',
  'images/portrait-mattings',
  'images/embeddings',
  'images/recognize',
  'images/upscales',
  'images/restorations',
  'images/style-transfers',
  'images/grounding',
  'audio/transcriptions',
  'audio/translations',
  'audio/speech',
  'audio/speech-to-speech',
  'meshes/generations',
  'decisions',
  'ocr',
  'nlu/intents',
])
const MAX_FALLBACKS = 8

export const isOperation = (name: string) => OPERATIONS.has(name)

/** One model to try, with the request body that names it. */
interface Candidate {
  model: string
  body: () => Buffer
}

const usable = (model: unknown): model is string => typeof model === 'string' && model.trim() !== ''

/** The requested model, then the caller's `fallback_models`. */
async function candidates(request: Incoming, body: Buffer): Promise<Candidate[] | Reply> {
  const type = request.headers['content-type'] ?? ''
  const fields = type.startsWith('multipart/form-data') ? await readForm(body, type) : parseJson(body)
  const model = fields instanceof FormData ? fields.get('model') : isObject(fields) ? fields.model : undefined
  if (!usable(model)) return apiError(400, 'model_required', 'An exact model ID is required')
  if (!isObject(fields) || fields instanceof FormData || !Object.hasOwn(fields, 'fallback_models')) {
    return [{ model, body: () => body }]
  }
  const fallbacks: unknown = fields.fallback_models ?? []
  if (
    !Array.isArray(fallbacks) ||
    fallbacks.length > MAX_FALLBACKS ||
    !fallbacks.every(usable) ||
    new Set([model, ...fallbacks]).size !== fallbacks.length + 1
  ) {
    return apiError(
      400,
      'invalid_fallback_models',
      `fallback_models must list up to ${MAX_FALLBACKS} different model IDs, none equal to model`
    )
  }
  const text = body.toString()
  return [model, ...fallbacks].map((name) => ({
    model: name,
    body: () => Buffer.from(withMembers(text, { model: name, fallback_models: null })),
  }))
}

/** Statuses that say this place could not serve the request, not that the request is wrong. */
const tryElsewhere = (status: number) => status >= 500 || [401, 403, 404, 408, 409, 413, 429].includes(status)

function isBackground(headers: IncomingHttpHeaders): boolean {
  const priority = headers['x-rune-priority'] ?? headers['x-priority']
  return ['background', 'low'].includes(String(priority).toLowerCase())
}

function backgroundRefused(): Reply {
  const reply = apiError(503, 'background_unsupported', 'Cloud chat does not support background requests')
  reply.headers['retry-after'] = '1'
  return reply
}

const PASSED_ON = ['content-type', 'accept', 'x-priority', 'x-no-swap']
const PASSED_BACK = ['content-type', 'content-disposition', 'retry-after', 'cache-control']

const pick = (headers: IncomingHttpHeaders, names: string[], prefix: string): OutgoingHttpHeaders =>
  Object.fromEntries(Object.entries(headers).filter(([name]) => names.includes(name) || name.startsWith(prefix)))

const unavailable = () => apiError(502, 'worker_unavailable', 'Could not reach the selected worker')

/** Undefined when the worker could not be reached, so that nothing was sent. */
async function forward(
  worker: Lease,
  operation: string,
  request: Incoming,
  extra: OutgoingHttpHeaders,
  body: Buffer
): Promise<Reply | undefined> {
  try {
    await worker.reserve?.().catch((error: Error) => {
      throw new Unreachable(error.message, { cause: error })
    })
    const { response, close } = await post(
      new URL(`/v1/${operation}${request.query}`, worker.address),
      {
        ...pick(request.headers, PASSED_ON, 'x-rune-'),
        ...extra,
        authorization: `Bearer ${worker.apiKey}`,
        'x-rune-master-relay': '1',
      },
      body,
      request.signal
    )
    const headers = pick(response.headers, PASSED_BACK, 'x-model-')
    if (headers['x-model-execution']) headers['x-model-execution'] = 'worker'
    return {
      status: response.statusCode!,
      headers,
      measured: response.headers,
      body: isEventStream(response) ? wholeEvents(response, WORKER_LOST) : response,
      close: () => {
        close()
        worker.release()
      },
    }
  } catch (error) {
    worker.release()
    if (error instanceof Unreachable) {
      if (!request.signal.aborted) disconnect(worker)
      return undefined
    }
    return { ...unavailable(), delivered: true }
  }
}

type Placement = 'personal-device' | 'worker' | 'cloud'
const PLACES = { 'personal-device': 'your own device', worker: 'a worker', cloud: 'the cloud' }

/** Answers one of the operations, or returns undefined when the client went away. */
export async function infer(operation: string, request: Incoming): Promise<Reply | undefined> {
  const { headers, signal } = request
  if (headers['x-rune-master-relay'] !== undefined) {
    return apiError(400, 'relay_loop', 'A master cannot relay to another master')
  }
  if (request.method !== 'POST' || !isOperation(operation)) {
    return apiError(404, 'unsupported_operation', 'Operation is not available on the master')
  }
  if (headers['x-rune-local-only'] !== undefined) {
    return apiError(400, 'local_only_unavailable', 'A master cannot run models on this device')
  }
  // A malformed promise is an error, never an unprotected request.
  const sensitive = headers['x-rune-sensitive'] !== undefined
  if (sensitive && headers['x-rune-sensitive'] !== '1') {
    return apiError(400, 'invalid_sensitive_constraint', 'x-rune-sensitive must occur once with value 1')
  }
  const received = await request.body()
  if (request.entry) traceRequest(request.entry.id, headers['content-type'], received)
  const list = await candidates(request, received)
  if (!Array.isArray(list)) return list

  const cloudAllowed = operation === CHAT && !sensitive && headers['x-rune-worker-only'] === undefined
  // The worker then also refuses to pass a protected chat to a provider.
  const extra: OutgoingHttpHeaders = sensitive && operation === CHAT ? { 'x-rune-local-only': '1' } : {}
  const requested = list[0]!.model
  let failure: Reply | undefined
  let attempts = 0
  let unreachable = false

  const placed = (reply: Reply, placement: Placement): Reply => {
    reply.headers['x-rune-placement'] = placement
    return reply
  }
  const failed = (reply: Reply) => {
    failure?.close?.()
    failure = reply
  }
  const final = (reply: Reply, model: string, placement: Placement) => {
    failure?.close?.()
    if (attempts > 1) {
      const instead = model === requested ? '' : `, instead of ${requested}`
      log('WARN', `${model} answered on ${PLACES[placement]}, on attempt ${attempts}${instead}`)
    }
    return placed(reply, placement)
  }

  for (const { model, body } of list) {
    if (request.entry) request.entry.model = model
    const tried = new Set<string>()
    let sent: Buffer | undefined
    for (;;) {
      const worker = takeWorker(model, (url) => !tried.has(url.href) && (!sensitive || isPrivate(url)))
      if (!worker) break
      tried.add(worker.url.href)
      attempts++
      const placement = isPrivate(worker.url) ? 'personal-device' : 'worker'
      const reply = await forward(worker, operation, request, extra, (sent ??= body()))
      if (signal.aborted) {
        reply?.close?.()
        failure?.close?.()
        return undefined
      }
      if (!reply) unreachable = true
      else if (reply.delivered || !tryElsewhere(reply.status)) return final(reply, model, placement)
      else failed(placed(reply, placement))
    }
    const cloud = cloudAllowed ? settings.cloud.get(model) : undefined
    if (!cloud) continue
    // A provider cannot yield to other work, so it takes no background requests.
    if (isBackground(headers)) {
      failure ??= backgroundRefused()
      continue
    }
    attempts++
    const reply = await cloudChat(cloud, (sent ??= body()), signal)
    if (signal.aborted) {
      reply.close?.()
      failure?.close?.()
      return undefined
    }
    if (!tryElsewhere(reply.status)) return final(reply, model, 'cloud')
    failed(placed(reply, 'cloud'))
  }

  // The last place's own answer says more than a summary would.
  if (failure) return failure
  if (unreachable) return unavailable()
  if (sensitive) {
    return apiError(403, 'private_placement_unavailable', 'No owner-approved personal device can serve this request')
  }
  const reason = availableModels().has(requested) ? undefined : blockedReason(requested)
  if (reason) return modelUnavailable(requested, reason)
  return apiError(404, 'model_not_found', 'No worker or cloud provider can serve this model and operation')
}
