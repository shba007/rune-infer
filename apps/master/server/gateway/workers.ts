import { isIP } from 'node:net'
import type { WorkerSummary } from 'rune-infer-ui/types'
import { z } from 'zod'
import { defaults, settings } from './config'
import { isObject, parseJson } from './body'
import { log } from './log'
import { apiError, empty, hasKey, json, type Reply, unauthorized } from './reply'
import type { Incoming } from './request'
import type { Inventory } from './state'

const LEASE_MS = defaults.worker_lease_seconds * 1000
/** Two heartbeats may be late before a worker counts as offline. */
const MISSED_MS = defaults.worker_heartbeat_seconds * 2500
const FORGET_MS = 24 * 60 * 60 * 1000
/** A worker reports a load only with its next heartbeat, so a model just sent there counts as loading. */
const DISPATCH_MS = 10_000

const count = z.int().nonnegative()
const capacitySchema = z.object({
  max_loaded_models: count.default(0),
  loaded_count: count.default(0),
  loading_count: count.default(0),
  vram_total_bytes: count.nullish(),
  vram_free_bytes: count.nullish(),
  vram_used_bytes: count.nullish(),
  vram_budget_ratio: z.number().default(0.95),
  max_idle_ms: count.nullish(),
  locality_hint: z.string().nullish(),
})
// Loose, so that a newer worker can describe its models in more detail.
const modelSchema = z.looseObject({
  id: z.string().refine((id) => id.trim() !== ''),
  tasks: z.array(z.string()).optional(),
  engine: z.string().nullish(),
  installed: z.boolean().nullish(),
  blocker: z.string().nullish(),
  resident: z.boolean().nullish(),
  status: z.string().nullish(),
  vram_mb_estimate: z.number().nullish(),
  live_speech_to_speech: z.boolean().nullish(),
})
const registrationSchema = z.object({
  url: z.string(),
  api_key: z.string().refine((key) => key.trim() !== ''),
  models: z.array(modelSchema),
  capacity: capacitySchema.nullish(),
})

export type ModelInfo = z.infer<typeof modelSchema>

/** How the master reaches a worker that keeps a connection open to it. */
export interface Connection {
  /** A local port that leads to the worker. */
  address: URL
  /** Whether another computer is connected under this name. */
  taken: (url: string) => boolean
  /** Fails when the worker does not answer. */
  reserve: () => Promise<void>
}

export interface Worker {
  /** What the worker is known as. Only a worker that is called directly can be called there. */
  url: URL
  address: URL
  reserve?: Connection['reserve']
  apiKey: string
  instance?: string
  models: ModelInfo[]
  /** Configured on the worker but not loadable there, with the reason. */
  blocked: Map<string, string>
  capacity?: z.infer<typeof capacitySchema> | null
  /** Shared with the requests in progress, also after the worker registers again. */
  active: { requests: number }
  dispatched: Map<string, number>
  expires: number
  inventory?: { at: number; read: Promise<Inventory> }
}

/** A worker chosen for one request. */
export interface Lease {
  url: URL
  address: URL
  reserve?: Connection['reserve']
  apiKey: string
  active: Worker['active']
  /** Safe to call twice. */
  release: () => void
}

const workers = new Map<string, Worker>()
/** Where each worker was last heard from, so that one that left stays listed as offline. */
const seen = new Map<string, { at: number; locality: string }>()
let turn = 0

export function currentWorkers(): Worker[] {
  const now = performance.now()
  for (const [id, worker] of workers) {
    if (worker.expires <= now) {
      workers.delete(id)
      log('WARN', `Worker ${worker.url.host} stopped reporting`)
    }
  }
  return [...workers.values()]
}

function origin(value: unknown): URL | undefined {
  const url = typeof value === 'string' ? URL.parse(value.trim()) : null
  if (!url?.host || !/^https?:$/.test(url.protocol)) return undefined
  return url.href === `${url.origin}/` ? url : undefined
}

const instanceOf = (request: Incoming) => {
  const value = request.headers['x-rune-worker-instance']
  return typeof value === 'string' && value ? value : undefined
}

const resident = (models: ModelInfo[]) => models.filter((model) => model.resident).map((model) => model.id)

/** Names of connected workers. Nothing answers under them, so no address can collide with one. */
const TUNNEL_SUFFIX = '.rune.internal'
const TUNNEL_NAME = /^[a-z0-9-]{1,63}\.rune\.internal$/

interface Refusal {
  error: { status: number; code: string; message: string }
}
const refuse = (status: number, code: string, message: string): Refusal => ({ error: { status, code, message } })

/** Takes a worker's description of itself, sent by either route. */
export function admit(body: unknown, instance: string | undefined, connection?: Connection): Refusal | { url: string } {
  const invalid = refuse(400, 'invalid_registration', 'A worker needs a URL, an API key and models with IDs')
  if (!isObject(body)) return invalid
  const parsed = registrationSchema.safeParse(body)
  if (!parsed.success) return invalid
  const url = origin(parsed.data.url)
  if (!url) return refuse(400, 'invalid_worker_url', 'Use an absolute worker HTTP(S) origin')
  if (connection ? !TUNNEL_NAME.test(url.host) : url.hostname.endsWith(TUNNEL_SUFFIX)) {
    return refuse(400, 'invalid_worker_url', `Only a connected worker is named under ${TUNNEL_SUFFIX}`)
  }
  if (connection?.taken(url.href)) {
    return refuse(409, 'worker_name_taken', `Another computer is connected as ${url.hostname.split('.')[0]}`)
  }

  const models = parsed.data.models.filter((model) => model.installed !== false)
  if (models.some((model) => settings.cloud.has(model.id))) {
    return refuse(409, 'model_id_collision', 'A worker model ID conflicts with a configured cloud model')
  }
  const now = performance.now()
  const earlier = currentWorkers().find((worker) => worker.url.href === url.href)
  const same = earlier?.instance === instance ? earlier : undefined

  const loaded = resident(models).join(', ')
  if (!earlier || earlier.models.length !== models.length || resident(earlier.models).join(', ') !== loaded) {
    log('INFO', `Worker ${url.host} offers ${models.length} models, ${loaded ? `loaded: ${loaded}` : 'none loaded'}`)
  }
  const reported = new Set(models.filter((model) => model.resident || model.status === 'loading').map(({ id }) => id))
  const worker: Worker = {
    url,
    address: connection?.address ?? url,
    reserve: connection?.reserve,
    apiKey: parsed.data.api_key,
    instance,
    models,
    blocked: new Map(
      parsed.data.models
        .filter((model) => model.installed === false)
        .map((model) => [model.id, model.blocker ?? 'Not installed'])
    ),
    capacity: parsed.data.capacity,
    active: same?.active ?? { requests: 0 },
    dispatched: new Map(
      [...(same?.dispatched ?? [])].filter(([id, at]) => now - at < DISPATCH_MS && !reported.has(id))
    ),
    expires: now + LEASE_MS,
    inventory: same?.inventory,
  }
  workers.set(url.href, worker)
  for (const [id, { at }] of seen) if (now - at > FORGET_MS) seen.delete(id)
  seen.set(url.href, { at: now, locality: locality(worker) })
  return { url: url.href }
}

export async function register(request: Incoming): Promise<Reply> {
  if (!hasKey(request.headers, settings.registrationKey)) return unauthorized()
  const result = admit(parseJson(await request.body()), instanceOf(request))
  return 'error' in result ? apiError(result.error.status, result.error.code, result.error.message) : empty(204)
}

export function forget(url: string, instance: string | undefined) {
  const worker = workers.get(url)
  // The late goodbye of an earlier run must not remove the run that replaced it.
  if (!worker || worker.instance !== instance) return
  workers.delete(url)
  log('INFO', `Worker ${worker.url.host} signed off`)
}

export async function deregister(request: Incoming): Promise<Reply> {
  if (!hasKey(request.headers, settings.registrationKey)) return unauthorized()
  const instance = instanceOf(request)
  if (!instance) return apiError(400, 'missing_instance', 'Worker instance required')
  const body = parseJson(await request.body())
  if (!isObject(body)) return apiError(400, 'invalid_departure', 'Worker URL required')
  const url = origin(body.url)
  if (!url) return apiError(400, 'invalid_worker_url', 'Invalid worker URL')
  forget(url.href, instance)
  return empty(204)
}

const locality = (worker: Worker) => ['local', 'lan', 'remote'][distance(worker)]!

const describe = (worker: Worker) => ({
  url: worker.url.href,
  model_ids: worker.models.map((model) => model.id),
  warm_model_ids: resident(worker.models),
  loading_model_ids: worker.models.filter((model) => model.status === 'loading').map((model) => model.id),
  locality: locality(worker),
  capacity: worker.capacity ?? null,
  active_requests: worker.active.requests,
})

export const listWorkers = (): Reply => json({ object: 'list', data: currentWorkers().map(describe) })

/** Every worker heard from lately, the silent ones too. */
export function summarize(): WorkerSummary[] {
  const now = performance.now()
  const present = currentWorkers()
  const known = new Set(present.map((worker) => worker.url.href))
  const gone = [...seen].filter(([url, { at }]) => !known.has(url) && now - at < FORGET_MS)
  return [
    ...present.map((worker) => {
      const silent = Math.max(0, now - (worker.expires - LEASE_MS))
      return { ...describe(worker), online: silent < MISSED_MS, silent_ms: Math.round(silent) }
    }),
    ...gone.map(([url, { at, locality }]) => ({
      url,
      model_ids: [],
      warm_model_ids: [],
      loading_model_ids: [],
      locality,
      capacity: null,
      active_requests: 0,
      online: false,
      silent_ms: Math.round(now - at),
    })),
  ].sort((a, b) => (a.url < b.url ? -1 : 1))
}

export function setResident(worker: Worker, id: string, loaded: boolean) {
  const model = workers.get(worker.url.href)?.models.find((entry) => entry.id === id)
  if (model) model.resident = loaded
}

/** A worker's own refusal, or the reason there is none. */
export class WorkerRefusal extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string
  ) {
    super(message)
  }
}

function refusal(status: number, text: string): WorkerRefusal {
  let reason: unknown
  try {
    const { error } = JSON.parse(text)
    reason = error?.message ?? error
  } catch {
    reason = text
  }
  const message = typeof reason === 'string' && reason ? reason : `Worker returned HTTP ${status}`
  return new WorkerRefusal(status, 'worker_management_error', message)
}

/** Loading a model may take minutes, everything else answers at once. */
const patience = (method: string, path: string) =>
  method === 'POST' && /\/models\/[^/]+\/(load|unload)$/.test(path)
    ? defaults.dashboard_lifecycle_timeout_seconds
    : defaults.dashboard_fetch_timeout_seconds

export async function askWorker(worker: Worker, method: string, path: string, body?: object): Promise<unknown> {
  let text: string
  let response: Response
  try {
    response = await fetch(new URL(path, worker.address), {
      method,
      headers: {
        authorization: `Bearer ${worker.apiKey}`,
        ...(body && { 'content-type': 'application/json' }),
      },
      body: body && JSON.stringify(body),
      redirect: 'error',
      signal: AbortSignal.timeout(patience(method, path) * 1000),
    })
    text = await response.text()
  } catch (error) {
    const { name, cause } = error as Error & { cause?: { code?: string; message?: string } }
    if (name === 'TimeoutError' || cause?.code === 'UND_ERR_HEADERS_TIMEOUT') {
      const message =
        method === 'GET'
          ? 'The worker took too long to answer.'
          : 'The worker took too long to answer. It may still be working on this, so refresh before trying again.'
      throw new WorkerRefusal(504, 'worker_response_timeout', message)
    }
    const reason = cause?.message || (error as Error).message
    throw new WorkerRefusal(502, 'worker_unreachable', `Could not reach worker ${worker.url.host}: ${reason}`)
  }
  if (!response.ok) throw refusal(response.status, text)
  if (!text) return undefined
  try {
    return JSON.parse(text)
  } catch {
    throw new WorkerRefusal(502, 'invalid_worker_response', 'The worker sent an unreadable answer.')
  }
}

export const readWorker = <T>(worker: Worker, path: string) => askWorker(worker, 'GET', path) as Promise<T>

/** Why no worker can serve a model that some worker has configured. */
export function blockedReason(model: string): string | undefined {
  return currentWorkers()
    .find((worker) => worker.blocked.has(model))
    ?.blocked.get(model)
}

export const isPrivate = (worker: URL) => settings.privateWorkers.has(worker.origin)

/** 0 for this machine, 1 for the same network, 2 for anywhere else. */
function distance({ capacity, url }: Worker): number {
  switch (capacity?.locality_hint?.toLowerCase()) {
    case 'local':
    case 'loopback':
    case 'docker':
      return 0
    case 'lan':
    case 'ethernet':
    case 'private':
      return 1
    case 'vpn':
    case 'remote':
    case 'wan':
      return 2
  }
  const host = url.hostname.replace(/^\[|\]$/g, '')
  switch (isIP(host)) {
    case 4:
      if (host.startsWith('127.')) return 0
      return /^(10|192\.168|169\.254|172\.(1[6-9]|2\d|3[01]))\./.test(host) ? 1 : 2
    case 6:
      if (host === '::1') return 0
      return /^f[cd]/.test(host) ? 1 : 2
    default:
      return host.includes('.') ? 2 : 0
  }
}

const dispatchedLately = (worker: Worker, model: string, now: number) =>
  now - (worker.dispatched.get(model) ?? -Infinity) < DISPATCH_MS

function occupiedSlots(worker: Worker, now: number): number {
  const ids = new Set(worker.models.filter((model) => model.resident || model.status === 'loading').map(({ id }) => id))
  for (const id of worker.dispatched.keys()) if (dispatchedLately(worker, id, now)) ids.add(id)
  return Math.max(ids.size, (worker.capacity?.loaded_count ?? 0) + (worker.capacity?.loading_count ?? 0))
}

function wouldEvict({ capacity }: Worker, model: ModelInfo, occupied: number): boolean {
  if (!occupied || !capacity) return false
  if (capacity.max_loaded_models && occupied >= capacity.max_loaded_models) return true
  const { vram_total_bytes: total, vram_used_bytes: used, vram_budget_ratio: ratio } = capacity
  if (!total || used == null || !model.vram_mb_estimate) return false
  const budget = total * (ratio >= 0.05 && ratio <= 1 ? ratio : 0.95)
  return model.vram_mb_estimate * 1024 * 1024 > Math.max(0, budget - used)
}

/** Lower is better, compared from left to right. */
function rank(worker: Worker, model: ModelInfo, now: number): number[] {
  const occupied = occupiedSlots(worker, now)
  const warmth = model.resident ? 0 : model.status === 'loading' ? 1 : 2
  const evicts = warmth === 2 && !dispatchedLately(worker, model.id, now) && wouldEvict(worker, model, occupied)
  return [
    Number(evicts),
    worker.active.requests,
    warmth,
    warmth === 2 && !evicts ? occupied : 0,
    evicts ? -(worker.capacity?.max_idle_ms ?? 0) : 0,
    distance(worker),
  ]
}

function compare(a: number[], b: number[]): number {
  const at = a.findIndex((value, index) => value !== b[index])
  return at < 0 ? 0 : a[at]! - b[at]!
}

/** Takes the best placed worker for `id` among those `eligible` accepts. Equal ones take turns. */
export function takeWorker(id: string, eligible: (url: URL, model: ModelInfo) => boolean): Lease | undefined {
  const now = performance.now()
  const ranked = currentWorkers()
    .flatMap((worker) => {
      const model = worker.models.find((entry) => entry.id === id)
      return model && eligible(worker.url, model) ? [{ worker, rank: rank(worker, model, now) }] : []
    })
    .sort((a, b) => compare(a.rank, b.rank) || (a.worker.url.href < b.worker.url.href ? -1 : 1))
  const [first] = ranked
  if (!first) return undefined
  const best = ranked.filter((entry) => compare(entry.rank, first.rank) === 0)
  const { worker, rank: chosen } = best[turn++ % best.length]!
  const [evicts, , warmth] = chosen
  if (evicts || warmth) {
    const state = evicts
      ? 'has to unload another model and load it first'
      : warmth === 1
        ? 'is still loading it'
        : 'has to load it first'
    log('INFO', `Sending ${id} to ${worker.url.host}, which ${state}`)
  }
  worker.dispatched.set(id, now)
  const { active } = worker
  active.requests++
  let held = true
  return {
    url: worker.url,
    address: worker.address,
    reserve: worker.reserve,
    apiKey: worker.apiKey,
    active,
    release: () => {
      if (held) active.requests--
      held = false
    },
  }
}

/** Sends a worker nothing until it registers again. A replacement at the same address stays. */
export function disconnect(lease: Lease) {
  if (workers.get(lease.url.href)?.active !== lease.active) return
  workers.delete(lease.url.href)
  log('WARN', `Worker ${lease.url.host} is not answering, and gets no requests until it registers again`)
}
