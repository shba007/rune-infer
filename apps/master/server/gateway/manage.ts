// What the dashboard asks of a chosen worker. A read without a worker takes the first one, a change never does.
import { engineList } from 'rune-infer-ui/catalog'
import type { MonitorReply, Resources, StorageEntry } from 'rune-infer-ui/types'
import { isObject, parseJson } from './body'
import { listOutput } from './history'
import { clearLog, log, readLog } from './log'
import { apiError, empty, json, type Reply } from './reply'
import type { Incoming } from './request'
import { dashboardState } from './state'
import { askWorker, currentWorkers, readWorker, setResident, type Worker, WorkerRefusal } from './workers'

const ROOT = '/v1/management'
const DOWNLOAD = `${ROOT}/model-download`

const noWorker = () => apiError(404, 'worker_not_found', 'Select a registered worker for this action')
const invalid = (code: string, message: string) => apiError(400, code, message)

function findWorker(requested: string | null): Worker | undefined {
  const workers = currentWorkers()
  if (requested === null) return workers.sort((a, b) => (a.url.href < b.url.href ? -1 : 1))[0]
  const href = URL.parse(requested)?.href
  return workers.find((worker) => worker.url.href === href)
}

const isName = (name: string) => /^[\w-]+$/.test(name)

async function clearLogs(): Promise<Reply> {
  const workers = currentWorkers()
  const results = await Promise.allSettled(workers.map((worker) => askWorker(worker, 'DELETE', `${ROOT}/logs`)))
  clearLog()
  const failed = workers.filter((_, index) => results[index]!.status === 'rejected').map(({ url }) => url.host)
  if (!failed.length) return empty(204)
  const message = `The log files on ${failed.join(', ')} could not be cleared. Update that worker or check that it answers.`
  log('WARN', message)
  return apiError(502, 'worker_logs_kept', message)
}

async function monitor(worker: Worker | undefined, after: string | null): Promise<Reply> {
  let resources: Resources | null = null
  let error: string | null = null
  if (worker) {
    try {
      const from = Number.isSafeInteger(Number(after)) ? Number(after) : 0
      resources = await readWorker<Resources>(worker, `${ROOT}/resources?after=${from}`)
    } catch (cause) {
      const outdated = cause instanceof WorkerRefusal && cause.status === 404
      error = outdated ? 'Update this worker to see its hardware.' : 'This worker is not answering.'
    }
  }
  return json({ now: Date.now(), output: listOutput(), resources, error } satisfies MonitorReply)
}

async function engines(worker: Worker): Promise<Reply> {
  const { engines: reported } = await readWorker<{ engines?: any[] }>(worker, `${ROOT}/engines`)
  const list = engineList(reported)
  return json({ worker: worker.url.href, engines: list })
}

async function storage(worker: Worker): Promise<Reply> {
  const reported = await readWorker<unknown>(worker, `${ROOT}/storage`)
  if (!Array.isArray(reported) || !Array.isArray(reported[0])) {
    return apiError(502, 'invalid_worker_response', 'Worker returned invalid storage inventory')
  }
  const [entries, skipped] = reported as [StorageEntry[], number]
  return json({ worker: worker.url.href, entries, skipped })
}

/** Runs a change and notes in the log how it went. */
async function noted(done: string, failed: string, run: () => Promise<unknown>): Promise<Reply> {
  try {
    await run()
  } catch (error) {
    if (error instanceof WorkerRefusal) log('WARN', `${failed}: ${error.message}`)
    throw error
  }
  log('INFO', done)
  return empty(204)
}

async function removeStorage(worker: Worker, request: Incoming): Promise<Reply> {
  const body = parseJson(await request.body())
  if (!isObject(body) || typeof body.path !== 'string' || !Number.isSafeInteger(body.bytes)) {
    return invalid('invalid_request', 'Send the path and its size in bytes')
  }
  const { path, bytes } = body
  return noted(`Deleted ${path} on ${worker.url.host}`, `${path} could not be deleted on ${worker.url.host}`, () =>
    askWorker(worker, 'DELETE', `${ROOT}/storage`, { path, bytes })
  )
}

async function installModel(worker: Worker, request: Incoming): Promise<Reply> {
  const body = parseJson(await request.body())
  if (!isObject(body) || [body.id, body.revision, body.manifest].some((field) => typeof field !== 'string')) {
    return invalid('invalid_request', 'Send the id, revision and manifest of the model')
  }
  const { id, revision, manifest } = body
  log('INFO', `${body.update ? 'Updating' : 'Installing'} ${id} on ${worker.url.host}`)
  // Workers from before updates refuse a field they do not know.
  const update = body.update === true ? { update: true } : {}
  return json({ status: await askWorker(worker, 'POST', DOWNLOAD, { id, revision, manifest, ...update }) })
}

const modelPath = (id: string) => `${ROOT}/models/${encodeURIComponent(id)}`

async function setLoaded(worker: Worker, id: string, load: boolean): Promise<Reply> {
  const word = load ? 'loaded' : 'unloaded'
  const { host } = worker.url
  return noted(`${id} ${word} on ${host}`, `${id} could not be ${word} on ${host}`, async () => {
    await askWorker(worker, 'POST', `${modelPath(id)}/${load ? 'load' : 'unload'}`)
    // The next heartbeat says the same, but only seconds later.
    setResident(worker, id, load)
  })
}

async function removeModel(worker: Worker, id: string): Promise<Reply> {
  const result: any = await askWorker(worker, 'DELETE', modelPath(id))
  const kept = Array.isArray(result?.failed) ? result.failed.length : 0
  const note = kept ? `${id} left the catalog, but ${kept} of its files could not be deleted` : `Uninstalled ${id}`
  log(kept ? 'WARN' : 'INFO', `${note} on ${worker.url.host}`)
  return json({ note })
}

async function changeEngine(worker: Worker, name: string, action: string): Promise<Reply> {
  const result: any = await askWorker(worker, 'POST', `${ROOT}/engines/${name}/${action}`)
  if (action !== 'release-check') {
    log('INFO', `Engine ${name}: ${action} started on ${worker.url.host}`)
    return json({ status: result })
  }
  const available = result?.display_version ?? result?.latest
  const note = [available && `${available} is available`, result?.detail].filter(Boolean).join('. ')
  log('INFO', `${name}: ${note}`)
  return json({ note })
}

const removeEngine = (worker: Worker, name: string) =>
  noted(`Uninstalled ${name} on ${worker.url.host}`, `${name} could not be uninstalled on ${worker.url.host}`, () =>
    askWorker(worker, 'DELETE', `${ROOT}/engines/${name}`)
  )

const ENGINE_ACTIONS = ['installation', 'update', 'release-check']

function change(worker: Worker, request: Incoming, parts: string[]): Promise<Reply> | Reply | undefined {
  const [kind, name = '', action] = parts
  const { method } = request
  switch (kind) {
    case 'storage':
      return method === 'DELETE' && parts.length === 1 ? removeStorage(worker, request) : undefined
    case 'transfers':
      if (method !== 'DELETE' || parts.length !== 2) return undefined
      if (!isName(name)) return invalid('invalid_transfer_id', 'Invalid transfer ID')
      return askWorker(worker, 'DELETE', `${ROOT}/transfers/${name}`).then(() => empty(202))
    case 'models':
      if (method === 'POST' && name === 'install' && parts.length === 2) return installModel(worker, request)
      if (!name || name === '.' || name === '..') return invalid('invalid_model_id', 'Invalid model ID')
      if (method === 'DELETE' && parts.length === 2) return removeModel(worker, name)
      if (method !== 'POST' || parts.length !== 3 || !['load', 'unload'].includes(action!)) return undefined
      return setLoaded(worker, name, action === 'load')
    case 'engines':
      if (!isName(name)) return invalid('invalid_engine_name', 'Invalid engine name')
      if (method === 'DELETE' && parts.length === 2) return removeEngine(worker, name)
      if (method !== 'POST' || parts.length !== 3) return undefined
      if (!ENGINE_ACTIONS.includes(action!)) return invalid('invalid_engine_action', 'Invalid engine action')
      return changeEngine(worker, name, action!)
  }
  return undefined
}

async function answer(request: Incoming, path: string): Promise<Reply | undefined> {
  const query = new URLSearchParams(request.query)
  const { method } = request
  if (method === 'POST' && path === 'logs/clear') return clearLogs()
  const requested = query.get('worker')
  if (method === 'GET') {
    if (path === 'state') return dashboardState(requested, query.get('refresh') === 'true')
    if (path === 'logs') return json(readLog(Number(query.get('after')) || 0))
    if (path === 'monitor') return monitor(findWorker(requested), query.get('after'))
  }
  if (!path.startsWith('worker/')) return undefined
  let parts: string[]
  try {
    parts = path.split('/').slice(1).map(decodeURIComponent)
  } catch {
    return invalid('invalid_path', 'Invalid address')
  }
  if (method === 'GET') {
    const worker = findWorker(requested)
    if (!worker) return noWorker()
    if (path === 'worker/engines') return engines(worker)
    if (path === 'worker/storage') return storage(worker)
    if (path === 'worker/transfers') return json(await readWorker(worker, `${ROOT}/transfers`))
    return undefined
  }
  const worker = requested === null ? undefined : findWorker(requested)
  return worker ? change(worker, request, parts) : noWorker()
}

/** Answers the calls below `/v1/dashboard/`. */
export async function manage(request: Incoming, path: string): Promise<Reply> {
  try {
    const reply = await answer(request, path)
    if (!reply) return apiError(404, 'not_found', 'The dashboard has no such call')
    reply.headers['cache-control'] = 'no-store'
    return reply
  } catch (error) {
    if (error instanceof WorkerRefusal) return apiError(error.status, error.code, error.message)
    throw error
  }
}
