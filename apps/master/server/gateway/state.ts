// Everything the dashboard shows about the workers and models, read in one call.
import { fetchInventory, type Inventory, modelRows, NOTHING } from 'rune-infer-ui/catalog'
import type { Snapshot } from 'rune-infer-ui/types'
import { defaults, settings, version } from './config'
import { modelStats, recentRequests } from './history'
import { availableModels } from './models'
import { json, type Reply } from './reply'
import { currentWorkers, type ModelInfo, readWorker, summarize, type Worker, WorkerRefusal } from './workers'

export type { Inventory }

const REQUESTS = 100
const INVENTORY_MS = defaults.dashboard_inventory_seconds * 1000
function inventoryOf(worker: Worker, refresh: boolean): Promise<Inventory> {
  const now = performance.now()
  if (refresh || !worker.inventory || now - worker.inventory.at > INVENTORY_MS) {
    const kept = { at: now, read: fetchInventory((path) => readWorker(worker, path)) }
    worker.inventory = kept
    void kept.read.then(({ error }) => {
      if (error && worker.inventory === kept) worker.inventory = undefined
    })
  }
  return worker.inventory!.read
}

const notAnswering = (status: number) => status === 502 || status === 504

export async function dashboardState(requested: string | null, refresh: boolean): Promise<Reply> {
  const workers = summarize()
  // Only the first read may pick a worker. A chosen one stays chosen while it is offline.
  const online = new Map(currentWorkers().map((worker) => [worker.url.href, worker]))
  const wanted =
    requested === null
      ? (workers.find(({ url }) => online.has(url)) ?? workers[0])?.url
      : workers.find(({ url }) => url === URL.parse(requested)?.href)?.url
  const worker = wanted === undefined ? undefined : online.get(wanted)

  let reported: ModelInfo[] = []
  let inventory = NOTHING
  let problem = wanted !== undefined && !worker ? 'This worker is offline.' : undefined
  if (worker) {
    const summary = workers.find(({ url }) => url === wanted)!
    const [live, kept] = await Promise.all([
      readWorker<{ data: ModelInfo[] }>(worker, '/v1/models').catch((error: unknown) => {
        if (error instanceof WorkerRefusal) return error
        throw error
      }),
      inventoryOf(worker, refresh),
    ])
    inventory = kept
    problem = kept.error
    if (live instanceof WorkerRefusal) {
      problem = notAnswering(live.status)
        ? live.code === 'invalid_worker_response'
          ? 'This worker sent an unreadable model list.'
          : 'This worker is not answering.'
        : `This worker refused to list its models (HTTP ${live.status}).`
      // An answer just now says more than the last heartbeat.
      if (live.code !== 'invalid_worker_response' && notAnswering(live.status)) summary.online = false
    } else {
      reported = live.data
      summary.online = true
      summary.silent_ms = 0
    }
  }
  return json({
    server: { version, focused_worker: wanted ?? null, worker_error: problem ?? null },
    workers,
    models: modelRows(reported, inventory, {
      available: availableModels(),
      cloudModels: new Map(
        [...settings.cloud].map(([id, { name, remote, benchmarks }]) => [
          id,
          { name, provider: remote.provider, benchmarks },
        ])
      ),
      workers: currentWorkers().map(({ url, models }) => ({ url: url.href, models })),
      stats: modelStats(),
    }),
    requests: recentRequests(REQUESTS),
  } satisfies Snapshot)
}
