// A worker's own interface: the calls the pages make, answered from its management API.
import { bundled_defaults } from '../../../config/server.json'
import { type Call, type Client, httpClient } from './client'
import { engineList, fetchInventory, type Inventory, type Model, modelRows } from './shared/catalog'
import type { Snapshot, StorageEntry } from './types'

const INVENTORY_MS = bundled_defaults.dashboard_inventory_seconds * 1000
const DASHBOARD = '/v1/dashboard/'
const MANAGEMENT = '/v1/management'

/** Over HTTP unless the desktop app gives its own way to reach the worker. */
export function workerClient(http: Client = httpClient('/dashboard/api', 'worker')): Client {
  const self = new URL('/', http.address).href
  let inventory: { at: number; read: Promise<Inventory> } | undefined

  const read = <T>(path: string, signal?: AbortSignal) => http.call<T>(path, { signal })
  function inventoryNow(refresh: boolean): Promise<Inventory> {
    if (refresh || !inventory || performance.now() - inventory.at > INVENTORY_MS) {
      const kept = { at: performance.now(), read: fetchInventory((path) => read(path)) }
      inventory = kept
      void kept.read.then(({ error }) => {
        if (error && inventory === kept) inventory = undefined
      })
    }
    return inventory.read
  }

  async function snapshot(refresh: boolean, signal?: AbortSignal): Promise<Snapshot> {
    const [{ data }, kept, health] = await Promise.all([
      read<{ data: Model[] }>('/v1/models', signal),
      inventoryNow(refresh),
      read<{ version: string; active_requests?: number }>('/v1/health', signal),
    ])
    const ids = (accept: (model: Model) => unknown) => data.filter(accept).map(({ id }) => id)
    return {
      server: { version: health.version, focused_worker: self, worker_error: kept.error ?? null },
      workers: [
        {
          url: self,
          locality: 'local',
          model_ids: ids(() => true),
          warm_model_ids: ids((model) => model.resident),
          loading_model_ids: ids((model) => model.status === 'loading'),
          active_requests: health.active_requests ?? 0,
          capacity: null,
          online: true,
          silent_ms: 0,
        },
      ],
      models: modelRows(data, kept, {
        available: new Map(data.map((model) => [model.id, model])),
        cloudModels: new Map(),
        workers: [{ url: self, models: data }],
        stats: new Map(),
      }),
      requests: [],
    }
  }

  /** Changes and reads of the worker itself, which the master passes on under `worker/`. */
  async function worker(path: string, { method = 'GET', body, signal }: Call): Promise<unknown> {
    const [kind, name, action] = path.split('/')
    const pass = () => http.call<any>(`${MANAGEMENT}/${path}`, { method, body, signal })
    if (kind === 'engines') {
      if (method === 'GET') return { worker: self, engines: engineList((await pass()).engines) }
      if (method === 'DELETE') return pass()
      const result = await pass()
      if (action !== 'release-check') return { status: result }
      const available = result?.display_version ?? result?.latest
      return { note: [available && `${available} is available`, result?.detail].filter(Boolean).join('. ') }
    }
    if (path === 'folders/scan') return pass()
    if (kind === 'storage' && method === 'GET') {
      const [entries, skipped] = (await pass()) as [StorageEntry[], number]
      return { worker: self, entries, skipped }
    }
    if (kind === 'models' && name === 'install' && !action) {
      return { status: await http.call(`${MANAGEMENT}/model-download`, { method, body }) }
    }
    if (kind === 'models' && method === 'DELETE') {
      const failed = (await pass())?.failed?.length ?? 0
      return {
        note: failed
          ? `The model left the catalog, but ${failed} of its files could not be deleted`
          : 'The model was uninstalled',
      }
    }
    return pass()
  }

  async function answer(address: string, options: Call): Promise<unknown> {
    const { pathname, searchParams } = new URL(address, self)
    const path = pathname.slice(DASHBOARD.length)
    const { signal } = options
    if (path === 'state') return snapshot(searchParams.get('refresh') === 'true', signal)
    if (path === 'logs') return read(`${MANAGEMENT}/logs?after=${Number(searchParams.get('after')) || 0}`, signal)
    if (path === 'logs/clear') return http.call(`${MANAGEMENT}/logs`, { method: 'DELETE' })
    if (path === 'monitor') {
      const resources = await read(`${MANAGEMENT}/resources?after=${Number(searchParams.get('after')) || 0}`, signal)
      return { now: Date.now(), output: [], resources, error: null }
    }
    return worker(path.slice('worker/'.length), options)
  }

  return {
    ...http,
    call: <T>(path: string, options: Call = {}) => answer(path, options) as Promise<T>,
  }
}
