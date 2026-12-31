// Installations and updates, at most one for each worker. They go on whichever worker the page shows.
import { onBeforeUnmount, reactive, type Ref } from 'vue'
import type { Client } from './client'
import { host, messageOf } from './format'
import type { Progress } from './types'

export interface Transfer {
  worker: string
  label: string
  status: Progress
  cancelling?: boolean
  error?: string
  /** Bytes per second over the last seconds, once there is enough to tell. */
  rate?: number
}

interface Context {
  client: Client
  worker: Ref<string | null>
  ready: Ref<boolean>
  note: (text: string, isError?: boolean) => void
  /** Reads the worker again after its transfer ended. */
  refresh: () => Promise<unknown>
}

const PATH = '/v1/dashboard/worker'
const on = (worker: string) => `?worker=${encodeURIComponent(worker)}`
const isActive = ({ phase, status }: Progress) =>
  ['preparing', 'downloading', 'engine', 'checking', 'running'].includes(phase || status || '')

export function createTransfers({ client, worker: shown, ready, note, refresh }: Context) {
  const jobs = reactive(new Map<string, Transfer>())
  const starting = reactive(new Set<string>())
  const checking = new Set<string>()
  /** Workers that were asked for transfers started elsewhere. */
  const discovered = new Set<string>()
  const readings = new Map<string, [at: number, bytes: number][]>()
  let gone = false
  const busy = (worker: string) => starting.has(worker) || jobs.has(worker)

  /** Bytes per second over the last ten seconds. */
  function rate(worker: string, { id, received, downloaded }: Progress) {
    const got = received ?? downloaded
    if (got == null) return undefined
    const key = `${worker} ${id}`
    const now = performance.now()
    let seen = readings.get(key) ?? []
    // The next file starts at zero.
    if (seen.length && got < seen.at(-1)![1]) seen = []
    seen = [...seen.filter(([at]) => now - at < 10_000), [now, got]]
    readings.set(key, seen)
    const [at, first] = seen[0]!
    return now - at > 1500 ? ((got - first) * 1000) / (now - at) : undefined
  }

  async function finish(worker: string, label: string, status: Progress) {
    const phase = status.phase || status.status
    const failed = phase === 'failed'
    const reason = status.error || status.message || 'no reason given'
    const ending = failed ? `failed: ${reason}` : phase === 'cancelled' ? 'was cancelled' : 'is done'
    note(`${label} on ${host(worker)} ${ending}`, failed)
    if (worker === shown.value) await refresh()
  }

  async function start(worker: string, label: string, path: string, body?: object) {
    if (busy(worker) || worker !== shown.value || !ready.value) return
    starting.add(worker)
    note(`Starting ${label} on ${host(worker)}`)
    try {
      const { status } = await client.call<{ status?: Progress }>(PATH + path + on(worker), { method: 'POST', body })
      if (!status?.id) throw new Error('The worker did not name the transfer. Check its state before trying again.')
      if (isActive(status)) {
        jobs.set(worker, { worker, label, status })
        note(`Started ${label}`)
      } else await finish(worker, label, status)
    } catch (error) {
      note(messageOf(error), true)
      discovered.delete(worker)
    } finally {
      starting.delete(worker)
    }
  }

  async function cancel(worker: string) {
    const job = jobs.get(worker)
    if (!job?.status.id || job.cancelling) return
    job.cancelling = true
    try {
      await client.call(`${PATH}/transfers/${encodeURIComponent(job.status.id)}${on(worker)}`, { method: 'DELETE' })
    } catch (error) {
      job.cancelling = false
      note(messageOf(error), true)
    }
    void poll(worker)
  }

  async function poll(worker: string) {
    if (gone || checking.has(worker) || starting.has(worker)) return
    checking.add(worker)
    const prior = jobs.get(worker)
    try {
      const reply = await client.call<{ model?: Progress; engine?: Progress | null }>(`${PATH}/transfers${on(worker)}`)
      if (gone || starting.has(worker) || prior !== jobs.get(worker)) return
      discovered.add(worker)
      const reported = [reply.model, reply.engine].filter((status): status is Progress => !!status?.id)
      const active = reported.find(isActive)
      if (active && prior && active.id === prior.status.id) {
        Object.assign(prior, { status: active, rate: rate(worker, active), error: undefined })
        return
      }
      if (!active && !prior) return
      jobs.delete(worker)
      if (prior) readings.delete(`${worker} ${prior.status.id}`)
      if (active) {
        const label = active.model || [active.name, active.operation].join(' ')
        jobs.set(worker, { worker, label, status: active })
      }
      if (!prior) return
      const last = reported.find(({ id }) => id === prior.status.id)
      if (last) await finish(worker, prior.label, last)
      else note(`${prior.label} on ${host(worker)} was replaced or is no longer known`, true)
    } catch (error) {
      if (gone) return
      if (prior) prior.error = messageOf(error)
      else note(`Cannot check transfers on ${host(worker)}: ${messageOf(error)}`, true)
    } finally {
      checking.delete(worker)
    }
  }

  /** Looks for transfers on workers not asked before, and again on the one named. */
  function discover(online: string[], known: string[], again?: string) {
    for (const url of discovered) if (!known.includes(url)) discovered.delete(url)
    for (const url of online) if (!discovered.has(url) || url === again) void poll(url)
  }

  onBeforeUnmount(() => void (gone = true))
  return { jobs, busy, start, cancel, poll, discover }
}
