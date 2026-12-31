// What the pages know about the master and its workers, and what they can ask of them.
import { computed, inject, type InjectionKey, onBeforeUnmount, reactive, ref, shallowRef } from 'vue'
import { useInterval } from './active'
import type { Client } from './client'
import { ago, bytes, host, messageOf, plural, shownPath } from './format'
import { createTransfers } from './transfers'
import type { CatalogModel, Engine, Snapshot, StorageEntry } from './types'

/** A load, unload or removal under way. */
export interface Change {
  doing: string
  since: number
}

export interface Question {
  title: string
  body: string
  action: string
  danger: boolean
  /** The answer counts only while this worker is still the one shown. */
  worker: string | null
  run: () => Promise<unknown>
}

const CALL = '/v1/dashboard'
/** A reload keeps the worker chosen in this browser tab. */
const CHOSEN = 'rune_worker'

const noEngines = { list: [] as Engine[], loaded: false, error: '' }
const noStorage = { entries: [] as StorageEntry[], skipped: 0, loaded: false, reading: false, error: '' }

export function createDashboard(client: Client) {
  const data = shallowRef<Snapshot | null>(null)
  const worker = ref<string | null>(null)
  /** The chosen worker answered the latest read. */
  const ready = ref(false)
  const readError = ref('')
  const lastRead = ref('')
  const engines = shallowRef(noEngines)
  const storage = shallowRef(noStorage)
  /** By worker and model, so that a change goes on while another worker is shown. */
  const changes = reactive(new Map<string, Change>())
  const failures = reactive(new Map<string, string>())
  const toast = ref({ text: '', isError: false })
  const question = shallowRef<Question | null>(null)
  /** The API page reads its own requests, and the Models page also shows files. */
  const wants = reactive({ state: true, storage: false })

  let initial = true
  const reads = new Map<string, AbortController>()
  // Only reads are replaced. Changes keep the worker they were meant for.
  function beginRead(name: string): AbortSignal {
    reads.get(name)?.abort()
    const controller = new AbortController()
    reads.set(name, controller)
    return controller.signal
  }

  const on = (url: string) => `?worker=${encodeURIComponent(url)}`
  const key = (url: string | null, id: string) => `${url} ${id}`

  let toastTimer: ReturnType<typeof setTimeout> | undefined
  function note(text: string, isError = false) {
    clearTimeout(toastTimer)
    toast.value = { text, isError }
    if (text) toastTimer = setTimeout(() => note(''), isError ? 15_000 : 5000)
  }

  const transfers = createTransfers({ client, worker, ready, note, refresh: refreshAll })
  const busy = computed(() => worker.value !== null && transfers.busy(worker.value))

  function ask(title: string, body: string, action: string, danger: boolean, run: Question['run']) {
    if (worker.value && ready.value) question.value = { title, body, action, danger, worker: worker.value, run }
  }
  async function answer(yes: boolean) {
    const asked = question.value
    question.value = null
    if (yes && asked && (!asked.worker || (ready.value && asked.worker === worker.value))) await asked.run()
  }
  /** A question about a worker that stopped answering can no longer be acted on. */
  function dropQuestion() {
    if (question.value?.worker) question.value = null
  }

  function chooseWorker(url: string) {
    for (const controller of reads.values()) controller.abort()
    reads.clear()
    dropQuestion()
    note('')
    sessionStorage.setItem(CHOSEN, url)
    initial = false
    worker.value = url || null
    ready.value = false
    engines.value = noEngines
    storage.value = noStorage
    if (data.value) data.value = { ...data.value, models: [] }
    void refreshState()
  }

  async function refreshState(force = false): Promise<boolean> {
    if (!force && reads.has('state')) return false
    const wasReady = ready.value
    const signal = beginRead('state')
    try {
      const saved = initial ? sessionStorage.getItem(CHOSEN) : worker.value || ''
      const query = saved === null ? '?' : `${on(saved)}&`
      const next = await client.call<Snapshot>(`${CALL}/state${query}${force ? 'refresh=true' : ''}`, { signal })
      if (signal.aborted) return false
      const { focused_worker: focused, worker_error: problem } = next.server
      if (initial && saved && !focused) {
        // That worker is gone for good, so the next read picks one.
        sessionStorage.removeItem(CHOSEN)
        return false
      }
      // A worker that left stays chosen, so the page resumes when it returns.
      if (initial) worker.value = focused
      initial = false
      ready.value = focused !== null && focused === worker.value && !problem
      if (!ready.value) dropQuestion()
      readError.value = ''
      lastRead.value = new Date().toLocaleTimeString()
      data.value = next
      const online = next.workers.filter((entry) => entry.online).map(({ url }) => url)
      const known = next.workers.map(({ url }) => url)
      transfers.discover(online, known, (force && worker.value) || undefined)
      if (ready.value && !wasReady && !force) {
        void readEngines()
        if (wants.storage) void readStorage()
      }
      return ready.value
    } catch (error) {
      if (signal.aborted) return false
      ready.value = false
      readError.value = messageOf(error)
      dropQuestion()
      return false
    } finally {
      if (!signal.aborted) reads.delete('state')
    }
  }

  async function readEngines() {
    if (!worker.value || !ready.value || reads.has('engines')) return
    const signal = beginRead('engines')
    try {
      const reply = await client.call<{ engines: Engine[] }>(`${CALL}/worker/engines${on(worker.value)}`, { signal })
      if (!signal.aborted) engines.value = { list: reply.engines, loaded: true, error: '' }
    } catch (error) {
      if (!signal.aborted) engines.value = { ...engines.value, error: messageOf(error) }
    } finally {
      if (!signal.aborted) reads.delete('engines')
    }
  }

  async function readStorage() {
    if (!worker.value || !ready.value || reads.has('storage')) return
    const signal = beginRead('storage')
    storage.value = { ...storage.value, reading: true, error: '' }
    try {
      const reply = await client.call<{ entries: StorageEntry[]; skipped: number }>(
        `${CALL}/worker/storage${on(worker.value)}`,
        { signal }
      )
      if (!signal.aborted) storage.value = { ...reply, loaded: true, reading: false, error: '' }
    } catch (error) {
      if (!signal.aborted) storage.value = { ...storage.value, reading: false, error: messageOf(error) }
    } finally {
      if (!signal.aborted) reads.delete('storage')
    }
  }

  async function refreshAll() {
    if (!(await refreshState(true))) return
    if (wants.storage) void readStorage()
    await readEngines()
  }

  /** Changes one model, which counts as under way until the worker says it is done. */
  async function change(url: string, id: string, doing: string, done: string, run: () => Promise<unknown>) {
    const at = key(url, id)
    if (changes.has(at)) return
    failures.delete(at)
    changes.set(at, { doing, since: Date.now() })
    try {
      const reply = (await run()) as { note?: string } | null
      note(reply?.note || done)
    } catch (error) {
      failures.set(at, messageOf(error))
      note(`${id}: ${messageOf(error)}`, true)
    }
    // The fresh state replaces "Loading" in one step, without "Installed" in between.
    await refreshAll()
    changes.delete(at)
  }

  const modelPath = (id: string) => `${CALL}/worker/models/${encodeURIComponent(id)}`

  function setLoaded(url: string, id: string, load: boolean) {
    const path = `${modelPath(id)}/${load ? 'load' : 'unload'}${on(url)}`
    const done = `${id} ${load ? 'loaded' : 'unloaded'}`
    return change(url, id, load ? 'Loading' : 'Unloading', done, () => client.call(path, { method: 'POST' }))
  }

  /** Installs a model, or swaps an installed one for the files the registry lists now. */
  function installModel({ name, candidate, download_bytes }: CatalogModel, update = false) {
    const url = worker.value
    if (!url || !candidate) return
    const { id, revision, manifest, local_files: files } = candidate
    const size = bytes(download_bytes)
    const run = () =>
      transfers.start(url, candidate.name, '/models/install', { id, revision, manifest, ...(update && { update }) })
    if (update) {
      const body = `Download the current files (${size}) on ${host(url)}? The old ones stay until the new ones are checked, and are then deleted. Your settings are kept.`
      ask(`Update ${name}`, body, 'Update', false, run)
    } else if (files.length) {
      const body = `Requires ${files.join(', ')} in the worker model directory. Verify and configure on ${host(url)}?`
      ask(`Install ${name}`, body, 'Configure', false, run)
    } else {
      ask(`Install ${name}`, `Download and configure ${name} (${size}) on ${host(url)}?`, 'Install', false, run)
    }
  }

  function uninstallModel({ id, name }: CatalogModel) {
    const url = worker.value
    if (!url) return
    const body = `This deletes its files from ${host(url)} and takes it out of the catalog.`
    ask(`Uninstall ${name}`, body, 'Uninstall', true, () =>
      change(url, id, 'Uninstalling', `Uninstalled ${name}`, () =>
        client.call(modelPath(id) + on(url), { method: 'DELETE' })
      )
    )
  }

  /** Deletes a file or folder that no model needs. The worker checks that again before it does. */
  function deleteFiles({ path, bytes: size }: StorageEntry, files: number, why: string) {
    const url = worker.value
    if (!url || !path) return
    const title = `Delete ${files === 1 ? 'this file' : `these ${plural(files, 'file')}`}?`
    const body = `${shownPath(path)}\n${why} This frees ${bytes(size)} on ${host(url)} and cannot be undone.`
    ask(title, body, 'Delete', true, async () => {
      try {
        await client.call(`${CALL}/worker/storage${on(url)}`, { method: 'DELETE', body: { path, bytes: size } })
        note(`Deleted ${shownPath(path)}`)
      } catch (error) {
        note(messageOf(error), true)
      }
      await readStorage()
    })
  }

  const enginePath = (id: string) => `/engines/${encodeURIComponent(id)}`

  function changeEngine({ id, label, action }: Engine) {
    const url = worker.value
    if (!url || !action) return
    const verb = action === 'update' ? 'Update' : 'Install'
    ask(`${verb} ${label}`, `${verb} ${label} on ${host(url)}?`, verb, false, () =>
      transfers.start(url, label, `${enginePath(id)}/${action}`)
    )
  }

  async function checkEngine({ id }: Engine) {
    const url = worker.value
    if (!url || !ready.value) return
    try {
      const path = `${CALL}/worker${enginePath(id)}/release-check${on(url)}`
      const reply = await client.call<{ note: string }>(path, { method: 'POST' })
      note(reply.note)
      if (worker.value === url) await readEngines()
    } catch (error) {
      note(messageOf(error), true)
    }
  }

  function uninstallEngine({ id, label }: Engine) {
    const url = worker.value
    if (!url) return
    const body = `This deletes it from ${host(url)}. Models that need it stop working until it is installed again.`
    ask(`Uninstall ${label}`, body, 'Uninstall', true, async () => {
      note(`Uninstalling ${label}…`)
      try {
        await client.call(`${CALL}/worker${enginePath(id)}${on(url)}`, { method: 'DELETE' })
        note(`Uninstalled ${label}`)
        await readEngines()
      } catch (error) {
        note(messageOf(error), true)
      }
    })
  }

  function clearLogs(done: () => unknown) {
    question.value = {
      title: 'Clear the logs',
      body: `This empties the list here and the log files ${client.kind === 'master' ? 'on every connected worker' : 'of this worker'}, with the recorded requests and replies. It cannot be undone.`,
      action: 'Clear logs',
      danger: true,
      worker: null,
      run: async () => {
        try {
          await client.call(`${CALL}/logs/clear`, { method: 'POST' })
          note('Logs cleared')
        } catch (error) {
          note(messageOf(error), true)
        }
        await done()
      },
    }
  }

  /** Trouble that lasts until something changes, so it is part of the page and not a toast. */
  const notice = computed(() => {
    const again = 'Trying again every two seconds.'
    if (readError.value) {
      return { text: readError.value, more: lastRead.value ? `Showing what was read at ${lastRead.value}.` : again }
    }
    if (!data.value || !worker.value) return null
    const current = data.value.workers.find(({ url }) => url === worker.value)
    if (!current) {
      const more = 'Waiting for it. You can also choose another worker in the sidebar.'
      return { text: `${host(worker.value)} has not registered with this master.`, more }
    }
    if (!current.online) {
      const more = `Last contact ${ago(current.silent_ms)} ago. This page picks up again when it returns.`
      return { text: `${host(worker.value)} is not answering.`, more }
    }
    const problem = data.value.server.worker_error
    return problem ? { text: problem, more: again } : null
  })

  useInterval(() => {
    if (wants.state) void refreshState()
  }, 2000)
  useInterval(() => {
    for (const url of transfers.jobs.keys()) {
      if (data.value?.workers.some((entry) => entry.url === url)) void transfers.poll(url)
    }
  }, 600)
  void refreshState()
  onBeforeUnmount(() => {
    clearTimeout(toastTimer)
    for (const controller of reads.values()) controller.abort()
  })

  return reactive({
    data,
    worker,
    ready,
    busy,
    readError,
    lastRead,
    engines,
    storage,
    toast,
    question,
    notice,
    wants,
    jobs: transfers.jobs,
    changeOf: (id: string, url = worker.value) => changes.get(key(url, id)),
    failureOf: (id: string, url = worker.value) => failures.get(key(url, id)),
    answer,
    chooseWorker,
    refreshState,
    refreshAll,
    readEngines,
    readStorage,
    setLoaded,
    installModel,
    uninstallModel,
    deleteFiles,
    changeEngine,
    checkEngine,
    uninstallEngine,
    clearLogs,
    cancelTransfer: transfers.cancel,
  })
}

export type Dashboard = ReturnType<typeof createDashboard>
export const dashboardKey: InjectionKey<Dashboard> = Symbol('dashboard')
export const useDashboard = (): Dashboard => inject(dashboardKey)!
