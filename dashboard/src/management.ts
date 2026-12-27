import { api } from './api';

import { go } from './place';
import { bytes, host, shown } from './types';
import type { CatalogModel, Engine, Progress, Snapshot, StorageEntry, Transfer, View } from './management-types';

function element<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing dashboard element #${id}`);
  return node as T;
}

function message(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}


export function management(select: (tab: string) => void, publish: (view: View) => void, press: Record<string, (event: KeyboardEvent) => void>, letters: () => boolean) {
  const state = {
    tab: 'overview',
    focusedWorker: null as string | null,
    data: null as Snapshot | null,
    engines: [] as Engine[],
    storageEntries: [] as StorageEntry[],
    storageSkipped: 0,
    enginesLoaded: false,
    storageLoaded: false,
    enginesError: '',
    storageError: '',
    pendingConfirm: null as { run: () => Promise<void>; worker: string | null } | null,
  };
  const transfers = new Map<string, Transfer>();
  const starting = new Set<string>();
  const checking = new Set<string>();
  const discovered = new Set<string>();
  const busy = (worker: string) => starting.has(worker) || transfers.has(worker);
  let destroyed = false;

  // Supersede only reads. Mutations and their transfers keep their original target.
  const reads = new Map<string, AbortController>();
  let verified = false;
  let initial = true;
  // A reload keeps the worker chosen in this browser tab.
  const chosen = 'rune_worker';
  // When the last state read succeeded, and whether the latest one failed.
  let lastRead = '';
  let readError = '';
  // Loads, unloads and removals still running, and why the last one failed, by worker and model.
  const changing = new Map<string, { doing: string; since: number }>();
  const failures = new Map<string, string>();
  const changeKey = (worker: string | null, id: string) => `${worker} ${id}`;
  function beginRead(resource: string) {
    reads.get(resource)?.abort();
    const controller = new AbortController();
    reads.set(resource, controller);
    return controller.signal;
  }

  function resetSelection(worker: string | null) {
    for (const controller of reads.values()) controller.abort();
    reads.clear();
    closeConfirm();
    verified = false;
    state.focusedWorker = worker;
    state.engines = [];
    state.storageEntries = [];
    state.storageSkipped = 0;
    state.enginesLoaded = state.storageLoaded = false;
    state.enginesError = state.storageError = '';
  }

  function focusWorker(worker: string) {
    resetSelection(worker || null);
    sessionStorage.setItem(chosen, worker);
    setNote('');
    initial = false;
    if (state.data) {
      state.data = { ...state.data, models: [] };
    }
    render();
    void refreshState();
  }

  function workerQuery(worker: string) {
    return '?worker=' + encodeURIComponent(worker);
  }

  /** Follows the address to a tab. */
  function show(tab: string) {
    const from = state.tab;
    if (tab === from) return;
    state.tab = tab;
    select(tab);
    if (from === 'activity' && !reads.has('state')) void refreshState();
    if (tab === 'engines') fetchEngines();
    if (tab === 'storage') fetchStorage();
    render();
  }

  let noteTimer: ReturnType<typeof setTimeout> | undefined;
  function setNote(msg: string, isError = false) {
    clearTimeout(noteTimer);
    const node = element('status-note');
    node.textContent = msg;
    node.className = `${msg ? 'shown' : ''} ${isError ? 'err' : ''}`;
    if (msg) noteTimer = setTimeout(() => setNote(''), isError ? 15_000 : 5000);
  }

  /** Asks first. With a worker, only while that worker is still the verified choice. */
  function ask(worker: string | null, title: string, body: string, action: string, danger: boolean, run: () => Promise<void>) {
    state.pendingConfirm = { run, worker };
    element('confirm-title').textContent = title;
    element('confirm-body').textContent = body;
    const ok = element('confirm-ok');
    ok.textContent = action;
    ok.className = danger ? 'danger' : 'primary';
    element<HTMLDialogElement>('confirm-modal').showModal();
    // Enter must not destroy anything by habit.
    element(danger ? 'confirm-cancel' : 'confirm-ok').focus();
  }

  function askConfirm(title: string, body: string, action: string, danger: boolean, run: () => Promise<void>) {
    if (state.focusedWorker && verified) ask(state.focusedWorker, title, body, action, danger, run);
  }

  const closeConfirm = () => element<HTMLDialogElement>('confirm-modal').close();

  /** A question about a worker that stopped answering can no longer be acted on. */
  function dropConfirm() {
    if (state.pendingConfirm?.worker) closeConfirm();
  }

  // Also runs when the browser closes the dialog itself, on Escape.
  const confirmClosed = () => { state.pendingConfirm = null; };

  /** Bytes per second over the last ten seconds. */
  const readings = new Map<string, [at: number, bytes: number][]>();
  function rate(worker: string, { id, received, downloaded }: Progress) {
    const got = received ?? downloaded;
    if (got == null) return undefined;
    const key = `${worker} ${id}`;
    const now = performance.now();
    let seen = readings.get(key) ?? [];
    // The next file starts at zero.
    if (seen.length && got < seen[seen.length - 1][1]) seen = [];
    seen = [...seen.filter(([at]) => now - at < 10_000), [now, got]];
    readings.set(key, seen);
    const [at, first] = seen[0];
    return now - at > 1500 ? (got - first) * 1000 / (now - at) : undefined;
  }

  let workerOptions = '';
  function render() {
    const d = state.data;
    const here = <T,>(all: Map<string, T>) => {
      const prefix = changeKey(state.focusedWorker, '');
      return Object.fromEntries([...all].filter(([key]) => key.startsWith(prefix)).map(([key, value]) => [key.slice(prefix.length), value]));
    };
    publish({
      changes: here(changing), failures: here(failures),
      fleet: { changes: Object.fromEntries(changing), failures: Object.fromEntries(failures) },
      jobs: [...transfers.values()].map(job => ({ ...job })),
      storage: { entries: state.storageEntries, skipped: state.storageSkipped, loaded: state.storageLoaded, reading: reads.has('storage'), error: state.storageError },
      data: d, worker: state.focusedWorker, readError, lastRead,
      engines: state.engines, enginesLoaded: state.enginesLoaded, enginesError: state.enginesError,
      ready: verified, busy: !!state.focusedWorker && busy(state.focusedWorker),
    });
    if (!d) return;
    element('hdr-version').textContent = `v${d.server.version}`;

    const select = element<HTMLSelectElement>('worker-select');
    const options = JSON.stringify([!!state.focusedWorker, state.focusedWorker, d.workers.map(w => [w.url, w.online])]);
    if (options !== workerOptions) {
      workerOptions = options;
      select.replaceChildren();
      if (!state.focusedWorker) {
        select.appendChild(new Option(d.workers.length ? 'Select a worker' : 'No workers', ''));
      }
      d.workers.forEach(w => select.appendChild(new Option(host(w.url) + (w.online ? '' : ' (offline)'), w.url)));
      if (state.focusedWorker && !d.workers.some(w => w.url === state.focusedWorker)) {
        select.appendChild(new Option(`${host(state.focusedWorker)} (not registered)`, state.focusedWorker));
      }
    }
    select.value = state.focusedWorker || '';
  }

  async function refreshState(force = false) {
    if (!force && reads.has('state')) return false;
    const wasVerified = verified;
    const signal = beginRead('state');
    const worker = state.focusedWorker;
    try {
      const saved = initial ? sessionStorage.getItem(chosen) : null;
      const query = initial ? (saved ? workerQuery(saved) : '') : workerQuery(worker || '') + (force ? '&refresh=true' : '');
      const data = await api<Snapshot>('/v1/dashboard/state' + query, { signal });
      if (signal.aborted) return false;
      if (saved && !data.server.focused_worker) {
        // That worker is gone for good, so the next read picks one.
        sessionStorage.removeItem(chosen);
        return false;
      }
      const target = initial ? data.server.focused_worker : worker;
      initial = false;
      const matches = target && data.server.focused_worker === target
        && data.workers.some(w => w.url === target);
      // A worker that left stays chosen, so the page resumes when it returns.
      state.focusedWorker = target;
      verified = !!matches && !data.server.worker_error;
      if (!verified) dropConfirm();
      readError = '';
      lastRead = new Date().toLocaleTimeString();
      state.data = data;
      for (const url of discovered) {
        if (!data.workers.some(w => w.url === url)) discovered.delete(url);
      }
      for (const { url, online } of data.workers) {
        if (!online) continue;
        if (!discovered.has(url) || (force && url === target)) void pollTransfer(url);
      }
      render();
      if (verified && !wasVerified && !force) {
        void fetchEngines();
        if (state.tab === 'storage') void fetchStorage();
      }
      return verified;
    } catch (e) {
      if (signal.aborted) return false;
      verified = false;
      readError = message(e);
      dropConfirm();
      render();
      return false;
    } finally {
      if (!signal.aborted) reads.delete('state');
    }
  }

  async function fetchEngines() {
    const worker = state.focusedWorker;
    if (!worker || !verified || reads.has('engines')) return;
    const signal = beginRead('engines');
    state.enginesError = '';
    try {
      const data = await api<{ engines: Engine[] }>('/v1/dashboard/worker/engines' + workerQuery(worker), { signal });
      if (signal.aborted) return;
      state.engines = data.engines || [];
      state.enginesLoaded = true;
      render();
    } catch (e) {
      if (signal.aborted) return;
      state.enginesError = message(e);
      render();
    } finally {
      if (!signal.aborted) reads.delete('engines');
    }
  }

  async function fetchStorage() {
    const worker = state.focusedWorker;
    if (!worker || !verified || reads.has('storage')) return;
    const signal = beginRead('storage');
    state.storageError = '';
    render();
    try {
      const data = await api<{ entries: StorageEntry[]; skipped: number }>('/v1/dashboard/worker/storage' + workerQuery(worker), { signal });
      if (signal.aborted) return;
      state.storageEntries = data.entries || [];
      state.storageSkipped = data.skipped || 0;
      state.storageLoaded = true;
    } catch (e) {
      if (signal.aborted) return;
      state.storageError = message(e);
    } finally {
      if (!signal.aborted) {
        reads.delete('storage');
        render();
      }
    }
  }

  /** Runs a change of one model, which counts as under way until the worker says it is done. */
  async function change(worker: string, id: string, doing: string, run: () => Promise<{ note?: string }>) {
    const key = changeKey(worker, id);
    if (changing.has(key)) return;
    failures.delete(key);
    changing.set(key, { doing, since: Date.now() });
    render();
    try {
      const { note } = await run();
      setNote(note || 'Updated');
    } catch (e) {
      failures.set(key, message(e));
      setNote(`${id}: ${message(e)}`, true);
    }
    // The fresh state replaces "Loading" in one step, without "Installed" in between.
    await refreshAll();
    changing.delete(key);
    if (!destroyed) render();
  }

  async function toggleModel(model: CatalogModel) {
    if (state.focusedWorker && verified) await setLoaded(state.focusedWorker, model.id, !model.resident);
  }

  const setLoaded = (worker: string, id: string, load: boolean) => change(worker, id, load ? 'Loading' : 'Unloading',
    () => api(`/v1/dashboard/worker/models/${encodeURIComponent(id)}/${load ? 'load' : 'unload'}${workerQuery(worker)}`, { method: 'POST' }));

  /** Deletes a file or folder that no model needs. The worker checks that again before it does. */
  function cleanUp({ path, bytes: size }: StorageEntry, files: number, why: string) {
    const worker = state.focusedWorker;
    if (!worker || !path) return;
    askConfirm(`Delete ${files === 1 ? 'this file' : `these ${files} files`}?`,
      `${shown(path)}\n${why} This frees ${bytes(size)} on ${host(worker)} and cannot be undone.`, 'Delete', true, async () => {
        try {
          await api('/v1/dashboard/worker/storage' + workerQuery(worker), { method: 'DELETE', body: JSON.stringify({ path, bytes: size }) });
          setNote(`Deleted ${shown(path)}`);
        } catch (e) { setNote(message(e), true); }
        await fetchStorage();
      });
  }

  function installModel({ name, candidate, download_bytes }: CatalogModel) {
    const worker = state.focusedWorker;
    if (!worker || !candidate) return;
    const local = candidate.local_files?.length;
    askConfirm(`Install ${name}`,
      local ? `Requires ${candidate.local_files!.join(', ')} in the worker model directory. Verify and configure on ${host(worker)}?`
        : `Download and configure ${name} (${bytes(download_bytes)}) on ${host(worker)}?`,
      local ? 'Configure' : 'Install', false,
      () => startTransfer(worker, candidate.name, '/models/install', { id: candidate.id, revision: candidate.revision, manifest: candidate.manifest }));
  }

  const clearLogs = () => ask(null, 'Clear the log', 'This empties the list for everyone using this master. It cannot be undone.', 'Clear log', true, async () => {
    try {
      await api('/v1/dashboard/logs/clear', { method: 'POST' });
      await refreshState(true);
    } catch (e) { setNote(message(e), true); }
  });

  function uninstallModel({ id, name }: CatalogModel) {
    const worker = state.focusedWorker;
    if (worker) askConfirm(`Uninstall ${name}`, `This deletes its files from ${host(worker)} and takes it out of the catalog.`, 'Uninstall', true,
      () => change(worker, id, 'Uninstalling', () => api(`/v1/dashboard/worker/models/${encodeURIComponent(id)}${workerQuery(worker)}`, { method: 'DELETE' })));
  }

  async function engineAction(worker: string, name: string, action: string, label: string) {
    const path = '/engines/' + encodeURIComponent(name) + '/' + encodeURIComponent(action);
    if (action !== 'release-check') {
      await startTransfer(worker, label, path);
      return;
    }
    try {
      const res = await api<{note: string}>('/v1/dashboard/worker' + path + workerQuery(worker), {method: 'POST'});
      setNote(res.note);
      if (state.focusedWorker === worker) await fetchEngines();
    } catch (e) { setNote(message(e), true); }
  }

  async function removeEngine(worker: string, name: string, label: string) {
    setNote(`Uninstalling ${label}…`);
    try {
      const res = await api<{ note?: string }>(`/v1/dashboard/worker/engines/${encodeURIComponent(name)}${workerQuery(worker)}`, { method: 'DELETE' });
      setNote(res.note || `Uninstalled ${label}`);
      await fetchEngines();
    } catch (e) { setNote(message(e), true); }
  }

  function changeEngine({ id, label, action }: Engine) {
    const worker = state.focusedWorker;
    if (!worker || !action) return;
    const verb = action === 'update' ? 'Update' : 'Install';
    askConfirm(`${verb} ${label}`, `${verb} ${label} on ${host(worker)}?`, verb, false, () => engineAction(worker, id, action, label));
  }

  async function checkEngine({ id, label }: Engine) {
    if (state.focusedWorker && verified) await engineAction(state.focusedWorker, id, 'release-check', label);
  }

  function uninstallEngine({ id, label }: Engine) {
    const worker = state.focusedWorker;
    if (worker) askConfirm(`Uninstall ${label}`, `This deletes it from ${host(worker)}. Models that need it stop working until it is installed again.`, 'Uninstall', true, () => removeEngine(worker, id, label));
  }

  function isTransferActive(status: Progress) {
    const p = status?.phase || status?.status;
    return p === 'preparing' || p === 'downloading' || p === 'engine' || p === 'running';
  }

  async function startTransfer(worker: string, label: string, path: string, body?: object) {
    if (busy(worker) || worker !== state.focusedWorker || !verified) return;
    starting.add(worker);
    setNote('Starting ' + label + ' on ' + worker);
    render();
    try {
      const res = await api<{ status: Progress }>('/v1/dashboard/worker' + path + workerQuery(worker), {
        method: 'POST', body: body && JSON.stringify(body),
      });
      if (!res.status?.id) throw new Error('Worker did not return a transfer ID. Check worker version and status before retrying.');
      if (isTransferActive(res.status)) {
        transfers.set(worker, { worker, label, status: res.status });
        setNote('Started ' + label);
      } else await finishTransfer(worker, label, res.status);
    } catch (e) {
      setNote(message(e), true);
      discovered.delete(worker);
    } finally {
      starting.delete(worker);
      if (!destroyed) render();
    }
  }

  async function finishTransfer(worker: string, label: string, status: Progress) {
    const phase = status.phase || status.status;
    const ending = phase === 'failed' ? `failed: ${status.error || status.message || 'no reason given'}` : phase === 'cancelled' ? 'was cancelled' : 'is done';
    setNote(`${label} on ${host(worker)} ${ending}`, phase === 'failed');
    if (worker === state.focusedWorker) await refreshAll();
  }

  const transferPath = '/v1/dashboard/worker/transfers';
  async function cancelTransfer(worker: string) {
    const job = transfers.get(worker);
    const id = job?.status.id;
    if (!id || job.cancelling) return;
    job.cancelling = true;
    render();
    try {
      await api(transferPath + '/' + encodeURIComponent(id) + workerQuery(worker), { method: 'DELETE' });
    } catch (e) {
      job.cancelling = false;
      setNote(message(e), true);
    }
    if (!destroyed) void pollTransfer(worker);
  }

  async function pollTransfer(worker: string) {
    if (destroyed || checking.has(worker) || starting.has(worker)) return;
    checking.add(worker);
    const prior = transfers.get(worker);
    try {
      const snapshot = await api<{model: Progress; engine: Progress | null}>(transferPath + workerQuery(worker));
      if (destroyed || starting.has(worker) || prior !== transfers.get(worker)) return;
      discovered.add(worker);
      const jobs = [snapshot.model, snapshot.engine].filter((s): s is Progress => !!s?.id);
      const active = jobs.find(isTransferActive);
      if (active && active.id === prior?.status.id && prior) {
        prior.status = active;
        prior.rate = rate(worker, active);
        prior.error = undefined;
        render();
        return;
      }
      if (!active && !prior) return;
      transfers.delete(worker);
      if (prior) readings.delete(`${worker} ${prior.status.id}`);
      if (active) {
        const label = active.model || [active.name, active.operation].join(' ');
        transfers.set(worker, {worker, label, status: active});
      }
      render();
      if (prior) {
        const last = jobs.find(s => s.id === prior.status.id);
        if (last) await finishTransfer(worker, prior.label, last);
        else setNote('Transfer replaced or no longer available on ' + worker, true);
      }
    } catch (e) {
      if (destroyed) return;
      if (prior) {
        prior.error = message(e);
        render();
      } else {
        setNote('Cannot check transfers on ' + worker + ' · ' + message(e), true);
      }
    } finally {
      checking.delete(worker);
    }
  }

  async function refreshAll() {
    if (!await refreshState(true)) return;
    if (state.tab === 'storage') void fetchStorage();
    await fetchEngines();
  }
  element<HTMLSelectElement>('worker-select').addEventListener('change', e => {
    focusWorker((e.currentTarget as HTMLSelectElement).value);
  });
  element('confirm-modal').addEventListener('close', confirmClosed);
  element('confirm-cancel').addEventListener('click', closeConfirm);
  element('confirm-ok').addEventListener('click', async () => {
    const pending = state.pendingConfirm;
    closeConfirm();
    if (pending && (!pending.worker || (verified && pending.worker === state.focusedWorker))) await pending.run();
  });

  function keydown(e: KeyboardEvent) {
    const activeTag = (e.composedPath()[0] as HTMLElement)?.tagName;
    if (activeTag === 'INPUT' || activeTag === 'SELECT' || activeTag === 'TEXTAREA') return;
    // Chords belong to the browser: Ctrl+D bookmarks, it does not open Disk Usage.
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    // An open dialog has the keyboard, and closes itself on Escape.
    if (document.querySelector('dialog[open]')) return;
    if (e.key.length === 1 && !letters()) return;
    if (e.key === '?') element('btn-help').click();
    else if (e.key === 'o') go('overview');
    else if (e.key === 'a') go('activity');
    else if (e.key === 'w') {
      if (state.tab === 'logs') press.logs(e);
      else go('workers');
    }
    else if (e.key === 'm') go('catalog');
    else if (e.key === 'e') go('engines');
    else if (e.key === 'd') go('storage');
    else if (e.key === 'l') go('logs');
    else if (state.tab in press) press[state.tab](e);
    else if (e.key === 'r' && state.tab === 'engines') fetchEngines();
  }
  document.addEventListener('keydown', keydown);
  function pollVisible() {
    if (!document.hidden && state.tab !== 'activity') void refreshState();
  }
  document.addEventListener('visibilitychange', pollVisible);
  pollVisible();
  const inventory = setInterval(pollVisible, 2000);
  const transfer = setInterval(() => {
    if (!document.hidden) {
      for (const worker of transfers.keys()) {
        if (state.data?.workers.some(w => w.url === worker)) void pollTransfer(worker);
      }
    }
  }, 600);
  return {
    show, focusWorker, refreshAll, setNote, toggleModel, setLoaded, cancelTransfer, fetchStorage, cleanUp, installModel, uninstallModel, clearLogs, fetchEngines, changeEngine, checkEngine, uninstallEngine,
    destroy() {
      destroyed = true;
      document.removeEventListener('keydown', keydown);
      document.removeEventListener('visibilitychange', pollVisible);
      for (const controller of reads.values()) controller.abort();
      clearInterval(inventory);
      clearInterval(transfer);
      clearTimeout(noteTimer);
    },
  };
}
