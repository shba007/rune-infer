<script lang="ts">
  import { mount, onMount, unmount } from 'svelte';
  import { api } from './api';
  import { management } from './management';
  import type { View } from './management-types';
  import { address, go, place } from './place';
  import { ago, host } from './types';
  import Activity from './Activity.svelte';
  import Engines from './Engines.svelte';
  import Logs from './Logs.svelte';
  import Models from './Models.svelte';
  import Monitor from './Monitor.svelte';
  import Storage from './Storage.svelte';
  import Transfers from './Transfers.svelte';
  import Workers from './Workers.svelte';
  import styles from './app.css?inline';

  let tab = $state('overview');
  let controls: ReturnType<typeof management>;
  let view = $state.raw<View>({ data: null, worker: null, readError: '', lastRead: '', engines: [], enginesLoaded: false, enginesError: '', ready: false, busy: false, changes: {}, failures: {}, fleet: { changes: {}, failures: {} }, jobs: [], storage: { entries: [], skipped: 0, loaded: false, reading: false, error: '' } });
  let item = $state<string>();
  let models: Models;
  let logs: Logs;
  let storage: Storage;
  let menu = $state(false);
  /** Trouble that lasts until something changes, so it is part of the page and not a toast. */
  const notice = $derived.by(() => {
    const { data, worker, readError, lastRead } = view;
    if (readError) return { text: readError, more: lastRead ? `Showing what was read at ${lastRead}.` : 'Trying again every two seconds.' };
    if (!data || !worker) return null;
    const current = data.workers.find(item => item.url === worker);
    if (!current) return { text: `${host(worker)} has not registered with this master.`, more: 'Waiting for it. You can also choose another worker in the sidebar.' };
    if (!current.online) return { text: `${host(worker)} is not answering.`, more: `Last contact ${ago(current.silent_ms)} ago. This page picks up again when it returns.` };
    return data.server.worker_error ? { text: data.server.worker_error, more: 'Trying again every two seconds.' } : null;
  });
  const tabs = [
    { id: 'overview', name: 'Monitor', icon: 'M3 13h4v7H3zM10 4h4v16h-4zM17 9h4v11h-4z' },
    { id: 'activity', name: 'API activity', icon: 'M8.600 5 2 12l6.600 7 2.200-2.100L6.200 12l4.600-4.900zM15.400 5l-2.200 2.100 4.600 4.900-4.600 4.900 2.200 2.100L22 12z' },
    { id: 'catalog', name: 'Models', icon: 'M12 2 3.500 6.800 12 11.600l8.500-4.800zM3 8.700v8.800l8 4.500v-8.800zM21 8.700l-8 4.500V22l8-4.500z' },
    { id: 'workers', name: 'Workers', icon: 'M3 4h18v7H3zM6 6.500v2h2v-2zM3 13h18v7H3zM6 15.500v2h2v-2z' },
    { id: 'engines', name: 'Engines', icon: 'M14 2 4 14h7l-1 8 10-12h-7z' },
    { id: 'storage', name: 'Storage', icon: 'M12 2c5 0 9 1.300 9 3s-4 3-9 3-9-1.300-9-3 4-3 9-3zM3 7.500C4.800 9.100 8.200 10 12 10s7.200-.9 9-2.500V12c0 1.700-4 3-9 3s-9-1.300-9-3zM3 14.500c1.800 1.600 5.200 2.500 9 2.500s7.200-.9 9-2.500V19c0 1.700-4 3-9 3s-9-1.300-9-3z' },
    { id: 'logs', name: 'Logs', icon: 'M4 5h16v3H4zM4 10.500h16v3H4zM4 16h10v3H4z' },
  ];
  const shortcuts = [
    { name: 'Go to', keys: [['o', 'Monitor'], ['a', 'API activity'], ['m', 'Models'], ['w', 'Workers'], ['e', 'Engines'], ['d', 'Storage'], ['l', 'Logs']] },
    { name: 'Models', keys: [['↑ ↓', 'Move through the list'], ['i', 'Install the chosen model'], ['b', 'Benchmarks'], ['s', 'Sort by the next column'], ['g', 'Next ability'], ['z', 'Next size'], ['r', 'Refresh']] },
    { name: 'Logs', keys: [['w', 'Only warnings and errors'], ['f', 'Follow'], ['c', 'Clear']] },
  ];

  // Speech input and a slip of the hand press single keys too, so they can be turned off.
  let letters = $state(remembered());
  function remembered() {
    try { return localStorage.getItem('rune_shortcuts') !== 'off'; } catch { return true; }
  }
  function toggleLetters() {
    letters = !letters;
    try { localStorage.setItem('rune_shortcuts', letters ? 'on' : 'off'); } catch { /* Lasts until the page is closed. */ }
  }
  $effect(() => { document.title = `${tabs.find(entry => entry.id === tab)?.name} · Rune Infer`; });

  let help: HTMLDialogElement;
  function select(next: string) {
    tab = next;
    menu = false;
  }

  // Runs before the dashboard shortcuts, so Escape closes the drawer first.
  function closeMenu(event: KeyboardEvent) {
    if (!menu || event.key !== 'Escape') return;
    event.stopPropagation();
    menu = false;
  }

  function follow() {
    const at = place();
    item = at.item;
    controls.show(at.tab);
  }

  onMount(() => {
    controls = management(select, next => { view = next; }, { catalog: event => models.press(event), logs: event => logs.press(event), storage: event => storage.press(event) }, () => letters);
    follow();
    window.addEventListener('hashchange', follow);
    return () => {
      window.removeEventListener('hashchange', follow);
      controls.destroy();
    };
  });

  // Keep Tailwind's reset and trace styles isolated from the management tables.
  function activity(node: HTMLElement) {
    const root = node.attachShadow({ mode: 'open' });
    const style = document.createElement('style');
    style.textContent = styles;
    root.append(style);
    if (import.meta.env.PROD) {
      const components = document.createElement('link');
      components.rel = 'stylesheet';
      components.href = '/dashboard/activity.css';
      root.append(components);
    }
    const panel = mount(Activity, { target: root });
    return { destroy() { void unmount(panel); } };
  }

  async function signOut() {
    try {
      await api('/session', { method: 'DELETE' });
      location.reload();
    } catch (error) {
      window.alert('Could not confirm sign-out. ' + error);
    }
  }
</script>

<svelte:window onkeydowncapture={closeMenu} />

<div class="shell">
  <div class="topbar">
    <div class="brand">Rune Infer</div>
    <button id="btn-menu" aria-expanded={menu} aria-controls="sidebar" onclick={() => menu = !menu}>Menu</button>
  </div>
  {#if menu}<button class="scrim" aria-label="Close menu" onclick={() => menu = false}></button>{/if}
  <aside class="sidebar" class:open={menu} id="sidebar">
    <div class="brand">Rune Infer <span class="dim text-[12px] font-normal tracking-normal" id="hdr-version"></span></div>
    <nav id="nav-tabs" aria-label="Dashboard">
      {#each tabs as item (item.id)}
        <a href={address(item.id)} data-tab={item.id} class:active={tab === item.id} aria-current={tab === item.id ? 'page' : undefined} onclick={() => { menu = false; scrollTo(0, 0); }}>
          <svg viewBox="0 0 24 24" class="glyph" aria-hidden="true"><path d={item.icon} /></svg>{item.name}
        </a>
      {/each}
    </nav>
    <div class="sidebar-foot">
      <label class="dim px-2.5 text-[12px]" for="worker-select">Worker</label>
      <select id="worker-select"></select>
      <div class="flex justify-between px-2.5 pt-1 text-[12px]">
        <button id="btn-help" class="link" onclick={() => { menu = false; help.showModal(); }}>Shortcuts</button>
        <button id="btn-signout" class="link" onclick={signOut}>Sign out</button>
      </div>
    </div>
  </aside>
  <div class="content">
  {#if notice && tab !== 'activity'}<div class="notice"><strong class="font-semibold" role="status">{notice.text}</strong> <span>{notice.more}</span></div>{/if}
  <Transfers jobs={view.jobs} workers={view.data?.workers.map(item => item.url) ?? []} oncancel={worker => controls.cancelTransfer(worker)} />
  <main id="view-overview" class="tab-view" class:hidden={tab !== 'overview'}>
    <Monitor snapshot={view.data} worker={view.worker} lost={!!view.readError} visible={tab === 'overview'} />
  </main>

  {#if tab === 'activity'}<div id="view-activity" use:activity></div>{/if}

  <main id="view-catalog" class="tab-view" class:hidden={tab !== 'catalog'}>
    <Models bind:this={models} {view} item={tab === 'catalog' ? item : undefined} visible={tab === 'catalog'}
      onload={model => controls.toggleModel(model)} oninstall={model => controls.installModel(model)} onuninstall={model => controls.uninstallModel(model)}
      onrefresh={() => controls.refreshAll()} onnote={text => controls.setNote(text)} />
  </main>

  <main id="view-workers" class="tab-view" class:hidden={tab !== 'workers'}>
    <Workers {view} onshow={url => { controls.focusWorker(url); go('overview'); }} onload={(worker, id, load) => controls.setLoaded(worker, id, load)} />
  </main>

  <main id="view-engines" class="tab-view" class:hidden={tab !== 'engines'}>
    <Engines engines={view.engines} worker={view.worker} loaded={view.enginesLoaded} error={view.enginesError} ready={view.ready} busy={view.busy}
      onrefresh={() => controls.fetchEngines()} onchange={engine => controls.changeEngine(engine)} oncheck={engine => controls.checkEngine(engine)} onremove={engine => controls.uninstallEngine(engine)} />
  </main>

  <main id="view-storage" class="tab-view" class:hidden={tab !== 'storage'}>
    <Storage bind:this={storage} {view} onscan={() => controls.fetchStorage()} ondelete={(entry, files, why) => controls.cleanUp(entry, files, why)} />
  </main>

  <main id="view-logs" class="tab-view" class:hidden={tab !== 'logs'}>
    <Logs bind:this={logs} {view} visible={tab === 'logs'} onclear={() => controls.clearLogs()} />
  </main>
  </div>
</div>

<div class="toast">
  <span id="status-note" role="status"></span>
</div>

<dialog class="modal" id="confirm-modal" aria-labelledby="confirm-title" aria-describedby="confirm-body">
  <h2 id="confirm-title">Confirm action</h2>
  <p id="confirm-body" class="dim whitespace-pre-line"></p>
  <div class="mt-1 flex justify-end gap-2">
    <button id="confirm-cancel">Cancel</button>
    <button id="confirm-ok" class="primary">Confirm</button>
  </div>
</dialog>

<dialog class="modal max-w-[min(620px,calc(100vw-32px))]!" id="help-modal" aria-labelledby="help-title" bind:this={help}>
  <div class="flex flex-wrap items-center justify-between gap-3">
    <h2 id="help-title">Shortcuts</h2>
    <button class="switch" role="switch" aria-checked={letters} onclick={toggleLetters}>Single keys <i></i></button>
  </div>
  <p class="dim">{letters ? 'They work while no field has the keyboard. ? opens this list.' : 'Single keys do nothing now. The arrow keys and Escape still work.'}</p>
  <div class="grid gap-6 sm:grid-cols-3">
    {#each shortcuts as group}
      <div><p class="dim mb-2.5">{group.name}</p>
        <div class="keyboard">{#each group.keys as [key, does]}<kbd class={letters || key === '↑ ↓' ? '' : 'line-through dim'}>{key}</kbd><span>{does}</span>{/each}</div>
      </div>
    {/each}
  </div>
  <form method="dialog" class="flex justify-end"><button class="primary">Close</button></form>
</dialog>
