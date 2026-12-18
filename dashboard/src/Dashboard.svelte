<script lang="ts">
  import { mount, onMount, unmount } from 'svelte';
  import { api } from './api';
  import { management } from './management';
  import Activity from './Activity.svelte';
  import styles from './app.css?inline';

  let tab = $state('overview');
  let controls: ReturnType<typeof management>;

  function select(next: string) {
    if (next !== 'activity' && location.hash) history.replaceState(null, '', location.pathname);
    tab = next;
  }

  function syncActivity() {
    if (/^#(activity|request-trace\/\d+)$/.test(location.hash)) controls.switchTab('activity');
  }

  onMount(() => {
    controls = management(select);
    syncActivity();
    window.addEventListener('hashchange', syncActivity);
    return () => {
      window.removeEventListener('hashchange', syncActivity);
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

<div class="mx-auto flex min-h-screen max-w-[1520px] flex-col gap-3 px-4 py-3">
  <header>
    <div>
      <div class="flex items-center gap-2.5 text-[15px] font-semibold">
        <span>Rune Infer</span>
        <span class="badge accent" id="hdr-version">v—</span>
        <span class="badge" id="hdr-mode">Master Dashboard</span>
      </div>
      <div class="hdr-meta" id="hdr-meta">Connecting…</div>
    </div>
    <nav id="nav-tabs">
      <button data-tab="overview" class:active={tab === 'overview'} onclick={() => controls.switchTab('overview')}>Overview <span class="kbd">o</span></button>
      <button data-tab="activity" class:active={tab === 'activity'} onclick={() => controls.switchTab('activity')}>API activity</button>
      <button data-tab="workers" class:active={tab === 'workers'} onclick={() => controls.switchTab('workers')}>Workers <span class="kbd">w</span></button>
      <button data-tab="catalog" class:active={tab === 'catalog'} onclick={() => controls.switchTab('catalog')}>Models <span class="kbd">m</span></button>
      <button data-tab="engines" class:active={tab === 'engines'} onclick={() => controls.switchTab('engines')}>Engines <span class="kbd">e</span></button>
      <button data-tab="storage" class:active={tab === 'storage'} onclick={() => controls.switchTab('storage')}>Disk Usage <span class="kbd">d</span></button>
      <button data-tab="logs" class:active={tab === 'logs'} onclick={() => controls.switchTab('logs')}>Logs <span class="kbd">l</span></button>
    </nav>
    <div class="flex gap-1.5 items-center">
      <select id="worker-select" title="Focused Worker"></select>
      <button id="btn-help" title="Keyboard shortcuts">? <span class="kbd">?</span></button>
      <button id="btn-signout" onclick={signOut}>Sign out</button>
    </div>
  </header>

  <main id="view-overview" class="tab-view flex flex-col gap-3" class:hidden={tab !== 'overview'}>
    <div class="grid grid-cols-1 gap-3 min-[1025px]:grid-cols-[1.45fr_1fr]">
      <section class="panel">
        <div class="panel-hdr">
          <span>Models</span>
          <span class="panel-sub" id="ov-models-sub">0 configured · 0 loaded</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th></th><th>Model</th><th>Type</th><th>Source</th><th>Reqs</th><th>Err</th><th>tok/s</th></tr>
            </thead>
            <tbody id="ov-models-body"></tbody>
          </table>
        </div>
      </section>
      <section class="panel">
        <div class="panel-hdr">
          <span>Performance</span>
          <span class="panel-sub" id="ov-perf-sub"></span>
        </div>
        <div>
          <div class="mono flex justify-between text-[12px] mb-[5px]">
            <span class="dim">VRAM</span>
            <span id="ov-vram-label">no GPU detected</span>
          </div>
          <div class="vram-bar"><div class="vram-fill w-0" id="ov-vram-fill"></div></div>
        </div>
        <div class="mono flex gap-4 flex-wrap text-[12px]" id="ov-perf-counts"></div>
        <div class="spark-box">
          <div class="spark-title"><span>Generation speed</span><span id="ov-tps-last">— tok/s</span></div>
          <svg class="spark" id="spark-tps" viewBox="0 0 320 52" preserveAspectRatio="none"></svg>
        </div>
        <div class="spark-box">
          <div class="spark-title"><span>Latency (ms)</span><span id="ov-lat-last">—</span></div>
          <svg class="spark" id="spark-lat" viewBox="0 0 320 52" preserveAspectRatio="none"></svg>
        </div>
      </section>
    </div>
    <div class="grid grid-cols-1 gap-3 min-[1025px]:grid-cols-[1fr_1.6fr]">
      <div class="flex flex-col gap-3">
        <section class="panel">
          <div class="panel-hdr"><span>Engines</span><span class="panel-sub" id="ov-engines-sub"></span></div>
          <div id="ov-engines-list" class="mono text-[12px] flex flex-col gap-1"></div>
        </section>
        <section class="panel">
          <div class="panel-hdr"><span>Activity</span><span class="panel-sub">recent events</span></div>
          <div class="log-list max-h-[200px]!" id="ov-activity"></div>
        </section>
      </div>
      <section class="panel">
        <div class="panel-hdr"><span>Recent requests</span><span class="panel-sub" id="ov-req-sub"></span></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Time</th><th>Model</th><th>Status</th><th>Latency</th><th>In</th><th>Out</th><th>tok/s</th></tr>
            </thead>
            <tbody id="ov-req-body"></tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  {#if tab === 'activity'}<div id="view-activity" use:activity></div>{/if}
  <main id="view-workers" class="tab-view" class:hidden={tab !== 'workers'}>
    <section class="panel">
      <div class="panel-hdr">
        <span>Registered workers</span>
        <span class="panel-sub">Placement: avoid eviction → fewest active → warm hit → spread capacity → stalest victim → locality</span>
      </div>
      <div class="grid grid-cols-[repeat(auto-fill,minmax(min(340px,100%),1fr))] gap-3" id="workers-grid"></div>
    </section>
  </main>

  <main id="view-catalog" class="tab-view" class:hidden={tab !== 'catalog'}>
    <section class="panel">
      <div class="panel-hdr">
        <span id="cat-title">Models Catalog</span>
        <div class="controls-bar">
          <input id="cat-search" type="search" placeholder="Search models…" class="min-w-[170px]">
          <button id="cat-view-btn" title="Shortcut: b">View: Capabilities <span class="kbd">b</span></button>
          <select id="cat-sort" title="Shortcut: s">
            <option value="default">Sort: Default</option>
            <option value="intel">Sort: Intel Index ↓</option>
            <option value="finance">Sort: Finance Index ↓</option>
            <option value="cost">Sort: Cost / Task ↑</option>
            <option value="latency">Sort: Time / Task ↑</option>
            <option value="task">Sort: Task Group</option>
            <option value="size">Sort: AA Size Tier ↓</option>
          </select>
          <select id="cat-task" title="Shortcut: g">
            <option value="all">Task: All Tasks</option>
            <option value="Image Editing">Image Edit</option>
            <option value="Video &amp; Motion">Video</option>
            <option value="3D Modeling &amp; Depth">3D &amp; Depth</option>
            <option value="Code &amp; CAD">Code</option>
            <option value="Computer Use &amp; Tools">Agent/Tools</option>
            <option value="Audio &amp; Voice">Audio</option>
            <option value="Image Generation">Image Gen</option>
            <option value="Vision &amp; Multimodal">Vision</option>
            <option value="Detection &amp; Seg">Detection</option>
            <option value="Embeddings &amp; Search">Embedding</option>
          </select>
          <select id="cat-size" title="Shortcut: z">
            <option value="all">Size: All Sizes</option>
            <option value="LARGE">Large (&gt;150B)</option>
            <option value="MEDIUM">Medium (40B-150B)</option>
            <option value="SMALL">Small (4B-40B)</option>
            <option value="TINY">Tiny (≤4B)</option>
          </select>
          <button id="cat-refresh">Refresh <span class="kbd">r</span></button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead id="cat-head"></thead>
          <tbody id="cat-body"></tbody>
        </table>
      </div>
      <div class="inspector" id="cat-inspector">
        <div class="dim">Select a model row to inspect capabilities, benchmarks, warm workers, and controls.</div>
      </div>
    </section>
  </main>

  <main id="view-engines" class="tab-view" class:hidden={tab !== 'engines'}>
    <section class="panel">
      <div class="panel-hdr">
        <span id="eng-title">Worker engines</span>
        <div class="controls-bar">
          <button id="eng-refresh">Refresh <span class="kbd">r</span></button>
          <button id="eng-cancel" class="danger hidden">Cancel transfer</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Engine</th><th>Installed version</th><th>Available version</th><th>Managed</th><th>Actions</th></tr>
          </thead>
          <tbody id="eng-body"></tbody>
        </table>
      </div>
    </section>
  </main>

  <main id="view-storage" class="tab-view" class:hidden={tab !== 'storage'}>
    <section class="panel">
      <div class="panel-hdr">
        <span id="sto-title">Model storage</span>
        <div class="controls-bar">
          <button id="sto-back">← Back</button>
          <button id="sto-rescan">Rescan <span class="kbd">r</span></button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th class="w-[130px]">Size</th><th>Model / file</th></tr></thead>
          <tbody id="sto-body"></tbody>
        </table>
      </div>
      <div class="mono dim text-[12px]" id="sto-status"></div>
    </section>
  </main>

  <main id="view-logs" class="tab-view" class:hidden={tab !== 'logs'}>
    <section class="panel">
      <div class="panel-hdr">
        <span id="logs-title">Logs</span>
        <div class="controls-bar">
          <input id="logs-filter" type="search" placeholder="Filter logs…">
          <button id="logs-follow" class="primary">Follow: ON <span class="kbd">f</span></button>
          <button id="logs-warn">Warnings/Errors: OFF <span class="kbd">w</span></button>
          <button id="logs-clear" class="danger">Clear <span class="kbd">c</span></button>
        </div>
      </div>
      <div class="log-list" id="logs-list"></div>
    </section>
  </main>

  <footer class="status-bar">
    <span id="status-note" class="accent">Ready</span>
    <span id="status-transfer" class="dim"></span>
  </footer>
</div>


<div class="modal-backdrop hidden" id="confirm-modal">
  <div class="modal">
    <div id="confirm-title" class="text-[15px] font-semibold">Confirm action</div>
    <div id="confirm-body" class="dim"></div>
    <div class="flex gap-2 justify-end">
      <button id="confirm-cancel">Cancel <span class="kbd">Esc</span></button>
      <button id="confirm-ok" class="primary">Confirm <span class="kbd">Enter</span></button>
    </div>
  </div>
</div>

<div class="modal-backdrop hidden" id="help-modal">
  <div class="modal max-w-[560px]!">
    <div class="text-[16px] font-semibold">Dashboard Shortcuts &amp; Controls</div>
    <div class="mono text-[12px] flex flex-col gap-[5px]">
      <div><span class="kbd">o</span> Overview &nbsp; <span class="kbd">w</span> Workers &nbsp; <span class="kbd">m</span> Model catalog &nbsp; <span class="kbd">e</span> Worker engines</div>
      <div><span class="kbd">d</span> Model disk usage &nbsp; <span class="kbd">l</span> Activity logs &nbsp; <span class="kbd">?</span> Help</div>
      <div class="dim mt-1.5">Select a worker on the Workers tab or top selector before managing its models or engines.</div>
      <div class="dim">Models tab: <span class="kbd">b</span> toggles Benchmarks view, <span class="kbd">s</span> cycles Sort, <span class="kbd">g</span> Task filter, <span class="kbd">z</span> Size filter, <span class="kbd">r</span> refresh.</div>
      <div class="dim">Disk usage: click any folder row (ending in /) to open its bundle, ← Back to go up, <span class="kbd">r</span> to rescan.</div>
      <div class="dim">Logs: <span class="kbd">w</span> toggles warnings/errors only, <span class="kbd">f</span> toggles follow, <span class="kbd">c</span> clears.</div>
    </div>
    <div class="flex justify-end">
      <button id="help-close" class="primary">Close</button>
    </div>
  </div>
</div>
