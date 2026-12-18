import { api, masterOrigin } from './api';

import type { Candidate, CatalogModel, Engine, LogEntry, Progress, Snapshot, StorageEntry, Transfer } from './management-types';

const sizeColors: Record<string, string> = { LARGE: 'err', MEDIUM: 'warn', SMALL: 'accent', TINY: 'ok' };

type Child = Node | string | number | false | null | undefined;
type Attributes = Record<string, string | number | boolean | (() => void)>;

function element<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing dashboard element #${id}`);
  return node as T;
}

function message(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

export function management(select: (tab: string) => void) {
  const state = {
    tab: 'overview',
    focusedWorker: null as string | null,
    data: null as Snapshot | null,
    engines: [] as Engine[],
    storageEntries: [] as StorageEntry[],
    storageSkipped: 0,
    storagePath: [] as number[],
    selectedModelId: null as string | null,
    catView: 'capabilities',
    catSort: 'default',
    catTask: 'all',
    catSize: 'all',
    catSearch: '',
    showIdleOverview: false,
    logFollow: true,
    logWarnOnly: false,
    logSearch: '',
    transfer: null as Transfer | null,
    pendingConfirm: null as (() => Promise<void>) | null,
    note: 'Ready',
  };
  function humanBytes(b: number | null | undefined) {
    if (b == null || isNaN(b)) return '—';
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let v = Number(b), i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return `${v >= 10 || i === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[i]}`;
  }

  function workerQuery() {
    return state.focusedWorker ? `?worker=${encodeURIComponent(state.focusedWorker)}` : '';
  }

  function el(tag: keyof HTMLElementTagNameMap, attrs: Attributes = {}, ...children: (Child | Child[])[]) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') node.className = String(v);
      else if (k === 'title') node.title = String(v);
      else if (k === 'disabled') node.toggleAttribute('disabled', Boolean(v));
      else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, String(v));
    }
    for (const ch of children.flat()) {
      if (ch == null || ch === false) continue;
      node.appendChild(typeof ch === 'string' || typeof ch === 'number' ? document.createTextNode(String(ch)) : ch);
    }
    return node;
  }

  function switchTab(tab: string) {
    const returning = state.tab === 'activity' && tab !== 'activity';
    state.tab = tab;
    select(tab);
    if (returning) refreshState();
    if (tab === 'engines') fetchEngines();
    if (tab === 'storage') fetchStorage();
    render();
  }

  function setNote(msg: string, isError = false) {
    state.note = msg;
    const node = element('status-note');
    node.textContent = msg;
    node.className = isError ? 'err' : 'accent';
  }

  function askConfirm(title: string, body: string, danger: boolean, onOk: () => Promise<void>) {
    state.pendingConfirm = onOk;
    element('confirm-title').textContent = title;
    element('confirm-body').textContent = body;
    const okBtn = element('confirm-ok');
    okBtn.className = danger ? 'danger' : 'primary';
    element('confirm-modal').classList.remove('hidden');
  }

  function closeConfirm() {
    state.pendingConfirm = null;
    element('confirm-modal').classList.add('hidden');
  }

  function renderSparkline(svgId: string, values: number[], stroke: string) {
    const svg = element(svgId);
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    if (!values || values.length === 0) return;
    const w = 320, h = 52, pad = 4;
    const max = Math.max(...values, 1);
    const min = Math.min(...values, 0);
    const span = Math.max(max - min, 1);
    const pts = values.map((v, i) => {
      const x = values.length === 1 ? w / 2 : (i / (values.length - 1)) * (w - pad * 2) + pad;
      const y = h - pad - ((v - min) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', stroke);
    poly.setAttribute('stroke-width', '2');
    poly.setAttribute('points', pts);
    svg.appendChild(poly);
  }

  function renderOverview(d: Snapshot) {
    const perf = d.performance;
    const models = d.models || [];
    const loadedCount = models.filter(m => m.resident === true).length;
    element('ov-models-sub').textContent = `${models.length} configured · ${loadedCount} loaded`;

    const statusRank = (m: CatalogModel) => m.loading ? 0 : m.resident ? 1 : (m.requests > 0 ? 3 : 4);
    const sorted = [...models].sort((a, b) => statusRank(a) - statusRank(b) || b.requests - a.requests || a.id.localeCompare(b.id));
    const active = sorted.filter(m => m.loading || m.resident || m.requests > 0);
    const idle = sorted.filter(m => !m.loading && !m.resident && m.requests === 0);

    const tbody = element('ov-models-body');
    tbody.replaceChildren();
    if (models.length === 0) {
      tbody.appendChild(el('tr', {}, el('td', { colspan: 7, class: 'warn' }, 'No models configured yet. Register a Rune Infer worker or configure cloud models.')));
    } else {
      const appendRow = (m: CatalogModel) => {
        const icon = m.loading ? '◐' : m.resident ? '●' : '·';
        const iconCls = m.loading ? 'accent' : m.resident ? 'ok' : 'dim';
        const extra = m.loading ? ' · loading' : m.resident ? ` · loaded${m.load_ms ? ` in ${(m.load_ms / 1000).toFixed(1)}s` : ''}` : '';
        tbody.appendChild(el('tr', { onclick: () => { state.selectedModelId = m.id; switchTab('catalog'); } },
          el('td', { class: iconCls }, icon),
          el('td', { class: 'mono' }, `${m.id}${extra}`),
          el('td', { class: 'dim' }, m.modality || '—'),
          el('td', { class: 'dim' }, m.provider || m.engine_display || m.locality.toLowerCase()),
          el('td', { class: 'mono' }, m.requests || 0),
          el('td', { class: `mono ${(m.errors || 0) > 0 ? 'err' : 'dim'}` }, m.errors || 0),
          el('td', { class: 'mono' }, m.avg_tps != null ? m.avg_tps.toFixed(1) : '–'),
        ));
      };
      active.forEach(appendRow);
      if (idle.length > 1 && !state.showIdleOverview) {
        tbody.appendChild(el('tr', { onclick: () => { state.showIdleOverview = true; renderOverview(d); } },
          el('td', { class: 'dim' }, '·'),
          el('td', { class: 'dim mono' }, `+ ${idle.length} MORE · NO TRAFFIC (click to expand)`),
          el('td', { class: 'dim' }, '–'),
          el('td', { class: 'dim' }, 'Models tab'),
          el('td', { class: 'dim mono' }, '0'),
          el('td', { class: 'dim mono' }, '0'),
          el('td', { class: 'dim mono' }, '–'),
        ));
      } else {
        idle.forEach(appendRow);
      }
    }

    const fill = element('ov-vram-fill');
    const vramLabel = element('ov-vram-label');
    if (perf.vram_used_bytes != null && perf.vram_total_bytes != null && perf.vram_total_bytes > 0) {
      const pct = Math.min(100, Math.max(0, (perf.vram_used_bytes / perf.vram_total_bytes) * 100));
      vramLabel.textContent = `${humanBytes(perf.vram_used_bytes)} / ${humanBytes(perf.vram_total_bytes)} (${pct.toFixed(0)}%)`;
      fill.style.width = `${pct.toFixed(1)}%`;
      fill.className = `vram-fill${pct > 95 ? ' high' : ''}`;
    } else {
      vramLabel.textContent = 'no GPU detected';
      fill.style.width = '0%';
    }
    const counts = element('ov-perf-counts');
    counts.replaceChildren(
      el('span', {}, `Requests ${perf.total_requests || 0}`),
      el('span', { class: (perf.total_errors || 0) > 0 ? 'err' : 'dim' }, `Errors ${perf.total_errors || 0}`),
      el('span', { class: 'dim' }, `Avg ${((perf.avg_latency_ms || 0) / 1000).toFixed(2)}s`),
    );
    element('ov-tps-last').textContent = perf.latest_tps != null ? `${perf.latest_tps.toFixed(1)} tok/s` : '– tok/s';
    const lats = perf.latency_history || [];
    element('ov-lat-last').textContent = lats.length ? `${lats[lats.length - 1]} ms` : '—';
    renderSparkline('spark-tps', perf.tps_history || [], '#38bdf8');
    renderSparkline('spark-lat', lats, '#8b949e');

    const engList = element('ov-engines-list');
    engList.replaceChildren();
    element('ov-engines-sub').textContent = state.focusedWorker ? 'focused worker' : '';
    if (state.engines.length === 0) {
      engList.appendChild(el('span', { class: 'dim' }, d.workers?.length ? 'Open Engines tab or wait for refresh…' : 'No worker connected'));
    } else {
      state.engines.forEach(e => {
        engList.appendChild(el('div', {},
          el('span', { class: e.installed ? 'ok' : 'dim' }, e.installed ? '● ' : '· '),
          el('span', {}, `${e.label} · ${e.version || 'unknown'}`),
        ));
      });
    }

    const act = element('ov-activity');
    act.replaceChildren();
    const recentLogs = (d.logs || []).filter(l => l.target !== 'llama_server' && !l.target.startsWith('tower_http')).slice(-25);
    if (recentLogs.length === 0) {
      act.appendChild(el('div', { class: 'dim' }, 'Waiting for activity…'));
    } else {
      recentLogs.forEach(l => act.appendChild(renderLogLine(l)));
      act.scrollTop = act.scrollHeight;
    }

    const reqBody = element('ov-req-body');
    reqBody.replaceChildren();
    const reqs = d.requests || [];
    element('ov-req-sub').textContent = `${reqs.length} recorded`;
    if (reqs.length === 0) {
      reqBody.appendChild(el('tr', {}, el('td', { colspan: 7, class: 'dim' }, 'Waiting for requests… point an OpenAI client at this master.')));
    } else {
      reqs.forEach(r => {
        const finished = r.phase === 'completed' || r.phase === 'failed' || r.phase === 'cancelled';
        const ok = r.phase === 'completed' && (!r.error);
        const stCls = !finished ? 'accent' : ok ? 'ok' : 'err';
        const stText = r.phase === 'incoming' ? 'INCOMING' : r.phase === 'processing' ? 'PROCESSING' : ok ? `${r.status} SUCCEEDED` : `${r.status || 'ERR'} FAILED`;
        reqBody.appendChild(el('tr', {},
          el('td', { class: 'mono dim' }, r.ts),
          el('td', { class: 'mono' }, r.model || r.endpoint),
          el('td', { class: `mono ${stCls}` }, stText),
          el('td', { class: 'mono' }, finished && r.latency_ms != null ? `${(r.latency_ms / 1000).toFixed(2)}s` : '–'),
          el('td', { class: 'mono dim' }, finished && r.prompt_tokens != null && r.prompt_tokens > 0 ? r.prompt_tokens : '–'),
          el('td', { class: 'mono dim' }, finished && r.completion_tokens != null && r.completion_tokens > 0 ? r.completion_tokens : '–'),
          el('td', { class: 'mono' }, finished && r.tokens_per_second != null ? r.tokens_per_second.toFixed(1) : '–'),
        ));
      });
    }
  }

  function renderWorkers(d: Snapshot) {
    const grid = element('workers-grid');
    grid.replaceChildren();
    const workers = d.workers || [];
    if (workers.length === 0) {
      grid.appendChild(el('div', { class: 'warn' }, 'No workers registered with this master yet.'));
      return;
    }
    workers.forEach(w => {
      const isFocused = state.focusedWorker === w.url;
      const cap = w.capacity || {};
      const slotsText = cap.max_loaded_models ? `${cap.loaded_count ?? w.warm_model_ids.length} / ${cap.max_loaded_models} slots` : `${cap.loaded_count ?? w.warm_model_ids.length} loaded (∞)`;
      const vramText = cap.vram_total_bytes ? `${humanBytes(cap.vram_used_bytes || 0)} / ${humanBytes(cap.vram_total_bytes)}` : 'n/a';
      const card = el('div', { class: `worker-card${isFocused ? ' focused' : ''}` },
        el('div', { class: 'flex justify-between items-center gap-2' },
          el('span', { class: 'mono font-semibold' }, `${isFocused ? '● ' : ''}${w.url}`),
          el('span', { class: `badge ${w.locality === 'local' ? 'ok' : w.locality === 'lan' ? 'accent' : ''}` }, w.locality.toUpperCase()),
        ),
        el('div', { class: 'mono dim text-[12px]' }, `${w.model_ids.length} models · ${w.active_requests} active · ${slotsText} · VRAM ${vramText}`),
        el('div', { class: 'pill-row' },
          w.warm_model_ids.length === 0
            ? el('span', { class: 'badge' }, 'No warm models')
            : w.warm_model_ids.map(id => el('span', { class: 'badge ok' }, `warm: ${id}`)),
          w.loading_model_ids.map(id => el('span', { class: 'badge accent' }, `loading: ${id}`)),
        ),
        el('div', { class: 'flex justify-end gap-1.5 mt-auto' },
          el('button', {
            class: isFocused ? 'primary' : '',
            onclick: () => {
              state.focusedWorker = w.url;
              state.engines = [];
              state.storageEntries = [];
              refreshAll();
              switchTab('overview');
            }
          }, isFocused ? 'Focused' : 'Focus worker'),
        ),
      );
      grid.appendChild(card);
    });
  }

  function filteredSortedModels(d: Snapshot) {
    const q = state.catSearch.trim().toLowerCase();
    const list = (d.models || []).filter(m => {
      if (state.catSize !== 'all' && m.size?.badge !== state.catSize) return false;
      if (state.catTask !== 'all' && !(m.real_life_tasks || []).includes(state.catTask)) return false;
      if (q && !m.id.toLowerCase().includes(q) && !(m.name || '').toLowerCase().includes(q)) return false;
      return true;
    });
    const bm = (m: CatalogModel) => m.benchmarks || {};
    switch (state.catSort) {
      case 'intel': list.sort((a, b) => (bm(b).score ?? 0) - (bm(a).score ?? 0)); break;
      case 'finance': list.sort((a, b) => (bm(b).domains?.finance_and_accounting ?? 0) - (bm(a).domains?.finance_and_accounting ?? 0)); break;
      case 'cost': list.sort((a, b) => (bm(a).cost_per_task_usd ?? 999) - (bm(b).cost_per_task_usd ?? 999)); break;
      case 'latency': list.sort((a, b) => (bm(a).time_per_task_minutes ?? 999) - (bm(b).time_per_task_minutes ?? 999)); break;
      case 'task': list.sort((a, b) => (a.primary_task?.priority ?? 99) - (b.primary_task?.priority ?? 99)); break;
      case 'size': list.sort((a, b) => (b.size?.rank ?? 0) - (a.size?.rank ?? 0) || (b.size?.params ?? 0) - (a.size?.params ?? 0)); break;
    }
    return list;
  }

  function renderCatalog(d: Snapshot) {
    const total = (d.models || []).length;
    const rows = filteredSortedModels(d);
    element('cat-title').textContent = `Models Catalog · ${rows.length}/${total} shown`;
    element('cat-view-btn').innerHTML = `View: ${state.catView === 'benchmarks' ? 'Benchmarks' : 'Capabilities'} <span class="kbd">b</span>`;

    const thead = element('cat-head');
    const tbody = element('cat-body');
    tbody.replaceChildren();

    if (state.catView === 'benchmarks') {
      thead.replaceChildren(el('tr', {},
        ['', 'Model ID / Name', 'Locality', 'AA Size', 'Primary Task', 'Benchmark Index', 'Mode (Effort)', 'Cost / Task', 'Time / Task', 'Status']
          .map(h => el('th', {}, h))
      ));
    } else {
      thead.replaceChildren(el('tr', {},
        ['', 'Model ID / Name', 'Locality', 'AA Size', 'Primary Task', 'Capabilities', 'Provider / Engine', 'Reqs', 'Status']
          .map(h => el('th', {}, h))
      ));
    }

    if (!state.selectedModelId && rows.length) state.selectedModelId = rows[0].id;
    const selected = rows.find(m => m.id === state.selectedModelId) || rows[0] || null;
    if (selected) state.selectedModelId = selected.id;

    rows.forEach(m => {
      const st = !m.installed && m.download_bytes != null
        ? { icon: '·', cls: 'dim', text: 'INSTALL' }
        : !m.installed && m.locality !== 'CLOUD'
        ? { icon: '·', cls: 'dim', text: m.available_on?.length ? 'REMOTE' : 'MANUAL' }
        : m.requires_live_session
        ? { icon: '·', cls: 'accent', text: 'LIVE' }
        : m.loading
        ? { icon: '◐', cls: 'accent', text: 'LOADING' }
        : m.resident
        ? { icon: '●', cls: 'ok', text: 'LOADED' }
        : { icon: '·', cls: 'dim', text: 'IDLE' };
      const sizeCls = sizeColors[m.size?.badge ?? ''] ?? 'dim';
      const isSel = selected && selected.id === m.id;

      const commonPrefix = [
        el('td', { class: st.cls }, isSel ? '>' : st.icon),
        el('td', { class: `mono ${m.installed ? 'installed' : ''}` }, `${m.id} (${m.name})`),
        el('td', { class: m.locality === 'LOCAL' || m.locality === 'WORKER' ? 'ok mono' : 'accent mono' }, m.locality),
        el('td', { class: `${sizeCls} mono` }, m.size?.badge || '-'),
        el('td', { class: 'accent' }, m.primary_task?.short || 'Reasoning'),
      ];

      let mid;
      if (state.catView === 'benchmarks') {
        const b = m.benchmarks;
        const benchStr = b?.score != null ? `${b.score.toFixed(1)} ${b.unit || `(${b.index_name || 'Index'})`}` : '-';
        const eff = b?.reasoning_effort && b.reasoning_effort !== '-' && b.reasoning_effort !== 'none' ? ` (${b.reasoning_effort})` : '';
        const modeStr = b?.mode ? `${b.mode}${eff}` : '-';
        const costStr = b?.cost_per_task_usd != null ? `$${b.cost_per_task_usd.toFixed(2)}` : '-';
        const timeStr = b?.time_per_task_minutes != null ? `${b.time_per_task_minutes.toFixed(2)}m` : '-';
        mid = [
          el('td', { class: 'accent mono' }, benchStr),
          el('td', { class: 'dim mono' }, modeStr),
          el('td', { class: 'mono' }, costStr),
          el('td', { class: 'mono' }, timeStr),
        ];
      } else {
        const caps = (m.capabilities || []).map(c => c.toLowerCase());
        const has = (p: string) => caps.some(c => c.includes(p));
        const capStr = `C:${has('chat') || has('text') ? '●' : '○'} V:${has('vision') ? '●' : '○'} T:${has('tool') ? '●' : '○'} A:${m.requires_live_session || has('audio') || has('speech') ? '●' : '○'} I:${has('image') ? '●' : '○'}`;
        mid = [
          el('td', { class: 'cap-dots dim' }, capStr),
          el('td', { class: 'dim' }, m.provider || m.engine_display || 'local'),
          el('td', { class: 'mono' }, m.requests || 0),
        ];
      }

      tbody.appendChild(el('tr', {
        class: isSel ? 'selected' : '',
        onclick: () => { state.selectedModelId = m.id; renderCatalog(d); }
      }, ...commonPrefix, ...mid, el('td', { class: `mono ${st.cls}` }, st.text)));
    });

    const insp = element('cat-inspector');
    insp.replaceChildren();
    if (!selected) {
      insp.appendChild(el('div', { class: 'dim' }, 'No models matching current filters'));
      return;
    }
    const paramsText = selected.size?.params
      ? (selected.size.params >= 1e9 ? ` (${(selected.size.params / 1e9).toFixed(1)}B params)` : ` (${(selected.size.params / 1e6).toFixed(0)}M params)`)
      : '';
    const b = selected.benchmarks;
    const benchDetail = b
      ? `${b.index_name || 'Index'}: ${b.score != null ? b.score.toFixed(1) : 'n/a'} ${b.unit || ''} · Mode: ${b.mode || 'default'} (${b.reasoning_effort || 'none'}) · Cost: $${(b.cost_per_task_usd ?? 0).toFixed(2)} · Latency: ${(b.time_per_task_minutes ?? 0).toFixed(2)}m · Tokens: ${b.output_tokens_per_task ?? 0}${b.domains ? ` | Fin: ${(b.domains.finance_and_accounting ?? 0).toFixed(0)}, Ops: ${(b.domains.strategy_and_ops ?? 0).toFixed(0)}, Legal: ${(b.domains.legal ?? 0).toFixed(0)}, Eng: ${(b.domains.engineering ?? 0).toFixed(0)}, Med: ${(b.domains.healthcare_and_medical ?? 0).toFixed(0)}` : ''}`
      : 'No benchmark metrics recorded';

    const btnBar = [];
    if (selected.locality !== 'CLOUD') {
      if (selected.installed) {
        if (!selected.requires_live_session) {
          btnBar.push(el('button', {
            class: 'primary',
            onclick: () => toggleResidency(selected)
          }, selected.resident ? 'Unload from worker' : 'Load on worker'));
        }
        btnBar.push(el('button', {
          class: 'danger',
          onclick: () => askConfirm(
            `Uninstall ${selected.id}`,
            `Remove ${selected.id} from worker ${state.focusedWorker || ''}?`,
            true,
            () => removeModel(selected.id)
          )
        }, 'Uninstall'));
      } else if (selected.candidate) {
        const candidate = selected.candidate;
        btnBar.push(el('button', {
          class: 'primary',
          onclick: () => askConfirm(
            `Install ${selected.name}`,
            candidate.local_files?.length
              ? `Requires ${candidate.local_files.join(", ")} in the worker model directory. Verify and configure on ${state.focusedWorker}?`
              : `Download and configure ${selected.name} (${humanBytes(selected.download_bytes)}) on ${state.focusedWorker || ''}?`,
            false,
            () => installModel(candidate)
          )
        }, candidate.local_files?.length ? 'Configure local files' : `Install (${humanBytes(selected.download_bytes)})`));
      } else {
        const reason = selected.available_on?.length
          ? 'On another worker · not in installable registry'
          : 'Not in installable registry';
        btnBar.push(el('span', { class: 'badge' }, reason));
      }
    }
    if (state.transfer?.active) {
      btnBar.push(el('button', { class: 'danger', onclick: cancelTransfer }, 'Cancel transfer'));
    }

    insp.appendChild(el('div', { class: 'flex justify-between flex-wrap gap-2 items-center' },
      el('div', { class: 'mono font-semibold' }, `${selected.id} · ${selected.name}`),
      el('div', { class: 'controls-bar' }, btnBar),
    ));
    insp.appendChild(el('div', { class: 'dim mono text-[12px]' }, `AA Size Tier: ${selected.size?.display || 'Unknown'}${paramsText} · Real-Life Tasks: ${(selected.real_life_tasks || []).join(', ')}`));
    insp.appendChild(el('div', { class: 'dim mono text-[12px]' }, benchDetail));
    if (selected.warm_on?.length || selected.available_on?.length) {
      insp.appendChild(el('div', { class: 'pill-row' },
        (selected.warm_on || []).map(u => el('span', { class: 'badge ok' }, `warm on ${u}`)),
        (selected.available_on || []).filter(u => !(selected.warm_on || []).includes(u)).map(u => el('span', { class: 'badge' }, `ready on ${u}`)),
      ));
    }
  }

  function renderEngines() {
    element('eng-title').textContent = `Worker engines · ${state.focusedWorker || 'No worker'}`;
    element('eng-cancel').classList.toggle('hidden', !state.transfer?.active);
    const tbody = element('eng-body');
    tbody.replaceChildren();
    if (!state.focusedWorker) {
      tbody.appendChild(el('tr', {}, el('td', { colspan: 5, class: 'dim' }, 'Select a registered worker first.')));
      return;
    }
    if (state.engines.length === 0) {
      tbody.appendChild(el('tr', {}, el('td', { colspan: 5, class: 'dim' }, 'Loading engines…')));
      return;
    }
    state.engines.forEach(row => {
      const actions = [];
      const action = row.action;
      if (action) {
        const verb = row.action === 'update' ? 'Update' : 'Install';
        actions.push(el('button', {
          class: 'primary',
          onclick: () => askConfirm(`${verb} ${row.label}`, `${verb} ${row.label} on ${state.focusedWorker}?`, false, () => engineAction(row.id, action, row.label))
        }, verb));
      }
      if (row.release) {
        actions.push(el('button', { onclick: () => engineAction(row.id, 'release-check', row.label) }, 'Check release'));
      }
      if (row.remove) {
        actions.push(el('button', {
          class: 'danger',
          onclick: () => askConfirm(`Uninstall ${row.label}`, `Remove ${row.label} from ${state.focusedWorker}?`, true, () => removeEngine(row.id, row.label))
        }, 'Uninstall'));
      }
      tbody.appendChild(el('tr', {},
        el('td', { class: row.installed ? 'installed' : '' }, row.label),
        el('td', { class: 'mono' }, row.version || '—'),
        el('td', { class: 'mono dim' }, row.available || '—'),
        el('td', { class: 'mono dim' }, row.managed ? 'managed' : 'external'),
        el('td', {}, el('div', { class: 'controls-bar' }, actions)),
      ));
    });
  }

  function currentStorageLevel() {
    let entries = state.storageEntries;
    let folder = null;
    for (const idx of state.storagePath) {
      folder = entries[idx];
      entries = folder?.children || [];
    }
    return { entries, folder };
  }

  function renderStorage() {
    const { entries, folder } = currentStorageLevel();
    element('sto-title').textContent = folder ? `Model storage · ${folder.label}` : 'Model storage';
    element<HTMLButtonElement>('sto-back').disabled = state.storagePath.length === 0;
    const tbody = element('sto-body');
    tbody.replaceChildren();
    if (!entries.length) {
      tbody.appendChild(el('tr', {}, el('td', { colspan: 2, class: 'dim' }, state.focusedWorker ? 'No local model files found' : 'Select a registered worker first')));
    } else {
      entries.forEach((entry, idx) => {
        const hasChildren = entry.children && entry.children.length > 0;
        tbody.appendChild(el('tr', {
          onclick: () => { if (hasChildren) { state.storagePath.push(idx); renderStorage(); } }
        },
          el('td', { class: 'mono' }, humanBytes(entry.bytes)),
          el('td', { class: `mono ${hasChildren ? 'accent' : ''}` }, hasChildren ? `${entry.label}/` : entry.label),
        ));
      });
    }
    const total = entries.reduce((sum, e) => sum + (e.bytes || 0), 0);
    let summary = entries.length ? `${humanBytes(total)} in files · ${entries.length} entries` : '0 entries';
    if (state.storageSkipped > 0) summary += ` · ${state.storageSkipped} unreadable paths`;
    element('sto-status').textContent = summary;
  }

  function renderLogLine(l: LogEntry) {
    const isIdle = (l.message || '').toLowerCase().includes('idle');
    const cls = isIdle ? 'dim' : l.level === 'ERROR' ? 'err' : l.level === 'WARN' ? 'warn' : '';
    return el('div', { class: 'log-row' },
      el('span', { class: 'dim' }, l.ts),
      el('span', { class: `min-w-[46px] ${cls}` }, l.level),
      el('span', { class: cls }, l.message),
    );
  }

  function renderLogs(d: Snapshot) {
    const box = element('logs-list');
    const q = state.logSearch.trim().toLowerCase();
    const filtered = (d.logs || []).filter(l => {
      if (state.logWarnOnly && l.level !== 'WARN' && l.level !== 'ERROR') return false;
      if (q && !(l.message || '').toLowerCase().includes(q) && !(l.target || '').toLowerCase().includes(q)) return false;
      return true;
    });
    element('logs-title').textContent = `Logs · ${filtered.length} lines${state.logWarnOnly ? ' · warnings/errors only' : ''}${state.logFollow ? ' · following' : ' · paused'}`;
    element('logs-follow').textContent = `Follow: ${state.logFollow ? 'ON' : 'OFF'}`;
    element('logs-follow').className = state.logFollow ? 'primary' : '';
    element('logs-warn').textContent = `Warnings/Errors: ${state.logWarnOnly ? 'ON' : 'OFF'}`;
    element('logs-warn').className = state.logWarnOnly ? 'primary' : '';
    box.replaceChildren(...filtered.map(renderLogLine));
    if (state.logFollow) box.scrollTop = box.scrollHeight;
  }

  function renderTransferBanner() {
    const node = element('status-transfer');
    if (!state.transfer) { node.textContent = ''; return; }
    const s = state.transfer.status;
    const phase = s.error || s.message || s.phase || s.status || 'Preparing';
    let msg = `${state.transfer.label} · ${phase}`;
    if (s.downloaded != null) {
      msg += ` · ${humanBytes(s.downloaded)}`;
      if (s.total && s.total > 0) msg += ` / ${humanBytes(s.total)} (${Math.round((Math.min(s.downloaded, s.total) / s.total) * 100)}%)`;
    }
    if (s.filename) msg += ` · ${s.filename}`;
    node.textContent = msg;
    node.className = state.transfer.active ? 'accent' : s.error ? 'err' : 'ok';
  }

  function render() {
    const d = state.data;
    if (!d) return;
    element('hdr-version').textContent = `v${d.server.version}`;
    element('hdr-meta').textContent = `${masterOrigin} · API key required · ${d.server.worker_count} workers · ${state.focusedWorker || 'No registered worker'}`;

    const select = element<HTMLSelectElement>('worker-select');
    const prev = state.focusedWorker || d.server.focused_worker || '';
    select.replaceChildren();
    if (!d.workers.length) {
      select.appendChild(el('option', { value: '' }, 'No workers'));
      state.focusedWorker = null;
    } else {
      d.workers.forEach(w => select.appendChild(el('option', { value: w.url }, `${w.url} (${w.locality})`)));
      state.focusedWorker = d.workers.some(w => w.url === prev) ? prev : d.workers[0].url;
      select.value = state.focusedWorker;
    }

    if (state.tab === 'overview') renderOverview(d);
    if (state.tab === 'workers') renderWorkers(d);
    if (state.tab === 'catalog') renderCatalog(d);
    if (state.tab === 'engines') renderEngines();
    if (state.tab === 'storage') renderStorage();
    if (state.tab === 'logs') renderLogs(d);
    renderTransferBanner();
  }

  async function refreshState() {
    try {
      const data = await api<Snapshot>(`/v1/dashboard/state${workerQuery()}`);
      state.data = data;
      render();
    } catch (e) {
      if (message(e) !== 'Unauthorized') setNote(message(e), true);
    }
  }

  async function fetchEngines() {
    if (!state.focusedWorker) { state.engines = []; renderEngines(); return; }
    try {
      const data = await api<{ engines: Engine[] }>(`/v1/dashboard/worker/engines${workerQuery()}`);
      state.engines = data.engines || [];
      render();
    } catch (e) { setNote(message(e), true); }
  }

  async function fetchStorage() {
    if (!state.focusedWorker) { state.storageEntries = []; renderStorage(); return; }
    try {
      const data = await api<{ entries: StorageEntry[]; skipped: number }>(`/v1/dashboard/worker/storage${workerQuery()}`);
      state.storageEntries = data.entries || [];
      state.storageSkipped = data.skipped || 0;
      state.storagePath = [];
      renderStorage();
    } catch (e) { setNote(message(e), true); }
  }

  async function toggleResidency(model: CatalogModel) {
    const action = model.resident ? 'unload' : 'load';
    setNote(`${model.resident ? 'Unloading' : 'Loading'} ${model.id}…`);
    try {
      const res = await api<{ note?: string }>(`/v1/dashboard/worker/models/${encodeURIComponent(model.id)}/${action}${workerQuery()}`, { method: 'POST' });
      setNote(res.note || 'Updated');
      await refreshAll();
    } catch (e) { setNote(message(e), true); }
  }

  async function installModel(candidate: Candidate) {
    setNote(`Starting install of ${candidate.name}…`);
    try {
      const res = await api<{ path: string; status: Progress; note?: string }>(`/v1/dashboard/worker/models/install${workerQuery()}`, {
        method: 'POST',
        body: JSON.stringify({ id: candidate.id, revision: candidate.revision, manifest: candidate.manifest }),
      });
      trackTransfer(res.path, candidate.name, res.status);
    } catch (e) { setNote(message(e), true); }
  }

  async function removeModel(id: string) {
    setNote(`Uninstalling ${id}…`);
    try {
      const res = await api<{ note?: string }>(`/v1/dashboard/worker/models/${encodeURIComponent(id)}${workerQuery()}`, { method: 'DELETE' });
      setNote(res.note || `Uninstalled ${id}`);
      await refreshAll();
    } catch (e) { setNote(message(e), true); }
  }

  async function engineAction(name: string, action: string, label: string) {
    setNote(`Running ${action} for ${label}…`);
    try {
      const res = await api<{ path: string; status: Progress; note?: string }>(`/v1/dashboard/worker/engines/${encodeURIComponent(name)}/${encodeURIComponent(action)}${workerQuery()}`, { method: 'POST' });
      if (action === 'release-check') {
        setNote(res.note || 'Release checked');
        await fetchEngines();
      } else {
        trackTransfer(res.path, label, res.status);
      }
    } catch (e) { setNote(message(e), true); }
  }

  async function removeEngine(name: string, label: string) {
    setNote(`Uninstalling ${label}…`);
    try {
      const res = await api<{ note?: string }>(`/v1/dashboard/worker/engines/${encodeURIComponent(name)}${workerQuery()}`, { method: 'DELETE' });
      setNote(res.note || `Uninstalled ${label}`);
      await fetchEngines();
    } catch (e) { setNote(message(e), true); }
  }

  function isTransferActive(status: Progress) {
    const p = status?.phase || status?.status;
    return p === 'preparing' || p === 'downloading' || p === 'engine' || p === 'running';
  }

  function trackTransfer(path: string, label: string, status: Progress) {
    if (!state.focusedWorker) return;
    state.transfer = { worker: state.focusedWorker, path, label, status, active: isTransferActive(status) };
    setNote(status.error || label + ' · ' + (status.phase || status.status), !!status.error);
    renderTransferBanner();
    if (!state.transfer.active) void refreshAll();
  }

  async function cancelTransfer() {
    if (!state.transfer) return;
    try {
      const res = await api<{ status: Progress }>(`/v1/dashboard/worker/transfer?worker=${encodeURIComponent(state.transfer.worker)}&path=${encodeURIComponent(state.transfer.path)}`, { method: 'DELETE' });
      state.transfer = { ...state.transfer, polling: false, status: res.status, active: isTransferActive(res.status) };
      renderTransferBanner();
    } catch (e) { setNote(message(e), true); }
  }

  async function pollTransfer() {
    const transfer = state.transfer;
    if (!transfer?.active || transfer.polling) return;
    transfer.polling = true;
    try {
      const res = await api<{ status: Progress }>(`/v1/dashboard/worker/transfer?worker=${encodeURIComponent(transfer.worker)}&path=${encodeURIComponent(transfer.path)}`);
      if (transfer !== state.transfer) return;
      state.transfer.status = res.status;
      state.transfer.active = isTransferActive(res.status);
      renderTransferBanner();
      if (!transfer.active) {
        setNote(res.status.error || transfer.label + ' · ' + (res.status.phase || res.status.status), !!res.status.error);
        await refreshAll();
      }
    } catch (error) {
      setNote('Transfer status unavailable · ' + message(error), true);
    } finally {
      transfer.polling = false;
    }
  }

  async function refreshAll() {
    await refreshState();
    await fetchEngines();
  }
  element<HTMLSelectElement>('worker-select').addEventListener('change', e => {
    state.focusedWorker = (e.currentTarget as HTMLInputElement | HTMLSelectElement).value;
    state.engines = [];
    state.storageEntries = [];
    refreshAll();
  });
  element('cat-search').addEventListener('input', e => { state.catSearch = (e.currentTarget as HTMLInputElement | HTMLSelectElement).value; render(); });
  element('cat-view-btn').addEventListener('click', () => { state.catView = state.catView === 'capabilities' ? 'benchmarks' : 'capabilities'; render(); });
  element<HTMLSelectElement>('cat-sort').addEventListener('change', e => { state.catSort = (e.currentTarget as HTMLInputElement | HTMLSelectElement).value; render(); });
  element<HTMLSelectElement>('cat-task').addEventListener('change', e => { state.catTask = (e.currentTarget as HTMLInputElement | HTMLSelectElement).value; render(); });
  element<HTMLSelectElement>('cat-size').addEventListener('change', e => { state.catSize = (e.currentTarget as HTMLInputElement | HTMLSelectElement).value; render(); });
  element('cat-refresh').addEventListener('click', refreshAll);
  element('eng-refresh').addEventListener('click', fetchEngines);
  element('eng-cancel').addEventListener('click', cancelTransfer);
  element('sto-rescan').addEventListener('click', fetchStorage);
  element<HTMLButtonElement>('sto-back').addEventListener('click', () => { state.storagePath.pop(); renderStorage(); });
  element('logs-filter').addEventListener('input', e => { state.logSearch = (e.currentTarget as HTMLInputElement | HTMLSelectElement).value; render(); });
  element('logs-follow').addEventListener('click', () => { state.logFollow = !state.logFollow; render(); });
  element('logs-warn').addEventListener('click', () => { state.logWarnOnly = !state.logWarnOnly; render(); });
  element('logs-clear').addEventListener('click', async () => {
    await api('/v1/dashboard/logs/clear', { method: 'POST' });
    await refreshState();
  });

  element('btn-help').addEventListener('click', () => element('help-modal').classList.remove('hidden'));
  element('help-close').addEventListener('click', () => element('help-modal').classList.add('hidden'));
  element('confirm-cancel').addEventListener('click', closeConfirm);
  element('confirm-ok').addEventListener('click', async () => {
    const fn = state.pendingConfirm;
    closeConfirm();
    if (fn) await fn();
  });

  function keydown(e: KeyboardEvent) {
    const activeTag = (e.composedPath()[0] as HTMLElement)?.tagName;
    if (activeTag === 'INPUT' || activeTag === 'SELECT' || activeTag === 'TEXTAREA') return;
    if (!element('confirm-modal').classList.contains('hidden')) {
      if (e.key === 'Escape') closeConfirm();
      if (e.key === 'Enter') element('confirm-ok').click();
      return;
    }
    const helpOpen = !element('help-modal').classList.contains('hidden');
    if (helpOpen) { element('help-modal').classList.add('hidden'); return; }
    if (e.key === '?') element('help-modal').classList.remove('hidden');
    else if (e.key === 'o') switchTab('overview');
    else if (e.key === 'w') {
      if (state.tab === 'logs') { state.logWarnOnly = !state.logWarnOnly; render(); }
      else switchTab('workers');
    }
    else if (e.key === 'm') switchTab('catalog');
    else if (e.key === 'e') switchTab('engines');
    else if (e.key === 'd') switchTab('storage');
    else if (e.key === 'l') switchTab('logs');
    else if (e.key === 'Escape') {
      if (state.tab === 'storage' && state.storagePath.length) { state.storagePath.pop(); renderStorage(); }
      else switchTab('overview');
    } else if (state.tab === 'catalog') {
      if (e.key === 'b') element('cat-view-btn').click();
      else if (e.key === 's') { const s = element<HTMLSelectElement>('cat-sort'); s.selectedIndex = (s.selectedIndex + 1) % s.options.length; state.catSort = s.value; render(); }
      else if (e.key === 'g') { const t = element<HTMLSelectElement>('cat-task'); t.selectedIndex = (t.selectedIndex + 1) % t.options.length; state.catTask = t.value; render(); }
      else if (e.key === 'z') { const z = element<HTMLSelectElement>('cat-size'); z.selectedIndex = (z.selectedIndex + 1) % z.options.length; state.catSize = z.value; render(); }
      else if (e.key === 'r') refreshAll();
    } else if (state.tab === 'logs') {
      if (e.key === 'f') { state.logFollow = !state.logFollow; render(); }
      else if (e.key === 'c') element('logs-clear').click();
    } else if (e.key === 'r' && state.tab === 'storage') fetchStorage();
    else if (e.key === 'r' && state.tab === 'engines') fetchEngines();
  }
  document.addEventListener('keydown', keydown);
  refreshState();
  const inventory = setInterval(() => {
    if (state.tab !== 'activity' && !document.hidden) refreshState();
  }, 2000);
  const transfer = setInterval(() => {
    if (state.transfer?.active) pollTransfer();
  }, 600);
  return {
    switchTab,
    destroy() {
      document.removeEventListener('keydown', keydown);
      clearInterval(inventory);
      clearInterval(transfer);
    },
  };
}
