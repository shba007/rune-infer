<script lang="ts">
  import { onMount } from 'svelte';
  import RequestTrace from './RequestTrace.svelte';
  import { duration, number, speed } from './types';
  import type { Model, Phase, RequestRecord, Worker } from './types';

  const phases: {value: Phase | 'all'; label: string}[] = [
    {value: 'all', label: 'All'}, {value: 'in_flight', label: 'In flight'},
    {value: 'completed', label: 'Completed'}, {value: 'failed', label: 'Errors'},
    {value: 'cancelled', label: 'Cancelled'},
  ];
  const phaseName = (phase: Phase) => phase === 'failed' ? 'Failed' : phases.find(item => item.value === phase)?.label;
  function traceIdFromLocation() {
    const id = Number(/^#request-trace\/([1-9]\d*)$/.exec(location.hash)?.[1]);
    return Number.isSafeInteger(id) ? id : undefined;
  }
  let traceId = $state(traceIdFromLocation());
  let records = $state<RequestRecord[]>([]);
  let workers = $state<Worker[]>([]);
  let models = $state<Model[]>([]);
  let inventoryError = $state('');
  let error = $state('');
  let base = $state('');
  let limit = $state(0);
  let pending = $state(false);
  let paused = $state(false);
  let ready = $state(false);
  let filter = $state<Phase | 'all'>('all');
  let query = $state('');
  let model = $state('');
  let selectedId = $state<number>();
  let refreshedAt = $state('');
  const paths = $derived([...new Set(records.flatMap(record => record.model ? [record.model] : []))].sort());
  const counts = $derived(Object.fromEntries(phases.map(({ value }) => [
    value, value === 'all' ? records.length : records.filter(record => record.phase === value).length,
  ])));
  const filtered = $derived(records.filter(record => {
    const term = query.trim().toLowerCase();
    return (filter === 'all' || record.phase === filter) && (!model || record.model === model)
      && (!term || `${record.endpoint} ${record.model ?? ''} ${record.status ?? ''} ${record.id}`.toLowerCase().includes(term));
  }));
  const selected = $derived(filtered.find(record => record.id === selectedId));
  const traced = $derived(records.find(record => record.id === traceId));
  const finished = $derived(records.filter(record => record.latency_ms !== null));
  const average = $derived(finished.length ? finished.reduce((sum, row) => sum + (row.latency_ms ?? 0), 0) / finished.length : null);
  const decoding = $derived(records.filter(row => row.tokens_per_second !== null));
  const averageSpeed = $derived(decoding.length ? decoding.reduce((sum, row) => sum + (row.tokens_per_second ?? 0), 0) / decoding.length : null);
  const input = $derived(records.reduce((sum, row) => sum + (row.prompt_tokens ?? 0), 0));
  const output = $derived(records.reduce((sum, row) => sum + (row.completion_tokens ?? 0), 0));
  const stats = $derived([
    { name: 'In flight', value: ready ? number(counts.in_flight) : '—', detail: 'Active inference' },
    { name: 'Requests', value: ready ? number(records.length) : '—', detail: 'Recent history' },
    { name: 'Errors', value: ready ? number(counts.failed) : '—', detail: finished.length ? `${Math.round(counts.failed * 100 / finished.length)}% of finished` : 'Finished requests' },
    { name: 'Avg. latency', value: duration(average === null ? null : Math.round(average)), detail: 'Across finished requests' },
    { name: 'Generation speed', value: speed(averageSpeed), detail: 'Mean reported decode rate' },
    { name: 'Tokens', value: input || output ? number(input + output) : '—', detail: input || output ? `${number(input)} in · ${number(output)} out` : 'Reported token usage' },
  ]);

  async function get<T>(resource: string) {
    const response = await fetch(`/api/${resource}`, { cache: 'no-store' });
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.error === 'string' ? body.error : `HTTP ${response.status}`);
    return { data: body as T, base: response.headers.get('X-Rune-Base-Url') ?? '' };
  }

  async function refresh(includeInventory = false) {
    if (pending) return;
    pending = true;
    const telemetry = get<{data: RequestRecord[]; limit: number}>('telemetry').then(({data, base: url}) => {
      records = data.data;
      limit = data.limit;
      base = url;
      ready = true;
      refreshedAt = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      error = '';
    }).catch((cause: Error) => { error = cause.message; });
    const inventory = includeInventory ? Promise.all([
      get<{data: Model[]}>('models'), get<{data: Worker[]}>('workers'),
    ]).then(([available, registered]) => {
      models = available.data.data;
      workers = registered.data.data;
      inventoryError = '';
    }).catch((cause: Error) => { inventoryError = cause.message; }) : undefined;
    await Promise.all([telemetry, inventory]);
    pending = false;
  }

  onMount(() => {
    void refresh(true);
    let ticks = 0;
    const timer = window.setInterval(() => {
      if (!paused && !document.hidden) void refresh(++ticks % 5 === 0);
    }, 2000);
    const syncTab = () => { traceId = traceIdFromLocation(); };
    window.addEventListener('hashchange', syncTab);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('hashchange', syncTab);
    };
  });

  function moveSelection(event: KeyboardEvent, index: number) {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const next = filtered[index + (event.key === 'ArrowDown' ? 1 : -1)];
    if (!next) return;
    event.preventDefault();
    selectedId = next.id;
    document.getElementById(`request-${next.id}`)?.focus();
  }
</script>

<header class="topbar">
  <div class="bar-inner flex items-center justify-between gap-5">
    <div class="brand flex items-center gap-3"><span class="mark" aria-hidden="true">R</span> Rune Infer <span class="muted font-normal hidden sm:inline">Dashboard</span></div>
    <nav aria-label="Dashboard" class="flex gap-1">
      <a href="#activity" aria-current={traceId === undefined ? 'page' : undefined}>API activity</a>
      {#if traceId !== undefined}<a href={`#request-trace/${traceId}`} aria-current="page">Request trace</a>{/if}
    </nav>
  </div>
</header>

<main class="page mx-auto">
  {#if traceId !== undefined}
    {#if traced}
      {#key traced.id}<RequestTrace record={traced} model={models.find(entry => entry.id === traced?.model)} />{/key}
    {:else}
      <a class="control" href="#activity">Back to API activity</a>
      <p class="mt-4 muted">{ready ? 'This request is outside the recent history window.' : error || 'Loading request history…'}</p>
    {/if}
  {:else}
    <div class="title-row flex flex-wrap justify-between items-end gap-4">
      <div>
        <h1>API activity</h1>
        <p class="subtitle">Watch inference requests and inspect their timing and token usage.</p>
      </div>
      <span class="pill"><i class:live={ready && !error && !paused}></i>{error ? 'Connection issue' : paused ? 'Paused' : ready ? 'Live' : 'Connecting'}</span>
    </div>

    <section class="surface connection flex flex-wrap items-center justify-between gap-5" aria-label="Master connection">
      <div class="flex items-center gap-3 min-w-0">
        <span class="api-mark" aria-hidden="true">API</span>
        <div class="min-w-0"><div class="muted text-xs">Base URL</div><code class="base-url">{base || 'Waiting for the master'}</code></div>
      </div>
      <div class="flex flex-wrap items-center gap-3">
        {#if inventoryError}<span class="muted text-xs">Inventory unavailable</span>
        {:else if ready}<span class="muted text-xs">{models.length} available {models.length === 1 ? 'model' : 'models'} · {workers.length} {workers.length === 1 ? 'worker' : 'workers'}</span>{/if}
        <button class="control" onclick={() => { paused = !paused; if (!paused) void refresh(true); }}>{paused ? 'Resume' : 'Pause'}</button>
        <button class="control" disabled={pending} onclick={() => refresh(true)}>Refresh</button>
      </div>
    </section>

    {#if error}<p class="connection-error" role="status">{error}{ready ? ' Showing the last successful refresh.' : ''}</p>{/if}

    <section class="surface stat-grid grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6" aria-label="Inference totals">
      {#each stats as stat (stat.name)}
        <div class="stat"><span>{stat.name}</span><strong>{stat.value}</strong><small>{stat.detail}</small></div>
      {/each}
    </section>

    <section class="surface requests" aria-label="Recent inference requests">
      <div class="filters flex flex-wrap items-center gap-2">
        <input type="search" aria-label="Search requests" placeholder="Search requests" bind:value={query} />
        <div class="flex flex-wrap gap-1" role="group" aria-label="Request status">
          {#each phases as option (option.value)}
            <button class="filter" class:chosen={filter === option.value} aria-pressed={filter === option.value} onclick={() => filter = option.value}>
              {option.label}{#if option.value !== 'all' && counts[option.value]} <span>{counts[option.value]}</span>{/if}
            </button>
          {/each}
        </div>
        <select aria-label="Filter by model" bind:value={model}>
          <option value="">All models</option>
          {#each paths as path (path)}<option value={path}>{path}</option>{/each}
        </select>
      </div>

      <div class="request-workspace">
        <div class="request-list" aria-label="Request history">
          {#each filtered as record, index (record.id)}
            <button id={`request-${record.id}`} class="request-row" class:chosen={selectedId === record.id}
              aria-pressed={selectedId === record.id} onclick={() => selectedId = record.id}
              onkeydown={(event) => moveSelection(event, index)}>
              <span class="request-title"><i class={`dot ${record.phase}`}></i><strong>{record.endpoint}</strong><time>{record.started_at}</time></span>
              <span class="request-model">{record.model ?? 'Model unavailable'}</span>
              <span class="request-meta">{phaseName(record.phase)}{#if record.status} · {record.status}{/if}{#if record.latency_ms !== null} · {duration(record.latency_ms)}{/if}{#if record.tokens_per_second !== null} · {speed(record.tokens_per_second)}{/if}</span>
            </button>
          {:else}
            <p class="list-empty">{!ready ? 'Waiting for telemetry' : records.length ? 'No requests match these filters.' : 'No inference requests yet.'}</p>
          {/each}
        </div>

        <div class="request-detail">
          {#if selected}
            <div class="flex items-center justify-between gap-3 flex-wrap">
              <span class="pill"><i class={`dot ${selected.phase}`}></i>{phaseName(selected.phase)}{selected.status ? ` · HTTP ${selected.status}` : ''}</span>
              <a class="control" href={`#request-trace/${selected.id}`}>Open request trace →</a>
            </div>
            <h2 class="endpoint-title"><small>POST</small> {selected.endpoint}</h2>
            <p class="muted break-all">{selected.model ?? 'Model unavailable'}</p>
            <h3>Timing</h3>
            <dl class="detail-grid grid grid-cols-2 lg:grid-cols-4">
              <div><dt>Started</dt><dd>{selected.started_at}</dd></div>
              <div><dt>Total time</dt><dd>{duration(selected.latency_ms)}</dd></div>
              <div><dt>Generating</dt><dd>{duration(selected.generation_ms)}</dd></div>
              <div><dt>Decode speed</dt><dd>{speed(selected.tokens_per_second)}</dd></div>
            </dl>
            <h3>Token usage</h3>
            <dl class="detail-grid grid grid-cols-3">
              <div><dt>Input</dt><dd>{number(selected.prompt_tokens)}</dd></div>
              <div><dt>Output</dt><dd>{number(selected.completion_tokens)}</dd></div>
              <div><dt>Total</dt><dd>{number(selected.prompt_tokens === null && selected.completion_tokens === null ? null : (selected.prompt_tokens ?? 0) + (selected.completion_tokens ?? 0))}</dd></div>
            </dl>
            {#if selected.prompt_tokens && selected.completion_tokens}
              <div class="token-split" aria-label="Input and output token proportions" role="img" style:--input={`${selected.prompt_tokens * 100 / (selected.prompt_tokens + selected.completion_tokens)}%`}></div>
            {/if}
          {:else}
            <div class="detail-empty">
              <span aria-hidden="true">▤</span>
              <p>Select a request to inspect it.</p>
              <small>{records.length ? 'Use ↑ or ↓ to move through the list.' : 'New inference requests appear here automatically.'}</small>
            </div>
          {/if}
        </div>
      </div>
    </section>
    {#if ready}<p class="footnote">{limit}-request in-memory window · Last refreshed {refreshedAt}</p>{/if}
  {/if}
</main>
