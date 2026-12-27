<script lang="ts">
  import { onMount } from 'svelte';
  import { api, masterOrigin } from './api';
  import { go, place, settle } from './place';
  import RequestDetail from './RequestDetail.svelte';
  import { clock, duration, logoStyle, number, outcome, speed } from './types';
  import type { Model, Phase, RequestRecord } from './types';

  const phases: {value: Phase | 'all'; label: string}[] = [
    {value: 'all', label: 'All'}, {value: 'in_flight', label: 'In flight'},
    {value: 'completed', label: 'Completed'}, {value: 'failed', label: 'Errors'},
    {value: 'cancelled', label: 'Cancelled'},
  ];
  /** The request in the address, if any. */
  function linkedId() {
    const { tab, item } = place();
    return tab === 'activity' && /^[1-9]\d*$/.test(item ?? '') ? Number(item) : undefined;
  }
  /** The newest request is shown until another one is chosen. */
  function showNewest() {
    selectedId = records[0]?.id;
    seen = selectedId ?? 0;
    if (selectedId && place().tab === 'activity') settle('activity', selectedId);
  }
  let records = $state<RequestRecord[]>([]);
  let models = $state<Model[]>([]);
  let error = $state('');
  let copied = $state(false);
  let limit = $state(0);
  let pending = $state(false);
  let paused = $state(false);
  let ready = $state(false);
  let filter = $state<Phase | 'all'>('all');
  let query = $state('');
  let model = $state('');
  let selectedId = $state<number | undefined>(linkedId());
  /** The newest request there was when one was last chosen. */
  let seen = $state(0);
  const paths = $derived([...new Set(records.flatMap(record => record.model ? [record.model] : []))].sort());
  const counts = $derived(Object.fromEntries(phases.map(({ value }) => [
    value, value === 'all' ? records.length : records.filter(record => record.phase === value).length,
  ])));
  const filtered = $derived(records.filter(record => {
    const term = query.trim().toLowerCase();
    return (filter === 'all' || record.phase === filter) && (!model || record.model === model)
      && (!term || `${record.endpoint} ${record.model ?? ''} ${record.status ?? ''} ${record.id}`.toLowerCase().includes(term));
  }));
  // Newer requests are offered and never take the place of the one being read.
  const fresh = $derived(seen ? filtered.filter(record => record.id > seen).length : 0);
  const selected = $derived(filtered.find(record => record.id === selectedId));
  const contexts = $derived(new Map(models.map(entry => [entry.id, entry.context_tokens])));
  const contextOf = (record: RequestRecord) => contexts.get(record.model ?? '');
  const finished = $derived(records.filter(record => record.latency_ms !== null));
  const average = $derived(finished.length ? finished.reduce((sum, row) => sum + (row.latency_ms ?? 0), 0) / finished.length : null);
  const decoding = $derived(records.filter(row => row.tokens_per_second !== null));
  const averageSpeed = $derived(decoding.length ? decoding.reduce((sum, row) => sum + (row.tokens_per_second ?? 0), 0) / decoding.length : null);
  const input = $derived(records.reduce((sum, row) => sum + (row.prompt_tokens ?? 0), 0));
  const output = $derived(records.reduce((sum, row) => sum + (row.completion_tokens ?? 0), 0));
  const stats = $derived([
    { name: 'Running', value: ready ? number(counts.in_flight) : '—', detail: `${number(records.length)} in the last ${number(limit)}` },
    { name: 'Errors', value: ready ? number(counts.failed) : '—', detail: finished.length ? `${Math.round(counts.failed * 100 / finished.length)}% of finished` : 'none finished yet' },
    { name: 'Average time', value: duration(average === null ? null : Math.round(average)), detail: 'per finished request' },
    { name: 'Average speed', value: speed(averageSpeed), detail: 'while generating' },
    { name: 'Tokens', value: input || output ? number(input + output) : '—', detail: input || output ? `${number(input)} in · ${number(output)} out` : 'none reported yet' },
  ]);

  const controller = new AbortController();
  const { signal } = controller;
  async function refresh(includeInventory = false) {
    if (pending || signal.aborted) return;
    pending = true;
    const telemetry = api<{data: RequestRecord[]; limit: number}>('/v1/telemetry', { signal }).then(data => {
      records = data.data;
      limit = data.limit;
      ready = true;
      if (selectedId === undefined) showNewest();
      else if (!seen) seen = records[0]?.id ?? 0;
      error = '';
    }).catch((cause: Error) => { error = cause.message; });
    // Models only add context sizes, so a failed read leaves the page working.
    const inventory = includeInventory ? api<{data: Model[]}>('/v1/models', { signal })
      .then(available => { models = available.data; }).catch(() => {}) : undefined;
    await Promise.all([telemetry, inventory]);
    pending = false;
  }

  onMount(() => {
    const resume = () => { if (!document.hidden && !paused) void refresh(true); };
    resume();
    document.addEventListener('visibilitychange', resume);
    let ticks = 0;
    const timer = window.setInterval(() => {
      if (!paused && !document.hidden) void refresh(++ticks % 5 === 0);
    }, 2000);
    const follow = () => {
      if (place().tab !== 'activity') return;
      selectedId = linkedId();
      if (selectedId === undefined) showNewest();
      else seen = records[0]?.id ?? 0;
    };
    window.addEventListener('hashchange', follow);
    return () => {
      controller.abort();
      document.removeEventListener('visibilitychange', resume);
      window.clearInterval(timer);
      window.removeEventListener('hashchange', follow);
    };
  });

  async function copyBase() {
    try { await navigator.clipboard.writeText(masterOrigin + '/v1'); } catch { return; }
    copied = true;
    setTimeout(() => copied = false, 1500);
  }

  function moveSelection(event: KeyboardEvent, index: number) {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const next = filtered[index + (event.key === 'ArrowDown' ? 1 : -1)];
    if (!next) return;
    event.preventDefault();
    go('activity', next.id, true);
    const root = (event.currentTarget as HTMLElement).getRootNode() as Document | ShadowRoot;
    root.getElementById(`request-${next.id}`)?.focus();
  }
</script>


<main>
    <header class="page-head">
      <div>
        <h1>API activity <span class="pill"><i class={`dot ${error ? 'failed' : paused ? 'limited' : ready ? 'live' : ''}`}></i>{error ? 'Connection issue' : paused ? 'Paused' : ready ? 'Live' : 'Connecting'}</span></h1>
        <p>Watch requests arrive and look inside each one.</p>
      </div>
      <div class="tools">
        <button class="control" title="Copy the address for OpenAI and Anthropic clients" onclick={copyBase}>{copied ? 'Copied' : masterOrigin + '/v1'}</button>
        <button class="switch" role="switch" aria-checked={!paused} onclick={() => { paused = !paused; if (!paused) void refresh(true); }}>Live <i></i></button>
      </div>
    </header>

    {#if error}<p class="connection-error" role="status">{error}{ready ? ' Showing the last successful refresh.' : ''}</p>{/if}

    <section class="surface stat-grid grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5" aria-label="Totals">
      {#each stats as stat (stat.name)}
        <div class="stat"><span>{stat.name}</span><strong>{stat.value}</strong><small>{stat.detail}</small></div>
      {/each}
    </section>

    <section class="surface requests" aria-label="Recent inference requests">
      <div class="filters flex flex-wrap items-center gap-2">
        <input type="search" aria-label="Search requests" placeholder="Search requests" bind:value={query} />
        <div class="seg flex-wrap" role="group" aria-label="Request status">
          {#each phases as option (option.value)}
            <button aria-pressed={filter === option.value} onclick={() => filter = option.value}>
              {option.label}{#if option.value !== 'all' && counts[option.value]}<span class="muted ms-1.5">{counts[option.value]}</span>{/if}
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
          {#if fresh}<button class="fresh" onclick={() => go('activity', filtered[0].id)}>{fresh} new {fresh === 1 ? 'request' : 'requests'} · Show newest</button>{/if}
          {#each filtered as record, index (record.id)}
            <button id={`request-${record.id}`} class="request-row" class:chosen={selectedId === record.id}
              aria-pressed={selectedId === record.id} onclick={() => go('activity', record.id)}
              onkeydown={(event) => moveSelection(event, index)}>
              <span class="request-title"><i class={`dot ${outcome(record, contextOf(record)).tone}`}></i><strong>{record.endpoint}</strong><time>{clock(record)}</time></span>
              <span class="request-model">{#if record.model}<span class="logo" style={logoStyle(record.model)} aria-hidden="true"></span>{/if}{record.model ?? 'No model named'}</span>
              <span class="request-meta">{[outcome(record, contextOf(record)).label, record.status !== 200 && record.status, record.latency_ms !== null && duration(record.latency_ms), record.tokens_per_second !== null && speed(record.tokens_per_second)].filter(Boolean).join(' · ')}</span>
            </button>
          {:else}
            <p class="list-empty">{!ready ? 'Waiting for telemetry' : records.length ? 'No requests match these filters.' : 'No inference requests yet.'}</p>
          {/each}
        </div>

        <div class="request-detail">
          {#if selected}
            {#key selected.id}
              <RequestDetail record={selected} model={models.find(entry => entry.id === selected?.model)} />
            {/key}
          {:else}
            <div class="detail-empty">
              <p>{!ready || selectedId === undefined ? 'Select a request to inspect it.' : records.some(record => record.id === selectedId) ? `Request ${selectedId} is hidden by these filters.` : `Request ${selectedId} is no longer kept by this master.`}</p>
              <small>{records.length ? 'Use ↑ or ↓ to move through the list.' : 'New inference requests appear here automatically.'}</small>
            </div>
          {/if}
        </div>
      </div>
    </section>
</main>
