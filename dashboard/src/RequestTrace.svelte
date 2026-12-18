<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { duration, number, speed } from './types';
  import type { Model, RequestRecord } from './types';
  import PayloadView from './trace/PayloadView.svelte';
  import ModelInternals from './trace/ModelInternals.svelte';
  import { media, readBody, readModelSnapshot, responseText, streamEvents, tokenProbabilities } from './trace/view';
  import type { CapturedTrace } from './trace/view';

  let { record, model }: { record: RequestRecord; model?: Model } = $props();
  let credential = $state('');
  let trace = $state.raw<CapturedTrace>();
  let error = $state('');
  let pending = $state(false);
  let stage = $state<'request' | 'model' | 'response'>('response');
  let playing = $state(false);
  let cursor = $state(1);
  let token = $state(0);
  let tilt = $state(0);
  const controller = new AbortController();
  const snapshot = $derived(readModelSnapshot(trace?.model_trace));
  const response = $derived(readBody(trace?.response));
  const events = $derived(streamEvents(trace?.response));
  const text = $derived(events.slice(0, cursor).map(responseText).join(''));
  const probability = $derived(tokenProbabilities(events.length ? events.slice(0, cursor) : [response]));
  const selectedToken = $derived(probability[Math.min(token, probability.length - 1)]);
  const inputImage = $derived(media(trace?.request, readBody(trace?.request)).find(source => source.startsWith('data:image/')));
  const nodes = $derived([
    { id: 'request' as const, title: 'Request', label: record.endpoint, detail: trace?.request.bytes !== undefined ? `${number(trace.request.bytes)} bytes observed` : record.started_at },
    { id: 'model' as const, title: 'Model', label: record.model ?? 'Model unavailable', detail: trace?.execution ?? model?.engine ?? model?.locality ?? 'Execution unavailable' },
    { id: 'response' as const, title: 'Response', label: record.status ? `HTTP ${record.status}` : record.phase === 'in_flight' ? 'Awaiting final status' : 'Status unavailable', detail: duration(record.latency_ms) },
  ]);

  async function refresh() {
    if (!credential || pending || controller.signal.aborted) return;
    pending = true;
    try {
      const result = await fetch(`/v1/telemetry/${record.id}/trace`, {
        headers: { Authorization: 'Bearer ' + credential }, cache: 'no-store', signal: controller.signal,
      });
      const body = await result.json();
      if (!result.ok) throw new Error(typeof body.error === 'string' ? body.error : `HTTP ${result.status}`);
      trace = body;
      error = '';
    } catch (cause) {
      if (!controller.signal.aborted) error = cause instanceof Error ? cause.message : 'Trace unavailable.';
    } finally {
      if (!controller.signal.aborted) pending = false;
    }
  }

  onMount(() => {
    const timer = setInterval(() => { if (record.phase === 'in_flight') void refresh(); }, 2000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  });

  $effect(() => {
    const phase = record.phase;
    if (phase) void untrack(refresh);
  });

  $effect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      if (cursor >= events.length) playing = false;
      else cursor++;
    }, 240);
    return () => clearInterval(timer);
  });

  function play() {
    if (playing) { playing = false; return; }
    if (cursor >= events.length) cursor = 1;
    playing = true;
  }

</script>

{#if !trace}
  <form class="flex gap-2 my-4" onsubmit={(event) => { event.preventDefault(); void refresh(); }}>
    <input type="password" autocomplete="off" aria-label="Dashboard trace key" placeholder="Dashboard trace key" bind:value={credential} required />
    <button class="control" disabled={pending}>Unlock trace</button>
  </form>
{/if}

<div class="title-row flex flex-wrap items-end justify-between gap-4">
  <div>
    <a href="#activity" class="muted text-xs">← API activity</a>
    <h1>Request trace</h1>
    <p class="subtitle">Request {record.id} · {record.endpoint}</p>
  </div>
  <span class="pill"><i class={`dot ${record.phase}`}></i>{record.phase.replace('_', ' ')}{record.status ? ` · HTTP ${record.status}` : ''}</span>
</div>

<section class="surface trace-flow" aria-label="Request lifecycle">
  <div class="flex flex-wrap items-center justify-between gap-3 px-4 pt-4">
    <h2 class="font-semibold">Request lifecycle</h2>
    <label class="muted flex items-center gap-2 text-xs">Diagram angle
      <input aria-label="Diagram angle" type="range" min="-24" max="24" bind:value={tilt} />
    </label>
  </div>
  <div class="flow-nodes" style:--tilt={`${tilt}deg`}>
    {#each nodes as node (node.id)}
      <button class="flow-node" class:active={stage === node.id} aria-pressed={stage === node.id} onclick={() => stage = node.id}>
        <span>{node.title}</span><strong>{node.label}</strong><small>{node.detail}</small>
      </button>
    {/each}
  </div>
</section>

<dl class="surface stat-grid my-4 grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6" aria-label="Request measurements">
  <div class="stat"><dt>Total time</dt><dd>{duration(record.latency_ms)}</dd></div>
  <div class="stat"><dt>Response headers</dt><dd>{duration(trace?.response_headers_ms ?? null)}</dd></div>
  <div class="stat"><dt>Decode time</dt><dd>{duration(record.generation_ms)}</dd></div>
  <div class="stat"><dt>Decode speed</dt><dd>{speed(record.tokens_per_second)}</dd></div>
  <div class="stat"><dt>Input tokens</dt><dd>{number(record.prompt_tokens)}</dd></div>
  <div class="stat"><dt>Output tokens</dt><dd>{number(record.completion_tokens)}</dd></div>
</dl>

{#if error}<p class="connection-error" role="status">{error}</p>{/if}
<section class="surface trace-detail p-4 sm:p-5" aria-label="Selected stage">
  {#if stage === 'model'}
    <h2 class="font-semibold">{record.model ?? 'Model unavailable'}</h2>
    <dl class="detail-grid mt-3 grid grid-cols-2 sm:grid-cols-4">
      <div><dt>Engine</dt><dd>{model?.engine ?? 'Unavailable'}</dd></div>
      <div><dt>Execution</dt><dd>{trace?.execution ?? model?.locality ?? 'Unavailable'}</dd></div>
      <div><dt>Inputs</dt><dd>{model?.modalities_in?.join(', ') || 'Unavailable'}</dd></div>
      <div><dt>Outputs</dt><dd>{model?.modalities_out?.join(', ') || 'Unavailable'}</dd></div>
    </dl>
    {#if model?.tasks?.length}<p class="muted mt-3 text-xs">{model.tasks.join(' · ')}</p>{/if}
    {#if snapshot}
      <ModelInternals {snapshot} />
    {:else}
      <p class="muted mt-4 text-sm">This request has no recorded decoder snapshot.</p>
    {/if}
  {:else if !trace && pending}
    <p class="muted" role="status">Loading captured payloads…</p>
  {:else if stage === 'request'}
    <PayloadView body={trace?.request} label="Request body" />
  {:else}
    {#if events.length}
      <div class="grid gap-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="font-semibold">Response stream</h2>
          <span class="muted text-xs">{cursor} / {events.length} captured events</span>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <button class="control" onclick={() => { playing = false; cursor = 1; }}>Restart</button>
          <button class="control" disabled={cursor <= 1} onclick={() => { playing = false; cursor--; }}>Previous</button>
          <button class="control" disabled={events.length <= 1} onclick={play}>{playing ? 'Pause' : 'Play'}</button>
          <button class="control" disabled={cursor >= events.length} onclick={() => { playing = false; cursor++; }}>Next</button>
          <button class="control" disabled={cursor >= events.length} onclick={() => { playing = false; cursor = events.length; }}>Show all</button>
          <input class="min-w-30 flex-1" aria-label="Response event" type="range" min="1" max={events.length}
            bind:value={cursor} oninput={() => playing = false} />
        </div>
        {#if text}<p class="whitespace-pre-wrap break-words rounded-lg bg-(--secondary) p-3">{text}</p>{/if}
        <details open={!text}>
          <summary class="cursor-pointer text-sm">Event {cursor}</summary>
          <pre class="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-all rounded-lg bg-[#191a20] p-3 text-xs">{JSON.stringify(events[cursor - 1], null, 2)}</pre>
        </details>
        {#if trace?.response?.truncated}<p class="text-xs text-(--warn)">The captured stream preview is truncated.</p>{/if}
      </div>
    {:else}
      <PayloadView body={trace?.response} label="Response body" image={inputImage} detection={record.endpoint === '/v1/images/detections'} />
    {/if}
    {#if selectedToken}
      <section class="mt-4 grid gap-2 border-t border-(--line) pt-3" aria-label="Reported token probabilities">
        <label class="flex flex-wrap items-center justify-between gap-2"><strong>Reported token probabilities</strong>
          <select class="control" aria-label="Reported token" bind:value={token}>
            {#each probability as item, index}<option value={index}>{index + 1} · {item.token.trim() || '␣'}</option>{/each}
          </select>
        </label>
        <div class="flex flex-wrap gap-2"><span class="pill">{selectedToken.token.trim() || '␣'} · {(selectedToken.probability * 100).toFixed(1)}%</span>
          {#each selectedToken.alternatives as item}<span class="pill">{item.token.trim() || '␣'} · {(item.probability * 100).toFixed(1)}%</span>{/each}
        </div>
      </section>
    {/if}
  {/if}
  {#if record.phase === 'in_flight' || error}
    <button class="control mt-4" disabled={pending} onclick={refresh}>Refresh payloads</button>
  {/if}
</section>

<style>
  .flow-nodes { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 22px; perspective: 850px; padding: 15px 20px 21px; }
  .trace-flow { background: radial-gradient(ellipse at 46% 84%, #39324c, #232329 68%); }
  .flow-node { position: relative; min-width: 0; display: grid; align-content: center; gap: 4px; transform: rotateX(var(--tilt));
    text-align: start; padding: 15px; border: 1px solid #625778; border-radius: 9px; background: #292737;
    box-shadow: 2px 4px #181720; overflow-wrap: anywhere; }
  .flow-node.active { background: #403650; border-color: var(--accent); }
  .flow-node:not(:last-child)::after { content: '→'; position: absolute; right: -20px; top: calc(50% - .75em); color: var(--accent); pointer-events: none; }
  .flow-node span, .flow-node small { color: var(--muted); font-size: 12px; }
  input { accent-color: var(--accent); }
  .stat dd { font-size: 20px; font-weight: 650; }
  @media (max-width: 540px) {
    .flow-nodes { grid-template-columns: 1fr; gap: 12px; }
    .flow-node:not(:last-child)::after { content: ''; }
  }
</style>
