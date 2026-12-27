<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { api } from './api';
  import { clock, contextUsage, duration, logoStyle, number, outcome, speed, unwrapError, usedTokens } from './types';
  import type { Model, RequestRecord } from './types';
  import ArtifactCard from './trace/ArtifactCard.svelte';
  import { readExchange } from './trace/artifacts';
  import { loadAssets } from './trace/assets';
  import type { Asset } from './trace/assets';
  import PayloadView from './trace/PayloadView.svelte';
  import ModelInternals from './trace/ModelInternals.svelte';
  import { media, readBody, readModelSnapshot, responseText, streamEvents, tokenProbabilities } from './trace/view';
  import type { CapturedTrace } from './trace/view';

  // Everything known about one request. The parent keys this by request.
  let { record, model }: { record: RequestRecord; model?: Model } = $props();
  const result = $derived(outcome(record, model?.context_tokens));
  const phase = $derived(record.phase);
  let trace = $state.raw<CapturedTrace>();
  let error = $state('');
  let pending = $state(false);
  let body = $state<'response' | 'request'>('response');
  let copied = $state('');
  const controller = new AbortController();
  const snapshot = $derived(readModelSnapshot(trace?.model_trace));
  const response = $derived(readBody(trace?.response));
  const events = $derived(streamEvents(trace?.response));
  const text = $derived(events.map(responseText).join(''));
  // The master keeps no error text beside a request, so it is read from the reply.
  const failed = $derived.by(() => {
    if (record.phase !== 'failed') return null;
    for (const part of [response, ...events]) {
      const reported = (part as { error?: { message?: unknown } | string } | null | undefined)?.error;
      const text = typeof reported === 'string' ? reported : reported?.message;
      if (typeof text === 'string' && text) return unwrapError(text);
    }
    if (!trace && !error) return { message: 'Reading what went wrong…', source: '' };
    return { message: record.error_code ? `The request failed with ${record.error_code}.` : 'The request failed.', source: 'Its error message was not captured.' };
  });
  const running = $derived(record.phase === 'in_flight');
  // Only what was reported is listed, so nothing here can be mistaken for zero.
  const row = <T,>(name: string, value: T | null | undefined, text: (value: T) => string) =>
    value === null || value === undefined ? [] : [{ name, text: text(value) }];
  const figures = $derived([
    ...(running && record.started_ms ? row('Running for', Math.max(0, Date.now() - record.started_ms), duration) : row('Total time', record.latency_ms, duration)),
    ...row(record.decode_measured ? 'Decode rate' : 'Throughput (with prompt)', record.tokens_per_second, speed),
    ...row('Input tokens', record.prompt_tokens, number),
    ...row('Output tokens', record.completion_tokens, number),
  ]);
  const measurements = $derived([
    ...row('Time to first token', record.first_token_ms, duration),
    ...row('Response headers', trace?.response_headers_ms, duration),
    ...row('Prompt processing', record.prompt_ms, duration),
    ...row('Prompt rate', record.prompt_tokens_per_second, speed),
    ...row(record.decode_measured ? 'Decode time' : 'Generating (with prompt)', record.generation_ms, duration),
    ...row('Cached prompt tokens', record.cached_tokens, number),
    ...row('Total tokens', usedTokens(record), number),
    ...row('Context used', usedTokens(record), used => contextUsage(used, model?.context_tokens)),
    ...row('Finish reason', record.finish_reason, String),
    ...row('Error code', record.error_code, String),
    ...row('Ran on', trace?.execution ?? model?.locality, String),
  ]);

  // What went in on one side, and what came back on the other.
  const exchange = $derived(readExchange(trace));
  // The banner above already carries the error.
  const parts = $derived(exchange.items.filter(item => !failed || item.title !== 'Error'));
  const sides = $derived([parts.filter(item => item.role === 'input'), parts.filter(item => item.role === 'output')]);
  const silence = $derived(sides[1].length || failed || !trace ? '' : running ? 'Waiting for the reply…' : 'The reply holds nothing that can be shown here.');
  let assets = $state.raw(new Map<string, Asset>());
  let focused = $state('');
  // As many as the 3D inspector draws. A large batch would push everything else far down.
  const FEW = 6;
  let whole = $state(false);
  let conversation = $state<HTMLElement>();
  $effect(() => {
    let current = true;
    void loadAssets(exchange.items).then(loaded => { if (current) assets = loaded; });
    return () => { current = false; };
  });
  /** A click on a part of the scene leads to the same part up here. */
  function focus(id: string) {
    focused = id;
    conversation?.querySelector(`[data-artifact="${id}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
  const probabilities = $derived(tokenProbabilities(events.length ? events : [response]));
  const inputImage = $derived(media(trace?.request, readBody(trace?.request)).find(source => source.startsWith('data:image/')));
  const missing = $derived(!trace ? 'Payloads for this request are not loaded.'
    : trace.execution === 'upstream' ? 'This request ran at an upstream provider, which does not expose model layers.'
    : failed ? 'No layers were recorded for this failed request.'
    : 'No layers were recorded. Only a llama.cpp server built with Rune’s observer records them.');

  // Where the total time went. The rest is queueing, loading and transfer.
  const stages = $derived.by(() => {
    const total = record.latency_ms;
    const measured = record.decode_measured;
    if (!total) return [];
    const parts = [
      { name: 'Prompt', ms: record.prompt_ms ?? 0, color: 'var(--info)' },
      { name: measured ? 'Decode' : 'Generate', ms: (measured ? record.generation_ms : (record.generation_ms ?? 0) - (record.prompt_ms ?? 0)) ?? 0, color: 'var(--good)' },
    ].filter(part => part.ms > 0);
    const other = total - parts.reduce((sum, part) => sum + part.ms, 0);
    if (parts.length && other > 0) parts.push({ name: 'Other', ms: other, color: 'var(--muted)' });
    return parts.map(part => ({ ...part, share: part.ms * 100 / total }));
  });

  async function refresh() {
    if (pending || controller.signal.aborted) return;
    pending = true;
    try {
      trace = await api<CapturedTrace>(`/v1/telemetry/${record.id}/trace`, { signal: controller.signal });
      error = '';
    } catch (cause) {
      if (!controller.signal.aborted) error = cause instanceof Error ? cause.message : 'Trace unavailable.';
    } finally {
      if (!controller.signal.aborted) pending = false;
    }
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(String(record.id));
      copied = 'Copied';
    } catch {
      copied = 'Copy unavailable';
    }
  }

  onMount(() => {
    const timer = setInterval(() => { if (record.phase === 'in_flight') void refresh(); }, 2000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  });

  // Read once on selection and again when the request ends.
  $effect(() => {
    if (phase) void untrack(refresh);
  });
</script>

<div class="detail grid gap-4">
  <header class="grid gap-3">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <span class="pill"><i class={`dot ${result.tone}`}></i>{result.label}{record.status ? ` · HTTP ${record.status}` : ''}</span>
      <span class="muted flex items-center gap-2 text-xs">Request {record.id} · {clock(record)}
        <button class="filter" aria-label="Copy request ID" onclick={copy}>{copied || 'Copy'}</button></span>
    </div>
    <div>
      <p class="eyebrow">{record.method} {record.endpoint}</p>
      <h2 class="title">{#if record.model}<span class="logo" style={logoStyle(record.model)} aria-hidden="true"></span>{/if}{record.model ?? 'Model unavailable'}</h2>
    </div>
    {#if failed}
      <div class="failure">
        <p>{failed.message}</p>
        {#if failed.source}<small>{failed.source}</small>{/if}
      </div>
    {/if}
    <dl class="hero">
      {#each figures as figure (figure.name)}<div><dt>{figure.name}</dt><dd>{figure.text}</dd></div>{/each}
    </dl>
    {#if stages.length}
      <div>
        <div class="timeline" role="img" aria-label={stages.map(stage => `${stage.name} ${duration(stage.ms)}`).join(', ')}>
          {#each stages as stage (stage.name)}<i style:width={`${stage.share}%`} style:background={stage.color}></i>{/each}
        </div>
        <div class="muted mt-1 flex flex-wrap gap-3 text-xs">
          {#each stages as stage (stage.name)}<span><b class="key" style:background={stage.color}></b>{stage.name} {duration(stage.ms)}</span>{/each}
        </div>
      </div>
    {/if}
  </header>

  {#if error}<p class={trace ? 'connection-error !mb-0' : 'card muted'} role="status">{error}</p>{/if}

  {#if parts.length || silence || exchange.notes.length}
    <section bind:this={conversation} class="grid gap-3" aria-label="Prompt and reply">
      {#each exchange.notes as note (note)}<p class="text-xs text-(--warn)" role="status">{note}</p>{/each}
      <div class="exchange grid items-start gap-3">
        {#each sides as side, index (index)}
          {#if side.length || (index && silence)}
            <div class="grid min-w-0 gap-3">
              {#each whole ? side : side.slice(0, FEW) as item (item.id)}<ArtifactCard {item} asset={'source' in item ? assets.get(item.source) : undefined} overlay={assets.get(item.id)?.overlay} focused={focused === item.id} />
              {:else}<p class="card muted">{silence}</p>{/each}
              {#if side.length > FEW && !whole}<button type="button" class="control justify-self-start" onclick={() => whole = true}>Show {side.length - FEW} more</button>{/if}
            </div>
          {/if}
        {/each}
      </div>
    </section>
  {/if}

  {#if measurements.length}
    <dl class="detail-grid grid grid-cols-2 lg:grid-cols-3" aria-label="Request measurements">
      {#each measurements as { name, text } (name)}<div><dt>{name}</dt><dd>{text}</dd></div>{/each}
    </dl>
  {/if}

  <ModelInternals {record} {model} {trace} {snapshot} {missing} {probabilities} items={exchange.items} {assets} onfocus={focus} />

  {#if trace}
    <details class="card" aria-label="Captured payloads">
      <summary class="cursor-pointer font-semibold">Raw request and response</summary>
      <div class="seg mt-2" role="group" aria-label="Payload">
        <button aria-pressed={body === 'response'} onclick={() => body = 'response'}>Response</button>
        <button aria-pressed={body === 'request'} onclick={() => body = 'request'}>Request</button>
      </div>
      {#if body === 'request'}
        <PayloadView body={trace.request} label="Request body" />
      {:else}
        <PayloadView body={trace.response} label="Response body" streamed={text} image={inputImage} detection={record.endpoint === '/v1/images/detections'} />
      {/if}
      {#if record.phase === 'in_flight' || error}
        <button class="control justify-self-start" disabled={pending} onclick={refresh}>Refresh payloads</button>
      {/if}
    </details>
  {/if}
</div>
