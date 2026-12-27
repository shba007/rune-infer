<script lang="ts">
  import { logoStyle, number } from '../types';
  import type { Model, RequestRecord } from '../types';
  import Stage from './Stage.svelte';
  import type { Artifact } from './artifacts';
  import type { Asset } from './assets';
  import { layerScene, modelScene } from './scene';
  import type { CapturedTrace, ModelSnapshot, Sample, TokenProbability } from './view';

  let { record, model, trace, snapshot, missing, probabilities, items, assets, onfocus }: {
    record: RequestRecord;
    model?: Model;
    trace?: CapturedTrace;
    snapshot?: ModelSnapshot;
    /** Why there are no layers to show. */
    missing: string;
    probabilities: TokenProbability[];
    items: Artifact[];
    assets: Map<string, Asset>;
    /** A part of the exchange was chosen in the scene. */
    onfocus: (id: string) => void;
  } = $props();

  // It starts open only when there are layers to look into, until the reader decides.
  let choice = $state<boolean>();
  const open = $derived(choice ?? !!snapshot);

  let width = $state(0);
  const stacked = $derived(width > 0 && width < 600);
  let view = $state<'model' | 'layer'>('model');
  let selected = $state(0);
  let entry = $state(0);
  let head = $state(0);
  let feature = $state(0);
  let expert = $state(0);
  let weight = $state(0);
  let token = $state(0);
  let panels = $state<HTMLElement>();

  const layer = $derived(snapshot?.layers.find(item => item.layer === selected) ?? snapshot?.layers[0]);
  const position = $derived(snapshot && layer ? snapshot.layers.indexOf(layer) : -1);
  const matrix = $derived(layer?.matrix);
  const experts = $derived(layer?.expert_ids ?? []);
  const routed = $derived(!!snapshot?.layers.some(item => item.expert_ids));
  const inside = $derived(view === 'layer' && !!layer);
  const probability = $derived(probabilities[Math.min(token, probabilities.length - 1)]);
  const value = (number: number) => Number(number.toPrecision(5)).toString();
  // Colour is relative to the largest value in the same sample, so that small values stay apart.
  const peak = (values: number[]) => values.reduce((max, n) => Math.max(max, Math.abs(n)), 0);
  const opacity = (sample: number, max: number) => .14 + (max ? .76 * Math.abs(sample) / max : 0);
  const matrixPeak = $derived(peak(matrix?.values ?? []));
  const encoder = $derived(snapshot?.encoder);
  const encoderPeak = $derived(peak(encoder?.layers.map(item => peak(item.strengths)) ?? []));

  // The record is read again every few seconds. Deriving the few values the scene
  // needs keeps it from being rebuilt each time.
  const name = $derived(record.model ?? 'Model unavailable');
  const count = (tokens: number | null) => tokens === null ? 'nothing captured' : `${number(tokens)} tokens`;
  const input = $derived(count(record.prompt_tokens));
  const output = $derived(count(record.completion_tokens));
  const scene = $derived(inside && layer
    ? layerScene({ layer, head, feature, expert, weight })
    : modelScene({ items, assets, probabilities, snapshot, selected: layer?.layer, name, input, output, stacked }));

  function pick(next: number) {
    selected = next;
    head = feature = expert = weight = 0;
  }
  function step(by: number) {
    const next = snapshot?.layers[position + by];
    if (next) pick(next.layer);
  }

  /** A click in the scene moves the panels to the same part. */
  function choose(id: string) {
    const [kind, text] = id.split(':');
    const index = Number(text);
    if (kind === 'layer') {
      if (layer?.layer === index) view = 'layer';
      else pick(index);
    } else if (kind === 'weight') weight = index;
    else if (kind === 'expert') expert = index;
    else if (kind === 'attention') head = index;
    else if (kind === 'feature') feature = index;
    else if (kind === 'whole') panels?.querySelector(`[data-part="${text}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    else onfocus(id);
  }
</script>

{#snippet likely(text: string, probability: number, first: boolean)}
  <div class="bar">
    <code>{text.trim() || '␣'}</code>
    <span><i class:first style:width={`${probability * 100}%`}></i></span>
    <span class="muted">{(probability * 100).toFixed(1)}%</span>
  </div>
{/snippet}

{#snippet samples(sample: Sample | undefined, name: string, chosen: number, choose: (index: number) => void)}
  {#if sample}
    {@const top = peak(sample.values)}
    <p class="muted text-xs">{sample.tensor} · First {sample.values.length} of {number(sample.width)} values</p>
    <div class="grid grid-cols-8 gap-1">
      {#each sample.values as amount, index (index)}
        <button type="button" class="cell" class:negative={amount < 0} aria-label={`${name} ${index}, ${value(amount)}`}
          aria-pressed={index === chosen} style:--level={opacity(amount, top)} onclick={() => choose(index)}>{index}</button>
      {/each}
    </div>
    <p class="muted text-xs">Value {chosen} · {value(sample.values[chosen] ?? 0)}</p>
  {:else}
    <p class="muted text-sm">Not recorded for this layer.</p>
  {/if}
{/snippet}

<details class="card" {open} bind:clientWidth={width}>
  <summary class="cursor-pointer" onclick={event => { event.preventDefault(); choice = !open; }}>
    <strong class="font-semibold">3D inspector</strong>
    <span class="muted ms-2 text-xs">{snapshot ? `${snapshot.layers.length} of ${snapshot.layer_count} layers recorded` : missing}</span>
  </summary>
  {#if open}
  <section class="grid gap-3" aria-label="3D inspector">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <p class="muted text-xs">
      <span class="logo" style={logoStyle(name)} aria-hidden="true"></span>{[model?.engine, trace?.execution ?? model?.locality].filter(Boolean).join(' · ') || name}
      {#if model?.modalities_in?.length && model.modalities_out?.length} · {model.modalities_in.join(', ')} → {model.modalities_out.join(', ')}{/if}
      {#if snapshot} · {number(snapshot.context_size)} context{/if}
    </p>
    {#if snapshot}
      <div class="seg" role="group" aria-label="Inspector view">
        <button type="button" aria-pressed={!inside} onclick={() => view = 'model'}>Model</button>
        <button type="button" aria-pressed={inside} onclick={() => view = 'layer'}>Layer {layer?.layer}</button>
      </div>
    {/if}
  </div>

  <Stage {scene} view={inside ? 'layer' : 'model'} yaw={inside ? -.85 : -.5} onpick={choose}
    label={inside ? `Inside decoder layer ${layer?.layer}` : `${name} in 3D`} />

  {#if snapshot && layer}
    <div class="flex flex-wrap items-center gap-2">
      <button type="button" class="control" aria-label="Previous recorded layer" disabled={position <= 0} onclick={() => step(-1)}>‹</button>
      <label class="flex items-center gap-2">Layer
        <select class="control" value={layer.layer} onchange={(event) => pick(Number(event.currentTarget.value))}>
          {#each snapshot.layers as item (item.layer)}<option value={item.layer}>{item.layer}</option>{/each}
        </select>
        <span class="muted">of {snapshot.layer_count}</span>
      </label>
      <button type="button" class="control" aria-label="Next recorded layer" disabled={position >= snapshot.layers.length - 1} onclick={() => step(1)}>›</button>
      <span class="muted text-xs">One forward pass, at token {snapshot.token_id}, position {snapshot.token_position}. Dashed parts were not recorded.</span>
    </div>

    <div class="grid gap-3 md:grid-cols-2" bind:this={panels}>
      {#if !inside}
        {#if encoder}
          <div class="card scroll-mt-16" data-part="encoder">
            <h3>Media encoder</h3>
            <p class="muted text-xs">Signal strength in {encoder.layers[0].strengths.length} of {number(encoder.patches)} patches, one row a layer. Each row is shaded against its own strongest patch, because the signal grows from layer to layer.</p>
            <div class="grid gap-px" aria-hidden="true">
              {#each encoder.layers as item (item.layer)}
                {@const top = peak(item.strengths)}
                <div class="flex gap-px">{#each item.strengths as strength}<i class="patch" title={`Layer ${item.layer}: ${value(strength)}`} style:--level={opacity(strength, top)}></i>{/each}</div>
              {/each}
            </div>
            <p class="muted text-xs">{encoder.layers.length} layers, {number(encoder.width)} values wide. Strongest: {value(encoderPeak)}</p>
          </div>
        {/if}
        {#if snapshot.embedding}
          <div class="card scroll-mt-16" data-part="embedding"><h3>Embedding</h3>{@render samples(snapshot.embedding, 'Embedding', entry, index => entry = index)}</div>
        {/if}
        {#if snapshot.head}
          <div class="card scroll-mt-16" data-part="head">
            <h3>Next token</h3>
            <p class="muted text-xs">Likeliest of {number(snapshot.head.vocabulary)}, before temperature and other sampling settings</p>
            {#each snapshot.head.tokens as item, index (item.id)}{@render likely(item.text, item.probability, index === 0)}{/each}
          </div>
        {/if}
      {/if}
      <div class="card">
        <h3>Attention output</h3>
        {@render samples(layer.attention, 'Attention', head, index => head = index)}
      </div>
      {#if routed}
        <div class="card">
          <h3>Expert routing</h3>
          {#if experts.length}
            <div class="grid gap-x-2 grid-cols-[repeat(auto-fill,minmax(min(230px,100%),1fr))]">
              {#each experts as id, index (index)}
                <button type="button" class="row" aria-pressed={index === expert} onclick={() => expert = index}>
                  <code>Expert {id}</code>
                  {#if layer.expert_weights?.[index] !== undefined}<span class="muted">Weight {value(layer.expert_weights[index])}</span>{/if}
                </button>
              {/each}
            </div>
          {:else}
            <p class="muted text-sm">No expert routing tensor was recorded for this layer.</p>
          {/if}
        </div>
      {/if}

      <div class="card">
        <h3>Feed-forward output</h3>
        {@render samples(layer.activation, 'Feed-forward', feature, index => feature = index)}
      </div>

      {#if routed}
        <div class="card">
          <h3>Router weights</h3>
          {#if matrix}
            <p class="muted text-xs">{matrix.tensor} · {matrix.rows} × {matrix.columns} sample of {matrix.shape[0]} × {matrix.shape[1]}</p>
            <div class="grid gap-[3px]" style:grid-template-columns={`repeat(${matrix.columns}, minmax(0, 1fr))`}>
              {#each matrix.values as sample, index (index)}
                <button type="button" class="cell" class:negative={sample < 0} aria-pressed={index === weight} style:--level={opacity(sample, matrixPeak)}
                  aria-label={`Row ${Math.floor(index / matrix.columns)}, column ${index % matrix.columns}, ${value(sample)}`}
                  onclick={() => weight = index}>{sample.toPrecision(2)}</button>
              {/each}
            </div>
            <p class="muted text-xs">Row {Math.floor(weight / matrix.columns)}, column {weight % matrix.columns} · {value(matrix.values[weight] ?? 0)}</p>
          {:else}
            <p class="muted text-sm">Router weights are sampled only at the first, middle and last layers.</p>
          {/if}
        </div>
      {:else}
        <p class="muted card text-sm">No layer recorded expert routing, which is normal for a model without experts.</p>
      {/if}
    </div>
  {/if}

  </section>
  {/if}
</details>

  {#if probability}
    <div class="card">
      <label class="flex flex-wrap items-center justify-between gap-2"><strong>Token probabilities from the response</strong>
        <select class="control" aria-label="Reported token" bind:value={token}>
          {#each probabilities as item, index}<option value={index}>{index + 1} · {item.token.trim() || '␣'}</option>{/each}
        </select>
      </label>
      {#each [probability, ...probability.alternatives.filter(item => item.token !== probability.token)] as item, index (index)}
        {@render likely(item.token, item.probability, index === 0)}
      {/each}
    </div>
  {/if}

<style>
  .cell { min-width: 0; padding: 5px 2px; overflow: hidden; border-radius: 4px; text-align: center; font: 12px var(--mono); color: var(--text);
    background: rgba(60,195,145,var(--level)); }
  .cell.negative { background: rgba(232,139,196,var(--level)); }
  .cell[aria-pressed="true"] { outline: 2px solid #fff; }
  .patch { flex: 1; height: 5px; background: rgba(128,181,255,var(--level)); }
  .row { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 5px 9px; border-radius: 8px; border: 1px solid transparent; text-align: start; }
  .row[aria-pressed="true"] { border-color: var(--accent); background: var(--well); }
  .bar { display: grid; grid-template-columns: minmax(60px, 140px) minmax(0, 1fr) 52px; gap: 10px; align-items: center; font-size: 12px; }
  .bar code { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar > span:nth-child(2) { height: 6px; border-radius: 3px; background: var(--line); overflow: hidden; }
  .bar i { display: block; height: 100%; background: #777; }
  .bar i.first { background: var(--warn); }
  .bar > span:last-child { text-align: end; }
</style>
