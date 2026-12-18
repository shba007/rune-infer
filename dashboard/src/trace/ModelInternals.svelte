<script lang="ts">
  import type { ModelSnapshot } from './view';

  let { snapshot }: { snapshot: ModelSnapshot } = $props();
  let selected = $state(1);
  let tilt = $state(-18);
  let feature = $state(0);
  const layer = $derived(snapshot.layers.find(item => item.layer === selected) ?? snapshot.layers[0]);
  const activation = $derived(layer?.activation);
  const matrix = $derived(layer?.matrix);
  const value = (number: number) => Number(number.toPrecision(5)).toString();

  function pick(next: number) {
    selected = next;
    feature = 0;
  }

  function step(event: KeyboardEvent) {
    const direction = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
    if (!direction) return;
    const next = snapshot.layers[snapshot.layers.findIndex(item => item.layer === layer.layer) + direction];
    if (!next) return;
    event.preventDefault();
    pick(next.layer);
    const root = (event.currentTarget as HTMLElement).getRootNode() as Document | ShadowRoot;
    root.getElementById(`observed-layer-${next.layer}`)?.focus();
  }

  function opacity(sample: number) {
    return .15 + Math.min(.8, Math.sqrt(Math.abs(sample)) * .55);
  }
</script>

<section class="mt-4 grid gap-4 border-t border-(--line) pt-4" aria-label="Captured model internals">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h3 class="font-semibold">Decoder snapshot</h3>
      <p class="muted text-xs">Token ID {snapshot.token_id} · Position {snapshot.token_position} · {snapshot.layers.length} / {snapshot.layer_count} layers observed · {snapshot.context_size.toLocaleString()} context</p>
    </div>
    <label class="muted flex items-center gap-2 text-xs">Orbit<input aria-label="Orbit decoder snapshot" type="range" min="-36" max="35" bind:value={tilt} /></label>
  </div>

  <div class="scene relative overflow-auto rounded-xl" aria-label="3D captured decoder layers">
    <div class="sheets" style:--tilt={`${tilt}deg`}>
      {#each snapshot.layers as item (item.layer)}
        {@const amplitude = item.activation?.values.reduce((max, n) => Math.max(max, Math.abs(n)), 0) ?? 0}
        <button type="button" id={`observed-layer-${item.layer}`} class="layer" class:chosen={layer.layer === item.layer}
          aria-pressed={layer.layer === item.layer} aria-label={`Inspect decoder layer ${item.layer}`}
          style:--level={opacity(amplitude)} onclick={() => pick(item.layer)} onkeydown={step}>
          <span class="sheet" aria-hidden="true">{item.layer}</span>
        </button>
      {/each}
    </div>
  </div>

  <div class="grid gap-3 md:grid-cols-2">
    <div class="rounded-xl bg-(--secondary) p-4">
      <h4 class="mb-2 font-semibold">Layer {layer.layer} · Expert routing</h4>
      {#if layer.expert_ids?.length}
        <div class="grid gap-2">
          {#each layer.expert_ids as expert, index (index)}
            <div class="flex items-center justify-between gap-2 text-sm">
              <code>Expert {expert}</code>
              {#if layer.expert_weights && layer.expert_weights[index] !== undefined}<span class="muted">Weight {value(layer.expert_weights[index])}</span>{/if}
            </div>
          {/each}
        </div>
      {:else}
        <p class="muted text-sm">No expert routing tensor was observed for this layer.</p>
      {/if}
    </div>
    <div class="grid content-start gap-3 rounded-xl bg-(--secondary) p-4">
      <h4 class="font-semibold">Matrix inspector · Layer {layer.layer}</h4>
      {#if activation}
        <div>
          <p class="muted mb-2 text-xs">{activation.tensor} · First {activation.values.length} of {activation.width.toLocaleString()} activation values</p>
          <div class="grid grid-cols-8 gap-1">
            {#each activation.values as sample, index (index)}
              <button class="cell" class:negative={sample < 0} aria-label={`Activation ${index}, ${value(sample)}`}
                aria-pressed={index === feature} style:--level={opacity(sample)} onclick={() => feature = index}>{index}</button>
            {/each}
          </div>
          <p class="muted mt-2 text-xs">Coordinate {feature} · {value(activation.values[feature] ?? 0)}</p>
        </div>
      {/if}
      {#if matrix}
        <div>
          <p class="muted mb-2 text-xs">{matrix.tensor} · {matrix.rows} × {matrix.columns} sample of {matrix.shape[0]} × {matrix.shape[1]}</p>
          <div class="matrix" style:--columns={matrix.columns} role="img" aria-label="Router weight sample">
            {#each matrix.values as sample, index (index)}
              <span class="matrix-cell" class:negative={sample < 0} style:--level={opacity(sample)}
                title={`Row ${Math.floor(index / matrix.columns)}, column ${index % matrix.columns}`}>{value(sample)}</span>
            {/each}
          </div>
        </div>
      {:else}
        <p class="muted text-xs">No router weight sample was captured at this layer.</p>
      {/if}
    </div>
  </div>
</section>

<style>
  .scene { background: radial-gradient(ellipse at center, #413354, #22212b 70%); perspective: 820px; }
  .sheets { display: flex; gap: 2px; justify-content: center; min-width: max-content; padding: 28px 20px; }
  .layer { width: 27px; height: 115px; position: relative; perspective: 260px; }
  .sheet { position: absolute; inset: 0; display: grid; place-items: end center; padding-bottom: 7px;
    pointer-events: none; transform: rotateX(var(--tilt)) rotateY(-24deg); border: 1px solid #8d75b7;
    color: #ede8ff; background: rgba(152,124,207,var(--level)); border-radius: 4px; font: 11px ui-monospace, monospace; }
  .layer.chosen .sheet, .layer:hover .sheet { border-color: #99eed6; background: #34685e;
    transform: translateZ(13px) rotateX(var(--tilt)) rotateY(-24deg); }
  .cell, .matrix-cell { min-width: 0; border-radius: 3px; padding: 5px 2px; text-align: center; font: 11px ui-monospace,monospace;
    background: rgba(96,207,178,var(--level)); color: #f9f9fc; }
  .cell.negative, .matrix-cell.negative { background: rgba(173,128,232,var(--level)); }
  .cell[aria-pressed="true"] { outline: 1px solid #d1c5fc; }
  .matrix { display: grid; grid-template-columns: repeat(var(--columns), minmax(0, 1fr)); gap: 3px; }
  .matrix-cell { overflow: hidden; text-overflow: ellipsis; }
</style>
