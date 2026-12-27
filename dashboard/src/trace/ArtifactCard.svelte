<script lang="ts">
  import type { Artifact } from './artifacts';
  import { classHue, HUES } from './assets';
  import type { Asset } from './assets';

  // The same values as one part of the scene, as text a screen reader can reach.
  let { item, asset, overlay, focused }: { item: Artifact; asset?: Asset; overlay?: HTMLCanvasElement; focused: boolean } = $props();

  const marked = $derived(overlay?.toDataURL());
  const figure = (value: number) => Number(value.toPrecision(4)).toString();
  const stats = $derived.by(() => {
    if (item.kind !== 'vector') return;
    let low = Infinity;
    let high = -Infinity;
    let squares = 0;
    for (const value of item.values) {
      low = Math.min(low, value);
      high = Math.max(high, value);
      squares += value * value;
    }
    const step = Math.max(1, Math.floor(item.values.length / 240));
    const top = Math.max(Math.abs(low), Math.abs(high)) || 1;
    const points = item.values.filter((_, i) => i % step === 0);
    return { low, high, norm: Math.sqrt(squares),
      line: points.map((value, i) => `${i * 240 / Math.max(1, points.length - 1)},${30 - value / top * 28}`).join(' ') };
  });
</script>

<div class="card scroll-mt-16" class:focused data-artifact={item.id}>
  <h3 class="flex items-center justify-between gap-2">{item.title}<span class="muted text-[12px] font-normal uppercase tracking-wider">{item.role}</span></h3>
  {#if item.kind === 'text'}
    <p class="max-h-[420px] overflow-auto whitespace-pre-wrap break-words">{item.text.slice(0, 20_000)}</p>
  {:else if item.kind === 'scores'}
    {@const ranked = [...item.items].sort((a, b) => b.score - a.score).slice(0, 20)}
    {@const top = Math.max(1e-9, ...ranked.map(row => Math.abs(row.score)))}
    {#each ranked as row}
      <div class="score"><span title={row.label}>{row.label}</span><i style:--share={Math.abs(row.score) / top}></i><code>{figure(row.score)}</code></div>
    {/each}
  {:else if item.kind === 'vector' && stats}
    <svg viewBox="0 0 240 60" preserveAspectRatio="none" class="h-16 w-full" role="img" aria-label="Vector values in order">
      <polyline points={stats.line} fill="none" stroke="var(--accent)" stroke-width="1" vector-effect="non-scaling-stroke" />
    </svg>
    <p class="muted text-xs">{item.values.length.toLocaleString()} dimensions · length {figure(stats.norm)} · lowest {figure(stats.low)} · highest {figure(stats.high)}</p>
  {:else if item.kind === 'image'}
    <div class="relative w-fit max-w-full">
      <img class="max-h-72 max-w-full rounded-lg" src={item.source} alt={item.title} />
      {#if marked}<img class="absolute inset-0 h-full w-full rounded-lg" src={marked} alt="" />{/if}
      {#if item.regions.length && (item.size ?? asset?.size)}
        {@const size = item.size ?? asset!.size!}
        <svg class="absolute inset-0 h-full w-full" viewBox={`0 0 ${size[0]} ${size[1]}`} preserveAspectRatio="none" aria-hidden="true">
          {#each item.regions as region, index}
            {@const stroke = region.mask ? HUES[index % HUES.length] : 'var(--good)'}
            {#if region.corners?.length === 4}
              <polygon points={region.corners.map(corner => `${corner.x},${corner.y}`).join(' ')} fill="none" {stroke} stroke-width="2" vector-effect="non-scaling-stroke" />
            {:else}
              <rect x={region.x} y={region.y} width={region.width} height={region.height} fill="none" {stroke} stroke-width="2" vector-effect="non-scaling-stroke" />
            {/if}
          {/each}
        </svg>
      {/if}
    </div>
    {#if item.regions.length}
      <ul class="muted max-h-32 overflow-auto text-xs">
        {#each item.regions as region, index}<li>{#if region.mask}<i class="key" style:background={HUES[index % HUES.length]}></i>{/if}{region.label}</li>{/each}
      </ul>
    {/if}
    {#if item.classes}
      <ul class="muted flex max-h-32 flex-wrap gap-x-4 overflow-auto text-xs">
        {#each item.classes.names as { id, label } (id)}<li><i class="key" style:background={classHue(item.classes, id) ?? 'transparent'}></i>{label}</li>{/each}
      </ul>
    {/if}
  {:else if item.kind === 'audio'}
    <audio class="w-full" src={item.source} controls preload="none"></audio>
  {:else if item.kind === 'video'}
    <video class="max-h-72 max-w-full rounded-lg" src={item.source} controls preload="metadata"><track kind="captions" /></video>
  {:else if item.kind === 'spans'}
    <ol class="max-h-56 overflow-auto text-xs">
      {#each item.spans as span}
        <li class="flex gap-3 py-[3px]"><code class="muted shrink-0">{span.start.toFixed(2)}–{span.end.toFixed(2)} s</code><span>{span.track}</span><span class="break-words">{span.text}</span></li>
      {/each}
    </ol>
  {:else if item.kind === 'field'}
    <p class="text-sm">{item.columns} × {item.rows} values from {figure(item.min)} to {figure(item.max)}</p>
  {:else if item.kind === 'mesh'}
    <p class="text-sm">{(item.vertices.length / 3).toLocaleString()} vertices · {item.faces.toLocaleString()} faces</p>
  {/if}
</div>

<style>
  .key { display: inline-block; width: 9px; height: 9px; margin-inline-end: 6px; border-radius: 3px; box-shadow: inset 0 0 0 1px var(--line); }
  .focused { box-shadow: inset 0 0 0 1.5px var(--accent); }
  .score { display: grid; grid-template-columns: minmax(70px, 40%) minmax(0, 1fr) auto; gap: 10px; align-items: center; font-size: 12px; }
  .score > span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .score i { height: 6px; border-radius: 3px; width: calc(var(--share) * 100%); background: var(--accent); }
</style>
