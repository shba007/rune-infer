<script lang="ts">
  // A line over time. `points` are (time, value) pairs in order.
  let { series, from, to, max, gap = 12_000 }: {
    series: { points: [number, number][]; color: string; fill?: boolean }[];
    from: number; to: number; max: number; gap?: number;
  } = $props();
  const id = $props.id();

  // A pause in the readings leaves a gap instead of a straight line across it.
  function runs(points: [number, number][]) {
    const found: [number, number][][] = [];
    let last = -Infinity;
    for (const [time, value] of points) {
      if (time < from - gap) continue;
      if (time - last > gap) found.push([]);
      last = time;
      found.at(-1)!.push([(time - from) * 100 / (to - from), 99 - Math.min(1, Math.max(0, value / (max || 1))) * 97]);
    }
    return found.filter(run => run.length > 1).map(run => ({
      line: 'M' + run.map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join('L'),
      start: run[0][0], end: run.at(-1)![0],
    }));
  }
</script>

<svg viewBox="0 0 100 100" preserveAspectRatio="none" class="block h-full w-full" aria-hidden="true">
  {#each series as item, index (index)}
    {#if item.fill}
      <linearGradient id={`${id}-${index}`} x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color={item.color} stop-opacity=".38" /><stop offset="1" stop-color={item.color} stop-opacity=".04" />
      </linearGradient>
    {/if}
    {#each runs(item.points) as run}
      {#if item.fill}<path d={`${run.line}L${run.end} 100L${run.start} 100Z`} fill={`url(#${id}-${index})`} />{/if}
      <path d={run.line} fill="none" stroke={item.color} stroke-width="1.6" stroke-linejoin="round" vector-effect="non-scaling-stroke" />
    {/each}
  {/each}
</svg>
