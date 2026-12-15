<script lang="ts">
  let { obj }: { obj: string } = $props();
  let canvas = $state<HTMLCanvasElement>();
  let rotation = $state(0);
  const vertices = $derived(obj.split('\n')
    .filter(line => line.startsWith('v '))
    .map(line => line.trim().split(/\s+/).slice(1, 4).map(Number))
    .filter(point => point.length === 3 && point.every(Number.isFinite)));

  $effect(() => {
    const angle = rotation * Math.PI / 180;
    const surface = canvas;
    const context = surface?.getContext('2d');
    if (!surface || !context || !vertices.length) return;
    context.clearRect(0, 0, surface.width, surface.height);
    const low = [Infinity, Infinity, Infinity];
    const high = [-Infinity, -Infinity, -Infinity];
    for (const vertex of vertices) {
      for (let i = 0; i < 3; i++) {
        low[i] = Math.min(low[i], vertex[i]);
        high[i] = Math.max(high[i], vertex[i]);
      }
    }
    const [cx, cy, cz] = low.map((value, i) => (value + high[i]) / 2);
    const size = Math.max(...high.map((value, i) => value - low[i]));
    if (size <= 0) return;
    const scale = Math.min(surface.width, surface.height) * .79 / size;
    const sin = Math.sin(angle), cos = Math.cos(angle);
    const stride = Math.max(1, Math.ceil(vertices.length / 24000));
    for (let i = 0; i < vertices.length; i += stride) {
      const [x, y, z] = vertices[i];
      const horizontal = (x - cx) * cos - (z - cz) * sin;
      const depth = (x - cx) * sin + (z - cz) * cos;
      context.fillStyle = depth < 0 ? '#6a6586' : '#c5b6ff';
      context.fillRect(surface.width / 2 + horizontal * scale, surface.height / 2 - (y - cy) * scale, 1.35, 1.35);
    }
  });
</script>

<canvas width="620" height="304" bind:this={canvas} aria-label="3D head vertex preview"></canvas>
<label>Rotate <input aria-label="Rotate head preview" type="range" min="-180" max="180" bind:value={rotation} /></label>

<style>
  canvas { display: block; width: 100%; background: #161722; border-radius: 9px; }
  label { display: flex; align-items: center; justify-content: center; gap: 10px; margin-top: 10px; color: var(--muted); font-size: .83rem; }
  input { accent-color: var(--accent); }
</style>
