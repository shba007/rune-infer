<script module lang="ts">
  export type Detection = {
    label: string;
    bbox_pixels: { x_min: number; y_min: number; x_max: number; y_max: number };
    mask?: string;
  };

  export type VisualResult =
    | { kind: 'detection'; image: string; width: number; height: number; items: Detection[] }
    | { kind: 'segmentation'; image: string; map: string; classes: { id: number; label: string }[] }
    | { kind: 'matting'; image: string; map: string }
    | { kind: 'document'; image: string; text: string }
    | { kind: 'generated_image' | 'audio' | 'video'; url: string };
</script>

<script lang="ts">
  let { result }: { result: VisualResult } = $props();
  let canvas = $state<HTMLCanvasElement>();
  let sourceOnly = $state(false);
  let visualError = $state(false);
  let focus = $state<number | null>(null);
  function channels(id: number) {
    const phase = (id * 137.508 + 150) * Math.PI / 180;
    const light = [166, 187, 207][Math.floor(id / 24) % 3];
    return [0, 2 * Math.PI / 3, 4 * Math.PI / 3].map(offset => Math.round(light + 47 * Math.cos(phase + offset)));
  }
  const color = (id: number) => `rgb(${channels(id).join(',')})`;
  const safeMask = (value?: string) => value?.startsWith('data:image/png;base64,') ? value : undefined;
  const title = $derived({ detection: 'Detections', segmentation: 'Segmentation', matting: 'Background removal', document: 'Document text', generated_image: 'Generated image', audio: 'Generated speech', video: 'Generated video' }[result.kind]);

  function position(item: Detection, width: number, height: number) {
    const { x_min, y_min, x_max, y_max } = item.bbox_pixels;
    const limit = (value: number) => Math.max(0, Math.min(100, value));
    const left = limit(x_min * 100 / width);
    const top = limit(y_min * 100 / height);
    return `left:${left}%;top:${top}%;width:${limit(x_max * 100 / width) - left}%;height:${limit(y_max * 100 / height) - top}%`;
  }

  $effect(() => {
    const view = result;
    const surface = canvas;
    if (!surface || sourceOnly || (view.kind !== 'segmentation' && view.kind !== 'matting')) return;
    let active = true;
    async function draw() {
      if (!surface || (view.kind !== 'segmentation' && view.kind !== 'matting')) return;
      const map = safeMask(view.map);
      if (!map) throw new Error('Missing PNG mask');
      const photo = new Image();
      const mask = new Image();
      photo.src = view.image;
      mask.src = map;
      await Promise.all([photo.decode(), mask.decode()]);
      if (!active) return;
      const scale = Math.min(1, 1200 / Math.max(photo.width, photo.height));
      surface.width = Math.max(1, Math.round(photo.width * scale));
      surface.height = Math.max(1, Math.round(photo.height * scale));
      const { width, height } = surface;
      const context = surface.getContext('2d');
      if (!context) throw new Error('Canvas unavailable');
      const buffer = document.createElement('canvas');
      buffer.width = width;
      buffer.height = height;
      const maskContext = buffer.getContext('2d');
      if (!maskContext) throw new Error('Canvas unavailable');
      maskContext.imageSmoothingEnabled = view.kind === 'matting';
      maskContext.drawImage(mask, 0, 0, width, height);
      const values = maskContext.getImageData(0, 0, width, height).data;
      context.drawImage(photo, 0, 0, width, height);
      const output = context.getImageData(0, 0, width, height);
      const colors = Array.from({ length: 256 }, (_, id) => channels(id));
      for (let i = 0; i < values.length; i += 4) {
        if (view.kind === 'matting') {
          output.data[i + 3] = values[i];
        } else {
          const rgb = colors[values[i]];
          for (let channel = 0; channel < 3; channel++) {
            output.data[i + channel] = output.data[i + channel] * .54 + rgb[channel] * .46;
          }
        }
      }
      context.putImageData(output, 0, 0);
      visualError = false;
    }
    void draw().catch(() => { if (active) visualError = true; });
    return () => { active = false; };
  });
</script>

<section class="artifact" aria-label={title}>
  <header>
    <h3>{title}</h3>
    {#if result.kind === 'detection' || result.kind === 'segmentation' || result.kind === 'matting'}
      <button type="button" aria-pressed={sourceOnly} onclick={() => sourceOnly = !sourceOnly}>{sourceOnly ? 'Show result' : 'Show original'}</button>
    {/if}
  </header>

  {#if result.kind === 'detection'}
    <div class="frame">
      <img src={result.image} alt="Source for object detection" />
      {#if !sourceOnly && result.width > 0 && result.height > 0}
        {#each result.items as item, id}
          {@const mask = safeMask(item.mask)}
          {#if mask}<img class="instance" src={mask} alt="" />{/if}
          <div class="box" class:dimmed={focus !== null && focus !== id} style={position(item, result.width, result.height)} style:--color={color(id)}>
            <span>{item.label}</span>
          </div>
        {/each}
      {/if}
    </div>
    {#if result.items.length}
      <div class="legend" aria-label="Detected objects">
        {#each result.items as item, id}
          <button type="button" aria-pressed={focus === id} onclick={() => { focus = focus === id ? null : id; sourceOnly = false; }}><i style:background={color(id)}></i>{item.label}</button>
        {/each}
      </div>
    {:else}
      <p>No matching objects detected.</p>
    {/if}
  {:else if result.kind === 'document'}
    <div class="document">
      <img src={result.image} alt="Source document" />
      <pre aria-label="Extracted text">{result.text}</pre>
    </div>
  {:else if result.kind === 'generated_image'}
    <img src={result.url} alt="Generated from your prompt" />
  {:else if result.kind === 'audio'}
    <audio src={result.url} controls preload="metadata" aria-label="Generated speech"></audio>
  {:else if result.kind === 'video'}
    <!-- svelte-ignore a11y_media_has_caption (generated output has no timed captions) -->
    <video src={result.url} controls preload="metadata" aria-label="Generated video"></video>
  {:else if result.kind === 'matting' || result.kind === 'segmentation'}
    <div class="frame" class:checker={result.kind === 'matting' && !sourceOnly}>
      {#if sourceOnly || visualError}<img src={result.image} alt="Original upload" />{/if}
      {#if !sourceOnly}<canvas bind:this={canvas} hidden={visualError} aria-label={title}></canvas>{/if}
    </div>
    {#if visualError}<p>The returned mask could not be displayed.</p>{/if}
    {#if result.kind === 'segmentation' && result.classes.length}
      <div class="legend" aria-label="Segmentation classes">
        {#each result.classes as item}<span><i style:background={color(item.id)}></i>{item.label}</span>{/each}
      </div>
    {/if}
  {/if}
</section>

<style>
  .artifact { border: 1px solid var(--line); border-radius: 16px; background: var(--panel); overflow: hidden; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 12px 15px; }
  h3 { margin: 0; font-size: .9rem; }
  button { background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 8px; padding: 5px 9px; cursor: pointer; font: inherit; font-size: .76rem; }
  button[aria-pressed='true'] { border-color: var(--accent); }
  .frame { position: relative; overflow: hidden; isolation: isolate; background: #121318; }
  img, canvas { display: block; width: 100%; height: auto; }
  audio, video { display: block; width: 100%; }
  audio { width: calc(100% - 30px); margin: 4px 15px 14px; }
  canvas[hidden] { display: none; }
  .checker { background: repeating-conic-gradient(#242631 0% 25%, #363945 0% 50%) 0 / 22px 22px; }
  .box { position: absolute; border: 2px solid var(--color); background: color-mix(in srgb, var(--color), transparent 90%); }
  .box span { position: absolute; top: 0; left: 0; color: #141620; background: var(--color); padding: 2px 6px; font-size: .73rem; font-weight: 700; white-space: nowrap; }
  .box.dimmed { opacity: .24; }
  img.instance { position: absolute; inset: 0; height: 100%; opacity: .38; mix-blend-mode: screen; }
  .legend { display: flex; align-items: center; flex-wrap: wrap; gap: 7px; padding: 11px 15px; }
  .legend > span, .legend button { display: inline-flex; align-items: center; gap: 6px; font-size: .78rem; }
  p { color: var(--muted); }
  i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; }
  p { margin: 0; padding: 12px 15px; font-size: .84rem; }
  .document { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); border-top: 1px solid var(--line); }
  .document img { max-height: 520px; object-fit: contain; background: #121318; }
  pre { margin: 0; padding: 15px; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 520px; overflow: auto; font: .85rem/1.55 ui-monospace, monospace; }
  @media (max-width: 560px) { .document { grid-template-columns: minmax(0, 1fr); } }
</style>
