<script lang="ts">
  import { boxes, media, readBody, responseText } from './view';
  import type { CapturedBody } from './view';

  let { body, label, image, detection = false }: {
    body: CapturedBody | null | undefined;
    label: string;
    image?: string;
    detection?: boolean;
  } = $props();
  const value = $derived(readBody(body));
  const sources = $derived(media(body, value));
  const bounds = $derived(detection ? boxes(value) : []);
  const text = $derived(responseText(value));
  let width = $state(0);
  let height = $state(0);

  const formatted = $derived(value === undefined ? body?.data : JSON.stringify(value, (_, input: unknown) =>
    typeof input === 'string' && input.length > 300 && /^(?:data:|iVBOR|\/9j\/|UklGR)/.test(input)
      ? `[Inline media · ${input.length.toLocaleString()} characters]` : input, 2));
</script>

<section class="grid gap-3" aria-label={label}>
  <h2 class="font-semibold">{label}</h2>
  {#if body}
    <div class="muted flex flex-wrap gap-2 text-xs">
      <span>{body.media_type?.split(';')[0] || 'Content type unavailable'}</span>
      <span>· {body.bytes.toLocaleString()} bytes observed</span>
      {#if body.truncated}<span class="text-(--warn)">· Preview truncated</span>{/if}
      {#if !body.complete}<span class="text-(--warn)">· Body incomplete</span>{/if}
    </div>
    {#if image && bounds.length}
      <div class="detection-preview">
        <img src={image} alt="Input with returned detections" onload={(event) => {
          const imageElement = event.currentTarget as HTMLImageElement;
          width = imageElement.naturalWidth;
          height = imageElement.naturalHeight;
        }} />
        {#if width && height}
          {#each bounds as box}
            <div class="detection-box" style:left={`${100 * box.x / width}%`} style:top={`${100 * box.y / height}%`}
              style:width={`${100 * box.width / width}%`} style:height={`${100 * box.height / height}%`}>
              <span class:inside={box.y < 24}>{box.label}</span>
            </div>
          {/each}
        {/if}
      </div>
    {/if}
    {#each sources as source (source)}
      {#if source.startsWith('data:image/')}<img class="max-h-80 max-w-full rounded-lg object-contain" src={source} alt={`${label} image`} />
      {:else if source.startsWith('data:audio/')}<audio class="w-full" src={source} controls preload="none"></audio>
      {:else}<video class="max-h-80 max-w-full rounded-lg" src={source} controls preload="none"><track kind="captions" /></video>
      {/if}
    {/each}
    {#if text}<p class="whitespace-pre-wrap break-words rounded-lg bg-(--secondary) p-3">{text}</p>{/if}
    {#if body.encoding === 'utf8' && formatted}
      <details open={!text && !sources.length && !bounds.length}>
        <summary class="cursor-pointer text-sm">{value === undefined ? 'Captured text' : 'Structured body'}</summary>
        <pre class="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-all rounded-lg bg-[#191a20] p-3 text-xs">{formatted}</pre>
      </details>
    {:else if body.bytes === 0}
      <p class="muted text-sm">No body bytes captured.</p>
    {:else if !sources.length}
      <p class="muted text-sm">The body contains binary data.</p>
    {/if}
  {:else}
    <p class="muted text-sm">No captured body available.</p>
  {/if}
</section>

<style>
  .detection-preview { position: relative; width: fit-content; max-width: 100%; overflow: hidden; border-radius: 9px; }
  .detection-preview img { display: block; width: auto; max-width: 100%; max-height: 360px; }
  .detection-box { position: absolute; box-sizing: border-box; border: 2px solid #7ce9be; pointer-events: none; }
  .detection-box span { position: absolute; bottom: 100%; left: -2px; max-width: 200px; white-space: nowrap; padding: 1px 3px; font-size: 10px; color: #16211b; background: #7ce9be; }
  .detection-box span.inside { bottom: auto; top: 0; }
</style>
