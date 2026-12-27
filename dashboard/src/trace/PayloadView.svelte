<script lang="ts">
  import { boxes, media, readBody, responseText } from './view';
  import type { CapturedBody } from './view';

  let { body, label, image, streamed, detection = false }: {
    body: CapturedBody | null | undefined;
    label: string;
    image?: string;
    /** The text a streamed body adds up to. */
    streamed?: string;
    detection?: boolean;
  } = $props();
  const value = $derived(readBody(body));
  const sources = $derived(media(body, value));
  const bounds = $derived(detection ? boxes(value) : []);
  const text = $derived(streamed || responseText(value));
  let width = $state(0);
  let height = $state(0);
  let expanded = $state(false);
  let copied = $state('');
  // Longer text would stall the page.
  const shown = 100_000;

  async function copy(content: string) {
    try {
      await navigator.clipboard.writeText(content);
      copied = body?.truncated ? 'Copied the truncated preview' : 'Copied';
    } catch {
      copied = 'Copy unavailable: select the text';
    }
  }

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
      <div class="detection-preview relative w-fit max-w-full overflow-hidden rounded-[9px]">
        <img src={image} alt="Input with returned detections" onload={(event) => {
          const imageElement = event.currentTarget as HTMLImageElement;
          width = imageElement.naturalWidth;
          height = imageElement.naturalHeight;
        }} />
        {#if width && height}
          {#each bounds as box}
            <div class="detection-box pointer-events-none absolute box-border border-2 border-solid border-[#7ce9be]" style:left={`${100 * box.x / width}%`} style:top={`${100 * box.y / height}%`}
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
    {#if text}<p class="whitespace-pre-wrap break-words rounded-lg bg-(--base) p-3">{text}</p>{/if}
    {#if body.encoding === 'utf8' && formatted}
      <details open={!text && !sources.length && !bounds.length}>
        <summary class="cursor-pointer text-sm">{value === undefined ? 'Captured text' : 'Structured body'}</summary>
        <div class="mt-2 flex flex-wrap items-center gap-2">
          <button class="control" onclick={() => copy(body.data)}>Copy</button>
          <button class="control" aria-pressed={expanded} onclick={() => expanded = !expanded}>{expanded ? 'Collapse' : 'Expand'}</button>
          <span class="muted text-xs" role="status">{copied}</span>
        </div>
        <pre class:max-h-80={!expanded} class="mt-2 overflow-auto whitespace-pre-wrap break-all rounded-lg bg-(--base) p-3 text-xs">{formatted.slice(0, shown)}</pre>
        {#if formatted.length > shown}<p class="muted text-xs">The first {shown.toLocaleString()} characters are shown. Copy takes the whole body.</p>{/if}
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
  .detection-preview img { display: block; width: auto; max-width: 100%; max-height: 360px; }
  .detection-box span { position: absolute; bottom: 100%; left: -2px; max-width: 200px; white-space: nowrap; padding: 1px 3px; font-size: 12px; color: #16211b; background: #7ce9be; }
  .detection-box span.inside { bottom: auto; top: 0; }
</style>
