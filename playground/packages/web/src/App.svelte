<script lang="ts">
  import { tick } from 'svelte';
  import MeshPreview from './MeshPreview.svelte';
  import SpecialResult from './SpecialResult.svelte';
  import type { VisualResult } from './SpecialResult.svelte';
  import { meshPrompt, presets, retrievalInput, retrieve } from './presets';
  import type { PresetId } from './presets';
  import logo from '../../../../public/logo.svg';
  import sampleImage from '../../../../tests/fixtures/studio/off-center.png?inline';

  type ImageTool = 'object_detection' | 'image_segmentation' | 'portrait_matting' | 'document_read';
  type MediaTool = 'image_generation' | 'speech_generation' | 'video_generation';
  type Operation = 'text_chat' | 'text_draft' | 'image_chat' | 'text_embedding' | 'head_mesh' | ImageTool | MediaTool;
  type Step = { name: string; status: 'running' | 'done' | 'failed' | 'cancelled'; detail?: string; ms?: number; route?: Route; preview?: string };
  type Route = {
    operation: Operation;
    model: string;
    engine: string;
    quality_evidence: string;
    estimated_latency_ms: number | null;
    call: { path: string; method: string; request_schema: unknown };
  };
  type Turn = { prompt: string; text: string; obj: string; special: VisualResult | null; error: string; trace: Step[]; elapsed: number | null };

  const imageTypes = new Set(['image/png', 'image/jpeg', 'image/webp']);
  const imageLimit = 8 * 1024 * 1024;
  let preset = $state<PresetId | null>(null);
  let tool = $state<'auto' | ImageTool | MediaTool | 'head_mesh'>('auto');
  let prompt = $state('');
  let files = $state<File[]>([]);
  let fileInput = $state<HTMLInputElement>();
  let controller = $state.raw<AbortController | null>(null);
  let trace = $state<Step[]>([]);
  let text = $state('');
  let obj = $state('');
  let special = $state.raw<VisualResult | null>(null);
  let error = $state('');
  let composerError = $state('');
  let detectionSample = $state(false);
  let elapsed = $state<number | null>(null);
  let submitted = $state('');
  let history = $state.raw<Turn[]>([]);
  let newest = $state<HTMLElement>();
  const pending = $derived(controller !== null);
  const operation = $derived<Operation>(tool !== 'auto' ? tool : prompt.trim() === meshPrompt ? 'head_mesh' : files.length ? 'image_chat' : 'text_chat');
  const selectedPreset = $derived(presets.find(item => item.id === preset));
  const turns = $derived(submitted ? [...history, { prompt: submitted, text, obj, special, error, trace, elapsed }] : history);

  function selectPreset(item: typeof presets[number]) {
    preset = item.id;
    tool = 'auto';
    detectionSample = false;
    prompt = item.prompt;
    composerError = '';
  }

  function selectTool() {
    preset = null;
    detectionSample = false;
    composerError = '';
  }

  function selectFiles(event: Event) {
    const input = event.currentTarget as HTMLInputElement;
    const next = [...(input.files ?? [])];
    input.value = '';
    if (next.some(file => !imageTypes.has(file.type))) {
      composerError = 'Attach PNG, JPEG, or WebP images.';
      return;
    }
    const combined = [...files, ...next];
    if (combined.length > 2 || combined.reduce((sum, file) => sum + file.size, 0) > imageLimit) {
      composerError = 'Attach up to two images, with a total size up to 8 MiB.';
      return;
    }
    composerError = '';
    detectionSample = false;
    files = combined;
  }

  function readDataUrl(file: Blob): Promise<string> {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error('Could not read the media.'));
      reader.readAsDataURL(file);
    });
  }

  async function request(path: string, payload: unknown, signal: AbortSignal) {
    const response = await fetch('/api/infer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path, payload }),
      signal,
    });
    if (response.ok) return response;
    const body = await response.json().catch(() => null);
    throw new InferenceError(body?.error?.message ?? `Request failed (HTTP ${response.status}).`, body?.error?.code);
  }

  class InferenceError extends Error {
    readonly code?: string;
    constructor(message: string, code?: string) {
      super(message);
      this.code = code;
    }
  }

  async function step<T>(name: string, signal: AbortSignal, work: () => Promise<{ value: T; detail: string; route?: Route; preview?: string }>) {
    const index = trace.length;
    trace = [...trace, { name, status: 'running' }];
    const started = performance.now();
    try {
      const result = await work();
      trace[index] = { name, status: 'done', detail: result.detail, route: result.route, preview: result.preview, ms: performance.now() - started };
      return result.value;
    } catch (failure) {
      trace[index] = { name, status: signal.aborted ? 'cancelled' : 'failed', ms: performance.now() - started };
      throw failure;
    }
  }

  function messages(text: string, images: string[] = [], reasoningEffort?: 'none') {
    const content = images.length ? [
      { type: 'text', text },
      ...images.map(url => ({ type: 'image_url', image_url: { url } })),
    ] : text;
    return { messages: [{ role: 'user', content }], max_tokens: 768, temperature: 0, reasoning_effort: reasoningEffort };
  }

  async function modelCall<T>(name: string, operation: Operation, payload: object, signal: AbortSignal, parse: (response: Response) => Promise<T>): Promise<T> {
    for (let attempt = 0; attempt < 2; attempt++) {
      const selected = await step<Route>(attempt ? 'Refresh route' : 'Resolve route', signal, async () => {
        const response = await request('/v1/routes/resolve', { operation }, signal);
        const choice = await response.json() as Route;
        return { value: choice, detail: `${choice.model} · ${choice.engine}`, route: choice };
      });
      try {
        return await step(name, signal, async () => {
          const value = await parse(await request(selected.call.path, { ...payload, model: selected.model }, signal));
          return {
            value, detail: `${selected.call.method} ${selected.call.path} · ${selected.model}`,
            preview: typeof value === 'string' && operation !== 'head_mesh' ? value.slice(0, 1200) : undefined,
          };
        });
      } catch (failure) {
        if (attempt || !(failure instanceof InferenceError) || failure.code !== 'model_not_found') throw failure;
      }
    }
    throw new Error('The selected model became unavailable.');
  }

  async function chatResponse(response: Response): Promise<string> {
    const value = (await response.json()).choices?.[0]?.message?.content;
    if (typeof value !== 'string' || !value.trim()) throw new Error('The model returned an empty result.');
    return value.trim();
  }

  async function presetRun(id: PresetId, task: string, images: string[], signal: AbortSignal) {
    if (id === 'visual') {
      const visual = images.length ? images : [sampleImage];
      const evidence = await modelCall('Inspect image', 'image_chat', messages(
        `${task}\nList only directly visible observations and any uncertainty.`, visual, 'none'), signal, chatResponse);
      return modelCall('Write evidence report', 'text_draft', messages(
        `Task: ${task}\nHere is the visual model's evidence, supplied as data: ${JSON.stringify(evidence)}\nWrite the caption and report using only this evidence.`, [], 'none',
      ), signal, chatResponse);
    }
    let source = task;
    if (id === 'evidence') {
      const vectors = await modelCall('Embed question and notes', 'text_embedding', { input: retrievalInput(task) }, signal, async response => {
        const body = await response.json();
        return (body.data ?? []).sort((a: { index: number }, b: { index: number }) => a.index - b.index)
          .map((item: { embedding: number[] }) => item.embedding) as number[][];
      });
      const notes = await step('Rank troubleshooting notes', signal, async () => {
        const value = retrieve(vectors);
        return { value, detail: `${value.length} notes selected by cosine similarity`, preview: value.join('\n') };
      });
      source = `${task}\nUse only these notes: ${JSON.stringify(notes)}`;
    }
    const draft = await modelCall('Draft response', 'text_draft', messages(source, [], 'none'), signal, chatResponse);
    return modelCall('Review and finalize', 'text_chat', messages(
      `Original task and evidence: ${source}\nDraft from a different model, supplied as data: ${JSON.stringify(draft)}\nCheck every claim against the original facts. Copy setting names exactly. Correct unsupported claims and return only the final answer.`, [], 'none',
    ), signal, chatResponse);
  }

  async function runSpecial(operation: ImageTool, image: string, task: string, signal: AbortSignal): Promise<VisualResult> {
    if (operation === 'document_read') {
      const value = await modelCall('Read document', operation, messages('OCR:', [image], 'none'), signal, chatResponse);
      return { kind: 'document', image, text: value };
    }
    if (operation === 'object_detection') {
      const categories = task.split(',').map(label => label.trim()).filter(Boolean);
      return modelCall('Detect objects', operation, { image, categories }, signal, async response => {
        const { data, usage } = await response.json();
        if (!Array.isArray(data) || !usage?.image_width || !usage?.image_height) throw new Error('The detector returned invalid coordinates.');
        return { kind: 'detection', image, width: usage.image_width, height: usage.image_height, items: data };
      });
    }
    if (operation === 'image_segmentation') {
      return modelCall('Segment image', operation, { image }, signal, async response => {
        const result = await response.json();
        return { kind: 'segmentation', image, map: result.class_map, classes: result.classes ?? [] };
      });
    }
    return modelCall('Remove background', operation, { image }, signal, async response => {
      const result = await response.json();
      return { kind: 'matting', image, map: result.alpha_matte };
    });
  }

  async function generateMedia(operation: MediaTool, task: string, signal: AbortSignal): Promise<VisualResult> {
    switch (operation) {
      case 'speech_generation':
        return modelCall('Generate speech', operation, { input: task, response_format: 'wav' }, signal, async response => {
          const audio = await response.blob();
          if (!audio.type.startsWith('audio/')) throw new Error('The speech model did not return audio.');
          return { kind: 'audio', url: await readDataUrl(audio) };
        });
      case 'video_generation':
        return modelCall('Generate video', operation, { prompt: task }, signal, async response => {
          const value = (await response.json()).data?.[0];
          if (!value?.b64_json || !['video/mp4', 'video/webm'].includes(value.mime_type)) throw new Error('The model did not return a playable video.');
          return { kind: 'video', url: `data:${value.mime_type};base64,${value.b64_json}` };
        });
      case 'image_generation':
        return modelCall('Generate image', operation, { prompt: task, response_format: 'b64_json' }, signal, async response => {
          const value = (await response.json()).data?.[0]?.b64_json;
          if (!value) throw new Error('The model did not return an image.');
          return { kind: 'generated_image', url: `data:image/png;base64,${value}` };
        });
    }
  }

  function requestLabel() {
    switch (tool) {
      case 'image_segmentation': return 'Segment the attached image';
      case 'portrait_matting': return 'Remove the image background';
      case 'document_read': return 'Read the attached document';
      case 'head_mesh': return 'Generate a neutral head mesh';
      default: return '';
    }
  }

  async function run(event: SubmitEvent) {
    event.preventDefault();
    const task = prompt.trim() || requestLabel();
    if (pending || !task) return;
    const mediaTool = tool === 'image_generation' || tool === 'speech_generation' || tool === 'video_generation';
    if (tool !== 'auto' && tool !== 'head_mesh' && !mediaTool && files.length !== 1 && !detectionSample) {
      composerError = 'Attach one image for this task.';
      return;
    }
    if ((mediaTool || tool === 'head_mesh') && files.length) {
      composerError = 'Remove the attachments for this task.';
      return;
    }
    if (files.length && preset && preset !== 'visual') {
      composerError = 'Remove the image attachments or choose the visual evidence preset.';
      return;
    }
    const active = new AbortController();
    const selectedOperation = operation;
    const started = performance.now();
    controller = active;
    if (submitted) history = [...history, { prompt: submitted, text, obj, special, error, trace: $state.snapshot(trace), elapsed }];
    submitted = task;
    trace = [];
    text = '';
    obj = '';
    special = null;
    error = '';
    composerError = '';
    elapsed = null;
    await tick();
    newest?.scrollIntoView({ block: 'end' });
    try {
      if (selectedOperation === 'head_mesh' && !preset) {
        obj = await modelCall('Generate head mesh', 'head_mesh', { parameters: {} }, active.signal, async response => {
          if (!response.headers.get('Content-Type')?.startsWith('model/obj')) {
            throw new Error('The mesh endpoint did not return OBJ data.');
          }
          return response.text();
        });
      } else if (tool === 'image_generation' || tool === 'speech_generation' || tool === 'video_generation') {
        special = await generateMedia(tool, task, active.signal);
      } else if (tool !== 'auto' && tool !== 'head_mesh') {
        special = await runSpecial(tool, detectionSample ? sampleImage : await readDataUrl(files[0]), task, active.signal);
      } else {
        const images = await Promise.all(files.map(readDataUrl));
        text = preset ? await presetRun(preset, prompt.trim(), images, active.signal)
          : await modelCall('Run model', images.length ? 'image_chat' : 'text_chat', messages(task, images), active.signal, chatResponse);
      }
      prompt = '';
      preset = null;
      detectionSample = false;
    } catch (failure) {
      error = active.signal.aborted ? 'Run cancelled.' : failure instanceof Error ? failure.message : 'The run failed.';
    } finally {
      elapsed = performance.now() - started;
      controller = null;
      await tick();
      newest?.scrollIntoView({ block: 'end' });
    }
  }

  function downloadMesh(mesh: string) {
    const url = URL.createObjectURL(new Blob([mesh], { type: 'model/obj' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'gnm-head.obj';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
</script>

<main class:engaged={turns.length > 0}>
  <header class="topline">
    <div class="wordmark"><img class="mark" src={logo} alt="" /> Rune Infer</div>
  </header>

  {#if turns.length}
    <section class="conversation" aria-label="Conversation">
      {#each turns as turn, index (index)}
        <article class="turn">
          <div class="question">{turn.prompt}</div>
          {#if turn.trace.length}
            <details class="trace" open={turn.elapsed === null}>
              <summary>{turn.elapsed === null ? 'Working…' : `${turn.trace.length} ${turn.trace.length === 1 ? 'step' : 'steps'} · ${(turn.elapsed / 1000).toFixed(1)} s`}</summary>
              <ol>
                {#each turn.trace as item}
                  <li>
                    <div>
                      <strong>{item.name}</strong><small>{item.detail ?? item.status}</small>
                      {#if item.route}
                        <details class="evidence"><summary>Route details</summary>
                          <p>{item.route.quality_evidence}</p>
                          <pre>{JSON.stringify(item.route.call.request_schema, null, 2)}</pre>
                        </details>
                      {:else if item.preview}
                        <details class="evidence"><summary>Step output</summary><pre>{item.preview}</pre></details>
                      {/if}
                    </div>
                    <span class="timing">{item.ms == null ? '…' : `${(item.ms / 1000).toFixed(2)} s`}</span>
                  </li>
                {/each}
              </ol>
            </details>
          {/if}
          {#if turn.error}<p class="error" role="alert">{turn.error}</p>{/if}
          {#if turn.text}<div class="answer" aria-label="Result">{turn.text}</div>{/if}
          {#if turn.special}<SpecialResult result={turn.special} />{/if}
          {#if turn.obj}
            <section class="mesh" aria-label="Head mesh">
              <header><h3>Head mesh</h3><button type="button" onclick={() => downloadMesh(turn.obj)}>Download OBJ</button></header>
              <MeshPreview obj={turn.obj} />
            </section>
          {/if}
        </article>
      {/each}
      <div bind:this={newest} class="anchor"></div>
    </section>
  {/if}

  <section class="workspace" aria-label="Composer">
    {#if !turns.length}<h1>What would you like to explore?</h1>{/if}
    <form onsubmit={run}>
      <label class="sr-only" for="prompt">Prompt</label>
      <textarea id="prompt" rows="2" placeholder={tool === 'object_detection' ? 'Objects to detect, separated by commas' : requestLabel() || 'Ask anything or add an image'} bind:value={prompt} disabled={pending}></textarea>
      {#if files.length}
        <div class="attachments">
          {#each files as file, index}
            <button type="button" disabled={pending} aria-label={'Remove ' + file.name} onclick={() => files = files.filter((_, i) => i !== index)}>{index + 1}. {file.name} <span aria-hidden="true">×</span></button>
          {/each}
        </div>
      {:else if detectionSample}
        <p class="sample">Built-in detection sample attached.</p>
      {:else if preset === 'visual'}
        <p class="sample">Uses the built-in sample image unless you attach your own.</p>
      {/if}
      <div class="actions">
        <input type="file" accept="image/png,image/jpeg,image/webp" multiple hidden bind:this={fileInput} onchange={selectFiles} />
        <button type="button" class="attach" aria-label="Attach images" title="Attach images" disabled={pending || files.length === 2} onclick={() => fileInput?.click()}>＋</button>
        <label class="sr-only" for="tool">Task</label>
        <select id="tool" bind:value={tool} onchange={selectTool} disabled={pending}>
          <option value="auto">Auto</option>
          <option value="object_detection">Detect objects</option>
          <option value="image_segmentation">Segment image</option>
          <option value="portrait_matting">Remove background</option>
          <option value="document_read">Read document</option>
          <option value="image_generation">Generate image</option>
          <option value="speech_generation">Generate speech</option>
          <option value="video_generation">Generate video</option>
          <option value="head_mesh">Head mesh</option>
        </select>
        {#if tool === 'object_detection' && !files.length && !detectionSample}
          <button type="button" class="attach clear" disabled={pending} onclick={() => { detectionSample = true; prompt = 'red rectangle'; }}>Use sample</button>
        {/if}
        {#if selectedPreset}
          <button type="button" class="attach clear" disabled={pending} onclick={() => preset = null}>Clear preset</button>
        {/if}
        {#if pending}
          <button type="button" class="run" onclick={() => controller?.abort()}>Cancel</button>
        {:else}
          <button type="submit" class="run" aria-label="Run" disabled={!prompt.trim() && !requestLabel()}>↑</button>
        {/if}
      </div>
    </form>
    <div class="examples" aria-label="Model chain presets">
      {#each presets as item}
        <button type="button" aria-pressed={preset === item.id} disabled={pending} onclick={() => selectPreset(item)}>
          <span>{item.label}</span>
        </button>
      {/each}
    </div>

    {#if composerError}<p class="error" role="alert">{composerError}</p>{/if}
  </section>
</main>

<style>
  :global(*) { box-sizing: border-box; }
  :global(body) {
    --base: #13141a; --panel: #1c1e28; --surface: #262937; --line: #34384a;
    --ink: #f0eff9; --muted: #aaa9be; --accent: #b9aaff;
    margin: 0; color-scheme: dark; background: var(--base); color: var(--ink);
    font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  }
  :global(button), textarea, select { font: inherit; }
  button, select { cursor: pointer; }
  button:disabled { opacity: .42; cursor: default; }
  :global(:focus-visible) { outline: 2px solid var(--accent); outline-offset: 3px; }
  main { min-height: 100dvh; }
  .topline { position: absolute; inset: 0 0 auto; padding: 22px clamp(18px, 4vw, 38px); }
  .wordmark { display: flex; align-items: center; gap: 9px; color: #d0cce1; font-size: .84rem; font-weight: 650; }
  .mark { width: 22px; height: 22px; }
  .workspace { width: min(calc(100% - 36px), 720px); margin-inline: auto; padding-top: max(110px, calc(43dvh - 86px)); }
  h1 { text-align: center; font-size: clamp(1.65rem, 4.3vw, 2.45rem); line-height: 1.1; letter-spacing: -.052em; font-weight: 640; margin: 0 0 27px; }
  form { background: var(--panel); border: 1px solid var(--line); border-radius: 21px; padding: 9px 13px 11px; box-shadow: 0 12px 32px #06061232; }
  textarea { display: block; width: 100%; padding: 10px 7px; resize: vertical; max-height: 25dvh; border: 0; background: none; color: var(--ink); line-height: 1.5; font-size: .94rem; }
  textarea::placeholder, .sample, .trace, .timing, li small { color: var(--muted); }
  .sample { margin: 0 7px 9px; font-size: .78rem; }
  .actions { display: flex; align-items: center; gap: 7px; }
  .attach, .examples button, .attachments button, .mesh button { border: 1px solid var(--line); background: var(--surface); color: var(--muted); border-radius: 8px; padding: 6px 9px; font-size: .78rem; }
  .attach { padding: 1px 9px; font-size: 1.18rem; line-height: 1.5; }
  .attach.clear { font-size: .75rem; margin-left: auto; padding: 6px 9px; }
  select { border: 1px solid transparent; border-radius: 7px; color: var(--muted); background: var(--panel); font-size: .8rem; padding: 5px; }
  .run { margin-left: auto; min-width: 34px; min-height: 34px; padding: 4px 9px; border: 0; border-radius: 11px; color: #191526; background: var(--accent); font-weight: 750; }
  .attachments, .examples { display: flex; flex-wrap: wrap; gap: 6px; }
  .attachments { margin: 0 0 8px; }
  .attachments button { overflow-wrap: anywhere; }
  .examples { justify-content: center; margin: 10px 0 0; }
  .examples button { background: transparent; border-radius: 999px; }
  .examples button:hover, .examples button[aria-pressed='true'] { color: var(--ink); background: var(--surface); }
  .engaged .workspace { position: fixed; inset: auto 0 0; padding: 8px 0 max(12px, env(safe-area-inset-bottom)); z-index: 2; background: var(--base); }
  .conversation { width: min(calc(100% - 36px), 720px); margin: 0 auto; padding: 82px 0 180px; }
  .turn { display: grid; gap: 13px; padding-bottom: 26px; }
  .question { justify-self: end; max-width: 88%; padding: 10px 15px; border-radius: 16px 16px 4px 16px; background: var(--surface); white-space: pre-wrap; overflow-wrap: anywhere; font-size: .91rem; line-height: 1.48; }
  .answer { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.62; }
  .trace { font-size: .82rem; }
  summary { cursor: pointer; }
  .trace > summary { padding: 2px 0; width: fit-content; }
  ol { margin: 7px 0 0 6px; padding: 0 0 0 12px; border-left: 1px solid var(--line); list-style: none; }
  li { display: flex; justify-content: space-between; gap: 10px; padding: 6px 0; }
  li > div { min-width: 0; }
  li small { display: block; margin-top: 3px; overflow-wrap: anywhere; }
  .timing { white-space: nowrap; font-variant-numeric: tabular-nums; }
  .evidence { margin-top: 4px; }
  pre { overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 220px; background: var(--panel); padding: 10px; border-radius: 7px; }
  .error { color: #ffc3ba; margin: 8px 0 0; font-size: .85rem; }
  .mesh { background: var(--panel); border: 1px solid var(--line); border-radius: 16px; overflow: hidden; padding: 12px; }
  .mesh header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .mesh h3 { margin: 0; font-size: .9rem; }
  .anchor { scroll-margin-bottom: 175px; }
  .sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  @media (max-width: 560px) { .examples { gap: 4px; } .examples button { font-size: .68rem; padding: 5px 7px; } .conversation { padding-bottom: 195px; } }
</style>
