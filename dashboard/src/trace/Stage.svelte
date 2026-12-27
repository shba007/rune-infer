<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { Renderer } from './gl';
  import type { Scene, Target } from './scene';

  // The camera over a scene: drawing, orbit, zoom, picking and the text labels.
  let { label, scene, view, yaw: facing = -.5, onpick }: {
    label: string;
    scene: Scene;
    /** A new value moves the camera back and plays the entrance again. */
    view: string;
    /** The resting turn of the camera. */
    yaw?: number;
    onpick?: (id: string) => void;
  } = $props();

  let canvas: HTMLCanvasElement;
  let overlay: HTMLDivElement;
  let width = $state(0);
  let height = $state(0);
  let unavailable = $state(false);
  let dragging = $state(false);
  let motion = $state(true);
  let hovered = $state<{ title: string; x: number; y: number }>();

  let renderer: Renderer | undefined;
  let visible = true;
  let frame = 0;
  let entered = 0;
  let clock = 0;
  let last = 0;
  let from: { x: number; y: number; pointer: number; moved: boolean } | undefined;

  // A narrow screen looks further along the row, so that it is shorter.
  const rest = () => ({ yaw: width && width < 600 ? Math.min(facing, -.95) : facing, pitch: .2, zoom: 1 });
  let target = { yaw: -.5, pitch: .2, zoom: 1 };
  const camera = { ...target };

  function paint(now: number) {
    frame = 0;
    if (!renderer) return;
    const step = Math.min(50, last ? now - last : 16);
    last = now;
    if (motion) clock += step / 1000;
    // The camera eases to where it was asked to be.
    const ease = motion ? 1 - Math.exp(-step / 90) : 1;
    camera.yaw += (target.yaw - camera.yaw) * ease;
    camera.pitch += (target.pitch - camera.pitch) * ease;
    camera.zoom += (target.zoom - camera.zoom) * ease;
    const progress = motion ? Math.min(1, (now - entered) / 800) : 1;
    const sway = motion && !dragging && !hovered ? Math.sin(clock * .35) * .035 : 0;
    renderer.draw({ ...camera, yaw: camera.yaw + sway }, clock, 1 - (1 - progress) ** 3);
    place();
    if (visible && !document.hidden && motion) frame = requestAnimationFrame(paint);
  }
  function redraw() {
    if (!frame) frame = requestAnimationFrame(paint);
  }

  /** The texts in the order they get their place: titles, then what is under them, then the small ones. */
  let texts: { node: HTMLElement; label: number; width: number; height: number; below: number }[] = [];
  let wide: number[] = [];
  function measure() {
    wide = scene.labels.map((_, index) => (overlay.children[index] as HTMLElement | undefined)?.offsetWidth ?? 0);
    texts = scene.labels.flatMap((item, label) => {
      const tag = overlay.children[label] as HTMLElement | undefined;
      return [...tag?.children ?? []].map((child, below) => {
        const node = child as HTMLElement;
        return { node, label, width: node.offsetWidth, height: node.offsetHeight, below, tall: tag!.offsetHeight, rank: item.small ? 2 + below : below };
      });
    }).filter(text => text.width).sort((a, b) => a.rank - b.rank)
      // From the middle of the label to the top of this text.
      .map(({ tall, below, ...text }) => ({ ...text, below: below ? tall / 2 - text.height : -tall / 2 }));
  }
  function place() {
    const spots = scene.labels.map((item, index) => {
      const at = renderer?.project(item.at);
      // A label at the edge stays whole, as long as what it names is in view.
      const half = (wide[index] ?? 0) / 2;
      if (at && at[0] > 0 && at[0] < width) at[0] = Math.max(half, Math.min(width - half, at[0]));
      return at;
    });
    const taken: [number, number, number, number][] = [];
    for (const { node, label, width, height, below } of texts) {
      const at = spots[label];
      // One that shows may touch its neighbour a little, so that the sway does not make it blink.
      const slack = node.style.visibility === 'hidden' ? 0 : 4;
      const box: [number, number, number, number] | undefined = at && [at[0] - width / 2, at[1] + below, at[0] + width / 2, at[1] + below + height];
      const free = box && !taken.some(other => box[0] + slack < other[2] && box[2] - slack > other[0] && box[1] + slack < other[3] && box[3] - slack > other[1]);
      if (box && free) taken.push(box);
      node.style.visibility = free ? 'visible' : 'hidden';
    }
    spots.forEach((at, index) => {
      const tag = overlay.children[index] as HTMLElement | undefined;
      if (tag && at) tag.style.transform = `translate(${at[0]}px, ${at[1]}px) translate(-50%, -50%)`;
    });
  }

  /** The nearest clickable part within reach of the pointer. */
  function reach(event: PointerEvent): { target: Target; x: number; y: number } | undefined {
    if (!renderer) return;
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    let best: Target | undefined;
    let distance = event.pointerType === 'touch' ? 26 : 16;
    for (const item of scene.targets) {
      const a = renderer.project(item.a);
      const b = renderer.project(item.b);
      if (!a || !b) continue;
      const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
      const along = dx || dy ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy))) : 0;
      const away = Math.hypot(x - a[0] - dx * along, y - a[1] - dy * along);
      if (away < distance) { best = item; distance = away; }
    }
    return best && { target: best, x, y };
  }

  const turn = (by: number) => { target.yaw = Math.max(-1.35, Math.min(1.35, target.yaw + by)); redraw(); };
  const lift = (by: number) => { target.pitch = Math.max(-.5, Math.min(.9, target.pitch + by)); redraw(); };
  const scale = (by: number) => { target.zoom = Math.max(.6, Math.min(3, target.zoom * by)); redraw(); };
  const reset = () => { target = rest(); redraw(); };

  function down(event: PointerEvent) {
    if (event.button === 0) from = { x: event.clientX, y: event.clientY, pointer: event.pointerId, moved: false };
  }
  function move(event: PointerEvent) {
    if (!from) {
      const found = reach(event);
      hovered = found && { title: found.target.title, x: found.x, y: found.y };
      redraw();
      return;
    }
    if (event.pointerId !== from.pointer) return;
    const x = event.clientX - from.x;
    const y = event.clientY - from.y;
    // A small wobble is still a click.
    if (!from.moved && Math.hypot(x, y) < 5) return;
    if (!from.moved) canvas.setPointerCapture(event.pointerId);
    from = { x: event.clientX, y: event.clientY, pointer: from.pointer, moved: true };
    dragging = true;
    hovered = undefined;
    turn(x * .006);
    lift(y * .004);
  }
  function up(event: PointerEvent) {
    if (from && !from.moved && event.type === 'pointerup') {
      const found = reach(event);
      if (found) onpick?.(found.target.id);
    }
    from = undefined;
    dragging = false;
    redraw();
  }
  function wheel(event: WheelEvent) {
    // A plain wheel keeps scrolling the page. A pinch arrives with ctrlKey.
    if (!event.ctrlKey) return;
    event.preventDefault();
    scale(Math.exp(-event.deltaY * .005));
  }
  function key(event: KeyboardEvent) {
    if (event.key === 'ArrowLeft') turn(-.12);
    else if (event.key === 'ArrowRight') turn(.12);
    else if (event.key === 'ArrowUp') lift(.1);
    else if (event.key === 'ArrowDown') lift(-.1);
    else if (event.key === '+' || event.key === '=') scale(1.2);
    else if (event.key === '-') scale(1 / 1.2);
    else if (event.key === '0') reset();
    else return;
    event.preventDefault();
  }

  function start() {
    renderer = Renderer.create(canvas);
    unavailable = !renderer;
  }
  function load() {
    if (!renderer || !width) return;
    renderer.resize(width, height, Math.min(2, devicePixelRatio));
    renderer.set(scene);
    const { yaw, pitch } = rest();
    renderer.frame(yaw, pitch);
    redraw();
  }

  onMount(() => {
    motion = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    start();
    const watch = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) redraw(); });
    watch.observe(canvas);
    const wake = () => { last = 0; redraw(); };
    const lost = (event: Event) => { event.preventDefault(); renderer = undefined; };
    const restored = () => { start(); load(); };
    document.addEventListener('visibilitychange', wake);
    canvas.addEventListener('webglcontextlost', lost);
    canvas.addEventListener('webglcontextrestored', restored);
    canvas.addEventListener('wheel', wheel, { passive: false });
    load();
    return () => {
      watch.disconnect();
      document.removeEventListener('visibilitychange', wake);
      canvas.removeEventListener('webglcontextlost', lost);
      canvas.removeEventListener('webglcontextrestored', restored);
      canvas.removeEventListener('wheel', wheel);
      cancelAnimationFrame(frame);
      renderer?.dispose();
      renderer = undefined;
    };
  });

  $effect(() => {
    void [scene, width, height];
    untrack(load);
  });
  $effect(() => {
    void view;
    untrack(() => {
      target = rest();
      entered = performance.now();
      Object.assign(camera, target, { yaw: target.yaw - .35, zoom: .85 });
      redraw();
    });
  });
  // Labels are new elements after a scene change, and need a place.
  $effect(() => {
    void [scene.labels, width];
    measure();
    redraw();
  });
</script>

<div class="stage relative h-[440px] sm:h-[420px] overflow-hidden rounded-[20px] select-none" bind:clientWidth={width} bind:clientHeight={height}>
  <!-- svelte-ignore a11y_no_interactive_element_to_noninteractive_role -->
  <canvas bind:this={canvas} class="absolute inset-0 h-full w-full" class:dragging class:pointing={!!hovered} tabindex="0" role="application"
    aria-label={`${label}. Drag or use the arrow keys to orbit, plus and minus to zoom, 0 to reset. The panels below hold the same values.`}
    onpointerdown={down} onpointermove={move} onpointerup={up} onpointercancel={up} onpointerleave={() => { hovered = undefined; }} onkeydown={key}></canvas>
  <div bind:this={overlay} class="pointer-events-none absolute inset-0" aria-hidden="true">
    {#each scene.labels as item}
      <div class="tag" class:small={item.small} class:detail={item.detail}><strong>{item.title}</strong>{#if item.note}<span>{item.note}</span>{/if}</div>
    {/each}
  </div>
  {#if hovered}<div class="tip" style:left={`${Math.min(hovered.x + 14, width - 190)}px`} style:top={`${Math.max(8, hovered.y - 34)}px`}>{hovered.title}</div>{/if}
  {#if unavailable}<p class="muted absolute inset-0 grid place-items-center p-6 text-center">3D is unavailable in this browser. The panels below hold the same values.</p>{/if}
  <div class="controls absolute end-[10px] bottom-[10px] flex gap-[6px]">
    <button type="button" class="control" aria-pressed={!motion} aria-label={motion ? 'Pause motion' : 'Play motion'}
      onclick={() => { motion = !motion; last = 0; redraw(); }}>{motion ? 'Ⅱ' : '▶'}</button>
    <button type="button" class="control" aria-label="Zoom out" onclick={() => scale(1 / 1.2)}>−</button>
    <button type="button" class="control" aria-label="Zoom in" onclick={() => scale(1.2)}>+</button>
    <button type="button" class="control" onclick={reset}>Reset</button>
  </div>
</div>

<style>
  .stage { background: radial-gradient(80% 65% at 50% 50%, rgba(60,195,145,.12), transparent 70%), var(--base); }
  .stage::after { content: ''; position: absolute; inset: 0; pointer-events: none; opacity: .35;
    background-image: linear-gradient(rgba(255,255,255,.045) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.045) 1px, transparent 1px);
    background-size: 44px 44px; mask: radial-gradient(70% 70% at 50% 55%, #000, transparent); }
  canvas { position: absolute; touch-action: pan-y; cursor: grab; z-index: 1; }
  canvas.pointing { cursor: pointer; }
  canvas.dragging { cursor: grabbing; }
  .stage > div:first-of-type { z-index: 2; }
  .tag { position: absolute; left: 0; top: 0; display: grid; justify-items: center; white-space: nowrap; line-height: 1.25; text-shadow: 0 1px 8px #000, 0 0 3px #000; }
  .tag strong { font-size: 12px; font-weight: 650; letter-spacing: .08em; text-transform: uppercase; }
  .tag span { font-size: 12px; color: var(--muted); }
  .tag.small strong { font-size: 12px; font-weight: 550; letter-spacing: 0; text-transform: none; }
  .tip { position: absolute; z-index: 3; max-width: 180px; padding: 4px 9px; border-radius: 8px; font-size: 12px; pointer-events: none;
    background: #333; }
  .controls { z-index: 3; }
  @media (max-width: 640px) {
    .tag strong { letter-spacing: 0; text-transform: none; }
    .tag.detail { display: none; }
  }
</style>
