<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { api } from './api';
  import Chart from './Chart.svelte';
  import { address, go } from './place';
  import { bytes, clock, duration, host, logoStyle, number } from './types';
  import type { Gpu, MonitorReply, Resources, Sample, Snapshot } from './management-types';

  let { snapshot, worker, visible, lost }: {
    snapshot: Snapshot | null; worker: string | null; visible: boolean;
    /** The master itself does not answer. */
    lost: boolean;
  } = $props();

  const KEEP = 15 * 60_000;
  let range = $state(5);
  let detailed = $state(false);
  let live = $state(true);
  let copied = $state('');
  let now = $state(Date.now());
  let output = $state.raw<[number, number][]>([]);
  let resources = $state.raw<Resources | null>(null);
  let samples = $state.raw<Sample[]>([]);
  let problem = $state('');
  // Pausing keeps the numbers on screen together with the charts.
  let view = $state.raw<Snapshot | null>(null);
  $effect(() => { if (live) view = snapshot; });

  let controller: AbortController | undefined;
  async function read() {
    if (controller || !live || !visible || document.hidden) return;
    const current = controller = new AbortController();
    try {
      const query = new URLSearchParams({ after: String(samples.at(-1)?.at ?? 0) });
      if (worker) query.set('worker', worker);
      const reply = await api<MonitorReply>(`/v1/dashboard/monitor?${query}`, { signal: current.signal });
      now = reply.now;
      output = reply.output;
      problem = reply.error ?? '';
      if (reply.resources) {
        resources = reply.resources;
        samples = [...samples, ...reply.resources.samples].filter(sample => sample.at > now - KEEP);
      }
    } catch (cause) {
      if (!current.signal.aborted) problem = cause instanceof Error ? cause.message : 'The master is not answering.';
    } finally {
      if (controller === current) controller = undefined;
    }
  }

  onMount(() => {
    const timer = setInterval(read, 2000);
    return () => { clearInterval(timer); controller?.abort(); };
  });
  // Another worker is another machine, so its history starts afresh.
  $effect(() => {
    void worker;
    untrack(() => {
      controller?.abort();
      controller = undefined;
      samples = [];
      resources = null;
    });
  });
  $effect(() => { if (visible && live && worker !== undefined) untrack(read); });

  const from = $derived(now - range * 60_000);
  const inRange = $derived(samples.filter(sample => sample.at >= from));
  const last = $derived(samples.at(-1));
  const gpus = $derived(last?.gpus ?? []);

  // Generation speed: tokens written in each slice of the range.
  const speed = $derived.by(() => {
    const slice = range === 1 ? 2 : range === 5 ? 4 : 12;
    const end = Math.floor(now / 1000 / slice) * slice;
    const start = Math.floor(from / 1000 / slice) * slice;
    const sums = new Map<number, number>();
    for (const [second, tokens] of output) {
      const at = Math.floor(second / slice) * slice;
      sums.set(at, (sums.get(at) ?? 0) + tokens);
    }
    const points: [number, number][] = [];
    for (let at = start; at < end; at += slice) points.push([(at + slice / 2) * 1000, (sums.get(at) ?? 0) / slice]);
    return { points, written: output.some(([second]) => second * 1000 >= from) };
  });
  const speedMax = $derived(ceiling(Math.max(10, ...speed.points.map(point => point[1]))));

  /** The next round number above a value, for the top of a chart. */
  function ceiling(value: number) {
    const unit = 10 ** Math.floor(Math.log10(value || 1));
    return [1, 1.5, 2, 3, 5, 7.5, 10].map(step => step * unit).find(step => step >= value)!;
  }

  const line = (read: (sample: Sample) => number | null | undefined) =>
    inRange.flatMap(sample => { const value = read(sample); return value == null ? [] : [[sample.at, value] as [number, number]]; });
  const top = (...lines: [number, number][][]) => ceiling(Math.max(1024, ...lines.flat().map(point => point[1])) * 1.1);
  const reads = $derived(line(sample => sample.disk_read));
  const writes = $derived(line(sample => sample.disk_write));
  const received = $derived(line(sample => sample.net_in));
  const sent = $derived(line(sample => sample.net_out));
  const share = (part?: number | null, whole?: number | null) => part == null || !whole ? null : Math.min(100, part * 100 / whole);
  // Energy over the range, from power readings and the time between them.
  const energy = $derived.by(() => {
    let joules = 0;
    for (let i = 1; i < inRange.length; i++) {
      const step = (inRange[i].at - inRange[i - 1].at) / 1000;
      if (step < 12) joules += step * inRange[i].gpus.reduce((sum, gpu) => sum + (gpu.power ?? 0), 0);
    }
    return joules / 3600;
  });

  const requests = $derived(view?.requests ?? []);
  const active = $derived(requests.filter(row => row.phase === 'incoming' || row.phase === 'processing'));
  const recent = $derived(requests.filter(row => row.started_ms && row.started_ms >= from));
  const written = $derived(recent.reduce((sum, row) => sum + (row.completion_tokens ?? 0), 0));
  const decoded = $derived(requests.find(row => row.tokens_per_second != null));
  const prompted = $derived(requests.find(row => row.prompt_tokens_per_second != null));
  const first = $derived(requests.find(row => row.first_token_ms != null));
  const offline = $derived(!!view?.server.worker_error);
  const loading = $derived(view?.models.filter(model => model.loading) ?? []);
  const loaded = $derived(view?.models.filter(model => model.resident) ?? []);
  const shown = $derived(active[0]?.model || loading[0]?.id || loaded[0]?.id || '');
  const status = $derived(!live ? { label: 'Paused', tone: 'limited' }
    : lost ? { label: 'Connection lost', tone: 'failed' }
    : !view ? { label: 'Connecting', tone: '' }
    : !view.workers.length ? { label: 'No worker', tone: '' }
    : offline ? { label: 'Worker offline', tone: 'failed' }
    : loading.length ? { label: 'Starting', tone: 'in_flight' }
    : active.length ? { label: 'Generating', tone: 'in_flight' }
    : loaded.length ? { label: 'Ready', tone: 'completed' }
    : { label: 'Idle', tone: '' });
  const activity = $derived(loading.length ? `Loading ${loading[0].id}`
    : active.length ? `${active.length} ${active.length === 1 ? 'request' : 'requests'} running`
    : loaded.length > 1 ? `${loaded.length} models loaded` : '');

  // How the newest measured request filled its model's context window.
  const context = $derived.by(() => {
    for (const row of requests) {
      const size = view?.models.find(model => model.id === row.model)?.context_tokens;
      if (!size || !row.prompt_tokens) continue;
      const cached = Math.min(row.cached_tokens ?? 0, row.prompt_tokens);
      const parts = [
        { name: 'Cached prompt', tokens: cached, color: 'var(--info)' },
        { name: 'New prompt', tokens: row.prompt_tokens - cached, color: 'var(--good)' },
        { name: 'Output', tokens: row.completion_tokens ?? 0, color: 'var(--warn)' },
      ];
      const used = parts.reduce((sum, part) => sum + part.tokens, 0);
      let at = 0;
      return { model: row.model!, size, used, free: Math.max(0, size - used),
        parts: parts.map(part => { const start = at; at += part.tokens / size * 100; return { ...part, start, length: Math.min(100 - start, part.tokens / size * 100) }; }) };
    }
  });

  const history = (read: (row: Snapshot['requests'][number]) => number | null | undefined) =>
    recent.flatMap(row => { const value = read(row); return value == null ? [] : [[row.started_ms!, value] as [number, number]]; }).reverse();
  const gpuLine = (read: (gpu: Gpu) => number | null) => line(sample => sample.gpus[0] && read(sample.gpus[0]));
  const details = $derived([
    { name: 'Time to first token', points: history(row => row.first_token_ms), text: duration, color: 'var(--good)' },
    { name: 'Request time', points: history(row => row.phase === 'completed' ? row.latency_ms : null), text: duration, color: 'var(--info)' },
    { name: 'GPU temperature', points: gpuLine(gpu => gpu.temperature), text: (value: number | null) => fixed(value, ' °C'), color: 'var(--warn)' },
    { name: 'GPU power', points: gpuLine(gpu => gpu.power), text: (value: number | null) => fixed(value, ' W'), color: 'var(--pink)' },
  ]);

  const fixed = (value: number | null | undefined, unit = '', digits = 0) => value == null ? '—' : value.toFixed(digits) + unit;
  const cpuName = (name: string) => name.replace(/\((R|TM)\)|\bCPU\b|\bProcessor\b|@.*$|\b\d+-Core\b/gi, '').replace(/\s+/g, ' ').trim();
  function outcome(row: Snapshot['requests'][number]) {
    if (row.phase === 'incoming') return { label: 'Waiting', tone: 'in_flight' };
    if (row.phase === 'processing') return { label: 'Generating', tone: 'in_flight' };
    if (row.phase === 'cancelled') return { label: 'Cancelled', tone: 'cancelled' };
    if (row.phase === 'failed') return { label: `Failed${row.status ? ` ${row.status}` : ''}`, tone: 'failed' };
    return row.finish_reason === 'length' ? { label: 'Hit limit', tone: 'limited' } : { label: 'Completed', tone: 'completed' };
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(JSON.stringify({ at: new Date(now).toISOString(), worker, machine: resources?.machine, reading: last, requests: requests.slice(0, 20) }, null, 2));
      copied = 'Copied';
    } catch {
      copied = 'Copy unavailable';
    }
    setTimeout(() => copied = '', 1500);
  }
</script>

{#snippet empty(text: string)}<p class="dim text-[12px]">{text}</p>{/snippet}

<header class="page-head">
  <div>
    <h1>Monitor <span class="pill"><i class={`dot ${status.tone}`}></i>{status.label}</span></h1>
    <p>Speed and requests cover everything this master serves.{worker ? ` The hardware is ${host(worker)}.` : ''}</p>
  </div>
  <div class="tools">
    <div class="seg" role="group" aria-label="Detail">
      <button aria-pressed={!detailed} onclick={() => detailed = false}>Overview</button>
      <button aria-pressed={detailed} onclick={() => detailed = true}>Detailed</button>
    </div>
    <div class="seg" role="group" aria-label="Time range">
      {#each [1, 5, 15] as minutes}<button aria-pressed={range === minutes} onclick={() => range = minutes}>{minutes}m</button>{/each}
    </div>
    <button class="switch" role="switch" aria-checked={live} onclick={() => { live = !live; }}>Live monitor <i></i></button>
    <button class="icon" aria-label="Copy the current readings" title={copied || 'Copy the current readings'} onclick={copy}>
      {#if copied === 'Copied'}<svg viewBox="0 0 24 24" class="stroke"><path d="m5 12 5 5 9-10" /></svg>
      {:else}<svg viewBox="0 0 24 24" class="stroke"><rect x="9" y="9" width="11" height="11" rx="2.5" /><path d="M5 15V6.500A2.500 2.500 0 0 1 7.500 4H15" /></svg>{/if}
    </button>
  </div>
</header>

<div class="monitor">
  <section class="card speed" aria-label="Generation">
    <div class="speed-head pb-3">
      <div class="min-w-0"><div>Model</div>
        {#if shown}<strong class="mono text-[13px] font-medium text-(--text) break-all"><span class="logo" style={logoStyle(shown)} aria-hidden="true"></span>{shown}</strong>
        {:else}<strong class="text-[13px] font-medium text-(--text)">{offline ? 'Unknown while the worker is offline' : 'No model loaded'}</strong>{/if}
      </div>
      <span class="break-all">{activity}</span>
    </div>
    <div class="speed-head border-t border-t-(--line) !pt-3">
      <span class="legend"><i></i>Generation speed</span><span>{number(speedMax)} tok/s</span>
    </div>
    <div class="plot relative h-[190px]" role="img" aria-label={speed.written ? `Generation speed over ${range} minutes, latest ${fixed(speed.points.at(-1)?.[1], ' tokens per second', 1)}` : `No tokens in the last ${range} minutes`}>
      {#if speed.written}<Chart series={[{ points: speed.points, color: 'var(--good)', fill: true }]} {from} to={now} max={speedMax} gap={30_000} />
      {:else}<p class="dim absolute inset-0 grid place-items-center">No tokens in the last {range} min</p>{/if}
    </div>
    <dl class="figures">
      <div><dt><i class="dot live"></i>Generation</dt><dd>{fixed(decoded?.tokens_per_second, '', 1)} <small>tok/s</small></dd><dd>{decoded ? 'last reply' : 'no reply yet'}</dd></div>
      <div><dt>Prompt reading</dt><dd>{fixed(prompted?.prompt_tokens_per_second, '', prompted && prompted.prompt_tokens_per_second! < 100 ? 1 : 0)} <small>tok/s</small></dd><dd>{prompted ? 'last reply' : 'not reported yet'}</dd></div>
      <div><dt>Time to first token</dt><dd>{duration(first?.first_token_ms ?? null)}</dd><dd>{first ? 'last streamed reply' : 'no streamed reply yet'}</dd></div>
      <div><dt>Requests</dt><dd>{number(recent.length)}</dd><dd>{number(written)} tokens out in {range}m</dd></div>
    </dl>
  </section>

  {#if problem && !offline && !lost}<p class="warn px-2" role="status">{problem}{last ? ' Showing the last readings.' : ''}</p>{/if}

  {#if !worker}
    <section class="card dim">{view?.workers.length ? 'Choose a worker in the sidebar to see its hardware.' : view ? 'No worker is connected, so there is no hardware to show.' : 'Connecting…'}</section>
  {:else if last || !(problem || offline || lost)}
    <div class="hardware">
      <section class="card meter">
        <header><span class="chip"><svg viewBox="0 0 24 24" class="stroke"><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9.500 9.500h5v5h-5zM9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3" /></svg></span><h2>CPU</h2></header>
        <div class="big">{fixed(last?.cpu, '%')}</div>
        {#if resources?.machine.cpu}<p class="dim text-[12px]">{[cpuName(resources.machine.cpu), resources.machine.cores && `${resources.machine.cores} cores`, `${resources.machine.threads} threads`].filter(Boolean).join(' · ')}</p>{/if}
        <div class="threads" aria-hidden="true">{#each resources?.threads ?? [] as load}<span title={fixed(load, '%')}><i style:height={`${load}%`}></i></span>{/each}</div>
        <p class="pair"><span>Infer and its engines</span><b>{fixed(last?.own_cpu, '% of the machine', 1)}</b></p>
        <div class="bleed"><Chart series={[{ points: line(sample => sample.cpu), color: 'var(--good)', fill: true }]} {from} to={now} max={100} /></div>
      </section>

      <section class="card meter">
        <header><span class="chip"><svg viewBox="0 0 24 24" class="stroke"><rect x="3" y="7" width="18" height="10" rx="2" /><path d="M7 10.500v3M12 10.500v3M17 10.500v3M7 17v2.500M12 17v2.500M17 17v2.500" /></svg></span><h2>Memory</h2><span>{fixed(share(last?.memory_used, last?.memory_total), '% used')}</span></header>
        <div class="big">{bytes(last?.memory_used)} <small>/ {bytes(last?.memory_total)}</small></div>
        {#if last?.memory_total}<p class="dim text-[12px]">{bytes(last.memory_total - (last.memory_used ?? 0))} available</p>{/if}
        <div class="track mt-1"><i style:width={`${share(last?.own_memory, last?.memory_total) ?? 0}%`}></i><i style:background="var(--info)" style:width={`${share(Math.max(0, (last?.memory_used ?? 0) - (last?.own_memory ?? 0)), last?.memory_total) ?? 0}%`}></i></div>
        <p class="pair"><span><b class="square bg-(--good)"></b> Infer {bytes(last?.own_memory)}</span><span><b class="square bg-(--info)"></b> Other {bytes(last?.memory_used == null ? null : Math.max(0, last.memory_used - (last.own_memory ?? 0)))}</span></p>
        {#if last?.swap_total}
          <p class="pair mt-1"><span>Swap</span><b>{bytes(last.swap_used)} / {bytes(last.swap_total)}</b></p>
          <div class="track"><i style:background="var(--warn)" style:width={`${share(last.swap_used, last.swap_total) ?? 0}%`}></i></div>
        {/if}
        <div class="bleed"><Chart series={[{ points: line(sample => share(sample.memory_used, sample.memory_total)), color: 'var(--info)', fill: true }]} {from} to={now} max={100} /></div>
      </section>

      <section class="card meter">
        <header><span class="chip"><svg viewBox="0 0 24 24" class="stroke"><rect x="3" y="6" width="18" height="11" rx="2" /><circle cx="12" cy="11.500" r="2.800" /><path d="M6.500 9.500v4M17.500 9.500v4M6 17v2.500M10 17v2.500" /></svg></span><h2>GPU</h2><span>{gpus[0]?.pcie ?? ''}</span></header>
        {#if gpus[0]}
          <div class="big">{fixed(gpus[0].load, '%')} <small>load</small></div>
          <p class="dim text-[12px]">{gpus[0].name}</p>
          <p class="pair"><span>{[gpus[0].temperature != null && fixed(gpus[0].temperature, ' °C'), gpus[0].power != null && fixed(gpus[0].power, ' W')].filter(Boolean).join(' · ')}</span>{#if energy > 0}<span>{fixed(energy, ' Wh', energy < 10 ? 2 : 1)} in {range}m</span>{/if}</p>
          {#if detailed}<p class="pair"><span>{fixed(gpus[0].clock_mhz, ' MHz')}{gpus[0].fan != null ? ` · fan ${fixed(gpus[0].fan, '%')}` : ''}</span><span>limit {fixed(gpus[0].power_limit, ' W')}</span></p>{/if}
          <p class="pair mt-1"><span>VRAM</span><b>{bytes(gpus[0].memory_used)} / {bytes(gpus[0].memory_total)}</b></p>
          <div class="track"><i style:background="var(--pink)" style:width={`${share(gpus[0].memory_used, gpus[0].memory_total) ?? 0}%`}></i></div>
          {#each gpus.slice(1) as gpu}<p class="pair"><span>{gpu.name} · {fixed(gpu.load, '%')}</span><b>{bytes(gpu.memory_used)} / {bytes(gpu.memory_total)}</b></p>{/each}
          <div class="bleed"><Chart series={[{ points: gpuLine(gpu => gpu.load), color: 'var(--pink)', fill: true }]} {from} to={now} max={100} /></div>
        {:else}{@render empty(last ? 'No NVIDIA GPU answered on this worker.' : 'Waiting for the first reading.')}{/if}
      </section>

      <section class="card meter">
        <header><span class="chip"><svg viewBox="0 0 24 24" class="stroke"><path d="M4 13h16M6.500 5h11L20 13v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-4zM16 16h.01" /></svg></span><h2>Disk and network</h2></header>
        {#if resources?.models_total != null}
          <p class="pair"><span>Models drive</span><b>{bytes(resources.models_free)} free</b></p>
          <div class="track"><i style:background="var(--warn)" style:width={`${share(resources.models_total - (resources.models_free ?? 0), resources.models_total) ?? 0}%`}></i></div>
        {/if}
        {#each [
          { name: 'Disk', left: 'Read', right: 'Write', a: last?.disk_read, b: last?.disk_write, lines: [reads, writes] },
          { name: 'Network', left: 'In', right: 'Out', a: last?.net_in, b: last?.net_out, lines: [received, sent] },
        ] as group}
          <h3 class="mt-1.5 text-[12px] font-semibold">{group.name}</h3>
          <dl class="rates">
            <div><dt><i class="square bg-(--info)"></i>{group.left}</dt><dd>{bytes(group.a, '/s')}</dd></div>
            <div><dt><i class="square bg-(--warn)"></i>{group.right}</dt><dd>{bytes(group.b, '/s')}</dd></div>
          </dl>
          <div class="h-[46px]"><Chart series={[{ points: group.lines[0], color: 'var(--info)', fill: true }, { points: group.lines[1], color: 'var(--warn)' }]} {from} to={now} max={top(...group.lines)} /></div>
        {/each}
      </section>
    </div>
  {/if}

  {#if worker && last && resources?.machine.container}<p class="dim px-2 text-[12px]">This worker runs in a container. The GPU is the real one. CPU, memory, disk and network cover what the container can see, which with Docker Desktop is its virtual machine.</p>{/if}

  {#if detailed}
    <section class="card">
      <h2>Over the last {range} min</h2>
      <div class="minis">
        {#each details as item (item.name)}
          <div class="min-w-0">
            <p class="pair"><span>{item.name}</span><b>{item.text(item.points.at(-1)?.[1] ?? null)}</b></p>
            <div class="h-[70px] mt-1.5">{#if item.points.length > 1}<Chart series={[{ points: item.points, color: item.color, fill: true }]} {from} to={now} max={Math.max(1, ...item.points.map(point => point[1])) * 1.15} gap={item.name.startsWith('GPU') ? 12_000 : KEEP} />
              {:else}{@render empty('Not enough readings yet')}{/if}</div>
          </div>
        {/each}
      </div>
    </section>
  {/if}

  <div class="lower">
    <section class="card">
      <h2>Context window</h2>
      {#if context}
        <p class="dim text-[12px] break-all">{context.model}</p>
        <div class="flex flex-wrap items-center gap-x-6 min-[1100px]:block">
          <div class="donut min-[1100px]:mx-auto">
            <svg viewBox="0 0 36 36" class="h-full w-full -rotate-90" aria-hidden="true">
              <circle cx="18" cy="18" r="15.500" fill="none" stroke="rgba(255,255,255,.07)" stroke-width="3.600" />
              {#each context.parts as part}{#if part.length > 0}<circle cx="18" cy="18" r="15.500" fill="none" stroke={part.color} stroke-width="3.600" pathLength="100" stroke-dasharray={`${part.length} 100`} stroke-dashoffset={-part.start} />{/if}{/each}
            </svg>
            <div><strong>{fixed(context.used * 100 / context.size, '%', context.used * 100 / context.size < 10 ? 1 : 0)}</strong>of {number(context.size)}</div>
          </div>
          <dl class="keys min-w-[170px] flex-1">
            {#each context.parts as part}<div><dt><i class="square" style:background={part.color}></i>{part.name}</dt><dd>{number(part.tokens)}</dd></div>{/each}
            <div><dt><i class="square bg-[#555]"></i>Free</dt><dd>{number(context.free)}</dd></div>
          </dl>
        </div>
      {:else}<div class="mt-2">{@render empty('Fills in after a request that reports its tokens.')}</div>{/if}
    </section>

    <section class="card table-card">
      <div class="table-title mb-1.5 flex items-center justify-between gap-3"><h2>Recent requests</h2><button class="link" onclick={() => go('activity')}>Open API activity ›</button></div>
      {#if requests.length}
        <table aria-label="Recent requests">
          <thead><tr><th scope="col">Time</th><th scope="col">Request</th><th scope="col" class="end minor">Prompt</th><th scope="col" class="end extra">Cached</th><th scope="col" class="end minor">Output</th><th scope="col" class="end minor">Tok/s</th><th scope="col" class="end extra">First token</th><th scope="col" class="end">Duration</th></tr></thead>
          <tbody>
            {#each requests.slice(0, detailed ? 25 : 8) as row (row.id)}
              {@const result = outcome(row)}
              <!-- The link inside does the same for the keyboard. -->
              <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
              <tr class="open" onclick={event => { if (!(event.target as Element).closest('a')) go('activity', row.id); }}>
                <td class="dim">{clock(row)}</td>
                <td role="rowheader" class="w-full max-w-0"><a href={address('activity', row.id)} draggable="false"><i class={`dot mr-2 ${result.tone}`}></i>{result.label}<span class="mono dim block truncate text-[12px]">{row.model || row.endpoint}</span></a></td>
                <td class="end minor">{row.prompt_tokens ? number(row.prompt_tokens) : '—'}</td>
                <td class="end extra">{number(row.cached_tokens ?? null)}</td>
                <td class="end minor">{row.completion_tokens ? number(row.completion_tokens) : '—'}</td>
                <td class="end minor">{fixed(row.tokens_per_second, '', 1)}</td>
                <td class="end extra">{duration(row.first_token_ms ?? null)}</td>
                <td class="end">{row.phase === 'incoming' || row.phase === 'processing' ? '…' : duration(row.latency_ms)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      {:else}<div class="px-5 pb-3">{@render empty('No requests yet. Point an OpenAI or Anthropic client at this master.')}</div>{/if}
    </section>
  </div>
</div>
