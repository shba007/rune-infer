<script lang="ts">
  import { MediaQuery } from 'svelte/reactivity';
  import Files from './Files.svelte';
  import type { CatalogModel, Score, StorageEntry, View } from './management-types';
  import { benchmark, compact, elsewhere, explain, measured, order, points, sizes, standing } from './models';
  import type { Kind } from './models';
  import { address, go } from './place';
  import { ago, bytes, host, logoStyle } from './types';

  let { view, item, visible, onload, oninstall, onupdate, onuninstall, onrefresh, ondelete }: {
    view: View;
    /** The model named in the address. */
    item: string | undefined;
    visible: boolean;
    onload: (model: CatalogModel) => void; oninstall: (model: CatalogModel) => void;
    onupdate: (model: CatalogModel) => void; onuninstall: (model: CatalogModel) => void;
    onrefresh: () => void; ondelete: (entry: StorageEntry, files: number, why: string) => void;
  } = $props();

  type Column = 'name' | 'does' | 'engine' | 'size' | 'disk' | 'score' | 'by' | 'status';
  const columns: Record<'models' | 'scores', { id: Column; name: string; hide?: 'minor' | 'extra'; falls?: boolean }[]> = {
    models: [{ id: 'name', name: 'Model' }, { id: 'does', name: 'Good at', hide: 'minor' }, { id: 'engine', name: 'Runs on', hide: 'extra' }, { id: 'size', name: 'Size', hide: 'minor', falls: true }, { id: 'disk', name: 'On disk', hide: 'extra', falls: true }, { id: 'status', name: 'Status' }],
    scores: [{ id: 'name', name: 'Model' }, { id: 'score', name: 'Score', falls: true }, { id: 'by', name: 'Measured by', hide: 'minor' }, { id: 'size', name: 'Size', hide: 'minor', falls: true }, { id: 'status', name: 'Status' }],
  };
  const filters: { id: string; name: string; kinds: Kind[] }[] = [
    { id: 'all', name: 'All supported', kinds: order.filter(kind => kind !== 'unsupported') },
    { id: 'loaded', name: 'Loaded', kinds: ['loaded'] },
    { id: 'installed', name: 'Installed', kinds: ['loaded', 'installed', 'broken'] },
    { id: 'update', name: 'Update available', kinds: order },
    { id: 'broken', name: 'Needs attention', kinds: ['broken'] },
    { id: 'cloud', name: 'Cloud', kinds: ['cloud'] },
    { id: 'away', name: 'Elsewhere or offline', kinds: ['away'] },
    { id: 'available', name: 'Not installed', kinds: ['available'] },
    { id: 'unsupported', name: 'Unsupported', kinds: ['unsupported'] },
  ];

  const narrow = new MediaQuery('(max-width: 1099px)');
  let show = $state<'models' | 'scores'>('models');
  let browsing = $state(false);
  let search = $state('');
  let status = $state('all');
  let ability = $state('');
  let size = $state('');
  let chosenBenchmark = $state('');
  // Each view keeps its own order. Scores start with the best.
  let sorts = $state<Record<'models' | 'scores', { by: Column; reversed: boolean }>>({ models: { by: 'status', reversed: false }, scores: { by: 'score', reversed: false } });
  const sort = $derived(sorts[show]);

  const models = $derived(view.data?.models ?? []);
  /** What each model keeps on the disk of the chosen worker. A shared file counts for each. */
  const kept = $derived.by(() => {
    const found = new Map<string, { name: string; bytes: number; shared: boolean }[]>();
    const walk = (entry: StorageEntry) => {
      entry.children.forEach(walk);
      if (entry.usage !== 'used') return;
      for (const id of entry.models ?? []) found.set(id, [...found.get(id) ?? [], { name: entry.label.split('/').at(-1)!, bytes: entry.bytes, shared: entry.models!.length > 1 }]);
    };
    view.storage.entries.forEach(walk);
    return found;
  });
  const disk = (m: CatalogModel) => kept.get(m.id)?.reduce((sum, file) => sum + file.bytes, 0) ?? null;
  /** Also a model that is held back because its file is not the one the registry lists. */
  const updatable = (m: CatalogModel) => !!m.candidate?.update;
  const passes = (m: CatalogModel, filter: { id: string; kinds: Kind[] }) => filter.id === 'update' ? updatable(m) : filter.kinds.includes(kindOf(m));
  const standings = $derived(new Map(models.map(m => [m.id, standing(m, view)])));
  const kindOf = (m: CatalogModel) => standings.get(m.id)!.kind;
  const abilities = $derived([...new Set(models.flatMap(m => m.abilities))].sort());

  /** Every benchmark with a score, the most used first. */
  const benchmarks = $derived.by(() => {
    const found = new Map<string, number>();
    for (const m of models) for (const score of m.scores) found.set(benchmark(score), (found.get(benchmark(score)) ?? 0) + 1);
    return [...found].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  });
  const ranked = $derived(benchmarks.some(([name]) => name === chosenBenchmark) ? chosenBenchmark : benchmarks[0]?.[0] ?? '');
  const scoreOf = (m: CatalogModel): Score | undefined => m.scores.find(score => benchmark(score) === ranked);

  // Everything the filters leave, before the status filter, so the page can say what it hides.
  const matching = $derived(models.filter(m => {
    const term = search.trim().toLowerCase();
    const tier = sizes.find(entry => entry.id === size);
    return (!term || `${m.id} ${m.name}`.toLowerCase().includes(term))
      && (!ability || m.abilities.includes(ability))
      && (!tier || (m.params != null && m.params > tier.over && m.params <= tier.to))
      && (show === 'models' || !!scoreOf(m));
  }));
  const counts = $derived(new Map(filters.map(filter => [filter.id, matching.filter(m => passes(m, filter)).length])));
  const rows = $derived.by(() => {
    const { by, reversed } = sort;
    const filter = filters.find(filter => filter.id === status)!;
    const text = (a?: string | null, b?: string | null) => !a || !b ? Number(!a) - Number(!b) : a.localeCompare(b) * (reversed ? -1 : 1);
    // A model without the value goes last, whichever way the column runs.
    const largest = (a?: number | null, b?: number | null) => a == null || b == null ? Number(a == null) - Number(b == null) : (b - a) * (reversed ? -1 : 1);
    const compare = (a: CatalogModel, b: CatalogModel) => {
      switch (by) {
        case 'name': return text(a.name, b.name);
        case 'does': return text(a.abilities[0], b.abilities[0]);
        case 'engine': return text(engine(a), engine(b));
        case 'size': return largest(a.params, b.params);
        case 'disk': return largest(disk(a), disk(b));
        case 'by': return text(scoreOf(a)?.measured_by, scoreOf(b)?.measured_by);
        case 'score': {
          const [x, y] = [scoreOf(a), scoreOf(b)];
          return x?.higher_is_better === false ? -largest(x.score, y?.score) : largest(x?.score, y?.score);
        }
        case 'status': return (order.indexOf(kindOf(a)) - order.indexOf(kindOf(b))) * (reversed ? -1 : 1);
      }
    };
    return matching.filter(m => passes(m, filter)).sort((a, b) => compare(a, b) || a.name.localeCompare(b.name));
  });
  const hidden = $derived(status === 'all' ? matching.filter(m => kindOf(m) === 'unsupported').length : 0);
  const ready = $derived(models.filter(m => ['loaded', 'installed', 'cloud'].includes(kindOf(m))).length);
  const engine = (m: CatalogModel) => m.provider || m.engine_display || '';

  // The model stays chosen while another tab is open, and while filters hide it.
  let last = $state<string>();
  $effect(() => { if (visible && item) last = item; });
  const wanted = $derived(item ?? (narrow.current ? undefined : last));
  const selected = $derived(wanted ? models.find(m => m.id === wanted) : narrow.current ? undefined : rows[0]);
  $effect(() => {
    if (visible && !item && !narrow.current && selected) go('catalog', selected.id, true);
  });

  // On a narrow screen the details are a page of their own, and Back returns to the same place in the list.
  /** A link to a model leaves the files. */
  const filing = $derived(browsing && !item);
  const alone = $derived(narrow.current && !!item);
  let left = 0;
  let wasAlone = false;
  $effect(() => {
    if (!visible || alone === wasAlone) return;
    wasAlone = alone;
    scrollTo(0, alone ? 0 : left);
  });

  const stale = (m: CatalogModel) => !!view.readError || (!!view.data?.server.worker_error && m.locality !== 'CLOUD');
  const now = $derived(selected && standings.get(selected.id));
  const change = $derived(selected && view.changes[selected.id]);
  const working = $derived(change?.doing ?? (selected?.loading ? 'Loading' : ''));
  const failed = $derived(selected && view.failures[selected.id]);
  const loadedOn = $derived(selected?.warm_on.filter(url => view.data?.workers.some(w => w.url === url && w.online)) ?? []);
  const facts = $derived(!selected ? [] : ([
    ['Good at', selected.abilities.join(', ')],
    ['Runs on', engine(selected)],
    ['Size', selected.params != null && `${compact(selected.params)} parameters`],
    ['Context', selected.context_tokens && `${selected.context_tokens.toLocaleString()} tokens`],
    ['Requests', `${selected.requests}${selected.errors ? `, ${selected.errors} failed` : ''}`],
    ['Average speed', selected.avg_tps != null && `${selected.avg_tps.toFixed(1)} tok/s`],
    ['Load time', selected.load_ms != null && `${(selected.load_ms / 1000).toFixed(1)} s`],
    ['Loaded on', loadedOn.map(host).join(', ')],
    ['Also on', elsewhere(selected, view.worker).filter(url => !loadedOn.includes(url)).map(host).join(', ')],
  ] as [string, string | false | null | undefined | 0][]).filter(([, value]) => value));

  function open(event: MouseEvent & { currentTarget: HTMLElement }, m: CatalogModel) {
    // A new browser tab is the browser's business.
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    // Letting go after selecting text in this row is not a click on it.
    const text = getSelection();
    if (text?.toString() && event.currentTarget.contains(text.anchorNode)) return;
    left = scrollY;
    go('catalog', m.id);
  }
  function back() {
    if (history.state?.from === address('catalog')) history.back();
    else go('catalog', undefined, true);
  }
  function sortBy(by: Column) {
    sorts[show] = { by, reversed: sort.by === by && !sort.reversed };
  }
  function clear() { search = ability = size = ''; status = 'all'; }
</script>

<header class="page-head">
  {#if alone}
    <button onclick={back}>‹ Models</button>
  {:else}
    <div>
      <h1>Models</h1>
      <p>{#if view.data}{ready} ready to use · {rows.length} shown{#if hidden}{' · '}<button class="link underline" onclick={() => { status = 'unsupported'; }}>{hidden} unsupported hidden</button>{/if}{#if view.lastRead && models.some(stale)}{' · '}last read {view.lastRead}{/if}{:else}Everything this master can run{/if}</p>
    </div>
    <div class="tools">
      <div class="seg" role="group" aria-label="View">
        <button aria-pressed={!filing && show === 'models'} onclick={() => { browsing = false; show = 'models'; }}>Models</button><button aria-pressed={!filing && show === 'scores'} onclick={() => { browsing = false; show = 'scores'; }}>Benchmarks</button><button aria-pressed={filing} onclick={() => { go('catalog'); browsing = true; }}>Files</button>
      </div>
      <button class="icon" aria-label="Refresh models" title="Refresh models" onclick={onrefresh}><svg viewBox="0 0 24 24" class="glyph" aria-hidden="true"><path d="M17.7 6.300A8 8 0 1 0 19.800 14h-2.200A6 6 0 1 1 16.200 7.800L13 11h7V4z" /></svg></button>
    </div>
  {/if}
</header>

<div class="catalog" class:hidden={filing}>
  <section class="card table-card !pt-3.5" class:hidden={alone}>
    <div class="tools px-4 pb-2.5">
      <input type="search" placeholder="Search models" aria-label="Search models" class="flex-1 min-w-[150px]! bg-(--secondary)!" bind:value={search}>
      {#if show === 'scores'}
        <select aria-label="Benchmark" class="max-sm:flex-1 max-sm:min-w-[130px]! bg-(--secondary)! max-w-[260px]" value={ranked} onchange={event => { chosenBenchmark = event.currentTarget.value; }}>
          {#each benchmarks as [name, count] (name)}<option value={name}>{name} ({count})</option>{/each}
        </select>
      {/if}
      <select aria-label="Status" class="max-sm:flex-1 max-sm:min-w-[130px]! bg-(--secondary)!" bind:value={status}>
        {#each filters as filter (filter.id)}
          {#if counts.get(filter.id) || filter.id === 'all' || filter.id === status}<option value={filter.id}>{filter.name} ({counts.get(filter.id)})</option>{/if}
        {/each}
      </select>
      <select aria-label="Good at" class="max-sm:flex-1 max-sm:min-w-[130px]! bg-(--secondary)!" bind:value={ability}>
        <option value="">Good at anything</option>
        {#each abilities as name (name)}<option value={name}>{name}</option>{/each}
      </select>
      <select aria-label="Size" class="max-sm:flex-1 max-sm:min-w-[130px]! bg-(--secondary)!" bind:value={size}>
        <option value="">Any size</option>
        {#each sizes as tier (tier.id)}<option value={tier.id}>{tier.name}</option>{/each}
      </select>
    </div>
    <table aria-label={show === 'models' ? 'Models' : `Models by ${ranked}`}>
      <thead><tr>
        {#each columns[show] as column (column.id)}
          {@const on = sort.by === column.id}
          <th scope="col" class={column.hide} aria-sort={on ? (!!column.falls === sort.reversed ? 'ascending' : 'descending') : undefined}>
            <button class="sort" class:on onclick={() => sortBy(column.id)}>{column.name}<span aria-hidden="true">{on ? (!!column.falls === sort.reversed ? '↑' : '↓') : ''}</span></button>
          </th>
        {/each}
      </tr></thead>
      <tbody>
        {#each rows as m (m.id)}
          {@const st = standings.get(m.id)!}
          {@const score = show === 'scores' ? scoreOf(m) : undefined}
          <!-- The link inside does the same for the keyboard. -->
          <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
          <tr class="open" class:selected={m.id === selected?.id} class:stale={stale(m)} onclick={event => open(event, m)}>
            <td role="rowheader"><div class="name"><span class="logo" style={logoStyle(m.id)} aria-hidden="true"></span><div>
              <a href={address('catalog', m.id)} aria-current={m.id === selected?.id ? 'true' : undefined} draggable="false"><strong>{m.name}</strong></a>
              {#if m.name !== m.id}<small>{m.id}</small>{/if}
            </div></div></td>
            {#if show === 'models'}
              <td class="minor"><div class="pill-row">{#each m.abilities.slice(0, 3) as name (name)}<span class="badge">{name}</span>{:else}<span class="dim">—</span>{/each}{#if m.abilities.length > 3}<span class="badge">+{m.abilities.length - 3}</span>{/if}</div></td>
              <td class="dim extra">{engine(m) || '—'}</td>
            {:else}
              <td class="tabular-nums">{score ? points(score) : '—'}</td>
              <td class="dim minor">{score ? measured(score) : '—'}</td>
            {/if}
            <td class="dim minor">{m.params != null ? compact(m.params) : '—'}</td>
            {#if show === 'models'}<td class="dim extra">{disk(m) != null ? bytes(disk(m)) : '—'}</td>{/if}
            <td class={st.cls}><span class="flex items-baseline gap-2"><i class={`dot shrink-0 ${st.tone}`}></i>{stale(m) && st.text !== 'Worker offline' ? `${st.text}, unconfirmed` : st.text}</span>{#if updatable(m)}<small class="warn">Update available</small>{/if}</td>
          </tr>
        {:else}
          <tr><td colspan="6" class="dim whitespace-normal!">
            {#if !models.length}{view.data?.server.worker_error || (view.data ? 'No models here.' : 'Reading the models…')}
            {:else if hidden}Only unsupported models match. <button class="link underline" onclick={() => { status = 'unsupported'; }}>Show {hidden}</button>
            {:else}No model matches these filters. <button class="link underline" onclick={clear}>Clear filters</button>{/if}
          </td></tr>
        {/each}
      </tbody>
    </table>
  </section>

  <aside class="card inspector" class:hidden={narrow.current && !alone} aria-label="Chosen model">
    {#if selected && now}
      <div>
        <h2><span class="logo" style={logoStyle(selected.id)} aria-hidden="true"></span>{selected.name}</h2>
        {#if selected.name !== selected.id}<p class="mono dim mt-1 break-all text-[12px]">{selected.id}</p>{/if}
      </div>
      <p class={now.cls}><i class={`dot mr-2 ${now.tone}`}></i>{now.text}</p>
      {#if change}<p class="dim">For {ago(Date.now() - change.since)} so far.{change.doing === 'Loading' && selected.load_ms ? ` It usually takes about ${ago(selected.load_ms)}.` : ''}</p>{/if}
      {#if failed}<p class="err break-words">{failed}</p>{/if}
      {#if selected.blocker}
        <p class={now.kind === 'broken' ? 'warn' : ''}>{explain(selected.blocker)}</p>
        {#if explain(selected.blocker) !== selected.blocker}<details class="dim"><summary>Technical detail</summary><p class="mono break-words mt-1.5 text-[12px]">{selected.blocker}</p></details>{/if}
      {/if}
      {#if view.worker && view.ready && selected.locality !== 'CLOUD'}
        {#if selected.installed || updatable(selected)}
          <div class="actions">
            {#if selected.installed && !selected.requires_live_session && !selected.blocker}<button class="primary" disabled={!!working} onclick={() => onload(selected)}>{working ? `${working}…` : selected.resident ? 'Unload' : 'Load'}</button>{/if}
            {#if updatable(selected)}<button class:primary={!selected.installed || !!selected.blocker} disabled={!!working || view.busy || !!selected.candidate?.locked} onclick={() => onupdate(selected)}>Update, {bytes(selected.download_bytes)}</button>{/if}
            <button class="danger" disabled={!!working || view.busy || !selected.candidate || !!selected.candidate.locked} onclick={() => onuninstall(selected)}>Uninstall</button>
          </div>
          {#if selected.candidate?.locked}<p class="dim">{selected.candidate.locked}</p>
          {:else if !selected.candidate}<p class="dim">It was added by hand, so it can only be removed by editing the catalog.</p>{/if}
        {:else if selected.candidate}
          <div class="actions"><button class="primary" disabled={view.busy || !!selected.candidate.locked} onclick={() => oninstall(selected)}>{selected.candidate.local_files?.length ? 'Configure local files' : `Install, ${bytes(selected.download_bytes)}`}</button></div>
          {#if selected.candidate.locked}<p class="dim">{selected.candidate.locked}</p>{/if}
        {:else if !selected.blocker}
          <p class="dim">{elsewhere(selected, view.worker).length ? 'It runs on another worker, and cannot be installed from here.' : 'It is not in the model registry, so it cannot be installed from here.'}</p>
        {/if}
      {/if}
      <dl class="facts">{#each facts as [name, value] (name)}<div><dt>{name}</dt><dd>{value}</dd></div>{/each}</dl>
      {#if kept.get(selected.id)?.length}
        <div>
          <h3>Files, {bytes(disk(selected))}</h3>
          <dl class="facts mt-2">{#each kept.get(selected.id)! as file}<div><dt class="break-all">{file.name}{file.shared ? ' (shared)' : ''}</dt><dd>{bytes(file.bytes)}</dd></div>{/each}</dl>
        </div>
      {/if}
      {#if selected.scores.length}
        <div class="scores">
          <h3>Benchmarks</h3>
          {#each selected.scores as score (benchmark(score))}
            <details>
              <summary><span>{benchmark(score)}</span><strong>{points(score)}</strong></summary>
              <p>{measured(score)}, {score.measured_on}.{score.higher_is_better ? '' : ' Lower is better.'} {score.notes ?? ''}</p>
              {#if /^https?:/.test(score.source_url ?? '')}<a href={score.source_url} target="_blank" rel="noreferrer">Source</a>{/if}
            </details>
          {/each}
        </div>
      {/if}
    {:else if wanted && models.length}
      <p><strong class="font-semibold break-all">{wanted}</strong> is not on this master.</p>
    {:else}
      <p class="dim">{models.length ? 'Choose a model to see its details.' : 'The chosen model appears here.'}</p>
    {/if}
  </aside>
</div>
{#if filing}<Files {view} {ondelete} />{/if}
