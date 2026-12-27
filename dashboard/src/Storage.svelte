<script lang="ts">
  import { tick } from 'svelte';
  import { bytes, host, shown } from './types';
  import type { StorageEntry, View } from './management-types';

  let { view, onscan, ondelete }: {
    view: View; onscan: () => void;
    ondelete: (entry: StorageEntry, files: number, why: string) => void;
  } = $props();

  const storage = $derived(view.storage);
  let path = $state<string[]>([]);
  let idle = $state(false);
  let table = $state<HTMLElement>();
  // The view changes with every read, and only another worker closes the folder.
  const worker = $derived(view.worker);
  $effect(() => { void worker; path = []; });

  const files = (entry: StorageEntry): StorageEntry[] => entry.children.length ? entry.children.flatMap(files) : entry.usage ? [entry] : [];
  const spare = (file: StorageEntry) => file.usage === 'unused' || file.usage === 'unfinished';

  /** The highest folders and files that hold nothing a model needs, each with its whole path. */
  function unneeded(entries: StorageEntry[], above = ''): StorageEntry[] {
    return entries.flatMap(entry => {
      const inside = files(entry);
      if (!inside.some(spare) || !entry.bytes) return [];
      const label = above + entry.label;
      return inside.every(spare) ? [{ ...entry, label }] : unneeded(entry.children, `${label}/`);
    }).sort((a, b) => b.bytes - a.bytes);
  }

  // Entries move between scans, so a folder is found by its name and not its place.
  const level = $derived.by(() => {
    let entries = storage.entries;
    const at: string[] = [];
    for (const label of path) {
      const next = entries.find(entry => entry.label === label && entry.children.length);
      if (!next) break;
      at.push(label);
      entries = next.children;
    }
    return { entries, at };
  });
  const sum = (entries: StorageEntry[]) => entries.reduce((total, entry) => total + entry.bytes, 0);
  /** Older workers list files without saying what they are for. */
  const judged = $derived(storage.entries.some(entry => files(entry).length));
  const free = $derived(unneeded(storage.entries));
  const rows = $derived(idle && judged ? free : level.entries);
  const total = $derived(sum(rows));
  const locked = $derived(free.length > 0 && !free.some(entry => entry.removable));

  const names = (models: string[]) => models.length > 2 ? `${models.length} models` : models.join(' and ');
  function purpose(entry: StorageEntry) {
    const inside = files(entry);
    if (!inside.length) return null;
    if (inside.every(file => file.usage === 'unfinished')) return { tone: 'warn', text: 'Unfinished download' };
    if (inside.every(spare)) return { tone: 'warn', text: 'Not used' };
    const used = [...new Set(inside.filter(file => file.usage === 'used').flatMap(file => file.models ?? []))];
    const near = [...new Set(inside.flatMap(file => file.models ?? []))];
    const rest = sum(inside.filter(spare));
    const text = !used.length ? `Next to ${names(near)}` : used.length > 1 && !entry.children.length ? `Shared by ${names(used)}` : `Used by ${names(used)}`;
    return { tone: 'dim', text: rest ? `${text}, ${bytes(rest)} not used` : text };
  }

  function remove(entry: StorageEntry) {
    const inside = files(entry);
    const why = [
      inside.every(file => file.usage === 'unfinished') ? 'The download never finished.' : 'No model in the catalog of this worker uses it.',
      inside.some(file => file.linked) ? 'Part of it has a second name elsewhere, which keeps its space in use.' : '',
    ];
    ondelete(entry, inside.length, why.filter(Boolean).join(' '));
  }

  async function enter(label: string) {
    path = [...level.at, label];
    await tick();
    document.getElementById('sto-back')?.focus();
  }
  /** Goes up one folder, with the keyboard back on the folder it leaves. */
  async function leave() {
    const left = level.at.at(-1);
    path = level.at.slice(0, -1);
    await tick();
    for (const button of table?.querySelectorAll('button') ?? []) if (button.dataset.folder === left) button.focus();
  }

  export function press(event: KeyboardEvent) {
    if (event.key === 'r') onscan();
    else if (event.key === 'Escape' && !idle && level.at.length) void leave();
  }

  const summary = $derived.by(() => {
    if (!storage.entries.length) return 'Files the models use on disk';
    const parts = [`${bytes(sum(storage.entries))} in ${storage.entries.length} ${storage.entries.length === 1 ? 'item' : 'items'}`];
    if (free.length) parts.push(`${bytes(sum(free))} not used by any model`);
    if (storage.skipped) parts.push(`${storage.skipped} could not be read`);
    return parts.join(' · ');
  });
</script>

<header class="page-head">
  <div><h1>Storage</h1><p id="sto-status">{summary}</p></div>
  <div class="tools">
    {#if judged}
      <div class="seg" role="group" aria-label="Files">
        <button aria-pressed={!idle} onclick={() => idle = false}>All files</button>
        <button aria-pressed={idle} onclick={() => idle = true}>Not used</button>
      </div>
    {/if}
    <button id="sto-rescan" class="icon" aria-label="Scan again" title="Scan again" disabled={!view.ready || storage.reading} onclick={onscan}><svg viewBox="0 0 24 24" class="glyph" aria-hidden="true"><path d="M17.7 6.300A8 8 0 1 0 19.800 14h-2.200A6 6 0 1 1 16.200 7.800L13 11h7V4z" /></svg></button>
  </div>
</header>
{#if storage.error && storage.entries.length}<p class="warn mb-3" role="status">Could not scan again: {storage.error} Showing the last list.</p>{/if}
{#if idle && judged && rows.length}
  <p class="dim mb-3 max-w-[110ch]">No model in the catalog of this worker names these files. Files beside a model stay out of this list, because an engine may open them.{locked ? ' This worker cannot write to its model folder, so delete them on the machine itself.' : ''}</p>
{/if}
{#if rows.length}
  <section class="card table-card !pt-2.5 !pb-3" class:stale={!view.ready}>
    {#if !idle && level.at.length}
      <div class="table-title flex min-h-9 items-center gap-3"><button id="sto-back" onclick={leave}>‹ Back</button><span class="mono dim break-all">{level.at.join(' / ')}</span></div>
    {/if}
    <table aria-label="Files the models use on disk" bind:this={table}>
      <thead><tr><th scope="col">Name</th><th scope="col" class="minor">Share</th><th scope="col" class="end">Size</th>{#if free.some(entry => entry.removable)}<th scope="col"><span class="sr-only">Actions</span></th>{/if}</tr></thead>
      <tbody>
        {#each rows as entry (entry.path ?? entry.label)}
          {@const use = purpose(entry)}
          <tr>
            <td class="whitespace-normal!" role="rowheader">
              {#if entry.children.length && !idle}<button class="link !text-(--text) text-start break-all" data-folder={entry.label} onclick={() => enter(entry.label)}>{entry.label} ›</button>
              {:else}<span class="break-all">{entry.label}</span>{/if}
              {#if use}<small class={`mt-0.5 block text-[12px] ${use.tone}`}>{use.text}{entry.linked ? '. Has a second name, counted once' : ''}</small>{/if}
            </td>
            <td class="minor w-[28%]"><div class="track"><i style:width={`${total ? entry.bytes * 100 / total : 0}%`} style:background="var(--warn)"></i></div></td>
            <td class="end w-[110px]">{bytes(entry.bytes)}</td>
            {#if free.some(entry => entry.removable)}
              <td class="end w-[1%]">{#if entry.removable && entry.bytes}<button class="danger" disabled={!view.ready || view.busy} aria-label={`Delete ${entry.label}`} title={view.busy ? 'Wait for the running transfer to finish' : shown(entry.path ?? '')} onclick={() => remove(entry)}>Delete</button>{/if}</td>
            {/if}
          </tr>
        {/each}
      </tbody>
    </table>
  </section>
{:else}
  <section class={`card ${storage.error ? 'err' : 'dim'}`}>
    {#if !view.worker}Choose a worker in the sidebar to see its files.
    {:else if storage.error}{storage.error}
    {:else if idle && judged}Every file on {host(view.worker)} belongs to a model.
    {:else if storage.loaded}No model files on this worker.
    {:else if !view.ready}Its files appear here when the worker answers.
    {:else}Reading the disk…{/if}
  </section>
{/if}
