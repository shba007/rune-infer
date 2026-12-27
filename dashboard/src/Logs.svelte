<script lang="ts">
  import type { View } from './management-types';
  import { address } from './place';

  let { view, visible, onclear }: { view: View; visible: boolean; onclear: () => void } = $props();

  let search = $state('');
  let problems = $state(false);
  let follow = $state(true);
  let list: HTMLElement;

  const logs = $derived(view.data?.logs ?? []);
  const rows = $derived(logs.filter(line => {
    const term = search.trim().toLowerCase();
    return (!problems || line.level === 'WARN' || line.level === 'ERROR')
      && (!term || `${line.message} ${line.target} ${line.request_id ? `request ${line.request_id}` : ''}`.toLowerCase().includes(term));
  }));
  const levels: Record<string, { name: string; cls: string }> = { ERROR: { name: 'Error', cls: 'err' }, WARN: { name: 'Warning', cls: 'warn' } };

  /** A day is only named when it is not today. */
  function when(at: number) {
    const date = new Date(at);
    return date.toDateString() === new Date().toDateString() ? date.toLocaleTimeString() : date.toLocaleString();
  }

  // Follows the newest line, but never pulls the text away while some of it is selected.
  $effect(() => {
    if (!visible || !follow || !rows.length) return;
    const selection = getSelection();
    if (selection?.toString() && list.contains(selection.anchorNode)) return;
    list.scrollTop = list.scrollHeight;
  });
  /** Scrolling up stops following, and reaching the end takes it up again. */
  function scrolled() {
    follow = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
  }

  /** The page's own shortcuts. */
  export function press({ key }: KeyboardEvent) {
    if (key === 'w') problems = !problems;
    else if (key === 'f') follow = !follow;
    else if (key === 'c' && logs.length) onclear();
  }
</script>

<header class="page-head">
  <div><h1>Logs</h1><p>{rows.length} {rows.length === 1 ? 'line' : 'lines'} from this master</p></div>
  <div class="tools">
    <input type="search" placeholder="Filter logs" aria-label="Filter logs" bind:value={search}>
    <button class="switch" role="switch" aria-checked={problems} onclick={() => { problems = !problems; }}>Only problems <i></i></button>
    <button class="switch" role="switch" aria-checked={follow} onclick={() => { follow = !follow; }}>Follow <i></i></button>
    <button class="danger" disabled={!logs.length} onclick={onclear}>Clear</button>
  </div>
</header>
<!-- Focusable, so the keyboard can scroll it. -->
<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<section class="card !p-0"><div class="log-list" role="region" aria-label="Log lines" tabindex="0" bind:this={list} onscroll={scrolled}>
  {#if rows.length}<div class="grid gap-1" role="table" aria-label="Log lines">
  {#each rows as line (line.id)}
    {@const level = levels[line.level]}
    <div class="log-row" role="row">
      <span class="dim" role="cell"><time>{when(line.at)}</time></span>
      <span role="cell" class={level?.cls ?? 'dim'}>{level?.name ?? 'Info'}</span>
      <span role="cell" class={level?.cls}>{line.message}{#if line.request_id}{' '}<a href={address('activity', line.request_id)}>Request {line.request_id}</a>{/if}</span>
    </div>
  {/each}
  </div>{:else}
    <p class="dim">{!view.data ? 'Reading the log…' : logs.length ? 'No line matches these filters.' : 'Nothing has happened since this master started or the log was cleared.'}</p>
  {/if}
</div></section>
