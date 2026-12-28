<script lang="ts">
  import { host } from './types';
  import type { Engine } from './management-types';

  let { engines, worker, loaded, error, ready, busy, onrefresh, onchange, oncheck, onremove }: {
    engines: Engine[]; worker: string | null; loaded: boolean; error: string;
    /** The worker answers, so its engines can be changed. */
    ready: boolean;
    /** Something is being installed on it already. */
    busy: boolean;
    onrefresh: () => void; onchange: (engine: Engine) => void; oncheck: (engine: Engine) => Promise<void>; onremove: (engine: Engine) => void;
  } = $props();

  let checking = $state('');
  // Installed ones first, then what can be installed, then what cannot.
  const rank = (engine: Engine) => engine.installed ? 0 : engine.action ? 1 : 2;
  const rows = $derived([...engines].sort((a, b) => rank(a) - rank(b)));

  function version(engine: Engine) {
    if (!engine.installed) return 'Not installed';
    return !engine.version || /^(unknown|unavailable)$/i.test(engine.version) ? 'Did not report a version' : engine.version;
  }
  function available(engine: Engine) {
    if (!engine.available || /^(unknown|external|not checked)$/i.test(engine.available)) return '';
    return engine.installed && engine.available === engine.version ? 'Up to date' : engine.available;
  }
  /** Older installed engines can be updated. A version that cannot be compared is left to the worker. */
  const action = (engine: Engine) => engine.action === 'update' && available(engine) === 'Up to date' ? null : engine.action;
  async function check(engine: Engine) {
    checking = engine.id;
    try { await oncheck(engine); } finally { checking = ''; }
  }
</script>

<header class="page-head">
  <div><h1>Engines</h1><p>{worker ? `Programs that run the models on ${host(worker)}.` : 'Programs that run the models.'}</p></div>
  <div class="tools"><button class="icon" aria-label="Refresh engines" title="Refresh engines" disabled={!ready} onclick={onrefresh}><svg viewBox="0 0 24 24" class="glyph" aria-hidden="true"><path d="M17.7 6.300A8 8 0 1 0 19.800 14h-2.200A6 6 0 1 1 16.200 7.800L13 11h7V4z" /></svg></button></div>
</header>
{#if error && rows.length}<p class="warn mb-3" role="status">Could not read the engines again: {error} Showing the last list.</p>{/if}
{#if rows.length}
  <section class="card table-card !pt-2.5" class:stale={!ready}>
    <table aria-label="Engines">
      <thead><tr><th scope="col">Engine</th><th scope="col">Installed</th><th scope="col" class="minor">Available</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
      <tbody>
        {#each rows as engine (engine.id)}
          <tr>
            <td role="rowheader"><i class={`dot mr-2.5 ${engine.installed ? 'completed' : ''}`}></i><strong class="font-semibold">{engine.label}</strong>{#if engine.installed && !engine.managed}<span class="badge ml-2">External</span>{/if}</td>
            <td class={engine.installed ? '' : 'dim'}>{version(engine)}</td>
            <td class="dim minor">{available(engine)}</td>
            <td class="whitespace-normal!">
              <div class="actions justify-end">
                {#if action(engine)}<button class="primary" disabled={!ready || busy} onclick={() => onchange(engine)}>{engine.action === 'update' ? 'Update' : 'Install'}</button>{/if}
                {#if engine.release}<button disabled={!ready || checking === engine.id} onclick={() => check(engine)}>{checking === engine.id ? 'Checking…' : 'Check release'}</button>{/if}
                {#if engine.remove}<button class="danger" disabled={!ready || busy} onclick={() => onremove(engine)}>Uninstall</button>{/if}
                {#if !engine.action && (engine.installed ? !engine.managed : !engine.release)}<span class="dim text-right">{engine.reason ?? 'Cannot be installed from here'}</span>{/if}
              </div>
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </section>
{:else}
  <section class={`card ${error ? 'err' : 'dim'}`}>
    {#if !worker}Choose a worker in the sidebar to see its engines.
    {:else if error}{error}
    {:else if !ready}Its engines appear here when the worker answers.
    {:else}{loaded ? 'This worker reported no engines.' : 'Loading engines…'}{/if}
  </section>
{/if}
