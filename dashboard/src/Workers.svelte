<script lang="ts">
  import { ago, bytes, host, logoStyle } from './types';
  import type { View } from './management-types';

  let { view, onshow, onload }: { view: View; onshow: (url: string) => void; onload: (worker: string, id: string, load: boolean) => void } = $props();

  const place = (locality: string) => locality === 'lan' ? 'LAN' : locality.charAt(0).toUpperCase() + locality.slice(1);
  /** These load when a live session starts, and not on request. */
  const live = $derived(new Set(view.data?.models.filter(model => model.requires_live_session).map(model => model.id)));
</script>

{#snippet model(worker: string, id: string, loaded: boolean, loading: boolean)}
  {@const key = `${worker} ${id}`}
  {@const change = view.fleet.changes[key]}
  {@const failure = view.fleet.failures[key]}
  <li>
    <span class="logo" style={logoStyle(id)} aria-hidden="true"></span>
    <span class="min-w-0 break-all">{id}{#if failure}<small class="err block text-[12px]">{failure}</small>{/if}</span>
    {#if change || loading}<span class="info whitespace-nowrap" role="status">{change?.doing ?? 'Loading'}…</span>
    {:else if live.has(id) && !loaded}<span class="dim text-right text-[12px]">Live sessions only</span>
    {:else}<button aria-label={`${loaded ? 'Unload' : 'Load'} ${id}`} onclick={() => onload(worker, id, !loaded)}>{loaded ? 'Unload' : 'Load'}</button>{/if}
  </li>
{/snippet}

<header class="page-head"><div><h1>Workers</h1><p>Machines that run models for this master.</p></div></header>
<div class="workers">
  {#each view.data?.workers ?? [] as item (item.url)}
    {@const capacity = item.capacity}
    {@const total = capacity?.vram_total_bytes}
    {@const count = capacity?.loaded_count ?? item.warm_model_ids.length}
    {@const active = [...new Set([...item.warm_model_ids, ...item.loading_model_ids])]}
    {@const others = item.model_ids.filter(id => !active.includes(id)).sort()}
    <section class="card worker-card" class:focused={item.url === view.worker} aria-label={host(item.url)}>
      <div class="flex items-center justify-between gap-2">
        <h2 class="break-all">{host(item.url)}</h2>
        <span class="badge">{place(item.locality)}</span>
      </div>
      <p class={item.online ? '' : 'err'}><i class={`dot mr-2 ${item.online ? 'completed' : 'failed'}`}></i>{item.online ? 'Online' : `Offline, last contact ${ago(item.silent_ms)} ago`}</p>
      {#if item.online}
        <dl class="facts">
          <div><dt>Running requests</dt><dd>{item.active_requests}</dd></div>
          {#if total}<div><dt>VRAM</dt><dd>{bytes(capacity?.vram_used_bytes ?? 0)} / {bytes(total)}</dd></div>{/if}
        </dl>
        {#if total}<div class="track"><i style:width={`${Math.min(100, (capacity?.vram_used_bytes ?? 0) * 100 / total)}%`} style:background="var(--pink)"></i></div>{/if}
        <div>
          <h3>Loaded <span class="dim">{count}{capacity?.max_loaded_models ? ` of ${capacity.max_loaded_models}` : ''}</span></h3>
          <ul class="model-rows">
            {#each active as id (id)}{@render model(item.url, id, item.warm_model_ids.includes(id), item.loading_model_ids.includes(id))}
            {:else}<li class="dim">No model is in memory. One loads with its first request.</li>{/each}
          </ul>
        </div>
        {#if others.length}
          <details>
            <summary>Ready to load <span class="dim">{others.length}</span></summary>
            {#if capacity?.max_loaded_models && count >= capacity.max_loaded_models}<p class="dim mt-2">Loading one unloads the model that was idle longest.</p>{/if}
            <ul class="model-rows max-h-[360px] overflow-y-auto">
              {#each others as id (id)}{@render model(item.url, id, false, false)}{/each}
            </ul>
          </details>
        {/if}
      {:else}
        <p class="dim">Requests go to other workers or the cloud until it returns. Check that the worker is running and can reach this master.</p>
      {/if}
      <div>{#if item.url === view.worker}<span class="dim">Shown in this dashboard</span>{:else}<button onclick={() => onshow(item.url)}>Show this worker</button>{/if}</div>
    </section>
  {:else}
    <div class="card dim">{view.data ? 'No worker has registered with this master yet.' : 'Connecting…'}</div>
  {/each}
</div>
