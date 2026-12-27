<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { api } from './api';
  import Dashboard from './Dashboard.svelte';

  let authenticated = $state(false);
  let checking = $state(true);
  // Each page names itself once signed in.
  $effect(() => { if (!authenticated && !checking) document.title = 'Sign in · Rune Infer'; });
  let message = $state('');
  let remember = $state(false);
  let field = $state<HTMLInputElement>();

  async function connect(options?: RequestInit) {
    checking = true;
    try {
      await api('/session', options);
      authenticated = true;
    } catch (error) {
      message = options ? String(error) : '';
      checking = false;
      await tick();
      field?.focus();
    }
  }

  onMount(() => {
    // Discard keys saved by older dashboard versions without reading them.
    try { sessionStorage.removeItem('rune_master_api_key'); } catch {}
    try { localStorage.removeItem('rune_master_api_key_persist'); } catch {}
    void connect();
  });

  function login(event: SubmitEvent) {
    event.preventDefault();
    if (!field) return;
    const key = field.value.trim();
    field.value = '';
    void connect({
      method: 'POST', headers: { Authorization: 'Bearer ' + key },
      body: JSON.stringify({ remember }),
    });
  }
</script>

{#if authenticated}
  <Dashboard />
{:else if !checking}
<main class="modal-backdrop" id="auth-modal">
  <form class="modal" id="auth-form" onsubmit={login}>
    <h1>Sign in to Rune Infer</h1>
    <p class="dim">Use the key set as <span class="mono">RUNE_API_KEY</span> on the master.</p>
    <input id="auth-key" bind:this={field} type="password" placeholder="Master API key" aria-label="Master API key" aria-describedby={message ? 'auth-err' : undefined} autocomplete="current-password" required>
    <label class="check dim flex min-h-6 items-center gap-2 text-[12px]">
      <input id="auth-remember" bind:checked={remember} type="checkbox"> Remember in this browser
    </label>
    {#if message}<div class="err" id="auth-err" role="alert">{message}</div>{/if}
    <button type="submit" class="primary">Connect</button>
  </form>
</main>
{/if}
