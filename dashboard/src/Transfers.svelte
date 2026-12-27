<script lang="ts">
  import { ago, bytes, host } from './types';
  import type { Transfer } from './management-types';

  let { jobs, workers, oncancel }: {
    jobs: Transfer[];
    /** Workers that can still be asked, by address. */
    workers: string[];
    oncancel: (worker: string) => void;
  } = $props();

  const phases: Record<string, string> = { preparing: 'Preparing', downloading: 'Downloading', engine: 'Installing its engine' };

  function read({ status, rate }: Transfer) {
    const got = status.received ?? status.downloaded;
    const size = status.received != null ? status.size : status.total;
    const share = got != null && size ? Math.min(100, got * 100 / size) : null;
    const parts = [
      got == null || (!got && !size) ? '' : size ? `${bytes(got)} of ${bytes(size)}` : bytes(got),
      rate ? bytes(rate, '/s') : rate === 0 ? 'Stalled' : '',
      rate && size && got != null && got < size ? `${ago((size - got) * 1000 / rate)} left` : '',
    ];
    const doing = phases[status.phase ?? ''] ?? (got != null ? 'Downloading' : status.message || 'Working');
    return { doing, share, figures: parts.filter(Boolean).join(' · ') };
  }
</script>

{#each jobs as job (job.worker)}
  {@const known = workers.includes(job.worker)}
  {@const now = read(job)}
  <section class="card transfer" aria-label={`Transfer on ${host(job.worker)}`}>
    <div class="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
      <p class="min-w-0 break-words"><strong class="font-semibold">{job.label}</strong> <span class="dim">on {host(job.worker)}</span></p>
      {#if job.cancelling}<span class="dim">Cancelling…</span>
      {:else if known && job.status.id}<button class="danger" onclick={() => oncancel(job.worker)}>Cancel</button>{/if}
    </div>
    <div class="track" role="progressbar" aria-label={job.label} aria-valuemin="0" aria-valuemax="100" aria-valuenow={now.share == null ? undefined : Math.floor(now.share)}><i style:width={`${now.share ?? 0}%`}></i></div>
    <p class={`flex flex-wrap justify-between gap-x-4 text-[12px] tabular-nums ${!known || job.error ? 'err' : 'dim'}`}>
      {#if !known}<span>This worker is not registered right now.</span>
      {:else if job.error}<span>Cannot read its progress: {job.error}</span>
      {:else}<span>{now.doing}{now.share == null ? '' : `, ${Math.floor(now.share)}%`}</span><span>{now.figures}</span>{/if}
    </p>
  </section>
{/each}
