<script setup lang="ts">
import { computed } from 'vue'
import { ago, bytes, host } from '../format'
import type { Transfer } from '../transfers'

const { job, known } = defineProps<{
  job: Transfer
  /** The worker can still be asked. */
  known: boolean
}>()
defineEmits<{ cancel: [] }>()

const phases: Record<string, string> = {
  preparing: 'Preparing',
  downloading: 'Downloading',
  engine: 'Installing its engine',
  checking: 'Checking',
}
const now = computed(() => {
  const { status, rate } = job
  const got = status.received ?? status.downloaded
  const size = status.received != null ? status.size : status.total
  const share = got != null && size ? Math.min(100, (got * 100) / size) : null
  const figures = [
    got == null || (!got && !size) ? '' : size ? `${bytes(got)} of ${bytes(size)}` : bytes(got),
    rate ? bytes(rate, '/s') : rate === 0 ? 'Stalled' : '',
    rate && size && got != null && got < size ? `${ago(((size - got) * 1000) / rate)} left` : '',
  ]
  const doing = phases[status.phase ?? ''] ?? (got != null ? 'Downloading' : status.message || 'Working')
  return { doing, share, figures: figures.filter(Boolean).join(' · ') }
})
</script>

<template>
  <section class="card transfer" :aria-label="`Transfer on ${host(job.worker)}`">
    <div class="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
      <p class="min-w-0 break-words">
        <strong class="font-semibold">{{ job.label }}</strong> <span class="dim">on {{ host(job.worker) }}</span>
      </p>
      <span v-if="job.cancelling" class="dim">Cancelling…</span>
      <button v-else-if="known && job.status.id" type="button" class="danger" @click="$emit('cancel')">Cancel</button>
    </div>
    <div
      class="track"
      role="progressbar"
      :aria-label="job.label"
      aria-valuemin="0"
      aria-valuemax="100"
      :aria-valuenow="now.share == null ? undefined : Math.floor(now.share)">
      <i :style="{ width: `${now.share ?? 0}%` }"></i>
    </div>
    <p
      class="flex flex-wrap justify-between gap-x-4 text-[12px] tabular-nums"
      :class="!known || job.error ? 'err' : 'dim'">
      <span v-if="!known">This worker is not registered right now.</span>
      <span v-else-if="job.error">Cannot read its progress: {{ job.error }}</span>
      <template v-else>
        <span>{{ now.doing }}{{ now.share == null ? '' : `, ${Math.floor(now.share)}%` }}</span>
        <span>{{ now.figures }}</span>
      </template>
    </p>
  </section>
</template>
