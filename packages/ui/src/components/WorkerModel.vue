<script setup lang="ts">
import { computed } from 'vue'
import { useDashboard } from '../dashboard'
import ModelLogo from './ModelLogo.vue'

const { worker, id, loading } = defineProps<{ worker: string; id: string; loaded?: boolean; loading?: boolean }>()
const rune = useDashboard()

const doing = computed(() => rune.changeOf(id, worker)?.doing ?? (loading ? 'Loading' : ''))
const failure = computed(() => rune.failureOf(id, worker))
/** It loads when a live session starts, and not on request. */
const live = computed(() => rune.data?.models.some((model) => model.id === id && model.requires_live_session))
</script>

<template>
  <li>
    <ModelLogo :model="id" />
    <span class="min-w-0 break-all">
      {{ id }}<small v-if="failure" class="err block text-[12px]">{{ failure }}</small>
    </span>
    <span v-if="doing" class="info whitespace-nowrap" role="status">{{ doing }}…</span>
    <span v-else-if="live && !loaded" class="dim text-right text-[12px]">Live sessions only</span>
    <button
      v-else
      type="button"
      :aria-label="`${loaded ? 'Unload' : 'Load'} ${id}`"
      @click="rune.setLoaded(worker, id, !loaded)">
      {{ loaded ? 'Unload' : 'Load' }}
    </button>
  </li>
</template>
