<script setup lang="ts">
import { computed, nextTick, ref, shallowRef, useTemplateRef, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { useActive, useInterval } from '../active'
import { useClient } from '../client'
import Toggle from '../components/Toggle.vue'
import { useDashboard } from '../dashboard'
import { plural } from '../format'
import type { LogLine, LogReply } from '../types'

const client = useClient()
const rune = useDashboard()
const active = useActive()
const search = ref('')
const problems = ref(false)
const follow = ref(true)
const list = useTemplateRef('list')

const lines = shallowRef<LogLine[] | null>(null)
let pending = false
async function read() {
  if (pending || !active.value) return
  pending = true
  try {
    const known = lines.value ?? []
    const { logs, oldest } = await client.call<LogReply>(`/v1/dashboard/logs?after=${known.at(-1)?.id ?? 0}`)
    if (logs.length || !lines.value || (known[0] && known[0].id < oldest)) {
      lines.value = [...known.filter(({ id }) => id >= oldest), ...logs]
    }
  } catch {
    // The notice above the page already says that the master does not answer.
  } finally {
    pending = false
  }
}
useInterval(read, 2000)
watch(active, read, { immediate: true })

const rows = computed(() => {
  const term = search.value.trim().toLowerCase()
  return (lines.value ?? []).filter(
    ({ level, message, request_id: request }) =>
      (!problems.value || level !== 'INFO') &&
      (!term || `${message} ${request ? `request ${request}` : ''}`.toLowerCase().includes(term))
  )
})
const levels = {
  INFO: { name: 'Info', tone: '' },
  WARN: { name: 'Warning', tone: 'warn' },
  ERROR: { name: 'Error', tone: 'err' },
}

/** A day is only named when it is not today. */
function when(at: number) {
  const date = new Date(at)
  return date.toDateString() === new Date().toDateString() ? date.toLocaleTimeString() : date.toLocaleString()
}

// Follows the newest line, but never pulls the text away while some of it is selected.
watch([rows, follow, active], async () => {
  if (!active.value || !follow.value) return
  await nextTick()
  const node = list.value
  const selection = getSelection()
  if (node && !(selection?.toString() && node.contains(selection.anchorNode))) node.scrollTop = node.scrollHeight
})
/** Scrolling up stops following, and reaching the end takes it up again. */
function scrolled() {
  const { scrollHeight, scrollTop, clientHeight } = list.value!
  follow.value = scrollHeight - scrollTop - clientHeight < 24
}
</script>

<template>
  <main class="tab-view">
    <header class="page-head">
      <div>
        <h1>Logs</h1>
        <p>{{ plural(rows.length, 'line') }} from this {{ client.kind }}</p>
      </div>
      <div class="tools">
        <input v-model="search" type="search" placeholder="Filter logs" aria-label="Filter logs" />
        <Toggle v-model="problems">Only problems</Toggle>
        <Toggle v-model="follow">Follow</Toggle>
        <button type="button" class="danger" :disabled="!lines" @click="rune.clearLogs(read)">Clear</button>
      </div>
    </header>
    <section class="card p-0!">
      <!-- Focusable, so the keyboard can scroll it. -->
      <div ref="list" class="log-list" role="region" aria-label="Log lines" tabindex="0" @scroll="scrolled">
        <div v-if="rows.length" class="grid gap-1" role="table" aria-label="Log lines">
          <div v-for="line in rows" :key="line.id" class="log-row" role="row">
            <span class="dim" role="cell"><time>{{ when(line.at) }}</time></span>
            <span role="cell" :class="levels[line.level].tone || 'dim'">{{ levels[line.level].name }}</span>
            <span role="cell" :class="levels[line.level].tone"
              >{{ line.message
              }}<template v-if="line.request_id"
                >{{ ' '
                }}<RouterLink :to="{ name: 'api', params: { id: line.request_id } }"
                  >Request {{ line.request_id }}</RouterLink
                ></template
              ></span
            >
          </div>
        </div>
        <p v-else class="dim">
          <template v-if="!lines">Reading the log…</template>
          <template v-else-if="lines.length">No line matches these filters.</template>
          <template v-else>Nothing has happened since this {{ client.kind }} started or the log was cleared.</template>
        </p>
      </div>
    </section>
  </main>
</template>
