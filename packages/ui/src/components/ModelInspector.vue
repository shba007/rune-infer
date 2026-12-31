<script setup lang="ts">
import { computed } from 'vue'
import { useClient } from '../client'
import { useDashboard } from '../dashboard'
import { ago, bytes, compact, host } from '../format'
import { benchmark, elsewhere, engineOf, explain, measured, points, type Standing } from '../models'
import type { CatalogModel } from '../types'
import ModelLogo from './ModelLogo.vue'

const { model: m, files } = defineProps<{
  model: CatalogModel
  standing: Standing
  files: { name: string; bytes: number; shared: boolean }[]
}>()
const rune = useDashboard()
// A worker counts no requests, and is the only place a model can be loaded on.
const master = useClient().kind === 'master'

const change = computed(() => rune.changeOf(m.id))
const working = computed(() => change.value?.doing ?? (m.loading ? 'Loading' : ''))
const waited = computed(() => {
  // The state is read every two seconds, and the time shown moves with it.
  void rune.data
  if (!change.value) return ''
  const usual = change.value.doing === 'Loading' && m.load_ms ? ` It usually takes about ${ago(m.load_ms)}.` : ''
  return `For ${ago(Date.now() - change.value.since)} so far.${usual}`
})
const update = computed(() => !!m.candidate?.update)
const locked = computed(() => m.candidate?.locked)
const away = computed(() => elsewhere(m, rune.worker))
const size = computed(() => files.reduce((sum, file) => sum + file.bytes, 0))

const facts = computed(() => {
  const online = new Set(rune.data?.workers.filter((worker) => worker.online).map(({ url }) => url))
  const loadedOn = m.warm_on.filter((url) => online.has(url))
  const all: [name: string, value: string | false | null | 0][] = [
    ['Good at', m.abilities.join(', ')],
    ['Runs on', engineOf(m)],
    ['Size', m.params !== null && `${compact(m.params)} parameters`],
    ['Context', m.context_tokens && `${m.context_tokens.toLocaleString()} tokens`],
    ['Requests', master && `${m.requests}${m.errors ? `, ${m.errors} failed` : ''}`],
    ['Average speed', m.avg_tps !== null && `${m.avg_tps.toFixed(1)} tok/s`],
    ['Load time', m.load_ms !== null && `${(m.load_ms / 1000).toFixed(1)} s`],
    ['Loaded on', master && loadedOn.map(host).join(', ')],
    [
      'Also on',
      away.value
        .filter((url) => !loadedOn.includes(url))
        .map(host)
        .join(', '),
    ],
  ]
  return all.filter(([, value]) => value)
})
</script>

<template>
  <div>
    <h2><ModelLogo :model="m.id" />{{ m.name }}</h2>
    <p v-if="m.name !== m.id" class="mono dim mt-1 text-[12px] break-all">{{ m.id }}</p>
  </div>
  <p :class="standing.cls"><i class="dot mr-2" :class="standing.tone"></i>{{ standing.text }}</p>
  <p v-if="waited" class="dim">{{ waited }}</p>
  <p v-if="rune.failureOf(m.id)" class="err break-words">{{ rune.failureOf(m.id) }}</p>
  <template v-if="m.blocker">
    <p :class="{ warn: standing.kind === 'broken' }">{{ explain(m.blocker) }}</p>
    <details v-if="explain(m.blocker) !== m.blocker" class="dim">
      <summary>Technical detail</summary>
      <p class="mono mt-1.5 text-[12px] break-words">{{ m.blocker }}</p>
    </details>
  </template>
  <template v-if="rune.worker && rune.ready && m.locality !== 'cloud'">
    <template v-if="m.installed || update">
      <div class="actions">
        <button
          v-if="m.installed && !m.requires_live_session && !m.blocker"
          type="button"
          class="primary"
          :disabled="!!working"
          @click="rune.setLoaded(rune.worker, m.id, !m.resident)">
          {{ working ? `${working}…` : m.resident ? 'Unload' : 'Load' }}
        </button>
        <button
          v-if="update"
          type="button"
          :class="{ primary: !m.installed || m.blocker }"
          :disabled="!!working || rune.busy || !!locked"
          @click="rune.installModel(m, true)">
          Update, {{ bytes(m.download_bytes) }}
        </button>
        <button
          type="button"
          class="danger"
          :disabled="!!working || rune.busy || !m.candidate || !!locked"
          @click="rune.uninstallModel(m)">
          Uninstall
        </button>
      </div>
      <p v-if="locked" class="dim">{{ locked }}</p>
      <p v-else-if="!m.candidate" class="dim">
        It was added by hand, so it can only be removed by editing the catalog.
      </p>
    </template>
    <template v-else-if="m.candidate">
      <div class="actions">
        <button type="button" class="primary" :disabled="rune.busy || !!locked" @click="rune.installModel(m)">
          {{ m.candidate.local_files.length ? 'Configure local files' : `Install, ${bytes(m.download_bytes)}` }}
        </button>
      </div>
      <p v-if="locked" class="dim">{{ locked }}</p>
    </template>
    <p v-else-if="!m.blocker" class="dim">
      {{
        away.length
          ? 'It runs on another worker, and cannot be installed from here.'
          : 'It is not in the model registry, so it cannot be installed from here.'
      }}
    </p>
  </template>
  <dl class="facts">
    <div v-for="[name, value] in facts" :key="name">
      <dt>{{ name }}</dt>
      <dd>{{ value }}</dd>
    </div>
  </dl>
  <div v-if="files.length">
    <h3>Files, {{ bytes(size) }}</h3>
    <dl class="facts files mt-2">
      <div v-for="(file, index) in files" :key="index">
        <dt class="break-all">{{ file.name }}{{ file.shared ? ' (shared)' : '' }}</dt>
        <dd>{{ bytes(file.bytes) }}</dd>
      </div>
    </dl>
  </div>
  <div v-if="m.scores.length" class="scores">
    <h3>Benchmarks</h3>
    <details v-for="score in m.scores" :key="benchmark(score)">
      <summary><span>{{ benchmark(score) }}</span><strong>{{ points(score) }}</strong></summary>
      <p>
        {{ measured(score) }}, {{ score.measured_on }}.{{ score.higher_is_better ? '' : ' Lower is better.' }}
        {{ score.notes }}
      </p>
      <a v-if="/^https?:/.test(score.source_url ?? '')" :href="score.source_url" target="_blank" rel="noreferrer"
        >Source</a
      >
    </details>
  </div>
</template>
