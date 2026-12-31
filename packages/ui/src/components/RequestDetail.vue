<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, useTemplateRef, watch } from 'vue'
import { useInterval } from '../active'
import { useClient } from '../client'
import { clock, duration, messageOf, number, speed } from '../format'
import { contextUsage, type ListedModel, outcome, unwrapError, usedTokens } from '../requests'
import ArtifactCard from '../trace/ArtifactCard.vue'
import { readExchange } from '../trace/artifacts'
import { type Asset, loadAssets } from '../trace/assets'
import ModelInternals from '../trace/ModelInternals.vue'
import PayloadView from '../trace/PayloadView.vue'
import {
  type CapturedTrace,
  media,
  readBody,
  readModelSnapshot,
  responseText,
  streamEvents,
  tokenProbabilities,
} from '../trace/view'
import type { RequestRecord } from '../types'
import Choice from './Choice.vue'
import ModelLogo from './ModelLogo.vue'

// Everything known about one request. The page makes a new one of these for each request.
const { record, model } = defineProps<{ record: RequestRecord; model?: ListedModel }>()
const client = useClient()

const trace = shallowRef<CapturedTrace>()
const problem = ref('')
const pending = ref(false)
const controller = new AbortController()
async function refresh() {
  if (pending.value) return
  pending.value = true
  try {
    const { signal } = controller
    trace.value = await client.call<CapturedTrace>(`/v1/telemetry/${record.id}/trace`, { signal })
    problem.value = ''
  } catch (error) {
    if (!controller.signal.aborted) problem.value = messageOf(error)
  } finally {
    pending.value = false
  }
}
const running = computed(() => record.phase === 'in_flight')
// Read once when chosen, now and then while it runs, and again when it ends.
watch(() => record.phase, refresh, { immediate: true })
useInterval(() => {
  if (running.value) void refresh()
}, 2000)
onBeforeUnmount(() => controller.abort())

const result = computed(() => outcome(record, model?.context_tokens))
const snapshot = computed(() => readModelSnapshot(trace.value?.model_trace))
const response = computed(() => readBody(trace.value?.response))
const events = computed(() => streamEvents(trace.value?.response))
const text = computed(() => events.value.map(responseText).join(''))

// The master keeps no error text beside a request, so it is read from the reply.
const failed = computed(() => {
  if (record.phase !== 'failed') return undefined
  for (const part of [response.value, ...events.value]) {
    const reported = (part as { error?: { message?: unknown } | string } | null | undefined)?.error
    const said = typeof reported === 'string' ? reported : reported?.message
    if (typeof said === 'string' && said) return unwrapError(said)
  }
  if (!trace.value && !problem.value) return { message: 'Reading what went wrong…', source: '' }
  const code = record.error_code
  return {
    message: code ? `The request failed with ${code}.` : 'The request failed.',
    source: 'Its error message was not captured.',
  }
})

// Only what was reported is listed, so nothing here can be mistaken for zero.
const row = <T>(name: string, value: T | null | undefined, show: (value: T) => string) =>
  value == null ? [] : [{ name, text: show(value) }]
const figures = computed(() => [
  ...(running.value && record.started_ms
    ? row('Running for', Math.max(0, Date.now() - record.started_ms), duration)
    : row('Total time', record.latency_ms, duration)),
  ...row(record.decode_measured ? 'Decode rate' : 'Throughput (with prompt)', record.tokens_per_second, speed),
  ...row('Input tokens', record.prompt_tokens, number),
  ...row('Output tokens', record.completion_tokens, number),
])
const measurements = computed(() => [
  ...row('Time to first token', record.first_token_ms, duration),
  ...row('Response headers', trace.value?.response_headers_ms, duration),
  ...row('Prompt processing', record.prompt_ms, duration),
  ...row('Prompt rate', record.prompt_tokens_per_second, speed),
  ...row(record.decode_measured ? 'Decode time' : 'Generating (with prompt)', record.generation_ms, duration),
  ...row('Cached prompt tokens', record.cached_tokens, number),
  ...row('Total tokens', usedTokens(record), number),
  ...row('Context used', usedTokens(record), (used) => contextUsage(used, model?.context_tokens)),
  ...row('Finish reason', record.finish_reason, String),
  ...row('Error code', record.error_code, String),
  ...row('Ran on', trace.value?.execution ?? model?.locality, String),
])

/** Where the total time went. The rest is queueing, loading and transfer. */
const stages = computed(() => {
  const { latency_ms: total, decode_measured: measured, prompt_ms: prompt, generation_ms: generation } = record
  if (!total) return []
  const decode = (generation ?? 0) - (measured ? 0 : (prompt ?? 0))
  const parts = [
    { name: 'Prompt', ms: prompt ?? 0, color: 'var(--info)' },
    { name: measured ? 'Decode' : 'Generate', ms: decode, color: 'var(--accent)' },
  ].filter(({ ms }) => ms > 0)
  const other = total - parts.reduce((sum, { ms }) => sum + ms, 0)
  if (parts.length && other > 0) parts.push({ name: 'Other', ms: other, color: 'var(--muted)' })
  return parts.map((part) => ({ ...part, share: (part.ms * 100) / total }))
})

// What went in on one side, and what came back on the other.
const exchange = computed(() => readExchange(trace.value))
const silence = computed(() => {
  if (failed.value || !trace.value) return ''
  return running.value ? 'Waiting for the reply…' : 'The reply holds nothing that can be shown here.'
})
/** As many as the 3D inspector draws. A large batch would push everything else far down. */
const FEW = 6
const whole = ref(false)
const sides = computed(() =>
  (['input', 'output'] as const)
    .map((role) => {
      // The banner above already carries the error.
      const items = exchange.value.items.filter(
        (item) => item.role === role && !(failed.value && item.title === 'Error')
      )
      return {
        role,
        items: whole.value ? items : items.slice(0, FEW),
        more: whole.value ? 0 : Math.max(0, items.length - FEW),
        silence: role === 'output' && !items.length ? silence.value : '',
      }
    })
    .filter((side) => side.items.length || side.silence)
)
const assets = shallowRef(new Map<string, Asset>())
watch(
  exchange,
  async ({ items }) => {
    const loaded = await loadAssets(items)
    if (exchange.value.items === items) assets.value = loaded
  },
  { immediate: true }
)
const conversation = useTemplateRef('conversation')
const focused = ref('')
/** A click on a part of the scene leads to the same part up here. */
function focus(id: string) {
  focused.value = id
  const card = conversation.value?.querySelector(`[data-artifact="${CSS.escape(id)}"]`)
  card?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
}

const probabilities = computed(() => tokenProbabilities(events.value.length ? events.value : [response.value]))
const inputImage = computed(() => {
  const request = trace.value?.request
  return media(request, readBody(request)).find((source) => source.startsWith('data:image/'))
})
const missing = computed(() => {
  if (!trace.value) return 'Payloads for this request are not loaded.'
  if (trace.value.execution === 'upstream') {
    return 'This request ran at an upstream provider, which does not expose model layers.'
  }
  if (failed.value) return 'No layers were recorded for this failed request.'
  return 'No layers were recorded. Only a llama.cpp server built with Rune’s observer records them.'
})

const body = ref<'response' | 'request'>('response')
const copied = ref('')
async function copy() {
  try {
    await navigator.clipboard.writeText(String(record.id))
    copied.value = 'Copied'
  } catch {
    copied.value = 'Copy unavailable'
  }
}
</script>

<template>
  <div class="detail grid gap-4">
    <header class="grid gap-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="pill">
          <i class="dot" :class="result.tone"></i>{{ result.label
          }}{{ record.status ? ` · HTTP ${record.status}` : '' }}
        </span>
        <span class="dim flex items-center gap-2 text-xs">
          Request {{ record.id }} · {{ clock(record) }}
          <button type="button" class="filter" aria-label="Copy request ID" @click="copy">
            {{ copied || 'Copy' }}
          </button>
        </span>
      </div>
      <div>
        <p class="eyebrow">{{ record.method }} {{ record.endpoint }}</p>
        <h2 class="title">
          <ModelLogo v-if="record.model" :model="record.model" />{{ record.model ?? 'Model unavailable' }}
        </h2>
      </div>
      <div v-if="failed" class="failure">
        <p>{{ failed.message }}</p>
        <small v-if="failed.source">{{ failed.source }}</small>
      </div>
      <dl class="hero">
        <div v-for="figure in figures" :key="figure.name">
          <dt>{{ figure.name }}</dt>
          <dd>{{ figure.text }}</dd>
        </div>
      </dl>
      <div v-if="stages.length">
        <div
          class="timeline"
          role="img"
          :aria-label="stages.map(({ name, ms }) => `${name} ${duration(ms)}`).join(', ')">
          <i
            v-for="stage in stages"
            :key="stage.name"
            :style="{ width: `${stage.share}%`, background: stage.color }"></i>
        </div>
        <div class="dim mt-1 flex flex-wrap gap-3 text-xs">
          <span v-for="stage in stages" :key="stage.name">
            <b class="key" :style="{ background: stage.color }"></b>{{ stage.name }} {{ duration(stage.ms) }}
          </span>
        </div>
      </div>
    </header>

    <p v-if="problem" :class="trace ? 'connection-error mb-0!' : 'part dim'" role="status">{{ problem }}</p>

    <section
      v-if="sides.length || exchange.notes.length"
      ref="conversation"
      class="grid gap-3"
      aria-label="Prompt and reply">
      <p v-for="note in exchange.notes" :key="note" class="text-xs text-(--warn)" role="status">{{ note }}</p>
      <div class="exchange grid items-start gap-3">
        <div v-for="side in sides" :key="side.role" class="grid min-w-0 gap-3">
          <ArtifactCard
            v-for="item in side.items"
            :key="item.id"
            :item="item"
            :asset="'source' in item ? assets.get(item.source) : undefined"
            :overlay="assets.get(item.id)?.overlay"
            :focused="focused === item.id" />
          <p v-if="side.silence" class="part dim">{{ side.silence }}</p>
          <button v-if="side.more" type="button" class="control justify-self-start" @click="whole = true">
            Show {{ side.more }} more
          </button>
        </div>
      </div>
    </section>

    <dl
      v-if="measurements.length"
      class="detail-grid grid grid-cols-2 lg:grid-cols-3"
      aria-label="Request measurements">
      <div v-for="{ name, text: value } in measurements" :key="name">
        <dt>{{ name }}</dt>
        <dd>{{ value }}</dd>
      </div>
    </dl>

    <ModelInternals
      :record="record"
      :model="model"
      :trace="trace"
      :snapshot="snapshot"
      :missing="missing"
      :probabilities="probabilities"
      :items="exchange.items"
      :assets="assets"
      @focus="focus" />

    <details v-if="trace" class="part" aria-label="Captured payloads">
      <summary class="font-semibold">Raw request and response</summary>
      <Choice
        v-model="body"
        class="mt-2"
        label="Payload"
        :options="[
          { value: 'response', name: 'Response' },
          { value: 'request', name: 'Request' },
        ]" />
      <PayloadView v-if="body === 'request'" :body="trace.request" label="Request body" />
      <PayloadView
        v-else
        :body="trace.response"
        label="Response body"
        :streamed="text"
        :image="inputImage"
        :detection="record.endpoint === '/v1/images/detections'" />
      <button
        v-if="running || problem"
        type="button"
        class="control justify-self-start"
        :disabled="pending"
        @click="refresh">
        Refresh payloads
      </button>
    </details>
  </div>
</template>
