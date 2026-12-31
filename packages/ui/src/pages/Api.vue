<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useInterval } from '../active'
import { useClient } from '../client'
import Choice from '../components/Choice.vue'
import ModelLogo from '../components/ModelLogo.vue'
import RequestDetail from '../components/RequestDetail.vue'
import Toggle from '../components/Toggle.vue'
import { useDashboard } from '../dashboard'
import { clock, duration, messageOf, number, speed } from '../format'
import { type ListedModel, outcome } from '../requests'
import type { Phase, RequestRecord } from '../types'

// It starts afresh each time, so the shell does not keep it in memory.
defineOptions({ name: 'ApiPage' })

const client = useClient()
const rune = useDashboard()
const route = useRoute()
const router = useRouter()
// This page reads the requests itself.
rune.wants.state = false
onBeforeUnmount(() => {
  rune.wants.state = true
  void rune.refreshState()
})

const phases: { value: Phase | 'all'; name: string }[] = [
  { value: 'all', name: 'All' },
  { value: 'in_flight', name: 'In flight' },
  { value: 'completed', name: 'Completed' },
  { value: 'failed', name: 'Errors' },
  { value: 'cancelled', name: 'Cancelled' },
]
const records = shallowRef<RequestRecord[]>([])
const models = shallowRef<ListedModel[]>([])
const limit = ref(0)
const ready = ref(false)
const problem = ref('')
const live = ref(true)
const copied = ref(false)
const filter = ref<Phase | 'all'>('all')
const query = ref('')
const model = ref('')

const at = (id: number) => ({ name: 'api', params: { id } })
/** The request in the address. */
const chosenId = computed(() => (route.name === 'api' && Number(route.params.id)) || undefined)
/** The newest request there was when one was last chosen. */
const seen = ref(0)

let pending = false
let ticks = 0
const controller = new AbortController()
const { signal } = controller
async function refresh(withModels: boolean) {
  if (pending) return
  pending = true
  // Models only add context sizes, so a failed read leaves the page working.
  const inventory =
    withModels &&
    client.call<{ data: ListedModel[] }>('/v1/models', { signal }).then(
      ({ data }) => void (models.value = data),
      () => {}
    )
  try {
    const reply = await client.call<{ data: RequestRecord[]; limit: number }>('/v1/telemetry', { signal })
    records.value = reply.data
    limit.value = reply.limit
    ready.value = true
    problem.value = ''
  } catch (error) {
    if (!signal.aborted) problem.value = messageOf(error)
  }
  await inventory
  pending = false
}
useInterval(() => {
  if (live.value) void refresh(ticks++ % 5 === 0)
}, 2000)
watch(live, (on) => on && refresh(true), { immediate: true })
onBeforeUnmount(() => controller.abort())

// The newest request is shown until another one is chosen.
watch(
  () => chosenId.value ?? records.value[0]?.id,
  (id) => {
    if (id && !chosenId.value && route.name === 'api') void router.replace(at(id))
  },
  { immediate: true }
)
watch([chosenId, ready], () => void (seen.value = records.value[0]?.id ?? 0))

const contexts = computed(() => new Map(models.value.map(({ id, context_tokens }) => [id, context_tokens])))
const filtered = computed(() => {
  const term = query.value.trim().toLowerCase()
  return records.value.filter(
    ({ phase, model: name, endpoint, status, id }) =>
      (filter.value === 'all' || phase === filter.value) &&
      (!model.value || name === model.value) &&
      (!term || `${endpoint} ${name ?? ''} ${status ?? ''} ${id}`.toLowerCase().includes(term))
  )
})
const rows = computed(() =>
  filtered.value.map((record) => {
    const { label, tone } = outcome(record, contexts.value.get(record.model ?? ''))
    const { status, latency_ms: latency, tokens_per_second: rate } = record
    const meta = [label, status !== 200 && status, latency !== null && duration(latency), rate !== null && speed(rate)]
    return { record, tone, meta: meta.filter(Boolean).join(' · ') }
  })
)
// Newer requests are offered and never take the place of the one being read.
const fresh = computed(() => (seen.value ? filtered.value.filter(({ id }) => id > seen.value).length : 0))
const selected = computed(() => filtered.value.find(({ id }) => id === chosenId.value))
const names = computed(() => [...new Set(records.value.flatMap((record) => record.model ?? []))].sort())
const count = (phase: Phase) => records.value.filter((record) => record.phase === phase).length
const options = computed(() =>
  phases.map(({ value, name }) => ({ value, name, count: value === 'all' ? undefined : count(value) }))
)

const total = (field: 'prompt_tokens' | 'completion_tokens') =>
  records.value.reduce((sum, row) => sum + (row[field] ?? 0), 0)
function average(field: 'latency_ms' | 'tokens_per_second') {
  const values = records.value.flatMap((row) => row[field] ?? [])
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null
}
const stats = computed(() => {
  const finished = records.value.filter((row) => row.latency_ms !== null).length
  const time = average('latency_ms')
  const [input, output] = [total('prompt_tokens'), total('completion_tokens')]
  const failed = count('failed')
  return [
    {
      name: 'Running',
      value: ready.value ? number(count('in_flight')) : '—',
      detail: `${number(records.value.length)} in the last ${number(limit.value)}`,
    },
    {
      name: 'Errors',
      value: ready.value ? number(failed) : '—',
      detail: finished ? `${Math.round((failed * 100) / finished)}% of finished` : 'none finished yet',
    },
    { name: 'Average time', value: duration(time && Math.round(time)), detail: 'per finished request' },
    { name: 'Average speed', value: speed(average('tokens_per_second')), detail: 'while generating' },
    {
      name: 'Tokens',
      value: number(input + output || null),
      detail: input + output ? `${number(input)} in · ${number(output)} out` : 'none reported yet',
    },
  ]
})
const status = computed(() => {
  if (problem.value) return { label: 'Connection issue', tone: 'failed' }
  if (!live.value) return { label: 'Paused', tone: 'limited' }
  return ready.value ? { label: 'Live', tone: 'live' } : { label: 'Connecting', tone: '' }
})
const missing = computed(() => {
  const id = chosenId.value
  if (!ready.value || !id) return 'Select a request to inspect it.'
  return records.value.some((record) => record.id === id)
    ? `Request ${id} is hidden by these filters.`
    : `Request ${id} is no longer kept by this master.`
})

async function copyAddress() {
  try {
    await navigator.clipboard.writeText(client.address)
  } catch {
    return
  }
  copied.value = true
  setTimeout(() => (copied.value = false), 1500)
}
</script>

<template>
  <main class="api">
    <header class="page-head">
      <div>
        <h1>
          API <span class="pill"><i class="dot" :class="status.tone"></i>{{ status.label }}</span>
        </h1>
        <p>Watch requests arrive and look inside each one.</p>
      </div>
      <div class="tools">
        <button
          type="button"
          class="control"
          title="Copy the address for OpenAI and Anthropic clients"
          @click="copyAddress">
          {{ copied ? 'Copied' : client.address }}
        </button>
        <Toggle v-model="live">Live</Toggle>
      </div>
    </header>

    <p v-if="problem" class="connection-error" role="status">
      {{ problem }}{{ ready ? ' Showing the last successful refresh.' : '' }}
    </p>

    <section class="surface stat-grid grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5" aria-label="Totals">
      <div v-for="stat in stats" :key="stat.name" class="stat">
        <span>{{ stat.name }}</span><strong>{{ stat.value }}</strong><small>{{ stat.detail }}</small>
      </div>
    </section>

    <section class="surface" aria-label="Recent inference requests">
      <div class="filters flex flex-wrap items-center gap-2">
        <input v-model="query" type="search" aria-label="Search requests" placeholder="Search requests" />
        <Choice v-model="filter" class="flex-wrap" label="Request status" :options="options" />
        <select v-model="model" aria-label="Filter by model">
          <option value="">All models</option>
          <option v-for="name in names" :key="name" :value="name">{{ name }}</option>
        </select>
      </div>

      <div class="request-workspace">
        <div class="request-list" role="group" aria-label="Request history">
          <button v-if="fresh" type="button" class="fresh" @click="router.push(at(filtered[0]!.id))">
            {{ fresh }} new {{ fresh === 1 ? 'request' : 'requests' }} · Show newest
          </button>
          <button
            v-for="{ record, tone, meta } in rows"
            :key="record.id"
            type="button"
            class="request-row"
            :class="{ chosen: chosenId === record.id }"
            :aria-pressed="chosenId === record.id"
            @click="router.push(at(record.id))">
            <span class="request-title">
              <i class="dot" :class="tone"></i><strong>{{ record.endpoint }}</strong><time>{{ clock(record) }}</time>
            </span>
            <span class="request-model">
              <ModelLogo v-if="record.model" :model="record.model" />{{ record.model ?? 'No model named' }}
            </span>
            <span class="request-meta">{{ meta }}</span>
          </button>
          <p v-if="!rows.length" class="list-empty">
            <template v-if="!ready">Waiting for the first answer</template>
            <template v-else>
              {{ records.length ? 'No requests match these filters.' : 'No inference requests yet.' }}
            </template>
          </p>
        </div>

        <div class="request-detail">
          <RequestDetail
            v-if="selected"
            :key="selected.id"
            :record="selected"
            :model="models.find(({ id }) => id === selected!.model)" />
          <div v-else class="detail-empty">
            <p>{{ missing }}</p>
            <small v-if="!records.length">New inference requests appear here automatically.</small>
          </div>
        </div>
      </div>
    </section>
  </main>
</template>
