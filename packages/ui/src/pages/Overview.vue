<script setup lang="ts">
import { computed, ref, shallowRef, watchEffect } from 'vue'
import { useActive } from '../active'
import { useClient } from '../client'
import Choice from '../components/Choice.vue'
import ThisComputer from '../components/ThisComputer.vue'
import ContextWindow from '../components/ContextWindow.vue'
import HardwareCards from '../components/HardwareCards.vue'
import Icon from '../components/Icon.vue'
import ModelLogo from '../components/ModelLogo.vue'
import RecentRequests from '../components/RecentRequests.vue'
import TimeChart, { type Point } from '../components/TimeChart.vue'
import Toggle from '../components/Toggle.vue'
import { useDashboard } from '../dashboard'
import { duration, fixed, host, number, plural } from '../format'
import { useReadings } from '../readings'
import type { Gpu, RequestRecord, Snapshot } from '../types'

const rune = useDashboard()
// Only the master sees requests.
const { kind, app } = useClient()
const master = kind === 'master'
const active = useActive()
const minutes = ref(5)
const detailed = ref(false)
const live = ref(true)
const copied = ref('')

// Pausing keeps the numbers on screen together with the charts.
const view = shallowRef<Snapshot | null>(null)
watchEffect(() => {
  if (live.value) view.value = rune.data
})
const reading = computed(() => active.value && live.value)
const readings = useReadings(() => rune.worker, reading, minutes)
const { now, from, resources, samples, problem, line, speed, energy } = readings
const last = computed(() => samples.value.at(-1))

const requests = computed(() => view.value?.requests ?? [])
const models = computed(() => view.value?.models ?? [])
const running = computed(() => requests.value.filter(({ phase }) => phase === 'in_flight'))
const recent = computed(() => requests.value.filter(({ started_ms }) => (started_ms ?? 0) >= from.value))
const written = computed(() => recent.value.reduce((sum, row) => sum + (row.completion_tokens ?? 0), 0))
/** The newest request that reported a value. */
const newest = (field: 'tokens_per_second' | 'prompt_tokens_per_second' | 'first_token_ms') =>
  computed(() => requests.value.find((row) => row[field] !== null)?.[field] ?? null)
const decoded = newest('tokens_per_second')
const prompted = newest('prompt_tokens_per_second')
const first = newest('first_token_ms')

const lost = computed(() => !!rune.readError)
const offline = computed(() => !!view.value?.server.worker_error)
const loading = computed(() => models.value.filter((model) => model.loading))
const loaded = computed(() => models.value.filter((model) => model.resident))
const shown = computed(() => running.value[0]?.model || loading.value[0]?.id || loaded.value[0]?.id)
const status = computed(() => {
  if (!live.value) return { label: 'Paused', tone: 'limited' }
  if (lost.value) return { label: 'Connection lost', tone: 'failed' }
  if (!view.value) return { label: 'Connecting', tone: '' }
  if (!view.value.workers.length) return { label: 'No worker', tone: '' }
  if (offline.value) return { label: 'Worker offline', tone: 'failed' }
  if (loading.value.length) return { label: 'Starting', tone: 'in_flight' }
  if (running.value.length) return { label: 'Generating', tone: 'in_flight' }
  return loaded.value.length ? { label: 'Ready', tone: 'completed' } : { label: 'Idle', tone: '' }
})
const activity = computed(() => {
  if (loading.value.length) return `Loading ${loading.value[0]!.id}`
  if (running.value.length) return `${plural(running.value.length, 'request')} running`
  return loaded.value.length > 1 ? `${loaded.value.length} models loaded` : ''
})
const speedLabel = computed(() =>
  speed.value.written
    ? `Generation speed over ${minutes.value} minutes, latest ${fixed(speed.value.points.at(-1)?.[1], ' tokens per second', 1)}`
    : `No tokens in the last ${minutes.value} minutes`
)

const history = (value: (row: RequestRecord) => number | null) =>
  recent.value
    .flatMap((row): Point[] => {
      const at = value(row)
      return at === null ? [] : [[row.started_ms!, at]]
    })
    .reverse()
const gpuLine = (value: (gpu: Gpu) => number | null) => line(({ gpus }) => gpus[0] && value(gpus[0]))
const details = computed(() =>
  [
    {
      name: 'Time to first token',
      points: history((row) => row.first_token_ms),
      text: duration,
      color: 'var(--accent)',
    },
    {
      name: 'Request time',
      points: history((row) => (row.phase === 'completed' ? row.latency_ms : null)),
      text: duration,
      color: 'var(--info)',
    },
    {
      name: 'GPU temperature',
      points: gpuLine((gpu) => gpu.temperature),
      text: (value: number | null) => fixed(value, ' °C'),
      color: 'var(--warn)',
      gap: 12_000,
    },
    {
      name: 'GPU power',
      points: gpuLine((gpu) => gpu.power),
      text: (value: number | null) => fixed(value, ' W'),
      color: 'var(--pink)',
      gap: 12_000,
    },
  ].map(({ gap = Infinity, ...item }) => ({
    ...item,
    gap,
    latest: item.text(item.points.at(-1)?.[1] ?? null),
    max: Math.max(1, ...item.points.map(([, value]) => value)) * 1.15,
  }))
)

async function copy() {
  const report = {
    at: new Date(now.value).toISOString(),
    worker: rune.worker,
    machine: resources.value?.machine,
    reading: last.value,
    requests: requests.value.slice(0, 20),
  }
  try {
    await navigator.clipboard.writeText(JSON.stringify(report, null, 2))
    copied.value = 'Copied'
  } catch {
    copied.value = 'Copy unavailable'
  }
  setTimeout(() => (copied.value = ''), 1500)
}
</script>

<template>
  <main class="tab-view">
    <header class="page-head">
      <div>
        <h1>
          Overview <span class="pill"><i class="dot" :class="status.tone"></i>{{ status.label }}</span>
        </h1>
        <p v-if="master">
          Speed and requests cover everything this master serves.{{
            rune.worker ? ` The hardware is ${host(rune.worker)}.` : ''
          }}
        </p>
        <p v-else>The hardware and models of this worker.</p>
      </div>
      <div class="tools">
        <Choice
          v-model="detailed"
          label="Detail"
          :options="[
            { value: false, name: 'Overview' },
            { value: true, name: 'Detailed' },
          ]" />
        <Choice
          v-model="minutes"
          label="Time range"
          :options="[1, 5, 15].map((value) => ({ value, name: `${value}m` }))" />
        <Toggle v-model="live">Live monitor</Toggle>
        <button
          type="button"
          class="icon"
          aria-label="Copy the current readings"
          :title="copied || 'Copy the current readings'"
          @click="copy">
          <Icon :name="copied === 'Copied' ? 'check' : 'copy'" />
        </button>
      </div>
    </header>

    <ThisComputer v-if="app" :app="app" />

    <div class="monitor">
      <section v-if="master" class="card speed" aria-label="Generation">
        <div class="speed-head pb-3">
          <div class="min-w-0">
            <div>Model</div>
            <strong v-if="shown" class="mono text-sm font-medium break-all text-(--text)">
              <ModelLogo :model="shown" />{{ shown }}
            </strong>
            <strong v-else class="text-sm font-medium text-(--text)">
              {{ offline ? 'Unknown while the worker is offline' : 'No model loaded' }}
            </strong>
          </div>
          <span class="break-all">{{ activity }}</span>
        </div>
        <div class="speed-head border-t border-t-(--line) pt-3!">
          <span class="legend"><i></i>Generation speed</span><span>{{ number(speed.max) }} tok/s</span>
        </div>
        <div class="plot relative h-[190px]" role="img" :aria-label="speedLabel">
          <TimeChart
            v-if="speed.written"
            :series="[{ points: speed.points, color: 'var(--accent)', fill: true }]"
            :from="from"
            :to="now"
            :max="speed.max"
            :gap="30_000" />
          <p v-else class="dim absolute inset-0 grid place-items-center">No tokens in the last {{ minutes }} min</p>
        </div>
        <dl class="figures">
          <div>
            <dt><i class="square bg-(--accent)"></i>Generation</dt>
            <dd>{{ fixed(decoded, '', 1) }} <small>tok/s</small></dd>
            <dd>{{ decoded === null ? 'no reply yet' : 'last reply' }}</dd>
          </div>
          <div>
            <dt>Prompt reading</dt>
            <dd>{{ fixed(prompted, '', prompted !== null && prompted < 100 ? 1 : 0) }} <small>tok/s</small></dd>
            <dd>{{ prompted === null ? 'not reported yet' : 'last reply' }}</dd>
          </div>
          <div>
            <dt>Time to first token</dt>
            <dd>{{ duration(first) }}</dd>
            <dd>{{ first === null ? 'no streamed reply yet' : 'last streamed reply' }}</dd>
          </div>
          <div>
            <dt>Requests</dt>
            <dd>{{ number(recent.length) }}</dd>
            <dd>{{ number(written) }} tokens out in {{ minutes }}m</dd>
          </div>
        </dl>
      </section>

      <p v-if="problem && !offline && !lost" class="warn px-2" role="status">
        {{ problem }}{{ last ? ' Showing the last readings.' : '' }}
      </p>

      <section v-if="!rune.worker" class="card dim">
        <template v-if="!view">Connecting…</template>
        <template v-else-if="view.workers.length">Choose a worker in the sidebar to see its hardware.</template>
        <template v-else>No worker is connected, so there is no hardware to show.</template>
      </section>
      <HardwareCards
        v-else-if="last || !(problem || offline || lost)"
        :resources="resources"
        :last="last"
        :line="line"
        :from="from"
        :to="now"
        :minutes="minutes"
        :energy="energy"
        :detailed="detailed" />
      <p v-if="rune.worker && last && resources?.machine.container" class="dim px-2 text-xs">
        This worker runs in a container. The GPU is the real one. CPU, memory, disk and network cover what the container
        can see, which with Docker Desktop is its virtual machine.
      </p>

      <section v-if="detailed && master" class="card">
        <h2>Over the last {{ minutes }} min</h2>
        <div class="minis">
          <div v-for="item in details" :key="item.name" class="min-w-0">
            <p class="pair"><span>{{ item.name }}</span><b>{{ item.latest }}</b></p>
            <div class="mt-1.5 h-[70px]">
              <TimeChart
                v-if="item.points.length > 1"
                :series="[{ points: item.points, color: item.color, fill: true }]"
                :from="from"
                :to="now"
                :max="item.max"
                :gap="item.gap" />
              <p v-else class="dim text-xs">Not enough readings yet</p>
            </div>
          </div>
        </div>
      </section>

      <div v-if="master" class="lower">
        <ContextWindow :requests="requests" :models="models" />
        <RecentRequests :requests="requests.slice(0, detailed ? 25 : 8)" />
      </div>
    </div>
  </main>
</template>
