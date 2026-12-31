<script setup lang="ts">
import { computed } from 'vue'
import { bytes, fixed } from '../format'
import { ceiling } from '../readings'
import type { Gpu, Resources, Sample } from '../types'
import Icon from './Icon.vue'
import TimeChart, { type Point } from './TimeChart.vue'

const { line, last, resources } = defineProps<{
  resources: Resources | null
  last: Sample | undefined
  line: (value: (sample: Sample) => number | null | undefined) => Point[]
  from: number
  to: number
  minutes: number
  /** Watt hours over the range. */
  energy: number
  detailed: boolean
}>()

const share = (part?: number | null, whole?: number | null) =>
  part == null || !whole ? null : Math.min(100, (part * 100) / whole)
const width = (part?: number | null, whole?: number | null) => ({ width: `${share(part, whole) ?? 0}%` })
const top = (...lines: Point[][]) => ceiling(Math.max(1024, ...lines.flat().map(([, value]) => value)) * 1.1)

const processor = computed(() => {
  const machine = resources?.machine
  if (!machine?.cpu) return ''
  const name = machine.cpu.replace(/\((R|TM)\)|\bCPU\b|\bProcessor\b|@.*$|\b\d+-Core\b/gi, '')
  const parts = [
    name.replace(/\s+/g, ' ').trim(),
    machine.cores && `${machine.cores} cores`,
    `${machine.threads} threads`,
  ]
  return parts.filter(Boolean).join(' · ')
})
const others = computed(() =>
  last?.memory_used == null ? null : Math.max(0, last.memory_used - (last.own_memory ?? 0))
)
const gpu = computed<Gpu | undefined>(() => last?.gpus[0])
const heat = computed(() => {
  const { temperature = null, power = null } = gpu.value ?? {}
  return [temperature != null && fixed(temperature, ' °C'), power != null && fixed(power, ' W')]
    .filter(Boolean)
    .join(' · ')
})
const traffic = computed(() =>
  [
    { name: 'Disk', names: ['Read', 'Write'], keys: ['disk_read', 'disk_write'] as const },
    { name: 'Network', names: ['In', 'Out'], keys: ['net_in', 'net_out'] as const },
  ].map(({ name, names, keys }) => {
    const lines = keys.map((key) => line((sample) => sample[key]))
    return {
      name,
      rates: keys.map((key, i) => ({ name: names[i]!, now: last?.[key], color: i ? 'var(--warn)' : 'var(--info)' })),
      series: lines.map((points, i) => ({ points, color: i ? 'var(--warn)' : 'var(--info)', fill: !i })),
      max: top(...lines),
    }
  })
)
</script>

<template>
  <div class="hardware">
    <section class="card meter">
      <header>
        <span class="chip"><Icon name="cpu" /></span>
        <h2>CPU</h2>
      </header>
      <div class="big">{{ fixed(last?.cpu, '%') }}</div>
      <p v-if="processor" class="dim text-[12px]">{{ processor }}</p>
      <div class="threads" aria-hidden="true">
        <span v-for="(load, index) in resources?.threads" :key="index" :title="fixed(load, '%')">
          <i :style="{ height: `${load}%` }"></i>
        </span>
      </div>
      <p class="pair"><span>Infer and its engines</span><b>{{ fixed(last?.own_cpu, '% of the machine', 1) }}</b></p>
      <div class="bleed">
        <TimeChart
          :series="[{ points: line((sample) => sample.cpu), color: 'var(--good)', fill: true }]"
          :from="from"
          :to="to"
          :max="100" />
      </div>
    </section>

    <section class="card meter">
      <header>
        <span class="chip"><Icon name="memory" /></span>
        <h2>Memory</h2>
        <span>{{ fixed(share(last?.memory_used, last?.memory_total), '% used') }}</span>
      </header>
      <div class="big">{{ bytes(last?.memory_used) }} <small>/ {{ bytes(last?.memory_total) }}</small></div>
      <p v-if="last?.memory_total" class="dim text-[12px]">
        {{ bytes(last.memory_total - (last.memory_used ?? 0)) }} available
      </p>
      <div class="track mt-1">
        <i :style="width(last?.own_memory, last?.memory_total)"></i>
        <i :style="{ ...width(others, last?.memory_total), background: 'var(--info)' }"></i>
      </div>
      <p class="pair">
        <span><b class="square bg-(--good)"></b> Infer {{ bytes(last?.own_memory) }}</span>
        <span><b class="square bg-(--info)"></b> Other {{ bytes(others) }}</span>
      </p>
      <template v-if="last?.swap_total">
        <p class="pair mt-1"><span>Swap</span><b>{{ bytes(last.swap_used) }} / {{ bytes(last.swap_total) }}</b></p>
        <div class="track">
          <i :style="{ ...width(last.swap_used, last.swap_total), background: 'var(--warn)' }"></i>
        </div>
      </template>
      <div class="bleed">
        <TimeChart
          :series="[
            {
              points: line((sample) => share(sample.memory_used, sample.memory_total)),
              color: 'var(--info)',
              fill: true,
            },
          ]"
          :from="from"
          :to="to"
          :max="100" />
      </div>
    </section>

    <section class="card meter">
      <header>
        <span class="chip"><Icon name="gpu" /></span>
        <h2>GPU</h2>
        <span>{{ gpu?.pcie }}</span>
      </header>
      <template v-if="gpu">
        <div class="big">{{ fixed(gpu.load, '%') }} <small>load</small></div>
        <p class="dim text-[12px]">{{ gpu.name }}</p>
        <p class="pair">
          <span>{{ heat }}</span>
          <span v-if="energy > 0">{{ fixed(energy, ' Wh', energy < 10 ? 2 : 1) }} in {{ minutes }}m</span>
        </p>
        <p v-if="detailed" class="pair">
          <span>{{ fixed(gpu.clock_mhz, ' MHz') }}{{ gpu.fan != null ? ` · fan ${fixed(gpu.fan, '%')}` : '' }}</span>
          <span>limit {{ fixed(gpu.power_limit, ' W') }}</span>
        </p>
        <p class="pair mt-1"><span>VRAM</span><b>{{ bytes(gpu.memory_used) }} / {{ bytes(gpu.memory_total) }}</b></p>
        <div class="track">
          <i :style="{ ...width(gpu.memory_used, gpu.memory_total), background: 'var(--pink)' }"></i>
        </div>
        <p v-for="(other, index) in last!.gpus.slice(1)" :key="index" class="pair">
          <span>{{ other.name }} · {{ fixed(other.load, '%') }}</span>
          <b>{{ bytes(other.memory_used) }} / {{ bytes(other.memory_total) }}</b>
        </p>
        <div class="bleed">
          <TimeChart
            :series="[{ points: line((sample) => sample.gpus[0]?.load), color: 'var(--pink)', fill: true }]"
            :from="from"
            :to="to"
            :max="100" />
        </div>
      </template>
      <p v-else class="dim text-[12px]">
        {{ last ? 'No NVIDIA GPU answered on this worker.' : 'Waiting for the first reading.' }}
      </p>
    </section>

    <section class="card meter">
      <header>
        <span class="chip"><Icon name="disk" /></span>
        <h2>Disk and network</h2>
      </header>
      <template v-if="resources?.models_total != null">
        <p class="pair"><span>Models drive</span><b>{{ bytes(resources.models_free) }} free</b></p>
        <div class="track">
          <i
            :style="{
              ...width(resources.models_total - (resources.models_free ?? 0), resources.models_total),
              background: 'var(--warn)',
            }"></i>
        </div>
      </template>
      <template v-for="{ name, rates, series, max } in traffic" :key="name">
        <h3 class="mt-1.5 text-[12px] font-semibold">{{ name }}</h3>
        <dl class="rates">
          <div v-for="rate in rates" :key="rate.name">
            <dt><i class="square" :style="{ background: rate.color }"></i>{{ rate.name }}</dt>
            <dd>{{ bytes(rate.now, '/s') }}</dd>
          </div>
        </dl>
        <div class="h-[46px]"><TimeChart :series="series" :from="from" :to="to" :max="max" /></div>
      </template>
    </section>
  </div>
</template>
