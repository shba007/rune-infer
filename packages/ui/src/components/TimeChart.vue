<script lang="ts">
/** A value at a time in milliseconds. */
export type Point = [time: number, value: number]
export interface Series {
  points: Point[]
  color: string
  fill?: boolean
}
</script>

<script setup lang="ts">
import { computed, useId } from 'vue'

const {
  series,
  from,
  to,
  max,
  gap = 12_000,
} = defineProps<{
  series: Series[]
  from: number
  to: number
  max: number
  /** A longer pause in the readings leaves a gap instead of a straight line across it. */
  gap?: number
}>()
const id = useId()

function runs(points: Point[]) {
  const found: Point[][] = []
  let last = -Infinity
  for (const [time, value] of points) {
    if (time < from - gap) continue
    if (time - last > gap) found.push([])
    last = time
    const height = Math.min(1, Math.max(0, value / (max || 1)))
    found.at(-1)!.push([((time - from) * 100) / (to - from), 99 - height * 97])
  }
  return found
    .filter((run) => run.length > 1)
    .map((run) => {
      const line = `M${run.map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join('L')}`
      return { line, area: `${line}L${run.at(-1)![0]} 100L${run[0]![0]} 100Z` }
    })
}
const drawn = computed(() => series.map((item) => ({ ...item, runs: runs(item.points) })))
</script>

<template>
  <svg viewBox="0 0 100 100" preserveAspectRatio="none" class="block h-full w-full" aria-hidden="true">
    <template v-for="(item, index) in drawn" :key="index">
      <linearGradient v-if="item.fill" :id="`${id}-${index}`" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" :stop-color="item.color" stop-opacity=".38" />
        <stop offset="1" :stop-color="item.color" stop-opacity=".04" />
      </linearGradient>
      <template v-for="run in item.runs" :key="run.line">
        <path v-if="item.fill" :d="run.area" :fill="`url(#${id}-${index})`" />
        <path
          :d="run.line"
          fill="none"
          :stroke="item.color"
          stroke-width="1.6"
          stroke-linejoin="round"
          vector-effect="non-scaling-stroke" />
      </template>
    </template>
  </svg>
</template>
