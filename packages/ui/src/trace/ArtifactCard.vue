<script setup lang="ts">
import { computed } from 'vue'
import type { Artifact, Region } from './artifacts'
import { type Asset, classHue, HUES } from './assets'

// The same values as one part of the scene, as text a screen reader can reach.
const { item, asset, overlay } = defineProps<{
  item: Artifact
  asset?: Asset
  overlay?: HTMLCanvasElement
  focused: boolean
}>()

const figure = (value: number) => Number(value.toPrecision(4)).toString()
const hue = (region: Region, index: number) => (region.mask ? HUES[index % HUES.length] : 'var(--good)')

const scores = computed(() => {
  if (item.kind !== 'scores') return []
  const ranked = [...item.items].sort((a, b) => b.score - a.score).slice(0, 20)
  const top = Math.max(1e-9, ...ranked.map(({ score }) => Math.abs(score)))
  return ranked.map((row) => ({ ...row, share: Math.abs(row.score) / top }))
})
const stats = computed(() => {
  if (item.kind !== 'vector') return undefined
  const { values } = item
  let low = Infinity
  let high = -Infinity
  let squares = 0
  for (const value of values) {
    low = Math.min(low, value)
    high = Math.max(high, value)
    squares += value * value
  }
  const step = Math.max(1, Math.floor(values.length / 240))
  const top = Math.max(Math.abs(low), Math.abs(high)) || 1
  const points = values.filter((_, i) => i % step === 0)
  const line = points.map((value, i) => `${(i * 240) / Math.max(1, points.length - 1)},${30 - (value / top) * 28}`)
  const facts = [
    `${values.length.toLocaleString()} dimensions`,
    `length ${figure(Math.sqrt(squares))}`,
    `lowest ${figure(low)}`,
    `highest ${figure(high)}`,
  ]
  return { line: line.join(' '), text: facts.join(' · ') }
})
const size = computed(() => (item.kind === 'image' ? (item.size ?? asset?.size) : undefined))
const marked = computed(() => overlay?.toDataURL())
</script>

<template>
  <div class="part scroll-mt-16" :class="{ focused }" :data-artifact="item.id">
    <h3 class="flex items-center justify-between gap-2">
      {{ item.title }}
      <span class="dim text-xs font-normal tracking-wider uppercase">{{ item.role }}</span>
    </h3>
    <p v-if="item.kind === 'text'" class="max-h-[420px] overflow-auto break-words whitespace-pre-wrap">
      {{ item.text.slice(0, 20_000) }}
    </p>
    <template v-else-if="item.kind === 'scores'">
      <div v-for="(row, index) in scores" :key="index" class="score">
        <span :title="row.label">{{ row.label }}</span><i :style="{ width: `${row.share * 100}%` }"></i
        ><code>{{ figure(row.score) }}</code>
      </div>
    </template>
    <template v-else-if="stats">
      <svg
        viewBox="0 0 240 60"
        preserveAspectRatio="none"
        class="h-16 w-full"
        role="img"
        aria-label="Vector values in order">
        <polyline
          :points="stats.line"
          fill="none"
          stroke="var(--accent)"
          stroke-width="1"
          vector-effect="non-scaling-stroke" />
      </svg>
      <p class="dim text-xs">{{ stats.text }}</p>
    </template>
    <template v-else-if="item.kind === 'image'">
      <div class="relative w-fit max-w-full">
        <img class="max-h-72 max-w-full rounded-lg" :src="item.source" :alt="item.title" />
        <img v-if="marked" class="absolute inset-0 h-full w-full rounded-lg" :src="marked" alt="" />
        <svg
          v-if="item.regions.length && size"
          class="absolute inset-0 h-full w-full"
          :viewBox="`0 0 ${size[0]} ${size[1]}`"
          preserveAspectRatio="none"
          aria-hidden="true">
          <template v-for="(region, index) in item.regions" :key="index">
            <polygon
              v-if="region.corners?.length === 4"
              :points="region.corners.map(({ x, y }) => `${x},${y}`).join(' ')"
              fill="none"
              :stroke="hue(region, index)"
              stroke-width="2"
              vector-effect="non-scaling-stroke" />
            <rect
              v-else
              :x="region.x"
              :y="region.y"
              :width="region.width"
              :height="region.height"
              fill="none"
              :stroke="hue(region, index)"
              stroke-width="2"
              vector-effect="non-scaling-stroke" />
          </template>
        </svg>
      </div>
      <ul v-if="item.regions.length" class="dim max-h-32 overflow-auto text-xs">
        <li v-for="(region, index) in item.regions" :key="index">
          <i v-if="region.mask" class="swatch" :style="{ background: hue(region, index) }"></i>{{ region.label }}
        </li>
      </ul>
      <ul v-if="item.classes" class="dim flex max-h-32 flex-wrap gap-x-4 overflow-auto text-xs">
        <li v-for="{ id, label } in item.classes.names" :key="id">
          <i class="swatch" :style="{ background: classHue(item.classes, id) ?? 'transparent' }"></i>{{ label }}
        </li>
      </ul>
    </template>
    <audio v-else-if="item.kind === 'audio'" class="w-full" :src="item.source" controls preload="none"></audio>
    <video
      v-else-if="item.kind === 'video'"
      class="max-h-72 max-w-full rounded-lg"
      :src="item.source"
      controls
      preload="metadata"></video>
    <ol v-else-if="item.kind === 'spans'" class="max-h-56 overflow-auto text-xs">
      <li v-for="(span, index) in item.spans" :key="index" class="flex gap-3 py-[3px]">
        <code class="dim shrink-0">{{ span.start.toFixed(2) }}–{{ span.end.toFixed(2) }} s</code>
        <span>{{ span.track }}</span><span class="break-words">{{ span.text }}</span>
      </li>
    </ol>
    <p v-else-if="item.kind === 'field'" class="text-sm">
      {{ item.columns }} × {{ item.rows }} values from {{ figure(item.min) }} to {{ figure(item.max) }}
    </p>
    <p v-else-if="item.kind === 'mesh'" class="text-sm">
      {{ (item.vertices.length / 3).toLocaleString() }} vertices · {{ item.faces.toLocaleString() }} faces
    </p>
  </div>
</template>

<style scoped>
.swatch {
  display: inline-block;
  width: 9px;
  height: 9px;
  margin-inline-end: 6px;
  border-radius: 3px;
  box-shadow: inset 0 0 0 1px var(--line);
}
.focused {
  box-shadow: inset 0 0 0 1.5px var(--accent);
}
.score {
  display: grid;
  grid-template-columns: minmax(70px, 40%) minmax(0, 1fr) auto;
  gap: 10px;
  align-items: center;
  font-size: calc(12px + 1pt);
}
.score > span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.score i {
  height: 6px;
  border-radius: 3px;
  background: var(--accent);
}
</style>
