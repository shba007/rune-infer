<script lang="ts">
export const exact = (value: number) => Number(value.toPrecision(5)).toString()
export const peak = (values: number[]) => values.reduce((max, value) => Math.max(max, Math.abs(value)), 0)
/** Shades are relative to the largest value in the same sample, so that small values stay apart. */
export const shade = (value: number, max: number) => 0.14 + (max ? (0.76 * Math.abs(value)) / max : 0)
</script>

<script setup lang="ts">
import { computed } from 'vue'

const { values } = defineProps<{
  values: number[]
  columns: number
  text: (value: number, index: number) => string | number
  label: (value: number, index: number) => string
}>()
const chosen = defineModel<number>({ required: true })
const top = computed(() => peak(values))
</script>

<template>
  <div class="grid gap-[3px]" :style="{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }">
    <button
      v-for="(value, index) in values"
      :key="index"
      type="button"
      class="cell"
      :class="{ negative: value < 0 }"
      :aria-label="label(value, index)"
      :aria-pressed="index === chosen"
      :style="{ '--level': shade(value, top) }"
      @click="chosen = index">
      {{ text(value, index) }}
    </button>
  </div>
</template>

<style scoped>
.cell {
  min-width: 0;
  padding: 5px 2px;
  overflow: hidden;
  border-radius: 4px;
  text-align: center;
  font: calc(12px + 1pt) var(--mono);
  color: var(--text);
  background: rgba(60, 195, 145, var(--level));
}
.cell.negative {
  background: rgba(232, 139, 196, var(--level));
}
.cell[aria-pressed='true'] {
  outline: 2px solid #fff;
}
</style>
