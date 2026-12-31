<script setup lang="ts">
import { number } from '../format'
import SampleGrid, { exact } from './SampleGrid.vue'
import type { Sample } from './view'

defineProps<{ title: string; name: string; sample: Sample | undefined }>()
const chosen = defineModel<number>({ required: true })
</script>

<template>
  <div class="part">
    <h3>{{ title }}</h3>
    <template v-if="sample">
      <p class="dim text-xs">
        {{ sample.tensor }} · First {{ sample.values.length }} of {{ number(sample.width) }} values
      </p>
      <SampleGrid
        v-model="chosen"
        :values="sample.values"
        :columns="8"
        :text="(_, index) => index"
        :label="(value, index) => `${name} ${index}, ${exact(value)}`" />
      <p class="dim text-xs">Value {{ chosen }} · {{ exact(sample.values[chosen] ?? 0) }}</p>
    </template>
    <p v-else class="dim text-sm">Not recorded for this layer.</p>
  </div>
</template>
