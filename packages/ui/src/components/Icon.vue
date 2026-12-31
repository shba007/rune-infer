<script lang="ts">
const shapes = {
  overview: 'M3 13h4v7H3zM10 4h4v16h-4zM17 9h4v11h-4z',
  api: 'M8.600 5 2 12l6.600 7 2.200-2.100L6.200 12l4.600-4.900zM15.400 5l-2.200 2.100 4.600 4.900-4.600 4.900 2.200 2.100L22 12z',
  workers: 'M3 4h18v7H3zM6 6.500v2h2v-2zM3 13h18v7H3zM6 15.500v2h2v-2z',
  engines: 'M14 2 4 14h7l-1 8 10-12h-7z',
  models: 'M12 2 3.500 6.800 12 11.600l8.500-4.800zM3 8.700v8.800l8 4.500v-8.800zM21 8.700l-8 4.500V22l8-4.500z',
  logs: 'M4 5h16v3H4zM4 10.500h16v3H4zM4 16h10v3H4z',
  refresh: 'M17.7 6.300A8 8 0 1 0 19.800 14h-2.200A6 6 0 1 1 16.200 7.800L13 11h7V4z',
  check: 'M9 16.200 4.800 12l-2 2L9 20.200 21.200 8l-2-2z',
  copy: 'M4 2h12v3H7v12H4zM9 7h12v15H9z',
  cpu: 'M8 2h2v3h4V2h2v3h3v3h3v2h-3v4h3v2h-3v3h-3v3h-2v-3h-4v3H8v-3H5v-3H2v-2h3v-4H2V8h3V5h3zM9 9v6h6V9z',
  memory: 'M2 6h20v10H2zM6 9v4h2V9zM11 9v4h2V9zM16 9v4h2V9zM5 17.500h3V20H5zM10.500 17.500h3V20h-3zM16 17.500h3V20h-3z',
  gpu: 'M2 5h20v12H2zM12 7.500a3.500 3.500 0 1 0 0 7 3.500 3.500 0 0 0 0-7zM5 18h3v2H5zM10 18h3v2h-3z',
  disk: 'M6 4h12l3 8H3zM3 13.500h18V20H3zM16 15.700v2h2v-2z',
}
export type IconName = keyof typeof shapes
</script>

<script setup lang="ts">
import { inject } from 'vue'
import { partsKey } from '../parts'

defineProps<{ name: IconName }>()
const { icon } = inject(partsKey, {})
</script>

<template>
  <component :is="icon" v-if="icon" :name="name" class="glyph" aria-hidden="true" />
  <svg v-else viewBox="0 0 24 24" class="glyph" aria-hidden="true"><path :d="shapes[name]" /></svg>
</template>
