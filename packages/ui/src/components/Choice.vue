<script setup lang="ts" generic="T extends string | number | boolean">
defineProps<{ label: string; options: { value: T; name: string; count?: number }[] }>()
const chosen = defineModel<T>({ required: true })
</script>

<template>
  <div class="seg" role="group" :aria-label="label">
    <button
      v-for="{ value, name, count } in options"
      :key="String(value)"
      type="button"
      :aria-pressed="chosen === value"
      @click="chosen = value">
      {{ name }}<span v-if="count" class="dim ms-1.5">{{ count }}</span>
    </button>
  </div>
</template>
