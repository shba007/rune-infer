<script setup lang="ts">
defineProps<{ text: string; probability: number; first: boolean }>()
</script>

<template>
  <div class="bar">
    <code>{{ text.trim() || '␣' }}</code>
    <span><i :class="{ first }" :style="{ width: `${probability * 100}%` }"></i></span>
    <span class="dim">{{ (probability * 100).toFixed(1) }}%</span>
  </div>
</template>

<style scoped>
.bar {
  display: grid;
  grid-template-columns: minmax(60px, 140px) minmax(0, 1fr) 52px;
  gap: 10px;
  align-items: center;
  font-size: calc(12px + 1pt);
}
.bar code {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.bar > span:nth-child(2) {
  height: 6px;
  overflow: hidden;
  border-radius: 3px;
  background: var(--line);
}
.bar i {
  display: block;
  height: 100%;
  background: #777;
}
.bar i.first {
  background: var(--warn);
}
.bar > span:last-child {
  text-align: end;
}
</style>
