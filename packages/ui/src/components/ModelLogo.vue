<script setup lang="ts">
import { logoStyle } from '../logos'

defineProps<{ model: string }>()
</script>

<template>
  <span class="logo" :style="logoStyle(model)" aria-hidden="true"></span>
</template>
