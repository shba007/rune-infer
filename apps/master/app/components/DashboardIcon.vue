<script setup lang="ts">
import { icons } from '../icons'

defineProps<{ name: keyof typeof icons }>()
</script>

<template>
  <Icon :name="`lucide:${icons[name]}`" />
</template>
