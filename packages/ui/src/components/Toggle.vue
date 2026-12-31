<script setup lang="ts">
const on = defineModel<boolean>({ required: true })
</script>

<template>
  <button type="button" class="switch" role="switch" :aria-checked="on" @click="on = !on"><slot /> <i></i></button>
</template>
