<script setup lang="ts">
import { httpClient, RuneApp } from 'rune-infer-ui'

const client = httpClient()
</script>

<template>
  <RuneApp :client="client" />
</template>
