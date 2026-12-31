<script setup lang="ts">
import { NuxtImg } from '#components'
import { httpClient, RuneApp } from 'rune-infer-ui'
import DashboardIcon from './components/DashboardIcon.vue'

const client = httpClient()
const parts = { icon: DashboardIcon, image: NuxtImg }
</script>

<template>
  <NuxtPwaManifest />
  <RuneApp :client="client" :parts="parts" />
</template>
