<script setup lang="ts">
import { NuxtImg } from '#components'
import { httpClient, RuneApp, type Parts } from 'rune-infer-ui'
import type { Component } from 'vue'
import DashboardIcon from './components/DashboardIcon.vue'

const client = httpClient()
// NuxtImg is typed as a generic component, which `Component` does not accept.
const parts: Parts = { icon: DashboardIcon, image: NuxtImg as Component }
</script>

<template>
  <NuxtPwaManifest />
  <RuneApp :client="client" :parts="parts" />
</template>
