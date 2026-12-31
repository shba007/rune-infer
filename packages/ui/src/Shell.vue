<script setup lang="ts">
import { computed, inject, provide, ref, watch } from 'vue'
import { RouterLink, RouterView, useRoute, useRouter } from 'vue-router'
import logo from '../../../public/logo.svg?url'
import { useClient } from './client'
import { partsKey } from './parts'
import ConfirmDialog from './components/ConfirmDialog.vue'
import Icon, { type IconName } from './components/Icon.vue'
import TransferCard from './components/TransferCard.vue'
import { createDashboard, dashboardKey } from './dashboard'
import { host } from './format'

const client = useClient()
const { image = 'img' } = inject(partsKey, {})
const rune = createDashboard(client)
provide(dashboardKey, rune)

const route = useRoute()
const router = useRouter()
// An app leaves out the pages it cannot fill.
const tabs = (['overview', 'api', 'workers', 'engines', 'models', 'logs'] satisfies IconName[])
  .filter((name) => router.hasRoute(name))
  .map((name) => ({ name, title: router.resolve({ name }).meta.title }))
const menu = ref(false)
watch(
  () => route.name,
  () => {
    menu.value = false
    document.title = `${route.meta.title} · Rune Infer`
  },
  { immediate: true }
)

const workers = computed(() => rune.data?.workers ?? [])
const registered = computed(() => workers.value.some(({ url }) => url === rune.worker))

async function signOut() {
  try {
    await client.signOut()
    location.reload()
  } catch (error) {
    window.alert(`Could not confirm sign-out. ${error}`)
  }
}
</script>

<template>
  <div class="shell" @keydown.esc="menu = false">
    <div class="topbar">
      <div class="brand"><component :is="image" :src="logo" alt="" />Rune Infer</div>
      <button type="button" :aria-expanded="menu" aria-controls="sidebar" @click="menu = !menu">Menu</button>
    </div>
    <button v-if="menu" type="button" class="scrim" aria-label="Close menu" @click="menu = false"></button>
    <aside id="sidebar" class="sidebar" :class="{ open: menu }">
      <div class="brand">
        <component :is="image" :src="logo" alt="" />
        Rune Infer
        <span class="dim text-xs font-normal tracking-normal">{{ rune.data && `v${rune.data.server.version}` }}</span>
      </div>
      <nav aria-label="Dashboard">
        <RouterLink
          v-for="{ name, title } in tabs"
          :key="name"
          :to="{ name }"
          :class="{ active: route.name === name }"
          :aria-current="route.name === name ? 'page' : undefined"
          @click="menu = false">
          <Icon :name="name" />{{ title }}
        </RouterLink>
      </nav>
      <div class="sidebar-foot">
        <label v-if="client.kind === 'master'" class="dim px-2.5 text-xs" for="worker-select">Worker</label>
        <select
          v-if="client.kind === 'master'"
          id="worker-select"
          :value="rune.worker ?? ''"
          @change="rune.chooseWorker(($event.target as HTMLSelectElement).value)">
          <option v-if="rune.data && !rune.worker" value="">
            {{ workers.length ? 'Select a worker' : 'No workers' }}
          </option>
          <option v-for="{ url, online } in workers" :key="url" :value="url">
            {{ host(url) }}{{ online ? '' : ' (offline)' }}
          </option>
          <option v-if="rune.worker && !registered" :value="rune.worker">
            {{ host(rune.worker) }} (not registered)
          </option>
        </select>
        <div v-if="!client.app" class="flex justify-end px-2.5 pt-1 text-xs">
          <button type="button" class="link" @click="signOut">Sign out</button>
        </div>
      </div>
    </aside>
    <div class="content">
      <!-- The API page says for itself what it cannot read. -->
      <div v-if="rune.notice && route.name !== 'api'" class="notice">
        <strong class="font-semibold" role="status">{{ rune.notice.text }}</strong> <span>{{ rune.notice.more }}</span>
      </div>
      <TransferCard
        v-for="[url, job] in rune.jobs"
        :key="url"
        :job="job"
        :known="workers.some((entry) => entry.url === url)"
        @cancel="rune.cancelTransfer(url)" />
      <RouterView v-slot="{ Component }">
        <KeepAlive exclude="ApiPage"><component :is="Component" /></KeepAlive>
      </RouterView>
    </div>
  </div>
  <div class="toast">
    <span :class="{ shown: rune.toast.text, err: rune.toast.isError }" role="status">{{ rune.toast.text }}</span>
  </div>
  <ConfirmDialog />
</template>
