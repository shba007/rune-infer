<script setup lang="ts">
import { onMounted, provide, ref } from 'vue'
import { type Client, clientKey } from './client'
import SignIn from './components/SignIn.vue'
import { type Parts, partsKey } from './parts'
import Shell from './Shell.vue'

const { client, parts = {} } = defineProps<{ client: Client; parts?: Parts }>()
provide(clientKey, client)
provide(partsKey, parts)

const state = ref<'checking' | 'out' | 'in'>('checking')

onMounted(async () => {
  try {
    await client.resume()
    state.value = 'in'
  } catch {
    state.value = 'out'
    document.title = 'Sign in · Rune Infer'
  }
})
async function signIn(key: string, remember: boolean) {
  await client.signIn(key, remember)
  state.value = 'in'
}
</script>

<template>
  <Shell v-if="state === 'in'" />
  <SignIn v-else-if="state === 'out'" :sign-in="signIn" :kind="client.kind" />
</template>
