<script setup lang="ts">
import { inject, onMounted, ref, useTemplateRef } from 'vue'
import logo from '../../../../public/logo.svg?url'
import { partsKey } from '../parts'

const { signIn, kind } = defineProps<{
  signIn: (key: string, remember: boolean) => Promise<void>
  kind: 'master' | 'worker'
}>()

const { image = 'img' } = inject(partsKey, {})
const field = useTemplateRef('field')
const remember = ref(false)
const busy = ref(false)
const problem = ref('')

onMounted(() => field.value?.focus())

async function submit() {
  const key = field.value!.value.trim()
  // The key never stays in the page.
  field.value!.value = ''
  busy.value = true
  try {
    await signIn(key, remember.value)
  } catch (error) {
    problem.value = String(error instanceof Error ? error.message : error)
    field.value?.focus()
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="modal-backdrop">
    <form class="modal" @submit.prevent="submit">
      <component :is="image" :src="logo" alt="" class="h-14 w-14" />
      <h1>Sign in to Rune Infer</h1>
      <p class="dim">
        Use the key set as
        <span class="mono">{{ kind === 'worker' ? 'RUNE_WORKER_KEY' : 'RUNE_MASTER_KEY' }}</span> on the {{ kind }}.
      </p>
      <input
        ref="field"
        type="password"
        :placeholder="kind === 'master' ? 'Master key' : 'Worker API key'"
        :aria-label="kind === 'master' ? 'Master key' : 'Worker API key'"
        :aria-describedby="problem ? 'sign-in-problem' : undefined"
        autocomplete="current-password"
        required />
      <label class="check dim flex min-h-6 items-center gap-2 text-xs">
        <input v-model="remember" type="checkbox" /> Remember in this browser
      </label>
      <div v-if="problem" id="sign-in-problem" class="err" role="alert">{{ problem }}</div>
      <button type="submit" class="primary" :disabled="busy">Connect</button>
    </form>
  </main>
</template>
