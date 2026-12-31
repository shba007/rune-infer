<script setup lang="ts">
import { onMounted, ref, useTemplateRef } from 'vue'

const { signIn, kind } = defineProps<{
  signIn: (key: string, remember: boolean) => Promise<void>
  kind: 'master' | 'worker'
}>()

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
      <h1>Sign in to Rune Infer</h1>
      <p class="dim">
        Use the key set as
        <span class="mono">{{ kind === 'worker' ? 'RUNE_WORKER_KEY' : 'RUNE_API_KEY' }}</span> on the
        {{ kind }}.
      </p>
      <input
        ref="field"
        type="password"
        :placeholder="kind === 'master' ? 'Master API key' : 'Worker API key'"
        :aria-label="kind === 'master' ? 'Master API key' : 'Worker API key'"
        :aria-describedby="problem ? 'sign-in-problem' : undefined"
        autocomplete="current-password"
        required />
      <label class="check dim flex min-h-6 items-center gap-2 text-[12px]">
        <input v-model="remember" type="checkbox" /> Remember in this browser
      </label>
      <div v-if="problem" id="sign-in-problem" class="err" role="alert">{{ problem }}</div>
      <button type="submit" class="primary" :disabled="busy">Connect</button>
    </form>
  </main>
</template>
