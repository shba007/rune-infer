<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useClient } from '../client'
import { useDashboard } from '../dashboard'

const { which } = defineProps<{ which: 'models' | 'engines' }>()

interface Folder {
  path: string
  custom: boolean
  fixed: boolean
}

const PATH = '/v1/dashboard/worker/folders'
const rune = useDashboard()
const client = useClient()

const folder = ref<Folder>()
const typed = ref('')
const editing = ref(false)
const busy = ref(false)
const problem = ref('')
const label = computed(() => (which === 'models' ? 'Model folder' : 'Engine folder'))
const effect = computed(() =>
  which === 'models'
    ? 'New downloads go here. Models already downloaded stay where they are.'
    : 'Engines are looked for and installed here. Engines in the old folder are not moved, so install them again.'
)

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))

async function run(action: () => Promise<Record<typeof which, Folder>>) {
  busy.value = true
  problem.value = ''
  try {
    folder.value = (await action())[which]
    return true
  } catch (error) {
    problem.value = messageOf(error)
    return false
  } finally {
    busy.value = false
  }
}

async function save(path: string) {
  if (!(await run(() => client.call(PATH, { method: 'POST', body: { [which]: path } })))) return
  editing.value = false
  await rune.refreshAll()
  if (which === 'engines') await rune.readEngines()
  else await rune.readStorage()
}

async function browse() {
  problem.value = ''
  try {
    const chosen = await client.app!.pickFolder(folder.value!.path)
    if (chosen) await save(chosen)
  } catch (error) {
    problem.value = messageOf(error)
  }
}

function edit() {
  typed.value = folder.value!.path
  editing.value = !editing.value
}

onMounted(() => run(() => client.call(PATH)))
</script>

<template>
  <section class="card mb-3" :aria-label="label">
    <div class="flex flex-wrap items-center gap-x-4 gap-y-2">
      <div class="min-w-0 flex-1">
        <h2>{{ label }}</h2>
        <p v-if="folder" class="mono dim text-[12px] break-all">{{ folder.path }}</p>
      </div>
      <template v-if="folder && !folder.fixed">
        <button v-if="client.app" type="button" :disabled="busy" @click="browse">Browse</button>
        <button type="button" :aria-expanded="editing" @click="edit">{{ editing ? 'Cancel' : 'Type a path' }}</button>
        <button v-if="folder.custom" type="button" class="link" :disabled="busy" @click="save('')">Use default</button>
      </template>
    </div>
    <p v-if="folder" class="dim pt-2 text-[12px]">
      {{ folder.fixed ? 'Set when the worker was started (--engines-dir or RUNE_ENGINES_DIR).' : effect }}
    </p>
    <form v-if="editing" class="flex flex-wrap gap-2 pt-2" @submit.prevent="save(typed)">
      <input v-model="typed" class="min-w-0 flex-1" type="text" :aria-label="`${label} path`" required />
      <button type="submit" class="primary" :disabled="busy">Save</button>
    </form>
    <p v-if="problem" class="err pt-2 text-[12px]" role="alert">{{ problem }}</p>
  </section>
</template>
