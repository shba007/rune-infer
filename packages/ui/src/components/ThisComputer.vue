<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import { type AppControls, type AppStatus } from '../client'
import Toggle from './Toggle.vue'

const { app } = defineProps<{ app: AppControls }>()

const status = ref<AppStatus>()
const problem = ref('')
const busy = ref(false)
const connecting = ref(false)
const master = ref('')
const key = ref('')
const update = ref<string | null>()

async function read() {
  try {
    status.value = await app.status()
  } catch (error) {
    problem.value = messageOf(error)
  }
}
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))

async function run(action: () => Promise<unknown>) {
  busy.value = true
  problem.value = ''
  try {
    await action()
  } catch (error) {
    problem.value = messageOf(error)
  }
  await read()
  busy.value = false
}

function save() {
  const [address, secret] = [master.value, key.value]
  // The key never stays in the page.
  key.value = ''
  return run(() => app.connect(address, secret))
}

// The tray can pause the worker too.
let timer: ReturnType<typeof setInterval>
onMounted(() => {
  void read()
  timer = setInterval(read, 3000)
})
onUnmounted(() => clearInterval(timer))
</script>

<template>
  <section class="card mb-3" aria-label="This computer">
    <div class="flex flex-wrap items-center gap-x-4 gap-y-2">
      <div class="min-w-0 flex-1">
        <h2>This computer</h2>
        <p v-if="status" class="dim text-[12px] break-all">
          <template v-if="status.paused">Paused. Other programs cannot reach the worker.</template>
          <template v-else>Serving other programs at <span class="mono">{{ status.address }}/v1</span></template>
        </p>
      </div>
      <template v-if="status">
        <Toggle :model-value="status.autostart" @update:model-value="(on) => run(() => app.setAutostart(on))"
          >Start at sign-in</Toggle
        >
        <button type="button" :disabled="busy" @click="run(() => app.setPaused(!status!.paused))">
          {{ status.paused ? 'Resume' : 'Pause' }}
        </button>
        <button type="button" @click="run(() => app.openSettings())">Settings folder</button>
        <button
          v-if="status.updates && !update"
          type="button"
          :disabled="busy"
          @click="run(async () => (update = await app.checkUpdate()))">
          Check for updates
        </button>
        <button v-if="update" type="button" class="primary" :disabled="busy" @click="run(() => app.installUpdate())">
          Install {{ update }}
        </button>
      </template>
    </div>
    <p v-if="update === null" class="dim pt-2 text-[12px]" role="status">This is the newest version.</p>
    <p v-if="problem || status?.problem" class="err pt-2 text-[12px]" role="alert">{{ problem || status?.problem }}</p>

    <div v-if="status" class="flex flex-wrap items-center gap-2 pt-3 text-[12px]">
      <span class="dim min-w-0 break-all">{{
        status.master ? `Connects to ${status.master}` : 'Not connected to a master'
      }}</span>
      <button type="button" class="link" :aria-expanded="connecting" @click="connecting = !connecting">
        {{ connecting ? 'Cancel' : status.master ? 'Change' : 'Connect' }}
      </button>
      <button
        v-if="status.master && !connecting"
        type="button"
        class="link"
        :disabled="busy"
        @click="run(() => app.connect('', ''))">
        Disconnect
      </button>
    </div>
    <form v-if="connecting" class="flex flex-wrap gap-2 pt-2" @submit.prevent="save">
      <input
        v-model="master"
        class="min-w-0 flex-1"
        type="url"
        aria-label="Master address"
        placeholder="https://master.example.com"
        required />
      <input
        v-model="key"
        class="min-w-0 flex-1"
        type="password"
        aria-label="Registration key"
        placeholder="Registration key"
        autocomplete="off"
        required />
      <button type="submit" class="primary" :disabled="busy">Save and restart</button>
    </form>
  </section>
</template>
