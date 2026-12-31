<script setup lang="ts">
import { computed, onActivated, ref } from 'vue'
import Icon from '../components/Icon.vue'
import { useClient } from '../client'
import FolderSetting from '../components/FolderSetting.vue'
import { useDashboard } from '../dashboard'
import { host } from '../format'
import type { Engine } from '../types'

const rune = useDashboard()
const worker = useClient().kind === 'worker'
const checking = ref('')
onActivated(() => rune.readEngines())

/** Workers use these words where there is no version to show. */
const known = (version: string | null) => version && !/^(unknown|unavailable|external|not checked)$/i.test(version)

function describe(engine: Engine) {
  const { installed, managed, release, reason } = engine
  const current = installed && known(engine.available) && engine.available === engine.version
  // Older installed engines can be updated. A version that cannot be compared is left to the worker.
  const action = engine.action === 'update' && current ? null : engine.action
  const stuck = !engine.action && (installed ? !managed : !release)
  return {
    engine,
    action,
    version: !installed ? 'Not installed' : known(engine.version) ? engine.version : 'Did not report a version',
    available: current ? 'Up to date' : known(engine.available) ? engine.available : '',
    reason: stuck ? (reason ?? 'Cannot be installed from here') : '',
    // Installed ones first, then what can be installed, then what cannot.
    rank: installed ? 0 : engine.action ? 1 : 2,
  }
}
const rows = computed(() => rune.engines.list.map(describe).sort((a, b) => a.rank - b.rank))

async function check(engine: Engine) {
  checking.value = engine.id
  await rune.checkEngine(engine)
  checking.value = ''
}
</script>

<template>
  <main class="tab-view">
    <header class="page-head">
      <div>
        <h1>Engines</h1>
        <p>Programs that run the models{{ rune.worker ? ` on ${host(rune.worker)}` : '' }}.</p>
      </div>
      <div class="tools">
        <button
          type="button"
          class="icon"
          aria-label="Refresh engines"
          title="Refresh engines"
          :disabled="!rune.ready"
          @click="rune.readEngines()">
          <Icon name="refresh" />
        </button>
      </div>
    </header>
    <FolderSetting v-if="worker" which="engines" />
    <p v-if="rune.engines.error && rows.length" class="warn mb-3" role="status">
      Could not read the engines again: {{ rune.engines.error }} Showing the last list.
    </p>
    <section v-if="rows.length" class="card table-card pt-2.5!" :class="{ stale: !rune.ready }">
      <table aria-label="Engines">
        <thead>
          <tr>
            <th scope="col">Engine</th>
            <th scope="col">Installed</th>
            <th scope="col" class="minor">Available</th>
            <th scope="col"><span class="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="{ engine, action, version, available, reason } in rows" :key="engine.id">
            <td role="rowheader">
              <i class="dot mr-2.5" :class="{ completed: engine.installed }"></i
              ><strong class="font-semibold">{{ engine.label }}</strong
              ><span v-if="engine.installed && !engine.managed" class="badge ml-2">External</span>
            </td>
            <td :class="{ dim: !engine.installed }">{{ version }}</td>
            <td class="dim minor">{{ available }}</td>
            <td class="whitespace-normal!">
              <div class="actions justify-end">
                <button
                  v-if="action"
                  type="button"
                  class="primary"
                  :disabled="!rune.ready || rune.busy"
                  @click="rune.changeEngine(engine)">
                  {{ action === 'update' ? 'Update' : 'Install' }}
                </button>
                <button
                  v-if="engine.release"
                  type="button"
                  :disabled="!rune.ready || checking === engine.id"
                  @click="check(engine)">
                  {{ checking === engine.id ? 'Checking…' : 'Check release' }}
                </button>
                <button
                  v-if="engine.remove"
                  type="button"
                  class="danger"
                  :disabled="!rune.ready || rune.busy"
                  @click="rune.uninstallEngine(engine)">
                  Uninstall
                </button>
                <span v-if="reason" class="dim text-right">{{ reason }}</span>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </section>
    <section v-else class="card" :class="rune.engines.error ? 'err' : 'dim'">
      <template v-if="!rune.worker">Choose a worker in the sidebar to see its engines.</template>
      <template v-else-if="rune.engines.error">{{ rune.engines.error }}</template>
      <template v-else-if="!rune.ready">Its engines appear here when the worker answers.</template>
      <template v-else>{{ rune.engines.loaded ? 'This worker reported no engines.' : 'Loading engines…' }}</template>
    </section>
  </main>
</template>
