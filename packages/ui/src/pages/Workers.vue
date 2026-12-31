<script setup lang="ts">
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import WorkerModel from '../components/WorkerModel.vue'
import { useDashboard } from '../dashboard'
import { ago, bytes, host } from '../format'

const rune = useDashboard()
const router = useRouter()

const places: Record<string, string> = { local: 'Local', lan: 'LAN', remote: 'Remote' }
const workers = computed(() =>
  (rune.data?.workers ?? []).map((worker) => {
    const { capacity, warm_model_ids: warm, loading_model_ids: loading } = worker
    const active = [...new Set([...warm, ...loading])]
    const total = capacity?.vram_total_bytes
    const used = capacity?.vram_used_bytes ?? 0
    const count = capacity?.loaded_count ?? warm.length
    const limit = capacity?.max_loaded_models
    return {
      ...worker,
      active,
      others: worker.model_ids.filter((id) => !active.includes(id)).sort(),
      memory: total ? { text: `${bytes(used)} / ${bytes(total)}`, share: Math.min(100, (used * 100) / total) } : null,
      loaded: `${count}${limit ? ` of ${limit}` : ''}`,
      full: !!limit && count >= limit,
    }
  })
)

function show(url: string) {
  rune.chooseWorker(url)
  void router.push({ name: 'overview' })
}
</script>

<template>
  <main class="tab-view">
    <header class="page-head">
      <div>
        <h1>Workers</h1>
        <p>Machines that run models for this master.</p>
      </div>
    </header>
    <div class="workers">
      <section
        v-for="worker in workers"
        :key="worker.url"
        class="card worker-card"
        :class="{ focused: worker.url === rune.worker }"
        :aria-label="host(worker.url)">
        <div class="flex items-center justify-between gap-2">
          <h2 class="break-all">{{ host(worker.url) }}</h2>
          <span class="badge">{{ places[worker.locality] ?? worker.locality }}</span>
        </div>
        <p :class="{ err: !worker.online }">
          <i class="dot mr-2" :class="worker.online ? 'completed' : 'failed'"></i
          >{{ worker.online ? 'Online' : `Offline, last contact ${ago(worker.silent_ms)} ago` }}
        </p>
        <template v-if="worker.online">
          <dl class="facts">
            <div>
              <dt>Running requests</dt>
              <dd>{{ worker.active_requests }}</dd>
            </div>
            <div v-if="worker.memory">
              <dt>VRAM</dt>
              <dd>{{ worker.memory.text }}</dd>
            </div>
          </dl>
          <div v-if="worker.memory" class="track">
            <i :style="{ width: `${worker.memory.share}%`, background: 'var(--pink)' }"></i>
          </div>
          <div>
            <h3>Loaded <span class="dim">{{ worker.loaded }}</span></h3>
            <ul class="model-rows">
              <WorkerModel
                v-for="id in worker.active"
                :id="id"
                :key="id"
                :worker="worker.url"
                :loaded="worker.warm_model_ids.includes(id)"
                :loading="worker.loading_model_ids.includes(id)" />
              <li v-if="!worker.active.length" class="dim">No model is in memory. One loads with its first request.</li>
            </ul>
          </div>
          <details v-if="worker.others.length">
            <summary>Ready to load <span class="dim">{{ worker.others.length }}</span></summary>
            <p v-if="worker.full" class="dim mt-2">Loading one unloads the model that was idle longest.</p>
            <ul class="model-rows max-h-[360px] overflow-y-auto">
              <WorkerModel v-for="id in worker.others" :id="id" :key="id" :worker="worker.url" />
            </ul>
          </details>
        </template>
        <p v-else class="dim">
          Requests go to other workers or the cloud until it returns. Check that the worker is running and can reach
          this master.
        </p>
        <div>
          <span v-if="worker.url === rune.worker" class="dim">Shown in this dashboard</span>
          <button v-else type="button" @click="show(worker.url)">Show this worker</button>
        </div>
      </section>
      <div v-if="!workers.length" class="card dim">
        {{ rune.data ? 'No worker has registered with this master yet.' : 'Connecting…' }}
      </div>
    </div>
  </main>
</template>
