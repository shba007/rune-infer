<script setup lang="ts">
import { computed, onActivated, onBeforeUnmount, onDeactivated, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useActive } from '../active'
import { useClient } from '../client'
import Icon from '../components/Icon.vue'
import ModelFiles from '../components/ModelFiles.vue'
import ModelInspector from '../components/ModelInspector.vue'
import ModelLogo from '../components/ModelLogo.vue'
import FolderSetting from '../components/FolderSetting.vue'
import { useDashboard } from '../dashboard'
import { bytes, compact } from '../format'
import { benchmark, engineOf, type Kind, measured, order, points, sizes, standing } from '../models'
import type { CatalogModel, StorageEntry } from '../types'

const rune = useDashboard()
const client = useClient()
const route = useRoute()
const router = useRouter()
const active = useActive()

type Column = 'name' | 'does' | 'engine' | 'size' | 'disk' | 'score' | 'by' | 'status'
/** `falls` marks a column that starts with its largest value. */
const columns: Record<'models' | 'scores', { id: Column; name: string; hide?: 'minor' | 'extra'; falls?: boolean }[]> =
  {
    models: [
      { id: 'name', name: 'Model' },
      { id: 'does', name: 'Good at', hide: 'minor' },
      { id: 'engine', name: 'Runs on', hide: 'extra' },
      { id: 'size', name: 'Size', hide: 'minor', falls: true },
      { id: 'disk', name: 'On disk', hide: 'extra', falls: true },
      { id: 'status', name: 'Status' },
    ],
    scores: [
      { id: 'name', name: 'Model' },
      { id: 'score', name: 'Score', falls: true },
      { id: 'by', name: 'Measured by', hide: 'minor' },
      { id: 'size', name: 'Size', hide: 'minor', falls: true },
      { id: 'status', name: 'Status' },
    ],
  }
const filters: { id: string; name: string; kinds: Kind[] }[] = [
  { id: 'all', name: 'All supported', kinds: order.filter((kind) => kind !== 'unsupported') },
  { id: 'loaded', name: 'Loaded', kinds: ['loaded'] },
  { id: 'installed', name: 'Installed', kinds: ['loaded', 'installed', 'broken'] },
  { id: 'update', name: 'Update available', kinds: order },
  { id: 'broken', name: 'Needs attention', kinds: ['broken'] },
  { id: 'cloud', name: 'Cloud', kinds: ['cloud'] },
  { id: 'away', name: 'Elsewhere or offline', kinds: ['away'] },
  { id: 'available', name: 'Not installed', kinds: ['available'] },
  { id: 'unsupported', name: 'Unsupported', kinds: ['unsupported'] },
]

const show = ref<'models' | 'scores'>('models')
const browsing = ref(false)
const search = ref('')
const status = ref('all')
const ability = ref('')
const size = ref('')
const wantedBenchmark = ref('')
// Each view keeps its own order. Scores start with the best.
const sorts = ref<Record<'models' | 'scores', { by: Column; reversed: boolean }>>({
  models: { by: 'status', reversed: false },
  scores: { by: 'score', reversed: false },
})
const sort = computed(() => sorts.value[show.value])

const models = computed(() => rune.data?.models ?? [])

/** What each model keeps on the disk of the chosen worker. A shared file counts for each. */
const kept = computed(() => {
  const found = new Map<string, { name: string; bytes: number; shared: boolean }[]>()
  const walk = (entry: StorageEntry) => {
    entry.children.forEach(walk)
    if (entry.usage !== 'used') return
    const ids = entry.models ?? []
    const file = { name: entry.label.split('/').at(-1)!, bytes: entry.bytes, shared: ids.length > 1 }
    for (const id of ids) found.set(id, [...(found.get(id) ?? []), file])
  }
  rune.storage.entries.forEach(walk)
  return found
})
const disk = ({ id }: CatalogModel) => kept.value.get(id)?.reduce((sum, file) => sum + file.bytes, 0) ?? null

const standings = computed(
  () => new Map(models.value.map((m) => [m.id, standing(m, { ...rune, change: rune.changeOf(m.id) })]))
)
const kindOf = ({ id }: CatalogModel) => standings.value.get(id)!.kind
/** Also a model that is held back because its file is not the one the registry lists. */
const updatable = (m: CatalogModel) => !!m.candidate?.update
const passes = (m: CatalogModel, { id, kinds }: (typeof filters)[number]) =>
  id === 'update' ? updatable(m) : kinds.includes(kindOf(m))
const abilities = computed(() => [...new Set(models.value.flatMap((m) => m.abilities))].sort())

/** Every benchmark with a score, the most used first. */
const benchmarks = computed(() => {
  const found = new Map<string, number>()
  for (const { scores } of models.value) {
    for (const score of scores) found.set(benchmark(score), (found.get(benchmark(score)) ?? 0) + 1)
  }
  return [...found].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
})
const ranked = computed(() => {
  const names = benchmarks.value.map(([name]) => name)
  return names.includes(wantedBenchmark.value) ? wantedBenchmark.value : (names[0] ?? '')
})
const scoreOf = (m: CatalogModel) => m.scores.find((score) => benchmark(score) === ranked.value)

// Everything the filters leave, before the status filter, so the page can say what it hides.
const matching = computed(() => {
  const term = search.value.trim().toLowerCase()
  const tier = sizes.find(({ id }) => id === size.value)
  return models.value.filter(
    (m) =>
      (!term || `${m.id} ${m.name}`.toLowerCase().includes(term)) &&
      (!ability.value || m.abilities.includes(ability.value)) &&
      (!tier || (m.params !== null && m.params > tier.over && m.params <= tier.to)) &&
      (show.value === 'models' || !!scoreOf(m))
  )
})
const statuses = computed(() =>
  filters
    .map((filter) => ({ ...filter, count: matching.value.filter((m) => passes(m, filter)).length }))
    .filter(({ id, count }) => count || id === 'all' || id === status.value)
)

const compare = computed(() => {
  const { by, reversed } = sort.value
  const turn = reversed ? -1 : 1
  // A model without the value goes last, whichever way the column runs.
  const text = (a?: string | null, b?: string | null) =>
    !a || !b ? Number(!a) - Number(!b) : a.localeCompare(b) * turn
  const largest = (a?: number | null, b?: number | null) =>
    a == null || b == null ? Number(a == null) - Number(b == null) : (b - a) * turn
  const orders: Record<Column, (a: CatalogModel, b: CatalogModel) => number> = {
    name: (a, b) => text(a.name, b.name),
    does: (a, b) => text(a.abilities[0], b.abilities[0]),
    engine: (a, b) => text(engineOf(a), engineOf(b)),
    size: (a, b) => largest(a.params, b.params),
    disk: (a, b) => largest(disk(a), disk(b)),
    by: (a, b) => text(scoreOf(a)?.measured_by, scoreOf(b)?.measured_by),
    score: (a, b) => {
      const [x, y] = [scoreOf(a), scoreOf(b)]
      return x?.higher_is_better === false ? -largest(x.score, y?.score) : largest(x?.score, y?.score)
    },
    status: (a, b) => (order.indexOf(kindOf(a)) - order.indexOf(kindOf(b))) * turn,
  }
  return orders[by]
})
const rows = computed(() => {
  const filter = filters.find(({ id }) => id === status.value)!
  return matching.value
    .filter((m) => passes(m, filter))
    .sort((a, b) => compare.value(a, b) || a.name.localeCompare(b.name))
})
const hidden = computed(() =>
  status.value === 'all' ? matching.value.filter((m) => kindOf(m) === 'unsupported').length : 0
)
const usable = computed(() => models.value.filter((m) => ['loaded', 'installed', 'cloud'].includes(kindOf(m))).length)
const stale = (m: CatalogModel) => !!rune.readError || (!!rune.data?.server.worker_error && m.locality !== 'cloud')

const heads = computed(() =>
  columns[show.value].map((column) => {
    const on = sort.value.by === column.id
    const rising = !!column.falls === sort.value.reversed
    return {
      ...column,
      on,
      arrow: on ? (rising ? '↑' : '↓') : '',
      sorted: on ? (rising ? ('ascending' as const) : ('descending' as const)) : undefined,
    }
  })
)
function sortBy(by: Column) {
  sorts.value[show.value] = { by, reversed: sort.value.by === by && !sort.value.reversed }
}
function clear() {
  search.value = ability.value = size.value = ''
  status.value = 'all'
}

// On a narrow screen the details are a page of their own, and Back returns to the same place in the list.
const media = matchMedia('(max-width: 1099px)')
const narrow = ref(media.matches)
const resized = () => void (narrow.value = media.matches)
media.addEventListener('change', resized)
onBeforeUnmount(() => media.removeEventListener('change', resized))

const at = (id?: string) => ({ name: 'models', params: { id } })
// The address changes before the page is put away, and it must not choose a model then.
const here = computed(() => active.value && route.name === 'models')
/** The model named in the address. */
const item = computed(() => (here.value && String(route.params.id ?? '')) || undefined)
/** It stays chosen while another page is open, and while filters hide it. */
const remembered = ref<string>()
watch(item, (id) => id && (remembered.value = id), { immediate: true })
const wanted = computed(() => item.value ?? (narrow.value ? undefined : remembered.value))
const selected = computed(() =>
  wanted.value ? models.value.find(({ id }) => id === wanted.value) : narrow.value ? undefined : rows.value[0]
)
watch(
  () => here.value && !item.value && !narrow.value && !browsing.value && selected.value?.id,
  (id) => id && router.replace(at(id)),
  { immediate: true }
)

/** A link to a model leaves the files. */
const filing = computed(() => browsing.value && !item.value)
const alone = computed(() => narrow.value && !!item.value)
let left = 0
watch(alone, (now) => active.value && scrollTo(0, now ? 0 : left), { flush: 'post' })

function open(event: MouseEvent, id: string) {
  // A new browser tab is the browser's business.
  if (event.ctrlKey || event.metaKey || event.shiftKey) return
  event.preventDefault()
  // Letting go after selecting text in this row is not a click on it.
  const text = getSelection()
  if (text?.toString() && (event.currentTarget as Element).contains(text.anchorNode)) return
  left = scrollY
  void router.push(at(id))
}
function back() {
  if (history.state?.back === router.resolve(at()).href) router.back()
  else void router.replace(at())
}
function browse(view: 'models' | 'scores' | 'files') {
  browsing.value = view === 'files'
  if (view === 'files') void router.push(at())
  else show.value = view
}

onActivated(() => {
  rune.wants.storage = true
  void rune.readStorage()
})
onDeactivated(() => void (rune.wants.storage = false))
</script>

<template>
  <main class="tab-view">
    <header class="page-head">
      <button v-if="alone" type="button" @click="back">‹ Models</button>
      <template v-else>
        <div>
          <h1>Models</h1>
          <p v-if="rune.data">
            {{ usable }} ready to use · {{ rows.length }} shown<template v-if="hidden">
              ·
              <button type="button" class="link underline" @click="status = 'unsupported'">
                {{ hidden }} unsupported hidden
              </button></template
            ><template v-if="rune.lastRead && models.some(stale)"> · last read {{ rune.lastRead }}</template>
          </p>
          <p v-else>Everything this {{ client.kind }} can run</p>
        </div>
        <div class="tools">
          <div class="seg" role="group" aria-label="View">
            <button type="button" :aria-pressed="!filing && show === 'models'" @click="browse('models')">Models</button>
            <button type="button" :aria-pressed="!filing && show === 'scores'" @click="browse('scores')">
              Benchmarks
            </button>
            <button type="button" :aria-pressed="filing" @click="browse('files')">Files</button>
          </div>
          <button
            type="button"
            class="icon"
            aria-label="Refresh models"
            title="Refresh models"
            @click="rune.refreshAll()">
            <Icon name="refresh" />
          </button>
        </div>
      </template>
    </header>
    <FolderSetting v-if="client.kind === 'worker'" which="models" />

    <div v-show="!filing" class="catalog">
      <section v-show="!alone" class="card table-card pt-3.5!">
        <div class="tools model-filters px-4 pb-2.5">
          <input v-model="search" type="search" placeholder="Search models" aria-label="Search models" />
          <select
            v-if="show === 'scores'"
            aria-label="Benchmark"
            class="max-w-[260px]"
            :value="ranked"
            @change="wantedBenchmark = ($event.target as HTMLSelectElement).value">
            <option v-for="[name, count] in benchmarks" :key="name" :value="name">{{ name }} ({{ count }})</option>
          </select>
          <select v-model="status" aria-label="Status">
            <option v-for="{ id, name, count } in statuses" :key="id" :value="id">{{ name }} ({{ count }})</option>
          </select>
          <select v-model="ability" aria-label="Good at">
            <option value="">Good at anything</option>
            <option v-for="name in abilities" :key="name" :value="name">{{ name }}</option>
          </select>
          <select v-model="size" aria-label="Size">
            <option value="">Any size</option>
            <option v-for="{ id, name } in sizes" :key="id" :value="id">{{ name }}</option>
          </select>
        </div>
        <table :aria-label="show === 'models' ? 'Models' : `Models by ${ranked}`">
          <thead>
            <tr>
              <th v-for="head in heads" :key="head.id" scope="col" :class="head.hide" :aria-sort="head.sorted">
                <button type="button" class="sort" :class="{ on: head.on }" @click="sortBy(head.id)">
                  {{ head.name }}<span aria-hidden="true">{{ head.arrow }}</span>
                </button>
              </th>
            </tr>
          </thead>
          <tbody>
            <!-- The link inside does the same for the keyboard. -->
            <tr
              v-for="m in rows"
              :key="m.id"
              class="open"
              :class="{ selected: m.id === selected?.id, stale: stale(m) }"
              @click="open($event, m.id)">
              <td role="rowheader">
                <div class="name">
                  <ModelLogo :model="m.id" />
                  <div>
                    <a
                      :href="router.resolve(at(m.id)).href"
                      :aria-current="m.id === selected?.id ? 'true' : undefined"
                      draggable="false"
                      ><strong>{{ m.name }}</strong></a
                    >
                    <small v-if="m.name !== m.id">{{ m.id }}</small>
                  </div>
                </div>
              </td>
              <template v-if="show === 'models'">
                <td class="minor">
                  <div class="pill-row">
                    <span v-for="name in m.abilities.slice(0, 3)" :key="name" class="badge">{{ name }}</span>
                    <span v-if="m.abilities.length > 3" class="badge">+{{ m.abilities.length - 3 }}</span>
                    <span v-if="!m.abilities.length" class="dim">—</span>
                  </div>
                </td>
                <td class="dim extra">{{ engineOf(m) || '—' }}</td>
              </template>
              <template v-else>
                <td class="tabular-nums">{{ points(scoreOf(m)!) }}</td>
                <td class="dim minor">{{ measured(scoreOf(m)!) }}</td>
              </template>
              <td class="dim minor">{{ m.params === null ? '—' : compact(m.params) }}</td>
              <td v-if="show === 'models'" class="dim extra">{{ bytes(disk(m)) }}</td>
              <td :class="standings.get(m.id)!.cls">
                <span class="flex items-baseline gap-2">
                  <i class="dot shrink-0" :class="standings.get(m.id)!.tone"></i>
                  {{ standings.get(m.id)!.text
                  }}{{ stale(m) && standings.get(m.id)!.text !== 'Worker offline' ? ', unconfirmed' : '' }}
                </span>
                <small v-if="updatable(m)" class="warn">Update available</small>
              </td>
            </tr>
            <tr v-if="!rows.length">
              <td colspan="6" class="dim whitespace-normal!">
                <template v-if="!models.length">
                  {{ rune.data?.server.worker_error || (rune.data ? 'No models here.' : 'Reading the models…') }}
                </template>
                <template v-else-if="hidden">
                  Only unsupported models match.
                  <button type="button" class="link underline" @click="status = 'unsupported'">
                    Show {{ hidden }}
                  </button>
                </template>
                <template v-else>
                  No model matches these filters.
                  <button type="button" class="link underline" @click="clear">Clear filters</button>
                </template>
              </td>
            </tr>
          </tbody>
        </table>
      </section>

      <aside v-show="!narrow || alone" class="card inspector" aria-label="Chosen model">
        <ModelInspector
          v-if="selected"
          :model="selected"
          :standing="standings.get(selected.id)!"
          :files="kept.get(selected.id) ?? []" />
        <p v-else-if="wanted && models.length">
          <strong class="font-semibold break-all">{{ wanted }}</strong> is not on this {{ client.kind }}.
        </p>
        <p v-else class="dim">
          {{ models.length ? 'Choose a model to see its details.' : 'The chosen model appears here.' }}
        </p>
      </aside>
    </div>
    <ModelFiles v-if="filing" />
  </main>
</template>
