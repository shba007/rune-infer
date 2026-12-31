<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from 'vue'
import { useDashboard } from '../dashboard'
import { bytes, host, plural, shownPath } from '../format'
import type { StorageEntry } from '../types'
import Choice from './Choice.vue'

const rune = useDashboard()
const storage = computed(() => rune.storage)
const path = ref<string[]>([])
const idle = ref(false)
const table = useTemplateRef('table')
const up = useTemplateRef('up')
watch(
  () => rune.worker,
  () => (path.value = [])
)

const filesIn = (entry: StorageEntry): StorageEntry[] =>
  entry.children.length ? entry.children.flatMap(filesIn) : entry.usage ? [entry] : []
const isSpare = ({ usage }: StorageEntry) => usage === 'unused' || usage === 'unfinished'
const sum = (entries: StorageEntry[]) => entries.reduce((total, entry) => total + entry.bytes, 0)

/** The highest folders and files that hold nothing a model needs, each with its whole path. */
const unneeded = (entries: StorageEntry[], above = ''): StorageEntry[] =>
  entries
    .flatMap((entry) => {
      const inside = filesIn(entry)
      if (!inside.some(isSpare) || !entry.bytes) return []
      const label = above + entry.label
      return inside.every(isSpare) ? [{ ...entry, label }] : unneeded(entry.children, `${label}/`)
    })
    .sort((a, b) => b.bytes - a.bytes)

// Entries move between scans, so a folder is found by its name and not its place.
const level = computed(() => {
  let { entries } = storage.value
  const at: string[] = []
  for (const label of path.value) {
    const next = entries.find((entry) => entry.label === label && entry.children.length)
    if (!next) break
    at.push(label)
    entries = next.children
  }
  return { entries, at }
})
/** Older workers list files without saying what they are for. */
const judged = computed(() => storage.value.entries.some((entry) => filesIn(entry).length))
const free = computed(() => unneeded(storage.value.entries))
const removable = computed(() => free.value.some((entry) => entry.removable))
const onlyIdle = computed(() => idle.value && judged.value)

function purpose(entry: StorageEntry) {
  const inside = filesIn(entry)
  if (!inside.length) return undefined
  if (inside.every(({ usage }) => usage === 'unfinished')) return { tone: 'warn', text: 'Unfinished download' }
  if (inside.every(isSpare)) return { tone: 'warn', text: 'Not used' }
  const modelsOf = (files: StorageEntry[]) => [...new Set(files.flatMap(({ models }) => models ?? []))]
  const names = (models: string[]) => (models.length > 2 ? `${models.length} models` : models.join(' and '))
  const used = modelsOf(inside.filter(({ usage }) => usage === 'used'))
  const shared = used.length > 1 && !entry.children.length
  const text = used.length ? `${shared ? 'Shared' : 'Used'} by ${names(used)}` : `Next to ${names(modelsOf(inside))}`
  const rest = sum(inside.filter(isSpare))
  return { tone: 'dim', text: rest ? `${text}, ${bytes(rest)} not used` : text }
}
const rows = computed(() => {
  const entries = onlyIdle.value ? free.value : level.value.entries
  const total = sum(entries)
  return entries.map((entry) => ({
    entry,
    use: purpose(entry),
    share: total ? (entry.bytes * 100) / total : 0,
    folder: entry.children.length > 0 && !idle.value,
  }))
})

function remove(entry: StorageEntry) {
  const inside = filesIn(entry)
  const why = [
    inside.every(({ usage }) => usage === 'unfinished')
      ? 'The download never finished.'
      : 'No model in the catalog of this worker uses it.',
    inside.some(({ linked }) => linked) && 'Part of it has a second name elsewhere, which keeps its space in use.',
  ]
  rune.deleteFiles(entry, inside.length, why.filter(Boolean).join(' '))
}

async function enter(label: string) {
  path.value = [...level.value.at, label]
  await nextTick()
  up.value?.focus()
}
/** Goes up one folder, with the keyboard back on the folder it leaves. */
async function leave() {
  const left = level.value.at.at(-1)
  path.value = level.value.at.slice(0, -1)
  await nextTick()
  for (const button of table.value?.querySelectorAll('button') ?? []) {
    if (button.dataset.folder === left) button.focus()
  }
}

const summary = computed(() => {
  const { entries, error, loaded, skipped } = storage.value
  if (!entries.length) return error ? 'Could not be read' : loaded ? 'None' : 'Reading the disk…'
  const parts = [
    `${bytes(sum(entries))} in ${plural(entries.length, 'item')}`,
    free.value.length && `${bytes(sum(free.value))} not used by any model`,
    skipped && `${skipped} could not be read`,
  ]
  return parts.filter(Boolean).join(' · ')
})
</script>

<template>
  <p class="dim mb-3">{{ summary }}</p>
  <div v-if="judged" class="tools my-3">
    <Choice
      v-model="idle"
      label="Files"
      :options="[
        { value: false, name: 'All files' },
        { value: true, name: 'Not used' },
      ]" />
  </div>
  <p v-if="storage.error && storage.entries.length" class="warn mb-3" role="status">
    Could not scan again: {{ storage.error }} Showing the last list.
  </p>
  <p v-if="onlyIdle && rows.length" class="dim mb-3 max-w-[110ch]">
    No model in the catalog of this worker names these files. Files beside a model stay out of this list, because an
    engine may open them.{{
      removable ? '' : ' This worker cannot write to its model folder, so delete them on the machine itself.'
    }}
  </p>
  <section v-if="rows.length" class="card table-card pt-2.5! pb-3!" :class="{ stale: !rune.ready }">
    <div v-if="!idle && level.at.length" class="table-title flex min-h-9 items-center gap-3">
      <button ref="up" type="button" @click="leave">‹ Back</button>
      <span class="mono dim break-all">{{ level.at.join(' / ') }}</span>
    </div>
    <table ref="table" aria-label="Files the models use on disk">
      <thead>
        <tr>
          <th scope="col">Name</th>
          <th scope="col" class="minor">Share</th>
          <th scope="col" class="end">Size</th>
          <th v-if="removable" scope="col"><span class="sr-only">Actions</span></th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="{ entry, use, share, folder } in rows" :key="entry.path ?? entry.label">
          <td class="whitespace-normal!" role="rowheader">
            <button
              v-if="folder"
              type="button"
              class="link text-start break-all text-(--text)"
              :data-folder="entry.label"
              @click="enter(entry.label)">
              {{ entry.label }} ›
            </button>
            <span v-else class="break-all">{{ entry.label }}</span>
            <small v-if="use" class="mt-0.5 block text-[12px]" :class="use.tone">
              {{ use.text }}{{ entry.linked ? '. Has a second name, counted once' : '' }}
            </small>
          </td>
          <td class="minor w-[28%]">
            <div class="track"><i :style="{ width: `${share}%`, background: 'var(--warn)' }"></i></div>
          </td>
          <td class="end sm:w-[110px]">{{ bytes(entry.bytes) }}</td>
          <td v-if="removable" class="end w-[1%]">
            <button
              v-if="entry.removable && entry.bytes"
              type="button"
              class="danger"
              :disabled="!rune.ready || rune.busy"
              :aria-label="`Delete ${entry.label}`"
              :title="rune.busy ? 'Wait for the running transfer to finish' : shownPath(entry.path ?? '')"
              @click="remove(entry)">
              Delete
            </button>
          </td>
        </tr>
      </tbody>
    </table>
  </section>
  <section v-else class="card" :class="storage.error ? 'err' : 'dim'">
    <template v-if="!rune.worker">Choose a worker in the sidebar to see its files.</template>
    <template v-else-if="storage.error">{{ storage.error }}</template>
    <template v-else-if="onlyIdle">Every file on {{ host(rune.worker) }} belongs to a model.</template>
    <template v-else-if="storage.loaded">No model files on this worker.</template>
    <template v-else-if="!rune.ready">Its files appear here when the worker answers.</template>
    <template v-else>Reading the disk…</template>
  </section>
</template>
