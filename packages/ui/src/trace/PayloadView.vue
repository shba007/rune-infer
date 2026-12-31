<script setup lang="ts">
import { computed, ref } from 'vue'
import { boxes, type CapturedBody, media, readBody, responseText } from './view'

const {
  body,
  image,
  streamed,
  detection = false,
} = defineProps<{
  body: CapturedBody | null | undefined
  label: string
  image?: string
  /** The text a streamed body adds up to. */
  streamed?: string
  detection?: boolean
}>()
const value = computed(() => readBody(body))
const sources = computed(() => media(body, value.value))
const bounds = computed(() => (detection ? boxes(value.value) : []))
const text = computed(() => streamed || responseText(value.value))
const size = ref<{ width: number; height: number }>()
const expanded = ref(false)
const copied = ref('')
/** Longer text would stall the page. */
const SHOWN = 100_000

const formatted = computed(() => {
  if (value.value === undefined) return body?.data
  const shorten = (_: string, input: unknown) =>
    typeof input === 'string' && input.length > 300 && /^(?:data:|iVBOR|\/9j\/|UklGR)/.test(input)
      ? `[Inline media · ${input.length.toLocaleString()} characters]`
      : input
  return JSON.stringify(value.value, shorten, 2)
})

function measure(event: Event) {
  const { naturalWidth: width, naturalHeight: height } = event.target as HTMLImageElement
  size.value = { width, height }
}
async function copy() {
  try {
    await navigator.clipboard.writeText(body!.data)
    copied.value = body!.truncated ? 'Copied the truncated preview' : 'Copied'
  } catch {
    copied.value = 'Copy unavailable: select the text'
  }
}
</script>

<template>
  <section class="grid gap-3" :aria-label="label">
    <h2 class="font-semibold">{{ label }}</h2>
    <template v-if="body">
      <div class="dim flex flex-wrap gap-2 text-xs">
        <span>{{ body.media_type?.split(';')[0] || 'Content type unavailable' }}</span>
        <span>· {{ body.bytes.toLocaleString() }} bytes observed</span>
        <span v-if="body.truncated" class="text-(--warn)">· Preview truncated</span>
        <span v-if="!body.complete" class="text-(--warn)">· Body incomplete</span>
      </div>
      <div v-if="image && bounds.length" class="relative w-fit max-w-full overflow-hidden rounded-[9px]">
        <img class="max-h-[360px] max-w-full" :src="image" alt="Input with returned detections" @load="measure" />
        <template v-if="size">
          <div
            v-for="(box, index) in bounds"
            :key="index"
            class="found"
            :style="{
              left: `${(100 * box.x) / size.width}%`,
              top: `${(100 * box.y) / size.height}%`,
              width: `${(100 * box.width) / size.width}%`,
              height: `${(100 * box.height) / size.height}%`,
            }">
            <span :class="{ inside: box.y < 24 }">{{ box.label }}</span>
          </div>
        </template>
      </div>
      <template v-for="source in sources" :key="source">
        <img
          v-if="source.startsWith('data:image/')"
          class="max-h-80 max-w-full rounded-lg object-contain"
          :src="source"
          :alt="`${label} image`" />
        <audio
          v-else-if="source.startsWith('data:audio/')"
          class="w-full"
          :src="source"
          controls
          preload="none"></audio>
        <video v-else class="max-h-80 max-w-full rounded-lg" :src="source" controls preload="none"></video>
      </template>
      <p v-if="text" class="rounded-lg bg-(--base) p-3 break-words whitespace-pre-wrap">{{ text }}</p>
      <details v-if="body.encoding === 'utf8' && formatted" :open="!text && !sources.length && !bounds.length">
        <summary class="text-sm">{{ value === undefined ? 'Captured text' : 'Structured body' }}</summary>
        <div class="mt-2 flex flex-wrap items-center gap-2">
          <button type="button" class="control" @click="copy">Copy</button>
          <button type="button" class="control" :aria-pressed="expanded" @click="expanded = !expanded">
            {{ expanded ? 'Collapse' : 'Expand' }}
          </button>
          <span class="dim text-xs" role="status">{{ copied }}</span>
        </div>
        <pre
          class="mt-2 overflow-auto rounded-lg bg-(--base) p-3 text-xs break-all whitespace-pre-wrap"
          :class="{ 'max-h-80': !expanded }"
          >{{ formatted.slice(0, SHOWN) }}</pre>
        <p v-if="formatted.length > SHOWN" class="dim text-xs">
          The first {{ SHOWN.toLocaleString() }} characters are shown. Copy takes the whole body.
        </p>
      </details>
      <p v-else-if="body.bytes === 0" class="dim text-sm">No body bytes captured.</p>
      <p v-else-if="!sources.length" class="dim text-sm">The body contains binary data.</p>
    </template>
    <p v-else class="dim text-sm">No captured body available.</p>
  </section>
</template>

<style scoped>
.found {
  position: absolute;
  border: 2px solid var(--accent-text);
  pointer-events: none;
}
.found span {
  position: absolute;
  bottom: 100%;
  left: -2px;
  max-width: 200px;
  padding: 1px 3px;
  font-size: calc(12px + 1pt);
  white-space: nowrap;
  color: var(--base);
  background: var(--accent-text);
}
.found span.inside {
  top: 0;
  bottom: auto;
}
</style>
