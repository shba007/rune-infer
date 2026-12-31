<script setup lang="ts">
import { computed } from 'vue'
import { fixed, number } from '../format'
import type { CatalogModel, RequestRecord } from '../types'

const { requests, models } = defineProps<{ requests: RequestRecord[]; models: CatalogModel[] }>()

/** How the newest measured request filled its model's context window. */
const context = computed(() => {
  const sizes = new Map(models.map((model) => [model.id, model.context_tokens]))
  const row = requests.find(({ model, prompt_tokens }) => model && prompt_tokens && sizes.get(model))
  if (!row) return undefined
  const size = sizes.get(row.model!)!
  const prompt = row.prompt_tokens!
  const cached = Math.min(row.cached_tokens ?? 0, prompt)
  const filled = [
    { name: 'Cached prompt', tokens: cached, color: 'var(--info)' },
    { name: 'New prompt', tokens: prompt - cached, color: 'var(--good)' },
    { name: 'Output', tokens: row.completion_tokens ?? 0, color: 'var(--warn)' },
  ]
  let used = 0
  const parts = filled.map((part) => {
    const start = (used / size) * 100
    used += part.tokens
    return { ...part, start, length: Math.min(100 - start, (part.tokens / size) * 100) }
  })
  return { model: row.model, size, parts, share: (used * 100) / size, free: Math.max(0, size - used) }
})
</script>

<template>
  <section class="card">
    <h2>Context window</h2>
    <template v-if="context">
      <p class="dim text-[12px] break-all">{{ context.model }}</p>
      <div class="flex flex-wrap items-center gap-x-6 min-[1100px]:block">
        <div class="donut min-[1100px]:mx-auto">
          <svg viewBox="0 0 36 36" class="h-full w-full -rotate-90" aria-hidden="true">
            <circle cx="18" cy="18" r="15.500" fill="none" stroke="rgba(255,255,255,.07)" stroke-width="3.600" />
            <circle
              v-for="part in context.parts.filter(({ length }) => length > 0)"
              :key="part.name"
              cx="18"
              cy="18"
              r="15.500"
              fill="none"
              :stroke="part.color"
              stroke-width="3.600"
              pathLength="100"
              :stroke-dasharray="`${part.length} 100`"
              :stroke-dashoffset="-part.start" />
          </svg>
          <div>
            <strong>{{ fixed(context.share, '%', context.share < 10 ? 1 : 0) }}</strong>of {{ number(context.size) }}
          </div>
        </div>
        <dl class="keys min-w-[170px] flex-1">
          <div v-for="part in context.parts" :key="part.name">
            <dt><i class="square" :style="{ background: part.color }"></i>{{ part.name }}</dt>
            <dd>{{ number(part.tokens) }}</dd>
          </div>
          <div>
            <dt><i class="square bg-[#555]"></i>Free</dt>
            <dd>{{ number(context.free) }}</dd>
          </div>
        </dl>
      </div>
    </template>
    <p v-else class="dim mt-2 text-[12px]">Fills in after a request that reports its tokens.</p>
  </section>
</template>
