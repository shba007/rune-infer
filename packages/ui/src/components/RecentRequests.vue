<script setup lang="ts">
import { RouterLink, useRouter } from 'vue-router'
import { clock, duration, fixed, number } from '../format'
import { briefOutcome } from '../requests'
import type { RequestRecord } from '../types'

defineProps<{ requests: RequestRecord[] }>()
const router = useRouter()
const at = ({ id }: RequestRecord) => ({ name: 'api', params: { id } })

function open(event: MouseEvent, row: RequestRecord) {
  if (!(event.target as Element).closest('a')) void router.push(at(row))
}
</script>

<template>
  <section class="card table-card">
    <div class="table-title mb-1.5 flex items-center justify-between gap-3">
      <h2>Recent requests</h2>
      <button type="button" class="link" @click="router.push({ name: 'api' })">Open API activity ›</button>
    </div>
    <table v-if="requests.length" aria-label="Recent requests">
      <thead>
        <tr>
          <th scope="col">Time</th>
          <th scope="col">Request</th>
          <th scope="col" class="end minor">Prompt</th>
          <th scope="col" class="end extra">Cached</th>
          <th scope="col" class="end minor">Output</th>
          <th scope="col" class="end minor">Tok/s</th>
          <th scope="col" class="end extra">First token</th>
          <th scope="col" class="end">Duration</th>
        </tr>
      </thead>
      <tbody>
        <!-- The link inside does the same for the keyboard. -->
        <tr v-for="row in requests" :key="row.id" class="open" @click="open($event, row)">
          <td class="dim">{{ clock(row) }}</td>
          <td role="rowheader" class="w-full max-w-0">
            <RouterLink :to="at(row)" draggable="false">
              <i class="dot mr-2" :class="briefOutcome(row).tone"></i>{{ briefOutcome(row).label }}
              <span class="mono dim block truncate text-[12px]">{{ row.model || row.endpoint }}</span>
            </RouterLink>
          </td>
          <td class="end minor">{{ number(row.prompt_tokens || null) }}</td>
          <td class="end extra">{{ number(row.cached_tokens) }}</td>
          <td class="end minor">{{ number(row.completion_tokens || null) }}</td>
          <td class="end minor">{{ fixed(row.tokens_per_second, '', 1) }}</td>
          <td class="end extra">{{ duration(row.first_token_ms) }}</td>
          <td class="end">{{ row.phase === 'in_flight' ? '…' : duration(row.latency_ms) }}</td>
        </tr>
      </tbody>
    </table>
    <p v-else class="dim px-5 pb-3 text-[12px]">No requests yet. Point an OpenAI or Anthropic client at this master.</p>
  </section>
</template>
