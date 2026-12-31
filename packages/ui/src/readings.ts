// The live hardware readings of the shown worker, and the speed at which the master's models write.
import { computed, onBeforeUnmount, ref, type Ref, shallowRef, watch } from 'vue'
import { useInterval } from './active'
import { useClient } from './client'
import type { Point } from './components/TimeChart.vue'
import { messageOf } from './format'
import type { MonitorReply, Resources, Sample } from './types'

const KEEP = 15 * 60_000

/** The next round number above a value, for the top of a chart. */
export function ceiling(value: number): number {
  const unit = 10 ** Math.floor(Math.log10(value || 1))
  return [1, 1.5, 2, 3, 5, 7.5, 10].map((step) => step * unit).find((step) => step >= value)!
}

export function useReadings(worker: () => string | null, reading: Readonly<Ref<boolean>>, minutes: Ref<number>) {
  const client = useClient()
  const now = ref(Date.now())
  const output = shallowRef<[second: number, tokens: number][]>([])
  const resources = shallowRef<Resources | null>(null)
  const samples = shallowRef<Sample[]>([])
  const problem = ref('')

  let controller: AbortController | undefined
  async function read() {
    if (controller || !reading.value || document.hidden) return
    const current = (controller = new AbortController())
    try {
      const query = new URLSearchParams({ after: String(samples.value.at(-1)?.at ?? 0) })
      const url = worker()
      if (url) query.set('worker', url)
      const { signal } = current
      const reply = await client.call<MonitorReply>(`/v1/dashboard/monitor?${query}`, { signal })
      now.value = reply.now
      output.value = reply.output
      problem.value = reply.error ?? ''
      if (reply.resources) {
        resources.value = reply.resources
        samples.value = [...samples.value, ...reply.resources.samples].filter(({ at }) => at > now.value - KEEP)
      }
    } catch (error) {
      if (!current.signal.aborted) problem.value = messageOf(error)
    } finally {
      if (controller === current) controller = undefined
    }
  }
  useInterval(read, 2000)
  onBeforeUnmount(() => controller?.abort())
  // Another worker is another machine, so its history starts afresh.
  watch(worker, () => {
    controller?.abort()
    controller = undefined
    samples.value = []
    resources.value = null
  })
  watch([worker, reading], () => void read(), { immediate: true })

  const from = computed(() => now.value - minutes.value * 60_000)
  const inRange = computed(() => samples.value.filter(({ at }) => at >= from.value))
  const line = (value: (sample: Sample) => number | null | undefined) =>
    inRange.value.flatMap((sample): Point[] => {
      const at = value(sample)
      return at == null ? [] : [[sample.at, at]]
    })

  /** Tokens written in each slice of the range. */
  const speed = computed(() => {
    const slice = minutes.value === 1 ? 2 : minutes.value === 5 ? 4 : 12
    const align = (ms: number) => Math.floor(ms / 1000 / slice) * slice
    const sums = new Map<number, number>()
    for (const [second, tokens] of output.value) {
      const at = align(second * 1000)
      sums.set(at, (sums.get(at) ?? 0) + tokens)
    }
    const points: Point[] = []
    for (let at = align(from.value); at < align(now.value); at += slice) {
      points.push([(at + slice / 2) * 1000, (sums.get(at) ?? 0) / slice])
    }
    const written = output.value.some(([second]) => second * 1000 >= from.value)
    return { points, written, max: ceiling(Math.max(10, ...points.map(([, value]) => value))) }
  })

  /** Watt hours over the range, from power readings and the time between them. */
  const energy = computed(() => {
    let joules = 0
    inRange.value.forEach((sample, i) => {
      const step = i ? (sample.at - inRange.value[i - 1]!.at) / 1000 : 0
      if (step < 12) joules += step * sample.gpus.reduce((sum, gpu) => sum + (gpu.power ?? 0), 0)
    })
    return joules / 3600
  })

  return { now, from, resources, samples, problem, line, speed, energy }
}
