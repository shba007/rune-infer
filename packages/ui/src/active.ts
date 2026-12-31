import { onActivated, onBeforeUnmount, onDeactivated, type Ref, readonly, ref } from 'vue'

/** Whether the page is the one being shown. The others stay in memory with their filters and position. */
export function useActive(): Readonly<Ref<boolean>> {
  const active = ref(false)
  onActivated(() => void (active.value = true))
  onDeactivated(() => void (active.value = false))
  return readonly(active)
}

/** Runs `read` now and then while someone is looking, and at once when they come back. */
export function useInterval(read: () => unknown, ms: number) {
  const look = () => {
    if (!document.hidden) void read()
  }
  const timer = setInterval(look, ms)
  document.addEventListener('visibilitychange', look)
  onBeforeUnmount(() => {
    clearInterval(timer)
    document.removeEventListener('visibilitychange', look)
  })
}
