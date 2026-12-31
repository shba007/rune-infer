/** A worker's address without the parts every address has. */
export const host = (url: string) => url.replace(/^https?:\/\/|\/$/g, '')

/** How long something has lasted, to the unit that matters. */
export function ago(ms: number): string {
  if (ms < 60_000) return `${Math.round(ms / 1000)} s`
  return ms < 3_600_000 ? `${Math.floor(ms / 60_000)} min` : `${Math.floor(ms / 3_600_000)} h`
}

/** A path without the prefix that Windows puts before long ones. */
export const shownPath = (path: string) => path.replace(/^\\\\\?\\/, '')

export function bytes(value: number | null | undefined, unit = ''): string {
  if (value == null) return '—'
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let i = 0
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024
    i++
  }
  return `${value.toFixed(i && value < 100 ? 1 : 0)} ${units[i]}${unit}`
}

export const number = (value: number | null) => (value === null ? '—' : value.toLocaleString())
export const fixed = (value: number | null | undefined, unit = '', digits = 0) =>
  value == null ? '—' : value.toFixed(digits) + unit
export const speed = (value: number | null) => fixed(value, ' tok/s', 1)

export function duration(value: number | null): string {
  if (value === null) return '—'
  if (value < 1000) return `${number(value)} ms`
  return `${(value / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} s`
}

/** When a request arrived, on the reader's own clock. */
export const clock = ({ started_ms, started_at }: { started_ms: number | null; started_at: string }) =>
  started_ms
    ? new Date(started_ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    : started_at

export const compact = (count: number) =>
  count >= 1e9 ? `${+(count / 1e9).toFixed(1)}B` : `${+(count / 1e6).toFixed(1)}M`

export const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`

export const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error))
