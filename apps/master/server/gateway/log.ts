import { AsyncLocalStorage } from 'node:async_hooks'
import type { LogLine } from 'rune-infer-ui/types'

const LIMIT = 2000

const lines: LogLine[] = []
// Starting at the clock keeps numbers growing after a restart, so an open page can ask for newer lines.
let next = Date.now()

/** Names the request that everything called inside belongs to. */
export const requestScope = new AsyncLocalStorage<number>()

export function log(level: LogLine['level'], message: string, requestId = requestScope.getStore()) {
  const at = Date.now()
  console.log(`${new Date(at).toISOString()} ${level} ${message}`)
  lines.push({ id: next++, at, level, message, request_id: requestId ?? null })
  if (lines.length > LIMIT) lines.shift()
}

/** The lines after `id`, and the oldest one still kept. */
export const readLog = (id = 0) => ({ logs: lines.filter((line) => line.id > id), oldest: lines[0]?.id ?? next })

export const clearLog = () => void lines.splice(0)
