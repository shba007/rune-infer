import type { RequestRecord } from 'rune-infer-ui/types'
import { isObject, parseJson } from './body'
import { log } from './log'
import { json, type Reply } from './reply'
import { traceChunk, traceEnd, traceModel, traceReply } from './trace'

const LIMIT = 512
const OUTPUT_SECONDS = 15 * 60
const MAX_JSON_BYTES = 1024 * 1024

export interface Entry {
  id: number
  endpoint: string
  model?: string
  phase: 'in_flight' | 'completed' | 'failed' | 'cancelled'
  started: number
  arrived: number
  status?: number
  latency?: number
  firstToken?: number
  promptTokens?: number
  completionTokens?: number
  cachedTokens?: number
  finishReason?: string
  errorCode?: string
  /** All the time spent on the request, reading the prompt included. */
  generationMs?: number
  /** Measured by the engine itself. */
  timings?: { promptTokens: number; promptMs: number; decodeMs: number }
  /** Output events counted while they were streamed. */
  streamed: number
}

const entries: Entry[] = []
let next = 1

interface Stats {
  requests: number
  errors: number
  /** The sum of the measured speeds, and how many there were. */
  speeds: number
  measured: number
}
const stats = new Map<string, Stats>()
export const modelStats = (): ReadonlyMap<string, Stats> => stats

/** Tokens written in each second of the last minutes, by Unix time. */
const output = new Map<number, number>()

function wrote(second: number, tokens: number) {
  output.set(second, (output.get(second) ?? 0) + tokens)
  const oldest = Math.floor(Date.now() / 1000) - OUTPUT_SECONDS
  for (const at of output.keys()) if (at <= oldest) output.delete(at)
}

export function listOutput(): [number, number][] {
  const oldest = Math.floor(Date.now() / 1000) - OUTPUT_SECONDS
  return [...output].filter(([second]) => second > oldest).sort(([a], [b]) => a - b)
}

export function begin(endpoint: string): Entry {
  const entry: Entry = {
    id: next++,
    endpoint,
    phase: 'in_flight',
    started: Date.now(),
    arrived: performance.now(),
    streamed: 0,
  }
  entries.unshift(entry)
  entries.length = Math.min(entries.length, LIMIT)
  return entry
}

const elapsed = (entry: Entry) => Math.round(performance.now() - entry.arrived)

export function finish(entry: Entry, status: number, cancelled: boolean) {
  // A stream that failed after it began has already noted its status.
  entry.status = cancelled ? 499 : (entry.status ?? status)
  entry.phase = cancelled ? 'cancelled' : entry.status < 400 ? 'completed' : 'failed'
  entry.latency = elapsed(entry)
  countOutput(entry)
  countModel(entry)
  report(entry)
}

/** An event can carry several tokens, and a whole reply carries all. The rest is spread over the writing time. */
function countOutput(entry: Entry) {
  const missing = (entry.completionTokens ?? 0) - entry.streamed
  if (missing <= 0) return
  const writing = entry.firstToken === undefined ? decodeTime(entry) : entry.latency! - entry.firstToken
  const seconds = Math.min(OUTPUT_SECONDS, Math.max(1, Math.ceil(writing / 1000)))
  const now = Math.floor(Date.now() / 1000)
  for (let second = now - seconds + 1; second <= now; second++) wrote(second, missing / seconds)
}

function countModel(entry: Entry) {
  if (!entry.model) return
  const kept = stats.get(entry.model) ?? { requests: 0, errors: 0, speeds: 0, measured: 0 }
  stats.set(entry.model, kept)
  kept.requests++
  if (entry.status! >= 400) kept.errors++
  const speed = perSecond(entry.completionTokens, decodeTime(entry))
  if (speed !== null) {
    kept.speeds += speed
    kept.measured++
  }
}

function report({ id, endpoint, model, phase, status, latency, promptTokens, completionTokens, errorCode }: Entry) {
  const took = latency! < 1000 ? `${latency} ms` : `${(latency! / 1000).toFixed(1)} s`
  if (phase === 'completed') {
    const read = promptTokens && `${promptTokens} tokens in`
    const wrote = completionTokens && (read ? `${completionTokens} out` : `${completionTokens} tokens out`)
    const tokens = [read, wrote].filter(Boolean).join(' and ')
    log('INFO', `${model ?? 'The master'} answered ${endpoint} in ${took}${tokens && `, ${tokens}`}`, id)
  } else if (phase === 'cancelled') {
    log('INFO', `The client cancelled ${endpoint} after ${took}, before ${model ?? 'it'} finished`, id)
  } else {
    const why = errorCode ? `${errorCode.replaceAll('_', ' ')} (HTTP ${status})` : `HTTP ${status}`
    log(
      status! >= 500 ? 'ERROR' : 'WARN',
      `${endpoint} failed${model ? ` for ${model}` : ''} after ${took}: ${why}`,
      id
    )
  }
}

const positive = (value: unknown) => (typeof value === 'number' && value > 0 ? Math.round(value) || 1 : 0)
const count = (value: unknown) => (Number.isInteger(value) ? (value as number) : undefined)
/** Short names only, because an error message may repeat the prompt. */
const identifier = (value: unknown) => (typeof value === 'string' && /^[\w.-]{1,64}$/.test(value) ? value : undefined)

function readTimings(entry: Entry, promptTokens: unknown, promptMs: unknown, decodeMs: unknown) {
  const timings = {
    promptTokens: positive(promptTokens),
    promptMs: positive(promptMs),
    decodeMs: positive(decodeMs),
  }
  if (Object.values(timings).some(Boolean)) entry.timings = timings
}

/** Takes the numbers out of an answer, or out of one event of a streamed answer. */
function readReply(entry: Entry, value: any) {
  const { usage, timings } = value
  entry.finishReason = identifier(value.choices?.[0]?.finish_reason) ?? entry.finishReason
  entry.errorCode = identifier(value.error?.code) ?? entry.errorCode
  entry.promptTokens = count(usage?.prompt_tokens) ?? entry.promptTokens
  entry.completionTokens = count(usage?.completion_tokens) ?? entry.completionTokens
  entry.cachedTokens = count(usage?.prompt_tokens_details?.cached_tokens) ?? entry.cachedTokens
  if (isObject(timings)) readTimings(entry, timings.prompt_n, timings.prompt_ms, timings.predicted_ms)
}

const list = (text: unknown): unknown[] => {
  try {
    const value: unknown = JSON.parse(String(text))
    return Array.isArray(value) ? value : []
  } catch {
    return []
  }
}

function readMetrics(entry: Entry, text: unknown) {
  const [prompt, completion, generation] = list(text)
  entry.promptTokens = count(prompt) ?? entry.promptTokens
  entry.completionTokens = count(completion) ?? entry.completionTokens
  entry.generationMs = count(generation) ?? entry.generationMs
}

function readTimingList(entry: Entry, text: unknown) {
  const [promptTokens, promptMs, decodeMs] = list(text)
  readTimings(entry, promptTokens, promptMs, decodeMs)
}

const OUTPUT = ['content', 'reasoning_content', 'tool_calls', 'text', 'thinking', 'partial_json']
const filled = (value: unknown) => (typeof value === 'string' || Array.isArray(value)) && value.length > 0

function carriesOutput(value: any): boolean {
  const delta = value.choices?.[0]?.delta ?? value.delta
  return filled(delta) || (isObject(delta) && OUTPUT.some((name) => filled(delta[name])))
}

const MODEL_TRACE = ': rune-model-trace '

/** Reads whole events. The returned ones are for the client, without the prompt a worker reports. */
function readEvents(entry: Entry, events: Buffer): Buffer {
  const lines = events.toString().split('\n')
  for (const line of lines) {
    if (line.startsWith('data:')) {
      let value: unknown
      try {
        value = JSON.parse(line.slice(5))
      } catch {
        continue
      }
      if (!isObject(value)) continue
      readReply(entry, value)
      if (carriesOutput(value)) {
        entry.firstToken ??= elapsed(entry)
        entry.streamed++
        wrote(Math.floor(Date.now() / 1000), 1)
      }
      if (value.error) entry.status ??= entry.errorCode === 'context_length_exceeded' ? 413 : 500
    } else if (line.startsWith(': rune-metrics ')) readMetrics(entry, line.slice(15))
    else if (line.startsWith(': rune-timings ')) readTimingList(entry, line.slice(15))
    else if (line.startsWith(MODEL_TRACE)) traceModel(entry.id, line.slice(MODEL_TRACE.length))
  }
  if (!lines.some((line) => line.startsWith(MODEL_TRACE))) return events
  return Buffer.from(lines.filter((line) => !line.startsWith(MODEL_TRACE)).join('\n'))
}

async function* watch(entry: Entry, body: AsyncIterable<Buffer>, kind: 'events' | 'json' | 'other') {
  let whole: Buffer[] | undefined = kind === 'json' ? [] : undefined
  let length = 0
  for await (const chunk of body) {
    length += chunk.length
    if (length > MAX_JSON_BYTES) whole = undefined
    whole?.push(chunk)
    const sent = kind === 'events' ? readEvents(entry, chunk) : chunk
    if (!sent.length) continue
    traceChunk(entry.id, sent)
    yield sent
  }
  const value = whole && parseJson(Buffer.concat(whole))
  if (isObject(value)) readReply(entry, value)
  traceEnd(entry.id)
}

/** Follows an answer on its way to the client, for the history and the trace. */
export function track(entry: Entry, reply: Reply): Reply {
  const { measured = {} } = reply
  traceReply(entry.id, reply, elapsed(entry))
  if (measured['x-rune-relay-metrics']) readMetrics(entry, measured['x-rune-relay-metrics'])
  if (measured['x-rune-relay-timings']) readTimingList(entry, measured['x-rune-relay-timings'])
  const model = measured['x-rune-relay-model-trace']
  if (typeof model === 'string') traceModel(entry.id, model)

  const type = String(reply.headers['content-type'] ?? '')
  const { body } = reply
  if (body === undefined || typeof body === 'string' || Buffer.isBuffer(body)) {
    const bytes = Buffer.from(body ?? '')
    const value = type.startsWith('application/json') ? parseJson(bytes) : undefined
    if (isObject(value)) readReply(entry, value)
    traceChunk(entry.id, bytes)
    traceEnd(entry.id)
    return reply
  }
  const kind = type.startsWith('text/event-stream') ? 'events' : type.startsWith('application/json') ? 'json' : 'other'
  return { ...reply, body: watch(entry, body, kind) }
}

const perSecond = (tokens: number | undefined, ms: number | undefined) => (tokens && ms ? tokens / (ms / 1000) : null)

/** A stream that reports no times is timed from its first output to its end. */
function decodeTime({ timings, generationMs, firstToken, latency }: Entry): number {
  const streamed = firstToken !== undefined && latency !== undefined ? latency - firstToken : 0
  return timings?.decodeMs || generationMs || streamed
}

function show(entry: Entry): RequestRecord {
  const { timings, firstToken, latency } = entry
  const decodeMs = decodeTime(entry)
  return {
    id: entry.id,
    endpoint: entry.endpoint,
    model: entry.model ?? null,
    phase: entry.phase,
    started_at: new Date(entry.started).toTimeString().slice(0, 8),
    started_ms: entry.started,
    first_token_ms: firstToken ?? null,
    cached_tokens: entry.cachedTokens ?? null,
    status: entry.status ?? null,
    latency_ms: latency ?? null,
    prompt_tokens: entry.promptTokens || null,
    completion_tokens: entry.completionTokens || null,
    generation_ms: decodeMs || null,
    tokens_per_second: perSecond(entry.completionTokens, decodeMs),
    method: 'POST',
    finish_reason: entry.finishReason ?? null,
    error_code: entry.errorCode ?? null,
    // Whether the time above leaves out reading the prompt.
    decode_measured: Boolean(timings?.decodeMs) || (!entry.generationMs && firstToken !== undefined),
    prompt_ms: timings?.promptMs || null,
    prompt_tokens_per_second: perSecond(timings?.promptTokens, timings?.promptMs),
  }
}

export const recentRequests = (count: number) => entries.slice(0, count).map(show)

export const listHistory = (): Reply =>
  json({ data: entries.map(show), limit: LIMIT }, 200, { 'cache-control': 'no-store' })
