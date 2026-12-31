import { apiError, json, type Reply } from './reply'

// Few whole prompts and replies, next to many short history entries. Pictures and audio must be
// kept whole to be shown, so one may be large, and the oldest make room.
const MAX_TRACES = 64
const MAX_BODY_BYTES = 8 * 1024 * 1024
const MAX_TOTAL_BYTES = 64 * 1024 * 1024

class Payload {
  private data = Buffer.alloc(0)
  private bytes = 0
  length = 0
  complete = false

  constructor(private readonly mediaType: string | undefined) {}

  add(chunk: Buffer) {
    this.bytes += chunk.length
    const kept = chunk.subarray(0, MAX_BODY_BYTES - this.length)
    if (this.length + kept.length > this.data.length) {
      const larger = Buffer.alloc(Math.min(MAX_BODY_BYTES, Math.max(this.length + kept.length, this.data.length * 2)))
      this.data.copy(larger, 0, 0, this.length)
      this.data = larger
    }
    kept.copy(this.data, this.length)
    this.length += kept.length
  }

  get held() {
    return this.data.length
  }

  view() {
    const data = this.data.subarray(0, this.length)
    const truncated = this.bytes > this.length
    let encoding = 'utf8'
    let text: string
    try {
      // A cut may fall inside a letter, which is then left out.
      text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(data, {
        stream: truncated || !this.complete,
      })
    } catch {
      encoding = 'base64'
      text = data.toString('base64')
    }
    const { mediaType: media_type = null, bytes, complete } = this
    return { media_type, encoding, data: text, bytes, complete, truncated }
  }
}

interface Trace {
  request: Payload
  response?: Payload
  responseHeadersMs?: number
  execution?: string
  model?: unknown
}

const traces = new Map<number, Trace>()

function makeRoom() {
  let total = 0
  for (const { request, response } of traces.values()) total += request.held + (response?.held ?? 0)
  for (const [id, { request, response }] of traces) {
    if (traces.size <= 1 || (total <= MAX_TOTAL_BYTES && traces.size <= MAX_TRACES)) return
    traces.delete(id)
    total -= request.held + (response?.held ?? 0)
  }
}

export function traceRequest(id: number, mediaType: string | undefined, body: Buffer) {
  const request = new Payload(mediaType)
  request.add(body)
  request.complete = true
  traces.set(id, { request })
  makeRoom()
}

export function traceReply(id: number, { headers }: Reply, elapsedMs: number) {
  const trace = traces.get(id)
  if (!trace) return
  trace.response = new Payload(headers['content-type'] as string | undefined)
  trace.responseHeadersMs = elapsedMs
  trace.execution = headers['x-model-execution'] as string | undefined
}

export function traceChunk(id: number, chunk: Buffer) {
  const response = traces.get(id)?.response
  if (!response) return
  const before = response.held
  response.add(chunk)
  if (response.held !== before) makeRoom()
}

export function traceEnd(id: number) {
  const response = traces.get(id)?.response
  if (response) response.complete = true
}

/** What the model itself read and wrote, as reported by the worker. */
export function traceModel(id: number, encoded: string) {
  const trace = traces.get(id)
  if (!trace) return
  try {
    const model = JSON.parse(Buffer.from(encoded, 'base64').toString())
    if (model?.version === 1 && model.engine === 'llama.cpp') trace.model = model
  } catch {}
}

export function showTrace(id: number): Reply {
  const trace = traces.get(id)
  if (!trace) return apiError(404, 'trace_unavailable', 'The prompt and reply of this request are no longer kept')
  return json(
    {
      request: trace.request.view(),
      response: trace.response?.view() ?? null,
      response_headers_ms: trace.responseHeadersMs ?? null,
      execution: trace.execution ?? null,
      model_trace: trace.model ?? null,
    },
    200,
    { 'cache-control': 'no-store' }
  )
}
