// Turns a captured exchange into typed inputs and outputs. Everything is recognised
// by the shape of the payload, never by the model or endpoint name, so a new model
// that answers in a known shape is drawn without changes here.
import { media, object, readBody, responseText, streamEvents } from './view'
import type { CapturedBody, CapturedTrace } from './view'

export interface Region {
  x: number
  y: number
  width: number
  height: number
  label: string
  points?: { x: number; y: number }[]
  /** The corners of a turned box. */
  corners?: { x: number; y: number }[]
  /** A picture as large as the source, white where the object is. */
  mask?: string
}
export interface Score {
  label: string
  score: number
}
export interface Span {
  start: number
  end: number
  track: string
  text: string
}

/** A picture whose grey value is the number of a class. */
export interface Classes {
  source: string
  names: { id: number; label: string }[]
}

export type Content =
  | { kind: 'text'; text: string }
  | { kind: 'scores'; items: Score[] }
  | { kind: 'vector'; values: number[] }
  | { kind: 'image'; source: string; regions: Region[]; size?: [number, number]; classes?: Classes }
  | { kind: 'audio'; source: string }
  | { kind: 'video'; source: string }
  | { kind: 'spans'; duration: number; spans: Span[] }
  | { kind: 'field'; columns: number; rows: number; values: number[]; min: number; max: number }
  | { kind: 'mesh'; vertices: number[]; edges: number[]; faces: number }

export type Artifact = Content & { id: string; role: 'input' | 'output'; title: string }

export interface Exchange {
  items: Artifact[]
  /** What could not be read, in words for the viewer. */
  notes: string[]
}

type Add = (title: string, content: Content) => void

/** More parts than this on one side are counted, not shown. */
const MOST = 24

const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : [])
const words = (value: unknown) => (typeof value === 'string' && value.trim() ? value : undefined)
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const numeric = (value: unknown): number[] | undefined =>
  Array.isArray(value) && value.length > 0 && value.every(finite) ? (value as number[]) : undefined

/** The media type of a base64 string, read from its first bytes. */
function sniff(data: string): string | undefined {
  if (data.length < 32) return
  let head: string
  try {
    head = atob(data.slice(0, 24))
  } catch {
    return
  }
  if (head.startsWith('\x89PNG')) return 'image/png'
  if (head.startsWith('\xff\xd8\xff')) return 'image/jpeg'
  if (head.startsWith('GIF8')) return 'image/gif'
  if (head.startsWith('RIFF'))
    return head.slice(8, 12) === 'WEBP' ? 'image/webp' : head.slice(8, 12) === 'WAVE' ? 'audio/wav' : undefined
  if (head.slice(4, 8) === 'ftyp') return 'video/mp4'
  if (head.startsWith('\x1a\x45\xdf\xa3')) return 'video/webm'
  if (head.startsWith('OggS')) return 'audio/ogg'
  if (head.startsWith('fLaC')) return 'audio/flac'
  if (head.startsWith('ID3') || head.startsWith('\xff\xfb')) return 'audio/mpeg'
}

const inline = /^data:(image|audio|video)\/[\w.+-]+;base64,[A-Za-z0-9+/]+={0,2}$/

/** Adds a data URI or a bare base64 string as whichever medium it is. */
function addMedia(add: Add, title: string, value: unknown, mime?: string): boolean {
  if (typeof value !== 'string') return false
  let source = value
  if (!source.startsWith('data:')) {
    const type = sniff(source) ?? mime
    if (!type || !/^[A-Za-z0-9+/]+={0,2}$/.test(source)) return false
    source = `data:${type};base64,${source}`
  }
  const family = inline.exec(source)?.[1]
  if (family === 'image') add(title, { kind: 'image', source, regions: [] })
  else if (family === 'audio') add(title, { kind: 'audio', source })
  else if (family === 'video') add(title, { kind: 'video', source })
  return !!family
}

/** Text of a message, with its media added on the way. */
function messageText(add: Add, content: unknown): string {
  if (typeof content === 'string') return content
  return list(content)
    .map((part) => {
      const item = object(part)
      if (!item) return ''
      const url = object(item.image_url)?.url ?? item.image_url ?? item.image
      if (url) addMedia(add, 'Input image', url)
      const video = object(item.video_url)?.url ?? item.video_url
      if (video) addMedia(add, 'Input video', video)
      const audio = object(item.input_audio)
      if (audio) addMedia(add, 'Input audio', audio.data, `audio/${audio.format ?? 'wav'}`)
      const source = object(item.source)
      if (source) addMedia(add, 'Input image', source.data, words(source.media_type))
      return words(item.text) ?? ''
    })
    .filter(Boolean)
    .join('\n')
}

function readJsonRequest(add: Add, root: Record<string, unknown>) {
  const turns = [...list(root.messages), ...list(root.input).filter((item) => object(item))]
  const lines: { role: string; text: string }[] = []
  const system = words(root.system) ?? words(root.instructions)
  if (system) lines.push({ role: 'system', text: system })
  for (const turn of turns) {
    const item = object(turn)
    const text = messageText(add, item?.content)
    if (text) lines.push({ role: words(item?.role) ?? 'user', text })
  }
  if (lines.length) {
    add('Prompt', {
      kind: 'text',
      text: lines.length === 1 ? lines[0].text : lines.map((line) => `${line.role}: ${line.text}`).join('\n'),
    })
  }
  for (const [key, title] of [
    ['prompt', 'Prompt'],
    ['input', 'Input text'],
    ['text', 'Input text'],
    ['query', 'Query'],
  ]) {
    const value = root[key]
    const text =
      words(value) ??
      list(value)
        .filter((item) => typeof item === 'string')
        .join('\n')
    if (text) add(title, { kind: 'text', text })
  }
  const documents = list(root.documents).map((item) =>
    typeof item === 'string' ? item : (words(object(item)?.text) ?? '')
  )
  if (documents.length)
    add('Documents', { kind: 'text', text: documents.map((text, index) => `${index + 1}. ${text}`).join('\n') })
  for (const [key, title] of [
    ['image', 'Input image'],
    ['mask', 'Mask'],
    ['audio', 'Input audio'],
    ['video', 'Input video'],
  ]) {
    addMedia(add, title, object(root[key])?.url ?? root[key])
  }
  for (const image of list(root.images)) addMedia(add, 'Input image', object(image)?.url ?? image)
}

/** Uploads arrive as multipart bodies: text fields and files. */
function readMultipart(add: Add, notes: string[], body: CapturedBody) {
  const boundary = /boundary="?([^";]+)"?/i.exec(body.media_type ?? '')?.[1]
  if (!boundary) return
  // One character per byte, so that file contents survive the split.
  let raw = ''
  if (body.encoding === 'base64') raw = atob(body.data)
  else for (const byte of new TextEncoder().encode(body.data)) raw += String.fromCharCode(byte)
  const parts = raw.split(`--${boundary}`)
  for (const [index, part] of parts.entries()) {
    const split = part.indexOf('\r\n\r\n')
    if (split < 0) continue
    const head = part.slice(0, split)
    const name = /\bname="([^"]*)"/i.exec(head)?.[1] ?? ''
    const content = part.slice(split + 4).replace(/\r\n$/, '')
    if (/\bfilename="/i.test(head)) {
      if (body.truncated && index === parts.length - 1) {
        notes.push('An uploaded file is larger than the capture limit.')
        continue
      }
      const type = /content-type:\s*([\w/.+-]+)/i.exec(head)?.[1]
      const data = btoa(content)
      const mime = sniff(data) ?? (type && /^(image|audio|video)\//.test(type) ? type : undefined)
      if (mime) addMedia(add, `Input ${mime.split('/')[0]}`, `data:${mime};base64,${data}`)
    } else if (['prompt', 'input', 'text', 'query'].includes(name) && content) {
      add('Prompt', {
        kind: 'text',
        text: new TextDecoder().decode(Uint8Array.from(content, (char) => char.charCodeAt(0))),
      })
    }
  }
}

/** A streamed reply, put back together. */
function readStream(add: Add, events: unknown[]) {
  let reply = ''
  let reasoning = ''
  const calls = new Map<number, string>()
  for (const event of events) {
    const item = object(event)
    const type = words(item?.type) ?? ''
    for (const choice of list(item?.choices)) {
      const delta = object(object(choice)?.delta)
      reasoning +=
        words(delta?.reasoning_content) ?? (typeof delta?.reasoning_content === 'string' ? delta.reasoning_content : '')
      for (const call of list(delta?.tool_calls)) {
        const entry = object(call)
        const index = finite(entry?.index) ? entry.index : 0
        const fn = object(entry?.function)
        calls.set(
          index,
          (calls.get(index) ?? '') +
            (fn?.name ? `${fn.name} ` : '') +
            (typeof fn?.arguments === 'string' ? fn.arguments : '')
        )
      }
    }
    if (type.includes('reasoning')) reasoning += typeof item?.delta === 'string' ? item.delta : ''
    else if (!type.includes('arguments')) reply += responseText(event)
  }
  if (reasoning) add('Reasoning', { kind: 'text', text: reasoning })
  if (reply) add('Reply', { kind: 'text', text: reply })
  if (calls.size) add('Tool call', { kind: 'text', text: [...calls.values()].join('\n') })
}

function readReply(add: Add, root: Record<string, unknown>) {
  for (const choice of list(root.choices)) {
    const entry = object(choice)
    const message = object(entry?.message)
    const reasoning = words(message?.reasoning_content)
    if (reasoning) add('Reasoning', { kind: 'text', text: reasoning })
    const reply = messageText(add, message?.content) || words(entry?.text)
    if (reply) add('Reply', { kind: 'text', text: reply })
    const calls = list(message?.tool_calls).map((call) => {
      const fn = object(object(call)?.function)
      return `${fn?.name ?? 'tool'} ${fn?.arguments ?? ''}`
    })
    if (calls.length) add('Tool call', { kind: 'text', text: calls.join('\n') })
  }
  // The Messages and Responses shapes keep typed blocks in `content` or `output`.
  for (const block of [...list(root.content), ...list(root.output)]) {
    const item = object(block)
    const type = words(item?.type)
    if (type === 'thinking') add('Reasoning', { kind: 'text', text: words(item?.thinking) ?? '' })
    else if (type === 'reasoning') {
      const text = list(item?.summary)
        .map((part) => words(object(part)?.text) ?? '')
        .join('\n')
        .trim()
      if (text) add('Reasoning', { kind: 'text', text })
    } else if (type === 'tool_use')
      add('Tool call', { kind: 'text', text: `${item?.name} ${JSON.stringify(item?.input)}` })
    else if (type === 'function_call')
      add('Tool call', { kind: 'text', text: `${item?.name} ${item?.arguments ?? ''}` })
    else {
      const text =
        words(item?.text) ??
        list(item?.content)
          .map((part) => words(object(part)?.text) ?? '')
          .join('')
      if (text) add('Reply', { kind: 'text', text })
    }
  }
}

function floats(data: string): number[] | undefined {
  try {
    const bytes = Uint8Array.from(atob(data), (char) => char.charCodeAt(0))
    return bytes.length && bytes.length % 4 === 0 ? numeric(Array.from(new Float32Array(bytes.buffer))) : undefined
  } catch {
    return
  }
}

function readRows(add: Add, root: Record<string, unknown>, inputImage: string | undefined) {
  const rows = list(root.data)
    .map(object)
    .filter((row) => !!row)
  let vectors = 0
  const regions: Region[] = []
  const matches: Score[] = []
  for (const row of rows) {
    const vector = numeric(row.embedding) ?? (typeof row.embedding === 'string' ? floats(row.embedding) : undefined)
    if (vector) add(words(row.label) ?? `Embedding ${++vectors}`, { kind: 'vector', values: vector })
    const url = words(row.url)
    addMedia(
      add,
      words(row.mime_type)?.startsWith('video/') ? 'Video' : 'Image',
      row.b64_json ?? (url?.startsWith('data:') ? url : undefined),
      words(row.mime_type)
    )
    const box = object(row.bbox_pixels)
    if (box && finite(box.x_min) && finite(box.y_min) && finite(box.x_max) && finite(box.y_max)) {
      regions.push({
        x: box.x_min,
        y: box.y_min,
        width: box.x_max - box.x_min,
        height: box.y_max - box.y_min,
        label: `${words(row.label) ?? 'Object'}${finite(row.confidence) ? ` ${Math.round(row.confidence * 100)}%` : ''}`,
        points: list(row.pose)
          .map(object)
          .flatMap((point) => (point && finite(point.x) && finite(point.y) ? [{ x: point.x, y: point.y }] : [])),
        corners: list(object(row.oriented_box)?.corners_pixels)
          .map(numeric)
          .flatMap((corner) => (corner?.length === 2 ? [{ x: corner[0], y: corner[1] }] : [])),
        mask: words(row.mask)?.startsWith('data:image/') ? words(row.mask) : undefined,
      })
    }
    if (finite(row.similarity)) matches.push({ label: words(row.label) ?? 'Match', score: row.similarity })
  }
  if (matches.length) add('Matches', { kind: 'scores', items: matches })
  if (regions.length) {
    const usage = object(root.usage)
    const size: [number, number] | undefined =
      finite(usage?.image_width) && finite(usage?.image_height) ? [usage.image_width, usage.image_height] : undefined
    add(
      'Detections',
      inputImage
        ? { kind: 'image', source: inputImage, regions, size }
        : { kind: 'text', text: regions.map((region) => region.label).join('\n') }
    )
  }
}

function readSpans(add: Add, root: Record<string, unknown>) {
  const spans = list(root.segments)
    .map(object)
    .flatMap((segment) => {
      const start = segment?.start ?? segment?.start_seconds
      const end = segment?.end ?? segment?.end_seconds
      return finite(start) && finite(end) && end >= start
        ? [{ start, end, track: words(segment?.speaker) ?? 'Speech', text: words(segment?.text) ?? '' }]
        : []
    })
    .slice(0, 500)
  if (!spans.length) return
  const duration = root.duration ?? root.duration_seconds
  add('Timeline', {
    kind: 'spans',
    duration: finite(duration) && duration > 0 ? duration : Math.max(...spans.map((span) => span.end)),
    spans,
  })
}

/** Wavefront OBJ text, kept to its vertices and unique edges. */
function readMesh(text: string): Content | undefined {
  const vertices: number[] = []
  const edges: number[] = []
  const seen = new Set<string>()
  let faces = 0
  for (const line of text.split('\n')) {
    const [tag, ...rest] = line.trim().split(/\s+/)
    if (tag === 'v' && vertices.length < 600_000) {
      const point = rest.slice(0, 3).map(Number)
      if (point.length === 3 && point.every(Number.isFinite)) vertices.push(...point)
    } else if (tag === 'f') {
      faces++
      const count = vertices.length / 3
      const face = rest.map((part) => {
        const index = parseInt(part, 10)
        return index < 0 ? count + index : index - 1
      })
      for (let i = 0; i < face.length && edges.length < 120_000; i++) {
        const a = face[i]
        const b = face[(i + 1) % face.length]
        if (!(a >= 0 && b >= 0 && a < count && b < count)) continue
        const key = a < b ? `${a} ${b}` : `${b} ${a}`
        if (!seen.has(key)) {
          seen.add(key)
          edges.push(a, b)
        }
      }
    }
  }
  return vertices.length ? { kind: 'mesh', vertices, edges, faces } : undefined
}

function readJsonResponse(
  add: Add,
  root: Record<string, unknown>,
  request: Record<string, unknown> | undefined,
  inputImage: string | undefined
) {
  const failure = object(root.error)
  if (failure || typeof root.error === 'string')
    add('Error', { kind: 'text', text: words(failure?.message) ?? String(root.error) })
  readReply(add, root)
  readRows(add, root, inputImage)

  for (const result of list(root.results)) {
    const scores = object(object(result)?.category_scores)
    if (scores) {
      add(object(result)?.flagged ? 'Flagged' : 'Moderation', {
        kind: 'scores',
        items: Object.entries(scores).flatMap(([label, score]) => (finite(score) ? [{ label, score }] : [])),
      })
    }
  }
  const ranked = list(root.results)
    .map(object)
    .flatMap((result) => {
      if (!result || !finite(result.relevance_score)) return []
      const document = finite(result.index) ? list(request?.documents)[result.index] : undefined
      const text = typeof document === 'string' ? document : words(object(document)?.text)
      return [{ label: text?.slice(0, 40) ?? `Document ${Number(result.index) + 1}`, score: result.relevance_score }]
    })
  if (ranked.length) add('Ranking', { kind: 'scores', items: ranked })

  const intent = object(root.intent)
  if (intent && finite(intent.confidence))
    add('Intent', { kind: 'scores', items: [{ label: words(intent.name) ?? 'intent', score: intent.confidence }] })
  const entities = list(root.entities)
    .map(object)
    .map((entity) => entity && `${entity.type}: ${entity.value}`)
    .filter(Boolean)
  if (entities.length) add('Entities', { kind: 'text', text: entities.join('\n') })

  for (const head of list(root.heads).slice(0, 4)) {
    const scores = list(object(head)?.scores)
      .map(object)
      .flatMap((row) =>
        row && finite(row.score) ? [{ label: words(row.label) ?? String(row.index), score: row.score }] : []
      )
    if (scores.length) add('Classes', { kind: 'scores', items: scores })
  }
  const readings = list(root.measurements)
    .map(object)
    .map((row) => row && `${row.name}: ${row.value} ${row.unit ?? ''}`)
    .filter(Boolean)
  if (readings.length) add('Measurements', { kind: 'text', text: readings.join('\n') })
  const answers = object(root.answers)
  if (answers)
    add('Answers', {
      kind: 'text',
      text: Object.entries(answers)
        .map(([key, value]) => `${key}: ${JSON.stringify(value)}`)
        .join('\n'),
    })

  const page = object(list(root.pages)[0])
  if (page) {
    const regions = list(page.lines)
      .map(object)
      .flatMap((line) => {
        const box = numeric(line?.bbox)
        return box?.length === 4
          ? [{ x: box[0], y: box[1], width: box[2] - box[0], height: box[3] - box[1], label: words(line?.text) ?? '' }]
          : []
      })
    const dimensions = object(page.dimensions)
    const size: [number, number] | undefined =
      finite(dimensions?.width) && finite(dimensions?.height) ? [dimensions.width, dimensions.height] : undefined
    if (regions.length && inputImage) add('Read lines', { kind: 'image', source: inputImage, regions, size })
  }

  const map = words(root.class_map)
  if (map?.startsWith('data:image/')) {
    const names = list(root.classes)
      .map(object)
      .flatMap((item) =>
        item && finite(item.id) ? [{ id: item.id, label: words(item.label) ?? String(item.id) }] : []
      )
    add('Segments', { kind: 'image', source: inputImage ?? map, regions: [], classes: { source: map, names } })
  }
  addMedia(add, 'Alpha matte', root.alpha_matte)
  addMedia(add, 'Video', root.video, 'video/webm')
  const values = numeric(root.values)
  if (values && finite(root.width) && finite(root.height) && values.length >= root.width * root.height) {
    let min = Infinity
    let max = -Infinity
    for (const value of values) {
      if (value < min) min = value
      if (value > max) max = value
    }
    add('Depth', { kind: 'field', columns: root.width, rows: root.height, values, min, max })
  }
  if (typeof root.obj === 'string') {
    const mesh = readMesh(root.obj)
    if (mesh) add('Mesh', mesh)
  }
  readSpans(add, root)
  const text = words(root.text) ?? words(root.caption)
  if (text) add(root.caption ? 'Caption' : 'Text', { kind: 'text', text })
  if (finite(root.score))
    add(root.detected ? 'Detected' : 'Not detected', {
      kind: 'scores',
      items: [{ label: words(root.keyword) ?? 'score', score: root.score }],
    })
}

export function readExchange(trace: CapturedTrace | undefined): Exchange {
  const items: Artifact[] = []
  const notes: string[] = []
  if (!trace) return { items, notes }
  let role: 'input' | 'output' = 'input'
  const left = { input: 0, output: 0 }
  const add: Add = (title, content) => {
    if (content.kind === 'text' && !content.text.trim()) return
    if (items.filter((item) => item.role === role).length >= MOST) {
      left[role]++
      return
    }
    items.push({ ...content, id: `artifact:${items.length}`, role, title })
  }
  const requestJson = object(readBody(trace.request))
  try {
    if (trace.request.media_type?.startsWith('multipart/')) readMultipart(add, notes, trace.request)
    else if (requestJson) readJsonRequest(add, requestJson)
    else for (const source of media(trace.request, undefined)) addMedia(add, 'Input', source)
    if (!items.length && trace.request.truncated) notes.push('The request is larger than the capture limit.')

    const inputImage = items.find((item) => item.kind === 'image')
    role = 'output'
    const events = streamEvents(trace.response)
    const response = object(readBody(trace.response))
    if (events.length) readStream(add, events)
    else if (response)
      readJsonResponse(add, response, requestJson, inputImage?.kind === 'image' ? inputImage.source : undefined)
    else for (const source of media(trace.response, undefined)) addMedia(add, 'Output', source)
    if (trace.response?.truncated && !items.some((item) => item.role === 'output')) {
      notes.push('The response is larger than the capture limit, so it cannot be drawn.')
    }
  } catch {
    notes.push('Part of this exchange could not be read.')
  }
  for (const side of ['input', 'output'] as const) {
    if (left[side])
      notes.push(
        `Only the first ${MOST} ${side}s are shown. ${left[side].toLocaleString()} more are in the raw payload.`
      )
  }
  return { items, notes }
}
