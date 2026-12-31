// What the providers that do not speak the OpenAI format have in common.
import { randomUUID } from 'node:crypto'
import type { OutgoingHttpHeaders } from 'node:http'
import { z } from 'zod'
import type { CloudModel } from './config'
import { PROVIDER_LOST } from './relay'

const address = z.looseObject({ url: z.string() })
const part = z.looseObject({
  text: z.string().nullish(),
  image_url: address.nullish(),
  video_url: address.nullish(),
  input_audio: z.looseObject({ data: z.string(), format: z.string() }).nullish(),
})
const message = z.looseObject({
  role: z.string(),
  content: z.union([z.string(), z.array(part)]).nullish(),
  name: z.string().nullish(),
  tool_call_id: z.string().nullish(),
  tool_calls: z
    .array(z.looseObject({ id: z.string(), function: z.looseObject({ name: z.string(), arguments: z.string() }) }))
    .nullish(),
})
const declaration = z.looseObject({
  type: z.string(),
  function: z
    .looseObject({
      name: z.string(),
      description: z.string().nullish(),
      parameters: z.record(z.string(), z.unknown()).nullish(),
    })
    .nullish(),
})

export const chatRequest = z.looseObject({
  messages: z.array(message),
  stream: z.boolean().nullish(),
  temperature: z.number().nullish(),
  top_p: z.number().nullish(),
  top_k: z.int().min(-1).nullish(),
  max_tokens: z.int().positive().nullish(),
  max_completion_tokens: z.int().positive().nullish(),
  stop: z.union([z.string(), z.array(z.string())]).nullish(),
  seed: z.int().nullish(),
  tools: z.array(declaration).nullish(),
  tool_choice: z
    .union([z.enum(['auto', 'none', 'required']), z.looseObject({ function: z.looseObject({ name: z.string() }) })])
    .nullish(),
  response_format: z
    .looseObject({ type: z.string(), json_schema: z.looseObject({ schema: z.unknown().optional() }).nullish() })
    .nullish(),
  reasoning_effort: z.string().nullish(),
  thinking: z.unknown().optional(),
  chat_template_kwargs: z.unknown().optional(),
})

export type ChatRequest = z.infer<typeof chatRequest>
export type Message = z.infer<typeof message>
type Sampling = CloudModel['sampling']

/** The request asks for something its provider cannot be sent. */
export class Unsupported extends Error {}

/** Settings from the request, then from the catalog. */
export function withDefaults(request: ChatRequest, sampling: Sampling): ChatRequest {
  return {
    ...request,
    temperature: request.temperature ?? sampling.temperature,
    top_p: request.top_p ?? sampling.top_p,
    top_k: request.top_k ?? sampling.top_k,
    max_tokens: request.max_tokens ?? request.max_completion_tokens ?? sampling.max_tokens,
    reasoning_effort: request.reasoning_effort ?? sampling.reasoning_effort,
  }
}

type Thinking = { off: true } | { off: false; budget: number } | undefined

const BUDGETS: Record<string, number> = { minimal: 1024, low: 1024, medium: 4096, high: 16384, xhigh: 16384 }

/** The different ways in which clients turn thinking on or off, as one answer. */
export function thinking(request: {
  thinking?: unknown
  chat_template_kwargs?: unknown
  reasoning_effort?: unknown
}): Thinking {
  const effort = typeof request.reasoning_effort === 'string' ? request.reasoning_effort.toLowerCase() : undefined
  const on = (budget?: number): Thinking => ({ off: false, budget: budget ?? BUDGETS[effort ?? ''] ?? 4096 })
  const block = request.thinking as { type?: unknown; budget_tokens?: unknown } | boolean | null | undefined
  const template = (request.chat_template_kwargs as { thinking?: unknown } | null | undefined)?.thinking
  if (block === false || (typeof block === 'object' && block?.type === 'disabled')) return { off: true }
  if (block === true) return on()
  if (block?.type === 'enabled') return on(typeof block.budget_tokens === 'number' ? block.budget_tokens : undefined)
  if (template === false) return { off: true }
  if (template === true) return on()
  if (!effort) return undefined
  return ['none', 'disabled', 'off'].includes(effort) ? { off: true } : on()
}

export const isSystem = ({ role }: Message) => role === 'system' || role === 'developer'

export const textOf = ({ content }: Message): string =>
  typeof content === 'string' ? content : (content ?? []).flatMap(({ text }) => text || []).join('\n')

export interface Media {
  type: string
  data: string
}

export function fromDataUri(uri: string): Media | undefined {
  const comma = uri.indexOf(',')
  if (!uri.startsWith('data:') || comma < 0) return undefined
  return { type: uri.slice(5, comma).split(';')[0] || 'image/jpeg', data: uri.slice(comma + 1).trim() }
}

export interface ToolCall {
  id: string
  name: string
  /** JSON text, as in the OpenAI format. */
  arguments: string
}

export interface Usage {
  prompt: number
  completion: number
  cached?: number
  reasoning?: number
}

/** A complete answer. */
export interface Completion {
  text: string
  reasoning: string
  calls: ToolCall[]
  finish: string
  usage: Usage
}

/** Part of a streamed answer. */
export type Piece =
  | { text: string }
  | { reasoning: string }
  | { call: number; id?: string; name?: string; arguments: string }
  | { finish: string; usage: Usage }
  | { error: { message: string; code: string } }

export interface Translation {
  path: string
  headers: OutgoingHttpHeaders
  body: object
  complete: (reply: any) => Completion
  stream: (events: AsyncIterable<any>) => AsyncGenerator<Piece>
}

const usageOf = ({ prompt, completion, cached, reasoning }: Usage) => ({
  prompt_tokens: prompt,
  completion_tokens: completion,
  total_tokens: prompt + completion,
  ...(cached ? { prompt_tokens_details: { cached_tokens: cached } } : {}),
  ...(reasoning ? { completion_tokens_details: { reasoning_tokens: reasoning } } : {}),
})

const identity = (object: string, model: string) => ({
  id: `chatcmpl-${randomUUID()}`,
  object,
  created: Math.floor(Date.now() / 1000),
  model,
})

export function completionJson(model: string, { text, reasoning, calls, finish, usage }: Completion): string {
  const tool_calls = calls.map(({ id, ...call }) => ({ id, type: 'function', function: call }))
  const answer = {
    role: 'assistant',
    content: text || (calls.length ? null : ''),
    ...(reasoning ? { reasoning_content: reasoning } : {}),
    ...(calls.length ? { tool_calls } : {}),
  }
  return JSON.stringify({
    ...identity('chat.completion', model),
    choices: [{ index: 0, message: answer, finish_reason: finish }],
    usage: usageOf(usage),
  })
}

/** Reads the JSON in server-sent events, whatever the network does to them. */
export async function* eventData(source: AsyncIterable<Buffer>): AsyncGenerator<any> {
  const decoder = new TextDecoder()
  let rest = ''
  let data: string[] = []
  const parsed = () => {
    const text = data.join('\n')
    data = []
    try {
      return JSON.parse(text)
    } catch {
      return undefined
    }
  }
  const read = (line: string) => {
    if (line.startsWith('data:')) data.push(line.slice(5))
    return line === '' && data.length ? parsed() : undefined
  }
  for await (const chunk of source) {
    const lines = (rest + decoder.decode(chunk, { stream: true })).split('\n')
    rest = lines.pop()!
    for (const line of lines) {
      const value = read(line.replace(/\r$/, ''))
      if (value) yield value
    }
  }
  read(rest)
  const last = parsed()
  if (last) yield last
}

function deltaOf(piece: Piece): object {
  if ('text' in piece) return { content: piece.text }
  if ('reasoning' in piece) return { reasoning_content: piece.reasoning }
  if (!('call' in piece)) return {}
  const { call: index, id, name, arguments: args } = piece
  return { tool_calls: [{ index, ...(id ? { id, type: 'function' } : {}), function: { name, arguments: args } }] }
}

/** Writes the pieces as an OpenAI stream. One that stops before its end is reported as lost. */
export async function* chunks(model: string, pieces: AsyncIterable<Piece>): AsyncGenerator<Buffer> {
  const base = identity('chat.completion.chunk', model)
  const chunk = (delta: object, finish_reason: string | null = null, extra: object = {}) =>
    Buffer.from(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta, finish_reason }], ...extra })}\n\n`)
  yield chunk({ role: 'assistant', content: '' })
  try {
    for await (const piece of pieces) {
      if ('error' in piece) {
        yield Buffer.from(
          `event: error\ndata: ${JSON.stringify({ error: { ...piece.error, type: 'upstream_error', param: null } })}\n\n`
        )
        return
      }
      if ('finish' in piece) {
        yield chunk({}, piece.finish, { usage: usageOf(piece.usage) })
        yield Buffer.from('data: [DONE]\n\n')
        return
      }
      yield chunk(deltaOf(piece))
    }
  } catch {}
  yield PROVIDER_LOST
}
