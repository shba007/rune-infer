import { randomUUID } from 'node:crypto'
import { isObject } from './body'
import {
  type ChatRequest,
  type Completion,
  fromDataUri,
  isSystem,
  type Message,
  type Piece,
  textOf,
  thinking,
  type Translation,
  Unsupported,
  type Usage,
} from './chat'
import type { CloudModel } from './config'

const DROPPED = new Set([
  'propertyNames',
  'additionalProperties',
  'patternProperties',
  'unevaluatedProperties',
  'unevaluatedItems',
  'minProperties',
  'maxProperties',
  '$schema',
  '$id',
  'id',
  '$comment',
  '$defs',
  'definitions',
  'title',
  'strict',
  'dependencies',
  'dependentRequired',
  'dependentSchemas',
  'exclusiveMinimum',
  'exclusiveMaximum',
])

type Schema = Record<string, any>

const each = (schemas: Schema, clean: (schema: unknown) => unknown) =>
  Object.fromEntries(Object.entries(schemas).map(([name, schema]) => [name, clean(schema)]))

/** Google knows only part of JSON Schema and refuses the rest. The answer is checked against the original. */
export function googleSchema(root: Schema): Schema {
  const clean = (value: unknown, path: string[] = []): unknown => {
    if (Array.isArray(value)) return value.map((entry) => clean(entry, path))
    if (!isObject(value)) return value
    const schema = value as Schema
    if (typeof schema.$ref === 'string') {
      const found = schema.$ref
        .replace(/^#\/?/, '')
        .split('/')
        .reduce((at: any, key) => at?.[key], root)
      // A schema that contains itself has no end when written out.
      if (path.includes(schema.$ref) || !isObject(found)) return { type: 'object' }
      const { $ref, ...beside } = schema
      return clean({ ...found, ...beside }, [...path, $ref])
    }
    const next = (entry: unknown) => clean(entry, path)
    const cleaned: Schema = {}
    for (const [key, entry] of Object.entries(schema)) {
      if (DROPPED.has(key)) continue
      if (key === 'properties' && isObject(entry)) cleaned.properties = each(entry, next)
      else if (key === 'oneOf' || key === 'allOf') cleaned.anyOf = next(entry)
      else cleaned[key] = ['enum', 'required', 'default', 'example'].includes(key) ? entry : next(entry)
    }
    if (typeof schema.exclusiveMinimum === 'number') cleaned.minimum ??= schema.exclusiveMinimum
    if (typeof schema.exclusiveMaximum === 'number') cleaned.maximum ??= schema.exclusiveMaximum
    if (Array.isArray(cleaned.anyOf)) {
      const properties = Object.assign({}, ...cleaned.anyOf.map((option) => option?.properties), cleaned.properties)
      if (Object.keys(properties).length) cleaned.properties = properties
    }
    if (Array.isArray(cleaned.required)) {
      const known = cleaned.required.filter((name) => Object.hasOwn(cleaned.properties ?? {}, name))
      if (known.length) cleaned.required = known
      else delete cleaned.required
    }
    return cleaned
  }
  return clean(root) as Schema
}

/**
 * Google signs a model's tool calls and wants the signature back with the result, but OpenAI clients
 * have no place to keep it. Without the real one, this documented value turns the check off.
 */
const UNSIGNED = 'skip_thought_signature_validator'
const MAX_SIGNATURES = 1000
const signatures = new Map<string, string>()

function callId(part: any): string {
  const id = `call_${randomUUID().replaceAll('-', '')}`
  if (typeof part.thoughtSignature === 'string') {
    signatures.set(id, part.thoughtSignature)
    if (signatures.size > MAX_SIGNATURES) signatures.delete(signatures.keys().next().value!)
  }
  return id
}

const inline = (mimeType: string, data: string) => ({ inlineData: { mimeType, data } })

function picture(url: string): object {
  const media = fromDataUri(url)
  if (!media) throw new Unsupported('Google models take pictures and videos as data URIs only')
  return inline(media.type, media.data)
}

function parse(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return {}
  }
}

function turns(messages: Message[]): object[] {
  const names = new Map(
    messages.flatMap(({ tool_calls }) => tool_calls ?? []).map((call) => [call.id, call.function.name])
  )
  const list: { role: string; parts: object[] }[] = []
  let results: object[] | undefined
  for (const message of messages) {
    const text = textOf(message)
    if (message.role === 'tool') {
      const name = message.name ?? names.get(message.tool_call_id ?? '') ?? 'function_result'
      const result = { functionResponse: { name, response: { name, content: text } } }
      // Results of calls made together have to arrive together.
      if (results) results.push(result)
      else list.push({ role: 'user', parts: (results = [result]) })
      continue
    }
    results = undefined
    const parts: object[] = text ? [{ text }] : []
    for (const part of Array.isArray(message.content) ? message.content : []) {
      if (part.image_url) parts.push(picture(part.image_url.url))
      if (part.video_url) parts.push(picture(part.video_url.url))
      if (part.input_audio) {
        const { data, format } = part.input_audio
        parts.push(inline(format.includes('/') ? format : `audio/${format.toLowerCase()}`, data))
      }
    }
    message.tool_calls?.forEach(({ id, function: call }, index) => {
      const signature = signatures.get(id) ?? (index === 0 ? UNSIGNED : undefined)
      parts.push({
        functionCall: { name: call.name, args: parse(call.arguments) },
        ...(signature ? { thoughtSignature: signature } : {}),
      })
    })
    list.push({ role: message.role === 'assistant' ? 'model' : 'user', parts })
  }
  return list
}

const usageOf = (usage: any): Usage => ({
  prompt: usage?.promptTokenCount ?? 0,
  completion: (usage?.candidatesTokenCount ?? 0) + (usage?.thoughtsTokenCount ?? 0),
  cached: usage?.cachedContentTokenCount ?? 0,
  reasoning: usage?.thoughtsTokenCount ?? 0,
})

function finishOf(reason: string | undefined, called: boolean): string {
  if (called) return 'tool_calls'
  if (reason === 'MAX_TOKENS') return 'length'
  return !reason || reason === 'STOP' ? 'stop' : 'content_filter'
}

const partsOf = (reply: any): any[] => reply?.candidates?.[0]?.content?.parts ?? []
const reasonOf = (reply: any): string | undefined =>
  reply?.candidates?.[0]?.finishReason || reply?.promptFeedback?.blockReason || undefined

function pieces(part: any, calls: number): Piece[] {
  if (part.functionCall) {
    const { name, args } = part.functionCall
    return [{ call: calls, id: callId(part), name, arguments: JSON.stringify(args ?? {}) }]
  }
  if (!part.text) return []
  return [part.thought ? { reasoning: part.text } : { text: part.text }]
}

function complete(reply: any): Completion {
  const answer: Completion = {
    text: '',
    reasoning: '',
    calls: [],
    finish: 'stop',
    usage: usageOf(reply?.usageMetadata),
  }
  for (const piece of partsOf(reply).flatMap((part) => pieces(part, 0))) {
    if ('text' in piece) answer.text += piece.text
    if ('reasoning' in piece) answer.reasoning += piece.reasoning
    if ('call' in piece) answer.calls.push({ id: piece.id!, name: piece.name!, arguments: piece.arguments })
  }
  answer.finish = finishOf(reasonOf(reply), answer.calls.length > 0)
  return answer
}

async function* stream(events: AsyncIterable<any>): AsyncGenerator<Piece> {
  let calls = 0
  let usage: any
  let reason: string | undefined
  for await (const event of events) {
    if (event.error) {
      yield {
        error: { message: event.error.message ?? 'The provider failed', code: event.error.status ?? 'gemini_error' },
      }
      return
    }
    for (const part of partsOf(event)) {
      yield* pieces(part, calls)
      if (part.functionCall) calls++
    }
    usage = event.usageMetadata ?? usage
    reason = reasonOf(event) ?? reason
  }
  if (reason) yield { finish: finishOf(reason, calls > 0), usage: usageOf(usage) }
}

function choice(value: ChatRequest['tool_choice']): object | undefined {
  if (!value) return undefined
  const config =
    typeof value === 'object'
      ? { mode: 'ANY', allowedFunctionNames: [value.function.name] }
      : { mode: { auto: 'AUTO', none: 'NONE', required: 'ANY' }[value] }
  return { functionCallingConfig: config }
}

export function toGoogle({ remote }: CloudModel, request: ChatRequest): Translation {
  const system = request.messages.filter(isSystem).flatMap((message) => textOf(message) || [])
  const tools = (request.tools ?? []).flatMap(({ function: tool }) =>
    tool
      ? [{ name: tool.name, description: tool.description ?? '', parameters: googleSchema(tool.parameters ?? {}) }]
      : []
  )
  const thought = thinking(request)
  const format = request.response_format
  const schema = format?.type === 'json_schema' ? format.json_schema?.schema : undefined
  return {
    path: `/models/${remote.upstream_model}:${request.stream ? 'streamGenerateContent?alt=sse' : 'generateContent'}`,
    // Never in the address, which errors and logs repeat.
    headers: { 'x-goog-api-key': remote.api_key },
    body: {
      systemInstruction: system.length ? { parts: system.map((text) => ({ text })) } : undefined,
      generationConfig: {
        temperature: request.temperature ?? undefined,
        topP: request.top_p ?? undefined,
        topK: request.top_k && request.top_k > 0 ? request.top_k : undefined,
        maxOutputTokens: request.max_tokens ?? undefined,
        stopSequences: request.stop?.length ? [request.stop].flat() : undefined,
        seed: request.seed ?? undefined,
        responseMimeType: format?.type.startsWith('json_') ? 'application/json' : undefined,
        responseSchema: isObject(schema) ? googleSchema(schema) : undefined,
        thinkingConfig: thought ? { thinkingBudget: thought.off ? 0 : thought.budget } : undefined,
      },
      tools: tools.length ? [{ functionDeclarations: tools }] : undefined,
      toolConfig: tools.length ? choice(request.tool_choice) : undefined,
      contents: turns(request.messages.filter((message) => !isSystem(message))),
    },
    complete,
    stream,
  }
}
