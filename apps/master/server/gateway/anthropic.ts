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
import { isObject } from './body'
import type { CloudModel } from './config'

const FINISH: Record<string, string> = { tool_use: 'tool_calls', max_tokens: 'length', refusal: 'content_filter' }
const finishOf = (reason: string) => FINISH[reason] ?? 'stop'

const usageOf = (usage: any): Usage => ({
  prompt:
    (usage?.input_tokens ?? 0) + (usage?.cache_read_input_tokens ?? 0) + (usage?.cache_creation_input_tokens ?? 0),
  completion: usage?.output_tokens ?? 0,
  cached: usage?.cache_read_input_tokens ?? 0,
})

function input(text: string): object {
  try {
    const value: unknown = JSON.parse(text)
    return isObject(value) ? value : {}
  } catch {
    return {}
  }
}

function picture(url: string): object {
  const media = fromDataUri(url)
  if (media) return { type: 'base64', media_type: media.type, data: media.data }
  if (/^https?:/.test(url)) return { type: 'url', url }
  throw new Unsupported('A picture must be a data URI or a web address')
}

function turn(message: Message): object {
  const text = textOf(message)
  if (message.role === 'tool') {
    return { role: 'user', content: [{ type: 'tool_result', tool_use_id: message.tool_call_id ?? '', content: text }] }
  }
  const content: object[] = text.trim() ? [{ type: 'text', text }] : []
  if (message.role === 'assistant') {
    for (const { id, function: call } of message.tool_calls ?? []) {
      content.push({ type: 'tool_use', id, name: call.name, input: input(call.arguments) })
    }
    return { role: 'assistant', content }
  }
  for (const part of Array.isArray(message.content) ? message.content : []) {
    if (part.image_url) content.push({ type: 'image', source: picture(part.image_url.url) })
    if (part.video_url || part.input_audio) throw new Unsupported('Anthropic models take text and pictures only')
  }
  return { role: 'user', content }
}

function outputRule({ response_format: format }: ChatRequest): string[] {
  const rule = 'You must output ONLY a valid JSON object'
  const plain = 'without any markdown formatting, backticks, or commentary'
  if (format?.type === 'json_object') return [`${rule} ${plain}.`]
  if (format?.type !== 'json_schema') return []
  return [`${rule} strictly matching this schema ${plain}:\n${JSON.stringify(format.json_schema?.schema, null, 2)}`]
}

function choice(value: ChatRequest['tool_choice']): object | undefined {
  if (!value) return undefined
  if (typeof value === 'object') return { type: 'tool', name: value.function.name }
  return { type: value === 'required' ? 'any' : value }
}

function complete(reply: any): Completion {
  const blocks: any[] = Array.isArray(reply?.content) ? reply.content : []
  const joined = (type: string, field: string) =>
    blocks.flatMap((block) => (block.type === type ? (block[field] ?? '') : [])).join('')
  return {
    text: joined('text', 'text'),
    reasoning: joined('thinking', 'thinking'),
    calls: blocks
      .filter((block) => block.type === 'tool_use')
      .map(({ id, name, input }) => ({ id, name, arguments: JSON.stringify(input ?? {}) })),
    finish: finishOf(reply?.stop_reason),
    usage: usageOf(reply?.usage),
  }
}

async function* stream(events: AsyncIterable<any>): AsyncGenerator<Piece> {
  let usage: any = {}
  let finish = 'stop'
  let call = -1
  for await (const event of events) {
    switch (event.type) {
      case 'message_start':
        usage = { ...event.message?.usage }
        break
      case 'content_block_start':
        if (event.content_block?.type === 'tool_use') {
          yield { call: ++call, id: event.content_block.id, name: event.content_block.name, arguments: '' }
        }
        break
      case 'content_block_delta': {
        const { delta } = event
        if (delta?.type === 'text_delta') yield { text: delta.text }
        if (delta?.type === 'thinking_delta') yield { reasoning: delta.thinking }
        if (delta?.type === 'input_json_delta') yield { call, arguments: delta.partial_json }
        break
      }
      case 'message_delta':
        finish = finishOf(event.delta?.stop_reason)
        Object.assign(usage, event.usage)
        break
      case 'message_stop':
        yield { finish, usage: usageOf(usage) }
        return
      case 'error':
        yield {
          error: {
            message: event.error?.message ?? 'The provider failed',
            code: event.error?.type ?? 'anthropic_error',
          },
        }
        return
    }
  }
}

export function toAnthropic({ remote }: CloudModel, request: ChatRequest): Translation {
  const system = [...request.messages.filter(isSystem).map(textOf), ...outputRule(request)].filter(Boolean)
  const tools = (request.tools ?? []).flatMap(({ function: tool }) =>
    tool
      ? [{ name: tool.name, description: tool.description ?? '', input_schema: tool.parameters ?? { type: 'object' } }]
      : []
  )
  const thought = thinking(request)
  let maxTokens = request.max_tokens ?? 4096
  if (thought && !thought.off && maxTokens <= thought.budget) maxTokens = thought.budget + 4096
  return {
    path: '/messages',
    headers: { 'x-api-key': remote.api_key, 'anthropic-version': '2023-06-01' },
    body: {
      model: remote.upstream_model,
      max_tokens: maxTokens,
      stream: request.stream ?? false,
      system: system.length ? system.join('\n\n') : undefined,
      // While it thinks, the provider accepts no other temperature and no top_k.
      temperature: thought && !thought.off ? 1 : (request.temperature ?? undefined),
      top_p: request.top_p ?? undefined,
      top_k: (!thought || thought.off) && request.top_k && request.top_k > 0 ? request.top_k : undefined,
      stop_sequences: request.stop?.length ? [request.stop].flat() : undefined,
      thinking: thought
        ? thought.off
          ? { type: 'disabled' }
          : { type: 'enabled', budget_tokens: thought.budget }
        : (request.thinking ?? undefined),
      tools: tools.length ? tools : undefined,
      tool_choice: tools.length ? choice(request.tool_choice) : undefined,
      messages: request.messages.filter((message) => !isSystem(message)).map(turn),
    },
    complete,
    stream,
  }
}
