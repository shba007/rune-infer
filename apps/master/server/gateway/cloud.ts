import { setTimeout as sleep } from 'node:timers/promises'
import type { IncomingMessage, OutgoingHttpHeaders } from 'node:http'
import { toAnthropic } from './anthropic'
import { isObject, parseJson, withMembers } from './body'
import {
  chatRequest,
  chunks,
  completionJson,
  eventData,
  thinking,
  type Translation,
  Unsupported,
  withDefaults,
} from './chat'
import { type CloudModel, defaults } from './config'
import { toGoogle } from './google'
import { limiterOf } from './limits'
import { log } from './log'
import { isEventStream, keptAlive, post, PROVIDER_LOST, Unreachable, type Upstream, wholeEvents } from './relay'
import { apiError, type Reply } from './reply'
import { outputCheck, outputProblem } from './structured'

const BASE_URLS = {
  openai: 'https://api.openai.com/v1',
  custom: 'https://api.openai.com/v1',
  openrouter: 'https://openrouter.ai/api/v1',
  anthropic: 'https://api.anthropic.com/v1',
  google: 'https://generativelanguage.googleapis.com/v1beta',
}
const PASSING_FAILURES = [429, 500, 502, 503, 504]
const MAX_ERROR_TEXT = 4096
const MAX_REPLY_BYTES = 32 * 1024 * 1024

/** One request in the provider's own format, and how to read what comes back. */
interface Prepared {
  path: string
  headers: OutgoingHttpHeaders
  body: string
  translation?: Translation
}

function toOpenAi({ remote, sampling }: CloudModel, request: Record<string, any>, text: string): Prepared {
  const { provider, upstream_model, api_key } = remote
  const wanted: Record<string, unknown> = { model: upstream_model, stream: request.stream ?? false }
  const { max_tokens: maxTokens, ...others } = sampling
  for (const [name, value] of Object.entries(others)) wanted[name] = request[name] ?? value
  if (provider === 'openai') {
    // OpenAI's newer models refuse the older name of this setting, and any thinking block.
    if (request.max_tokens == null) wanted.max_completion_tokens = request.max_completion_tokens ?? maxTokens
    wanted.thinking = null
  } else {
    wanted.max_tokens = request.max_tokens ?? request.max_completion_tokens ?? maxTokens
    wanted.max_completion_tokens = null
  }
  if (thinking(request)?.off) wanted.reasoning_effort = 'none'
  const changed = Object.entries(wanted).filter(([name, value]) => value !== request[name])
  return {
    path: '/chat/completions',
    headers: {
      authorization: `Bearer ${api_key}`,
      ...(provider === 'openrouter'
        ? { 'http-referer': 'https://github.com/shba007/rune-infer', 'x-title': 'Rune Infer' }
        : {}),
    },
    body: withMembers(text, Object.fromEntries(changed)),
  }
}

function prepare(model: CloudModel, request: Record<string, unknown>, text: string): Prepared | Reply {
  const { provider } = model.remote
  if (provider !== 'anthropic' && provider !== 'google') return toOpenAi(model, request, text)
  const parsed = chatRequest.safeParse(request)
  if (!parsed.success) {
    const [issue] = parsed.error.issues
    return apiError(400, 'invalid_request', `${issue!.path.join('.')}: ${issue!.message}`)
  }
  try {
    const translate = provider === 'anthropic' ? toAnthropic : toGoogle
    const translation = translate(model, withDefaults(parsed.data, model.sampling))
    return { ...translation, body: JSON.stringify(translation.body), translation }
  } catch (error) {
    if (error instanceof Unsupported) return apiError(400, 'unsupported_content', error.message)
    throw error
  }
}

async function errorText({ response, close }: Upstream): Promise<string> {
  let text = ''
  try {
    for await (const chunk of response) {
      text += chunk
      if (text.length > MAX_ERROR_TEXT) break
    }
  } catch {}
  close()
  return text.slice(0, MAX_ERROR_TEXT)
}

function pauseAsked(response: IncomingMessage): number | undefined {
  const value = response.headers['retry-after']
  if (!value) return undefined
  const ms = /^\d+$/.test(value) ? Number(value) * 1000 : Date.parse(value) - Date.now()
  return ms > 0 ? ms : undefined
}

/** Sends the request, and sends it again while the failure looks like it may pass. */
async function ask(model: CloudModel, prepared: Prepared, signal: AbortSignal): Promise<Upstream | Reply> {
  const { provider, base_url, rate_limit: limits } = model.remote
  const url = new URL((base_url ?? BASE_URLS[provider]).replace(/\/+$/, '') + prepared.path)
  const headers = { ...prepared.headers, 'content-type': 'application/json' }
  const body = Buffer.from(prepared.body)
  const deadline = performance.now() + limits.retry_timeout_seconds * 1000
  for (let attempt = 0; ; attempt++) {
    let upstream: Upstream
    try {
      upstream = await post(url, headers, body, signal)
    } catch (error) {
      const how =
        error instanceof Unreachable ? 'Could not reach the cloud provider' : 'The cloud provider gave no answer'
      return apiError(502, 'provider_unavailable', how)
    }
    const { response } = upstream
    const status = response.statusCode!
    if (status >= 200 && status <= 299) return upstream
    const asked = pauseAsked(response)
    const text = await errorText(upstream)
    const growing = limits.retry_delay_ms * 2 ** Math.min(attempt, 3) * (1 + Math.random() / 2)
    const wait = Math.max(growing, asked ?? 0)
    const again =
      PASSING_FAILURES.includes(status) && attempt < limits.max_retries && performance.now() + wait < deadline
    if (!again || signal.aborted) {
      if (status === 429) limiterOf(model).pause(asked)
      // A redirect is not followed, because it would take the key along.
      return apiError(status >= 400 ? status : 502, String(status), `The provider returned HTTP ${status}: ${text}`, {
        type: 'upstream_error',
      })
    }
    log('WARN', `${model.id}: the provider answered ${status}, asking again in ${Math.round(wait)} ms`)
    await sleep(wait, undefined, { signal }).catch(() => {})
  }
}

async function readAll(response: IncomingMessage): Promise<Buffer | undefined> {
  const parts: Buffer[] = []
  let length = 0
  try {
    for await (const chunk of response) {
      parts.push(chunk)
      length += chunk.length
      if (length > MAX_REPLY_BYTES) return undefined
    }
  } catch {
    return undefined
  }
  return Buffer.concat(parts)
}

/** Sends a chat to the model's provider and answers in the OpenAI format. */
export async function cloudChat(model: CloudModel, body: Buffer, signal: AbortSignal): Promise<Reply> {
  const request = parseJson(body)
  if (!isObject(request) || !Array.isArray(request.messages)) {
    return apiError(400, 'invalid_request', 'Expected an OpenAI-compatible chat request')
  }
  let check: ReturnType<typeof outputCheck>
  try {
    check = outputCheck(request.response_format)
  } catch (error) {
    return apiError(400, 'invalid_json_schema', `Invalid or unsupported response schema: ${(error as Error).message}`)
  }
  if (check && request.stream) {
    return apiError(400, 'unsupported_response_format', 'Checked structured output requires a non-streaming request')
  }
  const prepared = prepare(model, request, body.toString())
  if ('status' in prepared) return prepared

  const leave = await limiterOf(model).enter(signal)
  if (typeof leave === 'string') {
    return apiError(429, 'rate_limit_exceeded', `Model '${model.id}' cannot take this request: ${leave}`, {
      type: 'requests',
    })
  }
  let answer: Upstream | Reply
  try {
    answer = await ask(model, prepared, signal)
  } catch (error) {
    leave()
    throw error
  }
  if ('status' in answer) {
    leave()
    return answer
  }
  const { response } = answer
  const close = () => {
    answer.close?.()
    leave()
  }
  const { translation } = prepared
  const reply = (type: string, body: Reply['body']): Reply => ({
    status: 200,
    headers: {
      'content-type': type,
      'x-model-served': model.id,
      'x-model-locality': 'cloud',
      'x-model-execution': 'upstream',
      'x-model-provider': model.remote.provider,
      'x-model-upstream-id': model.remote.upstream_model,
    },
    body,
    close,
  })
  if (isEventStream(response)) {
    const events = translation
      ? chunks(model.id, translation.stream(eventData(response)))
      : wholeEvents(response, PROVIDER_LOST)
    return reply('text/event-stream', keptAlive(events, defaults.event_stream_keep_alive_seconds * 1000))
  }
  if (!translation && !check) return reply(response.headers['content-type'] ?? 'application/json', response)

  let whole = await readAll(response)
  close()
  if (!whole) return apiError(502, 'provider_unavailable', "The provider's answer could not be read")
  if (translation) {
    const value = parseJson(whole)
    if (!isObject(value)) return apiError(502, 'provider_unavailable', "The provider's answer is not JSON")
    whole = Buffer.from(completionJson(model.id, translation.complete(value)))
  }
  const problem = check && outputProblem(check, whole)
  if (problem) return apiError(502, 'structured_output_invalid', problem, { type: 'invalid_response_error' })
  return reply('application/json', whole)
}
