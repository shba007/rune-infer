import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { Fake, Gateway, PROVIDER_KEY, completion, dataOf, events, failure, json, remote, sleep } from './harness'

let gateway: Gateway
let provider: Fake
let elsewhere: Fake
let worker: Fake

beforeAll(async () => {
  provider = await Fake.start()
  elsewhere = await Fake.start()
  worker = await Fake.start()
  const custom = (id: string, limits: object = {}, entry: object = {}) =>
    remote(id, 'custom', provider.origin, { rate_limit: { max_retries: 0, retry_delay_ms: 10, ...limits } }, entry)
  gateway = await Gateway.start({
    catalog: [
      remote('gpt', 'openai', `${provider.origin}/v1/`),
      remote('router', 'openrouter', `${provider.origin}/router`),
      remote('claude', 'anthropic', `${provider.origin}/anthropic`),
      remote('gemini', 'google', `${provider.origin}/google`),
      custom('tuned', {}, { sampling: { temperature: 0.25, max_tokens: 99, reasoning_effort: 'low' } }),
      custom('retry', { max_retries: 3 }),
      custom('gives-up', { max_retries: 1 }),
      custom('per-minute', { requests_per_minute: 2, queue_timeout_seconds: 1 }),
      custom('one-at-a-time', { max_concurrent: 1, queue_timeout_seconds: 1 }),
      ...['schema', 'error', 'redirects', 'spare'].map((id) => custom(id)),
    ],
  })
  await gateway.register(worker.origin, ['local-spare'])
})
afterAll(async () => {
  await gateway?.stop()
  for (const fake of [provider, elsewhere, worker]) fake?.stop()
})

/** Google's own value for a tool call that it did not sign. */
const UNSIGNED = 'skip_thought_signature_validator'
const picture = 'data:image/png;base64,iVBORw0KGgo='
const schema = {
  type: 'object',
  properties: { city: { type: 'string' }, days: { type: 'integer', exclusiveMinimum: 0 } },
  required: ['city'],
  additionalProperties: false,
}
const tools = [{ type: 'function', function: { name: 'weather', description: 'Look it up', parameters: schema } }]
/** Every kind of message a client can send. */
const conversation = {
  messages: [
    { role: 'system', content: 'Be brief' },
    {
      role: 'user',
      content: [
        { type: 'text', text: 'What is this?' },
        { type: 'image_url', image_url: { url: picture } },
      ],
    },
    {
      role: 'assistant',
      content: 'Checking',
      tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'weather', arguments: '{"city":"Oslo"}' } }],
    },
    { role: 'tool', tool_call_id: 'call_1', name: 'weather', content: 'Rain' },
    { role: 'user', content: 'Thanks' },
  ],
  tools,
  temperature: 0.5,
  top_p: 0.9,
  max_tokens: 100,
}
const last = (id: string) => provider.about(`upstream-${id}`).at(-1)!
const message = (answer: { json: any }) => answer.json.choices[0].message
const calls = (answer: { text: string }) =>
  dataOf(answer.text).flatMap((chunk) => chunk.choices?.[0]?.delta?.tool_calls ?? [])
const written = (answer: { text: string }) =>
  dataOf(answer.text)
    .map((chunk) => chunk.choices?.[0]?.delta?.content ?? '')
    .join('')
const ending = (answer: { text: string }) =>
  dataOf(answer.text)
    .map((chunk) => chunk.choices?.[0]?.finish_reason)
    .findLast(Boolean)

describe('every cloud answer', () => {
  test('says which model answered and where', async () => {
    const answer = await gateway.chat('gpt')
    expect(answer.status).toBe(200)
    expect(Object.fromEntries(answer.headers)).toMatchObject({
      'x-model-served': 'gpt',
      'x-model-execution': 'upstream',
      'x-model-provider': 'openai',
      'x-model-upstream-id': 'upstream-gpt',
      'x-model-locality': 'cloud',
      'x-rune-placement': 'cloud',
    })
  })

  test('uses the key from the environment and never shows it', async () => {
    provider.when('upstream-error', failure(401))
    const answer = await gateway.chat('error')
    expect(last('error').headers.authorization).toBe(`Bearer ${PROVIDER_KEY}`)
    expect(answer.text).not.toContain(PROVIDER_KEY)
    expect(JSON.stringify([...answer.headers])).not.toContain(PROVIDER_KEY)
    expect(await gateway.log()).not.toContain(PROVIDER_KEY)
  })

  test('a redirect does not take the key to another host', async () => {
    provider.when('upstream-redirects', (_, response) => {
      response.writeHead(307, { location: elsewhere.origin })
      response.end()
    })
    expect((await gateway.chat('redirects')).status).toBeGreaterThanOrEqual(500)
    expect(elsewhere.calls).toHaveLength(0)
  })

  test('a malformed chat is refused before the provider sees it', async () => {
    const before = provider.calls.length
    const answer = await gateway.post('/v1/chat/completions', { model: 'gpt', messages: 'hello' })
    expect(answer.status).toBe(400)
    expect(answer.json.error.code).toBe('invalid_request')
    expect(provider.calls.length).toBe(before)
  })

  test('uses the settings from the catalog unless the request has its own', async () => {
    await gateway.chat('tuned')
    expect(last('tuned').json).toMatchObject({ temperature: 0.25, max_tokens: 99, reasoning_effort: 'low' })
    await gateway.chat('tuned', { temperature: 1, max_completion_tokens: 5, reasoning_effort: 'high' })
    expect(last('tuned').json).toMatchObject({ temperature: 1, max_tokens: 5, reasoning_effort: 'high' })
  })
})

describe('OpenAI and compatible providers', () => {
  test('receive the request with their own model name', async () => {
    const answer = await gateway.chat('gpt', { ...conversation, tool_choice: 'auto', top_k: 20, min_p: 0.1 })
    const call = last('gpt')
    expect(call.url).toBe('/v1/chat/completions')
    expect(call.json).toMatchObject({
      ...conversation,
      model: 'upstream-gpt',
      stream: false,
      tool_choice: 'auto',
      top_k: 20,
      min_p: 0.1,
    })
    expect(message(answer).content).toBe('ok')
    expect(answer.json.usage).toMatchObject({ prompt_tokens: 3, completion_tokens: 2 })
  })

  test('return tool calls', async () => {
    const tool_calls = [{ id: 'c', type: 'function', function: { name: 'weather', arguments: '{"city":"Oslo"}' } }]
    provider.when(
      'upstream-gpt',
      json(
        completion('', {
          choices: [
            { index: 0, message: { role: 'assistant', content: null, tool_calls }, finish_reason: 'tool_calls' },
          ],
        })
      )
    )
    const answer = await gateway.chat('gpt', { tools })
    expect(message(answer).tool_calls).toEqual(tool_calls)
    expect(answer.json.choices[0].finish_reason).toBe('tool_calls')
  })

  test('stream', async () => {
    const chunk = (content: string) =>
      `data: {"id":"x","choices":[{"index":0,"delta":{"content":"${content}"}}]}\r\n\r\n`
    provider.when(
      'upstream-gpt',
      events(
        ': ping\n\n',
        chunk('Hel'),
        chunk('lo \u{1F98A}'),
        'data: {"choices":[],"usage":{"total_tokens":9}}\n\ndata: [DONE]\n\n'
      )
    )
    const answer = await gateway.chat('gpt', { stream: true, stream_options: { include_usage: true } })
    expect(last('gpt').json).toMatchObject({ stream: true, stream_options: { include_usage: true } })
    expect(answer.headers.get('content-type')).toBe('text/event-stream')
    expect(answer.headers.get('x-model-served')).toBe('gpt')
    expect(written(answer)).toBe('Hello \u{1F98A}')
    expect(dataOf(answer.text).at(-1).usage.total_tokens).toBe(9)
    expect(answer.text.trimEnd()).toEndWith('data: [DONE]')
  })

  test('are told when thinking is off', async () => {
    provider.when('upstream-gpt', json(completion('ok')))
    await gateway.chat('gpt', { thinking: { type: 'disabled' } })
    expect(last('gpt').json.reasoning_effort).toBe('none')
  })

  test('OpenRouter gets the application name it asks for', async () => {
    await gateway.chat('router')
    expect(last('router').url).toBe('/router/chat/completions')
    expect(last('router').headers).toMatchObject({ 'x-title': 'Rune Infer', 'http-referer': expect.any(String) })
  })
})

describe('Anthropic', () => {
  const reply = (content: object[], stop_reason = 'end_turn') =>
    json({ id: 'msg', type: 'message', content, stop_reason, usage: { input_tokens: 12, output_tokens: 4 } })

  test('receives a translated conversation', async () => {
    provider.when('upstream-claude', reply([{ type: 'text', text: 'Hello' }]))
    const answer = await gateway.chat('claude', conversation)
    const call = last('claude')
    expect(call.url).toBe('/anthropic/messages')
    expect(call.headers).toMatchObject({ 'x-api-key': PROVIDER_KEY, 'anthropic-version': '2023-06-01' })
    expect(call.headers.authorization).toBeUndefined()
    expect(call.json).toEqual({
      model: 'upstream-claude',
      max_tokens: 100,
      stream: false,
      system: 'Be brief',
      temperature: 0.5,
      top_p: 0.9,
      tools: [{ name: 'weather', description: 'Look it up', input_schema: schema }],
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'What is this?' },
            { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'iVBORw0KGgo=' } },
          ],
        },
        {
          role: 'assistant',
          content: [
            { type: 'text', text: 'Checking' },
            { type: 'tool_use', id: 'call_1', name: 'weather', input: { city: 'Oslo' } },
          ],
        },
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_1', content: 'Rain' }] },
        { role: 'user', content: [{ type: 'text', text: 'Thanks' }] },
      ],
    })
    expect(answer.json).toMatchObject({
      object: 'chat.completion',
      model: 'claude',
      choices: [{ index: 0, message: { role: 'assistant', content: 'Hello' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 12, completion_tokens: 4, total_tokens: 16 },
    })
  })

  test('returns tool calls and says when the answer was cut short', async () => {
    provider.when(
      'upstream-claude',
      reply([{ type: 'tool_use', id: 't1', name: 'weather', input: { city: 'Oslo' } }], 'tool_use')
    )
    const called = await gateway.chat('claude', { tools })
    expect(message(called).tool_calls).toEqual([
      { id: 't1', type: 'function', function: { name: 'weather', arguments: '{"city":"Oslo"}' } },
    ])
    expect(called.json.choices[0].finish_reason).toBe('tool_calls')
    provider.when('upstream-claude', reply([{ type: 'text', text: 'Hel' }], 'max_tokens'))
    expect((await gateway.chat('claude')).json.choices[0].finish_reason).toBe('length')
  })

  test('gets a thinking budget with room for the answer', async () => {
    provider.when('upstream-claude', reply([{ type: 'text', text: 'ok' }]))
    const budgets: [object, number][] = [
      [{ reasoning_effort: 'low' }, 1024],
      [{ reasoning_effort: 'medium' }, 4096],
      [{ reasoning_effort: 'high' }, 16384],
      [{ thinking: { type: 'enabled', budget_tokens: 2000 } }, 2000],
    ]
    for (const [request, budget_tokens] of budgets) {
      await gateway.chat('claude', { ...request, max_tokens: 500 })
      const sent = last('claude').json
      expect(sent.thinking).toEqual({ type: 'enabled', budget_tokens })
      expect(sent.max_tokens).toBeGreaterThan(budget_tokens)
      expect(sent.temperature).toBe(1)
    }
    await gateway.chat('claude', { reasoning_effort: 'none' })
    expect(last('claude').json.thinking).toEqual({ type: 'disabled' })
  })

  const stream = (...list: object[]) => events(...list.map((event) => `event: x\ndata: ${JSON.stringify(event)}\n\n`))
  const delta = (value: object) => ({ type: 'content_block_delta', index: 0, delta: value })

  test('streams text, thinking and tool calls', async () => {
    provider.when(
      'upstream-claude',
      stream(
        { type: 'message_start', message: { usage: { input_tokens: 12 } } },
        delta({ type: 'thinking_delta', thinking: 'Hmm' }),
        delta({ type: 'text_delta', text: 'Hel' }),
        delta({ type: 'text_delta', text: 'lo' }),
        { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 't1', name: 'weather' } },
        delta({ type: 'input_json_delta', partial_json: '{"city":' }),
        delta({ type: 'input_json_delta', partial_json: '"Oslo"}' }),
        { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 7 } },
        { type: 'message_stop' }
      )
    )
    const answer = await gateway.chat('claude', { stream: true, tools })
    const chunks = dataOf(answer.text)
    expect(chunks.every((chunk) => chunk.object === 'chat.completion.chunk' && chunk.model === 'claude')).toBe(true)
    expect(chunks[0].choices[0].delta.role).toBe('assistant')
    expect(chunks.map((chunk) => chunk.choices[0].delta.reasoning_content ?? '').join('')).toBe('Hmm')
    expect(written(answer)).toBe('Hello')
    expect(calls(answer)[0]).toMatchObject({ index: 0, id: 't1', function: { name: 'weather' } })
    expect(
      calls(answer)
        .map((call) => call.function.arguments)
        .join('')
    ).toBe('{"city":"Oslo"}')
    expect(ending(answer)).toBe('tool_calls')
    expect(chunks.at(-1).usage.completion_tokens).toBe(7)
    expect(answer.text.trimEnd()).toEndWith('data: [DONE]')
  })
})

describe('Google', () => {
  const candidate = (parts: object[], extra: object = {}) => ({
    candidates: [{ content: { parts }, ...extra }],
    usageMetadata: { promptTokenCount: 12, candidatesTokenCount: 4 },
  })

  test('receives a translated conversation', async () => {
    provider.when('upstream-gemini', json(candidate([{ text: 'Hel' }, { text: 'lo' }], { finishReason: 'STOP' })))
    const answer = await gateway.chat('gemini', {
      ...conversation,
      response_format: { type: 'json_object' },
      reasoning_effort: 'low',
    })
    // The provider's text is not JSON, and that is checked further down.
    expect(answer.status).toBe(502)
    const call = last('gemini')
    // The address ends up in logs, so the key must not be in it.
    expect(call.url).toBe('/google/models/upstream-gemini:generateContent')
    expect(call.headers['x-goog-api-key']).toBe(PROVIDER_KEY)
    expect(call.json).toEqual({
      systemInstruction: { parts: [{ text: 'Be brief' }] },
      generationConfig: {
        temperature: 0.5,
        topP: 0.9,
        maxOutputTokens: 100,
        responseMimeType: 'application/json',
        thinkingConfig: { thinkingBudget: 1024 },
      },
      // Google refuses schema keywords it does not know.
      tools: [
        {
          functionDeclarations: [
            {
              name: 'weather',
              description: 'Look it up',
              parameters: {
                type: 'object',
                properties: { city: { type: 'string' }, days: { type: 'integer', minimum: 0 } },
                required: ['city'],
              },
            },
          ],
        },
      ],
      contents: [
        {
          role: 'user',
          parts: [{ text: 'What is this?' }, { inlineData: { mimeType: 'image/png', data: 'iVBORw0KGgo=' } }],
        },
        {
          role: 'model',
          parts: [
            { text: 'Checking' },
            { functionCall: { name: 'weather', args: { city: 'Oslo' } }, thoughtSignature: UNSIGNED },
          ],
        },
        {
          role: 'user',
          parts: [{ functionResponse: { name: 'weather', response: { name: 'weather', content: 'Rain' } } }],
        },
        { role: 'user', parts: [{ text: 'Thanks' }] },
      ],
    })
  })

  test('returns text and tool calls', async () => {
    const text = await gateway.chat('gemini')
    expect(message(text).content).toBe('Hello')
    expect(text.json.usage).toMatchObject({ prompt_tokens: 12, completion_tokens: 4 })
    provider.when('upstream-gemini', json(candidate([{ functionCall: { name: 'weather', args: { city: 'Oslo' } } }])))
    const called = await gateway.chat('gemini', { tools })
    expect(message(called).tool_calls[0]).toMatchObject({
      id: expect.any(String),
      type: 'function',
      function: { name: 'weather', arguments: '{"city":"Oslo"}' },
    })
    expect(called.json.choices[0].finish_reason).toBe('tool_calls')
  })

  test('streams', async () => {
    const event = (value: object) => `data: ${JSON.stringify(value)}\r\n\r\n`
    provider.when(
      'upstream-gemini',
      events(event(candidate([{ text: 'Hel' }])), event(candidate([{ text: 'lo' }], { finishReason: 'MAX_TOKENS' })))
    )
    const answer = await gateway.chat('gemini', { stream: true })
    expect(last('gemini').url).toBe('/google/models/upstream-gemini:streamGenerateContent?alt=sse')
    expect(written(answer)).toBe('Hello')
    expect(ending(answer)).toBe('length')
    expect(dataOf(answer.text).at(-1).usage).toMatchObject({ prompt_tokens: 12, completion_tokens: 4 })
    expect(answer.text.trimEnd()).toEndWith('data: [DONE]')
  })
})

describe('structured output', () => {
  const format = (value: object) => ({
    response_format: { type: 'json_schema', json_schema: { name: 'trip', schema: value } },
  })

  test('passes when it matches the schema', async () => {
    provider.when('upstream-schema', json(completion('{"city":"Oslo","days":2}')))
    const answer = await gateway.chat('schema', format(schema))
    expect(answer.status).toBe(200)
    expect(JSON.parse(message(answer).content)).toEqual({ city: 'Oslo', days: 2 })
  })

  test('is an error when it does not, and the next model gets a try', async () => {
    for (const content of ['{"days":2}', '{"city":"Oslo","days":0}', '{"city":"Oslo","extra":1}', 'Oslo', '{"city":']) {
      provider.when('upstream-schema', json(completion(content)))
      const answer = await gateway.chat('schema', format(schema))
      expect(answer.status).toBe(502)
      expect(answer.json.error.code).toBe('structured_output_invalid')
    }
    const before = worker.calls.length
    expect((await gateway.chat('schema', { ...format(schema), fallback_models: ['local-spare'] })).status).toBe(200)
    expect(worker.calls.length).toBe(before + 1)
  })

  test('json_object needs an object', async () => {
    provider.when('upstream-schema', json(completion('[1]')))
    const object = { response_format: { type: 'json_object' } }
    expect((await gateway.chat('schema', object)).status).toBe(502)
    provider.when('upstream-schema', json(completion('{}')))
    expect((await gateway.chat('schema', object)).status).toBe(200)
  })

  test('refuses what cannot be checked, without calling the provider', async () => {
    const before = provider.calls.length
    const refused: [object, string][] = [
      [format({ type: 'nonsense' }), 'invalid_json_schema'],
      [{ response_format: { type: 'json_schema', json_schema: { name: 'empty' } } }, 'invalid_json_schema'],
      [{ ...format(schema), stream: true }, 'unsupported_response_format'],
    ]
    for (const [request, code] of refused) {
      const answer = await gateway.chat('schema', request)
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe(code)
    }
    expect(provider.calls.length).toBe(before)
  })
})

describe('a provider in trouble', () => {
  test('is asked again after a passing failure', async () => {
    const answers = [failure(503), failure(429), json(completion('third time'))]
    provider.when('upstream-retry', (call, response) => answers.shift()!(call, response))
    const answer = await gateway.chat('retry')
    expect(answer.status).toBe(200)
    expect(message(answer).content).toBe('third time')
    expect(provider.about('upstream-retry')).toHaveLength(3)
  })

  test('is not asked forever', async () => {
    provider.when('upstream-gives-up', failure(503))
    expect((await gateway.chat('gives-up')).status).toBe(503)
    expect(provider.about('upstream-gives-up')).toHaveLength(2)
  })

  test('is not asked again when the request is wrong', async () => {
    provider.when('upstream-retry', failure(400))
    const before = provider.about('upstream-retry').length
    const answer = await gateway.chat('retry', { fallback_models: ['spare'] })
    expect(answer.status).toBe(400)
    expect(answer.json.error.message).toContain('fake 400')
    expect(provider.about('upstream-retry')).toHaveLength(before + 1)
    expect(provider.about('upstream-spare')).toHaveLength(0)
  })

  test.each([401, 403, 404])('passes %d on, after trying the next model', async (status) => {
    provider.when('upstream-error', failure(status))
    expect((await gateway.chat('error')).status).toBe(status)
    const answer = await gateway.chat('error', { fallback_models: ['spare'] })
    expect(answer.status).toBe(200)
    expect(answer.headers.get('x-model-served')).toBe('spare')
  })
})

describe('limits set in the catalog', () => {
  test('requests per minute', async () => {
    expect((await gateway.chat('per-minute')).status).toBe(200)
    expect((await gateway.chat('per-minute')).status).toBe(200)
    const answer = await gateway.chat('per-minute')
    expect(answer.status).toBe(429)
    expect(answer.json.error.code).toBe('rate_limit_exceeded')
    expect(provider.about('upstream-per-minute')).toHaveLength(2)
  })

  test('requests at the same time: one waits, then gives up', async () => {
    let hold = 600
    provider.when('upstream-one-at-a-time', async (call, response) => {
      await sleep(hold)
      json(completion('ok'))(call, response)
    })
    const pair = () => Promise.all([gateway.chat('one-at-a-time'), gateway.chat('one-at-a-time')])
    expect((await pair()).map((answer) => answer.status)).toEqual([200, 200])
    hold = 2000
    const statuses = (await pair()).map((answer) => answer.status).sort()
    expect(statuses).toEqual([200, 429])
    expect(provider.about('upstream-one-at-a-time')).toHaveLength(3)
  })
})

// Mistakes in the Rust master that a new gateway should not copy.
describe('provider details', () => {
  test('letters split between two network packets stay whole', async () => {
    const bytes = Buffer.from('data: {"choices":[{"index":0,"delta":{"content":"\u{1F98A}"}}]}\n\ndata: [DONE]\n\n')
    const middle = bytes.indexOf(0xf0) + 2
    provider.when('upstream-gpt', async (_, response) => {
      response.writeHead(200, { 'content-type': 'text/event-stream' })
      response.write(bytes.subarray(0, middle))
      await sleep(100)
      response.end(bytes.subarray(middle))
    })
    expect(written(await gateway.chat('gpt', { stream: true }))).toBe('\u{1F98A}')
  })

  test('settings such as seed and stop reach the provider', async () => {
    provider.when('upstream-gpt', json(completion('ok')))
    await gateway.chat('gpt', { seed: 7, stop: ['END'] })
    expect(last('gpt').json).toMatchObject({ seed: 7, stop: ['END'] })
  })

  test('a provider lost in the middle of a stream is reported', async () => {
    provider.when('upstream-gpt', async (_, response) => {
      response.writeHead(200, { 'content-type': 'text/event-stream' })
      response.write('data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}\n\n')
      await sleep(100)
      response.socket!.destroy()
    })
    expect((await gateway.chat('gpt', { stream: true })).text).toContain('event: error')
  })

  test('Anthropic streams count the prompt', async () => {
    const stream = [
      { type: 'message_start', message: { usage: { input_tokens: 12 } } },
      { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 7 } },
      { type: 'message_stop' },
    ]
    provider.when('upstream-claude', events(...stream.map((event) => `data: ${JSON.stringify(event)}\n\n`)))
    const answer = await gateway.chat('claude', { stream: true })
    expect(dataOf(answer.text).at(-1).usage).toMatchObject({ prompt_tokens: 12, completion_tokens: 7 })
  })

  test('Google answers end with the right reason', async () => {
    const reply = (part: object, finishReason: string) => ({
      candidates: [{ content: { parts: [part] }, finishReason }],
    })
    provider.when('upstream-gemini', json(reply({ text: 'Hel' }, 'MAX_TOKENS')))
    expect((await gateway.chat('gemini')).json.choices[0].finish_reason).toBe('length')
    const call = { functionCall: { name: 'weather', args: {} } }
    provider.when('upstream-gemini', events(`data: ${JSON.stringify(reply(call, 'STOP'))}\n\n`))
    expect(ending(await gateway.chat('gemini', { stream: true, tools }))).toBe('tool_calls')
  })

  test('Google sees the tool calls that its results answer', async () => {
    provider.when('upstream-gemini', json({ candidates: [{ content: { parts: [{ text: 'ok' }] } }] }))
    await gateway.chat('gemini', conversation)
    expect(last('gemini').json.contents[1].parts).toContainEqual({
      functionCall: { name: 'weather', args: { city: 'Oslo' } },
      thoughtSignature: UNSIGNED,
    })
  })

  test("Google's signature on a tool call comes back with the result, and results arrive together", async () => {
    const call = (city: string, extra = {}) => ({ functionCall: { name: 'weather', args: { city } }, ...extra })
    const parts = [call('Oslo', { thoughtSignature: 'c2lnbmVk' }), call('Rome')]
    provider.when('upstream-gemini', json({ candidates: [{ content: { parts }, finishReason: 'STOP' }] }))
    const { tool_calls } = message(await gateway.chat('gemini', { tools }))
    const results = tool_calls.map(({ id }: any) => ({ role: 'tool', tool_call_id: id, content: 'Rain' }))
    await gateway.chat('gemini', { tools, messages: [{ role: 'assistant', tool_calls }, ...results] })
    const [asked, answered] = last('gemini').json.contents
    expect(asked.parts).toEqual(parts)
    expect(answered.parts.map((part: any) => part.functionResponse.name)).toEqual(['weather', 'weather'])
  })

  test('Google keeps fields that are named like schema keywords, and shared definitions', async () => {
    const parameters = {
      type: 'object',
      properties: { id: { type: 'string', title: 'Id' }, title: { $ref: '#/$defs/Name' } },
      required: ['id', 'title'],
      $defs: { Name: { type: 'string', minLength: 1 } },
    }
    await gateway.chat('gemini', { tools: [{ type: 'function', function: { name: 'x', parameters } }] })
    expect(last('gemini').json.tools[0].functionDeclarations[0].parameters).toEqual({
      type: 'object',
      properties: { id: { type: 'string' }, title: { type: 'string', minLength: 1 } },
      required: ['id', 'title'],
    })
  })

  test('stop words and the choice of a tool reach every provider', async () => {
    const wanted = { tools, tool_choice: 'required', stop: 'END' }
    await gateway.chat('claude', wanted)
    expect(last('claude').json).toMatchObject({ tool_choice: { type: 'any' }, stop_sequences: ['END'] })
    await gateway.chat('gemini', wanted)
    expect(last('gemini').json).toMatchObject({
      toolConfig: { functionCallingConfig: { mode: 'ANY' } },
      generationConfig: { stopSequences: ['END'] },
    })
  })

  test('media a provider cannot be sent is refused, not left out', async () => {
    const said = (part: object) => ({ messages: [{ role: 'user', content: [part] }] })
    const sound = { type: 'input_audio', input_audio: { data: 'AAAA', format: 'wav' } }
    const linked = { type: 'image_url', image_url: { url: 'https://example.com/a.png' } }
    const refused: [string, object][] = [
      ['claude', sound],
      ['gemini', linked],
    ]
    for (const [model, part] of refused) {
      const answer = await gateway.chat(model, said(part))
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe('unsupported_content')
    }
  })

  test('a translated stream reports a lost or failing provider', async () => {
    const begin = 'data: {"type":"message_start","message":{}}\n\n'
    provider.when('upstream-claude', events(begin))
    const lost = await gateway.chat('claude', { stream: true })
    expect(lost.text).toContain('provider_disconnected')
    expect(lost.text).not.toContain('[DONE]')
    const failed = 'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n\n'
    provider.when('upstream-claude', events(begin, failed))
    expect((await gateway.chat('claude', { stream: true })).text).toContain('overloaded_error')
  })

  test('a tool call is accepted before the structured answer', async () => {
    const tool_calls = [{ id: 'c', type: 'function', function: { name: 'weather', arguments: '{}' } }]
    const called = { role: 'assistant', content: null, tool_calls }
    provider.when('upstream-schema', json({ choices: [{ index: 0, message: called, finish_reason: 'tool_calls' }] }))
    const answer = await gateway.chat('schema', { tools, response_format: { type: 'json_object' } })
    expect(message(answer).tool_calls).toEqual(tool_calls)
  })

  test('a schema cannot switch its own check off, or stop the master', async () => {
    const schema = { $async: true, type: 'object' }
    const answer = await gateway.chat('schema', {
      response_format: { type: 'json_schema', json_schema: { name: 'x', schema } },
    })
    expect(answer.json.error.code).toBe('invalid_json_schema')
    expect((await gateway.ask('/health')).status).toBe(200)
  })

  test('a stream counts as a request in progress until it ends', async () => {
    provider.when('upstream-one-at-a-time', async (_, response) => {
      response.writeHead(200, { 'content-type': 'text/event-stream' })
      response.write('data: {"choices":[]}\n\n')
      await sleep(2000)
      response.end('data: [DONE]\n\n')
    })
    const streaming = gateway.chat('one-at-a-time', { stream: true })
    await sleep(200)
    expect((await gateway.chat('one-at-a-time')).status).toBe(429)
    expect((await streaming).status).toBe(200)
  })
})
