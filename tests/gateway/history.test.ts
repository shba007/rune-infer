import { afterAll, beforeAll, expect, test } from 'bun:test'
import { Fake, Gateway, completion, events, eventually, failure, json, remote } from './harness'

let gateway: Gateway
let worker: Fake

beforeAll(async () => {
  worker = await Fake.start()
  gateway = await Gateway.start({ catalog: [remote('cloud', 'custom', worker.origin)] })
  await gateway.register(worker.origin, ['plain', 'stream', 'measured', 'fails', 'trace'])
})
afterAll(async () => {
  await gateway?.stop()
  worker?.stop()
})

const finished = (model: string) =>
  eventually(
    () => gateway.record(model),
    (record) => record !== undefined && record.phase !== 'in_flight'
  )

test('a finished request shows its tokens and how it ended', async () => {
  worker.when('"plain"', json(completion('ok')))
  await gateway.chat('plain')
  expect(await finished('plain')).toMatchObject({
    endpoint: '/v1/chat/completions',
    method: 'POST',
    phase: 'completed',
    status: 200,
    prompt_tokens: 3,
    completion_tokens: 2,
    finish_reason: 'stop',
    latency_ms: expect.any(Number),
    started_ms: expect.any(Number),
  })
})

test('a stream is measured too, including the time to its first word', async () => {
  const chunk = (delta: object, extra = {}) =>
    `data: ${JSON.stringify({ choices: [{ index: 0, delta, ...extra }] })}\n\n`
  worker.when(
    '"stream"',
    events(
      chunk({ content: 'Hi' }),
      chunk({}, { finish_reason: 'length' }),
      'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7}}\n\ndata: [DONE]\n\n'
    )
  )
  await gateway.chat('stream', { stream: true })
  expect(await finished('stream')).toMatchObject({
    phase: 'completed',
    prompt_tokens: 11,
    completion_tokens: 7,
    finish_reason: 'length',
    first_token_ms: expect.any(Number),
  })
})

test("a worker's own measurements are used and not passed to the client", async () => {
  worker.when(
    '"measured"',
    json({ choices: [] }, 200, { 'x-rune-relay-metrics': '[4,30,1000]', 'x-rune-relay-timings': '[4,200,1000]' })
  )
  const answer = await gateway.chat('measured')
  expect(answer.headers.get('x-rune-relay-metrics')).toBeNull()
  expect(answer.headers.get('x-rune-relay-timings')).toBeNull()
  expect(await finished('measured')).toMatchObject({
    prompt_tokens: 4,
    completion_tokens: 30,
    generation_ms: 1000,
    tokens_per_second: 30,
    decode_measured: true,
    prompt_ms: 200,
    prompt_tokens_per_second: 20,
  })
})

test('a failure keeps its status and error code', async () => {
  worker.when('"fails"', failure(422))
  await gateway.chat('fails')
  expect(await finished('fails')).toMatchObject({ phase: 'failed', status: 422, error_code: 'fake_422' })
})

test('the newest request comes first, and answers are not cached', async () => {
  await gateway.chat('plain')
  const answer = await gateway.ask('/v1/telemetry')
  expect(answer.headers.get('cache-control')).toBe('no-store')
  expect(answer.json.limit).toBeGreaterThan(0)
  const ids = answer.json.data.map((record: any) => record.id)
  expect(ids).toEqual([...ids].sort((a, b) => b - a))
})

test('a trace shows the prompt and the reply as they were sent', async () => {
  const stream = 'data: {"choices":[{"index":0,"delta":{"content":"caf\u00e9"}}]}\n\ndata: [DONE]\n\n'
  worker.when('"trace"', events(stream))
  const body = '{"model":"trace","stream":true,"messages":[{"role":"user","content":"secret \u{1F98A}"}]}'
  await gateway.post('/v1/chat/completions', body)
  const { id } = await finished('trace')
  const trace = await gateway.ask(`/v1/telemetry/${id}/trace`)
  expect(trace.status).toBe(200)
  expect(trace.headers.get('cache-control')).toBe('no-store')
  expect(trace.json.request).toMatchObject({ data: body, complete: true })
  expect(trace.json.response).toMatchObject({ data: stream, complete: true })
  const absent = await gateway.ask('/v1/telemetry/999999/trace')
  expect(absent.status).toBe(404)
  expect(absent.json.error.code).toBe('trace_unavailable')
})

test('a cloud request is tracked under the name the caller used', async () => {
  worker.when('upstream-cloud', json(completion('hello')))
  await gateway.chat('cloud')
  expect(await finished('cloud')).toMatchObject({ phase: 'completed', prompt_tokens: 3, completion_tokens: 2 })
})

test("an engine's own trace is kept, and not passed to the client", async () => {
  const reported = { version: 1, engine: 'llama.cpp', prompt: 'the exact prompt' }
  const said = 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
  const comment = `: rune-model-trace ${btoa(JSON.stringify(reported))}\n\n`
  worker.when('"engine-trace"', events(said + comment, 'data: [DONE]\n\n'))
  await gateway.register(worker.origin, ['engine-trace'])
  const answer = await gateway.chat('engine-trace', { stream: true })
  expect(answer.text).toContain(said)
  expect(answer.text).toContain('[DONE]')
  expect(answer.text).not.toContain('rune-model-trace')
  const { id } = await finished('engine-trace')
  expect((await gateway.ask(`/v1/telemetry/${id}/trace`)).json.model_trace).toEqual(reported)
})
