import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import {
  Fake,
  Gateway,
  type Reply,
  SILENCE_MS,
  completion,
  eventually,
  json,
  readEvents,
  remote,
  sleep,
  within,
} from './harness'

let gateway: Gateway
let cloud: Fake
const fakes: Fake[] = []
const worker = async (id: string, reply: Reply) => {
  const started = await Fake.start(reply)
  fakes.push(started)
  await gateway.register(started.origin, [id])
  return started
}

beforeAll(async () => {
  cloud = await Fake.start()
  gateway = await Gateway.start({ catalog: [remote('cloud', 'custom', cloud.origin)] })
})
afterAll(async () => {
  await gateway?.stop()
  cloud?.stop()
  for (const started of fakes) started.stop()
})

const open = (model: string, init: RequestInit = {}, stream = true) =>
  gateway.fetch('/v1/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model, stream, messages: [] }),
    ...init,
  })
const gate = () => {
  let release = () => {}
  const opened = new Promise<void>((done) => (release = done))
  return { opened, release }
}
const sse = { 'content-type': 'text/event-stream' }

describe('streamed answers', () => {
  test('arrive as they are written, and unchanged', async () => {
    const { opened, release } = gate()
    const target = await worker('live', async (_, response) => {
      response.writeHead(200, { ...sse, 'cache-control': 'no-cache' })
      response.write('data: {"n":1}\n\n')
      await opened
      response.end(': comment\n\nevent: note\ndata: {"n":1.0,"t":"caf\\u00e9 \u{1F98A}"}\n\ndata: [DONE]\n\n')
    })
    const response = await within(open('live'), 'headers before the stream ends')
    expect(response.headers.get('content-type')).toBe('text/event-stream')
    const reader = readEvents(response)
    expect((await within(reader.next(), 'the first event')).value).toBe('data: {"n":1}')
    expect((await gateway.worker(target.origin)).active_requests).toBe(1)
    release()
    const rest: string[] = []
    for await (const event of reader) rest.push(event)
    expect(rest).toEqual([': comment', 'event: note\ndata: {"n":1.0,"t":"caf\\u00e9 \u{1F98A}"}', 'data: [DONE]'])
    await eventually(
      () => gateway.worker(target.origin),
      (state) => state.active_requests === 0
    )
  })

  test('survive an event that arrives in pieces', async () => {
    const event = Buffer.from('data: {"t":"caf\u00e9 \u{1F98A}"}\n\n')
    await worker('pieces', async (_, response) => {
      response.writeHead(200, sse)
      for (const byte of event) {
        response.write(Buffer.from([byte]))
        await sleep(1)
      }
      response.end()
    })
    expect(await (await open('pieces')).text()).toBe(event.toString())
  })

  test('end with an error, and no half event, when the worker is lost', async () => {
    const lost = await worker('broken', async (_, response) => {
      response.writeHead(200, sse)
      response.write('data: {"n":1}\n\ndata: {"n"')
      await sleep(100)
      response.socket!.destroy()
    })
    const spare = await worker('broken-spare', json(completion('never')))
    const answer = await gateway.chat('broken', { stream: true, fallback_models: ['broken-spare'] })
    expect(answer.status).toBe(200)
    const [sent, error] = answer.text.split('event: error\n')
    expect(sent).toBe('data: {"n":1}\n\n')
    expect(JSON.parse(error!.replace('data: ', '')).error.code).toBe('worker_disconnected')
    expect(lost.calls).toHaveLength(1)
    expect(spare.calls).toHaveLength(0)
  })
})

describe('a client that goes away', () => {
  test('stops a plain request on the worker', async () => {
    const target = await worker('cancel-plain', () => {})
    const client = new AbortController()
    const request = open('cancel-plain', { signal: client.signal }, false).catch(() => 'aborted')
    const [call] = await eventually(
      () => target.calls,
      (calls) => calls.length === 1
    )
    client.abort()
    expect(await request).toBe('aborted')
    await within(call!.abandoned, 'the worker sees the client leave')
    await eventually(
      () => gateway.worker(target.origin),
      (state) => state.active_requests === 0
    )
    expect(await gateway.record('/v1/chat/completions')).toBeUndefined()
    expect(
      await eventually(
        () => gateway.record('cancel-plain'),
        (record) => record?.phase !== 'in_flight'
      )
    ).toMatchObject({
      phase: 'cancelled',
      status: 499,
    })
  })

  test('stops a stream on the worker, even when it is silent', async () => {
    const target = await worker('cancel-stream', (_, response) => {
      response.writeHead(200, sse)
      response.write('data: {"n":1}\n\n')
    })
    const client = new AbortController()
    const response = await open('cancel-stream', { signal: client.signal })
    await readEvents(response).next()
    client.abort()
    await within(target.calls[0]!.abandoned, 'the worker sees the client leave')
    await eventually(
      () => gateway.worker(target.origin),
      (state) => state.active_requests === 0
    )
  })

  test('stops a request at the cloud provider', async () => {
    cloud.when('upstream-cloud', () => {})
    const client = new AbortController()
    const request = open('cloud', { signal: client.signal }, false).catch(() => 'aborted')
    const [call] = await eventually(
      () => cloud.calls,
      (calls) => calls.length === 1
    )
    client.abort()
    await request
    await within(call!.abandoned, 'the provider sees the client leave')
  })
})

// Loading a large model sends nothing for minutes, and web servers like to close quiet connections.
describe(`${SILENCE_MS / 1000} seconds of silence`, () => {
  const limit = SILENCE_MS + 30_000

  test.concurrent(
    'before an answer does not end the request',
    async () => {
      await worker('slow', async (call, response) => {
        await sleep(SILENCE_MS)
        json(completion('at last'))(call, response)
      })
      const answer = await gateway.chat('slow')
      expect(answer.status).toBe(200)
      expect(answer.json.choices[0].message.content).toBe('at last')
    },
    limit
  )

  test.concurrent(
    'in the middle of a stream does not end it',
    async () => {
      await worker('pause', async (_, response) => {
        response.writeHead(200, sse)
        response.write('data: {"n":1}\n\n')
        await sleep(SILENCE_MS)
        response.end('data: {"n":2}\n\n')
      })
      expect(await (await open('pause')).text()).toBe('data: {"n":1}\n\ndata: {"n":2}\n\n')
    },
    limit
  )
})
