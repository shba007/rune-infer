import { afterAll, beforeAll, expect, test } from 'bun:test'
import type { ServerWebSocket } from 'bun'
import { CLIENT_KEY, Gateway, SILENCE_MS, REPORTED_KEY, eventually, model, sleep, within } from './harness'

type Message = string | Buffer
type Socket = ServerWebSocket<unknown>

/** A worker that records live sessions and answers as told. */
class LiveWorker {
  readonly upgrades: Headers[] = []
  readonly received: Message[] = []
  readonly closed: Promise<{ code: number; reason: string }>
  readonly origin: string
  private readonly server

  constructor(answer: (socket: Socket, message: Message) => void = () => {}, accept = true) {
    let close: (value: { code: number; reason: string }) => void
    this.closed = new Promise((done) => (close = done))
    this.server = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      fetch: (request, server) => {
        if (new URL(request.url).pathname !== '/v1/live/sessions') return new Response(null, { status: 404 })
        this.upgrades.push(request.headers)
        if (accept && server.upgrade(request)) return undefined
        return new Response(null, { status: 503 })
      },
      websocket: {
        idleTimeout: 0,
        maxPayloadLength: 64 * 1024 * 1024,
        message: (socket, message) => {
          this.received.push(message)
          answer(socket, message)
        },
        close: (_, code, reason) => close({ code, reason }),
      },
    })
    this.origin = `http://127.0.0.1:${this.server.port}`
  }

  stop() {
    this.server.stop(true)
  }
}

/** A client whose messages can be awaited in order. */
class Client {
  readonly closed: Promise<{ code: number; reason: string }>
  private readonly socket: WebSocket
  private readonly queue: Message[] = []
  private waiting?: (message: Message) => void

  private constructor(headers: Record<string, string>) {
    this.socket = new WebSocket(`${gateway.origin.replace('http', 'ws')}/v1/live/sessions`, { headers } as any)
    this.socket.binaryType = 'nodebuffer'
    this.closed = new Promise((done) =>
      this.socket.addEventListener('close', ({ code, reason }) => done({ code, reason }))
    )
    this.socket.addEventListener('message', ({ data }) => {
      if (this.waiting) this.waiting(data)
      else this.queue.push(data)
      this.waiting = undefined
    })
  }

  static async open(headers: Record<string, string> = {}): Promise<Client> {
    const client = new Client({ authorization: `Bearer ${CLIENT_KEY}`, ...headers })
    await within(
      new Promise((done, fail) => {
        client.socket.addEventListener('open', done)
        client.socket.addEventListener('error', () => fail(new Error('The upgrade was refused')))
      }),
      'the live session opens'
    )
    return client
  }

  send(message: Message) {
    this.socket.send(message)
  }

  next(ms?: number): Promise<Message> {
    const queued = this.queue.shift()
    if (queued !== undefined) return Promise.resolve(queued)
    return within(new Promise((done) => (this.waiting = done)), 'the next live message', ms)
  }

  close(code?: number, reason?: string) {
    this.socket.close(code, reason)
  }
}

let gateway: Gateway
let owned: LiveWorker
const workers: LiveWorker[] = []
const echo = (socket: Socket, message: Message) => void socket.send(message)
const worker = async (id: string, ...args: ConstructorParameters<typeof LiveWorker>) => {
  const started = new LiveWorker(...args)
  workers.push(started)
  await gateway.register(started.origin, [model(id, { live_speech_to_speech: true })])
  return started
}
const start = (id: string) => JSON.stringify({ type: 'session.start', session: { model: id, scale: 1.0 } })
const codeOf = (message: Message) => JSON.parse(String(message)).error.code

beforeAll(async () => {
  owned = new LiveWorker(echo)
  workers.push(owned)
  gateway = await Gateway.start({ privateWorkers: [owned.origin] })
})
afterAll(async () => {
  await gateway?.stop()
  for (const started of workers) started.stop()
})

test('text and audio pass both ways, unchanged and in order', async () => {
  const target = await worker('talk', echo)
  const client = await Client.open()
  // Spacing and number format show whether the first message was rewritten.
  const first = '{ "type":"session.start", "session":{"model":"talk","scale":1.0} }'
  client.send(first)
  expect(await client.next()).toBe(first)
  const audio = Buffer.from(Array.from({ length: 7680 }, (_, index) => index % 251))
  client.send(audio)
  client.send('{"type":"input.end"}')
  expect(await client.next()).toEqual(audio)
  expect(await client.next()).toBe('{"type":"input.end"}')
  expect(target.upgrades[0]!.get('authorization')).toBe(`Bearer ${REPORTED_KEY}`)
  expect(target.upgrades[0]!.get('x-rune-master-relay')).toBe('1')
  expect((await gateway.worker(target.origin)).active_requests).toBe(1)
  client.close()
})

test('a message far larger than live audio needs never reaches the worker', async () => {
  const target = await worker('flood', echo)
  const client = await Client.open()
  client.send(start('flood'))
  await client.next()
  client.send(Buffer.alloc(8 * 1024 * 1024))
  await within(client.closed, 'the session ends')
  expect(target.received).toHaveLength(1)
})

test('closing is passed on in both directions, with its reason', async () => {
  const target = await worker('close', (socket, message) => {
    if (String(message).includes('finish')) socket.close(4001, 'finished')
    else socket.send('ready')
  })
  const leaving = await Client.open()
  leaving.send(start('close'))
  await leaving.next()
  leaving.close(4002, 'leaving')
  expect(await within(target.closed, 'the worker sees the client close')).toEqual({ code: 4002, reason: 'leaving' })

  const staying = await Client.open()
  staying.send(start('close'))
  await staying.next()
  staying.send('finish')
  expect(await within(staying.closed, 'the client sees the worker close')).toMatchObject({
    code: 4001,
    reason: 'finished',
  })
})

test('a lost worker is reported', async () => {
  await worker('lost', (socket) => socket.terminate())
  const client = await Client.open()
  client.send(start('lost'))
  expect(codeOf(await client.next())).toBe('worker_disconnected')
  await within(client.closed, 'the session ends')
})

test('a worker that refuses the session is reported', async () => {
  await worker('refuses', undefined, false)
  const client = await Client.open()
  client.send(start('refuses'))
  expect(codeOf(await client.next())).toBe('worker_unavailable')
})

test('a worker that is gone gets no more sessions', async () => {
  const target = await worker('gone', echo)
  target.stop()
  const client = await Client.open()
  client.send(start('gone'))
  expect(codeOf(await client.next())).toBe('worker_unavailable')
  await eventually(
    () => gateway.worker(target.origin),
    (found) => found === undefined
  )
})

test('needs a model that supports live sessions', async () => {
  const plain = new LiveWorker(echo)
  workers.push(plain)
  await gateway.register(plain.origin, ['text-only'])
  for (const first of [
    start('text-only'),
    start('absent'),
    '{"type":"other","session":{"model":"talk"}}',
    'nonsense',
  ]) {
    const client = await Client.open()
    client.send(first)
    expect(codeOf(await client.next())).toBe('model_unavailable')
  }
  expect(plain.upgrades).toHaveLength(0)
})

test('sensitive sessions stay on approved devices', async () => {
  const stranger = await worker('secret', echo)
  const refused = await Client.open({ 'x-rune-sensitive': '1' })
  refused.send(start('secret'))
  expect(codeOf(await refused.next())).toBe('model_unavailable')
  await gateway.register(owned.origin, [model('secret', { live_speech_to_speech: true })])
  for (let opened = 0; opened < 2; opened++) {
    const client = await Client.open({ 'x-rune-sensitive': '1' })
    client.send(start('secret'))
    expect(await client.next()).toBe(start('secret'))
    client.close()
  }
  expect(stranger.upgrades).toHaveLength(0)
})

test('the upgrade itself is refused without the key or with a wrong header', async () => {
  const refused: [Record<string, string>, number][] = [
    [{ authorization: 'Bearer wrong' }, 401],
    [{ 'x-rune-master-relay': '1' }, 400],
    [{ 'x-rune-local-only': '1' }, 400],
    [{ 'x-rune-sensitive': 'yes' }, 400],
  ]
  for (const [headers, status] of refused) {
    const answer = await gateway.ask('/v1/live/sessions', {
      headers: {
        connection: 'Upgrade',
        upgrade: 'websocket',
        'sec-websocket-version': '13',
        'sec-websocket-key': btoa('0123456789abcdef'),
        ...headers,
      },
    })
    expect(answer.status).toBe(status)
  }
})

test('an offer of HTTP/2 or a WebSocket elsewhere changes nothing', async () => {
  const offer = (upgrade: string) => gateway.ask('/health', { headers: { connection: 'Upgrade', upgrade } })
  expect((await offer('h2c')).json).toMatchObject({ status: 'ok' })
  expect((await offer('websocket')).status).not.toBe(101)
})

test(
  `${SILENCE_MS / 1000} seconds of silence do not end a session`,
  async () => {
    await worker('quiet', async (socket) => {
      await sleep(SILENCE_MS)
      socket.send('still here')
    })
    const client = await Client.open()
    client.send(start('quiet'))
    expect(await client.next(SILENCE_MS + 10_000)).toBe('still here')
    client.close()
  },
  SILENCE_MS + 30_000
)
