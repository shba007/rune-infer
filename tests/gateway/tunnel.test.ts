// A worker that the gateway cannot call opens one connection out, and is called down it.
import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { connect, type Socket } from 'node:net'
import {
  Fake,
  CLIENT_KEY,
  Gateway,
  REGISTRATION_KEY,
  completion,
  dataOf,
  eventually,
  events,
  failure,
  json,
  model,
  sleep,
  within,
} from './harness'

const TOKEN = 'token-of-this-connection'

/** The worker's side of the connection, in front of a fake worker that nobody else is told about. */
class Tunnel {
  readonly messages: any[] = []
  readonly closed: Promise<{ code: number }>
  private readonly control: WebSocket
  private readonly pipes: { data: WebSocket; local: Socket }[] = []
  private readonly opened: Promise<unknown>

  constructor(
    private readonly gateway: Gateway,
    private readonly fake: Fake,
    readonly name: string,
    private readonly instance = crypto.randomUUID(),
    private readonly key = REGISTRATION_KEY
  ) {
    this.control = this.socket('/v1/workers/connect')
    this.opened = new Promise((done, fail) => {
      this.control.addEventListener('open', done)
      this.control.addEventListener('error', () => fail(new Error('The connection was refused')))
    })
    this.closed = new Promise((done) => this.control.addEventListener('close', done))
    this.control.addEventListener('message', ({ data }) => {
      const message = JSON.parse(String(data))
      this.messages.push(message)
      if (message.type === 'open') this.pipe(message.id)
    })
  }

  private socket(path: string) {
    const headers = { authorization: `Bearer ${this.key}`, 'x-rune-worker-instance': this.instance }
    return new WebSocket(this.gateway.origin.replace('http', 'ws') + path, { headers } as any)
  }

  private pipe(id: string) {
    const data = this.socket(`/v1/workers/tunnel/${id}`)
    data.binaryType = 'nodebuffer'
    data.addEventListener('open', () => {
      const local = connect(Number(new URL(this.fake.origin).port), '127.0.0.1')
      this.pipes.push({ data, local })
      local.on('data', (chunk) => data.send(chunk as Uint8Array<ArrayBuffer>))
      local.on('close', () => data.close())
      local.on('error', () => data.close())
      data.addEventListener('message', (event) => local.write(event.data as Buffer))
      data.addEventListener('close', () => local.destroy())
    })
  }

  get url() {
    return `http://${this.name}.rune.internal/`
  }

  async register(models: (string | object)[]) {
    await within(this.opened, 'the connection opens')
    const seen = this.messages.filter((message) => message.type !== 'open').length
    this.control.send(
      JSON.stringify({
        url: this.url,
        api_key: TOKEN,
        models: models.map((entry) => (typeof entry === 'string' ? model(entry) : entry)),
      })
    )
    return eventually(
      () => this.messages.filter((message) => message.type !== 'open')[seen],
      (answer) => answer !== undefined
    )
  }

  listed() {
    return this.gateway.ask('/v1/workers').then(({ json }) => json.data.find((entry: any) => entry.url === this.url))
  }

  stop() {
    this.control.close()
    for (const { data, local } of this.pipes) {
      data.close()
      local.destroy()
    }
  }
}

// The Rust master has no such connection.
describe('a worker the gateway cannot call', () => {
  let gateway: Gateway
  let fake: Fake
  let tunnel: Tunnel

  beforeAll(async () => {
    gateway = await Gateway.start()
    fake = await Fake.start()
    tunnel = new Tunnel(gateway, fake, 'home-pc')
    expect(await tunnel.register(['chat', 'image', 'stream', 'refused'])).toEqual({ type: 'registered' })
  })

  afterAll(async () => {
    tunnel.stop()
    fake.stop()
    await gateway.stop()
  })

  test('is listed under its name', async () => {
    expect(await tunnel.listed()).toMatchObject({ model_ids: ['chat', 'image', 'stream', 'refused'] })
  })

  test('answers chat, and is asked with the key of this connection only', async () => {
    const answer = await gateway.chat('chat')
    expect(answer.status).toBe(200)
    expect(answer.json.choices[0].message.content).toBe('ok')
    expect(fake.about('"chat"').at(-1)!.headers.authorization).toBe(`Bearer ${TOKEN}`)
  })

  test('answers several requests at once', async () => {
    fake.when('slow-one', async (_, response) => {
      await sleep(200)
      response.end(JSON.stringify(completion('late')))
    })
    const started = performance.now()
    const answers = await Promise.all([1, 2, 3, 4].map(() => gateway.chat('chat', { user: 'slow-one' })))
    expect(answers.map((answer) => answer.status)).toEqual([200, 200, 200, 200])
    expect(performance.now() - started).toBeLessThan(700)
  })

  test('streams', async () => {
    fake.when('"stream"', events('data: {"choices":[{"delta":{"content":"a"}}]}\n\n', 'data: [DONE]\n\n'))
    const answer = await gateway.chat('stream', { stream: true })
    expect(dataOf(answer.text)[0].choices[0].delta.content).toBe('a')
  })

  test('takes and returns large bodies', async () => {
    const picture = 'x'.repeat(5_000_000)
    fake.when('images', json({ created: 1, data: [{ b64_json: picture }] }))
    const answer = await gateway.post('/v1/images/generations', { model: 'image', prompt: picture })
    expect(answer.status).toBe(200)
    expect(answer.json.data[0].b64_json.length).toBe(picture.length)
    expect(fake.about('images/generations').at(-1)!.json.prompt.length).toBe(picture.length)
  })

  test("passes on the worker's refusal", async () => {
    fake.when('"refused"', failure(422))
    expect((await gateway.chat('refused')).status).toBe(422)
  })

  test('is refused with a wrong key', async () => {
    const stranger = new Tunnel(gateway, fake, 'stranger', crypto.randomUUID(), 'wrong')
    await expect(stranger.register(['x'])).rejects.toThrow('refused')
  })

  test('cannot lose its name to another computer while it is connected', async () => {
    const other = new Tunnel(gateway, fake, 'home-pc')
    expect(await other.register(['chat'])).toMatchObject({ type: 'error', code: 'worker_name_taken' })
    expect(await tunnel.listed()).toMatchObject({ model_ids: ['chat', 'image', 'stream', 'refused'] })
    other.stop()
  })

  test('cannot claim the address of a worker that is called directly', async () => {
    const answer = await gateway.register('http://home-pc.rune.internal', ['x'])
    expect(answer.status).toBe(400)
  })

  test('is gone as soon as it disconnects', async () => {
    const short = new Tunnel(gateway, fake, 'laptop')
    await short.register(['only-there'])
    short.stop()
    await eventually(
      () => short.listed(),
      (entry) => entry === undefined
    )
    expect((await gateway.chat('only-there')).status).toBeGreaterThanOrEqual(400)
  })
})

describe('live audio with a worker the gateway cannot call', () => {
  test('goes both ways', async () => {
    const gateway = await Gateway.start()
    const server = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      fetch: (request, server) => (server.upgrade(request) ? undefined : new Response(null, { status: 404 })),
      websocket: { message: (socket, message) => void socket.send(message) },
    })
    const tunnel = new Tunnel(gateway, { origin: `http://127.0.0.1:${server.port}` } as Fake, 'home-pc')
    await tunnel.register([model('talk', { live_speech_to_speech: true })])

    const headers = { authorization: `Bearer ${CLIENT_KEY}` }
    const client = new WebSocket(`${gateway.origin.replace('http', 'ws')}/v1/live/sessions`, { headers } as any)
    const received: unknown[] = []
    client.binaryType = 'nodebuffer'
    client.addEventListener('message', ({ data }) => received.push(data))
    await within(new Promise((done) => client.addEventListener('open', done)), 'the session opens')
    client.send(JSON.stringify({ type: 'session.start', session: { model: 'talk' } }))
    client.send(new Uint8Array(6400).fill(7))
    await eventually(
      () => received.length,
      (count) => count === 2
    )
    expect((received[1] as Buffer).length).toBe(6400)

    client.close()
    tunnel.stop()
    server.stop(true)
    await gateway.stop()
  })
})
