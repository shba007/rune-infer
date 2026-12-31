// Starts the gateway as a separate program and gives it fake workers and cloud providers.
// Tests see only what goes in and out over the network, so any implementation can be tested.
import { randomBytes } from 'node:crypto'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type IncomingHttpHeaders, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const root = resolve(import.meta.dir, '../..')
// The built Nuxt master, unless another command is named.
const command = process.env.RUNE_GATEWAY_COMMAND ?? 'node apps/master/.output/server/index.mjs'

/** How long a slow model stays silent. Raise it to test limits of several minutes. */
export const SILENCE_MS = Number(process.env.RUNE_GATEWAY_SILENCE_SECONDS ?? 20) * 1000

export const CLIENT_KEY = randomBytes(24).toString('hex')
export const MASTER_KEY = randomBytes(24).toString('hex')
export const WORKER_KEY = randomBytes(24).toString('hex')
export const REPORTED_KEY = randomBytes(24).toString('hex')
export const PROVIDER_KEY = randomBytes(24).toString('hex')

export const sleep = (ms: number) => new Promise<void>((done) => setTimeout(done, ms))

/** Waits for something that happens after an answer, such as a count going back to zero. */
export async function eventually<T>(read: () => T | Promise<T>, accept: (value: T) => boolean, ms = 4000): Promise<T> {
  const deadline = Date.now() + ms
  for (;;) {
    const value = await read()
    if (accept(value)) return value
    if (Date.now() > deadline) throw new Error(`Still not true after ${ms} ms: ${JSON.stringify(value)}`)
    await sleep(25)
  }
}

export function within<T>(promise: Promise<T>, what: string, ms = 4000): Promise<T> {
  return Promise.race([
    promise,
    sleep(ms).then(() => {
      throw new Error(`Timed out after ${ms} ms: ${what}`)
    }),
  ])
}

export interface Call {
  method: string
  /** Path and query. */
  url: string
  headers: IncomingHttpHeaders
  body: Buffer
  text: string
  json: any
  /** Resolves when the caller goes away before the answer is complete. */
  abandoned: Promise<void>
}

export type Reply = (call: Call, response: ServerResponse) => unknown

export const json =
  (value: unknown, status = 200, headers: Record<string, string> = {}): Reply =>
  (_, response) => {
    response.writeHead(status, { 'content-type': 'application/json', ...headers })
    response.end(typeof value === 'string' ? value : JSON.stringify(value))
  }

export const failure = (status: number, headers: Record<string, string> = {}): Reply =>
  json({ error: { message: `fake ${status}`, type: 'fake', code: `fake_${status}` } }, status, headers)

export const events =
  (...parts: string[]): Reply =>
  (_, response) => {
    response.writeHead(200, { 'content-type': 'text/event-stream' })
    response.end(parts.join(''))
  }

export const completion = (content: string, extra: object = {}) => ({
  id: 'fake-completion',
  object: 'chat.completion',
  created: 1,
  model: 'fake',
  choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  ...extra,
})

/** A worker or provider that records every request and answers as told. */
export class Fake {
  readonly calls: Call[] = []
  private readonly rules: { text: string; reply: Reply }[] = []

  private constructor(
    readonly origin: string,
    private readonly server: ReturnType<typeof createServer>,
    public reply: Reply
  ) {}

  static async start(reply: Reply = json(completion('ok'))): Promise<Fake> {
    let fake: Fake
    const server = createServer(async (request, response) => {
      const abandoned = new Promise<void>((done) => {
        response.on('close', () => {
          if (!response.writableFinished) done()
        })
      })
      const chunks: Buffer[] = []
      for await (const chunk of request) chunks.push(chunk as Buffer)
      const body = Buffer.concat(chunks)
      const text = body.toString()
      let parsed: any
      try {
        parsed = JSON.parse(text)
      } catch {}
      const call: Call = {
        method: request.method!,
        url: request.url!,
        headers: request.headers,
        body,
        text,
        json: parsed,
        abandoned,
      }
      fake.calls.push(call)
      const rule = fake.rules.find((rule) => call.url.includes(rule.text) || text.includes(rule.text))
      await (rule?.reply ?? fake.reply)(call, response)
    })
    // A slow model may stay silent for minutes.
    server.requestTimeout = 0
    server.headersTimeout = 0
    server.keepAliveTimeout = 0
    await new Promise<void>((done) => server.listen(0, '127.0.0.1', done))
    fake = new Fake(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, server, reply)
    return fake
  }

  /** Answers requests whose address or body contains `text`, usually a model name. */
  when(text: string, reply: Reply): this {
    this.rules.unshift({ text, reply })
    return this
  }

  about(text: string): Call[] {
    return this.calls.filter((call) => call.url.includes(text) || call.text.includes(text))
  }

  stop() {
    this.server.closeAllConnections()
    this.server.close()
  }
}

export async function freePort(): Promise<number> {
  const server = createServer()
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done))
  const { port } = server.address() as AddressInfo
  await new Promise((done) => server.close(done))
  return port
}

/** A model as a worker describes it when it registers. */
export const model = (id: string, extra: object = {}) => ({
  id,
  object: 'model',
  created: 1727827200,
  owned_by: 'rune-infer',
  permission: [],
  root: id,
  parent: null,
  ...extra,
})

export const remote = (id: string, provider: string, origin: string, extra: object = {}, entry: object = {}) => ({
  id,
  name: id,
  tasks: ['text-to-text'],
  remote: {
    provider,
    base_url: origin,
    upstream_model: `upstream-${id}`,
    api_key: '{{FAKE_PROVIDER_KEY}}',
    rate_limit: { max_retries: 0, retry_delay_ms: 10 },
    ...extra,
  },
  ...entry,
})

export interface Answer {
  status: number
  headers: Headers
  text: string
  json: any
}

export interface Options {
  /** Cloud models, as in catalog.json. */
  catalog?: object[]
  privateWorkers?: string[]
  env?: Record<string, string | undefined>
}

export interface Registration {
  key?: string
  instance?: string
  capacity?: object
  workerKey?: string
}

export class Gateway {
  private constructor(
    readonly origin: string,
    private readonly process: Bun.Subprocess,
    private readonly directory: string
  ) {}

  /** Runs the program without waiting for it to answer. */
  static async launch({ catalog = [], privateWorkers = [], env = {} }: Options = {}) {
    const directory = mkdtempSync(join(tmpdir(), 'rune-gateway-'))
    const port = await freePort()
    const config = join(directory, 'config', 'server.json')
    mkdirSync(join(directory, 'config'))
    writeFileSync(
      config,
      JSON.stringify({
        schema_version: 3,
        server: { host: '127.0.0.1', port, max_loaded_models: 0, idle_unload_seconds: 0 },
      })
    )
    writeFileSync(join(directory, 'config', 'catalog.json'), JSON.stringify({ schema_version: 3, models: catalog }))
    // Only what a program needs to start. The developer's own keys and settings stay out.
    const inherited = ['PATH', 'Path', 'SystemRoot', 'TEMP', 'TMP', 'HOME', 'USERPROFILE', 'LANG']
    const [program, ...rest] = command.split(' ')
    const process_ = Bun.spawn([/[\\/]/.test(program!) ? resolve(root, program!) : program!, ...rest], {
      cwd: root,
      env: {
        ...Object.fromEntries(inherited.map((name) => [name, process.env[name]])),
        RUNE_MASTER_HOME: directory,
        RUNE_MASTER_HOST: '127.0.0.1',
        RUNE_MASTER_PORT: String(port),
        RUNE_API_KEY: CLIENT_KEY,
        RUNE_MASTER_KEY: MASTER_KEY,
        RUNE_WORKER_KEY: WORKER_KEY,
        RUNE_PRIVATE_WORKERS: privateWorkers.join(','),
        FAKE_PROVIDER_KEY: PROVIDER_KEY,
        ...env,
      },
      stdin: 'ignore',
      stdout: Bun.file(join(directory, 'output.log')),
      stderr: Bun.file(join(directory, 'errors.log')),
    })
    return new Gateway(`http://127.0.0.1:${port}`, process_, directory)
  }

  static async start(options: Options = {}): Promise<Gateway> {
    const gateway = await Gateway.launch(options)
    const deadline = Date.now() + 30_000
    for (;;) {
      if (gateway.process.exitCode !== null || Date.now() > deadline) {
        const log = await gateway.log()
        await gateway.stop()
        throw new Error(`The gateway did not start:\n${log}`)
      }
      const up = await fetch(`${gateway.origin}/health`).then(
        (response) => response.ok,
        () => false
      )
      if (up) return gateway
      await sleep(50)
    }
  }

  get exited(): Promise<number> {
    return this.process.exited
  }

  async log(): Promise<string> {
    const read = (name: string) =>
      Bun.file(join(this.directory, name))
        .text()
        .catch(() => '')
    return (await read('output.log')) + (await read('errors.log'))
  }

  async stop() {
    this.process.kill()
    await this.process.exited
    rmSync(this.directory, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }

  fetch(path: string, init: RequestInit = {}): Promise<Response> {
    const headers = new Headers(init.headers)
    if (!headers.has('authorization') && !headers.has('x-api-key')) headers.set('authorization', `Bearer ${/^\/v1\/(dashboard|workers|telemetry)\b/.test(path) ? MASTER_KEY : CLIENT_KEY}`)
    // Bun gives up on a quiet request after five minutes unless told otherwise.
    return fetch(this.origin + path, { redirect: 'manual', timeout: false, ...init, headers } as RequestInit)
  }

  async ask(path: string, init: RequestInit = {}): Promise<Answer> {
    const response = await this.fetch(path, init)
    const text = await response.text()
    let parsed: any
    try {
      parsed = JSON.parse(text)
    } catch {}
    return { status: response.status, headers: response.headers, text, json: parsed }
  }

  /** Posts JSON. A string is sent as it is. */
  post(path: string, body: unknown, headers: Record<string, string> = {}, init: RequestInit = {}): Promise<Answer> {
    return this.ask(path, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...headers },
      body: typeof body === 'string' ? body : JSON.stringify(body),
      ...init,
    })
  }

  chat(model: string, extra: object = {}, headers: Record<string, string> = {}): Promise<Answer> {
    const messages = [{ role: 'user', content: 'Hello' }]
    return this.post('/v1/chat/completions', { model, messages, ...extra }, headers)
  }

  async register(origin: string, models: (string | object)[], options: Registration = {}): Promise<Answer> {
    const headers: Record<string, string> = { authorization: `Bearer ${options.key ?? WORKER_KEY}` }
    if (options.instance) headers['x-rune-worker-instance'] = options.instance
    return this.post(
      '/v1/workers/register',
      {
        url: origin,
        api_key: options.workerKey ?? REPORTED_KEY,
        models: models.map((entry) => (typeof entry === 'string' ? model(entry) : entry)),
        capacity: options.capacity,
      },
      headers
    )
  }

  async worker(origin: string): Promise<any> {
    const { json } = await this.ask('/v1/workers')
    return json.data.find((worker: any) => worker.url === `${origin}/`)
  }

  /** The newest tracked request for a model. */
  async record(model: string): Promise<any> {
    const { json } = await this.ask('/v1/telemetry')
    return json.data.find((record: any) => record.model === model)
  }
}

/** Reads server-sent events one at a time. */
export async function* readEvents(response: Response): AsyncGenerator<string> {
  let buffer = ''
  const decoder = new TextDecoder()
  for await (const chunk of response.body!) {
    buffer += decoder.decode(chunk, { stream: true })
    for (let end = buffer.indexOf('\n\n'); end >= 0; end = buffer.indexOf('\n\n')) {
      yield buffer.slice(0, end)
      buffer = buffer.slice(end + 2)
    }
  }
  if (buffer) yield buffer
}

/** The JSON of each `data:` line, without `[DONE]`. */
export const dataOf = (text: string): any[] =>
  text
    .split('\n')
    .filter((line) => line.startsWith('data:') && !line.includes('[DONE]'))
    .map((line) => JSON.parse(line.slice(5)))
