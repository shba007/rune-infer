// What the dashboard shows about workers and asks of them.
import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { type Call, Fake, Gateway, eventually, failure, json, model, remote, REPORTED_KEY } from './harness'

const ROOT = '/v1/management'
const CALL = '/v1/dashboard'

const catalog = {
  revision: 'one',
  catalog: JSON.stringify({
    schema_version: 3,
    models: [
      {
        id: 'warm',
        name: 'Warm 7B',
        tasks: ['text-image-to-text'],
        capabilities: ['Tool Call'],
        engine: { supported: ['llama-server'] },
        local: { path: 'warm.gguf' },
        benchmarks: {
          results: [
            {
              domain: 'coding',
              benchmark: 'Sourced',
              score: 12,
              measured_by: 'vendor',
              measured_on: '2026-01-02',
              source_url: 'https://example.com/card',
            },
            { domain: 'coding', benchmark: 'Hearsay', score: 99, measured_by: 'vendor', measured_on: '2026-01-02' },
          ],
        },
      },
      {
        id: 'broken',
        name: 'Broken',
        tasks: ['text-to-audio'],
        engine: { supported: ['audio-cpp'] },
        local: { path: 'broken.gguf', params: 5000000 },
      },
    ],
  }),
  blockers: { broken: 'Its file is missing' },
  unsupported: [['ancient', 'No engine runs it']],
}
const candidates = [
  {
    id: 'offered',
    name: 'Offered 3B',
    revision: 'main',
    manifest: 'offered:manifest',
    bytes: 4096,
    license: 'MIT',
    availableBytes: null,
    sourceUrl: 'https://example.com/offered',
    recommended: false,
    recommendationBasis: null,
    engine: 'sd-server',
    tasks: ['text-to-image'],
    capabilities: [],
    localFiles: ['offered.gguf'],
    update: false,
  },
]
const engine = {
  name: 'llama-server',
  display_name: 'llama-cpp',
  installed: true,
  managed: true,
  version: 'raw',
  installed_display_version: 'b1',
  available_display_version: 'b2',
  release_check_available: true,
  installation_available: false,
  update_available: true,
}
const resources = {
  machine: { cpu: 'Fake', cores: 2, threads: 4, container: false },
  threads: [1, 2, 3, 4],
  models_total: 100,
  models_free: 50,
  samples: [],
}
const storage = [[{ label: 'models', bytes: 9, children: [], removable: false }], 2]
const warm = model('warm', {
  resident: true,
  engine: 'llama-cpp',
  tasks: ['text-image-to-text'],
  capabilities: ['Tool Call'],
})

/** Later rules win, so the general ones come first. */
const startWorker = async (models: object[] = [warm]) =>
  (await Fake.start(json({})))
    .when('/v1/models', json({ object: 'list', data: models }))
    .when(`${ROOT}/catalog`, json(catalog))
    .when(`${ROOT}/model-candidates`, json(candidates))
    .when(`${ROOT}/engines`, json({ engines: [engine], installation: null }))
    .when(`${ROOT}/storage`, json(storage))
    .when(`${ROOT}/resources`, json(resources))
    .when(`${ROOT}/transfers`, json([{ id: 'job-1', status: 'downloading' }]))

let gateway: Gateway
let worker: Fake
let other: Fake

const on = (fake: Fake) => `worker=${encodeURIComponent(`${fake.origin}/`)}`
const read = async (path: string) => (await gateway.ask(`${CALL}/${path}`)).json
const row = (state: any, id: string) => state.models.find((entry: any) => entry.id === id)
const last = (fake: Fake, text: string): Call => fake.about(text).at(-1)!
const logs = async (): Promise<any[]> => (await read('logs')).logs

beforeAll(async () => {
  gateway = await Gateway.start({ catalog: [remote('cloudy', 'openai', 'http://127.0.0.1:9')] })
  ;[worker, other] = await Promise.all([startWorker(), startWorker([])])
  await gateway.register(worker.origin, [warm], { instance: 'one' })
  await gateway.register(other.origin, [], { instance: 'two' })
})
afterAll(async () => {
  worker?.stop()
  other?.stop()
  await gateway?.stop()
})

describe('state', () => {
  test('needs the key', async () => {
    for (const path of ['state', 'logs', 'monitor', 'worker/engines', 'worker/storage']) {
      const response = await fetch(`${gateway.origin}${CALL}/${path}`)
      expect(response.status).toBe(401)
    }
  })

  test('is never cached, and names the version and the workers', async () => {
    const { headers, json: state } = await gateway.ask(`${CALL}/state?${on(worker)}`)
    expect(headers.get('cache-control')).toBe('no-store')
    expect(state.server.version).toMatch(/^\d+\.\d+\.\d+$/)
    expect(state.server.focused_worker).toBe(`${worker.origin}/`)
    expect(state.server.worker_error).toBeNull()
    const mine = state.workers.find((entry: any) => entry.url === `${worker.origin}/`)
    expect(mine).toMatchObject({ locality: 'local', online: true, model_ids: ['warm'], warm_model_ids: ['warm'] })
  })

  test('describes models from the worker, its catalog, the registry and the cloud', async () => {
    const state = await read(`state?${on(worker)}`)
    expect(row(state, 'warm')).toMatchObject({
      name: 'Warm 7B',
      engine_display: 'llama-cpp',
      abilities: ['Chat', 'Vision', 'Tools'],
      params: 7e9,
      resident: true,
      installed: true,
      configured: true,
      warm_on: [`${worker.origin}/`],
    })
    expect(row(state, 'broken')).toMatchObject({
      blocker: 'Its file is missing',
      installed: false,
      abilities: ['Speech'],
      params: 5e6,
    })
    expect(row(state, 'offered')).toMatchObject({
      name: 'Offered 3B',
      engine_display: 'sd-cpp',
      installed: false,
      configured: false,
      download_bytes: 4096,
      candidate: { id: 'offered', revision: 'main', manifest: 'offered:manifest', local_files: ['offered.gguf'] },
    })
    expect(row(state, 'ancient').blocker).toBe('No engine runs it')
    expect(row(state, 'cloudy')).toMatchObject({ provider: 'openai', installed: true, available_on: [] })
  })

  test('shows only scores with a source', async () => {
    const { scores } = row(await read(`state?${on(worker)}`), 'warm')
    expect(scores.map((score: any) => score.benchmark)).toEqual(['Sourced'])
  })

  test('picks a worker only when none is asked for', async () => {
    const first = [worker, other].map(({ origin }) => `${origin}/`).sort()[0]
    expect((await read('state')).server.focused_worker).toBe(first)
    for (const unknown of ['', 'http%3A%2F%2F127.0.0.1%3A1%2F']) {
      expect((await read(`state?worker=${unknown}`)).server.focused_worker).toBeNull()
    }
  })

  test('reads the inventory once, and again when asked to', async () => {
    await read(`state?${on(worker)}`)
    const before = worker.about(`${ROOT}/catalog`).length
    await read(`state?${on(worker)}`)
    expect(worker.about(`${ROOT}/catalog`)).toHaveLength(before)
    await read(`state?refresh=true&${on(worker)}`)
    expect(worker.about(`${ROOT}/catalog`)).toHaveLength(before + 1)
  })

  test('counts requests, errors and speed for each model', async () => {
    worker.when('counted-ok', json({ choices: [], usage: { prompt_tokens: 3, completion_tokens: 30 } }))
    worker.when('counted-bad', failure(400))
    const count = async () => row(await read(`state?${on(worker)}`), 'warm')
    const { requests, errors } = await count()
    const say = (content: string) => gateway.chat('warm', { messages: [{ role: 'user', content }] })
    await say('counted-ok')
    await say('counted-bad')
    const after = await eventually(count, (value) => value.requests === requests + 2)
    expect(after.errors).toBe(errors + 1)
    const { output, now } = await read(`monitor?${on(worker)}`)
    const total = output.reduce((sum: number, [, tokens]: [number, number]) => sum + tokens, 0)
    expect(total).toBeCloseTo(30, 5)
    expect(Math.abs(now - Date.now())).toBeLessThan(5000)
  })
})

describe('a worker in trouble', () => {
  test('stays listed as offline after it leaves', async () => {
    const leaving = await startWorker()
    await gateway.register(leaving.origin, [warm], { instance: 'leaving' })
    leaving.stop()
    const state = await read(`state?${on(leaving)}`)
    expect(state.workers.find((entry: any) => entry.url === `${leaving.origin}/`).online).toBe(false)
    expect(state.server.focused_worker).toBe(`${leaving.origin}/`)
    expect(state.server.worker_error).toBeTruthy()
    // The fake is gone, so the calls that follow must say so too.
    const engines = await gateway.ask(`${CALL}/worker/engines?${on(leaving)}`)
    expect(engines.status).toBe(502)
    expect(engines.json.error.code).toBe('worker_unreachable')
    expect((await read(`monitor?${on(leaving)}`)).error).toBe('This worker is not answering.')
    // Windows takes seconds to report a closed port.
  }, 20_000)

  test('says which part it refused', async () => {
    const refusing = await startWorker()
    try {
      refusing.when('/v1/models', failure(403)).when(`${ROOT}/resources`, failure(404))
      await gateway.register(refusing.origin, [warm], { instance: 'refusing' })
      const state = await read(`state?${on(refusing)}`)
      expect(state.server.worker_error).toBe('This worker refused to list its models (HTTP 403).')
      expect((await read(`monitor?${on(refusing)}`)).error).toBe('Update this worker to see its hardware.')
      refusing.when('/v1/models', json({ object: 'list', data: [warm] })).when(`${ROOT}/catalog`, failure(500))
      const second = await read(`state?refresh=true&${on(refusing)}`)
      expect(second.server.worker_error).toBe("Could not read this worker's model catalog.")
    } finally {
      refusing.stop()
    }
  })
})

describe('reading a worker', () => {
  test('uses the key of the worker, never that of the caller', async () => {
    await read(`worker/engines?${on(worker)}`)
    expect(last(worker, `${ROOT}/engines`).headers.authorization).toBe(`Bearer ${REPORTED_KEY}`)
  })

  test('lists engines with what can be done to them', async () => {
    const { engines } = await read(`worker/engines?${on(worker)}`)
    expect(engines[0]).toMatchObject({
      id: 'llama-server',
      label: 'llama-cpp',
      installed: true,
      version: 'b1',
      available: 'b2',
      action: 'update',
    })
    expect(engines[0].remove).toBeTruthy()
    expect(engines[0].release).toBeTruthy()
  })

  test('lists storage, transfers and hardware', async () => {
    expect(await read(`worker/storage?${on(worker)}`)).toMatchObject({ entries: storage[0], skipped: 2 })
    expect(await read(`worker/transfers?${on(worker)}`)).toEqual([{ id: 'job-1', status: 'downloading' }])
    expect((await read(`monitor?after=77&${on(worker)}`)).resources).toMatchObject(resources)
    expect(last(worker, `${ROOT}/resources`).url).toEndWith('?after=77')
  })

  test('asks only registered workers', async () => {
    const stranger = await startWorker()
    try {
      for (const path of ['worker/engines', 'worker/storage', 'worker/transfers']) {
        expect((await gateway.ask(`${CALL}/${path}?${on(stranger)}`)).status).toBe(404)
      }
      expect(stranger.calls).toHaveLength(0)
    } finally {
      stranger.stop()
    }
  })
})

describe('changing a worker', () => {
  const send = (method: string, path: string, body?: object) =>
    gateway.ask(`${CALL}/${path}`, {
      method,
      headers: { 'content-type': 'application/json' },
      body: body && JSON.stringify(body),
    })

  test('needs a chosen worker', async () => {
    const before = worker.calls.length + other.calls.length
    const changes: [string, string, object?][] = [
      ['POST', 'worker/models/warm/load'],
      ['POST', 'worker/models/warm/unload'],
      ['DELETE', 'worker/models/warm'],
      ['POST', 'worker/models/install', { id: 'a', revision: 'b', manifest: 'c' }],
      ['POST', 'worker/engines/llama-server/update'],
      ['DELETE', 'worker/engines/llama-server'],
      ['DELETE', 'worker/transfers/job-1'],
      ['DELETE', 'worker/storage', { path: 'x', bytes: 1 }],
    ]
    for (const [method, path, body] of changes) {
      const reply = await send(method, path, body)
      expect(reply.status).toBe(404)
      expect(reply.json.error.code).toBe('worker_not_found')
    }
    expect(worker.calls.length + other.calls.length).toBe(before)
  })

  test('loads and unloads the model on that worker alone, and shows it at once', async () => {
    const id = 'group/name with space'
    const entry = model(id, { resident: false })
    const target = await startWorker([entry])
    try {
      await gateway.register(target.origin, [entry], { instance: 'loading' })
      const path = `worker/models/${encodeURIComponent(id)}`
      const isWarm = async () => (await gateway.worker(target.origin)).warm_model_ids.includes(id)
      expect((await send('POST', `${path}/load?${on(target)}`)).status).toBeLessThan(300)
      expect(last(target, '/load').url).toBe(`${ROOT}/models/${encodeURIComponent(id)}/load`)
      expect(await isWarm()).toBe(true)
      expect((await send('POST', `${path}/unload?${on(target)}`)).status).toBeLessThan(300)
      expect(await isWarm()).toBe(false)
      expect(other.about('/load')).toHaveLength(0)
    } finally {
      target.stop()
    }
  })

  test('installs, updates and uninstalls a model', async () => {
    const body = { id: 'offered', revision: 'main', manifest: 'offered:manifest' }
    worker.when(`${ROOT}/model-download`, json({ id: 'job-2', status: 'starting' }))
    const reply = await send('POST', `worker/models/install?${on(worker)}`, body)
    expect(reply.json.status).toEqual({ id: 'job-2', status: 'starting' })
    // Workers from before updates refuse a field they do not know.
    expect(last(worker, `${ROOT}/model-download`).json).toEqual(body)
    await send('POST', `worker/models/install?${on(worker)}`, { ...body, update: true })
    expect(last(worker, `${ROOT}/model-download`).json).toEqual({ ...body, update: true })

    worker.when(`${ROOT}/models/warm`, json({ failed: ['kept.gguf'] }))
    const removed = await send('DELETE', `worker/models/warm?${on(worker)}`)
    expect(removed.status).toBe(200)
    expect(removed.json.note).toContain('could not be deleted')
    expect(last(worker, `${ROOT}/models/warm`).method).toBe('DELETE')
  })

  test('installs, updates, checks and uninstalls an engine', async () => {
    for (const action of ['installation', 'update']) {
      expect((await send('POST', `worker/engines/llama-server/${action}?${on(worker)}`)).status).toBe(200)
      expect(last(worker, action).url).toBe(`${ROOT}/engines/llama-server/${action}`)
    }
    worker.when('/release-check', json({ latest: 'raw-3', display_version: 'b3', detail: 'Ready' }))
    const check = await send('POST', `worker/engines/llama-server/release-check?${on(worker)}`)
    expect(check.json.note).toContain('b3')
    expect((await send('DELETE', `worker/engines/llama-server?${on(worker)}`)).status).toBeLessThan(300)
    expect(last(worker, `${ROOT}/engines/llama-server`).method).toBe('DELETE')
  })

  test('deletes unused files and cancels a transfer', async () => {
    expect((await send('DELETE', `worker/storage?${on(worker)}`, { path: 'D:/x.gguf', bytes: 9 })).status).toBeLessThan(
      300
    )
    expect(last(worker, `${ROOT}/storage`)).toMatchObject({ method: 'DELETE', json: { path: 'D:/x.gguf', bytes: 9 } })
    expect((await send('DELETE', `worker/transfers/job-1?${on(worker)}`)).status).toBe(202)
    expect(last(worker, `${ROOT}/transfers/job-1`).method).toBe('DELETE')
  })

  test('refuses names that would lead elsewhere', async () => {
    const before = worker.calls.length
    for (const path of [
      'worker/engines/..%2Fstorage/update',
      'worker/engines/llama-server/destroy',
      'worker/transfers/..%2F..%2Fmodels',
      'worker/models/%2E%2E/load',
    ]) {
      const reply = await send(path.includes('transfers') ? 'DELETE' : 'POST', `${path}?${on(worker)}`)
      expect(reply.status).toBeGreaterThanOrEqual(400)
      expect(reply.status).toBeLessThan(500)
    }
    expect(worker.calls.length).toBe(before)
  })

  test('passes on why a worker refused', async () => {
    worker.when('/models/busy/load', json({ error: { message: 'Not enough memory' } }, 409))
    const reply = await send('POST', `worker/models/busy/load?${on(worker)}`)
    expect(reply.status).toBe(409)
    expect(reply.json.error).toMatchObject({ code: 'worker_management_error', message: 'Not enough memory' })
    expect((await logs()).some((line) => line.level === 'WARN' && line.message.includes('Not enough memory'))).toBe(
      true
    )
  })
})

describe('logs', () => {
  test('say how each request ended', async () => {
    worker.when('logged-bad', failure(500))
    await gateway.chat('warm', { messages: [{ role: 'user', content: 'hello log' }] })
    await gateway.chat('warm', { messages: [{ role: 'user', content: 'logged-bad' }] })
    const lines = await eventually(logs, (all) => all.some((line) => line.level === 'ERROR'))
    const good = lines.find((line) => line.message.startsWith('warm answered /v1/chat/completions in '))
    expect(good).toMatchObject({ level: 'INFO', request_id: expect.any(Number) })
    expect(lines.find((line) => line.level === 'ERROR').message).toMatch(/failed for warm after .*HTTP 500/)
  })

  test('are cleared on every worker, and a worker that kept its files is named', async () => {
    // Only these two answer. Workers of other tests are gone.
    const own = await Gateway.start()
    try {
      await own.register(worker.origin, [warm], { instance: 'one' })
      await own.register(other.origin, [], { instance: 'two' })
      await own.chat('warm')
      expect((await own.ask(`${CALL}/logs/clear`, { method: 'POST' })).status).toBe(204)
      for (const fake of [worker, other]) expect(last(fake, `${ROOT}/logs`).method).toBe('DELETE')
      expect((await own.ask(`${CALL}/logs`)).json.logs).toEqual([])
      other.when(`${ROOT}/logs`, failure(500))
      const kept = await own.ask(`${CALL}/logs/clear`, { method: 'POST' })
      expect(kept.status).toBe(502)
      expect(kept.json.error.code).toBe('worker_logs_kept')
      expect(kept.json.error.message).toContain(new URL(other.origin).host)
      expect(kept.json.error.message).not.toContain(new URL(worker.origin).host)
    } finally {
      await own.stop()
    }
  })

  test('send only the new lines when asked for them', async () => {
    await gateway.chat('warm')
    const all = await eventually(logs, (lines) => lines.length > 1)
    const { logs: newer, oldest } = await read(`logs?after=${all.at(-2).id}`)
    expect(newer[0].id).toBe(all.at(-1).id)
    expect(oldest).toBe(all[0].id)
  })
})
