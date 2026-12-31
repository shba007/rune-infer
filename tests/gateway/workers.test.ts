import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { Fake, Gateway, REGISTRATION_KEY, WORKER_KEY, freePort, json, model, remote, sleep } from './harness'

let gateway: Gateway
const fakes: Fake[] = []
const fake = async (...args: Parameters<typeof Fake.start>) => {
  const started = await Fake.start(...args)
  fakes.push(started)
  return started
}

beforeAll(async () => {
  gateway = await Gateway.start({ catalog: [remote('cloud-model', 'openai', 'http://127.0.0.1:9')] })
})
afterAll(async () => {
  await gateway?.stop()
  for (const started of fakes) started.stop()
})

const leave = (origin: string, instance?: string, key = REGISTRATION_KEY) =>
  gateway.ask('/v1/workers/register', {
    method: 'DELETE',
    headers: {
      authorization: `Bearer ${key}`,
      'content-type': 'application/json',
      ...(instance ? { 'x-rune-worker-instance': instance } : {}),
    },
    body: JSON.stringify({ url: origin }),
  })
const listed = async (): Promise<string[]> => (await gateway.ask('/v1/models')).json.data.map((entry: any) => entry.id)

describe('registering', () => {
  test('needs the registration key', async () => {
    const worker = await fake()
    expect((await gateway.register(worker.origin, ['m'], { key: 'wrong' })).status).toBe(401)
    expect((await leave(worker.origin, 'one', 'wrong')).status).toBe(401)
    expect(await gateway.worker(worker.origin)).toBeUndefined()
    expect((await gateway.register(worker.origin, ['m'])).status).toBe(204)
    expect((await gateway.worker(worker.origin)).model_ids).toEqual(['m'])
  })

  test('refuses an address that is not a plain origin', async () => {
    for (const url of ['nonsense', 'ftp://host', 'http://user:pass@host', 'http://host/path', 'http://host/?a=1']) {
      const answer = await gateway.register(url, ['m'])
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe('invalid_worker_url')
    }
  })

  test('refuses an incomplete worker', async () => {
    const worker = await fake()
    const attempts = [
      gateway.register(worker.origin, ['m'], { workerKey: ' ' }),
      gateway.register(worker.origin, [model(' ')]),
      gateway.post('/v1/workers/register', '{"url":', { authorization: `Bearer ${REGISTRATION_KEY}` }),
      gateway.post('/v1/workers/register', { url: worker.origin }, { authorization: `Bearer ${REGISTRATION_KEY}` }),
    ]
    for (const answer of await Promise.all(attempts)) {
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe('invalid_registration')
    }
  })

  test('refuses a model that the cloud catalog already has', async () => {
    const worker = await fake()
    const answer = await gateway.register(worker.origin, ['mine', 'cloud-model'])
    expect(answer.status).toBe(409)
    expect(answer.json.error.code).toBe('model_id_collision')
    expect(await listed()).not.toContain('mine')
  })

  test('replaces the earlier list and never shows the worker key', async () => {
    const worker = await fake()
    await gateway.register(worker.origin, ['old', 'kept'])
    await gateway.register(worker.origin, ['kept', 'new'])
    const models = await listed()
    expect(models).toContain('new')
    expect(models).not.toContain('old')
    for (const path of ['/v1/workers', '/v1/models']) {
      expect((await gateway.ask(path)).text).not.toContain(WORKER_KEY)
    }
  })
})

describe('leaving', () => {
  test('only the same run of a worker can sign it off', async () => {
    const worker = await fake()
    await gateway.register(worker.origin, ['leaving'], { instance: 'second-run' })
    expect((await leave(worker.origin)).json.error.code).toBe('missing_instance')
    // The first run's late goodbye must not remove the run that replaced it.
    expect((await leave(worker.origin, 'first-run')).status).toBe(204)
    expect(await listed()).toContain('leaving')
    expect((await leave(worker.origin, 'second-run')).status).toBe(204)
    expect(await listed()).not.toContain('leaving')
    expect((await gateway.chat('leaving')).status).toBe(404)
  })

  test.concurrent('a worker that stops reporting is dropped after 35 seconds', async () => {
    const worker = await fake()
    await gateway.register(worker.origin, ['silent'])
    await sleep(28_000)
    expect(await listed()).toContain('silent')
    await sleep(9000)
    expect(await listed()).not.toContain('silent')
    expect(await gateway.worker(worker.origin)).toBeUndefined()
  }, 50_000)

  test('a worker that refuses connections gets nothing until it registers again', async () => {
    const origin = `http://127.0.0.1:${await freePort()}`
    await gateway.register(origin, ['crashed'])
    const answer = await gateway.chat('crashed')
    expect(answer.status).toBe(502)
    expect(answer.json.error.code).toBe('worker_unavailable')
    expect(await gateway.worker(origin)).toBeUndefined()
    await gateway.register(origin, ['crashed'])
    expect(await gateway.worker(origin)).toBeDefined()
  }, 15_000)
})

describe('listing', () => {
  test('models say where they run and keep what the worker said', async () => {
    const worker = await fake()
    const described = model('org/described', {
      tasks: ['text-to-text'],
      context_length: 4096,
      reasoning_efforts: ['low', 'high'],
      default_reasoning_effort: 'low',
      installed: true,
    })
    await gateway.register(worker.origin, [described])
    const { json: list } = await gateway.ask('/v1/models')
    expect(list.object).toBe('list')
    const find = (id: string) => list.data.find((entry: any) => entry.id === id)
    expect(find('org/described')).toMatchObject({ ...described, locality: 'worker' })
    expect(find('cloud-model')).toMatchObject({ locality: 'cloud', owned_by: 'openai', tasks: ['text-to-text'] })
    // An ID may contain a slash, plain or escaped.
    for (const id of ['org/described', 'org%2Fdescribed']) {
      expect((await gateway.ask(`/v1/models/${id}`)).json).toEqual(find('org/described'))
    }
    const missing = await gateway.ask('/v1/models/absent')
    expect(missing.status).toBe(404)
    expect(missing.json.error.code).toBe('model_not_found')
  })

  test('a model listed by two workers appears once', async () => {
    for (const worker of [await fake(), await fake()]) await gateway.register(worker.origin, ['twice'])
    expect((await listed()).filter((id) => id === 'twice')).toHaveLength(1)
  })

  test('workers show their state', async () => {
    const worker = await fake()
    const capacity = { max_loaded_models: 2, loaded_count: 1, vram_total_bytes: 1000, locality_hint: 'lan' }
    await gateway.register(
      worker.origin,
      [model('warm', { resident: true }), model('starting', { status: 'loading' }), model('cold')],
      { capacity }
    )
    expect(await gateway.worker(worker.origin)).toMatchObject({
      model_ids: ['warm', 'starting', 'cold'],
      warm_model_ids: ['warm'],
      loading_model_ids: ['starting'],
      locality: 'lan',
      capacity,
      active_requests: 0,
    })
  })

  test('a broken model is explained until some worker can run it', async () => {
    const [broken, repaired] = [await fake(), await fake()]
    await gateway.register(broken.origin, [model('blocked', { installed: false, blocker: 'Weights are missing' })])
    expect(await listed()).not.toContain('blocked')
    for (const answer of [await gateway.chat('blocked'), await gateway.ask('/v1/models/blocked')]) {
      expect(answer.status).toBe(503)
      expect(answer.json.error).toMatchObject({ code: 'model_unavailable', param: 'model' })
      expect(answer.json.error.message).toContain('Weights are missing')
    }
    await gateway.register(repaired.origin, ['blocked'])
    expect((await gateway.chat('blocked')).status).toBe(200)
    expect(broken.calls).toHaveLength(0)
  })

  test('capabilities combine what reachable workers report', async () => {
    const report = (...ids: string[]) => json({ operations: { endpoints: [{ id: 'embeddings', model_ids: ids }] } })
    const [one, two] = [await fake(report('embed-b', 'no-longer-listed')), await fake(report('embed-a'))]
    await gateway.register(one.origin, ['embed-b'])
    await gateway.register(two.origin, ['embed-a'])
    const answer = await gateway.ask('/v1/capabilities')
    expect(answer.status).toBe(200)
    const endpoint = (id: string) => answer.json.operations.endpoints.find((entry: any) => entry.id === id)
    expect(endpoint('embeddings').model_ids).toEqual(['embed-a', 'embed-b'])
    expect(endpoint('embeddings').request_example.model).toBe('embed-a')
    expect(endpoint('rerank').model_ids).toEqual([])
    expect(answer.json.local_execution.endpoints).toEqual([])
    expect(one.calls[0]!.headers.authorization).toBe(`Bearer ${WORKER_KEY}`)
  }, 15_000)
})

describe('choosing a worker', () => {
  /** Two workers with the same model, and how many of `requests` each one got. */
  const share = async (id: string, first: Parameters<typeof offer>[1], second: typeof first, requests = 1) => {
    const [a, b] = [await fake(), await fake()]
    await offer(a, first, id)
    await offer(b, second, id)
    for (let sent = 0; sent < requests; sent++) expect((await gateway.chat(id)).status).toBe(200)
    return [a.about(id).length, b.about(id).length]
  }
  const offer = (worker: Fake, state: { model?: object; others?: object[]; capacity?: object }, id: string) =>
    gateway.register(worker.origin, [model(id, state.model), ...(state.others ?? [])], { capacity: state.capacity })
  const warm = { resident: true }

  test('takes turns between equal workers', async () => {
    expect(await share('equal', { model: warm }, { model: warm }, 6)).toEqual([3, 3])
  })

  test('prefers the one that has the model loaded', async () => {
    expect(await share('loaded', {}, { model: warm }, 4)).toEqual([0, 4])
  })

  test('prefers the one that is already loading it', async () => {
    expect(await share('loading', {}, { model: { status: 'loading' } }, 3)).toEqual([0, 3])
  })

  test('does not unload another model when a worker has room', async () => {
    const full = { others: [model('other', warm)], capacity: { max_loaded_models: 1, loaded_count: 1 } }
    expect(await share('no-eviction', full, { capacity: { max_loaded_models: 1 } })).toEqual([0, 1])
  })

  test('counts free graphics memory as room', async () => {
    const card = { vram_total_bytes: 16e9, max_loaded_models: 0, loaded_count: 1 }
    const estimate = { vram_mb_estimate: 8000 }
    const others = [model('other', warm)]
    expect(
      await share(
        'memory',
        { model: estimate, others, capacity: { ...card, vram_used_bytes: 14e9 } },
        { model: estimate, others, capacity: { ...card, vram_used_bytes: 2e9 } }
      )
    ).toEqual([0, 1])
  })

  test('prefers the nearer of two equal workers', async () => {
    expect(
      await share(
        'near',
        { model: warm, capacity: { locality_hint: 'vpn' } },
        { model: warm, capacity: { locality_hint: 'lan' } },
        3
      )
    ).toEqual([0, 3])
  })

  test('avoids a busy worker', async () => {
    const [busy, idle] = [await fake(), await fake()]
    let release = () => {}
    const held = new Promise<void>((done) => (release = done))
    busy.reply = async (call, response) => {
      await held
      json({ choices: [] })(call, response)
    }
    await gateway.register(busy.origin, [model('busy', warm)])
    const first = gateway.chat('busy')
    while (!busy.calls.length) await sleep(10)
    expect((await gateway.worker(busy.origin)).active_requests).toBe(1)
    await gateway.register(idle.origin, [model('busy', warm)])
    for (let sent = 0; sent < 3; sent++) await gateway.chat('busy')
    release()
    await first
    expect([busy.calls.length, idle.calls.length]).toEqual([1, 3])
    expect((await gateway.worker(busy.origin)).active_requests).toBe(0)
  })
})

describe('/v1/routes/resolve', () => {
  const ask = (body: object) => gateway.post('/v1/routes/resolve', body)

  test('names a reviewed model that a worker has', async () => {
    const absent = await ask({ operation: 'text_embedding' })
    expect(absent.status).toBe(503)
    expect(absent.json.error.code).toBe('no_eligible_route')
    const worker = await fake()
    await gateway.register(worker.origin, [
      model('qwen3-embedding-4b-q4-k-m', { tasks: ['text-to-embedding'], engine: 'llama-cpp', installed: true }),
    ])
    const found = await ask({ operation: 'text_embedding' })
    expect(found.status).toBe(200)
    expect(found.json).toMatchObject({
      operation: 'text_embedding',
      model: 'qwen3-embedding-4b-q4-k-m',
      call: { method: 'POST', path: '/v1/embeddings', headers: { 'x-rune-worker-only': 'true' } },
    })
    // Without a measured time, a time limit cannot be promised.
    expect((await ask({ operation: 'text_embedding', max_estimated_latency_ms: 1 })).status).toBe(503)
  })

  test('refuses an unknown operation', async () => {
    const answer = await ask({ operation: 'make_coffee' })
    expect(answer.status).toBe(400)
    expect(answer.json.error.code).toBe('unsupported_route_operation')
  })
})
