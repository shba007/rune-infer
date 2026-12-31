import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { CLIENT_KEY, Fake, Gateway, type Reply, REPORTED_KEY, failure, freePort, remote } from './harness'

let gateway: Gateway
let cloud: Fake
let owned: Fake
const fakes: Fake[] = []
const fake = async (reply?: Reply) => {
  const started = await Fake.start(reply)
  fakes.push(started)
  return started
}
/** A new worker with these models. */
const worker = async (models: string[], reply?: Reply) => {
  const started = await fake(reply)
  expect((await gateway.register(started.origin, models)).status).toBe(204)
  return started
}

beforeAll(async () => {
  cloud = await fake()
  owned = await fake()
  gateway = await Gateway.start({
    catalog: [remote('cloud-a', 'custom', cloud.origin), remote('cloud-b', 'custom', cloud.origin)],
    privateWorkers: [` ${owned.origin}/ `],
  })
})
afterAll(async () => {
  await gateway?.stop()
  for (const started of fakes) started.stop()
})

const operations = [
  'chat/completions',
  'embeddings',
  'rerank',
  'moderations',
  'inference',
  'images/generations',
  'images/edits',
  'videos/generations',
  'images/detections',
  'images/segmentations',
  'images/classifications',
  'images/portrait-mattings',
  'images/embeddings',
  'images/recognize',
  'images/upscales',
  'images/restorations',
  'images/style-transfers',
  'images/grounding',
  'audio/transcriptions',
  'audio/translations',
  'audio/speech',
  'audio/speech-to-speech',
  'meshes/generations',
  'decisions',
  'ocr',
  'nlu/intents',
]

describe('passing a request on', () => {
  test.each(operations)('%s reaches the worker', async (operation) => {
    const target = await worker([`for-${operation}`])
    const answer = await gateway.post(`/v1/${operation}?detail=1`, { model: `for-${operation}` })
    expect(answer.status).toBe(200)
    expect(answer.headers.get('x-rune-placement')).toBe('worker')
    expect(target.calls.map((call) => [call.method, call.url])).toEqual([['POST', `/v1/${operation}?detail=1`]])
  })

  test('the body arrives exactly as sent', async () => {
    const target = await worker(['exact'])
    // Rewriting any of these changes the prompt or loses precision.
    const body =
      '{ "messages":[{"role":"user","content":"caf\\u00e9 \u{1F98A}"}],\n "temperature":1.0,"seed":12345678901234567890,' +
      '"big":1e2,"tools":[{"z":1,"a":{"10":1,"9":2}}],"model":"exact" }'
    await gateway.post('/v1/chat/completions', body)
    expect(target.calls[0]!.text).toBe(body)
  })

  test('uses the worker key and passes only the headers a worker needs', async () => {
    const target = await worker(['headers'])
    await gateway.chat(
      'headers',
      {},
      {
        accept: 'text/event-stream',
        cookie: 'private=1',
        'x-custom': 'private',
        'x-priority': 'background',
        'x-no-swap': '1',
        'x-rune-anything': 'kept',
      }
    )
    const { headers } = target.calls[0]!
    expect(headers).toMatchObject({
      authorization: `Bearer ${REPORTED_KEY}`,
      'content-type': 'application/json',
      accept: 'text/event-stream',
      'x-priority': 'background',
      'x-no-swap': '1',
      'x-rune-anything': 'kept',
      'x-rune-master-relay': '1',
    })
    expect(headers.cookie).toBeUndefined()
    expect(headers['x-custom']).toBeUndefined()
    expect(JSON.stringify(headers)).not.toContain(CLIENT_KEY)
  })

  test('the client key never reaches a worker as x-api-key', async () => {
    const target = await worker(['other-header'])
    await gateway.chat('other-header', {}, { 'x-api-key': CLIENT_KEY })
    expect(target.calls[0]!.headers['x-api-key']).toBeUndefined()
  })

  test('returns the answer with only the headers a client needs', async () => {
    const audio = Buffer.from([0, 255, 128, 10, 13, 0, 1])
    await worker(['speech'], (_, response) => {
      response.writeHead(200, {
        'content-type': 'audio/wav',
        'content-disposition': 'attachment; filename="a.wav"',
        'cache-control': 'no-store',
        'x-model-served': 'speech',
        'x-model-execution': 'local',
        'x-model-provider': 'local',
        'x-internal': 'hidden',
        'set-cookie': 'worker=1',
      })
      response.end(audio)
    })
    const response = await gateway.fetch('/v1/audio/speech', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: '{"model":"speech","input":"hi"}',
    })
    expect(Buffer.from(await response.arrayBuffer())).toEqual(audio)
    expect(Object.fromEntries(response.headers)).toMatchObject({
      'content-type': 'audio/wav',
      'content-disposition': 'attachment; filename="a.wav"',
      'cache-control': 'no-store',
      'x-model-served': 'speech',
      // Local to the worker is not local to the client.
      'x-model-execution': 'worker',
      'x-model-provider': 'local',
      'x-rune-placement': 'worker',
    })
    expect(response.headers.get('x-internal')).toBeNull()
    expect(response.headers.get('set-cookie')).toBeNull()
  })

  test('an uploaded file arrives unchanged, with the model named after it', async () => {
    const target = await worker(['upload'])
    const file = Buffer.from(Array.from({ length: 70_000 }, (_, index) => (index * 7) % 256))
    const form = new FormData()
    form.append('file', new File([file], 'sound.wav', { type: 'audio/wav' }))
    form.append('model', 'upload')
    const answer = await gateway.ask('/v1/audio/transcriptions', { method: 'POST', body: form })
    expect(answer.status).toBe(200)
    const [call] = target.calls
    expect(call!.headers['content-type']).toStartWith('multipart/form-data; boundary=')
    const received = await new Response(new Uint8Array(call!.body), {
      headers: { 'content-type': call!.headers['content-type']! },
    }).formData()
    expect(Buffer.from(await (received.get('file') as File).arrayBuffer())).toEqual(file)
  })

  test('a redirect from a worker is not followed', async () => {
    const elsewhere = await fake()
    await worker(['redirect'], (_, response) => {
      response.writeHead(307, { location: elsewhere.origin })
      response.end()
    })
    expect((await gateway.chat('redirect')).status).toBe(307)
    expect(elsewhere.calls).toHaveLength(0)
  })
})

describe('fallback', () => {
  test('follows the order the caller gave, and changes nothing but the model name', async () => {
    const broken = await worker(['f1'], failure(500))
    const good = await worker(['f2', 'f3'])
    const messages = '[{"role":"user","content":"caf\\u00e9"}]'
    const tools = '[{"z":1.0,"a":{"10":1,"9":12345678901234567890}}]'
    const answer = await gateway.post(
      '/v1/chat/completions',
      `{"model":"f0","fallback_models":["f1","f2","f3"],"tools":${tools},"messages":${messages}}`
    )
    expect(answer.status).toBe(200)
    expect(broken.calls).toHaveLength(1)
    expect(good.calls).toHaveLength(1)
    const sent = good.calls[0]!
    expect(sent.json.model).toBe('f2')
    expect(sent.text).toContain(tools)
    expect(sent.text).toContain(messages)
    expect(sent.text).not.toContain('fallback_models')
  })

  test('tries every worker that has a model before the next model', async () => {
    const [one, two] = [await worker(['shared'], failure(503)), await worker(['shared'], failure(503))]
    const next = await worker(['next'])
    expect((await gateway.chat('shared', { fallback_models: ['next'] })).status).toBe(200)
    expect([one.calls.length, two.calls.length, next.calls.length]).toEqual([1, 1, 1])
  })

  test('works for every operation, and reaches the cloud only for chat', async () => {
    await worker(['embed-down'], failure(503))
    await worker(['embed-up'])
    const body = { model: 'embed-down', input: 'x' }
    expect((await gateway.post('/v1/embeddings', { ...body, fallback_models: ['embed-up'] })).status).toBe(200)
    const before = cloud.calls.length
    expect((await gateway.post('/v1/embeddings', { ...body, fallback_models: ['cloud-a'] })).status).toBe(503)
    expect((await gateway.post('/v1/embeddings', { model: 'cloud-a' })).status).toBe(404)
    expect(cloud.calls.length).toBe(before)
    const chat = await gateway.chat('embed-down', { fallback_models: ['cloud-a'] })
    expect(chat.status).toBe(200)
    expect(chat.headers.get('x-rune-placement')).toBe('cloud')
    expect(chat.headers.get('x-model-served')).toBe('cloud-a')
  })

  test.each([401, 403, 404, 408, 409, 413, 429, 500, 502, 503, 504])('moves on after %d', async (status) => {
    await worker([`down-${status}`], failure(status))
    const spare = await worker([`spare-${status}`])
    expect((await gateway.chat(`down-${status}`, { fallback_models: [`spare-${status}`] })).status).toBe(200)
    expect(spare.calls).toHaveLength(1)
  })

  test.each([400, 415, 422])('stops at %d, because the request itself is wrong', async (status) => {
    await worker([`wrong-${status}`], failure(status))
    const spare = await worker([`unused-${status}`])
    const answer = await gateway.chat(`wrong-${status}`, { fallback_models: [`unused-${status}`] })
    expect(answer.status).toBe(status)
    expect(answer.json.error.code).toBe(`fake_${status}`)
    expect(spare.calls).toHaveLength(0)
  })

  test('returns the last answer when nothing works', async () => {
    await worker(['last'], failure(429, { 'retry-after': '7' }))
    const answer = await gateway.chat('last', { fallback_models: ['nowhere'] })
    expect(answer.status).toBe(429)
    expect(answer.json.error.code).toBe('fake_429')
    expect(answer.headers.get('retry-after')).toBe('7')
    expect(answer.headers.get('x-rune-placement')).toBe('worker')
  })

  test('skips a worker that refuses the connection', async () => {
    await gateway.register(`http://127.0.0.1:${await freePort()}`, ['gone'])
    const spare = await worker(['after-gone'])
    expect((await gateway.chat('gone', { fallback_models: ['after-gone'] })).status).toBe(200)
    expect(spare.calls).toHaveLength(1)
  }, 15_000)

  test('never repeats a request that a worker received and then lost', async () => {
    const lost = await worker(['lost'], (_, response) => response.socket!.destroy())
    const spare = await worker(['lost-spare'])
    const answer = await gateway.chat('lost', { fallback_models: ['lost-spare'] })
    expect(answer.status).toBe(502)
    expect(answer.json.error.code).toBe('worker_unavailable')
    expect(lost.calls).toHaveLength(1)
    expect(spare.calls).toHaveLength(0)
  })

  test('refuses an unusable list', async () => {
    const lists = ['next', ['m'], ['a', 'a'], [''], [1], Array.from({ length: 9 }, (_, index) => `m${index}`)]
    for (const fallback_models of lists) {
      const answer = await gateway.chat('m', { fallback_models })
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe('invalid_fallback_models')
    }
    await worker(['no-list'])
    expect((await gateway.chat('no-list', { fallback_models: null })).status).toBe(200)
  })
})

describe('sensitive requests', () => {
  const sensitive = { 'x-rune-sensitive': '1' }

  test('stay on approved devices', async () => {
    const stranger = await worker(['private'])
    await gateway.register(owned.origin, ['private'])
    for (let sent = 0; sent < 3; sent++) {
      const answer = await gateway.chat('private', {}, sensitive)
      expect(answer.status).toBe(200)
      expect(answer.headers.get('x-rune-placement')).toBe('personal-device')
    }
    expect(stranger.calls).toHaveLength(0)
    // So that the worker does not pass a chat to a provider either.
    expect(owned.about('private')[0]!.headers['x-rune-local-only']).toBe('1')
  })

  test('are refused rather than sent elsewhere', async () => {
    const stranger = await worker(['public-only'])
    const before = cloud.calls.length
    const answer = await gateway.chat('public-only', { fallback_models: ['cloud-a'] }, sensitive)
    expect(answer.status).toBe(403)
    expect(answer.json.error.code).toBe('private_placement_unavailable')
    expect(stranger.calls).toHaveLength(0)
    expect(cloud.calls.length).toBe(before)
  })

  test('do not leak when the approved device fails', async () => {
    const stranger = await worker(['failing'])
    await gateway.register(owned.origin, ['failing'])
    owned.when('failing', failure(503))
    const before = cloud.calls.length
    expect((await gateway.chat('failing', { fallback_models: ['cloud-a'] }, sensitive)).status).toBe(503)
    expect(stranger.calls).toHaveLength(0)
    expect(cloud.calls.length).toBe(before)
  })

  test('are refused when the header is malformed', async () => {
    const target = await worker(['malformed'])
    for (const value of ['true', '0', '', '1, 1']) {
      const answer = await gateway.chat('malformed', {}, { 'x-rune-sensitive': value })
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe('invalid_sensitive_constraint')
    }
    expect(target.calls).toHaveLength(0)
  })
})

describe('requests the cloud does not take', () => {
  test('background work', async () => {
    const before = cloud.calls.length
    for (const headers of [{ 'x-priority': 'background' }, { 'x-rune-priority': 'low' }]) {
      const answer = await gateway.chat('cloud-a', {}, headers)
      expect(answer.status).toBe(503)
      expect(answer.json.error.code).toBe('background_unsupported')
      expect(answer.headers.get('retry-after')).toBe('1')
    }
    expect(cloud.calls.length).toBe(before)
  })

  test('requests for workers only', async () => {
    const before = cloud.calls.length
    expect((await gateway.chat('cloud-a', {}, { 'x-rune-worker-only': 'true' })).status).toBe(404)
    expect(cloud.calls.length).toBe(before)
  })
})
