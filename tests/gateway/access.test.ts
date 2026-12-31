import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { CLIENT_KEY, MASTER_KEY, Fake, Gateway, WORKER_KEY, REPORTED_KEY, remote } from './harness'

let gateway: Gateway
let worker: Fake

beforeAll(async () => {
  worker = await Fake.start()
  gateway = await Gateway.start({ catalog: [remote('cloud-model', 'custom', 'http://127.0.0.1:9')] })
  await gateway.register(worker.origin, ['local-model'])
})
afterAll(async () => {
  await gateway?.stop()
  worker?.stop()
})

const chat = JSON.stringify({ model: 'local-model', messages: [] })

test('health needs no key', async () => {
  const response = await fetch(`${gateway.origin}/health`)
  expect(response.status).toBe(200)
  expect(await response.json()).toEqual({ status: 'ok', mode: 'master' })
})

describe('the client key', () => {
  const guarded: [string, string, string | undefined][] = [
    ['GET', '/v1/models', undefined],
    ['GET', '/v1/models/local-model', undefined],
    ['GET', '/v1/capabilities', undefined],
    ['POST', '/v1/routes/resolve', '{"operation":"text_chat"}'],
    ['POST', '/v1/chat/completions', chat],
    ['POST', '/v1/images/generations', chat],
  ]
  test.each(guarded)('%s %s refuses a missing, wrong or worker key', async (method, path, body) => {
    const before = worker.calls.length
    const wrong: Record<string, string>[] = [
      {},
      { authorization: 'Bearer wrong' },
      { authorization: CLIENT_KEY },
      { 'x-api-key': 'wrong' },
      { authorization: `Bearer ${REPORTED_KEY}` },
      { authorization: `Bearer ${WORKER_KEY}` },
      { authorization: `Bearer ${MASTER_KEY}` },
    ]
    for (const headers of wrong) {
      const response = await fetch(gateway.origin + path, {
        method,
        body,
        headers: { 'content-type': 'application/json', ...headers },
      })
      expect(response.status).toBe(401)
      expect((await response.json()).error.code).toBe('invalid_api_key')
    }
    expect(worker.calls.length).toBe(before)
  })

  test('is accepted as a bearer token or as x-api-key', async () => {
    for (const headers of [{ authorization: `Bearer ${CLIENT_KEY}` }, { 'x-api-key': CLIENT_KEY }]) {
      expect((await gateway.ask('/v1/models', { headers })).status).toBe(200)
      expect((await gateway.post('/v1/chat/completions', chat, headers)).status).toBe(200)
    }
  })
})

describe('the master key', () => {
  test.each(['/v1/workers', '/v1/telemetry', '/v1/telemetry/1/trace', '/v1/dashboard/state'])(
    '%s refuses every other key',
    async (path) => {
      for (const key of ['wrong', CLIENT_KEY, WORKER_KEY, REPORTED_KEY]) {
        expect((await gateway.ask(path, { headers: { authorization: `Bearer ${key}` } })).status).toBe(401)
      }
    }
  )

  test('opens what the owner manages', async () => {
    for (const path of ['/v1/workers', '/v1/telemetry', '/v1/dashboard/logs']) {
      expect((await gateway.ask(path, { headers: { authorization: `Bearer ${MASTER_KEY}` } })).status).toBe(200)
    }
  })
})

test('errors have the OpenAI shape', async () => {
  const { json: body, headers } = await gateway.chat('absent-model')
  expect(headers.get('content-type')).toStartWith('application/json')
  expect(body.error).toMatchObject({ code: 'model_not_found', message: expect.any(String) })
})

test('a browser page on another site may call the API', async () => {
  const preflight = await fetch(`${gateway.origin}/v1/chat/completions`, {
    method: 'OPTIONS',
    headers: {
      origin: 'https://app.example',
      'access-control-request-method': 'POST',
      'access-control-request-headers': 'authorization,content-type',
    },
  })
  expect(preflight.status).toBe(200)
  expect(preflight.headers.get('access-control-allow-origin')).toBe('*')
  const answer = await gateway.post('/v1/chat/completions', chat, { origin: 'https://app.example' })
  expect(answer.headers.get('access-control-allow-origin')).toBe('*')
})

describe('refused requests', () => {
  test('an unknown operation, or one that is not a POST', async () => {
    for (const [method, path] of [
      ['POST', '/v1/management/model-download'],
      ['POST', '/v1/unknown'],
      ['GET', '/v1/chat/completions'],
      ['DELETE', '/v1/embeddings'],
    ]) {
      const answer = await gateway.ask(path!, { method })
      expect(answer.status).toBe(404)
      expect(answer.json.error.code).toBe('unsupported_operation')
    }
  })

  test('no usable model name', async () => {
    for (const body of ['{}', '{"model":""}', '{"model":" "}', '{"model":7}', 'not json', '']) {
      const answer = await gateway.post('/v1/chat/completions', body)
      expect(answer.status).toBe(400)
      expect(answer.json.error.code).toBe('model_required')
    }
  })

  test('a request that another master already relayed', async () => {
    const answer = await gateway.chat('local-model', {}, { 'x-rune-master-relay': '1' })
    expect(answer.status).toBe(400)
    expect(answer.json.error.code).toBe('relay_loop')
  })

  test('a request that must run on this very device', async () => {
    const answer = await gateway.chat('local-model', {}, { 'x-rune-local-only': '1' })
    expect(answer.status).toBe(400)
    expect(answer.json.error.code).toBe('local_only_unavailable')
  })
})

describe('request size', () => {
  const body = (bytes: number) => JSON.stringify({ model: 'local-model', image: 'x'.repeat(bytes) })

  test('100 MB passes', async () => {
    const sent = body(100_000_000)
    const answer = await gateway.post('/v1/images/edits', sent)
    expect(answer.status).toBe(200)
    expect(worker.calls.at(-1)!.body.length).toBe(sent.length)
  }, 30_000)

  test('over 128 MiB is refused and never reaches a worker', async () => {
    const before = worker.calls.length
    // The gateway may answer, or hang up, while the client is still sending.
    const status = await gateway.post('/v1/images/edits', body(128 * 1024 * 1024)).then(
      (answer) => answer.status,
      () => 413
    )
    expect(status).toBe(413)
    expect(worker.calls.length).toBe(before)
    expect((await gateway.ask('/v1/models')).status).toBe(200)
  }, 30_000)
})

describe('dashboard sign-in', () => {
  const session = '/dashboard/api/session'
  const call = (method: string, path: string, headers: Record<string, string> = {}, body?: string) =>
    fetch(gateway.origin + path, {
      method,
      body,
      headers: { 'x-rune-dashboard': '1', 'content-type': 'application/json', ...headers },
    })
  const login = (remember: boolean, key = MASTER_KEY, headers = {}) =>
    call('POST', session, { authorization: `Bearer ${key}`, ...headers }, JSON.stringify({ remember }))
  const cookieOf = (response: Response) => response.headers.get('set-cookie')!.split(';')[0]!

  test('gives a cookie that scripts cannot read and that never holds the key', async () => {
    const response = await login(true)
    expect(response.status).toBe(204)
    expect(response.headers.get('cache-control')).toBe('no-store')
    const cookie = response.headers.get('set-cookie')!
    for (const part of ['HttpOnly', 'SameSite=Strict', 'Path=/dashboard/api', 'Max-Age=604800']) {
      expect(cookie).toContain(part)
    }
    expect(cookie).not.toContain(MASTER_KEY)
    // Over plain HTTP a Secure cookie would never come back.
    expect(cookie).not.toContain('Secure')
  })

  test('is Secure on an HTTPS page, and lasts for the browser session unless remembered', async () => {
    const host = new URL(gateway.origin).host
    const response = await login(false, MASTER_KEY, { origin: `https://${host}` })
    expect(response.headers.get('set-cookie')).toContain('Secure')
    expect(response.headers.get('set-cookie')).not.toContain('Max-Age')
  })

  test('refuses a wrong key', async () => {
    const response = await login(true, 'wrong')
    expect(response.status).toBe(401)
    expect(response.headers.get('set-cookie')).toBeNull()
  })

  // A gateway of its own, because this locks out the address.
  test('stops guessing after ten wrong keys, without closing the API', async () => {
    const guarded = await Gateway.start()
    const attempt = (key: string) =>
      fetch(guarded.origin + session, {
        method: 'POST',
        headers: { 'x-rune-dashboard': '1', authorization: `Bearer ${key}` },
        body: '{"remember":false}',
      })
    try {
      for (let sent = 0; sent < 10; sent++) expect((await attempt('wrong')).status).toBe(401)
      const refused = await attempt(MASTER_KEY)
      expect(refused.status).toBe(429)
      expect(Number(refused.headers.get('retry-after'))).toBeGreaterThan(0)
      expect((await guarded.ask('/v1/models')).status).toBe(200)
    } finally {
      await guarded.stop()
    }
  })

  test('locks out the visitor a trusted proxy names, not the proxy', async () => {
    const guarded = await Gateway.start({ env: { RUNE_CLIENT_IP_HEADER: 'X-Forwarded-For' } })
    const attempt = (key: string, chain: string) =>
      fetch(guarded.origin + session, {
        method: 'POST',
        headers: { 'x-rune-dashboard': '1', 'x-forwarded-for': chain, authorization: `Bearer ${key}` },
        body: '{"remember":false}',
      })
    try {
      // The visitor writes the first entry themself, so changing it must not help.
      for (let sent = 0; sent < 10; sent++) {
        expect((await attempt('wrong', `10.0.0.${sent}, 203.0.113.7`)).status).toBe(401)
      }
      expect((await attempt(MASTER_KEY, '10.9.9.9, 203.0.113.7')).status).toBe(429)
      expect((await attempt(MASTER_KEY, '203.0.113.8')).status).toBe(204)
    } finally {
      await guarded.stop()
    }
  })

  test('opens the dashboard but not the public API, until signing out', async () => {
    const cookie = cookieOf(await login(true))
    for (const path of ['/v1/models', '/v1/workers', '/v1/telemetry']) {
      expect((await call('GET', `/dashboard/api${path}`)).status).toBe(401)
      expect((await call('GET', `/dashboard/api${path}`, { cookie })).status).toBe(200)
      expect((await call('GET', path, { cookie })).status).toBe(401)
    }
    expect((await call('GET', session, { cookie })).status).toBe(204)
    expect((await call('DELETE', session, { cookie })).status).toBe(204)
    expect((await call('GET', session, { cookie })).status).toBe(401)
  })

  test('refuses other sites', async () => {
    const cookie = cookieOf(await login(true))
    const foreign: Record<string, string>[] = [
      { 'x-rune-dashboard': '0' },
      { origin: 'https://evil.example' },
      { origin: 'null' },
      { 'sec-fetch-site': 'cross-site' },
      { 'sec-fetch-site': 'same-site' },
    ]
    for (const headers of foreign) {
      expect((await call('GET', '/dashboard/api/v1/models', { cookie, ...headers })).status).toBe(403)
    }
  })
})

describe('starting', () => {
  test.each([
    ['without a client key', { RUNE_API_KEY: undefined }],
    ['when workers would register with the client key', { RUNE_WORKER_KEY: CLIENT_KEY }],
    ['without a master key', { RUNE_MASTER_KEY: undefined }],
    ['when the master key is the client key', { RUNE_MASTER_KEY: CLIENT_KEY }],
    ['when a private worker is not an address', { RUNE_PRIVATE_WORKERS: 'my-pc' }],
    ['when the catalog has a typing mistake', {}, [remote('typo', 'custom', 'http://127.0.0.1:1', { rate_limt: {} })]],
  ])(
    'is refused %s',
    async (_, env, catalog: object[] = []) => {
      const refused = await Gateway.launch({ env, catalog })
      const stopped = await Promise.race([refused.exited, Bun.sleep(8000).then(() => 'still running')])
      const log = await refused.log()
      await refused.stop()
      expect(stopped).not.toBe('still running')
      expect(stopped).not.toBe(0)
      expect(log).not.toContain(CLIENT_KEY)
      expect(log).not.toContain(MASTER_KEY)
    },
    15_000
  )
})
