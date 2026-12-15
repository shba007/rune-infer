const host = '127.0.0.1';
const master = new URL(Bun.env.RUNE_MASTER_URL ?? 'http://127.0.0.1:8081');
const key = Bun.env.RUNE_API_KEY;
const traceKey = Bun.env.RUNE_DASHBOARD_TRACE_KEY;
const dist = new URL('./dist/', import.meta.url);
const endpoints = {
  '/api/telemetry': '/v1/telemetry',
  '/api/models': '/v1/models',
  '/api/workers': '/v1/workers',
} as const;

if (!['http:', 'https:'].includes(master.protocol) || master.username || master.password) {
  throw new Error('RUNE_MASTER_URL must be an HTTP or HTTPS URL without credentials.');
}

const server = Bun.serve({
  hostname: host,
  port: Number(Bun.env.RUNE_DASHBOARD_PORT ?? 6536),
  async fetch(request, running) {
    const url = new URL(request.url);
    if (url.origin !== `http://${host}:${running.port}`) {
      return new Response('Invalid origin', { status: 403 });
    }
    if (request.method !== 'GET') return new Response('Method not allowed', { status: 405 });
    if (url.pathname === '/') {
      return new Response(Bun.file(new URL('index.html', dist)), {
        headers: { 'Referrer-Policy': 'no-referrer' },
      });
    }
    if (/^\/assets\/[\w-]+\.(js|css)$/.test(url.pathname)) {
      const asset = Bun.file(new URL(url.pathname.slice(1), dist));
      if (await asset.exists()) return new Response(asset);
    }
    const traceId = /^\/api\/telemetry\/([1-9]\d{0,15})\/trace$/.exec(url.pathname)?.[1];
    const endpoint = traceId ? `/v1/telemetry/${traceId}/trace`
      : Object.hasOwn(endpoints, url.pathname) ? endpoints[url.pathname as keyof typeof endpoints] : undefined;
    if (!endpoint) return new Response('Not found', { status: 404 });
    if (request.headers.get('Sec-Fetch-Site') === 'cross-site') {
      return new Response('Invalid origin', { status: 403 });
    }
    const credential = traceId ? traceKey : key;
    if (!credential) return Response.json({
      error: traceId ? 'Payload capture requires RUNE_DASHBOARD_TRACE_KEY on the dashboard and master.'
        : 'Set RUNE_API_KEY to the master client key.',
    }, { status: 503 });

    try {
      const upstream = await fetch(new URL(endpoint, master), {
        headers: { Authorization: `Bearer ${credential}` },
        signal: AbortSignal.any([request.signal, AbortSignal.timeout(4500)]),
        redirect: 'error',
      });
      if (!upstream.ok) {
        const message = traceId
          ? ({
            401: 'The master rejected the dashboard trace key.',
            403: 'Payload capture is disabled on this master.',
            404: 'Payloads are unavailable for this request. Capture applies to new requests within its recent window.',
          }[upstream.status] ?? `The master returned HTTP ${upstream.status}.`)
          : upstream.status === 401 ? 'The master rejected RUNE_API_KEY.'
          : upstream.status === 404 ? 'This master does not expose the requested endpoint. Restart it with the updated binary.'
          : `The master returned HTTP ${upstream.status}.`;
        return Response.json({ error: message }, { status: upstream.status });
      }
      return new Response(upstream.body, {
        headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', 'X-Rune-Base-Url': new URL('/v1', master).href },
      });
    } catch {
      return Response.json({ error: 'The Rune Infer master is unreachable. Check RUNE_MASTER_URL and retry.' }, { status: 502 });
    }
  },
});

console.log(`Rune Infer Dashboard ready at http://${host}:${server.port}`);
