import { parseEnv } from 'node:util';

const example = parseEnv(await Bun.file(new URL('../../../.env.example', import.meta.url)).text());
const setting = (name: string) => Bun.env[name] || example[name];
const host = setting('RUNE_DEMO_HOST')!;
const port = Number(setting('RUNE_DEMO_PORT'));
const master = new URL(Bun.env.RUNE_MASTER_URL || `http://${setting('RUNE_MASTER_HOST')}:${setting('RUNE_MASTER_PORT')}`);
const apiKey = Bun.env.RUNE_API_KEY;
const dist = new URL('../web/dist/', import.meta.url);
const paths = new Set([
  '/v1/routes/resolve', '/v1/chat/completions', '/v1/embeddings', '/v1/meshes/generations',
  '/v1/images/detections', '/v1/images/segmentations', '/v1/images/portrait-mattings',
  '/v1/images/generations', '/v1/audio/speech', '/v1/videos/generations',
]);

if (!['127.0.0.1', 'localhost', '[::1]'].includes(master.hostname) ||
    !['http:', 'https:'].includes(master.protocol) || master.username || master.password) {
  throw new Error('RUNE_MASTER_URL must be a loopback HTTP or HTTPS URL.');
}

const server = Bun.serve({
  hostname: host,
  port,
  maxRequestBodySize: 12 * 1024 * 1024,
  async fetch(request, running) {
    const url = new URL(request.url);
    const origin = `http://${host}:${running.port}`;
    if (url.origin !== origin) return new Response('Invalid host', { status: 403 });

    if (request.method === 'GET') {
      if (url.pathname === '/') return new Response(Bun.file(new URL('index.html', dist)));
      if (/^\/assets\/[\w-]+\.(js|css|png)$/.test(url.pathname)) {
        const asset = Bun.file(new URL(url.pathname.slice(1), dist));
        if (await asset.exists()) return new Response(asset);
      }
      return new Response('Not found', { status: 404 });
    }

    if (request.method !== 'POST' || url.pathname !== '/api/infer') {
      return new Response('Not found', { status: 404 });
    }
    if (request.headers.get('Origin') !== origin ||
        request.headers.get('Content-Type')?.split(';')[0] !== 'application/json') {
      return new Response('Same-origin JSON requests only', { status: 403 });
    }
    if (!apiKey) {
      return Response.json({ error: { message: 'Set RUNE_API_KEY to the master API key before starting the demo.' } }, { status: 503 });
    }

    const input = await request.json().catch(() => null);
    if (!input || !paths.has(input.path) || !input.payload ||
        typeof input.payload !== 'object' || Array.isArray(input.payload)) {
      return Response.json({ error: { message: 'Invalid demo request.' } }, { status: 400 });
    }
    running.timeout(request, 0);
    try {
      const response = await fetch(new URL(input.path, master), {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
          'x-rune-worker-only': 'true',
        },
        body: JSON.stringify(input.payload),
        redirect: 'error',
        signal: AbortSignal.any([request.signal, AbortSignal.timeout(input.path === '/v1/videos/generations' ? 600_000 : 120_000)]),
      });
      return new Response(response.body, {
        status: response.status,
        headers: { 'Content-Type': response.headers.get('Content-Type') ?? 'application/octet-stream' },
      });
    } catch {
      return Response.json({ error: { message: 'The Rune Infer master could not complete the request. Check that it is running and has a worker.' } }, { status: 502 });
    }
  },
});

console.log(`Rune Infer demo ready at http://${host}:${server.port}`);
