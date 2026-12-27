export const masterOrigin = import.meta.env.DEV ? import.meta.env.VITE_RUNE_MASTER_URL : location.origin;

/** The words browsers and proxies use for no answer differ, and none of them help. */
const silent = 'This master is not answering.';

export async function api<T = unknown>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set('X-Rune-Dashboard', '1');
  if (options.body) headers.set('Content-Type', 'application/json');
  const response = await fetch('/dashboard/api' + path, {
    ...options, headers, credentials: 'same-origin', cache: 'no-store', redirect: 'error',
  }).catch((cause: unknown) => { throw cause instanceof TypeError ? new Error(silent) : cause; });
  if (response.status === 401) {
    if (path !== '/session' || options.method === 'DELETE') location.reload();
    throw new Error('Invalid or expired API key.');
  }
  const text = await response.text();
  // The master explains its own errors in JSON. A bare one comes from a proxy before it.
  if ([502, 503, 504].includes(response.status) && !text.trim().startsWith('{')) throw new Error(silent);
  let body;
  try { body = text ? JSON.parse(text) : null; }
  catch { throw new Error(response.ok ? 'Invalid dashboard response' : text); }
  if (!response.ok) {
    throw new Error(body?.error?.message || body?.error || text || response.statusText);
  }
  return body;
}
