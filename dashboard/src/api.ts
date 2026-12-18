export const masterOrigin = import.meta.env.DEV ? import.meta.env.VITE_RUNE_MASTER_URL : location.origin;

export async function api<T = unknown>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set('X-Rune-Dashboard', '1');
  if (options.body) headers.set('Content-Type', 'application/json');
  const response = await fetch('/dashboard/api' + path, {
    ...options, headers, credentials: 'same-origin', cache: 'no-store', redirect: 'error',
  });
  if (response.status === 401) {
    if (path !== '/session' || options.method === 'DELETE') location.reload();
    throw new Error('Invalid or expired API key.');
  }
  const text = await response.text();
  let body;
  try { body = text ? JSON.parse(text) : null; }
  catch { throw new Error(response.ok ? 'Invalid dashboard response' : text); }
  if (!response.ok) {
    throw new Error(body?.error?.message || body?.error || text || response.statusText);
  }
  return body;
}
