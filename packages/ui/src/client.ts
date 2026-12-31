// How the interface reaches its server. The desktop app brings another client with the same calls.
import { inject, type InjectionKey } from 'vue'

export interface Call {
  method?: 'GET' | 'POST' | 'DELETE'
  body?: unknown
  signal?: AbortSignal
}

export interface AppStatus {
  version: string
  address: string | null
  paused: boolean
  /** Why the worker is not listening, when it should be. */
  problem: string | null
  autostart: boolean
  master: string | null
  updates: boolean
}

/** What only a desktop app can do for its worker. */
export interface AppControls {
  status(): Promise<AppStatus>
  setPaused(paused: boolean): Promise<void>
  setAutostart(enabled: boolean): Promise<void>
  /** An empty address disconnects. The app restarts. */
  connect(master: string, key: string): Promise<void>
  openSettings(): Promise<void>
  /** The system's folder window. Null when it was closed without a choice. */
  pickFolder(start: string): Promise<string | null>
  checkUpdate(): Promise<string | null>
  installUpdate(): Promise<void>
}

export interface Client {
  app?: AppControls
  /** Which program the pages are shown by. A worker knows nothing of other workers or past requests. */
  kind: 'master' | 'worker'
  /** The address that OpenAI and Anthropic clients use. */
  address: string
  call<T = unknown>(path: string, options?: Call): Promise<T>
  /** Resolves when this browser is already signed in. */
  resume(): Promise<void>
  signIn(key: string, remember: boolean): Promise<void>
  signOut(): Promise<void>
}

export const clientKey: InjectionKey<Client> = Symbol('client')
export const useClient = (): Client => inject(clientKey)!

const SESSION = '/session'

export function httpClient(prefix = '/dashboard/api', kind: Client['kind'] = 'master'): Client {
  // The words browsers and proxies use for no answer differ, and none of them help.
  const silent = `This ${kind} is not answering.`
  async function send(path: string, options: Call, headers: Record<string, string> = {}): Promise<any> {
    const { method, body, signal } = options
    const response = await fetch(prefix + path, {
      method,
      signal,
      body: body === undefined ? undefined : JSON.stringify(body),
      headers: {
        'X-Rune-Dashboard': '1',
        ...(body !== undefined && { 'Content-Type': 'application/json' }),
        ...headers,
      },
      credentials: 'same-origin',
      cache: 'no-store',
      redirect: 'error',
    }).catch((cause: unknown) => {
      throw cause instanceof TypeError ? new Error(silent) : cause
    })
    if (response.status === 401) {
      if (path !== SESSION || method === 'DELETE') location.reload()
      throw new Error('Invalid or expired API key.')
    }
    const text = await response.text()
    // The server explains its own errors in JSON. A bare one comes from a proxy before it.
    if ([502, 503, 504].includes(response.status) && !text.trim().startsWith('{')) throw new Error(silent)
    let reply
    try {
      reply = text ? JSON.parse(text) : null
    } catch {
      throw new Error(response.ok ? `The ${kind} sent an unreadable answer.` : text)
    }
    if (!response.ok) throw new Error(reply?.error?.message || reply?.error || response.statusText)
    return reply
  }
  return {
    kind,
    address: `${location.origin}/v1`,
    call: (path, options = {}) => send(path, options),
    resume: () => send(SESSION, {}),
    signIn: (key, remember) =>
      send(SESSION, { method: 'POST', body: { remember } }, { Authorization: `Bearer ${key}` }),
    signOut: () => send(SESSION, { method: 'DELETE' }),
  }
}
