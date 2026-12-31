// Inside the desktop app the pages ask the app itself, which holds the worker. No key is involved.
import { invoke, isTauri } from '@tauri-apps/api/core'
import type { AppControls, AppStatus, Call, Client } from 'rune-infer-ui'

export { isTauri }

/** The app refuses with plain words, which become errors like any other. */
const ask = <T>(command: string, args?: Record<string, unknown>) =>
  invoke<T>(command, args).catch((reason: unknown) => {
    throw new Error(String(reason))
  })

const app: AppControls = {
  status: () => ask<AppStatus>('status'),
  setPaused: (paused) => ask('set_paused', { paused }),
  setAutostart: (enabled) => ask('set_autostart', { enabled }),
  connect: (master, key) => ask('connect', { master, key }),
  openSettings: () => ask('open_settings'),
  pickFolder: (start) => ask<string | null>('pick_folder', { start }),
  checkUpdate: () => ask<string | null>('check_update'),
  installUpdate: () => ask('install_update'),
}

export async function desktopClient(): Promise<Client> {
  const status = await app.status().catch(() => undefined)
  return {
    kind: 'worker',
    address: `${status?.address ?? location.origin}/v1`,
    app,
    async call<T>(path: string, { method = 'GET', body }: Call = {}) {
      const reply = await ask<{ status: number; body: string }>('api', {
        method,
        path,
        body: body === undefined ? null : JSON.stringify(body),
      })
      let value
      try {
        value = reply.body ? JSON.parse(reply.body) : null
      } catch {
        throw new Error(reply.body)
      }
      if (reply.status >= 400) throw new Error(value?.error?.message || value?.error || `Error ${reply.status}`)
      return value as T
    },
    resume: () => Promise.resolve(),
    signIn: () => Promise.resolve(),
    signOut: () => Promise.resolve(),
  }
}
