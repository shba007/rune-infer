import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { z } from 'zod'
import { bundled_defaults } from '../../../../config/server.json'

export const defaults = bundled_defaults
/** The build puts the version of the release here. */
export const version = process.env.RUNE_VERSION ?? 'dev'

const limits = defaults.proxy_rate_limits
const count = z.int().nonnegative()
// Every key is known, so that a typing mistake cannot be ignored silently.
const cloudModel = z.strictObject({
  id: z.string().trim().min(1),
  name: z.string(),
  description: z.string().optional(),
  release_date: z.iso.date().nullish(),
  modality: z.string().optional(),
  capabilities: z.array(z.string()).nullish(),
  tasks: z.array(z.string()).default([]),
  audio_operations: z.unknown().optional(),
  tool_call_support: z.unknown().optional(),
  structured_output_support: z.unknown().optional(),
  image_reference_checks: z.unknown().optional(),
  aliases: z.array(z.string()).optional(),
  roles: z.array(z.string()).optional(),
  max_context_length: count.nullish(),
  benchmarks: z.unknown().optional(),
  extra: z.strictObject({}).optional(),
  sampling: z
    .strictObject({
      temperature: z.number().nullish(),
      top_p: z.number().nullish(),
      top_k: count.nullish(),
      min_p: z.number().nullish(),
      max_tokens: z.int().positive().nullish(),
      reasoning_effort: z.string().nullish(),
    })
    .default({}),
  remote: z.strictObject({
    provider: z
      .enum(['openai', 'anthropic', 'google', 'gemini', 'openrouter', 'custom'])
      .transform((name) => (name === 'gemini' ? 'google' : name)),
    upstream_model: z.string(),
    api_key: z.string(),
    base_url: z.url({ protocol: /^https?$/ }).nullish(),
    rate_limit: z
      .strictObject({
        requests_per_minute: z.int().positive().default(limits.requests_per_minute),
        max_concurrent: z.int().positive().default(limits.max_concurrent),
        queue_timeout_seconds: z.int().positive().default(limits.queue_timeout_seconds),
        max_retries: count.default(limits.max_retries),
        retry_delay_ms: count.default(limits.retry_delay_ms),
        retry_timeout_seconds: count.default(limits.retry_timeout_seconds),
        // Accepted but not enforced, as in the Rust master.
        tokens_per_minute: count.nullish(),
        requests_per_day: count.nullish(),
      })
      .nullish()
      .transform((given) => given ?? { ...limits }),
  }),
})
const catalogFile = z.object({ schema_version: z.literal(3), models: z.array(z.looseObject({})) })
const serverFile = z.object({
  schema_version: z.literal(3),
  server: z.looseObject({
    host: z.string().nullish(),
    port: z.int().min(0).max(65535).nullish(),
    api_key: z.string().nullish(),
    private_workers: z.array(z.string()).nullish(),
  }),
})

export type CloudModel = z.infer<typeof cloudModel>

export interface Settings {
  host: string
  port: number
  apiKey: string
  masterKey: string
  workerKey?: string
  /** The header in which a proxy in front of the master names the visitor. */
  clientIpHeader?: string
  /** Origins of the workers the owner approved for sensitive requests. */
  privateWorkers: Set<string>
  cloud: Map<string, CloudModel>
}

/** Set once by the start-up plugin, before the first request. */
export let settings: Settings

export function loadSettings() {
  settings = read(resolve(process.env.RUNE_MASTER_HOME || '.', 'config'))
}

const env = (name: string) => process.env[name]?.trim() || undefined

/** Replaces `{{NAME}}` in every string, so that a value cannot change the structure of the file. */
function fill<T>(value: T): T {
  if (typeof value === 'string') {
    return value.replace(/\{\{(.*?)\}\}/g, (_, raw: string) => {
      const found = process.env[raw.trim()]
      if (found === undefined) throw new Error(`The configuration uses {{${raw.trim()}}}, but that variable is not set`)
      return found
    }) as T
  }
  if (Array.isArray(value)) return value.map(fill) as T
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, entry]) => [key, fill(entry)])) as T
  }
  return value
}

function parse<T extends z.ZodType>(schema: T, value: unknown, what: string): z.infer<T> {
  const result = schema.safeParse(value)
  if (result.success) return result.data
  const [issue] = result.error.issues
  throw new Error(`${what} is not valid: ${issue!.path.join('.')}: ${issue!.message}`)
}

function readJson(path: string): unknown {
  try {
    return JSON.parse(readFileSync(path, 'utf8'))
  } catch (error) {
    throw new Error(`Could not read ${path}`, { cause: error })
  }
}

function read(directory: string): Settings {
  const serverPath = join(directory, 'server.json')
  const server = existsSync(serverPath) ? parse(serverFile, fill(readJson(serverPath)), serverPath).server : {}

  const apiKey = server.api_key?.trim() || env('RUNE_API_KEY')
  if (!apiKey) throw new Error('The master needs RUNE_API_KEY')
  const masterKey = env('RUNE_MASTER_KEY')
  if (!masterKey) throw new Error('The master needs RUNE_MASTER_KEY')
  const workerKey = env('RUNE_WORKER_KEY')
  if (workerKey === apiKey) throw new Error('RUNE_API_KEY and RUNE_WORKER_KEY must be different')
  if (masterKey === apiKey || masterKey === workerKey) {
    throw new Error('RUNE_MASTER_KEY must differ from RUNE_API_KEY and RUNE_WORKER_KEY')
  }

  const port = env('RUNE_MASTER_PORT') ?? server.port ?? defaults.listen.master.port
  if (!/^\d{1,5}$/.test(String(port)) || Number(port) > 65535) {
    throw new Error('RUNE_MASTER_PORT must be a number up to 65535')
  }
  return {
    host: env('RUNE_MASTER_HOST') ?? server.host ?? defaults.listen.master.host,
    port: Number(port),
    apiKey,
    masterKey,
    workerKey,
    clientIpHeader: env('RUNE_CLIENT_IP_HEADER')?.toLowerCase(),
    privateWorkers: privateWorkers(
      server.private_workers?.length ? server.private_workers : (env('RUNE_PRIVATE_WORKERS') ?? '').split(',')
    ),
    cloud: cloudModels(join(directory, 'catalog.json')),
  }
}

function privateWorkers(entries: string[]): Set<string> {
  return new Set(
    entries
      .map((entry) => entry.trim())
      .filter(Boolean)
      .map((entry) => {
        const url = URL.parse(entry)
        if (!url?.host || !/^https?:$/.test(url.protocol)) {
          throw new Error(`Private worker '${entry}' must be an http(s) address`)
        }
        return url.origin
      })
  )
}

function cloudModels(path: string): Map<string, CloudModel> {
  const models = new Map<string, CloudModel>()
  if (!existsSync(path)) return models
  for (const entry of parse(catalogFile, readJson(path), path).models) {
    // A catalog shared with a worker also lists local models, whose variables may not be set here.
    if (!entry.remote) continue
    const model = parse(cloudModel, fill(entry), `${path}: ${entry.id}`)
    if (models.has(model.id)) throw new Error(`${path} lists ${model.id} twice`)
    models.set(model.id, model)
  }
  return models
}
