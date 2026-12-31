// What the dashboard and the servers behind it say to each other.
import type { Resources } from './generated/Resources'
import type { StorageEntry } from './generated/StorageEntry'

export type { Gpu } from './generated/Gpu'
export type { Machine } from './generated/Machine'
export type { Sample } from './generated/Sample'
export type { Usage } from './generated/Usage'
export type { Resources, StorageEntry }

export type Phase = 'in_flight' | 'completed' | 'failed' | 'cancelled'

export interface RequestRecord {
  id: number
  endpoint: string
  model: string | null
  phase: Phase
  started_at: string
  started_ms: number | null
  first_token_ms: number | null
  cached_tokens: number | null
  status: number | null
  latency_ms: number | null
  prompt_tokens: number | null
  completion_tokens: number | null
  generation_ms: number | null
  tokens_per_second: number | null
  method: string
  finish_reason: string | null
  error_code: string | null
  decode_measured: boolean
  prompt_ms: number | null
  prompt_tokens_per_second: number | null
}

/** One published or measured score. Those without a source are not sent. */
export interface Score {
  benchmark: string
  version: string | null
  score: number
  unit?: string
  higher_is_better: boolean
  /** `independent`, `vendor`, or the name of a local test. */
  measured_by: string
  measured_on: string
  source_url?: string
  notes?: string
}

/** What installing a model takes. The master passes it on as the worker sent it. */
export interface Candidate {
  id: string
  name: string
  revision: string
  manifest: string
  local_files: string[]
  /** The installed files differ from the ones the registry lists now. */
  update: boolean
  /** Why the worker can neither add nor delete model files. */
  locked: string | null
}

export interface CatalogModel {
  id: string
  name: string
  locality: 'worker' | 'cloud'
  /** What it can do, the most important first. */
  abilities: string[]
  engine_display: string | null
  provider: string | null
  params: number | null
  scores: Score[]
  requests: number
  errors: number
  avg_tps: number | null
  load_ms: number | null
  configured: boolean
  blocker: string | null
  loading: boolean
  resident: boolean
  installed: boolean
  requires_live_session: boolean
  context_tokens: number | null
  available_on: string[]
  warm_on: string[]
  download_bytes: number | null
  candidate: Candidate | null
}

export interface Engine {
  id: string
  label: string
  installed: boolean
  managed: boolean
  version: string | null
  available: string | null
  action: 'installation' | 'update' | null
  /** Its newest release can be looked up. */
  release: boolean
  remove: boolean
  /** Why it can be neither installed nor updated. */
  reason: string | null
}

export interface LogLine {
  id: number
  at: number
  level: 'INFO' | 'WARN' | 'ERROR'
  message: string
  /** The request the line is about. */
  request_id: number | null
}

export interface LogReply {
  logs: LogLine[]
  /** The oldest line still kept. Everything before it was cleared or dropped. */
  oldest: number
}

export interface Capacity {
  vram_total_bytes?: number | null
  vram_used_bytes?: number | null
  loaded_count?: number
  max_loaded_models?: number
}

export interface WorkerSummary {
  url: string
  locality: string
  model_ids: string[]
  warm_model_ids: string[]
  loading_model_ids: string[]
  active_requests: number
  capacity: Capacity | null
  online: boolean
  /** Time since it last answered. */
  silent_ms: number
}

export interface Snapshot {
  server: { version: string; focused_worker: string | null; worker_error: string | null }
  workers: WorkerSummary[]
  models: CatalogModel[]
  requests: RequestRecord[]
}

export interface MonitorReply {
  now: number
  /** Tokens written in each second, by Unix time. */
  output: [number, number][]
  resources: Resources | null
  error: string | null
}

/** A download or installation as the worker reports it. */
export interface Progress {
  id?: string
  model?: string
  name?: string
  operation?: string
  phase?: string
  status?: string
  message?: string
  error?: string
  downloaded?: number | null
  total?: number | null
  filename?: string | null
  /** All files of the model together. Older workers only report the current file. */
  received?: number | null
  size?: number | null
}
