import type { RequestRecord } from './types';

export interface Candidate {
  id: string; name: string; revision: string; manifest: string; local_files?: string[];
  /** The installed files differ from the ones the registry lists now. */
  update?: boolean;
  /** Why the worker can neither add nor delete model files. */
  locked?: string | null;
}

/** One published or measured score. Those without a source are not sent. */
export interface Score {
  benchmark: string; version: string | null; score: number; unit?: string; higher_is_better: boolean;
  /** `independent`, `vendor`, or the name of a local test. */
  measured_by: string; measured_on: string; source_url?: string; notes?: string;
}

export interface CatalogModel {
  id: string; name: string; locality: string;
  /** What it can do, the most important first. */
  abilities: string[];
  engine_display?: string | null; provider?: string | null; params: number | null; scores: Score[];
  requests: number; errors: number; avg_tps: number | null; load_ms: number | null;
  configured?: boolean; blocker?: string; loading: boolean; resident: boolean; installed: boolean; requires_live_session: boolean;
  context_tokens?: number | null; available_on: string[]; warm_on: string[]; download_bytes: number | null;
  candidate?: Candidate | null;
}

export interface Engine {
  id: string; label: string; installed: boolean; managed: boolean; version: string | null;
  available: string | null; action: string | null; release: boolean; remove: boolean;
  /** Why it can be neither installed nor updated. */
  reason: string | null;
}

export interface StorageEntry {
  label: string; bytes: number; children: StorageEntry[];
  path?: string;
  /** Only for files, and missing from workers that do not judge them yet. */
  usage?: 'used' | 'nearby' | 'unfinished' | 'unused';
  /** The models that use it, or that it lies beside. */
  models?: string[];
  /** It has more than one name on the disk, and only the first counts its size. */
  linked?: boolean;
  /** Nothing in it is needed, and the worker can delete it. */
  removable?: boolean;
}

export interface LogEntry {
  id: number; at: number; level: string; target: string; message: string;
  /** The request the line is about. */
  request_id: number | null;
}

interface MemoryStats {
  vram_total_bytes?: number | null; vram_used_bytes?: number | null;
}

export interface Snapshot {
  models: CatalogModel[];
  logs: LogEntry[];
  workers: {
    url: string; locality: string; model_ids: string[]; active_requests: number;
    warm_model_ids: string[]; loading_model_ids: string[];
    online: boolean;
    /** Time since it last answered. */
    silent_ms: number;
    capacity?: MemoryStats & { loaded_count?: number; max_loaded_models?: number } | null;
  }[];
  requests: (Omit<RequestRecord, 'phase' | 'started_at' | 'method' | 'decode_measured'> & { phase: string })[];
  server: { version: string; focused_worker: string | null; worker_error?: string | null; worker_count: number };
}

/** What the dashboard knows, published after every read. */
export interface View {
  storage: { entries: StorageEntry[]; skipped: number; loaded: boolean; reading: boolean; error: string };
  /** What is being installed, at most one job for each worker. */
  jobs: Transfer[];
  data: Snapshot | null; worker: string | null;
  /** Why the latest read of the master failed, and when one last worked. */
  readError: string; lastRead: string;
  engines: Engine[]; enginesLoaded: boolean; enginesError: string;
  /** The chosen worker answers, and nothing is being installed on it. */
  ready: boolean; busy: boolean;
  /** Loads, unloads and removals under way on the chosen worker, and why the last one failed, by model. */
  changes: Record<string, { doing: string; since: number }>; failures: Record<string, string>;
  /** The same for every worker, by `${worker} ${model}`. */
  fleet: { changes: Record<string, { doing: string; since: number }>; failures: Record<string, string> };
}

export interface Gpu {
  name: string; load: number | null; memory_used: number | null; memory_total: number | null;
  temperature: number | null; power: number | null; power_limit: number | null;
  clock_mhz: number | null; fan: number | null; pcie: string | null;
}

/** One hardware reading. Rates are bytes per second, and null means not measured. */
export interface Sample {
  at: number; cpu: number | null; own_cpu: number | null; own_memory: number | null;
  memory_used: number | null; memory_total: number | null; swap_used: number | null; swap_total: number | null;
  disk_read: number | null; disk_write: number | null; net_in: number | null; net_out: number | null; gpus: Gpu[];
}

export interface Resources {
  machine: { cpu: string | null; cores: number | null; threads: number; container: boolean };
  threads: number[]; models_total: number | null; models_free: number | null; samples: Sample[];
}

export interface MonitorReply {
  now: number; output: [number, number][]; resources: Resources | null; error: string | null;
}

export interface Progress {
  id?: string; model?: string; name?: string; operation?: string;
  phase?: string; status?: string; message?: string; error?: string;
  downloaded?: number | null; total?: number | null; filename?: string | null;
  /** All files of the model together. Older workers only report the current file. */
  received?: number | null; size?: number | null;
}

export interface Transfer {
  worker: string; label: string; status: Progress; cancelling?: boolean; error?: string;
  /** Bytes per second over the last seconds, once there is enough to tell. */
  rate?: number;
}
