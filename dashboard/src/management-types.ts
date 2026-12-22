import type { RequestRecord } from './types';

export interface Candidate {
  id: string; name: string; revision: string; manifest: string; local_files?: string[];
}

interface Benchmarks {
  score?: number; unit?: string; index_name?: string; mode?: string; reasoning_effort?: string;
  cost_per_task_usd?: number; time_per_task_minutes?: number; output_tokens_per_task?: number;
  domains?: Record<string, number>;
}

export interface CatalogModel {
  id: string; name: string; locality: string; modality: string; capabilities: string[];
  engine_display?: string | null; provider?: string | null; real_life_tasks: string[];
  requests: number; errors: number; avg_tps: number | null; load_ms: number | null;
  configured?: boolean; blocker?: string; loading: boolean; resident: boolean; installed: boolean; requires_live_session: boolean;
  available_on: string[]; warm_on: string[]; download_bytes: number | null;
  candidate?: Candidate | null; benchmarks?: Benchmarks | null;
  size?: { badge: string; display: string; rank: number; params: number | null };
  primary_task?: { short: string; priority: number };
}

export interface Engine {
  id: string; label: string; installed: boolean; managed: boolean; version: string | null;
  available: string | null; action: string | null; release: boolean; remove: boolean;
}

export interface StorageEntry {
  label: string; bytes: number; children: StorageEntry[];
}

export interface LogEntry {
  level: string; message: string; target: string; ts: string;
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
    capacity?: MemoryStats & { loaded_count?: number; max_loaded_models?: number } | null;
  }[];
  requests: (Omit<RequestRecord, 'phase' | 'id' | 'started_at' | 'generation_ms'> & {
    ts: string; phase: string; error?: string;
  })[];
  server: { version: string; focused_worker: string | null; worker_error?: string | null; worker_count: number };
  performance: MemoryStats & {
    latest_tps: number | null; latency_history: number[]; tps_history: number[];
    total_requests: number; total_errors: number; avg_latency_ms: number | null;
  };
}

export interface Progress {
  id?: string; model?: string; name?: string; operation?: string;
  phase?: string; status?: string; message?: string; error?: string;
  downloaded?: number | null; total?: number | null; filename?: string | null;
}

export interface Transfer {
  worker: string; label: string; status: Progress; cancelling?: boolean; error?: string;
}
