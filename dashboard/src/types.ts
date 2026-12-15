export type Phase = 'in_flight' | 'completed' | 'failed' | 'cancelled';

export interface RequestRecord {
  id: number;
  endpoint: string;
  model: string | null;
  phase: Phase;
  started_at: string;
  status: number | null;
  latency_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  generation_ms: number | null;
  tokens_per_second: number | null;
}

export interface Model {
  id: string;
  context_tokens?: number;
  tasks?: string[];
  engine?: string;
  locality?: string;
  modalities_in?: string[];
  modalities_out?: string[];
}

export interface Worker {
  url: string;
  model_ids: string[];
  active_requests: number;
}

export const number = (value: number | null) => value === null ? '—' : value.toLocaleString();
export const duration = (value: number | null) => value === null ? '—'
  : value >= 1000 ? `${(value / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} s`
  : `${number(value)} ms`;
export const speed = (value: number | null) => value === null ? '—' : `${value.toFixed(1)} tok/s`;
