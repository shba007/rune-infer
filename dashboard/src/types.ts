export type Phase = 'in_flight' | 'completed' | 'failed' | 'cancelled';

export interface RequestRecord {
  id: number;
  endpoint: string;
  model: string | null;
  phase: Phase;
  started_at: string;
  started_ms: number | null;
  first_token_ms: number | null;
  cached_tokens: number | null;
  status: number | null;
  latency_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  generation_ms: number | null;
  tokens_per_second: number | null;
  method: string;
  finish_reason: string | null;
  error_code: string | null;
  decode_measured: boolean;
  prompt_ms: number | null;
  prompt_tokens_per_second: number | null;
}

export type Tone = 'in_flight' | 'completed' | 'limited' | 'failed' | 'cancelled';

/** Sets the logo a `.logo` element shows. */
export const logoStyle = (model: string) => `--logo: url("/dashboard/model-icon/${encodeURIComponent(model)}")`;

export function outcome(record: RequestRecord, contextTokens?: number): { label: string; tone: Tone } {
  if (record.phase === 'in_flight') return { label: 'In flight', tone: 'in_flight' };
  if (record.phase === 'cancelled') return { label: 'Cancelled by client', tone: 'cancelled' };
  if (record.error_code === 'context_length_exceeded') return { label: 'Context exhausted', tone: 'failed' };
  if (record.phase === 'failed') {
    // A code that only repeats the HTTP status is left to the status beside it.
    const code = record.error_code !== String(record.status) && record.error_code;
    return { label: code ? `Failed · ${code}` : 'Failed', tone: 'failed' };
  }
  if (record.finish_reason === 'length') {
    const used = usedTokens(record);
    const label = !contextTokens || used === null ? 'Output or context limit reached'
      : used >= contextTokens - 1 ? 'Context exhausted' : 'Output limit reached';
    return { label, tone: 'limited' };
  }
  if (record.finish_reason === 'content_filter') return { label: 'Stopped by content filter', tone: 'limited' };
  if (record.finish_reason === 'tool_calls') return { label: 'Completed · tool call', tone: 'completed' };
  return { label: 'Completed', tone: 'completed' };
}

export function usedTokens(record: RequestRecord): number | null {
  return record.prompt_tokens === null || record.completion_tokens === null
    ? null : record.prompt_tokens + record.completion_tokens;
}

export const contextUsage = (used: number, window?: number) => window
  ? `${used.toLocaleString()} of ${window.toLocaleString()} (${Math.min(100, used * 100 / window).toFixed(0)}%)`
  : `${used.toLocaleString()} used, window unknown`;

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

/** A worker's address without the parts every address has. */
export const host = (url: string) => url.replace(/^https?:\/\/|\/$/g, '');
/** How long something has lasted, to the unit that matters. */
export const ago = (ms: number) => ms < 60_000 ? `${Math.round(ms / 1000)} s` : ms < 3_600_000 ? `${Math.floor(ms / 60_000)} min` : `${Math.floor(ms / 3_600_000)} h`;
/** A path without the prefix that Windows puts before long ones. */
export const shown = (path: string) => path.replace(/^\\\\\?\\/, '');
export function bytes(value: number | null | undefined, unit = '') {
  if (value == null) return '—';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let i = 0;
  while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
  return `${value.toFixed(i && value < 100 ? 1 : 0)} ${units[i]}${unit}`;
}

/** An error message, without the JSON and the sentence that providers wrap around it. */
export function unwrapError(text: string): { message: string; source: string } {
  const at = text.indexOf('{');
  if (at >= 0) {
    try {
      const inner = JSON.parse(text.slice(at));
      const message = inner.error?.message ?? inner.message ?? inner.error;
      if (typeof message === 'string') return { message, source: text.slice(0, at).replace(/[:\s]+$/, '') };
    } catch { /* Cut short or not JSON, so the whole text is shown. */ }
  }
  return { message: text, source: '' };
}

export const number = (value: number | null) => value === null ? '—' : value.toLocaleString();
export const duration = (value: number | null) => value === null ? '—'
  : value >= 1000 ? `${(value / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} s`
  : `${number(value)} ms`;
/** When a request arrived, on the reader's own clock. */
export const clock = (record: { started_ms: number | null; started_at?: string }) => record.started_ms
  ? new Date(record.started_ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : record.started_at ?? '—';
export const speed = (value: number | null) => value === null ? '—' : `${value.toFixed(1)} tok/s`;
