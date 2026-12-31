import type { RequestRecord } from './types'

export type Tone = 'in_flight' | 'completed' | 'limited' | 'failed' | 'cancelled'

/** A model as `/v1/models` lists it. */
export interface ListedModel {
  id: string
  context_tokens?: number
  tasks?: string[]
  engine?: string
  locality?: string
  modalities_in?: string[]
  modalities_out?: string[]
}

export const usedTokens = ({ prompt_tokens, completion_tokens }: RequestRecord): number | null =>
  prompt_tokens === null || completion_tokens === null ? null : prompt_tokens + completion_tokens

export const contextUsage = (used: number, window?: number) =>
  window
    ? `${used.toLocaleString()} of ${window.toLocaleString()} (${Math.min(100, (used * 100) / window).toFixed(0)}%)`
    : `${used.toLocaleString()} used, window unknown`

export function outcome(record: RequestRecord, contextTokens?: number): { label: string; tone: Tone } {
  if (record.phase === 'in_flight') return { label: 'In flight', tone: 'in_flight' }
  if (record.phase === 'cancelled') return { label: 'Cancelled by client', tone: 'cancelled' }
  if (record.error_code === 'context_length_exceeded') return { label: 'Context exhausted', tone: 'failed' }
  if (record.phase === 'failed') {
    // A code that only repeats the HTTP status is left to the status beside it.
    const code = record.error_code !== String(record.status) && record.error_code
    return { label: code ? `Failed · ${code}` : 'Failed', tone: 'failed' }
  }
  if (record.finish_reason === 'length') {
    const used = usedTokens(record)
    if (!contextTokens || used === null) return { label: 'Output or context limit reached', tone: 'limited' }
    return { label: used >= contextTokens - 1 ? 'Context exhausted' : 'Output limit reached', tone: 'limited' }
  }
  if (record.finish_reason === 'content_filter') return { label: 'Stopped by content filter', tone: 'limited' }
  if (record.finish_reason === 'tool_calls') return { label: 'Completed · tool call', tone: 'completed' }
  return { label: 'Completed', tone: 'completed' }
}

/** The same in a word or two, for the overview. */
export function briefOutcome(record: RequestRecord): { label: string; tone: Tone } {
  if (record.phase === 'in_flight') return { label: record.model ? 'Generating' : 'Waiting', tone: 'in_flight' }
  if (record.phase === 'cancelled') return { label: 'Cancelled', tone: 'cancelled' }
  if (record.phase === 'failed') return { label: `Failed${record.status ? ` ${record.status}` : ''}`, tone: 'failed' }
  return record.finish_reason === 'length'
    ? { label: 'Hit limit', tone: 'limited' }
    : { label: 'Completed', tone: 'completed' }
}

/** An error message, without the JSON and the sentence that providers wrap around it. */
export function unwrapError(text: string): { message: string; source: string } {
  const at = text.indexOf('{')
  if (at >= 0) {
    try {
      const inner = JSON.parse(text.slice(at))
      const message = inner.error?.message ?? inner.message ?? inner.error
      if (typeof message === 'string') return { message, source: text.slice(0, at).replace(/[:\s]+$/, '') }
    } catch {
      // Cut short or not JSON, so the whole text is shown.
    }
  }
  return { message: text, source: '' }
}
