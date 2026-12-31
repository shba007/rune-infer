import type { Change } from './dashboard'
import type { CatalogModel, Score } from './types'

export type Kind = 'loaded' | 'installed' | 'broken' | 'cloud' | 'away' | 'available' | 'unsupported'
/** What can be used now comes first. */
export const order: Kind[] = ['loaded', 'installed', 'broken', 'cloud', 'away', 'available', 'unsupported']

export const elsewhere = (m: CatalogModel, worker: string | null) => m.available_on.filter((url) => url !== worker)

export interface Standing {
  kind: Kind
  tone: string
  cls: string
  text: string
}

/** Where a model stands on the chosen worker, in words. */
export function standing(
  m: CatalogModel,
  { worker, ready, change }: { worker: string | null; ready: boolean; change?: Change }
): Standing {
  if (change) return { kind: 'loaded', tone: 'in_flight', cls: '', text: change.doing }
  if (m.blocker) {
    return m.installed || m.configured
      ? { kind: 'broken', tone: 'limited', cls: 'warn', text: 'Needs attention' }
      : { kind: 'unsupported', tone: '', cls: 'dim', text: 'Unsupported' }
  }
  if (m.loading) return { kind: 'loaded', tone: 'in_flight', cls: '', text: 'Loading' }
  if (m.resident) return { kind: 'loaded', tone: 'completed', cls: 'ok', text: 'Loaded' }
  if (m.locality === 'cloud') return { kind: 'cloud', tone: 'ready', cls: '', text: 'Cloud' }
  if (m.requires_live_session && m.installed) return { kind: 'installed', tone: 'ready', cls: '', text: 'Live session' }
  if (m.installed) return { kind: 'installed', tone: 'ready', cls: '', text: 'Installed' }
  if (m.download_bytes != null) return { kind: 'available', tone: '', cls: 'dim', text: 'Not installed' }
  // Its own worker is silent: that is not another worker, and not a missing install.
  if (!ready && m.available_on.includes(worker ?? ''))
    return { kind: 'away', tone: 'failed', cls: 'dim', text: 'Worker offline' }
  return elsewhere(m, worker).length
    ? { kind: 'away', tone: '', cls: 'dim', text: 'On another worker' }
    : { kind: 'available', tone: '', cls: 'dim', text: 'Manual install' }
}

/** Why a model cannot be used, for somebody who has not read the code. */
export function explain(blocker: string) {
  if (/missing field|unknown field|unknown variant/i.test(blocker))
    return 'Its entry in the model registry is incomplete, so Rune cannot install it yet.'
  if (/unsupported model format or engine/i.test(blocker)) return 'No engine in Rune can run its files yet.'
  if (/unsupported companion/i.test(blocker)) return 'It needs extra files that Rune cannot set up yet.'
  if (/^Missing or empty weights?/i.test(blocker))
    return 'Its weights file is missing on the worker. Install it again, or put the file back.'
  const part = /^Missing or empty (.+)$/i.exec(blocker)
  if (part) return `Its ${part[1]} file is missing on the worker.`
  const engine = /^No installed engine for (.+)$/i.exec(blocker)
  if (engine) return `Install ${engine[1].replaceAll(' / ', ' or ')} on the Engines page to use it.`
  return blocker
}

export const sizes = [
  { id: 'tiny', name: 'Tiny, up to 4B', over: 0, to: 4e9 },
  { id: 'small', name: 'Small, 4B to 40B', over: 4e9, to: 40e9 },
  { id: 'medium', name: 'Medium, 40B to 150B', over: 40e9, to: 150e9 },
  { id: 'large', name: 'Large, over 150B', over: 150e9, to: Infinity },
]

/** Scores compare only within one benchmark and one version of it. */
export const benchmark = (score: Score) =>
  score.version ? `${score.benchmark} · ${/^v/i.test(score.version) ? '' : 'v'}${score.version}` : score.benchmark
/** The benchmark's name already says what most scores are. */
export const points = ({ score, unit = '' }: Score) =>
  `${score.toLocaleString(undefined, { maximumFractionDigits: 3 })}${unit === '%' ? '%' : ['Elo', 'years', 'degrees'].includes(unit) ? ` ${unit}` : ''}`
export const measured = ({ measured_by: by }: Score) =>
  by.startsWith('local') ? 'Own test' : by.charAt(0).toUpperCase() + by.slice(1)

export const engineOf = (m: CatalogModel) => m.provider || m.engine_display || ''
