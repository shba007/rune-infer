// What the master and a worker's own interface both make of a worker's answers.
import type { CatalogModel, Engine, Score } from '../types'

/** A model as a worker or the master lists it. */
export interface Model {
  id: string
  tasks?: string[]
  engine?: string | null
  installed?: boolean | null
  resident?: boolean | null
  status?: string | null
  [field: string]: unknown
}

export interface Context {
  /** What a client of this server can ask for now. */
  available: Map<string, Model>
  cloudModels: ReadonlyMap<string, { name: string; provider: string; benchmarks?: unknown }>
  workers: { url: string; models: Model[] }[]
  stats: ReadonlyMap<string, { requests?: number; errors?: number; speeds?: number; measured?: number }>
}

const ENGINE_IDS: Record<string, string> = {
  'llama-cpp': 'llama-server',
  'llama-cpp-unsloth': 'llama-server-unsloth',
  'llama-cpp-prism': 'llama-server-prism',
  'sd-cpp': 'sd-server',
  'sd-cpp-unsloth': 'sd-server-unsloth',
}
export const engineId = (name: string) => ENGINE_IDS[name] ?? name
const ENGINE_NAMES = new Map(Object.entries(ENGINE_IDS).map(([name, id]) => [id, name]))
/** The name of an engine as people see it. */
export const engineName = (id: string) => ENGINE_NAMES.get(id) ?? id

/** This engine answers live sessions only, so its models are never loaded on request. */
const LIVE_ENGINE = 'speech-cpp'

export interface Listed {
  name: string
  tasks: string[]
  engine?: string
  params?: number
  benchmarks?: unknown
}
export interface Offer {
  id: string
  name: string
  revision: string
  manifest: string
  bytes: number
  engine?: string
  tasks?: string[]
  capabilities?: string[]
  params?: number
  localFiles?: string[]
  update?: boolean
  locked?: string
}

/** What a worker has configured and could install. It changes rarely, and takes the worker long to list. */
export interface Inventory {
  catalog: Map<string, Listed>
  candidates: Map<string, Offer>
  blockers: Record<string, string>
  unsupported: Map<string, string>
  error?: string
}

export const NOTHING: Inventory = { catalog: new Map(), candidates: new Map(), blockers: {}, unsupported: new Map() }

function readCatalog(text: string): Inventory['catalog'] {
  const { models } = JSON.parse(text) as { models: any[] }
  return new Map(
    models.map((entry) => [
      entry.id,
      {
        name: entry.name,
        tasks: entry.tasks ?? [],
        engine: entry.engine?.preferred ?? entry.engine?.supported?.[0],
        params: entry.local?.params,
        benchmarks: entry.benchmarks,
      },
    ])
  )
}

export async function fetchInventory(read: <T>(path: string) => Promise<T>): Promise<Inventory> {
  const [listed, offered] = await Promise.allSettled([
    read<any>('/v1/management/catalog').then((reply) => ({
      catalog: readCatalog(reply.catalog),
      blockers: reply.blockers ?? {},
      unsupported: new Map<string, string>(reply.unsupported ?? []),
    })),
    read<Offer[]>('/v1/management/model-candidates').then((list) => new Map(list.map((entry) => [entry.id, entry]))),
  ])
  return {
    ...NOTHING,
    ...(listed.status === 'fulfilled' ? listed.value : { error: "Could not read this worker's model catalog." }),
    ...(offered.status === 'fulfilled'
      ? { candidates: offered.value }
      : { error: 'Could not read what this worker can install.' }),
  }
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

/** The parameter count, or the size a model states in its own name. Never a guess. */
export function parameterCount(id: string, name: string, known?: number): number | null {
  if (known) return known
  for (const word of `${id} ${name}`.toLowerCase().split(/[^\p{L}\p{N}.]/u)) {
    const [, count, unit] = /^(\d+(?:\.\d*)?|\.\d+)([bm])$/.exec(word) ?? []
    if (count) return Math.trunc(Number(count) * (unit === 'b' ? 1e9 : 1e6))
  }
  return null
}

const NAMED: Record<string, string> = {
  matting: 'Background removal',
  mesh: '3D models',
  depth: 'Depth',
  segmentation: 'Segmentation',
  embedding: 'Embeddings',
  ranking: 'Reranking',
  moderation: 'Moderation',
  intent: 'Intents',
  decision: 'Decisions',
  wakeword: 'Wake word',
  diarization: 'Speaker labels',
  vad: 'Voice detection',
}

function abilitiesOf(task: string, says: (word: string) => boolean): string[] {
  const split = task.lastIndexOf('-to-')
  if (split < 0) return [task]
  const input = task.slice(0, split)
  const output = task.slice(split + 4)
  const takes = (kind: string) => input.split('-').includes(kind)
  switch (output) {
    case 'text':
      if (input === 'audio' || input === 'speech') return ['Transcription']
      return [
        ...(takes('text') ? ['Chat'] : []),
        ...(takes('image') ? ['Vision'] : []),
        ...(takes('video') ? ['Video input'] : []),
        ...(takes('audio') ? ['Audio input'] : []),
      ]
    case 'image':
      return [says('upscale') ? 'Upscaling' : takes('image') ? 'Image editing' : 'Image generation']
    case 'video':
      // A matting model returns the same video with its background removed.
      if (says('matting')) return ['Background removal']
      return [takes('video') ? 'Video editing' : takes('image') ? 'Image to video' : 'Video generation']
    case 'audio':
    case 'speech':
      return [takes('audio') || takes('speech') ? 'Voice chat' : says('music') ? 'Music' : 'Speech']
    case 'detection':
      // Several image models answer in the detection format without finding objects.
      if (says('segmentation')) return ['Segmentation']
      return [says('pose') ? 'Keypoints' : says('detect') || says('box') ? 'Detection' : 'Image analysis']
    case 'classification':
      // Some models answer in the class format with angles instead of classes.
      return [says('gaze') ? 'Gaze' : says('head pose') ? 'Head pose' : 'Classification']
  }
  return [Object.hasOwn(NAMED, output) ? NAMED[output]! : output]
}

/** What a model can do, in the order that matters most. Capabilities only tell apart models that share a task. */
export function abilities(tasks: string[], capabilities: string[]): string[] {
  // Some catalogs repeat the tasks among the capabilities.
  const own = capabilities.filter((name) => !tasks.includes(name)).map((name) => name.toLowerCase())
  const says = (word: string) => own.some((name) => name.includes(word))
  const chats = tasks.some((task) => task.endsWith('-to-text') && !/^(audio|speech)-to-text$/.test(task))
  return [
    ...new Set([
      ...tasks.flatMap((task) => abilitiesOf(task, says)),
      ...(chats && says('tool') ? ['Tools'] : []),
      ...(chats && (says('coding') || says('coder')) ? ['Code'] : []),
    ]),
  ]
}

/** Scores that say where they come from: a published source, or a run of our own. */
export function traceableScores(benchmarks: unknown): Score[] {
  const results: unknown[] = isObject(benchmarks) && Array.isArray(benchmarks.results) ? benchmarks.results : []
  return results.filter(
    (result: any) =>
      typeof result?.score === 'number' &&
      result.measured_on &&
      (result.source_url || String(result.measured_by ?? '').startsWith('local'))
  ) as Score[]
}

/** Everything that is known about the models, one row each. */
export function modelRows(reported: Model[], inventory: Inventory, context: Context): CatalogModel[] {
  const { catalog, candidates, blockers, unsupported } = inventory
  const local = new Map(reported.map((model) => [model.id, model]))
  const { available, cloudModels, workers, stats } = context
  const everywhere = new Map<string, Model>([...available, ...local])
  for (const [id, { tasks, engine }] of catalog) if (!everywhere.has(id)) everywhere.set(id, { id, tasks, engine })
  for (const id of candidates.keys()) if (!everywhere.has(id)) everywhere.set(id, { id })
  for (const id of unsupported.keys()) if (!everywhere.has(id)) everywhere.set(id, { id })

  const on = (id: string, accept: (model: Model) => unknown) =>
    workers.filter(({ models }) => models.some((model) => model.id === id && accept(model))).map(({ url }) => url)

  return [...everywhere.values()].map((model): CatalogModel => {
    const { id } = model
    const here = local.get(id)
    const candidate = candidates.get(id)
    const cloud = cloudModels.get(id)
    const listed = catalog.get(id)
    // A model known only from the registry is described by its entry there.
    const offered = !available.has(id) && !here && !listed ? candidate : undefined
    const tasks = model.tasks ?? offered?.tasks ?? []
    const engine = model.engine || offered?.engine || null
    const name = cloud?.name ?? listed?.name ?? offered?.name ?? id
    const resident = here?.resident === true
    const loading = here?.status === 'loading'
    const installed = cloud !== undefined || (here !== undefined && here.installed !== false)
    const blocker = listed
      ? resident || loading
        ? undefined
        : blockers[id]
      : installed || candidate
        ? undefined
        : unsupported.get(id)
    const { requests = 0, errors = 0, speeds = 0, measured = 0 } = stats.get(id) ?? {}
    return {
      id,
      name,
      provider: cloud?.provider ?? null,
      engine_display: engine && engineName(engine),
      locality: cloud ? 'cloud' : 'worker',
      abilities: abilities(tasks, (model.capabilities as string[] | undefined) ?? offered?.capabilities ?? []),
      params: parameterCount(id, name, listed?.params ?? offered?.params),
      scores: traceableScores(cloud?.benchmarks ?? listed?.benchmarks),
      resident,
      loading,
      load_ms: (here?.load_ms_estimate as number | undefined) ?? null,
      context_tokens: (model.context_tokens as number | undefined) ?? null,
      installed,
      configured: listed !== undefined,
      blocker: blocker ?? null,
      requires_live_session: !cloud && engine === LIVE_ENGINE,
      download_bytes: candidate?.bytes ?? null,
      candidate: candidate
        ? {
            id: candidate.id,
            name: candidate.name,
            revision: candidate.revision,
            manifest: candidate.manifest,
            local_files: candidate.localFiles ?? [],
            update: candidate.update ?? false,
            locked: candidate.locked ?? null,
          }
        : null,
      requests,
      errors,
      avg_tps: measured ? speeds / measured : null,
      warm_on: on(id, (entry) => entry.resident),
      available_on: on(id, () => true),
    }
  })
}

/** The engines a worker reports, as the Engines page shows them. */
export function engineList(reported: any[] | undefined): Engine[] {
  return (reported ?? [])
    .filter((item) => typeof item?.name === 'string')
    .map((item): Engine => {
      const installed = item.installed === true
      return {
        id: item.name,
        label: item.display_name ?? item.name,
        installed,
        managed: item.managed === true,
        version: installed ? item.installed_display_version || item.version || null : null,
        available: item.available_display_version ?? null,
        action: item.installation_available ? 'installation' : item.update_available ? 'update' : null,
        reason: item.unavailable_reason ?? null,
        release: item.release_check_available === true,
        remove: installed && item.managed === true,
      }
    })
}
