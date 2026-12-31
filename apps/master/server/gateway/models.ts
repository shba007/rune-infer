import { engineId } from 'rune-infer-ui/catalog'
import operations from '../../../../config/api-operations.json'
import routes from '../../../../config/routes.json'
import { isObject, parseJson } from './body'
import { defaults, settings } from './config'
import { log } from './log'
import { apiError, json, type Reply } from './reply'
import type { Incoming } from './request'
import { blockedReason, currentWorkers, type ModelInfo } from './workers'

const CREATED = 1727827200

function cloudInfo(id: string): ModelInfo {
  const model = settings.cloud.get(id)!
  return {
    id,
    object: 'model',
    created: CREATED,
    owned_by: model.remote.provider,
    permission: [],
    root: id,
    parent: null,
    ...(model.capabilities ? { capabilities: model.capabilities } : {}),
    ...(model.tasks.length ? { tasks: model.tasks } : {}),
    locality: 'cloud',
  }
}

export function availableModels(): Map<string, ModelInfo> {
  const models = new Map<string, ModelInfo>()
  for (const worker of currentWorkers()) {
    for (const model of worker.models) {
      if (!models.has(model.id)) models.set(model.id, { ...model, locality: 'worker' })
    }
  }
  for (const id of settings.cloud.keys()) models.set(id, cloudInfo(id))
  return new Map([...models].sort(([a], [b]) => (a < b ? -1 : 1)))
}

export const listModels = () => json({ object: 'list', data: [...availableModels().values()] })

export const modelUnavailable = (id: string, reason: string) =>
  apiError(503, 'model_unavailable', `Model '${id}' is unavailable: ${reason}`, { param: 'model' })

export function describeModel(id: string): Reply {
  const model = availableModels().get(id)
  if (model) return json(model)
  const reason = blockedReason(id)
  return reason ? modelUnavailable(id, reason) : apiError(404, 'model_not_found', 'Model is unavailable')
}

/** Combines what the workers report. A worker that does not answer in time is left out. */
export async function capabilities(request: Incoming): Promise<Reply> {
  const timeout = AbortSignal.timeout(defaults.dashboard_fetch_timeout_seconds * 1000)
  const signal = AbortSignal.any([timeout, request.signal])
  const documents = await Promise.all(
    currentWorkers().map(async (worker): Promise<any> => {
      try {
        const response = await fetch(new URL('/v1/capabilities', worker.address), {
          headers: { authorization: `Bearer ${worker.apiKey}` },
          redirect: 'error',
          signal,
        })
        if (!response.ok) throw new Error(`it answered ${response.status}`)
        return await response.json()
      } catch (error) {
        log('WARN', `Could not read what ${worker.url.host} can do: ${(error as Error).message}`)
        return undefined
      }
    })
  )
  const available = availableModels()
  const eligible = (id: string) => {
    const reported = documents.flatMap((document) => {
      const endpoints: unknown = document?.operations?.endpoints
      return Array.isArray(endpoints) ? endpoints.filter((entry) => entry?.id === id) : []
    })
    const ids = reported.flatMap((entry) => (Array.isArray(entry.model_ids) ? entry.model_ids : []))
    return [...new Set(ids.filter((model) => typeof model === 'string' && available.has(model)))].sort()
  }
  const { schema_dialect: $schema, usage_schema: usage } = operations
  return json({
    // The master refuses the local-only header, because it runs no model itself.
    local_execution: { version: 1, request_header: 'x-rune-local-only', request_value: '1', endpoints: [] },
    operations: {
      version: 1,
      model_ids_description:
        'Configured local models eligible for the operation. Engine and model installation, resource availability, and successful execution are checked at inference time.',
      specialist_inference: operations.specialist_inference,
      endpoints: operations.endpoints.map(
        ({ example_input: example, request_schema, response_schema, ...endpoint }) => {
          const ids = eligible(endpoint.id)
          return {
            ...endpoint,
            request_schema: { ...request_schema, $schema },
            response_schema: { ...response_schema, $schema, properties: { ...response_schema.properties, usage } },
            ...(ids.length ? { request_example: { ...example, model: ids[0] } } : {}),
            model_ids: ids,
          }
        }
      ),
    },
  })
}

interface Profile {
  model: string
  engine: string
  evidence: string
  warm_ms?: number
  cold_ms?: number
}
interface Route {
  task: string
  path: string
  request_schema: object
  response_content_type: string
  profiles: Profile[]
}


export async function resolveRoute(request: Incoming): Promise<Reply> {
  const body = parseJson(await request.body())
  const limit = isObject(body) ? (body.max_estimated_latency_ms ?? undefined) : undefined
  if (
    !isObject(body) ||
    typeof body.operation !== 'string' ||
    Object.keys(body).some((key) => key !== 'operation' && key !== 'max_estimated_latency_ms') ||
    (limit !== undefined && !(Number.isSafeInteger(limit) && Number(limit) >= 0))
  ) {
    return apiError(400, 'invalid_request', 'Send operation, and optionally max_estimated_latency_ms')
  }
  const { operation } = body
  if (!Object.hasOwn(routes, operation)) {
    return apiError(400, 'unsupported_route_operation', 'Choose a supported routing operation.')
  }
  const route = (routes as Record<string, Route>)[operation]!
  const models = availableModels()
  const [selected] = route.profiles
    .flatMap((profile) => {
      const model = models.get(profile.model)
      if (
        model?.installed !== true ||
        model.locality !== 'worker' ||
        !model.engine ||
        engineId(model.engine) !== engineId(profile.engine) ||
        !model.tasks?.includes(route.task)
      ) {
        return []
      }
      const estimate = model.resident ? profile.warm_ms : profile.cold_ms
      if (limit !== undefined && (estimate === undefined || estimate > Number(limit))) return []
      return [{ profile, estimate }]
    })
    .sort(
      (a, b) =>
        (a.estimate ?? Number.MAX_SAFE_INTEGER) - (b.estimate ?? Number.MAX_SAFE_INTEGER) ||
        (a.profile.model < b.profile.model ? -1 : 1)
    )
  if (!selected) {
    return apiError(
      503,
      'no_eligible_route',
      limit === undefined
        ? 'No registered worker advertises an installed, reviewed model for this operation.'
        : 'No registered worker advertises a reviewed model matching this operation and latency constraint.'
    )
  }
  const { profile, estimate } = selected
  return json({
    operation,
    model: profile.model,
    engine: profile.engine,
    quality_evidence: profile.evidence,
    estimated_latency_ms: estimate ?? null,
    call: {
      method: 'POST',
      path: route.path,
      headers: { 'x-rune-worker-only': 'true', 'Content-Type': 'application/json' },
      request_schema: route.request_schema,
      response_content_type: route.response_content_type,
    },
  })
}
