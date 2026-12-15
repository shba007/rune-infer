export interface CapturedBody {
  media_type: string | null;
  encoding: 'base64' | 'utf8';
  data: string;
  bytes: number;
  complete: boolean;
  truncated: boolean;
}
export interface CapturedTrace {
  request: CapturedBody;
  response: CapturedBody | null;
  response_headers_ms: number | null;
  execution: string | null;
  model_trace?: unknown;
}
type RecordValue = Record<string, unknown>;
export const object = (value: unknown): RecordValue | undefined =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as RecordValue : undefined;
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];

function parse(text: string): unknown {
  try { return JSON.parse(text); } catch { return undefined; }
}

export function readBody(body: CapturedBody | null | undefined) {
  if (!body || body.encoding !== 'utf8') return undefined;
  return parse(body.data);
}

export function streamEvents(body: CapturedBody | null | undefined): unknown[] {
  if (!body?.media_type?.startsWith('text/event-stream') || body.encoding !== 'utf8') return [];
  return body.data.split(/\r?\n\r?\n/).flatMap(block => {
    const data = block.split(/\r?\n/).filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n');
    if (!data || data === '[DONE]') return [];
    return [parse(data) ?? data];
  });
}

export function responseText(value: unknown): string {
  const item = object(value);
  if (!item) return typeof value === 'string' ? value : '';
  if (typeof item.output_text === 'string') return item.output_text;
  if (typeof item.text === 'string') return item.text;
  if (typeof item.delta === 'string') return item.delta;
  const block = object(item.delta) ?? object(item.content_block);
  if (typeof block?.text === 'string') return block.text;
  return array(item.choices).map(choice => {
    const entry = object(choice);
    const text = (object(entry?.delta) ?? object(entry?.message))?.content ?? entry?.text;
    return typeof text === 'string' ? text : '';
  }).join('');
}

export function tokenProbabilities(values: unknown[]) {
  return values.flatMap(value => array(object(value)?.choices).flatMap(choice => {
    const content = array(object(object(choice)?.logprobs)?.content);
    return content.flatMap(entry => {
      const item = object(entry);
      if (typeof item?.token !== 'string' || typeof item.logprob !== 'number' || !Number.isFinite(item.logprob)) return [];
      return [{ token: item.token, probability: Math.exp(item.logprob), alternatives: array(item.top_logprobs).flatMap(option => {
        const row = object(option);
        return typeof row?.token === 'string' && typeof row.logprob === 'number' && Number.isFinite(row.logprob)
          ? [{ token: row.token, probability: Math.exp(row.logprob) }] : [];
      }) }];
    });
  }));
}

const safeMedia = /^(?:image\/(?:png|jpeg|webp|gif)|audio\/(?:wav|wave|mpeg|ogg|flac|webm)|video\/(?:mp4|webm))$/i;
const base64 = /^[A-Za-z0-9+/]+={0,2}$/;

function safeData(value: unknown): string | undefined {
  if (typeof value !== 'string') return;
  const match = /^data:([^;,]+);base64,(.+)$/i.exec(value);
  return match && safeMedia.test(match[1]) && base64.test(match[2]) ? value : undefined;
}

export function media(body: CapturedBody | null | undefined, json: unknown): string[] {
  const mime = body?.media_type?.split(';')[0].trim();
  if (body?.complete && !body.truncated && body.encoding === 'base64' && mime && safeMedia.test(mime)) {
    return [`data:${mime};base64,${body.data}`];
  }
  const root = object(json);
  const candidates: unknown[] = [root?.image, root?.image_url, root?.audio, root?.video];
  for (const element of [...array(root?.data), ...array(root?.messages), ...array(root?.input)]) {
    const item = object(element);
    candidates.push(item?.url, item?.image, item?.image_url, item?.audio, item?.video);
    if (typeof item?.b64_json === 'string' && base64.test(item.b64_json)) {
      const encoded = item.b64_json;
      const imageType = encoded.startsWith('iVBORw0KGgo') ? 'png' : encoded.startsWith('/9j/') ? 'jpeg'
        : encoded.startsWith('UklGR') ? 'webp' : undefined;
      if (imageType) candidates.push(`data:image/${imageType};base64,${encoded}`);
    }
    for (const part of array(item?.content)) {
      const content = object(part);
      candidates.push(content?.image_url, content?.url, content?.image, content?.video_url);
    }
  }
  return [...new Set(candidates.map(value => safeData(object(value)?.url ?? value)).filter((entry): entry is string => !!entry))].slice(0, 8);
}

export function boxes(json: unknown) {
  const rows = object(json)?.data ?? object(json)?.detections;
  return array(rows).flatMap(value => {
    const entry = object(value);
    const box = object(entry?.bbox_pixels);
    if (!box) return [];
    const { x_min, y_min, x_max, y_max } = box;
    if (typeof x_min !== 'number' || typeof y_min !== 'number' || typeof x_max !== 'number' || typeof y_max !== 'number'
        || ![x_min, y_min, x_max, y_max].every(Number.isFinite) || x_max <= x_min || y_max <= y_min) return [];
    return [{ x: x_min, y: y_min, width: x_max - x_min, height: y_max - y_min,
      label: typeof entry?.label === 'string' ? entry.label : 'Detection' }];
  }).slice(0, 100);
}

export interface ModelSnapshot {
  version: 1;
  engine: 'llama.cpp';
  layer_count: number;
  context_size: number;
  token_id: number;
  token_position: number;
  layers: ObservedLayer[];
}
interface ObservedLayer {
  layer: number;
  activation?: { tensor: string; width: number; values: number[] };
  expert_ids?: number[];
  expert_weights?: number[];
  matrix?: { tensor: string; shape: [number, number]; rows: number; columns: number; values: number[] };
}
const integer = (value: unknown, min: number, max: number): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= max;
const numbers = (value: unknown, limit: number): value is number[] =>
  Array.isArray(value) && value.length > 0 && value.length <= limit
  && value.every(item => typeof item === 'number' && Number.isFinite(item));

export function readModelSnapshot(value: unknown): ModelSnapshot | undefined {
  const trace = object(value);
  if (!trace || trace.version !== 1 || trace.engine !== 'llama.cpp'
      || !integer(trace.layer_count, 1, 256) || !integer(trace.context_size, 1, 16_777_216)
      || !integer(trace.token_id, 0, 4_194_304) || !integer(trace.token_position, 0, trace.context_size - 1)
      || !Array.isArray(trace.layers) || !trace.layers.length || trace.layers.length > trace.layer_count) return;
  const layerCount = trace.layer_count;
  const layers = trace.layers.flatMap(item => {
    const info = object(item);
    if (!info || !integer(info.layer, 1, layerCount)) return [];
    const layer: ObservedLayer = { layer: info.layer };
    const activation = object(info.activation);
    if (activation && typeof activation.tensor === 'string' && integer(activation.width, 1, 131_072)
        && numbers(activation.values, Math.min(128, activation.width))) {
      layer.activation = { tensor: activation.tensor, width: activation.width, values: activation.values };
    }
    if (numbers(info.expert_ids, 32) && info.expert_ids.every(id => integer(id, 0, 65_535))) {
      layer.expert_ids = info.expert_ids;
      if (numbers(info.expert_weights, info.expert_ids.length) && info.expert_weights.length === info.expert_ids.length) {
        layer.expert_weights = info.expert_weights;
      }
    }
    const matrix = object(info.matrix);
    if (matrix && typeof matrix.tensor === 'string' && Array.isArray(matrix.shape) && matrix.shape.length === 2
        && integer(matrix.shape[0], 1, 131_072) && integer(matrix.shape[1], 1, 131_072)
        && integer(matrix.rows, 1, Math.min(matrix.shape[0], 16)) && integer(matrix.columns, 1, Math.min(matrix.shape[1], 16))
        && numbers(matrix.values, matrix.rows * matrix.columns) && matrix.values.length === matrix.rows * matrix.columns) {
      layer.matrix = { tensor: matrix.tensor, shape: [matrix.shape[0], matrix.shape[1]], rows: matrix.rows, columns: matrix.columns, values: matrix.values };
    }
    return layer.activation || layer.expert_ids || layer.matrix ? [layer] : [];
  });
  if (!layers.length || new Set(layers.map(layer => layer.layer)).size !== layers.length) return;
  return { version: 1, engine: 'llama.cpp', layer_count: layerCount, context_size: trace.context_size,
    token_id: trace.token_id, token_position: trace.token_position, layers };
}
