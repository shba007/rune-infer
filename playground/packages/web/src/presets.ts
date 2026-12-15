export const meshPrompt = 'Generate a neutral head mesh.';

export const presets = [
  {
    id: 'incident',
    label: 'Audit an incident report',
    chain: 'Draft → independent review',
    prompt: 'A worker queue grew from 8 to 63 jobs at 09:10. GPU utilization stayed at 18% and model loads tripled after a deployment. At 09:24 a rollback restored throughput. Draft an incident report with a timeline and three next actions. Separate observations from hypotheses and identify one missing measurement that could distinguish them.',
  },
  {
    id: 'evidence',
    label: 'Answer from evidence',
    chain: 'Embed → retrieve → draft → verify',
    prompt: 'Which worker setting should we inspect first if GPU utilization is low but each request reloads the same model? Use the supplied troubleshooting notes and cite their names. Include one diagnostic check before changing a setting.',
  },
  {
    id: 'visual',
    label: 'Audit visual evidence',
    chain: 'Inspect image → write a report',
    prompt: 'Describe the small object in the image. Report its color, shape, and location. Separate observations from anything uncertain, and give a concise accessible caption.',
  },
] as const;

export type PresetId = typeof presets[number]['id'];

const notes = [
  'Residency: max_loaded_models limits how many models can remain resident. The idle_unload_seconds setting can unload a model after a period without requests. Compare model load events for consecutive requests.',
  'GPU budget: Check usable VRAM and model fit before adjusting GPU offload. Extra context increases KV cache allocation.',
  'Worker registration: Check worker leases and advertised model IDs if a master returns model_not_found.',
  'Streaming: Inspect the time to first token separately from generation throughput when streaming responses.',
];

export function retrievalInput(prompt: string) {
  return [prompt, ...notes];
}

export function retrieve(vectors: number[][]) {
  const [query, ...documents] = vectors;
  if (!query?.length || documents.length !== notes.length || documents.some(vector => vector.length !== query.length)) {
    throw new Error('The embedding model returned an incomplete retrieval result.');
  }
  const magnitude = (vector: number[]) => Math.hypot(...vector);
  const queryMagnitude = magnitude(query);
  if (!queryMagnitude || documents.some(vector => !magnitude(vector))) {
    throw new Error('The embedding model returned an unusable vector.');
  }
  return documents.map((vector, index) => ({
    note: notes[index],
    score: vector.reduce((sum, value, dimension) => sum + value * query[dimension], 0) /
      (queryMagnitude * magnitude(vector)),
  })).sort((a, b) => b.score - a.score).slice(0, 2).map(item => item.note);
}
