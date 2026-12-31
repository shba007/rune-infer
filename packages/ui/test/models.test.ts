import { expect, test } from 'bun:test'
import { readdirSync } from 'node:fs'
import { family } from '../src/families'

test.each([
  ['qwen3.5-4b-q4-k-m', 'qwen'],
  ['holo3.1-4b-q4-k-m', undefined],
  ['unsloth/Qwen3.8-27B-GGUF', 'qwen'],
  ['lfm3-omni-2b', 'liquid'],
  ['liquid-d1-3b', 'liquid'],
  ['gemini-3.8-flash', 'gemini'],
  ['gemma-4', 'gemma'],
  ['meta/llama-4', 'meta'],
  ['phi-4', 'microsoft'],
  ['gpt-5', 'openai'],
  ['o3-mini', 'openai'],
  ['whisper-large-v3', 'openai'],
  ['sam2.1-hiera-large', 'meta'],
  ['sam-audio', undefined],
  ['dots-studio/dots-3-note-preview:free', 'dotsstudio'],
  ['nemotron-3.5-super-vl', 'nvidia'],
  ['parakeet-tdt-v3-0.6b', 'nvidia'],
  ['muse-glimmer-1.5-30b-nvfp4', 'meta'],
  ['minimax-h3-image', 'minimax'],
  ['ming-image-0.2', 'antgroup'],
  ['paddleocr-vl-1.6', 'baidu'],
  ['fish-audio-s2-pro', 'fishaudio'],
  ['gnm-head-v3', 'google'],
  ['wan2.2-ti2v-5b', 'alibaba'],
  ['swan2.1', undefined],
  ['streaming-asr', undefined],
])('%s belongs to %s, which has a logo', (id, expected) => {
  expect(family(id)).toBe(expected as string)
  const logos = readdirSync(new URL('../../../public/icons/models', import.meta.url))
  if (expected) expect(logos).toContain(`${expected}.svg`)
})
