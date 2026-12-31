import { describe, expect, test } from 'bun:test'
import { abilities, parameterCount, traceableScores } from '../src/shared/catalog'

describe('what a model is good at follows its tasks', () => {
  test.each([
    [['text-to-text'], ['Chat'], 'Chat'],
    [
      ['text-to-text', 'text-image-to-text', 'text-video-to-text'],
      ['Tool Call', 'Agentic Coding'],
      'Chat, Vision, Video input, Tools, Code',
    ],
    // Its capability names code, but it only returns vectors.
    [['text-to-embedding'], ['Code Retrieval'], 'Embeddings'],
    [['text-to-ranking'], ['Reranking'], 'Reranking'],
    [['text-to-audio'], ['Music Generation'], 'Music'],
    [['text-to-audio'], ['Speech Generation'], 'Speech'],
    [['audio-to-text'], ['Multilingual'], 'Transcription'],
    [['image-to-image'], ['Image Upscale'], 'Upscaling'],
    [['text-to-image', 'text-image-to-image', 'image-to-image'], [], 'Image generation, Image editing'],
    [['image-to-matting', 'video-to-video'], ['Portrait Matting'], 'Background removal'],
    [['text-to-video', 'text-image-to-video'], ['Video Generation'], 'Video generation, Image to video'],
    [['image-to-mesh'], [], '3D models'],
    [['image-to-classification'], ['Vision'], 'Classification'],
    [['image-to-classification'], ['Vision', 'Gaze Estimation'], 'Gaze'],
    [['image-to-classification'], ['Vision', 'Head Pose Estimation'], 'Head pose'],
    [['image-to-detection'], ['Object Detection', 'image-to-detection'], 'Detection'],
    [['image-to-detection'], ['Instance Segmentation'], 'Segmentation'],
    [['image-to-detection'], ['Pose Estimation'], 'Keypoints'],
    [['image-to-detection'], ['Vision', 'image-to-detection'], 'Image analysis'],
    [[], ['Vision'], ''],
  ] as [string[], string[], string][])('%j with %j', (tasks, capabilities, expected) => {
    expect(abilities(tasks, capabilities).join(', ')).toBe(expected)
  })
})

test('a size is never made up', () => {
  expect(parameterCount('a-7b', '', 9)).toBe(9)
  expect(parameterCount('kokoro-82m-q8-0', '')).toBe(82e6)
  expect(parameterCount('qwen3.5-0.8b', '')).toBe(8e8)
  for (const id of ['gemini-4-carbon', 'dinov2-giant', 'yolo26x']) expect(parameterCount(id, '')).toBeNull()
})

test('a score needs a source or a measurement made here', () => {
  const shared = { measured_by: 'vendor', measured_on: '2026-11-21' }
  const results = [
    { domain: 'a', benchmark: 'Published', score: 1, ...shared, source_url: 'https://example.com' },
    { domain: 'b', benchmark: 'Measured here', score: 2, ...shared, measured_by: 'local-promptfoo' },
    { domain: 'c', benchmark: 'Unsourced', score: 3 },
    { domain: 'd', benchmark: 'Unscored', score: null },
  ]
  const kept = traceableScores({ index_name: 'Headline', score: 99, results })
  expect(kept.map((score) => score.benchmark)).toEqual(['Published', 'Measured here'])
  expect(traceableScores(undefined)).toEqual([])
})
