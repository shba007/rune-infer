// Which family a model belongs to, recognised by its id.
/** Short names count only at the start of the id or of its publisher's path. */
const named = (words: string, end = '[-/]') => new RegExp(`(^|/)(${words})($|${end})`)

/** The first match wins, so a fine-tune keeps the logo of what it is made from. */
const families: [name: string, pattern: RegExp][] = [
  ['qwen', /qwen|qwq/],
  ['deepseek', /deepseek/],
  ['liquid', /lfm\d|liquid(ai)?($|[-_/])/],
  ['gemma', /gemma/],
  ['gemini', /gemini/],
  ['claude', /claude/],
  ['nvidia', /nemotron|parakeet/],
  ['meta', /llama|muse-glimmer/],
  ['meta', named('meta')],
  ['meta', named('sam2|sam3', '[-./]')],
  ['mistral', /mistral|mixtral|ministral|codestral|devstral/],
  ['microsoft', /(^|[-/])phi[-\d]|microsoft/],
  ['openai', /gpt|openai|whisper/],
  ['openai', named('o1|o3|o4')],
  ['minimax', /minimax/],
  ['antgroup', named('ming')],
  ['baidu', /paddleocr|ernie/],
  ['fishaudio', /fish-?audio/],
  ['google', named('gnm')],
  ['alibaba', /(^|\/)wan2\./],
  ['dotsstudio', named('dots')],
]

export const family = (model: string): string | undefined =>
  families.find(([, pattern]) => pattern.test(model.toLowerCase()))?.[0]
