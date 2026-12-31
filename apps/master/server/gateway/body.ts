import type { IncomingMessage } from 'node:http'

/** The whole body, or undefined when it is over `limit`. Throws when the client goes away. */
export async function readBody(request: IncomingMessage, limit: number): Promise<Buffer | undefined> {
  if (Number(request.headers['content-length']) > limit) return undefined
  const chunks: Buffer[] = []
  let length = 0
  // Leaving the loop must not destroy the request, or the refusal could not be sent.
  for await (const chunk of request.iterator({ destroyOnReturn: false })) {
    length += chunk.length
    if (length > limit) return undefined
    chunks.push(chunk)
  }
  return Buffer.concat(chunks)
}

export function parseJson(body: Buffer): unknown {
  try {
    return JSON.parse(new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(body))
  } catch {
    return undefined
  }
}

export const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

export async function readForm(body: Buffer, contentType: string): Promise<FormData | undefined> {
  try {
    return await new Response(new Uint8Array(body), { headers: { 'content-type': contentType } }).formData()
  } catch {
    return undefined
  }
}

interface Member {
  key: string
  start: number
  end: number
}

function afterSpace(text: string, at: number): number {
  while (' \t\n\r'.includes(text[at]!)) at++
  return at
}

function afterString(text: string, start: number): number {
  for (let end = text.indexOf('"', start + 1); ; end = text.indexOf('"', end + 1)) {
    let slashes = 0
    while (text[end - 1 - slashes] === '\\') slashes++
    if (slashes % 2 === 0) return end + 1
  }
}

/** The index of the comma or bracket that ends the value starting at `at`. */
function afterValue(text: string, at: number): number {
  for (let depth = 0; ; at++) {
    const character = text[at]!
    if (character === '"') at = afterString(text, at) - 1
    else if (character === '{' || character === '[') depth++
    else if (depth > 0 && (character === '}' || character === ']')) depth--
    else if (depth === 0 && (character === ',' || character === '}')) return at
  }
}

/** Where the top-level members of an object are. `text` must be a valid JSON object. */
function members(text: string): Member[] {
  const found: Member[] = []
  let at = afterSpace(text, text.indexOf('{') + 1)
  while (text[at] !== '}') {
    const start = at
    const keyEnd = afterString(text, start)
    const end = afterValue(text, afterSpace(text, afterSpace(text, keyEnd) + 1))
    found.push({ key: JSON.parse(text.slice(start, keyEnd)), start, end })
    at = text[end] === ',' ? afterSpace(text, end + 1) : end
  }
  return found
}

/**
 * Sets the given members, and leaves out those set to null. Everything else stays as the client wrote it:
 * reading and writing JSON again rounds large numbers and reorders tool schemas, which changes the prompt.
 */
export function withMembers(text: string, changes: Record<string, unknown>): string {
  const added = new Map(Object.entries(changes).filter(([, value]) => value != null))
  const written = ([name, value]: [string, unknown]) => `${JSON.stringify(name)}:${JSON.stringify(value)}`
  const kept: string[] = []
  for (const { key, start, end } of members(text)) {
    if (!Object.hasOwn(changes, key)) kept.push(text.slice(start, end))
    else if (added.has(key)) {
      kept.push(written([key, added.get(key)]))
      added.delete(key)
    }
  }
  return `{${[...kept, ...[...added].map(written)].join(',')}}`
}
