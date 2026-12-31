import { Ajv, type Options, type ValidateFunction } from 'ajv'
import { Ajv2020 } from 'ajv/dist/2020.js'
import addFormats from 'ajv-formats'
import { isObject, parseJson } from './body'

const refuse = (message: unknown) => {
  throw new Error(String(message))
}
const OPTIONS: Options = {
  // Unknown keywords are notes, as the standard says. An unknown format is only a warning then,
  // so warnings are errors here: a rule that is not checked must not look as if it was.
  strict: false,
  logger: { log: () => {}, warn: refuse, error: refuse },
  // A name such as `toString` exists on every object, but not in the model's answer.
  ownProperties: true,
  multipleOfPrecision: 9,
}

/** The check that `response_format` asks for, or undefined when it asks for none. Throws when it cannot be done. */
export function outputCheck(format: unknown): ValidateFunction | undefined {
  if (!isObject(format)) return undefined
  let schema: unknown
  if (format.type === 'json_object') schema = { type: 'object' }
  else if (format.type === 'json_schema') {
    schema = isObject(format.json_schema) ? format.json_schema.schema : undefined
    if (schema == null) throw new Error('response_format.json_schema.schema is required')
  } else return undefined
  const draft = isObject(schema) ? String(schema.$schema ?? '') : ''
  // A new checker each time: a kept one would remember every schema and its name.
  const ajv = draft.includes('draft-07') ? new Ajv(OPTIONS) : new Ajv2020(OPTIONS)
  addFormats(ajv)
  const check = ajv.compile(schema as object)
  // Such a check would answer later, and its failure would stop the whole program.
  if ('$async' in check) throw new Error('$async is not supported')
  return check
}

/** What is wrong with a finished chat answer, or undefined when it is as asked. */
export function outputProblem(check: ValidateFunction, reply: Buffer): string | undefined {
  const message = (parseJson(reply) as any)?.choices?.[0]?.message
  // A model that calls a tool has not given its answer yet.
  if (Array.isArray(message?.tool_calls) && message.tool_calls.length) return undefined
  if (typeof message?.content !== 'string') return 'The provider reply has no text to check against the schema.'
  let value: unknown
  try {
    value = JSON.parse(message.content)
  } catch {
    return 'The model output is not a complete JSON value.'
  }
  if (check(value)) return undefined
  const [error] = check.errors ?? []
  return `The model output violates the requested schema at '${error?.instancePath || '/'}': ${error?.message}.`
}
