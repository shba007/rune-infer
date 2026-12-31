import { describe, expect, test } from 'bun:test'
import { withMembers } from '../server/gateway/body'
import { wholeEvents } from '../server/gateway/relay'

const withModel = (text: string, model: string, omitted = 'none') => withMembers(text, { model, [omitted]: null })

describe('naming another model', () => {
  test('changes nothing else', () => {
    const rest = '"a" : 1.0,"n":12345678901234567890,"s":"}\\"],{\\\\","o":{"model":"inner","l":[1,{"x":"]"}]}'
    expect(withModel(` { "model" : "old" , ${rest} , "drop":["a,b"] }\n`, 'new "x"', 'drop')).toBe(
      `{"model":"new \\"x\\"",${rest} }`
    )
  })

  test('handles escaped names, repeated names and empty values', () => {
    expect(withModel('{"mod\\u0065l":"a","model":"b","e":{},"l":[],"t":true}', 'c')).toBe(
      '{"model":"c","e":{},"l":[],"t":true}'
    )
    expect(withModel('{"drop":null,"model":"a"}', 'b', 'drop')).toBe('{"model":"b"}')
  })

  test('agrees with JSON.parse on random objects', () => {
    const pick = <T>(list: T[]) => list[Math.floor(Math.random() * list.length)]!
    const text = () =>
      Array.from({ length: Math.random() * 8 }, () => pick(['"', '\\', '{', '}', '[', ']', ',', ':', 'é', '\n'])).join(
        ''
      )
    const value = (depth = 0): unknown =>
      pick([
        text,
        () => Math.random() * 1e6,
        () => null,
        () => (depth > 3 ? 0 : Array.from({ length: Math.random() * 4 }, () => value(depth + 1))),
        () =>
          depth > 3
            ? 0
            : Object.fromEntries(Array.from({ length: Math.random() * 4 }, () => [text(), value(depth + 1)])),
      ])()
    for (let round = 0; round < 20_000; round++) {
      const before = { [text()]: value(), model: 'old', drop: value(), [`${text()}.`]: value() }
      const { drop: _, ...kept } = before
      const sent = JSON.stringify(before, null, pick([0, 1, '\t']))
      expect(JSON.parse(withModel(sent, 'new', 'drop'))).toEqual({ ...kept, model: 'new' })
    }
  })
})

describe('whole events', () => {
  const lost = Buffer.from('LOST')
  async function* cut(bytes: Buffer, broken: boolean) {
    for (let at = 0; at < bytes.length;) {
      const size = 1 + Math.floor(Math.random() * 6)
      yield bytes.subarray(at, (at += size))
    }
    if (broken) throw new Error('connection lost')
  }

  test('leave complete, however the network cuts them', async () => {
    const stream = Buffer.from('data: é🦊\n\n: note\n\ndata: a\ndata: b\r\n\r\ndata: c\n\ndata: half')
    for (let round = 0; round < 5000; round++) {
      const broken = round % 2 === 0
      const parts: string[] = []
      for await (const part of wholeEvents(cut(stream, broken), lost)) parts.push(part.toString())
      const last = parts.pop()
      expect(last).toBe(broken ? 'LOST' : 'data: half')
      expect(parts.join('')).toBe(stream.toString().slice(0, -'data: half'.length))
      for (const part of parts) expect(part).toMatch(/\n\r?\n$/)
    }
  })
})
