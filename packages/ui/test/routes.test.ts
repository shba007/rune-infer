import { expect, test } from 'bun:test'
import { fromHash } from '../src/routes'

test.each([
  ['#models/a%2Fb', { name: 'models', params: { id: 'a/b' } }],
  ['#activity/7', { name: 'api', params: { id: '7' } }],
  ['#request-trace/7', { name: 'api', params: { id: '7' } }],
  ['#storage', { name: 'models' }],
  ['#logs', { name: 'logs' }],
])('an old link to %s still works', (hash, expected) => {
  expect(fromHash(hash)).toMatchObject(expected)
})

test.each(['', '#', '#overview', '#nonsense', '#models/%'])('%p does not break the page', (hash) => {
  expect(() => fromHash(hash)).not.toThrow()
})

test('a request number that is not a number opens the page without one', () => {
  expect(fromHash('#api/abc')).toEqual({ name: 'api', params: { id: undefined }, replace: true })
})
