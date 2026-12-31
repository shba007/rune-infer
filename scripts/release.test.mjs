import { expect, test } from 'bun:test'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { latestJson, nextVersion, releaseNotes, setLockVersion, setManifestVersion, withSection } from './release.mjs'

test('features and breaking changes advance the minor version below 1.0', () => {
  expect(nextVersion('0.29.0', [{ type: 'fix' }])).toBe('0.29.1')
  expect(nextVersion('0.29.0', [{ type: 'feat' }])).toBe('0.30.0')
  expect(nextVersion('0.29.0', [{ type: 'fix', isBreaking: true }])).toBe('0.30.0')
  expect(nextVersion('1.2.3', [{ type: 'fix', isBreaking: true }])).toBe('2.0.0')
})

test('a new section replaces an unreleased one and keeps released entries', () => {
  const old = '# Changelog\n\n## v0.30.0\n\n- pending\n\n## [v0.29.0](url) - 2026-12-31\n\n- released\n'
  const text = withSection(old, '## v0.31.0\n\n- new', '0.29.0')
  expect(text).toBe('# Changelog\n\n## v0.31.0\n\n- new\n\n## [v0.29.0](url) - 2026-12-31\n\n- released\n')
  expect(releaseNotes(text, '0.29.0')).toBe('## [v0.29.0](url) - 2026-12-31\n\n- released\n')
  expect(() => releaseNotes(text, '0.30.0')).toThrow()
})

test('every Cargo file of this repository has a version to set', () => {
  const read = (path) => readFileSync(join(import.meta.dir, '..', path), 'utf8')
  expect(setManifestVersion(read('Cargo.toml'), 'workspace.package', '9.9.9')).toContain('version = "9.9.9"')
  expect(setManifestVersion(read('apps/worker/src-tauri/Cargo.toml'), 'package', '9.9.9')).toContain('"9.9.9"')
  for (const [lock, names] of [
    ['Cargo.lock', ['rune-infer', 'rune-infer-worker']],
    ['apps/worker/src-tauri/Cargo.lock', ['rune-infer', 'rune-infer-desktop']],
  ]) {
    for (const name of names) expect(setLockVersion(read(lock), name, '9.9.9')).toContain('version = "9.9.9"')
  }
})

test('latest.json lists the signed apps and needs the Windows one', () => {
  const dir = mkdtempSync(join(tmpdir(), 'release-'))
  expect(() => latestJson(dir, 'o/r', '1.0.0')).toThrow()
  writeFileSync(join(dir, 'rune-infer-desktop-windows-x64-setup.exe.sig'), 'signed\n')
  expect(JSON.parse(latestJson(dir, 'o/r', '1.0.0')).platforms).toEqual({
    'windows-x86_64': {
      signature: 'signed',
      url: 'https://github.com/o/r/releases/download/v1.0.0/rune-infer-desktop-windows-x64-setup.exe',
    },
  })
  rmSync(dir, { recursive: true })
})
