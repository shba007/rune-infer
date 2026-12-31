// Release steps for CI: `prepare`, `notes`, `version` and `latest-json <dir> <out>`.
import { execFileSync } from 'node:child_process'
import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const CARGO = [
  { manifest: 'Cargo.toml', table: 'workspace.package', lock: 'Cargo.lock', names: ['rune-infer', 'rune-infer-worker'] },
  {
    manifest: 'apps/worker/src-tauri/Cargo.toml',
    table: 'package',
    lock: 'apps/worker/src-tauri/Cargo.lock',
    names: ['rune-infer', 'rune-infer-desktop'],
  },
]

/** The update platform, and the release asset an app on it installs. */
const APP_ASSETS = [
  ['windows-x86_64', 'rune-infer-desktop-windows-x64-setup.exe'],
  ['linux-x86_64', 'rune-infer-desktop-linux-x64.AppImage'],
  ['darwin-aarch64', 'rune-infer-desktop-macos-arm64.app.tar.gz'],
]

/** Below 1.0, a breaking change advances the minor version, as a feature does. */
export function nextVersion(last, commits) {
  const [major, minor, patch] = last.split('.').map(Number)
  const breaking = commits.some((commit) => commit.isBreaking)
  if (breaking && major > 0) return `${major + 1}.0.0`
  if (breaking || commits.some((commit) => commit.type === 'feat')) return `${major}.${minor + 1}.0`
  return `${major}.${minor}.${patch + 1}`
}

const heading = /^## .*?v(\d+\.\d+\.\d+)/

/** Puts `section` above the released entries, replacing one prepared after `released`. */
export function withSection(changelog, section, released) {
  const parts = changelog.split(/^(?=## )/m)
  const head = parts[0].startsWith('## ') ? '' : parts.shift()
  const newer = (part) => {
    const found = part.match(heading)?.[1]
    return found !== undefined && found.localeCompare(released, undefined, { numeric: true }) > 0
  }
  return `${head}${section.trim()}\n\n${parts.filter((part) => !newer(part)).join('')}`
}

export function releaseNotes(changelog, version) {
  const found = changelog.split(/^(?=## )/m).filter((part) => part.match(heading)?.[1] === version)
  if (found.length !== 1) throw new Error(`CHANGELOG.md needs exactly one section for v${version}`)
  return `${found[0].replaceAll('\r\n', '\n').trim()}\n`
}

const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

function replaceOnce(text, pattern, version, what) {
  if (!pattern.test(text)) throw new Error(`No version found for ${what}`)
  return text.replace(pattern, (_, before) => `${before}${version}"`)
}

export function setManifestVersion(text, table, version) {
  const pattern = new RegExp(`(\\[${escape(table)}\\][^\\[]*?^version = ")[^"]*"`, 'm')
  return replaceOnce(text, pattern, version, `[${table}]`)
}

export function setLockVersion(text, name, version) {
  const pattern = new RegExp(`(name = "${escape(name)}"\\r?\\nversion = ")[^"]*"`)
  return replaceOnce(text, pattern, version, name)
}

export function latestJson(dir, repository, version) {
  const platforms = {}
  for (const [platform, asset] of APP_ASSETS) {
    const signature = join(dir, `${asset}.sig`)
    if (!existsSync(signature)) continue
    platforms[platform] = {
      signature: readFileSync(signature, 'utf8').trim(),
      url: `https://github.com/${repository}/releases/download/v${version}/${asset}`,
    }
  }
  if (!platforms[APP_ASSETS[0][0]]) throw new Error('The signed Windows app is missing from this release')
  return `${JSON.stringify({ version, platforms }, null, 2)}\n`
}

const git = (...args) => execFileSync('git', args, { encoding: 'utf8' }).trim()
const packageVersion = () => JSON.parse(readFileSync('package.json', 'utf8')).version
const edit = (path, change) => writeFileSync(path, change(readFileSync(path, 'utf8')))
const output = (line) => process.env.GITHUB_OUTPUT && appendFileSync(process.env.GITHUB_OUTPUT, `${line}\n`)

async function prepare() {
  const { generateMarkDown, getGitDiff, loadChangelogConfig, parseCommits } = await import('changelogen')
  // The newest tag, which need not be an ancestor of develop: it sits on main's merge.
  const tag = git('tag', '--list', 'v*', '--sort=-v:refname').split('\n')[0]
  if (!tag) throw new Error('No release tag found; fetch the full history')
  const config = await loadChangelogConfig(process.cwd(), {
    from: tag,
    repo: { domain: 'github.com', provider: 'github', repo: 'shba007/rune-infer' },
    types: { revert: { title: '⏪ Reverts' }, custom: { title: 'Other Changes' } },
  })
  const commits = parseCommits(await getGitDiff('', `${tag}..HEAD`, config.cwd), config)
    .map((commit) => ({ ...commit, type: commit.type.toLowerCase() }))
    .filter((commit) => config.types[commit.type] && commit.scope !== 'release')
  if (!commits.length) {
    console.log(`Nothing to release since ${tag}`)
    return output('prepared=false')
  }
  const released = tag.slice(1)
  const version = nextVersion(released, commits)
  config.newVersion = version
  const authors = [...new Set(commits.map((commit) => commit.author?.name).filter((name) => name && !name.includes('[bot]')))]
  // Without authors changelogen looks nobody up online by email address.
  const markdown = await generateMarkDown(
    commits.map((commit) => ({ ...commit, author: undefined })),
    config,
  )
  const section = `${markdown}\n\n### ❤️ Contributors\n\n${authors.map((name) => `- ${name}`).join('\n')}`

  edit('CHANGELOG.md', (text) => withSection(text, section, released))
  edit('package.json', (text) => replaceOnce(text, /("version": ")[^"]*"/, version, 'package.json'))
  for (const { manifest, table, lock, names } of CARGO) {
    edit(manifest, (text) => setManifestVersion(text, table, version))
    edit(lock, (text) => names.reduce((all, name) => setLockVersion(all, name, version), text))
  }
  writeFileSync('RELEASE_NOTES.md', `${section.trim()}\n`)
  console.log(`Prepared v${version}`)
  output('prepared=true')
}

if (import.meta.main ?? process.argv[1]?.endsWith('release.mjs')) {
  const [command, ...args] = process.argv.slice(2)
  if (command === 'prepare') await prepare()
  else if (command === 'version') console.log(packageVersion())
  else if (command === 'notes') process.stdout.write(releaseNotes(readFileSync('CHANGELOG.md', 'utf8'), packageVersion()))
  else if (command === 'latest-json') {
    const [dir, out] = args
    writeFileSync(out, latestJson(dir, process.env.GITHUB_REPOSITORY ?? 'shba007/rune-infer', packageVersion()))
  } else throw new Error(`Unknown command: ${command}`)
}
