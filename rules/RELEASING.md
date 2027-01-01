# Releasing

The pipeline follows `shba007/nuxtemplate`. Agents leave changes uncommitted; the
owner commits, reviews and promotes.

1. **Push to `develop`.** CI tests Linux and Windows and smoke-tests the Docker
   images. Then `scripts/release.mjs prepare` bumps the version in `package.json`
   and the Cargo manifests and locks, adds the CHANGELOG section, and opens or
   updates the PR `release/update-version`.
2. **Merge that PR** into `develop`, then promote `develop` to `main` with a merge
   commit.
3. **On `main`,** a version with no tag is published as a GitHub release, with its
   CHANGELOG section as the body. An existing tag is left alone.
4. **The release starts the builds:** the desktop app, `latest.json` and the
   multi-platform images.

Below 1.0, features and breaking changes advance the minor version; everything else
advances the patch. The version counts from the newest `v*` tag, so running the
preparation again replaces the pending section instead of adding another.

Repository settings: Actions may create pull requests, and the `GH_TOKEN` secret
(Contents write) pushes the release branch and publishes the release, so that the
build workflow starts.

## Desktop app

A release carries the desktop app:
`rune-infer-desktop-windows-x64-setup.exe`,
`rune-infer-desktop-linux-x64.AppImage` and
`rune-infer-desktop-macos-arm64.app.tar.gz`, each with its signature and checksum,
and `latest.json`, which installed apps read to find the next version. Linux and
macOS may fail without blocking the release, because neither has been tried on a
real computer. The macOS app is not notarized, so Gatekeeper warns.

If a release build fails, re-run its failed jobs. Uploads replace files of the
same name, and `latest.json` is written again from the signatures then in the
release. A re-run uses the workflow as it was at the release's tag, so a later
fix to the workflow does not reach it.

**Once, before the first release**, create the key that signs updates. Keep the
private key and its password somewhere safe and out of the repository: installed
apps accept updates signed by this key only, so losing it strands them.

```powershell
bun run --cwd apps/worker tauri signer generate -w "$HOME\.tauri\rune-infer.key"
```

In the repository's Actions settings add the secrets `TAURI_SIGNING_PRIVATE_KEY`
(the private key file's content) and `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`, and the
variable `TAURI_UPDATER_PUBKEY` (the `.pub` file's content). Without them the app
jobs fail and the release carries only the container images.

**After publishing**, check on a clean PC that the installer starts and serves, and
on a PC with the command-line worker that the app takes over its sign-in entry. The
next release shows whether an installed app updates itself.

## Local checks

```powershell
bun test ./scripts/release.test.mjs
```

`prepare` edits release files. Try it only in a throwaway clone.

Deploy builds and smoke-tests the master and worker images on Linux AMD64 and ARM64.
After both builds succeed, GHCR serves multi-platform release tags for
`ghcr.io/shba007/rune-infer-master` and `ghcr.io/shba007/rune-infer-worker`.
