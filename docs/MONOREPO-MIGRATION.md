# Monorepo migration plan

Status: proposed 2026-12-29. Nothing here is built yet.

## Goal

- **Worker:** a desktop app (Tauri, Rust, Vue, Tailwind CSS) started from `shba007/vuetemplate`. No command line.
- **Master:** a web app (Nuxt, Tailwind CSS) started from `shba007/nuxtemplate`. No command line.
- **Playground:** moved to `temp/playground`, outside the build.
- **One repository:** master and worker cannot import each other, and shared code exists once.

## Decisions to confirm

| # | Question | Recommendation | Why |
|---|---|---|---|
| 1 | Does Nuxt replace the Rust gateway, or only its web pages? | Only the pages. Rust keeps `/v1` and serves the built Nuxt site. | Routing, fallback, streaming, live audio, worker registration and the cloud adapters are about 8,700 lines of Rust, tests included. They share types with the worker, so a TypeScript rewrite would duplicate exactly what this migration is meant to share. |
| 2 | What runs in Docker, where there is no screen? | A small worker server with no commands, shipped only in the container image. | The live GPU worker runs in Docker. A desktop app cannot replace it there. |
| 3 | What happens to code-studio? | Keep a thin `rune-infer` library crate. | Studio builds Infer into itself by that crate name. |

If the answer to 1 is "replace the gateway", phases 3 and 4 become a rewrite of the gateway and this plan needs a new version.

## Target layout

```text
apps/
  master/              Nuxt site, built to static files
  worker/              Vue app
    src-tauri/         Tauri shell: window, tray, updates, autostart
crates/
  core/                types, config, catalog schema, telemetry, master-worker messages
  gateway/             master: routing, workers, sessions, cloud adapters, serves the site
  engine/              worker: inference, engines, installs, detection, worker API
  worker-server/       container entry point, no commands
  rune-infer/          thin library that re-exports the above for Studio
packages/
  ui/                  Vue components, design tokens and API types used by both apps
config/  registry/  postman/  deploy/  docs/  xtask/     stay where they are
install.sh  install.ps1                                 stay where they are
temp/playground/       not a workspace member
```

Dependency rule: `gateway` and `engine` may use `core`, never each other. The two apps may use `packages/ui`, never each other. CI checks both.

`config/`, `registry/` and the installers stay at the root because released versions download them by address.

## What moves where

| Today | New home | Work needed |
|---|---|---|
| `types`, `config`, `schema`, `routing`, `telemetry`, `reasoning`, `registry_document`, `home` | `crates/core` | Break the loops listed below |
| `master.rs`, `master/`, `proxy/` | `crates/gateway` | The worker does not use `proxy`; drop the unused argument it still takes in `api.rs` and the management tests |
| `api/`, `inference/`, `model_*`, `engine_*`, `detect`, `setup`, `media`, `resources`, `server` | `crates/engine` | Mostly a move |
| `pool.rs` | Messages to `core`, worker loop to `engine` | Split |
| `dashboard/` (Svelte, about 4,900 lines) | `packages/ui` and `apps/master` | Rewrite in Vue. The plain TypeScript, including the trace graphics, can mostly be reused |
| `main.rs`, `master_main.rs`, `self_update.rs` | Removed at the end | See the command table |

### Loops to break first

A crate split does not compile while these exist:

- `config`, `types` and `routing` call `inference::budget` for graphics memory. Pass the numbers in, or move the calculation to `engine`.
- `config` calls `engine_inventory` for engine names. Move the names to `core`.
- `routing` uses the worker's `AppState`. Move worker registration into `engine` and keep only the messages in `core`.
- The cloud adapters use `api::chat` response builders. Move those to `core`.
- The gateway uses `api::{discovery, live, icons, provenance, chat::structured}`, `model_storage::Entry`, `model_management::Candidate` and `resources::Report`. Move the shared types and helpers to `core`.
- `home` and `telemetry` use `setup`. Move key generation to `core` and config writing out of `home`.

The `master` feature then disappears, because each crate contains only its own code.

## Where each command goes

| Command today | Replacement |
|---|---|
| `worker serve` | Opening the desktop app. In Docker, starting the container |
| `worker setup` | First-run screen. In Docker, environment variables |
| `worker-setup`, `worker-run`, `worker-start`, `worker-stop` | "Connect to a master" screen, a pause switch and "start at sign-in" |
| `worker download [id]` | Models page, or the master's Models page for a Docker worker |
| `worker download --from-folder` | A folder picker in the app. **No replacement in Docker yet** |
| `worker self-update` | Tauri signed updates |
| `--config`, `--engines-dir`, `--engine-registry`, `--host`, `--port`, limits | Settings page, `server.json` and the existing environment variables. The limits exist only in `server.json` |
| `master serve`, `master setup` | Starting the master. It already creates its config on first start |
| Hidden `worker-contract`, `onnx-worker`, `litert-worker`, `litert-gpu-worker` | **Must stay**, as internal start modes and not a user feature |

## What is likely to break

### Would stop something working

| Break | Best workaround |
|---|---|
| **ONNX and LiteRT models fail.** The worker starts copies of its own executable to run them. The desktop app would open more windows instead. | Check for the internal start modes at the very top of the app's `main`, before Tauri and before any single-instance check. Test one ONNX and one LiteRT model from the installed app. |
| **The Docker GPU worker has no replacement.** | Decision 2. Keep the same image name, ports, volumes and environment variables, so `deploy/docker` keeps working. |
| **Compose files fail to start.** They pass `serve --headless --port`. | For one release, the containers ignore those old arguments and log a warning. |
| **Studio does not compile when it updates Infer.** It uses `LocalServer`, `prepare_config`, `rune_home` and the `cpu` feature. | Decision 3. Studio is pinned to an exact commit, so nothing breaks until you update it. Build Studio against the new crate before release. |
| **Studio cannot find the ONNX and LiteRT helper.** It looks for `~/.rune/rune-infer-worker` and requires the same version. | The installer leaves old files alone. The new app records its install location and the library looks there first. |
| **Installed workers can no longer update.** `self-update` looks for the old archive names. | Publish one last release with both the old archives and the desktop app, with a message that points to the app. |
| **The worker could update itself into another app.** The starter contains VueTemplate's update address, signing key and app ID. | Replace all three in the first commit of the app. Create a new signing key and keep the private half in GitHub secrets. |
| **The dashboard loads blank.** Rust embeds exactly three files today. Nuxt produces many. | Let the gateway's build script embed the whole built folder. No new library is needed. |
| **Page addresses clash with the API.** | Site pages fall back to the Nuxt index, but `/v1`, `/health` and `/dashboard/api` never do. Redirect old `/dashboard` and `#models/<id>` links. |

### Needs care

| Break | Best workaround |
|---|---|
| Two workers fight over one graphics card, if the app and the Docker worker run together. Each assumes it owns the memory. | Warn in the app when another worker is using the card. Run one at a time. |
| A master in Docker cannot reach a worker app on Windows, which listens only on this PC. | A "let my master connect" switch that sets the address and requires a key. Test it with your mirrored WSL network. |
| Closing the window kills a running request, or leaves engines running. | Closing hides to the tray. Quit waits for requests, then stops engines. Updates do the same before installing. |
| The API key leaks into the web view. | The Vue app calls Rust commands, and Rust adds the key. Set a content security policy; the starter has none. |
| The starters disagree. Nuxt uses Tailwind 3 and TypeScript 6; Vue uses Tailwind 4 and TypeScript 7. | Use Tailwind 4 in both and drop the Nuxt Tailwind module. Pin shared versions once at the root. Start on TypeScript 6 and move to 7 when Nuxt supports it. |
| The starters bring features Infer does not need. | Remove Google sign-in, email codes, database, Notion, push, SEO, analytics, MCP and Android. Remove offline mode too: it can show an old dashboard. |
| Git hooks run twice or not at all. The starters use Husky and this repository uses cargo-husky. | Keep cargo-husky only. |
| Every Rust build needs desktop libraries on Linux. | Leave the Tauri app out of the default workspace members. Build it in its own CI job. |
| Docker builds fail because the Dockerfile copies named folders and Cargo needs every member's manifest. | Update the copy list in the same change as the split. |
| Release automation fails. `xtask` edits one version in the root `Cargo.toml`. | Use one workspace version for everything and update `xtask` and its tests in the same change. |
| Embedded files and test fixtures are not found. Many paths are relative to `src/`. | Fix them during the move. The compiler finds most; paths built from the crate folder are only found by tests. |
| `tauri dev` uses the wrong config, because it starts in `src-tauri`. | Set `RUNE_HOME` in the dev script. |
| Windows and macOS warn about an unknown publisher. | This already happens. Update signing does not fix it; that needs paid certificates. |

## Order of work

Each phase ends with a working product and can be released or undone alone.

| Phase | Change | Done when |
|---|---|---|
| 0 | Commit the current changes. Record today's API answers as a reference. | The reference tests pass on the current code |
| 1 | Move the playground to `temp/`. Update `AGENTS.md`, `TODO.md` and the design file with these decisions. | CI passes |
| 2 | Break the loops, then split the crates. Same programs, same behaviour. | All tests pass, both images build and a Docker model test passes |
| 3 | Build `packages/ui` and the Nuxt site beside the old dashboard. | Every page matches the old one on desktop and phone widths |
| 4 | Serve the Nuxt site from the master. Remove the Svelte dashboard and the master commands. | The live master works on the same port and key |
| 5 | Build the worker app with the engine inside it. | Install, load, chat, image, ONNX, LiteRT, pause, quit and update work on Windows |
| 6 | Remove the worker commands. Switch Docker to the container server. | The Docker GPU worker passes the same model tests as today |
| 7 | New installers and signed updates. Publish the last release with old archives. | An old install and a clean PC both reach the new version |

Phase 2 carries the most risk and changes nothing you can see. Do not mix it with user interface work.

## Needs approval

New libraries beyond the two starters:

- `tauri-plugin-single-instance`: stops a second copy from using the same models.
- `tauri-plugin-autostart`: replaces the sign-in code in `pool/startup.rs`.
- `tauri-plugin-dialog`: folder and file pickers.
- `ts-rs` (optional): generates the TypeScript API types from Rust, so they are not written twice.

These written decisions also change: `TODO.md` says "Workers stay headless", and `AGENTS.md` describes the single crate, both command lines and the Svelte dashboard.
