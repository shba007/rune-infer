# Monorepo migration plan

Decided 2026-12-29. Work goes in cycles: change, test, report, then wait for approval.

## Decisions

- **Master:** one Nuxt app that replaces the whole Rust master: the `/v1` gateway, the cloud adapters and the dashboard. It is deployed to the cloud as a container. There is no desktop version and no command line.
- **Worker, desktop mode:** a Tauri app with a Vue interface.
- **Worker, server mode:** the container image, with the same Vue interface opened in a browser.
- **Playground:** kept in `temp/playground`, outside the build.
- **Approved libraries:** the two starters, the Tauri plugins for single instance, start at sign-in and file dialogs, and `ts-rs` for generating TypeScript types from Rust.
- **Trimming:** code that a cycle makes unnecessary is deleted in that cycle, after its replacement passes the same tests.

Replacing the whole master was approved on the condition that it is not long. The Rust master is about 4,000 lines without tests, plus about 1,800 for the cloud adapters. That is a few cycles of work.

## Target layout

```text
apps/
  master/              Nuxt: gateway, cloud adapters and dashboard
  worker/              Vue interface for both worker modes
    src-tauri/         desktop shell: window, tray, updates, autostart
crates/
  rune-infer/          the worker as a library: engines, installs, API. Studio uses it too
  worker-server/       container entry point: serves the API and the Vue interface
packages/
  ui/                  Vue components, design tokens and generated API types
config/  registry/  postman/  deploy/  docs/  xtask/     stay where they are
temp/playground/       not a workspace member
```

Rust is then only the worker, so the earlier three-way split of the Rust code is not needed. Master and worker share the API types and the Vue components, and nothing else.

`config/`, `registry/` and the installers stay at the root because released versions download them by address.

## Open question: how the cloud master reaches a worker

Today the master calls the worker at an address the worker gives it. A master in the cloud cannot call a PC at home, because home routers block incoming connections.

| Option | Good | Bad |
|---|---|---|
| **Worker keeps one outgoing connection open and the master sends requests down it (recommended)** | Works behind any router. The worker opens no port and its key never leaves the PC | New code on both sides |
| Private network (NetBird, already in `deploy/netbird`) | No new code | Every PC and the cloud server must join it |
| Open a port on the router | No new code | Exposes the PC. Yours sits behind three routers |

The connection would also replace the current invitation pool, which already works outward but only for small chat and embedding jobs. That removes about 1,000 more lines.

## What is likely to break

### Because the master is in the cloud

| Break | Best workaround |
|---|---|
| **Private requests pass through the cloud.** `x-rune-sensitive` promises that data never leaves your own hardware. A cloud master breaks that promise even when your own PC answers. | Apps on the PC send private requests straight to the local worker, which has the same API. The cloud master refuses them. |
| **Local apps lose `localhost:4202`** and stop working without internet. | Point them at the local worker for local models. Until the switch, the same master image can still run on your PC. |
| **The master cannot run on serverless hosting.** The worker list, sessions and request history live in memory, and live audio needs open connections. | Deploy one long-running container. The current Swarm file already uses one copy. |
| **The sign-in page is on the public internet.** Today one key opens everything. | HTTPS only, a limit on failed sign-ins, and a separate key for workers as today. |

### Because the gateway moves to TypeScript

| Break | Best workaround |
|---|---|
| **Slow models get cut off.** A cold load takes over two minutes with no data sent, and Bun closes quiet connections after seconds by default. | Turn the timeout off for `/v1` requests and test with a delayed fake worker. |
| **Prompts change slightly.** The master keeps nested JSON exactly as sent, and JavaScript rewrites some numbers. | Replace only the model name in the original text. |
| **Cancelled requests keep running on the worker.** | Pass the client's disconnect on, and test it for normal and streamed replies. |
| **A cloud provider behaves differently.** | Run one set of outside tests against the old and new master with fake providers. |
| **Old links and sign-ins stop working.** | Redirect `/dashboard` and `#models/<id>`. Users sign in once more. |

### Because the worker gets two modes

| Break | Best workaround |
|---|---|
| **ONNX and LiteRT models fail in the desktop app.** The worker relaunches its own program to run them, which would open more windows. | Check for those internal launches before Tauri starts. |
| **The interface calls the worker in two ways.** The desktop app uses Tauri commands, and the browser uses HTTP. | One small client in `packages/ui` with two transports. The desktop app never shows the key to the web page. |
| **A browser page on the worker needs a sign-in.** Workers have none today. | Move the current dashboard session code from the Rust master to the worker server. |
| **Two workers share one graphics card** if the desktop app and the container both run. | Warn in the app. Run one at a time. |
| **Closing the window stops a running request**, or leaves engines running. | Closing hides to the tray. Quitting and updating stop engines first. |
| **The app could update itself into VueTemplate.** The starter holds that project's update address, key and app ID. | Replace all three in the app's first commit. |
| **Old workers cannot update.** They look for the current archive names. | Publish one last release with both the old archives and the app. |

### Because of the new layout

| Break | Best workaround |
|---|---|
| **Studio cannot find Infer.** It uses the `rune-infer` crate, `LocalServer`, `prepare_config`, `rune_home` and the `cpu` feature. | Keep those names. Studio is pinned to a commit, so nothing changes until you update it. |
| The starters use different Tailwind and TypeScript versions. | Tailwind 4 and TypeScript 6 in both, pinned once at the root. |
| The starters bring features Infer does not need. | Leave out Google sign-in, email codes, database, Notion, push, SEO, analytics, MCP, offline mode, Android, and Tauri in the Nuxt app. |
| The starters use Husky and this repository uses cargo-husky. | Keep cargo-husky only. |
| Linux builds need desktop libraries. | Leave the Tauri app out of the default workspace members and build it in its own CI job. |
| Release automation edits one version in the root `Cargo.toml`. | One version for everything. Update `xtask` with the move. |

## Cycles

| # | Build | Delete | Done when |
|---|---|---|---|
| 1 | These decisions; playground in `temp/` | Desktop master downloads and installer choices; three empty Cargo features | All checks pass |
| 2 | Outside tests for the gateway, with fake workers and providers | — | They pass against the current Rust master |
| 3 | `apps/master`: sign-in, worker list, models, routing, fallback, streaming, cancelling | Unused starter features | The same tests pass against Nuxt |
| 4 | Cloud adapters, structured output, live audio, request history and traces | — | The same tests pass, including live audio |
| 5 | `packages/ui` and the dashboard pages | — | Each page matches the old one on desktop and phone widths |
| 6 | The worker's connection to a cloud master | Invitation pool | A worker behind a router serves chat, images and live audio |
| 7 | Switch the container to Nuxt | Rust master, cloud adapters, Svelte dashboard, `master` feature | The live setup works on the same port and key |
| 8 | `apps/worker` interface, served by the container | — | The Docker GPU worker can be managed in a browser |
| 9 | Tauri desktop app | Worker commands, sign-in startup code, self-update | Install, chat, image, ONNX, LiteRT, pause, quit and update work on Windows |
| 10 | Final folders, signed releases, last release with old archives | Old installers | An old install and a clean PC both reach the new version |

Until cycle 7, the Rust master stays the one in use.
