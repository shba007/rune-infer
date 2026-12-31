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

## How the cloud master reaches a worker

Built in cycle 6. A worker behind a router opens the connection itself, so the PC opens no port.

- **A worker with `RUNE_MASTER_URL` and no `RUNE_WORKER_URL` connects out.** With `RUNE_WORKER_URL` it registers that address as before. Only the Nuxt master accepts the connection.
- **One WebSocket carries the registration.** For each connection the master needs, it asks on that socket and the worker opens another one (`/v1/workers/tunnel/<id>`). The bytes pass through unchanged, so streaming, uploads and live audio need no code of their own.
- **The worker's API key never leaves the PC.** Each connection has a token of its own, which the worker swaps for its key.
- **The worker is listed as `http://<name>.rune.internal`.** The name is `RUNE_WORKER_NAME`, or the computer's name. Use that address in `RUNE_PRIVATE_WORKERS`. A second computer cannot take the name of one that is connected.
- **Use `https` for a master on the internet**, or the registration key travels in the clear. A proxy in front of the master must pass WebSockets.
- **The invitation pool is gone.** `worker-setup --master <url>` saves the address and the registration key; `worker-start`, `worker-stop` and starting at sign-in still work.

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
| 1 (done) | These decisions; playground in `temp/` | Desktop master downloads and installer choices; three empty Cargo features | All checks pass |
| 2 (done) | Outside tests for the gateway, with fake workers and providers | — | They pass against the current Rust master |
| 3 (done) | `apps/master`: sign-in, worker list, models, routing, fallback, streaming, cancelling | Unused starter features | The access, worker, routing and streaming tests pass against Nuxt |
| 4 (done) | Cloud adapters, structured output, live audio, request history and traces | — | The same tests pass, including live audio |
| 5 (done) | `packages/ui` and the dashboard pages | — | Each page matches the old one on desktop and phone widths |
| 6 (done) | The worker's connection to a cloud master | Invitation pool | A worker behind a router serves chat, images and live audio |
| 7 (done) | Switch the container to Nuxt | Rust master, cloud adapters, Svelte dashboard, `master` feature | The live setup works on the same port and key |
| 8 (done) | `apps/worker` interface, served by the container | — | The Docker GPU worker can be managed in a browser |
| 9 | Tauri desktop app | Moved to 10, with the installers that call them | Install, chat, image, ONNX, LiteRT, pause, quit and update work on Windows |
| 10 | Signed app releases beside the old archives | — | An old install and a clean PC both reach the new version |
| 11 | Final folders | Old installers, worker commands, sign-in startup code, self-update | All checks pass |

Since cycle 7 the Nuxt master is the only one. Release cycles 6 and 7 together, because cycle 6 removed the invitation pool that the Rust master had.

## Outside tests for the gateway

`tests/gateway` starts the master as a program and gives it fake workers and cloud providers. It checks only what goes in and out over the network. It needs Bun, Node.js and the built master.

```powershell
bun install
bun run --cwd apps/master build
bun test --parallel ./tests/gateway
```

| Setting | Use |
|---|---|
| `RUNE_GATEWAY_COMMAND` | The command that starts another gateway. Without it, the built Nuxt master is tested. |
| `RUNE_GATEWAY_SILENCE_SECONDS` | How long a slow model stays silent, 20 by default. Use 330 before a release: many web servers and clients give up after 300. |

The gateway gets its address, keys and approved workers from `RUNE_MASTER_HOST`, `RUNE_MASTER_PORT`, `RUNE_API_KEY`, `RUNE_REGISTRATION_KEY` and `RUNE_PRIVATE_WORKERS`, and reads `config` in `RUNE_MASTER_HOME`.

Not covered: how the dashboard pages look and react, and live audio with a real model through this master.

### Mistakes in the Rust master not to copy

The Nuxt master corrects these, and each has a test. All but the last are in cloud chat.

- A letter or emoji split between two network packets of a stream turns into `�`.
- `seed`, `stop` and other settings the master does not know are dropped without a word.
- A stream ends as if complete when the provider is lost in the middle.
- Anthropic streams report 0 prompt tokens.
- Google answers that were cut short say `stop`, and so do streamed tool calls.
- Google gets the result of a tool call without the call itself.
- Google refuses results of tools called together when they arrive one by one, and newer Google models refuse tool calls without their signature.
- Google loses tool fields named `id` or `title`, and shared definitions (`$defs`) in tool schemas.
- `tool_choice` never reaches Anthropic or Google.
- Media that a provider cannot be sent (sound to Anthropic, web addresses to Google) is left out without a word. It is refused now.
- A structured answer is refused when the model calls a tool first.
- `max_concurrent` stops counting a stream as soon as it starts.
- The dashboard sign-in never limits wrong keys.

## The shared interface

`packages/ui` holds every page, component, color and API type. The master shows it, and so does the worker.

- **It is Vue and vue-router only.** It knows nothing about Nuxt or Tauri. An app gives it a `Client` (`src/client.ts`), which says how to sign in and how to call the server.
- **`src/generated` is written by `cargo test`** from the worker's Rust structs. Do not edit it. CI refuses it when it is outdated.
- **Each page has its own address**, such as `/models/<id>` and `/api/<request>`. Old links to `/dashboard#…` still lead to the right page.
- **Logs are read only while the Logs page is open**, and only the new lines.
- **Differences from the old dashboard:** the Files view works on wide screens, where the old one jumped back to the list. Long file names no longer run out of the model card.

Bun installs all packages from the root, with one `bun.lock`. 

## The worker's interface

`apps/worker` is the shared pages with a client for one worker (`packages/ui/src/worker.ts`). The worker serves the built pages itself (`src/web.rs`) when `RUNE_WORKER_UI_DIR` names them, which the container image does.

- **It has Overview, Engines, Models and Logs.** A worker keeps no request history, so there is no API page, speed or request count, and there is only one worker.
- **It signs in with the worker's own key.** A worker without a key refuses the sign-in. Ten wrong keys in a minute close it for that address.
- **The sign-in cookie opens only the model list and `/v1/management`**, and is not covered by the API's open CORS rule.
- **Sorting the worker's answers into pages is written once**, in `packages/ui/src/shared`, and the master uses it too.
- **Compose publishes it on this computer only**, at `RUNE_WORKER_PUBLISH_PORT`. It is plain HTTP, so put HTTPS in front of it before opening it to a network you do not trust.
- **The log is kept in memory**, the last 2,000 lines, and starts again with the worker.
- **Not in the starter's list yet:** Pinia, VueUse, PWA and Tauri. Tauri comes in cycle 9.

## The desktop app

`apps/worker/src-tauri` runs the worker inside one program, `rune-infer`, with the shared pages in its window.

- **The pages call the app, not the network.** They never see a key. Other programs use the worker's port and key as before.
- **It serves only the model list and `/v1/management` to its pages**, the same as the container's browser interface.
- **ONNX and LiteRT models run in a second copy of the program**, which opens no window.
- **Closing the window hides it to the tray.** Quit in the tray stops the engines.
- **Pause stops listening and unloads the models**, and is remembered.
- **A master is connected on Overview**, under "This computer". The app restarts to apply it.
- **Updates exist only in a release build** that names the update address and public key with `--config`. Cycle 10 does that. Keep the private key out of the repository.
- **It is its own Cargo workspace**, so building the worker alone needs no desktop libraries. Its version is set in its `Cargo.toml` until cycle 10 makes `xtask` update it.
- **Tested on Windows only.**

```powershell
bun run --cwd apps/worker desktop:build
```

## The last release with old archives

Decided while building cycle 10. The old archives are the command-line worker, so the commands, sign-in startup code, self-update and installers stay until a release with both the archives and the app has been published and checked. The container's entry point, `crates/worker-server`, is what is left of `main.rs` after that removal, so the folders move with it in cycle 11.

- **The app takes over an old install.** It uses the same home folder. When a command-line worker starts at sign-in with that folder, the app removes the entry, stops the worker and starts at sign-in in its place. Tested on Windows.
- **An old install does not move by itself.** Its self-update only fetches the next command-line worker. The owner of the PC runs the app's installer.

## The Nuxt master

`apps/master/server/gateway` holds the gateway. It is plain TypeScript on Node's own HTTP server and client, and `server/middleware/gateway.ts` connects it to Nuxt. Everything outside `/v1`, `/health` and `/dashboard/api` belongs to the pages.

- **It runs on Node, not Bun**, as one long-running process.
- **It calls workers and providers with `node:http`, not `fetch`.** `fetch` gives up after 300 quiet seconds, and does not say whether a request was delivered. Without that, a request could run twice.
- **It starts without a command line.** It reads `config/server.json` and `config/catalog.json` in `RUNE_MASTER_HOME`, and the variables above.
- **Ten wrong keys in a minute close the sign-in** for that address until the minute is over. The API and people already signed in are not affected. Behind an HTTPS proxy every visitor has the proxy's address, so set `RUNE_CLIENT_IP_HEADER` to the header the proxy writes, such as `X-Forwarded-For`. The last entry of that header is used. Leave it empty without a proxy.
- **An upload may take up to five minutes**, which is Node's own limit. Answers have no limit.
- **From the starter it keeps** Nuxt, TypeScript, Zod, Vite-Plus and Tailwind, with Tailwind 4.
- **JSON schemas are checked with `ajv` and `ajv-formats`** (approved 2026-12-30). Zod lets some wrong answers through. A schema without `$schema` counts as draft 2020-12. Draft 7 also works, and older drafts are refused.
- **OpenAI models get `max_completion_tokens`**, because the newer ones refuse `max_tokens`. Other providers get `max_tokens`.
- **Google gets a temperature, `top_p` or length limit only when the request or the catalog sets one.** The Rust master made up 0.7, 0.95 and 8192.
- **A provider's `Retry-After` is followed**, up to one minute.
- **`tokens_per_minute` and `requests_per_day` are accepted but not enforced**, as in the Rust master.
- **Live audio uses Nitro's WebSocket support**, which is still marked experimental, for the client side, and Node's own WebSocket for the worker side.
- **History and traces are kept in memory only**, as before: the last 512 requests, and the prompts and replies of the last 64 within 64 MB.
