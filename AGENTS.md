# Rune Infer — Project Guide

Rune Infer is a standalone, config-driven AI gateway. The headless
`rune-infer-worker`, written in Rust, owns local inference and installation. The
master, a Nuxt app in `apps/master`, routes to cloud providers and authenticated
workers and serves the dashboard. Its install controls send requests to a selected
worker. Install the worker natively, or run both roles with Docker Compose. The
master runs from its container image; from a checkout, `bash scripts/dev.sh` runs
both. Embedding hosts select `rune_infer::worker::serve_embedded`.

**Success for 1.0:** every AI call the owner makes in a day — any modality,
local or cloud — goes through this one endpoint. It is intended as the
foundation of a larger Rune ecosystem.

**Layout (decided 2026-12-29, finished 2026-12-31):** the master is one Nuxt app
for the cloud. The worker has a Vue interface in two modes: a Tauri desktop app,
and a container opened in a browser. The master's pages, and the worker's own,
come from `packages/ui`, which knows nothing about Nuxt. The container worker
serves them from `apps/worker`.

Read the goals, non-goals, and roadmap in `system-design.excalidraw` before
proposing work. The code is the source of truth for implementation status.
Infer is the only component that runs a model or an engine, including specialist
operations (OCR, detection, generation, speech), which are never wrapped as Kit
tools. Infer is to publish a schema per operation, and to decide where a named
model runs: this device, then the user's PC, then the cloud. The caller (Studio)
still names the model and its ordered equivalents.

Philosophy rule 6 below states this placement order. It is not implemented yet.

Not goals for Infer: an agent or tool loop, choosing which model a step uses,
running MCP servers, storing memory, and model families that do not serve the
harness. A non-goal is not a removal order: never remove, disable or rewrite
existing code because it is a non-goal without the owner's explicit permission.

This document is the source of truth for scope, architecture and direction.
Update it whenever a decision below changes. (Rewritten 2026-10-11 to match the
code as built; the original plan assumed in-process `llama-cpp-2` FFI and a
Cargo workspace, neither of which is how the project turned out.)

---

## 1. Philosophy

1. **Breadth is the product.** One server for LLM, vision, video, STT, TTS,
   image generation/editing, OCR/OMR, NLU, moderation, detection and
   embeddings. New models/modalities are welcome even if rough.
2. **Never crash the host.** Pre-flight context/token/VRAM budgeting, engines
   isolated in subprocesses, reject a request rather than OOM or `SIGABRT`.
3. **Performance matters**, but never at the cost of rule 2. Per-model request
   concurrency is *not* a priority yet.
4. **Config over code.** Adding a model should be a `catalog.json` edit. A small
   Rust engine per genuinely novel architecture is acceptable where no upstream
   tool exists (e.g. `needle`, `nemo_speech`, `encoder`).
5. **Orchestrate, don't reinvent.** Prefer driving best-in-class upstream
   engines (`llama-server`, `sd-server`, `crispasr`) as managed subprocesses;
   write native Rust only where that is the practical option.
6. **The caller names the model; Infer decides where it runs.** The caller
   gives the exact model id, and may give an ordered list of equivalent models.
   Infer never picks a model by capability and has no aliases. For a named
   model Infer chooses the place in a fixed order: this device if it fits, then
   the user's own PC, then the cloud; a cloud-only model goes straight to the
   cloud. Only when all places fail does Infer move to the caller's next
   equivalent model, in the same order. Sensitive data classes never leave the
   user's own hardware, and the response reports where the model ran.
   (Decided 2026-11-16, replacing "explicit routing, no fallback chains".)
   As built: the master follows the caller's `fallback_models`, keeps
   `x-rune-sensitive` requests on owner-approved workers and reports
   `x-rune-placement` (`rules/STUDIO-CONTRACT.md`). Still missing: one model ID
   cannot be on both a worker and the cloud, and a worker does no fallback of
   its own.
7. **Pragmatic-superset compatibility.** Unmodified OpenAI and Anthropic SDKs
   must work. Rune extensions (extra fields, `/v1/inference`) are fine; document
   unsupported parameters rather than stubbing them silently.

---

## 2. Scope

### In scope
- Local inference via managed engine subprocesses + native Rust engines.
- Cloud proxying with rate limiting, concurrency caps, queueing and retries
  (`apps/master/server/gateway`, in the master only), so cloud and local models are interchangeable to clients.
- Auto-installing/downloading **engine binaries** (`llama_server/install.rs`,
  `engines/download.rs`).
- Model weight **`pull`** (planned — not yet implemented).
- Per-request LoRA swapping, multi-model concurrency with VRAM-budgeted LRU
  and idle unload.
- Gateway features: usage/cost tracking, metrics, caching/dedupe, remote-model
  rate limits and retries.

### Non-goals
- **No agent/orchestration loop.** The server exposes inference primitives;
  callers compose stages (stt → llm → tts, etc.) and drive tool loops. No
  config-defined pipelines/DAGs. (`/v1/audio/speech-to-speech` exists as a
  legacy convenience; do not extend that pattern.)
- Not a chat UI. Not a training/fine-tuning tool. Not a distributed server —
  single process, single machine. The master and worker have their own env and
  Compose files under `apps/`, and may run on different machines. The master's
  `docker-compose.prod.yml` is a Swarm stack with one replica; a worker runs with
  plain Compose, because Swarm cannot give it the GPU (decided 2026-12-31).
- Not hardened for multi-tenant public internet in the near term (single API
  key today; per-key quotas are not planned yet).

---

## 3. Architecture (as built)

The worker is the Rust crate `rune-infer` (`crates/rune-infer`; module paths below are
under its `src/`), with the container's entry point in `crates/worker-server`. It is an axum
HTTP server. The master is TypeScript in `apps/master`, run by Node.

```
 client ─► master (apps/master/server/gateway)
            auth, placement, fallback, streaming, live audio, history
              │ cloud model                    │ local model
              ▼                                ▼
            anthropic / google / openai-style  worker (called at its address,
            rate limit, queue, retries         or through the tunnel it opens)

 worker: entry point (worker-server, or the desktop app) ── config.rs (server.json, catalog.json, {{ENV}})
           │
         axum router (api.rs) ── Bearer / x-api-key, the /v1/* endpoints
           │
         inference/registry.rs  lazy load, VRAM budget, LRU eviction
           │ InferenceEngine trait (inference/traits.rs)
         engines/: llama_server (subprocess, auto-install), sd_server, crispasr,
           nemo_speech, audio, needle (cact), encoder (safetensors BERT-style)
```

Key modules:
- `home.rs` — workspace resolution (`RUNE_HOME` > `./config/server.json + ./config/catalog.json` dev
  checkout > `~/.rune/infer`). The process `chdir`s into the root so the
  engines' relative `bin/`, `logs/`, `config/` and `.env` just work.
- `tunnel.rs` — a worker with `RUNE_MASTER_URL` and no `RUNE_WORKER_URL` opens a
  WebSocket to the master and serves the further connections the master asks for on
  it, so it works behind a router. Only the Nuxt master accepts it. `background.rs`
  starts, pauses and enables the worker at sign-in.
- `server.rs` — `bind()` (actionable port errors) and `serve()` with graceful
  shutdown; used by the CLI and by library embedders.
- `telemetry.rs` — `tracing` layer converting audit/lifecycle events into typed
  `UiEvent`s (`RequestRecord`, `ModelEvent`, `LogLine`). Producers call
  `record_completion/record_failure/model_loading/...`; nothing else needs to
  know about the UI.
- `setup.rs` — UI-agnostic first-run logic: prerequisite detection, GGUF header
  sniffing, local model discovery, cloud provider presets + key validation,
  config/`.env` merge-writing.
- `web.rs` — a worker's own pages (`RUNE_WORKER_UI_DIR`, built from `apps/worker`): sign-in with the worker key, a cookie that opens only the model list and `/v1/management`, and the log kept in memory. It stays outside the API's CORS layer.
- `host.rs` and `apps/worker/src-tauri` — the desktop app (cycle 9): the worker inside a Tauri window and tray, with its pages calling the app instead of the network. It is its own Cargo workspace. The container's entry point keeps `serve` and `download`.
- `apps/master` — the master: `server/gateway` holds routing, cloud adapters, sessions, history and the worker tunnel; `packages/ui` holds the dashboard: Overview (live hardware and generation speed), API (request history), Workers, Engines, Models (with the files on disk) and Logs, in that order and without keyboard shortcuts (decided 2026-12-28). `src/resources.rs` measures the worker's machine while Overview is open and is read through `/v1/management/resources`. API types come from Rust through `ts-rs` into `packages/ui/src/generated`. Keep build output out of Git.
  The master also uses `@nuxt/icon` (Lucide, built into the pages), `@nuxt/fonts` (Inter, served by the master), `@nuxt/image`, `@nuxt/a11y`, `@nuxt/hints` and `@nuxt/test-utils`. `packages/ui` stays free of Nuxt: the master passes those components to `RuneApp` as `parts`, and the worker keeps the plain ones. The master is an installable PWA (`@vite-pwa/nuxt`); its service worker caches the built files only, never a page or a gateway call. Both interfaces use one dark palette, that of CodeFrame (`packages/ui/src/style.css`). The mark is `public/logo.svg`, the rune Ingwaz cut as a faceted stone, on an accent circle.
- `config.rs` — `ModelRegistry`, `ModelConfig`, `Modality`, `ProviderType`,
  validation, capability resolution, token budgets. `{{VAR}}` placeholders are
  resolved from the environment (`.env` via dotenvy) at load time.
- `detect.rs` — what a GGUF file actually *is*, read from its header (architecture,
  distinctive keys such as `audiocpp.model_spec.family` / `prism.*`, and tensor names)
  rather than its file name: chat / vision chat, image generation, text-to-speech,
  speech-to-text. It pairs vision projectors by size (`clip.vision.projection_dim`
  must equal the model's `embedding_length`), attaches MTP draft heads, recognises
  metadata-less diffusion files by tensor names, and reports every file it skipped
  and why. Used by worker setup.
- `schema.rs` — the on-disk schema 3 types (`ModelEntry`, `LocalBlock`,
  `RemoteBlock`), per-engine `extra` validation (`allowed_extra_keys`) and the
  conversion into the flat `ModelConfig` the rest of the server uses.
- `inference/registry.rs` — engine creation, GPU VRAM detection, context sizing,
  LRU eviction bounded by `max_loaded_models` and `vram_budget_ratio`. A model in
  use is never evicted: a load waits in line (arrival order, `model_wait_seconds`,
  dropped when its client disconnects), so nothing may hold one engine while
  asking for another.
- `inference/process.rs` — subprocess lifecycle (Windows job objects / unix
  libc) so children die with the server. `logs/.active_pids` lists engines for the
  next start to stop after a crash; an entry counts only if process number and
  start time match and its worker is gone.
- `api/` — one handler module per endpoint family; `api/chat/` splits prompt,
  tools, stream and response handling. `media.rs` handles image/video input
  (URL, data URI, local path, S3-compatible streaming) and uses FFmpeg.

Known issues worth fixing:
- Local engines swallow load progress; the dashboard shows only
  loading → loaded/failed with duration and VRAM delta.
- Throughput is measured around `engine.execute` (prompt processing + decode),
  not decode-only.

Behaviour notes:
- **Studio priority contract:** Background work requires a resident model and a cancellation-capable engine; uncancellable engines/cloud chat refuse it with 503. Foreground arrival yields running background work (503, or an SSE error after HTTP 200). See `rules/STUDIO-CONTRACT.md` for the contract and remaining hardware/UX gaps.
- **Sampling** (`temperature`, `top_p`, `top_k`, `min_p`, `max_tokens`) is
  layered: request value > model `sampling` block > engine default. It applies
  to local chat/responses and to remote providers (`top_k`/`min_p` are only
  forwarded when set — avoid them on providers that reject unknown params).
  `max_tokens` from config also becomes the reply reserve in the context
  pre-flight, so a low value can truncate long reasoning output.
  `presence_penalty` and `frequency_penalty` are applied by Basalt models only
  (-2 to 2); other local engines ignore them.
- **Qwen4 thinking (Basalt):** returned as `reasoning_content`, and a client that
  sends it back on an earlier assistant turn gets it into the prompt, as Qwen's
  template does. A JSON-schema reply returns only the JSON.
- **Idle unload**: `server.idle_unload_seconds` (default 300, `0` = never;
  `--idle-timeout` overrides) unloads a model with no requests for that long.
  A model referenced by an in-flight request is never unloaded. The next
  request pays a cold load. `max_loaded_models` of `0` means unlimited
  (`--max-loaded-models` overrides).

- Worker setup reports missing image model companions such as VAE and text encoder files.
- Detection of language-model fine-tunes for speech ("…TTS", "…ASR") relies on
  whole-word matches in the name; verify them. Vevo2 is set up as text-to-speech
  although it also does voice conversion.
- **Capabilities come from evidence, never from a family name.** Omni families
  (Gemma-4, MiniCPM-o, `…Omni…`) are recognised by architecture or file name
  (MiniCPM-o's body is a plain `qwen3`, `general.name` "Llm") but that is only a
  hint: worker setup starts them as chat models and sets modality and capabilities
  from the projector it pairs, using that file's own `clip.has_vision_encoder` /
  `clip.has_audio_encoder` flags — both → `Omni`, vision → `VisionText`. A
  projector belongs to the models in the nearest enclosing folder that holds a
  model (`snapshot/vision/x.gguf` → `snapshot/model.gguf`); `llama-server` loads a
  single `--mmproj`, so the most capable match is attached (vision wins ties) and
  the rest are noted. A separate audio-encoder file (MiniCPM-o's `audio/`, arch
  `whisper` + `audio_projector`) is a companion, not a speech model. A catalog
  entry must likewise only claim what its files provide: the dashboard's
  `C V T A I` flags just read `capabilities`.
- **The server refuses media a model cannot take**, before loading it: audio to a
  model without audio support → `model_audio_unsupported`; image/audio to a
  llama.cpp model whose `extra.mmproj_path` is missing or points at no file →
  `model_projector_missing`. (Previously both reached `llama-server` and came
  back as a bare 500.)
- **Vision projectors load on the GPU by default** (decided 2026-12-29). No
  registry entry may pass `--no-mmproj-offload`; a test enforces it. A user can
  still add it to `local.args` in their own `catalog.json` to save VRAM.
- **Blocked models.** A local model with missing or incomplete files (including GGUF
  shards), a size or hash pin mismatch, or a missing non-installable runtime is left
  out of `/v1/models` and scheduling, stays visible in the dashboard with its reason,
  and answers explicit requests with 503 `model_unavailable`. The check reads only
  file metadata, and a failed hash is remembered until the file changes. A missing
  engine does not block a model, because engines install on first load.
- Draft heads (MTP / `…-assistant` architectures) are never listed as models.

Known divergences from the idealised design: the trait is synchronous and
narrow (`execute` with an optional token callback); `Modality` dispatch is
partly a `match` in `registry.rs`; config hot-reload is implemented by polling
file metadata every 2 seconds (`spawn_config_watcher` in `server.rs`), not by
filesystem events, and `notify` is not a dependency.

---

## 4. Config

`<home>/config/` (home = `~/.rune/infer`, see §3) uses **schema 3**, decoupled
into `server.json` (host, port, security limits) and `catalog.json` (model entries).
Adding a model is a `catalog.json` edit only — no source change and no server
restart needed (runtime hot-reload detects changes every 2s).

`config/server.json`:
```json
{
  "schema_version": 3,
  "server": {
    "host": "127.0.0.1", "port": 8080, "api_key": "{{RUNE_API_KEY}}",
    "max_loaded_models": 1, "idle_unload_seconds": 300, "vram_budget_ratio": 0.95
  }
}
```

`config/catalog.json`:
```json
{
  "schema_version": 3,
  "models": [
    {
      "id": "qwen3.8-27b",
      "name": "Qwen3.8 27B",
      "description": "Multimodal reasoning model",
      "modality": "VisionText",
      "capabilities": ["Chat", "Vision", "Tool Call"],
      "engine": { "supported": ["llama-server"], "preferred": "llama-server" },
      "max_context_length": 262144,
      "sampling": { "temperature": 0.6, "top_p": 0.95, "top_k": 40, "max_tokens": 4096 },
      "local": {
        "path": "D:/Models/qwen3.8-27b.gguf",
        "params": 27000000000, "bits_per_weight": 3.44,
        "context_length": -1, "gpu_layers": 99, "args": "-fa on"
      },
      "extra": { "mmproj_path": "D:/Models/mmproj-BF16.gguf" }
    },
    {
      "id": "gemini-3.7-flash",
      "name": "Gemini 3.7 Flash",
      "description": "",
      "modality": "VisionText",
      "capabilities": ["Chat", "Vision"],
      "max_context_length": 1048576,
      "sampling": {},
      "remote": {
        "provider": "google", "upstream_model": "gemini-3.7-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "api_key": "{{GEMINI_API_KEY}}",
        "rate_limit": { "requests_per_minute": 5, "max_concurrent": 2, "retry_delay_ms": 2000 }
      },
      "extra": {}
    }
  ]
}
```

- **Core keys** (every model): `id`, `name`, `description`, `modality`,
  `capabilities`, `max_context_length`, `sampling`, `extra`. Each model also has
  exactly one of `local` (own weights) or `remote` (cloud provider). Local
  models additionally require `engine`; cloud models must not have one (the
  `remote.provider` adapter handles them). The only keys that differ between
  models are inside `extra`.
- **`engine`**: `{ "supported": [...], "preferred": "..." }`. `preferred`
  (default: first supported) is tried first; if it fails to start, the others
  are tried in the listed order. Names: `llama-server`, `llama-server-prism`,
  `sd-server`, `audio-cpp`, `nemo-speech`, `crispasr`, `encoder`, `needle`, `woof`.
  Nothing is inferred from names or architectures any more. The engine that
  started is shown in the dashboard and the load event.
- **`local`**: `path`, `params`, `bits_per_weight` (the last two only feed the
  VRAM estimate), `context_length` (`-1` = automatic), `gpu_layers`, `args`
  (extra command-line arguments passed verbatim to the engine process).
- **`remote`**: `provider` (`openai` | `anthropic` | `google` | `openrouter` |
  `custom`), `upstream_model`, `api_key`, `base_url`, `rate_limit`
  (requests/tokens per minute and day, concurrency, queueing, retries; a single
  `retry_delay_ms`).
- **`extra`** holds engine-specific settings and is validated against the
  model's `supported` engines when the config loads (a key no engine uses is an
  error that lists the allowed keys): `llama-server*`: `mmproj_path`,
  `mtp_path`, `mtp_heads`, `max_resolution`; `sd-server`: `vae_path`,
  `text_encoder_path`, `llm_vision_path`, `default_steps`, `default_cfg_scale`,
  `default_sample_method`, `max_resolution`, `lora` (a list of
  `{name, path, scale}` — parsed and validated but **not yet applied** by any
  engine); `onnx`: `onnx_recipe` — declares a non-YOLO image model
  (`kind` such as `embedding`, `classification`, `semantic-segmentation`, `face-detection`,
  `head-pose`, `gaze`, `age-gender` or `score`; `input_size` `[w,h]`; `fit` `stretch` |
  `letterbox` | `centered-letterbox` | `center-crop` with `crop`; `mean`/`std`/`pixel_scale`/
  `channel_order`; per-output `heads` labels or segmentation `labels`; `pooling` `first-token`
  for token outputs; `score` with a safetensors file of linear layers next to the model, its
  SHA-256 and the `measurement` name); other engines take none yet. To support a new engine setting, add
  the key to `allowed_extra_keys` in `schema.rs`.
- **Integrity pins:** any local model may set `extra.sha256` (64 hex characters)
  and `extra.size_bytes` for its main weights file. `inference::integrity::verify`
  checks them before an engine is created and refuses a regular-file, size or
  hash mismatch; a file is hashed once per process and again if its size or
  modification time changes. Prefer pins copied from `public/registry/models.v2.json`;
  a pin computed from a local file only detects later tampering.
- **Registry entries without a download:** a reviewed ONNX image model that was converted
  locally has an empty `url`. It is recognised by size and hash but cannot be installed
  from the dashboard. Needle's `.cact` files install like any other model.
- **Folders:** `server.model_install_root` (downloads) and `server.engines_dir`
  (managed engines) are absolute paths the owner can set on the worker's Models and
  Engines pages (`/v1/management/folders`), applied without a restart.
  `--engines-dir` and `RUNE_ENGINES_DIR` win over the file and lock the setting.
  Nothing is moved: a previous model folder stays listed under
  `model_storage_roots`; engines must be installed again.
  Choosing a model folder, or **Find models**, lists the reviewed registry models
  whose files are already there under `install_dir`, after the same checks as a
  download (`/v1/management/folders/scan`). Nothing is fetched or moved.
- **Strict parsing:** unknown keys anywhere in a model are errors, so a typo
  can no longer be silently ignored.
- **No hardcoded model names in source.** `find()` resolves an exact id, then a
  case-insensitive id or display name; unknown generic OpenAI-SDK default names
  (`text-embedding-3-small`, `whisper-1`, `tts-1`, …) fall back to the first
  model of that modality. Anything else is "model not found".
- **Catalog order is priority.** When a request omits `model`, the audio,
  embedding, moderation, NLU, OCR and detection handlers use the *first*
  catalog entry of the right modality, so reordering `catalog.json` can change
  defaults. The shipped catalog is ordered local before cloud, then by modality
  (chat → image → speech → analysis/utility), then size (largest first; cloud by
  context window), then quality (higher `bits_per_weight` first), then id.
- Schema 3 is required for runtime configuration. Installation supports version 2 registry manifests.
- **Runtime Hot-Reload:** `server::serve_with_paths` polls filesystem metadata
  every 2 seconds. When `catalog.json` or `server.json` is modified, the router
  reloads without interrupting in-flight requests or restarting the process.

Rules:
- **Secrets never go inline.** Use `"api_key": "{{GEMINI_API_KEY}}"` style
  references resolved from `.env`/system env. `.env` is gitignored; the
  pre-commit hook scans for secrets. The same templating works for any string,
  e.g. a shared `{{MODELS_DIR}}` prefix in model paths.
- Keep server defaults in `config/server.json` and model entries in `config/catalog.json`.
- Listen addresses: `--host`/`--port`, then `RUNE_MASTER_HOST`/`RUNE_MASTER_PORT` or `RUNE_WORKER_HOST`/`RUNE_WORKER_PORT`, then `server.json`. `setup` starts from `bundled_defaults.listen`. Compose files, scripts and the dashboard dev server take addresses from `.env` or `.env.example` in `apps/master` and `apps/worker`; do not hardcode them. There is no root `.env`; a native run from a checkout gets those values through `scripts/dev.sh`. Engine subprocesses always use loopback with a free port.
- **Three keys** (decided 2026-12-31): `RUNE_API_KEY` is what outside clients send to
  Rune Infer and opens only the API. `RUNE_MASTER_KEY` signs in to the master's
  dashboard and opens `/v1/dashboard/`, `/v1/workers` and `/v1/telemetry`; the
  client key is refused there, and the master key is refused on the API.
  `RUNE_WORKER_KEY` is what a master and its workers use, for registration and for
  the calls to a worker. A master needs all three it uses to differ. Do not add another.
- Env vars used today: `RUNE_API_KEY`, `RUNE_MASTER_KEY`, `RUNE_WORKER_KEY`,
  `RUNE_ENGINES_DIR` (same as `--engines-dir`: where managed engines are installed, default `bin/` next to the resolved config, like `config/`), `LLAMA_SERVER_PATH`, `SD_SERVER_PATH`, `CRISPASR_PATH`, `NEMO_SPEECH_PATH`,
  `AUDIO8_PATH`, `RUNE_WORKER_NAME`, `WOOF_PATH` (Woof has no managed installer: set this or put `woof-rs` in `bin/woof/`), `S3_*`/`AWS_*`, `RUSTFS_*`, `GH_TOKEN`, provider keys.

---

## 5. API surface

OpenAI canonical: chat completions (stream + non-stream, vision, video, tools,
`response_format` JSON/schema), embeddings, moderations, images
(generations/edits), audio (transcriptions/translations/speech),
models, health. Rune-specific: `/v1/videos/generations` (text-to-video via `sd-server`'s async `vid_gen`; `image` sets the first frame and `end_image` the last, for models with the `text-image-to-video` task, and the picture sets the shape when `size` is missing; returns a base64 webm/webp/avi, task `text-to-video`, modality `VideoGeneration`), `/v1/inference`,
`/v1/nlu/intents`, `/v1/ocr`, `/v1/images/{classifications,detections,embeddings,
recognize,segmentations,upscales,restorations,style-transfers}`, `/v1/audio/speech-to-speech`.

Errors mirror OpenAI's `{"error": {...}}` shape. Postman collection in
`postman/` documents the surface.

---

## 6. Startup & install

- The master has no command line. It reads `config/server.json` and
  `config/catalog.json` in `RUNE_MASTER_HOME` and its settings from the
  environment. Behind a proxy, `RUNE_CLIENT_IP_HEADER` names the header with the
  visitor's address.
- `rune-infer-worker serve` is headless. Its `download [id]` command lists
  installable models or installs reviewed weights and registers the selected
  model. Worker management owns the engine and model state.
- The worker writes its default config on first start and binds to loopback by
  default. The master dashboard sends install, progress and
  cancellation requests to an active registered worker using its credential.
- Releases carry the signed desktop app and `latest.json`, which installed apps
  update from (`rules/RELEASING.md`), and both roles as container images. There
  are no command-line archives, install scripts or `self-update` (removed in
  migration cycle 11).
- Known gaps: the app is not code-signed (SmartScreen/Gatekeeper warn), and its
  Linux and macOS builds have not been tried. arm64 images use GitHub's native arm runners, which are free only
  for public repositories. The runtime engine downloaders are arch-aware on
  the main path, but several offline fallbacks (llama-server, sd-server,
  crispasr, nemo-speech) still assume x64 on Linux/Windows - verify before
  promising arm64 engine support.

---

## 7. Roadmap (priority order)

1. **Stability & test hardening** — currently one integration-test file
   (5 tests). Cover config parsing/templating, budgeting, each adapter,
   handlers; keep CI (`integrate.yml`) green.
2. **More modalities/models** — video, music, segmentation, more TTS/STT, as
   upstream engines allow.
3. **Gateway features** — usage/cost tracking and metrics, caching/request
   dedupe; extend existing remote rate limiting and retries.
4. **Packaging & distribution** — the desktop app and GHCR images cover the worker; a GHCR image covers the master. Remaining work includes code signing and more deployment options.
5. **Per-request LoRA** and **multi-model concurrency + idle unload**
   (`max_loaded_models > 1`; LRU exists, idle unload and LoRA do not).
6. **Config hot-reload** and config file splitting.

Deferred: per-model request concurrency / parallel slots.

---

## 8. Working agreements

- **Keep settings and reviewed data in JSON.** Use the `server` section of `config/server.json` for checkout server overrides and its `bundled_defaults` section for fallback policy embedded at build time. Use `config/catalog.json` for model-specific overrides. Keep model assets, profiles, and labels in `public/registry/models.v2.json`. Keep engine assets and installed bundle metadata in `public/registry/engines.v2.json`. Reserve `extensions` for typed registry metadata such as `extensions.onnx`.
- The unversioned model and engine registry URLs serve schema v1 for older clients. Add new models only to `public/registry/models.v2.json`. Keep shared entries aligned and preserve v1 field shapes. The library tests check the v1 model entries against their v2 counterparts and check the v1 engine registry against the v2 projection.
- Before adding a production literal, check the existing config and registry for its source of truth. Reuse typed fields for repeated settings and test changes through the normal loader. Keep protocol identifiers, algorithm constants, and fixed tensor or binary-layout invariants as named Rust values when that preserves the contract. Security checks must keep using reviewed bundled metadata as the trust anchor, independently of registry overrides.

- Agents implement/test locally and leave changes unstaged and uncommitted. Agents must not commit, push, merge, tag, publish or dispatch publishing workflows. The human owner commits/pushes development work and reviews/merges release PRs.
- GitHub Actions is authorized to calculate versions, update Cargo.toml/Cargo.lock/CHANGELOG.md and generated metadata, commit/push the dedicated release/update-version branch, open/update its PR targeting develop, and create tags/releases/artifacts after owner promotion. Do not use an AI service for release generation.
- Releases follow `shba007/nuxtemplate` (decided 2026-12-31): `scripts/release.mjs` uses `changelogen` for commit parsing and the changelog, and writes the version into `package.json` and the Cargo manifests and locks. It replaced the Rust `xtask` and Cocogitto. It never runs Git writes. `bun scripts/release.mjs prepare` edits release files, so it is for CI and the owner; agents rehearse it in a throwaway clone and test it with `bun test ./scripts/release.test.mjs`.
- Agents must never author or edit CHANGELOG entries. Below 1.0, breaking changes and features advance minor and everything else advances patch. `ci(release)` commits are left out. No author is looked up online. A release preparation is one reused PR, `release/update-version` into `develop`, titled `ci(release): update version`; merging it skips CI. A push to `main` publishes the version in `package.json` when it has no tag, with its CHANGELOG section as the body, and never replaces a tag.
- Owner merges the preparation PR into develop (merge or squash), then promotes develop to main using a MERGE COMMIT preserving ancestry; no special merge title is required. Merging into develop alone does not publish. See rules/RELEASING.md for validation, tokens, PR events and artifact delivery.
- Prefer Rust for new repository-owned release utilities and validation. Optional demo/visual tooling is outside this focused change.
- Shared executables live directly in `<user-home>/.rune`; Infer owns only its executable and `infer/` home. Do not modify Kit, `tools/`, plugin payloads, unrelated projects or model weights. `RUNE_HOME` remains Infer-specific.

- Topic rules live in `rules/`: releasing, the Studio contract, model download security, benchmarks, the dashboard and llama.cpp layer capture. Keep new guides there, short; there is no `docs/` folder.
- **Ask before adding new features or new dependencies/libraries.**
- Targets: Windows + Linux + macOS (Apple Silicon only; Intel Mac release builds dropped 2026-12-28). Web dashboard is served by the master; anything new needs approval first.
- Conventional commits (checked by `commitlint` in `.husky` hooks, which
  `bun install` sets up). Edition 2024, `rustfmt.toml` respected.
- Audit log goes to `logs/rune-infer.log`, without payload bodies. The worker
  writes full request and response bodies to `logs/rune-infer-requests.log`, a
  queue of ten files limited by `request_log_max_bytes` (1 GB, oldest out first;
  decided 2026-12-24). Clearing the logs in the dashboard empties both files on
  every connected worker (`DELETE /v1/management/logs`, decided 2026-12-28).
- Engine and model updates stage and check the new files beside the old ones, swap
  them, and put the old ones back on any failure. An engine set by an environment
  variable or added by hand is never changed.
- Build needs a C/C++ toolchain only if engines are built from source; FFmpeg
  must be on `PATH` for video input.
