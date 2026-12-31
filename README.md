<div align="center">

<img src="./public/logo.svg" alt="Rune Infer logo" width="80" height="80">

<h1>Rune Infer</h1>

<strong>An OpenAI-compatible inference gateway and local model server written in Rust.</strong>

[![Release](https://img.shields.io/github/v/release/shba007/rune-infer?style=flat-square)](https://github.com/shba007/rune-infer/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/shba007/rune-infer/integrate.yml?style=flat-square&label=CI)](https://github.com/shba007/rune-infer/actions/workflows/integrate.yml)
[![CD](https://img.shields.io/github/actions/workflow/status/shba007/rune-infer/deploy.yml?style=flat-square&label=CD)](https://github.com/shba007/rune-infer/actions/workflows/deploy.yml)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

[![Rust](https://img.shields.io/badge/Rust-1.98.1%2B-000000?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![Axum](https://img.shields.io/badge/Axum-HTTP-000000?style=flat-square)](https://github.com/tokio-rs/axum)
[![Svelte](https://img.shields.io/badge/Svelte-5-FF3E00?style=flat-square&logo=svelte)](https://svelte.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4-06B6D4?style=flat-square&logo=tailwindcss)](https://tailwindcss.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker)](#docker-deployment)

</div>

<p align="center">
  <img src="./public/preview/demo.gif" alt="Rune Infer dashboard: overview, models and API requests" width="800">
</p>

The master routes requests to cloud providers and registered workers and serves the web dashboard. Workers load local models on demand and manage engines, memory budgets, and idle unloading. Use the master web dashboard, or a container worker's own, to manage workers, or embed the worker in a Rust application.

### Features

- **Inference API**: for chat, embeddings, audio, and images, with typed specialist operations at `/v1/inference`.
- **Managed local engines**: with on-demand loading, memory budgets, idle unloading, and configurable fallback order.
- **Cloud routing**: for OpenAI, Anthropic, Google Gemini, OpenRouter, and custom endpoints with rate limits and retries.
- **Master web dashboard**: served at `/` and `/dashboard` with a live monitor of generation speed, CPU, memory, GPU, disk and network, plus request inspection, workers, engine and model management with their files on disk, and logs.
- **Multi-master registration & warm-preserving placement**: letting one worker connect to multiple masters with per-master advertise URLs and locality hints while avoiding unnecessary evictions across workers.
- **JSON configuration**: with schema validation and environment variable interpolation.

---

## Quick Start

### 1. Install

#### Worker

On a computer with a screen, install the desktop app from the
[latest release](https://github.com/shba007/rune-infer/releases/latest):
`rune-infer-desktop-windows-x64-setup.exe`, the Linux AppImage or the macOS app
(Apple Silicon). It runs in the tray, and updates itself. Only the Windows app has
been tried on a real computer.

On a server, run the container: `ghcr.io/shba007/rune-infer-worker`.

To connect a worker to a master, enter the master's address and worker key in the
app under Overview, or set `RUNE_MASTER_URL` and `RUNE_WORKER_KEY` for the
container. The worker opens the connection itself, so it works behind a router.
Video input needs FFmpeg on `PATH`.

#### Master

The master runs from its container image: `ghcr.io/shba007/rune-infer-master`. See
[apps/master/docker-compose.prod.yml](apps/master/docker-compose.prod.yml).

#### Build from source

The worker needs only Rust. The master is a Nuxt app and needs Bun 1.4.5 or newer and Node.js 24.

```sh
cargo build --release --locked --bin rune-infer-worker
bun install && bun run --cwd apps/master build
```

### 2. Start the worker and master

From a checkout, `bash scripts/dev.sh` builds both, connects them and prints the
address. To run them yourself, start the worker in one terminal:

```sh
rune-infer-worker serve
```

and the built master in another, with `RUNE_API_KEY` and `RUNE_MASTER_KEY` set to two different keys you choose:

```sh
node apps/master/.output/server/index.mjs
```

The worker listens on loopback port 8080. The master listens on port 4202 and
serves its web dashboard at `http://127.0.0.1:4202/`. It reads
`config/server.json` and `config/catalog.json` in `RUNE_MASTER_HOME`, or in the
current folder. Run the worker with `setup` to initialize its configuration. To
change an address, set `RUNE_MASTER_HOST`, `RUNE_MASTER_PORT`, `RUNE_WORKER_HOST`
or `RUNE_WORKER_PORT`. Behind a reverse proxy, set `RUNE_CLIENT_IP_HEADER` to the
header in which it names the visitor, such as `X-Forwarded-For`, so that failed
sign-ins are counted per visitor.

Configure cloud providers in the master's `catalog.json`. To register a worker,
give both processes the same `RUNE_WORKER_KEY`. Set `RUNE_MASTER_URL` and
`RUNE_WORKER_URL` in the worker environment to the reachable origins. To attach
one worker to multiple masters (e.g., a local master and a remote master), set
comma-separated values in `RUNE_MASTER_URL`, `RUNE_WORKER_URL`, and `RUNE_LOCALITY`,
or configure `"masters"` in `<home>/config/config.json` / `RUNE_MASTERS` JSON:

```json
{
  "masters": [
    { "master": "http://local-master:8080", "worker_url": "http://local-worker:8080", "locality": "local" },
    { "master": "https://remote-master.example.com", "worker_url": "https://worker.example.com", "locality": "vpn" }
  ]
}
```

Masters prefer keeping models warm across workers rather than evicting another
model on an already-occupied worker (avoiding eviction first, then fewest active
requests, warm/loading affinity, least-occupied capacity spread, stalest eviction
victim, and locality). Sign in to the web dashboard using `RUNE_MASTER_KEY`
to inspect workers, install, update and uninstall engines and models, load and unload
models, browse their files, and follow or clear the logs.

---

## Works out of the box with

Start the Rune Infer master with a registered worker and an installed chat model. These recipes use the API key (`RUNE_API_KEY`) and the example model ID `qwen3.5-4b-q4-k-m`. To use another model, copy its ID from `GET /v1/models`.

### Claude Code

Connect Rune Infer to Open WebUI using the recipe below. Open WebUI bridges Claude Code's Anthropic Messages requests to Rune Infer's Chat Completions API. In `~/.claude/settings.json`, use an **Open WebUI API key** for the bridge and then start `claude`. [Open WebUI's Claude Code setup](https://docs.openwebui.com/reference/api-endpoints/#anthropic-messages-api)

```json
{
  "model": "qwen3.5-4b-q4-k-m",
  "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:3000/api",
          "ANTHROPIC_AUTH_TOKEN": "<Open WebUI API key>", "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen3.5-4b-q4-k-m"}
}
```

### Open WebUI

Use a URL that the Open WebUI server can reach. The loopback URL below assumes Open WebUI and the master share a network namespace. [Open WebUI connection settings](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/)

```text
Admin Settings → Connections → OpenAI API → Add Connection
URL: http://127.0.0.1:4202/v1
API Key: <Rune Infer API key>
Save the connection.
Select qwen3.5-4b-q4-k-m in Chat.
```

### Cursor

Cursor sends custom-model requests through its servers. Replace `infer.example.com` with your master's authenticated public HTTPS endpoint that supports streaming. [Cursor's endpoint requirements](https://forum.cursor.com/t/using-local-model-with-cursor/149366/3)

```text
Cursor Settings → Models
Use OpenAI API Key: On · Key: <Rune Infer API key>
Override OpenAI Base URL: On · URL: https://infer.example.com/v1
Add Model: qwen3.5-4b-q4-k-m
Select qwen3.5-4b-q4-k-m in Chat.
```

### Continue

Save as `~/.continue/config.yaml` and set `RUNE_API_KEY` in `~/.continue/.env`. [Continue's OpenAI-compatible setup](https://docs.continue.dev/customize/model-providers/top-level/openai), [Continue's local secrets](https://docs.continue.dev/faqs#managing-local-secrets-and-environment-variables)

```yaml
name: Rune Infer
version: 1.0.0
schema: v1
models:
  - {name: Rune Infer, provider: openai, model: qwen3.5-4b-q4-k-m, apiBase: 'http://127.0.0.1:4202/v1', apiKey: '${{ secrets.RUNE_API_KEY }}'}
```

---

## Configuration

Rune Infer loads two schema 3 files from the selected role's config directory.

- `server.json` holds server settings and runtime limits. The worker also uses it for install locations and resource budgets.
- `catalog.json` holds models. Workers load local entries and their context windows. Masters load cloud entries and discover local models through worker registration.

Use `{{ENV_VAR}}` for secrets and other values supplied by the environment. Model entries reject unknown fields. Installation uses the separate v2 model and engine registries.

### Environment Variables

| Variable | Description | Default |
|---|---|---|
| `RUNE_HOME` | Infer-specific home for `config/server.json`, `config/catalog.json`, `logs/`, `bin/`, and `.env` | `~/.rune/infer`; set value wins over local development config |
| `RUNE_MASTER_HOST`, `RUNE_MASTER_PORT` | Address the master listens on. `--host` and `--port` win over these, and these win over `server.json` | `127.0.0.1`, `4202` for a new setup |
| `RUNE_WORKER_HOST`, `RUNE_WORKER_PORT` | Address the worker listens on, with the same order. In Docker, where its own pages are published | `127.0.0.1`, `8080` for a new setup |
| `RUNE_API_KEY` | Key outside clients send to Rune Infer (used if `server.api_key` is null) | — |
| `RUNE_MASTER_KEY` | Key for the master's dashboard, `/v1/workers` and `/v1/telemetry`. Required by a master, and different from the other keys | — |
| `RUNE_WORKER_KEY` | Key between a master and its workers: registration and the master's calls. A worker that has it takes it instead of `RUNE_API_KEY` | — |
| `RUNE_MASTER_URL` | Master origin (or comma-separated list) for worker push registration | — |
| `RUNE_WORKER_URL` | Reachable worker origin (or comma-separated per master) advertised during registration. Leave unset to have the worker connect to the master | — |
| `RUNE_WORKER_NAME` | Name of a worker that connects to the master | Computer name |
| `RUNE_MASTERS` | JSON array of `{master, worker_url, registration_key, locality}` overrides | — |
| `RUNE_LOCALITY` | Worker locality hint (`local`, `lan`, or `vpn`, optionally comma-separated) | Auto-detected |
| `LLAMA_SERVER_PATH` | Path to upstream `llama-server` binary override | `<home>/bin/llama-server` |
| `SD_SERVER_PATH` | Path to `sd-server` binary override | `<home>/bin/sd-server` |
| `CRISPASR_PATH` | Path to `crispasr` binary override | `<home>/bin/crispasr` |
| `NEMO_SPEECH_PATH` | Path to `nemo-speech` binary override | `<home>/bin/nemo-speech` |
| `AUDIO8_PATH` | Path to `audio-cpp` binary override | `<home>/bin/audio-cpp` |
| `S3_ENDPOINT` / `RUSTFS_ENDPOINT` | Endpoint for S3-compatible object storage | `http://127.0.0.1:9000` |
| `S3_ACCESS_KEY` / `AWS_ACCESS_KEY_ID` | Access key for S3 bucket requests | — |
| `S3_SECRET_KEY` / `AWS_SECRET_ACCESS_KEY` | Secret key for S3 bucket requests | — |
| `S3_REGION` / `AWS_REGION` | S3 signing region | `us-east-1` |

---

## API Endpoints

[Try the Postman collection](postman/documents/WORKSPACE-README.md) for working examples of vision chat, BEN3 matting, TRELLIS.2 mesh generation and MiniMax H3 with the Sakura encoder.

All endpoints except `/health` require authentication when `server.api_key` or `RUNE_API_KEY` is configured (`Authorization: Bearer <token>` or `x-api-key: <token>`).

| Route | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status (`{"status":"ok"}`). Returns 503 if runtime is unready or out of memory. Unauthenticated. |
| `/v1/capabilities` | `GET` | Discover execution constraints and operation schemas for text embeddings, reranking, and image captions. |
| `/v1/models` | `GET` | List configured models with capability flags and MTP draft headers (`x-mtp-available`). |
| `/v1/models/{model}` | `GET` | Retrieve metadata and capabilities for a specific model ID. |
| `/v1/workers` | `GET` | List registered workers and their model IDs on the master. Needs `RUNE_MASTER_KEY`. |
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat completion. Supports SSE streaming (`stream: true`), multimodal inputs, tools, and JSON schema. |
| `/v1/embeddings` | `POST` | Text embeddings generation (supported by native `encoder` or remote providers). |
| `/v1/moderations` | `POST` | Content safety moderation checks. |
| `/v1/nlu/intents` | `POST` | Zero-shot intent and entity classification. |
| `/v1/ocr` | `POST` | Document and image optical character recognition. |
| `/v1/inference` | `POST` | Typed specialist inference, including image analysis, restoration, video, meshes, intents, and speech-to-speech. |
| `/v1/audio/transcriptions` | `POST` | Audio transcription (Whisper, CrispASR, NeMo-Speech), including speaker labels with `response_format=diarized_json`. |
| `/v1/audio/translations` | `POST` | Audio translation. |
| `/v1/audio/speech` | `POST` | Text-to-speech synthesis (Audio8 / audio-cpp). |
| `/v1/audio/speech-to-speech` | `POST` | Speech-to-speech translation pipeline. |
| `/v1/videos/generations` | `POST` | Video from text, or from a picture sent as `image`, with an optional last frame in `end_image` (`sd-server`). |
| `/v1/images/generations` | `POST` | Text-to-image generation (`sd-server`). |
| `/v1/images/edits` | `POST` | Image editing and prompt-guided variations. |
| `/v1/images/detections` | `POST` | Object detection. |
| `/v1/images/upscales`<br>`/v1/images/restorations` | `POST` | Super-resolution upscaling and restoration. |

`GET /v1/capabilities` returns `operations.endpoints`. A master combines what its workers
report and leaves out a worker that does not answer in time. Each entry has a method,
path, request and response JSON Schemas, and eligible configured `model_ids`.
When an eligible model exists, `request_example` supplies a body for the route.
Eligibility describes the configuration. Inference checks model installation and
resource availability when the client sends the request.

For captions, send a caption prompt and an `image_url` part in a user message
to `POST /v1/chat/completions`, then read `choices[0].message.content`. Express
the caption length in the prompt, such as “Describe this image in one sentence.”

For speaker-labelled transcription, upload `file` to `/v1/audio/transcriptions`
with `response_format=diarized_json` and use the ASR model ID in `model`. Use
`diarization_model` to select a separate speaker model, or let Infer choose a
configured one. The response includes a transcript and speaker segments with
start and end times. For image variations, send the source image and a prompt
requesting a subtle variation to `/v1/images/edits`.

For specialist inference, use the request fields from the dedicated route and
add `type`. For example, send `{"type":"image_classification","model":"<model-id>","image":"<image-url-or-data-uri>"}`
to `POST /v1/inference`. For speech-to-speech uploads, set `type=speech_to_speech`
in the query and send the existing multipart form. Read the result in the
dedicated route's format, including raw WAV, OBJ, and GLB when applicable.
`GET /v1/capabilities` lists the supported task names under `operations.specialist_inference`.
The typed requests and dedicated routes share validation, model selection, and provenance.

### Multimodal & Media Ingestion

Rune Infer accepts media inputs in messages through:
- **HTTP / HTTPS URLs**: Fetched automatically with streaming chunk buffering.
- **S3 / RustFS / MinIO / R2**: `s3://bucket/key` paths or S3 endpoints signed on-the-fly via HMAC-SHA256 SigV4.
- **Base64 Data URIs**: `data:image/png;base64,...` or `data:video/mp4;base64,...`.
- **Local File Paths**: Direct paths to image files or video containers (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`). Video frames are sampled via FFmpeg.

---

## Programmatic API

Rune Infer can be embedded directly into Rust services.

### Embedding the HTTP servers

Use `worker::serve_embedded` with a local catalog and its two configuration
paths. It accepts a bound TCP listener and a shutdown future.

---

## Docker Deployment

The master and the worker have their own env and Compose files, so each can run on its own
computer. They share only `RUNE_WORKER_KEY` and the master's address.

| Folder | Env example | Local build | Production |
|---|---|---|---|
| `apps/master` | [.env.example](apps/master/.env.example) | [docker-compose.yml](apps/master/docker-compose.yml) | [docker-compose.prod.yml](apps/master/docker-compose.prod.yml) |
| `apps/worker` | [.env.example](apps/worker/.env.example) | [docker-compose.yml](apps/worker/docker-compose.yml) | [docker-compose.prod.yml](apps/worker/docker-compose.prod.yml) |

In each folder you use, copy `.env.example` to `.env`. Set `RUNE_API_KEY` and `RUNE_MASTER_KEY` for the master, and
the same `RUNE_WORKER_KEY` for both, all different. Neither role starts without its keys.

```sh
openssl rand -hex 32
```

### Local build

```sh
(cd apps/master && docker compose up --build -d --wait)
(cd apps/worker && docker compose up --build -d --wait)
curl -fsS http://127.0.0.1:4202/health
(cd apps/worker && docker compose exec worker rune-infer-worker download)
```

The last command lists installable models. Run it again with a model ID to install that model.
Clients use `RUNE_API_KEY` at `http://127.0.0.1:4202/v1`; sign in to the master's dashboard with `RUNE_MASTER_KEY`. The worker has its own pages for
its engines, models and logs at `http://127.0.0.1:4204`; sign in with `RUNE_WORKER_KEY`.

`RUNE_MASTER_URL` in the worker's `.env` is the master's address as the worker reaches it. The
worker connects out to it, so it works behind a router. Set `RUNE_WORKER_URL` only when the
master should call the worker, and publish that address with `RUNE_WORKER_HOST`.
The `RUNE_*_MOUNT` values accept a volume name or a host path.

For an NVIDIA GPU, name the [CUDA](apps/worker/docker-compose.cuda.yml) or
[Vulkan](apps/worker/docker-compose.vulkan.yml) override in the worker's `COMPOSE_FILE`. CUDA also
needs `RUNE_CUDA_LIB_MOUNT`, the Linux CUDA library directory. The
[FFmpeg override](apps/worker/docker-compose.ffmpeg.yml) takes `RUNE_FFMPEG_MOUNT`, a Linux
FFmpeg executable for media workflows.

### Production

Put production values in `.env.prod` in the same folders. The master runs as a Docker Swarm stack
with the released [GHCR images](https://github.com/shba007/rune-infer/releases). Swarm does not read
env files, so export them first.

```sh
cd apps/master
docker swarm init
set -a; . ./.env.prod; set +a
docker stack deploy -c docker-compose.prod.yml rune-infer
```

The stack publishes no host port. Attach your reverse proxy, with WebSocket support, to the
`rune-infer_front-tier` network and route it to `master` on `RUNE_MASTER_PORT`.

On each worker computer, set `RUNE_MASTER_URL` to the proxy's address and start the worker. Plain
Compose is used here because Swarm cannot give a container the GPU.

```sh
cd apps/worker
docker compose --env-file .env.prod -p rune-infer -f docker-compose.prod.yml up -d --wait
# With an NVIDIA GPU, add: -f docker-compose.cuda.yml
```

### Several masters

A worker can register with more than one master, for example one on the same network and one
behind HTTPS. Each master routes on its own and must be able to reach the worker at the address
listed for it. Give the worker comma-separated values in the same order:

```dotenv
RUNE_MASTER_URLS=http://192.168.1.10:4202,https://infer.example.com
RUNE_WORKER_URL=http://192.168.1.11:8080,http://100.90.0.11:8080
RUNE_WORKER_KEY=<key of the first master>,<key of the second master>
```

- Use a separate random API key and worker key for every master. Generate each one with
  `openssl rand -hex 32`, and keep them out of Git. A worker whose `RUNE_WORKER_KEY` is a list
  also needs `RUNE_API_KEY`: that is the key the masters call it with.
- Use origins without `/v1`. HTTP sends the keys in clear text, so use it only on a trusted
  private network or VPN.
- Check `GET /v1/workers` on each master with that master's `RUNE_MASTER_KEY`. Then send a chat request to
  each one, because registration alone does not prove that the master can reach the worker.

### Fallback and private devices

Ask the master for other models in order if the first cannot answer, and keep a request on your own hardware:

```bash
curl http://127.0.0.1:4202/v1/chat/completions \
  -H "Authorization: Bearer $RUNE_API_KEY" -H "x-rune-sensitive: 1" \
  -d '{"model":"first-model","fallback_models":["second-model"],"messages":[{"role":"user","content":"Hi"}]}'
```

A sensitive request only reaches workers listed in the master's `server.private_workers` or `RUNE_PRIVATE_WORKERS`, for example `http://worker:8080`. The address must match the worker's `RUNE_WORKER_URL`. The exact rules are in the [Studio contract](rules/STUDIO-CONTRACT.md#placement-fallback-and-sensitive-requests).

---

## Logging & Auditing

Rune Infer writes three outputs:
- **Console (`stdout`)**: Real-time diagnostic traces.
- **Audit Log (`<home>/logs/rune-infer.log`)**: Compact, structured audit trail containing HTTP status, latency, media count, and token usage. Request and response bodies are left out.
- **Request log (`<home>/logs/rune-infer-requests.log`, worker only)**: Every request and response with its full body, so prompts and replies are readable to anyone who can open the file. Authentication headers and query strings are left out. It holds at most 1 GB in ten files: the newest entries are in `rune-infer-requests.log`, older ones in `.1` to `.9`, and the oldest file is deleted first. **Clear** on the dashboard's Logs page empties this log and the audit log on every connected worker.

```text
2026-10-16T08:29:38.272845Z  INFO rune_infer: Starting Rune Infer v0.4.0...
2026-10-16T08:29:38.273508Z  INFO rune_infer: Server listening on 0.0.0.0:8080
2026-10-16T08:36:36.481767Z  INFO audit: Request completed event="completed" status=200 model=qwen3.8-27b latency_ms=1240 prompt_tokens=42 completion_tokens=18 generation_ms=980
```

---

## Goals & Architecture

See the [system design](system-design.excalidraw) for the request flow, project goals, and feature checklist.

**Current goal.** Infer is the only part of Rune, a local, Jarvis-like AI harness, that runs a model or an engine, including specialist operations such as OCR, detection, generation and speech. It is to publish a schema for each operation and to decide where a named model runs: on this device, then on the user's PC, then in the cloud. Rune Studio always talks to an embedded Infer, so Infer is also to run on weak devices as a forwarder.

**Not goals.** An agent or tool loop, choosing which model a step uses (the caller names it), running MCP servers, storing memory, and model families that do not serve the harness. A non-goal is not a removal order: existing code outside these goals stays until the owner explicitly approves removing it.

### Request flow

```text
Client → Master API ─┬→ Registered worker → Local engine → Model
                     └→ Cloud adapter → Provider
```

See [AGENTS.md](AGENTS.md) for architectural guidelines, design philosophy, and engine details.

---

## Benchmarks & VRAM Protection

<details>
<summary>Gateway overhead and model residency results</summary>

### 1. Gateway Overhead (Rust Routing & Pre-flight Budgeting)

Micro-benchmarked using [Divan](https://github.com/nvzqz/divan) on `POST /v1/chat/completions` in memory (zero TCP/socket jitter, 100 samples per benchmark):

| Benchmark Operation | Fastest | Median | Mean | What It Measures |
|:---|:---:|:---:|:---:|:---|
| **`router_chat_request_in_memory`** | **5.49 µs** | **5.79 µs** | **8.72 µs** | Full Axum HTTP routing, auth check, JSON parsing & dispatch |
| **`vram_preflight_budget_calculation`** | **4.99 µs** | **5.09 µs** | **436.3 µs** | Pre-flight layer offload, headroom & dynamic context calculation |
| **`kv_cache_bytes_estimation`** | **1.09 µs** | **1.19 µs** | **1.43 µs** | Quantization scaling and KV cache footprint per token |
| **`model_registry_find_lookup`** | **3.63 ns** | **7.08 ns** | **7.00 ns** | Zero-allocation catalog model lookup by ID |
| **`model_layer_estimation`** | **0.91 ns** | **0.96 ns** | **1.09 ns** | Layer count resolution heuristic |

> **Key Result:** Rune Infer adds only **~0.012 ms (~12 µs)** of gateway overhead on top of raw engine inference—beating our `< 1.8 ms` target by over **150×**.

### 2. VRAM Protection & OOM Crash Prevention Test

Tested with **`qwen3.8-27b`** (~13.8 GiB) and **`ternary-bonsai-2-27b-pq2-0`** (~8.5 GiB) under a **16 GiB VRAM ceiling**:

| Runner / Gateway Architecture | Concurrent / Sequential Heavy Requests | Combined VRAM Attempted | Host Outcome |
|:---|:---|:---:|:---|
| **Standard Unmanaged Runners**<br>*(e.g. raw scripts, concurrent engine instances)* | Attempts to allocate both models into GPU memory simultaneously | **~22.3 GiB**<br>*(exceeds 16 GiB ceiling)* | ❌ **OOM Crash**<br>`CUDA error: out of memory`<br>`SIGABRT` |
| **Rune Infer**<br>*(Host-Safe VRAM Budgeting + LRU Swapping)* | Enforces `max_loaded_models = 1`, intercepts memory pressure, drains in-flight requests, LRU-evicts idle models, and swaps gracefully | **Bounded ≤ 16 GiB** | ✅ **Zero Host Crashes**<br>Smooth request completion |

</details>

---

## Development

<details>
<summary><strong>Local Development & Contribution Guide</strong></summary>

### Workspace Layout

```text
rune-infer/
├── config/                # Default server.json and catalog.json
├── crates/worker-server/  # The container's entry point: `serve` and `download`
├── crates/rune-infer/src/ # The worker as a library; Studio uses it too
│   ├── lib.rs             # Library exports
│   ├── api.rs, api/       # Router, auth, handlers (chat, audio, images, etc.)
│   ├── config.rs          # Registry schema, validation, env interpolation, budgets
│   ├── detect.rs          # GGUF binary header parser and architecture classification
│   ├── home.rs            # Workspace and RUNE_HOME path resolution
│   ├── media.rs           # Image/video decoding, S3 signing, FFmpeg frame extraction
│   ├── schema.rs          # Schema 3 types and per-engine extra key validation
│   ├── server.rs          # Server binding, Axum runner, and idle model reaper
│   ├── setup.rs           # Hardware detection and worker setup
│   ├── types.rs           # OpenAI/Anthropic wire types and schema definitions
│   ├── inference/         # Subprocess lifecycle, LRU cache, VRAM tracking, engines/
├── apps/master/           # Master: gateway, cloud adapters and dashboard (Nuxt)
├── packages/ui/           # Dashboard pages and generated API types
├── tests/gateway/         # Outside tests for the master
├── .husky/                # Secret scan, formatting and commit message hooks
└── scripts/release.mjs    # Version bump, changelog and latest.json for CI
```

### Common Developer Commands

```bash
# Check code without building
cargo check

# Run all unit and integration tests
cargo test

# Check, build and test the master (needs Bun and Node.js)
bun install && bun run check && bun run lint && bun test ./packages/ui/test ./apps/master/test
bun run --cwd apps/master build
bun test --parallel ./tests/gateway

# Run Clippy lints strictly (matches CI)
cargo clippy --all-targets -- -D warnings

# Format code with Rust Edition 2024
cargo fmt --all

# Build and smoke-test the Docker master and worker
bash scripts/smoke-docker.sh

# Check the release script
bun test ./scripts/release.test.mjs
```

### Git Hooks & Secret Scanning

`bun install` sets up the `.husky` hooks, which enforce:
1. **Commit Message Format**: Checked by `commitlint` against Conventional Commits.
2. **Secret Scanning**: Executed before commit using `betterleaks`. Secrets must never be committed; use `{{VAR}}` references backed by `.env`.
3. **Clippy & rustfmt**: Automatically formatted and verified on staged Rust files.

</details>

---

## License

Published under the [MIT license](LICENSE).

<a href="https://github.com/shba007/rune-infer/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=shba007/rune-infer" alt="Contributors">
</a>
