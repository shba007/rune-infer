<div align="center">

<p align="center">
  <img src="./public/logo.svg" alt="Rune Infer ASCII logo" width="180" height="120">
</p>

# Rune Infer

**An OpenAI-compatible inference gateway and local model server written in Rust.**

[![Rust CI](https://github.com/shba007/rune-infer/actions/workflows/integrate.yml/badge.svg)](https://github.com/shba007/rune-infer/actions/workflows/integrate.yml)
[![GitHub Release](https://img.shields.io/github/v/release/shba007/rune-infer?color=blue)](https://github.com/shba007/rune-infer/releases)
[![Rust Edition](https://img.shields.io/badge/Rust-2024%20(1.98.1%2B)-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/shba007/rune-infer/blob/main/LICENSE)
[![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macos%20%7C%20windows-lightgrey.svg)](https://github.com/shba007/rune-infer/releases/latest)

<br>

<p align="center">
  <img src="./public/demo.gif" alt="Rune Infer Terminal Screencast - Live Dashboard, Lazy Loading, and VRAM Swapping" width="850">
</p>

</div>

The master routes requests to cloud providers and registered workers while serving an embedded web dashboard. Workers load local models on demand and manage engines, memory budgets, and idle unloading. Use the master web dashboard to manage workers, or embed either role in a Rust application.

## Goal

See the [system design](system-design.excalidraw) for the request flow, project goals, and feature checklist.

**Current goal.** Infer is the only part of Rune, a local, Jarvis-like AI harness, that runs a model or an engine, including specialist operations such as OCR, detection, generation and speech. It is to publish a schema for each operation and to decide where a named model runs: on this device, then on the user's PC, then in the cloud. Rune Studio always talks to an embedded Infer, so Infer is also to run on weak devices as a forwarder.

**Not goals.** An agent or tool loop, choosing which model a step uses (the caller names it), running MCP servers, storing memory, and model families that do not serve the harness. A non-goal is not a removal order: existing code outside these goals stays until the owner explicitly approves removing it.

### Features

- **Inference API** for chat, embeddings, audio, and images, with typed specialist operations at `/v1/inference`.
- **Managed local engines** with on-demand loading, memory budgets, idle unloading, and configurable fallback order.
- **Cloud routing** for OpenAI, Anthropic, Google Gemini, OpenRouter, and custom endpoints with rate limits and retries.
- **Master web dashboard** served at `/` and `/dashboard` with a live monitor of generation speed, CPU, memory, GPU, disk and network, plus request inspection, model and engine management, storage, workers and logs.
- **Multi-master registration & warm-preserving placement** letting one worker connect to multiple masters with per-master advertise URLs and locality hints while avoiding unnecessary evictions across workers.
- **JSON configuration** with schema validation and environment variable interpolation.

---

## Architecture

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

## Installation

### Prebuilt Binaries

Prebuilt binaries are available for Linux (x64, arm64), macOS (Apple Silicon, Intel), and Windows (x64, arm64).

**Linux & macOS:**

```bash
curl -fsSL https://raw.githubusercontent.com/shba007/rune-infer/main/install.sh | sh
```

**Windows (PowerShell 5.1+ / 7+):**

```powershell
irm https://raw.githubusercontent.com/shba007/rune-infer/main/install.ps1 | iex
```

The installers prompt for `[1] both`, `[2] master`, or `[3] worker`. Use
`RUNE_INSTALL_ROLE=both|master|worker` for unattended installation. For the
`worker` role, place a `config.json` file next to `server.json` (`<home>/config/config.json`)
containing `{"master": "https://master.example.com", "model": "<model-id>"}`
(supporting chat and embedding models), then run `rune-infer-worker worker-setup`
and `rune-infer-worker worker-start` (`worker-stop` pauses). The selected
binaries go in `~/.rune` beside Kit after checksum verification. Workers use
native runtime prerequisites for inference and media decoding.
See [installation](docs/INSTALLATION.md).

### Build from source

Master builds use Bun 1.4.5 and Node.js 24 to compile the embedded dashboard automatically. Worker-only builds need neither.

```sh
cargo build --release --locked --bin rune-infer-worker
cargo build --release --locked --no-default-features --features master --bin rune-infer-master
```

### Self-update

```sh
rune-infer-worker self-update --check
rune-infer-worker self-update
```

The updater verifies the release checksum and executable version before replacing the worker binary. It preserves configuration and models. `--check` verifies the archive without installing it. Use `--version <release>` to select a release, then restart the worker after updating. See [installation](docs/INSTALLATION.md).

## Quick Start

In separate terminals, run:

```sh
rune-infer-worker serve
rune-infer-master serve
```

The worker listens on loopback port 8080. The master listens on port 8081 and
serves its web dashboard at `http://127.0.0.1:8081/` (`/dashboard`). The native
installer also provides `rune-infer serve`, and `cargo serve` starts the
master from a source checkout. Run either binary with `setup` to initialize its
configuration or `--config` to select an existing configuration.

Configure cloud providers in the master's `catalog.json`. To register a worker,
give both processes the same `RUNE_REGISTRATION_KEY`. Set `RUNE_MASTER_URL` and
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
victim, and locality). Sign in to the web dashboard using the master `RUNE_API_KEY`
to inspect workers, install/load/unload models, manage engines, browse storage, and
follow live logs.

## Docker Compose

Deploy both roles from GitHub Container Registry on Linux amd64 or arm64. Save
this as `compose.yaml`. The master listens on host port 8081, and the worker
registers over the private Compose network. [Release tags](https://github.com/shba007/rune-infer/releases)

```yaml
services:
  master:
    image: ghcr.io/shba007/rune-infer-master:${RUNE_VERSION:-v0.23.0}
    restart: unless-stopped
    ports: ["127.0.0.1:${RUNE_MASTER_PUBLISH_PORT:-8081}:8080"]
    environment:
      RUNE_API_KEY: ${RUNE_MASTER_API_KEY:?Set RUNE_MASTER_API_KEY}
      RUNE_REGISTRATION_KEY: ${RUNE_REGISTRATION_KEY:?Set RUNE_REGISTRATION_KEY}
  worker:
    image: ghcr.io/shba007/rune-infer-worker:${RUNE_VERSION:-v0.23.0}
    restart: unless-stopped
    depends_on:
      master:
        condition: service_healthy
    environment:
      RUNE_API_KEY: ${RUNE_WORKER_API_KEY:?Set RUNE_WORKER_API_KEY}
      RUNE_REGISTRATION_KEY: ${RUNE_REGISTRATION_KEY:?Set RUNE_REGISTRATION_KEY}
      RUNE_MASTER_URL: http://master:8080
      RUNE_WORKER_URL: http://worker:8080
    volumes: ["worker-config:/app/config", "worker-engines:/app/bin", "worker-models:/app/models"]
volumes:
  worker-config:
  worker-engines:
  worker-models:
```

Set `RUNE_MASTER_API_KEY`, `RUNE_WORKER_API_KEY`, and `RUNE_REGISTRATION_KEY`
to three distinct secrets in your shell or a local `.env` file. Set `RUNE_VERSION`
to select another published release for both images. If port 8081 is in use,
set `RUNE_MASTER_PUBLISH_PORT` and use that port in the client URL and health check.

```sh
docker compose up -d --wait
curl -fsS http://127.0.0.1:8081/health
docker compose exec worker rune-infer-worker download
```

The last command lists installable models. Run it again with a model ID to
install that model. Clients use the master API key at `http://127.0.0.1:8081/v1`.
Use `docker compose logs -f` to follow both services.

For source builds and existing data mounts, use the repository's
[Compose file](docker-compose.yml) with `docker compose up --build -d --wait`.
Add the [NVIDIA GPU override](docker-compose.cuda.yml) with the host's NVIDIA
container runtime and `RUNE_CUDA_LIB_MOUNT` set to the Linux CUDA library
directory. Add the [FFmpeg override](docker-compose.ffmpeg.yml) with
`RUNE_FFMPEG_MOUNT` set to a Linux FFmpeg executable for media workflows.

### Two masters and two workers

Use the [per-host Compose files](deploy/netbird/) with the official GHCR images.
Workers register with each master and advertise the address that master can call back.
Each master routes requests independently. Neither master needs to proxy through the other.

```text
Local clients -> Master A :8081  -- Compose DNS --> Worker A (GPU, same PC)
                      |                              ^
                      +-- Ethernet --> Worker B      | NetBird
                                           ^         |
                                           | NetBird |
Open WebUI ----> infer-kernel-master -------+---------+
```

Run from `deploy/netbird`. Copy the example for each host to its own private
`.env`. Use distinct random API keys for all four services. Generate one secret
at a time with `openssl rand -hex 32`. Share only the registration keys with
the workers. Never put real keys in Compose files or Git.

| Host | Environment | Compose command |
| --- | --- | --- |
| A, local master and GPU worker | [a.env.example](deploy/netbird/a.env.example) | `docker compose -p rune-a -f master.yml -f worker.yml -f gpu.yml up -d --wait` |
| B, LAN worker | [b.env.example](deploy/netbird/b.env.example) | `docker compose -p rune-b -f worker.yml -f lan.yml up -d --wait` |
| C, remote master | [c.env.example](deploy/netbird/c.env.example) | `docker compose -p rune-c -f master.yml up -d --wait` |

- Set A's `MASTER_IP` and B's `LAN_MASTER_IP` to the same Ethernet IPv4.
  Set B's `LAN_WORKER_IP` to its Ethernet address. Allow B to reach A on
  TCP 8081 and A to reach B on TCP 8082. Use HTTP only on a trusted private link.
- Set each worker's `WORKER_NETBIRD_IP` to its own NetBird address.
  `WORKER_NETBIRD_PORT` defaults to 8082. Use 18081 if Windows reserves 8082.
  Allow C to reach each worker on that port. For an existing deployment keep
  the actual published callback port, such as 8080.
- Set `REMOTE_MASTER_IP` to C's NetBird IPv4 or override it with
  `REMOTE_MASTER_URL=https://infer.example.com` for an HTTPS reverse proxy.
  Worker registration uses the origin without `/v1`. Route the proxy to master port 8080.
- On both workers set `LOCAL_REGISTRATION_KEY` to A's `MASTER_REGISTRATION_KEY`
  and `REMOTE_REGISTRATION_KEY` to C's. In Dokploy, pair comma-separated
  `RUNE_MASTER_URLS`, `RUNE_WORKER_URL` and `RUNE_REGISTRATION_KEY` in the
  same order. For B the first pair is `http://10.10.10.1:8081` and
  `http://10.10.10.2:8080` when reusing port 8080. The second pair is
  the remote HTTPS origin and B's NetBird callback.
- For A's existing CUDA engines and read-only weights, run
  `pwsh ./prepare-gpu.ps1` first. See [GPU prerequisites](deploy/netbird/README.md#host-a-gpu-reuse).
  Omit `-f gpu.yml` for a fresh CPU worker. Append `-f loopback.yml` before
  `up` when Ethernet is disconnected. B cannot register with A in that mode.
- In Open WebUI set `OPENAI_API_BASE_URLS=https://infer.example.com/v1`
  and `OPENAI_API_KEYS` to C's **client API key**. Use the actual HTTPS origin.
  With Dokploy, route the WebUI domain to container port 8080 and omit host
  port 3000. Existing installations may retain provider settings in Admin Settings.
- Check `GET /v1/workers` and `GET /v1/models` on both masters with
  `Authorization: Bearer <that master's API key>`. Expect two worker addresses
  after registration. Verify callbacks with a chat request to each master.


### Fallback and private devices

Ask the master for other models in order if the first cannot answer, and keep a request on your own hardware:

```bash
curl http://127.0.0.1:8081/v1/chat/completions \
  -H "Authorization: Bearer $RUNE_API_KEY" -H "x-rune-sensitive: 1" \
  -d '{"model":"first-model","fallback_models":["second-model"],"messages":[{"role":"user","content":"Hi"}]}'
```

A sensitive request only reaches workers listed in the master's `server.private_workers` or `RUNE_PRIVATE_WORKERS`, for example `http://worker:8080` (`MASTER_PRIVATE_WORKERS` in the `deploy/netbird` files). The exact rules are in the [Studio contract](docs/STUDIO-CONTRACT.md#placement-fallback-and-sensitive-requests).

## Works out of the box with

Start the Rune Infer master with a registered worker and an installed chat model. These recipes use the master API key (`RUNE_API_KEY`) and the example model ID `qwen3.5-4b-q4-k-m`. To use another model, copy its ID from `GET /v1/models`.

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
URL: http://127.0.0.1:8081/v1
API Key: <Rune Infer master API key>
Save the connection.
Select qwen3.5-4b-q4-k-m in Chat.
```

### Cursor

Cursor sends custom-model requests through its servers. Replace `infer.example.com` with your master's authenticated public HTTPS endpoint that supports streaming. [Cursor's endpoint requirements](https://forum.cursor.com/t/using-local-model-with-cursor/149366/3)

```text
Cursor Settings → Models
Use OpenAI API Key: On · Key: <Rune Infer master API key>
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
  - {name: Rune Infer, provider: openai, model: qwen3.5-4b-q4-k-m, apiBase: 'http://127.0.0.1:8081/v1', apiKey: '${{ secrets.RUNE_API_KEY }}'}
```

## Programmatic Usage (Rust Library API)

Rune Infer can be embedded directly into Rust services.

### Embedding the HTTP servers

Use `worker::serve_embedded` with a local catalog and its two configuration
paths. Use `master::serve_embedded` with Cargo feature `master`, a cloud catalog
and an optional worker registration key. Each role accepts a bound TCP listener
and a shutdown future. An application can run both on different listeners.

## Configuration

Rune Infer loads two schema 3 files from the selected role's config directory.

- `server.json` holds server settings and runtime limits. The worker also uses it for install locations and resource budgets.
- `catalog.json` holds models. Workers load local entries and their context windows. Masters load cloud entries and discover local models through worker registration.

Use `{{ENV_VAR}}` for secrets and other values supplied by the environment. Model entries reject unknown fields. Installation uses the separate v2 model and engine registries. See the [installation guide](docs/INSTALLATION.md) for home selection.

## API Endpoints

All endpoints except `/health` require authentication when `server.api_key` or `RUNE_API_KEY` is configured (`Authorization: Bearer <token>` or `x-api-key: <token>`).

| Route | Method | Description |
|---|---|---|
| `/health` | `GET` | Health status (`{"status":"ok"}`). Returns 503 if runtime is unready or out of memory. Unauthenticated. |
| `/v1/capabilities` | `GET` | Discover execution constraints and operation schemas for text embeddings, reranking, and image captions. |
| `/v1/models` | `GET` | List configured models with capability flags and MTP draft headers (`x-mtp-available`). |
| `/v1/models/{model}` | `GET` | Retrieve metadata and capabilities for a specific model ID. |
| `/v1/workers` | `GET` | List registered workers and their model IDs on the master. |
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
| `/v1/images/generations` | `POST` | Text-to-image generation (`sd-server`). |
| `/v1/images/edits` | `POST` | Image editing and prompt-guided variations. |
| `/v1/images/detections` | `POST` | Object detection. |
| `/v1/images/upscales`<br>`/v1/images/restorations` | `POST` | Super-resolution upscaling and restoration. |

`GET /v1/capabilities` returns `operations.endpoints`. Each entry has a method,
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

See the [Screen Insight integration](docs/SCREEN-INSIGHT.md) for the tested image API.

### Multimodal & Media Ingestion

Rune Infer accepts media inputs in messages through:
- **HTTP / HTTPS URLs**: Fetched automatically with streaming chunk buffering.
- **S3 / RustFS / MinIO / R2**: `s3://bucket/key` paths or S3 endpoints signed on-the-fly via HMAC-SHA256 SigV4.
- **Base64 Data URIs**: `data:image/png;base64,...` or `data:video/mp4;base64,...`.
- **Local File Paths**: Direct paths to image files or video containers (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`). Video frames are sampled via FFmpeg.

---

## Logging & Auditing

Rune Infer writes three outputs:
- **Console (`stdout`)**: Real-time diagnostic traces.
- **Audit Log (`<home>/logs/rune-infer.log`)**: Compact, structured audit trail containing HTTP status, latency, media count, and token usage. Request and response bodies are left out.
- **Request log (`<home>/logs/rune-infer-requests.log`, worker only)**: Every request and response with its full body, so prompts and replies are readable to anyone who can open the file. Authentication headers and query strings are left out. It holds at most 1 GB in ten files: the newest entries are in `rune-infer-requests.log`, older ones in `.1` to `.9`, and the oldest file is deleted first.

```text
2026-10-16T08:29:38.272845Z  INFO rune_infer: Starting Rune Infer v0.4.0...
2026-10-16T08:29:38.273508Z  INFO rune_infer: Server listening on 0.0.0.0:8080
2026-10-16T08:36:36.481767Z  INFO audit: Request completed event="completed" status=200 model=qwen3.8-27b latency_ms=1240 prompt_tokens=42 completion_tokens=18 generation_ms=980
```

---

## Development

<details>
<summary><strong>Local Development & Contribution Guide</strong></summary>

### Workspace Layout

```text
rune-infer/
├── config/                # Default server.json and catalog.json
├── src/
│   ├── main.rs / lib.rs   # Entrypoints, CLI definitions, library exports
│   ├── api.rs, api/       # Router, auth, handlers (chat, audio, images, etc.)
│   ├── config.rs          # Registry schema, validation, env interpolation, budgets
│   ├── detect.rs          # GGUF binary header parser and architecture classification
│   ├── home.rs            # Workspace and RUNE_HOME path resolution
│   ├── media.rs           # Image/video decoding, S3 signing, FFmpeg frame extraction
│   ├── schema.rs          # Schema 3 types and per-engine extra key validation
│   ├── server.rs          # Server binding, Axum runner, and idle model reaper
│   ├── setup.rs           # Hardware detection and worker setup
│   ├── master/            # Master gateway routing, pool queue, and embedded web dashboard
│   ├── types.rs           # OpenAI/Anthropic wire types and schema definitions
│   ├── inference/         # Subprocess lifecycle, LRU cache, VRAM tracking, engines/
│   └── proxy/             # Cloud provider adapters, rate limiting, retry queues
├── tests/                 # Integration and controller tests
├── .cargo-husky/          # Pre-commit secret scanning and formatting hooks
├── xtask/                 # Rust release preparation and validation
└── cog.toml               # Cocogitto conventional commit validation
```

### Common Developer Commands

```bash
# Check code without building
cargo check

# Run all unit and integration tests
cargo test

# Run Clippy lints strictly (matches CI)
cargo clippy --all-targets -- -D warnings

# Format code with Rust Edition 2024
cargo fmt --all

# Build and smoke-test the Docker master and worker
bash scripts/smoke-docker.sh

# Verify commit messages with cocogitto
cog verify --file <commit-message-file>

# Preview changelog generation
cargo run --locked --manifest-path xtask/Cargo.toml -- prepare
```

### Git Hooks & Secret Scanning

The repository uses `.cargo-husky` to enforce:
1. **Commit Message Format**: Verified with `cog verify` against Conventional Commits.
2. **Secret Scanning**: Executed before commit using `gitleaks`. Secrets must never be committed; use `{{VAR}}` references backed by `.env`.
3. **Clippy & rustfmt**: Automatically formatted and verified on staged Rust files.

</details>

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `RUNE_HOME` | Infer-specific home for `config/server.json`, `config/catalog.json`, `logs/`, `bin/`, and `.env` | `~/.rune/infer`; set value wins over local development config |
| `RUNE_API_KEY` | Server API authentication key (checked if `server.api_key` is null) | — |
| `RUNE_REGISTRATION_KEY` | Shared secret authenticating worker-to-master registration | — |
| `RUNE_MASTER_URL` | Master origin (or comma-separated list) for worker push registration | — |
| `RUNE_WORKER_URL` | Reachable worker origin (or comma-separated per master) advertised during registration | — |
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

### License & Contributors

Published under the [MIT license](LICENSE).

<a href="https://github.com/shba007/rune-infer/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=shba007/rune-infer" alt="Contributors">
</a>
