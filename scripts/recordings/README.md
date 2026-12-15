# Rune Infer VHS Screencasts & Demos

This directory contains automated terminal screencast recordings and background workload drivers for [Rune Infer](https://github.com/shba007/rune-infer). The recordings are captured using [Charm VHS](https://github.com/charmbracelet/vhs).

---

## Directory Structure

```text
scripts/recordings/
├── README.md                  # This guide and demo catalog
├── record.sh                  # Master orchestrator script
├── common/
│   ├── driver_helpers.sh      # Shared background driver utilities (wait_rune_server, etc.)
│   └── template.tape          # Starter VHS tape template for new recordings
└── overview/
    ├── overview.tape          # Unified multi-engine screencast: dashboard, LRU swap & modalities
    └── driver.sh              # Background driver issuing chat, embeddings, TTS, and STT requests
```

---

## Catalog of Recordings

| Demo | Tape File | Output Asset | Description |
| :--- | :--- | :--- | :--- |
| **Overview** | [`scripts/recordings/overview/overview.tape`](overview/overview.tape) | [`public/demo.gif`](../../public/demo.gif) | Live master dashboard (Workers, Overview, Catalog + Benchmarks, Engines), seamlessly running Chat (`qwen3.5-4b-q4-k-m` / `llama-cpp`), Embeddings (`embeddinggemma-2-text-740m-ud-q6-k-xl` / `llama-cpp`), Text-to-Speech (`kokoro-82m-q8-0` / `audio-cpp`), and Speech-to-Text (`whisper-large-v3` / `crispasr`) with LRU eviction, tok/s throughput, and latency sparkline. Embedded in main README. |

---

## Prerequisites

1. **Charm VHS**:
   Install via WinGet, Scoop, or Go:
   ```powershell
   winget install charmbracelet.vhs
   # or
   scoop install vhs
   ```
2. **Rust & Release Binary**:
   The Windows tapes launch a headless worker using `config/` and route the recorded workload through the master dashboard.

---

## Recording Demos

Use the included orchestrator script `scripts/recordings/record.sh`:

```bash
# Validate all tapes without rendering
bash scripts/recordings/record.sh --validate-only

# Record a specific demo
bash scripts/recordings/record.sh overview
bash scripts/recordings/record.sh tts

# Compile release binary and record all demos
bash scripts/recordings/record.sh --build

# Or run VHS directly from the repository root
vhs scripts/recordings/overview/overview.tape
vhs scripts/recordings/tts/tts.tape
```

---

## Creating a New Demo

To add a new recording for another feature or modality:

1. **Create the folder**:
   ```bash
   mkdir -p scripts/recordings/<feature>
   ```
2. **Create the tape script**:
   Copy [`scripts/recordings/common/template.tape`](common/template.tape) into `scripts/recordings/<feature>/<feature>.tape` and customize:
   - Output path: `Output docs/demo_<feature>.gif`
   - Background driver path: `scripts/recordings/<feature>/driver.sh`
   - Sleep durations matching the expected request runtime.
3. **Create the background driver**:
   Create `scripts/recordings/<feature>/driver.sh`:
   ```bash
   #!/usr/bin/env bash
   # Import shared helper utilities
   here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
   . "$here/../common/driver_helpers.sh"

   # Wait for server /health to be responsive
   wait_rune_server "http://127.0.0.1:8081/health" 15

   # Issue your demo request(s)
   demo_post "http://127.0.0.1:8081/v1/..." '{ ... }' >/dev/null
   ```
4. **Validate and record**:
   ```bash
   bash scripts/recordings/record.sh <feature> --validate-only
   bash scripts/recordings/record.sh <feature>
   ```
5. **Update documentation**:
   Add the new demo to the table above and document the output in [`docs/README.md`](../docs/README.md).
