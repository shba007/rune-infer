# Rune Infer TODO

Work in order, one independently testable change at a time. Cycle 01 resumes dashboard cycle 6/10. Verify each cycle, report results and pause for approval. Ask before adding dependencies or downloading weights. Leave changes unstaged and uncommitted.

## Approved defaults

- One master web dashboard with keyboard shortcuts. Workers stay headless. Keep Sherpa ONNX as the sole wake-word engine.
- Master routes requests. Workers run local inference only. Use native binaries or Rust, without Python or PyTorch services.
- Capture bounded payload previews only when tracing is configured. Require per-request opt-in for model internals and a separate trace key to view captured data.

## High priority

- [ ] **01/32 · Request details and navigation** — Show method, request ID, timings, prompt and decode rates, token and context usage, and finish reason. Distinguish output limits, context exhaustion, cancellation and failures. Mark missing or truncated data. Allow authorized preview, expand and copy. Preserve filters, focus and scroll across Trace navigation.
- [ ] **02/32 · Worker readiness** — Keep blocked models repairable in the dashboard. Exclude them from scheduling and `/v1/models` when no worker can serve them. Return 503 for explicit requests to known unavailable models. Check sizes, shards, companions and runtime features at install or load. Test two workers and repair without repeated hashing.
- [ ] **03/32 · Registry regression checks** — Account for every v2 entry offline. Fail on unexplained exclusions. For each repaired family, test clean Linux Compose install, configuration, inference and removal. Preserve checksums, licenses and path validation.
- [ ] **04/32 · Installer metadata and paths** — Correct the SCRFD sequence/string mismatch, creator/family directories for OmniVoice and Qwen3 TTS, and Audio8 companions. Test each bundle independently.
- [ ] **05/32 · License metadata** — Verify licenses per publisher. Keep entries blocked without reliable evidence.
- [ ] **06/32 · Muse Basalt installation** — Add v2 manifests for Muse Glimmer 1.5 30B STQ 2.50bpw Attention 3.00, then NVFP4. Preserve catalog IDs and GGUF. Test both through master, including STQ at 128K, INT8 KV and low effort.
- [ ] **07/32 · Native installer** — Test master, worker and combined installs on clean hosts. Check prerequisites and automatic pairing without implicit weight downloads.
- [ ] **08/32 · Master Quick Tunnel** — Add opt-in master `serve --tunnel`. Expose only authenticated inference and model discovery. Keep dashboard, traces, registration and management private. Test denied access and shutdown. Document Quick Tunnel streaming limits.
- [ ] **09/32 · Private routing and fallback** — Honor caller-ordered model fallback and report placement. Sensitive data may run only on explicitly owner-approved personal devices. Deny if none qualify. Test chat, then streaming and live disconnects without replaying partial output.
- [ ] **10/32 · Linux ONNX acceleration** — Enable Linux ONNX CUDA where supported. Compare CPU and GPU outputs in Compose and test CPU fallback.
- [ ] **11/32 · Encoder retirement** — Fix missing formats and verify real native DINOv2, DINOv3 and Grounding DINO exports against reference outputs. Feed the matching CLIP embedding to the aesthetic scorer. Retire disabled encoder plumbing only after replacements pass. Preserve SAM 2.1 and GLiGuard ONNX.
- [ ] **12/32 · Prism model installation** — Register `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` in v2. Verify quant and companions, install from dashboard and chat through master using Prism.

## Medium priority

- [ ] **13/32 · Catalog controls** — Mark configured installations blue with text status. Add arrow selection, `i` confirmation, `Esc` cancellation and shortcut help. Respect inputs and modifiers. Preserve selection and focus during polling. Mark stale cached rows.
- [ ] **14/32 · Worker activity and storage** — Show per-worker transfer progress, rate and cancellation inline across tabs. Distinguish loaded models from advertised ones with load/unload controls. Sort disk usage by size, identify partial and unconfigured files, count shared files once and require explicit cleanup.
- [ ] **15/32 · Native trace capture** — Package the Qwen4 llama.cpp observer for installer and Docker. Test concurrent streaming and regular requests for isolated activation, expert and matrix captures. Verify disabled capture.
- [ ] **16/32 · Trace playback** — Seek, step, pause and replay using recorded timing. Distinguish chunks from tokens and link only observed token and layer data.
- [ ] **17/32 · 3D inspector** — Open 3D only from real requests. Add orbit, zoom, reset and synchronized layer, expert and matrix selection. Label samples and explain missing tensors. Support other engines through actual modality results.
- [ ] **18/32 · Remaining registry formats** — Resolve remaining formats by runtime or record explicit exclusions. Preserve retirements. Add a verified v2 install path for `enet-b0-emotion-mtl`.
- [ ] **19/32 · Operation discovery** — Expand the 12 route profiles by modality with validated request/result schemas and constraints. Cover face detection and recognition, moderation, transcription, live speech, video matting, upscaling and remaining specialist tasks.
- [ ] **20/32 · Quality-aware selection** — Keep `/v1/routes/resolve` advisory. The caller submits an explicit model ID. Rank eligible workers and models by measured warm/cold latency after capability, privacy, readiness and quality checks. For a required quality floor, reject missing or incomparable evidence and explain empty results.
- [ ] **21/32 · Playground decision loop** — Keep planning in Playground or the agent. Allow direct answers and bounded local analysis. Confirm costly media generation or external calls first. Show steps, replanning, outputs and timings. Test stop limits, failures and existing presets.
- [ ] **22/32 · Reference-face pilot** — Match a reference face in a scene, locate nearby people and filter only by supplied labels. Draw boxes and handle ambiguity, absent matches and missing labels.
- [ ] **23/32 · Playground conversation** — Center the empty dark composer and dock it during chat. Add jump-to-latest, mobile attachments with thumbnails and sizes, per-step model, elapsed time and measured speed, copy, explicit retry and artifact downloads. Preserve collapsible steps.
- [ ] **24/32 · Specialist previews** — Share previews across Playground and Trace. Extend boxes, masks, meshes and media with original comparisons, landmarks, pose and confidence bars. Retain raw fallback and partial errors.
- [ ] **25/32 · Dashboard styling** — Align all management tabs with Activity using shared dark surfaces, typography, spacing and Tailwind controls. Check desktop and narrow layouts.
- [ ] **26/32 · Playground tooling** — Move Playground to Vite+ and add a workspace dev command for web and Bun server. Verify build, check and start against master.
- [ ] **27/32 · TypeScript scripts** — Convert `scripts/voice-call.mjs` and `scripts/scan_model_security.js` separately to TypeScript. Update CI, callers and examples. Preserve optional keys, speech-only discovery, waveform and scanner exit codes.
- [ ] **28/32 · Postman coverage** — Add authenticated Postman examples for route resolution and BEN3 video matting. Verify inputs and outputs through master.

## Later native integrations

- [ ] **29/32 · Hair reconstruction** — Verify Google GNM v3 compatibility and Im2Haircut mesh output. Preserve GNM Head and its API.
- [ ] **30/32 · Native mesh generation** — Test the LocalMeshEngine workflow via trellis.cpp on Windows and Linux. Verify downloadable components, inputs and mesh geometry.
- [ ] **31/32 · Music generation** — Register ACE-Step as a music task on `/v1/inference`, separate from speech synthesis. Resolve the speech-only GGUF validation conflict. Verify a native engine, clean install and playable audio.
- [ ] **32/32 · EXL3 feasibility** — Verify a native ExLlamaV3 binary or Rust integration before choosing an EXL3 model for 16 GB VRAM. Document the benchmark plan or concrete blocker.

## Review findings

From a static read of the working tree on 2026-12-22. Ordered by severity. Reproduce before fixing R03, R04 and R14, which also depend on HTTP library behaviour.

### Critical

- [ ] **R01 · Payload logging** — The worker always writes request and response bodies to `logs/rune-infer-requests.log` without rotation, contrary to AGENTS.md and README.
- [ ] **R02 · Orphan cleanup** — Startup kills every PID in `logs/.active_pids` before binding the port. A second `serve` kills the running server's engines; a reused PID can kill an unrelated process.

### High

- [ ] **R03 · Gemini key in URL** — The API key is a query parameter, so connection errors can carry it to clients and logs.
- [ ] **R04 · SSRF bypass** — Redirects are followed, DNS is resolved again at fetch time, IPv6 private ranges and CGNAT are allowed, and the S3 endpoint check is a string prefix.
- [ ] **R05 · S3 signature scope** — Signed headers go to any host containing `s3` or `r2`, or any URL containing `:9000/`.
- [ ] **R06 · Busy-model eviction** — With every model busy, eviction still removes one, which stays in VRAM while the next loads. Eviction counts models, not VRAM.
- [ ] **R07 · Unbounded media downloads** — Remote media has no size limit.
- [ ] **R08 · Tunnel exposes management** — Worker `serve --tunnel` publishes the management API, including catalog writes with raw engine arguments, under the inference key.
- [ ] **R09 · Missing routes** — `/v1/responses`, `/v1/messages` and `/anthropic/*` are documented but not routed.
- [ ] **R10 · Gemini translation** — `http(s)` image URLs and earlier assistant tool calls are dropped.
- [ ] **R11 · Cloud adapter options** — `tool_choice` is ignored for Gemini and Anthropic; Anthropic drops audio.
- [ ] **R12 · Ignored chat parameters** — `stop`, `seed`, `n`, penalties and `parallel_tool_calls` are silently discarded.

### Medium

- [ ] **R13 · Cloud stream errors** — A failed stream ends without an error event, and characters split across chunks are corrupted.
- [ ] **R14 · Blocking media decode** — Image embedding and recognition download and decode on an async thread.
- [ ] **R15 · Registry lock scope** — Eviction stops engines, and loads run `nvidia-smi`, while holding the lock.
- [ ] **R16 · Open CORS** — Any origin is allowed. With `api_key: null`, any web page can call the local worker.
- [ ] **R17 · Cloud usage** — Cloud completions are recorded as 0 tokens.
- [ ] **R18 · Retry-After** — Upstream `Retry-After` is ignored; the 429 cooldown is always 10 s.
- [ ] **R19 · Cloud fallback scope** — The master falls back to cloud only for chat.
- [ ] **R20 · Execution header** — The master sends `x-model-execution: worker`; the Studio contract allows only `local` or `upstream`.
- [ ] **R21 · CI coverage** — CI runs only on pushes to `develop`, with no pull request or macOS runs.
- [ ] **R22 · Machine paths** — Checked-in config and catalog contain absolute `D:/` paths.
- [ ] **R23 · Stale AGENTS.md** — `modality`/`tasks`, the `engine` format, the engine list and test coverage are out of date.

### Low

- [ ] **R24 · README image tag** — The Compose example pins v0.23.0; the crate is 0.27.0.
- [ ] **R25 · Audit log rotation** — The audit log is never rotated.
- [ ] **R26 · Load error shape** — Load failures on some endpoints return 500 without an error type or code.
- [ ] **R27 · Model listing** — `/v1/models` hides models with missing files; `/v1/models/{id}` returns them.
- [ ] **R28 · Listing locks** — `/v1/models` locks the registry repeatedly per model.
- [ ] **R29 · Embedded reload** — Embedded serving with management does not hot-reload config.
- [ ] **R30 · Login attempts** — Dashboard login has no attempt limit.

## Registry findings

The isolated Linux worker reported 37 installer rejections at `GET /v1/management/catalog`. These do not establish inference failures for already configured files.

- **04 · SCRFD schema** — `scrfd-34g-gnkps`.
- **04 · Directory layout** — `omnivoice-1.5b-q8-0`, `qwen3-tts-customvoice-1.7b-q8-0`.
- **04 · Companion files** — `audio8-tts-preview-0.6b`.
- **05 · Missing license** — `aesthetic-score-mlp`, `depth-anything-v2-large`, `enet-b2-emotion`, `fairface-redconsole-cnano`, `glintr100-arcface`, `minifasnet-v2-liveness`, `mivolo-v2-age-gender`, `qwen-image-2.1-turbo-7b-q8-0`, `qwen-image-2.1-uncensored-7b-q8-0`, `resnet50-gaze-estimation`, `segformer-face-parsing`, `sixdrepnet-head-pose`, `w600k-r50-arcface`, `yolo26x-obb`, `yolo26x-pose`, `yolo26x-seg`, `yolo26x-sem-ade20k`.
- **11 · Missing format** — `dinov2-base`, `dinov2-giant-registers`, `dinov3-vit7b16`.
- **18 · Unsupported format or engine** — `audioldm2-large`, `bge-small-en-v1.5-33m-q8-0`, `cactus-needle-3`, `dinov2-giant`, `granite-embedding-multilingual-r2-311m-q4-k-m`, `higgs-audio-v3-tts-4b-q8-0`, `indic-f5`, `qwen3-embedding-4b-q4-k-m`, `snac-24khz-50m-f16`, `underdog-woof`, `whisper-large-v3`, `yolo26x`.
- **31 · Speech validation** — `acestep-v1.5-turbo-4.5b-q8-0`.

## Verification only

Record evidence before proposing fixes. Run relevant checks before releasing the associated changes.

### High priority

- [ ] Durable pool jobs survive restart, disconnect, lease expiry and duplicate submissions with one accepted result.
- [ ] Native sign-in works on Windows, Linux and macOS. Workers keep claiming during PC use and respect explicit stops.
- [ ] Test Muse Basalt STQ through master with structured output, tools, single and multiple images and video. Record runtime and settings.
- [ ] Verify Unsloth effort controls and client-side compaction against actual context and supported levels. Reject unsupported efforts without remapping.
- [ ] Reconcile all five Qwen4 variants at 32K and 64K across supported efforts. Reuse historical IQ2_S and Sparkle results. Report speed, quality, task time and gaps without changing defaults.

### Medium priority

- [ ] Verify Haru microphone input, waveform and intelligibility in a two-way call.
- [ ] Audit IDs across catalog, v2, clients and examples. Preserve opaque IDs and use verified exact quantization.
- [ ] Check managed, external and unidentified engine versions. Prefer semantic releases, then verified YY.MM.DD dates.
- [ ] Compare `system-design.excalidraw` with current roles, registration, dashboard and durable pool.
- [ ] Audit hardcoded settings and prevention rules, excluding protocol constants.
- [ ] Verify Linux and Android embedded forwarding, live voice and Sherpa wake latency, and mixed-model GPU residency.
- [ ] Compare the Compose dashboard and Playground against both UI references on desktop and mobile. Check empty, loading, active, failed and disconnected states, multiple workers, long IDs and large responses.
