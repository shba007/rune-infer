# Rune Infer TODO

Work in the order listed, one independently testable change at a time. The order is breadth first from the dashboard: finish a level before the next. Numbers are stable IDs, not the order. Verify each cycle, report results and pause for approval. Ask before adding dependencies or downloading weights. Leave changes unstaged and uncommitted.

## Approved defaults

- The master becomes a Nuxt app in the cloud. Workers get their own interface: a desktop app, or a browser page from the container. See `docs/MONOREPO-MIGRATION.md`. Keep Sherpa ONNX as the sole wake-word engine.
- Master routes requests. Workers run local inference only. Use native binaries or Rust, without Python or PyTorch services.
- The master captures bounded payload previews of recent calls in memory. The master client key reads them; there is no separate trace key or opt-in.

## Done

- [x] **01 · Request details and navigation** — Show method, request ID, timings, prompt and decode rates, token and context usage, and finish reason. Distinguish output limits, context exhaustion, cancellation and failures. Mark missing or truncated data. Allow authorized preview, expand and copy. Preserve filters, focus and scroll across Trace navigation.
- [x] **02 · Worker readiness** — Keep blocked models repairable in the dashboard. Exclude them from scheduling and `/v1/models` when no worker can serve them. Return 503 for explicit requests to known unavailable models. Check sizes, shards, companions and runtime features at install or load. Test two workers and repair without repeated hashing.
- [x] **08 · Master Quick Tunnel** — Add opt-in master `serve --tunnel`. Expose only authenticated inference and model discovery. Keep dashboard, traces, registration and management private. Test denied access and shutdown. Document Quick Tunnel streaming limits.
  - Verified with local listeners; no live Quick Tunnel was opened.
  - Removed on 2026-12-23 at the owner's request, with `--tunnel` on both binaries.
- [x] **09 · Private routing and fallback** — Honor caller-ordered model fallback and report placement. Sensitive data may run only on explicitly owner-approved personal devices. Deny if none qualify. Test chat, then streaming and live disconnects without replaying partial output.
  Master only (`docs/STUDIO-CONTRACT.md`). One model ID still cannot be on both a worker and the cloud. Live disconnects are tested with a fixture worker, not a real speech model.

## Level 1 · The dashboard

- [x] **25 · Dashboard look and navigation** — One look for every tab: the API activity colours and rounded cards, with tight table rows. Replace the top tabs with a left sidebar holding the worker picker, and a menu button on narrow screens. Check desktop and phone widths. Keep the management tabs as they are built today; convert one to Svelte only when later feature work touches it.
  Checked against a test master with a fake worker at 1280 px and 375 px, dev server and bundled build. Phone tables drop secondary columns.
- [x] **33 · Dashboard fixes** — Found on 2026-12-23. Drop dependency TRACE and DEBUG lines from the master log (most of the Logs tab and of stdout). Replace "Loading…" with the error when a worker read fails, and clear that error when leaving the tab. Show a failed request's status once. Say why the speed chart is empty.
  Checked against a test master with a fake worker: failed and recovered reads, failed requests, empty charts, and no TRACE or DEBUG lines. `RUST_LOG` restores them.
- [x] **13 · Catalog controls** — Mark configured installations blue with text status. Add arrow selection, `i` confirmation, `Esc` cancellation and shortcut help. Respect inputs and modifiers. Preserve selection and focus during polling. Mark stale cached rows.
  Checked against a test master with a fake worker: one install per confirmation, browser chords ignored, and stale rows with the worker or master stopped.
- [x] **34 · Monitor and redesign** — Added on 2026-12-23. A live page for generation speed, CPU, memory, GPU, disk and network that replaces Overview, and one calmer look for every tab.
  - The worker measures itself only while Monitor is open. Windows and Linux are covered; macOS reports memory only, and GPUs other than NVIDIA are not read.
  - Removed: the status bar, key hints in the sidebar, capability letters, the placement formula, the address panel in API activity, and Overview's copies of other tabs.
  - Left: in Docker Desktop, CPU, memory, disk and network are those of its virtual machine, not of Windows.
- [x] **35 · Honest states** — Proposed on 2026-12-24 with 36 to 39, from an inspection of every tab at 1440, 1000 and 375 px. Mark an offline worker as offline on Workers, with its last contact. Say why Engines is empty. Stop calling an offline worker's models "On another worker". Keep "Loading" on the model and its button until the load ends. Put a failed request's error first. Say whether Monitor's speed and requests cover one worker or the whole master. Move lasting connection errors from the toast into the page. Convert Workers and Engines to Svelte, so polling no longer rebuilds them.
  - The master now remembers a worker for 24 hours after it leaves, so it stays listed as offline and the page resumes when it returns. A master restart clears this.
  - A failed load says why on the model. Engines that cannot be installed say why.
  - Checked against a test master with a fake worker at 1440 px and 375 px: worker stopped and returned, master stopped, slow and failed loads, and a failed request.
- [x] **36 · Navigation and safe actions** — Give each tab, model and request an address, so reload and Back keep the place. Use native dialogs that hold focus. Name the action on the button and focus Cancel when it is destructive. Ask before clearing logs. Escape only closes what is open.
  - Addresses are `#models/<id>`, `#activity/<id>` and one per tab. Old trace links still work. A reload also keeps the chosen worker.
  - Folders in Storage have no address, so Back leaves the tab; Escape and the page's own Back go up a folder.
  - Checked against a test master with a fake worker at 1440 px and 375 px: reload, Back and Forward, items that no longer exist, focus inside dialogs, and a worker that stops while a question is open.
- [x] **37 · Models page** — Loaded and installed models first, a status filter, and unsupported entries hidden by default with their reason in plain words. Rank scores only within one benchmark, and drop scores without a source. Sort by column. Correct wrong task labels. On a phone open the details as their own view with Back. Convert to Svelte, so text can be selected.
  - Labels come from the tasks a model declares. A size is shown only when it is declared or part of the name.
  - A score is shown with its source, or as our own dated test. The unsourced ones stay in `config/catalog.json`, as do the old headline score, cost and time per task, but none of them reach the page.
  - Checked against a test master with a fake worker at 1440, 1280 and 375 px: sorting, filters, shortcuts, slow and failed loads, install and uninstall questions, Back on a phone, selected text during refreshes, and a stopped worker.
- [x] **38 · API activity and logs** — Show the prompt and reply before the 3D scene, and fold the scene when no layers were recorded. Offer the newest request without losing the chosen one. Hide unreported measurements. Write log lines that say what happened, link them to their request, and keep selected text.
  - A finished request is one log line with a link. Failures are warnings or errors now, so "Only problems" finds them. A failed load from the dashboard says why.
  - A new request is offered above the list. Following the log stops when you scroll up, and while text in it is selected.
  - Checked against a test master with a fake worker at 1440 and 375 px: chat with and without layers, images, a running, cancelled and failed request, a failed load, 80 log lines, filters, shortcuts and links.
- [x] **39 · Readability and access** — No text under 12 px, larger touch targets, sticky table heads, table and row roles for screen readers, single-key shortcuts that can be turned off, a page icon and a title per tab.
  - Text is 12 px or more on every page. The small sizes in API activity rendered at 9.75 px before. Labels in the 3D scene give way instead of overlapping.
  - Targets are at least 44 px high on a touch screen, and buttons 24 px with a mouse. Tables leave columns out when narrow instead of scrolling sideways, so their heads can stay in view.
  - Measured on every page at 1440 and 375 px, and each table at card widths from 340 to 1500 px. Not tried with a real screen reader.
- [x] **Dashboard management** — Asked for on 2026-12-28. Update for engines and models beside Install and Uninstall. Storage is the Files view of Models. Single-key shortcuts are gone. Clear empties the log files on every connected worker. Tabs: Overview, API, Workers, Engines, Models, Logs.
  - Checked in Docker against a separate master and worker: engines (needle, speech-cpp, nemo-speech, audio-cpp, llama-cpp-unsloth), a small model, a read-only model folder, and the log files.
  - Qwen-Image-2.1 Turbo makes images in Docker. Higgs Audio v3 is not verified: its 5.1 GB file is just over the memory limit for CPU speech in Docker on a 32 GB machine.
- [x] **14 · Worker activity and storage** — Show per-worker transfer progress, rate and cancellation inline across tabs. Distinguish loaded models from advertised ones with load/unload controls. Sort disk usage by size, identify partial and unconfigured files, count shared files once and require explicit cleanup.
  - Downloads show above every page with progress over all files, speed, time left and Cancel. Each worker card loads and unloads its own models.
  - Storage says which models use a file, and lists what none needs. Files beside a model are never offered for deletion, because engines open some that no catalog names. The worker checks the disk and catalog again before it deletes.
  - Checked with two test workers at 1440, 1280 and 375 px, and deletion with a real worker on throwaway files. No real model file was deleted, and no real download was run.
- [ ] **17 · 3D inspector** — After [Qwen Atlas](https://sashasaw.github.io/qwen-atlas/): model and layer views in 3D with orbit, zoom, reset and synchronized layer, expert and matrix selection. Open it only from real requests, label samples, draw what was not recorded as missing, and support other engines through actual modality results.
  - Done: both views, built from the decoder snapshot, with input, model and output when there is none. Trace playback (was cycle 16) is removed.
  - The trace is part of API activity: the selected request shows the inspector, timing and payloads. The separate page is gone.
  - Drawn with the dashboard's own WebGL. Inputs and outputs are read from the payload's shape, so no model is named in the code.
  - Support, simplest first:
    - [x] a. Labels and scores: classification, moderation, rerank, intents, matches, wake word.
    - [x] b. Text: prompts, replies, streams, reasoning, tool calls and token probabilities.
    - [x] c. Embedding vectors.
    - [x] d. Images in and out.
    - [x] e. Boxes and keypoints over an image, including OCR lines.
    - [x] f. Audio waveforms and timelines.
    - [x] g. Depth grids, segment maps, object masks, turned boxes and video frames.
    - [x] h. OBJ meshes.
    - [x] i. llama.cpp decoder layers, with or without experts.
    - [x] j. llama.cpp attention output, embedding and output head. Attention maps are not recorded: flash attention never holds them as a tensor.
    - [x] k. llama.cpp vision and audio encoders that name their layers `layer_out`. No audio model was tried.
    - [ ] l. Layers of ONNX encoders and specialists (graph outputs per model).
    - [ ] m. Diffusion steps and previews in sd-server (engine change).
    - [ ] n. Internals of audio.cpp, CrispASR and NeMo (engine changes).
    Provider models stay at a to h: providers do not expose layers.
  - Checked: a to h with made-up replies from a fake worker at 1440 px and 375 px, now with masks, video frames, streamed tool calls and batches of 30; i to k with real pictures and text on Qwen4 35B (40 decoder and 27 encoder layers) and Qwen3.5 4B (32 and 24) in Docker. A whole picture request on the 4B took 3.1 s after loading, recording included. The first one on the 35B took 123 s; the comparison on a warm model could not run, because the server was in use.
  - Left: l to n. Each needs changed third-party engines or re-exported models, so they wait for a decision. The scene draws six parts a side, three on a phone, and counts the rest.
  - Capture keeps up to 8 MiB per body and 64 MiB in all. Larger media is reported as too large to draw.

Also at this level: R30, and the Compose dashboard comparison under "Verification only".

## Level 2 · What the dashboard shows and controls

- [ ] **15 · Native trace capture** — Package the Qwen4 llama.cpp observer for installer and Docker. Test concurrent streaming and regular requests for isolated activation, expert and matrix captures. Verify disabled capture.
  - Done for Docker: `deploy/netbird/trace.yml` builds the observer for the Unsloth b13171 prebuilt. Real Qwen4 requests, four of them concurrent (two streaming), each captured all 40 layers at its own last prompt token and clients saw none of it. With the setting off or unset nothing is captured.
  - Left: package it for the native installer.
- [ ] **07 · Native installer** — Test worker installs on clean hosts. Check prerequisites and automatic pairing without implicit weight downloads.

Also at this level: R17, R25, R26, R27 and R28.

## Level 3 · Models and engines it manages

- [ ] **06 · Muse Basalt installation** — Add v2 manifests for Muse Glimmer 1.5 30B STQ 2.50bpw Attention 3.00, then NVFP4. Preserve catalog IDs and GGUF. Test both through master, including STQ at 128K, INT8 KV and low effort.
  - Done: v2 manifests for STQ and NVFP4; both match the local files. STQ passed through master on the Docker deployment (text, stream, length limit, image, tool call, JSON schema, 81,823-token prompt).
  - STQ at 128K with INT8 KV loads with about 1.9 GB of VRAM in use by other programs; an earlier attempt was 366 MiB short (needs 2508 MiB). The deployment keeps `nvfp4` KV.
  - Blocked: NVFP4 cannot load on 16 GB (19.3 GB of weights, 0 MiB left for a 32K context). Test it on a card with 24 GB or more.
- [ ] **03 · Registry regression checks** — Account for every v2 entry offline. Fail on unexplained exclusions. For each repaired family, test clean Linux Compose install, configuration, inference and removal. Preserve checksums, licenses and path validation.
  - Done: offline accounting (`tests/fixtures/registry_exclusions.json`). Left: Compose install, inference and removal per repaired family, which needs weight downloads.
- [ ] **04 · Installer metadata and paths** — Correct the SCRFD sequence/string mismatch, creator/family directories for OmniVoice and Qwen3 TTS, and Audio8 companions. Test each bundle independently.
  - Done: SCRFD engine field, OmniVoice and Qwen3 TTS directories. SCRFD and Audio8 now have verified files and licenses, and run in Docker (Audio8 on the CPU).
- [ ] **05 · License metadata** — Verify licenses per publisher. Keep entries blocked without reliable evidence.
  - Done for the YOLO26x, face, gaze, head-pose, emotion, liveness, age and DINOv2 entries. Still blocked: depth-anything-v2-large, fairface-redconsole-cnano, glintr100-arcface, qwen-image-2.1-uncensored-7b-q8-0, segformer-face-parsing.
- [ ] **12 · Prism model installation** — Register `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` in v2. Verify quant and companions, install from dashboard and chat through master using Prism.
- [ ] **18 · Remaining registry formats** — Resolve remaining formats by runtime or record explicit exclusions. Preserve retirements. Add a verified v2 install path for `enet-b0-emotion-mtl`.
- [ ] **10 · Linux ONNX acceleration** — Enable Linux ONNX CUDA where supported. Compare CPU and GPU outputs in Compose and test CPU fallback.
- [ ] **11 · Encoder retirement** — Fix missing formats and verify real native DINOv2, DINOv3 and Grounding DINO exports against reference outputs. Feed the matching CLIP embedding to the aesthetic scorer. Retire disabled encoder plumbing only after replacements pass. Preserve SAM 2.1 and GLiGuard ONNX.
  - Done: DINOv2 base, giant and giant with registers run as ONNX, and the aesthetic scorer gets its matching CLIP ViT-L/14 embedding. Left: DINOv3 (license must be accepted) and Grounding DINO.

Also at this level: R15 and R29.

## Level 4 · Playground

- [ ] **26 · Playground tooling** — Move Playground to Vite+ and add a workspace dev command for web and Bun server. Verify build, check and start against master.
- [ ] **23 · Playground conversation** — Center the empty dark composer and dock it during chat. Add jump-to-latest, mobile attachments with thumbnails and sizes, per-step model, elapsed time and measured speed, copy, explicit retry and artifact downloads. Preserve collapsible steps.
- [ ] **24 · Specialist previews** — Share previews across Playground and Trace. Extend boxes, masks, meshes and media with original comparisons, landmarks, pose and confidence bars. Retain raw fallback and partial errors.
- [ ] **21 · Playground decision loop** — Keep planning in Playground or the agent. Allow direct answers and bounded local analysis. Confirm costly media generation or external calls first. Show steps, replanning, outputs and timings. Test stop limits, failures and existing presets.
- [ ] **22 · Reference-face pilot** — Match a reference face in a scene, locate nearby people and filter only by supplied labels. Draw boxes and handle ambiguity, absent matches and missing labels.

## Level 5 · Routing, gateway and integrations

- [ ] **19 · Operation discovery** — Expand the 12 route profiles by modality with validated request/result schemas and constraints. Cover face detection and recognition, moderation, transcription, live speech, video matting, upscaling and remaining specialist tasks.
- [ ] **20 · Quality-aware selection** — Keep `/v1/routes/resolve` advisory. The caller submits an explicit model ID. Rank eligible workers and models by measured warm/cold latency after capability, privacy, readiness and quality checks. For a required quality floor, reject missing or incomparable evidence and explain empty results.
- [ ] **27 · TypeScript scripts** — Convert `scripts/voice-call.mjs` and `scripts/scan_model_security.js` separately to TypeScript. Update CI, callers and examples. Preserve optional keys, speech-only discovery, waveform and scanner exit codes.
- [ ] **28 · Postman coverage** — Add authenticated Postman examples for route resolution and BEN3 video matting. Verify inputs and outputs through master.
- [ ] **29 · Hair reconstruction** — Verify Google GNM v3 compatibility and Im2Haircut mesh output. Preserve GNM Head and its API.
- [ ] **30 · Native mesh generation** — Test the LocalMeshEngine workflow via trellis.cpp on Windows and Linux. Verify downloadable components, inputs and mesh geometry.
- [ ] **31 · Music generation** — Register ACE-Step as a music task on `/v1/inference`, separate from speech synthesis. Resolve the speech-only GGUF validation conflict. Verify a native engine, clean install and playable audio.
- [ ] **32 · EXL3 feasibility** — Verify a native ExLlamaV3 binary or Rust integration before choosing an EXL3 model for 16 GB VRAM. Document the benchmark plan or concrete blocker.

Also at this level: every review finding not named above.

## Review findings

From a static read of the working tree on 2026-12-22. Ordered by severity. Reproduce before fixing R04 and R14, which also depend on HTTP library behaviour.

### Critical

- [x] **R01 · Payload logging** — The owner keeps the request log. It is now a queue of ten files, at most 1 GB in all (`request_log_max_bytes`), and the oldest file is deleted first. AGENTS.md and README say what it holds.
- [x] **R02 · Orphan cleanup** — `logs/.active_pids` now names each engine and its worker by process number and start time. Startup stops an engine only if its worker is gone and both still match; shutdown stops only its own. Lines from older versions are dropped without stopping anything.

### High

- [x] **R03 · Gemini key in URL** — The key is now sent in the `x-goog-api-key` header. Cloud chat no longer follows redirects, which would have taken the Gemini or Anthropic key to another host. Not tried with a real Gemini key.
- [ ] **R04 · SSRF bypass** — Redirects are followed, DNS is resolved again at fetch time, IPv6 private ranges and CGNAT are allowed, and the S3 endpoint check is a string prefix.
- [ ] **R05 · S3 signature scope** — Signed headers go to any host containing `s3` or `r2`, or any URL containing `:9000/`.
- [x] **R06 · Busy-model eviction** — A model in use is no longer unloaded. A request that needs its place waits, in arrival order, for up to ten minutes (`model_wait_seconds`), then gets 503 `busy`; it leaves the line when its client disconnects. Idle models are also unloaded when a new one would not fit in GPU memory.
  - Checked live in Docker: Qwen4 35B requested during an H3-Image generation loaded and answered, which had failed four times. Arrival order and a leaving client were checked with small models.
  - Not checked live: the GPU memory rule, which only matters with more than one model slot, and the ten-minute limit. Both have tests.
  - Alternating requests for two models swap them every time.
- [ ] **R07 · Unbounded media downloads** — Remote media has no size limit.
- [x] **R08 · Tunnel exposes management** — Gone with the tunnel, removed on 2026-12-23.
- [ ] **R09 · Missing routes** — `/v1/responses`, `/v1/messages` and `/anthropic/*` are documented but not routed.
- [ ] **R10 · Gemini translation** — `http(s)` image URLs and earlier assistant tool calls are dropped.
- [ ] **R11 · Cloud adapter options** — `tool_choice` is ignored for Gemini and Anthropic; Anthropic drops audio.
- [ ] **R12 · Ignored chat parameters** — `stop`, `seed`, `n`, penalties and `parallel_tool_calls` are silently discarded.
- [x] **R31 · Installs on Windows-mounted folders** — `move_no_replace` uses `renameat2(RENAME_NOREPLACE)`, which fails with `Invalid argument` on a Docker Desktop bind mount, so a worker install cannot update a mounted catalog.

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
