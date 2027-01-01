# Changelog
All notable changes to this project will be documented in this file. See [conventional commits](https://www.conventionalcommits.org/) for commit guidelines.

- - -

## v0.31.0

[compare changes](https://github.com/shba007/rune-infer/compare/v0.30.0...v0.31.0)

### 🚀 Enhancements

- **master:** Add Nuxt modules, PWA support, shared palette and new logo ([f11768a](https://github.com/shba007/rune-infer/commit/f11768a))
- **basalt:** Add penalties and Qwen4 thinking support; allow release re-run overwrites ([41d8ad8](https://github.com/shba007/rune-infer/commit/41d8ad8))

### 🩹 Fixes

- **master:** Type NuxtImg as Component in RuneApp parts ([6f7d6c5](https://github.com/shba007/rune-infer/commit/6f7d6c5))

### ❤️ Contributors

- Shirsendu Bairagi

## v0.30.0

[compare changes](https://github.com/shba007/rune-infer/compare/v0.29.1...v0.30.0)

### 🚀 Enhancements

- **api:** Add bearer token authentication to List Workers, Request Telemetry, and Request Trace endpoints ([b096a15](https://github.com/shba007/rune-infer/commit/b096a15))

### ❤️ Contributors

- Shirsendu Bairagi

## v0.29.1

[compare changes](https://github.com/shba007/rune-infer/compare/v0.29.0...v0.29.1)

### 🩹 Fixes

- Remove unnecessary 'with' clause in CI workflow ([f41f438](https://github.com/shba007/rune-infer/commit/f41f438))

### 🏡 Chore

- Replace cargo-husky and xtask with husky, commitlint and release script ([9af3416](https://github.com/shba007/rune-infer/commit/9af3416))
- Split env and compose files into apps/master and apps/worker ([8e72d90](https://github.com/shba007/rune-infer/commit/8e72d90))

### ❤️ Contributors

- Shirsendu Bairagi

## [v0.29.0](https://github.com/shba007/rune-infer/compare/v0.28.1..v0.29.0) - 2026-12-31

#### 🚀 Features
- add terminal dashboard, setup wizard and installers; honor sampling and idle unload - ([b95bd8c](https://github.com/shba007/rune-infer/commit/b95bd8cae0eae4f7d982399b7a303816eb8d43bc)) - Shirsendu Bairagi
- (**schema**) introduce new model registry schema version 2 - ([5e89615](https://github.com/shba007/rune-infer/commit/5e896151ac88da06d422f06279afd63c8c3afac0)) - Shirsendu Bairagi
- Add VRAM budgeting and context sizing engine - ([747b1c0](https://github.com/shba007/rune-infer/commit/747b1c06c83d591aca9e8dce8d6f18c0d9bae8ea)) - Shirsendu Bairagi
- eliminate model load lock contention, enforce bounded SSE backpressure, and fix audio8-asr-infinite model path - ([f6e2a71](https://github.com/shba007/rune-infer/commit/f6e2a719ee9ce78052e9278b360ef4a98c6a0809)) - Shirsendu Bairagi
- add audio diarization functionality and update models - ([339f308](https://github.com/shba007/rune-infer/commit/339f308eeb562d37be8f3ae4f98c503f2462e449)) - Shirsendu Bairagi
- add health and readiness endpoints, implement SSRF protection, and enhance model configuration tests - ([32e0d8c](https://github.com/shba007/rune-infer/commit/32e0d8c50406561addfb5d3cc78bd2bcd14a0f63)) - Shirsendu Bairagi
- (**inference**) support per-request thinking mode and reasoning effort controls - ([0b589cd](https://github.com/shba007/rune-infer/commit/0b589cd1a282713efb9e56aac53ffe1ea6f6a417)) - Shirsendu Bairagi
- (**decision**) integrate liquid d1-3b multimodal system 1 decision model - ([518e808](https://github.com/shba007/rune-infer/commit/518e808ee2244e7ae51e00a6ce7bcdb36f086eca)) - Shirsendu Bairagi
- (**decision**) enable native systemone vision ingestion and robust multimodal payload parsing - ([2c84aec](https://github.com/shba007/rune-infer/commit/2c84aec1d911e0c60a97643fd68ca1450d5324b8)) - Shirsendu Bairagi
- (**inference**) enhance audio engine with mock model support and command environment configuration - ([197aa13](https://github.com/shba007/rune-infer/commit/197aa13777be6bc28515093b694d8e4bc497995b)) - Shirsendu Bairagi
- add support for audio inputs in multimodal chat - ([a559d01](https://github.com/shba007/rune-infer/commit/a559d01d118df4ce37850fc0eac75d4eb1ef80b4)) - Shirsendu Bairagi
- add example and enhance descriptions for chat completions and image grounding requests - ([08343e3](https://github.com/shba007/rune-infer/commit/08343e370a1b8d3d05ed02f675c3a8b2b32407a4)) - Shirsendu Bairagi
- (**gateway**) implement background preemption, route attribution, and spec TUI - ([22da44d](https://github.com/shba007/rune-infer/commit/22da44d9bce5ffa5af7f8f882246b8155bcbf510)) - Shirsendu Bairagi
- add omni family detection and handling for multimodal models - ([0f13896](https://github.com/shba007/rune-infer/commit/0f13896973a5e42dcad71403cf9de83b03a2d9e9)) - Shirsendu Bairagi
- introduce migration inference trial script for local inference post-migration - ([174d998](https://github.com/shba007/rune-infer/commit/174d9985255707629d605cd17f860e49f26659a6)) - Shirsendu Bairagi
- add xtask for release management and changelog generation - ([bf5d7f7](https://github.com/shba007/rune-infer/commit/bf5d7f7857c487eafc97b35ddef016b8c2dec41e)) - Shirsendu Bairagi
- streamline CLI options for server commands and add global flags - ([837a3c8](https://github.com/shba007/rune-infer/commit/837a3c8a089cf751fa579ba2f8d6a191ac05c9b0)) - Shirsendu Bairagi
- enhance promotion verification and output handling - ([911fd37](https://github.com/shba007/rune-infer/commit/911fd374cda12604ae6e17b8659585ba832f3b6a)) - Shirsendu Bairagi
- enhance CI workflow with release metadata validation and classification - ([2fff137](https://github.com/shba007/rune-infer/commit/2fff137a0f86ec480a747ddceaf085bc1c064c8d)) - Shirsendu Bairagi
- integrate Cocogitto for changelog generation - ([4d5f9ac](https://github.com/shba007/rune-infer/commit/4d5f9acf0456c382dc6c35872b9541db924cf3ba)) - Shirsendu Bairagi
- implement self-update functionality for the executable - ([4ff1c8e](https://github.com/shba007/rune-infer/commit/4ff1c8e6e5f2c36aa02391cc246b62dcbd4a3d4f)) - Shirsendu Bairagi
- (**telemetry**) implement request lifecycle tracking and telemetry enhancements - ([f1a3160](https://github.com/shba007/rune-infer/commit/f1a3160e09f493ac621275762e647bddd76de177)) - Shirsendu Bairagi
- (**usage**) enhance token usage tracking and telemetry reporting - ([2244a71](https://github.com/shba007/rune-infer/commit/2244a713e927ca1988dd1da122340748b6efcd54)) - Shirsendu Bairagi
- Implement cloud model registry and selection in TUI wizard - ([b4d202d](https://github.com/shba007/rune-infer/commit/b4d202d7023f6f58dd604c5819e2d8995e184450)) - Shirsendu Bairagi
- (**setup**) enhance engine selection logic for local models and wizard - ([905f45a](https://github.com/shba007/rune-infer/commit/905f45a7bedcc1c1a801d7febd5b25454bd5b69f)) - Shirsendu Bairagi
- (**wizard**) enhance engine selection and installation logic - ([e145df2](https://github.com/shba007/rune-infer/commit/e145df2c092a2d3e8433e791829f2c4b7b0490bd)) - Shirsendu Bairagi
- (**telemetry**) implement complete API body capture and logging middleware - ([0737358](https://github.com/shba007/rune-infer/commit/0737358f17ae41fa1ecfe01537a9029d928ddb4b)) - Shirsendu Bairagi
- add whispercpp engine support and enhance engine management in tui - ([4ac6095](https://github.com/shba007/rune-infer/commit/4ac60957fdd6eb10f01610d4b209e2cd6516c213)) - Shirsendu Bairagi
- add support for CrispASR engine updates in the dashboard and update logic - ([75ded56](https://github.com/shba007/rune-infer/commit/75ded56f88c0a9dad2d103aefbe951a3c561ea27)) - Shirsendu Bairagi
- refactor engine binary paths to use download::engine_bin() and add installation functionality in the dashboard - ([8ad8d2f](https://github.com/shba007/rune-infer/commit/8ad8d2fd7f0e426bda94af1d8b027733320bc193)) - Shirsendu Bairagi
- updated health check examples and model retrieval endpoints - ([547a49b](https://github.com/shba007/rune-infer/commit/547a49bcf0b5d2eeb264f2f3970a5525cad5d814)) - Shirsendu Bairagi
- implement model task verification and update modality handling - ([cea0490](https://github.com/shba007/rune-infer/commit/cea049016bee79eae761a9a76533b1b0da54e8c9)) - Shirsendu Bairagi
- refuse synthetic encoder output and add related tests - ([9a1c027](https://github.com/shba007/rune-infer/commit/9a1c027f35886bb623e15071e26a0425968e2208)) - Shirsendu Bairagi
- enhance setup process with verified local task metadata and conflict resolution - ([1dd163b](https://github.com/shba007/rune-infer/commit/1dd163b53e086c1684f041e914733eb221ea8557)) - Shirsendu Bairagi
- add transport doubles and mock app creation for testing - ([6111795](https://github.com/shba007/rune-infer/commit/61117950adb84543af16564c38918b21c055bb40)) - Shirsendu Bairagi
- implement model load/unload controls in dashboard with user feedback - ([6938785](https://github.com/shba007/rune-infer/commit/69387858461d39f7166ab7804bec8badf3445625)) - Shirsendu Bairagi
- enhance whisper engine release resolution and dashboard update handling - ([1a4787f](https://github.com/shba007/rune-infer/commit/1a4787f7c3772c5c3c658de40fd4b3c5ffbe8408)) - Shirsendu Bairagi
- add LiteRT depth estimation engine support - ([b96c4f8](https://github.com/shba007/rune-infer/commit/b96c4f84eceed372a5e36352fd91674c2954d035)) - Shirsendu Bairagi
- add depth estimation model and request for LiteRT - ([0690a9d](https://github.com/shba007/rune-infer/commit/0690a9d92f3dd47282cff1bf1d2ac9bd9f0a6f1d)) - Shirsendu Bairagi
- (**model-converter**) implement depth model conversion and validation tools - ([49b5595](https://github.com/shba007/rune-infer/commit/49b5595bab185653d67c9979754e7da8e4abfb8b)) - Shirsendu Bairagi
- add GPU support and validation tools for LiteRT model conversion - ([fb2cd5f](https://github.com/shba007/rune-infer/commit/fb2cd5f3986552ea706fbe6f5e0f9bc37b176e24)) - Shirsendu Bairagi
- (**litert**) add support for GPU execution with LiteRT WebGPU - ([eb3bf72](https://github.com/shba007/rune-infer/commit/eb3bf72048a3c4d4bb6da10f35434bb2f3f61ed2)) - Shirsendu Bairagi
- (**sd-server**) add native sampling arguments for compatibility with sd_cpp_extra_args - ([8f16be8](https://github.com/shba007/rune-infer/commit/8f16be821388afba8de72f8284cd35c719829c1e)) - Shirsendu Bairagi
- (**types**) enhance top_k handling with normalization and custom deserialization - ([fb8af20](https://github.com/shba007/rune-infer/commit/fb8af20d5c0f80484d545e8b091e3f33b1943926)) - Shirsendu Bairagi
- (**litert**) update depth model profile to enable GPU verification and enhance test coverage - ([1deec80](https://github.com/shba007/rune-infer/commit/1deec803f285737af8025b093bfdc91865227827)) - Shirsendu Bairagi
- Add audio transcription and speech capabilities to LlamaServer and CrispAsr engines - ([303dc98](https://github.com/shba007/rune-infer/commit/303dc9863607ef6671435c7b28a813b80007d8ee)) - Shirsendu Bairagi
- add audio operations support for speech transcription and translation - ([0692d44](https://github.com/shba007/rune-infer/commit/0692d4437b9bf1b66ea22719717337b79aa6ea07)) - Shirsendu Bairagi
- add support for tool calls and structured output in model configuration - ([8d4b372](https://github.com/shba007/rune-infer/commit/8d4b37228ae871ad37147acbc77cbf2fe83b6ca1)) - Shirsendu Bairagi
- enhance image reference handling in model configuration and API requests - ([e66ffbe](https://github.com/shba007/rune-infer/commit/e66ffbe2723b1a5a48b35819ad9ca1fa9140d778)) - Shirsendu Bairagi
- add audio operations support for transcription in audio upload test - ([77f1244](https://github.com/shba007/rune-infer/commit/77f12442fe8275b523f6aedf9f3799dc3e739a58)) - Shirsendu Bairagi
- add ONNX runtime support with image segmentation capabilities - ([a8a05a1](https://github.com/shba007/rune-infer/commit/a8a05a12754a9f7c481db18a67ea02e798fe57ac)) - Shirsendu Bairagi
- add model registry functionality to dashboard - ([7cf8d36](https://github.com/shba007/rune-infer/commit/7cf8d368b4e33de685bab0668fbf5ae290f04579)) - Shirsendu Bairagi
- add support for portrait matting in ONNX inference engine - ([a35f0fe](https://github.com/shba007/rune-infer/commit/a35f0fec80ffeab89bac0447fb9a0793560f24c4)) - Shirsendu Bairagi
- implement embedding host configuration and model installation for Windows - ([bf60930](https://github.com/shba007/rune-infer/commit/bf60930273b4a29fbe28d5c5f01fdbaf3ffb8f95)) - Shirsendu Bairagi
- add conditional compilation for MATTING_GPU_ARENA_BYTES on Windows - ([c046370](https://github.com/shba007/rune-infer/commit/c0463707f85cd2d3b0e58b4d37f95dfd8e64cd47)) - Shirsendu Bairagi
- add local server management and model candidate selection - ([6f12e5a](https://github.com/shba007/rune-infer/commit/6f12e5a4bf70435bb7da1c44c07c557eb762e2e9)) - Shirsendu Bairagi
- enhance prompt preparation with validation schema support and update tests - ([ed60638](https://github.com/shba007/rune-infer/commit/ed6063814a98acf50058d9718f621418df0a2bb5)) - Shirsendu Bairagi
- add tool diagnostic functions for enhanced result analysis and logging - ([e117314](https://github.com/shba007/rune-infer/commit/e117314ea72c5eea42a5bbc37fa76ee25258d952)) - Shirsendu Bairagi
- enhance tool diagnostic functions to include detailed metadata and reasoning support - ([397e283](https://github.com/shba007/rune-infer/commit/397e283440daf64ee369abab7547d42673074d20)) - Shirsendu Bairagi
- add catalog management functionality with API endpoints for reading and writing catalog data - ([03393d7](https://github.com/shba007/rune-infer/commit/03393d7442724286992b9924028bcd32849348d8)) - Shirsendu Bairagi
- enhance embedding functionality with worker contract and catalog management support - ([b037ce1](https://github.com/shba007/rune-infer/commit/b037ce16eb176ff7d24e62c5a20b5e8a3d6743ab)) - Shirsendu Bairagi
- add roles endpoint for management and implement role retrieval logic - ([38baec3](https://github.com/shba007/rune-infer/commit/38baec3a7377a7d711da5522f013e3d5d3c4bc37)) - Shirsendu Bairagi
- integrate no_window function to suppress window creation for nvidia-smi commands - ([56a842a](https://github.com/shba007/rune-infer/commit/56a842a01baaf7f6327bf52a4830a8c2a8982fd8)) - Shirsendu Bairagi
- (**api**) add model icon retrieval and management model removal endpoint - ([a829306](https://github.com/shba007/rune-infer/commit/a829306457db258cf722ecec980224e354998142)) - Shirsendu Bairagi
- (**api**) add load and unload model endpoints with residency handling - ([66e4f02](https://github.com/shba007/rune-infer/commit/66e4f0231d7bf3b0ac28e86eb92e13c2a44d0304)) - Shirsendu Bairagi
- (**model-converter**) add GPU worker and validation tools - ([6c621a9](https://github.com/shba007/rune-infer/commit/6c621a993a09fdd327ba4a365a091f8ca0fd9df2)) - Shirsendu Bairagi
- update model registry and add benchmark metrics - ([c1b4daa](https://github.com/shba007/rune-infer/commit/c1b4daa91783a79befebd515db4ccf6c2221a0c0)) - Shirsendu Bairagi
- add engine release check endpoint and related functionality - ([721bc51](https://github.com/shba007/rune-infer/commit/721bc51ba10fdc9efed1702fede619e3693c6fac)) - Shirsendu Bairagi
- add engine installation management and related endpoints - ([c0266f8](https://github.com/shba007/rune-infer/commit/c0266f85ef5959930fbd875f2d0e6410cd376d0a)) - Shirsendu Bairagi
- add cactus runtime to engine registry with multi-platform support - ([81c9fdc](https://github.com/shba007/rune-infer/commit/81c9fdc77f797aeb3c5d363a34e27806ccb0197c)) - Shirsendu Bairagi
- enhance local model deserialization to support array and object formats - ([d652057](https://github.com/shba007/rune-infer/commit/d652057b4d44f04af2b66d037a2fb87679679b59)) - Shirsendu Bairagi
- add model candidates endpoint and related functionality for management - ([a433907](https://github.com/shba007/rune-infer/commit/a433907e3ec984fc3d8e6700d3352001b4b6980b)) - Shirsendu Bairagi
- add model download and scan endpoints with management functionality - ([31d958c](https://github.com/shba007/rune-infer/commit/31d958c43e62b843aefeb1724a6c82fd6e1a296f)) - Shirsendu Bairagi
- implement model installation lock to prevent concurrent installations - ([cec1f5f](https://github.com/shba007/rune-infer/commit/cec1f5fa6cd2cee03e61c3155678b7a81c8e8f6e)) - Shirsendu Bairagi
- add cancellation functionality for engine installation and update operations - ([ff269ce](https://github.com/shba007/rune-infer/commit/ff269ce379314c951191f4b22abb07f17d6d8d60)) - Shirsendu Bairagi
- add video generation functionality - ([5cfb838](https://github.com/shba007/rune-infer/commit/5cfb838117112ab7cb182b4dd278d7a7bdb6e2a5)) - Shirsendu Bairagi
- add support for LTX-2 model paths and update model registry - ([fad04e7](https://github.com/shba007/rune-infer/commit/fad04e722327d39deae6880e086d1e5572ab1a20)) - Shirsendu Bairagi
- Introduce GPU and native model conversion checks - ([dd9d032](https://github.com/shba007/rune-infer/commit/dd9d032fe5c178c452003185767e7a7e5c9ad42b)) - Shirsendu Bairagi
- enhance RAM management and model configuration - ([d35cde3](https://github.com/shba007/rune-infer/commit/d35cde3a4e689995eb8f9e9eb100000c584854e3)) - Shirsendu Bairagi
- add client disconnect handling and enhance model management features - ([397375f](https://github.com/shba007/rune-infer/commit/397375f2e63f409db25c27e75aec35edae04dfa9)) - Shirsendu Bairagi
- enhance sd-server process management and video job handling - ([e6870e6](https://github.com/shba007/rune-infer/commit/e6870e67335c8e9b14a0cf19c72c3ead368db2b7)) - Shirsendu Bairagi
- enhance model capability validation and task allowance - ([f9da5dc](https://github.com/shba007/rune-infer/commit/f9da5dcc9353f2ecb7ae7ace23d81a20dced0892)) - Shirsendu Bairagi
- add image classification task and related structures - ([22c60a9](https://github.com/shba007/rune-infer/commit/22c60a97a6eae4b1dfd064e679bb60191ac0dd81)) - Shirsendu Bairagi
- Introduce ONNX metadata and runtime management - ([1796368](https://github.com/shba007/rune-infer/commit/1796368dba7b2bf2cb031f81d0c43f9ebbc99053)) - Shirsendu Bairagi
- add gemini 4 neon model with multimodal capabilities to catalog and registry - ([5ff0dd0](https://github.com/shba007/rune-infer/commit/5ff0dd0ab739177dbc851e28b006cfd74af1fece)) - Shirsendu Bairagi
- add wake word detection engine and related types - ([c609c78](https://github.com/shba007/rune-infer/commit/c609c784513d88edf09e089fe1b3421226675ea2)) - Shirsendu Bairagi
- enhance model loading and detection capabilities with age-gender support and error handling - ([b7723b9](https://github.com/shba007/rune-infer/commit/b7723b9b7577117222725881ec2cc9f5acee59a4)) - Shirsendu Bairagi
- add GNM Head v3.0 mesh generation capabilities and related types - ([987d83b](https://github.com/shba007/rune-infer/commit/987d83bfe71e8324d03606877037adaa8b7b4081)) - Shirsendu Bairagi
- add RealDenseFace model with UV asset support and depth estimation capabilities - ([52a17a8](https://github.com/shba007/rune-infer/commit/52a17a87fdc280087f60f3e6abc50c4d6cae0bb8)) - Shirsendu Bairagi
- implement Cloudflare Quick Tunnel support and enhance health check responses - ([e3d1433](https://github.com/shba007/rune-infer/commit/e3d143359beef02ca69b1b74074570775de4c409)) - Shirsendu Bairagi
- add minimax H3-Image LoRA and Ternary Bonsai models to the registry - ([4cf0a1b](https://github.com/shba007/rune-infer/commit/4cf0a1be0890ae7324e1f329845fcf30f41237a5)) - Shirsendu Bairagi
- Introduce Baselabs Bison decision model and related changes - ([617d131](https://github.com/shba007/rune-infer/commit/617d13107e160a28a6e6e5a74561cd667645a2fe)) - Shirsendu Bairagi
- update model registry and tests for release date handling and version updates - ([a8d4af5](https://github.com/shba007/rune-infer/commit/a8d4af5a25561e4bf47ebdb32b906680b193992a)) - Shirsendu Bairagi
- add Sherpa ONNX engine for wake word detection - ([6729ca7](https://github.com/shba007/rune-infer/commit/6729ca7ab1be45f19bf47ccdcbb5817958bc5a01)) - Shirsendu Bairagi
- refactor server configuration management and remove deprecated defaults.json - ([8c501d7](https://github.com/shba007/rune-infer/commit/8c501d754b0c01b930e1c4f01cfac8c5cb7905c0)) - Shirsendu Bairagi
- enhance tool call handling and validation in chat stream - ([fe6dd0c](https://github.com/shba007/rune-infer/commit/fe6dd0c20200462915cf88b0a1198f2d2290fad3)) - Shirsendu Bairagi
- add unsloth support for audio and whisper engines - ([514f01c](https://github.com/shba007/rune-infer/commit/514f01c941a4f83c031529d2a5df40dd070bebbf)) - Shirsendu Bairagi
- rename verified_models to preferred_models and update related logic in sd-server - ([8da4d35](https://github.com/shba007/rune-infer/commit/8da4d35ecf6037de0c97cb548415f65132a414e8)) - Shirsendu Bairagi
- add Basalt vision engine and tokenizer support - ([8fd850f](https://github.com/shba007/rune-infer/commit/8fd850fe71c233059ad01a50d59f8f4f4ac50d43)) - Shirsendu Bairagi
- add live dialogue support with speech.cpp engine - ([63712ca](https://github.com/shba007/rune-infer/commit/63712cab4e092db2b44869cbffb41d49baadf457)) - Shirsendu Bairagi
- implement model storage management and telemetry enhancements - ([6dbbbb3](https://github.com/shba007/rune-infer/commit/6dbbbb3fdc9365e1be02d2416eef9a0a73656fc7)) - Shirsendu Bairagi
- enhance model management and dashboard with installation tracking - ([fc8917e](https://github.com/shba007/rune-infer/commit/fc8917e21ea1114f156e43c89886dee5c8a4f3ae)) - Shirsendu Bairagi
- enhance Qwen4 model to support image and text interactions - ([822ac93](https://github.com/shba007/rune-infer/commit/822ac9398f42bb8e591c9d2d54f9543a87457aca)) - Shirsendu Bairagi
- (**security**) add model security scanner for GGUF and local AI models - ([fd5a654](https://github.com/shba007/rune-infer/commit/fd5a6543f71b75c556b103bcee69f6c4b84945d9)) - Shirsendu Bairagi
- update demos and models for enhanced multi-engine support and remove deprecated components - ([df85477](https://github.com/shba007/rune-infer/commit/df85477746739b306477dea598da8778d8324d72)) - Shirsendu Bairagi
- add Qwen4 model support and update API definitions for worker management - ([310d0f9](https://github.com/shba007/rune-infer/commit/310d0f99408857b9d6bee8b9028e1d09c6053666)) - Shirsendu Bairagi
- implement embedding pool functionality and enhance worker management - ([fc7ea44](https://github.com/shba007/rune-infer/commit/fc7ea44935be30261d2968cf5383dedf494e15f7)) - Shirsendu Bairagi
- add video matting support to inference engine - ([6f5029a](https://github.com/shba007/rune-infer/commit/6f5029ae8d007c2898a5f24f46ab25630c230aa0)) - Shirsendu Bairagi
- add default image size support and new models to configuration - ([c44223c](https://github.com/shba007/rune-infer/commit/c44223c11b3db1ae7350004b9e47a8e3bb8ffb4f)) - Shirsendu Bairagi
- enhance model management by excluding missing local assets and updating model path handling - ([b82ab82](https://github.com/shba007/rune-infer/commit/b82ab82df8f0f8f17c2488d912d2f6a46921bab1)) - Shirsendu Bairagi
- enhance telemetry and request tracing capabilities - ([bb3126d](https://github.com/shba007/rune-infer/commit/bb3126d050b908ee52e24b9c62bed5846ce10f16)) - Shirsendu Bairagi
- enhance unsloth sd-server integration with improved binary validation and error handling - ([e00c3ca](https://github.com/shba007/rune-infer/commit/e00c3cab8ebead689fdb95efea99bb0a4c187ac7)) - Shirsendu Bairagi
- add multi-master routing, warm placement, and web dashboard - ([ec24480](https://github.com/shba007/rune-infer/commit/ec24480c9609bec79df19d014e5f77e45f57b459)) - Shirsendu Bairagi
- implement model validation and support functions in the model registry - ([faea25f](https://github.com/shba007/rune-infer/commit/faea25f846ddf567c4df342813db7b9f18dbdcf0)) - Shirsendu Bairagi
- add Muse Glimmer model and update Whisper integration - ([8effb9b](https://github.com/shba007/rune-infer/commit/8effb9b8bfa229bb37649378389e12f87cd84906)) - Shirsendu Bairagi
- redesign dashboard, add master routing/resources and drop NetBird tunnel - ([14f4b00](https://github.com/shba007/rune-infer/commit/14f4b004f2ac31ae0f1b3852019d1ab8af6c929f)) - Shirsendu Bairagi
- add woof engine and improve sd-server video encoder detection - ([5877973](https://github.com/shba007/rune-infer/commit/58779731ae8598af1b697ac1020e9728a7adb507)) - Shirsendu Bairagi
- add model and engine updates, more image models and env-based addresses - ([7781929](https://github.com/shba007/rune-infer/commit/7781929e50a9a350ba7012655a826c0b0fd3106d)) - Shirsendu Bairagi
- load vision projectors on GPU by default and add monorepo migration doc - ([f8f32b6](https://github.com/shba007/rune-infer/commit/f8f32b63c90d50af3c1847f56b88903aab1f7bdb)) - Shirsendu Bairagi
- add image-to-video animation, update installers and remove playground - ([05db488](https://github.com/shba007/rune-infer/commit/05db48897dd6e51e1ffa411b19a04c396cdf4fac)) - Shirsendu Bairagi
- migrate master to Nuxt, dashboard to Vue packages/ui and add Tauri worker app - ([502afb0](https://github.com/shba007/rune-infer/commit/502afb029dbb29a489921540f308abe3b526b31e)) - Shirsendu Bairagi
- choose the worker's model and engine folders, and remove stale files - ([b733b91](https://github.com/shba007/rune-infer/commit/b733b919fe44ee8d5d2b5af0da3f7e78021fb8ca)) - Shirsendu Bairagi
- add folder scanning for models and update UI components to reflect changes - ([ff6e964](https://github.com/shba007/rune-infer/commit/ff6e9644abdf81403df54c5ca7624f2823ff8499)) - Shirsendu Bairagi

#### 🐛 Bug Fixes
- (**config**) update server port and adjust model parameters for improved performance - ([3e22a17](https://github.com/shba007/rune-infer/commit/3e22a17d6aca1ce824ec8e8f98934a5354f388b5)) - Shirsendu Bairagi
- update actions/checkout and other dependencies in workflows, upgraded performence of model load/unload - ([37c5f80](https://github.com/shba007/rune-infer/commit/37c5f80b71ffe57b5844483494f7aa3d4e386662)) - Shirsendu Bairagi
- (**engine**) eliminate blocking runtime drop panic in async context - ([07a1f7c](https://github.com/shba007/rune-infer/commit/07a1f7c0c9ef4112dfae4823be2ac1c0b320f796)) - Shirsendu Bairagi
- update changelog retrieval to read only HEAD for CI compatibility - ([749d710](https://github.com/shba007/rune-infer/commit/749d7102029a19c8d99b6296a7b7a9160af640c3)) - Shirsendu Bairagi
- update context_length to -1 and adjust JSON schema structure in responses - ([a99d808](https://github.com/shba007/rune-infer/commit/a99d8088373b94aa741b00eda15e34f7e07a04f8)) - Shirsendu Bairagi
- ci pipeline - ([74f8dda](https://github.com/shba007/rune-infer/commit/74f8ddada457161f2f6930a16babd3da252d699c)) - Shirsendu Bairagi
- model installation issue - ([24b5e64](https://github.com/shba007/rune-infer/commit/24b5e643e0b851e29306befe0451bf5c026dda02)) - Shirsendu Bairagi
- engine compatilbilty, reasoning consistency - ([b602b97](https://github.com/shba007/rune-infer/commit/b602b972e41d4f32c99d69a8af2e07a997877023)) - Shirsendu Bairagi
- satisfy Rust 1.101 clippy lints - ([6f27098](https://github.com/shba007/rune-infer/commit/6f27098cf3f8735617d01c2b8028d1ef28b6d33c)) - Shirsendu Bairagi
- build on macOS and drop Intel Mac releases - ([3a0f082](https://github.com/shba007/rune-infer/commit/3a0f082ff6ef7577cd7c70128c61693a4ac49c2b)) - Shirsendu Bairagi
- (**engines**) retry new engine folder rename on Windows file lock - ([1853507](https://github.com/shba007/rune-infer/commit/1853507510da60f84398221ac04c51c9738f90d3)) - Shirsendu Bairagi

#### ⚡ Performance
- (**inference**) optimize token speed and prevent VRAM PCIe spill with Flash Attention and smart context budgeting - ([807e5b7](https://github.com/shba007/rune-infer/commit/807e5b724181308cc2d49d782ffb0cddd10dac29)) - Shirsendu Bairagi

#### 🚜 Refactoring
- model discovery and setup wizard - ([0363dbf](https://github.com/shba007/rune-infer/commit/0363dbfe0d309d92612c6efa4bfed476940f12da)) - Shirsendu Bairagi
- image generation and processing handlers to use ModelExecutionGate for engine loading and task execution - ([6fce72f](https://github.com/shba007/rune-infer/commit/6fce72fad50e88c28609c5b265122ca35067135c)) - Shirsendu Bairagi
- model capabilities and projector handling for Omni families - ([732128f](https://github.com/shba007/rune-infer/commit/732128f463fafb2416ddaa07d4a88af53aa55cf5)) - Shirsendu Bairagi
- setup wizard and improve CLI experience - ([b0c2054](https://github.com/shba007/rune-infer/commit/b0c2054bf83b4c8f4745ee0561ba74d911567567)) - Shirsendu Bairagi
- engine installation and inference checks in setup module - ([5c627b6](https://github.com/shba007/rune-infer/commit/5c627b602e606e86c0c498b166d249bc73c4ab3b)) - Shirsendu Bairagi
- engine installation and download processes - ([8d2b6ac](https://github.com/shba007/rune-infer/commit/8d2b6ac6730fb98e4ce8ca2f13607884ec8ed9e6)) - Shirsendu Bairagi
- engine binary resolution and update handling - ([5b9f3ae](https://github.com/shba007/rune-infer/commit/5b9f3ae8f611c8fa38e4caa1f89575cd95dbfe7a)) - Shirsendu Bairagi
- inference engine loading and task validation - ([9d2a93f](https://github.com/shba007/rune-infer/commit/9d2a93fae9d915bfcb6949ed5d127eb75e40653c)) - Shirsendu Bairagi
- cloud registry handling and improve setup functions - ([b38110a](https://github.com/shba007/rune-infer/commit/b38110a1e5943bcb376f099ddf2a000e08692477)) - Shirsendu Bairagi
- remove unnecessary cfg attributes from ONNX file parsing functions - ([700509e](https://github.com/shba007/rune-infer/commit/700509ef427d1c9f047ab65fb80ccfea036ce69a)) - Shirsendu Bairagi
- model IDs and paths in tests for consistency - ([dd3cdbd](https://github.com/shba007/rune-infer/commit/dd3cdbd6bfe779298fd5f6f6b9a6208c0b5fbb68)) - Shirsendu Bairagi
- remove Cocogitto release policy documentation from the repository - ([8e9dbe0](https://github.com/shba007/rune-infer/commit/8e9dbe00aa8f4d7bb6c438acbbe3344cb00e9e2c)) - Shirsendu Bairagi
- remove 'modality' field from multiple model entries in catalog.json - ([66dc1b9](https://github.com/shba007/rune-infer/commit/66dc1b9ebf48408147b44d70c6488109110a21fc)) - Shirsendu Bairagi
- remove conditional compilation for installed_revision function - ([d638507](https://github.com/shba007/rune-infer/commit/d638507598f96bd2f2df55288c2c743eb5e5e1c0)) - Shirsendu Bairagi
- engine release handling and update logic - ([404c85a](https://github.com/shba007/rune-infer/commit/404c85a1008b1d8f3cc303f1df45f1318718c2b1)) - Shirsendu Bairagi
- tests to remove redundant comments and improve clarity - ([b3a366e](https://github.com/shba007/rune-infer/commit/b3a366ed01544019bc6a923208fb92a24ab182be)) - Shirsendu Bairagi
- remove unused functions and clean up code across multiple modules - ([9a4c4aa](https://github.com/shba007/rune-infer/commit/9a4c4aa679267f626721c6c7910b2156c2493d12)) - Shirsendu Bairagi
- engine installation and update logic; enhance Lora support in SD server - ([1942405](https://github.com/shba007/rune-infer/commit/19424053c23a460c7e449497edc3972ce7bc256b)) - Shirsendu Bairagi
- model identifiers and enhance storage management in TUI - ([6aff79c](https://github.com/shba007/rune-infer/commit/6aff79c5173b29508ddbd9cd00d635b4adcfac16)) - Shirsendu Bairagi
- context handling and memory allocation in model setup - ([7de7ffc](https://github.com/shba007/rune-infer/commit/7de7ffc0a3276af8d7e3873a1da0c87e33939591)) - Shirsendu Bairagi
- health and liveness probe tests to use updated endpoints - ([c3665d4](https://github.com/shba007/rune-infer/commit/c3665d4b28116f33821787df39c04138e07c47ad)) - Shirsendu Bairagi
- code structure for improved readability and maintainability - ([528c2a9](https://github.com/shba007/rune-infer/commit/528c2a9143342925e159c6ee52f0a51de5f32e1e)) - Shirsendu Bairagi
- model registry and routing for worker registration - ([7a29c8c](https://github.com/shba007/rune-infer/commit/7a29c8c700a8199c7d3b29a2afe84b246056bbe8)) - Shirsendu Bairagi
- update schema handling across various components - ([befe2d6](https://github.com/shba007/rune-infer/commit/befe2d6b67b639d9716dd443f09ccef13747d080)) - Shirsendu Bairagi
- deployment workflow and enhance image publishing - ([8dcf941](https://github.com/shba007/rune-infer/commit/8dcf9417ee7ed5ea3dbbaa0e4b9ea4413b3939ce)) - Shirsendu Bairagi
- ONNX engine Remove wake word support and related components - ([942f8c3](https://github.com/shba007/rune-infer/commit/942f8c3675648837406eca6818eb93e6bc50e534)) - Shirsendu Bairagi
- consolidate auth keys to RUNE_API_KEY and RUNE_WORKER_KEY - ([9f7a0bb](https://github.com/shba007/rune-infer/commit/9f7a0bb6c6f2f5008d417c9ab069d17195020a63)) - Shirsendu Bairagi
- move worker into crates/rune-infer and crates/worker-server, drop installers - ([2495c1e](https://github.com/shba007/rune-infer/commit/2495c1e35652e4c8128855cdd8159071966fcdba)) - Shirsendu Bairagi

#### 📚 Documentation
- document arm64 support and the remaining x64-only engine fallbacks - ([e358315](https://github.com/shba007/rune-infer/commit/e358315b6f0290f2a2aa05252e542ce980feeb62)) - Shirsendu Bairagi

#### 🧪 Testing
- update assertions to use canonical paths and platform-specific messages - ([128d9d9](https://github.com/shba007/rune-infer/commit/128d9d9f72bc572b7ab6f5ca8ea5880339f08fa7)) - Shirsendu Bairagi

#### 🤖 Continuous Integration
- (**release**) add linux-arm64 and windows-arm64 builds, fix retired macOS runner - ([4ca6cfa](https://github.com/shba007/rune-infer/commit/4ca6cfa0e47659ddca7afb7202c836664e57bc28)) - Shirsendu Bairagi

#### ⚙️ Miscellaneous
- (**install**) make install.sh executable and pin shell scripts to LF - ([fee1679](https://github.com/shba007/rune-infer/commit/fee16797e106f1d4c44a0db8b41badbbfc3a8935)) - Shirsendu Bairagi
- update model versions and release tags in registry - ([b58c51a](https://github.com/shba007/rune-infer/commit/b58c51ad7f836743c23c2e958a70a7191a220b6c)) - Shirsendu Bairagi
- updated .gitignore - ([4c57520](https://github.com/shba007/rune-infer/commit/4c575201b90ac778aa46d2705b183419b4b758d5)) - Shirsendu Bairagi
- reorganize docs, Postman workspace, prod compose and betterleaks hooks - ([1495808](https://github.com/shba007/rune-infer/commit/14958084a0c70f9859135e7e9a29c7e9a11f2375)) - Shirsendu Bairagi
- add Muse Glimmer CHiPS V2 model, raise idle unload and sync Postman - ([f987124](https://github.com/shba007/rune-infer/commit/f987124debf456e8291f3cf350bdd83d16cc5e25)) - Shirsendu Bairagi

- - -

## [v0.28.1](https://github.com/shba007/rune-infer/compare/v0.28.0..v0.28.1) - 2026-12-28

#### 🐛 Bug Fixes
- build on macOS and drop Intel Mac releases - ([a026f3c](https://github.com/shba007/rune-infer/commit/a026f3c1fd1bcb910e964a21e8f63c2abc70c0a1)) - Shirsendu Bairagi

#### ⚙️ Miscellaneous
- add Muse Glimmer CHiPS V2 model, raise idle unload and sync Postman - ([835ff10](https://github.com/shba007/rune-infer/commit/835ff101abf750b331f1f0171bdb7fee6a12cfb1)) - Shirsendu Bairagi

- - -

## [v0.28.0](https://github.com/shba007/rune-infer/compare/v0.27.0..v0.28.0) - 2026-12-28

#### 🚀 Features
- redesign dashboard, add master routing/resources and drop NetBird tunnel - ([5be9860](https://github.com/shba007/rune-infer/commit/5be9860800285fcf500ee321f6576d490878b4c2)) - Shirsendu Bairagi
- add woof engine and improve sd-server video encoder detection - ([cf924bb](https://github.com/shba007/rune-infer/commit/cf924bbd21f3e331f10eba2de42972eac8bfbd28)) - Shirsendu Bairagi
- add model and engine updates, more image models and env-based addresses - ([8494b2d](https://github.com/shba007/rune-infer/commit/8494b2d2d4d189c0dec147d53d8a03c93c2e97a4)) - Shirsendu Bairagi

#### 🐛 Bug Fixes
- satisfy Rust 1.101 clippy lints - ([c5d1d48](https://github.com/shba007/rune-infer/commit/c5d1d482c11b43052a5d577dc8f19314a814cbff)) - Shirsendu Bairagi

#### ⚙️ Miscellaneous
- updated .gitignore - ([e75cba8](https://github.com/shba007/rune-infer/commit/e75cba82d6b5fbc13ce79998d8b7ab9563c39bfb)) - Shirsendu Bairagi
- reorganize docs, Postman workspace, prod compose and betterleaks hooks - ([a8cbbc6](https://github.com/shba007/rune-infer/commit/a8cbbc63ba3add8215c3cac468303fa84d50efd9)) - Shirsendu Bairagi

- - -

## [v0.27.0](https://github.com/shba007/rune-infer/compare/v0.26.0..v0.27.0) - 2026-12-19

#### 🚀 Features
- add Muse Glimmer model and update Whisper integration - ([eced945](https://github.com/shba007/rune-infer/commit/eced945ead1f8928e4a2d856a11d41748dae6b51)) - Shirsendu Bairagi

- - -

## [v0.26.0](https://github.com/shba007/rune-infer/compare/v0.25.1..v0.26.0) - 2026-12-18

#### 🚀 Features
- implement model validation and support functions in the model registry - ([5528189](https://github.com/shba007/rune-infer/commit/552818938e601345f3731332d5ce746b6249e185)) - Shirsendu Bairagi

#### 🐛 Bug Fixes
- engine compatilbilty, reasoning consistency - ([a9abe95](https://github.com/shba007/rune-infer/commit/a9abe9518f91da95b9f2b860a59298a285e21ec0)) - Shirsendu Bairagi

- - -

## [v0.25.1](https://github.com/shba007/rune-infer/compare/v0.25.0..v0.25.1) - 2026-12-16

#### 🐛 Bug Fixes
- model installation issue - ([35bfc3e](https://github.com/shba007/rune-infer/commit/35bfc3e82675cf91cd8e8876c495b32394d2cf88)) - Shirsendu Bairagi

- - -

## [v0.25.0](https://github.com/shba007/rune-infer/compare/v0.24.0..v0.25.0) - 2026-12-16

#### 🚀 Features
- add multi-master routing, warm placement, and web dashboard - ([c4d4579](https://github.com/shba007/rune-infer/commit/c4d4579837dd35c32bac686d7e6dfd22dc57d428)) - Shirsendu Bairagi

- - -

## [v0.24.0](https://github.com/shba007/rune-infer/compare/v0.23.0..v0.24.0) - 2026-12-16

#### 🚀 Features
- add Qwen4 model support and update API definitions for worker management - ([a2a1f9d](https://github.com/shba007/rune-infer/commit/a2a1f9d36175ea1927a5a2c29f21b5b0a5034e97)) - Shirsendu Bairagi
- implement embedding pool functionality and enhance worker management - ([b53b8b3](https://github.com/shba007/rune-infer/commit/b53b8b3450ef3aeaae885222ed7076c826925667)) - Shirsendu Bairagi
- add video matting support to inference engine - ([6895a7c](https://github.com/shba007/rune-infer/commit/6895a7cc7b69858486e69333f44489630fb785d0)) - Shirsendu Bairagi
- add default image size support and new models to configuration - ([87f6e19](https://github.com/shba007/rune-infer/commit/87f6e1951c3e4ed159df1a07dd8f3d3939b90756)) - Shirsendu Bairagi
- enhance model management by excluding missing local assets and updating model path handling - ([43a4d65](https://github.com/shba007/rune-infer/commit/43a4d65f996fe9c0a070f03db76d5100a4cfa2f1)) - Shirsendu Bairagi
- enhance telemetry and request tracing capabilities - ([f912b64](https://github.com/shba007/rune-infer/commit/f912b64aae66de9f87d34b273486f853b82f0209)) - Shirsendu Bairagi
- enhance unsloth sd-server integration with improved binary validation and error handling - ([97c9a40](https://github.com/shba007/rune-infer/commit/97c9a40616a2756aba28b5b6003c6e121c36b935)) - Shirsendu Bairagi

#### 🐛 Bug Fixes
- ci pipeline - ([42107d2](https://github.com/shba007/rune-infer/commit/42107d26af002d7c85b020a953e6ab755e1e372b)) - Shirsendu Bairagi

#### ⚙️ Miscellaneous
- update model versions and release tags in registry - ([50ed170](https://github.com/shba007/rune-infer/commit/50ed170b9a2a5cf39f6cf38772ff1445cd70f2db)) - Shirsendu Bairagi

- - -

## [v0.23.0](https://github.com/shba007/rune-infer/compare/v0.22.0..v0.23.0) - 2026-12-06

#### 🚀 Features
- enhance model management and dashboard with installation tracking - ([b2e521f](https://github.com/shba007/rune-infer/commit/b2e521f17badc076711b10142269463574178f8a)) - Shirsendu Bairagi
- enhance Qwen4 model to support image and text interactions - ([7360339](https://github.com/shba007/rune-infer/commit/7360339d94cda59a5003b4eac28b2645a8e10f88)) - Shirsendu Bairagi
- (**security**) add model security scanner for GGUF and local AI models - ([bf874a1](https://github.com/shba007/rune-infer/commit/bf874a131617c9663f07c47f28b75c30f2092c50)) - Shirsendu Bairagi
- update demos and models for enhanced multi-engine support and remove deprecated components - ([5cf1d0e](https://github.com/shba007/rune-infer/commit/5cf1d0e5d7538d815d9b9985134dc76d7e24e351)) - Shirsendu Bairagi

#### 🚜 Refactoring
- deployment workflow and enhance image publishing - ([36eec2d](https://github.com/shba007/rune-infer/commit/36eec2dc4ce9cf61c078d0c21f72d7c4751a4ac4)) - Shirsendu Bairagi
- ONNX engine Remove wake word support and related components - ([a97c338](https://github.com/shba007/rune-infer/commit/a97c338f48047c8290605d719a45a442dec5bc38)) - Shirsendu Bairagi

- - -

## [v0.22.0](https://github.com/shba007/rune-infer/compare/v0.21.0..v0.22.0) - 2026-12-05

#### 🚀 Features
- Introduce ONNX metadata and runtime management - ([df4a58e](https://github.com/shba007/rune-infer/commit/df4a58e2586f7185405d8c0ec0ad0982fcc811a0)) - Shirsendu Bairagi
- add gemini 4 neon model with multimodal capabilities to catalog and registry - ([293a13b](https://github.com/shba007/rune-infer/commit/293a13bb24d4a81b4997ded5fbf4e32306d1600e)) - Shirsendu Bairagi
- add wake word detection engine and related types - ([ee27e9d](https://github.com/shba007/rune-infer/commit/ee27e9db02eb2b9be95f58833141250a1ce035eb)) - Shirsendu Bairagi
- enhance model loading and detection capabilities with age-gender support and error handling - ([5beb390](https://github.com/shba007/rune-infer/commit/5beb3905883af2ca5ed59d248965937e3ad7665e)) - Shirsendu Bairagi
- add GNM Head v3.0 mesh generation capabilities and related types - ([ac00beb](https://github.com/shba007/rune-infer/commit/ac00beb2011bbdac671efa2e5aa25a174079ccf5)) - Shirsendu Bairagi
- add RealDenseFace model with UV asset support and depth estimation capabilities - ([ccfe2ab](https://github.com/shba007/rune-infer/commit/ccfe2ab79f7b63963aa686c15c733799d1927d61)) - Shirsendu Bairagi
- implement Cloudflare Quick Tunnel support and enhance health check responses - ([35d16a5](https://github.com/shba007/rune-infer/commit/35d16a5915eec4decb43c15af559f01b2619847d)) - Shirsendu Bairagi
- add minimax H3-Image LoRA and Ternary Bonsai models to the registry - ([62aad5a](https://github.com/shba007/rune-infer/commit/62aad5a1f559a25f1d7a88feca3c82d518887b63)) - Shirsendu Bairagi
- Introduce Baselabs Bison decision model and related changes - ([af7d8eb](https://github.com/shba007/rune-infer/commit/af7d8eb15b6922ae17e245e94dc30830bf09a666)) - Shirsendu Bairagi
- update model registry and tests for release date handling and version updates - ([682b052](https://github.com/shba007/rune-infer/commit/682b052a52e9eb654fd5823385aa3d24fd665d48)) - Shirsendu Bairagi
- add Sherpa ONNX engine for wake word detection - ([18d8ea6](https://github.com/shba007/rune-infer/commit/18d8ea6fe35f7ce2f6e3b2cff4de18defc06d024)) - Shirsendu Bairagi
- refactor server configuration management and remove deprecated defaults.json - ([e3a8abc](https://github.com/shba007/rune-infer/commit/e3a8abc208600c61b544ccc7aa0a92f97e92bfb9)) - Shirsendu Bairagi
- enhance tool call handling and validation in chat stream - ([803ca29](https://github.com/shba007/rune-infer/commit/803ca293d9ecedea5ae5914f669379f3ee28b64d)) - Shirsendu Bairagi
- add unsloth support for audio and whisper engines - ([92b979b](https://github.com/shba007/rune-infer/commit/92b979bbb3f56d5abed7a942fa43a8a611f9eecf)) - Shirsendu Bairagi
- rename verified_models to preferred_models and update related logic in sd-server - ([e8c67f7](https://github.com/shba007/rune-infer/commit/e8c67f78324fe00f1f9d8fd5ebed4b216ae75800)) - Shirsendu Bairagi
- add Basalt vision engine and tokenizer support - ([7490cb1](https://github.com/shba007/rune-infer/commit/7490cb1ee972751caebceef69067a06121f30348)) - Shirsendu Bairagi
- add live dialogue support with speech.cpp engine - ([c493385](https://github.com/shba007/rune-infer/commit/c49338528bdc03905ab74a50dbb8b443c75556fd)) - Shirsendu Bairagi
- implement model storage management and telemetry enhancements - ([970d131](https://github.com/shba007/rune-infer/commit/970d1313b112a0bbac3891d961f567aec62b2778)) - Shirsendu Bairagi

#### 🚜 Refactoring
- engine installation and update logic; enhance Lora support in SD server - ([4979105](https://github.com/shba007/rune-infer/commit/49791059e30a705768b715c1ac4f0f837cd510d5)) - Shirsendu Bairagi
- model identifiers and enhance storage management in TUI - ([de2849d](https://github.com/shba007/rune-infer/commit/de2849dc68df53b57a926e21e1857a90f477c2af)) - Shirsendu Bairagi
- context handling and memory allocation in model setup - ([a34fe98](https://github.com/shba007/rune-infer/commit/a34fe9871c6b516a1c1ea2a09fbfbe2e4b217b33)) - Shirsendu Bairagi
- health and liveness probe tests to use updated endpoints - ([561337c](https://github.com/shba007/rune-infer/commit/561337c80ce744081ba6fa341a882d2d44b982f6)) - Shirsendu Bairagi
- code structure for improved readability and maintainability - ([e5e328d](https://github.com/shba007/rune-infer/commit/e5e328d6c027513af87aac70ce3ae745729b4f6c)) - Shirsendu Bairagi
- model registry and routing for worker registration - ([58ac237](https://github.com/shba007/rune-infer/commit/58ac23736c686ab1aed6e9d2fb65b95243b3b086)) - Shirsendu Bairagi
- update schema handling across various components - ([846286e](https://github.com/shba007/rune-infer/commit/846286e958b4507fc290cfd77550cc6722b10718)) - Shirsendu Bairagi

- - -

## [v0.21.0](https://github.com/shba007/rune-infer/compare/v0.20.0..v0.21.0) - 2026-11-21

#### 🚀 Features
- (**model-converter**) add GPU worker and validation tools - ([6e06cb1](https://github.com/shba007/rune-infer/commit/6e06cb1c3c76e9d52594db84c0ce856397e53bbc)) - Shirsendu Bairagi
- update model registry and add benchmark metrics - ([178a754](https://github.com/shba007/rune-infer/commit/178a754d4f4d7069ed435a69eb4200277defa081)) - Shirsendu Bairagi
- add engine release check endpoint and related functionality - ([64a2e41](https://github.com/shba007/rune-infer/commit/64a2e4122475d1d57a0040963fec13668f0b65e0)) - Shirsendu Bairagi
- add engine installation management and related endpoints - ([c0f382a](https://github.com/shba007/rune-infer/commit/c0f382a967374d6497fb2f62167102e458923851)) - Shirsendu Bairagi
- add cactus runtime to engine registry with multi-platform support - ([7db4743](https://github.com/shba007/rune-infer/commit/7db47435c307623c84e3936a6c2851fbe9efb829)) - Shirsendu Bairagi
- enhance local model deserialization to support array and object formats - ([07e1fea](https://github.com/shba007/rune-infer/commit/07e1fea92efbeecb49cbcd92018375be06fa101d)) - Shirsendu Bairagi
- add model candidates endpoint and related functionality for management - ([c1c8abe](https://github.com/shba007/rune-infer/commit/c1c8abea3a04160d0769c7bcfc79169556449e6b)) - Shirsendu Bairagi
- add model download and scan endpoints with management functionality - ([5522c5e](https://github.com/shba007/rune-infer/commit/5522c5efee54d8f7a74af9b8d1f36cac7f7cff2a)) - Shirsendu Bairagi
- implement model installation lock to prevent concurrent installations - ([35953b8](https://github.com/shba007/rune-infer/commit/35953b8d2c5998ee23abe48a1bfe702483235ffe)) - Shirsendu Bairagi
- add cancellation functionality for engine installation and update operations - ([040c01d](https://github.com/shba007/rune-infer/commit/040c01df948b0f2c5e2442095db67297cd0ff595)) - Shirsendu Bairagi
- add video generation functionality - ([7af40ed](https://github.com/shba007/rune-infer/commit/7af40edea6e4769d7de97980093cbbbc5075e3ee)) - Shirsendu Bairagi
- add support for LTX-2 model paths and update model registry - ([445eea5](https://github.com/shba007/rune-infer/commit/445eea5061b91b2dd3c725e73dfbea3def73e697)) - Shirsendu Bairagi
- Introduce GPU and native model conversion checks - ([bfab7e9](https://github.com/shba007/rune-infer/commit/bfab7e944ba1b8af5efc40cce1b1289f48e8a4a9)) - Shirsendu Bairagi
- enhance RAM management and model configuration - ([7571f33](https://github.com/shba007/rune-infer/commit/7571f33d490d16221bad86faa0bee1cec7ce01b3)) - Shirsendu Bairagi
- add client disconnect handling and enhance model management features - ([0db3e16](https://github.com/shba007/rune-infer/commit/0db3e16fe6826da2b59db0c09dea40171b581f4b)) - Shirsendu Bairagi
- enhance sd-server process management and video job handling - ([5e7c41e](https://github.com/shba007/rune-infer/commit/5e7c41eeecd04d78371f51dd65343a3b74d2fae2)) - Shirsendu Bairagi
- enhance model capability validation and task allowance - ([caa5965](https://github.com/shba007/rune-infer/commit/caa59658a19ffa85e0cdd952dfeaa37aa737859f)) - Shirsendu Bairagi
- add image classification task and related structures - ([6ba578d](https://github.com/shba007/rune-infer/commit/6ba578d1caeb9a4d6e56265c5cabe0c21c223ef2)) - Shirsendu Bairagi

#### 🚜 Refactoring
- remove Cocogitto release policy documentation from the repository - ([c370be7](https://github.com/shba007/rune-infer/commit/c370be78cf617ac5667f73ced49f545ba86935e0)) - Shirsendu Bairagi
- remove 'modality' field from multiple model entries in catalog.json - ([679f6cd](https://github.com/shba007/rune-infer/commit/679f6cd4bf3312e34ec361fbb84dca798f56ad51)) - Shirsendu Bairagi
- remove conditional compilation for installed_revision function - ([4fa488b](https://github.com/shba007/rune-infer/commit/4fa488b6dec91ca0935b149450a2264f78a80e0f)) - Shirsendu Bairagi
- engine release handling and update logic - ([2723f5c](https://github.com/shba007/rune-infer/commit/2723f5cc7f723efeee5c0392d38989034c8008e4)) - Shirsendu Bairagi
- tests to remove redundant comments and improve clarity - ([b48deea](https://github.com/shba007/rune-infer/commit/b48deea30c3f3f7f4fb12db7c124bc9a129ae8e4)) - Shirsendu Bairagi
- remove unused functions and clean up code across multiple modules - ([c8459c9](https://github.com/shba007/rune-infer/commit/c8459c9bb9253659f109e8ffc34dcbc50dc740ef)) - Shirsendu Bairagi

- - -

## [v0.20.0](https://github.com/shba007/rune-infer/compare/v0.19.0..v0.20.0) - 2026-11-10

#### 🚀 Features
- add catalog management functionality with API endpoints for reading and writing catalog data - ([6b61e9e](https://github.com/shba007/rune-infer/commit/6b61e9e56bc8847d1bfe1d4af7b6d2a159db2977)) - Shirsendu Bairagi
- enhance embedding functionality with worker contract and catalog management support - ([5334525](https://github.com/shba007/rune-infer/commit/5334525fffa176fcda317a8bf9058bae9c736fb0)) - Shirsendu Bairagi
- add roles endpoint for management and implement role retrieval logic - ([d5bd979](https://github.com/shba007/rune-infer/commit/d5bd9796fce1f74d04b397de967c31252eecc31c)) - Shirsendu Bairagi
- integrate no_window function to suppress window creation for nvidia-smi commands - ([1c381fb](https://github.com/shba007/rune-infer/commit/1c381fb58b5797bf9ee89cf8c75a5a11917ed4f9)) - Shirsendu Bairagi
- (**api**) add model icon retrieval and management model removal endpoint - ([b4c804f](https://github.com/shba007/rune-infer/commit/b4c804f6a4461548ad702e42b7b0f4864e92e935)) - Shirsendu Bairagi
- (**api**) add load and unload model endpoints with residency handling - ([5a05a60](https://github.com/shba007/rune-infer/commit/5a05a605be8102350ff8cd7f26852ea1dc311b95)) - Shirsendu Bairagi

#### 🚜 Refactoring
- model IDs and paths in tests for consistency - ([1ebdad6](https://github.com/shba007/rune-infer/commit/1ebdad6e94813b9980584e0797aa9bee48f9459e)) - Shirsendu Bairagi

- - -

## [v0.19.0](https://github.com/shba007/rune-infer/compare/v0.18.0..v0.19.0) - 2026-11-06

#### 🚀 Features
- add local server management and model candidate selection - ([72472c4](https://github.com/shba007/rune-infer/commit/72472c4fbaeac276c028479c99cf687188229811)) - Shirsendu Bairagi
- enhance prompt preparation with validation schema support and update tests - ([745e863](https://github.com/shba007/rune-infer/commit/745e86380427a9d1bbf6399be7fe8f620724093e)) - Shirsendu Bairagi
- add tool diagnostic functions for enhanced result analysis and logging - ([507c7a9](https://github.com/shba007/rune-infer/commit/507c7a94708898a0e72de2ce6e0ddd21ab03f1a0)) - Shirsendu Bairagi
- enhance tool diagnostic functions to include detailed metadata and reasoning support - ([04337e0](https://github.com/shba007/rune-infer/commit/04337e029a0c2fb0737b67f968cae17f98e77ebe)) - Shirsendu Bairagi

- - -

## [v0.18.0](https://github.com/shba007/rune-infer/compare/v0.17.0..v0.18.0) - 2026-11-05

#### 🚀 Features
- Add audio transcription and speech capabilities to LlamaServer and CrispAsr engines - ([85013c4](https://github.com/shba007/rune-infer/commit/85013c4cdfc600551a2d70ef30c7de0fd2caba6e)) - Shirsendu Bairagi
- add audio operations support for speech transcription and translation - ([9984166](https://github.com/shba007/rune-infer/commit/9984166fb4d6d807cd16b63791291218ff8af4be)) - Shirsendu Bairagi
- add support for tool calls and structured output in model configuration - ([11cdd5f](https://github.com/shba007/rune-infer/commit/11cdd5f86bf6756dea71aed1d660439ed5712435)) - Shirsendu Bairagi
- enhance image reference handling in model configuration and API requests - ([52b67df](https://github.com/shba007/rune-infer/commit/52b67dfa095d333d8a16c0869ab2049545f634eb)) - Shirsendu Bairagi
- add audio operations support for transcription in audio upload test - ([69ed6a8](https://github.com/shba007/rune-infer/commit/69ed6a8199ae8dc9fe36234f7c0b59652938b2fe)) - Shirsendu Bairagi
- add ONNX runtime support with image segmentation capabilities - ([4f974d1](https://github.com/shba007/rune-infer/commit/4f974d1a44369e02626b5239924a2a5637e6d7e4)) - Shirsendu Bairagi
- add model registry functionality to dashboard - ([1b7bdd6](https://github.com/shba007/rune-infer/commit/1b7bdd65c4db596c35492b1e5c581cf395be386e)) - Shirsendu Bairagi
- add support for portrait matting in ONNX inference engine - ([853b937](https://github.com/shba007/rune-infer/commit/853b937fc7a04ed330fbecfec1cddb3e6fb44d1a)) - Shirsendu Bairagi
- implement embedding host configuration and model installation for Windows - ([d83272e](https://github.com/shba007/rune-infer/commit/d83272e423ee68dc3cc0dccb57ed6e589622845f)) - Shirsendu Bairagi
- add conditional compilation for MATTING_GPU_ARENA_BYTES on Windows - ([ca10669](https://github.com/shba007/rune-infer/commit/ca10669903404dfb64054eb56a8da65d86f37a6b)) - Shirsendu Bairagi

#### 🚜 Refactoring
- cloud registry handling and improve setup functions - ([64e175f](https://github.com/shba007/rune-infer/commit/64e175f462ff2fbea52aea4580ddfa38771c5e8f)) - Shirsendu Bairagi
- remove unnecessary cfg attributes from ONNX file parsing functions - ([7790947](https://github.com/shba007/rune-infer/commit/7790947dbc0297d4a4ade356c5c459f4613a5cbc)) - Shirsendu Bairagi

- - -

## [v0.17.0](https://github.com/shba007/rune-infer/compare/v0.16.0..v0.17.0) - 2026-10-31

#### 🚀 Features
- implement model load/unload controls in dashboard with user feedback - ([5899fae](https://github.com/shba007/rune-infer/commit/5899fae43d98540605ba434292c2925a5ba6640f)) - Shirsendu Bairagi
- enhance whisper engine release resolution and dashboard update handling - ([515f529](https://github.com/shba007/rune-infer/commit/515f5292a9d767e04d599526ce16d98aef363bd0)) - Shirsendu Bairagi
- add LiteRT depth estimation engine support - ([a116389](https://github.com/shba007/rune-infer/commit/a116389ccebfa7c7a9ccc73114d349c6dde602a0)) - Shirsendu Bairagi
- add depth estimation model and request for LiteRT - ([c927f10](https://github.com/shba007/rune-infer/commit/c927f109561e2cf9d8a66910485d4d2e5d9fe63a)) - Shirsendu Bairagi
- (**model-converter**) implement depth model conversion and validation tools - ([5ae5ec5](https://github.com/shba007/rune-infer/commit/5ae5ec50e702387bcc1e8f6b4db13df9c2d9328d)) - Shirsendu Bairagi
- add GPU support and validation tools for LiteRT model conversion - ([8ac97cc](https://github.com/shba007/rune-infer/commit/8ac97cc1a7c32e27d9111a697b874716d219fc97)) - Shirsendu Bairagi
- (**litert**) add support for GPU execution with LiteRT WebGPU - ([60e5d60](https://github.com/shba007/rune-infer/commit/60e5d60257521a3374fa329356d190b31f8eb8a3)) - Shirsendu Bairagi
- (**sd-server**) add native sampling arguments for compatibility with sd_cpp_extra_args - ([6eef1be](https://github.com/shba007/rune-infer/commit/6eef1bedd4c1ed0727efb22cd82f4f4f5e14f290)) - Shirsendu Bairagi
- (**types**) enhance top_k handling with normalization and custom deserialization - ([390fa59](https://github.com/shba007/rune-infer/commit/390fa593a9e1fbf7551e928c3771850d5c533c89)) - Shirsendu Bairagi
- (**litert**) update depth model profile to enable GPU verification and enhance test coverage - ([b33bc31](https://github.com/shba007/rune-infer/commit/b33bc31aa834997120ab98d913623ab4f3518c69)) - Shirsendu Bairagi

#### 🧪 Testing
- update assertions to use canonical paths and platform-specific messages - ([f5b9bc1](https://github.com/shba007/rune-infer/commit/f5b9bc1776ea04033043650016129473625ed6ea)) - Shirsendu Bairagi

- - -

## [v0.16.0](https://github.com/shba007/rune-infer/compare/v0.15.0..v0.16.0) - 2026-10-30

#### 🚀 Features
- add whispercpp engine support and enhance engine management in tui - ([2b45b2b](https://github.com/shba007/rune-infer/commit/2b45b2b251873c9f6706a14cb13ae43d81054f78)) - Shirsendu Bairagi
- add support for CrispASR engine updates in the dashboard and update logic - ([a32a166](https://github.com/shba007/rune-infer/commit/a32a166c2d2fc7e12587022ba07b67e3e63ea572)) - Shirsendu Bairagi
- refactor engine binary paths to use download::engine_bin() and add installation functionality in the dashboard - ([434a02a](https://github.com/shba007/rune-infer/commit/434a02ad814afcdde337b2449319079b5b02d57b)) - Shirsendu Bairagi
- updated health check examples and model retrieval endpoints - ([bc65206](https://github.com/shba007/rune-infer/commit/bc65206c62453aaa6c1ec87dd8172ca1209acb1c)) - Shirsendu Bairagi
- implement model task verification and update modality handling - ([58f356c](https://github.com/shba007/rune-infer/commit/58f356c9d6d2b5b3a4026294532c27c4c3cf08a6)) - Shirsendu Bairagi
- refuse synthetic encoder output and add related tests - ([6b72e7a](https://github.com/shba007/rune-infer/commit/6b72e7ad3d2ccb5a163899bdea72c0babca3990d)) - Shirsendu Bairagi
- enhance setup process with verified local task metadata and conflict resolution - ([9b0e4bf](https://github.com/shba007/rune-infer/commit/9b0e4bfd6ca0fb61d935fc6c065e435cb680b3b8)) - Shirsendu Bairagi
- add transport doubles and mock app creation for testing - ([58355f6](https://github.com/shba007/rune-infer/commit/58355f60a4f70d66807a4c1a7e3f857228a7fa3b)) - Shirsendu Bairagi

#### 🚜 Refactoring
- engine binary resolution and update handling - ([941d5eb](https://github.com/shba007/rune-infer/commit/941d5eb5984b3a62d4b4de1ce46c5ef351a737db)) - Shirsendu Bairagi
- inference engine loading and task validation - ([2ff01d4](https://github.com/shba007/rune-infer/commit/2ff01d4396c69463ec7d6f066cb85f00feb9299e)) - Shirsendu Bairagi

- - -

## [v0.15.0](https://github.com/shba007/rune-infer/compare/v0.14.0..v0.15.0) - 2026-10-26

#### 🚀 Features
- (**telemetry**) implement complete API body capture and logging middleware - ([8399549](https://github.com/shba007/rune-infer/commit/8399549403652ca67bf08b2e83438dc124c14d58)) - Shirsendu Bairagi

#### 🐛 Bug Fixes
- update context_length to -1 and adjust JSON schema structure in responses - ([927e4b2](https://github.com/shba007/rune-infer/commit/927e4b25e1ca388ae37870df59e9ef6e6714c5fb)) - Shirsendu Bairagi

- - -

## [v0.14.0](https://github.com/shba007/rune-infer/compare/v0.13.0..v0.14.0) - 2026-10-25

#### 🚀 Features
- (**wizard**) enhance engine selection and installation logic - ([ac9c6e0](https://github.com/shba007/rune-infer/commit/ac9c6e0f1c2589f48cd70a68859d1f3c0dbe3f00)) - Shirsendu Bairagi

- - -

## [v0.13.0](https://github.com/shba007/rune-infer/compare/v0.12.0..v0.13.0) - 2026-10-25

#### 🚀 Features
- (**setup**) enhance engine selection logic for local models and wizard - ([45ec7a3](https://github.com/shba007/rune-infer/commit/45ec7a33c4709f9769af3599637ae6765aaafd2c)) - Shirsendu Bairagi

#### 🚜 Refactoring
- engine installation and download processes - ([22edf0b](https://github.com/shba007/rune-infer/commit/22edf0bdf3c8201d7151efb25aa2e0f915645828)) - Shirsendu Bairagi

- - -

## [v0.12.0](https://github.com/shba007/rune-infer/compare/v0.11.0..v0.12.0) - 2026-10-24

#### 🚀 Features
- (**usage**) enhance token usage tracking and telemetry reporting - ([78b0125](https://github.com/shba007/rune-infer/commit/78b0125da5bdb4fbd96d846d2a69b52d90c73f99)) - Shirsendu Bairagi
- Implement cloud model registry and selection in TUI wizard - ([2a76910](https://github.com/shba007/rune-infer/commit/2a76910758d1a76607d4b81a4e33ad5227a37bf7)) - Shirsendu Bairagi

#### 🚜 Refactoring
- engine installation and inference checks in setup module - ([464f517](https://github.com/shba007/rune-infer/commit/464f517923ccdc041e1b93d64408279456df71f7)) - Shirsendu Bairagi

- - -

## [v0.11.0](https://github.com/shba007/rune-infer/compare/v0.10.1..v0.11.0) - 2026-10-24

#### 🚀 Features
- (**telemetry**) implement request lifecycle tracking and telemetry enhancements - ([edc4351](https://github.com/shba007/rune-infer/commit/edc4351b8135bbb760b810574855c734d44e1cd3)) - Shirsendu Bairagi

- - -

## [v0.10.1](https://github.com/shba007/rune-infer/compare/v0.10.0..v0.10.1) - 2026-10-24

#### 🚜 Refactoring
- setup wizard and improve CLI experience - ([b70cdcb](https://github.com/shba007/rune-infer/commit/b70cdcb8d62a83eddd365e260867dd1e87e166de)) - Shirsendu Bairagi

- - -

## [v0.10.0](https://github.com/shba007/rune-infer/compare/v0.9.0..v0.10.0) - 2026-10-24

#### 🚀 Features
- implement self-update functionality for the executable - ([666de06](https://github.com/shba007/rune-infer/commit/666de06ee7eda0452a1da9c12ff04272ee7a6849)) - Shirsendu Bairagi

- - -

## [v0.9.0](https://github.com/shba007/rune-infer/compare/v0.8.0..v0.9.0) - 2026-10-24

#### 🚀 Features
- integrate Cocogitto for changelog generation - ([0806321](https://github.com/shba007/rune-infer/commit/0806321ac97d461856ca6f9e7912783c1a9036b9)) - Shirsendu Bairagi

#### 🐛 Bug Fixes
- update changelog retrieval to read only HEAD for CI compatibility - ([41a244f](https://github.com/shba007/rune-infer/commit/41a244f3ef9df7fa5d3485087900b1e2f77e3835)) - Shirsendu Bairagi

- - -

## [v0.8.0](https://github.com/shba007/rune-infer/compare/v0.7.0..v0.8.0) - 2026-10-24

#### 🚀 Features
- add omni family detection and handling for multimodal models - ([9e5ab31](https://github.com/shba007/rune-infer/commit/9e5ab31d80c44cb799aa812ae9278acec77b14a2)) - Shirsendu Bairagi
- introduce migration inference trial script for local inference post-migration - ([3731c43](https://github.com/shba007/rune-infer/commit/3731c43d235a94ada778e791d930c2f3be1592a3)) - Shirsendu Bairagi
- add xtask for release management and changelog generation - ([5397f0d](https://github.com/shba007/rune-infer/commit/5397f0d2dec18ba47173f40ddbcbb092c261972f)) - Shirsendu Bairagi
- streamline CLI options for server commands and add global flags - ([a75d37f](https://github.com/shba007/rune-infer/commit/a75d37feb73f51edae3086e73e5beec4dbed86da)) - Shirsendu Bairagi
- enhance promotion verification and output handling - ([1d1c08b](https://github.com/shba007/rune-infer/commit/1d1c08b114b55234dd8beae712f0a405b8d0adbb)) - Shirsendu Bairagi
- enhance CI workflow with release metadata validation and classification - ([3757ea8](https://github.com/shba007/rune-infer/commit/3757ea853f9fc7dc725ead85a2a9fc498b3e2d9d)) - Shirsendu Bairagi

#### 🚜 Refactoring
- model capabilities and projector handling for Omni families - ([2162eb5](https://github.com/shba007/rune-infer/commit/2162eb50dc47f2489605d9b34292fd878ea2e689)) - Shirsendu Bairagi

- - -

## [v0.7.0](https://github.com/shba007/rune-infer/compare/v0.6.0..v0.7.0) - 2026-10-21

#### 🚀 Features
- (**inference**) Enhance audio engine with mock model support and command environment configuration - @shba007
- Add support for audio inputs in multimodal chat - @shba007
- Add example and enhance descriptions for chat completions and image grounding requests - @shba007
- (**gateway**) Implement rune studio contract, residency controls, honest usage, and dot TUI - @shba007
- (**gateway**) Implement background preemption, route attribution, and spec TUI - @shba007

#### 🐛 Bug Fixes
- (**engine**) Eliminate blocking runtime drop panic in async context - @shba007

#### 🚜 Refactoring
- Image generation and processing handlers to use ModelExecutionGate for engine loading and task execution - @shba007

- - -

## [v0.6.0](https://github.com/shba007/rune-infer/compare/v0.5.0..v0.6.0) - 2026-10-19

#### 🚀 Features
- Eliminate model load lock contention, enforce bounded SSE backpressure, and fix audio8-asr-infinite model path - @shba007
- Add audio diarization functionality and update models - @shba007
- Add health and readiness endpoints, implement SSRF protection, and enhance model configuration tests - @shba007
- (**inference**) Support per-request thinking mode and reasoning effort controls - @shba007
- (**decision**) Integrate liquid d1-3b multimodal system 1 decision model - @shba007
- (**decision**) Enable native systemone vision ingestion and robust multimodal payload parsing - @shba007

#### 🐛 Bug Fixes
- Update actions/checkout and other dependencies in workflows, upgraded performence of model load/unload - @shba007

#### ⚡ Performance
- (**inference**) Optimize token speed and prevent VRAM PCIe spill with Flash Attention and smart context budgeting - @shba007

- - -

## [v0.5.0](https://github.com/shba007/rune-infer/compare/v0.4.0..v0.5.0) - 2026-10-16

#### 🚀 Features
- Add VRAM budgeting and context sizing engine - @shba007

#### 🚜 Refactoring
- Model discovery and setup wizard - @shba007

- - -

## [v0.4.0](https://github.com/shba007/rune-infer/compare/v0.3.0..v0.4.0) - 2026-10-11

#### 🚀 Features
- (**schema**) Introduce new model registry schema version 2 - @shba007

- - -

## [v0.3.0](https://github.com/shba007/rune-infer/compare/v0.2.0..v0.3.0) - 2026-10-11

#### 🚀 Features
- Add terminal dashboard, setup wizard and installers; honor sampling and idle unload - @shba007

#### 🐛 Bug Fixes
- (**config**) Update server port and adjust model parameters for improved performance - @shba007

#### 📚 Documentation
- Document arm64 support and the remaining x64-only engine fallbacks - @shba007

#### ⚙️ Miscellaneous
- (**install**) Make install.sh executable and pin shell scripts to LF - @shba007

- - -

## [v0.2.0](https://github.com/shba007/rune-infer/compare/v0.1.0..v0.2.0) - 2026-10-07

#### 🚀 Features
- Add NemoSpeechEngine for audio transcription and translation - @shba007

#### 🐛 Bug Fixes
- (**chat**) Regession fix chat completions handler with structured prompts and tool validation - @shba007

- - -

## v0.1.0 - 2026-10-06

#### 🚀 Features
- Init project - @shba007
- Add Qwen2Vl and Qwen35 inference engines with tool call support - @shba007
- Enhance inference engine with tool call support and update model configurations - @shba007
- Enhance model configuration and inference engine - @shba007
- Add support for structured output in chat completions - @shba007
- Add dotenv support for environment variable management and enhance S3 configuration handling - @shba007
- Implement download and extraction utilities for inference engines - @shba007
- Enhance image generation request with additional parameters and structured logging - @shba007
- Add audio transcription and speech synthesis endpoints with CrispASR integration - @shba007
- Add image generation API and media handling - @shba007
- (**api**) Add image generation and moderation endpoints - @shba007
- Add new scripts and update api request examples - @shba007
- Add image captioning and related inference tasks - @shba007
- (**proxy**) Add gemini adapter for chat completions - @shba007
- (**chat**) Enhance chat completion response with reasoning content extraction - @shba007
- (**proxy**) Implement automatic retries for chat completion requests with configurable parameters - @shba007
- (**openrouter**) Add Apodex and Dots3-Note models with configuration parsing and integration tests - @shba007
- (**models**) Add Space Bunny Alpha model with multimodal capabilities - @shba007
- (**hooks**) Add commit-msg and pre-commit hooks for message verification and secret scanning - @shba007
- (**workflows**) Enhance CI/CD configurations for improved deployment and integration - @shba007

#### 🚜 Refactoring
- Inference engine response handling and add usage tracking - @shba007
- Inference engines and introduce process management - @shba007

#### ⚙️ Miscellaneous
- Make cargo-husky hook scripts executable - @shba007
- Add initial_tag configuration for versioning - @shba007
- Update dependencies and improve documentation in docker-compose.yml - @shba007

- - -

Changelog generated by [cocogitto](https://github.com/cocogitto/cocogitto).
