# Changelog
All notable changes to this project will be documented in this file. See [conventional commits](https://www.conventionalcommits.org/) for commit guidelines.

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
