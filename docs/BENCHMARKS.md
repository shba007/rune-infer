# Rune Infer model benchmarks

One page for what each benchmark means and how the catalog models rank. Rules:

- **One benchmark per domain.** Every model of a category is scored on the same benchmark and version for a domain, so rows are directly comparable. Scores of different benchmarks or versions are never mixed in one column.
- **`null` means not scored**, never a guess. The domain stays in `config/catalog.json` (`benchmarks.results[]`) with `"score": null` so every model of a category lists the same domains.
- **Dashboard.** The Models page leaves out scores without a date and a source, except our own dated tests.
- **Provenance.** A score with a `version` and `source_url` was re-checked on the source on `measured_on`. A score with a `null` version was carried over from the earlier catalog and is **unverified**: it predates the version tracking, and may be from an older benchmark version.
- Language-model and vision-language scores are in the catalog. Other categories below show the values already in the catalog that match the proposed benchmark; the rest are `null` until measured. Their catalog entries are not yet converted to `results[]`.
- Benchmark picks other than the Artificial Analysis Intelligence Index v5.0.1 are recommendations. Confirm each is current and not saturated before filling scores.

## 1. Language models (chat, reasoning, coding, tools)

21 models. Models are ordered by score, highest first (all these benchmarks are higher-is-better). `v5.0.1` marks a score re-checked on the Artificial Analysis leaderboard on 2026-11-21; `unverified` marks a carried-over score.

| Domain | Primary benchmark | What it measures |
|---|---|---|
| `overall` | [Artificial Analysis Intelligence Index v5.0.1](https://artificialanalysis.ai/methodology/intelligence-benchmarking) | Composite of nine tests in four equal groups (knowledge work 25%, coding 25%, science 25%, general 25%). 60% of it uses private test sets. |
| `knowledge_work` | [AA-Briefcase v1.1 (Elo)](https://artificialanalysis.ai/evaluations/aa-briefcase) | Realistic multi-week office projects on business documents and tools. The Elo combines rubric pass rate with pairwise analytical-quality and presentation votes (15% of the index). |
| `coding` | [FrontierCode-AA 2.0](https://artificialanalysis.ai/evaluations/) | Hard software tasks on real code (15% of the index). |
| `terminal_agent` | [Terminal-Bench 4.0](https://artificialanalysis.ai/evaluations/) | Completing tasks by working in a shell (10% of the index). |
| `science` | [CritPt v2 (Hard Subset), % solved](https://artificialanalysis.ai/evaluations/critpt-v2?critpt-subset=hard) | Unpublished research-level physics challenges solved with a code tool (10% of the index). |
| `knowledge_reliability` | [AA-Omniscience v1.1](https://artificialanalysis.ai/evaluations/) | Factual recall and hallucination: right answers versus confident wrong ones (15% of the index). |
| `expert_reasoning` | [HLE-Diamond](https://artificialanalysis.ai/evaluations/) | Expert-level questions across fields (10% of the index). |
| `instruction_following` | IFBench | Obeying format and constraint instructions exactly. |
| `tool_calling` | BFCL | Picking the right tool and arguments (Berkeley Function Calling Leaderboard). |
| `long_context` | RULER | Retrieval and reasoning over very long input. |
| `safety_refusal` | XSTest | Over-refusal of harmless requests that look harmful. |
| `chat_preference` | Arena-Hard | Win rate on hard open-ended chat prompts, judged by a model. |
**Where scores come from.** On 2026-11-21 the Artificial Analysis leaderboard gave the `overall` index, the AA-Briefcase table gave `knowledge_work`, and the CritPt v2 Hard Subset chart gave `science`. The other Artificial Analysis evaluation pages (FrontierCode, Terminal-Bench, AA-Omniscience, HLE-Diamond, IFBench, AA-LCR) draw their charts without model names, so no model-by-model score could be read. Those domains stay `null`; they are filled from another published source or by our own run. Only exact model rows count: a variant such as a fine-tune or a different size is never given the base model's score.

### `overall` — Artificial Analysis Intelligence Index v5.0.1

| # | Model | Score | Effort / mode | Runs | Status |
|---|---|---|---|---|---|
| 1 | Gemini 4 Neon (`gemini-4-neon`) | 61 |  | cloud | v5.0.1 |
| 2 | Gemini 4 Carbon (`gemini-4-carbon`) | 60 |  | cloud | v5.0.1 |
| 3 | Gemini 4 Hydrogen (`gemini-4-hydrogen`) | 54 |  | cloud | v5.0.1 |
| 4 | DeepSeek-R1-Distill-Qwen-32B (`deepseek-r1-distill-qwen-32b`) | 44 |  | local | unverified |
| 5 | Gemini 3.8 Flash (Google AI Cloud) (`gemini-3.8-flash`) | 31 |  | cloud | unverified |
| 6 | Gemma 4 12B IT (`gemma-4-12b-it`) | 24.5 |  | local | unverified |
| 7 | MiniCPM-o 4.5 Q8_0 (`minicpm-o-4-5-q8-0`) | 22 |  | local | unverified |
| 8 | Huihui Qwen3.8 27B Abliterated (`huihui-qwen3.8-27b-abliterated`) | 20 |  | local | unverified |
| 9 | Inkling 2 Mini (`inkling-2-mini`) | 20 |  | local | v5.0.1 |
| 10 | Ternary Bonsai-2 27B (`ternary-bonsai-2-27b-pq2-0`) | 18.5 |  | local | unverified |
| 11 | OxCoder 9B (`oxcoder-9b`) | 17.5 |  | local | unverified |
| 12 | SCADcoder Qwen3.5 9B v11 Q5_K_M (`scadcoder-qwen3.5-9b-v11-q5-k-m`) | 16.8 |  | local | unverified |
| 13 | Holo3.1 9B (`holo3.1-9b-q4`) | 15.5 |  | local | unverified |
| 14 | Nemotron 3.5 Super-VL (Free) (`nemotron-3.5-super-vl`) | 14 |  | cloud | v5.0.1 |
| 15 | Qwen3.5 4B Q4 (`qwen3.5-4b-q4`) | 11.5 |  | local | unverified |
| 16 | Liquid AI d1-3B (`liquid-d1-3b`) | 9.8 |  | local | unverified |
| 17 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 8.5 |  | local | unverified |
| 18 | Cactus Needle 3 (`cactus-needle-3`) | 6 |  | local | unverified |
| 19 | Qwen3.5 0.8B (`qwen3.5-0.8b`) | 4.5 |  | local | unverified |

Not scored (`null`): Apodex 1.1 Mini (Free), Dots3-Note Preview (Free).

### `knowledge_work` — AA-Briefcase v1.1 (Elo)

| # | Model | Score | Effort / mode | Runs | Status |
|---|---|---|---|---|---|
| 1 | Gemini 4 Neon (`gemini-4-neon`) | 1699 Elo |  | cloud | v1.1 |
| 2 | Gemini 4 Carbon (`gemini-4-carbon`) | 1611 Elo |  | cloud | v1.1 |
| 3 | Gemini 4 Hydrogen (`gemini-4-hydrogen`) | 1568 Elo |  | cloud | v1.1 |
| 4 | Gemini 3.8 Flash (Google AI Cloud) (`gemini-3.8-flash`) | 1184 Elo |  | cloud | v1.1 |
| 5 | Nemotron 3.5 Super-VL (Free) (`nemotron-3.5-super-vl`) | 999 Elo |  | cloud | v1.1 |

Not scored (`null`): Gemma 4 12B IT, MiniCPM-o 4.5 Q8_0, DeepSeek-R1-Distill-Qwen-32B, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, SCADcoder Qwen3.5 9B v11 Q5_K_M, OxCoder 9B, Qwen3.5 4B Q4, Qwen3.5 0.8B, LiquidAI LFM3 Omni 2B, Liquid AI d1-3B, Holo3.1 9B, Ternary Bonsai-2 27B, Cactus Needle 3, Apodex 1.1 Mini (Free), Dots3-Note Preview (Free).

### `coding` — FrontierCode-AA 2.0

No model has a score yet: all 21 language models are `null` for this domain.

### `terminal_agent` — Terminal-Bench 4.0

No model has a score yet: all 21 language models are `null` for this domain.

### `science` — CritPt v2 (Hard Subset), % solved

| # | Model | Score | Effort / mode | Runs | Status |
|---|---|---|---|---|---|
| 1 | Gemini 4 Carbon (`gemini-4-carbon`) | 69 % |  | cloud | v2 |
| 2 | Gemini 4 Hydrogen (`gemini-4-hydrogen`) | 66 % |  | cloud | v2 |
| 3 | Gemini 4 Neon (`gemini-4-neon`) | 60.5 % |  | cloud | v2 |
| 4 | Nemotron 3.5 Super-VL (Free) (`nemotron-3.5-super-vl`) | 13.5 % |  | cloud | v2 |

Not scored (`null`): Gemma 4 12B IT, MiniCPM-o 4.5 Q8_0, DeepSeek-R1-Distill-Qwen-32B, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, SCADcoder Qwen3.5 9B v11 Q5_K_M, OxCoder 9B, Qwen3.5 4B Q4, Qwen3.5 0.8B, LiquidAI LFM3 Omni 2B, Liquid AI d1-3B, Holo3.1 9B, Ternary Bonsai-2 27B, Cactus Needle 3, Gemini 3.8 Flash (Google AI Cloud), Apodex 1.1 Mini (Free), Dots3-Note Preview (Free).

### `knowledge_reliability` — AA-Omniscience v1.1

No model has a score yet: all 21 language models are `null` for this domain.

### `expert_reasoning` — HLE-Diamond

No model has a score yet: all 21 language models are `null` for this domain.

### `instruction_following` — IFBench

No model has a score yet: all 21 language models are `null` for this domain.

### `tool_calling` — BFCL

No model has a score yet: all 21 language models are `null` for this domain.

### `long_context` — RULER

No model has a score yet: all 21 language models are `null` for this domain.

### `safety_refusal` — XSTest

No model has a score yet: all 21 language models are `null` for this domain.

### `chat_preference` — Arena-Hard

| # | Model | Score | Effort / mode | Runs | Status |
|---|---|---|---|---|---|
| 1 | Dots3-Note Preview (Free) (`dots-3-note-preview`) | 71.5 |  | cloud | unverified |
| 2 | Apodex 1.1 Mini (Free) (`apodex-1.1-mini`) | 68 |  | cloud | unverified |

Not scored (`null`): Gemma 4 12B IT, MiniCPM-o 4.5 Q8_0, DeepSeek-R1-Distill-Qwen-32B, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, SCADcoder Qwen3.5 9B v11 Q5_K_M, OxCoder 9B, Qwen3.5 4B Q4, Qwen3.5 0.8B, LiquidAI LFM3 Omni 2B, Liquid AI d1-3B, Holo3.1 9B, Ternary Bonsai-2 27B, Cactus Needle 3, Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon, Gemini 3.8 Flash (Google AI Cloud), Nemotron 3.5 Super-VL (Free).

The catalog also keeps the older GDPval-style `domains` sub-scores (finance, strategy, legal, healthcare, engineering, economics) on some cloud entries. They are from an earlier index version, are unverified and are not part of `results[]`.

## 2. Vision-language models (image / video in, text out)

12 models. Most scores are **vendor-reported** on the model card, usually for the original-precision weights, while several catalog builds are quantised (the row notes say which). Different vendors may use different prompts and settings, so vendor scores are weaker evidence than independent ones. A benchmark variant that the card does not name is recorded as stated and noted.

| Domain | Primary benchmark | What it measures |
|---|---|---|
| `multimodal_reasoning` | [MMMU-Pro](https://artificialanalysis.ai/evaluations/mmmu-pro) | College-level questions that need both image and text. Harder than MMMU: options are widened to 10 and text-only shortcuts are removed. |
| `visual_math` | MathVista (testmini) | Math problems posed with diagrams, charts and figures. |
| `document_text` | OCRBench v2 (EN) | Reading, locating and reasoning over text in images: documents, tables, charts and scenes. Only the English v2 split counts; v1 (scored out of 1000) is a different test and is left null. |
| `video_understanding` | Video-MME (without subtitles) | Questions about short, medium and hour-long videos, answered from the pictures and sound alone. |
| `gui_grounding` | ScreenSpot-Pro | Finding the right element on high-resolution professional software screens. |
| `computer_use` | OSWorld-Verified | Completing whole tasks on a real operating system by seeing the screen and acting. |

### `multimodal_reasoning` — MMMU-Pro

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Gemini 4 Carbon (`gemini-4-carbon`) | 89 | [independent](https://artificialanalysis.ai/evaluations/mmmu-pro) | cloud | Artificial Analysis chart lists this model at medium reasoning effort |
| 2 | Ternary Bonsai-2 27B (`ternary-bonsai-2-27b-pq2-0`) | 75.49 | [vendor](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) | local | vendor model card; measured on the ternary quantised model in thinking mode; MMMU-Pro variant not stated |
| 3 | Gemma 4 12B IT (`gemma-4-12b-it`) | 69.1 | [vendor](https://huggingface.co/google/gemma-4-12B-it) | local | vendor model card; card does not state the MMMU-Pro variant or the thinking setting |
| 4 | Qwen3.5 4B Q4 (`qwen3.5-4b-q4`) | 66.3 | [vendor](https://huggingface.co/Qwen/Qwen3.5-4B) | local | vendor model card, original-precision weights; the catalog build is quantised; MMMU-Pro variant not stated |
| 5 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 27.28 | [vendor](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | local | vendor model card; vision setting (question and options shown in the image); non-reasoning model |

Not scored (`null`): MiniCPM-o 4.5 Q8_0, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, Holo3.1 9B, Gemini 4 Hydrogen, Gemini 4 Neon, Nemotron 3.5 Super-VL (Free).

### `visual_math` — MathVista (testmini)

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Qwen3.5 4B Q4 (`qwen3.5-4b-q4`) | 85.1 | [vendor](https://huggingface.co/Qwen/Qwen3.5-4B) | local | vendor model card, original-precision weights; the catalog build is quantised; card prints 'Mathvista(mini)' |
| 2 | MiniCPM-o 4.5 Q8_0 (`minicpm-o-4-5-q8-0`) | 80.1 | [vendor](https://huggingface.co/openbmb/MiniCPM-o-4_5) | local | vendor model card, original-precision weights; the catalog build is quantised; instruct mode; card prints 'MathVista' without the split |
| 3 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 62.5 | [vendor](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | local | vendor model card; card prints 'MathVista (mini)'; non-reasoning model |

Not scored (`null`): Gemma 4 12B IT, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, Holo3.1 9B, Ternary Bonsai-2 27B, Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon, Nemotron 3.5 Super-VL (Free).

### `document_text` — OCRBench v2 (EN)

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Nemotron 3.5 Super-VL (Free) (`nemotron-3.5-super-vl`) | 68.12 | [vendor](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) | cloud | vendor model card; BF16 reference weights; card prints 'OCRBench v2, EN' |

Not scored (`null`): Gemma 4 12B IT, MiniCPM-o 4.5 Q8_0, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, Qwen3.5 4B Q4, LiquidAI LFM3 Omni 2B, Holo3.1 9B, Ternary Bonsai-2 27B, Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon.

### `video_understanding` — Video-MME (without subtitles)

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Qwen3.5 4B Q4 (`qwen3.5-4b-q4`) | 76.9 | [vendor](https://huggingface.co/Qwen/Qwen3.5-4B) | local | vendor model card, original-precision weights; the catalog build is quantised; card prints 'VideoMME(w/o sub.)' |
| 2 | MiniCPM-o 4.5 Q8_0 (`minicpm-o-4-5-q8-0`) | 70.4 | [vendor](https://huggingface.co/openbmb/MiniCPM-o-4_5) | local | vendor model card, original-precision weights; the catalog build is quantised; instruct mode; card prints 'Video-MME (w/o subs)' |
| 3 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 57.7 | [vendor](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | local | vendor model card; card prints 'Video-MME (no subtitles)' |

Not scored (`null`): Gemma 4 12B IT, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, Holo3.1 9B, Ternary Bonsai-2 27B, Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon, Nemotron 3.5 Super-VL (Free).

### `gui_grounding` — ScreenSpot-Pro

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Qwen3.5 4B Q4 (`qwen3.5-4b-q4`) | 60.3 | [vendor](https://huggingface.co/Qwen/Qwen3.5-4B) | local | vendor model card, original-precision weights; the catalog build is quantised |

Not scored (`null`): Gemma 4 12B IT, MiniCPM-o 4.5 Q8_0, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, LiquidAI LFM3 Omni 2B, Holo3.1 9B, Ternary Bonsai-2 27B, Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon, Nemotron 3.5 Super-VL (Free).

### `computer_use` — OSWorld-Verified

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Nemotron 3.5 Super-VL (Free) (`nemotron-3.5-super-vl`) | 51.14 | [vendor](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) | cloud | vendor model card; BF16 reference weights |
| 2 | Qwen3.5 4B Q4 (`qwen3.5-4b-q4`) | 35.6 | [vendor](https://huggingface.co/Qwen/Qwen3.5-4B) | local | vendor model card, original-precision weights; the catalog build is quantised; card prints 'OSWorld-Verified' |

Not scored (`null`): Gemma 4 12B IT, MiniCPM-o 4.5 Q8_0, Huihui Qwen3.8 27B Abliterated, Inkling 2 Mini, LiquidAI LFM3 Omni 2B, Holo3.1 9B, Ternary Bonsai-2 27B, Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon.

Values seen but not entered, because they are a different benchmark or variant: MiniCPM-o 4.5 OCRBench 876 (version not stated); Qwen3.5 4B OCRBench 85.0 (version not stated); LFM3-Omni 2B OCRBench 806 (v1, out of 1000); Ternary Bonsai-2 27B OCRBench v2 56.88 (language not stated); Gemma 4 12B MATH-Vision 79.7. The Holo3.1 9B card publishes its benchmark table only for the 35B-A3B model, so the 9B stays `null`. The abliterated Qwen3.8 27B is a fine-tune, so the base model's scores are not applied to it.

## 3. Audio-language / omni models (audio in, text out)

4 models: every catalog entry whose `tasks` include `text-audio-to-text`. MiniCPM-o 4.5 prints audio scores on its card (MMAU 76.9, no split stated; VoiceBench AlpacaEval 4.8, one subset only) but its catalog entry does not declare audio input, so it is not in this category and nothing is entered for it.

| Domain | Primary benchmark | What it measures |
|---|---|---|
| `audio_understanding` | MMAU | Questions about speech, environmental sound and music clips that need expert-level knowledge and reasoning. |
| `audio_reasoning` | MMAR | Multi-step reasoning over mixed audio (speech, sound, music), harder than MMAU. |
| `spoken_dialogue` | VoiceBench (mean of 9 subsets) | Answering spoken questions and instructions: open Q&A, knowledge, instruction following and safety, scored 0 to 100. |
| `speech_recognition` | [Open ASR English average WER (lower is better)](https://arxiv.org/html/2510.06961v4) | Transcription errors on public English sets. Shown here for omni models; dedicated speech-to-text models are ranked in section 7. |

### `audio_understanding` — MMAU

No model has a score yet: all 4 audio-language models are `null` for this domain.

### `audio_reasoning` — MMAR

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 51.4 | [vendor](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | local | vendor model card (Liquid AI measured all scores); non-reasoning model; card prints 'Audio understanding MMAR', percentage score |

Not scored (`null`): Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon.

### `spoken_dialogue` — VoiceBench (mean of 9 subsets)

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 64.73 | [vendor](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | local | vendor model card (Liquid AI measured all scores); non-reasoning model; mean of the 9 VoiceBench subsets on a 0-100 scale, no per-subset numbers |

Not scored (`null`): Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon.

### `speech_recognition` — Open ASR English average WER (lower is better)

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | LiquidAI LFM3 Omni 2B (`lfm3-omni-2b`) | 6.36 | [vendor](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | local | vendor model card (Liquid AI measured all scores); non-reasoning model; card prints average WER on 'the ESB / Open ASR benchmark suite'; lower is better |

Not scored (`null`): Gemini 4 Hydrogen, Gemini 4 Carbon, Gemini 4 Neon.

Google publishes no audio benchmark for Gemini 4 Hydrogen, Carbon or Neon on its model pages or model cards (read 2026-11-21), so all three are `null`. Artificial Analysis' Big Bench Audio covers speech-to-speech live models, and none of the catalog models is listed there. LFM3-Omni 2B also prints video-with-audio and image-with-audio scores (Daily-Omni 70.09, WorldSense 47.10, OmniBench 46.32); those are different benchmarks and are not entered.

## 4. Vision-language-action (robotics)

### Tabletop manipulation — LIBERO-Plus and SimplerEnv (plain LIBERO is saturated above 98%)

*Task success rate in simulation.*

No catalog model belongs here yet.

## 5. Image generation and editing

5 models: every catalog entry that generates or edits images. Elo scores are from the hosted models on the Artificial Analysis arenas; the catalog builds are quantised GGUFs, so a local run can differ.

| Domain | Primary benchmark | What it measures |
|---|---|---|
| `text_to_image` | [Artificial Analysis AA-Image-T2I v2.1 Elo](https://artificialanalysis.ai/image/leaderboard/text-to-image) | Human preference from blind pairwise votes on images generated from a text prompt. |
| `image_editing` | [Artificial Analysis AA-Image-Editing v2.1 Elo](https://artificialanalysis.ai/image/leaderboard/editing) | Human preference from blind pairwise votes on edits made from a text instruction. |
| `prompt_adherence` | GenEval (and DPG-Bench) | Whether the image contains the objects, counts, colours and positions the prompt asked for. |

### `text_to_image` - Artificial Analysis AA-Image-T2I v2.1 Elo

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | MiniMax H3-Image (`h3-image`) | 1066 | [independent](https://artificialanalysis.ai/image/leaderboard/text-to-image) | local | Measured on the hosted H3-Image; the catalog build is a pruned Q3_K_M GGUF |
| 2 | Qwen-Image-2.1 Turbo 7B (`qwen-image-2.1-turbo`) | 1026 | [independent](https://artificialanalysis.ai/image/leaderboard/text-to-image) | local | Measured on the hosted Qwen-Image-2.1-Turbo; the catalog build is a Q8_0 GGUF |

Not scored (`null`): Qwen-Image-2.1 7B Uncensored, Qwen Image Edit 2511, MOSS Image SFT.

> Qwen-Image-2.1 7B Uncensored: AA lists Qwen-Image-2.1 (1047) and Qwen-Image-2.1-Turbo (1026); this is a community variant with filtering removed, a different checkpoint, so no score is entered.

> Qwen Image Edit 2511: Editing model; not on the AA text-to-image leaderboard.

> MOSS Image SFT: MOSS-Image-SFT is not on the AA text-to-image leaderboard.

### `image_editing` - Artificial Analysis AA-Image-Editing v2.1 Elo

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | MiniMax H3-Image (`h3-image`) | 1136 | [independent](https://artificialanalysis.ai/image/leaderboard/editing) | local | Measured on the hosted H3-Image; the catalog build is a pruned Q3_K_M GGUF |

Not scored (`null`): Qwen-Image-2.1 7B Uncensored, Qwen-Image-2.1 Turbo 7B, Qwen Image Edit 2511, MOSS Image SFT.

> Qwen-Image-2.1 7B Uncensored: AA lists Qwen-Image-2.1 at 1082 on editing; this is a community variant, a different checkpoint, so no score is entered.

> Qwen-Image-2.1 Turbo 7B: Text-to-image only checkpoint; AA's editing row (1062) is for the hosted Qwen-Image-2.1-Turbo, which is not used for editing here.

> Qwen Image Edit 2511: AA lists 'Qwen Image Edit Plus 2511' at 996, the hosted API model; it is not shown to be the open Qwen-Image-Edit-2511 weights in the catalog, so no score is entered.

> MOSS Image SFT: Text-to-image only model; not on the AA editing leaderboard.

### `prompt_adherence` - GenEval (and DPG-Bench)

No model has a score yet: all 5 models are `null` for this domain.

> Qwen-Image-2.1 7B Uncensored: No GenEval or DPG-Bench result found for this checkpoint; published numbers belong to the original Qwen-Image.

> Qwen-Image-2.1 Turbo 7B: No GenEval or DPG-Bench result found for this checkpoint; published numbers belong to the original Qwen-Image.

> Qwen Image Edit 2511: No GenEval or DPG-Bench result found for this checkpoint; published numbers belong to the original Qwen-Image.

> MOSS Image SFT: No GenEval or DPG-Bench result found for this checkpoint.

> MiniMax H3-Image: No GenEval or DPG-Bench result found for this checkpoint.

Other legacy headline values (LMSYS Image Arena Elo 1075 to 1110) are kept in the catalog only where no sourced replacement on the same benchmark exists; they are not comparable with the Artificial Analysis Elo above. The H3-Image headline was updated from 1137 to 1136 (AA-Image-Editing v2.1, read 2026-11-22).

## 6. Video generation

2 models: every catalog entry that generates video. Scores are for the original hosted or full-precision models; the catalog builds are quantised GGUFs.

| Domain | Primary benchmark | What it measures |
|---|---|---|
| `text_to_video` | [Artificial Analysis AA-Video-T2V Elo](https://artificialanalysis.ai/video/leaderboard/text-to-video) | Human preference from blind pairwise votes on clips generated from a text prompt. |
| `physical_plausibility` | [Physical AI Bench Generation Overall](https://benchmarklist.com/benchmarks/physical_ai_bench_generation/) | Average of a domain score (common sense, physics, robot, human, industry, driving) and a visual-quality score for generated video. |

### `text_to_video` - Artificial Analysis AA-Video-T2V Elo

No model has a score yet: all 2 models are `null` for this domain.

> Wan2.2 TI2V 5B: AA lists Wan 3.0 (1175) and Wan2.7 (1032) but not Wan2.2 TI2V 5B.

> LTX-2.3 22B Distilled: AA lists the hosted LTX-2.3 Pro (887) and Fast (833); neither is shown to be the open 22B distilled 1.1 weights in the catalog.

### `physical_plausibility` - Physical AI Bench Generation Overall

| # | Model | Score | Measured by | Runs | Notes |
|---|---|---|---|---|---|
| 1 | Wan2.2 TI2V 5B (`wan2.2-ti2v-5b`) | 80.4 | [independent](https://benchmarklist.com/benchmarks/physical_ai_bench_generation/) | local | Rank 6 of 17 on the leaderboard snapshot of 2026-05-06 (Domain 83.4, Quality 77.4), read through the BenchmarkList copy of the Hugging Face leaderboard; the catalog build is a Q8_0 GGUF |

Not scored (`null`): LTX-2.3 22B Distilled.

> LTX-2.3 22B Distilled: No LTX-2 or LTX-2.3 entry on the leaderboard (only LTX-Video-13B 77.9 and LTX-Video-2B 76.9); the earlier catalog headline of 75.8 has no source, so it stays a headline only.

## 7. Speech and audio

Scores are for the original-precision models where the vendor or leaderboard measured them; the catalog builds can be quantised.

### Text-to-speech (4 models)

#### `voice_preference` - [Artificial Analysis Controlled Voice Arena Elo](https://artificialanalysis.ai/text-to-speech/leaderboard/controlled-voice)

*Human preference for speech made with the same 8 cloned voices, so models are compared on the same voices.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | Fish Audio S2 Pro (`fish-audio-s2-pro`) | 1013 | [independent](https://artificialanalysis.ai/text-to-speech/leaderboard/controlled-voice) | Measured on the hosted Fish Audio S2 Pro; the Provider Voice arena lists it at 1101 |

Not scored (`null`): VoxCPM2 (audio.cpp), Qwen3 TTS 12Hz 1.7B CustomVoice, OmniVoice.

> VoxCPM2 (audio.cpp): Not on the AA controlled-voice arena.

> Qwen3 TTS 12Hz 1.7B CustomVoice: AA lists hosted Qwen-Audio TTS models, not this open CustomVoice checkpoint.

> OmniVoice: Not on the AA controlled-voice arena.

#### `intelligibility` - [Seed-TTS-eval test-en WER (lower is better)](https://github.com/BytedanceSpeech/seed-tts-eval)

*Word errors when the generated speech is transcribed by an ASR model, on the English Seed-TTS test set.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | Fish Audio S2 Pro (`fish-audio-s2-pro`) | 0.99 | [vendor](https://github.com/fishaudio/fish-speech) | README table row is labelled 'Fish Audio S2' inside the S2-Pro section; English test set, no SIM printed |
| 2 | VoxCPM2 (audio.cpp) (`voxcpm2-audiocpp`) | 1.84 | [vendor](https://github.com/OpenBMB/VoxCPM) | Vendor README, VoxCPM2 2B (test-EN WER, SIM 75.3); the catalog build runs through audio.cpp |

Not scored (`null`): Qwen3 TTS 12Hz 1.7B CustomVoice, OmniVoice.

> Qwen3 TTS 12Hz 1.7B CustomVoice: The card's Seed-TTS table covers only the Base models (1.24 en); CustomVoice prints 0.899 en WER on a different multilingual test set, so no score is entered.

> OmniVoice: Card and README print no WER or similarity, only real-time factor.

### Speech-to-text (2 models)

#### `english_asr` - [Hugging Face Open ASR Leaderboard average WER (lower is better)](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)

*Word error rate averaged over eight English sets (AMI, Earnings-22, GigaSpeech, LibriSpeech clean and other, SPGISpeech, TEDLIUM, VoxPopuli).*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | NVIDIA Parakeet TDT 0.6B v3 (`parakeet-tdt-0.6b-v3`) | 6.34 | [vendor](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | Card table; the card's eval metadata gives 6.32 dated 2025-08-04; original-precision weights |
| 2 | Whisper Large v3 (`whisper-large-v3`) | 7.44 | [independent](https://huggingface.co/openai/whisper-large-v3) | Mean WER from the model card's evaluation metadata (the leaderboard page itself could not be read); original-precision weights |

Not scored (`null`): none.

### Diarization (1 models)

#### `meeting_diarization` - [AMI Test DER (lower is better)](https://huggingface.co/nvidia/Nemotron-3-Diarization)

*Share of audio time attributed to the wrong speaker, including missed and false speech, on meeting recordings.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | NVIDIA Nemotron-3 Diarization (`nemotron-3-diarization`) | 9.25 | [vendor](https://huggingface.co/nvidia/Nemotron-3-Diarization) | Card value at the 30.4 s input buffer; single-distant-mic gives 11.14; reference RTTMs are forced-aligned, so not directly comparable with the original AMI annotation |

Not scored (`null`): none.

### Music generation (1 models)

#### `music_quality` - Artificial Analysis Music Arena Elo

*Human preference for generated music.*

No model has a score yet: all 1 are `null` for this domain.

> AceStep v1.5 Turbo: No readable Artificial Analysis row; the model card shows an evaluation figure as an image only and the README prints no numbers, so no score is entered; the old headline of 82.5 has no source.

## 8. Text embeddings, moderation and intent (image and face embeddings are in section 9)

Scores are vendor-printed for original-precision models; the catalog builds can be quantised. Artificial Analysis has no embeddings or guardrail leaderboard.

### Text embeddings (2 models)

#### `multilingual_embedding` - [MTEB Multilingual, Mean (Task)](https://huggingface.co/spaces/mteb/leaderboard)

*Average over the multilingual MTEB tasks: retrieval, classification, clustering, reranking, STS and others, across many languages.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | Qwen3 Embedding 4B (`qwen3-embedding-4b`) | 69.45 | [vendor](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | Card table (no benchmark version or output dimension stated; competitor rows dated May 2025); original-precision weights |
| 2 | Google EmbeddingGemma 2 (`google/embeddinggemma-2`) | 61.36 | [vendor](https://huggingface.co/google/embeddinggemma-2) | Card prints 'MTEB (multilingual, v2)' at full 768d; original-precision weights; the Qwen row's benchmark version is not stated, so the two may not be exactly like for like |

Not scored (`null`): none.

#### `english_embedding` - [MTEB English v2, Mean (Task)](https://huggingface.co/spaces/mteb/leaderboard)

*The same kind of average restricted to English tasks.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | Qwen3 Embedding 4B (`qwen3-embedding-4b`) | 74.6 | [vendor](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | Card table; original-precision weights |
| 2 | Google EmbeddingGemma 2 (`google/embeddinggemma-2`) | 68.46 | [vendor](https://huggingface.co/google/embeddinggemma-2) | Card, 768d (Full); original-precision weights |

Not scored (`null`): none.

### Content moderation (1 models)

#### `prompt_harmfulness` - [Prompt harmfulness, average F1](https://arxiv.org/abs/2605.07982)

*Whether a user prompt is harmful, averaged over public safety sets.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | GLiGuard LLM Guardrails 300M (`gliguard-LLMGuardrails-300M`) | 87.7 | [vendor](https://arxiv.org/html/2605.07982v1) | Paper Table 2, macro F1 over five prompt sets; the model card prints the same 87.7 |

Not scored (`null`): none.

#### `response_harmfulness` - [Response harmfulness, average F1](https://arxiv.org/abs/2605.07982)

*Whether a model reply is harmful, averaged over public safety sets.*

| # | Model | Score | Measured by | Notes |
|---|---|---|---|---|
| 1 | GLiGuard LLM Guardrails 300M (`gliguard-LLMGuardrails-300M`) | 82.7 | [vendor](https://arxiv.org/html/2605.07982v1) | Paper Table 2, macro F1 over four response sets; the model card prints the same 82.7 |

Not scored (`null`): none.

### Intent classification (1 models)

#### `intent_accuracy` - Held-out accuracy on the model's own labels

*Intent labelling accuracy. There is no public benchmark for a fixed custom label set.*

No model has a score yet: all 1 are `null` for this domain.

> mmBERT 32K Intent Classifier: No public benchmark exists for this 14-label classifier and no evaluation of this checkpoint is recorded, so no score is entered.

Older catalog headlines kept where nothing sourced replaces them: EmbeddingGemma 2 MTEB Multilingual Retrieval 64.5 (the card prints no retrieval split) and GLiGuard ToxicChat / BeaverTails F1 89.2 (ToxicChat appears nowhere in the card or paper). Qwen3 Embedding 4B's headline is now 69.6, the card's multilingual retrieval score.

## 9. Computer vision

Each task family is its own category: models are only compared with models that do the same job. Scores are **vendor- or paper-reported** (the source is linked in each row) unless marked otherwise. A value that changed the earlier catalog number is listed in the last paragraph.

### Object detection (`object-detection`)

*Box accuracy over 80 everyday classes on COCO val2017, averaged over IoU 0.50 to 0.95.*

`box_accuracy` — COCO val2017 mAP50-95

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | YOLO26x Object Detection (`yolo26x`) | 57.5 | [vendor](https://docs.ultralytics.com/tasks/detect/) | Ultralytics docs, YOLO26x at 640 px, single-scale; the end-to-end (NMS-free) figure printed beside it is 56.9 |

Not scored (`null`): none.

### Open-vocabulary detection (`open-vocabulary-detection`)

*Detecting classes named in a text prompt, scored zero-shot on COCO.*

`zero_shot_box_accuracy` — COCO val2017 zero-shot mAP

Not scored (`null`): Grounding DINO Base.

> Grounding DINO Base: card prints 52.5 AP COCO zero-shot without naming a backbone; the paper's 52.5 is the Swin-L model while this checkpoint is Swin-B (README lists Swin-B at 56.7 with COCO in its training data).

### Pose estimation (`pose-estimation`)

*Human keypoint accuracy on COCO Keypoints, averaged over OKS thresholds.*

`keypoint_accuracy` — COCO Keypoints val2017 mAP50-95

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | YOLO26x Pose Estimation (`yolo26x-pose`) | 71.6 | [vendor](https://docs.ultralytics.com/tasks/pose/) | Ultralytics docs, YOLO26x-pose at 640 px; only the end-to-end figure is printed |

Not scored (`null`): none.

### Instance segmentation (`instance-segmentation`)

*Per-object mask accuracy on COCO.*

`mask_accuracy` — COCO val2017 mask mAP50-95

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | YOLO26x Instance Segmentation (`yolo26x-seg`) | 47 | [vendor](https://docs.ultralytics.com/tasks/segment/) | Ultralytics docs, YOLO26x-seg at 640 px; only the end-to-end figure is printed |

Not scored (`null`): none.

### Oriented detection (`oriented-detection`)

*Rotated-box accuracy on aerial images (DOTAv1 test).*

`oriented_box_accuracy` — DOTAv1 test mAP50-95

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | YOLO26x Oriented Bounding Boxes (`yolo26x-obb`) | 56.7 | [vendor](https://docs.ultralytics.com/tasks/obb/) | Ultralytics docs, YOLO26x-obb at 1024 px on the DOTAv1 test split, multiscale; only the end-to-end figure is printed |

Not scored (`null`): none.

### Semantic segmentation (`semantic-segmentation`)

*Per-pixel class overlap over 150 ADE20K scene classes.*

`class_overlap` — ADE20K val mIoU

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | YOLO26x Semantic Segmentation ADE20K (`yolo26x-sem-ade20k`) | 51.5 | [vendor](https://docs.ultralytics.com/tasks/semantic/) | Ultralytics docs, YOLO26x-sem at 640 px, single-scale |

Not scored (`null`): none.

### Face parsing (`face-parsing`)

*Per-pixel face-part overlap on CelebAMask-HQ.*

`class_overlap` — CelebAMask-HQ mIoU

Not scored (`null`): SegFormer B5 Face Parsing.

> SegFormer B5 Face Parsing: ONNX is SegFormer-B5 (64-channel first stage, 768-channel decoder), not B0 as the catalog name used to say; it matches jonathandinu/face-parsing (B5 on CelebAMask-HQ), whose card prints no mIoU; EasyPortrait's SegFormer-B0 81.38 mIoU is a different model and a 9-class dataset.

### Promptable / video segmentation (`promptable-segmentation`)

*Mask quality tracking prompted objects through video (SA-V test, J&F).*

`video_mask_accuracy` — SA-V test J&F

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | SAM 2.1 Hiera Large (`sam2.1-hiera-large`) | 79.5 | [vendor](https://github.com/facebookresearch/sam2) | Meta SAM 2 README checkpoint table, sam2.1_hiera_large; MOSE val 74.6, LVOS v2 80.6 |

Not scored (`null`): none.

### Matting (`matting`)

*Quality of the soft alpha matte on portrait photos (TE-P3M-500-NP).*

`matte_quality` — TE-P3M-500-NP max F-measure

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | BiRefNet Matting (`birefnet-matting`) | 0.996 | [vendor](https://huggingface.co/ZhengPeng7/BiRefNet-matting) | model card, BiRefNet-matting epoch 100 on TE-P3M-500-NP (portrait matting); S-measure 0.979, MSE 0.003 |

Not scored (`null`): none.

### Depth estimation (`depth-estimation`)

*Relative depth error on NYUv2 without fine-tuning (lower is better).*

`relative_depth_error` — NYUv2 zero-shot relative AbsRel (lower is better)

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | Depth Anything V2 Large FP32 (`depth-anything-v2-large`) | 0.045 | [vendor](https://arxiv.org/html/2406.09414) | Depth Anything V2 paper Table 2, ViT-L, zero-shot relative depth, delta1 0.979; the catalog build is a TFLite FP32 export |

Not scored (`null`): none.

### Image embeddings (`image-embedding`)

*Accuracy of a linear classifier on frozen features (ImageNet-1k).*

`linear_probe` — ImageNet-1k linear probe top-1

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | DINOv2 Giant (`dinov2-giant`) | 86.5 | [vendor](https://github.com/facebookresearch/dinov2) | DINOv2 README, ViT-g/14 without registers, frozen features; k-NN 83.5 |

Not scored (`null`): none.

### Face detection (`face-detection`)

*Average precision on the Hard split of WIDER FACE (many small faces).*

`hard_face_accuracy` — WIDER FACE Hard AP (VGA)

Not scored (`null`): SCRFD 34G Face Detector & Keypoints.

> SCRFD 34G Face Detector & Keypoints: README prints SCRFD_34G without keypoints (WIDER FACE 96.06 / 94.92 / 85.29, VGA input); the keypoint export is a different row, so no score is entered.

### Face recognition (`face-recognition`)

*True-accept rate at one false accept in 10,000 on IJB-C.*

`verification` — IJB-C TAR@FAR=1e-4

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | WebFace600K ResNet-50 ArcFace (`w600k-r50-arcface`) | 97.25 | [vendor](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) | InsightFace model zoo prints this for the buffalo_l pack (recognition model ResNet50@WebFace600K) as IJB-C(E4) |

Not scored (`null`): GlintR100 ArcFace Feature Extractor.

> GlintR100 ArcFace Feature Extractor: 97.55 IJB-C(1E-4) appears only in the arcface_torch training-results table (Glint360k, r100), not for the released glintr100.onnx.

### Age and gender (`age-gender`)

*Age error (years) and gender accuracy on the Lagenda set.*

`age_estimation` — Lagenda age MAE (lower is better)

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | MiVOLO v2 Age & Gender Estimator (`mivolo-v2-age-gender`) | 3.65 | [vendor](https://github.com/WildChlamydia/MiVOLO) | MiVOLO README, mivolov2_d1_384x384 face+body on Lagenda |

Not scored (`null`): FairFace Demographics Classifier.

> FairFace Demographics Classifier: ONNX is a ResNet-34 with 7-race, gender and 9-age-bin heads, matching FairFace; the paper reports FairFace-trained accuracy on FairFace subsets (gender .942 white / .944 non-white, age .597 / .607) and on external sets, not on Lagenda.

`gender_classification` — Lagenda gender accuracy

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | MiVOLO v2 Age & Gender Estimator (`mivolo-v2-age-gender`) | 97.99 | [vendor](https://github.com/WildChlamydia/MiVOLO) | MiVOLO README, mivolov2_d1_384x384 face+body on Lagenda |

Not scored (`null`): FairFace Demographics Classifier.

> FairFace Demographics Classifier: ONNX is a ResNet-34 with 7-race, gender and 9-age-bin heads, matching FairFace; the paper reports FairFace-trained accuracy on FairFace subsets (gender .942 white / .944 non-white, age .597 / .607) and on external sets, not on Lagenda.

### Head pose (`head-pose`)

*Mean angle error in degrees on AFLW2000, trained on 300W-LP (lower is better).*

`pose_error` — AFLW2000 mean absolute error (lower is better)

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | SixDRepNet 6D Head Pose Estimator (`sixdrepnet-head-pose`) | 3.97 | [vendor](https://github.com/thohemp/6DRepNet) | 6DRepNet README, trained on 300W-LP; the README does not label its two tables, and 3.97 matches the AFLW2000 baseline quoted in a 2026 Sensors paper; this is 6DRepNet, not 6DRepNet360 |

Not scored (`null`): none.

### Gaze estimation (`gaze-estimation`)

*Angular error in degrees on Gaze360, front 180 degrees (lower is better).*

`gaze_error` — Gaze360 angular error, front 180 deg (lower is better)

Not scored (`null`): ResNet-50 3D Gaze Estimator.

> ResNet-50 3D Gaze Estimator: ResNet-50 with 90-bin yaw and pitch heads at 448 px matches L2CS-Net, which reports Gaze360 10.41 (front 180 deg, beta=1) and MPIIGaze 3.92; which weights this export uses is not recorded, so no score is entered.

### Emotion recognition (`emotion-recognition`)

*Accuracy over the 8 AffectNet expression classes.*

`emotion_accuracy` — AffectNet 8-class accuracy

| # | Model | Score | Source | Notes |
|---|---|---|---|---|
| 1 | EfficientNet-B2 Facial Emotion Classifier (`enet-b2-emotion`) | 63.03 | [vendor](https://github.com/sb-ai-lab/EmotiEffLib) | EmotiEffLib (HSEmotion) README, enet_b2_8.pt, accuracy on the AffectNet validation set; 7-class 66.29 |

Not scored (`null`): none.

### Liveness / anti-spoofing (`liveness-detection`)

*Average classification error on OULU-NPU (lower is better).*

`spoof_detection` — OULU-NPU ACER (lower is better)

Not scored (`null`): MiniFASNet v2 Silent Face Anti-Spoofing.

> MiniFASNet v2 Silent Face Anti-Spoofing: 3-class 80x80 BGR export matches Minivision's MiniFASNetV2; its README prints only FLOPs 0.081G and params 0.435M plus an unnamed APK row (TPR 97.8% at FPR 1e-5); published accuracy figures are for models retrained on other data.

### Aesthetics (`aesthetic-scoring`)

*Rank correlation with human aesthetic ratings on AVA.*

`rating_agreement` — AVA SRCC

Not scored (`null`): CLIP Aesthetics Predictor MLP.

> CLIP Aesthetics Predictor MLP: 768-input MLP matches the LAION improved-aesthetic-predictor; Q-Align Table 6 lists 'Aesthetic Predictor (2023)' at AVA SRCC 0.721 / PLCC 0.723, but trained on the AVA train split with no version named, so it is not shown to be these weights.

**Changed catalog numbers.** Sourced values replaced earlier unsourced headline scores where the benchmark was the same: YOLO26x 58.2 to 57.5, YOLO26x-pose 74.1 to 71.6, YOLO26x-seg 48.6 to 47.0, YOLO26x-sem-ade20k 44.8 to 51.5, SAM 2.1 Hiera Large 78.4 to 79.5 (SA-V test), and Depth Anything V2 Large 93.5 to 95.5 (that index is 100 x (1 - AbsRel), derived from the sourced AbsRel 0.045). Earlier headline values on a different benchmark were kept: YOLO26x-obb 51.3 (DOTA-v1.5 versus the sourced DOTAv1), Grounding DINO Base 52.5, BiRefNet-matting 89.5 (DIS5K) and DINOv2 Giant 86.5 (unchanged).

**Left null, and why.** Benchmarks do exist for these model families, but a number is entered only when it is shown to belong to the checkpoint in the catalog. The ONNX files were inspected (input size, heads, layer shapes) to identify them; the notes above give the result. In short: SCRFD 34G gnkps and the GlintR100 training table are different artifacts from the published rows; Grounding DINO Base's 52.5 is the Swin-L number; FairFace is evaluated on its own splits, not on Lagenda; the face-parsing ONNX is SegFormer-B5 and no mIoU is printed for it (the catalog name says B0, which looks wrong); the gaze export matches L2CS-Net but its training set is not recorded; MiniFASNetV2 has published FLOPs but no accuracy for the released weights; the aesthetic MLP's AVA numbers in Q-Align are for a predictor trained on the AVA train split. Other values seen but not entered: SixDRepNet BIWI 70/30 MAE 2.66; MiVOLO v2 on Adience age 70.2 / gender 97.3 (Hugging Face card); ETH-XGaze baseline ResNet-50 4.5 degrees on its own test protocol (the paper also says 4.7 in the text).
