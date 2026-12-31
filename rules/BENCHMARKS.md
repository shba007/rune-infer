# Model benchmark rules

Scores live in `config/catalog.json` under `benchmarks.results[]`.

## Rules

- **One benchmark per domain.** Never mix benchmarks or versions in one domain.
- **`null` means not scored**, never a guess. Every model of a category lists the same domains.
- **Exact checkpoint only.** A fine-tune, another size or a hosted variant never gets the base model's score.
- A score needs `measured_on` and either `source_url` or a `measured_by` starting with `local`, or the dashboard hides it.
- A score without a `version` is unverified. Vendor scores are weaker evidence, and usually measure the original weights rather than a quantised build.
- Higher is better unless marked lower. Confirm a benchmark is current and not saturated before filling it.

## Benchmark for each domain

| Category | Domain: benchmark |
| --- | --- |
| Language | `overall`: Artificial Analysis Intelligence Index v5.0.1; `knowledge_work`: AA-Briefcase v1.1; `coding`: FrontierCode-AA 2.0; `terminal_agent`: Terminal-Bench 4.0; `science`: CritPt v2 Hard Subset; `knowledge_reliability`: AA-Omniscience v1.1; `expert_reasoning`: HLE-Diamond; `instruction_following`: IFBench; `tool_calling`: BFCL; `long_context`: RULER; `safety_refusal`: XSTest; `chat_preference`: Arena-Hard |
| Vision-language | `multimodal_reasoning`: MMMU-Pro; `visual_math`: MathVista testmini; `document_text`: OCRBench v2 (EN); `video_understanding`: Video-MME without subtitles; `gui_grounding`: ScreenSpot-Pro; `computer_use`: OSWorld-Verified |
| Audio-language | `audio_understanding`: MMAU; `audio_reasoning`: MMAR; `spoken_dialogue`: VoiceBench, mean of 9; `speech_recognition`: Open ASR English WER (lower) |
| Image | `text_to_image`: AA-Image-T2I v2.1 Elo; `image_editing`: AA-Image-Editing v2.1 Elo; `prompt_adherence`: GenEval |
| Video | `text_to_video`: AA-Video-T2V Elo; `physical_plausibility`: Physical AI Bench Generation Overall |
| Speech and audio | `voice_preference`: AA Controlled Voice Arena Elo; `intelligibility`: Seed-TTS-eval test-en WER (lower); `english_asr`: Open ASR average WER (lower); `meeting_diarization`: AMI test DER (lower); `music_quality`: AA Music Arena Elo |
| Text | `multilingual_embedding`: MTEB Multilingual; `english_embedding`: MTEB English v2; `prompt_harmfulness` and `response_harmfulness`: average F1 (arXiv 2605.07982); `intent_accuracy`: held-out accuracy |
| Detection and pose | COCO val2017 mAP50-95 for boxes, masks and keypoints; COCO zero-shot mAP (open vocabulary); DOTAv1 test (oriented) |
| Segmentation and depth | ADE20K mIoU; CelebAMask-HQ mIoU (face parsing); SA-V J&F (promptable); TE-P3M-500-NP max F (matting); NYUv2 AbsRel (depth, lower) |
| Faces and images | ImageNet-1k linear probe (embeddings); WIDER FACE Hard AP; IJB-C TAR@FAR=1e-4; Lagenda age MAE (lower) and gender accuracy; AFLW2000 MAE (head pose, lower); Gaze360 angle (lower); AffectNet 8-class; OULU-NPU ACER (lower); AVA SRCC |
