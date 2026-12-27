use super::*;
use crate::inference::traits::InferenceEngine;
use crate::inference::types::InferenceOutput;
use axum::body::{Body, to_bytes};
use base64::Engine;
use tower::ServiceExt;

#[tokio::test]
#[ignore = "loads two configured local GPU models; set RUNE_SWAP_CHAT_MODEL and RUNE_SWAP_EMBEDDING_MODEL"]
async fn measure_gpu_model_switches() {
    let chat = std::env::var("RUNE_SWAP_CHAT_MODEL").expect("set a configured chat model ID");
    let embed =
        std::env::var("RUNE_SWAP_EMBEDDING_MODEL").expect("set a configured embedding model ID");
    assert_ne!(chat, embed);
    let server: crate::schema::ServerFile =
        serde_json::from_str(include_str!("../../config/server.json")).unwrap();
    let configured: crate::schema::CatalogFile =
        serde_json::from_str(include_str!("../../config/catalog.json")).unwrap();
    let models = configured
        .models
        .into_iter()
        .filter(|model| model.id == chat || model.id == embed)
        .map(crate::config::ModelConfig::try_from)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(
        models.len(),
        2,
        "both benchmark models must be in the catalog"
    );
    assert!(models.iter().all(crate::config::ModelConfig::is_local));
    let mut catalog = ModelRegistry {
        server: server.server,
        models,
        ..Default::default()
    };
    catalog.server.api_key = None;
    for slots in [1, 2] {
        let mut config = catalog.clone();
        config.server.max_loaded_models = slots;
        let inference = Arc::new(crate::inference::AppState::new(&config));
        let app = create_router(AppState::new(
            inference.clone(),
            Arc::new(ProxyService::new(&config)),
            config,
        ));
        let mut switched_ms = Vec::new();
        let mut swaps = 0;
        for step in 0..6 {
            let (uri, model, body) = if step % 2 == 0 {
                (
                    "/v1/chat/completions",
                    &chat,
                    serde_json::json!({
                        "model": chat, "messages": [{"role":"user", "content":"Reply with just the word ready."}],
                        "max_tokens": 8, "temperature": 0, "enable_thinking": false
                    }),
                )
            } else {
                (
                    "/v1/embeddings",
                    &embed,
                    serde_json::json!({"model": embed, "input":"A short search query."}),
                )
            };
            let started = std::time::Instant::now();
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let reported = response.headers().clone();
            let body = to_bytes(response.into_body(), 2_000_000).await.unwrap();
            let elapsed = started.elapsed().as_millis();
            assert_eq!(
                status,
                StatusCode::OK,
                "{model}: {}",
                String::from_utf8_lossy(&body)
            );
            assert_eq!(reported["x-model-served"], model.as_str());
            let resident = reported["x-model-resident"] == "true";
            println!(
                "slots={slots} step={} model={model} request_ms={elapsed} resident={resident} load_ms={} gpu_used_bytes={:?}",
                step + 1,
                reported
                    .get("x-model-load-duration-ms")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("-"),
                crate::inference::budget::detect_used_gpu_vram()
            );
            if step >= 2 {
                switched_ms.push(elapsed);
                swaps += usize::from(!resident);
            }
        }
        switched_ms.sort_unstable();
        let median = (switched_ms[1] + switched_ms[2]) / 2;
        println!(
            "slots={slots} median_alternating_ms={median} reloads={swaps}/{}",
            switched_ms.len()
        );
        assert_eq!(swaps, if slots == 1 { switched_ms.len() } else { 0 });
        for model in inference.loaded_models() {
            assert!(inference.unload_model(&model).unwrap());
        }
    }
}

#[tokio::test]
async fn operation_discovery_examples_match_the_live_routes() {
    use crate::config::EngineKind;
    use crate::types::{EmbeddingObject, EmbeddingResponse, RerankResponse, RerankResult, Usage};
    use serde_json::{Value, json};

    struct DiscoveryFixture(String);
    impl InferenceEngine for DiscoveryFixture {
        fn id(&self) -> &str {
            &self.0
        }

        fn execute(
            &self,
            task: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            let usage = Usage::new(4, 1);
            let model = self.0.clone();
            let response = match task {
                InferenceTaskRequest::Embedding { input, .. } => {
                    InferenceTaskResponse::Embedding(EmbeddingResponse {
                        object: "list".into(),
                        data: input
                            .iter()
                            .enumerate()
                            .map(|(index, _)| EmbeddingObject {
                                object: "embedding".into(),
                                index,
                                embedding: vec![0.25, 0.75],
                            })
                            .collect(),
                        model,
                        usage: usage.clone(),
                    })
                }
                InferenceTaskRequest::Rerank { .. } => {
                    InferenceTaskResponse::Rerank(RerankResponse {
                        object: "list".into(),
                        model,
                        results: vec![RerankResult {
                            index: 0,
                            relevance_score: 0.9,
                        }],
                        usage: usage.clone(),
                    })
                }
                _ => panic!("unexpected discovery task"),
            };
            Ok(InferenceOutput { response, usage })
        }
    }

    let cases = [
        (
            "embeddings",
            "embedding-fixture",
            "text-to-embedding",
            "input",
        ),
        ("rerank", "rank-fixture", "text-to-ranking", "query"),
    ];
    let (_, state) = app(None);
    let mut catalog = state.config().clone();
    let template = catalog.models.remove(0);
    for (_, id, task, _) in cases {
        let mut model = template.clone();
        model.id = id.into();
        model.tasks = vec![task.into()];
        model.engine.as_mut().unwrap().supported = vec![EngineKind::LlamaServer];
        catalog.models.push(model);
    }
    let mut cloud = catalog.models[0].clone();
    cloud.id = "cloud-embedding".into();
    cloud.provider = crate::config::ProviderType::OpenAi;
    catalog.models.push(cloud);
    state.reload_catalog(catalog.clone());
    {
        let mut registry = state.inference.registry.lock().unwrap();
        for (_, id, _, _) in cases {
            let engine: Arc<dyn InferenceEngine> = Arc::new(DiscoveryFixture(id.into()));
            registry
                .engine_leases
                .push((EngineKind::LlamaServer, Arc::downgrade(&engine)));
            registry.engines.insert(id.into(), engine);
        }
    }

    let router = create_router((*state).clone());
    let discover = || async {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/capabilities")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        serde_json::from_slice::<Value>(&to_bytes(response.into_body(), 32768).await.unwrap())
            .unwrap()
    };
    let capability = discover().await;
    assert_eq!(capability["operations"]["version"], 1);
    let endpoints = capability["operations"]["endpoints"].as_array().unwrap();
    assert_eq!(endpoints.len(), cases.len());
    for (operation, id, _, required) in cases {
        let endpoint = endpoints
            .iter()
            .find(|item| item["id"] == operation)
            .unwrap();
        assert_eq!(endpoint["model_ids"], json!([id]));
        let validate_request = jsonschema::validator_for(&endpoint["request_schema"]).unwrap();
        let example = &endpoint["request_example"];
        assert!(validate_request.is_valid(example), "{operation}");
        let mut invalid = example.clone();
        invalid.as_object_mut().unwrap().remove(required);
        assert!(!validate_request.is_valid(&invalid), "{operation}");

        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(endpoint["method"].as_str().unwrap())
                    .uri(endpoint["path"].as_str().unwrap())
                    .header("content-type", "application/json")
                    .body(Body::from(example.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        assert_eq!(response.headers()["x-model-served"], id);
        assert_eq!(response.headers()["x-model-execution"], "local");
        assert_eq!(response.headers()["x-model-provider"], "local");
        let body = to_bytes(response.into_body(), 8192).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{operation}: {}",
            String::from_utf8_lossy(&body)
        );
        let result: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(result["model"], id);
        jsonschema::validator_for(&endpoint["response_schema"])
            .unwrap()
            .validate(&result)
            .unwrap();
    }

    catalog.models.retain(|model| model.id != "rank-fixture");
    state.reload_catalog(catalog);
    let current = discover().await;
    let rerank = current["operations"]["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == "rerank")
        .unwrap();
    assert_eq!(rerank["model_ids"], json!([]));
    assert!(rerank.get("request_example").is_none());
}

#[tokio::test]
async fn diarization_attributes_the_primary_model_and_transcription_stage() {
    struct AudioFixture;
    impl InferenceEngine for AudioFixture {
        fn id(&self) -> &str {
            "audio-fixture"
        }

        fn execute(
            &self,
            task: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            use serde_json::json;
            let response = match task {
                InferenceTaskRequest::AudioDiarization { .. } => {
                    InferenceTaskResponse::Diarization(serde_json::from_value(json!({
                        "duration": 1.0, "speakers": ["speaker-1"],
                        "segments": [{"id":0,"speaker":"speaker-1","start":0.1,"end":0.9,"duration":0.8}],
                        "speaker_activity": {}
                    }))?)
                }
                InferenceTaskRequest::AudioTranscription { .. } => {
                    InferenceTaskResponse::Transcription(serde_json::from_value(
                        json!({"text":"Hello", "segments":[{"text":"Hello","start":0.2,"end":0.8}]}),
                    )?)
                }
                _ => panic!("unexpected audio fixture task"),
            };
            Ok(InferenceOutput {
                response,
                usage: Default::default(),
            })
        }
    }

    let (router, state) = app(Some(Arc::new(AudioFixture)));
    let mut config = state.config().clone();
    config.models[0].tasks.push("audio-to-diarization".into());
    let mut asr = config.models[0].clone();
    asr.id = "transcriber".into();
    asr.aliases = vec!["asr-alias".into()];
    asr.tasks = vec!["audio-to-text".into()];
    config.models.push(asr);
    state.reload_catalog(config);
    state
        .inference
        .registry
        .lock()
        .unwrap()
        .engines
        .insert("transcriber".into(), Arc::new(AudioFixture));
    let canonical = multipart_fixture(
        &[
            ("model", "asr-alias"),
            ("diarization_model", "fixture"),
            ("response_format", "diarized_json"),
        ],
        "file",
        "input.wav",
        b"audio",
    );
    let response = router
        .oneshot(canonical("/v1/audio/transcriptions"))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["x-model-served"], "transcriber");
    assert_eq!(response.headers()["x-model-diarization-served"], "fixture");
    assert_eq!(response.headers()["x-model-diarization-execution"], "local");
    assert!(!response.headers().contains_key("deprecation"));
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let result: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        result,
        serde_json::json!({
            "task":"transcribe", "duration":1.0, "text":"Hello",
            "segments":[{"id":"0", "type":"transcript.text.segment", "speaker":"speaker-1", "start":0.1, "end":0.9, "text":"Hello"}]
        })
    );
}

fn multipart_fixture(
    fields: &[(&str, &str)],
    key: &str,
    filename: &str,
    bytes: &[u8],
) -> impl FnOnce(&str) -> axum::http::Request<Body> + use<> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--fixture\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(format!("--fixture\r\nContent-Disposition: form-data; name=\"{key}\"; filename=\"{filename}\"\r\n\r\n").as_bytes());
    body.extend_from_slice(bytes);
    body.extend_from_slice(b"\r\n--fixture--\r\n");
    move |uri| {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header(
                header::CONTENT_TYPE,
                "multipart/form-data; boundary=fixture",
            )
            .body(Body::from(body))
            .unwrap()
    }
}

const VARIATION_PROMPT: &str = "Create a subtle variation of this image. Preserve the same main subject, its defining colors and materials, and the original visual style. Make small changes to composition and fine details while keeping the subject recognizable.";

#[tokio::test]
async fn retired_routes_return_not_found_and_are_absent_from_discovery() {
    let (router, _) = app(None);
    let response = router
        .clone()
        .oneshot(
            Request::get("/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 65_536).await.unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let operations = &payload["operations"];
    for path in [
        "/v1/images/captions",
        "/v1/images/variations",
        "/v1/audio/diarizations",
    ] {
        let response = router
            .clone()
            .oneshot(Request::post(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
        assert!(operations["deprecations"].get(path).is_none(), "{path}");
        assert!(
            operations["endpoints"]
                .as_array()
                .unwrap()
                .iter()
                .all(|entry| entry["path"] != path),
            "{path}"
        );
    }
}

fn live_media_router(
    ids: &[&str],
    cpu_model: Option<&str>,
) -> (Router, Arc<crate::inference::AppState>) {
    let catalog: crate::schema::CatalogFile =
        serde_json::from_str(include_str!("../../config/catalog.json")).unwrap();
    let mut models = catalog
        .models
        .into_iter()
        .filter(|model| ids.contains(&model.id.as_str()))
        .map(crate::config::ModelConfig::try_from)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(models.len(), ids.len());
    if let Some(id) = cpu_model {
        models
            .iter_mut()
            .find(|model| model.id == id)
            .unwrap()
            .runtime
            .as_mut()
            .unwrap()
            .gpu_layers = 0;
    }
    let config = ModelRegistry {
        models,
        ..Default::default()
    };
    let inference = Arc::new(crate::inference::AppState::new(&config));
    let router = create_router(AppState::new(
        inference.clone(),
        Arc::new(ProxyService::new(&config)),
        config,
    ));
    (router, inference)
}

#[tokio::test]
#[ignore = "requires installed local ASR and a standard audio.cpp diarization engine"]
async fn live_consolidated_diarized_transcription() {
    let asr = "whisper-large-v3";
    let diarizer = "nemotron-3-diarization-100m-q8-0";
    let (router, inference) = live_media_router(&[asr, diarizer], Some(diarizer));
    let audio = multipart_fixture(
        &[
            ("model", asr),
            ("diarization_model", diarizer),
            ("response_format", "diarized_json"),
            ("language", "en"),
        ],
        "file",
        "speech-test.wav",
        include_bytes!("../../tests/fixtures/audio/speech-test.wav"),
    );
    let response = router
        .oneshot(audio("/v1/audio/transcriptions"))
        .await
        .unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let body = to_bytes(response.into_body(), 1_048_576).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(headers["x-model-diarization-served"], diarizer);
    let result: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let segments = result["segments"].as_array().unwrap();
    assert!(
        segments.iter().any(|segment| segment["speaker"].is_string()
            && segment["text"]
                .as_str()
                .is_some_and(|text| !text.trim().is_empty())),
        "{result}"
    );
    println!(
        "Diarized transcription returned {} speaker segments",
        segments.len()
    );
    for id in inference.loaded_models() {
        assert!(inference.unload_model(&id).unwrap());
    }
}

#[tokio::test]
#[ignore = "requires an installed Qwen Image Edit model and sd.cpp engine"]
async fn live_consolidated_image_variation() {
    let image_model = "qwen-image-edit-2511-20.4b-q3-k-l";
    let (router, inference) = live_media_router(&[image_model], None);
    let image = multipart_fixture(
        &[
            ("model", image_model),
            ("prompt", VARIATION_PROMPT),
            ("size", "256x256"),
            ("steps", "4"),
            ("seed", "42"),
        ],
        "image",
        "input.png",
        include_bytes!("../../tests/fixtures/studio/off-center.png"),
    );
    let response = router.oneshot(image("/v1/images/edits")).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 4_194_304).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let result: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(result["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert!(image::load_from_memory(&bytes).is_ok());
    println!(
        "Image edits returned a valid generated image ({} bytes)",
        bytes.len()
    );
    assert!(inference.unload_model(image_model).unwrap());
}

#[tokio::test]
async fn specialist_inference_preserves_route_validation() {
    use serde_json::{Value, json};
    let (router, _) = app(None);
    let catalog = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let published: Value =
        serde_json::from_slice(&to_bytes(catalog.into_body(), 65_536).await.unwrap()).unwrap();
    let tasks = published["operations"]["specialist_inference"]["json_tasks"]
        .as_object()
        .unwrap();
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD
            .encode(include_bytes!("../../tests/fixtures/studio/off-center.png"))
    );
    for (task, description) in tasks {
        let Some(route) = description["equivalent_route"].as_str() else {
            assert_eq!(task, "video_matting");
            let invalid = json!({"type": task, "model": "unknown", "video": "not a data URI"});
            let (status, body) = specialist_test_response(&router, "/v1/inference", &invalid).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["code"], "invalid_video");
            continue;
        };
        let mut body = match task.as_str() {
            "video_generation" => json!({"model":"unknown", "prompt":"A red rectangle"}),
            "mesh_generation" => json!({"model":"unknown", "parameters":{}}),
            "nlu_intent" => json!({"model":"unknown", "text":"Test the inference route"}),
            "image_style_transfer" => {
                json!({"model":"unknown", "content_image":image, "style_image":image})
            }
            "image_grounding" => json!({"model":"unknown", "image":image, "query":"red rectangle"}),
            "recognize_objects" => json!({"model":"unknown", "image":image, "targets":[]}),
            _ => json!({"model":"unknown", "image":image}),
        };
        let original = specialist_test_response(&router, route, &body).await;
        body["type"] = json!(task);
        let typed = specialist_test_response(&router, "/v1/inference", &body).await;
        assert_eq!(typed, original, "{task}");
    }

    let raw = json!({"type":"image_depth","image_bytes":[1],"preview":false});
    let (status, body) = specialist_test_response(&router, "/v1/inference", &raw).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(String::from_utf8_lossy(&body).contains("A model ID is required"));
}

async fn specialist_test_response(
    router: &Router,
    path: &str,
    body: &serde_json::Value,
) -> (StatusCode, Vec<u8>) {
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    (
        response.status(),
        to_bytes(response.into_body(), 1_048_576)
            .await
            .unwrap()
            .to_vec(),
    )
}

#[tokio::test]
async fn specialist_speech_to_speech_preserves_wav_and_provenance() {
    struct Audio;
    impl InferenceEngine for Audio {
        fn id(&self) -> &str {
            "fixture"
        }
        fn execute(
            &self,
            task: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            assert!(
                matches!(task, InferenceTaskRequest::SpeechToSpeech { target_language, .. } if target_language == "eng")
            );
            Ok(InferenceOutput {
                response: InferenceTaskResponse::Audio(
                    include_bytes!("../../tests/fixtures/audio/speech-test.wav").to_vec(),
                ),
                usage: Default::default(),
            })
        }
    }
    let (router, _) = app(Some(Arc::new(Audio)));
    let fixture = include_bytes!("../../tests/fixtures/audio/speech-test.wav");
    let request = multipart_fixture(
        &[("model", "fixture"), ("target_language", "eng")],
        "file",
        "speech.wav",
        fixture,
    );
    let response = router
        .oneshot(request("/v1/inference?type=speech_to_speech"))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
    assert_eq!(response.headers()["x-model-served"], "fixture");
    assert_eq!(response.headers()["x-model-execution"], "local");
    assert_eq!(
        to_bytes(response.into_body(), 1_048_576)
            .await
            .unwrap()
            .as_ref(),
        fixture
    );
}

#[tokio::test]
#[ignore = "requires configured local ONNX image models and runtime"]
async fn live_specialist_vision_preserves_results() {
    use serde_json::{Value, json};
    crate::embedding::initialize(&std::env::current_dir().unwrap()).unwrap();
    let (router, inference) = live_media_router(&["yolo26x", "enet-b2-emotion"], None);
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD
            .encode(include_bytes!("../../tests/fixtures/studio/off-center.png"))
    );
    for (model, task, route, field) in [
        ("yolo26x", "detect_objects", "/v1/images/detections", "data"),
        (
            "enet-b2-emotion",
            "image_classification",
            "/v1/images/classifications",
            "heads",
        ),
    ] {
        let mut body = json!({"model":model,"image":image});
        let (status, old_result) = specialist_test_response(&router, route, &body).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&old_result)
        );
        body["type"] = json!(task);
        let (status, new_result) = specialist_test_response(&router, "/v1/inference", &body).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&new_result)
        );
        let old: Value = serde_json::from_slice(&old_result).unwrap();
        let new: Value = serde_json::from_slice(&new_result).unwrap();
        assert_eq!(new["model"], model);
        assert!(new[field].is_array(), "{new}");
        assert_eq!(old[field], new[field]);
        assert!(inference.unload_model(model).unwrap());
    }
}

#[tokio::test]
async fn trellis_image_mesh_route_returns_binary_glb() {
    struct MeshFixture;
    impl InferenceEngine for MeshFixture {
        fn id(&self) -> &str {
            "fixture"
        }
        fn execute(
            &self,
            task: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            assert!(
                matches!(task, InferenceTaskRequest::ImageMeshGeneration { image_bytes }
                if image_bytes.starts_with(b"\x89PNG"))
            );
            Ok(InferenceOutput {
                response: InferenceTaskResponse::MeshGlb {
                    glb:
                        b"glTF\x02\0\0\0\x30\0\0\0\x1c\0\0\0JSON{\"asset\":{\"version\":\"2.0\"}} "
                            .to_vec(),
                },
                usage: Default::default(),
            })
        }
    }
    let (_, state) = app(None);
    let mut config = state.config().clone();
    config.models[0].tasks = vec!["image-to-mesh".into()];
    config.models[0].engine.as_mut().unwrap().supported =
        vec![crate::config::EngineKind::TrellisCpp];
    state.reload_catalog(config);
    let engine: Arc<dyn InferenceEngine> = Arc::new(MeshFixture);
    {
        let mut registry = state.inference.registry.lock().unwrap();
        registry.engines.insert("fixture".into(), engine.clone());
        registry.engine_leases.push((
            crate::config::EngineKind::TrellisCpp,
            Arc::downgrade(&engine),
        ));
    }
    let router = create_router((*state).clone());
    let image = include_bytes!("../../tests/fixtures/studio/off-center.png");
    let valid = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(image)
    );
    for (path, image, status) in [
        ("/v1/meshes/generations", valid.as_str(), StatusCode::OK),
        ("/v1/inference", valid.as_str(), StatusCode::OK),
        (
            "/v1/meshes/generations",
            "file.png",
            StatusCode::BAD_REQUEST,
        ),
        ("/v1/inference", "file.png", StatusCode::BAD_REQUEST),
    ] {
        let mut body = serde_json::json!({"model":"fixture","image":image});
        if path == "/v1/inference" {
            body["type"] = "mesh_generation".into();
        }
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), status);
        if status == StatusCode::OK {
            assert_eq!(response.headers()["content-type"], "model/gltf-binary");
            assert_eq!(response.headers()["x-model-served"], "fixture");
            assert_eq!(response.headers()["x-model-execution"], "local");
            assert!(
                to_bytes(response.into_body(), 128)
                    .await
                    .unwrap()
                    .starts_with(b"glTF")
            );
        }
    }
}

#[tokio::test]
async fn local_execution_contract_refuses_proxy_and_unsupported_routes() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let received = Arc::new(AtomicUsize::new(0));
    let counter = received.clone();
    let upstream = Router::new().fallback(axum::routing::any(move || {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "mock cloud received request",
            )
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let (_, state) = app(None);
    let mut config = state.config().clone();
    let discovered_local = config.models[0].clone();
    let model = &mut config.models[0];
    model.provider = crate::config::ProviderType::OpenAi;
    model.engine = None;
    model.base_url = Some(url);
    model.rate_limit = Some(crate::config::RateLimitConfig {
        max_retries: 0,
        ..Default::default()
    });
    state.reload_catalog(config.clone());
    assert!(
        state
            .inference
            .get_local_engine(&discovered_local, false)
            .is_err()
    );
    assert_eq!(received.load(Ordering::SeqCst), 0);
    let router = create_router(AppState::new(
        state.inference.clone(),
        Arc::new(ProxyService::new(&config)),
        config,
    ));
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let capabilities: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 32768).await.unwrap()).unwrap();
    assert_eq!(
        capabilities["local_execution"],
        serde_json::json!({
            "version": 1,
            "request_header": "x-rune-local-only",
            "request_value": "1",
            "endpoints": [{"method":"POST","path":"/v1/chat/completions"}]
        })
    );
    for (uri, id, value, duplicate, code) in [
        (
            "/v1/chat/completions",
            "fixture",
            "1",
            false,
            "model_not_found",
        ),
        (
            "/v1/chat/completions",
            "missing",
            "1",
            false,
            "model_not_found",
        ),
        (
            "/v1/chat/completions",
            "fixture",
            "true",
            false,
            "invalid_local_execution_constraint",
        ),
        (
            "/v1/chat/completions",
            "fixture",
            "1",
            true,
            "invalid_local_execution_constraint",
        ),
        (
            "/v1/embeddings",
            "fixture",
            "1",
            false,
            "local_execution_unsupported",
        ),
        (
            "/v1/responses",
            "fixture",
            "1",
            false,
            "local_execution_unsupported",
        ),
    ] {
        let mut request = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header("x-rune-local-only", value);
        if duplicate {
            request = request.header("x-rune-local-only", "1");
        }
        let response = router
            .clone()
            .oneshot(
                request
                    .body(Body::from(
                        serde_json::json!({
                            "model":id,"messages":[{"role":"user","content":"LOCAL_ONLY_SENTINEL"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(response.status().is_client_error(), "{uri}");
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(body["error"]["code"], code, "{uri}");
        assert_eq!(received.load(Ordering::SeqCst), 0);
    }
    let control = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"fixture","messages":[{"role":"user","content":"control"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(control.status(), StatusCode::NOT_FOUND);
    assert_eq!(received.load(Ordering::SeqCst), 0);
    server.abort();
}

#[tokio::test]
async fn local_execution_pins_configuration_and_preserves_residency_policy() {
    let (router, state) = app(Some(Arc::new(StructuredEngine("READY", false))));
    let mut config = state.config().clone();
    config.models[0].engine = Some(crate::config::EngineConfig {
        supported: vec![crate::config::EngineKind::LlamaServer],
        preferred: None,
    });
    state.reload_catalog(config);
    let expected = state.config().models[0].clone();
    state
        .inference
        .registry
        .lock()
        .unwrap()
        .engine_configs
        .insert(expected.id.clone(), expected.clone());
    let request = |id: &str, no_swap: bool| {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("x-rune-local-only", "1");
        if no_swap {
            builder = builder.header("x-no-swap", "1");
        }
        builder
            .body(Body::from(
                serde_json::json!({"model":id,
            "messages":[{"role":"user","content":"LOCAL_ONLY_SENTINEL"}]})
                .to_string(),
            ))
            .unwrap()
    };
    let response = router
        .clone()
        .oneshot(request("fixture", false))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["x-rune-local-only"], "1");
    let pinned = state.inference.get_local_engine(&expected, false).unwrap();
    let mut changed = state.config().clone();
    changed.models[0].model_path = "different.gguf".into();
    state.reload_catalog(changed.clone());
    assert!(state.inference.get_local_engine(&expected, false).is_err());
    assert!(
        state
            .inference
            .get_local_engine(&changed.models[0], false)
            .is_err()
    );
    let response = router
        .clone()
        .oneshot(request("fixture", false))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
    changed.models[0].provider = crate::config::ProviderType::OpenAi;
    state.reload_catalog(changed);
    assert!(state.inference.get_local_engine(&expected, false).is_err());
    assert!(Arc::ptr_eq(
        &pinned,
        &state.inference.registry.lock().unwrap().engines["fixture"]
    ));
    let mut restored = state.config().clone();
    assert!(restored.models.is_empty());
    restored.models.push(expected.clone());
    restored.models[0].aliases.push("alias".into());
    state.reload_catalog(restored);
    let response = router
        .clone()
        .oneshot(request("alias", false))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    state.inference.registry.lock().unwrap().engines.clear();
    let response = router.oneshot(request("fixture", true)).await.unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
}

#[tokio::test]
async fn unverified_models_are_refused_before_execution() {
    let (router, state) = app(Some(Arc::new(FailingEngine)));
    state.config.write().unwrap().models[0].tasks.clear();
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"fixture","input":"hello"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["error"]["code"], "model_tasks_unverified");
}

#[tokio::test]
async fn task_combinations_are_checked_before_loading_or_proxying() {
    let image = serde_json::json!({"type":"image_url","image_url":{"url":"invalid-image"}});
    let audio = serde_json::json!({"type":"input_audio","input_audio":{"data":"invalid-audio","format":"wav"}});
    for (uri, tasks, body, code) in [
        (
            "/v1/chat/completions",
            vec!["text-to-text"],
            serde_json::json!({"messages":[{"role":"user","content":"hello"}],"modalities":["text","audio"]}),
            "unsupported_output_modality",
        ),
        (
            "/v1/chat/completions",
            vec![],
            serde_json::json!({"messages":[{"role":"user","content":"hello"}]}),
            "model_tasks_unverified",
        ),
        (
            "/v1/chat/completions",
            vec!["text-to-embedding"],
            serde_json::json!({"messages":[{"role":"user","content":"hello"}]}),
            "model_task_unsupported",
        ),
        (
            "/v1/chat/completions",
            vec!["text-image-to-text", "audio-to-text"],
            serde_json::json!({"messages":[{"role":"user","content":[image.clone(),audio.clone()]}]}),
            "model_task_unsupported",
        ),
        (
            "/v1/inference",
            vec!["text-to-text"],
            serde_json::json!({"type":"embedding","input":["hello"]}),
            "model_task_unsupported",
        ),
        (
            "/v1/inference",
            vec!["text-image-to-text", "audio-to-text"],
            serde_json::json!({"type":"tool_call","prompt":"hello","schema":[],"images":[[1]],"audios":[[2]]}),
            "model_task_unsupported",
        ),
        (
            "/v1/inference",
            vec!["text-to-image"],
            serde_json::json!({"type":"image_generation","prompt":"square"}),
            "engine_task_unsupported",
        ),
    ] {
        for cloud in [false, true] {
            if cloud && code == "engine_task_unsupported" {
                continue;
            }
            let (router, state) = app(None);
            let mut body = body.clone();
            body["model"] = "fixture".into();
            {
                let mut config = state.config.write().unwrap();
                let model = &mut config.models[0];
                model.tasks = tasks.iter().map(|task| (*task).to_string()).collect();
                if cloud {
                    model.provider = crate::config::ProviderType::Google;
                    model.engine = None;
                }
            }
            let response = router
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if code == "model_tasks_unverified" {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                },
                "{uri}, cloud={cloud}"
            );
            let value: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap())
                    .unwrap();
            assert_eq!(value["error"]["code"], code, "{uri}, cloud={cloud}");
            let registry = state.inference.registry.lock().unwrap();
            assert!(registry.loaded_models().is_empty() && registry.loading_models().is_empty());
        }
    }
}

#[test]
fn task_subsets_require_one_matching_claim_and_implemented_engine() {
    let (_, state) = app(None);
    let mut model = state.config().models[0].clone();
    model.tasks = vec!["text-image-to-text".into()];
    for (inputs, output, engine, expected) in [
        (vec!["text"], "text", None, true),
        (vec!["image"], "text", None, true),
        (vec!["text", "image"], "text", None, true),
        (vec!["text", "audio"], "text", None, false),
        (vec!["text"], "embedding", None, false),
        (
            vec!["image"],
            "text",
            Some(crate::config::EngineKind::Needle),
            false,
        ),
        (
            vec!["text"],
            "text",
            Some(crate::config::EngineKind::SdServer),
            false,
        ),
        (
            vec!["image"],
            "text",
            Some(crate::config::EngineKind::LlamaServer),
            false,
        ),
    ] {
        assert_eq!(
            super::task::Requirements::new(&inputs, output, "chat")
                .validate(&model, engine)
                .is_ok(),
            expected
        );
    }
    model.tasks = vec!["image-to-text".into()];
    let request = serde_json::from_value(serde_json::json!({"model":"fixture","messages":[
        {"role":"user","content":[{"type":"image_url","image_url":{"url":"image"}}]}
    ]}))
    .unwrap();
    assert!(
        super::task::Requirements::chat(&request)
            .validate(&model, None)
            .is_ok()
    );

    let root = std::env::temp_dir().join(format!(
        "rune-task-projector-{}",
        crate::setup::generate_api_key()
    ));
    let projector = root.join("projector.gguf");
    model.mmproj_path = Some(projector.to_string_lossy().into_owned());
    model.tasks = vec!["text-image-audio-to-text".into()];
    for (vision, audio, inputs, expected) in [
        (true, false, vec!["image"], true),
        (true, false, vec!["audio"], false),
        (false, true, vec!["image"], false),
        (true, true, vec!["image", "audio"], true),
    ] {
        crate::detect::testing::Gguf::new("clip")
            .bool_kv("clip.has_vision_encoder", vision)
            .bool_kv("clip.has_audio_encoder", audio)
            .write(&projector);
        assert_eq!(
            super::task::Requirements::new(&inputs, "text", "chat")
                .validate(&model, Some(crate::config::EngineKind::LlamaServer))
                .is_ok(),
            expected
        );
    }
    std::fs::remove_file(projector).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[tokio::test]
#[ignore = "requires the configured Qwen3.5 4B weights, projector and llama.cpp; runs GPU inference"]
async fn live_chat_image_caption() {
    use serde_json::{Value, json};
    let id = "qwen3.5-4b-q4-k-m";
    let catalog: crate::schema::CatalogFile =
        serde_json::from_str(include_str!("../../config/catalog.json")).unwrap();
    let model = crate::config::ModelConfig::try_from(
        catalog
            .models
            .into_iter()
            .find(|model| model.id == id)
            .unwrap(),
    )
    .unwrap();
    let config = ModelRegistry {
        models: vec![model],
        ..Default::default()
    };
    let inference = Arc::new(crate::inference::AppState::new(&config));
    let router = create_router(AppState::new(
        inference.clone(),
        Arc::new(ProxyService::new(&config)),
        config,
    ));
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD
            .encode(include_bytes!("../../tests/fixtures/studio/off-center.png"))
    );
    let body = json!({"model":id,"messages":[{"role":"user","content":[
        {"type":"text","text":"Provide a concise, single-sentence caption for this image."},
        {"type":"image_url","image_url":{"url":image}}
    ]}],"max_tokens":256,"temperature":0.2,"reasoning_effort":"none"});
    let response = router
        .oneshot(
            Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), 1_048_576).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(headers["x-model-served"], id);
    let payload: Value = serde_json::from_slice(&bytes).unwrap();
    let caption = payload
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let normalized = caption.to_ascii_lowercase();
    assert!(
        normalized.contains("red")
            && (normalized.contains("rectangle") || normalized.contains("square")),
        "{payload}"
    );
    println!("{caption}");
    assert!(inference.unload_model(id).unwrap());
}

#[tokio::test]
#[ignore = "requires the configured MiniCPM weights, projector and installed llama-server; runs real GPU inference"]
async fn live_minicpm_task_combinations() {
    let catalog: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string("config/catalog.json").unwrap()).unwrap();
    let entry: crate::schema::ModelEntry = serde_json::from_value(
        catalog["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "minicpm-o-4.5-8.2b-q8-0")
            .unwrap()
            .clone(),
    )
    .unwrap();
    let mut model = crate::config::ModelConfig::try_from(entry).unwrap();
    model.runtime.as_mut().unwrap().context_length = 4096;
    let mut config = ModelRegistry::default();
    config.models.push(model);
    let inference = Arc::new(crate::inference::AppState::new(&config));
    let state = AppState::new(
        inference.clone(),
        Arc::new(ProxyService::new(&config)),
        config,
    );
    let router = create_router(state);
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD
            .encode(include_bytes!("../../tests/fixtures/studio/off-center.png"))
    );
    for (task, content, expected) in [
        (
            "text-to-text",
            serde_json::json!("Reply with READY only."),
            vec!["ready"],
        ),
        (
            "text-image-to-text",
            serde_json::json!([
                {"type":"text","text":"Describe the colored shape and its position in one sentence."},
                {"type":"image_url","image_url":{"url":image}}
            ]),
            vec!["red", "square"],
        ),
    ] {
        let body = serde_json::json!({"model":"minicpm-o-4.5-8.2b-q8-0","messages":[{"role":"user","content":content}],"thinking":false,"reasoning_effort":"none","temperature":0,"max_tokens":64});
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("x-rune-local-only", "1")
            .header("content-type", "application/json");
        if task == "text-image-to-text" {
            request = request.header("x-no-swap", "1");
        }
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(240),
            router
                .clone()
                .oneshot(request.body(Body::from(body.to_string())).unwrap()),
        )
        .await
        .unwrap()
        .unwrap();
        let status = response.status();
        assert_eq!(response.headers()["x-rune-local-only"], "1");
        assert_eq!(response.headers()["x-model-locality"], "local");
        assert_eq!(
            response.headers()["x-model-resident"],
            if task == "text-to-text" {
                "false"
            } else {
                "true"
            }
        );
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, StatusCode::OK, "{task}: {value}");
        let answer = value["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(
            expected
                .iter()
                .all(|word| answer.to_ascii_lowercase().contains(word)),
            "{task}: {answer}"
        );
        println!("{task}: {answer}");
        if task == "text-to-text" {
            let state = inference.clone();
            tokio::task::spawn_blocking(move || {
                assert!(state.unload_model("minicpm-o-4.5-8.2b-q8-0").unwrap());
                assert!(state.loaded_models().is_empty());
                state.load_model("minicpm-o-4.5-8.2b-q8-0").unwrap();
                state.load_model("minicpm-o-4.5-8.2b-q8-0").unwrap();
                println!("Manual unload and prompt-free reload succeeded");
            })
            .await
            .unwrap();
        }
    }
    let state = inference.clone();
    tokio::task::spawn_blocking(move || {
        assert!(state.unload_model("minicpm-o-4.5-8.2b-q8-0").unwrap())
    })
    .await
    .unwrap();
    drop(router);
    drop(inference);
}

#[test]
fn primitive_catalog_roundtrip_keeps_tasks_and_engine_order() {
    let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
        "id":"fixture","name":"Fixture","tasks":["text-to-text", "text-image-to-text"],
        "engine":{"supported":["llama-server","llama-server-prism"],"preferred":"llama-server-prism"},
        "local":{"path":"model.gguf"}
    })).unwrap();
    let value = serde_json::to_value(&entry).unwrap();
    assert!(value.get("modality").is_none());
    assert!(value.get("sampling").is_none());
    assert!(value.get("extra").is_none());
    assert_eq!(
        value["engine"],
        serde_json::json!(["llama-server-prism", "llama-server"])
    );
    let restored: crate::schema::ModelEntry = serde_json::from_value(value).unwrap();
    let model = crate::config::ModelConfig::try_from(restored).unwrap();
    assert!(model.is_vision());
    assert!(!model.supports_audio());
    assert!(!model.supports_tool_calls());
}

#[test]
fn tool_call_evidence_roundtrips_and_respects_engine_and_conflicts() {
    use crate::config::EngineKind;
    let artifact = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let mut value = serde_json::json!({
        "id": "fixture", "name": "Fixture", "tasks": ["text-to-text"],
        "engine": ["llama-server", "llama-server-prism"],
        "local": {"path": artifact.to_str().unwrap()},
        "tool_call_support": {"status": "supported", "verified_with": [
            {"engine": "llama-server", "version": "test version"}
        ]}
    });
    let entry: crate::schema::ModelEntry = serde_json::from_value(value.clone()).unwrap();
    let saved = serde_json::to_value(entry).unwrap();
    assert_eq!(saved["tool_call_support"], value["tool_call_support"]);
    let mut model = crate::config::ModelConfig::try_from(
        serde_json::from_value::<crate::schema::ModelEntry>(saved).unwrap(),
    )
    .unwrap();
    assert!(model.supports_tool_calls_with_engine(Some(EngineKind::LlamaServer)));
    assert!(!model.supports_tool_calls_with_engine(Some(EngineKind::LlamaServerPrism)));
    assert_eq!(
        super::model_config_to_info(&model, &[], &[], None, None).tool_calls,
        Some(true)
    );
    assert_eq!(
        super::model_config_to_info(&model, &[], &[], None, Some(EngineKind::LlamaServerPrism))
            .tool_calls,
        Some(false)
    );
    model.model_path = artifact.join("missing").to_string_lossy().into_owned();
    assert!(!model.supports_tool_calls());

    value["tool_call_support"]["verified_with"] = serde_json::json!([]);
    let entry = serde_json::from_value::<crate::schema::ModelEntry>(value.clone()).unwrap();
    assert!(crate::config::ModelConfig::try_from(entry).is_err());
    value["capabilities"] = serde_json::json!(["Tool Call"]);
    value["tool_call_support"] = serde_json::json!({"status":"unsupported","reason":"policy"});
    let entry = serde_json::from_value::<crate::schema::ModelEntry>(value).unwrap();
    assert!(crate::config::ModelConfig::try_from(entry).is_err());
}

#[test]
fn structured_output_evidence_controls_discovery_and_execution() {
    use crate::config::EngineKind;
    let artifact = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let mut value = serde_json::json!({
        "id":"fixture", "name":"Fixture", "tasks":["text-to-text"],
        "engine":["llama-server", "llama-server-prism"],
        "local":{"path":artifact.to_str().unwrap()},
        "structured_output_support":{"status":"supported", "verified_with":[{"engine":"llama-server", "version":"test version"}]}
    });
    let entry: crate::schema::ModelEntry = serde_json::from_value(value.clone()).unwrap();
    let saved = serde_json::to_value(entry).unwrap();
    assert_eq!(
        saved["structured_output_support"],
        value["structured_output_support"]
    );
    let mut model = crate::config::ModelConfig::try_from(
        serde_json::from_value::<crate::schema::ModelEntry>(saved).unwrap(),
    )
    .unwrap();
    assert!(model.supports_structured_output());
    assert!(
        super::model_config_to_info(&model, &[], &[], None, None)
            .capabilities
            .unwrap()
            .contains(&"Structured Output".to_string())
    );
    assert!(!model.supports_structured_output_with_engine(Some(EngineKind::LlamaServerPrism)));
    assert!(
        !super::model_config_to_info(&model, &[], &[], None, Some(EngineKind::LlamaServerPrism))
            .capabilities
            .unwrap()
            .contains(&"Structured Output".to_string())
    );
    model.model_path = artifact.join("missing").to_string_lossy().into_owned();
    assert!(!model.supports_structured_output());
    value["structured_output_support"]["verified_with"] = serde_json::json!([]);
    assert!(
        crate::config::ModelConfig::try_from(
            serde_json::from_value::<crate::schema::ModelEntry>(value.clone()).unwrap()
        )
        .is_err()
    );
    value["capabilities"] = serde_json::json!(["Structured Output"]);
    value["structured_output_support"] =
        serde_json::json!({"status":"unsupported", "reason":"policy"});
    assert!(
        crate::config::ModelConfig::try_from(
            serde_json::from_value::<crate::schema::ModelEntry>(value).unwrap()
        )
        .is_err()
    );
}

#[test]
fn image_reference_counts_are_model_engine_and_mask_specific() {
    use crate::config::EngineKind;
    let artifact = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let mut value = serde_json::json!({
        "id":"fixture", "name":"Fixture", "tasks":["text-image-to-image"],
        "engine":["sd-server"], "local":{"path":artifact.to_str().unwrap()},
        "image_reference_checks":[{"engine":"sd-server", "version":"test version", "counts":[3,4,6], "masked_counts":[3]}]
    });
    let entry: crate::schema::ModelEntry = serde_json::from_value(value.clone()).unwrap();
    let saved = serde_json::to_value(entry).unwrap();
    assert_eq!(
        saved["image_reference_checks"],
        value["image_reference_checks"]
    );
    let model = crate::config::ModelConfig::try_from(
        serde_json::from_value::<crate::schema::ModelEntry>(saved).unwrap(),
    )
    .unwrap();
    assert_eq!(
        model.image_reference_limit(Some(EngineKind::SdServer), false),
        4
    );
    assert_eq!(
        model.image_reference_limit(Some(EngineKind::SdServer), true),
        3
    );
    assert_eq!(
        model.image_reference_limit(Some(EngineKind::LlamaServer), false),
        2
    );
    let mut missing = model.clone();
    missing.model_path = artifact.join("missing").to_string_lossy().into_owned();
    assert_eq!(
        missing.image_reference_limit(Some(EngineKind::SdServer), false),
        2
    );
    missing.model_path = artifact.to_string_lossy().into_owned();
    missing.text_encoder_path = Some(artifact.join("missing").to_string_lossy().into_owned());
    assert_eq!(
        missing.image_reference_limit(Some(EngineKind::SdServer), false),
        2
    );
    let info = super::model_config_to_info(&model, &[], &[], None, None);
    assert_eq!(info.max_image_references, Some(4));
    assert_eq!(info.max_masked_image_references, Some(3));
    let mut mask = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
        400,
        240,
        image::Rgba([0, 0, 0, 0]),
    ))
    .write_to(&mut mask, image::ImageFormat::Png)
    .unwrap();
    let mask = mask.into_inner();
    let make_task = |count: usize, masked: bool| {
        let image = include_bytes!("../../tests/fixtures/studio/off-center.png").to_vec();
        crate::inference::types::InferenceTaskRequest::ImageEdit {
            prompt: "edit".into(),
            images: vec![image; count],
            mask: masked.then(|| mask.clone()),
            size: None,
            response_format: None,
            n: None,
            steps: None,
            cfg_scale: None,
            seed: None,
        }
    };
    assert!(
        super::task::Requirements::task(&make_task(4, false))
            .validate(&model, Some(EngineKind::SdServer))
            .is_ok()
    );
    assert!(
        super::task::Requirements::task(&make_task(5, false))
            .validate(&model, Some(EngineKind::SdServer))
            .is_err()
    );
    assert!(
        super::task::Requirements::task(&make_task(3, true))
            .validate(&model, Some(EngineKind::SdServer))
            .is_ok()
    );
    assert!(
        super::task::Requirements::task(&make_task(4, true))
            .validate(&model, Some(EngineKind::SdServer))
            .is_err()
    );
    value["image_reference_checks"][0]["masked_counts"] = serde_json::json!([5]);
    assert!(
        crate::config::ModelConfig::try_from(
            serde_json::from_value::<crate::schema::ModelEntry>(value).unwrap()
        )
        .is_err()
    );
}

#[tokio::test]
async fn portrait_matting_rejects_bad_image_and_unsupported_model() {
    let (router, _) = app(None);
    for (image, code) in [
        (
            "data:image/png;base64,bm90YW5pbWFnZQ==".to_string(),
            "invalid_image",
        ),
        (
            format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD
                    .encode(include_bytes!("../../tests/fixtures/studio/off-center.png"))
            ),
            "model_task_unsupported",
        ),
    ] {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/images/portrait-mattings")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({"model":"fixture","image":image}).to_string(),
            ))
            .unwrap();
        let response = router.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(body["error"]["code"], code);
    }
}

#[test]
fn portrait_matting_discovery_is_specific_to_reviewed_model_and_engine() {
    let model = serde_json::json!({
        "id": "birefnet-matting", "name": "BiRefNet Matting",
        "engine": ["onnx"], "tasks": ["image-to-matting"],
        "capabilities": ["Portrait Matting"], "local": {"path":"Cargo.toml"}
    });
    let entry: crate::schema::ModelEntry = serde_json::from_value(model).unwrap();
    let config = crate::config::ModelConfig::try_from(entry).unwrap();
    let info = super::model_config_to_info(
        &config,
        &[],
        &[],
        None,
        Some(crate::config::EngineKind::Onnx),
    );
    let matting = info.portrait_matting.unwrap();
    assert_eq!((matting.input_width, matting.input_height), (1024, 1024));
    assert_eq!(matting.max_source_pixels, 40_000_000);
    assert!(
        super::model_config_to_info(
            &config,
            &[],
            &[],
            None,
            Some(crate::config::EngineKind::LlamaServer)
        )
        .portrait_matting
        .is_none()
    );
}

#[tokio::test]
async fn models_list_excludes_missing_local_assets() {
    let (router, state) = app(None);
    let mut config = state.config().clone();
    let mut missing_weights = config.models[0].clone();
    missing_weights.id = "missing-weights".into();
    missing_weights.model_path = "missing-weights-fixture.onnx".into();
    let mut missing_projector = config.models[0].clone();
    missing_projector.id = "missing-projector".into();
    missing_projector.mmproj_path = Some("missing-projector-fixture.gguf".into());
    let mut missing_vae = config.models[0].clone();
    missing_vae.id = "missing-vae".into();
    missing_vae.vae_path = Some("missing-vae.safetensors".into());
    let mut missing_adapter = config.models[0].clone();
    missing_adapter.id = "missing-adapter".into();
    missing_adapter.lora.push(crate::config::LoraConfig {
        name: "adapter".into(),
        path: "absent.gguf".into(),
        scale: 1.0,
    });
    config.models.extend([
        missing_weights,
        missing_projector,
        missing_vae,
        missing_adapter,
    ]);
    state.reload_catalog(config);

    let response = router
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let result: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    let models = result["data"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["id"], "fixture");
    assert_eq!(models[0]["installed"], true);
}

#[tokio::test]
async fn models_filter_matches_explicit_metadata_and_rejects_invalid_bounds() {
    let (router, state) = app(None);
    let mut model = state.config().models[0].clone();
    model.tasks.clear();
    let mut known = model.clone();
    known.capabilities = Some(vec!["Uncensored".into(), "Text-to-Image".into()]);
    known.tasks = vec!["text-to-image".into()];
    assert_eq!(known.modalities_in(), vec!["text"]);
    assert_eq!(known.modalities_out(), vec!["image"]);
    let mut multimodal = known.clone();
    multimodal.tasks = vec!["text-to-text".into(), "text-image-to-text".into()];
    assert_eq!(multimodal.modalities_in(), vec!["text", "image"]);
    assert_eq!(multimodal.modalities_out(), vec!["text"]);
    assert!(model.modalities_in().is_empty());
    assert!(model.modalities_out().is_empty());
    known.total_params = Some(7_000_000_000);
    known.model_path = "model-Q8_0.gguf".into();
    assert!(
        ModelFilters {
            censorship: Some("uncensored".into()),
            modality: Some("text_to_image".into()),
            min_params: Some(7_000_000_000),
            max_params: Some(7_000_000_000),
            quantization: Some("q8_0".into()),
        }
        .matches(&known)
    );
    assert!(
        ModelFilters {
            censorship: Some("censored".into()),
            ..Default::default()
        }
        .matches(&model)
    );
    assert!(
        !ModelFilters {
            censorship: Some("uncensored".into()),
            ..Default::default()
        }
        .matches(&model)
    );
    assert!(
        !ModelFilters {
            min_params: Some(1),
            ..Default::default()
        }
        .matches(&model)
    );
    assert!(
        !ModelFilters {
            modality: Some("text-to-image".into()),
            ..Default::default()
        }
        .matches(&model)
    );
    for (uri, status, count) in [
        ("/v1/models?censorship=censored", StatusCode::OK, Some(1)),
        ("/v1/models?censorship=uncensored", StatusCode::OK, Some(0)),
        ("/v1/models?uncensored=true", StatusCode::BAD_REQUEST, None),
        ("/v1/models?modality=vision", StatusCode::BAD_REQUEST, None),
        (
            "/v1/models?min_params=10&max_params=1",
            StatusCode::BAD_REQUEST,
            None,
        ),
    ] {
        let response = router
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), status);
        if let Some(count) = count {
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["data"].as_array().unwrap().len(), count);
        }
    }
}

#[test]
fn task_metadata_requires_explicit_unique_input_output_types() {
    for task in [
        "text-to-text",
        "text-image-to-image",
        "text-image-audio-video-to-text",
        "audio-to-embedding",
        "text-image-to-decision",
        "text-to-intent",
    ] {
        assert!(crate::schema::valid_task(task), "{task}");
    }
    for task in [
        "vision",
        "omni",
        "text-to-",
        "-to-text",
        "text-text-to-image",
        "text-to-audio-audio",
        "text-to-unknown",
    ] {
        assert!(!crate::schema::valid_task(task), "{task}");
    }
}

#[test]
fn catalog_vision_models_do_not_match_unrelated_filters() {
    let catalog: crate::schema::CatalogFile =
        serde_json::from_str(include_str!("../../config/catalog.json")).unwrap();
    for id in ["qwen3.5-4b-q4-k-m", "minicpm-o-4.5-8.2b-q8-0"] {
        let entry = catalog
            .models
            .iter()
            .find(|entry| entry.id == id)
            .unwrap()
            .clone();
        let model = crate::config::ModelConfig::try_from(entry).unwrap();
        assert!(
            model.tasks.iter().any(|task| task == "text-image-to-text"),
            "{id}"
        );
        assert!(
            !ModelFilters {
                censorship: Some("uncensored".into()),
                ..Default::default()
            }
            .matches(&model),
            "{id}"
        );
        assert!(
            !ModelFilters {
                modality: Some("text-to-image".into()),
                ..Default::default()
            }
            .matches(&model),
            "{id}"
        );
    }
}

struct FailingEngine;
impl InferenceEngine for FailingEngine {
    fn id(&self) -> &str {
        "fixture"
    }
    fn execute(
        &self,
        _: &InferenceTaskRequest,
        _: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
        Err("fixture execution failure".into())
    }
}

fn app(engine: Option<Arc<dyn InferenceEngine>>) -> (Router, Arc<AppState>) {
    let model: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
        "id": "fixture", "name": "Fixture", "modality": "VisionText",
        "engine": {"supported": ["crispasr"]},
        "audio_operations": {
            "transcription":{"status":"supported","verified_with":[{"engine":"crispasr","version":"fixture"}]},
            "speech_translation":{"status":"supported","verified_with":[{"engine":"crispasr","version":"fixture"}]},
            "speech_generation":{"status":"supported","verified_with":[{"engine":"crispasr","version":"fixture"}]}
        },
        "tasks": ["text-image-to-text", "text-to-image", "text-image-to-image", "image-to-image", "audio-to-text",
            "text-to-audio", "audio-to-audio", "audio-to-diarization", "text-to-embedding",
            "image-to-embedding", "text-to-moderation", "text-image-to-detection", "text-image-to-decision", "text-to-intent"],
        "local": {"path": "Cargo.toml"}, "extra": {}
    }))
    .unwrap();
    let mut config = ModelRegistry::default();
    config
        .models
        .push(crate::config::ModelConfig::try_from(model).unwrap());
    let inference = Arc::new(crate::inference::AppState::new(&config));
    if let Some(engine) = engine {
        inference
            .registry
            .lock()
            .unwrap()
            .engines
            .insert("fixture".into(), engine);
    }
    let state = Arc::new(AppState::new(
        inference,
        Arc::new(ProxyService::new(&config)),
        config,
    ));
    (create_router((*state).clone()), state)
}

#[tokio::test]
async fn unsupported_effort_is_a_client_error_before_model_load() {
    let (router, state) = app(None);
    let mut config = state.config().clone();
    let model = &mut config.models[0];
    let id = "qwen4-35b-a3b-gsq-rco-iq3-s";
    model.id = id.into();
    model.tasks.push("text-to-text".into());
    model.engine = Some(crate::config::EngineConfig {
        supported: vec![crate::config::EngineKind::LlamaServer],
        preferred: None,
    });
    state.reload_catalog(config);
    let response = router
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let body: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    let info = &body["data"][0];
    assert_eq!(info["thinking_control"], "reasoning_effort");
    assert_eq!(
        info["reasoning_efforts"],
        serde_json::json!(["none", "low", "high", "xhigh"])
    );
    assert!(info["reasoning_effort_aliases"].get("medium").is_none());
    let response = router.oneshot(Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::json!({"model":id, "messages":[{"role":"user","content":"hello"}], "reasoning_effort":"medium"}).to_string())).unwrap()).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
    assert_eq!(body["error"]["param"], "reasoning_effort");
    assert_eq!(body["error"]["code"], "unsupported_reasoning_effort");
}

#[tokio::test]
async fn chat_reports_configured_model_load_failure_as_server_error() {
    let (router, state) = app(None);
    let mut config = state.config().clone();
    config.models[0].tasks.push("text-to-text".into());
    config.models[0].engine = Some(crate::config::EngineConfig {
        supported: vec![crate::config::EngineKind::LlamaServer],
        preferred: None,
    });
    // The wrong pin is only found by hashing during the first load; afterwards it is known.
    config.models[0].model_path = "Cargo.toml".into();
    config.models[0].sha256 = Some("0".repeat(64));
    state.reload_catalog(config);

    for (model, status, code) in [
        (
            "fixture",
            StatusCode::INTERNAL_SERVER_ERROR,
            "model_load_failed",
        ),
        (
            "fixture",
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
        ),
        ("missing", StatusCode::NOT_FOUND, "model_not_found"),
    ] {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": model,
                            "messages": [{"role": "user", "content": "hello"}]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), status);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(body["error"]["code"], code);
    }
}

fn json_routes() -> Vec<(&'static str, serde_json::Value)> {
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD
            .encode(include_bytes!("../../tests/fixtures/studio/off-center.png"))
    );
    vec![
        (
            "/v1/decisions",
            serde_json::json!({"model":"fixture","state":"inspect","images":[image],"questions":[{"name":"red","type":"noul","instruction":"Is red visible?"}]}),
        ),
        (
            "/v1/nlu/intents",
            serde_json::json!({"model":"fixture","text":"cancel","intents":["cancel","book"]}),
        ),
        (
            "/v1/embeddings",
            serde_json::json!({"model":"fixture","input":"text"}),
        ),
        (
            "/v1/ocr",
            serde_json::json!({"model":"fixture","document":{"image_url":image}}),
        ),
        (
            "/v1/images/grounding",
            serde_json::json!({"model":"fixture","image":image,"query":"red rectangle"}),
        ),
        (
            "/v1/images/generations",
            serde_json::json!({"model":"fixture","prompt":"red rectangle"}),
        ),
        (
            "/v1/images/detections",
            serde_json::json!({"model":"fixture","image":image}),
        ),
        (
            "/v1/images/embeddings",
            serde_json::json!({"model":"fixture","image":image}),
        ),
        (
            "/v1/images/recognize",
            serde_json::json!({"model":"fixture","image":image,"targets":[]}),
        ),
        (
            "/v1/images/upscales",
            serde_json::json!({"model":"fixture","image":image}),
        ),
        (
            "/v1/images/restorations",
            serde_json::json!({"model":"fixture","image":image}),
        ),
        (
            "/v1/images/style-transfers",
            serde_json::json!({"model":"fixture","content_image":image,"style_image":image}),
        ),
        (
            "/v1/moderations",
            serde_json::json!({"model":"fixture","input":"text"}),
        ),
        (
            "/v1/audio/speech",
            serde_json::json!({"model":"fixture","input":"hello","voice":"default"}),
        ),
        (
            "/v1/inference",
            serde_json::json!({"type":"embedding","model":"fixture","input":["text"],"dimensions":null}),
        ),
    ]
}

async fn verify_route(uri: &str, content_type: &str, body: Vec<u8>) {
    let (router, state) = app(None);
    let request = |header: &str, value: &str| {
        axum::http::Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", content_type)
            .header(header, value)
            .body(Body::from(body.clone()))
            .unwrap()
    };
    let response = router
        .clone()
        .oneshot(request("x-no-swap", "true"))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT, "{uri}");
    state
        .inference
        .registry
        .lock()
        .unwrap()
        .engines
        .insert("fixture".into(), Arc::new(FailingEngine));
    let response = router
        .clone()
        .oneshot(request("x-no-swap", "true"))
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "{uri}"
    );
    assert_eq!(response.headers()["x-model-served"], "fixture", "{uri}");
    assert_eq!(response.headers()["x-model-locality"], "local", "{uri}");
    assert_eq!(response.headers()["x-model-resident"], "true", "{uri}");
    assert!(response.headers().get("x-model-execution").is_none());
    state
        .concurrency
        .active_foreground
        .store(1, std::sync::atomic::Ordering::SeqCst);
    let response = router
        .oneshot(request("x-rune-priority", "background"))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{uri}");
    assert_eq!(response.headers()["retry-after"], "1");
}

macro_rules! json_route_contract {
    ($name:ident, $uri:literal) => {
        #[tokio::test]
        async fn $name() {
            let (_, body) = json_routes()
                .into_iter()
                .find(|(uri, _)| *uri == $uri)
                .unwrap();
            verify_route($uri, "application/json", serde_json::to_vec(&body).unwrap()).await;
        }
    };
}
json_route_contract!(decisions_contract, "/v1/decisions");
json_route_contract!(intents_contract, "/v1/nlu/intents");
json_route_contract!(embeddings_contract, "/v1/embeddings");
json_route_contract!(ocr_contract, "/v1/ocr");
json_route_contract!(grounding_contract, "/v1/images/grounding");
json_route_contract!(image_generation_contract, "/v1/images/generations");
json_route_contract!(detection_contract, "/v1/images/detections");
json_route_contract!(image_embedding_contract, "/v1/images/embeddings");
json_route_contract!(recognition_contract, "/v1/images/recognize");
json_route_contract!(upscale_contract, "/v1/images/upscales");
json_route_contract!(restoration_contract, "/v1/images/restorations");
json_route_contract!(style_transfer_contract, "/v1/images/style-transfers");
json_route_contract!(moderation_contract, "/v1/moderations");
json_route_contract!(speech_contract, "/v1/audio/speech");
json_route_contract!(inference_contract, "/v1/inference");

#[tokio::test]
async fn audio_upload_errors_precede_model_selection() {
    let (router, _) = app(None);
    for uri in [
        "/v1/audio/transcriptions",
        "/v1/audio/translations",
        "/v1/audio/speech-to-speech",
    ] {
        let request = multipart_fixture(&[], "file", "empty.wav", &[])(uri);
        let response = router.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{uri}");
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "missing_required_file", "{uri}");
        assert_eq!(json["error"]["param"], "file", "{uri}");
    }
    let oversized = vec![0; 25 * 1024 * 1024 + 1];
    let request =
        multipart_fixture(&[], "file", "large.wav", &oversized)("/v1/audio/transcriptions");
    let response = router.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "file_too_large");
    assert_eq!(json["error"]["param"], "file");
}

async fn multipart_contract(uri: &str, field: &str) {
    let mut body = format!("--fixture-boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nfixture\r\n--fixture-boundary\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nred rectangle\r\n--fixture-boundary\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"fixture.png\"\r\nContent-Type: application/octet-stream\r\n\r\n").into_bytes();
    body.extend_from_slice(include_bytes!("../../tests/fixtures/studio/off-center.png"));
    body.extend_from_slice(b"\r\n--fixture-boundary--\r\n");
    verify_route(uri, "multipart/form-data; boundary=fixture-boundary", body).await;
}
macro_rules! multipart_route_contract {
    ($name:ident, $uri:literal, $field:literal) => {
        #[tokio::test]
        async fn $name() {
            multipart_contract($uri, $field).await;
        }
    };
}
multipart_route_contract!(transcriptions_contract, "/v1/audio/transcriptions", "file");
multipart_route_contract!(translations_contract, "/v1/audio/translations", "file");
multipart_route_contract!(
    speech_to_speech_contract,
    "/v1/audio/speech-to-speech",
    "file"
);
multipart_route_contract!(image_edit_contract, "/v1/images/edits", "image");

#[tokio::test]
async fn audio_operations_discovery_and_both_routes_fail_closed_before_loading() {
    use crate::audio_operations::SupportStatus;
    for (status, expected, code) in [
        (
            SupportStatus::Unsupported,
            StatusCode::BAD_REQUEST,
            "model_operation_unsupported",
        ),
        (
            SupportStatus::Unverified,
            StatusCode::SERVICE_UNAVAILABLE,
            "model_operation_unverified",
        ),
    ] {
        let (_, state) = app(None);
        let mut config = state.config().clone();
        config.models[0].audio_operations.speech_translation =
            crate::audio_operations::OperationSupport {
                status,
                reason: Some("Translation is not established for this configuration".into()),
                verified_with: vec![],
            };
        state.reload_catalog(config);
        let router = create_router((*state).clone());
        for uri in ["/v1/models", "/v1/models/fixture"] {
            let response = router
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let value: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap())
                    .unwrap();
            let model = if uri.ends_with("fixture") {
                &value
            } else {
                &value["data"][0]
            };
            assert_eq!(
                model["audio_operations"]["speech_translation"]["status"],
                serde_json::to_value(status).unwrap()
            );
            assert_eq!(
                model["audio_operations"]["transcription"]["status"],
                "supported"
            );
        }
        let mut multipart=b"--operation\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nfixture\r\n--operation\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n".to_vec();
        multipart.extend_from_slice(include_bytes!("../../tests/fixtures/audio/speech-test.wav"));
        multipart.extend_from_slice(b"\r\n--operation--\r\n");
        for (uri, content_type, body) in [
            ("/v1/audio/translations", "multipart/form-data; boundary=operation", multipart),
            ("/v1/inference", "application/json", serde_json::to_vec(&serde_json::json!({"model":"fixture","type":"audio_translation","audio_bytes":[1],"filename":"speech.wav"})).unwrap()),
        ] {
            let response=router.clone().oneshot(Request::builder().method("POST").uri(uri).header("content-type",content_type).body(Body::from(body)).unwrap()).await.unwrap();
            assert_eq!(response.status(),expected,"{uri}");
            let value:serde_json::Value=serde_json::from_slice(&to_bytes(response.into_body(),16384).await.unwrap()).unwrap();
            assert_eq!(value["error"]["code"],code,"{uri}");
            assert!(value["error"]["message"].as_str().unwrap().contains("speech_translation"));
        }
        assert!(state.inference.registry.lock().unwrap().engines.is_empty());
    }
    let (_, state) = app(None);
    let mut config = state.config().clone();
    config.models[0]
        .engine
        .as_mut()
        .unwrap()
        .supported
        .push(crate::config::EngineKind::AudioCpp);
    state.reload_catalog(config);
    let engine: Arc<dyn InferenceEngine> = Arc::new(FailingEngine);
    {
        let mut registry = state.inference.registry.lock().unwrap();
        registry.engines.insert("fixture".into(), engine.clone());
        registry
            .engine_leases
            .push((crate::config::EngineKind::AudioCpp, Arc::downgrade(&engine)));
    }
    let router = create_router((*state).clone());
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/fixture")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let info: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(info["engine"], "audio-cpp");
    assert_eq!(
        info["audio_operations"]["transcription"]["status"],
        "unverified"
    );
    let response = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/inference")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"fixture","type":"audio_transcription","audio_bytes":[1],"filename":"speech.wav"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn preemption_is_not_lost_before_background_registers_waiter() {
    let (_, state) = app(None);
    let mut headers = HeaderMap::new();
    headers.insert("x-rune-priority", "background".parse().unwrap());
    let background = ModelExecutionGate::enter(&state, &headers, "fixture").unwrap();
    let foreground = ModelExecutionGate::enter(&state, &HeaderMap::new(), "fixture").unwrap();
    drop(foreground);
    let response = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        background.execute_task(
            &state,
            Arc::new(FailingEngine),
            InferenceTaskRequest::Embedding {
                model: None,
                input: vec!["text".into()],
                dimensions: None,
            },
        ),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap()["error"]["code"],
        "yielded"
    );
}

struct BlockingEngine {
    started: tokio::sync::Notify,
    canceled: std::sync::Mutex<bool>,
    released: std::sync::Condvar,
}

impl InferenceEngine for BlockingEngine {
    fn id(&self) -> &str {
        "fixture"
    }
    fn supports_cancellation(&self) -> bool {
        true
    }
    fn cancel(&self) {
        *self.canceled.lock().unwrap() = true;
        self.released.notify_all();
    }
    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
        let mut canceled = self.canceled.lock().unwrap();
        if matches!(task, InferenceTaskRequest::Embedding { input, .. } if input[0] == "background")
            || matches!(task, InferenceTaskRequest::ToolCall { prompt, .. } if prompt.contains("background"))
        {
            self.started.notify_one();
        }
        while !*canceled {
            let (next, timeout) = self
                .released
                .wait_timeout(canceled, std::time::Duration::from_secs(2))
                .unwrap();
            canceled = next;
            if timeout.timed_out() {
                return Err("slot release timeout".into());
            }
        }
        Err("fixture finished".into())
    }
}

#[tokio::test]
async fn foreground_http_request_starts_within_250ms_and_background_returns_503() {
    let engine = Arc::new(BlockingEngine {
        started: tokio::sync::Notify::new(),
        canceled: std::sync::Mutex::new(false),
        released: std::sync::Condvar::new(),
    });
    let (router, _) = app(Some(engine.clone()));
    let request = |priority: &str| {
        axum::http::Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("content-type", "application/json")
            .header("x-rune-priority", priority)
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({"model":"fixture","input":priority}))
                    .unwrap(),
            ))
            .unwrap()
    };
    let background = tokio::spawn(router.clone().oneshot(request("background")));
    tokio::time::timeout(std::time::Duration::from_secs(1), engine.started.notified())
        .await
        .unwrap();
    let started = std::time::Instant::now();
    let foreground = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        router.oneshot(request("foreground")),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(foreground.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let background = tokio::time::timeout(std::time::Duration::from_millis(250), background)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(background.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(background.headers()["retry-after"], "1");
    assert!(*engine.canceled.lock().unwrap());
    assert!(started.elapsed() < std::time::Duration::from_millis(250));
    let body = to_bytes(background.into_body(), 4096).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap()["error"]["code"],
        "yielded"
    );
}

#[tokio::test]
async fn client_disconnect_cancels_in_flight_task_engine() {
    let engine = Arc::new(BlockingEngine {
        started: tokio::sync::Notify::new(),
        canceled: std::sync::Mutex::new(false),
        released: std::sync::Condvar::new(),
    });
    let (router, _) = app(Some(engine.clone()));
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({"model":"fixture","input":["background"]}))
                .unwrap(),
        ))
        .unwrap();
    let handle = tokio::spawn(router.oneshot(request));
    tokio::time::timeout(std::time::Duration::from_secs(1), engine.started.notified())
        .await
        .unwrap();
    handle.abort();
    let _ = handle.await;
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(
        *engine.canceled.lock().unwrap(),
        "Task engine should be cancelled when client drops the connection"
    );
}

#[test]
fn absent_vram_is_unknown_and_never_serialized_as_zero_or_null() {
    let response = ModelsResponse {
        object: "list".into(),
        data: vec![],
        vram_total_bytes: None,
        vram_used_bytes: None,
        vram_free_bytes: None,
    };
    let json = serde_json::to_value(response).unwrap();
    for field in ["vram_total_bytes", "vram_used_bytes", "vram_free_bytes"] {
        assert!(json.get(field).is_none(), "{field}");
    }
}

#[tokio::test]
async fn no_swap_rechecks_residency_without_starting_a_load() {
    let (_, state) = app(Some(Arc::new(FailingEngine)));
    let mut headers = HeaderMap::new();
    headers.insert("x-no-swap", "true".parse().unwrap());
    let gate = ModelExecutionGate::enter(&state, &headers, "fixture").unwrap();
    state.inference.registry.lock().unwrap().engines.clear();
    let response = match gate.load_engine(&state).await {
        Ok(_) => panic!("must refuse a cold load"),
        Err(response) => response,
    };
    assert_eq!(response.status(), StatusCode::CONFLICT);
    assert!(state.inference.registry.lock().unwrap().loading.is_empty());
}

#[tokio::test]
async fn background_stream_holds_concurrency_and_reports_yield_after_http_200() {
    let engine = Arc::new(BlockingEngine {
        started: tokio::sync::Notify::new(),
        canceled: std::sync::Mutex::new(false),
        released: std::sync::Condvar::new(),
    });
    let (router, state) = app(Some(engine.clone()));
    let request = axum::http::Request::builder().method("POST").uri("/v1/chat/completions")
        .header("content-type", "application/json").header("x-rune-priority", "background")
        .body(Body::from(r#"{"model":"fixture","stream":true,"messages":[{"role":"user","content":"background"}]}"#)).unwrap();
    let response = router.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        state
            .concurrency
            .active_background
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    let body = tokio::spawn(to_bytes(response.into_body(), 100_000));
    tokio::time::timeout(std::time::Duration::from_secs(1), engine.started.notified())
        .await
        .unwrap();
    let foreground = ModelExecutionGate::enter(&state, &HeaderMap::new(), "fixture").unwrap();
    let bytes = tokio::time::timeout(std::time::Duration::from_millis(250), body)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("yielded"));
    assert_eq!(
        state
            .concurrency
            .active_background
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    drop(foreground);
}

#[tokio::test]
async fn completed_background_stream_does_not_wait_for_a_future_foreground() {
    struct ImmediateEngine;
    impl InferenceEngine for ImmediateEngine {
        fn id(&self) -> &str {
            "fixture"
        }
        fn supports_cancellation(&self) -> bool {
            true
        }
        fn execute(
            &self,
            _: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            Err("fixture finished".into())
        }
    }
    let (router, _) = app(Some(Arc::new(ImmediateEngine)));
    let request = axum::http::Request::builder().method("POST").uri("/v1/chat/completions")
        .header("content-type", "application/json").header("x-rune-priority", "background")
        .body(Body::from(r#"{"model":"fixture","stream":true,"messages":[{"role":"user","content":"background"}]}"#)).unwrap();
    let response = router.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        to_bytes(response.into_body(), 100_000),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(String::from_utf8_lossy(&bytes).contains("[DONE]"));
}

struct StructuredEngine(&'static str, bool);

#[tokio::test]
async fn worker_chat_provenance_reports_local_for_json_and_sse() {
    use serde_json::{Value, json};

    let upstream = Router::new().route(
        "/chat/completions",
        post(|Json(body): Json<Value>| async move {
            assert_eq!(body["model"], "fixture-upstream-target");
            if body["stream"] == true {
                (
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    "data: {\"model\":\"provider-version\",\"choices\":[]}\n\ndata: [DONE]\n\n",
                )
                    .into_response()
            } else {
                Json(json!({"id":"upstream", "model":"provider-version", "choices":[]}))
                    .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let (router, state) = app(Some(Arc::new(StructuredEngine("local response", false))));
    let mut config = state.config().clone();
    config.models[0].aliases.push("local-alias".into());
    let mut remote = config.models[0].clone();
    remote.id = "remote-fixture".into();
    remote.aliases = vec!["remote-alias".into()];
    remote.provider = crate::config::ProviderType::Custom;
    remote.engine = None;
    remote.base_url = Some(url);
    remote.upstream_model = Some("fixture-upstream-target".into());
    config.models.push(remote);
    state.reload_catalog(config);
    for stream in [false, true] {
        for (requested, served, execution, provider, locality) in
            [("local-alias", "fixture", "local", "local", "local")]
        {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": requested, "stream": stream,
                        "messages": [{"role":"user", "content":"Say hello"}]
                    })
                    .to_string(),
                ))
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-model-served"], served);
            assert_eq!(response.headers()["x-model-locality"], locality);
            assert_eq!(response.headers()["x-model-execution"], execution);
            assert_eq!(response.headers()["x-model-provider"], provider);
            assert_eq!(
                response
                    .headers()
                    .get("x-model-upstream-id")
                    .map(|v| v.to_str().unwrap()),
                (execution == "upstream").then_some("fixture-upstream-target")
            );
            let body = to_bytes(response.into_body(), 16_384).await.unwrap();
            if stream {
                assert!(String::from_utf8_lossy(&body).contains("[DONE]"));
            } else {
                let payload: Value = serde_json::from_slice(&body).unwrap();
                let expected_model = if execution == "upstream" {
                    "provider-version"
                } else {
                    served
                };
                assert_eq!(payload["model"], expected_model);
            }
        }
    }
    server.abort();
}

#[tokio::test]
async fn chat_keeps_truncated_reasoning_out_of_assistant_content() {
    struct Reasoning {
        with_answer: bool,
    }
    impl InferenceEngine for Reasoning {
        fn id(&self) -> &str {
            "fixture"
        }

        fn execute(
            &self,
            _: &InferenceTaskRequest,
            mut on_token: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            let tail = if self.with_answer {
                "</think>partial answer"
            } else {
                "</think>"
            };
            if let Some(callback) = on_token.as_mut() {
                for piece in ["<think>", "unfinished reasoning", tail] {
                    assert!(callback(piece));
                }
            }
            Ok(InferenceOutput {
                response: InferenceTaskResponse::TruncatedText {
                    partial_text: format!("<think>unfinished reasoning{tail}"),
                },
                usage: crate::types::Usage::new(10, 20),
            })
        }
    }

    for stream in [true, false] {
        for with_answer in [false, true] {
            let (router, _) = app(Some(Arc::new(Reasoning { with_answer })));
            let response = router.oneshot(Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::json!({
                    "model":"fixture","stream":stream,"messages":[{"role":"user","content":"test"}]
                }).to_string()))
                .unwrap())
                .await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body = std::str::from_utf8(&raw).unwrap();
            assert_eq!(body.matches("unfinished reasoning").count(), 1);
            assert!(body.contains(r#""reasoning_content":"unfinished reasoning""#));
            assert!(body.contains(r#""finish_reason":"length""#));
            assert_eq!(
                body.matches(r#""content":"partial answer""#).count(),
                usize::from(with_answer)
            );
            assert!(!body.contains("<think>"));
        }
    }
}

#[tokio::test]
async fn chat_rejects_bad_tool_history_and_never_exposes_an_incomplete_call() {
    struct Completion(InferenceTaskResponse);
    impl InferenceEngine for Completion {
        fn id(&self) -> &str {
            "fixture"
        }
        fn execute(
            &self,
            _: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
            Ok(InferenceOutput {
                response: self.0.clone(),
                usage: crate::types::Usage::new(10, 20),
            })
        }
    }

    let incomplete = serde_json::json!([{
        "id": "call_fixture", "type": "function",
        "function": {"name":"act", "arguments":"{\"payload\":\"unfinished"}
    }]);
    for stream in [false, true] {
        for truncated in [false, true] {
            let output = if truncated {
                InferenceTaskResponse::TruncatedText {
                    partial_text: "prefix".into(),
                }
            } else {
                InferenceTaskResponse::ToolCall {
                    content: None,
                    tool_calls: incomplete.clone(),
                }
            };
            let (router, _) = app(Some(Arc::new(Completion(output))));
            let post = |messages: serde_json::Value| {
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model":"fixture", "stream":stream, "messages":messages
                        })
                        .to_string(),
                    ))
                    .unwrap()
            };
            let response = router
                .clone()
                .oneshot(post(serde_json::json!([
                    {"role":"user","content":"test"}
                ])))
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if stream || truncated {
                    StatusCode::OK
                } else {
                    StatusCode::BAD_GATEWAY
                }
            );
            let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body = std::str::from_utf8(&raw).unwrap();
            assert!(!body.contains("call_fixture") && !body.contains("unfinished"));
            if truncated {
                assert!(body.contains("\"finish_reason\":\"length\""));
                assert!(body.contains("prefix"));
            } else {
                assert!(body.contains("Model returned invalid tool call arguments"));
            }

            let response = router
                .oneshot(post(serde_json::json!([
                    {"role":"assistant","tool_calls":incomplete}
                ])))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let error: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                    .unwrap();
            assert_eq!(error["error"]["code"], "invalid_tool_call");
            assert_eq!(error["error"]["param"], "messages[0].tool_calls[0]");
        }
    }
}

impl InferenceEngine for StructuredEngine {
    fn id(&self) -> &str {
        "fixture"
    }
    fn execute(
        &self,
        _: &InferenceTaskRequest,
        _: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
        Ok(InferenceOutput {
            response: if self.1 {
                crate::inference::types::InferenceTaskResponse::TruncatedStructuredText {
                    partial_json: self.0.into(),
                }
            } else {
                crate::inference::types::InferenceTaskResponse::Text(self.0.into())
            },
            usage: crate::types::Usage::new(10, 20),
        })
    }
}

#[tokio::test]
async fn structured_chat_preserves_root_and_rejects_invalid_completions() {
    for (content, expected, advertised) in [
        (r#"{"answer":"ok","findings":[]}"#, StatusCode::OK, true),
        (r#"{"answer":"ok","findings":[]}"#, StatusCode::OK, false),
        (
            r#"[{"answer":"ok","findings":[]}]"#,
            StatusCode::BAD_GATEWAY,
            false,
        ),
        (r#"{"findings":[]}"#, StatusCode::BAD_GATEWAY, false),
        ("{", StatusCode::BAD_GATEWAY, false),
    ] {
        let (router, state) = app(Some(Arc::new(StructuredEngine(content, false))));
        state.config.write().unwrap().models[0].capabilities = Some(if advertised {
            vec!["Chat".into(), "Vision".into(), "Structured Output".into()]
        } else {
            vec!["Chat".into(), "Vision".into()]
        });
        let body = serde_json::json!({"model":"fixture","messages":[{"role":"user","content":"describe"}],
            "response_format":{"type":"json_schema","json_schema":{"name":"report","strict":true,
                "schema":{"type":"object","additionalProperties":false,"required":["answer","findings"],
                "properties":{"answer":{"type":"string"},"findings":{"type":"array"}}}}}});
        let response = router
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
        let value: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        if expected == StatusCode::OK {
            assert_eq!(value["choices"][0]["message"]["content"], content);
            assert!(value["choices"][0]["message"]["tool_calls"].is_null());
        } else {
            assert_eq!(value["error"]["code"], "structured_output_invalid");
        }
    }
}

#[tokio::test]
async fn structured_chat_returns_length_and_usage_when_generation_is_cut_off() {
    for partial in [r#"{"text":"<think>literal</think>"#, ""] {
        let (router, state) = app(Some(Arc::new(StructuredEngine(partial, true))));
        state.config.write().unwrap().models[0].capabilities =
            Some(vec!["Chat".into(), "Structured Output".into()]);
        let body = serde_json::json!({
            "model":"fixture",
            "messages":[{"role":"user","content":"Return a JSON object."}],
            "response_format":{"type":"json_object"},
            "max_tokens":20
        });
        let response = router
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let value: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        let choice = &value["choices"][0];
        assert_eq!(choice["finish_reason"], "length");
        if partial.is_empty() {
            assert!(choice["message"]["content"].is_null());
        } else {
            assert_eq!(choice["message"]["content"], partial);
        }
        assert!(choice["message"]["reasoning_content"].is_null());
        assert_eq!(value["usage"]["completion_tokens"], 20);
    }
}

#[tokio::test]
async fn unverified_structured_trial_does_not_override_explicit_unsupported_or_non_strict() {
    for explicit_unsupported in [false, true] {
        let (router, state) = app(Some(Arc::new(StructuredEngine(
            r#"{"answer":"ok"}"#,
            false,
        ))));
        {
            let mut config = state.config.write().unwrap();
            let model = &mut config.models[0];
            model.capabilities = Some(vec!["Chat".into()]);
            if explicit_unsupported {
                model.structured_output_support = Some(crate::audio_operations::OperationSupport {
                    status: crate::audio_operations::SupportStatus::Unsupported,
                    reason: Some("unsupported".into()),
                    verified_with: vec![],
                });
            }
        }
        let body = serde_json::json!({"model":"fixture","messages":[{"role":"user","content":"test"}],
            "response_format":{"type":"json_schema","json_schema":{"name":"report","strict":explicit_unsupported,
                "schema":{"type":"object","additionalProperties":false,"properties":{"answer":{"type":"string"}}}}}});
        let response = router
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn structured_chat_rejects_streaming_and_invalid_schema_before_execution() {
    for (format, stream, code) in [
        (
            serde_json::json!({"type":"json_schema","json_schema":{"name":"fixture_schema","schema":{"type":"object"}}}),
            true,
            "unsupported_response_format",
        ),
        (
            serde_json::json!({"type":"json_schema","json_schema":{"name":"fixture_schema","schema":{"type":"invalid"}}}),
            false,
            "invalid_json_schema",
        ),
        (
            serde_json::json!({"type":"json_schema"}),
            false,
            "invalid_json_schema",
        ),
    ] {
        let (router, _) = app(Some(Arc::new(FailingEngine)));
        let body = serde_json::json!({"model":"fixture","messages":[{"role":"user","content":"test"}],"response_format":format,"stream":stream});
        let response = router
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(value["error"]["code"], code);
    }
}

#[tokio::test]
async fn requests_that_wait_for_a_busy_model_time_out_politely_and_leave_with_their_client() {
    use std::time::Duration;
    let mut config = ModelRegistry::default();
    config.server.api_key = None;
    config.server.max_loaded_models = 1;
    for (id, task) in [
        ("held", "text-to-text"),
        ("chat", "text-to-text"),
        ("embed", "text-to-embedding"),
    ] {
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id": id, "name": id, "tasks": [task], "engine": ["llama-server"],
            "local": {"path": "Cargo.toml"}
        }))
        .unwrap();
        config.models.push(entry.try_into().unwrap());
    }
    let app_with = |limit: Duration| {
        let mut inference = crate::inference::AppState::new(&config);
        inference.wait_limit = limit;
        let held: Arc<dyn InferenceEngine> = Arc::new(FailingEngine);
        inference
            .registry
            .lock()
            .unwrap()
            .engines
            .insert("held".into(), held.clone());
        let inference = Arc::new(inference);
        let router = create_router(AppState::new(
            inference.clone(),
            Arc::new(ProxyService::new(&config)),
            config.clone(),
        ));
        (router, inference, held)
    };
    let request = |uri: &str, body: serde_json::Value| {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    let chat =
        serde_json::json!({"model": "chat", "messages": [{"role": "user", "content": "hi"}]});
    let embed = serde_json::json!({"model": "embed", "input": "hi"});

    let (router, inference, _held) = app_with(Duration::ZERO);
    for (uri, body) in [("/v1/chat/completions", &chat), ("/v1/embeddings", &embed)] {
        let response = router
            .clone()
            .oneshot(request(uri, body.clone()))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        let body = to_bytes(response.into_body(), 100_000).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "server_busy", "{uri}");
        assert_eq!(body["error"]["code"], "busy", "{uri}");
    }
    assert_eq!(inference.loaded_models(), ["held"]);

    let (router, inference, _held) = app_with(Duration::from_secs(60));
    for (uri, body) in [("/v1/chat/completions", &chat), ("/v1/embeddings", &embed)] {
        let line_is = |length: usize| {
            let inference = inference.clone();
            async move {
                tokio::time::timeout(Duration::from_secs(5), async {
                    while inference.registry.lock().unwrap().line.len() != length {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                })
                .await
                .unwrap_or_else(|_| panic!("{uri}: the line never had {length}"));
            }
        };
        let waiting = tokio::spawn(router.clone().oneshot(request(uri, body.clone())));
        line_is(1).await;
        waiting.abort();
        line_is(0).await;
    }
    assert_eq!(inference.loaded_models(), ["held"]);
}
