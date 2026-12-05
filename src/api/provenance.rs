use axum::http::{HeaderMap, HeaderValue};
use axum::response::Response;
use serde::Serialize;

use crate::config::ModelConfig;

#[derive(Serialize)]
pub(super) struct ModelProvenance<'a> {
    model: &'a str,
    execution: &'static str,
    provider: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    upstream_model: Option<&'a str>,
}

impl<'a> From<&'a ModelConfig> for ModelProvenance<'a> {
    fn from(config: &'a ModelConfig) -> Self {
        let local = config.is_local();
        Self {
            model: &config.id,
            execution: if local { "local" } else { "upstream" },
            provider: config.provider.as_str(),
            upstream_model: if local {
                None
            } else {
                config.upstream_model.as_deref()
            },
        }
    }
}

pub(crate) fn attach_model_headers(response: &mut Response, config: &ModelConfig) {
    let success = response.status().is_success();
    let headers = response.headers_mut();
    let source = ModelProvenance::from(config);
    insert_text_header(headers, "x-model-served", source.model);
    headers.insert(
        "x-model-locality",
        HeaderValue::from_static(config.locality()),
    );
    if success {
        headers.insert(
            "x-model-execution",
            HeaderValue::from_static(source.execution),
        );
        headers.insert(
            "x-model-provider",
            HeaderValue::from_static(source.provider),
        );
        if let Some(upstream_model) = source.upstream_model {
            insert_text_header(headers, "x-model-upstream-id", upstream_model);
        }
    }
}

pub(super) fn insert_asr_headers(headers: &mut HeaderMap, config: &ModelConfig) {
    let source = ModelProvenance::from(config);
    insert_text_header(headers, "x-model-asr-served", source.model);
    headers.insert(
        "x-model-asr-execution",
        HeaderValue::from_static(source.execution),
    );
}

pub(super) fn insert_diarization_headers(headers: &mut HeaderMap, config: &ModelConfig) {
    let source = ModelProvenance::from(config);
    insert_text_header(headers, "x-model-diarization-served", source.model);
    headers.insert(
        "x-model-diarization-execution",
        HeaderValue::from_static(source.execution),
    );
}

fn insert_text_header(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(name, value);
    }
}
