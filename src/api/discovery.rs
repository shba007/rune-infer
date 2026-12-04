use super::{AppState, local_execution, task::Requirements};
use axum::http::{HeaderValue, header};
use axum::response::Response;
use axum::{Json, extract::State};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Embeddings,
    Rerank,
}

impl Operation {
    fn requirements(self) -> Requirements {
        match self {
            Self::Embeddings => Requirements::embedding(),
            Self::Rerank => Requirements::reranking(),
        }
    }
}

#[derive(Deserialize, Serialize)]
struct Contract {
    id: Operation,
    method: String,
    path: String,
    request_schema: Value,
    response_schema: Value,
    #[serde(skip_serializing)]
    example_input: Value,
}

#[derive(Deserialize, Serialize)]
struct Deprecation {
    since_unix_seconds: u64,
    replacement: Replacement,
}

#[derive(Deserialize, Serialize)]
struct Replacement {
    method: String,
    path: String,
    request_hint: String,
    response_field: String,
}

#[derive(Deserialize)]
struct ContractDocument {
    schema_dialect: String,
    specialist_inference: Value,
    route_deprecations: BTreeMap<String, Deprecation>,
    usage_schema: Value,
    endpoints: Vec<Contract>,
}

static CONTRACTS: LazyLock<ContractDocument> = LazyLock::new(|| {
    let mut document: ContractDocument =
        serde_json::from_str(include_str!("../../config/api-operations.json"))
            .expect("invalid bundled operation contracts");
    for contract in &mut document.endpoints {
        contract.request_schema["$schema"] = json!(document.schema_dialect);
        contract.response_schema["$schema"] = json!(document.schema_dialect);
        contract.response_schema["properties"]["usage"] = document.usage_schema.clone();
    }
    document
});

pub(super) fn mark_deprecated(mut response: Response, path: &str) -> Response {
    let deprecation = &CONTRACTS.route_deprecations[path];
    let headers = response.headers_mut();
    headers.insert(
        "deprecation",
        HeaderValue::from_str(&format!("@{}", deprecation.since_unix_seconds))
            .expect("valid deprecation date"),
    );
    headers.append(
        header::LINK,
        HeaderValue::from_str(&format!(
            "<{}>; rel=\"successor-version\"",
            deprecation.replacement.path
        ))
        .expect("valid successor link"),
    );
    response
}

pub(super) async fn capabilities(State(state): State<Arc<AppState>>) -> Json<Value> {
    let config = state.config();
    let endpoints: Vec<_> = CONTRACTS
        .endpoints
        .iter()
        .map(|contract| {
            let requirements = contract.id.requirements();
            let model_ids: Vec<_> = config
                .models
                .iter()
                .filter(|model| requirements.supports_configured_model(model))
                .map(|model| model.id.as_str())
                .collect();
            let mut endpoint = json!(contract);
            if let Some(deprecation) = CONTRACTS.route_deprecations.get(&contract.path) {
                endpoint["deprecation"] = json!(deprecation);
            }
            if let Some(id) = model_ids.first() {
                let mut example = contract.example_input.clone();
                example["model"] = json!(id);
                endpoint["request_example"] = example;
            }
            endpoint["model_ids"] = json!(model_ids);
            endpoint
        })
        .collect();

    Json(json!({
        "local_execution": local_execution::contract(),
        "operations": {
            "version": 1,
            "model_ids_description": "Configured local models eligible for the operation. Engine and model installation, resource availability, and successful execution are checked at inference time.",
            "deprecations": CONTRACTS.route_deprecations,
            "specialist_inference": CONTRACTS.specialist_inference,
            "endpoints": endpoints
        }
    }))
}
