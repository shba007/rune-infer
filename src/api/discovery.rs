use super::{AppState, local_execution, task::Requirements};
use axum::{Json, extract::State};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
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

#[derive(Deserialize)]
struct ContractDocument {
    schema_dialect: String,
    specialist_inference: Value,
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

pub(super) async fn capabilities(State(state): State<Arc<AppState>>) -> Json<Value> {
    let config = state.config();
    Json(document(local_execution::contract(), |operation| {
        let requirements = operation.requirements();
        config
            .models
            .iter()
            .filter(|model| requirements.supports_configured_model(model))
            .map(|model| model.id.clone())
            .collect()
    }))
}

/// The master's view: the bundled contracts with the models its workers report as eligible.
#[cfg(feature = "master")]
pub(crate) fn combined(workers: &[Value], available: impl Fn(&str) -> bool) -> Value {
    let mut local_execution = local_execution::contract();
    // A master refuses the local-only header because it runs no model itself.
    local_execution["endpoints"] = json!([]);
    document(local_execution, |operation| {
        let id = json!(operation);
        workers
            .iter()
            .filter_map(|worker| worker["operations"]["endpoints"].as_array())
            .flatten()
            .filter(|endpoint| endpoint["id"] == id)
            .filter_map(|endpoint| endpoint["model_ids"].as_array())
            .flatten()
            .filter_map(Value::as_str)
            .filter(|model| available(model))
            .map(str::to_owned)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    })
}

fn document(local_execution: Value, eligible: impl Fn(Operation) -> Vec<String>) -> Value {
    let endpoints: Vec<_> = CONTRACTS
        .endpoints
        .iter()
        .map(|contract| {
            let model_ids = eligible(contract.id);
            let mut endpoint = json!(contract);
            if let Some(id) = model_ids.first() {
                let mut example = contract.example_input.clone();
                example["model"] = json!(id);
                endpoint["request_example"] = example;
            }
            endpoint["model_ids"] = json!(model_ids);
            endpoint
        })
        .collect();

    json!({
        "local_execution": local_execution,
        "operations": {
            "version": 1,
            "model_ids_description": "Configured local models eligible for the operation. Engine and model installation, resource availability, and successful execution are checked at inference time.",
            "specialist_inference": CONTRACTS.specialist_inference,
            "endpoints": endpoints
        }
    })
}
