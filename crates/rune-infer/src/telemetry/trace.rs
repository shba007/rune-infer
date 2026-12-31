use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use axum::body::{Body, Bytes, HttpBody};
use axum::http::{HeaderMap, header};
use base64::Engine;
use serde_json::{Value, json};
use tokio_stream::StreamExt;

// Keep the payload window and byte limit separate from the metadata history.
const TRACE_LIMIT: usize = 64;
// Images, audio and meshes have to arrive whole to be shown, so one body may be
// large while the total stays bounded: the oldest traces make room.
const PREVIEW_BYTES: usize = 8 * 1024 * 1024;
const HELD_BYTES: usize = 64 * 1024 * 1024;

fn evict(traces: &mut BTreeMap<u64, Trace>) {
    let held = |trace: &Trace| {
        trace.request.preview.len() + trace.response.as_ref().map_or(0, |body| body.preview.len())
    };
    let mut total: usize = traces.values().map(held).sum();
    while total > HELD_BYTES && traces.len() > 1 {
        total -= traces.pop_first().map_or(0, |(_, trace)| held(&trace));
    }
}

#[derive(Clone, Default)]
pub(crate) struct TraceHistory(Arc<Mutex<BTreeMap<u64, Trace>>>);

#[derive(Default)]
struct Trace {
    request: Payload,
    response: Option<Payload>,
    response_headers_ms: Option<u64>,
    execution: Option<String>,
    model_trace: Option<Value>,
}

struct Payload {
    media_type: Option<String>,
    preview: Vec<u8>,
    bytes: u64,
    complete: bool,
}

impl Default for Payload {
    fn default() -> Self {
        Self::new(&HeaderMap::new())
    }
}

impl Payload {
    fn new(headers: &HeaderMap) -> Self {
        Self {
            media_type: headers
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned),
            preview: Vec::new(),
            bytes: 0,
            complete: false,
        }
    }

    fn add(&mut self, bytes: &[u8]) {
        self.bytes = self.bytes.saturating_add(bytes.len() as u64);
        let kept = (PREVIEW_BYTES - self.preview.len()).min(bytes.len());
        self.preview.extend_from_slice(&bytes[..kept]);
    }

    fn view(&self) -> Value {
        let (encoding, data) = match std::str::from_utf8(&self.preview) {
            Ok(text) => ("utf8", text.to_owned()),
            Err(error) if error.error_len().is_none() && self.bytes > self.preview.len() as u64 => {
                (
                    "utf8",
                    String::from_utf8_lossy(&self.preview[..error.valid_up_to()]).into_owned(),
                )
            }
            Err(_) => (
                "base64",
                base64::engine::general_purpose::STANDARD.encode(&self.preview),
            ),
        };
        json!({
            "media_type": self.media_type,
            "encoding": encoding,
            "data": data,
            "bytes": self.bytes,
            "complete": self.complete,
            "truncated": self.bytes > self.preview.len() as u64,
        })
    }
}

impl TraceHistory {
    fn update(&self, id: u64, update: impl FnOnce(&mut Trace)) {
        let mut traces = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(trace) = traces.get_mut(&id) {
            update(trace);
            evict(&mut traces);
        }
    }

    pub(crate) fn view(&self, id: u64) -> Option<Value> {
        let traces = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let trace = traces.get(&id)?;
        Some(json!({
            "request": trace.request.view(),
            "response": trace.response.as_ref().map(Payload::view),
            "response_headers_ms": trace.response_headers_ms,
            "execution": trace.execution,
            "model_trace": trace.model_trace,
        }))
    }

    pub(super) fn observe_model(&self, id: u64, bytes: &[u8]) {
        if bytes.len() > super::request::CAPTURED_MODEL_BYTES.div_ceil(3) * 4 {
            return;
        }
        let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(bytes) else {
            return;
        };
        let Ok(trace) = serde_json::from_slice::<Value>(&decoded) else {
            return;
        };
        if trace["version"] == 1 && trace["engine"] == "llama.cpp" {
            self.update(id, |entry| entry.model_trace = Some(trace));
        }
    }

    pub(super) fn strip_model_comments(&self, id: u64, body: Body) -> Body {
        const PREFIX: &str = ": rune-model-trace ";
        const LIMIT: usize =
            super::request::CAPTURED_MODEL_BYTES.div_ceil(3) * 4 + PREFIX.len() + 2;
        let history = self.clone();
        Body::from_stream(async_stream::stream! {
            let mut stream = body.into_data_stream();
            let mut line = Vec::new();
            let mut passthrough = false;
            while let Some(result) = stream.next().await {
                let bytes = result?;
                let mut public = Vec::new();
                for part in bytes.split_inclusive(|b| *b == b'\n') {
                    let finished = part.ends_with(b"\n");
                    if passthrough {
                        public.extend_from_slice(part);
                        passthrough = !finished;
                    } else if line.len() + part.len() > LIMIT {
                        if !line.starts_with(PREFIX.as_bytes()) {
                            public.append(&mut line);
                            public.extend_from_slice(part);
                            passthrough = !finished;
                        }
                        line.clear();
                    } else {
                        line.extend_from_slice(part);
                        if finished {
                            if let Some(encoded) = line.strip_prefix(PREFIX.as_bytes()) {
                                let encoded = encoded.strip_suffix(b"\r\n").or_else(|| encoded.strip_suffix(b"\n")).unwrap_or(encoded);
                                history.observe_model(id, encoded);
                            } else {
                                public.append(&mut line);
                            }
                            line.clear();
                        }
                    }
                }
                if !public.is_empty() {
                    yield Ok::<_, axum::Error>(Bytes::from(public));
                }
            }
            if !line.is_empty() && !line.starts_with(PREFIX.as_bytes()) {
                yield Ok::<_, axum::Error>(Bytes::from(line));
            }
        })
    }

    pub(super) fn request(&self, id: u64, headers: &HeaderMap, body: Body) -> Body {
        {
            let mut traces = self.0.lock().unwrap_or_else(|e| e.into_inner());
            traces.insert(
                id,
                Trace {
                    request: Payload::new(headers),
                    ..Trace::default()
                },
            );
            if traces.len() > TRACE_LIMIT {
                traces.pop_first();
            }
        }
        self.wrap(id, body, |trace| Some(&mut trace.request))
    }

    pub(super) fn response(
        &self,
        id: u64,
        headers: &HeaderMap,
        elapsed_ms: u64,
        body: Body,
    ) -> Body {
        self.update(id, |trace| {
            trace.response = Some(Payload::new(headers));
            trace.response_headers_ms = Some(elapsed_ms);
            trace.execution = headers
                .get("x-model-execution")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
        });
        self.wrap(id, body, |trace| trace.response.as_mut())
    }

    fn wrap(&self, id: u64, body: Body, payload: fn(&mut Trace) -> Option<&mut Payload>) -> Body {
        if body.size_hint().exact() == Some(0) {
            self.update(id, |trace| {
                if let Some(payload) = payload(trace) {
                    payload.complete = true;
                }
            });
            return body;
        }
        let history = self.clone();
        Body::from_stream(async_stream::stream! {
            let mut stream = body.into_data_stream();
            while let Some(result) = stream.next().await {
                match result {
                    Ok(bytes) => {
                        history.update(id, |trace| {
                            if let Some(payload) = payload(trace) {
                                payload.add(&bytes);
                            }
                        });
                        yield Ok::<_, axum::Error>(bytes);
                    }
                    Err(error) => {
                        yield Err(error);
                        return;
                    }
                }
            }
            history.update(id, |trace| {
                if let Some(payload) = payload(trace) {
                    payload.complete = true;
                }
            });
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oldest_traces_make_room_for_new_bodies() {
        let history = TraceHistory::default();
        let body = vec![0_u8; PREVIEW_BYTES + 1];
        let count = (HELD_BYTES / PREVIEW_BYTES) as u64 + 2;
        for id in 1..=count {
            drop(history.request(id, &HeaderMap::new(), Body::empty()));
            history.update(id, |trace| trace.request.add(&body));
        }
        assert!(history.view(1).is_none());
        let newest = history.view(count).expect("newest trace is kept");
        assert_eq!(newest["request"]["truncated"], true);
        assert!(history.0.lock().unwrap().len() <= HELD_BYTES / PREVIEW_BYTES);
    }
}
