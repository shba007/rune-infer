use axum::body::HttpBody;
use axum::{body::Body, extract::Request, middleware::Next, response::Response};
use base64::Engine;
use std::{
    fs::{File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use tokio_stream::StreamExt;

static LOG: OnceLock<PayloadLog> = OnceLock::new();
/// The activity log beside the payload log, which the subscriber writes.
static ACTIVITY: OnceLock<PathBuf> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// The log is a queue of this many files, so dropping the oldest loses a tenth of it.
const PARTS: u64 = 10;

#[derive(Clone)]
struct PayloadLog(Arc<Writer>);
struct Writer {
    file: Mutex<Queue>,
    session: String,
    failed: AtomicBool,
}

/// The newest entries are in `path`, older ones in `path.1` to `path.9`.
struct Queue {
    path: PathBuf,
    file: File,
    size: u64,
    max_bytes: u64,
}
impl Queue {
    fn open(path: &Path, max_bytes: u64) -> io::Result<Self> {
        let file = open_file(path)?;
        let mut queue = Self {
            path: path.to_owned(),
            size: file.metadata()?.len(),
            file,
            max_bytes,
        };
        if queue.size > queue.part_bytes() {
            queue.start_file()?;
        }
        queue.drop_oldest()?;
        Ok(queue)
    }
    fn part_bytes(&self) -> u64 {
        self.max_bytes / PARTS
    }
    fn older(&self, part: u64) -> PathBuf {
        let mut name = self.path.clone().into_os_string();
        name.push(format!(".{part}"));
        name.into()
    }
    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.size > 0 && self.size + bytes.len() as u64 > self.part_bytes() {
            self.start_file()?;
            self.drop_oldest()?;
        }
        self.file.write_all(bytes)?;
        self.size += bytes.len() as u64;
        Ok(())
    }
    /// Moves every file one place back. The one in the last place is overwritten.
    fn start_file(&mut self) -> io::Result<()> {
        for part in (1..PARTS - 1).rev() {
            if self.older(part).exists() {
                std::fs::rename(self.older(part), self.older(part + 1))?;
            }
        }
        std::fs::rename(&self.path, self.older(1))?;
        self.file = open_file(&self.path)?;
        self.size = 0;
        Ok(())
    }
    /// Deletes the older files and empties the one being written.
    fn clear(&mut self) -> io::Result<()> {
        // Windows refuses to shorten a file through a handle that only appends.
        empty(&self.path)?;
        self.size = 0;
        for part in 1..PARTS {
            match std::fs::remove_file(self.older(part)) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                _ => {}
            }
        }
        Ok(())
    }
    /// Files from before there was a limit, or from a higher one, can still be too large.
    fn drop_oldest(&self) -> io::Result<()> {
        let mut total = self.part_bytes();
        for part in 1..PARTS {
            let path = self.older(part);
            let Ok(metadata) = std::fs::metadata(&path) else {
                continue;
            };
            total += metadata.len();
            if total > self.max_bytes {
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}

fn open_file(path: &Path) -> io::Result<File> {
    if std::fs::symlink_metadata(path).is_ok_and(|metadata| !metadata.file_type().is_file()) {
        return Err(io::Error::other("Payload log must be a regular file"));
    }
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

impl PayloadLog {
    fn open(path: &Path, max_bytes: u64) -> io::Result<Self> {
        Ok(Self(Arc::new(Writer {
            file: Mutex::new(Queue::open(path, max_bytes)?),
            session: format!(
                "{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ),
            failed: AtomicBool::new(false),
        })))
    }
    fn record(&self, id: u64, direction: &str, event: &str, fields: serde_json::Value) {
        let mut record = fields;
        record["session"] = self.0.session.clone().into();
        record["request_id"] = id.into();
        record["direction"] = direction.into();
        record["event"] = event.into();
        record["timestamp"] = chrono::Utc::now().to_rfc3339().into();
        let result = (|| -> io::Result<()> {
            let mut bytes = serde_json::to_vec(&record)?;
            bytes.push(b'\n');
            self.0
                .file
                .lock()
                .map_err(|_| io::Error::other("Payload log lock poisoned"))?
                .write(&bytes)
        })();
        if let Err(error) = result {
            if !self.0.failed.swap(true, Ordering::Relaxed) {
                tracing::error!(%error, "Request/response payload log write failed; payload capture is incomplete");
            }
        }
    }
}

/// Names the activity log, so that clearing the logs empties it too.
pub fn activity_file(path: impl Into<PathBuf>) {
    let _ = ACTIVITY.set(path.into());
}

/// Empties every log file this process writes. Both are opened for appending, so writing goes
/// on at the new start.
pub(crate) fn clear_files() -> io::Result<()> {
    if let Some(log) = LOG.get() {
        log.0
            .file
            .lock()
            .map_err(|_| io::Error::other("Payload log lock poisoned"))?
            .clear()?;
    }
    match ACTIVITY.get().map(|path| empty(path)) {
        Some(Err(error)) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn empty(path: &Path) -> io::Result<()> {
    if !std::fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::other("Activity log must be a regular file"));
    }
    OpenOptions::new().write(true).open(path)?.set_len(0)
}

pub fn init(path: impl AsRef<Path>) -> io::Result<()> {
    let max_bytes = crate::config::defaults().request_log_max_bytes.get();
    let log = PayloadLog::open(path.as_ref(), max_bytes)?;
    LOG.set(log).map_err(|_| {
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Payload logging already initialized",
        )
    })
}

struct Capture {
    log: PayloadLog,
    id: u64,
    direction: &'static str,
    offset: u64,
    finished: bool,
}
impl Capture {
    fn finish(&mut self, complete: bool) {
        if !self.finished {
            self.finished = true;
            self.log.record(
                self.id,
                self.direction,
                "end",
                serde_json::json!({"bytes": self.offset, "complete": complete}),
            );
        }
    }
    fn body(mut self, body: Body) -> Body {
        if body.size_hint().exact() == Some(0) {
            self.finish(true);
            return body;
        }
        Body::from_stream(async_stream::stream! {
            let mut stream = body.into_data_stream();
            while let Some(result) = stream.next().await {
                match result {
                    Ok(bytes) => {
                        for piece in bytes.chunks(64 * 1024) {
                            let (encoding, data) = match std::str::from_utf8(piece) {
                                Ok(text) => ("utf8", text.to_owned()),
                                Err(_) => ("base64", base64::engine::general_purpose::STANDARD.encode(piece)),
                            };
                            self.log.record(self.id, self.direction, "body", serde_json::json!({"offset":self.offset,"encoding":encoding,"data":data}));
                            self.offset += piece.len() as u64;
                        }
                        yield Ok::<_, axum::Error>(bytes);
                    }
                    Err(error) => { self.finish(false); yield Err(error); return; }
                }
            }
            self.finish(true);
        })
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        self.finish(false);
    }
}

pub(crate) async fn middleware(request: Request, next: Next) -> Response {
    if request.uri().path() == "/v1/management/catalog" {
        return next.run(request).await;
    }
    match LOG.get() {
        Some(log) => capture(log.clone(), request, next).await,
        None => next.run(request).await,
    }
}

async fn capture(log: PayloadLog, request: Request, next: Next) -> Response {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    log.record(id, "request", "start", serde_json::json!({"method":request.method().as_str(),"path":request.uri().path(),"content_type":request.headers().get("content-type").and_then(|value|value.to_str().ok())}));
    let (parts, body) = request.into_parts();
    let request = Request::from_parts(
        parts,
        Capture {
            log: log.clone(),
            id,
            direction: "request",
            offset: 0,
            finished: false,
        }
        .body(body),
    );
    let response = next.run(request).await;
    log.record(id, "response", "start", serde_json::json!({"status":response.status().as_u16(),"content_type":response.headers().get("content-type").and_then(|value|value.to_str().ok())}));
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Capture {
            log,
            id,
            direction: "response",
            offset: 0,
            finished: false,
        }
        .body(body),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::{Bytes, to_bytes},
        routing::post,
    };
    use tower::ServiceExt;
    fn fixture() -> (std::path::PathBuf, PayloadLog) {
        let path = std::env::temp_dir().join(format!(
            "rune-payload-{}.log",
            crate::setup::generate_api_key()
        ));
        let log = PayloadLog::open(&path, u64::MAX).unwrap();
        (path, log)
    }

    #[test]
    fn the_log_is_a_queue_that_drops_its_oldest_entries() {
        let folder =
            std::env::temp_dir().join(format!("rune-log-{}", crate::setup::generate_api_key()));
        std::fs::create_dir(&folder).unwrap();
        let path = folder.join("requests.log");
        let files = || {
            let mut files: Vec<_> = std::fs::read_dir(&folder)
                .unwrap()
                .map(|file| file.unwrap())
                .map(|file| (file.file_name(), file.metadata().unwrap().len()))
                .collect();
            files.sort();
            files
        };
        let ids = || -> Vec<u64> {
            (1..PARTS)
                .rev()
                .map(|part| folder.join(format!("requests.log.{part}")))
                .chain([path.clone()])
                .filter(|file| file.exists())
                .flat_map(|file| records(&file))
                .map(|record| record["request_id"].as_u64().unwrap())
                .collect()
        };
        let add = |log: &PayloadLog, range: std::ops::Range<u64>| {
            for id in range {
                log.record(id, "request", "start", serde_json::json!({}));
            }
        };

        // A log from before there was a limit is dropped whole.
        std::fs::write(&path, vec![b'x'; 60_000]).unwrap();
        let log = PayloadLog::open(&path, 20_000).unwrap();
        assert_eq!(files(), [("requests.log".into(), 0)]);

        add(&log, 0..500);
        assert_eq!(files().len() as u64, PARTS);
        assert!(files().iter().map(|(_, size)| size).sum::<u64>() <= 20_000);
        let kept = ids();
        assert!(kept[0] > 0, "the oldest left");
        assert!(kept.len() > 80, "most of the space is used: {}", kept.len());
        assert_eq!(
            kept,
            (kept[0]..500).collect::<Vec<_>>(),
            "nothing in between is lost"
        );

        // A restart goes on where the log ended.
        drop(log);
        let log = PayloadLog::open(&path, 20_000).unwrap();
        assert_eq!(ids(), kept);
        add(&log, 500..501);
        assert_eq!(ids().last(), Some(&500));

        // So does a lower limit, with fewer entries.
        drop(log);
        drop(PayloadLog::open(&path, 10_000).unwrap());
        assert!(files().iter().map(|(_, size)| size).sum::<u64>() <= 10_000);
        assert_eq!(ids().last(), Some(&500));
        std::fs::remove_dir_all(folder).unwrap();
    }
    fn records(path: &Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
    fn body(records: &[serde_json::Value], direction: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        for entry in records
            .iter()
            .filter(|r| r["direction"] == direction && r["event"] == "body")
        {
            assert_eq!(entry["offset"].as_u64().unwrap(), bytes.len() as u64);
            let data = entry["data"].as_str().unwrap();
            if entry["encoding"] == "utf8" {
                bytes.extend_from_slice(data.as_bytes());
            } else {
                bytes.extend(
                    base64::engine::general_purpose::STANDARD
                        .decode(data)
                        .unwrap(),
                );
            }
        }
        bytes
    }
    #[tokio::test]
    async fn complete_json_is_logged_without_truncation_or_authentication_headers() {
        let (path, log) = fixture();
        let app = Router::new()
            .route("/chat", post(|bytes: Bytes| async move { bytes }))
            .layer(axum::middleware::from_fn(move |req, next| {
                let log = log.clone();
                async move { capture(log, req, next).await }
            }));
        let payload=serde_json::json!({"tools":[{"name":"plan_task_graph","arguments":{"text":"नेपाली text ".repeat(10000)}}]}).to_string();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/chat?api_key=hidden-query-secret")
                    .header("authorization", "Bearer hidden-header-secret")
                    .header("cookie", "hidden-cookie")
                    .body(Body::from(payload.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap()
                .as_ref(),
            payload.as_bytes()
        );
        let entries = records(&path);
        assert_eq!(body(&entries, "request"), payload.as_bytes());
        assert_eq!(body(&entries, "response"), payload.as_bytes());
        assert_eq!(
            entries
                .iter()
                .filter(|r| r["event"] == "end" && r["complete"] == true)
                .count(),
            2
        );
        assert!(
            entries
                .iter()
                .all(|r| r["request_id"] == entries[0]["request_id"])
        );
        assert!(!std::fs::read_to_string(&path).unwrap().contains("hidden-"));
        std::fs::remove_file(path).unwrap();
    }
    #[tokio::test]
    async fn sse_and_binary_bodies_are_forwarded_and_logged_byte_for_byte() {
        let (path, log) = fixture();
        let frames = vec![
            Bytes::from_static(b"data: {\"delta\":\"<tool"),
            Bytes::from_static(b"_call>\"}\n\ndata: [DONE]\n\n"),
        ];
        let expected = frames.concat();
        let app = Router::new()
            .route(
                "/stream",
                post(move |_: Bytes| {
                    let frames = frames.clone();
                    async move {
                        Response::builder()
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(tokio_stream::iter(
                                frames.into_iter().map(Ok::<_, io::Error>),
                            )))
                            .unwrap()
                    }
                }),
            )
            .layer(axum::middleware::from_fn(move |req, next| {
                let log = log.clone();
                async move { capture(log, req, next).await }
            }));
        let input = vec![0, 255, 195, 128, 42];
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/stream")
                    .body(Body::from(input.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap()
                .as_ref(),
            expected
        );
        let entries = records(&path);
        assert_eq!(body(&entries, "request"), input);
        assert_eq!(body(&entries, "response"), expected);
        std::fs::remove_file(path).unwrap();
    }
    #[tokio::test]
    async fn concurrent_exchanges_keep_distinct_correlated_bodies() {
        let (path, log) = fixture();
        let app = Router::new()
            .route(
                "/echo",
                post(|bytes: Bytes| async move {
                    tokio::task::yield_now().await;
                    bytes
                }),
            )
            .layer(axum::middleware::from_fn(move |req, next| {
                let log = log.clone();
                async move { capture(log, req, next).await }
            }));
        let send = |app: Router, text: &'static str| async move {
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/echo")
                        .body(Body::from(text))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(to_bytes(response.into_body(), 1024).await.unwrap(), text);
        };
        tokio::join!(
            send(app.clone(), "first exchange"),
            send(app, "second exchange")
        );
        let entries = records(&path);
        let ids: std::collections::BTreeSet<_> = entries
            .iter()
            .map(|r| r["request_id"].as_u64().unwrap())
            .collect();
        assert_eq!(ids.len(), 2);
        for id in ids {
            let exchange: Vec<_> = entries
                .iter()
                .filter(|r| r["request_id"] == id)
                .cloned()
                .collect();
            assert_eq!(body(&exchange, "request"), body(&exchange, "response"));
            assert_eq!(
                exchange
                    .iter()
                    .filter(|r| r["event"] == "end" && r["complete"] == true)
                    .count(),
                2
            );
        }
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn dropped_stream_is_marked_incomplete_instead_of_claiming_a_full_response() {
        let (path, log) = fixture();
        let app = Router::new()
            .route(
                "/stream",
                post(|_: Bytes| async {
                    Response::new(Body::from_stream(async_stream::stream! {
                        yield Ok::<_,io::Error>(Bytes::from_static(b"first"));
                        std::future::pending::<()>().await;
                    }))
                }),
            )
            .layer(axum::middleware::from_fn(move |req, next| {
                let log = log.clone();
                async move { capture(log, req, next).await }
            }));
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/stream")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let mut stream = response.into_body().into_data_stream();
        assert_eq!(stream.next().await.unwrap().unwrap(), "first");
        drop(stream);
        let entries = records(&path);
        assert_eq!(body(&entries, "response"), b"first");
        assert!(entries.iter().any(|r| r["direction"] == "response"
            && r["event"] == "end"
            && r["complete"] == false));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn clearing_empties_the_current_file_and_removes_older_ones() {
        let root =
            std::env::temp_dir().join(format!("rune-clear-{}", crate::setup::generate_api_key()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("requests.log");
        let mut queue = Queue::open(&path, 100).unwrap();
        for _ in 0..5 {
            queue.write(b"12345678\n").unwrap();
        }
        std::fs::write(root.join(".active_pids"), "1").unwrap();
        assert!(queue.older(1).exists());
        queue.clear().unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        assert!(!queue.older(1).exists() && !queue.older(4).exists());
        assert!(root.join(".active_pids").exists());
        // Writing goes on in the same file.
        queue.write(b"next\n").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"next\n");
        // So does an activity log that is still open.
        let activity = root.join("activity.log");
        let mut open = open_file(&activity).unwrap();
        open.write_all(b"before").unwrap();
        empty(&activity).unwrap();
        open.write_all(b"after").unwrap();
        assert_eq!(std::fs::read(&activity).unwrap(), b"after");
        drop((queue, open));
        std::fs::remove_dir_all(root).unwrap();
    }
}
