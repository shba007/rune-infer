use super::has_key;
use crate::pool::{
    Assignment, Claim, Completion, Enrollment, JobInput, MAX_ATTEMPTS, MAX_CONTENT_BYTES,
    MAX_DIMENSIONS, PATH, VALID_LEASE,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as RoutePath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

const MAX_JOBS: usize = 64;
const MAX_DEVICES: usize = 64;
const MAX_STORED_BYTES: u64 = 8 * 1024 * 1024;
const MAX_REQUEST_BYTES: usize = 160 * 1024;
const INVITE_LIFETIME_SECS: u64 = 24 * 60 * 60;

#[derive(Clone, Default, Serialize, Deserialize)]
struct Queue {
    invites: BTreeMap<String, Invite>,
    devices: BTreeSet<String>,
    jobs: Vec<Job>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Invite {
    expires: u64,
    used_by: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Job {
    id: String,
    input: JobInput,
    attempts: u32,
    lease: Option<Lease>,
    result: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

impl Job {
    fn is_completed(&self) -> bool {
        self.result.is_some() || self.content.is_some()
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Lease {
    secret: String,
    device: String,
    expires: u64,
}

struct Pool {
    admin: String,
    path: PathBuf,
    queue: Mutex<Queue>,
    _lock: File,
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Closing the file is not enough: a child process forked elsewhere in this
        // process shares the lock until it execs.
        if let Err(error) = self._lock.unlock() {
            tracing::warn!(%error, "Could not release the pool state lock");
        }
    }
}

type ApiResult<T> = std::result::Result<T, StatusCode>;

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn hash(value: &str) -> String {
    hex::encode(Sha256::digest(value.as_bytes()))
}

fn new_secret() -> String {
    crate::setup::generate_api_key()
}

fn invalid_token() -> StatusCode {
    StatusCode::UNAUTHORIZED
}

impl Pool {
    fn open(path: PathBuf, admin: String) -> Result<Self> {
        let parent = path
            .parent()
            .context("Pool state needs a parent directory")?;
        std::fs::create_dir_all(parent)?;
        let mut guard_path = path.as_os_str().to_os_string();
        guard_path.push(".lock");
        let guard = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(guard_path)?;
        guard
            .try_lock()
            .map_err(|error| anyhow::anyhow!("Pool state is already in use: {error}"))?;
        let queue = match File::open(&path) {
            Ok(file) => {
                let mut bytes = Vec::new();
                file.take(MAX_STORED_BYTES + 1).read_to_end(&mut bytes)?;
                ensure!(
                    bytes.len() as u64 <= MAX_STORED_BYTES,
                    "Pool state exceeds its size limit"
                );
                serde_json::from_slice(&bytes).context("Invalid pool state")?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Queue::default(),
            Err(error) => return Err(error.into()),
        };
        Ok(Self {
            admin,
            path,
            queue: Mutex::new(queue),
            _lock: guard,
        })
    }

    fn persist(&self, queue: &Queue) -> Result<()> {
        let bytes = serde_json::to_vec(queue)?;
        ensure!(
            bytes.len() as u64 <= MAX_STORED_BYTES,
            "Pool state exceeds its size limit"
        );
        let temporary = self.path.with_extension(format!("{}.part", new_secret()));
        let result = (|| -> Result<()> {
            let mut file = crate::pool::secret_file(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temporary, &self.path)?;
            #[cfg(unix)]
            if let Some(parent) = self.path.parent() {
                if let Err(error) = File::open(parent).and_then(|dir| dir.sync_all()) {
                    tracing::warn!(%error, "Could not sync the pool state directory");
                }
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(temporary);
        }
        result
    }

    async fn change<T: Send + 'static>(
        self: Arc<Self>,
        callback: impl FnOnce(&mut Queue) -> ApiResult<(T, bool)> + Send + 'static,
    ) -> ApiResult<T> {
        tokio::task::spawn_blocking(move || self.change_sync(callback))
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
    }

    fn change_sync<T>(
        &self,
        callback: impl FnOnce(&mut Queue) -> ApiResult<(T, bool)>,
    ) -> ApiResult<T> {
        let mut active = self
            .queue
            .lock()
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let mut next = active.clone();
        let (value, changed) = callback(&mut next)?;
        if changed {
            self.persist(&next).map_err(|error| {
                tracing::error!(%error, "Could not persist pool state");
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
            *active = next;
        }
        Ok(value)
    }

    fn admin(&self, headers: &HeaderMap) -> ApiResult<()> {
        has_key(headers, &self.admin)
            .then_some(())
            .ok_or_else(invalid_token)
    }
}

fn device(headers: &HeaderMap) -> ApiResult<String> {
    let key = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .filter(|key| key.len() >= 32 && key.len() <= 128)
        .ok_or_else(invalid_token)?;
    Ok(hash(key))
}

fn enrolled(queue: &Queue, device: &str) -> ApiResult<()> {
    queue
        .devices
        .contains(device)
        .then_some(())
        .ok_or_else(invalid_token)
}

pub(super) fn attach(app: Router, api_key: &str) -> Result<Router> {
    let Some(path) = std::env::var_os("RUNE_POOL_STATE").filter(|path| !path.is_empty()) else {
        return Ok(app);
    };
    let path = PathBuf::from(path);
    ensure!(
        path.is_absolute(),
        "RUNE_POOL_STATE must name an absolute state file"
    );
    let admin = std::env::var("RUNE_POOL_ADMIN_KEY")
        .context("Set RUNE_POOL_ADMIN_KEY to enable the pool")?;
    ensure!(
        admin.len() >= 32 && admin != api_key,
        "Use a separate pool administrator key of at least 32 characters"
    );
    let pool = Arc::new(Pool::open(path, admin)?);
    let routes = Router::new()
        .route("/invites", post(invite))
        .route("/join", post(join))
        .route("/workers", get(workers))
        .route("/workers/{id}", delete(revoke))
        .route("/jobs", post(submit))
        .route("/jobs/{id}", get(status).delete(remove))
        .route("/claim", post(claim))
        .route("/jobs/{id}/result", post(complete))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(pool);
    Ok(app.nest(PATH, routes))
}

async fn invite(State(pool): State<Arc<Pool>>, headers: HeaderMap) -> ApiResult<impl IntoResponse> {
    pool.admin(&headers)?;
    let secret = new_secret();
    let now = unix_now();
    pool.change(move |queue| {
        queue.invites.retain(|_, invite| invite.expires > now);
        if queue.invites.len() >= MAX_DEVICES {
            return Err(StatusCode::TOO_MANY_REQUESTS);
        }
        queue.invites.insert(
            hash(&secret),
            Invite {
                expires: now + INVITE_LIFETIME_SECS,
                used_by: None,
            },
        );
        Ok((
            Json(serde_json::json!({ "invite": secret, "expires": now + INVITE_LIFETIME_SECS })),
            true,
        ))
    })
    .await
}

async fn join(
    State(pool): State<Arc<Pool>>,
    Json(body): Json<Enrollment>,
) -> ApiResult<StatusCode> {
    if !(32..=128).contains(&body.device_key.len()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let id = hash(&body.device_key);
    pool.change(move |queue| {
        let invite = queue
            .invites
            .get_mut(&hash(&body.invite))
            .ok_or_else(invalid_token)?;
        if invite.expires <= unix_now() {
            return Err(invalid_token());
        }
        if let Some(owner) = &invite.used_by {
            return if *owner == id && queue.devices.contains(&id) {
                Ok((StatusCode::NO_CONTENT, false))
            } else {
                Err(invalid_token())
            };
        }
        if queue.devices.len() >= MAX_DEVICES {
            return Err(StatusCode::TOO_MANY_REQUESTS);
        }
        invite.used_by = Some(id.clone());
        queue.devices.insert(id);
        Ok((StatusCode::NO_CONTENT, true))
    })
    .await
}

async fn workers(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
) -> ApiResult<impl IntoResponse> {
    pool.admin(&headers)?;
    let queue = pool
        .queue
        .lock()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(serde_json::json!({ "workers": queue.devices })))
}

async fn revoke(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
) -> ApiResult<StatusCode> {
    pool.admin(&headers)?;
    pool.change(move |queue| {
        if !queue.devices.remove(&id) {
            return Err(StatusCode::NOT_FOUND);
        }
        for job in &mut queue.jobs {
            if !job.is_completed() && job.lease.as_ref().is_some_and(|lease| lease.device == id) {
                job.lease = None;
            }
        }
        Ok((StatusCode::NO_CONTENT, true))
    })
    .await
}

async fn submit(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    Json(input): Json<JobInput>,
) -> ApiResult<impl IntoResponse> {
    pool.admin(&headers)?;
    if !input.valid() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let id = new_secret();
    pool.change(move |queue| {
        if queue.jobs.len() >= MAX_JOBS {
            return Err(StatusCode::TOO_MANY_REQUESTS);
        }
        queue.jobs.push(Job {
            id: id.clone(),
            input,
            attempts: 0,
            lease: None,
            result: None,
            content: None,
        });
        Ok((
            (StatusCode::ACCEPTED, Json(serde_json::json!({"id": id}))),
            true,
        ))
    })
    .await
}

async fn status(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
) -> ApiResult<impl IntoResponse> {
    pool.admin(&headers)?;
    let queue = pool
        .queue
        .lock()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let job = queue
        .jobs
        .iter()
        .find(|job| job.id == id)
        .ok_or(StatusCode::NOT_FOUND)?;
    let state = if job.is_completed() {
        "completed"
    } else if job
        .lease
        .as_ref()
        .is_some_and(|lease| lease.expires > unix_now())
    {
        "leased"
    } else if job.attempts >= MAX_ATTEMPTS {
        "failed"
    } else {
        "queued"
    };
    Ok(Json(serde_json::json!({
        "id": id,
        "status": state,
        "attempts": job.attempts,
        "model": job.input.model,
        "embedding": job.result,
        "content": job.content
    })))
}

async fn remove(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
) -> ApiResult<StatusCode> {
    pool.admin(&headers)?;
    pool.change(move |queue| {
        let index = queue
            .jobs
            .iter()
            .position(|job| job.id == id)
            .ok_or(StatusCode::NOT_FOUND)?;
        queue.jobs.remove(index);
        Ok((StatusCode::NO_CONTENT, true))
    })
    .await
}

async fn claim(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    Json(body): Json<Claim>,
) -> ApiResult<Response> {
    let device = device(&headers)?;
    let now = unix_now();
    pool.change(move |queue| {
        enrolled(queue, &device)?;
        if let Some(job) = queue.jobs.iter().find(|job| {
            !job.is_completed()
                && job
                    .lease
                    .as_ref()
                    .is_some_and(|lease| lease.device == device && lease.expires > now)
        }) {
            if job.input.model != body.model {
                return Ok((StatusCode::NO_CONTENT.into_response(), false));
            }
            return Ok((assignment(job), false));
        }
        let Some(job) = queue.jobs.iter_mut().find(|job| {
            job.input.model == body.model
                && !job.is_completed()
                && job.attempts < MAX_ATTEMPTS
                && job.lease.as_ref().is_none_or(|lease| lease.expires <= now)
        }) else {
            return Ok((StatusCode::NO_CONTENT.into_response(), false));
        };
        job.attempts += 1;
        job.lease = Some(Lease {
            secret: new_secret(),
            device,
            expires: now + VALID_LEASE.as_secs(),
        });
        Ok((assignment(job), true))
    })
    .await
}

fn assignment(job: &Job) -> Response {
    Json(Assignment {
        id: job.id.clone(),
        lease: job
            .lease
            .as_ref()
            .expect("assigned job has a lease")
            .secret
            .clone(),
        input: job.input.clone(),
    })
    .into_response()
}

async fn complete(
    State(pool): State<Arc<Pool>>,
    headers: HeaderMap,
    RoutePath(id): RoutePath<String>,
    Json(body): Json<Completion>,
) -> ApiResult<StatusCode> {
    let device = device(&headers)?;
    let has_embedding = !body.embedding.is_empty();
    let has_content = body.content.is_some();
    if has_embedding == has_content {
        return Err(StatusCode::BAD_REQUEST);
    }
    if has_embedding
        && (body.embedding.len() > MAX_DIMENSIONS
            || body.embedding.iter().any(|value| !value.is_finite()))
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    if body
        .content
        .as_ref()
        .is_some_and(|c| c.len() > MAX_CONTENT_BYTES)
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    pool.change(move |queue| {
        enrolled(queue, &device)?;
        let job = queue
            .jobs
            .iter_mut()
            .find(|job| job.id == id)
            .ok_or(StatusCode::NOT_FOUND)?;
        if job.input.is_chat() != has_content {
            return Err(StatusCode::BAD_REQUEST);
        }
        let lease = job
            .lease
            .as_ref()
            .filter(|lease| lease.device == device && lease.secret == body.lease)
            .ok_or(StatusCode::CONFLICT)?;
        if job.input.is_chat() {
            if let Some(accepted) = &job.content {
                return if body.content.as_deref() == Some(accepted.as_str()) {
                    Ok((StatusCode::NO_CONTENT, false))
                } else {
                    Err(StatusCode::CONFLICT)
                };
            }
        } else if let Some(accepted) = &job.result {
            return if *accepted == body.embedding {
                Ok((StatusCode::NO_CONTENT, false))
            } else {
                Err(StatusCode::CONFLICT)
            };
        }
        if lease.expires <= unix_now() {
            return Err(StatusCode::CONFLICT);
        }
        if job.input.is_chat() {
            job.content = body.content;
        } else {
            job.result = Some(body.embedding);
        }
        // The input is no longer needed once the result is durable.
        job.input.text.clear();
        job.input.messages.clear();
        Ok((StatusCode::NO_CONTENT, true))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bearer(key: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            format!("Bearer {key}").parse().unwrap(),
        );
        headers
    }

    #[test]
    fn dropping_the_pool_releases_its_lock_while_a_duplicate_handle_is_open() {
        let directory = std::env::temp_dir().join(new_secret());
        let path = directory.join("queue.json");
        let pool = Pool::open(path.clone(), new_secret()).unwrap();
        // Stands in for the copy a child process holds between fork and exec.
        let inherited = pool._lock.try_clone().unwrap();
        drop(pool);
        let reopened = Pool::open(path, new_secret());
        drop(inherited);
        drop(reopened.unwrap());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn expired_lease_is_reassigned_and_only_the_accepted_result_survives_restart() {
        let directory = std::env::temp_dir().join(new_secret());
        let path = directory.join("queue.json");
        let admin = new_secret();
        let first = new_secret();
        let second = new_secret();
        let job_id = new_secret();
        let expired = new_secret();
        let model = "embedding-fixture";
        let pool = Arc::new(Pool::open(path.clone(), admin.clone()).unwrap());
        pool.clone()
            .change({
                let first = first.clone();
                let second = second.clone();
                let job_id = job_id.clone();
                let expired = expired.clone();
                move |queue| {
                    queue.devices.extend([hash(&first), hash(&second)]);
                    queue.jobs.push(Job {
                        id: job_id,
                        input: JobInput {
                            model: model.into(),
                            task: None,
                            text: "Public example".into(),
                            messages: Vec::new(),
                            max_tokens: None,
                            temperature: None,
                            shareable: true,
                        },
                        attempts: 1,
                        lease: Some(Lease {
                            secret: expired,
                            device: hash(&first),
                            expires: 0,
                        }),
                        result: None,
                        content: None,
                    });
                    Ok(((), true))
                }
            })
            .await
            .unwrap();
        drop(pool);

        let pool = Arc::new(Pool::open(path.clone(), admin.clone()).unwrap());
        let response = claim(
            State(pool.clone()),
            bearer(&second),
            Json(Claim {
                model: model.into(),
            }),
        )
        .await
        .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), MAX_REQUEST_BYTES)
            .await
            .unwrap();
        let assignment: Assignment = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(assignment.id, job_id);
        assert_ne!(assignment.lease, expired);
        assert_eq!(
            complete(
                State(pool.clone()),
                bearer(&first),
                RoutePath(job_id.clone()),
                Json(Completion {
                    lease: expired,
                    embedding: vec![0.0],
                    content: None,
                })
            )
            .await,
            Err(StatusCode::CONFLICT)
        );
        for _ in 0..2 {
            assert_eq!(
                complete(
                    State(pool.clone()),
                    bearer(&second),
                    RoutePath(job_id.clone()),
                    Json(Completion {
                        lease: assignment.lease.clone(),
                        embedding: vec![0.5],
                        content: None,
                    })
                )
                .await,
                Ok(StatusCode::NO_CONTENT)
            );
        }
        drop(pool);

        let restarted = Pool::open(path, admin).unwrap();
        {
            let queue = restarted.queue.lock().unwrap();
            let job = &queue.jobs[0];
            assert_eq!(job.attempts, 2);
            assert_eq!(job.result.as_deref(), Some([0.5].as_slice()));
            assert!(job.input.text.is_empty());
        }
        drop(restarted);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn chat_job_completes_and_persists_content() {
        let directory = std::env::temp_dir().join(new_secret());
        let path = directory.join("queue.json");
        let admin = new_secret();
        let device_key = new_secret();
        let pool = Arc::new(Pool::open(path.clone(), admin.clone()).unwrap());
        pool.clone()
            .change({
                let device_key = device_key.clone();
                move |queue| {
                    queue.devices.insert(hash(&device_key));
                    queue.jobs.push(Job {
                        id: "chat-job".into(),
                        input: JobInput {
                            model: "qwen4-unbound-35b-a3b-nvfp4".into(),
                            task: Some("chat".into()),
                            text: "Hello".into(),
                            messages: Vec::new(),
                            max_tokens: Some(64),
                            temperature: None,
                            shareable: true,
                        },
                        attempts: 0,
                        lease: None,
                        result: None,
                        content: None,
                    });
                    Ok(((), true))
                }
            })
            .await
            .unwrap();
        let response = claim(
            State(pool.clone()),
            bearer(&device_key),
            Json(Claim {
                model: "qwen4-unbound-35b-a3b-nvfp4".into(),
            }),
        )
        .await
        .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), MAX_REQUEST_BYTES)
            .await
            .unwrap();
        let assignment: Assignment = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            complete(
                State(pool.clone()),
                bearer(&device_key),
                RoutePath(assignment.id),
                Json(Completion {
                    lease: assignment.lease,
                    embedding: Vec::new(),
                    content: Some("Hi!".into()),
                })
            )
            .await,
            Ok(StatusCode::NO_CONTENT)
        );
        drop(pool);
        let restarted = Pool::open(path, admin).unwrap();
        let queue = restarted.queue.lock().unwrap();
        assert_eq!(queue.jobs[0].content.as_deref(), Some("Hi!"));
        assert!(queue.jobs[0].input.text.is_empty());
        drop(queue);
        drop(restarted);
        std::fs::remove_dir_all(directory).unwrap();
    }
}
