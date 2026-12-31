//! The connection a worker opens to a master that cannot call it, such as one in the cloud when the
//! worker is behind a router. The master asks on it for further connections, and every one of those
//! is served by the worker's own API. The worker opens no port and its API key never leaves it.

use std::{io, sync::Arc, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use axum::{
    extract::{Request, State},
    http::{HeaderValue, header},
    middleware::Next,
    response::Response,
};
use futures_util::{SinkExt, StreamExt};
use reqwest::Url;
use serde::Deserialize;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, DuplexStream},
    sync::{mpsc, watch},
};
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{Message, handshake::client::generate_key, protocol::Role},
};

use crate::{
    api::{AppState, create_router},
    config::defaults,
    routing::{INSTANCE_HEADER, MasterTarget, current_registration},
    setup::generate_api_key,
};

const CONNECT_PATH: &str = "/v1/workers/connect";
const TUNNEL_PATH: &str = "/v1/workers/tunnel/";
const PIECE_BYTES: usize = 64 * 1024;
/// Proxies close connections that stay quiet, and a model may take minutes to answer.
const PING: Duration = Duration::from_secs(25);

type Socket = WebSocketStream<reqwest::Upgraded>;

/// Hands the connections the master asks for to the server, as if they had been accepted.
struct Connections(mpsc::Receiver<DuplexStream>);

impl axum::serve::Listener for Connections {
    type Io = DuplexStream;
    type Addr = ();

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.0.recv().await {
            Some(connection) => (connection, ()),
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        Ok(())
    }
}

#[derive(Clone)]
struct Master {
    client: reqwest::Client,
    url: Url,
    key: String,
    instance: String,
}

impl Master {
    async fn open(&self, path: &str) -> Result<Socket> {
        let response = self
            .client
            .get(self.url.join(path)?)
            .bearer_auth(&self.key)
            .header(INSTANCE_HEADER, &self.instance)
            .header(header::CONNECTION, "upgrade")
            .header(header::UPGRADE, "websocket")
            .header(header::SEC_WEBSOCKET_VERSION, "13")
            .header(header::SEC_WEBSOCKET_KEY, generate_key())
            .send()
            .await?;
        ensure!(
            response.status() == reqwest::StatusCode::SWITCHING_PROTOCOLS,
            "The master answered {}",
            response.status()
        );
        let upgraded = response.upgrade().await?;
        Ok(WebSocketStream::from_raw_socket(upgraded, Role::Client, None).await)
    }
}

/// The master proves itself with the token this worker gave it, which stands in for the API key.
async fn use_api_key(
    State((state, token)): State<(AppState, Arc<str>)>,
    mut request: Request,
    next: Next,
) -> Response {
    let headers = request.headers_mut();
    headers.remove("x-api-key");
    let offered = headers.remove(header::AUTHORIZATION);
    if offered.is_some_and(|value| value.as_bytes() == format!("Bearer {token}").as_bytes())
        && let Some(key) = state.config().server.effective_api_key()
        && let Ok(value) = HeaderValue::from_str(&format!("Bearer {key}"))
    {
        headers.insert(header::AUTHORIZATION, value);
    }
    next.run(request).await
}

/// Stays connected to one master until told to stop.
pub(crate) async fn stay_connected(
    target: MasterTarget,
    name: String,
    state: AppState,
    mut stopping: watch::Receiver<()>,
) {
    let client = reqwest::Client::builder()
        .http1_only()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(Duration::from_secs(
            defaults().registry.connect_timeout_seconds,
        ))
        .build();
    let client = match client {
        Ok(client) => client,
        Err(error) => return tracing::error!(%error, "Could not prepare the master connection"),
    };
    let master = Master {
        client,
        url: target.master_url.clone(),
        key: target.registration_key.clone(),
        instance: generate_api_key(),
    };
    let token: Arc<str> = generate_api_key().into();
    let (connections, receiver) = mpsc::channel(16);
    let router = create_router(state.clone()).layer(axum::middleware::from_fn_with_state(
        (state.clone(), token.clone()),
        use_api_key,
    ));
    let server = tokio::spawn(axum::serve(Connections(receiver), router).into_future());

    let url = format!("http://{name}.rune.internal/");
    let retry = Duration::from_secs(defaults().worker_heartbeat_seconds.get());
    loop {
        let session = session(&master, &url, &token, &target, &state, &connections);
        tokio::select! {
            _ = stopping.changed() => break,
            result = session => if let Err(error) = result {
                tracing::warn!(master = %master.url, error = format!("{error:#}"), "Master connection lost");
            },
        }
        tokio::select! {
            _ = stopping.changed() => break,
            _ = tokio::time::sleep(retry) => {}
        }
    }
    server.abort();
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Order {
    Registered,
    Open { id: String },
    Error { message: String },
}

/// One control connection, until it fails. Dropping it signs the worker off.
async fn session(
    master: &Master,
    url: &str,
    token: &str,
    target: &MasterTarget,
    state: &AppState,
    connections: &mpsc::Sender<DuplexStream>,
) -> Result<()> {
    let limit = Duration::from_secs(defaults().registry.request_timeout_seconds);
    let control = tokio::time::timeout(limit, master.open(CONNECT_PATH))
        .await
        .context("The master did not answer")??;
    let (mut send, mut receive) = control.split();
    let heartbeat = Duration::from_secs(defaults().worker_heartbeat_seconds.get());
    let mut ticks = tokio::time::interval(heartbeat);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let changed = state.inference.residency_changed.clone();
    let mut heard = tokio::time::Instant::now();
    let mut registered = false;
    loop {
        tokio::select! {
            biased;
            message = receive.next() => {
                let Message::Text(text) = message.context("The master closed the connection")?? else {
                    continue;
                };
                heard = tokio::time::Instant::now();
                match serde_json::from_str(&text).context("Unknown message from the master")? {
                    Order::Registered if !registered => {
                        registered = true;
                        tracing::info!(master = %master.url, %url, "Connected to the master");
                    }
                    Order::Registered => {}
                    Order::Open { id } => {
                        let (master, connections) = (master.clone(), connections.clone());
                        tokio::spawn(async move {
                            if let Err(error) = carry(&master, &id, &connections).await {
                                tracing::debug!(%error, "A connection from the master ended early");
                            }
                        });
                    }
                    Order::Error { message } => {
                        registered = false;
                        tracing::warn!(master = %master.url, %message, "Master rejected worker registration");
                    }
                }
                continue;
            }
            _ = ticks.tick() => {}
            _ = changed.notified() => tokio::time::sleep(Duration::from_millis(10)).await,
        }
        if heard.elapsed() > heartbeat * 3 {
            bail!("The master stopped answering");
        }
        if let Some(registration) =
            current_registration(state, url, Some(token), target.locality_hint.clone()).await
        {
            let text = serde_json::to_string(&registration)?;
            send.send(Message::text(text)).await?;
        }
    }
}

/// Opens one connection the master asked for and passes its bytes to the server and back.
async fn carry(master: &Master, id: &str, connections: &mpsc::Sender<DuplexStream>) -> Result<()> {
    let socket = master.open(&format!("{TUNNEL_PATH}{id}")).await?;
    let (server, ours) = tokio::io::duplex(PIECE_BYTES);
    connections.send(server).await?;
    let (mut read, mut write) = tokio::io::split(ours);
    let (mut send, mut receive) = socket.split();
    // Each direction has its own loop, so that one that stalls does not stop the other.
    let inward = async {
        while let Some(message) = receive.next().await {
            if let Message::Binary(piece) = message? {
                write.write_all(&piece).await?;
            }
        }
        anyhow::Ok(())
    };
    let outward = async {
        let mut piece = vec![0; PIECE_BYTES];
        let mut pings = tokio::time::interval(PING);
        loop {
            tokio::select! {
                length = read.read(&mut piece) => match length? {
                    0 => break,
                    length => send.send(Message::binary(piece[..length].to_vec())).await?,
                },
                _ = pings.tick() => send.send(Message::Ping(Default::default())).await?,
            }
        }
        send.close().await?;
        anyhow::Ok(())
    };
    // The master leaving must end the request too, so whichever ends first ends both.
    tokio::select! {
        result = inward => result,
        result = outward => result,
    }
}
