use std::io::{self, BufRead, BufReader, Read};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use rune_infer::inference::process::{ProcessGuard, configure_death_signal};
use rune_infer::telemetry::{LogLine, UiEvent};
use tokio::sync::mpsc::UnboundedSender;

pub(crate) struct QuickTunnel {
    _process: Arc<Mutex<ProcessGuard>>,
}

impl QuickTunnel {
    pub(crate) fn start(address: SocketAddr, ui: Option<UnboundedSender<UiEvent>>) -> Result<Self> {
        let origin = origin_url(address);
        let mut command = Command::new("cloudflared");
        command
            .args(["tunnel", "--no-autoupdate", "--url", &origin])
            .env_remove("RUNE_API_KEY")
            .env_remove("API_KEY")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_death_signal(&mut command);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }

        let mut child = command.spawn().map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                anyhow::anyhow!("--tunnel requires cloudflared on PATH")
            } else {
                anyhow::Error::new(error).context("Cannot start cloudflared")
            }
        })?;
        let stdout = child.stdout.take().expect("cloudflared stdout was piped");
        let stderr = child.stderr.take().expect("cloudflared stderr was piped");
        let process =
            ProcessGuard::try_new(child, "cloudflared").context("Cannot supervise cloudflared")?;
        let announced = Arc::new(AtomicBool::new(false));
        let process_ref = Arc::downgrade(&process);
        let stderr_announced = announced.clone();
        let stdout_ui = ui.clone();
        std::thread::spawn(move || read_output(stdout, &announced, stdout_ui.as_ref()));
        std::thread::spawn(move || {
            read_output(stderr, &stderr_announced, ui.as_ref());
            if process_ref.upgrade().is_some() {
                tracing::warn!(
                    "Cloudflare Quick Tunnel stopped. The local server is still running."
                );
            }
        });
        Ok(Self { _process: process })
    }
}

fn origin_url(mut address: SocketAddr) -> String {
    match address.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => address.set_ip(Ipv4Addr::LOCALHOST.into()),
        IpAddr::V6(ip) if ip.is_unspecified() => address.set_ip(Ipv6Addr::LOCALHOST.into()),
        _ => {}
    }
    format!("http://{address}")
}

fn read_output(output: impl Read, announced: &AtomicBool, ui: Option<&UnboundedSender<UiEvent>>) {
    for line in BufReader::new(output).lines().map_while(Result::ok) {
        if let Some(url) = public_url(&line) {
            if !announced.swap(true, Ordering::Relaxed) {
                let message = format!("Cloudflare Quick Tunnel API base URL: {url}/v1");
                if let Some(ui) = ui {
                    let _ = ui.send(UiEvent::Log(LogLine {
                        ts: chrono::Local::now().format("%H:%M:%S").to_string(),
                        level: tracing::Level::INFO,
                        target: "rune_infer::tunnel".into(),
                        message,
                    }));
                } else {
                    println!("{message}");
                }
            }
        } else if line.split_whitespace().any(|word| word == "ERR") {
            tracing::warn!("cloudflared: {line}");
        } else {
            tracing::debug!("cloudflared: {line}");
        }
    }
}

fn public_url(line: &str) -> Option<&str> {
    line.split_whitespace().find(|token| {
        let Some(label) = token
            .strip_prefix("https://")
            .and_then(|host| host.strip_suffix(".trycloudflare.com"))
        else {
            return false;
        };
        !label.is_empty()
            && label
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_bound_port_and_connectable_addresses() {
        for (address, expected) in [
            ("127.0.0.1:12345", "http://127.0.0.1:12345"),
            ("0.0.0.0:8981", "http://127.0.0.1:8981"),
            ("[::]:8080", "http://[::1]:8080"),
        ] {
            assert_eq!(origin_url(address.parse().unwrap()), expected);
        }
    }

    #[test]
    fn announces_only_a_cloudflare_quick_tunnel_url() {
        assert_eq!(
            public_url("2026-11-24T10:00:00Z INF | https://local-test-123.trycloudflare.com |"),
            Some("https://local-test-123.trycloudflare.com")
        );
        for line in [
            "https://api.trycloudflare.com/tunnel",
            "https://example.com/trycloudflare.com",
            "https://local-test.trycloudflare.com.example.com",
        ] {
            assert_eq!(public_url(line), None);
        }
    }
}
