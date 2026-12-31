use anyhow::{Result, ensure};
use reqwest::blocking::Client;
use std::io::Read;

pub(crate) const MODELS: &str = include_str!("../../../public/registry/models.v2.json");
pub(crate) const ENGINES: &str = include_str!("../../../public/registry/engines.v2.json");

pub(crate) fn supports_version(version: u32) -> bool {
    version == 2
}

pub(crate) fn fetch(client: &Client, url: &str, max_bytes: u64) -> Result<Vec<u8>> {
    let response = client.get(url).send()?;
    let mut body = Vec::new();
    response
        .error_for_status()?
        .take(max_bytes + 1)
        .read_to_end(&mut body)?;
    ensure!(
        body.len() as u64 <= max_bytes,
        "Registry exceeds size limit"
    );
    Ok(body)
}
