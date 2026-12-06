use super::Worker;
use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokenizers::{
    SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

const IMAGE_PAD: &str = "<|unused_200054|>";
const IMAGE_INPUT: &str = "input.img";
const IMAGE_EMBEDDINGS: &str = "output.sve";
pub(super) const MAX_IMAGES: usize = 256;

pub(super) struct VisionWorkspace(PathBuf);

impl VisionWorkspace {
    pub(super) fn create() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rune-basalt-{}-{timestamp}-{next}",
            std::process::id()
        ));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }

    pub(super) fn path(&self) -> &std::path::Path {
        &self.0
    }

    pub(super) fn clear(&self) {
        let _ = std::fs::remove_file(self.0.join(IMAGE_INPUT));
        let _ = std::fs::remove_file(self.0.join(IMAGE_EMBEDDINGS));
    }
}

impl Drop for VisionWorkspace {
    fn drop(&mut self) {
        self.clear();
        let _ = std::fs::remove_dir(&self.0);
    }
}

pub(super) struct InklingTokenizer {
    text: Tokenizer,
    control: HashMap<String, u32>,
    control_ids: HashSet<u32>,
}

impl InklingTokenizer {
    pub(super) fn new(
        vocab: &[String],
        merges: &[u8],
        settings: &serde_json::Value,
    ) -> Result<Self> {
        let ids: Vocab = vocab
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id as u32))
            .collect();
        let control: HashMap<String, u32> = ids
            .iter()
            .filter(|(token, _)| token.starts_with("<|") && token.ends_with("|>"))
            .map(|(token, id)| (token.clone(), *id))
            .collect();
        let merges = std::str::from_utf8(merges)?
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with("#version"))
            .map(|line| {
                let (left, right) = line.split_once(' ').context("Invalid Basalt BPE merge")?;
                Ok((left.to_owned(), right.to_owned()))
            })
            .collect::<Result<Vec<_>>>()?;
        let model = BPE::builder()
            .vocab_and_merges(ids, merges)
            .build()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let mut text = Tokenizer::new(model);
        let [pattern] = settings["pre_patterns"]
            .as_array()
            .context("Missing Inkling pre-tokenizer")?
            .as_slice()
        else {
            bail!("Expected one Inkling pre-tokenizer pattern")
        };
        let split = Split::new(
            SplitPattern::Regex(
                pattern
                    .as_str()
                    .context("Invalid Inkling pre-tokenizer")?
                    .to_owned(),
            ),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        text.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        let control_ids = control.values().copied().collect();
        Ok(Self {
            text,
            control,
            control_ids,
        })
    }

    fn plain(&self, text: &str, tokens: &mut Vec<u32>) -> Result<()> {
        if !text.is_empty() {
            let encoding = self
                .text
                .encode(text, false)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            ensure!(
                encoding
                    .get_ids()
                    .iter()
                    .all(|id| !self.control_ids.contains(id)),
                "Basalt text encoded as a control token"
            );
            tokens.extend_from_slice(encoding.get_ids());
        }
        Ok(())
    }

    fn control_text(
        &self,
        text: &str,
        tokens: &mut Vec<u32>,
        rows: &mut std::slice::Iter<'_, usize>,
    ) -> Result<()> {
        let mut remainder = text;
        while let Some(start) = remainder.find("<|") {
            let Some(end) = remainder[start..].find("|>").map(|end| start + end + 2) else {
                break;
            };
            self.plain(&remainder[..start], tokens)?;
            let control = &remainder[start..end];
            if let Some(&id) = self.control.get(control) {
                if control == IMAGE_PAD {
                    tokens.extend(std::iter::repeat_n(
                        id,
                        *rows.next().context("Missing image rows")?,
                    ));
                } else {
                    tokens.push(id);
                }
            } else {
                self.plain(control, tokens)?;
            }
            remainder = &remainder[end..];
        }
        self.plain(remainder, tokens)
    }

    pub(super) fn prompt(
        &self,
        text: &str,
        plain: &[std::ops::Range<usize>],
        rows: &[usize],
    ) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        let mut rows = rows.iter();
        let mut at = 0;
        for span in plain {
            self.control_text(&text[at..span.start], &mut tokens, &mut rows)?;
            self.plain(&text[span.clone()], &mut tokens)?;
            at = span.end;
        }
        self.control_text(&text[at..], &mut tokens, &mut rows)?;
        Ok(tokens)
    }
}

pub(super) fn image_block(prompt: &mut String) {
    prompt.push_str("<|message_user|><|content_image|>");
    prompt.push_str(IMAGE_PAD);
    prompt.push_str("<|end_message|>");
}

/// Pixels one merged image token covers (a 32 x 32 patch).
const PIXELS_PER_TOKEN: f64 = 1024.0;

/// Shrinks an image whose token estimate exceeds `max_tokens`, keeping its aspect ratio.
fn fit_image(bytes: &[u8], max_tokens: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
    let image = image::load_from_memory(bytes).context("Basalt could not read the image")?;
    let pixels = f64::from(image.width()) * f64::from(image.height());
    let limit = max_tokens as f64 * PIXELS_PER_TOKEN * 0.9;
    if pixels <= limit {
        return Ok(bytes.into());
    }
    let scale = (limit / pixels).sqrt();
    let width = ((f64::from(image.width()) * scale) as u32).max(32);
    let height = ((f64::from(image.height()) * scale) as u32).max(32);
    let mut out = std::io::Cursor::new(Vec::new());
    image
        .resize_exact(width, height, image::imageops::FilterType::Triangle)
        .write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner().into())
}

/// Encodes each image in prompt order and joins the embeddings, which Basalt reads as one file.
pub(super) fn encode_all(
    worker: &mut Worker,
    images: &[Vec<u8>],
) -> Result<std::result::Result<Vec<usize>, String>> {
    let mut rows = Vec::with_capacity(images.len());
    let mut combined = Vec::new();
    // Images share half the context, so a few large photos leave room for the text and the reply.
    let per_image = ((worker.context as usize / 2) / images.len()).max(64);
    for image in images {
        let image = fit_image(image, per_image)?;
        match encode(worker, &image)? {
            Ok(count) => rows.push(count),
            Err(error) => return Ok(Err(error)),
        }
        let dir = worker
            .vision
            .as_ref()
            .context("Basalt vision is disabled")?;
        combined.extend(std::fs::read(dir.path().join(IMAGE_EMBEDDINGS))?);
        ensure!(
            rows.iter().sum::<usize>() < worker.context as usize,
            "Basalt images exceed the context size"
        );
    }
    let dir = worker
        .vision
        .as_ref()
        .context("Basalt vision is disabled")?;
    std::fs::write(dir.path().join(IMAGE_EMBEDDINGS), combined)?;
    Ok(Ok(rows))
}

fn encode(worker: &mut Worker, bytes: &[u8]) -> Result<std::result::Result<usize, String>> {
    let dir = worker
        .vision
        .as_ref()
        .context("Basalt vision is disabled")?;
    dir.clear();
    std::fs::write(dir.path().join(IMAGE_INPUT), bytes)?;
    writeln!(worker.input, "ENC {IMAGE_INPUT} {IMAGE_EMBEDDINGS}")?;
    worker.input.flush()?;
    let deadline = Instant::now() + Duration::from_secs(105);
    loop {
        let line = worker
            .lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .context("Basalt image encoder did not answer")??;
        if let Some(error) = line.strip_prefix("ENC ERR ") {
            dir.clear();
            return Ok(Err(error.to_owned()));
        }
        if let Some(fields) = line.strip_prefix("ENC OK ") {
            let rows: usize = fields
                .split_whitespace()
                .next()
                .context("Missing Basalt image token count")?
                .parse()?;
            ensure!(
                rows > 0 && rows < worker.context as usize,
                "Basalt image exceeds the context size"
            );
            return Ok(Ok(rows));
        }
    }
}

pub(super) fn send_generation(
    worker: &mut Worker,
    header: &str,
    tokens: &[u32],
    with_image: bool,
) -> Result<()> {
    write!(worker.input, "{header} ")?;
    if with_image {
        write!(worker.input, "{IMAGE_EMBEDDINGS} ")?;
    }
    for (index, token) in tokens.iter().enumerate() {
        if index > 0 {
            worker.input.write_all(b",")?;
        }
        write!(worker.input, "{token}")?;
    }
    worker.input.write_all(b"\n")?;
    worker.input.flush()?;
    Ok(())
}

pub(super) fn hold_prompt(
    worker: &mut Worker,
    prompt: &str,
    plain: &[std::ops::Range<usize>],
) -> Result<std::result::Result<(u64, usize), String>> {
    super::send_text_prompt(&mut worker.input, "PROMPT", prompt, plain)?;
    let deadline = Instant::now() + Duration::from_secs(105);
    loop {
        let line = worker
            .lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .context("Basalt tokenizer did not answer")??;
        if let Some(error) = line.strip_prefix("PROMPT ERR ") {
            return Ok(Err(error.to_owned()));
        }
        if let Some(fields) = line.strip_prefix("PROMPT ") {
            let (handle, tokens) = fields
                .split_once(' ')
                .context("Malformed Basalt prompt handle")?;
            return Ok(Ok((handle.parse()?, tokens.parse()?)));
        }
    }
}

pub(super) fn free_prompt(worker: &mut Worker, handle: u64) -> Result<()> {
    writeln!(worker.input, "PFREE {handle}")?;
    worker.input.flush()?;
    Ok(())
}

pub(super) fn send_held_generation(worker: &mut Worker, header: &str, handle: u64) -> Result<()> {
    writeln!(worker.input, "{header} {IMAGE_EMBEDDINGS} #{handle}")?;
    // The worker consumes these commands in order and copies the held IDs during GENI admission.
    free_prompt(worker, handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(width, height)
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    #[test]
    fn large_images_shrink_to_their_token_budget_and_small_ones_pass_through() {
        let small = png(64, 64);
        assert!(matches!(
            fit_image(&small, 100).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        let large = png(4000, 3000);
        let shrunk = fit_image(&large, 1000).unwrap();
        let image = image::load_from_memory(&shrunk).unwrap();
        let tokens = f64::from(image.width()) * f64::from(image.height()) / PIXELS_PER_TOKEN;
        assert!(tokens <= 1000.0);
        assert!((f64::from(image.width()) / f64::from(image.height()) - 4.0 / 3.0).abs() < 0.02);
    }
}
