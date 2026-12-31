use super::{
    OnnxEngine,
    decode::matte_pixels,
    preprocess::{decode_matting_image, matting_tensor},
};
use crate::{inference::types::MattingVideoFormat, types::VideoMattingResponse};
use base64::Engine as _;
use std::{
    error::Error,
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;
const MAX_OUTPUT_BYTES: usize = 32 * 1024 * 1024;
const MAX_FRAMES: usize = 60;
const MAX_PIXELS: u32 = 1920 * 1080;
const MAX_EDGE: u32 = 1920;
const MAX_FPS: u32 = 30;

struct Scratch(PathBuf);

impl Scratch {
    fn create() -> std::io::Result<Self> {
        let parent = std::env::temp_dir().join("rune_infer");
        fs::create_dir_all(&parent)?;
        let instant = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let dir = parent.join(format!(
            "video_matte_{}_{}",
            std::process::id(),
            instant.as_nanos()
        ));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(mut command: Command, operation: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let output = command.output()?;
    if !output.status.success() {
        return Err(format!(
            "{operation} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(output.stdout)
}

fn input(command: &mut Command, path: &Path, format: MattingVideoFormat) {
    command.args(["-protocol_whitelist", "file", "-f"]);
    match format {
        MattingVideoFormat::Mp4 => {
            command.args(["mov", "-enable_drefs", "0"]);
        }
        MattingVideoFormat::Webm => {
            command.arg("matroska");
        }
    }
    command.arg("-i").arg(path);
}

#[derive(serde::Deserialize)]
struct Probe {
    streams: Vec<Stream>,
}

#[derive(serde::Deserialize)]
struct Stream {
    width: u32,
    height: u32,
    r_frame_rate: String,
    avg_frame_rate: String,
}

fn frame_rate(value: &str) -> Option<(u32, u32)> {
    let (numerator, denominator) = value.split_once('/')?;
    let pair = (numerator.parse().ok()?, denominator.parse().ok()?);
    (pair.0 > 0 && pair.1 > 0).then_some(pair)
}

fn probe(path: &Path, format: MattingVideoFormat) -> Result<(u32, u32), Box<dyn Error>> {
    let scratch = path.parent().ok_or("Video scratch directory is missing")?;
    let mut command = crate::embedding::media_command("ffprobe", scratch)?;
    command.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate",
        "-of",
        "json",
    ]);
    input(&mut command, path, format);
    let metadata: Probe = serde_json::from_slice(&run(command, "Video inspection")?)?;
    let stream = metadata
        .streams
        .first()
        .ok_or("Video has no video stream")?;
    if stream.width == 0
        || stream.height == 0
        || stream.width > MAX_EDGE
        || stream.height > MAX_EDGE
        || stream.width.saturating_mul(stream.height) > MAX_PIXELS
    {
        return Err("Video matting supports up to 1080p".into());
    }
    let (num, den) = frame_rate(&stream.r_frame_rate).ok_or("Video has no supported frame rate")?;
    let average_differs = frame_rate(&stream.avg_frame_rate).is_some_and(|(avg_num, avg_den)| {
        u64::from(avg_num) * u64::from(den) != u64::from(num) * u64::from(avg_den)
    });
    if average_differs || num < den || u64::from(num) > u64::from(MAX_FPS) * u64::from(den) {
        return Err("Video matting requires a constant frame rate between 1 and 30 fps".into());
    }
    Ok((num, den))
}

pub(super) fn execute(
    engine: &OnnxEngine,
    bytes: &[u8],
    format: MattingVideoFormat,
) -> Result<VideoMattingResponse, Box<dyn Error>> {
    render(&engine.id, bytes, format, |rgb| {
        let (values, provider) = engine.infer_preprocessed(&matting_tensor(rgb, engine.profile))?;
        let alpha = matte_pixels(&values, rgb.width(), rgb.height(), engine.profile)?;
        Ok((alpha, provider))
    })
}

fn render(
    model: &str,
    bytes: &[u8],
    format: MattingVideoFormat,
    mut infer_matte: impl FnMut(
        &image::RgbImage,
    ) -> Result<(image::GrayImage, &'static str), Box<dyn Error>>,
) -> Result<VideoMattingResponse, Box<dyn Error>> {
    if bytes.is_empty() || bytes.len() > MAX_INPUT_BYTES {
        return Err("Video matting input must be between 1 byte and 16 MiB".into());
    }
    let scratch = Scratch::create()?;
    let path = scratch.0.join("source");
    fs::write(&path, bytes)?;
    let (fps_num, fps_den) = probe(&path, format)?;

    let mut decode = crate::embedding::media_command("ffmpeg", &scratch.0)?;
    decode
        .args(["-nostdin", "-v", "error", "-xerror", "-max_pixels"])
        .arg(MAX_PIXELS.to_string());
    input(&mut decode, &path, format);
    decode
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-fps_mode",
            "passthrough",
            "-frames:v",
        ])
        .arg((MAX_FRAMES + 1).to_string())
        .args(["-threads", "1", "-pix_fmt", "rgb24"])
        .arg(scratch.0.join("frame_%04d.png"));
    run(decode, "Video decoding")?;
    if scratch
        .0
        .join(format!("frame_{:04}.png", MAX_FRAMES + 1))
        .is_file()
    {
        return Err("Video matting supports up to 60 frames per request".into());
    }

    let mut frame_count = 0;
    let mut provider = "";
    let mut dimensions = None;
    for index in 1..=MAX_FRAMES {
        let frame = scratch.0.join(format!("frame_{index:04}.png"));
        if !frame.is_file() {
            break;
        }
        let (rgb, _) = decode_matting_image(&fs::read(&frame)?)?;
        let (width, height) = rgb.dimensions();
        if dimensions
            .replace((width, height))
            .is_some_and(|previous| previous != (width, height))
        {
            return Err("Video dimensions changed between frames".into());
        }
        let (alpha, current_provider) = infer_matte(&rgb)?;
        if frame_count > 0 && provider != current_provider {
            provider = "mixed";
        } else {
            provider = current_provider;
        }
        let rgba = image::RgbaImage::from_fn(width, height, |x, y| {
            let [r, g, b] = rgb.get_pixel(x, y).0;
            image::Rgba([r, g, b, alpha.get_pixel(x, y).0[0]])
        });
        rgba.save(frame)?;
        frame_count += 1;
    }
    let (width, height) = dimensions.ok_or("Video decoding produced no frames")?;
    let duration = frame_count as f64 * f64::from(fps_den) / f64::from(fps_num);

    let output = scratch.0.join("foreground.webm");
    let mut encode = crate::embedding::media_command("ffmpeg", &scratch.0)?;
    encode
        .args(["-nostdin", "-v", "error", "-xerror", "-framerate"])
        .arg(format!("{fps_num}/{fps_den}"))
        .arg("-i")
        .arg(scratch.0.join("frame_%04d.png"));
    input(&mut encode, &path, format);
    encode
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-map_metadata",
            "-1",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            "-c:a",
            "libopus",
            "-t",
        ])
        .arg(format!("{duration:.9}"))
        .arg(&output);
    run(encode, "Transparent WebM encoding")?;
    let mut encoded = Vec::new();
    fs::File::open(output)?
        .take((MAX_OUTPUT_BYTES + 1) as u64)
        .read_to_end(&mut encoded)?;
    if encoded.is_empty() || encoded.len() > MAX_OUTPUT_BYTES {
        return Err("Transparent WebM is empty or exceeds 32 MiB".into());
    }
    Ok(VideoMattingResponse {
        model: model.into(),
        execution_provider: provider.into(),
        width,
        height,
        frame_count,
        video: format!(
            "data:video/webm;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(encoded)
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires FFmpeg and FFprobe on PATH, with libvpx and libopus enabled"]
    fn preserves_every_video_frame_alpha_and_audio() {
        let scratch = Scratch::create().unwrap();
        let clip = scratch.0.join("input.mp4");
        let mut generate = crate::embedding::media_command("ffmpeg", &scratch.0).unwrap();
        generate
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=3:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
            ])
            .arg(&clip);
        run(generate, "Test clip generation").unwrap();
        let frames = crate::media::extract_video_frames(&clip, (64, 48)).unwrap();
        assert_eq!(frames.len(), 2);
        let mut inference_calls = 0;
        let output = render(
            "test",
            &fs::read(clip).unwrap(),
            MattingVideoFormat::Mp4,
            |rgb| {
                inference_calls += 1;
                Ok((
                    image::GrayImage::from_fn(rgb.width(), rgb.height(), |x, _| {
                        image::Luma([if x < rgb.width() / 2 { 0 } else { 255 }])
                    }),
                    "cpu",
                ))
            },
        )
        .unwrap();
        assert_eq!(inference_calls, 3);
        assert_eq!(output.frame_count, 3);
        assert_eq!((output.width, output.height), (64, 48));
        let path = scratch.0.join("output.webm");
        let encoded = output
            .video
            .strip_prefix("data:video/webm;base64,")
            .unwrap();
        fs::write(
            &path,
            base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .unwrap(),
        )
        .unwrap();

        let mut decode = crate::embedding::media_command("ffmpeg", &scratch.0).unwrap();
        decode
            .args(["-nostdin", "-v", "error", "-c:v", "libvpx-vp9", "-i"])
            .arg(&path)
            .args([
                "-map",
                "0:v:0",
                "-vf",
                "alphaextract",
                "-f",
                "rawvideo",
                "pipe:1",
            ]);
        let alpha = run(decode, "Test alpha decoding").unwrap();
        assert_eq!(alpha.len(), 3 * 64 * 48);
        for frame in alpha.as_chunks::<{ 64 * 48 }>().0 {
            assert!(frame[8] < 16);
            assert!(frame[56] > 239);
        }

        let mut audio = crate::embedding::media_command("ffprobe", &scratch.0).unwrap();
        audio
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=nk=1:nw=1",
            ])
            .arg(path);
        let audio = run(audio, "Test audio inspection").unwrap();
        assert_eq!(String::from_utf8_lossy(&audio).trim(), "opus");
    }
}
