use super::SdServerEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{Usage, VideoData, VideoGenerationResponse};
use base64::Engine as _;
use std::error::Error;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub(crate) const DEFAULT_SIZE: (u32, u32) = (832, 480);
const DEFAULT_FRAMES: u32 = 33;
const DEFAULT_FPS: u32 = 24;
const DEFAULT_FORMAT: &str = "webm";
/// Every sd-server build writes AVI; WebM needs an optional library.
const FALLBACK_FORMAT: &str = "avi";
const JOB_DEADLINE: Duration = Duration::from_secs(60 * 60);

fn parse_size(size: Option<&str>) -> (u32, u32) {
    size.and_then(|value| {
        let (w, h) = value.split_once(['x', 'X', '×', '*'])?;
        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
    })
    .unwrap_or(DEFAULT_SIZE)
}

/// Another format may be tried only when the caller left the choice to us.
fn should_fall_back(requested: Option<&str>, tried: &str, rejection: &str) -> bool {
    requested.is_none() && tried != FALLBACK_FORMAT && rejection.contains("invalid output_format")
}

impl SdServerEngine {
    pub(super) fn execute_video(
        &self,
        task: &InferenceTaskRequest,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        let InferenceTaskRequest::VideoGeneration {
            prompt,
            image,
            end_image,
            negative_prompt,
            size,
            frames,
            fps,
            steps,
            cfg_scale,
            seed,
            sample_method,
            output_format,
        } = task
        else {
            return Err("Not a video generation task".into());
        };
        let (width, height) = parse_size(size.as_deref());
        let frames = frames.unwrap_or(DEFAULT_FRAMES);
        let fps = fps.unwrap_or(DEFAULT_FPS);
        let mut format = output_format.as_deref().unwrap_or(DEFAULT_FORMAT);
        let steps = steps.unwrap_or(self.default_steps);
        let cfg = cfg_scale.unwrap_or(self.default_cfg);

        let mut body = serde_json::json!({
            "prompt": prompt.trim(),
            "width": width,
            "height": height,
            "video_frames": frames,
            "fps": fps,
            "output_format": format,
            "sample_params": super::native_sampling_args(steps, cfg, sample_method.as_deref()),
        });
        if let Some(seed) = seed.filter(|seed| *seed >= 0) {
            body["seed"] = serde_json::json!(seed);
        }
        if let Some(negative) = negative_prompt.as_deref().map(str::trim)
            && !negative.is_empty()
        {
            body["negative_prompt"] = serde_json::json!(negative);
        }
        for (field, picture) in [("init_image", image), ("end_image", end_image)] {
            if let Some(bytes) = picture {
                body[field] = base64::engine::general_purpose::STANDARD
                    .encode(bytes)
                    .into();
            }
        }

        tracing::info!(
            "[SdServerEngine] Generating video ({width}x{height} | {frames} frames @ {fps} fps | {steps} steps | CFG {cfg:.1})..."
        );
        let base = format!("http://127.0.0.1:{}", self.port);
        let job: serde_json::Value = loop {
            let submit = self
                .client
                .post(format!("{base}/sdcpp/v1/vid_gen"))
                .json(&body)
                .send()?;
            if submit.status().is_success() {
                break submit.json()?;
            }
            let text = submit.text().unwrap_or_default();
            if !should_fall_back(output_format.as_deref(), format, &text) {
                return Err(format!("sd-server rejected the video request: {text}").into());
            }
            format = FALLBACK_FORMAT;
            body["output_format"] = serde_json::json!(format);
        };
        if let Some(id) = job["id"].as_str() {
            *self.active_job_id.lock().unwrap() = Some(id.to_string());
        }
        struct JobGuard<'a>(&'a Mutex<Option<String>>);
        impl Drop for JobGuard<'_> {
            fn drop(&mut self) {
                *self.0.lock().unwrap() = None;
            }
        }
        let _job_guard = JobGuard(&self.active_job_id);
        let poll_url = job["poll_url"]
            .as_str()
            .map(|path| format!("{base}{path}"))
            .or_else(|| {
                job["id"]
                    .as_str()
                    .map(|id| format!("{base}/sdcpp/v1/jobs/{id}"))
            })
            .ok_or("sd-server did not return a job to poll")?;

        let started = Instant::now();
        let result = loop {
            if started.elapsed() > JOB_DEADLINE {
                return Err("Timed out waiting for the video job".into());
            }
            std::thread::sleep(Duration::from_secs(2));
            let response = self.client.get(&poll_url).send()?;
            if !response.status().is_success() {
                let text = response.text().unwrap_or_default();
                return Err(format!("sd-server job poll failed: {text}").into());
            }
            let state: serde_json::Value = response.json()?;
            match state["status"].as_str() {
                Some("completed") => break state["result"].clone(),
                Some("failed") | Some("cancelled") => {
                    let message = state["error"]["message"]
                        .as_str()
                        .unwrap_or("video generation failed");
                    return Err(format!("sd-server video job failed: {message}").into());
                }
                _ => {}
            }
        };

        let b64_json = result["b64_json"]
            .as_str()
            .ok_or("sd-server returned no video data")?
            .to_string();
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Video(VideoGenerationResponse {
                created,
                data: vec![VideoData {
                    b64_json,
                    mime_type: result["mime_type"].as_str().unwrap_or("video/webm").into(),
                    output_format: result["output_format"].as_str().unwrap_or(format).into(),
                    fps: result["fps"].as_u64().map_or(fps, |v| v as u32),
                    frame_count: result["frame_count"].as_u64().map_or(frames, |v| v as u32),
                }],
            }),
            usage: Usage::new(prompt.len() as u32 / 4, 1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_unspecified_format_falls_back_and_only_once() {
        let rejection = r#"{"error":"invalid output_format, must be one of [avi, avi_raw]"}"#;
        assert!(should_fall_back(None, DEFAULT_FORMAT, rejection));
        assert!(!should_fall_back(Some("webm"), "webm", rejection));
        assert!(!should_fall_back(None, FALLBACK_FORMAT, rejection));
        assert!(!should_fall_back(None, DEFAULT_FORMAT, "out of memory"));
    }

    #[test]
    fn size_parsing_falls_back_to_the_default() {
        assert_eq!(parse_size(Some("704x1280")), (704, 1280));
        assert_eq!(parse_size(Some("bad")), DEFAULT_SIZE);
        assert_eq!(parse_size(None), DEFAULT_SIZE);
    }
}
