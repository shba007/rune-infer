use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use crate::api::AppState;
use crate::inference::types::{InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{ApiError, ErrorResponse, VideoGenerationRequest};

const MAX_PICTURE_EDGE: u32 = 8192;

fn invalid(message: impl Into<String>, param: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(ErrorResponse {
            error: ApiError::new(message)
                .with_type("invalid_request_error")
                .with_param(param)
                .with_code("invalid_parameter_value"),
        }),
    )
        .into_response()
}

/// Reads a picture the right way up, with bounded memory.
fn load_picture(source: &str, param: &str) -> Result<image::DynamicImage, Box<ErrorResponse>> {
    use image::ImageDecoder;
    let fail = |message: String, code: &str| {
        Box::new(ErrorResponse {
            error: ApiError::new(message)
                .with_type("invalid_request_error")
                .with_param(param)
                .with_code(code),
        })
    };
    let bytes = crate::media::image_source_bytes(source.trim()).map_err(|mut failure| {
        if failure.error.code.as_deref() == Some("invalid_image_format") {
            failure.error.message = format!("'{param}' must be a base64 image data URI or a URL");
        }
        failure.error.param = Some(param.into());
        Box::new(failure)
    })?;
    let decode = || -> Result<image::DynamicImage, image::ImageError> {
        let mut reader =
            image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_PICTURE_EDGE);
        limits.max_image_height = Some(MAX_PICTURE_EDGE);
        limits.max_alloc = Some(256 * 1024 * 1024);
        reader.limits(limits);
        let mut decoder = reader.into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut picture = image::DynamicImage::from_decoder(decoder)?;
        picture.apply_orientation(orientation);
        Ok(picture)
    };
    decode().map_err(|error| {
        fail(
            format!(
                "'{param}' must be a readable PNG, JPEG or WebP up to {MAX_PICTURE_EDGE} pixels per side: {error}"
            ),
            "invalid_image",
        )
    })
}

/// The model's usual number of pixels in the shape of the picture.
fn size_for_picture(usual: (u32, u32), picture: (u32, u32)) -> (u32, u32) {
    let area = f64::from(usual.0) * f64::from(usual.1);
    let ratio = f64::from(picture.0) / f64::from(picture.1);
    let edge = |pixels: f64| ((pixels / 32.0).round() * 32.0).clamp(64.0, 4096.0) as u32;
    (edge((area * ratio).sqrt()), edge((area / ratio).sqrt()))
}

/// Fills the video frame and crops the overhang, because the engine would stretch the picture.
fn fit_picture(
    picture: &image::DynamicImage,
    (width, height): (u32, u32),
) -> Result<Vec<u8>, image::ImageError> {
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(picture.to_rgb8())
        .resize_to_fill(width, height, image::imageops::FilterType::Lanczos3)
        .write_to(&mut png, image::ImageFormat::Png)?;
    Ok(png.into_inner())
}

fn server_error(message: String) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorResponse {
            error: ApiError::new(message).with_type("server_error"),
        }),
    )
        .into_response()
}

#[axum::debug_handler]
pub async fn video_generation_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<VideoGenerationRequest>,
) -> Response {
    if request.prompt.trim().is_empty() {
        return invalid(
            "'prompt' is a required string field for video generation.",
            "prompt",
        );
    }
    if let Some(size) = &request.size
        && super::images::parse_generation_dimensions(size).is_none()
    {
        return invalid("'size' must be WIDTHxHEIGHT from 64 to 4096 pixels", "size");
    }
    if request
        .frames
        .is_some_and(|frames| !(1..=257).contains(&frames))
    {
        return invalid("'frames' must be between 1 and 257", "frames");
    }
    if request.fps.is_some_and(|fps| !(1..=60).contains(&fps)) {
        return invalid("'fps' must be between 1 and 60", "fps");
    }
    if request
        .output_format
        .as_deref()
        .is_some_and(|format| !matches!(format, "webm" | "webp" | "avi"))
    {
        return invalid("'output_format' must be webm, webp or avi", "output_format");
    }

    if request.end_image.is_some() && request.image.is_none() {
        return invalid("'end_image' needs 'image' as the first frame", "image");
    }

    let model_id = match &request.model {
        Some(model) if !model.trim().is_empty() => model.clone(),
        _ => match state
            .config()
            .models
            .iter()
            .find(|model| model.modality == crate::config::Modality::VideoGeneration)
        {
            Some(model) => model.id.clone(),
            None => {
                return invalid(
                    "No video generation model specified and none found in config",
                    "model",
                );
            }
        },
    };

    let sources = (request.image.clone(), request.end_image.clone());
    let pictures = tokio::task::spawn_blocking(move || {
        let load = |source: Option<String>, param: &str| {
            source
                .map(|source| load_picture(&source, param))
                .transpose()
        };
        Ok::<_, Box<ErrorResponse>>((load(sources.0, "image")?, load(sources.1, "end_image")?))
    })
    .await;
    let (first, last) = match pictures {
        Ok(Ok(pictures)) => pictures,
        Ok(Err(failure)) => return (StatusCode::BAD_REQUEST, Json(*failure)).into_response(),
        Err(error) => return server_error(error.to_string()),
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &model_id) {
        Ok(gate) => gate,
        Err(response) => return response,
    };

    let mut size = request.size.clone().or_else(|| {
        gate.model_config
            .max_resolution
            .as_deref()
            .map(|value| value.split('(').next().unwrap_or(value).trim().to_string())
    });
    let (mut image, mut end_image) = (None, None);
    if let Some(first) = first {
        let usual = size
            .as_deref()
            .and_then(super::images::parse_generation_dimensions)
            .unwrap_or(crate::inference::engines::sd_server::video::DEFAULT_SIZE);
        let frame = if request.size.is_some() {
            usual
        } else {
            size_for_picture(usual, (first.width(), first.height()))
        };
        size = Some(format!("{}x{}", frame.0, frame.1));
        let fitted = tokio::task::spawn_blocking(move || {
            Ok::<_, image::ImageError>((
                fit_picture(&first, frame)?,
                last.map(|last| fit_picture(&last, frame)).transpose()?,
            ))
        })
        .await;
        match fitted {
            Ok(Ok(frames)) => (image, end_image) = (Some(frames.0), frames.1),
            Ok(Err(error)) => return server_error(error.to_string()),
            Err(error) => return server_error(error.to_string()),
        }
    }

    let task = InferenceTaskRequest::VideoGeneration {
        prompt: request.prompt.clone(),
        image,
        end_image,
        negative_prompt: request.negative_prompt.clone(),
        size,
        frames: request.frames,
        fps: request.fps,
        steps: request.steps.or(gate.model_config.default_steps),
        cfg_scale: request.cfg_scale.or(gate.model_config.default_cfg_scale),
        seed: request.seed,
        sample_method: request
            .sample_method
            .clone()
            .or_else(|| gate.model_config.default_sample_method.clone()),
        output_format: request.output_format.clone(),
    };

    let output = match gate.run_task(&state, task).await {
        Ok(output) => output,
        Err(response) => return response,
    };

    match output.response {
        InferenceTaskResponse::Video(video) => {
            gate.attach_headers(&state, Json(video).into_response())
        }
        InferenceTaskResponse::Error(message) => gate.attach_headers(&state, server_error(message)),
        _ => gate.attach_headers(&state, server_error("Unexpected response type".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn data_uri(picture: &image::DynamicImage) -> String {
        let mut png = std::io::Cursor::new(Vec::new());
        picture.write_to(&mut png, image::ImageFormat::Png).unwrap();
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        )
    }

    #[test]
    fn the_video_takes_the_shape_of_the_picture() {
        assert_eq!(size_for_picture((832, 480), (1920, 1080)), (832, 480));
        assert_eq!(size_for_picture((832, 480), (1080, 1920)), (480, 832));
        assert_eq!(size_for_picture((832, 480), (500, 500)), (640, 640));
        assert_eq!(size_for_picture((832, 480), (8000, 1)), (4096, 64));
    }

    #[test]
    fn a_picture_is_cropped_and_never_stretched() {
        // Red, green and blue thirds: a centered square crop keeps mostly green.
        let wide = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(300, 100, |x, _| {
            let mut pixel = [0; 3];
            pixel[(x / 100) as usize] = 255;
            image::Rgb(pixel)
        }));
        let loaded = load_picture(&data_uri(&wide), "image").unwrap();
        let fitted = image::load_from_memory(&fit_picture(&loaded, (64, 64)).unwrap())
            .unwrap()
            .to_rgb8();
        assert_eq!(fitted.dimensions(), (64, 64));
        for x in [8, 32, 56] {
            assert!(fitted.get_pixel(x, 32)[1] > 200, "column {x}");
        }
    }

    #[test]
    fn a_bad_picture_names_its_field() {
        for source in ["data:text/plain;base64,AAAA", "data:image/png;base64,AAAA"] {
            let failure = load_picture(source, "end_image").unwrap_err();
            assert_eq!(failure.error.param.as_deref(), Some("end_image"));
            assert!(failure.error.message.contains("'end_image'"));
        }
    }
}
