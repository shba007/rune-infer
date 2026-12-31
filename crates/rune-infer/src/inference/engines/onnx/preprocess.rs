use super::{MATTING_MAX_EDGE, MATTING_MAX_PIXELS, MATTING_SIDE, Profile, SIDE};
use std::error::Error;

type Preprocessed = (Vec<u8>, u32, u32, f32, u32, u32);

pub(crate) fn validate_matting_image(bytes: &[u8]) -> Result<(u32, u32), Box<dyn Error>> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let (w, h) = reader.into_dimensions()?;
    if w == 0
        || h == 0
        || w > MATTING_MAX_EDGE
        || h > MATTING_MAX_EDGE
        || u64::from(w) * u64::from(h) > MATTING_MAX_PIXELS
    {
        return Err("Portrait image exceeds the 8192-pixel edge or 40-million-pixel limit".into());
    }
    Ok((w, h))
}

pub(super) fn decode_matting_image(
    bytes: &[u8],
) -> Result<(image::RgbImage, bool), Box<dyn Error>> {
    use image::ImageDecoder;
    validate_matting_image(bytes)?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MATTING_MAX_EDGE);
    limits.max_image_height = Some(MATTING_MAX_EDGE);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let applied = orientation != image::metadata::Orientation::NoTransforms;
    let mut image = image::DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok((image.to_rgb8(), applied))
}

pub(super) fn matting_tensor(image: &image::RgbImage, profile: Profile) -> Vec<u8> {
    let resized = image::imageops::resize(
        image,
        MATTING_SIDE,
        MATTING_SIDE,
        image::imageops::FilterType::Triangle,
    );
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut input = Vec::with_capacity((MATTING_SIDE * MATTING_SIDE * 3 * 4) as usize);
    for c in 0..3 {
        for pixel in resized.pixels() {
            let unit = f32::from(pixel[c]) / 255.0;
            let value = if profile == Profile::AlphaMatting {
                unit
            } else {
                (unit - mean[c]) / std[c]
            };
            input.extend_from_slice(&value.to_le_bytes());
        }
    }
    input
}

pub(super) fn preprocess(bytes: &[u8], profile: Profile) -> Result<Preprocessed, Box<dyn Error>> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(64 * 1024 * 1024);
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    reader.limits(limits);
    let image = reader.decode()?.to_rgb8();
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    let target_height = profile.height();
    let scale = (SIDE as f32 / w as f32).min(target_height as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, SIDE);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, target_height);
    let left = (SIDE - nw) / 2;
    let top = (target_height - nh) / 2;
    let resized = image::imageops::resize(&image, nw, nh, image::imageops::FilterType::Triangle);
    let mut canvas = image::RgbImage::from_pixel(SIDE, target_height, image::Rgb([114, 114, 114]));
    image::imageops::replace(&mut canvas, &resized, left.into(), top.into());
    let mut input = Vec::with_capacity((SIDE * target_height * 3 * 4) as usize);
    for c in 0..3 {
        for pixel in canvas.pixels() {
            input.extend_from_slice(&(pixel[c] as f32 / 255.0).to_le_bytes());
        }
    }
    Ok((input, w, h, scale, left, top))
}
