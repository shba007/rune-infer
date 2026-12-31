pub mod detection;
pub mod generation;
pub mod processing;

pub use detection::*;
pub use generation::*;
pub use processing::*;

pub(super) fn parse_generation_dimensions(size: &str) -> Option<(u32, u32)> {
    crate::config::ModelConfig::parse_image_size(size)
}

pub fn resolve_image_dimensions(
    size: Option<&str>,
    aspect_ratio: Option<&str>,
    default_res: Option<&str>,
) -> String {
    if let Some((width, height)) = size.and_then(parse_generation_dimensions) {
        return format!("{width}x{height}");
    }

    if let Some(ar) = aspect_ratio {
        let clean = ar.to_lowercase();
        if clean.contains("16:9") {
            return "1024x576".to_string();
        } else if clean.contains("9:16") {
            return "576x1024".to_string();
        } else if clean.contains("1:1") {
            return "1024x1024".to_string();
        } else if clean.contains("4:3") {
            return "1024x768".to_string();
        } else if clean.contains("3:4") {
            return "768x1024".to_string();
        } else if clean.contains("21:9") {
            return "1280x544".to_string();
        } else if clean.contains("9:21") {
            return "544x1280".to_string();
        }
    }

    if let Some(d) = default_res {
        let clean = d.split('(').next().unwrap_or(d).trim();
        if clean.contains('x') || clean.contains('×') || clean.contains('*') {
            return clean.replace(['×', '*'], "x");
        }
    }

    "1024x1024".to_string()
}

#[cfg(test)]
mod dimension_tests {
    use super::*;

    #[test]
    fn configured_image_size_keeps_explicit_preview_sizes() {
        let entry = serde_json::from_value::<crate::schema::ModelEntry>(serde_json::json!({
            "id": "image-model",
            "name": "Image Model",
            "tasks": ["text-to-image"],
            "engine": ["sd-server"],
            "local": {"path": "weights.gguf"},
            "extra": {"default_image_size": "2048x2048", "max_resolution": "4096×4096 (Native DiT)"}
        }))
        .unwrap();
        let model = crate::config::ModelConfig::try_from(entry).unwrap();
        let (width, height) = model.default_image_size.unwrap();
        let default_size = format!("{width}x{height}");
        assert_eq!(
            resolve_image_dimensions(None, None, Some(&default_size)),
            "2048x2048"
        );
        assert_eq!(
            resolve_image_dimensions(Some("1024x1024"), None, Some(&default_size)),
            "1024x1024"
        );
    }

    #[test]
    fn generation_dimensions_accept_hd_and_reject_unsafe_values() {
        for (value, expected) in [
            ("1080x1080", "1080x1080"),
            ("720x720", "720x720"),
            ("1280x720", "1280x720"),
            ("1920×1080", "1920x1080"),
            (" 1024 * 1024 ", "1024x1024"),
            ("256x256", "256x256"),
            ("4096x4096", "4096x4096"),
        ] {
            assert!(parse_generation_dimensions(value).is_some(), "{value}");
            assert_eq!(
                resolve_image_dimensions(Some(value), Some("16:9"), None),
                expected
            );
        }
        for value in [
            "",
            "auto",
            "0x1080",
            "-1x720",
            "32x32",
            "4097x720",
            "999999999999999x720",
            "720x720x720",
            "720.5x720",
            "+720x720",
            "x720",
        ] {
            assert!(parse_generation_dimensions(value).is_none(), "{value}");
        }
        assert_eq!(
            resolve_image_dimensions(None, Some("16:9"), None),
            "1024x576"
        );
        assert_eq!(
            resolve_image_dimensions(None, None, Some("1024x1024")),
            "1024x1024"
        );
    }
}
