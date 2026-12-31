use super::{decode::*, preprocess::*, *};

#[test]
fn alpha_matting_uses_unit_rgb_and_preserves_alpha_without_sigmoid() {
    let image = image::RgbImage::from_pixel(1, 1, image::Rgb([255, 128, 0]));
    let tensor = matting_tensor(&image, Profile::AlphaMatting);
    let plane = MATTING_SIDE as usize * MATTING_SIDE as usize;
    let sample = |channel| {
        let index = channel * plane * size_of::<f32>();
        f32::from_le_bytes(tensor[index..index + size_of::<f32>()].try_into().unwrap())
    };
    assert_eq!([sample(0), sample(1), sample(2)], [1.0, 128.0 / 255.0, 0.0]);
    let transparent = matte_pixels(&vec![0.0; plane], 8, 8, Profile::AlphaMatting).unwrap();
    assert!(transparent.pixels().all(|pixel| pixel.0 == [0]));
    let foreground = matte_pixels(&vec![0.75; plane], 8, 8, Profile::AlphaMatting).unwrap();
    assert!(foreground.pixels().all(|pixel| pixel.0 == [191]));
}

#[test]
fn portrait_matte_is_soft_and_matches_source_dimensions() {
    use base64::Engine as _;
    let mut values = vec![-4.0; (MATTING_SIDE * MATTING_SIDE) as usize];
    for y in 0..MATTING_SIDE as usize {
        for x in MATTING_SIDE as usize / 2..MATTING_SIDE as usize {
            values[y * MATTING_SIDE as usize + x] = 1.0;
        }
    }
    let uri = encode_matte(matte_pixels(&values, 400, 300, Profile::Matting).unwrap()).unwrap();
    let png = base64::engine::general_purpose::STANDARD
        .decode(uri.strip_prefix("data:image/png;base64,").unwrap())
        .unwrap();
    let image = image::load_from_memory(&png).unwrap().to_luma8();
    assert_eq!(image.dimensions(), (400, 300));
    assert!((1..128).contains(&image.get_pixel(10, 150)[0]));
    assert!((128..255).contains(&image.get_pixel(390, 150)[0]));
    values[0] = f32::NAN;
    assert!(matte_pixels(&values, 400, 300, Profile::Matting).is_err());
}

#[test]
fn portrait_preprocessing_keeps_original_dimensions_and_rejects_invalid_images() {
    let image = image::RgbImage::from_pixel(120, 80, image::Rgb([128, 128, 128]));
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let (image, applied) = decode_matting_image(png.get_ref()).unwrap();
    let (width, height) = image.dimensions();
    let tensor = matting_tensor(&image, Profile::Matting);
    assert_eq!((width, height), (120, 80));
    assert!(!applied);
    assert_eq!(tensor.len(), (MATTING_SIDE * MATTING_SIDE * 3 * 4) as usize);
    assert!(decode_matting_image(b"invalid image").is_err());
}

#[test]
fn portrait_preprocessing_applies_exif_orientation() {
    let image = image::RgbImage::from_pixel(120, 80, image::Rgb([128, 128, 128]));
    let mut jpeg = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .unwrap();
    let payload: &[u8] =
        b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
    let mut oriented = vec![0xff, 0xd8, 0xff, 0xe1];
    oriented.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    oriented.extend_from_slice(payload);
    oriented.extend_from_slice(&jpeg.get_ref()[2..]);
    let (image, applied) = decode_matting_image(&oriented).unwrap();
    let (width, height) = image.dimensions();
    assert_eq!((width, height), (80, 120));
    assert!(applied);
}

#[test]
fn semantic_map_removes_padding_and_preserves_class_ids() {
    use base64::Engine as _;
    let mut values = vec![0.0; 640 * 640];
    for y in 160..480 {
        for x in 0..640 {
            values[y * 640 + x] = if x < 320 { 12.0 } else { 2.0 };
        }
    }
    let (uri, classes) = decode_semantic(&values, (4, 2, 160.0, 0, 160)).unwrap();
    assert_eq!(
        classes.iter().map(|c| c.id).collect::<Vec<_>>(),
        vec![2, 12]
    );
    assert_eq!(classes[1].label, "person");
    let png = base64::engine::general_purpose::STANDARD
        .decode(uri.strip_prefix("data:image/png;base64,").unwrap())
        .unwrap();
    let map = image::load_from_memory(&png).unwrap().to_luma8();
    assert_eq!(map.dimensions(), (4, 2));
    assert_eq!(map.get_pixel(0, 0).0[0], 12);
    assert_eq!(map.get_pixel(3, 1).0[0], 2);
    values[0] = 150.0;
    assert!(decode_semantic(&values, (4, 2, 160.0, 0, 160)).is_err());
}

#[test]
fn oriented_boxes_use_rotated_overlap_and_map_letterboxing() {
    let a = oriented_corners(0.0, 0.0, 4.0, 2.0, 0.0);
    let b = oriented_corners(0.0, 0.0, 4.0, 2.0, std::f64::consts::FRAC_PI_2);
    assert!((oriented_iou(&a, &a) - 1.0).abs() < 1e-10);
    assert!((oriented_iou(&a, &b) - 1.0 / 3.0).abs() < 1e-10);
    assert_eq!(
        oriented_iou(&a, &oriented_corners(10.0, 0.0, 4.0, 2.0, 0.0)),
        0.0
    );
    let mut values = vec![0.0; 20 * POSE_ANCHORS];
    for (anchor, class, score) in [(0, 1, 0.9), (1, 1, 0.8), (2, 0, 0.7)] {
        for (channel, value) in [
            (0, 320.0),
            (1, 320.0),
            (2, 160.0),
            (3, 80.0),
            (4 + class, score),
        ] {
            values[channel * POSE_ANCHORS + anchor] = value;
        }
    }
    let data = decode_oriented(&values, (640, 320, 1.0, 0, 160), 0.25, 0.45).unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0].label, "ship");
    assert_eq!(data[1].label, "plane");
    assert_eq!(
        data[0].oriented_box.as_ref().unwrap().corners_pixels[0],
        [240.0, 120.0]
    );
    assert_eq!(data[0].bbox_pixels.x_min, 240);
    assert!(decode_oriented(&values[..100], (640, 320, 1.0, 0, 160), 0.25, 0.45).is_err());
}

#[test]
fn segmentation_decodes_class_masks_and_suppresses_duplicates() {
    use base64::Engine as _;
    let mut values = vec![0.0; Profile::Segmentation.output_len()];
    for anchor in 0..2 {
        for (channel, value) in [
            (0, 320.0),
            (1, 240.0),
            (2, 160.0),
            (3, 160.0),
            (4, 0.9),
            (84, 1.0),
        ] {
            values[channel * POSE_ANCHORS + anchor] = value;
        }
    }
    values[116 * POSE_ANCHORS..116 * POSE_ANCHORS + 120 * 160].fill(1.0);
    let result = decode_segmentation(&values, (640, 480, 1.0, 0, 0), 0.25, 0.45, true).unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].label, "person");
    let data = result[0]
        .mask
        .as_ref()
        .unwrap()
        .strip_prefix("data:image/png;base64,")
        .unwrap();
    let png = base64::engine::general_purpose::STANDARD
        .decode(data)
        .unwrap();
    let mask = image::load_from_memory(&png).unwrap().to_luma8();
    assert_eq!(mask.dimensions(), (640, 480));
    assert_eq!(mask.get_pixel(320, 240).0[0], 255);
    assert_eq!(mask.get_pixel(0, 0).0[0], 0);
    assert!(decode_segmentation(&values[..100], (640, 480, 1.0, 0, 0), 0.25, 0.45, true).is_err());
}

#[test]
fn letterbox_preserves_aspect_ratio_and_rgb_channels() {
    let image = image::RgbImage::from_pixel(4, 2, image::Rgb([255, 0, 0]));
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut encoded, image::ImageFormat::Png)
        .unwrap();
    let (input, width, height, scale, left, top) =
        preprocess(encoded.get_ref(), Profile::Detection).unwrap();
    assert_eq!((width, height, left, top), (4, 2, 0, 160));
    assert_eq!(scale, 160.0);
    let pixel = |channel: usize, x: usize, y: usize| {
        let offset = (channel * 640 * 640 + y * 640 + x) * 4;
        f32::from_le_bytes(input[offset..offset + 4].try_into().unwrap())
    };
    assert!((pixel(0, 0, 0) - 114.0 / 255.0).abs() < 0.00001);
    assert_eq!(pixel(0, 100, 200), 1.0);
    assert_eq!(pixel(1, 100, 200), 0.0);
    assert_eq!(pixel(2, 100, 200), 0.0);
    let (pose_input, _, _, pose_scale, pose_left, pose_top) =
        preprocess(encoded.get_ref(), Profile::Pose).unwrap();
    assert_eq!(pose_input.len(), (3 * 640 * 480 * 4) as usize);
    assert_eq!((pose_scale, pose_left, pose_top), (160.0, 0, 80));
}

#[test]
fn rejects_detection_options_not_supported_by_export() {
    let mut task = InferenceTaskRequest::DetectObjects {
        model: None,
        image_bytes: vec![],
        face_box: None,
        body_box: None,
        prompt: None,
        categories: None,
        confidence_threshold: Some(0.25),
        iou_threshold: None,
        features: vec!["boxes".into()],
    };
    assert!(validate_task(&task, false).is_ok());
    if let InferenceTaskRequest::DetectObjects { features, .. } = &mut task {
        features.push("masks".into());
    }
    assert!(validate_task(&task, false).is_err());
}

#[test]
fn pose_decoding_suppresses_overlapping_people_and_maps_keypoints() {
    let mut values = vec![0.0; POSE_CHANNELS * POSE_ANCHORS];
    for (anchor, cx, score) in [(0, 200.0, 0.9), (1, 202.0, 0.8), (2, 500.0, 0.7)] {
        for (channel, value) in [(0, cx), (1, 200.0), (2, 100.0), (3, 120.0), (4, score)] {
            values[channel * POSE_ANCHORS + anchor] = value;
        }
        for point in 0..17 {
            values[(5 + point * 3) * POSE_ANCHORS + anchor] = 128.0;
            values[(6 + point * 3) * POSE_ANCHORS + anchor] = 240.0;
            values[(7 + point * 3) * POSE_ANCHORS + anchor] = 0.75;
        }
    }
    let result = decode_pose(&values, (640, 480, 1.0, 0, 0), 0.25, 0.45, true).unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].label, "person");
    assert_eq!(result[0].bbox_pixels.x_min, 150);
    let points = result[0].pose.as_ref().unwrap();
    assert_eq!(points.len(), 17);
    assert_eq!(points[0].name, "nose");
    assert!((points[0].x - 0.2).abs() < 0.00001);
    assert_eq!(points[0].y, 0.5);
    assert_eq!(points[0].confidence, 0.75);
    assert_eq!(points[16].name, "right_ankle");
    assert!(decode_pose(&values[..100], (640, 480, 1.0, 0, 0), 0.25, 0.45, true).is_err());
    values[7 * POSE_ANCHORS] = 2.0;
    assert!(decode_pose(&values, (640, 480, 1.0, 0, 0), 0.25, 0.45, true).is_err());
}

#[test]
fn pose_options_are_distinct_from_detection_options() {
    let task = InferenceTaskRequest::DetectObjects {
        model: None,
        image_bytes: vec![],
        face_box: None,
        body_box: None,
        prompt: None,
        categories: None,
        confidence_threshold: Some(0.25),
        iou_threshold: Some(0.45),
        features: vec!["boxes".into(), "keypoints".into()],
    };
    assert!(validate_task(&task, true).is_ok());
    assert!(validate_task(&task, false).is_err());
}

#[test]
fn detections_remove_letterbox_padding_and_validate_output() {
    let values = [
        160.0, 240.0, 480.0, 400.0, 0.9, 0.0, 0.0, 0.0, 1.0, 1.0, 0.1, 0.0,
    ];
    let data = decode_detections(&values, 4, 2, 160.0, 0, 160, 0.25).unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0].label, "person");
    assert_eq!(
        (
            data[0].box_.x,
            data[0].box_.y,
            data[0].box_.width,
            data[0].box_.height
        ),
        (0.5, 0.5, 0.5, 0.5)
    );
    assert_eq!(
        (
            data[0].bbox_pixels.x_min,
            data[0].bbox_pixels.y_min,
            data[0].bbox_pixels.x_max,
            data[0].bbox_pixels.y_max
        ),
        (1, 1, 3, 2)
    );
    assert!(decode_detections(&[0.0; 5], 4, 2, 160.0, 0, 160, 0.25).is_err());
    assert!(
        decode_detections(&[0.0, 0.0, 1.0, 1.0, 0.9, 80.0], 4, 2, 160.0, 0, 160, 0.25).is_err()
    );
    assert!(
        decode_detections(
            &[0.0, 0.0, 1.0, 1.0, f32::NAN, 0.0],
            4,
            2,
            160.0,
            0,
            160,
            0.25
        )
        .is_err()
    );
}
