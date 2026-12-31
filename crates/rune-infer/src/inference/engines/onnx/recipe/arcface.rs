use crate::types::FaceLandmarks;
use image::{Rgb, RgbImage};
use std::error::Error;

pub(super) const SIZE: u32 = 112;

const ARCFACE_DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

pub(super) fn align(
    image: &RgbImage,
    normalized: &FaceLandmarks,
) -> Result<RgbImage, Box<dyn Error>> {
    let (width, height) = image.dimensions();
    if width < 2 || height < 2 {
        return Err("Face alignment requires an image at least two pixels wide and high".into());
    }
    if normalized
        .iter()
        .flatten()
        .any(|coordinate| !(0.0..=1.0).contains(coordinate))
    {
        return Err("Face landmarks must be normalized to the image".into());
    }
    let source = normalized.map(|[x, y]| [x * width as f32, y * height as f32]);
    warp_affine(image, estimate_similarity_transform(&source)?)
}

fn estimate_similarity_transform(src: &FaceLandmarks) -> Result<[f32; 6], Box<dyn Error>> {
    let dst = &ARCFACE_DST;
    let mut src_mean = [0.0f32; 2];
    let mut dst_mean = [0.0f32; 2];
    for i in 0..5 {
        src_mean[0] += src[i][0] / 5.0;
        src_mean[1] += src[i][1] / 5.0;
        dst_mean[0] += dst[i][0] / 5.0;
        dst_mean[1] += dst[i][1] / 5.0;
    }

    let mut src_demean = [[0.0f32; 2]; 5];
    let mut dst_demean = [[0.0f32; 2]; 5];
    for i in 0..5 {
        src_demean[i][0] = src[i][0] - src_mean[0];
        src_demean[i][1] = src[i][1] - src_mean[1];
        dst_demean[i][0] = dst[i][0] - dst_mean[0];
        dst_demean[i][1] = dst[i][1] - dst_mean[1];
    }

    let mut src_var = 0.0f32;
    for [x, y] in src_demean {
        src_var += x * x + y * y;
    }
    src_var /= 5.0;
    if src_var < 1e-7 {
        return Err("Face landmarks do not describe a usable face".into());
    }

    let mut s00 = 0.0f32;
    let mut s01 = 0.0f32;
    let mut s10 = 0.0f32;
    let mut s11 = 0.0f32;
    for i in 0..5 {
        s00 += dst_demean[i][0] * src_demean[i][0];
        s01 += dst_demean[i][0] * src_demean[i][1];
        s10 += dst_demean[i][1] * src_demean[i][0];
        s11 += dst_demean[i][1] * src_demean[i][1];
    }
    s00 /= 5.0;
    s01 /= 5.0;
    s10 /= 5.0;
    s11 /= 5.0;

    let a = (s00 + s11) / src_var;
    let b = (s10 - s01) / src_var;

    let tx = dst_mean[0] - (a * src_mean[0] - b * src_mean[1]);
    let ty = dst_mean[1] - (b * src_mean[0] + a * src_mean[1]);

    Ok([a, -b, tx, b, a, ty])
}

fn warp_affine(rgb: &RgbImage, m: [f32; 6]) -> Result<RgbImage, Box<dyn Error>> {
    let (w, h) = rgb.dimensions();
    let mut out = RgbImage::new(SIZE, SIZE);

    let (a, c, tx) = (m[0], m[1], m[2]);
    let (b, d, ty) = (m[3], m[4], m[5]);
    let det = a * d - b * c;
    if det.abs() < 1e-7 {
        return Err("Face landmarks yield a singular alignment".into());
    }

    let inv_a = d / det;
    let inv_c = -c / det;
    let inv_b = -b / det;
    let inv_d = a / det;

    for y_dst in 0..SIZE {
        for x_dst in 0..SIZE {
            let x_shift = x_dst as f32 - tx;
            let y_shift = y_dst as f32 - ty;

            let src_x = inv_a * x_shift + inv_c * y_shift;
            let src_y = inv_b * x_shift + inv_d * y_shift;

            if src_x >= 0.0 && src_x < (w - 1) as f32 && src_y >= 0.0 && src_y < (h - 1) as f32 {
                let x0 = src_x.floor() as u32;
                let y0 = src_y.floor() as u32;
                let x1 = x0 + 1;
                let y1 = y0 + 1;

                let dx = src_x - x0 as f32;
                let dy = src_y - y0 as f32;

                let p00 = rgb.get_pixel(x0, y0);
                let p10 = rgb.get_pixel(x1, y0);
                let p01 = rgb.get_pixel(x0, y1);
                let p11 = rgb.get_pixel(x1, y1);

                let mut col = [0u8; 3];
                for ch in 0..3 {
                    let top = p00[ch] as f32 * (1.0 - dx) + p10[ch] as f32 * dx;
                    let bot = p01[ch] as f32 * (1.0 - dx) + p11[ch] as f32 * dx;
                    col[ch] = (top * (1.0 - dy) + bot * dy).clamp(0.0, 255.0) as u8;
                }
                out.put_pixel(x_dst, y_dst, Rgb(col));
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_landmarks_preserve_center_and_reject_degenerate_points() {
        let rgb = RgbImage::from_pixel(SIZE, SIZE, Rgb([40, 90, 170]));
        let points = ARCFACE_DST.map(|[x, y]| [x / SIZE as f32, y / SIZE as f32]);
        let aligned = align(&rgb, &points).unwrap();
        assert_eq!(aligned.dimensions(), (SIZE, SIZE));
        assert_eq!(aligned.get_pixel(56, 56), rgb.get_pixel(56, 56));
        assert!(align(&rgb, &[[0.5, 0.5]; 5]).is_err());
    }
}
