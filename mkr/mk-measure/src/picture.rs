//! A picture under the pen: stills laid on a sheet, boxes, labels, and the file it ends in.

use std::path::Path;

use anyhow::{Context, Result};
use image::ExtendedColorType::Rgb8;
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use mk_base::text::draw::Type;

use crate::usage;

pub const YELLOW: [u8; 3] = [255, 255, 0];
pub const WHITE: [u8; 3] = [255; 3];

/// RGB, row after row.
pub struct Picture {
    pub w: usize,
    pub h: usize,
    px: Vec<u8>,
}

impl Picture {
    pub fn new(w: usize, h: usize) -> Picture {
        Picture { w, h, px: vec![0; w * h * 3] }
    }

    /// Lays `rgb`, `w` pixels wide, down with its top left at (x, y).
    pub fn paste(&mut self, rgb: &[u8], w: usize, [x, y]: [usize; 2]) {
        for (k, row) in rgb.chunks_exact(w * 3).enumerate() {
            self.px[((y + k) * self.w + x) * 3..][..w * 3].copy_from_slice(row);
        }
    }

    /// The box from (x0, y0) up to (x1, y1) with this much of a colour laid over it.
    pub fn tint(&mut self, [x0, y0, x1, y1]: [usize; 4], colour: [u8; 3], share: f64) {
        for y in y0..y1.min(self.h) {
            for p in self.px[(y * self.w + x0) * 3..(y * self.w + x1.min(self.w)) * 3].as_chunks_mut::<3>().0 {
                for (v, c) in p.iter_mut().zip(colour) {
                    *v = (*v as f64 + (c as f64 - *v as f64) * share).round() as u8;
                }
            }
        }
    }

    /// The edge of a box, two pixels wide.
    pub fn frame(&mut self, [x0, y0, x1, y1]: [usize; 4], colour: [u8; 3]) {
        for side in [[x0, y0, x1, y0 + 2], [x0, y1 - 2, x1, y1], [x0, y0, x0 + 2, y1], [x1 - 2, y0, x1, y1]] {
            self.tint(side, colour, 1.0);
        }
    }

    pub fn label(&mut self, at: [usize; 2], said: &str, kind: &Type, colour: [u8; 3]) {
        kind.paint(&mut self.px, self.w, at.map(|v| v as f64), said, colour);
    }

    pub fn write(&self, out: &Path) -> Result<()> {
        write(&self.px, [self.w, self.h], out)
    }
}

/// Whether a file name asks for a picture this program writes.
pub fn is_picture(out: &Path) -> bool {
    out.extension().is_some_and(|e| ["jpg", "jpeg", "png"].iter().any(|k| e.eq_ignore_ascii_case(k)))
}

/// Refuses a name [`write`] could not write, before any work is done.
pub fn need_picture(out: &Path) -> Result<()> {
    if is_picture(out) { Ok(()) } else { Err(usage(format_args!("{}: a picture is named .jpg or .png", out.display()))) }
}

/// Writes RGB pixels as the kind of file the name says, its folder made if need be.
pub fn write(px: &[u8], [w, h]: [usize; 2], out: &Path) -> Result<()> {
    let mut data = Vec::new();
    if out.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        let png = PngEncoder::new_with_quality(&mut data, CompressionType::Fast, FilterType::Adaptive);
        png.write_image(px, w as u32, h as u32, Rgb8)?;
    } else {
        JpegEncoder::new_with_quality(&mut data, 92).write_image(px, w as u32, h as u32, Rgb8)?;
    }
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("{}: cannot be made", dir.display()))?;
    }
    std::fs::write(out, data).with_context(|| format!("{}: cannot be written", out.display()))
}
