//! Letters and marks laid over a picture as coverages, each in a colour ([`Ink`]).

use std::sync::Arc;

use anyhow::Result;
use mk_base::np::rint;
use mk_base::stickers::aa;
use mk_base::text::draw::{Anchor, Plane, Type};
use mk_base::text::outline::Font;
use mkr_post::fx::inks::Ink;

use super::parts::Rgb;
use super::{FrameFx, f32s};

/// A coverage laid: its size, its values (row by row), its top left in the picture, its colour and opacity.
pub struct Cover {
    pub size: [usize; 2],
    pub px: Vec<f32>,
    pub at: [i64; 2],
    pub color: Rgb,
    pub alpha: f64,
}

/// The coverages as mkr-post takes them, those of nothing left out; `tag` names what they are of.
pub fn inks(cx: &FrameFx, tag: std::fmt::Arguments, covers: Vec<Cover>) -> Result<Vec<Ink>> {
    let laid = covers.into_iter().filter(|c| !c.px.is_empty()).enumerate().map(|(i, c)| {
        let solid = c.px.iter().all(|v| *v >= 1.0);
        Ok(Ink {
            at: c.at.map(|v| v as i32),
            size: c.size.map(|v| v as u32),
            mask: if solid { None } else { Some(cx.hand(format_args!("{tag}-{i}"), c.px)?) },
            color: f32s(c.color),
            alpha: c.alpha as f32,
        })
    });
    laid.collect()
}

/// The em, px, at which the font's capitals stand `cap` px high.
pub fn em_of(font: &Arc<Font>, cap: f64) -> f64 {
    let [_, top, _, foot] = Type::new(font.clone(), 200.0).bbox("H", Anchor::LeftTop);
    rint(200.0 * cap / (foot - top).max(1.0)).max(4.0)
}

/// A line of text: its letters and the same grown by a rim, the pixel its pen starts at and how far the pen goes.
pub struct Line {
    pub size: [usize; 2],
    pub fill: Vec<f32>,
    pub rim: Vec<f32>,
    pub pen: [i64; 2],
    pub length: f64,
}

/// `text` at `em` px, its rim `edge` px.
pub fn line(font: &Arc<Font>, text: &str, em: f64, edge: i64) -> Line {
    let kind = Type::new(font.clone(), em);
    let (up, down) = kind.metrics();
    let length = kind.length(text);
    let size = [length.ceil() as i64 + 2 * edge + 6, (up + down) as i64 + 2 * edge + 6].map(|v| v as usize);
    let pen = [edge + 3, edge + 3 + up as i64];
    let drawn = |kind: Type| {
        let mut on = Plane::new(size[0], size[1]);
        kind.draw(&mut on, pen.map(|v| v as f64), text, Anchor::LeftBase);
        on.data
    };
    let rim = if edge > 0 { drawn(kind.clone().stroked(edge as f64)) } else { Vec::new() };
    Line { size, fill: drawn(kind), rim, pen, length }
}

/// `text` set letter by letter, `tracking` px between them.
pub fn set(font: &Arc<Font>, text: &str, em: f64, tracking: f64) -> Line {
    let mut x = 0.0;
    let place = |c: char| {
        let l = line(font, c.encode_utf8(&mut [0; 4]), em, 0);
        let at = x;
        x += l.length + tracking;
        (l, at)
    };
    let letters: Vec<(Line, f64)> = text.chars().map(place).collect();
    let length = (x - tracking).max(1.0);
    let tall = letters.iter().map(|(l, _)| l.size[1]).max().unwrap_or(0) + 4;
    let base = letters.iter().map(|(l, _)| l.pen[1]).max().unwrap_or(0);
    let wide = length.ceil() as usize + 8;
    let mut fill = vec![0.0f32; wide * tall];
    for (l, at) in &letters {
        let (dx, dy) = (rint(*at) as i64 + 4 - l.pen[0], (base - l.pen[1]) as usize);
        for (y, row) in l.fill.chunks_exact(l.size[0]).enumerate().take(tall - dy) {
            for (i, v) in row.iter().enumerate() {
                let to = dx + i as i64;
                if (0..wide as i64).contains(&to) {
                    let p = &mut fill[(y + dy) * wide + to as usize];
                    *p = p.max(*v);
                }
            }
        }
    }
    Line { size: [wide, tall], fill, rim: Vec::new(), pen: [4, base], length }
}

/// Half-way rounded sixteenths of a pixel.
pub fn q16(v: f64) -> i32 {
    rint(v * 16.0) as i32
}

/// A plane's values as shares of 255.
pub fn shares(p: &aa::Plane) -> Vec<f32> {
    p.data.iter().map(|v| f32::from(*v) / 255.0).collect()
}

/// The box round what a plane covers: [x0, y0, x1, y1].
pub fn covered(p: &aa::Plane) -> Option<[usize; 4]> {
    let mut out: Option<[usize; 4]> = None;
    for (y, row) in p.data.chunks_exact(p.width).enumerate() {
        let Some(a) = row.iter().position(|v| *v > 0) else { continue };
        let b = row.iter().rposition(|v| *v > 0).map_or(a, |b| b + 1);
        out = Some(out.map_or([a, y, b, y + 1], |[x0, y0, x1, _]| [x0.min(a), y0, x1.max(b), y + 1]));
    }
    out
}

/// The part of a plane in `area`, as shares of 255.
pub fn part(p: &aa::Plane, [x0, y0, x1, y1]: [usize; 4]) -> Vec<f32> {
    (y0..y1).flat_map(|y| &p.data[y * p.width + x0..y * p.width + x1]).map(|v| f32::from(*v) / 255.0).collect()
}
