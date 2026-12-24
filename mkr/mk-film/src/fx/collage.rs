//! The figure a collage cuts out of a frame, as mkr-post reads it, and what it lies on and is drawn in.

use anyhow::Result;
use rayon::prelude::*;
use mkr_post::fx::collage::{Dress, Dyed};
use mkr_post::fx::figure::{Cutout, WarpSpec};
use mkr_post::fx::mandala::Back as PostBack;
use mkr_post::fx::silk::{Bands, Silk};

use super::fields::{self, Back};
use super::parts::{Affine, Figure, Fill, Stand, pick};
use super::run::{Cover, around, bounds};
use super::sheetdesk::Shape;
use super::{FrameFx, Fx, f32s, masked, parts};

/// A figure laid smaller than this is shrunk by area first (no shimmer in fine hair).
pub const SHRINK_BY_AREA: f64 = 0.75;

/// A silkscreen, px at 1080: how far the light is smoothed before it is cut in bands, and the reach of its lines.
pub const SILK_SOFT: f64 = 1.5;
pub const SILK_LINE: f64 = 4.0;

/// How far a map scales what it carries.
pub fn scale_of(m: &Affine) -> f64 {
    (m[0][0] * m[1][1] - m[0][1] * m[1][0]).abs().sqrt()
}

/// `m`, which carries a picture of `size` px, for the picture shrunk by area first where it is laid much smaller: and to
/// what size.
pub fn shrunk(m: &Affine, size: [u32; 2]) -> (Affine, Option<[u32; 2]>) {
    let s = scale_of(m);
    if s >= SHRINK_BY_AREA {
        return (*m, None);
    }
    let n = size.map(f64::from);
    let small = n.map(|n| super::run::round(n * s).max(1) as u32);
    let k = [f64::from(small[0]) / n[0], f64::from(small[1]) / n[1]];
    (m.map(|r| [r[0] / k[0], r[1] / k[1], r[2] + (r[0] * (0.5 / k[0] - 0.5) + r[1] * (0.5 / k[1] - 0.5))]), Some(small))
}

/// A picture of `size` px carried by `m`, as mkr-post takes it.
pub fn warp(m: &Affine, size: [u32; 2]) -> WarpSpec {
    let ([[a, b, c], [d, e, f]], shrink) = shrunk(m, size);
    WarpSpec { m: f32s([a, b, c, d, e, f]), shrink }
}

/// The figure of a collage on frame `g`; `picture`: its picture is drawn, not only its shape (then a figure of its own
/// `shot` brings that shot's).
pub fn cutout(cx: &FrameFx, fx: &Fx, f: &Stand, g: i64, picture: bool) -> Result<Cutout> {
    let layer = cx.figure(fx, 0, g)?;
    let plate = fx.shot.as_ref().filter(|_| picture).map(|s| cx.reads.plate(s, g)).transpose()?;
    Ok(Cutout { layer, plate, warp: cx.pose(fx, f, g)?.map(|m| warp(&m, cx.size)) })
}

/// Entry `k` of a collage's `back` on `frame`.
pub fn back(cx: &FrameFx, fx: &Fx, f: &Figure, frame: i64, k: i64) -> PostBack {
    back_of(cx, fx, f, frame, k, cx.size)
}

/// The same for a part of the frame `size` px large, a pattern about its place in that.
pub fn back_of(cx: &FrameFx, fx: &Fx, f: &Figure, frame: i64, k: i64, size: [u32; 2]) -> PostBack {
    match pick(&f.back, k) {
        None => PostBack::Picture,
        Some(Back::Flat(c)) => PostBack::Color(f32s(*c)),
        Some(Back::Pattern { spec, center }) => {
            let on = cx.on_frames(fx);
            let q = fields::phase(spec, cx.t(frame), fx.from, &on[on.partition_point(|h| *h <= cx.t(fx.f0))..]);
            let c = [0, 1].map(|i| center[i] * f64::from(size[i]) - 0.5);
            PostBack::Pattern(fields::spec(spec, q, c, f64::from(size[0].min(size[1]))))
        }
    }
}

/// Entry `k` of its `fill`.
pub fn dyed(cx: &FrameFx, f: &Figure, k: i64) -> Dyed {
    match pick(&f.fill, k) {
        None => Dyed::Picture,
        Some(Fill::Flat(c)) => Dyed::Flat(f32s(*c)),
        Some(Fill::Silk(_)) => Dyed::Print(printed(cx, f, k)),
    }
}

/// A silkscreen print of it in entry `k` of its inks.
pub fn printed(cx: &FrameFx, f: &Figure, k: i64) -> Silk {
    let inks = pick(&f.inks, k);
    let bands = Bands { n: inks.len() as u32, soft: SILK_SOFT * cx.px, line: SILK_LINE * cx.px, offset: f.offset.map(|v| v * cx.px) };
    Silk { bands, inks: inks.iter().map(|c| f32s(*c)).collect() }
}

/// Where the figure of frame `g` stands as it is set and moved there: the middle of what it covers, at its foot; None: it
/// covers nothing.
pub fn feet(cx: &FrameFx, fx: &Fx, f: &Stand, g: i64) -> Result<Option<[f64; 2]>> {
    Ok(bounds(&covered(cx, fx, f, g)?, 128).map(|b| [(b[0] + b[2] - 1.0) / 2.0, b[3] - 0.5]))
}

/// What the figure of frame `g` covers as it is set and moved there, to measure it by.
pub fn covered<'a>(cx: &'a FrameFx, fx: &Fx, f: &Stand, g: i64) -> Result<Cover<'a>> {
    let cover = cx.reads.cover(cx.figure_name(fx, 0)?, g)?;
    let (Some(m), Some([x0, y0, x1, y1])) = (cx.pose(fx, f, g)?, bounds(&cover, 1)) else { return Ok(cover) };
    let (w, h) = (cover.size[0] as usize, cover.size[1] as usize);
    if shrunk(&m, cover.size).1.is_some() {
        // shrunk by area first, as it is drawn
        let on = Shape { px: cover.px.iter().map(|v| f32::from(*v)).collect(), w, h }.carried(&m, [w, h]);
        return Ok(Cover { size: cover.size, px: on.px.into_iter().map(|v| v.round() as u8).collect::<Vec<_>>().into() });
    }
    let mut out = vec![0u8; w * h];
    let corners = [[x0 - 1.0, y0 - 1.0], [x1, y0 - 1.0], [x0 - 1.0, y1], [x1, y1]].map(|p| parts::carried(&m, p));
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if let (true, Some([bx0, by0, bx1, by1])) = (det.abs() > 1e-12, around(&corners, cover.size, 1.0)) {
        let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 { 0.0 } else { f64::from(cover.px[y as usize * w + x as usize]) };
        out.par_chunks_mut(w).enumerate().skip(by0 as usize).take((by1 - by0) as usize).for_each(|(y, row)| {
            for x in bx0..bx1 {
                let q = [f64::from(x) - m[0][2], y as f64 - m[1][2]];
                let p = [(m[1][1] * q[0] - m[0][1] * q[1]) / det, (m[0][0] * q[1] - m[1][0] * q[0]) / det];
                let (i, j) = (p[0].floor(), p[1].floor());
                let (u, v, i, j) = (p[0] - i, p[1] - j, i as i64, j as i64);
                let a = (at(i, j) * (1.0 - u) + at(i + 1, j) * u) * (1.0 - v) + (at(i, j + 1) * (1.0 - u) + at(i + 1, j + 1) * u) * v;
                row[x as usize] = a.round() as u8;
            }
        });
    }
    Ok(Cover { size: cover.size, px: out.into() })
}

/// The edge and the shadow of its copies.
pub fn dress(cx: &FrameFx, f: &Figure) -> Dress {
    Dress { edge: masked::edge(cx, &f.edge), shadow: masked::shadow(cx, &f.shadow) }
}
