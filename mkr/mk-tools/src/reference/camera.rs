//! How the camera moves in a clip: the similarity most corners of the background follow from frame to frame, added up. The
//! corners, where they went and which agree are the film crate's ([`mk_film::pintrack`]), which are OpenCV's own.

use mk_film::pintrack::fit::{self, Similarity};
use mk_film::pintrack::flow::{self, Pyramid};
use mk_film::pintrack::{corners::corners, image::Grey};

const CORNERS: usize = 300;
const QUALITY: f64 = 0.01;
/// Pixels between two corners, and how far one may be off the move the others made.
const APART: f64 = 8.0;
const NEAR: f64 = 1.0;
/// Fewer corners than this tell nothing.
const LEAST: usize = 12;
const LEAST_FOUND: usize = 10;
/// Pictures are this much smaller than the clip's frames.
const HALVED: f64 = 2.0;

/// The background of a half-size picture, 255, without the box around a body (its points in shares of the frame). None:
/// the body is not known, or fills the picture.
pub fn background(body: &[[f32; 4]], w: usize, h: usize) -> Option<Grey> {
    const MARGIN: f32 = 0.2;
    let seen = body.iter().filter(|p| p[3] > 0.3 && p[0].is_finite());
    let (mut n, mut lo, mut hi) = (0, [f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for p in seen {
        let at = [p[0] * w as f32, p[1] * h as f32];
        n += 1;
        for k in 0..2 {
            lo[k] = lo[k].min(at[k]);
            hi[k] = hi[k].max(at[k]);
        }
    }
    if n < 5 {
        return None;
    }
    let side = |k: usize, full: usize| {
        let more = MARGIN * (hi[k] - lo[k]) + 8.0;
        (lo[k] - more).max(0.0) as usize..(hi[k] + more).clamp(0.0, full as f32) as usize
    };
    let (x, y) = (side(0, w), side(1, h));
    if (x.len() * y.len()) as f64 > 0.85 * (w * h) as f64 {
        return None;
    }
    let mut mask = everywhere(w, h);
    mask.data.chunks_exact_mut(w).take(y.end).skip(y.start).for_each(|row| row[x.clone()].fill(0));
    Some(mask)
}

fn everywhere(w: usize, h: usize) -> Grey {
    Grey { w, h, data: vec![255; w * h] }
}

/// The move most matched points made, and the share that made it. None: too few points.
pub fn dominant(p: &[[f32; 2]], q: &[[f32; 2]]) -> Option<(Similarity, f64)> {
    if p.len() < LEAST_FOUND {
        return None;
    }
    let (s, keep) = fit::fit(p, q, NEAR)?;
    Some((s, keep.iter().filter(|k| **k).count() as f64 / keep.len() as f64))
}

/// A frame, half its size, ready to be followed from and into.
pub struct Ground {
    grey: Grey,
    levels: Pyramid,
}

impl Ground {
    pub fn of(grey: Grey) -> Ground {
        Ground { levels: Pyramid::of(&grey), grey }
    }
}

/// How the ground moved from one frame to the next, in pixels of the clip, and the share of its corners that say so.
/// `body`: as it was in the first (not known: `&[]`). None where nothing could be told.
pub fn moved(from: &Ground, to: &Ground, body: &[[f32; 4]]) -> Option<(Similarity, f64)> {
    let g = &from.grey;
    let find = |mask: &Grey| corners(g, mask, CORNERS, QUALITY, APART);
    let mut p = background(body, g.w, g.h).map(|m| find(&m)).unwrap_or_default();
    if p.len() < LEAST {
        p = find(&everywhere(g.w, g.h));
    }
    if p.len() < LEAST {
        return None;
    }
    let sought: Vec<_> = p.iter().map(|p| Some((*p, *p))).collect();
    let there = flow::follow(&from.levels, &to.levels, &sought);
    let (p, q): (Vec<_>, Vec<_>) = p.iter().zip(there).filter_map(|(p, q)| Some((*p, q?))).unzip();
    let (s, share) = dominant(&p, &q)?;
    Some((Similarity { tx: s.tx * HALVED, ty: s.ty * HALVED, ..s }, share))
}
