//! The skin's texture and toon ramp (`body_tex.py`): near white, with soft pink at knees, elbows, fingertips and heels, and a
//! warm shadow under the jaw. The artist's skin fills the atlas's top half, painted point by point from the marks placed on
//! it; the hands' tiles are painted by their own coordinates.

use crate::geom::smoothstep;
use crate::hand::{BACK_U, DIGITS, FRONT_U, Info};
use crate::shell::{Skin, TILES, Tile, fan};
use anyhow::{Context, Result, ensure};
use glam::{DVec2, DVec3, dvec2, dvec3};
use image::{Rgba, RgbaImage};
use mk_model_core::body::{Look, Seam};
use rayon::prelude::*;
use std::f64::consts::TAU;

pub const SIZE: usize = 1024;

/// `#rrggbb` as sRGB 0..1.
pub fn hex(text: &str) -> Result<DVec3> {
    let h = text.trim_start_matches('#');
    let part = |i: usize| h.get(i..i + 2).and_then(|b| u8::from_str_radix(b, 16).ok()).map(|b| b as f64 / 255.0);
    let bad = || format!("{text:?}: expected a colour as \"#rrggbb\"");
    Ok(dvec3(part(0).with_context(bad)?, part(2).with_context(bad)?, part(4).with_context(bad)?))
}

/// `colour` with a share `by` of `over` mixed in.
fn mix(colour: DVec3, over: DVec3, by: f64) -> DVec3 {
    colour * (1.0 - by) + over * by
}

/// A soft blob on a tile: its centre, its reach along u (which wraps) and v, its strength (1 mixes half the colour in).
type Blob = (DVec2, DVec2, f64, DVec3);

/// The marks of the palm and of every digit, all soft and on the palm's side or at the tips: the heel of the palm, the ball
/// of the thumb, pads under the fingers; faint creases, a pink pad and a pink tip on every finger.
fn hand_marks(h: &Info, look: &Look) -> [Vec<Blob>; 6] {
    let v = |along: f64| ((along - h.palm.0) / (h.palm.1 - h.palm.0)).clamp(0.0, 1.0);
    let middle = h.knuckle[1];
    let blob = |u, v, su, sv, k, c| (dvec2(u, v), dvec2(su, sv), k, c);
    let mut palm =
        vec![blob(0.72, v(0.25 * middle), 0.16, 0.10, 0.30, look.blush), blob(0.90, v(0.40 * middle), 0.06, 0.12, 0.22, look.blush)];
    palm.extend((0..4).map(|f| blob(h.knuckle_u[f], v(h.knuckle[f] + 0.004), 0.035, 0.040, 0.40, look.blush)));
    let mut out = [palm, vec![], vec![], vec![], vec![], vec![]];
    for d in 0..DIGITS {
        let ([l1, l2, _], l) = (h.bones[d], h.length[d]);
        out[d + 1] = vec![
            blob(FRONT_U, l1 / l, 0.20, 0.012, 0.35, look.crease),
            blob(FRONT_U, (l1 + l2) / l, 0.20, 0.011, 0.28, look.crease),
            blob(FRONT_U, 0.95, 0.40, 0.070, 0.60, look.blush),
            blob(BACK_U, 0.995, 0.50, 0.050, 0.20, look.blush),
        ];
    }
    out
}

/// The atlas with the hands painted on it: a colour a texel, row after row from the top, in steps of 8 bits (as the first of
/// two passes over it always was).
fn hands(h: &Info, look: &Look) -> Vec<DVec3> {
    let to_8_bits = |c: DVec3| (c * 255.0 + 0.5).clamp(DVec3::ZERO, DVec3::splat(255.0)).floor() / 255.0;
    let tone = look.tone();
    let mut out = vec![to_8_bits(tone); SIZE * SIZE];
    let size = SIZE as f64;
    for (Tile([u0, v0, u1, v1]), blobs) in TILES.into_iter().zip(hand_marks(h, look)) {
        out.par_chunks_mut(SIZE).enumerate().for_each(|(y, row)| {
            let v = 1.0 - (y as f64 + 0.5) / size;
            if v < v0 || v >= v1 {
                return;
            }
            let v = (v - v0) / (v1 - v0);
            let across: Vec<_> = blobs.iter().map(|(at, reach, k, c)| (at.x, reach.x, 0.5 * k, ((v - at.y) / reach.y).powi(2), *c)).collect();
            for (x, texel) in row.iter_mut().enumerate() {
                let u = (x as f64 + 0.5) / size;
                if u < u0 || u >= u1 {
                    continue;
                }
                let u = (u - u0) / (u1 - u0);
                let mut colour = tone;
                for (at, reach, k, dv, c) in &across {
                    let du = (u - at).abs();
                    let far = (du.min(1.0 - du) / reach).powi(2) + dv;
                    colour = mix(colour, *c, faded(*k, far));
                }
                *texel = to_8_bits(colour);
            }
        });
    }
    out
}

/// `k exp(-far)`, never more than 0.85; nothing where a colour could not show it.
#[inline]
fn faded(k: f64, far: f64) -> f64 {
    if far > 45.0 { 0.0 } else { (k * (-far).exp()).clamp(0.0, 0.85) }
}

/// A mark on the skin: its centre, the limb's direction there, its reach along and across it, strength and colour.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub at: DVec3,
    pub axis: DVec3,
    pub along: f64,
    pub across: f64,
    pub strength: f64,
    pub colour: DVec3,
}

/// The skin's colour at a point: the tone, the marks, and the shadow under the seam (darkest there, fading downwards, and off
/// the neck over the next neck's width).
fn skin_colour(p: DVec3, look: &Look, marks: &[Mark], neck: &Seam) -> DVec3 {
    let mut out = look.tone();
    for m in marks {
        let q = p - m.at;
        let a = q.dot(m.axis);
        let r2 = (q.length_squared() - a * a).max(0.0);
        let far = (a / m.along).powi(2) + r2 / (m.across * m.across);
        out = mix(out, m.colour, faded(0.5 * m.strength, far));
    }
    let depth = neck.z - p.z;
    if look.shadow_strength > 0.0 && depth >= -1e-6 && depth < look.shadow_height {
        let turn = (p.x - neck.center.x).atan2(-(p.y - neck.center.y)) / TAU;
        let front = 0.35 + 0.65 * (0.5 + 0.5 * (TAU * turn).cos()).powf(1.5);
        let on_neck = 1.0 - smoothstep(neck.rho(p) - 1.2);
        let by = look.shadow_strength * (1.0 - smoothstep(depth / look.shadow_height)) * front * on_neck;
        out = mix(out, look.neck_shadow, by.clamp(0.0, 0.9));
    }
    out
}

/// The texels the painted area grows from: above, below, left, right.
const AROUND: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

/// `value` of the skin's point at every texel its faces cover; the covered area then grows by `grow` texels (a new texel is
/// the mean of its covered neighbours), so filtering at an island's edge never reads a bare one. None: not covered.
fn bake<T>(skin: &Skin, grow: usize, value: impl Fn(DVec3) -> T + Sync) -> Vec<Option<T>>
where
    T: Copy + Default + Send + Sync + std::ops::Add<Output = T> + std::ops::Div<f64, Output = T>,
{
    /// A triangle on the texture: a corner, the two edges from it, twice its area; and the same corners on the skin.
    struct Tri {
        corner: DVec2,
        edges: [DVec2; 2],
        area: f64,
        lo: [i64; 2],
        hi: [i64; 2],
        skin: [DVec3; 3],
    }
    let size = SIZE as f64;
    let mut tris = Vec::with_capacity(skin.faces.flat.len());
    for i in 0..skin.faces.len() {
        let span = skin.faces.span(i);
        let corners: Vec<u32> = span.map(|c| c as u32).collect();
        for t in fan(&corners) {
            let [a, b, c] = t.map(|c| skin.uv[c as usize]).map(|t| dvec2(t.x * size - 0.5, (1.0 - t.y) * size - 0.5));
            let (lo, hi) = (a.min(b).min(c).floor(), a.max(b).max(c).ceil());
            let area = (b - a).perp_dot(c - a);
            if area.abs() > 1e-12 {
                let skin = t.map(|c| skin.verts[skin.faces.flat[c as usize] as usize]);
                let (lo, hi) = ([lo.x as i64, lo.y as i64], [hi.x as i64, hi.y as i64]);
                tris.push(Tri { corner: a, edges: [b - a, c - a], area, lo, hi, skin });
            }
        }
    }
    // where two islands meet the larger triangle's class paints last
    tris.sort_by_key(|t| ((t.hi[0] - t.lo[0]).max(t.hi[1] - t.lo[1]) as u64 + 1).next_power_of_two());

    let mut out = vec![None; SIZE * SIZE];
    const BAND: usize = 16;
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); SIZE.div_ceil(BAND)];
    for (i, t) in tris.iter().enumerate() {
        let last = SIZE as i64 - 1;
        if t.hi[1] >= 0 && t.lo[1] <= last {
            for band in t.lo[1].max(0) as usize / BAND..=t.hi[1].min(last) as usize / BAND {
                rows[band].push(i as u32);
            }
        }
    }
    out.par_chunks_mut(SIZE * BAND).zip(&rows).enumerate().for_each(|(band, (texels, mine))| {
        let top = (band * BAND) as i64;
        let mut owner: Vec<Option<(u32, DVec2)>> = vec![None; texels.len()];
        for &i in mine {
            let t = &tris[i as usize];
            for y in t.lo[1].max(top)..=t.hi[1].min(top + (texels.len() / SIZE) as i64 - 1) {
                for x in t.lo[0].max(0)..=t.hi[0].min(SIZE as i64 - 1) {
                    let q = dvec2(x as f64, y as f64) - t.corner;
                    let at = dvec2(q.perp_dot(t.edges[1]), t.edges[0].perp_dot(q)) / t.area;
                    if at.x >= -1e-6 && at.y >= -1e-6 && 1.0 - at.x - at.y >= -1e-6 {
                        owner[(y - top) as usize * SIZE + x as usize] = Some((i, at));
                    }
                }
            }
        }
        for (texel, owner) in texels.iter_mut().zip(owner) {
            *texel = owner.map(|(i, at)| {
                let [a, b, c] = tris[i as usize].skin;
                value((1.0 - at.x - at.y) * a + at.x * b + at.y * c)
            });
        }
    });

    let n = SIZE as isize;
    let beside = |i: usize, (dy, dx): (isize, isize)| {
        let (y, x) = ((i as isize / n + dy).rem_euclid(n), (i as isize % n + dx).rem_euclid(n));
        (y * n + x) as usize
    };
    let mut edge: Vec<usize> = (0..out.len()).into_par_iter().filter(|&i| out[i].is_none() && AROUND.iter().any(|d| out[beside(i, *d)].is_some())).collect();
    for _ in 0..grow {
        let grown: Vec<(usize, T)> = edge
            .iter()
            .map(|&i| {
                let near = AROUND.iter().filter_map(|d| out[beside(i, *d)]);
                let (sum, n) = near.fold((T::default(), 0.0), |(s, n), v| (s + v, n + 1.0));
                (i, sum / n)
            })
            .collect();
        for (i, v) in &grown {
            out[*i] = Some(*v);
        }
        edge = grown.iter().flat_map(|(i, _)| AROUND.map(|d| beside(*i, d))).filter(|&i| out[i].is_none()).collect();
        edge.sort_unstable();
        edge.dedup();
    }
    out
}

/// `[body] claws`: the hands fade into a colour towards the fingertips.
#[derive(Clone, Copy, Debug)]
pub struct Claws {
    pub colour: DVec3,
    /// No colour up to this share of the way from the wrist to the farthest fingertip, all of it from the other on.
    pub start: f64,
    pub full: f64,
}

/// The skin's atlas.
pub fn atlas(look: &Look, hand: &Info, skin: &Skin, marks: &[Mark], neck: &Seam, claws: Option<(Claws, Skin, DVec3)>) -> RgbaImage {
    let mut texels = hands(hand, look);
    let painted = bake(skin, 4, |p| skin_colour(p, look, marks, neck));
    texels.par_iter_mut().zip(painted).for_each(|(t, p)| *t = p.unwrap_or(*t));
    if let Some((c, hand, wrist)) = claws {
        let far = hand.verts.iter().copied().fold(wrist, |a, b| if b.distance_squared(wrist) > a.distance_squared(wrist) { b } else { a });
        let way = (far - wrist) / far.distance_squared(wrist).max(1e-18);
        let share = bake(&hand, 2, |p| smoothstep(((p - wrist).dot(way) - c.start) / (c.full - c.start).max(1e-6)));
        texels.par_iter_mut().zip(share).for_each(|(t, s)| *t = s.map_or(*t, |s| mix(*t, c.colour, s)));
    }
    let bytes = texels
        .par_iter()
        .flat_map_iter(|c| {
            let [r, g, b] = (c.clamp(DVec3::ZERO, DVec3::ONE) * 255.0).to_array().map(|c| c.round_ties_even() as u8);
            [r, g, b, 255]
        })
        .collect();
    RgbaImage::from_raw(SIZE as u32, SIZE as u32, bytes).unwrap()
}

/// The toon ramp: white at the top, the shade at the bottom, as MMD reads it.
pub fn toon_ramp(look: &Look) -> Result<RgbaImage> {
    const N: u32 = 32;
    ensure!(look.toon_soft != 0.0, "[body.skin] toon_soft must not be 0");
    let row = |v: f64| {
        let lit = smoothstep((v - (look.toon_edge - look.toon_soft / 2.0)) / look.toon_soft);
        (mix(look.shade, DVec3::ONE, lit) * 255.0 + 0.5).to_array().map(|c| c.clamp(0.0, 255.0) as u8)
    };
    let rows: Vec<[u8; 3]> = mk_base::np::linspace(1.0, 0.0, N as usize).into_iter().map(row).collect();
    Ok(RgbaImage::from_fn(N, N, |_, y| {
        let [r, g, b] = rows[y as usize];
        Rgba([r, g, b, 255])
    }))
}
