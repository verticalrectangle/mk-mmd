//! How thick a form is and where it is thinnest; and in what it is the same on both sides.
use std::f32::consts::TAU;

use glam::{Quat, Vec3};
use rayon::prelude::*;

use super::body::{Body, once};

/// Places a form is measured at.
const SAMPLES: usize = 1024;

/// The way through a form at right angles to its surface, between two faces that look away from each other.
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    /// A twentieth of the surface is thinner than `low`, a twentieth thicker than `high`.
    pub low: f32,
    /// Half of the piece the thinnest place is in is thinner than this, half thicker.
    pub usual: f32,
    pub high: f32,
    /// The thinnest place where the two faces run along each other (an edge tapering to nothing is none).
    pub least: f32,
    pub at: Vec3,
    /// How much of that piece's surface is about as thin as that.
    pub share: f32,
    /// How much of the surface has such a face behind it.
    pub measured: f32,
}

/// Points spread over the surface by area, each with its face.
pub fn spread(b: &Body, n: usize) -> Vec<(u32, Vec3)> {
    let total: f32 = b.area.iter().sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let step = total as f64 / n as f64;
    let mut out = Vec::with_capacity(n);
    let (mut sum, mut next) = (0f64, 0.5 * step);
    for (f, a) in b.area.iter().enumerate() {
        sum += *a as f64;
        while next < sum && out.len() < n {
            // two streams that fill the unit square evenly
            let k = out.len() as f32;
            let (mut u, mut w) = ((k * 0.754_877_7).fract(), (k * 0.569_840_3).fract());
            if u + w > 1.0 {
                (u, w) = (1.0 - u, 1.0 - w);
            }
            let [p, q, r] = b.corners(f as u32);
            out.push((f as u32, p + (q - p) * u + (r - p) * w));
            next += step;
        }
    }
    out
}

/// The way through at one place: how far, and how square the face behind stands (-1: along this one).
fn through(b: &Body, f: u32, p: Vec3, eps: f32) -> Option<(f32, f32)> {
    let piece = b.piece[f as usize];
    let k = &b.pieces[piece as usize];
    if !k.closed || k.sheet {
        return None;
    }
    let n = b.normal(f) * k.volume.signum();
    let hit = b.tree.ray(p, -n, eps, f32::INFINITY, &|g| b.piece[g as usize] == piece)?;
    let c = n.dot(b.normal(hit.tri) * k.volume.signum());
    (c < -0.7).then_some((hit.t, c))
}

pub fn wall(b: &Body) -> Option<Wall> {
    let eps = (b.hi - b.lo).length() * 1e-6;
    let samples = spread(b, SAMPLES);
    let found: Vec<(f32, f32, u32, Vec3)> = samples
        .par_chunks(64)
        .flat_map_iter(|c| c.iter().filter_map(|&(f, p)| through(b, f, p, eps).map(|(t, c)| (t, c, f, p))))
        .collect();
    if found.is_empty() {
        return None;
    }
    let mut t: Vec<f32> = found.iter().map(|x| x.0).collect();
    t.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| t[((t.len() - 1) as f32 * q).round() as usize];
    let (low, usual, high) = (at(0.05), at(0.5), at(0.95));
    // each piece by its own usual thickness: a ribbon on a plate is no thin place of the plate
    let mut by: Vec<Vec<f32>> = vec![Vec::new(); b.pieces.len()];
    found.iter().for_each(|x| by[b.piece[x.2 as usize] as usize].push(x.0));
    let own: Vec<f32> = by
        .iter_mut()
        .map(|t| {
            let k = t.len() / 2;
            if t.len() < 12 { f32::INFINITY } else { *t.select_nth_unstable_by(k, f32::total_cmp).1 }
        })
        .collect();
    let of = |f: u32| own[b.piece[f as usize] as usize];
    let mut thin: Vec<&(f32, f32, u32, Vec3)> = found.iter().filter(|x| x.1 < -0.995 && of(x.2).is_finite()).collect();
    thin.sort_unstable_by(|x, y| (x.0 / of(x.2)).total_cmp(&(y.0 / of(y.2))));
    // a form that tapers off is thin at its edge by nature: a thin place has the surface going on all round it
    let round = |f: u32, p: Vec3, r: f32| {
        let n = b.normal(f);
        let u = n.any_orthonormal_vector();
        (0..8).all(|i| {
            let (s, c) = (i as f32 * TAU / 8.0).sin_cos();
            let q = p + (u * c + n.cross(u) * s) * r;
            b.tree.nearest(q, 0.5 * r).is_some_and(|x| b.piece[x.0 as usize] == b.piece[f as usize] && b.normal(x.0).dot(n) > 0.3)
        })
    };
    let mut thinnest = None;
    for x in thin.iter().take(48) {
        if round(x.2, x.3, 1.5 * of(x.2)) {
            thinnest = Some(**x);
            break;
        }
    }
    let (mut least, mut place, mut usual) = (low, found[0].3, usual);
    let mut share = 1.0;
    if let Some(x) = thinnest {
        (least, place, usual) = (x.0, x.3 - b.normal(x.2) * x.0 / 2.0, of(x.2));
        // look closer round it: the samples are far apart
        let r = (b.area.iter().sum::<f32>() / SAMPLES as f32).sqrt() * 1.5;
        for i in 0..24 {
            let a = i as f32 * 2.399_963;
            let n = b.normal(x.2);
            let u = n.any_orthonormal_vector();
            let q = x.3 + (u * a.cos() + n.cross(u) * a.sin()) * r * (i as f32 / 24.0).sqrt();
            if let Some((f, q, _)) = b.tree.nearest(q, r)
                && let Some((t, c)) = through(b, f, q, eps)
                && c < -0.995
                && t < least
                && round(f, q, 1.5 * usual)
            {
                (least, place) = (t, q - b.normal(f) * t / 2.0);
            }
        }
        let k = b.piece[x.2 as usize];
        let same = found.iter().filter(|y| b.piece[y.2 as usize] == k);
        let all = same.clone().count();
        share = same.filter(|y| y.0 < least * 1.5).count() as f32 / all.max(1) as f32;
    }
    Some(Wall { low, usual, high, least, at: place, share, measured: found.len() as f32 / samples.len().max(1) as f32 })
}

/// What a form is the same in.
#[derive(Clone, Debug, Default)]
pub struct Mirror {
    /// Mirrored across its middle along x, y, z.
    pub plane: [bool; 3],
    /// Round about x, y, z.
    pub round: [bool; 3],
    /// Mirrored but for one place: the axis, the place, how far it is off.
    pub almost: Option<(usize, Vec3, f32)>,
}

pub fn mirror(b: &Body) -> Mirror {
    let mut o = Mirror::default();
    let size = b.hi - b.lo;
    let points = spread(b, 120);
    if points.is_empty() {
        return o;
    }
    let tol = size.max_element() * 0.004;
    let off = |f: &(dyn Fn(Vec3) -> Vec3 + Sync), most: usize| {
        // stop at the first places that say no
        let mut bad = 0;
        let mut worst = (Vec3::ZERO, 0f32);
        for (k, (_, p)) in points.iter().enumerate() {
            let q = f(*p);
            if b.tree.nearest(q, tol).is_none() {
                bad += 1;
                let d = b.tree.nearest(q, f32::INFINITY).map_or(0.0, |n| n.2);
                if d > worst.1 {
                    worst = (*p, d);
                }
                if bad > most || (k < 24 && bad > 3) {
                    return (usize::MAX, worst);
                }
            }
        }
        (bad, worst)
    };
    let axes: Vec<(bool, Option<(Vec3, f32)>, bool)> = (0..3usize)
        .into_par_iter()
        .map(|a| {
            let mut s = Vec3::ONE;
            s[a] = -1.0;
            let (u, w) = ((a + 1) % 3, (a + 2) % 3);
            let turns = (size[u] - size[w]).abs() < tol;
            let q = Quat::from_axis_angle([Vec3::X, Vec3::Y, Vec3::Z][a], TAU * 0.381_966);
            let ((bad, worst), round) = rayon::join(|| off(&|p| p * s, points.len() / 16), || turns && off(&|p| q * p, 0).0 == 0);
            (bad == 0, (bad > 0 && bad != usize::MAX).then_some(worst), round)
        })
        .collect();
    for (a, (plane, almost, round)) in axes.into_iter().enumerate() {
        (o.plane[a], o.round[a]) = (plane, round);
        if o.almost.is_none() {
            o.almost = almost.map(|w| (a, w.0, w.1));
        }
    }
    if o.plane.iter().filter(|x| **x).count() > 1 {
        o.almost = None;
    }
    o
}

impl Body {
    pub fn wall(&self) -> Option<&Wall> {
        once(&self.wall, || wall(self)).as_ref()
    }
    pub fn mirror(&self) -> &Mirror {
        once(&self.mirror, || mirror(self))
    }
}
