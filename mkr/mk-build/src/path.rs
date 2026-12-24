//! Paths (roads, rails, camera tracks): a smooth centre line through control points, sampled densely and parameterised by
//! arc length. Positions within 1e-9 of the Python, places along it (grade A) the same.
//!
//! Frames: tangent T (direction of travel), left L (horizontal, to the traveller's left), up U = T x L, kept close to +Z
//! (banking is ignored: roads stay level across). Lateral offsets are + to the LEFT of the direction of travel.

use crate::maths::{along_points, arclen};
use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::{np, rng::Rng};
use std::f64::consts::PI;

/// Samples per segment a path takes unless told otherwise.
pub const SAMPLES: usize = 24;

/// One span of a centripetal Catmull-Rom curve, from `p[1]` to `p[2]`, `n` samples with the last left out.
pub(crate) fn span(p: [DVec3; 4], n: usize, out: &mut Vec<DVec3>) {
    let step = |t: f64, a: DVec3, b: DVec3| t + (b - a).length().max(1e-9).sqrt();
    let t0 = 0.0;
    let t1 = step(t0, p[0], p[1]);
    let t2 = step(t1, p[1], p[2]);
    let t3 = step(t2, p[2], p[3]);
    out.extend(np::linspace_open(t1, t2, n).into_iter().map(|t| {
        let a1 = (t1 - t) / (t1 - t0) * p[0] + (t - t0) / (t1 - t0) * p[1];
        let a2 = (t2 - t) / (t2 - t1) * p[1] + (t - t1) / (t2 - t1) * p[2];
        let a3 = (t3 - t) / (t3 - t2) * p[2] + (t - t2) / (t3 - t2) * p[3];
        let b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2;
        let b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3;
        (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
    }));
}

/// The control points with one more before and after (a loop: its own, and the closing span), four a span.
pub(crate) fn extended(p: &[DVec3], closed: bool) -> Vec<DVec3> {
    let n = p.len();
    let mut ext = Vec::with_capacity(n + 3);
    ext.push(if closed { p[n - 1] } else { 2.0 * p[0] - p[1] });
    ext.extend_from_slice(p);
    if closed {
        ext.extend([p[0], p[1]]);
    } else {
        ext.push(2.0 * p[n - 1] - p[n - 2]);
    }
    ext
}

/// A centripetal Catmull-Rom curve through `points` as a dense polyline.
pub fn catmull_rom(points: &[DVec3], samples_per_seg: usize, closed: bool) -> Result<Vec<DVec3>> {
    let p = points;
    if p.len() < 2 {
        bail!("a path needs at least two points");
    }
    if p.len() == 2 {
        let t = np::linspace(0.0, 1.0, samples_per_seg + 1);
        return Ok(t.into_iter().map(|t| p[0] * (1.0 - t) + p[1] * t).collect());
    }
    let mut out = Vec::with_capacity(p.len() * samples_per_seg + 1);
    for q in extended(p, closed).windows(4) {
        span([q[0], q[1], q[2], q[3]], samples_per_seg, &mut out);
    }
    out.push(if closed { p[0] } else { p[p.len() - 1] });
    Ok(out)
}

/// A dense centre line with arc-length lookup: `s` is metres from its start.
#[derive(Clone, Debug)]
pub struct Path {
    pub control: Vec<DVec3>,
    pub p: Vec<DVec3>,
    pub s: Vec<f64>,
    pub length: f64,
}

/// Direction of travel, left and up at a place on a path.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub tangent: DVec3,
    pub left: DVec3,
    pub up: DVec3,
}

impl Path {
    pub fn new(points: &[DVec3], samples_per_seg: usize, closed: bool) -> Result<Self> {
        let p = catmull_rom(points, samples_per_seg, closed)?;
        let s = arclen(&p);
        let length = s[s.len() - 1];
        Ok(Path { control: points.to_vec(), p, s, length })
    }

    pub fn point(&self, s: f64) -> DVec3 {
        along_points(&self.s, &self.p, s.clamp(0.0, self.length))
    }

    /// The unit direction of travel, from the points `ds` before and after (0.5 m in the Python's default).
    pub fn tangent(&self, s: f64, ds: f64) -> DVec3 {
        let d = self.point((s + ds).min(self.length)) - self.point((s - ds).max(0.0));
        d / d.length().max(1e-12)
    }

    pub fn frame(&self, s: f64) -> Frame {
        let tangent = self.tangent(s, 0.5);
        let left = DVec3::Z.cross(tangent);
        let left = left / left.length().max(1e-12);
        Frame { tangent, left, up: tangent.cross(left) }
    }

    /// The point at arc length `s` moved `lateral` m to the left and `height` m up.
    pub fn offset(&self, s: f64, lateral: f64, height: f64) -> DVec3 {
        let f = self.frame(s);
        self.point(s) + f.left * lateral + f.up * height
    }

    /// Yaw (rad) of the direction of travel, 0 = +X, counter-clockwise.
    pub fn heading(&self, s: f64) -> f64 {
        let t = self.tangent(s, 0.5);
        t.y.atan2(t.x)
    }

    /// Signed curvature (1/m), + turning left, over `ds` m either way (2 in the Python's default).
    pub fn curvature(&self, s: f64, ds: f64) -> f64 {
        let (h0, h1) = (self.heading((s - ds).max(0.0)), self.heading((s + ds).min(self.length)));
        (np::py_mod(h1 - h0 + PI, 2.0 * PI) - PI) / (2.0 * ds)
    }

    /// The arc length of the centre line's sample nearest `x`, seen from above.
    pub fn project(&self, x: DVec3) -> f64 {
        let mut best = (f64::INFINITY, 0);
        for (i, p) in self.p.iter().enumerate() {
            let d = (p.truncate() - x.truncate()).length();
            if d < best.0 {
                best = (d, i);
            }
        }
        self.s[best.1]
    }
}

/// What [`gentle_road`] makes.
#[derive(Clone, Copy, Debug)]
pub struct Road {
    pub length: f64,
    pub seed: u64,
    pub max_turn_deg: f64,
    pub leg: f64,
    pub z: f64,
    pub start: [f64; 2],
    pub heading_deg: f64,
}

impl Default for Road {
    fn default() -> Self {
        Road { length: 2000.0, seed: 0, max_turn_deg: 12.0, leg: 250.0, z: 0.0, start: [0.0; 2], heading_deg: -90.0 }
    }
}

/// Control points of a gently curving road: legs of `leg` m, each turning at most `max_turn_deg` (seeded).
pub fn gentle_road(r: &Road) -> Vec<DVec3> {
    let mut rng = Rng::new(r.seed);
    let mut h = r.heading_deg.to_radians();
    let n = ((r.length / r.leg).ceil() as usize).max(2);
    let mut at = DVec3::new(r.start[0], r.start[1], r.z);
    let mut out = vec![at];
    for _ in 0..n {
        h += rng.uniform(-r.max_turn_deg, r.max_turn_deg).to_radians();
        at += r.leg * DVec3::new(h.cos(), h.sin(), 0.0);
        out.push(at);
    }
    out
}

/// Distance travelled (m) and speed (m/s) at each frame from speed keys `[t, m/s]` (clip seconds, linear between keys).
/// `frames` are clip-relative (0 = clip time 0, where the distance is 0); negative ones run before the clip's start.
pub fn speed_profile(keys: &[[f64; 2]], fps: f64, frames: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut keys = keys.to_vec();
    keys.sort_by(|a, b| np::order(a[0], b[0]).then(np::order(a[1], b[1])));
    let (kt, kv): (Vec<f64>, Vec<f64>) = keys.iter().map(|k| (k[0], k[1])).unzip();
    let t: Vec<f64> = frames.iter().map(|f| f / fps).collect();
    let v = np::interp(&t, &kt, &kv);
    let mut s = vec![0.0; t.len()];
    let mut i0 = 0;
    for i in 1..t.len() {
        s[i] = s[i - 1] + 0.5 * (v[i] + v[i - 1]) * (t[i] - t[i - 1]);
        if t[i].abs() < t[i0].abs() {
            i0 = i;
        }
    }
    let base = s[i0];
    s.iter_mut().for_each(|s| *s -= base);
    (s, v)
}
