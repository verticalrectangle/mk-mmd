//! Outlines as scissors cut them, and the brass split pin that holds two papers together: the parts of the Python's
//! `props/parent_cutout_layout.py` that every paper prop shares. Outlines are closed polygons of (x, z), counter-clockwise.
//! Choices (which points a cut keeps) are grade A, positions grade B.

use crate::slab;
use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::rng::Rng;
use mk_geo::shell::{LatheOpts, PanelOpts, lathe, rounded_panel, rrect};
use mk_geo::{Mesh, merge};
use std::f64::consts::{PI, TAU};

/// A brad's head radius, dome height, shank radius.
pub const BRAD: (f64, f64, f64) = (0.034, 0.012, 0.0055);
/// Its two legs, flattened on the back: length, width, thickness.
pub const PRONG: (f64, f64, f64) = (0.085, 0.016, 0.0018);

/// Outward unit normals at the vertices of the counter-clockwise closed polygon.
pub fn normals(p: &[DVec2]) -> Vec<DVec2> {
    let unit = |v: DVec2| v / v.length().max(1e-12);
    let mut before = unit(p[0] - p[p.len() - 1]);
    slab::edges(p)
        .map(|(a, b)| {
            let after = unit(b - a);
            let t = unit(after + before);
            before = after;
            DVec2::new(t.y, -t.x)
        })
        .collect()
}

/// (i, j, t) for every two edges i < j of the closed polygon that are not neighbours and cross (edge k runs from point k
/// to the next; t is where along edge i): an outline that crosses itself has some.
pub fn crossings(p: &[DVec2]) -> Vec<(usize, usize, f64)> {
    let n = p.len();
    let edge: Vec<(DVec2, DVec2)> = slab::edges(p).collect();
    let boxes: Vec<(DVec2, DVec2)> = edge.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    let mut out = Vec::new();
    for i in 0..n {
        let ((a, b), (lo, hi)) = (edge[i], boxes[i]);
        for j in i + 2..n {
            let (l, h) = boxes[j];
            if lo.x > h.x || l.x > hi.x || lo.y > h.y || l.y > hi.y || (i == 0 && j == n - 1) {
                continue;
            }
            let (r, s, q) = (b - a, edge[j].1 - edge[j].0, edge[j].0 - a);
            let den = r.perp_dot(s);
            if den.abs() <= 1e-18 {
                continue;
            }
            let (t, u) = (q.perp_dot(s) / den, q.perp_dot(r) / den);
            if t > 0.0 && t < 1.0 && u > 0.0 && u < 1.0 {
                out.push((i, j, t));
            }
        }
    }
    out
}

/// The outer loop of a closed polygon that crosses itself: an offset outline's swallowtails at concave turns and the loops
/// of gaps it closes are cut away. The outline starts on its outer loop, at an extreme point.
///
/// Panics when it does not come apart into one loop: the outlines are the props' own drawings, never a user's.
pub fn untangle(p: &[DVec2]) -> Vec<DVec2> {
    let mut p = p.to_vec();
    for _ in 0..64 {
        let mut start = 0;
        for (i, q) in p.iter().enumerate() {
            if q.x + 0.37 * q.y > p[start].x + 0.37 * p[start].y {
                start = i;
            }
        }
        p.rotate_left(start);
        let mut cr = crossings(&p);
        if cr.is_empty() {
            return p;
        }
        cr.sort_by_key(|&(i, j, _)| (i, std::cmp::Reverse(j)));
        let mut out = Vec::with_capacity(p.len());
        let (mut start, mut last) = (0, None); // the outermost loops that do not overlap, all at once
        for (i, j, t) in cr {
            if last.is_none_or(|l| i > l) {
                out.extend_from_slice(&p[start..=i]);
                out.push(p[i] + t * (p[(i + 1) % p.len()] - p[i]));
                (start, last) = (j + 1, Some(j));
            }
        }
        out.extend_from_slice(&p[start..]);
        p = out;
    }
    panic!("parent_cutout: an outline does not come apart into one loop")
}

/// Points about every `step` metres along the closed polygon, from its first point (8 or more).
pub fn resample(p: &[DVec2], step: f64) -> Vec<DVec2> {
    slab::resample_closed(p, step, 8)
}

/// The closed polygon with every edge cut into pieces no longer than `step`, its vertices kept.
pub fn subdivide(p: &[DVec2], step: f64) -> Vec<DVec2> {
    let mut out = Vec::with_capacity(2 * p.len());
    for (a, b) in slab::edges(p) {
        let e = b - a;
        let k = pieces(e.length(), step);
        out.extend((0..k).map(|i| a + e * (i as f64 / k as f64)));
    }
    out
}

fn pieces(length: f64, step: f64) -> usize {
    ((length / step).ceil() as usize).max(1)
}

/// The closed polygon relaxed `passes` times toward its neighbours' midpoints by the share `k` (0.5 is usual): corners
/// round off.
pub fn smooth(p: &[DVec2], passes: usize, k: f64) -> Vec<DVec2> {
    let (mut p, n) = (p.to_vec(), p.len());
    let mut next = p.clone();
    for _ in 0..passes {
        for i in 0..n {
            next[i] = (1.0 - k) * p[i] + k * 0.5 * (p[(i + n - 1) % n] + p[(i + 1) % n]);
        }
        std::mem::swap(&mut p, &mut next);
    }
    p
}

/// The closed polygon grown by `d` (negative: shrunk) along its vertex normals, a round join (an arc every `join` degrees;
/// 12 is usual) where it turns sharply on the side it grows to, its loops cut away. Counter-clockwise.
pub fn offset(p: &[DVec2], d: f64, join: f64) -> Vec<DVec2> {
    let p = slab::ccw(p);
    let (n, join) = (p.len(), join.to_radians());
    let normal = normals(&p);
    let facing = |e: DVec2| (-e.x).atan2(e.y); // the angle of an edge's outward normal
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        let a0 = facing(p[i] - p[(i + n - 1) % n]);
        let turn = np::py_mod(facing(p[(i + 1) % n] - p[i]) - a0 + PI, TAU) - PI; // > 0 where the outline bends left
        if 1f64.copysign(d) * turn > join {
            let k = (turn.abs() / join).ceil() as usize + 1;
            out.extend(np::linspace(0.0, 1.0, k).into_iter().map(|u| p[i] + d * DVec2::from_angle(a0 + turn * u)));
        } else {
            out.push(p[i] + d * normal[i]);
        }
    }
    slab::ccw(&untangle(&out))
}

/// How a pair of scissors cuts.
#[derive(Clone, Copy, Debug)]
pub struct Snips {
    /// The longest straight snip (they vary), and the shortest.
    pub snip: f64,
    pub least: f64,
    /// A snip turns at most this many degrees of the curve.
    pub turn: f64,
    /// A snip's joint lies up to this far off the line (less on short snips).
    pub wobble: f64,
    /// The points inside a snip sag in by this, so no three points of the ring lie in a line and a Delaunay fill keeps
    /// every edge of a slightly concave run.
    pub sag: f64,
}

impl Default for Snips {
    fn default() -> Self {
        Snips { snip: 0.08, least: 0.004, turn: 7.0, wobble: 0.0016, sag: 0.00025 }
    }
}

/// The smooth closed outline as scissors cut it: straight snips, cut into pieces no longer than `step`.
pub fn scissor(p: &[DVec2], seed: u64, step: f64, o: Snips) -> Vec<DVec2> {
    let p = slab::ccw(&resample(p, 0.003));
    let n = p.len();
    let edge = |i: usize| p[(i + 1) % n] - p[i];
    let mut rng = Rng::new(seed);
    let mut limit = || o.snip * rng.uniform(0.6, 1.3);
    let mut q = Vec::with_capacity(n / 4 + 4);
    q.push(p[0]);
    let (mut s, mut bend, mut lim) = (0.0, 0.0, limit());
    let mut angle = edge(0).y.atan2(edge(0).x);
    for i in 1..n {
        let next = edge(i).y.atan2(edge(i).x);
        s += edge(i - 1).length();
        bend += (np::py_mod(next - angle + PI, TAU) - PI).abs().to_degrees();
        angle = next;
        if s >= o.least && (s >= lim || bend >= o.turn) {
            q.push(p[i]);
            (s, bend, lim) = (0.0, 0.0, limit());
        }
    }
    if q.len() > 3 && (q[q.len() - 1] - p[0]).length() < o.least {
        q.pop();
    }
    let normal = normals(&q);
    let len: Vec<f64> = slab::edges(&q).map(|(a, b)| (b - a).length()).collect();
    for i in 0..q.len() {
        let short = len[i].min(len[(i + q.len() - 1) % q.len()]);
        q[i] += normal[i] * (rng.uniform(-o.wobble, o.wobble) * (short / 0.02).clamp(0.0, 1.0));
    }
    let mut out = subdivide(&q, step);
    let normal = normals(&out);
    let mut at = 0;
    for (a, b) in slab::edges(&q) {
        let k = pieces((b - a).length(), step);
        for i in at + 1..at + k {
            out[i] -= o.sag * normal[i]; // the snips' joints stay where they are
        }
        at += k;
    }
    out
}

/// A paper fastener in the card's frame: its domed head on the paper at `y_head` at `at` (x, z), the shank through to the
/// card's back at `y_back`, the two legs spread flat on the back, up and down.
pub fn brad(at: DVec2, y_head: f64, y_back: f64, mat: u16) -> Mesh {
    let (r, h, rs) = BRAD;
    let depth = y_back - y_head;
    let mut profile = Vec::with_capacity(14);
    profile.extend([(0.0, -depth), (rs, -depth), (rs, -0.0005), (r - 0.003, -0.0005), (r - 0.0005, 0.0003)].map(DVec2::from));
    profile.extend(np::linspace(0.0, 90.0, 9).into_iter().map(|a| {
        let (s, c) = a.to_radians().sin_cos();
        DVec2::new(r * c, 0.0015 + (h - 0.0015) * s)
    }));
    let head = lathe(&profile, LatheOpts { seg: 32, mat, ..Default::default() }).rot(90.0, 0.0, 0.0); // its axis to the front
    let (l, w, t) = PRONG;
    let leg = rounded_panel(&rrect(w, l, 0.4 * w, 3), t, PanelOpts { r_edge: 0.0008, mat, ..Default::default() });
    let legs = [1.0, -1.0].map(|s| {
        leg.clone().rot(-90.0, 0.0, 0.0).moved(DVec3::new(0.0, depth - 0.0004, s * (0.5 * l + rs)))
    });
    merge([&head, &legs[0], &legs[1]]).moved(DVec3::new(at.x, y_head, at.y))
}
