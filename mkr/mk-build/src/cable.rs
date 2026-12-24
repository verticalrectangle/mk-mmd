//! A cable hanging from a point to the floor (a guitar lead from its jack): the control points of a soft curve.
//!
//! The cord leaves its socket along `top_dir`, bends down under its own weight, falls to the floor in a lazy S (it swings
//! out toward `tail` a little as it falls) and lies on the floor trailing away along `tail`. Heights are over `floor_z`;
//! the cord's centre line never goes below `floor_z + radius`. The build makes a round cord along these points and the
//! sim stage swings the whole cord from this shape. Within 1e-9 of the Python.

use crate::maths::whole;
use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::np;
use std::f64::consts::PI;

fn unit_or(v: DVec3, fallback: DVec3) -> DVec3 {
    let n = v.length();
    if n > 1e-9 { v / n } else { fallback }
}

/// Points of a cord lying on the floor from `f` to `f + tail * tail_len` in loose curves, `slack` (a share) longer than
/// the straight run: a wave about every 0.9 m, flat where it leaves `f` and where it ends, wide enough for the length
/// asked for (a cord thrown on a floor is never straight, and the slack is what a wearer steps and turns in).
pub fn lie(f: DVec3, tail: DVec3, side: DVec3, tail_len: f64, slack: f64) -> Vec<DVec3> {
    let waves = whole(tail_len / 0.9).max(1) as usize;
    let at: Vec<(f64, f64)> = np::linspace(0.0, 1.0, 8 * waves + 1)[1..]
        .iter()
        .map(|&s| (s, (2.0 * PI * waves as f64 * s).sin() * (PI * s).sin().sqrt()))
        .collect();
    let point = |a: f64, (s, shape): (f64, f64)| f + tail * (s * tail_len) + side * (a * shape);
    let over = |a: f64| {
        let mut prev = f;
        let steps: Vec<f64> = at
            .iter()
            .map(|&k| {
                let p = point(a, k);
                let d = (p - prev).length();
                prev = p;
                d
            })
            .collect();
        np::sum(&steps) / tail_len - 1.0
    };
    let mut a = 0.0;
    if slack > 0.0 {
        let (mut lo, mut hi) = (0.0, tail_len);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if over(mid) < slack { lo = mid } else { hi = mid }
        }
        a = 0.5 * (lo + hi);
    }
    at.iter().map(|&k| point(a, k)).collect()
}

/// How a cord hangs (metres).
#[derive(Clone, Copy, Debug)]
pub struct Hang {
    /// where the cord leaves the plug
    pub top: DVec3,
    /// the way it leaves (the horizontal part is how it first swings out)
    pub top_dir: DVec3,
    pub floor_z: f64,
    /// the horizontal direction it trails away along on the floor
    pub tail: [f64; 2],
    pub radius: f64,
    /// how far it goes straight on before it bends down
    pub out: f64,
    /// sideways swing of the fall (the S)
    pub sway: f64,
    /// how far from under the jack it meets the floor, along `tail`
    pub reach: f64,
    /// how far along `tail` it lies on the floor
    pub tail_len: f64,
    /// the share more cord than that run lying there, in loose curves ([`lie`])
    pub slack: f64,
}

impl Hang {
    pub fn new(top: DVec3, top_dir: DVec3, floor_z: f64) -> Self {
        Hang {
            top,
            top_dir,
            floor_z,
            tail: [0.0, 1.0],
            radius: 0.0032,
            out: 0.05,
            sway: 0.035,
            reach: 0.12,
            tail_len: 0.9,
            slack: 0.15,
        }
    }
}

/// Control points from the plug to the far end on the floor.
pub fn hang(h: &Hang) -> Result<Vec<DVec3>> {
    let t = h.top;
    let d = unit_or(h.top_dir, -DVec3::Z);
    let tail = unit_or(DVec3::new(h.tail[0], h.tail[1], 0.0), DVec3::Y);
    let side = DVec3::new(-tail.y, tail.x, 0.0);
    let dh = DVec3::new(d.x, d.y, 0.0);
    let dh = if dh.length() > 1e-6 { dh / dh.length() } else { tail };
    let z_f = h.floor_z + h.radius;
    let height = t.z - z_f;
    if height <= 0.05 {
        bail!("the jack is {:.0} mm above the floor: no room for a hanging cable", height * 1000.0);
    }
    let p1 = t + d * h.out;
    let p2 = p1 + dh * 0.04 + DVec3::new(0.0, 0.0, -0.10);
    let f = DVec3::new(t.x, t.y, z_f) + dh * 0.03 + tail * h.reach;
    let mid1 = (p2 + f) / 2.0 + side * h.sway;
    let mid2 = (0.5 * (p2 + f) - side * h.sway * 0.4).truncate().extend(z_f + 0.12 * height);
    let mut p = vec![t, p1, p2, mid1, mid2, f];
    p.extend(lie(f, tail, side, h.tail_len, h.slack));
    p[1..].iter_mut().for_each(|p| p.z = p.z.max(z_f));
    Ok(p)
}

/// Polyline length of control points (a lower bound of the curve's length).
pub fn length(points: &[DVec3]) -> f64 {
    np::sum(&points.windows(2).map(|w| (w[1] - w[0]).length()).collect::<Vec<_>>())
}
