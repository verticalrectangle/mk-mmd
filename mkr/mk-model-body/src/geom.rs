//! The body's curves (`body_geom.py`): monotone splines, limb paths with smoothed corners.

use glam::{DMat3, DVec3};
use mk_base::np::searchsorted_right;
use mk_geo::num::unit_or;
use std::f64::consts::PI;

pub fn unit(v: DVec3) -> DVec3 {
    unit_or(v, 1e-12)
}

pub fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The part of `v` across the unit vector `t`, made a unit vector.
pub fn across(v: DVec3, t: DVec3) -> DVec3 {
    unit(v - t.dot(v) * t)
}

/// The segment of `xs` that `x` lies in, the last one for its end.
fn segment(xs: &[f64], x: f64) -> usize {
    searchsorted_right(xs, x).saturating_sub(1).min(xs.len() - 2)
}

/// A monotone cubic through knots (Fritsch-Carlson, as scipy's `PchipInterpolator`), held beyond its ends.
#[derive(Clone, Debug)]
pub struct Pchip {
    x: Vec<f64>,
    y: Vec<f64>,
    slope: Vec<f64>,
}

impl Pchip {
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Pchip {
        let n = x.len();
        assert!(n >= 2 && y.len() == n, "pchip needs two knots");
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let d: Vec<f64> = y.windows(2).zip(&h).map(|(w, h)| (w[1] - w[0]) / h).collect();
        let end = |h0: f64, h1: f64, d0: f64, d1: f64| {
            let e = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            if e * d0 <= 0.0 {
                0.0
            } else if d0 * d1 <= 0.0 && e.abs() > 3.0 * d0.abs() {
                3.0 * d0
            } else {
                e
            }
        };
        let slope = (0..n)
            .map(|k| match k {
                _ if n == 2 => d[0],
                0 => end(h[0], h[1], d[0], d[1]),
                k if k == n - 1 => end(h[n - 2], h[n - 3], d[n - 2], d[n - 3]),
                k if d[k - 1] * d[k] > 0.0 => {
                    let (a, b) = (2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]);
                    (a + b) / (a / d[k - 1] + b / d[k])
                }
                _ => 0.0,
            })
            .collect();
        Pchip { x, y, slope }
    }

    pub fn at(&self, x: f64) -> f64 {
        let x = x.clamp(self.x[0], self.x[self.x.len() - 1]);
        let i = segment(&self.x, x);
        let h = self.x[i + 1] - self.x[i];
        let t = (x - self.x[i]) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.y[i]
            + (t3 - 2.0 * t2 + t) * h * self.slope[i]
            + (-2.0 * t3 + 3.0 * t2) * self.y[i + 1]
            + (t3 - t2) * h * self.slope[i + 1]
    }

    /// The same, continued straight beyond both ends.
    pub fn at_or_on(&self, x: f64) -> f64 {
        let n = self.x.len();
        let on = |i: usize, end: usize| self.y[end] + (x - self.x[end]) * (self.y[i + 1] - self.y[i]) / (self.x[i + 1] - self.x[i]);
        if x < self.x[0] {
            on(0, 0)
        } else if x > self.x[n - 1] {
            on(n - 2, n - 1)
        } else {
            self.at(x)
        }
    }
}

/// Where a point stands on a polyline.
#[derive(Clone, Copy, Debug)]
pub enum Ends {
    /// Points beyond an end belong to it.
    Held,
    /// The first and last segments run on.
    Open,
}

/// A polyline through joints whose direction turns from one segment's to the next within `blend` of each joint. Beyond its
/// ends it continues straight.
#[derive(Clone, Debug)]
pub struct Chain {
    pub points: Vec<DVec3>,
    dirs: Vec<DVec3>,
    pub lengths: Vec<f64>,
    /// Arclength at every point.
    pub s: Vec<f64>,
    blend: f64,
}

impl Chain {
    pub fn new(points: Vec<DVec3>, blend: f64) -> Chain {
        let steps: Vec<DVec3> = points.windows(2).map(|w| w[1] - w[0]).collect();
        let lengths: Vec<f64> = steps.iter().map(|d| d.length()).collect();
        let mut s = vec![0.0];
        for l in &lengths {
            s.push(s[s.len() - 1] + l);
        }
        Chain { dirs: steps.iter().zip(&lengths).map(|(d, l)| *d / *l).collect(), points, lengths, s, blend }
    }

    pub fn length(&self) -> f64 {
        self.s[self.s.len() - 1]
    }

    /// The first segment's direction.
    pub fn start(&self) -> DVec3 {
        self.dirs[0]
    }

    pub fn point(&self, s: f64) -> DVec3 {
        let i = segment(&self.s, s.clamp(0.0, self.length()));
        self.points[i] + self.dirs[i] * (s - self.s[i])
    }

    pub fn tangent(&self, s: f64) -> DVec3 {
        let s = s.clamp(0.0, self.length());
        let mut t = self.dirs[segment(&self.s, s)];
        for j in 1..self.dirs.len() {
            let w = self.blend.min(0.5 * self.lengths[j - 1]).min(0.5 * self.lengths[j]);
            if (s - self.s[j]).abs() < w {
                let u = smoothstep((s - (self.s[j] - w)) / (2.0 * w).max(1e-9));
                t = unit(self.dirs[j - 1] * (1.0 - u) + self.dirs[j] * u);
            }
        }
        unit(t)
    }

    /// Arclength of the polyline's nearest point.
    pub fn nearest(&self, p: DVec3, ends: Ends) -> f64 {
        let last = self.dirs.len() - 1;
        let (mut best, mut out) = (f64::INFINITY, 0.0);
        for (j, (a, d)) in self.points.iter().zip(&self.dirs).enumerate() {
            let (lo, hi) = match ends {
                Ends::Open => (
                    if j == 0 { f64::NEG_INFINITY } else { 0.0 },
                    if j == last { f64::INFINITY } else { self.lengths[j] },
                ),
                Ends::Held => (0.0, self.lengths[j]),
            };
            let t = (p - *a).dot(*d).clamp(lo, hi);
            let off = p.distance_squared(*a + t * *d);
            if off < best {
                (best, out) = (off, self.s[j] + t);
            }
        }
        out
    }
}

/// The path through `points` with each inner corner of a radius above nothing turned into an arc, a point every `step`.
pub fn fillet(points: &[DVec3], radii: &[f64], step: f64) -> Vec<DVec3> {
    let mut out = vec![points[0]];
    for (w, &radius) in points.windows(3).zip(&radii[1..]) {
        let [a, b, c] = [w[0], w[1], w[2]];
        let (u, v) = (unit(a - b), unit(c - b));
        let inside = u.dot(v).clamp(-1.0, 1.0).acos();
        if radius <= 0.0 || inside > PI - 1e-3 {
            out.push(b);
            continue;
        }
        let half = (inside / 2.0).tan();
        let d = (radius / half).min(0.5 * a.distance(b)).min(0.5 * c.distance(b));
        let r = d * half;
        let center = b + unit(u + v) * (r / (inside / 2.0).sin());
        let (e0, e1) = (unit(b + u * d - center), unit(b + v * d - center));
        let sweep = e0.dot(e1).clamp(-1.0, 1.0).acos();
        let k = ((sweep * r / step).ceil() as usize).max(2);
        let axis = unit(e0.cross(e1));
        out.extend((0..=k).map(|i| center + DMat3::from_axis_angle(axis, sweep * i as f64 / k as f64) * (e0 * r)));
    }
    out.push(points[points.len() - 1]);
    out
}

/// The place of the largest value, the first of equals; None when there is none.
pub fn argmax(v: impl IntoIterator<Item = f64>) -> Option<usize> {
    let mut best = None;
    for (i, v) in v.into_iter().enumerate() {
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|b| b.0)
}
