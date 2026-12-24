//! Tails (docs/design.md: Marionette, tails): light threads tied to her at one end and free at the other (the six a member
//! wears with no control at all, or the pieces a `snip` leaves on her), streaming opposite to her motion through the air
//! and with a wind, floating where gravity is eased out, held where something holds them (her fist, the hand that hauls
//! them in), kept out of her body; settled on the first frame they are seen. The stage samples where they are tied, what
//! holds them and her body's collision shapes, and draws what this returns.
//!
//! The model: a position-based rope per thread, its particles a fixed distance apart (a cotton thread does not stretch).
//! Each substep the particles take gravity (scaled: 0 floats them) and are drawn toward the air's velocity, implicitly (a
//! light thread takes the air's speed in a fraction of a second: `drag`); then rounds of: the tied end on her and each held
//! point on its holder, every segment back to its length (alternate segments, the held side not moving), a little bending
//! stiffness (a thread curves, it does not kink), no particle farther from the tied end than its length of thread; then her
//! body's shapes push the particles out, except the first few centimetres at the tie, which lie on her. The air is a mean
//! wind (constant, or on every frame) and a few travelling ripples (seeded) that the threads fly through: they flutter.
//! `settle` runs the first frame for that long first, in the frame of each tie moving on at its first velocity, so threads
//! seen from their first frame stream as they will (nothing flings).
//!
//! Every thread is on its own, so they are worked out side by side. Within 1e-9 of the Python on a first frame; a rope's
//! last bits grow over a long run.

use super::unit_or;
use crate::maths::{along_points, arclen, whole};
use glam::DVec3;
use mk_base::{np, rng::Rng};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::PI;

const GRAVITY: DVec3 = DVec3::new(0.0, 0.0, -9.81);
pub const SUBSTEPS: usize = 6;
const ITERS: usize = 5;
/// A light thread's air drag (1/s): its fall in still air tops out near 0.7 m/s.
pub const DRAG: f64 = 14.0;
/// Share of an inner particle's offset from its neighbours' midpoint taken out per round.
const BEND: f64 = 0.06;
/// A thread's collision radius (m): its thickness and a hair more.
pub const RADIUS: f64 = 0.004;
/// Metres along a thread from its tie that lie on her: no collisions there.
pub const ROOT_FREE: f64 = 0.07;
/// The travelling ripples' speed (m/s) and wavelength (m): the flutter.
pub const RIPPLE: [f64; 2] = [0.45, 0.7];

/// `n` points evenly along a polyline by its length.
pub fn resample(p: &[DVec3], n: usize) -> Vec<DVec3> {
    let s = arclen(p);
    let whole = s[s.len() - 1];
    if whole < 1e-9 {
        return vec![p[0]; n];
    }
    np::linspace(0.0, whole, n).into_iter().map(|x| along_points(&s, p, x)).collect()
}

/// `n` points of a thread `length` m long laid along a polyline from its first point, going on straight along `way` past
/// its end (or cut short where its length runs out).
pub fn stretched(p: &[DVec3], length: f64, n: usize, way: DVec3) -> Vec<DVec3> {
    let mut p = p.to_vec();
    let have = arc(&p);
    if have < length {
        p.push(p[p.len() - 1] + unit_or(way, -DVec3::Z) * (length - have));
    }
    let s = arclen(&p);
    np::linspace(0.0, length, n).into_iter().map(|x| along_points(&s, &p, x)).collect()
}

/// Metres along a polyline.
pub fn arc(p: &[DVec3]) -> f64 {
    p.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

/// The air's velocity at points and times: a mean wind and [`RIPPLE`]'s travelling waves, divergence-free, carried along
/// with it (seeded).
#[derive(Clone, Debug)]
pub struct Air {
    /// m/s, one for all times or one for each of `ts` (linear between)
    mean: Vec<DVec3>,
    ts: Vec<f64>,
    drift: DVec3,
    waves: [Wave; 4],
}

#[derive(Clone, Copy, Debug, Default)]
struct Wave {
    k: DVec3,
    d: DVec3,
    w: f64,
    phase: f64,
}

impl Air {
    /// A constant wind.
    pub fn still(mean: DVec3, ripple: f64, seed: i64) -> Self {
        Air::new(vec![mean], Vec::new(), ripple, seed)
    }

    /// A wind over the clip seconds `ts`.
    pub fn over(mean: Vec<DVec3>, ts: Vec<f64>, ripple: f64, seed: i64) -> Self {
        assert_eq!(mean.len(), ts.len(), "a wind for each time");
        Air::new(mean, ts, ripple, seed)
    }

    fn new(mean: Vec<DVec3>, ts: Vec<f64>, ripple: f64, seed: i64) -> Self {
        let mut rng = Rng::new(seed as u64);
        fn points(r: Vec<f64>) -> impl Iterator<Item = DVec3> {
            (0..4).map(move |m| DVec3::new(r[3 * m], r[3 * m + 1], r[3 * m + 2]))
        }
        let k: Vec<DVec3> = points(rng.standard_normals(12)).collect();
        let size = rng.uniforms(0.7, 1.4, 4);
        let k: Vec<DVec3> =
            k.into_iter().zip(size).map(|(k, s)| unit_or(k, -DVec3::Z) * (2.0 * PI / RIPPLE[1]) * s).collect();
        let d: Vec<DVec3> = points(rng.standard_normals(12)).zip(&k).map(|(d, k)| k.cross(d)).collect();
        let w = rng.uniforms(1.5, 3.5, 4);
        let phase = rng.uniforms(0.0, 2.0 * PI, 4);
        let drift = mean.iter().sum::<DVec3>() / mean.len() as f64;
        let wave = |m: usize| Wave { k: k[m], d: unit_or(d[m], -DVec3::Z) * ripple / 2.0, w: w[m], phase: phase[m] };
        Air { mean, ts, drift, waves: std::array::from_fn(wave) }
    }

    pub fn mean_at(&self, t: f64) -> DVec3 {
        if self.ts.is_empty() { self.mean[0] } else { along_points(&self.ts, &self.mean, t) }
    }

    /// The air at a time: its mean and where the waves are, for many points.
    fn at(&self, t: f64) -> impl Fn(DVec3) -> DVec3 + '_ {
        let mean = self.mean_at(t);
        move |x| {
            let x = x - self.drift * t;
            self.waves.iter().fold(mean, |v, w| v + (x.dot(w.k) - w.w * t + w.phase).sin() * w.d)
        }
    }

    pub fn velocity(&self, x: DVec3, t: f64) -> DVec3 {
        self.at(t)(x)
    }
}

/// A point of a thread held somewhere on some of the frames.
#[derive(Clone, Copy, Debug)]
pub struct Pinned<'a> {
    pub thread: usize,
    /// metres along it
    pub s: f64,
    /// where, frame by frame
    pub at: &'a [DVec3],
    pub on: &'a [bool],
}

/// Her body's collision shapes on a frame: moves each point `x` whose third value is set out of them by its deepest
/// penetration (a thread is [`RADIUS`] thick), each kind of shape in turn, all measured where the points were.
pub type Push<'a> = dyn Fn(usize, &mut [DVec3], &[bool]) + Sync + 'a;

/// How threads are run.
pub struct Run<'a> {
    /// a scale of the world's gravity, one for all frames or one for each
    pub gravity: &'a [f64],
    pub air: Option<&'a Air>,
    pub pins: &'a [Pinned<'a>],
    pub push: Option<&'a Push<'a>>,
    /// particles a thread
    pub n: usize,
    pub drag: f64,
    /// the first frame is run this long first (s), in the frame of each tie moving on at its first velocity
    pub settle: f64,
    pub substeps: usize,
    pub free: f64,
    /// the threads' first velocity (their ties' without it)
    pub v_init: Option<&'a [DVec3]>,
}

impl Default for Run<'_> {
    fn default() -> Self {
        Run {
            gravity: &[1.0],
            air: None,
            pins: &[],
            push: None,
            n: 40,
            drag: DRAG,
            settle: 0.0,
            substeps: SUBSTEPS,
            free: ROOT_FREE,
            v_init: None,
        }
    }
}

/// One thread as it moves.
struct Rope {
    /// a segment's length
    seg: f64,
    /// how each particle moves: 0 one that is held
    w: Vec<f64>,
    p: Vec<DVec3>,
}

impl Rope {
    /// Rounds of: the tie and the held points where they are held, every segment back to its length (a held side does not
    /// move), a little bending stiffness; then no particle farther from the tie than its thread.
    fn constrain(&mut self, root: DVec3, held: &[(usize, DVec3)]) {
        let n = self.p.len();
        let (p, w) = (&mut self.p[..], &mut self.w[..]);
        w.fill(1.0);
        w[0] = 0.0;
        p[0] = root;
        for &(j, at) in held {
            w[j] = 0.0;
            p[j] = at;
        }
        for _ in 0..ITERS {
            for from in [0, 1] {
                for j in (from..n - 1).step_by(2) {
                    let d = p[j + 1] - p[j];
                    let l = d.length();
                    let c = (l - self.seg) / l.max(1e-9) * d;
                    let sw = (w[j] + w[j + 1]).max(1e-9);
                    p[j] += w[j] / sw * c;
                    p[j + 1] -= w[j + 1] / sw * c;
                }
            }
            // every midpoint from the particles as they were
            let mut before = p[0];
            for j in 1..n - 1 {
                let here = p[j];
                p[j] += BEND * w[j] * (0.5 * (before + p[j + 1]) - here);
                before = here;
            }
        }
        for j in 0..n {
            let d = p[j] - p[0];
            let (l, most) = (d.length(), j as f64 * self.seg);
            if l > most + 1e-6 && w[j] > 0.0 {
                p[j] = p[0] + d * (most / l);
            }
        }
        for &(j, at) in held {
            p[j] = at;
        }
    }
}

/// The points of some threads over the frames at clip seconds `ts`, thread after thread in each frame. `roots` where each
/// is tied (frame after frame), `lengths` how long they are (m). `init` each one's shape on the first frame, a polyline
/// from its root (resampled; one shorter than its thread goes on straight past its end); `None`: it streams from its root
/// along the air going by it.
pub fn simulate(
    ts: &[f64],
    roots: &[DVec3],
    lengths: &[f64],
    init: &[Option<Vec<DVec3>>],
    run: &Run,
) -> Vec<DVec3> {
    let (f, k, n) = (ts.len(), lengths.len(), run.n);
    assert_eq!(roots.len(), f * k, "a tie for every thread on every frame");
    let calm = Air::still(DVec3::ZERO, RIPPLE[0], 0);
    let air = run.air.unwrap_or(&calm);
    let gravity = |i: usize| run.gravity[i.min(run.gravity.len() - 1)];
    let threads: Vec<Vec<DVec3>> = (0..k)
        .into_par_iter()
        .map(|th| {
            let root = |i: usize| roots[i * k + th];
            let length = lengths[th].max(1e-3);
            let seg = length / (n - 1) as f64;
            let pins: Vec<(usize, &Pinned)> = run
                .pins
                .iter()
                .filter(|p| p.thread == th)
                .map(|p| (whole(p.s / seg).clamp(1, n as i64 - 1) as usize, p))
                .collect();
            let collide: Vec<bool> = (0..n).map(|j| j as f64 * seg > run.free).collect();
            let v0 = if f > 1 { (root(1) - root(0)) / (ts[1] - ts[0]).max(1e-6) } else { DVec3::ZERO };
            let gone = |x: DVec3| air.velocity(x, ts[0]) - v0;
            let mut x = match init.get(th).and_then(Option::as_ref) {
                Some(p) => {
                    let way = if p.len() > 1 { p[p.len() - 1] - p[p.len() - 2] } else { gone(root(0)) };
                    stretched(p, length, n, way)
                }
                None => {
                    let way = unit_or(gone(root(0)) + gravity(0) * GRAVITY * 0.05, -DVec3::Z);
                    np::linspace(0.0, length, n).into_iter().map(|s| root(0) + s * way).collect()
                }
            };
            // the last pin that says something of a particle on a frame is the one that holds it there
            let held_on = |i: usize| -> Vec<(usize, DVec3)> {
                pins.iter().filter(|(_, p)| p.on[i]).map(|(j, p)| (*j, p.at[i])).collect()
            };
            held_on(0).into_iter().for_each(|(j, at)| x[j] = at);
            let mut v = vec![run.v_init.map_or(v0, |v| v[th]); n];
            let mut rope = Rope { seg, w: vec![1.0; n], p: x.clone() };
            if run.settle > 0.0 {
                let h = 1.0 / (60.0 * run.substeps as f64);
                let base = root(0);
                let held: Vec<(usize, DVec3)> = held_on(0).into_iter().map(|(j, at)| (j, at - base)).collect();
                x.iter_mut().for_each(|x| *x -= base);
                v.fill(DVec3::ZERO);
                for step in 0..whole(run.settle / h) {
                    let wind = air.at(ts[0] - run.settle + step as f64 * h);
                    for j in 0..n {
                        let pull = gravity(0) * GRAVITY + run.drag * (wind(x[j] + base) - v0);
                        v[j] = (v[j] + h * pull) / (1.0 + h * run.drag);
                        rope.p[j] = x[j] + h * v[j];
                    }
                    rope.constrain(DVec3::ZERO, &held);
                    if let Some(push) = run.push {
                        rope.p.iter_mut().for_each(|p| *p += base);
                        push(0, &mut rope.p, &collide);
                        rope.p.iter_mut().for_each(|p| *p -= base);
                        rope.p[0] = DVec3::ZERO;
                    }
                    for j in 0..n {
                        v[j] = (rope.p[j] - x[j]) / h;
                        x[j] = rope.p[j];
                    }
                }
                x.iter_mut().for_each(|x| *x += base);
                v.iter_mut().for_each(|v| *v += v0);
            }
            let mut out = Vec::with_capacity(f * n);
            out.extend_from_slice(&x);
            let mut held = Vec::with_capacity(pins.len());
            for i in 1..f {
                let dt = ts[i] - ts[i - 1];
                let h = dt / run.substeps as f64;
                for s in 1..=run.substeps {
                    let a = s as f64 / run.substeps as f64;
                    let wind = air.at(ts[i - 1] + a * dt);
                    let r = root(i - 1) * (1.0 - a) + root(i) * a;
                    let g = (gravity(i - 1) * (1.0 - a) + gravity(i) * a) * GRAVITY;
                    held.clear();
                    held.extend(
                        pins.iter().filter(|(_, p)| p.on[i]).map(|(j, p)| (*j, p.at[i - 1] * (1.0 - a) + p.at[i] * a)),
                    );
                    for j in 0..n {
                        v[j] = (v[j] + h * (g + run.drag * wind(x[j]))) / (1.0 + h * run.drag);
                        rope.p[j] = x[j] + h * v[j];
                    }
                    rope.constrain(r, &held);
                    if let Some(push) = run.push {
                        push(i, &mut rope.p, &collide);
                        rope.p[0] = r;
                    }
                    for j in 0..n {
                        v[j] = (rope.p[j] - x[j]) / h;
                        x[j] = rope.p[j];
                    }
                }
                out.extend_from_slice(&x);
            }
            out
        })
        .collect();
    let mut out = Vec::with_capacity(f * k * n);
    for i in 0..f {
        threads.iter().for_each(|t| out.extend_from_slice(&t[i * n..(i + 1) * n]));
    }
    out
}

/// What a run came to.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Report {
    /// the most any thread is longer than its length (held at both ends by more than it reaches, it stretches straight)
    pub stretch_pct_max: f64,
    pub points: usize,
}

/// The report of [`simulate`]'s points, `n` a thread.
pub fn report(out: &[DVec3], lengths: &[f64], n: usize) -> Report {
    let longer = out.chunks_exact(n).zip(lengths.iter().cycle()).map(|(p, l)| arc(p) / l.max(1e-9) - 1.0);
    let most = longer.fold(f64::NEG_INFINITY, f64::max);
    Report { stretch_pct_max: np::py_round(most * 100.0, 2), points: n }
}
