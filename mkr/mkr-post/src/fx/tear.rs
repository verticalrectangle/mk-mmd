//! tear: the old shot torn in two down a ragged line and thrown off the new one (tear, tear;
//! shaders/fx_tear.wgsl). The rip, its white paper edge and fibres are made once from the seed; on each frame both
//! halves are carried by their hinge and their torn edges bow up behind the running rip.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::rng::{PyRandom, Rng};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::kit::{self, Plate, Poly, SheetShadow, Source};
use super::lines::{self, Shape};
use super::sheet3d as s3;
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_tear", include_str!("../shaders/fx_tear.wgsl"));
const STEP: f64 = 0.004;
const OCTAVES: [(f64, f64); 3] = [(0.07, 1.0), (0.022, 0.45), (0.008, 0.22)];
const FRINGE: f64 = 0.02;
const OPEN: f64 = 0.16;
const TILT: f64 = 35.0;
const THROW: f64 = 0.6;
const SWING: f64 = 170.0;
const BOW: [f64; 2] = [0.03, 0.3];
const CRUMBS: usize = 26;
const GRAVITY: f64 = 2.5;
const GRIP: [f64; 2] = [0.09, 0.11];
const FIBRE_REACH: f64 = 0.02;
const PIVOT_OUT: f64 = 0.1;
const FIBRE: [f64; 3] = [0.004, 0.011, 0.03];
const FIBRE_EVERY: f64 = 0.0018;
const FLAP: [f64; 3] = [0.05, 0.004, 0.009];
const PAPER_SHADE: f64 = 0.94;
const AMBIENT: f64 = 0.7;

/// The transition (tear's normalised entry) on its frame `k` of `n`: the rip's middle (shares of the frame),
/// its angle, whether it runs from the bottom, how ragged it is, how long it runs (s), the paper and the shadow's ink.
#[derive(Debug, Clone, Deserialize)]
pub struct Tear {
    pub center: [f64; 2],
    pub angle: f64,
    #[serde(rename = "from")]
    pub from: String,
    pub jag: f64,
    pub run: f64,
    pub seed: i64,
    pub shadow: f64,
    pub back: [f32; 3],
    pub ink: [f32; 3],
    pub k: i64,
    pub n: i64,
    pub fps: f64,
    #[serde(default)]
    pub plate: Plate,
}

type P2 = [f64; 2];

/// The rip: its middle, the ways along and across it, how far it runs, and at every `step` of it how far off the line it
/// is and how wide the paper shows (px).
struct Rip {
    w: f64,
    h: f64,
    s: f64,
    o: P2,
    d: P2,
    e: P2,
    l0: f64,
    l1: f64,
    step: f64,
    first: f64,
    q: Vec<f64>,
    fringe: Vec<f64>,
}

/// How the halves lie on a frame (tear.state).
struct State {
    front: f64,
    turn: [f64; 2],
    tilt: f64,
    throw: [f64; 2],
    lift: f64,
    /// How far the bow has grown (0.35 .. 1).
    grown: f64,
}

fn noise(rng: &mut PyRandom, n: usize, spacing: f64, step: f64) -> Vec<f64> {
    let knots: Vec<f64> = (0..(n as f64 * step / spacing) as usize + 3).map(|_| rng.uniform(-1.0, 1.0)).collect();
    (0..n).map(|i| {
        let t = i as f64 * step / spacing;
        let k = t as usize;
        knots[k] + (knots[k + 1] - knots[k]) * (t - k as f64)
    }).collect()
}

impl Rip {
    fn to_line(&self, p: P2) -> P2 {
        let v = [p[0] - self.o[0], p[1] - self.o[1]];
        [v[0] * self.d[0] + v[1] * self.d[1], v[0] * self.e[0] + v[1] * self.e[1]]
    }

    fn on_frame(&self, l: f64, q: f64) -> P2 {
        [self.o[0] + l * self.d[0] + q * self.e[0], self.o[1] + l * self.d[1] + q * self.e[1]]
    }

    fn sample(&self, v: &[f64], l: f64) -> f64 {
        let t = (l - self.first) / self.step;
        if t <= 0.0 {
            return v[0];
        }
        if t >= (v.len() - 1) as f64 {
            return v[v.len() - 1];
        }
        let k = t as usize;
        v[k] + (v[k + 1] - v[k]) * (t - k as f64)
    }

    fn corners(&self) -> [P2; 4] {
        let (w, h) = (self.w, self.h);
        [[-0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5]]
    }

    /// The outline of a half (`sign` 1 a, -1 b), its fringe with it.
    fn outline(&self, sign: f64) -> Vec<P2> {
        let mut out: Vec<P2> = self.q.iter().zip(&self.fringe).enumerate()
            .map(|(i, (q, f))| self.on_frame(self.first + i as f64 * self.step, q + sign * f.abs())).collect();
        out.extend(self.corners().into_iter().filter(|&c| {
            let [l, q] = self.to_line(c);
            sign * q > sign * self.sample(&self.q, l)
        }));
        out
    }

    /// A half's hinge: its pivot outside the frame, the way from it to the hand, the way it is thrown.
    fn hinge(&self, sign: f64) -> (P2, P2, P2) {
        let l = self.l0 + GRIP[0] * self.s;
        let g = self.on_frame(l, self.sample(&self.q, l) + sign * GRIP[1] * self.s);
        let mut best = (f64::MIN, [0.0; 2]);
        for c in self.corners() {
            let [l, q] = self.to_line(c);
            let key = l + 0.25 * sign * q;
            if sign * q > 0.0 && key > best.0 {
                best = (key, c);
            }
        }
        let by = PIVOT_OUT * self.s;
        let p = best.1.map(|v| v + if v > 0.0 { by } else { -by });
        let n = (g[0] - p[0]).hypot(g[1] - p[1]);
        let c = [(self.w - 1.0) / 2.0, (self.h - 1.0) / 2.0];
        let m = (p[0] - c[0]).hypot(p[1] - c[1]);
        (p, [(g[0] - p[0]) / n, (g[1] - p[1]) / n], [(p[0] - c[0]) / m, (p[1] - c[1]) / m])
    }

    /// Where a point of a half is on the frame.
    fn place(&self, half: usize, p: P2, st: &State, hinge: &(P2, P2, P2)) -> P2 {
        let sign = if half == 0 { 1.0 } else { -1.0 };
        let [l, mut q] = self.to_line(p);
        let r = sign * (q - self.sample(&self.q, l));
        let open = if l >= st.front { 0.0 } else {
            0.5 * OPEN * self.s * ((st.front - l) / (self.l1 - self.l0)).powf(0.8)
        };
        let behind = ((st.front - l) / (0.2 * (self.l1 - self.l0))).clamp(0.0, 1.0);
        let bow = BOW[0] * self.s * behind * st.grown;
        q += sign * (open + bow * if r <= 0.0 { 1.0 } else { (1.0 - r / (BOW[1] * self.s)).max(0.0).powi(2) });
        let p = self.on_frame(l, q);
        let (pv, u0, out) = hinge;
        let (sa, ca) = st.turn[half].sin_cos();
        let (dx, dy) = (p[0] - pv[0], p[1] - pv[1]);
        let (dx, dy) = (dx * ca - dy * sa, dx * sa + dy * ca);
        let u = [u0[0] * ca - u0[1] * sa, u0[0] * sa + u0[1] * ca];
        let (along, across) = (dx * u[0] + dy * u[1], -dx * u[1] + dy * u[0]);
        let (sb, cb) = st.tilt.sin_cos();
        let at = |i: usize, v: f64| pv[i] + out[i] * st.throw[half] + along * cb * u[i] + across * v;
        s3::project([at(0, -u[1]), at(1, u[0]), along * sb], self.w, self.h).0
    }
}

impl Tear {
    fn rip(&self, w: f64, h: f64) -> Rip {
        let a = self.angle.to_radians();
        let mut d = [-a.sin(), a.cos()];
        if self.from == "bottom" {
            d = [-d[0], -d[1]];
        }
        let s = w.min(h);
        let mut r = Rip { w, h, s, o: [self.center[0] * w - 0.5, self.center[1] * h - 0.5], d, e: [-d[1], d[0]], l0: 0.0,
                          l1: 0.0, step: STEP * s, first: 0.0, q: Vec::new(), fringe: Vec::new() };
        let ls = r.corners().map(|c| r.to_line(c)[0]);
        (r.l0, r.l1) = (ls.iter().copied().fold(f64::MAX, f64::min), ls.iter().copied().fold(f64::MIN, f64::max));
        let step = r.step;
        let n = ((r.l1 - r.l0 + 4.0 * step) / step).ceil() as usize + 1;
        let mut rng = PyRandom::from_text(&format!("tear:{}", self.seed));
        let total: f64 = OCTAVES.iter().map(|o| o.1).sum();
        r.q = vec![0.0; n];
        for (spacing, weight) in OCTAVES {
            for (q, v) in r.q.iter_mut().zip(noise(&mut rng, n, spacing * s, step)) {
                *q += v * weight / total * self.jag * s;
            }
        }
        let side = noise(&mut rng, n, 0.05 * s, step);
        let fine = noise(&mut rng, n, 0.006 * s, step);
        r.fringe = side.iter().zip(&fine).map(|(a, b)| FRINGE * s * (0.75 * a + 0.25 * b)).collect();
        r.first = r.l0 - 2.0 * step;
        r
    }

    fn run_frames(&self) -> i64 {
        kit::round(self.run * self.fps).min(self.n - 1).max(1)
    }

    fn state(&self, r: &Rip, k: i64) -> State {
        let nr = self.run_frames();
        let grown = 0.35 + 0.65 * ((k + 1) as f64 / self.n as f64).powf(0.8);
        if k < nr {
            let u = (k + 1) as f64 / nr as f64;
            return State { front: r.l0 + (r.l1 - r.l0 + 2.0) * u.powf(1.2), turn: [0.0; 2], tilt: 0.0, throw: [0.0; 2],
                           lift: 0.02 * r.s * u, grown };
        }
        let e = ((k - nr + 1) as f64 / (self.n - nr) as f64).powf(1.4);
        let (turn, throw) = self.swing(r);
        State { front: r.l1 + 2.0, turn: [-turn[0] * e, turn[1] * e], tilt: TILT.to_radians() * e,
                throw: throw.map(|v| v * e.powf(1.6)), lift: 0.02 * r.s, grown }
    }

    /// How far each half turns and is thrown by the window's end: the least that takes it out of the frame.
    fn swing(&self, r: &Rip) -> ([f64; 2], [f64; 2]) {
        let m = (FIBRE_REACH + BOW[0]) * r.s;
        let (mut turns, mut throws) = ([SWING.to_radians(); 2], [THROW * r.s; 2]);
        for half in 0..2 {
            let sign = if half == 0 { 1.0 } else { -1.0 };
            let pts = r.outline(sign);
            let hinge = r.hinge(sign);
            for step in 1..=50 {
                let s = step as f64 / 50.0;
                let (turn, throw) = (s * SWING.to_radians(), s * THROW * r.s);
                // the reference asks where the halves are with no bow
                let st = State { front: r.l1 + 2.0, turn: [-turn, turn], tilt: TILT.to_radians(), throw: [throw; 2], lift: 0.0,
                                 grown: 0.0 };
                let seen: Vec<P2> = pts.iter().map(|&p| r.place(half, p, &st, &hinge)).collect();
                let b = bounds(&seen);
                if b[2] < -1.0 - m || b[0] > r.w + m || b[3] < -1.0 - m || b[1] > r.h + m {
                    (turns[half], throws[half]) = (turn, throw);
                    break;
                }
            }
        }
        (turns, throws)
    }

    /// The fibres standing out of each torn edge (tear._fibres), as shapes with 3 fractional bits.
    fn fibres(&self, r: &Rip) -> [Vec<Shape>; 2] {
        let s = r.s;
        let mut rng = Rng::new((self.seed + 7919) as u64);
        let n_line = r.q.len();
        let last = r.first + (n_line - 1) as f64 * r.step;
        let n = ((last - r.first) / (FIBRE_EVERY * s)) as usize;
        let width = kit::round(s / 1080.0).max(1);
        let near = |p: P2| -20.0 < p[0] && p[0] < r.w + 20.0 && -20.0 < p[1] && p[1] < r.h + 20.0;
        [1.0, -1.0].map(|sign| {
            let mut out = Vec::new();
            let mut at = rng.uniforms(r.first, last, n);
            at.sort_by(f64::total_cmp);
            let long = rng.randoms(n);
            let a = rng.uniforms(FIBRE[1], FIBRE[2], n);
            let b = rng.uniforms(FIBRE[0], FIBRE[1], n);
            let slant = rng.normals(0.0, 0.6, n);
            let fibre: Vec<(P2, P2)> = (0..n).map(|i| {
                let f = r.sample(&r.fringe, at[i]);
                let edge = r.sample(&r.q, at[i]) - sign * (sign * f).max(0.0);
                let u = [0, 1].map(|k| -sign * r.e[k] + slant[i] * r.d[k]);
                let norm = u[0].hypot(u[1]);
                (r.on_frame(at[i], edge), [u[0] / norm, u[1] / norm])
            }).collect();
            for i in 0..n {
                let (p, u) = fibre[i];
                if near(p) {
                    let len = if long[i] < 0.1 { a[i] } else { b[i] } * s;
                    let q = |v: f64| (v * 8.0) as i64;
                    let v = (255.0 * 0.8 * rng.uniform(0.5, 1.0)) as i64;
                    out.push(Shape::Line([q(p[0]), q(p[1]), q(p[0] + u[0] * len), q(p[1] + u[1] * len), v, width, 3]));
                }
            }
            let flaps = rng.randoms(n);
            for i in (0..n).filter(|&i| flaps[i] < FLAP[0]) {
                let (p, u) = fibre[i];
                if near(p) {
                    let base = FLAP[1] * s * rng.uniform(0.6, 1.4);
                    let tip = FLAP[2] * s * rng.uniform(0.5, 1.5);
                    let k0 = rng.uniform(-1.0, 1.0);
                    let k1 = rng.uniform(-1.0, 1.0);
                    let pts = [[p[0] - u[1] * base, p[1] + u[0] * base], [p[0] + u[1] * base, p[1] - u[0] * base],
                               [p[0] + u[0] * tip + u[1] * base * k0, p[1] + u[1] * tip - u[0] * base * k1]];
                    out.push(Shape::Convex(pts.iter().map(|p| p.map(|v| kit::round(v * 8.0))).collect(), 235));
                }
            }
            out
        })
    }

    /// The paper crumbs thrown from the rip, as they lie on frame `k` (tear._crumbs).
    fn crumbs(&self, r: &Rip) -> Vec<Poly> {
        let s = r.s;
        let mut rng = PyRandom::from_text(&format!("tear-crumbs:{}", self.seed));
        let nr = self.run_frames();
        let fronts: Vec<f64> = (0..nr).map(|k| r.l0 + (r.l1 - r.l0 + 2.0) * ((k + 1) as f64 / nr as f64).powf(1.2)).collect();
        let run = s3::shadow_run();
        let paper = self.back.map(|v| v as f64 * PAPER_SHADE);
        let mut out = Vec::new();
        for _ in 0..CRUMBS {
            let l = rng.uniform(r.l0 + 0.03 * (r.l1 - r.l0), r.l1 - 0.1 * (r.l1 - r.l0));
            let born = fronts.iter().position(|&f| f >= l).unwrap_or(fronts.len() - 1) as i64;
            let side = *rng.choice(&[-1.0, 1.0]);
            let sp = s * rng.uniform(0.5, 1.6);
            let vx = side * r.e[0] * sp + rng.uniform(-0.3, 0.3) * s;
            let vy = side * r.e[1] * sp - rng.uniform(0.2, 0.9) * s;
            let vz = rng.uniform(0.3, 1.2) * s;
            let radius = s * rng.uniform(0.002, 0.006);
            let spin = rng.uniform(-25.0, 25.0);
            let a0 = rng.uniform(0.0, 6.3);
            if self.k < born {
                continue;
            }
            let p = r.on_frame(l, r.sample(&r.q, l));
            let t = (self.k - born) as f64 / self.fps;
            let z = (vz * t).min(0.5 * s3::distance(r.w, r.h));
            let ang = a0 + spin * t;
            let (c, m) = s3::project([p[0] + vx * t, p[1] + vy * t + 0.5 * GRAVITY * s * t * t, z], r.w, r.h);
            let rr = radius * m;
            if !(-rr < c[0] && c[0] < r.w + rr && -rr < c[1] && c[1] < r.h + rr) {
                continue;
            }
            let squash = (ang * 0.7).cos().abs();
            let shape: Vec<P2> = [0.0, 1.7, 3.1, 4.6].iter().enumerate().map(|(i, t)| {
                let k = rr * if i % 2 == 1 { 1.0 } else { 0.35 + 0.65 * squash };
                [(ang + t).cos() * k, (ang + t).sin() * k]
            }).collect();
            let moved = |dx: f64, dy: f64| shape.iter().map(|q| [q[0] + c[0] + dx, q[1] + c[1] + dy]).collect();
            out.push(Poly { points: moved(run[0] * z * 0.3, run[1] * z * 0.3), colour: self.ink, alpha: 0.25 });
            out.push(Poly { points: moved(0.0, 0.0), colour: paper.map(|v| (v * (0.8 + 0.2 * squash)) as f32), alpha: 1.0 });
        }
        out
    }
}

fn bounds(p: &[P2]) -> [f64; 4] {
    p.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN],
                  |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    bounds: [u32; 4],
    /// The rip: its middle and way along; its first place, step, length, where it has run to.
    line: [f32; 4],
    run: [f32; 4],
    /// The hinge: the pivot, the turned way from it, where the pivot is thrown to.
    pivot: [f32; 4],
    to: [f32; 4],
    /// The turn's and the tilt's cosines and sines.
    turn: [f32; 4],
    /// The half's sign, its bow (px), the bow's reach (px), how far the rip opens (px).
    half: [f32; 4],
    /// The light of the half, its lift (px), the lens's distance (px), the shadow's strength.
    lit: [f32; 4],
    light: [f32; 4],
    paper: [f32; 4],
    ink: [f32; 4],
}

impl Tear {
    /// Where two hands hold the halves (a, b), as shares of a frame of `size` from its top left (outside 0..1 once a half has
    /// left it); where they take hold before the first frame (`k` under 0).
    pub fn grips(&self, size: [f64; 2]) -> [[f64; 2]; 2] {
        let [w, h] = size;
        let r = self.rip(w, h);
        let l = r.l0 + GRIP[0] * r.s;
        let st = (self.k >= 0).then(|| self.state(&r, self.k.min(self.n - 1)));
        [1.0, -1.0].map(|sign| {
            let p = r.on_frame(l, r.sample(&r.q, l) + sign * GRIP[1] * r.s);
            let p = st.as_ref().map_or(p, |st| r.place((sign < 0.0) as usize, p, st, &r.hinge(sign)));
            [(p[0] + 0.5) / w, (p[1] + 0.5) / h]
        })
    }
}

impl Effect for Tear {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let n = plane_bytes(w, h);
        let r = self.rip(w as f64, h as f64);
        let st = self.state(&r, self.k);
        let plate = self.plate.draw(cx, files)?;
        let f = |v: f64| v as f32;
        let rows: Vec<[f32; 4]> = r.q.iter().zip(&r.fringe).map(|(q, f_)| [f(*q), f(*f_), 0.0, 0.0]).collect();
        let rip = cx.table("tear.rip", &rows);
        let light = s3::light();
        let base = Params {
            w, h, n: rows.len() as u32, line: [f(r.o[0]), f(r.o[1]), f(r.d[0]), f(r.d[1])],
            run: [f(r.first), f(r.step), f(r.l1 - r.l0), f(st.front)], light: kit::v4(light.map(f)),
            paper: kit::v4(self.back.map(|v| f(v as f64 * PAPER_SHADE))), ink: kit::v4(self.ink), ..Default::default()
        };
        // the halves as they were printed: each one's picture and paper, once for the transition
        let key = format!("tear.{}.{}.{}.{}.{:?}", self.angle, self.from, self.jag, self.seed, self.center);
        let sheet = kit::once(cx, &key, n, |cx, out| {
            let [a, b] = self.fibres(&r);
            let masks = cx.scratch("tear.fibres", lines::mask_bytes(2, w, h));
            lines::shapes(cx, &[&a, &b], 3, (w, h), &masks);
            kit::pass(cx, SRC, "lay_out", &base, &[(2, out), (4, &rip), (5, &masks)], (w, h));
            Ok(())
        })?;
        let src = cx.src.clone();
        let mut halves = Vec::new();
        for half in 0..2 {
            let sign = if half == 0 { 1.0 } else { -1.0 };
            let hinge = r.hinge(sign);
            let seen: Vec<P2> = r.outline(sign).iter().map(|&p| r.place(half, p, &st, &hinge)).collect();
            let b = bounds(&seen);
            let m = (FIBRE_REACH + BOW[0]) * r.s + 2.0;
            let b = [(b[0] - m).floor().max(0.0), (b[1] - m).floor().max(0.0),
                     ((b[2] + m).ceil() + 1.0).min(w as f64), ((b[3] + m).ceil() + 1.0).min(h as f64)];
            let (pv, u0, out) = hinge;
            let (sa, ca) = st.turn[half].sin_cos();
            let u = [u0[0] * ca - u0[1] * sa, u0[0] * sa + u0[1] * ca];
            let (sb, cb) = st.tilt.sin_cos();
            let lamb = (-sb * u[0] * light[0] - sb * u[1] * light[1] + cb * light[2]).max(0.0) / light[2];
            let shown = b[2] > b[0] && b[3] > b[1];
            let p = Params {
                bounds: if shown { b.map(|v| v as u32) } else { [0; 4] }, pivot: [f(pv[0]), f(pv[1]), f(u[0]), f(u[1])],
                to: [f(pv[0] + out[0] * st.throw[half]), f(pv[1] + out[1] * st.throw[half]), 0.0, 0.0],
                turn: [f(ca), f(sa), f(cb), f(sb)],
                half: [f(sign), f(BOW[0] * r.s * st.grown), f(BOW[1] * r.s), f(0.5 * OPEN * r.s)],
                lit: [f(AMBIENT + (1.0 - AMBIENT) * lamb.min(1.0)), f(st.lift), f(s3::distance(r.w, r.h)), 0.0], ..base
            };
            let (got, aux) = (cx.scratch_at("tear.half", half, n), cx.scratch_at("tear.aux", half, n));
            kit::pass(cx, SRC, "carry", &p, &[(1, &src), (2, &got), (3, &sheet), (4, &rip), (6, &aux)], (w, h));
            halves.push((got, aux));
        }
        let dark = cx.scratch("tear.dark", n);
        if self.shadow > 0.0 {
            // what lies over the frame and how high; the shadow it casts, and the thin one along its edge
            let over = cx.scratch("tear.over", n);
            kit::pass(cx, SRC, "cover", &base, &[(2, &over), (3, &halves[0].0), (7, &halves[0].1), (8, &halves[1].0),
                                                 (9, &halves[1].1)], (w, h));
            let px = r.s / 1080.0;
            let off = (1.2 * px) as f32;
            let (moved, t) = (cx.scratch("kit.wide", n), cx.scratch("kit.t", n));
            warp(cx, &over, (w, h), &moved, (w, h), &figure::inverse(&[1.0, 0.0, off, 0.0, 1.0, off]),
                 figure::BORDER_CONSTANT, [0.0; 3]);
            figure::blur(cx, &moved, &dark, &t, w, h, 1.5 * px);
            let cast = kit::sheet_shadow(cx, &over, &SheetShadow { bands: &[0.0, 0.025, 0.08, 0.22, 10.0],
                                                                   run: s3::shadow_run(), blur: [0.004, 0.22], halo: [0.02, 0.3] })?;
            let p = Params { lit: [0.35, 0.0, 0.0, self.shadow as f32], ..base };
            kit::pass(cx, SRC, "both", &p, &[(2, &dark), (3, &cast)], (w, h));
        } else {
            kit::pass(cx, SRC, "none", &base, &[(2, &dark)], (w, h));
        }
        let dst = cx.dst.clone();
        kit::pass(cx, SRC, "lay", &base, &[(1, &plate), (2, &dst), (3, &halves[0].0), (7, &halves[0].1), (8, &halves[1].0),
                                           (9, &halves[1].1), (10, &dark)], (w, h));
        kit::polys(cx, &dst, &self.crumbs(&r));
        Ok(Drawn::Dst)
    }
}
