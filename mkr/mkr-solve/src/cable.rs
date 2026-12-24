//! A cord hanging from a moving plug (cable: its doc comment describes the model): set-up, every
//! substep and the report. The same operations in the same order as the numpy form, so the two agree to rounding until a
//! threshold (the floor's grip, a segment pulled taut) takes one way for one and the other for the other. Grade B.

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use mk_base::{np, npz};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::geom::{self, Body, Kind, M3, Shape, Shapes, V3, add, norm, scale, sub, unit};
use crate::simd::{F, W};
use crate::strands_setup::{rows, spec_text};

pub const VERSION: i64 = 3;
/// Metres between particles.
const SEG: f64 = 0.03;
/// Constraint rounds a substep; the bodies are met every `COLLIDE_EVERY` of them and after the last.
const ITERS: usize = 16;
const COLLIDE_EVERY: usize = 4;
/// 1/s: the cord's velocity relaxes toward still air.
const DRAG: f64 = 2.5;
/// The share of an inner particle's offset from its neighbours' middle a round removes.
const BEND: f64 = 0.12;
/// Friction on the floor: a slide loses MU g dt^2 a substep, and one under STICK times that is held.
const MU: f64 = 0.5;
const STICK: f64 = 1.8;
/// Particles at the far end held where they lie, until the cord is pulled taut on them.
const PIN_TAIL: usize = 2;
/// How much longer than itself a hanging segment, and one lying on the floor, may be before it is brought in.
const TAUT: f64 = 0.02;
const DRAG_AT: f64 = 0.15;
/// Metres along the cord from the plug without body collisions.
const ANCHOR_FREE: f64 = 0.12;
/// Metres added to the cord's radius for collisions.
const MARGIN: f64 = 0.002;
/// Metres above its radius off the floor a particle still lies on it, and touches it.
const LYING: f64 = 0.004;
const TOUCH: f64 = 1e-4;
const GRAVITY: f64 = -9.81;

fn d_fps() -> f64 {
    30.0
}
fn d_substeps() -> usize {
    8
}
fn d_settle() -> f64 {
    2.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct Spec {
    pub sources: Vec<Vec<String>>,
    #[serde(default)]
    pub bodies: Vec<Body>,
    #[serde(default)]
    pub armature: String,
    /// The plug's source; the source and the direction in it the cord leaves the plug along.
    pub plug: usize,
    pub dir_src: usize,
    pub dir: V3,
    #[serde(default)]
    pub floor_z: Option<f64>,
    pub radius: f64,
    #[serde(default = "d_fps")]
    pub fps: f64,
    #[serde(default = "d_substeps")]
    pub substeps: usize,
    #[serde(default = "d_settle")]
    pub settle_s: f64,
}

pub struct Input {
    pub spec: Spec,
    /// The hung cord's control points, the first at the plug.
    pub shape: Vec<V3>,
    /// The sources on every frame, frame by frame.
    pub src_pos: Vec<V3>,
    pub src_quat: Vec<[f64; 4]>,
}

impl Input {
    pub fn read(path: &Path) -> Result<Input> {
        let z = npz::read_npz(path)?;
        Ok(Input {
            spec: serde_json::from_str(spec_text(&z)?)?,
            shape: rows(&z, "shape")?,
            src_pos: rows(&z, "src_pos")?,
            src_quat: rows(&z, "src_quat")?,
        })
    }
}

/// The cord on every frame (frames x points) and the report.
pub struct Output {
    pub points: usize,
    pub x: Vec<V3>,
    pub report: Map<String, Value>,
}

/// Points `SEG` apart (as near as a whole number of segments allows) along the polyline with its corners cut.
pub fn resample(points: &[V3]) -> Vec<V3> {
    let mut p = points.to_vec();
    for _ in 0..3 {
        let mut q = Vec::with_capacity(2 * p.len());
        q.push(p[0]);
        for w in p.windows(2) {
            q.push(std::array::from_fn(|i| 0.75 * w[0][i] + 0.25 * w[1][i]));
            q.push(std::array::from_fn(|i| 0.25 * w[0][i] + 0.75 * w[1][i]));
        }
        q.push(p[p.len() - 1]);
        p = q;
    }
    let mut s = vec![0.0];
    for w in p.windows(2) {
        s.push(s[s.len() - 1] + norm(sub(w[1], w[0])));
    }
    let long = s[s.len() - 1];
    let n = (np::rint(long / SEG) as usize).max(3);
    let axis = |k: usize| p.iter().map(|p| p[k]).collect::<Vec<_>>();
    let axes = [axis(0), axis(1), axis(2)];
    np::linspace(0.0, long, n + 1).into_iter().map(|t| std::array::from_fn(|k| np::interp1(t, &s, &axes[k]))).collect()
}

/// A cord's particles, each axis in a row of its own.
struct Rope {
    n: usize,
    x: [Vec<f64>; 3],
    prev: [Vec<f64>; 3],
    next: [Vec<f64>; 3],
    turn: [Vec<f64>; 3],
    /// A segment's length.
    len: f64,
    /// 1 for a free particle, 0 for a held one.
    w: Vec<f64>,
    tail: Vec<V3>,
    r: f64,
    floor: Option<f64>,
    /// The particles from this one on meet bodies.
    free: usize,
    arc_head: Vec<f64>,
    arc_tail: Vec<f64>,
}

fn at(x: &[Vec<f64>; 3], i: usize) -> V3 {
    [x[0][i], x[1][i], x[2][i]]
}
fn put(x: &mut [Vec<f64>; 3], i: usize, v: V3) {
    for k in 0..3 {
        x[k][i] = v[k];
    }
}

impl Rope {
    fn new(x0: &[V3], radius: f64, floor: Option<f64>) -> Result<Rope> {
        let n = x0.len();
        ensure!(n >= PIN_TAIL + 3, "a cord of {n} particles is too short to hang");
        let axes: [Vec<f64>; 3] = std::array::from_fn(|k| x0.iter().map(|p| p[k]).collect());
        let len = np::mean(&x0.windows(2).map(|w| norm(sub(w[1], w[0]))).collect::<Vec<_>>());
        let mut w = vec![1.0; n];
        w[..2].fill(0.0);
        w[n - PIN_TAIL..].fill(0.0);
        Ok(Rope {
            n,
            prev: axes.clone(),
            next: axes.clone(),
            turn: axes.clone(),
            x: axes,
            len,
            w,
            tail: x0[n - PIN_TAIL..].to_vec(),
            r: radius + MARGIN,
            floor,
            free: (0..n).find(|&i| i as f64 * len > ANCHOR_FREE).unwrap_or(n),
            arc_head: (0..n).map(|i| i as f64 * len).collect(),
            arc_tail: (0..n).map(|i| (n as f64 - PIN_TAIL as f64 - i as f64) * len).collect(),
        })
    }

    /// Segment lengths, the even ones then the odd ones.
    #[inline(always)]
    fn lengths(&mut self) {
        let [x, y, z] = &mut self.next;
        for parity in 0..2 {
            let mut i = parity;
            while i + 1 < self.n {
                // four segments side by side, no two of them sharing a particle
                let lanes = ((self.n - i) / 2).min(W);
                let (mut a, mut b) = ([F::ZERO; 3], [F::ZERO; 3]);
                let (mut wa, mut wb) = (F::ZERO, F::ZERO);
                for l in 0..lanes {
                    let j = i + 2 * l;
                    (a[0].0[l], b[0].0[l]) = (x[j], x[j + 1]);
                    (a[1].0[l], b[1].0[l]) = (y[j], y[j + 1]);
                    (a[2].0[l], b[2].0[l]) = (z[j], z[j + 1]);
                    (wa.0[l], wb.0[l]) = (self.w[j], self.w[j + 1]);
                }
                let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let ln = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let s = wa + wb;
                let on = F::ZERO.lt(s).and(F::all(1e-12).lt(ln));
                let c = on.pick((ln - self.len) / (ln * s).max(F::all(1e-12)), F::ZERO);
                let (ca, cb) = (wa * c, wb * c);
                for l in 0..lanes {
                    let j = i + 2 * l;
                    x[j] += ca.0[l] * d[0].0[l];
                    y[j] += ca.0[l] * d[1].0[l];
                    z[j] += ca.0[l] * d[2].0[l];
                    x[j + 1] -= cb.0[l] * d[0].0[l];
                    y[j + 1] -= cb.0[l] * d[1].0[l];
                    z[j + 1] -= cb.0[l] * d[2].0[l];
                }
                i += 2 * lanes;
            }
        }
    }

    /// No particle is farther from a held end than its length of cord.
    #[inline(always)]
    fn tethers(&mut self) {
        let n = self.n;
        for (end, arc) in [(0, &self.arc_head), (n - PIN_TAIL, &self.arc_tail)] {
            let e = at(&self.next, end);
            let [x, y, z] = &mut self.next;
            let (x, y, z, arc, w) = (&mut x[..n], &mut y[..n], &mut z[..n], &arc[..n], &self.w[..n]);
            for i in 0..n {
                let (dx, dy, dz) = (x[i] - e[0], y[i] - e[1], z[i] - e[2]);
                let ln = (dx * dx + dy * dy + dz * dz).sqrt();
                let over = (ln > arc[i]) & (w[i] > 0.0) & (ln > 1e-12);
                let s = arc[i] / ln;
                x[i] = if over { e[0] + dx * s } else { x[i] };
                y[i] = if over { e[1] + dy * s } else { y[i] };
                z[i] = if over { e[2] + dz * s } else { z[i] };
            }
        }
    }

    /// A weak pull of every inner particle toward the middle of its neighbours, which give way.
    #[inline(always)]
    fn bend(&mut self) {
        let n = self.n;
        for (x, m) in self.next.iter_mut().zip(&mut self.turn) {
            let (x, m, w) = (&mut x[..n], &mut m[..n], &self.w[..n]);
            m[0] = 0.0;
            m[n - 1] = 0.0;
            for i in 1..n - 1 {
                m[i] = 0.5 * (x[i - 1] + x[i + 1]) - x[i];
            }
            for i in 1..n - 1 {
                x[i] += BEND * w[i] * ((2.0 / 3.0) * m[i] - m[i + 1] / 3.0 - m[i - 1] / 3.0);
            }
        }
    }

    #[inline(always)]
    fn on_floor(&mut self) {
        let Some(f) = self.floor else { return };
        let z = f + self.r;
        for (v, &w) in self.next[2].iter_mut().zip(&self.w) {
            *v = if (*v < z) & (w > 0.0) { z } else { *v };
        }
    }

    /// Out of the wearer's bodies: each particle by the one it is deepest in.
    #[inline(always)]
    fn bodies(&mut self, bodies: &[Shape]) {
        let n = self.n;
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for k in 0..3 {
            for &v in &self.next[k][self.free.min(n)..] {
                lo[k] = if v < lo[k] { v } else { lo[k] };
                hi[k] = if v > hi[k] { v } else { hi[k] };
            }
        }
        let near: Vec<&Shape> = bodies
            .iter()
            .filter(|s| {
                let c = if s.kind == Kind::Capsule { scale(add(s.c, s.b), 0.5) } else { s.c };
                let out: V3 = std::array::from_fn(|k| (lo[k] - c[k]).max(c[k] - hi[k]).max(0.0));
                norm(out) <= (s.bound() + self.r) * 1.001 + 1e-6
            })
            .collect();
        if near.is_empty() {
            return;
        }
        for i in self.free..n {
            if self.w[i] == 0.0 {
                continue;
            }
            let p = at(&self.next, i);
            let (mut depth, mut push) = (0.0, [0.0; 3]);
            for s in &near {
                let (d, out) = s.depth(p, self.r);
                if d > depth {
                    (depth, push) = (d, out);
                }
            }
            if depth > 0.0 {
                put(&mut self.next, i, add(p, scale(push, depth)));
            }
        }
    }

    /// The cord does not stretch: a held end the cord is too short for is dragged toward the plug, a segment a substep at
    /// most, and from the plug on every particle too far from the one before it is brought in behind it. Whether
    /// anything moved.
    #[inline(always)]
    fn taut(&mut self) -> bool {
        let k = self.n - PIN_TAIL;
        let x = &mut self.next;
        let mut moved = false;
        let mut d = sub(at(x, 0), at(x, k));
        let short = norm(d) - self.len * k as f64;
        if short > 0.0 {
            if self.floor.is_some() {
                d[2] = 0.0;
            }
            let ln = norm(d);
            if ln > 1e-9 {
                for (i, t) in self.tail.iter_mut().enumerate() {
                    *t = add(*t, d.map(|v| v / ln * short.min(self.len)));
                    put(x, k + i, *t);
                }
                moved = true;
            }
        }
        let (hang, drag) = (self.len * (1.0 + TAUT), self.len * (1.0 + DRAG_AT));
        let lying = self.floor.map_or(f64::NEG_INFINITY, |f| f + LYING);
        let mut before = at(x, 1);
        for i in 2..self.n {
            let p = at(x, i);
            let lies = p[2] - self.r <= lying; // what lies on the floor is only dragged by a real pull
            let d = sub(p, before);
            let ln = norm(d);
            let from = std::mem::replace(&mut before, p);
            if ln > if lies { drag } else { hang } {
                let to = add(from, scale(d, if lies { drag } else { self.len } / ln));
                let was = at(&self.prev, i);
                put(&mut self.prev, i, add(was, sub(to, p)));
                put(x, i, to);
                before = to;
                moved = true;
            }
        }
        if moved {
            // a far end the pull reached lies where it was dragged to
            for i in 0..PIN_TAIL {
                if let Some(f) = self.floor {
                    x[2][k + i] = f + self.r;
                }
                self.tail[i] = at(x, k + i);
            }
        }
        moved
    }

    #[inline(always)]
    fn step(&mut self, dt: f64, decay: f64, plug: V3, dir: V3, bodies: &[Shape]) {
        let n = self.n;
        for k in 0..3 {
            let fall = if k == 2 { GRAVITY * dt * dt } else { 0.0 };
            let (x, prev, next) = (&self.x[k][..n], &self.prev[k][..n], &mut self.next[k][..n]);
            for i in 0..n {
                next[i] = x[i] + (x[i] - prev[i]) * decay + fall;
            }
        }
        std::mem::swap(&mut self.prev, &mut self.x); // `x` is written anew below
        put(&mut self.next, 0, plug);
        put(&mut self.next, 1, add(plug, scale(dir, self.len)));
        for (i, &t) in self.tail.iter().enumerate() {
            put(&mut self.next, n - PIN_TAIL + i, t);
        }
        for k in 0..ITERS {
            self.lengths();
            self.tethers();
            self.bend();
            self.on_floor();
            if k % COLLIDE_EVERY == COLLIDE_EVERY - 1 || k == ITERS - 1 {
                self.bodies(bodies);
            }
        }
        if let Some(f) = self.floor {
            let grip = MU * 9.81 * dt * dt;
            for i in 0..n {
                if self.next[2][i] <= f + self.r + TOUCH && self.w[i] > 0.0 {
                    let (sx, sy) = (self.next[0][i] - self.prev[0][i], self.next[1][i] - self.prev[1][i]);
                    let s = (sx * sx + sy * sy).sqrt();
                    let keep = if s < STICK * grip { 0.0 } else { (s - grip).max(0.0) / s.max(1e-12) };
                    self.next[0][i] = self.prev[0][i] + sx * keep;
                    self.next[1][i] = self.prev[1][i] + sy * keep;
                }
            }
        }
        if self.taut() {
            self.on_floor();
            self.bodies(bodies);
        }
        std::mem::swap(&mut self.x, &mut self.next);
    }

    /// The longest segment's stretch as a share, the deepest body and floor penetration (m).
    fn measure(&self, bodies: &[Shape]) -> [f64; 3] {
        let mut worst = [0.0f64; 3];
        for i in 0..self.n {
            let p = at(&self.x, i);
            if i > 0 {
                worst[0] = worst[0].max((norm(sub(p, at(&self.x, i - 1))) - self.len) / self.len);
            }
            if i >= self.free {
                for s in bodies {
                    worst[1] = worst[1].max(s.depth(p, self.r - MARGIN).0);
                }
            }
            if let Some(f) = self.floor {
                worst[2] = worst[2].max(f + self.r - MARGIN - p[2]);
            }
        }
        worst
    }
}

/// The cord through every frame. The first frame is held for `settle_s`.
pub fn simulate(input: &Input) -> Result<Output> {
    #[target_feature(enable = "avx2,fma")]
    fn wide(input: &Input) -> Result<Output> {
        simulate_as(input)
    }
    crate::simd::check()?;
    // SAFETY: the processor has the features, asked on the line above.
    unsafe { wide(input) }
}

#[inline(always)]
fn simulate_as(input: &Input) -> Result<Output> {
    let t0 = Instant::now();
    let spec = &input.spec;
    let mut shapes = Shapes::default();
    for s in &spec.sources {
        shapes.src(&geom::source(s.clone()));
    }
    let s = shapes.sources.len();
    shapes.add_model(&spec.bodies, &spec.armature, &Default::default());
    shapes.check_sources(s)?;
    shapes.finish();
    ensure!(
        s > 0 && !input.src_pos.is_empty() && input.src_pos.len() % s == 0 && input.src_quat.len() == input.src_pos.len(),
        "src_pos and src_quat are not (frames, {s} sources)"
    );
    ensure!(spec.plug < s && spec.dir_src < s, "plug and dir_src must index the {s} sources");
    ensure!(!input.shape.is_empty() && spec.substeps > 0, "a cord needs a shape and substeps");
    let frames = input.src_pos.len() / s;
    let turn = |f: usize, i: usize| -> M3 { geom::quat_to_mat(input.src_quat[f * s + i]) };
    let plug = |f: usize| input.src_pos[f * s + spec.plug];
    let dir = |f: usize| unit(geom::mul_v(&turn(f, spec.dir_src), spec.dir));

    let mut x0 = resample(&input.shape);
    x0[0] = plug(0);
    let mut rope = Rope::new(&x0, spec.radius, spec.floor_z)?;
    let dt = 1.0 / (spec.fps * spec.substeps as f64);
    let decay = (-DRAG * dt).exp();
    let settle = np::rint(spec.settle_s * spec.fps * spec.substeps as f64) as usize;
    let mut world: Vec<Shape> = Vec::with_capacity(shapes.items.len());
    let n = x0.len();
    let mut out = Vec::with_capacity(frames * n);
    let mut worst = [0.0f64; 3];
    for f in 0..frames {
        world.clear();
        world.extend(shapes.items.iter().map(|k| k.world(&turn(f, k.src), input.src_pos[f * s + k.src])));
        let (p1, d1) = (plug(f), dir(f));
        if f == 0 {
            for _ in 0..settle {
                rope.step(dt, decay, p1, d1, &world);
            }
        }
        // from the frame before's plug to this one's (the first frame's from itself)
        let (p0, d0) = (plug(f.saturating_sub(1)), dir(f.saturating_sub(1)));
        for i in 1..=spec.substeps {
            let u = i as f64 / spec.substeps as f64;
            let go = |a: V3, b: V3| -> V3 { std::array::from_fn(|k| a[k] + (b[k] - a[k]) * u) };
            rope.step(dt, decay, go(p0, p1), unit(go(d0, d1)), &world);
        }
        out.extend((0..n).map(|i| at(&rope.x, i)));
        let m = rope.measure(&world);
        worst = std::array::from_fn(|k| worst[k].max(m[k]));
    }
    let long: f64 = x0.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
    let r = np::py_round;
    let Value::Object(report) = json!({
        "version": VERSION, "engine": "cpu", "points": n, "length_m": r(long, 3), "segment_mm": r(rope.len * 1000.0, 1),
        "stretch_pct_max": r(worst[0] * 100.0, 2), "body_pen_mm_max": r(worst[1] * 1000.0, 2),
        "floor_pen_mm_max": r(worst[2] * 1000.0, 2), "seconds": r(t0.elapsed().as_secs_f64(), 2),
    }) else {
        unreachable!()
    };
    Ok(Output { points: n, x: out, report })
}
