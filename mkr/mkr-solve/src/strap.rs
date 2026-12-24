//! The band of a worn prop's strap (strap: its doc comment describes the model): set-up, every substep,
//! the facings and the report. The same operations in the same order as the numpy form. Grade B.

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use mk_base::{np, npz};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::geom::{V3, add, dot, norm, scale, sub, unit};
use crate::strands_setup::{rows, spec_text};

pub const VERSION: i64 = 3;
/// Constraint rounds a substep.
const ITERS: usize = 12;
/// 1/s: a free point's motion relative to its run's ends dies at this rate.
const DRAG: f64 = 9.0;
/// The share of a free point's offset from its neighbours' middle a substep removes.
const BEND: f64 = 0.08;
/// Metres: a run bowed this far from the straight way faces half way into its bow.
const BOW: f64 = 0.03;
const GRAVITY: f64 = -9.81;

fn d_fps() -> f64 {
    30.0
}
fn d_substeps() -> usize {
    8
}
fn d_slack() -> f64 {
    0.006
}
fn d_standoff() -> f64 {
    0.007
}
fn d_settle() -> f64 {
    1.0
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Spec {
    #[serde(default = "d_fps")]
    pub fps: f64,
    #[serde(default = "d_substeps")]
    pub substeps: usize,
    /// How much longer than the straight way a free run is.
    #[serde(default = "d_slack")]
    pub slack: f64,
    /// Metres a run stays off her surface.
    #[serde(default = "d_standoff")]
    pub standoff: f64,
    #[serde(default = "d_settle")]
    pub settle_s: f64,
}

pub struct Input {
    pub spec: Spec,
    /// The line at rest, and each point's kind: 0 held by the prop, 1 carried by the wearer, 2 free.
    pub rest: Vec<V3>,
    pub kind: Vec<u8>,
    /// Over frames and points: where the prop and her skin take it, its facing likewise, and her skin under it (nan:
    /// nothing there).
    pub held: Vec<V3>,
    pub carried: Vec<V3>,
    pub held_n: Vec<V3>,
    pub carried_n: Vec<V3>,
    pub under: Vec<V3>,
}

impl Input {
    pub fn read(path: &Path) -> Result<Input> {
        let z = npz::read_npz(path)?;
        let kind = z.get("kind").ok_or_else(|| anyhow::anyhow!("no array \"kind\""))?.f64()?;
        Ok(Input {
            spec: serde_json::from_str(spec_text(&z)?)?,
            rest: rows(&z, "rest")?,
            kind: kind.iter().map(|&k| k as u8).collect(),
            held: rows(&z, "held")?,
            carried: rows(&z, "carried")?,
            held_n: rows(&z, "held_n")?,
            carried_n: rows(&z, "carried_n")?,
            under: rows(&z, "under")?,
        })
    }
}

/// The line and its facing on every frame (frames x points), and the report.
pub struct Output {
    pub points: usize,
    pub x: Vec<V3>,
    pub n: Vec<V3>,
    pub report: Map<String, Value>,
}

struct Band {
    n: usize,
    free: Vec<bool>,
    /// The first and the last point of each free run.
    runs: Vec<(usize, usize)>,
    len: Vec<f64>,
    loose: Vec<bool>,
    /// Of a free point: how far along its run it is, the points that hold the run, the band's length to each.
    u: Vec<f64>,
    a: Vec<usize>,
    b: Vec<usize>,
    sa: Vec<f64>,
    sb: Vec<f64>,
    /// The share of a point's place that is her skin's.
    hers: Vec<f64>,
}

impl Band {
    fn new(rest: &[V3], kind: &[u8], slack: f64) -> Result<Band> {
        let n = kind.len();
        ensure!(n >= 2 && rest.len() == n, "a strap's line and kinds do not match");
        let free: Vec<bool> = kind.iter().map(|&k| k == 2).collect();
        ensure!(!free[0] && !free[n - 1], "a strap's ends are held: its first and last points cannot be free");
        let seg: Vec<f64> = rest.windows(2).map(|w| norm(sub(w[1], w[0]))).collect();
        let loose: Vec<bool> = free.windows(2).map(|f| f[0] || f[1]).collect();
        let len: Vec<f64> = seg.iter().zip(&loose).map(|(s, &l)| s * if l { 1.0 + slack } else { 1.0 }).collect();
        let mut runs = Vec::new();
        for i in 1..n {
            if free[i] && !free[i - 1] {
                runs.push((i, i));
            } else if free[i] {
                runs.last_mut().unwrap().1 = i;
            }
        }
        let mut b = Band {
            n,
            u: vec![0.0; n],
            a: (0..n).collect(),
            b: (0..n).collect(),
            sa: vec![0.0; n],
            sb: vec![0.0; n],
            hers: kind.iter().map(|&k| if k == 1 { 1.0 } else { 0.0 }).collect(),
            free,
            runs,
            len,
            loose,
        };
        for &(i, j) in &b.runs {
            let whole: f64 = seg[i - 1..=j].iter().sum();
            let long: f64 = b.len[i - 1..=j].iter().sum();
            let (mut d, mut s) = (0.0, 0.0);
            for p in i..=j {
                d += seg[p - 1];
                s += b.len[p - 1];
                b.u[p] = d / whole;
                (b.a[p], b.b[p]) = (i - 1, j + 1);
                (b.sa[p], b.sb[p]) = (s, long - s);
                b.hers[p] = if kind[i - 1] == 1 { 1.0 - b.u[p] } else { 0.0 } + if kind[j + 1] == 1 { b.u[p] } else { 0.0 };
            }
        }
        Ok(b)
    }

    /// The facing along the line `x` of one frame: the prop's and her skin's at the points they hold, along a free run
    /// from one end's to the other's, leaning into the run's bow (a hanging band bends about its flat side).
    fn faces(&self, kind: &[u8], x: &[V3], held: &[V3], carried: &[V3], out: &mut Vec<V3>) {
        let first = out.len();
        out.extend((0..self.n).map(|i| if kind[i] == 0 { held[i] } else { carried[i] }));
        let n = &mut out[first..];
        for &(i, j) in &self.runs {
            let (a, b) = (i - 1, j + 1);
            let (na, nb) = (n[a], n[b]);
            let chord = unit(sub(x[b], x[a]));
            for p in i..=j {
                let face = add(scale(na, 1.0 - self.u[p]), scale(nb, self.u[p]));
                let off = sub(x[p], x[a]);
                let bow = sub(off, scale(chord, dot(off, chord)));
                let lean = if dot(face, bow) < 0.0 { -1.0 } else { 1.0 };
                n[p] = add(unit(face), scale(bow, lean / BOW));
            }
        }
        for i in 0..self.n {
            let (l, r) = (i.saturating_sub(1), (i + 1).min(self.n - 1));
            let t = unit(scale(sub(x[r], x[l]), if r - l == 2 { 0.5 } else { 1.0 }));
            n[i] = unit(sub(n[i], scale(t, dot(n[i], t))));
        }
    }
}

/// The band through every frame. The first frame is held for `settle_s`.
pub fn simulate(input: &Input) -> Result<Output> {
    let t0 = Instant::now();
    let spec = &input.spec;
    let band = Band::new(&input.rest, &input.kind, spec.slack)?;
    let n = band.n;
    let frames = input.held.len() / n;
    ensure!(
        frames > 0 && [&input.held, &input.carried, &input.held_n, &input.carried_n, &input.under].iter().all(|v| v.len() == frames * n),
        "a strap's arrays are not (frames, {n} points, 3)"
    );
    ensure!(spec.substeps > 0, "a strap needs substeps");
    let dt = 1.0 / (spec.fps * spec.substeps as f64);
    let settle = np::rint(spec.settle_s * spec.fps * spec.substeps as f64) as usize;
    let keep = (1.0 - DRAG * dt).max(0.0);
    let fall = GRAVITY * dt * dt;
    let target = |f: usize, i: usize| {
        let k = f * n + i;
        add(scale(input.held[k], 1.0 - band.hers[i]), scale(input.carried[k], band.hers[i]))
    };
    // her skin carries both the point and what lies under it: from one to the other is the way out of her
    let up = |f: usize, i: usize| unit(sub(input.carried[f * n + i], input.under[f * n + i]));
    let free: Vec<usize> = (0..n).filter(|&i| band.free[i]).collect();
    let pairs: Vec<usize> = (0..2).flat_map(|p| (p..n - 1).step_by(2)).filter(|&i| band.loose[i]).collect();
    let mut x: Vec<V3> = (0..n).map(|i| target(0, i)).collect();
    let mut before = x.clone();
    let mut at = x.clone(); // the targets on the last substep
    let mut to = x.clone();
    let mut new = x.clone();
    let mut skin: Vec<Option<(V3, V3)>> = vec![None; n];
    let mut bent = vec![[0.0; 3]; n];
    let mut step = |f0: usize, f1: usize, w: f64, x: &mut Vec<V3>| {
        let go = |a: V3, b: V3| -> V3 { std::array::from_fn(|k| a[k] + (b[k] - a[k]) * w) };
        for i in 0..n {
            to[i] = go(target(f0, i), target(f1, i));
            new[i] = to[i];
        }
        for &i in &free {
            let u = go(input.under[f0 * n + i], input.under[f1 * n + i]);
            skin[i] = u.iter().all(|v| v.is_finite()).then(|| (u, unit(go(up(f0, i), up(f1, i)))));
            let (a, b) = (band.a[i], band.b[i]);
            let u = band.u[i];
            let ends = add(scale(sub(to[a], at[a]), 1.0 - u), scale(sub(to[b], at[b]), u));
            let own = sub(sub(x[i], before[i]), ends);
            new[i] = add(x[i], add(ends, scale(own, keep)));
            new[i][2] += fall;
        }
        for &i in &free {
            bent[i] = scale(sub(scale(add(new[i - 1], new[i + 1]), 0.5), new[i]), BEND);
        }
        for &i in &free {
            new[i] = add(new[i], bent[i]);
        }
        for _ in 0..ITERS {
            for &i in &pairs {
                let d = sub(new[i + 1], new[i]);
                let dist = norm(d).max(1e-9);
                let (wa, wb) = (band.free[i] as u8 as f64, band.free[i + 1] as u8 as f64);
                let c = scale(d, (dist - band.len[i]) / dist / (wa + wb));
                new[i] = add(new[i], scale(c, wa));
                new[i + 1] = sub(new[i + 1], scale(c, wb));
            }
            for (ends, far) in [(&band.a, &band.sa), (&band.b, &band.sb)] {
                for &i in &free {
                    let d = sub(new[i], new[ends[i]]);
                    let dist = norm(d).max(1e-9);
                    new[i] = sub(new[i], scale(d, (dist - far[i]).max(0.0) / dist));
                }
            }
            for &i in &free {
                if let Some((under, up)) = skin[i] {
                    let short = spec.standoff - dot(sub(new[i], under), up);
                    new[i] = add(new[i], scale(up, short.max(0.0)));
                }
            }
        }
        std::mem::swap(&mut before, x);
        std::mem::swap(x, &mut new);
        std::mem::swap(&mut at, &mut to);
    };
    for _ in 0..settle {
        step(0, 0, 1.0, &mut x);
    }
    let (mut line, mut faces) = (Vec::with_capacity(frames * n), Vec::with_capacity(frames * n));
    let (mut bow, mut stretch) = (0.0f64, f64::NEG_INFINITY);
    for f in 0..frames {
        for i in 1..=spec.substeps {
            step(f.saturating_sub(1), f, i as f64 / spec.substeps as f64, &mut x);
        }
        line.extend_from_slice(&x);
        let row = f * n..(f + 1) * n;
        band.faces(&input.kind, &x, &input.held_n[row.clone()], &input.carried_n[row], &mut faces);
        for &(i, j) in &band.runs {
            let chord = unit(sub(x[j + 1], x[i - 1]));
            for p in &x[i..=j] {
                let off = sub(*p, x[i - 1]);
                bow = bow.max(norm(sub(off, scale(chord, dot(off, chord)))));
            }
        }
        for (i, w) in x.windows(2).enumerate().filter(|(i, _)| band.loose[*i]) {
            stretch = stretch.max(norm(sub(w[1], w[0])) / band.len[i] - 1.0);
        }
    }
    let r = np::py_round;
    let Value::Object(report) = json!({
        "version": VERSION, "engine": "cpu", "points": n, "free": free.len(), "runs": band.runs.len(),
        "bow_mm_max": r(bow * 1000.0, 1), "stretch_pct_max": r(stretch.max(0.0) * 100.0, 2),
        "seconds": r(t0.elapsed().as_secs_f64(), 2),
    }) else {
        unreachable!()
    };
    Ok(Output { points: n, x: line, n: faces, report })
}
