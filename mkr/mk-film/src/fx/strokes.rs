//! Shapes a pen draws in single strokes, and the hand that draws them: they pop in, and boil a few times a second.
//!
//! A shape is strokes of points in a box about 1 across, its middle at 0, y down.

use std::f64::consts::{PI, TAU};

use mk_base::np::{interp, linspace, linspace_open};
use mk_base::rng::Rng;

pub type Stroke = Vec<[f64; 2]>;

/// What the pen draws.
pub const SHAPES: &[&str] = &["star", "heart", "sparkle", "x", "swirl", "scribble", "arrow", "crown", "cat_ears", "bow", "flower", "twinkle",
                              "bubble", "note", "bunny_ears", "whiskers", "blush"];
/// Seconds a mark springs for as it pops in.
pub const POP: f64 = 0.3;
/// A boiling stroke bends this often along itself.
const BEND_EVERY: f64 = 0.12;
/// How far a boiling shape turns, degrees, and grows.
const TURN: f64 = 3.0;
const GROW: f64 = 0.03;

/// How large a mark is `age` seconds after it comes: from 0 past 1 and back to it.
pub fn pop(age: f64, dur: f64) -> f64 {
    if age <= 0.0 { 0.0 } else { 1.0 - (-age / (dur / 4.3)).exp() * (TAU * age / dur).cos() }
}

/// The strokes of `shape`, `size` px across, about `centre`, `angle` degrees clockwise, `age` seconds after it came; and
/// how large it has popped.
pub fn drawn(shape: &str, centre: [f64; 2], size: f64, angle: f64, age: f64, rng: &mut Rng, wobble: f64) -> (Vec<Stroke>, f64) {
    let s = pop(age, POP);
    if s <= 0.0 || size <= 0.0 {
        return (Vec::new(), 0.0);
    }
    let mut strokes = turned(boiled(&shape_of(shape), rng, wobble / size, TURN, GROW), angle);
    let k = size * s;
    for p in strokes.iter_mut().flatten() {
        *p = [centre[0] + p[0] * k, centre[1] + p[1] * k];
    }
    (strokes, s)
}

/// The strokes shaken by hand: each bent by `wobble`, all turned by up to `turn` degrees and scaled by up to `grow`.
pub fn boiled(strokes: &[Stroke], rng: &mut Rng, wobble: f64, turn: f64, grow: f64) -> Vec<Stroke> {
    let a = rng.uniform(-turn, turn).to_radians();
    let k = 1.0 + rng.uniform(-grow, grow);
    let (c, s) = (a.cos() * k, a.sin() * k);
    strokes.iter().map(|st| {
        let p = resampled(st, 0.02);
        let along = lengths(&p);
        let end = along[along.len() - 1];
        let knots = rng.normals(0.0, wobble, 2 * (((end / BEND_EVERY).ceil() as usize) + 1).max(2));
        let at = linspace(0.0, end.max(1e-9), knots.len() / 2);
        let bend = |i: usize| interp(&along, &at, &knots.iter().skip(i).step_by(2).copied().collect::<Vec<_>>());
        let bent = p.iter().zip(bend(0)).zip(bend(1)).map(|((p, x), y)| [p[0] + x, p[1] + y]);
        bent.map(|[x, y]| [x * c + y * s, y * c - x * s]).collect()
    }).collect()
}

/// The strokes turned `angle` degrees.
pub fn turned(mut strokes: Vec<Stroke>, angle: f64) -> Vec<Stroke> {
    let (s, c) = angle.to_radians().sin_cos();
    for p in strokes.iter_mut().flatten() {
        *p = [p[0] * c + p[1] * s, p[1] * c - p[0] * s];
    }
    strokes
}

/// How far along a line each of its points is.
pub fn lengths(p: &[[f64; 2]]) -> Vec<f64> {
    let mut far = 0.0;
    let ends = p.windows(2).map(|w| {
        far += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        far
    });
    std::iter::once(0.0).chain(ends).collect()
}

/// The line as points about `step` apart.
fn resampled(p: &[[f64; 2]], step: f64) -> Stroke {
    let s = lengths(p);
    let end = s[s.len() - 1];
    if end <= 0.0 {
        return p[..1].to_vec();
    }
    let u = linspace(0.0, end, ((end / step).ceil() as usize).max(1) + 1);
    let of = |i: usize| interp(&u, &s, &p.iter().map(|q| q[i]).collect::<Vec<_>>());
    of(0).into_iter().zip(of(1)).map(|(x, y)| [x, y]).collect()
}

/// A bend from `a` to `b` that `c` pulls.
pub fn bend(a: [f64; 2], c: [f64; 2], b: [f64; 2], n: usize) -> Stroke {
    let at = |u: f64, i: usize| (1.0 - u).powi(2) * a[i] + 2.0 * (1.0 - u) * u * c[i] + u.powi(2) * b[i];
    linspace(0.0, 1.0, n).into_iter().map(|u| [at(u, 0), at(u, 1)]).collect()
}

fn ring(x: f64, y: f64, r: f64, n: usize) -> Stroke {
    linspace(0.0, TAU, n).into_iter().map(|a| [x + r * a.cos(), y + r * a.sin()]).collect()
}

/// The line back to where it began and `over` of its first piece on, as a hand closes it.
fn closed(mut p: Stroke, over: f64) -> Stroke {
    let (a, b) = (p[0], p[1]);
    p.extend([a, [a[0] + (b[0] - a[0]) * over, a[1] + (b[1] - a[1]) * over]]);
    p
}

fn sparkle(x: f64, y: f64, s: f64) -> Stroke {
    const TIPS: [[f64; 2]; 4] = [[0.0, -0.5], [0.36, 0.0], [0.0, 0.5], [-0.36, 0.0]];
    let sign = |v: f64| if v == 0.0 { 0.0 } else { v.signum() };
    let side = |i: usize| {
        let (a, b) = (TIPS[i], TIPS[(i + 1) % 4]);
        let mut p = bend(a, [0.06 * sign(a[0] + b[0]), 0.06 * sign(a[1] + b[1])], b, 10);
        p.pop();
        p
    };
    closed((0..4).flat_map(side).map(|p| [p[0] * s + x, p[1] * s + y]).collect(), 0.15)
}

/// An ellipse from angle `from` to `to`, degrees, leaning by `tilt`.
fn oval([x, y]: [f64; 2], [rx, ry]: [f64; 2], from: f64, to: f64, tilt: f64, n: usize) -> Stroke {
    let p = linspace(from, to, n).into_iter().map(|a| a.to_radians()).map(|a| [rx * a.cos(), ry * a.sin()]).collect();
    turned(vec![p], tilt).remove(0).into_iter().map(|p| [p[0] + x, p[1] + y]).collect()
}

/// A line's mirror image, drawn from its other end.
fn flipped(p: &[[f64; 2]]) -> Stroke {
    p.iter().rev().map(|p| [-p[0], p[1]]).collect()
}

/// Two bends, one after the other.
fn joined(mut a: Stroke, b: Stroke) -> Stroke {
    a.extend(b.into_iter().skip(1));
    a
}

/// The strokes of a shape ([`SHAPES`]).
pub fn shape_of(name: &str) -> Vec<Stroke> {
    match name {
        "star" => {
            let at = |i: usize| (-PI / 2.0 + i as f64 * PI / 5.0, if i.is_multiple_of(2) { 0.5 } else { 0.21 });
            vec![closed((0..10).map(at).map(|(a, r)| [r * a.cos(), r * a.sin() + 0.05]).collect(), 0.25)]
        }
        "heart" => {
            let mut t = linspace(0.0, TAU, 72);
            t.pop();
            let at = |t: f64| {
                let x = 16.0 * t.sin().powi(3);
                let y = -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos());
                [x / 33.0, (y - 2.5) / 33.0]
            };
            vec![closed(t.into_iter().map(at).collect(), 0.1)]
        }
        "sparkle" => vec![sparkle(-0.06, 0.06, 0.88), sparkle(0.33, -0.33, 0.3)],
        "x" => vec![bend([-0.42, -0.42], [0.04, -0.06], [0.43, 0.42], 16), bend([0.42, -0.44], [0.03, 0.05], [-0.43, 0.41], 16)],
        "swirl" => {
            let th = linspace(0.0, 2.6 * 2.0 * PI, 120);
            let last = th[119];
            vec![th.into_iter().map(|t| (t, 0.48 * t / last)).map(|(t, r)| [r * t.cos(), r * t.sin()]).collect()]
        }
        "scribble" => {
            let us = linspace(0.0, 8.0 * PI, 160);
            let last = us[159];
            vec![us.into_iter().map(|u| [-0.36 + 0.72 * u / last - 0.11 * u.sin(), 0.17 * u.cos() - 0.06 * u / last]).collect()]
        }
        "arrow" => {
            let (tip, pull) = ([0.42f64, -0.24], [-0.06, -0.3]);
            let d = [tip[0] - pull[0], tip[1] - pull[1]];
            let n = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let d = d.map(|v| v / n);
            let barb = |a: f64| {
                let (s, c) = a.sin_cos();
                [tip[0] - 0.22 * (c * d[0] - s * d[1]), tip[1] - 0.22 * (s * d[0] + c * d[1])]
            };
            vec![bend([-0.46, 0.34], pull, tip, 20), vec![barb(0.5), tip, barb(-0.5)]]
        }
        "crown" => {
            let body = vec![[-0.42, 0.34], [0.42, 0.34], [0.46, -0.22], [0.2, 0.04], [0.0, -0.36], [-0.2, 0.04], [-0.46, -0.22]];
            vec![closed(body, 0.3), vec![[-0.4, 0.2], [0.4, 0.2]], ring(-0.46, -0.31, 0.05, 14), ring(0.0, -0.45, 0.05, 14),
                 ring(0.46, -0.31, 0.05, 14)]
        }
        "cat_ears" => {
            let ear = joined(bend([-0.5, 0.24], [-0.5, -0.08], [-0.37, -0.32], 12), bend([-0.37, -0.32], [-0.18, -0.2], [-0.05, 0.12], 12));
            let inner = joined(bend([-0.41, 0.13], [-0.42, -0.06], [-0.35, -0.17], 8), bend([-0.35, -0.17], [-0.25, -0.1], [-0.17, 0.05], 8));
            let other = [flipped(&ear), flipped(&inner)];
            [ear, inner].into_iter().chain(other).collect()
        }
        "bow" => {
            let half = joined(bend([-0.06, -0.03], [-0.3, -0.52], [-0.48, -0.2], 12), bend([-0.48, -0.2], [-0.58, 0.14], [-0.06, 0.04], 12));
            let tail = vec![[-0.04, 0.05], [-0.21, 0.42], [-0.14, 0.37], [-0.08, 0.46], [0.02, 0.08]];
            let (half2, tail2) = (flipped(&half), flipped(&tail));
            vec![closed(half, 0.1), closed(half2, 0.1), closed(ring(0.0, 0.0, 0.08, 14), 0.1), closed(tail, 0.2), closed(tail2, 0.2)]
        }
        "flower" => {
            let at = |t: f64| {
                let r = 0.47 * (0.5 + 0.5 * (2.5 * t).cos().abs().powf(0.6));
                [r * t.sin(), -r * t.cos()]
            };
            vec![closed(linspace_open(0.0, TAU, 150).into_iter().map(at).collect(), 0.08), closed(ring(0.0, 0.0, 0.12, 16), 0.1)]
        }
        "twinkle" => vec![sparkle(-0.1, 0.1, 0.72), sparkle(0.3, -0.24, 0.38), sparkle(-0.33, -0.33, 0.24)],
        "bubble" => {
            let mut rim = oval([0.04, -0.08], [0.46, 0.33], 120.0, 465.0, 0.0, 60);
            rim.push([-0.34, 0.46]);
            let dots = [-0.17, 0.04, 0.25].map(|x| closed(ring(x, -0.08, 0.045, 10), 0.1));
            std::iter::once(closed(rim, 0.06)).chain(dots).collect()
        }
        "note" => {
            let heads = [[-0.27, 0.33], [0.25, 0.23]].map(|at| closed(oval(at, [0.13, 0.09], 0.0, 360.0, 25.0, 24), 0.1));
            let stems = [vec![[-0.15, 0.3], [-0.15, -0.3], [0.37, -0.42], [0.37, 0.2]], vec![[-0.15, -0.19], [0.37, -0.31]]];
            heads.into_iter().chain(stems).collect()
        }
        "bunny_ears" => [-1.0, 1.0].into_iter().flat_map(|side| {
            let ear = oval([0.0, -0.02], [0.15, 0.46], 112.0, 428.0, 0.0, 40);
            let inner = oval([0.0, 0.05], [0.06, 0.3], 125.0, 415.0, 0.0, 28);
            [ear, inner].map(|p| {
                let from_foot = p.into_iter().map(|p| [p[0], p[1] - 0.42]).collect();
                turned(vec![from_foot], -12.0 * side).remove(0).into_iter().map(|p| [p[0] + 0.24 * side, p[1] + 0.42]).collect()
            })
        }).collect(),
        "whiskers" => {
            let left = [bend([-0.5, -0.18], [-0.34, -0.17], [-0.16, -0.08], 8), bend([-0.5, 0.05], [-0.33, 0.03], [-0.16, 0.03], 8),
                        bend([-0.48, 0.27], [-0.32, 0.2], [-0.16, 0.13], 8)];
            let right = left.clone().map(|p| flipped(&p));
            left.into_iter().chain(right).collect()
        }
        // a blush
        _ => std::iter::once(closed(oval([0.0, 0.0], [0.46, 0.26], -120.0, 240.0, 0.0, 48), 0.08))
            .chain([-0.2, 0.0, 0.2].map(|x| vec![[x - 0.07, 0.15], [x + 0.07, -0.15]])).collect(),
    }
}
