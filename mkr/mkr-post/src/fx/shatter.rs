//! shatter: the old shot breaks like a pane and its shards fly at the lens, the new one behind them (shatter,
//! shatter; shaders/fx_shatter.wgsl). The pane is cut into the cells round seeds strewn about the impact;
//! every shard then flies its own way. Shards, flights and cracks are worked out here from the seed.

use std::f64::consts::PI;
use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use mk_base::np;
use mk_base::rng::{PyRandom, Rng};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::kit::{self, Plate, Source};
use super::lines;
use super::sheet3d as s3;
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_shatter", concat!(include_str!("../shaders/poly.wgsl"), "\n",
                                           include_str!("../shaders/fx_shatter.wgsl")));
const CRUSH: f64 = 0.035;
const SUB: u32 = 3;
const PUNCH: f64 = 0.02;
const SHADOW_BANDS: [f64; 5] = [0.0, 0.04, 0.12, 0.3, 10.0];

/// What a pane is made of (shatter.MATERIALS, shatter's BACK_THROUGH and EDGE).
struct Material {
    growth: f64,
    jitter: f64,
    gravity: f64,
    spin: f64,
    lens: f64,
    glint: f64,
    thick: f64,
    flutter: f64,
    delay: f64,
    through: f64,
    edge: f64,
    crack: f64,
}

fn material(name: &str) -> Result<Material> {
    let m = |v: [f64; 12]| Material { growth: v[0], jitter: v[1], gravity: v[2], spin: v[3], lens: v[4], glint: v[5],
                                      thick: v[6], flutter: v[7], delay: v[8], through: v[9], edge: v[10], crack: v[11] };
    Ok(match name {
        "plastic" => m([1.55, 0.35, 0.9, 1.1, 0.55, 0.45, 0.005, 0.0, 0.55, 0.12, 1.0, 1.0]),
        "paper" => m([1.45, 0.6, 0.5, 0.8, 0.35, 0.0, 0.002, 0.06, 0.6, 0.05, 0.9, 0.5]),
        "glass" => m([1.75, 0.18, 1.0, 1.3, 0.6, 0.7, 0.007, 0.0, 0.5, 0.8, 1.0, 1.0]),
        _ => bail!("material = {name:?}, expected one of ('plastic', 'paper', 'glass')"),
    })
}

/// The transition (shatter's normalised entry) on its frame `k` of `n`: the impact (px), its material, how
/// many shards, how long the cracks run first (s), how dark the shards' shadow is, the pale and the dark ink.
#[derive(Debug, Clone, Deserialize)]
pub struct Shatter {
    pub impact: [f64; 2],
    pub material: String,
    pub count: usize,
    pub seed: i64,
    pub crack: f64,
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
type M3 = [[f64; 3]; 3];

struct Shard {
    seed: P2,
    poly: Vec<P2>,
    /// The seed (then shard) on the far side of each edge (-1: the frame's).
    labels: Vec<i64>,
}

struct Flight {
    delay: f64,
    g: P2,
    v: P2,
    fall: f64,
    z: f64,
    axis: [f64; 3],
    turn: f64,
    flutter: f64,
    phase: f64,
    near: f64,
}

fn area(p: &[P2]) -> f64 {
    (0..p.len()).map(|i| {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        a[0] * b[1] - b[0] * a[1]
    }).fold(0.0, |s, v| s + v) / 2.0
}

fn centroid(p: &[P2]) -> P2 {
    let a = area(p);
    let (mut x, mut y) = (0.0, 0.0);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let f = a[0] * b[1] - b[0] * a[1];
        x += (a[0] + b[0]) * f;
        y += (a[1] + b[1]) * f;
    }
    [x / (6.0 * a), y / (6.0 * a)]
}

fn corners(w: f64, h: f64) -> [P2; 4] {
    [[-0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5]]
}

fn far_from(p: P2, w: f64, h: f64) -> f64 {
    corners(w, h).iter().map(|c| (c[0] - p[0]).hypot(c[1] - p[1])).fold(0.0, f64::max)
}

fn rot([x, y, z]: [f64; 3], ang: f64) -> M3 {
    let (s, c) = ang.sin_cos();
    let t = 1.0 - c;
    [[t * x * x + c, t * x * y - s * z, t * x * z + s * y], [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]
}

impl Shatter {
    /// The impact as the pane is cut round it: to a hundredth of a px.
    fn hit(&self) -> P2 {
        self.impact.map(|v| np::round(v, 2))
    }

    fn seeds(&self, m: &Material, w: f64, h: f64) -> Vec<P2> {
        let mut rng = PyRandom::from_text(&format!("shatter:{}", self.seed));
        let s = w.min(h);
        let [px, py] = self.hit();
        let reach = far_from(self.hit(), w, h) + 0.25 * s;
        let (mut radii, mut r) = (Vec::new(), CRUSH * s);
        while r < reach {
            radii.push(r);
            r *= m.growth;
        }
        radii.push(r);
        let spokes = kit::round((self.count as f64 - 4.0) / radii.len() as f64).max(5);
        let base = rng.uniform(0.0, 2.0 * PI);
        let turn: Vec<f64> = (0..spokes).map(|i| base + 2.0 * PI * (i as f64 + rng.uniform(-0.3, 0.3)) / spokes as f64).collect();
        let mut out: Vec<P2> = (0..4).map(|_| {
            let x = px + rng.uniform(-0.4, 0.4) * CRUSH * s;
            [x, py + rng.uniform(-0.4, 0.4) * CRUSH * s]
        }).collect();
        let step = 2.0 * PI / spokes as f64;
        for r in radii {
            for t in &turn {
                let a = t + 0.5 * step + m.jitter * step * rng.uniform(-0.5, 0.5);
                let rr = r * (1.0 + m.jitter * (m.growth - 1.0) * rng.uniform(-0.5, 0.5));
                out.push([px + rr * a.cos(), py + rr * a.sin()]);
            }
        }
        out
    }

    /// shatter.cells: each seed's part of the frame, cut by the lines halfway to the others.
    fn shards(&self, m: &Material, w: f64, h: f64) -> Vec<Shard> {
        let pts = self.seeds(m, w, h);
        let mut ids = vec![-1i64; pts.len()];
        let mut out: Vec<Shard> = Vec::new();
        for (i, &s) in pts.iter().enumerate() {
            let d2 = |j: usize| (pts[j][0] - s[0]).powi(2) + (pts[j][1] - s[1]).powi(2);
            let mut order: Vec<usize> = (0..pts.len()).filter(|&j| j != i).collect();
            order.sort_by(|&a, &b| d2(a).total_cmp(&d2(b)));
            let mut poly: Vec<P2> = vec![[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]];
            let mut labels = vec![-1i64; 4];
            for j in order {
                let q = pts[j];
                if d2(j) <= 1e-12 {
                    continue;
                }
                let far = poly.iter().map(|p| (p[0] - s[0]).powi(2) + (p[1] - s[1]).powi(2)).fold(0.0, f64::max);
                if d2(j) / 4.0 > far {
                    break;
                }
                let (a, b) = (q[0] - s[0], q[1] - s[1]);
                let c = (q[0] * q[0] + q[1] * q[1] - s[0] * s[0] - s[1] * s[1]) / 2.0;
                let (mut np, mut nl) = (Vec::new(), Vec::new());
                for k in 0..poly.len() {
                    let (p, r) = (poly[k], poly[(k + 1) % poly.len()]);
                    let (dp, dr) = (a * p[0] + b * p[1] - c, a * r[0] + b * r[1] - c);
                    if dp <= 0.0 {
                        np.push(p);
                        nl.push(labels[k]);
                    }
                    if (dp <= 0.0) != (dr <= 0.0) {
                        let t = dp / (dp - dr);
                        np.push([p[0] + (r[0] - p[0]) * t, p[1] + (r[1] - p[1]) * t]);
                        nl.push(if dp <= 0.0 { j as i64 } else { labels[k] });
                    }
                }
                (poly, labels) = (np, nl);
                if poly.len() < 3 {
                    break;
                }
            }
            if poly.len() >= 3 && area(&poly).abs() > 1e-6 {
                ids[i] = out.len() as i64;
                out.push(Shard { seed: s, poly, labels });
            }
        }
        for s in &mut out {
            for l in &mut s.labels {
                *l = if *l >= 0 { ids[*l as usize] } else { -1 };
            }
        }
        out
    }

    fn flights(&self, m: &Material, w: f64, h: f64, shards: &[Shard]) -> Vec<Flight> {
        let mut rng = PyRandom::from_text(&format!("shatter-flight:{}", self.seed));
        let s = w.min(h);
        let d_ = s3::distance(w, h);
        let far = far_from(self.hit(), w, h);
        shards.iter().map(|c| {
            let g = centroid(&c.poly);
            let (dx, dy) = (g[0] - self.hit()[0], g[1] - self.hit()[1]);
            let d = dx.hypot(dy);
            let near = 1.0 - (d / far).min(1.0);
            let mut a = if d > 1e-6 { dy.atan2(dx) } else { rng.uniform(0.0, 2.0 * PI) };
            a += rng.uniform(-0.35, 0.35);
            let u = [a.cos(), a.sin()];
            let tilt = rng.uniform(0.0, 2.0 * PI);
            let az = rng.uniform(-0.25, 0.25);
            let k = (1.0 - az * az).sqrt();
            let delay = m.delay * ((1.0 - near).powf(0.8) + rng.uniform(-0.06, 0.06)).min(1.0);
            let fall = m.gravity * s * rng.uniform(0.8, 1.2);
            let z = m.lens * d_ * (0.25 + 0.75 * near.powf(1.5)) * rng.uniform(0.7, 1.1);
            let turn = m.spin * 2.0 * PI * rng.uniform(0.6, 1.3) * *rng.choice(&[-1.0, 1.0]);
            let flutter = m.flutter * s * rng.uniform(0.6, 1.4);
            let phase = rng.uniform(0.0, 2.0 * PI);
            let mut f = Flight { delay: delay.max(0.0), g, v: [0.0; 2], fall, z,
                                 axis: [k * tilt.cos(), k * tilt.sin(), az], turn, flutter, phase, near };
            let mut speed = s * (0.25 + 0.6 * near);
            for _ in 0..40 {
                f.v = [u[0] * speed, u[1] * speed];
                let hm = homography(&f, 1.0, w, h);
                let seen: Vec<P2> = c.poly.iter().map(|&p| s3::apply(&hm, p)).collect();
                let b = kit::bounds(&seen, 0.0).map(|v| v as f64);
                if b[2] < -1.0 || b[0] > w || b[3] < -1.0 || b[1] > h {
                    break;
                }
                speed *= 1.2;
            }
            f
        }).collect()
    }
}

/// Where a shard is at share `s` of its flight: how far it has moved, its height, how it is turned.
fn at(f: &Flight, s: f64) -> (f64, f64, f64, M3) {
    let s = s.clamp(0.0, 1.0);
    let e = s.powf(2.0 - f.near);
    let sway = f.flutter * (f.phase + 3.0 * PI * s).sin() * s;
    (f.v[0] * e + sway, f.v[1] * e + f.fall * s * s, f.z * s.powf(1.2), rot(f.axis, f.turn * e))
}

fn homography(f: &Flight, s: f64, w: f64, h: f64) -> M3 {
    let (dx, dy, z, r) = at(f, s);
    let to = [f.g[0] + dx, f.g[1] + dy, z];
    s3::view(&std::array::from_fn(|i| [r[i][0], r[i][1], -r[i][0] * f.g[0] - r[i][1] * f.g[1] + to[i]]), w, h)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    n: u32,
    flag: u32,
    shadow: f32,
    pad: [f32; 3],
    ink: [f32; 4],
}

/// A flying shard as the kernel draws it: the map from the frame to the pane, its rim's colour, its face's.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Piece {
    bounds: [f32; 4],
    m: [[f32; 4]; 3],
    rim: [f32; 4],
    /// Its face: the pane times .w plus rgb, before the light.
    face: [f32; 4],
    /// The light on it, its glint.
    light: [f32; 4],
    slab: [u32; 2],
    poly: [u32; 2],
}

impl Effect for Shatter {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let m = material(&self.material)?;
        let (wi, hi) = (cx.w, cx.h);
        let (w, h) = (wi as f64, hi as f64);
        let s = w.min(h);
        let shards = self.shards(&m, w, h);
        let flights = self.flights(&m, w, h, &shards);
        let shades = Rng::new(self.seed as u64).uniforms(-1.0, 1.0, shards.len());
        let nc = kit::round(self.crack * self.fps).min(self.n - 2).max(1);
        let full = far_from(self.hit(), w, h);
        let cracking = self.k < nc;
        let reach = if cracking { full * ((self.k + 1) as f64 / nc as f64).powf(0.75) } else { full + 1.0 };
        let clock = |f: &Flight| if cracking { 0.0 } else {
            let tau = (self.k - nc + 1) as f64 / (self.n - nc) as f64;
            ((tau - f.delay) / (1.0 - f.delay)).clamp(0.0, 1.0)
        };
        let clocks: Vec<f64> = flights.iter().map(clock).collect();
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let n = plane_bytes(wi, hi);
        let pane = if self.k == 0 {
            let b = cx.scratch("shatter.pane", n);
            let (z, [ix, iy]) = (1.0 - PUNCH, self.hit());
            let fwd = [z, 0.0, (1.0 - z) * ix, 0.0, z, (1.0 - z) * iy].map(|v| v as f32);
            warp(cx, &src, (wi, hi), &b, (wi, hi), &figure::inverse(&fwd), figure::BORDER_REPLICATE, [0.0; 3]);
            b
        } else {
            src.clone()
        };
        let plate = if cracking { src.clone() } else { self.plate.draw(cx, files)? };
        // the pane still standing: each shard its shade of it, a pixel's shard the nearest seed's
        let cells: Vec<[f32; 4]> = shards.iter().zip(&flights).zip(&shades).zip(&clocks).map(|(((c, f), u), t)| {
            let d = (f.g[0] - self.hit()[0]).hypot(f.g[1] - self.hit()[1]) as f32;
            let shade = if d <= reach as f32 || !cracking { (1.0 + 0.05 * u) as f32 } else { 1.0 };
            [c.seed[0] as f32, c.seed[1] as f32, shade, (*t <= 0.0) as u32 as f32]
        }).collect();
        let table = cx.table("shatter.cells", &cells);
        let p = Params { w: wi, h: hi, n: cells.len() as u32, flag: 0, shadow: self.shadow as f32, pad: [0.0; 3],
                         ink: kit::v4(self.ink) };
        kit::pass(cx, SRC, "stand", &p, &[(1, &pane), (2, &dst), (3, &plate), (4, &table)], (wi, hi));
        // the shards in flight, the furthest first
        struct Pose {
            z: f64,
            on: Vec<P2>,
            piece: Piece,
        }
        let mut points: Vec<[f32; 2]> = Vec::new();
        let mut poses = Vec::new();
        for (c, (f, &t)) in shards.iter().zip(flights.iter().zip(&clocks)) {
            if t <= 0.0 || t >= 1.0 {
                continue;
            }
            let (dx, dy, z, r) = at(f, t);
            let to = [f.g[0] + dx, f.g[1] + dy, z];
            let lift = |p: &P2, d: f64| -> [f64; 3] {
                let q = [p[0] - f.g[0], p[1] - f.g[1]];
                std::array::from_fn(|i| r[i][0] * q[0] + r[i][1] * q[1] + to[i] - r[i][2] * d)
            };
            let x: Vec<[f64; 3]> = c.poly.iter().map(|p| lift(p, 0.0)).collect();
            let seen: Vec<P2> = x.iter().map(|&p| s3::project(p, w, h).0).collect();
            let mut all = seen.clone();
            all.extend(c.poly.iter().map(|p| s3::project(lift(p, m.thick * s), w, h).0));
            let slab = s3::hull(&all);
            let front = (area(&seen) > 0.0) == (area(&c.poly) > 0.0);
            let side = if front { 1.0 } else { -1.0 };
            let nn = [r[0][2] * side, r[1][2] * side, r[2][2] * side];
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let amb = if front { 0.55 } else { 0.78 };
            let light = s3::light();
            let lam = amb + (1.0 - amb) * dot(nn, light).max(0.0) / light[2];
            let glint = m.glint * dot(nn, s3::half()).max(0.0).powf(40.0);
            let rim = m.edge * (0.85 + 0.3 * (1.0 - nn[2].abs())).min(1.0);
            let inv = s3::invert(&homography(f, t, w, h));
            let row = |i: usize| [inv[i][0] as f32, inv[i][1] as f32, inv[i][2] as f32, 0.0];
            let mut put = |v: &[P2]| {
                let first = points.len() as u32;
                points.extend(v.iter().map(|p| p.map(|v| (v * 8.0).round_ties_even() as f32 / 8.0)));
                [first, v.len() as u32]
            };
            let (slab_at, poly_at) = (put(&slab), put(&seen));
            let k = if front { 1.0 } else { m.through };
            let own = |v: f64| self.back.map(|c| (c as f64 * v) as f32);
            let face = own(1.0 - k);
            poses.push(Pose {
                z: x.iter().map(|p| p[2]).sum::<f64>() / x.len() as f64,
                on: x.iter().map(|p| { let run = s3::shadow_run(); [p[0] + p[2] * run[0], p[1] + p[2] * run[1]] }).collect(),
                piece: Piece { bounds: kit::bounds(&all, 3.0), m: [row(0), row(1), row(2)], rim: kit::v4(own(rim)),
                               face: [face[0], face[1], face[2], k as f32],
                               light: [lam as f32, glint.min(0.9) as f32, 0.0, 0.0], slab: slab_at, poly: poly_at },
            });
        }
        if self.shadow > 0.0 && !poses.is_empty() {
            let shade = self.shadows(cx, &poses.iter().map(|p| (p.z, &p.on[..])).collect::<Vec<_>>());
            kit::pass(cx, SRC, "darken", &p, &[(2, &dst), (3, &shade)], (wi, hi));
        }
        self.cracks(cx, &dst, &shards, &clocks, reach, m.crack, s);
        poses.sort_by(|a, b| a.z.total_cmp(&b.z));
        let light = kit::v4(self.back);
        for some in poses.chunks(256) {
            let pieces: Vec<Piece> = some.iter().map(|p| p.piece).collect();
            let (pieces_b, points_b) = (cx.table("shatter.pieces", &pieces), cx.table("shatter.points", &points));
            let p = Params { n: pieces.len() as u32, ink: light, ..p };
            kit::pass(cx, SRC, "fly", &p, &[(1, &pane), (2, &dst), (5, &pieces_b), (9, &points_b)], (wi, hi));
        }
        Ok(Drawn::Dst)
    }
}

impl Shatter {
    /// The shards' shadows on what is behind them (shatter._shadow), a plane (.x) of the frame's size.
    fn shadows(&self, cx: &mut Ctx, poses: &[(f64, &[P2])]) -> wgpu::Buffer {
        let (w, h) = (cx.w, cx.h);
        let s = w.min(h) as f64;
        const ST: u32 = 4;
        let (sw, sh) = (w.div_ceil(ST), h.div_ceil(ST));
        let small = plane_bytes(sw, sh);
        let (keep, band, t) = (cx.scratch("kit.keep", small), cx.scratch("kit.band", small), cx.scratch("kit.t", small));
        figure::fill(cx, &keep, sw, sh, [1.0; 3]);
        for b in SHADOW_BANDS.windows(2) {
            let some: Vec<&(f64, &[P2])> = poses.iter().filter(|p| b[0] * s <= p.0 && p.0 < b[1] * s).collect();
            if some.is_empty() {
                continue;
            }
            let (mut heads, mut points) = (Vec::<[f32; 4]>::new(), Vec::<[f32; 2]>::new());
            for (_, on) in &some {
                let q: Vec<P2> = on.iter().map(|p| p.map(|v| v / ST as f64)).collect();
                heads.push(kit::bounds(&q, 3.0));
                heads.push([points.len() as u32, q.len() as u32, 0, 0].map(f32::from_bits));
                points.extend(q.iter().map(|p| p.map(|v| v as f32)));
            }
            let (heads_b, points_b) = (cx.table("shatter.heads", &heads), cx.table("shatter.points", &points));
            let p = Params { w: sw, h: sh, n: some.len() as u32, flag: 0, shadow: 0.65, pad: [0.0; 3], ink: [0.0; 4] };
            kit::pass(cx, SRC, "cast_band", &p, &[(2, &band), (4, &heads_b), (9, &points_b)], (sw, sh));
            let zm = some.iter().map(|p| p.0).sum::<f64>() / some.len() as f64;
            figure::blur(cx, &band, &band, &t, sw, sh, ((0.003 * s + 0.16 * zm) / ST as f64).max(0.5));
            kit::pass(cx, SRC, "band_keep", &p, &[(1, &band), (2, &keep)], (sw, sh));
        }
        let p = Params { w: sw, h: sh, n: 0, flag: 0, shadow: 0.0, pad: [0.0; 3], ink: [0.0; 4] };
        kit::pass(cx, SRC, "flip", &p, &[(2, &keep)], (sw, sh));
        let out = cx.scratch("kit.shadow", plane_bytes(w, h));
        figure::resize_linear(cx, &keep, (sw, sh), &out, (w, h));
        out
    }

    /// The cracks between shards still standing, within `reach` px of the impact: a dark line and a pale one.
    #[allow(clippy::too_many_arguments)]
    fn cracks(&self, cx: &mut Ctx, dst: &wgpu::Buffer, shards: &[Shard], clocks: &[f64], reach: f64, k: f64, s: f64) {
        let (w, h) = (cx.w, cx.h);
        let px = s / 1080.0;
        let lw = kit::round(3.5 * px).max(2);
        let one = (1i64 << SUB) as f64;
        let o = kit::round((1.3 * px).max(1.0) * one);
        let cracking = clocks.iter().all(|&t| t <= 0.0);
        let (mut pale, mut dark) = (Vec::<lines::Segment>::new(), Vec::<lines::Segment>::new());
        for (i, c) in shards.iter().enumerate() {
            for (e, &j) in c.labels.iter().enumerate() {
                if j <= i as i64 || (!cracking && clocks[i] > 0.0 && clocks[j as usize] > 0.0) {
                    continue;
                }
                let Some((a, b)) = within(c.poly[e], c.poly[(e + 1) % c.poly.len()], self.hit(), reach) else { continue };
                let q = |v: f64| kit::round(v * one);
                let line = |d: i64, v: i64, t: i64| [q(a[0]) + d, q(a[1]) + d, q(b[0]) + d, q(b[1]) + d, v, t, 3];
                pale.push(line(0, 150, lw));
                pale.push(line(0, 255, (lw / 2).max(1)));
                dark.push(line(o, 255, (lw - 1).max(1)));
            }
        }
        if pale.is_empty() {
            return;
        }
        let masks = cx.scratch("shatter.cracks", lines::mask_bytes(2, w, h));
        lines::draw(cx, &[&dark, &pale], SUB, (w, h), &masks);
        kit::ink(cx, dst, &masks, 0, self.ink, (k * 0.4) as f32);
        kit::ink(cx, dst, &masks, w * h, self.back, (k * 0.8) as f32);
    }
}

/// The part of segment a b within `r` of `c`.
fn within(a: P2, b: P2, c: P2, r: f64) -> Option<(P2, P2)> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (fx, fy) = (a[0] - c[0], a[1] - c[1]);
    let (qa, qb, qc) = (dx * dx + dy * dy, 2.0 * (fx * dx + fy * dy), fx * fx + fy * fy - r * r);
    let disc = qb * qb - 4.0 * qa * qc;
    if qa <= 1e-12 || disc <= 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let (t0, t1) = (((-qb - sq) / (2.0 * qa)).max(0.0), ((-qb + sq) / (2.0 * qa)).min(1.0));
    (t1 > t0).then(|| ([a[0] + dx * t0, a[1] + dy * t0], [a[0] + dx * t1, a[1] + dy * t1]))
}
