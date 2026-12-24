//! cards: television test cards thrown past the lens, turning (eralook.cards, eralook: cards_at,
//! card_corners; colorbars: the bars on their front, the ruled back; shaders/fx_cards.wgsl).

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::kit::{self, Source};
use super::sheet3d as s3;
use super::{Ctx, Decoded, Drawn, Effect};

const SRC: Source = ("fx_cards", concat!(include_str!("../shaders/poly.wgsl"), "\n", include_str!("../shaders/fx_cards.wgsl")));
const LENS: f64 = 1.3;
const RATIO: f64 = 4.0 / 3.0;
const THICK: f64 = 0.03;
const GAP: f64 = 0.06;
const TEX: [usize; 2] = [512, 384];
const NEUTRALS: [&str; 9] = ["base", "surface", "overlay", "muted", "subtle", "text", "hl_low", "hl_med", "hl_high"];
const ACCENTS: [&str; 6] = ["gold", "rose", "foam", "iris", "love", "pine"];
const TRUE: [[f64; 3]; 7] = [[0.75, 0.75, 0.75], [0.75, 0.75, 0.0], [0.0, 0.75, 0.75], [0.0, 0.75, 0.0], [0.75, 0.0, 0.75],
                             [0.75, 0.0, 0.0], [0.0, 0.0, 0.75]];

/// The entry (eralook's normalised `cards`) at clip second `t`: `hits` on their frames, `palette` its slots'
/// colours (display 0..1), `s` its strength.
#[derive(Debug, Clone, Deserialize)]
pub struct Cards {
    pub index: u64,
    pub count: usize,
    pub size: f64,
    pub life: f64,
    pub spin: f64,
    pub path: String,
    pub style: String,
    pub shadow: f64,
    pub seed: u64,
    pub palette: BTreeMap<String, [f64; 3]>,
    pub hits: Vec<f64>,
    pub t: f64,
    pub s: f64,
}

type V3 = [f64; 3];

fn luminance(c: V3) -> f64 {
    let l = c.map(|c| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) });
    0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]
}

fn mix(a: V3, b: V3, t: f64) -> V3 {
    std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t)
}

/// A row of flat bars across the texture from `y0` to `y1`, as wide as `widths` say.
fn row(out: &mut [V3], y0: usize, y1: usize, cols: &[V3], widths: &[f64]) {
    let w = TEX[0];
    let total: f64 = widths.iter().sum();
    let mut done = 0.0;
    let mut a = 0usize;
    for (c, wide) in cols.iter().zip(widths) {
        done += wide;
        let b = (done / total * w as f64).round_ties_even() as usize;
        for y in y0..y1 {
            out[y * w + a..y * w + b].fill(*c);
        }
        a = b;
    }
}

impl Cards {
    fn neutrals(&self) -> (V3, V3) {
        let ns = || NEUTRALS.iter().filter_map(|s| self.palette.get(*s).copied());
        let by = |a: &V3, b: &V3| luminance(*a).total_cmp(&luminance(*b));
        (ns().max_by(by).unwrap_or([1.0; 3]), ns().min_by(by).unwrap_or([0.0; 3]))
    }

    fn dawn(&self) -> Vec<V3> {
        let mut acc: Vec<V3> = ACCENTS.iter().filter_map(|s| self.palette.get(*s).copied()).collect();
        acc.sort_by(|a, b| luminance(*b).total_cmp(&luminance(*a)));
        [vec![self.neutrals().0], acc].concat()
    }

    /// The front and the back (colorbars.texture, colorbars.back), their corners rounded, rgb premultiplied.
    fn faces(&self) -> [Vec<[f32; 4]>; 2] {
        let [w, h] = TEX;
        let (white, black) = self.neutrals();
        let dawn = self.dawn();
        let mut front = vec![[0.0; 3]; w * h];
        let at = |f: f64| (f * h as f64).round_ties_even() as usize;
        let (mid, foot) = (at(if self.style == "both" { 0.5 } else { 0.67 }), at(0.75));
        let top = if self.style == "true" { TRUE.to_vec() } else { dawn.clone() };
        let even = [1.0; 7];
        row(&mut front, 0, mid, &top, &even[..top.len()]);
        let set = |v: f64| [0.075 + v; 3];
        match self.style.as_str() {
            "both" => row(&mut front, mid, foot, &TRUE, &even),
            "dawn" => row(&mut front, mid, foot, &[top[6], black, top[4], black, top[2], black, top[0]], &even),
            _ => row(&mut front, mid, foot, &[TRUE[6], set(0.0), TRUE[4], set(0.0), TRUE[2], set(0.0), TRUE[0]], &even),
        }
        let bottom = if self.style == "dawn" {
            let deep = |slot: &str, or: V3| self.palette.get(slot).map_or(or, |c| mix(*c, black, 0.45));
            [deep("pine", [0.0, 0.129, 0.298]), white, deep("iris", [0.196, 0.0, 0.416]), black,
             mix(black, white, -0.04 / 0.9).map(|v| v.max(0.0)), black, mix(black, white, 0.04), black]
        } else {
            [[0.0, 0.129, 0.298], [1.0; 3], [0.196, 0.0, 0.416], set(0.0), set(-0.04), set(0.0), set(0.04), set(0.0)]
        };
        let third = 1.0 / 3.0;
        row(&mut front, foot, h, &bottom, &[1.25, 1.25, 1.25, 1.25, third, third, third, 1.0]);
        let rule = self.palette.get("hl_med").copied().unwrap_or(mix(white, black, 0.15));
        let ink = mix(black, white, 0.25);
        let (wf, hf) = (w as f64, h as f64);
        let period = hf / 9.0;
        let line = |x: usize, n: f64| {
            let v = x as f64 + 0.5 - (n / 2.0) % period;
            let d = ((v + period / 2.0).rem_euclid(period) - period / 2.0).abs();
            ((hf / 600.0).max(0.5) - d + 0.5).clamp(0.0, 1.0)
        };
        let mut back: Vec<V3> = (0..w * h).map(|i| {
            let (x, y) = (i % w, i / w);
            let ring = ((hf / 90.0).max(0.75) - ((x as f64 + 0.5 - wf / 2.0).hypot(y as f64 + 0.5 - hf / 2.0) - 0.3 * hf).abs() + 0.5).clamp(0.0, 1.0);
            mix(mix(white, rule, line(x, wf).max(line(y, hf))), ink, ring)
        }).collect();
        let foot = ((hf / 14.0).round_ties_even() as usize).max(1);
        row(&mut back, h - foot, h, &dawn[1..], &even[..dawn.len() - 1]);
        let r = 0.05 * hf;
        [front, back].map(|f| f.iter().enumerate().map(|(i, c)| {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let (qx, qy) = (((x - wf / 2.0).abs() - (wf / 2.0 - r)).max(0.0), ((y - hf / 2.0).abs() - (hf / 2.0 - r)).max(0.0));
            let d = if qx > 0.0 && qy > 0.0 { r - qx.hypot(qy) } else { x.min(wf - x).min(y.min(hf - y)) };
            let a = d.clamp(0.0, 1.0);
            [c[0] * a, c[1] * a, c[2] * a, a].map(|v| v as f32)
        }).collect())
    }

    /// The cards in the air, the furthest first: each one's middle (from the lens, frame heights) and its turn.
    fn flights(&self, aspect: f64) -> Vec<(V3, [V3; 3])> {
        let tau = 2.0 * std::f64::consts::PI;
        let mut hits = self.hits.clone();
        hits.sort_by(f64::total_cmp);
        let mut out = Vec::new();
        for (i, h) in hits.iter().enumerate() {
            for c in 0..self.count {
                let age = self.t - (h + c as f64 * GAP);
                if !(0.0..self.life).contains(&age) {
                    continue;
                }
                let mut r = Rng::new(&[self.seed, self.index, 91, (i * self.count + c) as u64][..]);
                let e = age / self.life;
                let (u, v, z) = if self.path == "in" {
                    let (u0, v0) = (r.uniform(-0.25, 0.25) * aspect.min(1.0), r.uniform(-0.15, 0.15));
                    let ang = r.uniform(0.0, tau);
                    let reach = 0.5 * aspect.hypot(1.0) + 0.6;
                    let (u1, v1) = (reach * ang.cos(), 0.8 * reach * ang.sin());
                    let k = e.powf(1.5);
                    (u0 + (u1 - u0) * k, v0 + (v1 - v0) * k, 7.0 * (0.45f64 / 7.0).powf(e))
                } else {
                    let side = if r.integers(0, 2) != 0 { 1.0 } else { -1.0 };
                    let z = r.uniform(1.0, 2.2);
                    let (v0, arc) = (r.uniform(-0.3, 0.3), r.uniform(-0.12, 0.12));
                    let edge = 0.5 * aspect + 0.6 * self.size * LENS / z * RATIO;
                    (side * (-edge + 2.0 * edge * e), v0 + arc * 4.0 * e * (1.0 - e), z)
                };
                let a = r.normals(0.0, 1.0, 3);
                let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
                let [x, y, zz] = [a[0] / n, a[1] / n, a[2] / n];
                let (s, c) = (r.uniform(0.0, tau) + tau * self.spin * r.uniform(0.8, 1.2) * age).sin_cos();
                let t = 1.0 - c;
                let turn = [[1.0 - t * (y * y + zz * zz), t * x * y - s * zz, t * x * zz + s * y],
                            [t * x * y + s * zz, 1.0 - t * (x * x + zz * zz), t * y * zz - s * x],
                            [t * x * zz - s * y, t * y * zz + s * x, 1.0 - t * (x * x + y * y)]];
                out.push(([u * z / LENS, v * z / LENS, z], turn));
            }
        }
        out.sort_by(|a, b| b.0[2].total_cmp(&a.0[2]));
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    fw: u32,
    n: u32,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
    dark: f32,
    opacity: f32,
    pad: [f32; 2],
}

/// A face as the kernel draws it: the map from the frame to its texture (a flat edge: its colour), its light.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Face {
    m: [[f32; 4]; 3],
    colour: [f32; 4],
    /// Its light and glint; which face: 0 front, 1 back, 2 an edge.
    light: [f32; 3],
    kind: u32,
    points: [u32; 4],
}

impl Effect for Cards {
    fn draw(&self, cx: &mut Ctx, _files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (wi, hi) = (cx.w, cx.h);
        let (w, h) = (wi as f64, hi as f64);
        let flights = self.flights(w / h);
        if self.s <= 0.0 || flights.is_empty() {
            return Ok(Drawn::Src);
        }
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, wi, hi);
        let mut slots: Vec<_> = self.palette.iter().collect();
        slots.sort_by(|a, b| a.0.cmp(b.0));
        let n = (TEX[0] * TEX[1]) as u64 * 32;
        let texture = kit::once(cx, &format!("cards.{}.{slots:?}", self.style), n, |cx, out| {
            let faces = cx.table("cards.faces", &self.faces().concat());
            cx.enc.copy_buffer_to_buffer(&faces, 0, out, 0, n);
            Ok(())
        })?;
        let paper = self.neutrals().0;
        let light = { let v = [-0.35, 0.55, -0.75f64]; let l = v.iter().map(|x| x * x).sum::<f64>().sqrt(); v.map(|x| x / l) };
        let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        for (c, r) in flights {
            let hh = 0.5 * self.size;
            let (hw, ht) = (hh * RATIO, 0.5 * THICK * self.size);
            let p: Vec<V3> = [-ht, ht].iter().flat_map(|&z| [[-hw, hh, z], [hw, hh, z], [hw, -hh, z], [-hw, -hh, z]])
                .map(|q| std::array::from_fn(|i| dot(r[i], q) + c[i])).collect();
            if p.iter().any(|q| q[2] < 0.05) {
                continue;
            }
            let seen = |q: V3| [(w - 1.0) / 2.0 + LENS * q[0] / q[2] * h, (h - 1.0) / 2.0 - LENS * q[1] / q[2] * h];
            let flat: Vec<[f64; 2]> = p.iter().map(|&q| seen(q)).collect();
            let tall = LENS * self.size / c[2] * h;
            let blur = (0.05 * tall).max(0.6);
            let b = kit::bounds(&flat, 0.06 * tall + 3.0 * blur + 2.0).map(|v| v as f64);
            let (x0, y0) = (b[0].floor().max(0.0), b[1].floor().max(0.0));
            let (x1, y1) = ((b[2].ceil() + 1.0).min(w), (b[3].ceil() + 1.0).min(h));
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let mut points: Vec<[f32; 2]> = Vec::new();
            let mut put = |v: &[[f64; 2]], dx: f64, dy: f64| {
                let first = points.len() as u32;
                points.extend(v.iter().map(|q| [(q[0] + dx) as f32, (q[1] + dy) as f32]));
                [first, v.len() as u32, 0, 0]
            };
            let hull = put(&s3::hull(&flat), 0.03 * tall, 0.05 * tall);
            let mut faces = Vec::new();
            for (kind, idx, n0) in [(0u32, [0usize, 1, 2, 3], [0.0, 0.0, -1.0]), (1, [5, 4, 7, 6], [0.0, 0.0, 1.0]),
                                    (2, [4, 5, 1, 0], [0.0, 1.0, 0.0]), (2, [1, 5, 6, 2], [1.0, 0.0, 0.0]),
                                    (2, [3, 2, 6, 7], [0.0, -1.0, 0.0]), (2, [4, 0, 3, 7], [-1.0, 0.0, 0.0])] {
                let nn: V3 = std::array::from_fn(|i| dot(r[i], n0));
                let mid: V3 = std::array::from_fn(|i| idx.iter().map(|&k| p[k][i]).sum::<f64>() / 4.0);
                if dot(nn, mid) >= 0.0 {
                    continue;
                }
                let away = dot(mid, mid).sqrt().max(1e-9);
                let half: V3 = std::array::from_fn(|i| light[i] - mid[i] / away);
                let hl = dot(half, half).sqrt().max(1e-9);
                let gain = 0.62 + 0.48 * dot(nn, light).max(0.0);
                let glint = 0.3 * (dot(nn, half) / hl).max(0.0).powi(40);
                let quad: Vec<[f64; 2]> = idx.iter().map(|&k| flat[k]).collect();
                let mut m = [[0.0f32; 4]; 3];
                if kind < 2 {
                    // the texture's px to the face in space, to the frame; and back
                    let (o, a, b) = (p[idx[0]], p[idx[1]], p[idx[3]]);
                    let du: V3 = std::array::from_fn(|i| (a[i] - o[i]) / TEX[0] as f64);
                    let dv: V3 = std::array::from_fn(|i| (b[i] - o[i]) / TEX[1] as f64);
                    let s: s3::M3 = std::array::from_fn(|i| [du[i], dv[i], o[i] + 0.5 * (du[i] + dv[i])]);
                    let to = [std::array::from_fn(|q| (w - 1.0) / 2.0 * s[2][q] + LENS * h * s[0][q]),
                              std::array::from_fn(|q| (h - 1.0) / 2.0 * s[2][q] - LENS * h * s[1][q]), s[2]];
                    m = s3::invert(&to).map(|r| [r[0] as f32, r[1] as f32, r[2] as f32, 0.0]);
                }
                let own = paper.map(|v| (v * gain + glint).clamp(0.0, 1.0) as f32);
                faces.push(Face { m, colour: kit::v4(own), light: [gain as f32, glint as f32, 0.0], kind, points: put(&quad, 0.0, 0.0) });
            }
            let (bw, bh) = ((x1 - x0) as u32, (y1 - y0) as u32);
            let base = Params { w: bw, h: bh, fw: wi, n: hull[1], x0: x0 as u32, y0: y0 as u32, tw: TEX[0] as u32, th: TEX[1] as u32,
                                dark: (0.6 * self.shadow * self.s) as f32, opacity: self.s as f32, pad: [0.0; 2] };
            let (mask, t) = (cx.scratch("cards.mask", plane_bytes(bw, bh)), cx.scratch("kit.t", plane_bytes(bw, bh)));
            let points_b = cx.table("cards.points", &points);
            kit::pass(cx, SRC, "shade", &base, &[(2, &mask), (9, &points_b)], (bw, bh));
            figure::blur(cx, &mask, &mask, &t, bw, bh, blur);
            let faces_b = cx.table("cards.faces", &faces);
            kit::pass(cx, SRC, "card", &Params { n: faces.len() as u32, ..base },
                      &[(1, &mask), (2, &dst), (3, &texture), (4, &faces_b), (9, &points_b)], (bw, bh));
        }
        Ok(Drawn::Dst)
    }
}
