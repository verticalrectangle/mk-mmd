//! The figure, or the whole picture, as polished metal (eralook, `chrome`): bands of light along its shape, a glow
//! where they are brightest, sparkles, soap bubbles.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use anyhow::Result;
use mk_base::rng::Rng;
use serde::Deserialize;

use super::fields::Region;
use super::looks::{Sheen, sheen};
use super::plan::{Plan, luma, values};
use super::recipe::{By, File, Form, Past, Step};
use super::{Ctx, Decoded, Drawn, Effect, Input};

/// Seconds a sparkle lives, and the burst a hit sets off; how far a hit swings the light, and for how long.
const SPARKLE_LIFE: f64 = 0.7;
const BURST: f64 = 0.45;
const SWING: [f64; 2] = [0.15, 0.4];
/// A star's reach, a share of the short side.
const STAR: f64 = 0.045;

/// The entry on a frame: `t` its clip second, `s` its strength, `hits` the clip seconds of its hits as frames show them.
#[derive(Debug, Clone, Deserialize)]
pub struct Chrome {
    pub index: u64,
    pub t: f64,
    pub s: f64,
    pub from: f64,
    pub seed: u64,
    pub sheen: f64,
    pub iris: f64,
    pub bands: f64,
    pub speed: f64,
    pub colors: Vec<[f32; 3]>,
    pub bloom: f64,
    pub sparkles: u32,
    pub bubbles: u32,
    pub hits: Vec<f64>,
    #[serde(default)]
    pub mask: Option<Region>,
}

struct Star {
    at: [f64; 2],
    size: f64,
    angle: f64,
}

impl Chrome {
    fn phase(&self) -> f64 {
        let on = self.hits.iter().filter(|h| self.from <= **h && **h <= self.t && self.t < **h + SWING[1]);
        self.speed * (self.t - self.from) + SWING[0] * on.map(|h| (PI * (self.t - h) / SWING[1]).sin()).sum::<f64>()
    }

    /// The sparkles on now, in shares of the figure's box.
    fn stars(&self) -> Vec<Star> {
        let n = self.sparkles as u64;
        let rng = |v: &[u64]| Rng::new(&[&[self.seed, self.index], v].concat()[..]);
        let mut out: Vec<Star> = (0..n).map(|j| {
            let mut r = rng(&[61, j]);
            let life = SPARKLE_LIFE * r.uniform(0.75, 1.3);
            let u = (self.t - self.from) / life + r.uniform(0.0, 1.0);
            let mut q = rng(&[62, j, u.floor() as u64]);
            let at = [q.uniform(0.05, 0.95), q.uniform(0.05, 0.95)];
            Star { at, angle: q.uniform(0.0, 45.0), size: (PI * (u - u.floor())).sin().powi(2) }
        }).collect();
        if let Some(h) = self.hits.iter().rfind(|h| **h <= self.t).filter(|h| self.t - **h < BURST) {
            let left = 1.0 - (self.t - h) / BURST;
            out.extend((0..n).map(|j| {
                let mut q = rng(&[63, j, (h * 1000.0).round_ties_even() as u64]);
                let at = [q.uniform(0.05, 0.95), q.uniform(0.05, 0.95)];
                Star { at, size: left * q.uniform(0.7, 1.2), angle: q.uniform(0.0, 45.0) }
            }));
        }
        out
    }

    fn metal(&self, p: &mut Plan, [w, h]: [u32; 2], [x0, y0, x1, y1]: [i32; 4], px: f64) {
        let size = [(x1 - x0) as u32, (y1 - y0) as u32];
        let at = || values([("x0", x0 as f64), ("y0", y0 as f64)]);
        p.plane("pic", size, &["in"], at(), "return in_(p + vec2<i32>(i32(x0), i32(y0)));");
        p.plane("cover", size, &["part"], at(), "return part(p + vec2<i32>(i32(x0), i32(y0)));");
        let how = Sheen { phase: self.phase(), colors: &self.colors, sheen: self.sheen, iris: self.iris, bands: self.bands };
        sheen(p, "pic", self.mask.is_some().then_some("cover"), size, px, &how);
        let s = self.s.clamp(0.0, 1.0);
        let v = || at().into_iter().chain(values([("s", s)])).collect();
        p.formula("out", Some([x0, y0, x1, y1]), &["metal", "cover"], v(),
                  "let q = p - vec2<i32>(i32(x0), i32(y0));
                   return vec4<f32>(old.xyz + (metal(q).xyz - old.xyz) * (cover(q).x * s), old.w);");
        if self.bloom <= 0.0 {
            return;
        }
        // the brightest of it, at a share of the size, blurred twice and laid over as light
        let g = (96.0 * px).ceil() as i32 + 2;
        let wide = [(x0 - g).max(0), (y0 - g).max(0), (x1 + g).min(w as i32), (y1 + g).min(h as i32)];
        let big = super::plan::size(wide);
        p.plane("lit", big, &["metal", "cover"], values([("x0", (x0 - wide[0]) as f64), ("y0", (y0 - wide[1]) as f64)]),
                "let q = p - vec2<i32>(i32(x0), i32(y0));
                 let c = metal_or(q).xyz * cover_or(q).x;
                 let k = clamp((luma_of(c) - 0.7) / 0.3, 0.0, 1.0);
                 return vec4<f32>(c * (k * k), 0.0);");
        let k = (10.0 * px / 2.5).round_ties_even().clamp(1.0, 4.0);
        let small = big.map(|n| (n / k as u32).max(1));
        p.steps.push(Step::Resize { from: "lit".into(), to: "glow".into(), size: small, by: By::Area });
        p.steps.push(Step::Copy { from: "glow".into(), to: "glow_wide".into() });
        for (plane, sigma) in [("glow", (10.0 * px / k).max(0.5)), ("glow_wide", (32.0 * px / k).max(1.0))] {
            p.steps.push(Step::Blur { plane: plane.into(), sigma: [sigma; 2], past: Past::MirrorOnce });
        }
        p.formula("glow", None, &["glow_wide"], Vec::new(), "return old + 0.6 * glow_wide(p);");
        p.steps.push(Step::Resize { from: "glow".into(), to: "lit".into(), size: big, by: By::Linear });
        p.formula("out", Some(wide), &["lit"], values([("x0", wide[0] as f64), ("y0", wide[1] as f64), ("k", self.bloom * s)]),
                  "let c = lit(p - vec2<i32>(i32(x0), i32(y0))).xyz * k;
                   return vec4<f32>(1.0 - (1.0 - old.xyz) * (1.0 - unit3(c)), old.w);");
    }

    fn star(&self, p: &mut Plan, [x, y]: [f64; 2], r: f64, angle: f64, frame: (u32, u32)) {
        let Some(b) = super::plan::around(&[[x, y]], 1.6 * r + 2.0, frame) else { return };
        let mut forms: Vec<Form> = (0..8).map(|k| {
            let a = angle.to_radians() + k as f64 * PI / 4.0;
            let l = if k % 2 == 0 { r } else { 0.42 * r };
            let (s, c) = a.sin_cos();
            Form::Fill { points: vec![[x + s * 0.11 * r, y + c * 0.11 * r], [x + c * l, y - s * l], [x - s * 0.11 * r, y - c * 0.11 * r]], v: 1.0 }
        }).collect();
        forms.push(Form::Fill { points: (0..12).map(|i| TAU * i as f64 / 12.0).map(|a| [x + 0.16 * r * a.cos(), y + 0.16 * r * a.sin()]).collect(), v: 1.0 });
        p.draw("star", b, forms);
        p.steps.push(Step::Copy { from: "star".into(), to: "shine".into() });
        p.steps.push(Step::Blur { plane: "shine".into(), sigma: [(0.18 * r).max(0.5); 2], past: Past::MirrorOnce });
        let c = self.colors[0].map(f64::from);
        p.formula("out", Some(b), &["star", "shine"], values([("x0", b[0] as f64), ("y0", b[1] as f64), ("r", c[0]), ("g", c[1]), ("b", c[2])]),
                  "let q = p - vec2<i32>(i32(x0), i32(y0));
                   let c = 1.0 - (1.0 - old.xyz) * (1.0 - unit3(0.7 * shine(q).x * vec3<f32>(r, g, b)));
                   return vec4<f32>(mix(c, vec3<f32>(1.0), star(q).x), old.w);");
    }

    fn bubble(&self, p: &mut Plan, j: u64, [w, h]: [u32; 2]) {
        let mut q = Rng::new(&[self.seed, self.index, 71, j][..]);
        let (x0, speed, size, y0, ph) = (q.uniform(0.06, 0.94), q.uniform(0.05, 0.12), q.uniform(0.025, 0.06), q.uniform(0.0, 1.0), q.uniform(0.0, 1.0));
        let u = self.t - self.from;
        let y = (y0 - speed * u).rem_euclid(1.0 + 4.0 * size) - 2.0 * size;
        let x = x0 + 0.02 * (TAU * (0.45 * u + ph)).sin();
        let c = [x * w as f64, y * h as f64];
        let r = size * w.min(h) as f64;
        if r < 2.0 {
            return;
        }
        let Some(b) = super::plan::around(&[c], r + 3.0, (w, h)) else { return };
        let v = values([("cx", c[0]), ("cy", c[1]), ("r", r), ("turn", (0.15 * u + ph).rem_euclid(1.0)), ("cs", 35f64.to_radians().cos()),
                        ("sn", 35f64.to_radians().sin())]);
        p.formula("out", Some(b), &["colours"], v,
                  "let q = vec2<f32>(p) - vec2<f32>(cx, cy);
                   let d = length(q);
                   let body = clamp(r - d + 0.5, 0.0, 1.0);
                   let rim = clamp(0.07 * r - abs(d - 0.93 * r) + 0.5, 0.0, 1.0) * body;
                   let e = clamp((d / r - 0.55) / 0.45, 0.0, 1.0);
                   let n = colours_size().x;
                   let a = fract(atan2(q.y, q.x) / 6.283185307 + turn) * f32(n);
                   let i = i32(floor(a)) % n;
                   let tint = mix(colours(vec2<i32>(i, 0)).xyz, colours(vec2<i32>((i + 1) % n, 0)).xyz, a - floor(a));
                   var c = old.xyz * (1.0 - 0.12 * body) + tint * (0.12 * body);
                   c = 1.0 - (1.0 - c) * (1.0 - unit3(tint * (0.5 * e * e * body + 0.6 * rim)));
                   let s = (q + vec2<f32>(0.38, 0.42) * r) / (vec2<f32>(0.42, 0.24) * r);
                   let oval = clamp((1.0 - length(vec2<f32>(s.x * cs + s.y * sn, s.y * cs - s.x * sn))) * 0.126 * r + 0.5, 0.0, 1.0);
                   c = mix(c, vec3<f32>(1.0), 0.85 * oval * body);
                   let spot = clamp(0.1 * r - length(q - vec2<f32>(0.45 * r)) + 0.5, 0.0, 1.0);
                   return vec4<f32>(mix(c, vec3<f32>(1.0), 0.6 * spot), old.w);");
    }
}

impl Effect for Chrome {
    fn inputs(&self) -> Vec<Input> {
        self.mask.iter().map(Region::input).collect()
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let s = self.s.clamp(0.0, 1.0);
        if s <= 0.0 {
            return Ok(Drawn::Src);
        }
        let size = [cx.w, cx.h];
        let (w, h) = (cx.w as i32, cx.h as i32);
        let px = w.min(h) as f64 / 1080.0;
        let mut p = Plan::default();
        p.steps.push(Step::Copy { from: "in".into(), to: "out".into() });
        // where it is metal, on the CPU to know the box and what a star stands on
        let ground = self.mask.as_ref().is_some_and(|m| m.ground);
        let mut on: Option<Vec<bool>> = None;
        let mut area = Some([0, 0, w, h]);
        let files: Vec<File> = self.mask.iter().map(|m| File::Cover(m.layer.clone())).collect();
        if self.mask.is_some() {
            let m: Vec<bool> = luma(cx, &inputs[0])?.iter().map(|v| (*v >= 128) != ground).collect();
            area = super::cv::bounds(&m, cx.w as usize, cx.h as usize).map(|b| [b.0 as i32, b.1 as i32, b.2 as i32, b.3 as i32]);
            on = Some(m);
            p.steps.push(Step::Read { file: 0, to: "fig".into() });
            p.plane("part", size, &["fig"], values([("ground", ground as u8 as f64)]), "return vec4<f32>(abs(ground - fig(p).x));");
        } else {
            p.steps.push(Step::Fill { to: "part".into(), size: None, color: [1.0; 4] });
        }
        if let Some([x0, y0, x1, y1]) = area {
            self.metal(&mut p, size, [(x0 - 2).max(0), (y0 - 2).max(0), (x1 + 2).min(w), (y1 + 2).min(h)], px);
            for star in self.stars() {
                let (x, y) = (x0 as f64 + star.at[0] * (x1 - x0) as f64, y0 as f64 + star.at[1] * (y1 - y0) as f64);
                let i = (y as i32).clamp(0, h - 1) as usize * w as usize + (x as i32).clamp(0, w - 1) as usize;
                let r = star.size * STAR * w.min(h) as f64 * s;
                if r >= 0.8 && on.as_ref().is_none_or(|m| m[i]) {
                    self.star(&mut p, [x, y], r, star.angle, (cx.w, cx.h));
                }
            }
        }
        if self.bubbles > 0 {
            let data = self.colors.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
            p.steps.push(Step::Put { to: "colours".into(), size: [self.colors.len() as u32, 1], data });
            (0..self.bubbles as u64).for_each(|j| self.bubble(&mut p, j, size));
        }
        p.formula("out", None, &[], Vec::new(), "return clamp(old, vec4<f32>(0.0), vec4<f32>(1.0));");
        p.run(cx, &files, inputs, 1.0)
    }
}
