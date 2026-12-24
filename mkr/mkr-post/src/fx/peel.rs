//! peel: the picture pulled off the next one like a sticker, from a corner (peel): it rolls up round a straight line,
//! so its cross-section is worked out once a frame and each pixel looks up which turns of the roll it sees.

use std::f64::consts::PI;
use std::sync::Arc;

use anyhow::Result;
use mk_base::np;
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::kit::{self, Plate, SheetShadow};
use super::plan::{Plan, values};
use super::recipe::{By, Past, Step};
use super::{Ctx, Decoded, Drawn, Effect, Input, sheet3d};

const AMBIENT: f64 = 0.5;
const PAPER: f64 = 0.9;
const INSIDE: f64 = 0.4;
const CREST: f64 = 0.3;
const SHEEN: [f64; 2] = [10.0, 0.12];
const GRAIN: f32 = 0.025;
/// How dark it is where the sheet leaves the page.
const CONTACT: f64 = 0.9;
/// px of the section's grid.
const STEP: f64 = 0.25;
const SHADOW_STEP: u32 = 4;
/// The roll: how tight it winds and the least it winds to, shares of its radius, over `CURL` radians before the sheet's end.
const CURL: f64 = 1.5 * PI;
const PITCH: f64 = 0.12;
const CORE: f64 = 0.3;

/// Rolled up past `line` px along `normal`, round a roll `radius` px, its first bend `phi` radians; `back` its paper, `ink`
/// and `shadow` what it darkens the page by.
#[derive(Debug, Clone, Deserialize)]
pub struct Peel {
    pub normal: [f64; 2],
    pub line: f64,
    pub radius: f64,
    pub phi: f64,
    pub back: [f32; 3],
    pub ink: [f32; 3],
    pub shadow: f64,
    #[serde(default)]
    pub edge: Option<Edge>,
    pub plate: Plate,
}

/// A die-cut sticker's rim: its width and the corners' radius, px.
#[derive(Debug, Clone, Deserialize)]
pub struct Edge {
    pub color: [f32; 3],
    pub width: f64,
    pub round: f64,
}

/// The roll's section: bent round `r0` to `f`, then a spiral winding in, then a roll of radius `rc`.
struct Roll {
    r0: f64,
    f: f64,
    b: f64,
    bent: [f64; 3],
    end: f64,
    tight: [f64; 3],
    rc: f64,
}

impl Roll {
    fn new(radius: f64, f: f64, end: f64) -> Roll {
        let r0 = radius.min(end / CURL);
        let b = PITCH * r0 / (2.0 * PI);
        let rc = CORE * r0;
        let mut s = Roll { r0, f, b, bent: [r0 * f, r0 * f.sin(), r0 * (1.0 - f.cos())], end: f + (r0 - rc) / b, tight: [0.0; 3], rc };
        s.tight = s.wound(s.end);
        s
    }

    fn wound(&self, th: f64) -> [f64; 3] {
        let (r0, b, f, [uf, xf, zf]) = (self.r0, self.b, self.f, self.bent);
        let t = th - f;
        let r = r0 - b * t;
        [uf + r0 * t - 0.5 * b * t * t, xf + r * th.sin() - b * th.cos() - r0 * f.sin() + b * f.cos(),
         zf - r * th.cos() - b * th.sin() + r0 * f.cos() + b * f.sin()]
    }

    /// How far along the sheet, along the page and up it is where it has turned by `th`.
    fn point(&self, th: f64) -> [f64; 3] {
        if th <= self.f {
            return [self.r0 * th, self.r0 * th.sin(), self.r0 * (1.0 - th.cos())];
        }
        if th <= self.end {
            return self.wound(th);
        }
        let [um, xm, zm] = self.tight;
        [um + self.rc * (th - self.end), xm + self.rc * (th.sin() - self.end.sin()), zm - self.rc * (th.cos() - self.end.cos())]
    }

    fn angle(&self, u: f64) -> f64 {
        if u <= self.bent[0] {
            u / self.r0
        } else if u <= self.tight[0] {
            self.f + (self.r0 - (self.r0 * self.r0 - 2.0 * self.b * (u - self.bent[0])).max(0.0).sqrt()) / self.b
        } else {
            self.end + (u - self.tight[0]) / self.rc
        }
    }

    /// Along the sheet, along the page, up and turned, every half pixel to `end` (a turn past the tight roll at most).
    fn profile(&self, end: f64) -> [Vec<f64>; 4] {
        let top = end.min(self.tight[0] + 2.0 * PI * self.rc);
        let m = ((top / 0.5).ceil() as usize).max(1);
        let mut out: [Vec<f64>; 4] = Default::default();
        for i in 0..=m {
            let th = self.angle(top * i as f64 / m as f64);
            let [u, x, z] = self.point(th);
            out.iter_mut().zip([u, x, z, th]).for_each(|(o, v)| o.push(v));
        }
        out
    }
}

/// A sheet folded up past `line` px along `normal`.
pub struct Fold {
    pub normal: [f64; 2],
    pub line: f64,
    pub radius: f64,
    pub phi: f64,
    pub back: [f32; 3],
    pub ink: [f32; 3],
    pub shadow: f64,
}

/// A sticker taken off by its pinched corner, toward which `normal` points: `u` (0..1) of its time through, over a roll
/// `radius` px. `own`: it only lifts clear of its own place and fades (a small one); else it leaves by the frame's far side.
#[derive(Debug, Clone, Deserialize)]
pub struct Pull {
    pub normal: [f64; 2],
    pub u: f64,
    pub radius: f64,
    pub back: [f32; 3],
    pub ink: [f32; 3],
    pub shadow: f64,
    #[serde(default)]
    pub own: bool,
}

/// How far a hand has pulled, 0..1, `u` of the way through: it pinches over the first fifth, then pulls ever faster.
fn hand(u: f64) -> f64 {
    const PINCH: f64 = 0.2;
    let u = u.clamp(0.0, 1.0);
    let held = |a: f64, p: f64, m: f64| [a * PINCH, p, m * 0.34 / PINCH];
    let keys = [held(0.0, 0.0, 0.5), held(0.53, 0.06, 0.12), held(1.0, 0.1, 0.55), [1.0, 1.0, 2.4 * 0.9 / (1.0 - PINCH)]];
    for k in keys.windows(2) {
        let ([u0, p0, m0], [u1, p1, m1]) = (k[0], k[1]);
        if u <= u1 {
            let d = u1 - u0;
            let x = (u - u0) / d;
            let (x2, x3) = (x * x, x * x * x);
            return (2.0 * x3 - 3.0 * x2 + 1.0) * p0 + (x3 - 2.0 * x2 + x) * m0 * d + (-2.0 * x3 + 3.0 * x2) * p1 + (x3 - x2) * m1 * d;
        }
    }
    1.0
}

impl Pull {
    /// Where the fold is (px along the normal) and how far round the sheet goes (radians): from `c0`, just past the grip, to
    /// where all of it lies beyond `lo`.
    pub fn fold(&self, c0: f64, lo: f64) -> (f64, f64) {
        const ROUND: [f64; 3] = [150.0, 180.0, 170.0];
        const FLICK: f64 = 0.75;
        let smooth = |s: f64| s * s * (3.0 - 2.0 * s);
        let (u, [a, b, c]) = (self.u, ROUND);
        let last = c.to_radians();
        let c1 = lo - (self.radius * last.sin() - last * self.radius * last.cos() + 2.0) / (1.0 - last.cos());
        let round = if u < FLICK { a + (b - a) * smooth((u / 0.2).min(1.0)) } else { b + (c - b) * smooth((u - FLICK) / (1.0 - FLICK)) };
        (c0 + (c1 - c0) * hand(u), round.to_radians())
    }

    /// Where the point the sticker is gripped by (`grip`, px as it lies) is seen in a frame of `size`: px.
    pub fn gripped(&self, grip: [f64; 2], [w, h]: [f64; 2]) -> [f64; 2] {
        let [nx, ny] = self.normal;
        let c0 = grip[0] * nx + grip[1] * ny + 1.0;
        let lo = [(-0.5, -0.5), (w - 0.5, -0.5), (-0.5, h - 0.5), (w - 0.5, h - 0.5)].map(|(x, y)| x * nx + y * ny).into_iter().fold(f64::MAX, f64::min);
        let (line, phi) = self.fold(c0, lo);
        let fold = Fold { normal: self.normal, line, radius: self.radius, phi, back: self.back, ink: self.ink, shadow: self.shadow };
        fold.seen(grip, c0 - line, [w, h])
    }

    /// `pic` (in place) with the sticker `sticker` (premultiplied, its coverage in .w, the frame's size) coming off it.
    pub fn draw(&self, cx: &mut Ctx, sticker: &wgpu::Buffer, pic: &wgpu::Buffer) -> Result<()> {
        let (w, h) = (cx.w, cx.h);
        let [nx, ny] = self.normal;
        // its coverage, read back: where it is and where it is gripped
        let n = w as u64 * h as u64 * 4;
        let words = cx.scratch("peel.cover", n);
        const COVER: &str = "struct P { w: u32, h: u32, a: u32, b: u32 }
            @group(0) @binding(0) var<uniform> D: P;
            @group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
            @group(0) @binding(2) var<storage, read_write> o: array<f32>;
            @compute @workgroup_size(16, 16)
            fn cover(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x < D.w && id.y < D.h) { o[id.y * D.w + id.x] = s[id.y * D.w + id.x].w; }
            }";
        kit::pass(cx, ("peel_cover", COVER), "cover", &[w, h, 0u32, 0], &[(1, sticker), (2, &words)], (w, h));
        let got = cx.read_back(&words, n)?;
        let (mut b, mut grip) = ([u32::MAX, u32::MAX, 0, 0], None::<(f64, f64)>);
        for (y, row) in got.chunks_exact(w as usize * 4).enumerate() {
            for (x, v) in row.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                if v > 1.0 / 512.0 {
                    let (x, y) = (x as u32, y as u32);
                    b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
                }
                if v >= 0.5 {
                    let a = x as f64 * nx + y as f64 * ny;
                    if grip.is_none_or(|g| a > g.0) {
                        grip = Some((a, a + 1.0));
                    }
                }
            }
        }
        if b[2] <= b[0] {
            return Ok(());
        }
        let corners = |[x0, y0, x1, y1]: [f64; 4]| [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| (x - 0.5) * nx + (y - 0.5) * ny);
        let along = corners(b.map(f64::from));
        let far = along.iter().copied().fold(f64::MIN, f64::max);
        let c0 = grip.map_or(far, |g| g.1);
        let whole = [0.0, 0.0, w as f64, h as f64];
        let (lo, area) = if self.own {
            let reach = (2.5 * (b[2] - b[0]).max(b[3] - b[1]) as f64) as i64 + (4.0 * self.radius) as i64;
            let at = |v: u32, d: i64, n: u32| (v as i64 + d).clamp(0, n as i64) as f64;
            (along, [at(b[0], -reach, w), at(b[1], -reach, h), at(b[2], reach, w), at(b[3], reach, h)])
        } else {
            (corners(whole), whole)
        };
        let lo = lo.into_iter().fold(f64::MAX, f64::min);
        let (line, phi) = self.fold(c0, lo);
        let front = cx.scratch("peel.front", plane_bytes(w, h));
        let left = cx.scratch("peel.left", plane_bytes(w, h));
        let mut p = Plan::default();
        p.give("sticker", sticker.clone(), [w, h]);
        p.give("front", front.clone(), [w, h]);
        p.formula("front", None, &["sticker"], Vec::new(), "let s = sticker(p); return vec4<f32>(s.xyz / max(s.w, 1e-4), s.w);");
        p.run_aside(cx, &[], &[])?;
        let fold = Fold { normal: self.normal, line, radius: self.radius, phi, back: self.back, ink: self.ink, shadow: self.shadow };
        let mut sub = Ctx { gpu: cx.gpu, enc: &mut *cx.enc, w, h, src: pic, dst: &left, lut: cx.lut, levels: cx.levels, res: cx.res,
                            stamps: None, staged: cx.staged };
        fold.draw(&mut sub, &front, pic, far, area)?;
        let s = if self.own { ((self.u - 0.65) / 0.35).clamp(0.0, 1.0) } else { 0.0 };
        if s > 0.0 {
            figure::mix(cx, pic, &left, w, h, 1.0 - s * s * (3.0 - 2.0 * s));
        }
        figure::copy(cx, &left, pic, w, h);
        Ok(())
    }
}

/// A run of the section seen one way: whether its face is down, how near the fold it starts, and at each step of the grid
/// how much of a pixel it covers, how far along the sheet it is, how high, whether the picture's side shows, the light, the sheen.
struct Run {
    top: bool,
    first: f64,
    rows: [Vec<[f32; 4]>; 2],
}

impl Fold {
    /// Where the point `p` (px) of what is folded is seen in a frame of `size`, `end` px of it past the fold: px.
    pub fn seen(&self, p: [f64; 2], end: f64, [w, h]: [f64; 2]) -> [f64; 2] {
        let [nx, ny] = self.normal;
        let (along, across) = (p[0] * nx + p[1] * ny, p[1] * nx - p[0] * ny);
        let u = along - self.line;
        let (at, up) = if u <= 0.0 || self.radius <= 0.0 { (along, 0.0) } else {
            let roll = Roll::new(self.radius, self.phi, end);
            let [_, x, z] = roll.point(roll.angle(u));
            (self.line + x, z)
        };
        sheet3d::project([at * nx - across * ny, at * ny + across * nx, up], w, h).0
    }

    fn run(&self, grid: &[f64], p: &[f64], s: [&[f64]; 4], along: f64, d: f64) -> Run {
        let back = p[p.len() - 1] < p[0];
        let turned = |v: &[f64]| if back { v.iter().rev().copied().collect::<Vec<_>>() } else { v.to_vec() };
        let p = turned(p);
        let [u, x, z, th] = s.map(turned);
        let (n, last) = (self.normal, p.len() - 1);
        let (lo, hi) = (p[0], p[last]);
        let (l, h) = (sheet3d::light(), sheet3d::half());
        let (l, h) = ([l[0] * n[0] + l[1] * n[1], l[2]], [h[0] * n[0] + h[1] * n[1], h[2]]);
        let lit = |a: f64, b: f64, ambient: f64| ambient + (1.0 - ambient) * ((a * l[0] + b * l[1]).max(0.0) / l[1]).min(1.0);
        let mut rows = [Vec::with_capacity(grid.len()), Vec::with_capacity(grid.len())];
        for &g in grid {
            let a = if u[0] > 0.0 { (g - lo + 0.5).clamp(0.0, 1.0) } else { (g >= lo - 0.5) as u8 as f64 };
            let b = if u[last] > 0.0 { (hi - g + 0.5).clamp(0.0, 1.0) } else { (g <= hi + 0.5) as u8 as f64 };
            let at = |v: &[f64]| np::interp1(g, &p, v);
            let (ug, xg, zg, tg) = (at(&u), at(&x), at(&z), at(&th));
            let (s, c) = tg.sin_cos();
            let face = -s * (along - xg) + c * (d - zg) > 0.0;
            let light = if face {
                lit(-s, c, AMBIENT) * (1.0 - INSIDE * (tg / (0.5 * PI)).clamp(0.0, 1.0).powi(2))
            } else {
                lit(s, -c, PAPER) * (1.0 - CREST * (1.0 - (-c).clamp(0.0, 1.0)).powi(2))
            };
            let sheen = if face { 0.0 } else { (s * h[0] - c * h[1]).max(0.0).powf(SHEEN[0]) * SHEEN[1] };
            rows[0].push([a.min(b) as f32, ug as f32, zg as f32, face as u8 as f32]);
            rows[1].push([light as f32, sheen as f32, 0.0, 0.0]);
        }
        let mean = th.iter().map(|t| t.cos()).sum::<f64>();
        Run { top: mean < 0.0, first: u.iter().copied().fold(f64::MAX, f64::min), rows }
    }
}

impl Peel {
    /// Where the pinched corner is seen, as shares of a frame of `size` from its top left (outside 0..1 once it has left it).
    pub fn corner(&self, size: [f64; 2]) -> [f64; 2] {
        let ([w, h], [nx, ny]) = (size, self.normal);
        let (x, y) = (if nx < 0.0 { -0.5 } else { w - 0.5 }, if ny < 0.0 { -0.5 } else { h - 0.5 });
        let end = x * nx + y * ny - self.line;
        let fold = Fold { normal: self.normal, line: self.line, radius: self.radius, phi: self.phi, back: self.back, ink: self.ink, shadow: self.shadow };
        let [x, y] = fold.seen([x, y], end, size);
        [(x + 0.5) / w, (y + 0.5) / h]
    }
}

impl Effect for Peel {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let plate = self.plate.draw(cx, files)?;
        let size = [cx.w, cx.h];
        let (w, h) = (cx.w as f64, cx.h as f64);
        let [nx, ny] = self.normal;
        let front = cx.scratch("peel.front", plane_bytes(cx.w, cx.h));
        let mut p = Plan::default();
        p.give("front", front.clone(), size);
        // the sticker: its picture with its rim, and what it covers
        let e = self.edge.as_ref();
        let k = e.map_or([1.0; 3], |e| e.color).map(f64::from);
        p.formula("front", None, &["in"], values([("rimmed", e.is_some() as u8 as f64), ("width", e.map_or(0.0, |e| e.width)),
                                                  ("corner", e.map_or(0.0, |e| e.round)), ("w", w), ("h", h), ("r", k[0]), ("g", k[1]), ("b", k[2])]),
                  "let c = in_(p).xyz;
                   if (rimmed < 0.5) { return vec4<f32>(c, 1.0); }
                   let q = abs(vec2<f32>(p) - vec2<f32>((w - 1.0) / 2.0, (h - 1.0) / 2.0)) - vec2<f32>(w / 2.0 - corner, h / 2.0 - corner);
                   let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - corner;
                   return vec4<f32>(c + (vec3<f32>(r, g, b) - c) * clamp(width + 0.5 + d, 0.0, 1.0), clamp(0.5 - d, 0.0, 1.0));");
        p.run_aside(cx, &[], &[])?;
        let far = [(-0.5, -0.5), (w - 0.5, -0.5), (-0.5, h - 0.5), (w - 0.5, h - 0.5)].map(|(x, y)| x * nx + y * ny)
            .into_iter().fold(f64::MIN, f64::max);
        let fold = Fold { normal: self.normal, line: self.line, radius: self.radius, phi: self.phi, back: self.back, ink: self.ink, shadow: self.shadow };
        fold.draw(cx, &front, &plate, far, [0.0, 0.0, w, h])
    }
}

impl Fold {
    /// The sticker `front` (its colour, its coverage in .w), folded, on `plate`, into `cx.dst`. It reaches `far` px along the
    /// normal and lies in `area` ([x0, y0, x1, y1]).
    pub fn draw(&self, cx: &mut Ctx, front: &wgpu::Buffer, plate: &wgpu::Buffer, far: f64, area: [f64; 4]) -> Result<Drawn> {
        let size = [cx.w, cx.h];
        let (w, h) = (cx.w as f64, cx.h as f64);
        let [nx, ny] = self.normal;
        let c = self.line;
        let mut p = Plan::default();
        p.give("plate", plate.clone(), size);
        p.give("front", front.clone(), size);
        let line = || values([("nx", nx), ("ny", ny), ("line", c)]);
        p.formula("out", None, &["front", "plate"], line(),
                  "let f = front(p);
                   let a = f.w * clamp(line - (f32(p.x) * nx + f32(p.y) * ny) + 0.5, 0.0, 1.0);
                   return vec4<f32>(plate(p).xyz * (1.0 - a) + f.xyz * a, 1.0);");
        let end = far - c;
        let (d, cx0, cy0) = (sheet3d::distance(w, h), (w - 1.0) / 2.0, (h - 1.0) / 2.0);
        if end <= 0.0 || self.radius <= 0.0 {
            return p.run(cx, &[], &[], 1.0);
        }
        let (along, across) = (cx0 * nx + cy0 * ny, cy0 * nx - cx0 * ny);
        let roll = Roll::new(self.radius, self.phi, end);
        let r0 = roll.r0;
        let [us, mut xs, zs, ths] = roll.profile(end);
        xs.iter_mut().for_each(|x| *x += c);
        let seen: Vec<f64> = xs.iter().zip(&zs).map(|(x, z)| along + (x - along) * d / (d - z)).collect();
        let (lo, hi) = seen.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        let g0 = lo.floor() - 2.0;
        let n = ((hi + 2.0 - g0) / STEP).ceil() as usize + 1;
        let grid: Vec<f64> = (0..n).map(|i| g0 + STEP * i as f64).collect();
        // the section cut where it turns back on the screen, the nearest cut first
        let up: Vec<bool> = seen.windows(2).map(|w| w[1] - w[0] >= 0.0).collect();
        let mut ends = vec![0];
        ends.extend((1..up.len()).filter(|i| up[*i] != up[*i - 1]));
        ends.push(seen.len() - 1);
        let mut runs: Vec<Run> = ends.windows(2).filter(|w| w[1] > w[0]).map(|e| {
            let of = e[0]..e[1] + 1;
            self.run(&grid, &seen[of.clone()], [&us[of.clone()], &xs[of.clone()], &zs[of.clone()], &ths[of]], along, d)
        }).collect();
        runs.sort_by(|a, b| b.top.cmp(&a.top).then(if a.top { a.first.total_cmp(&b.first) } else { b.first.total_cmp(&a.first) }));
        let count = runs.len();
        let table = runs.into_iter().flat_map(|r| r.rows).flatten().collect();
        p.steps.push(Step::Put { to: "runs".into(), size: [n as u32, 2 * count as u32], data: table });
        let grain = kit::grain(cx, 5, GRAIN)?;
        p.give("grain", grain, size);
        // the frame seen through the lens at the roll's height
        let m = d / (d - zs.iter().copied().fold(0.0, f64::max));
        let span = |mid: f64, from: f64, to: f64, n: f64| {
            let v = [mid + (from - 0.5 - mid) * m, mid + (to - 0.5 - mid) * m, from - 0.5, to - 0.5];
            let (a, b) = v.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
            ((a.floor() - 1.0).max(0.0) as i32, (b.ceil() + 2.0).min(n) as i32)
        };
        let ((x0, x1), (y0, y1)) = (span(cx0, area[0], area[2], w), span(cy0, area[1], area[3], h));
        let area = Some([x0, y0, x1, y1]);
        let clear = |p: &mut Plan, to: &'static str| p.steps.push(Step::Fill { to: to.into(), size: None, color: [0.0; 4] });
        let [up, shape, shadow] = [0, 1, 2].map(|i| cx.scratch_at("peel.planes", i, plane_bytes(cx.w, cx.h)));
        p.give("up", up.clone(), size);
        p.give("shape", shape.clone(), size);
        let k = self.back.map(f64::from);
        for (to, last) in [("up", "return vec4<f32>(rgb, cov);"),
                           ("shape", "return vec4<f32>(cov, min(high / max(cov, 1e-6), r0), nook / max(cov, 1e-6), 0.0);")] {
            clear(&mut p, to);
            let mut v = line();
            v.extend(values([("g0", g0), ("across", across), ("far", d), ("r0", r0), ("r", k[0]), ("g", k[1]), ("b", k[2]), ("contact", CONTACT)]));
            p.formula(to, area, &["runs", "front", "grain"], v, format!(
                "let sn = f32(p.x) * nx + f32(p.y) * ny;
                 let sl = f32(p.y) * nx - f32(p.x) * ny;
                 let n = runs_size();
                 let i = clamp(i32((sn - g0) * {:?} + 0.5), 0, n.x - 1);
                 var left = 1.0;
                 var rgb = vec3<f32>(0.0);
                 var high = 0.0;
                 var nook = 0.0;
                 for (var k = 0; k < n.y; k += 2) {{
                     let s = runs(vec2<i32>(i, k));
                     if (s.x <= 0.0 || left <= 1e-3) {{ continue; }}
                     let q = runs(vec2<i32>(i, k + 1));
                     let l = across + (sl - across) * (1.0 - s.z / far);
                     let u = line + s.y;
                     let at = vec2<f32>(u * nx - l * ny, u * ny + l * nx);
                     let f = front_in(at);
                     let a = f.w * s.x * left;
                     if (s.w > 0.5) {{
                         rgb += f.xyz * q.x * a;
                         let t = s.y / r0;
                         nook += contact / (1.0 + t * t) * a;
                     }} else {{
                         rgb += unit3(vec3<f32>(r, g, b) * (q.x * (1.0 + grain_in(at).x)) + q.y) * a;
                     }}
                     high += s.z * a;
                     left -= a;
                 }}
                 let cov = 1.0 - left;
                 {last}", 1.0 / STEP));
        }
        let mut q = Plan::default();
        if self.shadow > 0.0 {
            let small = size.map(|v| v.div_ceil(SHADOW_STEP));
            let st = SHADOW_STEP as f64;
            p.steps.push(Step::Resize { from: "shape".into(), to: "foot".into(), size: small, by: By::Area });
            p.steps.push(Step::Blur { plane: "foot".into(), sigma: [(0.5 * r0 / st).max(0.5); 2], past: Past::MirrorOnce });
            let mut v = line();
            v.extend(values([("st", st), ("r0", r0), ("contact", CONTACT)]));
            p.plane("foot", small, &[], v,
                    "let q = vec2<f32>(p) * st + (st - 1.0) / 2.0;
                     let d = (q.x * nx + q.y * ny - line) / r0;
                     return vec4<f32>(contact * clamp(2.0 * old.x, 0.0, 1.0) / (1.0 + d * d));");
            p.give("touch", shadow.clone(), size);
            p.steps.push(Step::Resize { from: "foot".into(), to: "touch".into(), size, by: By::Linear });
        }
        p.run_aside(cx, &[], &[])?;
        let mut v = values([("strong", (self.shadow > 0.0) as u8 as f64)]);
        let dark = self.ink.map(|i| self.shadow * (1.0 - i as f64));
        v.extend(values([("r", dark[0]), ("g", dark[1]), ("b", dark[2])]));
        q.give("up", up, size);
        q.give("shape", shape.clone(), size);
        q.give("touch", shadow, size);
        if self.shadow > 0.0 {
            let cast = SheetShadow { bands: &[0.0, 0.025, 0.08, 0.22, 10.0], run: sheet3d::shadow_run(), blur: [0.004, 0.22], halo: [0.02, 0.3] };
            let cast = kit::sheet_shadow(cx, &shape, &cast)?;
            q.give("fallen", cast, size);
        } else {
            q.steps.push(Step::Fill { to: "fallen".into(), size: None, color: [0.0; 4] });
        }
        q.formula("out", None, &["up", "shape", "touch", "fallen"], v,
                  "let dark = vec3<f32>(r, g, b);
                   let u = up(p);
                   let s = 1.0 - (1.0 - clamp(fallen(p).x, 0.0, 1.0)) * (1.0 - touch(p).x);
                   let under = old.xyz * (1.0 - s * strong * dark);
                   return vec4<f32>(under * (1.0 - u.w) + u.xyz * (1.0 - shape(p).z * dark), 1.0);");
        q.run(cx, &[], &[], 1.0)
    }
}
