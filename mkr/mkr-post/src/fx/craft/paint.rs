//! What each craft looks like (crafttype's `_emboss`, `_masking`, `_sticker`, `_cutpaper` and `_brush`): a unit
//! painted once at rest, `FINE` times larger and boxed down, into its "rest" (there from its landing) and, for what a pen
//! or a brush lays, its "ink" and "order" (how far along the way each px is laid; the way's first in the second).

use anyhow::Result;
use mk_base::np::rint;
use mk_base::rng::Rng;
use mk_base::text::draw::Plane;

use super::super::pieces::{FINE, Ground, Tag, blur, drawn, embossed, fine, less, noise, put, rgb, streaks, strip};
use super::super::plan::{Plan, values};
use super::super::recipe::{By, Step};
use super::mask;
use super::unit::{Craft, Set, Stack, Strip, Unit, normal};

type Rgb = [f32; 3];

/// How far past a word's last px its mark lies, inside the soft front of what lays it.
const MARK: f64 = 0.02;

/// Points in px as the polygon filler takes them.
fn sixteenths(p: &[[f64; 2]]) -> Vec<[i32; 2]> {
    p.iter().map(|q| q.map(|v| rint(v * 16.0) as i32)).collect()
}

/// A lattice of noise for a sheet of `size` with a cell of `cell` px, and what a px of the sheet is on it.
fn lattice(p: &mut Plan, to: Tag, size: [u32; 2], cell: f64, seed: u64) -> [f64; 2] {
    let [w, h] = size.map(|v| ((v as f64 / cell.max(1.0)) as u32 + 3).max(3));
    put(p, to, [w, h], Rng::new(seed).uniforms(-1.0, 1.0, (w * h) as usize).into_iter().map(|v| v as f32));
    [w as f64 / size[0] as f64, h as f64 / size[1] as f64]
}

/// The strip "part" of a row put on the sheet `to`, its first px at `at`.
fn onto(p: &mut Plan, to: Tag, part: Tag, at: [i32; 2], size: [u32; 2]) {
    let area = [at[0], at[1], at[0] + size[0] as i32, at[1] + size[1] as i32];
    p.formula(to, Some(area), &[part], values([("x", at[0] as f64), ("y", at[1] as f64)]),
              format!("let s = {part}(p - vec2<i32>(i32(x), i32(y))); return s + old * (1.0 - s.w);"));
}

impl Unit {
    /// Whether a pen or a brush lays it.
    pub(super) fn written(&self) -> bool {
        matches!(self.craft, Craft::Masking { .. } | Craft::Brush { .. })
    }

    /// The order by which each word is all laid, in reading order.
    pub(super) fn marks(&self) -> Vec<f64> {
        let n = self.rows.len() as f64;
        match self.craft {
            Craft::Masking { .. } => {
                let strips = self.strips();
                let of = |r: usize, end: f64| {
                    let [x0, _, x1, _] = strips[r].ink;
                    let m = (end - x0) / (x1 - x0).max(1.0) + 0.025 + MARK;
                    if strips.len() == 1 { m } else { (r as f64 + m) / n }
                };
                self.rows.iter().enumerate().flat_map(|(r, row)| row.words.iter().map(move |w| (r, w[1]))).map(|(r, end)| of(r, end)).collect()
            }
            _ => {
                let s = self.set();
                let [x0, _, x1, _] = s.ink;
                s.words.iter().map(|([_, end], r)| (*r as f64 + ((end - x0) / (x1 - x0).max(1.0)).clamp(0.0, 1.0)) / n + MARK).collect()
            }
        }
    }

    /// The colour of its back, which a peel shows.
    pub(super) fn back(&self) -> Rgb {
        let pale = |c: Rgb, k: f32| c.map(|v| v * (1.0 - k) + k);
        match self.craft {
            Craft::Emboss { color, .. } => pale(color, 0.35),
            Craft::Masking { color, .. } => pale(color, 0.25),
            Craft::Sticker { .. } => [1.0, 0.995, 0.985],
            Craft::Cutpaper { color, .. } => pale(color, 0.3),
            Craft::Brush { color, .. } => color.map(|v| v * 0.88),
        }
    }

    pub(super) fn paint(&self, p: &mut Plan) -> Result<()> {
        match &self.craft {
            Craft::Emboss { color, ink, halo } => self.emboss(p, *color, *ink, *halo),
            Craft::Masking { color, ink, alpha } => self.masking(p, *color, *ink, *alpha),
            Craft::Sticker { rim, .. } => self.sticker(p, rim.map(|r| r.0)),
            Craft::Cutpaper { color, ink, colors, tape, jitter } => self.cutpaper(p, *color, *ink, colors, *tape, *jitter),
            Craft::Brush { color, dry, rim } => self.brush(p, *color, *dry, rim.map(|r| r.0)),
        }
    }

    fn emboss(&self, p: &mut Plan, color: Rgb, ink: Rgb, halo: f64) -> Result<()> {
        let strips = self.strips();
        let Stack { size, at, .. } = self.stack(&strips);
        p.steps.push(Step::Fill { to: "sheet".into(), size: Some(size), color: [0.0; 4] });
        for (r, (s, row)) in strips.iter().zip(&self.rows).enumerate() {
            put(p, "shape", s.size, self.lettered(&row.letters, s.size, s.off)?.data);
            // the ends are pinked
            let (left, right) = (s.margin, s.margin + s.wide);
            let n = (rint(s.tall / (0.2 * self.cap)) as i64).max(4);
            let tooth = |k: i64| if k % 2 == 0 { s.end } else { 0.0 };
            let y = |k: i64| s.margin + s.tall * k as f64 / n as f64;
            let edge: Vec<[f64; 2]> = (0..=n).map(|k| [right - tooth(k), y(k)]).chain((0..=n).rev().map(|k| [left + tooth(k), y(k)])).collect();
            drawn(p, "strip", s.size, |m| m.fill(&sixteenths(&edge)));
            embossed(p, s.size, color, ink, self.seed + 17 * r as u64, self.cap, Ground { top: s.margin, tall: s.tall, slit: s.tall, halo });
            p.plane("part", s.size, &["col", "strip"], Vec::new(), "return over(vec4<f32>(0.0), col(p).rgb, strip(p).x);");
            onto(p, "sheet", "part", at[r], s.size);
        }
        fine(p, "sheet", "rest".into(), size);
        Ok(())
    }

    fn masking(&self, p: &mut Plan, color: Rgb, ink: Rgb, alpha: f64) -> Result<()> {
        let (cap, strips) = (self.cap, self.strips());
        let Stack { size, at, .. } = self.stack(&strips);
        for to in ["sheet", "inked"] {
            p.steps.push(Step::Fill { to: to.into(), size: Some(size), color: [0.0; 4] });
        }
        let ([r, g, b], [ir, ig, ib]) = (rgb(color), rgb(ink).map(|v| v.1));
        let mut order = vec![2.0f32; (size[0] * size[1]) as usize];
        for (n, (s, row)) in strips.iter().zip(&self.rows).enumerate() {
            let seed = self.seed + 17 * n as u64;
            strip(p, s.size, [s.margin, s.margin + s.wide, s.margin, s.margin + s.tall], s.end, seed, 0.05);
            streaks(p, "crepe", s.size, (0.2 * cap, 0.035 * cap, 82.0, seed + 3), 0.5, true);
            streaks(p, "crepe", s.size, (0.15 * cap, 0.03 * cap, 97.0, seed + 4), 0.5, false);
            noise(p, "grain", s.size, 0.8 * cap, seed + 5, 2);
            noise(p, "thin", s.size, 0.4 * cap, seed + 6, 1);
            noise(p, "wet", s.size, 0.25 * cap, seed + 8, 1);
            p.plane("part", s.size, &["strip", "crepe", "grain", "thin"], values([r, g, b, ("top", s.margin), ("tall", s.tall), ("thick", alpha)]),
                    "let y = (f32(p.y) - top) / tall;
                     let k = 0.04 * crepe(p).x + 0.035 * grain(p).x - select(0.0, 0.05, abs(y - 0.5) > 0.46);
                     return over(vec4<f32>(0.0), unit3(shaded(vec3<f32>(r, g, b), k)), strip(p).x * thick * (0.94 + 0.06 * thin(p).x));");
            let letters = mask::blur(self.lettered(&row.letters, s.size, s.off)?, 0.012 * cap);
            self.along(s, &letters, n, at[n], size, &mut order);
            put(p, "letters", s.size, letters.data);
            p.plane("wrote", s.size, &["letters", "wet"], values([("r", ir), ("g", ig), ("b", ib)]),
                    "return over(vec4<f32>(0.0), vec3<f32>(r, g, b), letters(p).x * (0.92 + 0.08 * wet(p).x));");
            onto(p, "sheet", "part", at[n], s.size);
            onto(p, "inked", "wrote", at[n], s.size);
        }
        fine(p, "sheet", "rest".into(), size);
        fine(p, "inked", "ink".into(), size);
        laid_in(p, order, size);
        Ok(())
    }

    /// The pen's way over the strip `s`, the `n`th: along the row, each letter top to bottom a little. Into the sheet's
    /// `order`, where there is ink when there are several strips.
    fn along(&self, s: &Strip, letters: &Plane, n: usize, at: [i32; 2], size: [u32; 2], order: &mut [f32]) {
        let ([x0, _, x1, _], rows) = (s.ink, self.rows.len());
        for y in 0..letters.h {
            let down = 0.025 * ((y as f64 - s.margin) / s.tall).clamp(0.0, 1.0);
            let v = y as i32 + at[1];
            for x in 0..letters.w {
                let u = x as i32 + at[0];
                let on = u >= 0 && v >= 0 && u < size[0] as i32 && v < size[1] as i32 && (rows == 1 || letters.data[y * letters.w + x] > 0.0);
                if on {
                    let o = (x as f64 - (s.off[0] + x0)) / (x1 - x0).max(1.0) + down;
                    order[v as usize * size[0] as usize + u as usize] = if rows == 1 { o } else { (n as f64 + o) / rows as f64 } as f32;
                }
            }
        }
    }

    fn sticker(&self, p: &mut Plan, rim: Option<Rgb>) -> Result<()> {
        let (cap, size, cut) = (self.cap, self.sheet(), self.cut_out()?);
        p.steps.push(Step::Put { to: "letters".into(), size, data: cut.letters });
        let sigma = 0.05 * cap;
        p.plane("relief", size, &["letters"], Vec::new(), "return vec4<f32>(letters(p).w);");
        blur(p, "relief", sigma);
        match (cut.cut, rim) {
            (Some(cut), Some(c)) => {
                put(p, "cut", size, cut.data);
                p.steps.push(Step::Copy { from: "cut".into(), to: "inner".into() });
                blur(p, "inner", 0.035 * cap);
                p.plane("sheet", size, &["cut", "inner"], rgb(c).map(|(n, v)| (n.into(), v as f32)).to_vec(),
                        "return over(vec4<f32>(0.0), vec3<f32>(r, g, b) * (1.0 - 0.07 * sqrt(clamp(1.0 - inner(p).x, 0.0, 1.0))), cut(p).x);");
            }
            _ => p.steps.push(Step::Fill { to: "sheet".into(), size: Some(size), color: [0.0; 4] }),
        }
        p.formula("sheet", None, &["letters", "relief"], values([("sigma", sigma)]),
                  "let l = letters(p);
                   let slope = vec2<f32>(relief(p + vec2<i32>(1, 0)).x - relief(p - vec2<i32>(1, 0)).x,
                                         relief(p + vec2<i32>(0, 1)).x - relief(p - vec2<i32>(0, 1)).x) * 0.5;
                   let light = clamp((slope.x * 0.45 + slope.y * 0.9) * sigma * 3.0, -1.0, 1.0) * select(0.0, 1.0, l.w > 0.5);
                   var c = l.rgb + (1.0 - l.rgb) * 0.22 * max(light, 0.0);
                   c *= 1.0 - 0.22 * max(-light, 0.0);
                   return over(old, unit3(c), l.w);");
        fine(p, "sheet", "rest".into(), size);
        Ok(())
    }

    fn cutpaper(&self, p: &mut Plan, paper: Rgb, ink: Rgb, colors: &[Rgb], tape: Rgb, jitter: f64) -> Result<()> {
        let (cap, size, seed) = (self.cap, self.sheet(), self.seed);
        let set = self.set();
        let mut rng = Rng::new(seed);
        let (corners, fold) = self.label(&set.ink, &mut rng);
        let mut outline = corners.to_vec();
        if let Some([a, b, _]) = fold {
            outline.splice(2..3, [b, a]);
        }
        drawn(p, "label", size, |m| m.fill(&sixteenths(&outline)));
        noise(p, "soft", size, 0.5 * cap, seed + 1, 3);
        noise(p, "speck", size, 0.03 * cap, seed + 2, 1);
        let lean = rng.uniform(0.0, 180.0);
        streaks(p, "fibre", size, (0.12 * cap, 0.006 * cap, lean, seed + 3), 1.0, true);
        let ([r, g, b], shadow) = (rgb(paper), rgb(ink));
        p.plane("sheet", size, &["label", "soft", "speck", "fibre"], values([r, g, b]),
                "let t = 0.018 * soft(p).x + 0.012 * speck(p).x + 0.008 * fibre(p).x - 0.01;
                 return over(vec4<f32>(0.0), shaded(vec3<f32>(r, g, b), t), label(p).x);");
        self.pasted(p, &set, size, ink, colors, jitter, &mut rng)?;
        if let Some([a, e, c]) = fold {
            let n = normal(a, e);
            let away = c.map(|v| v + 0.1 * cap);
            drawn(p, "under", size, |m| m.fill(&sixteenths(&[a, e, away])));
            blur(p, "under", 0.06 * cap);
            p.formula("sheet", None, &["under", "label"], values(shadow), "return over(old, vec3<f32>(r, g, b), 0.4 * under(p).x * label(p).x);");
            drawn(p, "flap", size, |m| m.fill(&sixteenths(&[a, e, c])));
            let long = ((c[0] - a[0]).hypot(c[1] - a[1]) * 0.7).max(1.0);
            p.formula("sheet", None, &["flap"], values([r, g, b, ("ax", a[0]), ("ay", a[1]), ("nx", n[0]), ("ny", n[1]), ("long", long)]),
                      "let far = clamp(((f32(p.x) - ax) * nx + (f32(p.y) - ay) * ny) / long, -1.0, 1.0);
                       return over(old, shaded(vec3<f32>(r, g, b), -0.16 * (1.0 - abs(far)) - 0.03), flap(p).x);");
        }
        // bits of tape over its corners, no two alike
        for (i, ([x, y], [sx, sy])) in corners.into_iter().zip([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]).enumerate() {
            if fold.is_some() && i == 2 {
                continue;
            }
            let (long, wide) = (rng.uniform(0.6, 1.25) * cap, rng.uniform(0.28, 0.42) * cap);
            let a: f64 = (-45.0 * sx * sy + rng.uniform(-28.0, 28.0)).to_radians();
            let (uy, ux) = a.sin_cos();
            let mx = x - sx * rng.uniform(0.02, 0.16) * cap;
            let my = y - sy * rng.uniform(0.02, 0.16) * cap;
            let at = |l: f64, w: f64| [mx + l * ux * long / 2.0 - w * uy * wide / 2.0, my + l * uy * long / 2.0 + w * ux * wide / 2.0];
            drawn(p, "bit", size, |m| m.fill(&sixteenths(&[at(-1.0, 1.0), at(1.0, 1.0), at(1.0, -1.0), at(-1.0, -1.0)])));
            streaks(p, "crepe", size, (0.15 * cap, 0.03 * cap, 90.0 + a.to_degrees(), seed + 31 + i as u64), 0.03, true);
            p.formula("sheet", None, &["bit", "crepe"], values(rgb(tape)), "return over(old, shaded(vec3<f32>(r, g, b), crepe(p).x), 0.78 * bit(p).x);");
        }
        fine(p, "sheet", "rest".into(), size);
        Ok(())
    }

    /// The letters of a label: each cut from a paper of its own, a little off, its shadow under it.
    #[allow(clippy::too_many_arguments)]
    fn pasted(&self, p: &mut Plan, set: &Set, size: [u32; 2], ink: Rgb, colors: &[Rgb], jitter: f64, rng: &mut Rng) -> Result<()> {
        let (cap, seed, off) = (self.cap, self.seed, self.off(&set.ink));
        let mut last = usize::MAX;
        for (n, (l, m)) in set.letters.iter().zip(self.masks(&set.letters)?).enumerate() {
            let mut pick = rng.integers(0, colors.len() as i64) as usize;
            if pick == last {
                pick = (pick + 1) % colors.len();
            }
            last = pick;
            let (m, [dx, dy]) = mask::turned(&mask::scissored(&m, 0.05 * cap), rng.uniform(-jitter, jitter));
            let at = [l.at[0] + off[0] + dx, l.at[1] + off[1] + dy + rng.uniform(-0.05, 0.05) * cap].map(rint);
            put(p, "one", [m.w as u32, m.h as u32], m.data);
            // the shadow lies toward the lower right, soft over `soft` px
            let (sx, sy, soft) = (0.025 * cap, 0.04 * cap, 0.02 * cap);
            let round = 4.0 * soft + 2.0;
            let far = [at[0] + m.w as f64 + sx + round, at[1] + m.h as f64 + sy + round];
            let area = [(at[0] - round).max(0.0), (at[1] - round).max(0.0), far[0].min(size[0] as f64), far[1].min(size[1] as f64)].map(|v| v as i32);
            if area[2] <= area[0] || area[3] <= area[1] {
                continue;
            }
            let (x, y) = (area[0] as f64, area[1] as f64);
            p.plane("fallen", [(area[2] - area[0]) as u32, (area[3] - area[1]) as u32], &["one"], values([("x", x - at[0] - sx), ("y", y - at[1] - sy)]),
                    "return one_in(vec2<f32>(p) + vec2<f32>(x, y));");
            blur(p, "fallen", soft);
            let wide = lattice(p, "wide", size, 0.3 * cap, seed + 10 + n as u64);
            let near = lattice(p, "near", size, 0.04 * cap, seed + 40 + n as u64);
            let ([r, g, b], [ir, ig, ib]) = (rgb(colors[pick]), rgb(ink).map(|v| v.1));
            p.formula("sheet", Some(area), &["one", "fallen", "wide", "near"],
                      values([r, g, b, ("ir", ir), ("ig", ig), ("ib", ib), ("x", x), ("y", y), ("ox", at[0]), ("oy", at[1]),
                              ("wx", wide[0]), ("wy", wide[1]), ("nx", near[0]), ("ny", near[1])]),
                      "let a = one_or(p - vec2<i32>(i32(ox), i32(oy))).x;
                       let q = vec2<f32>(p) + 0.5;
                       let t = 0.035 * wide_cubic(q * vec2<f32>(wx, wy) - 0.5).x + 0.015 * near_cubic(q * vec2<f32>(nx, ny) - 0.5).x;
                       let d = over(old, vec3<f32>(ir, ig, ib), 0.3 * fallen(p - vec2<i32>(i32(x), i32(y))).x * (1.0 - a));
                       return over(d, shaded(vec3<f32>(r, g, b), t), a);");
        }
        Ok(())
    }

    fn brush(&self, p: &mut Plan, color: Rgb, dry: f64, rim: Option<Rgb>) -> Result<()> {
        let (cap, size, set) = (self.cap, self.sheet(), self.set());
        let [w, h] = size.map(|v| v as usize);
        let off = self.off(&set.ink);
        // a loaded brush: a fuller stroke; and a paint pen's pale edge laid with it, the counters closed
        let letters = mask::blur(mask::grow(&self.lettered(&set.letters, size, off)?, 0.035 * cap), 0.008 * cap);
        let edge = rim.map(|_| mask::blur(mask::fill_holes(&mask::grow(&letters, self.rim())), 0.6 * FINE));
        let both = |i: usize| [letters.data[i], edge.as_ref().map_or(0.0, |e| e.data[i]), 0.0, 0.0];
        p.steps.push(Step::Put { to: "letters".into(), size, data: (0..w * h).map(both).collect() });
        // the way of the strokes: the structure tensor over a stroke's width
        let soft = |p: &mut Plan, to: Tag, sigma: f64| {
            p.steps.push(Step::Copy { from: "letters".into(), to: to.into() });
            blur(p, to, sigma);
        };
        soft(p, "relief", 0.02 * cap);
        p.plane("tensor", size, &["relief"], Vec::new(),
                "let g = vec2<f32>(relief(p + vec2<i32>(1, 0)).x - relief(p - vec2<i32>(1, 0)).x,
                                   relief(p + vec2<i32>(0, 1)).x - relief(p - vec2<i32>(0, 1)).x) * 0.5;
                 return vec4<f32>(g.x * g.x, g.x * g.y, g.y * g.y, 0.0);");
        blur(p, "tensor", 0.12 * cap);
        p.plane("way", size, &["tensor"], Vec::new(),
                "let j = tensor(p);
                 let v = 2.0 * j.y;
                 let u = j.x - j.z;
                 var turn = 0.0;
                 if (v != 0.0 || u != 0.0) { turn = 0.5 * atan2(v, u); }
                 return vec4<f32>(-sin(turn), cos(turn), 0.0, 0.0);");
        // bristles, smeared along it
        put(p, "bristle", size, Rng::new(self.seed + 2).uniforms(-1.0, 1.0, w * h).into_iter().map(|v| v as f32));
        blur(p, "bristle", 0.012 * cap);
        let steps = ((0.45 * cap / 1.5) as i64).max(8);
        p.plane("hair", size, &["bristle", "way"], values([("steps", steps as f64), ("far", 0.45 * cap / steps as f64)]),
                "var sum = bristle(p).x;
                 for (var side = 0; side < 2; side += 1) {
                     let by = select(-far, far, side == 0);
                     var q = vec2<f32>(p);
                     for (var i = 0; i < i32(steps); i += 1) {
                         q += by * way_in(q).xy;
                         sum += bristle_at(q).x;
                     }
                 }
                 return vec4<f32>(sum / (2.0 * steps + 1.0));");
        // how far its values spread: the mean and the mean square of them all
        p.plane("squares", size, &["hair"], Vec::new(), "let v = hair(p).x; return vec4<f32>(v, v * v, 0.0, 0.0);");
        let half = size.map(|v| v.div_ceil(32));
        p.steps.push(Step::Resize { from: "squares".into(), to: "some".into(), size: half, by: By::Area });
        p.steps.push(Step::Resize { from: "some".into(), to: "mean".into(), size: [1, 1], by: By::Area });
        // how far along its word each column is
        let run = (0..w).map(|x| {
            let x = x as f64;
            set.words.iter().fold(0.0f64, |m, ([a, b], _)| {
                let (a, b) = (a + off[0], b + off[0]);
                let on = x >= a - 0.2 * cap && x <= b + 0.2 * cap;
                m.max(if on { ((x - a) / (b - a).max(1.0)).clamp(0.0, 1.0) } else { 0.0 })
            }) as f32
        });
        put(p, "run", [size[0], 1], run);
        noise(p, "drift", size, 0.7 * cap, self.seed + 4, 1);
        soft(p, "tight", 0.03 * cap);
        soft(p, "loose", 0.1 * cap);
        let ([r, g, b], pale) = (rgb(color), rim.unwrap_or_default());
        p.plane("sheet", size, &["letters", "hair", "mean", "run", "drift", "tight", "loose"],
                values([r, g, b, ("dry", dry), ("er", pale[0] as f64), ("eg", pale[1] as f64), ("eb", pale[2] as f64)]),
                "let m = mean(vec2<i32>(0));
                 let hairs = hair(p).x / (sqrt(max(m.y - m.x * m.x, 0.0)) + 1e-6) * 0.5;
                 let u = run(vec2<i32>(p.x, 0)).x;
                 let thin = dry * (0.05 + 0.95 * pow(u, 2.5)) * (0.75 + 0.5 * drift(p).x);
                 let gaps = clamp((hairs - (0.9 - 1.7 * thin)) * 3.0, 0.0, 1.0);
                 let l = letters(p);
                 let pool = clamp(tight(p).x - loose(p).x, 0.0, 1.0);
                 let start = 1.0 - clamp(u * 5.0, 0.0, 1.0);
                 let k = 0.07 * hairs * (0.3 + thin) - 0.08 * pool - 0.18 * start * start;
                 let d = over(vec4<f32>(0.0), vec3<f32>(er, eg, eb), l.y);
                 return over(d, unit3(shaded(vec3<f32>(r, g, b), k)), l.x * (1.0 - 0.95 * gaps));");
        fine(p, "sheet", "ink".into(), size);
        p.steps.push(Step::Fill { to: "rest".into(), size: Some(less(size)), color: [0.0; 4] });
        // the brush's way: along each row, row after row
        let rows = self.rows.len() as f64;
        let [x0, _, x1, _] = set.ink;
        let order = (0..w * h).map(|i| {
            let row = (((i / w) as f64 - off[1]) / (1.25 * cap).max(1.0) + 0.75).trunc().clamp(0.0, rows - 1.0);
            ((row + (((i % w) as f64 - (off[0] + x0)) / (x1 - x0).max(1.0)).clamp(0.0, 1.0)) / rows) as f32
        });
        laid_in(p, order.collect(), size);
        Ok(())
    }
}

/// The order `v` of a sheet of `size` as the plane "order", where it begins beside it.
fn laid_in(p: &mut Plan, v: Vec<f32>, size: [u32; 2]) {
    let w = size[0] as usize;
    // where four px that are shown as one are laid first
    let pairs = v.chunks_exact(2 * w).flat_map(|r| (0..w / 2).map(move |x| (r[2 * x] + r[2 * x + 1] + r[w + 2 * x] + r[w + 2 * x + 1]) / 4.0));
    let first = pairs.fold(f32::MAX, f32::min);
    p.steps.push(Step::Put { to: "laid".into(), size, data: v.into_iter().map(|o| [o, first, 0.0, 0.0]).collect() });
    fine(p, "laid", "order".into(), size);
}
