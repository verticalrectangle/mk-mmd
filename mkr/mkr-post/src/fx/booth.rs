//! booth: a photo booth's strip of prints over its own ground, each the picture as it stood on a hit, dropped on the strip,
//! drawn and written on (picturefx.booth; purikura, the look with dotted paper and rounded, softened prints).
//! What is drawn on it (doodles, stamps, words) comes as inks on the strip; a print is made once and kept.

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use anyhow::{Result, bail};
use serde::Deserialize;

use super::figure::plane_bytes;
use super::inks::{Ink, Inks};
use super::kit::Plate;
use super::plan::{Plan, values};
use super::recipe::{self, By, Form, Past, Step};
use super::{Ctx, Decoded, Drawn, Effect, Input, Op};

#[derive(Debug, Clone, Deserialize)]
pub struct Booth {
    /// Which entry it is: its prints are kept by it.
    #[serde(default)]
    pub entry: usize,
    /// The box of the frame it fills (x0, y0, x1, y1), and its ground.
    pub area: [i32; 4],
    pub back: [f32; 3],
    /// The strip: its size, its turn in degrees, its paper.
    pub strip: [u32; 2],
    pub tilt: f64,
    pub paper: [f32; 3],
    /// A print's size, the width of its border and each cell's first pixel on the strip (sub-pixel).
    pub print: [u32; 2],
    #[serde(default)]
    pub border: f64,
    pub cells: Vec<[f64; 2]>,
    /// Where a print is cut from its picture (0..1 each way) when their shapes differ.
    pub focus: [f64; 2],
    #[serde(default)]
    pub look: Option<Look>,
    /// Those on the strip by now, in the cells' order.
    pub photos: Vec<Photo>,
    /// What is written on the strip under them.
    #[serde(default)]
    pub caption: Vec<Ink>,
    /// The flash, 0..1.
    #[serde(default)]
    pub flash: f64,
    /// Pixels a 1080 px frame's pixel.
    pub px: f64,
    pub strength: f64,
}

/// Dotted paper, and prints with round corners and a stitched frame, lifted, softened and glowing.
#[derive(Debug, Clone, Deserialize)]
pub struct Look {
    /// The paper's dots: how wide (px).
    pub dots: f64,
    pub light: [f32; 3],
    pub lift: f64,
    pub soft: f64,
    pub bloom: f64,
    pub glow: [f32; 3],
    /// The frame's width in px, and its colour print by print.
    pub frame: f64,
    pub frames: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Photo {
    pub plate: Plate,
    /// The frame it shows.
    pub frame: i64,
    /// How large it still is on its way down, and how high over the strip.
    pub grown: f64,
    pub lift: f64,
    /// What is drawn on it, laid on the strip in order.
    #[serde(default)]
    pub inks: Vec<Ink>,
}

const CORNER: f64 = 0.07;
/// The dots: their spacing in radii, their opacity.
const DOTS: (f64, f64) = (4.2, 0.75);
/// A frame's stitches: their spacing and radius in frame widths, and the least of each in px.
const STITCHES: [(f64, f64); 2] = [(1.5, 3.0), (0.2, 0.6)];
/// The mean light a print is lifted to at most.
const KEY: f64 = 0.6;

fn whole(v: f64) -> i32 {
    v.round_ties_even() as i32
}

/// What a kept plane was made of, as the number it is kept with.
fn stamp(of: &impl std::fmt::Debug) -> i64 {
    let mut h = std::hash::DefaultHasher::new();
    format!("{of:?}").hash(&mut h);
    h.finish() as i64
}

fn hundredths(v: f64) -> f64 {
    mk_base::np::py_round(v, 2)
}

impl Booth {
    fn corner(&self) -> f64 {
        hundredths(CORNER * self.print[0].min(self.print[1]) as f64)
    }

    /// The paper with its empty places.
    fn paper(&self, p: &mut Plan, to: Cow<'static, str>) {
        let [r, g, b] = self.paper;
        p.steps.push(Step::Fill { to: to.clone(), size: Some(self.strip), color: [r, g, b, 1.0] });
        if let Some(l) = &self.look {
            let r = hundredths(0.5 * l.dots);
            if 0.5 * l.dots >= 0.5 {
                let c = l.light.map(f64::from);
                p.formula(to.clone(), None, &[], values([("r", r), ("step", DOTS.0 * r), ("alpha", DOTS.1), ("cr", c[0]), ("cg", c[1]), ("cb", c[2])]),
                          "let q = vec2<f32>(p) + 0.5;
                           let row = floor(q.y / step);
                           let x = q.x + (row - 2.0 * floor(row / 2.0)) * step / 2.0;
                           let d = vec2<f32>(x - step * floor(x / step), q.y - step * row) - step / 2.0;
                           let a = clamp(r + 0.5 - length(d), 0.0, 1.0) * alpha;
                           return vec4<f32>(mix(old.rgb, vec3<f32>(cr, cg, cb), a), 1.0);");
            }
        }
        let [w, h] = self.print.map(|v| v as i32);
        for c in &self.cells {
            let [x, y] = c.map(whole);
            let k = if self.look.is_some() { 0.9 } else { 0.86 };
            let c = self.paper.map(|v| v as f64 * k);
            let r = if self.look.is_some() { self.corner() } else { 0.0 };
            p.formula(to.clone(), Some([x, y, x + w, y + h]), &[], values([("x", x as f64), ("y", y as f64), ("w", w as f64), ("h", h as f64),
                      ("r", r), ("cr", c[0]), ("cg", c[1]), ("cb", c[2])]),
                      "let a = rounded(p - vec2<i32>(i32(x), i32(y)), vec2<f32>(w, h), r, 0.0);
                       return vec4<f32>(mix(old.rgb, vec3<f32>(cr, cg, cb), a), 1.0);");
        }
    }

    /// The part of the picture "pic" a print shows, at its size, as "kept".
    fn cut(&self, p: &mut Plan) {
        // the middle of the picture that has the print's shape
        let [w, h] = [self.area[2] - self.area[0], self.area[3] - self.area[1]].map(f64::from);
        let ratio = self.print[0] as f64 / self.print[1] as f64;
        let (cw, ch) = if w / h > ratio { (h * ratio, h) } else { (w, w / ratio) };
        let x = (self.focus[0] * w - cw / 2.0).max(0.0).min(w - cw);
        let y = (self.focus[1] * h - ch / 2.0).max(0.0).min(h - ch);
        let (x0, y0) = (whole(x), whole(y));
        let size = [(whole(x + cw) - x0) as u32, (whole(y + ch) - y0) as u32];
        p.plane("cut", size, &["pic"], values([("x", (self.area[0] + x0) as f64), ("y", (self.area[1] + y0) as f64)]),
                "return vec4<f32>(pic(p + vec2<i32>(i32(x), i32(y))).rgb, 1.0);");
        p.steps.push(Step::Resize { from: "cut".into(), to: "small".into(), size: self.print, by: By::Area });
        p.steps.push(Step::Copy { from: "small".into(), to: "kept".into() });
    }

    /// Print `j` from its picture "kept", its coverage in the fourth.
    fn card(&self, p: &mut Plan, j: usize, to: Cow<'static, str>) {
        p.steps.push(Step::Copy { from: "kept".into(), to: "small".into() });
        let Some(l) = &self.look else {
            // the paper round it, with whole pixels of border
            let rim = whole(self.border).max(0);
            let c = self.paper.map(f64::from);
            p.formula(to, None, &["small"], values([("rim", rim as f64), ("r", c[0]), ("g", c[1]), ("b", c[2])]),
                      "let q = p - i32(rim);
                       if (any(q < vec2<i32>(0)) || any(q >= small_size())) { return vec4<f32>(r, g, b, 1.0); }
                       return vec4<f32>(small(q).rgb, 1.0);");
            return;
        };
        self.softened(p, l);
        let [w, h] = self.print.map(f64::from);
        let r = self.corner();
        let framed = l.frame >= 0.5;
        let ink = l.frames.get(j % l.frames.len().max(1)).copied().unwrap_or_default().map(f64::from);
        let light = l.light.map(f64::from);
        let mut forms = Vec::new();
        if framed {
            let (e, gap, radius) = (l.frame / 2.0, (STITCHES[0].0 * l.frame).max(STITCHES[0].1), (STITCHES[1].0 * l.frame).max(STITCHES[1].1));
            for [a, b] in [[[r, e], [w - r, e]], [[r, h - e], [w - r, h - e]], [[e, r], [e, h - r]], [[w - e, r], [w - e, h - r]]] {
                let n = (((b[0] - a[0]).hypot(b[1] - a[1]) / gap).floor() as i64).max(1);
                forms.extend((0..=n).map(|i| {
                    let u = i as f64 / n as f64;
                    Form::Disc { at: [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u], radius, v: 1.0 }
                }));
            }
        }
        p.draw("stitches", [0, 0, self.print[0] as i32, self.print[1] as i32], forms);
        p.formula(to, None, &["small", "stitches"], values([("w", w), ("h", h), ("r", r), ("inset", if framed { hundredths(l.frame) } else { 0.0 }),
                  ("fr", ink[0]), ("fg", ink[1]), ("fb", ink[2]), ("lr", light[0]), ("lg", light[1]), ("lb", light[2])]),
                  "let n = vec2<f32>(w, h);
                   var c = small(p).rgb;
                   if (inset > 0.0) { c = mix(vec3<f32>(fr, fg, fb), c, rounded(p, n, r, inset)); }
                   return vec4<f32>(mix(c, vec3<f32>(lr, lg, lb), stitches(p).x), rounded(p, n, r, 0.0));");
    }

    /// "small" lifted toward its lights, softened and glowing.
    fn softened(&self, p: &mut Plan, l: &Look) {
        let size = self.print;
        p.steps.push(Step::Resize { from: "small".into(), to: "mean".into(), size: [1, 1], by: By::Area });
        p.formula("small", None, &["mean"], values([("lift", l.lift), ("most", KEY)]),
                  "let key = luma_of(mean(vec2<i32>(0)).rgb);
                   var g = 1.0 + 2.0 * lift;
                   let top = max(key, most);
                   if (key > 0.0 && 1.0 - pow(1.0 - key, g) > top) { g = max(1.0, log(1.0 - top) / log(1.0 - key)); }
                   return vec4<f32>(1.0 - pow(1.0 - unit3(old.rgb), vec3<f32>(g)), 1.0);");
        if l.soft > 0.0 {
            p.steps.push(Step::Copy { from: "small".into(), to: "soft".into() });
            p.steps.push(Step::Blur { plane: "soft".into(), sigma: [(4.0 * self.px).max(0.5); 2], past: Past::MirrorOnce });
            p.formula("small", None, &["soft"], values([("s", l.soft)]),
                      "let b = soft(p).rgb;
                       let c = old.rgb + (max(old.rgb, b) - old.rgb) * s;
                       return vec4<f32>(c + (b - c) * s * 0.35, 1.0);");
        }
        if l.bloom > 0.0 {
            p.plane("lit", size, &["small"], Vec::new(),
                    "let c = small(p).rgb;
                     let k = clamp((dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)) - 0.7) / 0.3, 0.0, 1.0);
                     return vec4<f32>(c * k * k, 1.0);");
            let k = (10.0 * self.px / 2.5).round_ties_even().clamp(1.0, 4.0);
            let less = size.map(|v| (v / k as u32).max(1));
            for (name, sigma) in [("near", (10.0 * self.px / k).max(0.5)), ("wide", (32.0 * self.px / k).max(1.0))] {
                p.steps.push(Step::Resize { from: "lit".into(), to: name.into(), size: less, by: By::Area });
                p.steps.push(Step::Blur { plane: name.into(), sigma: [sigma; 2], past: Past::MirrorOnce });
            }
            p.formula("near", None, &["wide"], Vec::new(), "return old + 0.6 * wide(p);");
            p.steps.push(Step::Resize { from: "near".into(), to: "bloom".into(), size, by: By::Linear });
            let c = l.glow.map(|v| v as f64 * l.bloom);
            p.formula("small", None, &["bloom"], values([("r", c[0]), ("g", c[1]), ("b", c[2])]),
                      "return vec4<f32>(unit3(1.0 - (1.0 - old.rgb) * (1.0 - unit3(bloom(p).rgb * vec3<f32>(r, g, b)))), 1.0);");
        }
    }

    /// The print "card" (its own size `own`) laid on the strip at `cell`, on its way down.
    fn drop(&self, p: &mut Plan, own: [u32; 2], cell: [f64; 2], ph: &Photo) {
        let mut size = own;
        let mut card = "card";
        if (ph.grown - 1.0).abs() > 1e-3 {
            size = own.map(|v| whole(v as f64 * ph.grown).max(1) as u32);
            let by = if ph.grown < 1.0 { By::Area } else { By::Linear };
            p.steps.push(Step::Resize { from: card.into(), to: "carried".into(), size, by });
            card = "carried";
        }
        let at = [0, 1].map(|i| whole(cell[i] + self.print[i] as f64 / 2.0 - size[i] as f64 / 2.0));
        if ph.lift > 0.01 {
            let off = whole(ph.lift * 0.08 * self.print[1] as f64);
            let sigma = (6.0 * self.px).max(0.5);
            let pad = (3.0 * sigma).ceil() as i32;
            let shade = size.map(|v| v + 2 * pad as u32);
            p.plane("shade", shade, &[card], values([("pad", pad as f64)]), format!("return vec4<f32>({card}_or(p - i32(pad)).w, 0.0, 0.0, 0.0);"));
            p.steps.push(Step::Blur { plane: "shade".into(), sigma: [sigma; 2], past: Past::MirrorOnce });
            p.steps.push(recipe::ink("strip", "shade", [0.0; 3], 0.35 * (ph.lift * 2.0).min(1.0), at.map(|v| v - pad + off), Some(shade)));
        }
        p.formula("strip", Some([at[0], at[1], at[0] + size[0] as i32, at[1] + size[1] as i32]), &[card],
                  values([("x", at[0] as f64), ("y", at[1] as f64)]),
                  format!("let c = {card}_or(p - vec2<i32>(i32(x), i32(y))); return vec4<f32>(old.rgb * (1.0 - c.w) + c.rgb * c.w, 1.0);"));
    }

    /// The strip turned about the middle of the ground, its shadow under it.
    fn laid(&self, p: &mut Plan) {
        let [x0, y0, x1, y1] = self.area;
        let [w, h] = [(x1 - x0) as f64, (y1 - y0) as f64];
        let [sw, sh] = self.strip.map(f64::from);
        let mut m = super::cut::rotation([sw / 2.0, sh / 2.0], self.tilt, 1.0);
        m[2] += w / 2.0 - sw / 2.0;
        m[5] += h / 2.0 - sh / 2.0;
        let size = [w as u32, h as u32];
        p.steps.push(Step::Warp { from: "strip".into(), to: "turned".into(), size: Some(size), m, past: Past::Nothing });
        p.plane("under", size, &["turned"], Vec::new(), "return vec4<f32>(turned(p).w, 0.0, 0.0, 0.0);");
        p.steps.push(Step::Blur { plane: "under".into(), sigma: [14.0 * self.px; 2], past: Past::MirrorOnce });
        let c = self.back.map(f64::from);
        p.formula("out", Some(self.area), &["turned", "under"], values([("x", x0 as f64), ("y", y0 as f64), ("dx", 5.0 * self.px), ("dy", 9.0 * self.px),
                  ("r", c[0]), ("g", c[1]), ("b", c[2]), ("flash", self.flash)]),
                  "let q = p - vec2<i32>(i32(x), i32(y));
                   let shade = under_in(vec2<f32>(q) - vec2<f32>(dx, dy)).x;
                   let t = turned(q);
                   let c = vec3<f32>(r, g, b) * (1.0 - 0.3 * shade) * (1.0 - t.w) + t.rgb;
                   return vec4<f32>(unit3(c + (1.0 - c) * flash), old.w);");
    }
}

impl Effect for Booth {
    fn inputs(&self) -> Vec<Input> {
        let inks = self.photos.iter().flat_map(|p| p.inks.iter()).chain(&self.caption);
        self.photos.iter().flat_map(|p| p.plate.inputs()).chain(inks.filter_map(Ink::input)).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.photos.len() > self.cells.len() {
            bail!("booth: {} prints for {} places", self.photos.len(), self.cells.len());
        }
        let (w, h) = (cx.w, cx.h);
        let rim = if self.look.is_none() { 2 * whole(self.border).max(0) as u32 } else { 0 };
        let card = self.print.map(|v| v + rim);
        let mut rest = files;
        let mut cards = Vec::with_capacity(self.photos.len());
        for (j, ph) in self.photos.iter().enumerate() {
            let (mine, more) = rest.split_at(ph.plate.inputs().len());
            rest = more;
            // the picture is caught once; the card round it is made again when its colours change
            let caught = format!("booth.print {} {} {:?} {:?} {:?}", self.entry, ph.frame, self.area, self.print, self.focus);
            let (kept, done) = cx.held(&caught, plane_bytes(self.print[0], self.print[1]));
            if done.is_none() {
                let pic = ph.plate.draw(cx, mine)?;
                let mut p = Plan::default();
                p.give("pic", pic, [w, h]);
                p.give("kept", kept.clone(), self.print);
                self.cut(&mut p);
                p.run_aside(cx, &[], &[])?;
                cx.hold(&caught, ph.frame);
            }
            let made = stamp(&(self.paper, self.border, &self.look, self.px));
            let key = format!("{caught} card {j}");
            let (b, of) = cx.held(&key, plane_bytes(card[0], card[1]));
            if of != Some(made) {
                let mut p = Plan::default();
                p.give("kept", kept, self.print);
                p.give("card", b.clone(), card);
                self.card(&mut p, j, "card".into());
                p.run_aside(cx, &[], &[])?;
                cx.hold(&key, made);
            }
            cards.push(b);
        }
        let mut p = Plan::default();
        let (key, made) = (format!("booth.paper {}", self.entry), stamp(&(self.paper, self.print, &self.cells, &self.look)));
        let (blank, of) = cx.held(&key, plane_bytes(self.strip[0], self.strip[1]));
        p.give("blank", blank, self.strip);
        if of != Some(made) {
            self.paper(&mut p, "blank".into());
        }
        p.steps.push(Step::Copy { from: "blank".into(), to: "strip".into() });
        let ink = |p: &mut Plan, inks: &[Ink]| if !inks.is_empty() {
            p.steps.push(Step::Ops { on: "strip".into(), ops: vec![Op::Inks(Inks { inks: inks.to_vec(), strength: 1.0 })], first: None });
        };
        for ((b, ph), cell) in cards.into_iter().zip(&self.photos).zip(&self.cells) {
            p.give("card", b, card);
            self.drop(&mut p, card, *cell, ph);
            ink(&mut p, &ph.inks);
        }
        ink(&mut p, &self.caption);
        p.steps.push(Step::Copy { from: "in".into(), to: "out".into() });
        self.laid(&mut p);
        let drawn = p.run(cx, &[], rest, self.strength)?;
        cx.hold(&key, made);
        Ok(drawn)
    }
}
