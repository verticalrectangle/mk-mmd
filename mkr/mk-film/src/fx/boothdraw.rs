//! What a photo booth draws on a frame: its strip laid out, the prints on it by now, what is drawn and written on them.

use std::sync::Arc;

use anyhow::Result;
use mk_base::np::{self, rint};
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mk_base::text::outline::Font;
use mkr_post::fx::inks::Ink;
use mkr_post::fx::kit::Plate;
use mkr_post::fx::{Op, booth as post};

use super::booth::{Booth, Purikura};
use super::doodle::around;
use super::lettering::{self, Cover, q16, shares};
use super::run::{Film, FrameFx, rect_box, round};
use super::strokes::{self, Stroke};
use super::{Fx, Rgb, f32s, hand};

/// The doodles' and stamps' pen: redraws a second, its width, the white rim round it and its wobble, px at 1080.
const PEN_FPS: f64 = 8.0;
const PEN: [f64; 3] = [7.0, 4.5, 1.2];
/// The writing's pen, in capitals: its width, rim, wobble, turn (degrees) and growth.
const NIB: [f64; 5] = [0.14, 0.1, 0.025, 1.5, 0.015];
/// Where the writing's middle is, print heights down, how wide it may be, and how long after a print lands it starts.
const WRITE_AT: f64 = 0.83;
const WRITE_WIDTH: f64 = 0.84;
const WRITE_LATE: f64 = 0.15;
/// Seconds between two stamps.
const GAP: f64 = 0.09;
/// Flashes that may begin in any second.
const FLASHES: usize = 3;
/// How far a stamp's holes go toward the light.
const TINT: f64 = 0.6;
const DOODLES: [&str; 7] = ["star", "heart", "sparkle", "swirl", "scribble", "arrow", "crown"];

/// The strip: a print's size, the strip's, how tall `rows` of it are over its foot, and each print's first px.
struct Strip {
    print: [f64; 2],
    size: [f64; 2],
    foot: f64,
    cells: Vec<[f64; 2]>,
}

/// Something drawn on a print: a shape about `at` (px in the print), and the clip second it pops in.
struct Mark<'a> {
    shape: &'a str,
    at: [f64; 2],
    size: f64,
    color: Rgb,
    angle: f64,
    t: f64,
}

/// How large a print is and how high it hangs, `age` seconds after it was taken.
fn fall(age: f64, dur: f64) -> (f64, f64) {
    if age >= dur {
        return (1.0, 0.0);
    }
    let u = age.max(0.0) / dur;
    if u < 0.7 {
        let h = 1.0 - (u / 0.7).powi(2);
        return (1.0 + 0.3 * h, h);
    }
    let b = 0.025 * (std::f64::consts::PI * (u - 0.7) / 0.3).sin();
    (1.0 + b, b / 0.3)
}

/// How a stamp draws a stroke of its shape: filled, a hole in what is filled, a line, or a line across what is filled.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Fill,
    Hole,
    Line,
    Across,
}

fn parts(strokes: &[Stroke]) -> Vec<Part> {
    // it comes back to where it began in its second half
    let shut = |p: &Stroke| {
        let size = [0, 1].map(|i| {
            let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |(l, h), q| (l.min(q[i]), h.max(q[i])));
            hi - lo
        });
        let near = p[p.len() / 2..].iter().map(|q| (q[0] - p[0][0]).powi(2) + (q[1] - p[0][1]).powi(2)).fold(f64::MAX, f64::min).sqrt();
        p.len() >= 4 && size[0].max(size[1]) > 0.0 && near <= 0.08 * size[0].max(size[1])
    };
    let next = |p: &Stroke, i: usize| p[(i + 1) % p.len()];
    let area = |p: &Stroke| 0.5 * ((0..p.len()).map(|i| p[i][0] * next(p, i)[1]).sum::<f64>() - (0..p.len()).map(|i| p[i][1] * next(p, i)[0]).sum::<f64>()).abs();
    let inside = |[x, y]: [f64; 2], p: &Stroke| {
        let cuts = (0..p.len()).filter(|&i| {
            let (a, b) = (p[i], next(p, i));
            (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        });
        cuts.count() % 2 == 1
    };
    let shut: Vec<bool> = strokes.iter().map(shut).collect();
    let areas: Vec<f64> = strokes.iter().zip(&shut).map(|(p, s)| if *s { area(p) } else { 0.0 }).collect();
    strokes.iter().enumerate().map(|(i, p)| {
        let held = strokes.iter().enumerate().any(|(k, q)| {
            k != i && shut[k] && areas[k] > areas[i] && p.iter().filter(|c| inside(**c, q)).count() as f64 / p.len() as f64 >= 0.8
        });
        match (shut[i], held) {
            (true, false) => Part::Fill,
            (true, true) => Part::Hole,
            (false, false) => Part::Line,
            (false, true) => Part::Across,
        }
    }).collect()
}

/// A box of the strip and what is drawn in it, layer by layer.
struct Drawing {
    at: [i64; 2],
    size: [usize; 2],
    covers: Vec<Cover>,
}

impl Drawing {
    fn round(strokes: &[Stroke], pad: f64, strip: [u32; 2]) -> Option<Drawing> {
        let [x0, y0, x1, y1] = around(strokes, pad, strip.map(f64::from))?;
        Some(Drawing { at: [x0, y0], size: [(x1 - x0) as usize, (y1 - y0) as usize], covers: Vec::new() })
    }

    fn lay(&mut self, color: Rgb, draw: impl FnOnce(&mut Plane, &dyn Fn(&Stroke) -> Vec<[i32; 2]>)) {
        let mut m = Plane::new(self.size[0], self.size[1]);
        let [x0, y0] = self.at.map(|v| v as f64);
        draw(&mut m, &|p| p.iter().map(|q| [q16(q[0] - x0), q16(q[1] - y0)]).collect());
        self.covers.push(Cover { size: self.size, px: shares(&m), at: self.at, color, alpha: 1.0 });
    }

    /// The strokes `width` wide in `color`, a white rim round them.
    fn pen(&mut self, strokes: &[Stroke], color: Rgb, width: f64, rim: f64) {
        if rim > 0.0 {
            self.line(strokes, [1.0; 3], width + 2.0 * rim);
        }
        self.line(strokes, color, width);
    }

    fn line(&mut self, strokes: &[Stroke], color: Rgb, width: f64) {
        self.lay(color, |m, q| strokes.iter().for_each(|p| m.line(&q(p), round(width).max(1))));
    }
}

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    std::array::from_fn(|i| np::py_round(a[i] * (1.0 - t) + b[i] * t, 6))
}

impl Booth {
    pub(super) fn strip(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        let (t, px) = (cx.t(frame), cx.px);
        let strength = fx.share(t);
        if strength <= 0.0 {
            return Ok(());
        }
        let area = fx.rect.map_or([0, 0, cx.size[0], cx.size[1]], |r| rect_box(cx.size, r, fx.feather * px));
        let lay = self.laid_out([area[2] - area[0], area[3] - area[1]].map(f64::from), px);
        let print = lay.print.map(|v| rint(v).max(1.0) as u32);
        let strip = lay.size.map(|v| v.ceil() as u32);
        let caught: Vec<i64> = self.caught(fx, cx.times(fx), cx.frame0).into_iter().filter(|g| *g <= frame).collect();
        let mut photos = Vec::with_capacity(caught.len());
        for (j, g) in caught.iter().enumerate() {
            let taken = cx.t(*g);
            let (grown, lift) = fall(t - taken, self.drop);
            photos.push(post::Photo {
                plate: self.picture(cx, fx, *g, frame)?,
                frame: *g,
                grown,
                lift,
                inks: self.drawn(cx, fx, frame, (j, taken), strip, &lay, print)?,
            });
        }
        let look = self.purikura.as_ref().map(|l| post::Look {
            dots: l.dots * px,
            light: f32s(l.light),
            lift: l.lift,
            soft: l.soft,
            bloom: l.bloom,
            glow: f32s(l.glow),
            frame: l.frame * px,
            frames: l.frames.iter().map(|c| f32s(*c)).collect(),
        });
        let mut fired: Vec<f64> = Vec::new();
        for h in caught.iter().map(|g| cx.t(*g)) {
            if self.purikura.is_none() || fired.iter().filter(|k| h - **k < 1.0).count() < FLASHES {
                fired.push(h);
            }
        }
        let white = |age: f64| if self.flash <= 0.0 || age < 0.0 || age >= self.flash { 0.0 } else { (1.0 - age / self.flash).powi(2) };
        out.push(Op::Booth(post::Booth {
            entry: fx.index,
            area: area.map(|v| v as i32),
            back: f32s(self.back),
            strip,
            tilt: self.tilt,
            paper: f32s(self.paper),
            print,
            border: self.border * px,
            cells: lay.cells.clone(),
            focus: self.focus,
            look,
            photos,
            caption: self.captioned(cx, fx, frame, strip, &lay)?,
            flash: fired.into_iter().map(|h| white(t - h)).fold(0.0, f64::max),
            px,
            strength,
        }));
        Ok(())
    }

    /// The strip as large as its tilted box fits `size` of the room.
    fn laid_out(&self, room: [f64; 2], px: f64) -> Strip {
        let n = self.count;
        let [cols, rows] = self.layout.unwrap_or_else(|| {
            let [w, h] = room;
            if h > 1.25 * w {
                [1, n]
            } else if w > 1.25 * h {
                [n, 1]
            } else {
                let c = (n as f64).sqrt().ceil() as usize;
                [c, n.div_ceil(c)]
            }
        });
        let (c, r) = (cols as f64, rows as f64);
        let b = self.border * px;
        let foot = if self.caption.is_some() { 0.34 } else { 0.1 };
        let (sa, ca) = self.tilt.abs().to_radians().sin_cos();
        let (w1, w0) = (c, (c + 1.0) * b);
        let (h1, h0) = ((r + foot) / self.ratio, (r + 1.0) * b);
        let [rw, rh] = room.map(|v| self.size * v);
        let pw = ((rw - w0 * ca - h0 * sa) / (w1 * ca + h1 * sa)).min((rh - w0 * sa - h0 * ca) / (w1 * sa + h1 * ca)).max(4.0);
        let ph = pw / self.ratio;
        let cells = (0..rows).flat_map(|j| (0..cols).map(move |i| [b + i as f64 * (pw + b), b + j as f64 * (ph + b)])).take(n).collect();
        Strip { print: [pw, ph], size: [c * pw + (c + 1.0) * b, r * ph + (r + 1.0) * b + foot * ph], foot: r * (ph + b), cells }
    }

    /// The picture print `g` was taken of, as it reached the booth.
    fn picture(&self, cx: &FrameFx, fx: &Fx, g: i64, frame: i64) -> Result<Plate> {
        // caught by this run: the picture at hand on its frame, kept from then on
        if g == frame || g >= cx.first {
            return Ok(Plate::default());
        }
        let (of, ops) = cx.reached(fx, g)?;
        Ok(cx.frame(of).map_or_else(Plate::default, |path| Plate { path: Some(path), ops, ..Plate::default() }))
    }

    /// What is drawn on print `j`, taken at clip second `taken`.
    #[allow(clippy::too_many_arguments)]
    fn drawn(&self, cx: &FrameFx, fx: &Fx, frame: i64, (j, taken): (usize, f64), strip: [u32; 2], lay: &Strip, print: [u32; 2]) -> Result<Vec<Ink>> {
        let (t, px, cell) = (cx.t(frame), cx.px, lay.cells[j]);
        let size = print.map(f64::from);
        let step = (((t - fx.from) * PEN_FPS + 1e-9).floor() as i64).max(0);
        let key = |what: i64, rest: &[i64]| -> Rng {
            let mut k = vec![self.seed, fx.index as i64, what, j as i64];
            k.extend(rest);
            Rng::new(k.as_slice())
        };
        let landed = taken + self.drop;
        let (marks, what) = match &self.purikura {
            None => (self.doodled(key(13, &[]), size, landed), 14),
            Some(l) => (l.stamped(key(31, &[]), self.doodles, j, size, landed), 33),
        };
        let mut covers = Vec::new();
        for (i, d) in marks.iter().enumerate() {
            let at = [cell[0] + d.at[0], cell[1] + d.at[1]];
            let (lines, k) = strokes::drawn(d.shape, at, d.size, d.angle, t - d.t, &mut key(what, &[i as i64, step]), PEN[2] * px);
            let k = k.min(1.0);
            let (width, rim) = ((PEN[0] * px * k).max(1.0), PEN[1] * px * k);
            let Some(mut on) = Drawing::round(&lines, width / 2.0 + rim + 3.0, strip) else { continue };
            match &self.purikura {
                None => on.pen(&lines, d.color, width, rim),
                Some(l) => {
                    if rim > 0.0 {
                        on.line(&lines, [1.0; 3], width + 2.0 * rim);
                    }
                    let parts = parts(&strokes::shape_of(d.shape));
                    let of = |p: Part| lines.iter().zip(&parts).filter(move |(_, k)| **k == p).map(|(l, _)| l);
                    for (fill, line, color, width) in [(Part::Fill, Part::Line, d.color, width), (Part::Hole, Part::Across, mix(d.color, l.light, TINT), 0.6 * width)] {
                        if of(fill).chain(of(line)).next().is_none() {
                            continue;
                        }
                        on.lay(color, |m, q| {
                            m.fill_all(&of(fill).map(q).collect::<Vec<_>>());
                            of(fill).chain(of(line)).for_each(|p| m.line(&q(p), round(width).max(1)));
                        });
                    }
                }
            }
            covers.append(&mut on.covers);
        }
        if let Some(l) = &self.purikura
            && let Some(on) = l.wrote(j, size, cell, t - landed - WRITE_LATE, key(32, &[]), key(34, &[step]), strip) {
                covers.extend(on.covers);
            }
        lettering::inks(cx, format_args!("booth-{}-{frame}-{j}", fx.index), covers)
    }

    /// The doodles round a print's edges, one after another once it has landed.
    fn doodled(&self, mut r: Rng, [pw, ph]: [f64; 2], landed: f64) -> Vec<Mark<'static>> {
        (0..self.doodles).map(|i| {
            let a = r.uniform(0.0, std::f64::consts::TAU);
            let rad = r.uniform(0.33, 0.44);
            Mark {
                shape: DOODLES[r.index(DOODLES.len())],
                at: [pw * (0.5 + rad * a.cos()), ph * (0.5 + rad * a.sin())],
                size: ph * r.uniform(0.17, 0.27),
                color: self.stickers[r.index(self.stickers.len())],
                angle: r.uniform(-25.0, 25.0),
                t: landed + GAP * (i + 1) as f64,
            }
        }).collect()
    }

    /// The caption in the strip's foot.
    fn captioned(&self, cx: &FrameFx, fx: &Fx, frame: i64, strip: [u32; 2], lay: &Strip) -> Result<Vec<Ink>> {
        let (Some(text), Film::Any(font)) = (&self.caption, cx.film(fx)) else { return Ok(Vec::new()) };
        let Some(font) = font.downcast_ref::<Arc<Font>>() else { return Ok(Vec::new()) };
        let [w, h] = strip.map(f64::from);
        let band = h - lay.foot;
        let mut tall = 0.42 * band;
        let em = lettering::em_of(font, np::py_round(tall, 1));
        let mut line = lettering::line(font, text, em, 1);
        if line.length > 0.9 * w {
            let k = 0.9 * w / line.length;
            tall *= k;
            line = lettering::line(font, text, (em * k).floor().max(4.0), 1);
        }
        let at = [round(w / 2.0 - line.length / 2.0 - line.pen[0] as f64), round(lay.foot + band / 2.0 + tall / 2.0 - line.pen[1] as f64)];
        lettering::inks(cx, format_args!("booth-{}-{frame}-caption", fx.index), vec![Cover { size: line.size, px: line.fill, at, color: self.color, alpha: 1.0 }])
    }
}

impl Purikura {
    fn text(&self, j: usize) -> Option<&str> {
        self.write.get(j).map(String::as_str).filter(|t| !t.is_empty())
    }

    /// `n` stamps round print `j`, not along its foot where the pen writes, then the marks set by hand.
    fn stamped(&self, mut r: Rng, n: usize, j: usize, [pw, ph]: [f64; 2], landed: f64) -> Vec<Mark<'_>> {
        let (start, span) = if self.text(j).is_some() { (140f64.to_radians(), 260f64.to_radians()) } else { (r.uniform(0.0, std::f64::consts::TAU), std::f64::consts::TAU) };
        let mut last: Option<&str> = None;
        let mut out = Vec::with_capacity(n + self.marks.len());
        for i in 0..n {
            let a = start + span * (i as f64 + 0.5 + r.uniform(-0.3, 0.3)) / n as f64;
            let rad = r.uniform(0.33, 0.43);
            let mut of: Vec<&str> = self.stamps.iter().map(String::as_str).filter(|s| Some(*s) != last).collect();
            if of.is_empty() {
                of = self.stamps.iter().map(String::as_str).collect();
            }
            let shape = of[r.index(of.len())];
            out.push(Mark {
                shape,
                at: [pw * (0.5 + rad * a.cos()), ph * (0.5 + rad * a.sin())],
                size: ph * r.uniform(0.17, 0.25),
                color: self.inks[r.index(self.inks.len())],
                angle: r.uniform(-20.0, 20.0),
                t: landed + GAP * (i + 1) as f64,
            });
            last = Some(shape);
        }
        out.extend(self.marks.iter().enumerate().map(|(i, m)| Mark {
            shape: &m.shape,
            at: [m.at[0] * pw, m.at[1] * ph],
            size: m.size * ph,
            color: m.color,
            angle: m.angle,
            t: landed + GAP * (n + i + 1) as f64,
        }));
        out
    }

    /// What the pen has written over print `j`, `age` seconds after it began.
    #[allow(clippy::too_many_arguments)]
    fn wrote(&self, j: usize, [pw, ph]: [f64; 2], cell: [f64; 2], age: f64, mut r: Rng, mut shake: Rng, strip: [u32; 2]) -> Option<Drawing> {
        let text = self.text(j)?;
        let seed = r.integers(0, i64::from(i32::MAX));
        let cap = (self.letters * ph).min(WRITE_WIDTH * pw / hand::width(text).max(1e-6));
        let unit = hand::strokes(text, seed);
        let long = hand::long(&unit);
        let at = [pw * (0.5 + r.uniform(-0.04, 0.04)), ph * (WRITE_AT + r.uniform(-0.02, 0.02))];
        let angle = r.uniform(-7.0, 7.0);
        let u = age / (long.iter().sum::<f64>() / self.speed).max(1e-3);
        if u <= 0.0 {
            return None;
        }
        let [width, rim, wobble, turn, grow] = NIB;
        let boiled = strokes::boiled(&unit, &mut shake, wobble, turn, grow);
        let mut lines = strokes::turned(hand::written(boiled, u.min(1.0), &long), angle);
        for p in lines.iter_mut().flatten() {
            *p = [0, 1].map(|i| cell[i] + at[i] + p[i] * cap);
        }
        lines.retain(|p| p.len() >= 2);
        let (width, rim) = ((width * cap).max(1.0), rim * cap);
        let mut on = Drawing::round(&lines, width / 2.0 + rim + 3.0, strip)?;
        on.pen(&lines, self.inks[j % self.inks.len()], width, rim);
        Some(on)
    }
}
