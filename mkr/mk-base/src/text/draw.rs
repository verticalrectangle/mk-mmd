//! Text drawn into a picture: labels on sheets, marks, stamps, the letters of textures.
//!
//! [`Type`] is a font at a size with an outline round its letters; it measures a text and draws it into a [`Plane`] of
//! coverage, or straight over the pixels of a picture ([`Type::paint`]). Places and sizes are Pillow's (`ImageDraw.text`,
//! `getlength`, `getbbox`): pixels with y down, the same steps of the pen, the same anchors. The letters are not hinted, so a stem
//! may lie up to half a pixel from where Pillow drew it, and the plain font's pen up to a pixel a letter. Grade C.

use super::outline::{Font, GlyphId, Seg};
use ab_glyph_rasterizer::{Rasterizer, point};
use glam::DVec2;
use std::sync::{Arc, OnceLock};

/// Coverage 0..1, row after row.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Plane {
    pub fn new(w: usize, h: usize) -> Plane {
        Plane { w, h, data: vec![0.0; w * h] }
    }
}

/// Which point of the text stands at the place given (Pillow's two letters).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Anchor {
    /// `la`: the pen's start, the top of the line
    #[default]
    LeftTop,
    /// `ls`: the pen's start, the baseline
    LeftBase,
    /// `mm`: the middle both ways
    Middle,
    /// `ms`: the middle of the pen's way, the baseline
    MiddleBase,
    /// `rs`: the pen's end, the baseline
    RightBase,
}

/// How the lines of a text of several stand to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}

/// A font at a size.
#[derive(Clone)]
pub struct Type {
    pub font: Arc<Font>,
    /// pixels an em
    pub px: f64,
    /// pixels the letters are grown by all round (`stroke_width`)
    pub stroke: f64,
    /// pixels between two lines, beside the height of a capital (`spacing`)
    pub spacing: f64,
    /// whether the pen moves by whole pixels, without the font's `GPOS` kerning (the plain font)
    whole: bool,
}

impl Type {
    pub fn new(font: Arc<Font>, px: f64) -> Type {
        Type { font, px, stroke: 0.0, spacing: 4.0, whole: false }
    }

    /// The small sans the program carries, for labels without Japanese (`ImageFont.load_default`).
    pub fn plain(px: f64) -> Type {
        static FONT: OnceLock<Arc<Font>> = OnceLock::new();
        let data = include_bytes!("../../data/label.ttf");
        #[allow(clippy::expect_used)]
        let font = FONT.get_or_init(|| Arc::new(Font::of_static(data, &[]).expect("the label font is a font")));
        Type { whole: true, ..Type::new(font.clone(), px) }
    }

    /// The font for labels that may hold Japanese (names of morphs, bones, materials): the system's, else the plain one.
    pub fn label(px: f64) -> Type {
        let font = super::fonts::label_font().and_then(|p| Font::open(p).ok());
        font.map_or_else(|| Type::plain(px), |f| Type::new(f, px))
    }

    pub fn stroked(self, stroke: f64) -> Type {
        Type { stroke, ..self }
    }

    /// Pixels the lines reach above the baseline and below it (`getmetrics`).
    pub fn metrics(&self) -> (f64, f64) {
        ((self.font.ascent() * self.px).ceil(), (self.font.descent() * self.px).ceil())
    }

    /// Each glyph of a line and where its pen stands, and where the pen ends.
    fn line(&self, text: &str) -> (Vec<(GlyphId, f64)>, f64) {
        let glyphs = self.font.glyphs(text);
        let mut out = Vec::with_capacity(glyphs.len());
        let mut x = 0.0;
        for (i, g) in glyphs.iter().enumerate() {
            out.push((*g, x));
            let way = self.font.advance_of(*g) * self.px;
            // the pen moves in 64ths of a pixel
            let fine = |v: f64| (v * 64.0).round() / 64.0;
            x += if self.whole { way.round() } else { fine(way) };
            if let Some(next) = glyphs.get(i + 1).filter(|_| !self.whole) {
                x += fine(self.font.kerning_of(*g, *next) * self.px);
            }
        }
        (out, x)
    }

    /// How far a line moves the pen (`getlength`).
    pub fn length(&self, text: &str) -> f64 {
        self.line(text).1
    }

    /// Where the pen starts and the baseline lies for a line anchored at the origin.
    fn origin(&self, length: f64, anchor: Anchor) -> DVec2 {
        let (up, down) = self.metrics();
        match anchor {
            Anchor::LeftTop => DVec2::new(0.0, up),
            Anchor::LeftBase => DVec2::ZERO,
            Anchor::Middle => DVec2::new(-length / 2.0, (up - down) / 2.0),
            Anchor::MiddleBase => DVec2::new(-length / 2.0, 0.0),
            Anchor::RightBase => DVec2::new(-length, 0.0),
        }
    }

    /// The box of a line about the place it is anchored at, in whole pixels: left, top, right, bottom (`getbbox`). It holds the
    /// pen's way along the baseline and all ink beyond it.
    pub fn bbox(&self, text: &str, anchor: Anchor) -> [f64; 4] {
        let (glyphs, length) = self.line(text);
        let o = self.origin(length, anchor);
        let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for (g, x) in glyphs {
            for p in self.polylines(g, o + DVec2::new(x, 0.0)).iter().flatten() {
                (lo, hi) = (lo.min(*p), hi.max(*p));
            }
        }
        let (left, right) = (o.x.round(), (o.x + length).round());
        if lo.x > hi.x {
            return [left, o.y, right, o.y];
        }
        let s = self.stroke;
        let (left, right) = (left.min(lo.x.floor()), right.max(hi.x.ceil()));
        let (top, bottom) = (o.y.min(lo.y), o.y.max(hi.y));
        [(left - s).floor(), (top - s).floor(), (right + s).ceil(), (bottom + s).ceil()]
    }

    /// The box of one glyph about its pen in whole pixels, as Pillow measures a character by itself: its curves' control
    /// points count as ink, in 64ths of a pixel, and so does the pen's way along the baseline.
    pub fn glyph_box(&self, g: GlyphId) -> [f64; 4] {
        let fine = |v: f64| (v * 64.0).round() / 64.0;
        let mut b = [0.0, 0.0, fine(self.font.advance_of(g) * self.px).round(), 0.0];
        let mut see = |p: DVec2| {
            let (x, y) = (fine(p.x * self.px), -fine(p.y * self.px));
            b = [b[0].min(x.floor()), b[1].min(y.floor()), b[2].max(x.ceil()), b[3].max(y.ceil())];
        };
        for c in self.font.outline_of(g) {
            see(c.start);
            for s in c.segs {
                match s {
                    Seg::Line(p) => see(p),
                    Seg::Quad(a, p) => [a, p].into_iter().for_each(&mut see),
                    Seg::Cubic(a, b, p) => [a, b, p].into_iter().for_each(&mut see),
                }
            }
        }
        b
    }

    /// Pixels from one line to the next.
    pub fn pitch(&self) -> f64 {
        self.bbox("A", Anchor::LeftTop)[3] + self.stroke + self.spacing
    }

    /// Each line of a text and where it is anchored (its top left) when the text's is at the origin.
    fn lines<'t>(&self, text: &'t str, align: Align) -> Vec<(&'t str, DVec2)> {
        let lines: Vec<(&str, f64)> = text.split('\n').map(|l| (l, self.length(l))).collect();
        let widest = lines.iter().map(|l| l.1).fold(0.0, f64::max);
        let pitch = self.pitch();
        let place = |(i, (l, w)): (usize, (&'t str, f64))| {
            let left = match align {
                Align::Left => 0.0,
                Align::Center => (widest - w) / 2.0,
                Align::Right => widest - w,
            };
            (l, DVec2::new(left, i as f64 * pitch))
        };
        lines.into_iter().enumerate().map(place).collect()
    }

    /// The box of the ink of a text of several lines, its top left at the origin (`multiline_textbbox`).
    pub fn bbox_lines(&self, text: &str, align: Align) -> [f64; 4] {
        let mut out = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for (l, at) in self.lines(text, align) {
            let [a, b, c, d] = self.bbox(l, Anchor::LeftTop);
            out = [out[0].min(a + at.x), out[1].min(b + at.y), out[2].max(c + at.x), out[3].max(d + at.y)];
        }
        out
    }

    /// Draws a line: every pixel keeps the larger of what it had and the letters' coverage.
    pub fn draw(&self, on: &mut Plane, at: [f64; 2], text: &str, anchor: Anchor) {
        let (glyphs, length) = self.line(text);
        let o = DVec2::from(at) + self.origin(length, anchor);
        for (g, x) in glyphs {
            self.glyph(on, &self.polylines(g, o + DVec2::new(x, 0.0)));
        }
    }

    /// Draws one glyph with its pen at `at` on the baseline, as [`Type::draw`] does a line.
    pub fn draw_glyph(&self, on: &mut Plane, at: [f64; 2], g: GlyphId) {
        self.glyph(on, &self.polylines(g, DVec2::from(at)));
    }

    /// Draws a text of several lines, its top left at `at` (`multiline_text`).
    pub fn draw_lines(&self, on: &mut Plane, at: [f64; 2], text: &str, align: Align) {
        for (l, by) in self.lines(text, align) {
            self.draw(on, [at[0] + by.x, at[1] + by.y], l, Anchor::LeftTop);
        }
    }

    /// Draws a text of one line or several straight over a picture of `C` channels a pixel, `w` pixels wide, its top left at
    /// `at`. A fourth channel is the picture's opacity.
    pub fn paint<const C: usize>(&self, img: &mut [u8], w: usize, at: [f64; 2], text: &str, colour: [u8; C]) {
        let h = img.len() / (w * C).max(1);
        // only the text's own box is drawn and laid over
        let [l, t, r, b] = self.bbox_lines(text, Align::Left);
        let clip = |v: f64, end: usize| v.clamp(0.0, end as f64) as usize;
        let (x0, x1) = (clip((at[0] + l).floor(), w), clip((at[0] + r).ceil() + 1.0, w));
        let (y0, y1) = (clip((at[1] + t).floor(), h), clip((at[1] + b).ceil() + 1.0, h));
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let mut plane = Plane::new(x1 - x0, y1 - y0);
        self.draw_lines(&mut plane, [at[0] - x0 as f64, at[1] - y0 as f64], text, Align::Left);
        for (y, row) in plane.data.chunks_exact(plane.w).enumerate() {
            let from = ((y0 + y) * w + x0) * C;
            for (px, a) in img[from..].chunks_exact_mut(C).zip(row).filter(|(_, a)| **a > 0.0) {
                for (p, c) in px.iter_mut().zip(colour) {
                    *p = (*p as f32 + (c as f32 - *p as f32) * a).round() as u8;
                }
            }
        }
    }

    /// A glyph's contours as points in pixels, y down, its pen at `at`: closed, the start not repeated.
    fn polylines(&self, g: GlyphId, at: DVec2) -> Vec<Vec<DVec2>> {
        let put = |p: DVec2| DVec2::new(at.x + p.x * self.px, at.y - p.y * self.px);
        let trace = |c: super::outline::Contour| {
            let mut from = put(c.start);
            let mut out = vec![from];
            for s in &c.segs {
                // as many pieces as keep the curve within a twentieth of a pixel
                let pieces = |bend: f64| ((bend / 0.4).sqrt().ceil() as usize).clamp(1, 64);
                let end = put(s.end());
                match *s {
                    Seg::Line(_) => {}
                    Seg::Quad(a, _) => {
                        let a = put(a);
                        let n = pieces((from - 2.0 * a + end).length());
                        out.extend((1..n).map(|i| {
                            let t = i as f64 / n as f64;
                            from.lerp(a, t).lerp(a.lerp(end, t), t)
                        }));
                    }
                    Seg::Cubic(a, b, _) => {
                        let (a, b) = (put(a), put(b));
                        let bend = (from - 2.0 * a + b).length().max((a - 2.0 * b + end).length());
                        let n = pieces(3.0 * bend);
                        out.extend((1..n).map(|i| {
                            let t = i as f64 / n as f64;
                            let (p, q, r) = (from.lerp(a, t), a.lerp(b, t), b.lerp(end, t));
                            p.lerp(q, t).lerp(q.lerp(r, t), t)
                        }));
                    }
                }
                out.push(end);
                from = end;
            }
            if out.len() > 1 && out[0] == out[out.len() - 1] {
                out.pop();
            }
            out
        };
        self.font.outline_of(g).into_iter().map(trace).collect()
    }

    fn glyph(&self, on: &mut Plane, lines: &[Vec<DVec2>]) {
        let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for p in lines.iter().flatten() {
            (lo, hi) = (lo.min(*p), hi.max(*p));
        }
        if lo.x > hi.x {
            return;
        }
        let edge = self.stroke + 1.0;
        let (lo, hi) = ((lo - edge).floor(), (hi + edge).ceil());
        let (w, h) = ((hi.x - lo.x) as usize, (hi.y - lo.y) as usize);
        let sides = || lines.iter().flat_map(|l| l.iter().zip(l.iter().cycle().skip(1)).map(|(a, b)| (*a - lo, *b - lo)));
        let mut r = Rasterizer::new(w, h);
        for (a, b) in sides() {
            r.draw_line(point(a.x as f32, a.y as f32), point(b.x as f32, b.y as f32));
        }
        // the part of the glyph's box that lies in the plane
        let (dx, dy) = (lo.x as i64, lo.y as i64);
        let place = |x: usize, y: usize| {
            let (x, y) = (x as i64 + dx, y as i64 + dy);
            let inside = (0..on.w as i64).contains(&x) && (0..on.h as i64).contains(&y);
            inside.then(|| y as usize * on.w + x as usize)
        };
        let mut put = |x: usize, y: usize, v: f32| {
            if v > 0.0
                && let Some(i) = place(x, y)
            {
                on.data[i] = on.data[i].max(v.min(1.0));
            }
        };
        r.for_each_pixel_2d(|x, y, v| put(x as usize, y as usize, v));
        if self.stroke <= 0.0 {
            return;
        }
        // the outline round it: how near each pixel's middle is to the contour
        let mut near = vec![f64::INFINITY; w * h];
        for (a, b) in sides() {
            let (p, q) = ((a.min(b) - edge).floor().max(DVec2::ZERO), (a.max(b) + edge).ceil());
            let (along, square) = (b - a, (b - a).length_squared());
            for y in p.y as usize..(q.y as usize).min(h) {
                for x in p.x as usize..(q.x as usize).min(w) {
                    let to = DVec2::new(x as f64 + 0.5, y as f64 + 0.5) - a;
                    let t = if square > 0.0 { (to.dot(along) / square).clamp(0.0, 1.0) } else { 0.0 };
                    let d = (to - along * t).length_squared();
                    let n = &mut near[y * w + x];
                    *n = n.min(d);
                }
            }
        }
        for (i, d) in near.iter().enumerate() {
            put(i % w, i / w, (self.stroke + 0.5 - d.sqrt()).clamp(0.0, 1.0) as f32);
        }
    }
}
