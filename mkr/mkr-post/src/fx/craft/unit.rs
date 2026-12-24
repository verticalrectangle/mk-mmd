//! A unit of craft type at rest, before anything is painted: its letters set in rows, the sheet they lie on, and its size
//! as the layout counts it (crafttype's `set_words`, `set_rows`, `_stack_strips`, `build` and `measure`). Lengths
//! are px at `FINE` times the size it is shown at. A unit holds its letters as glyphs, never the words.

use std::hash::{DefaultHasher, Hash, Hasher};

use anyhow::{Result, bail};
use mk_base::np::rint;
use mk_base::rng::Rng;
use mk_base::text::draw::{Plane, Type};
use mk_base::text::outline::{Font, GlyphId};
use serde::Deserialize;

use super::super::pieces::{FINE, less};
use super::mask;

type Rgb = [f32; 3];

/// The capitals' height a unit is measured at, px.
const REF_CAP: f64 = 48.0;

/// What a unit is made of, and its colours.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Craft {
    /// Capitals raised in a strip of label tape, `halo` the strength of the pale stress round them.
    Emboss { color: Rgb, ink: Rgb, halo: f64 },
    /// Written on a torn strip of masking tape of this opacity.
    Masking { color: Rgb, ink: Rgb, alpha: f64 },
    /// Die-cut letters, a colour a word, one rim round them all (its colour and its width in px at 1080).
    Sticker { colors: Vec<Rgb>, rim: Option<(Rgb, f64)> },
    /// Letters cut from papers, each up to `jitter` degrees off, on a label taped at its corners.
    Cutpaper { color: Rgb, ink: Rgb, colors: Vec<Rgb>, tape: Rgb, jitter: f64 },
    /// Painted along the line, `dry` where the paint runs out.
    Brush { color: Rgb, dry: f64, rim: Option<(Rgb, f64)> },
}

/// One letter: its glyph, the word it is of, and its coverage's first px on the line, its size and where the pen stands
/// in it.
#[derive(Debug, Clone, Deserialize)]
pub struct Letter {
    pub glyph: u16,
    pub word: usize,
    pub at: [f64; 2],
    pub size: [u32; 2],
    pub pen: [i32; 2],
}

/// The letters of a row as they stand on its line, and where each of its words begins and ends.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Row {
    pub letters: Vec<Letter>,
    pub words: Vec<[f64; 2]>,
    pub advance: f64,
}

/// A unit drawn once and laid on every frame it is on.
#[derive(Debug, Clone, Deserialize)]
pub struct Unit {
    pub craft: Craft,
    pub font: String,
    /// px an em, and px a capital is tall.
    pub em: f64,
    pub cap: f64,
    pub rows: Vec<Row>,
    pub seed: u64,
    /// What a px at 1080 is here.
    pub px: f64,
    /// What it is kept under: all of the above, digested.
    pub key: String,
}

/// How a unit is set.
pub struct Setting<'a> {
    pub craft: Craft,
    pub font: &'a str,
    /// Its words, and how many rows they may take.
    pub words: Vec<&'a str>,
    pub rows: usize,
    /// Between letters, in capitals.
    pub tracking: f64,
    pub seed: u64,
}

/// Rows set on one sheet: its letters, each word's span and its row, and the box round the letters' coverages.
pub(super) struct Set {
    pub letters: Vec<Letter>,
    pub words: Vec<([f64; 2], usize)>,
    pub ink: [f64; 4],
}

/// A strip of tape a row is on: its size, the margin round it, the letters' offset, and the depth of its ends.
pub(super) struct Strip {
    pub size: [u32; 2],
    pub wide: f64,
    pub tall: f64,
    pub margin: f64,
    pub off: [f64; 2],
    pub ink: [f64; 4],
    pub end: f64,
}

/// Strips one under another: the sheet, each strip's first px on it, and the size of them all.
pub(super) struct Stack {
    pub size: [u32; 2],
    pub at: Vec<[i32; 2]>,
    pub all: [f64; 2],
}

/// A sticker cut out: each px's colour and its letter's coverage in the fourth, and what the cutter left.
pub(super) struct Cut {
    pub letters: Vec<[f32; 4]>,
    pub cut: Option<Plane>,
}

/// The words (their `widths`, `space` between two) in at most `n` rows of about equal width, in reading order, the widest
/// as narrow as it can be: where each row ends.
fn split_rows(widths: &[f64], n: usize, space: f64) -> Vec<usize> {
    let k = widths.len();
    let n = n.clamp(1, k.max(1));
    let wide = |a: usize, b: usize| widths[a..b].iter().sum::<f64>() + space * (b as f64 - a as f64 - 1.0);
    // best[i]: the widest row of the words from i on in r rows, and their ends
    let mut best: Vec<Option<(f64, Vec<usize>)>> = (0..k).map(|i| Some((wide(i, k), vec![k]))).collect();
    for r in 2..=n {
        best = (0..k)
            .map(|i| {
                let mut out: Option<(f64, Vec<usize>)> = None;
                for (j, b) in best.iter().enumerate().take((k + 2).saturating_sub(r)).skip(i + 1) {
                    let Some((w, ends)) = b else { continue };
                    let most = wide(i, j).max(*w);
                    if out.as_ref().is_none_or(|o| most < o.0 - 1e-9) {
                        out = Some((most, std::iter::once(j).chain(ends.iter().copied()).collect()));
                    }
                }
                out
            })
            .collect();
    }
    best.into_iter().next().flatten().map_or_else(Vec::new, |b| b.1)
}

/// px an em of a font whose capitals stand `cap` px tall.
fn em_of(font: &std::sync::Arc<Font>, cap: f64) -> f64 {
    let [_, top, _, foot] = font.glyph('H').map_or([0.0; 4], |g| Type::new(font.clone(), 400.0).glyph_box(g));
    rint(cap / ((foot - top).max(1.0) / 400.0)).max(4.0)
}

/// px left round a letter's coverage.
const PAD: f64 = 2.0;

fn set_words<'w>(kind: &Type, words: impl Iterator<Item = (usize, &'w str)>, cap: f64, tracking: f64, gap: f64) -> Row {
    let mut row = Row::default();
    let mut x = 0.0;
    for (word, text) in words {
        let from = x;
        for (i, (at, c)) in text.char_indices().enumerate() {
            let one = &text[at..at + c.len_utf8()];
            let Some(glyph) = kind.font.glyphs(one).first().copied().filter(|_| !c.is_whitespace()) else { continue };
            let [l, t, r, b] = kind.glyph_box(glyph);
            if r <= l || b <= t {
                continue;
            }
            let pen = kind.length(&text[..at]) + i as f64 * tracking * cap;
            row.letters.push(Letter {
                glyph: glyph.0,
                word,
                at: [x + pen + l - PAD, t - PAD],
                size: [(r - l + 2.0 * PAD) as u32, (b - t + 2.0 * PAD) as u32],
                pen: [(PAD - l) as i32, (PAD - t) as i32],
            });
        }
        x += kind.length(text) + text.chars().count().saturating_sub(1) as f64 * tracking * cap;
        row.words.push([from, x]);
        x += gap * cap;
    }
    row.advance = x - gap * cap;
    row
}

fn ink_box(letters: &[Letter]) -> [f64; 4] {
    letters.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, l| {
        let end = [l.at[0] + l.size[0] as f64, l.at[1] + l.size[1] as f64];
        [b[0].min(l.at[0]), b[1].min(l.at[1]), b[2].max(end[0]), b[3].max(end[1])]
    })
}

fn sheet(w: f64, h: f64) -> [u32; 2] {
    [w.ceil() as u32, h.ceil() as u32]
}

impl Craft {
    /// Between words, in capitals.
    fn gap(&self) -> f64 {
        match self {
            Craft::Emboss { .. } => 0.6,
            Craft::Masking { .. } => 0.38,
            Craft::Sticker { .. } | Craft::Brush { .. } => 0.3,
            Craft::Cutpaper { .. } => 0.45,
        }
    }
}

impl Unit {
    /// The unit with its capitals `cap` px tall, on an output of `px` px a px at 1080.
    pub fn new(s: &Setting, cap: f64, px: f64) -> Result<Unit> {
        let font = Font::open(s.font)?;
        let measure = Type::new(font.clone(), 200.0);
        let widths: Vec<f64> = s.words.iter().map(|w| measure.length(w)).collect();
        let ends = split_rows(&widths, s.rows, measure.length(" ") * 1.5);
        let cap = cap * FINE;
        let em = em_of(&font, cap);
        let kind = Type::new(font, em);
        let mut from = 0;
        let mut rows = Vec::with_capacity(ends.len());
        for end in ends {
            rows.push(set_words(&kind, (from..end).map(|i| (i, s.words[i])), cap, s.tracking, s.craft.gap()));
            from = end;
        }
        if rows.iter().any(|r| r.letters.is_empty()) {
            bail!("{}: draws none of the letters of a row", s.font);
        }
        let mut unit = Unit { craft: s.craft.clone(), font: s.font.to_owned(), em, cap, rows, seed: s.seed, px: px * FINE, key: String::new() };
        let mut h = DefaultHasher::new();
        format!("{unit:?}").hash(&mut h);
        unit.key = format!("craft {:016x}", h.finish());
        Ok(unit)
    }

    /// The unit at the size it is measured at, when its capitals are to be about `cap` px tall.
    pub fn small(s: &Setting, cap: f64, px: f64) -> Result<Unit> {
        Unit::new(s, REF_CAP, px * REF_CAP / cap.max(1.0))
    }

    /// Its size at rest with capitals 1 tall.
    pub fn measured(&self) -> Result<[f64; 2]> {
        Ok(self.all()?.map(|v| v / self.cap))
    }

    fn all(&self) -> Result<[f64; 2]> {
        Ok(match &self.craft {
            Craft::Emboss { .. } | Craft::Masking { .. } => self.stack(&self.strips()).all,
            Craft::Sticker { .. } => {
                let ([w, h], c) = (self.sheet(), self.cut_out()?);
                let at = |i: usize| 1.0 - (1.0 - c.cut.as_ref().map_or(0.0, |c| c.data[i])) * (1.0 - c.letters[i][3]);
                let on: Vec<bool> = (0..c.letters.len()).map(|i| at(i) > 0.02).collect();
                super::super::cv::bounds(&on, w as usize, h as usize)
                    .map_or([w as f64, h as f64], |(x0, y0, x1, y1)| [(x1 - x0) as f64, (y1 - y0) as f64])
            }
            Craft::Cutpaper { .. } => {
                let [x0, y0, x1, y1] = self.set().ink;
                [x1 - x0 + 2.0 * 0.48 * self.cap, y1 - y0 + 2.0 * 0.4 * self.cap]
            }
            Craft::Brush { .. } => {
                let [x0, y0, x1, y1] = self.set().ink;
                [x1 - x0, y1 - y0]
            }
        })
    }

    /// The rows of a unit on one sheet, row under row.
    pub(super) fn set(&self) -> Set {
        let (pitch, stagger, left) = match self.craft {
            Craft::Sticker { .. } => (1.18, 0.25, false),
            Craft::Cutpaper { .. } => (1.35, 0.0, false),
            _ => (1.25, 0.0, true),
        };
        let widest = self.rows.iter().map(|r| r.advance).fold(f64::MIN, f64::max);
        let mut out = Set { letters: Vec::new(), words: Vec::new(), ink: [0.0; 4] };
        for (r, row) in self.rows.iter().enumerate() {
            let mut dx = if left { 0.0 } else { 0.5 * (widest - row.advance) };
            if self.rows.len() > 1 {
                dx += stagger * self.cap * if r % 2 == 1 { 1.0 } else { -1.0 };
            }
            let dy = r as f64 * pitch * self.cap;
            out.letters.extend(row.letters.iter().map(|l| Letter { at: [l.at[0] + dx, l.at[1] + dy], ..l.clone() }));
            out.words.extend(row.words.iter().map(|w| (w.map(|x| x + dx), r)));
        }
        out.ink = ink_box(&out.letters);
        out
    }

    pub(super) fn strips(&self) -> Vec<Strip> {
        self.rows.iter().map(|r| self.strip(r)).collect()
    }

    fn strip(&self, row: &Row) -> Strip {
        let cap = self.cap;
        let ink @ [x0, y0, x1, y1] = ink_box(&row.letters);
        let (end, pad, tall, margin, base) = if let Craft::Emboss { .. } = self.craft {
            (0.15 * cap, 0.6 * cap, 1.8 * cap, 0.25 * cap, 0.25 * cap + 0.5 * (1.8 * cap) + 0.5 * cap)
        } else {
            // room for what reaches above the capitals and below the line
            let (top, foot) = (y0.min(-1.05 * cap) - 0.3 * cap, y1.max(0.3 * cap) + 0.28 * cap);
            (0.32 * cap, 0.7 * cap, foot - top, 0.5 * cap, 0.5 * cap - top)
        };
        let wide = (x1 - x0) + 2.0 * pad + 2.0 * end;
        Strip { size: sheet(wide + 2.0 * margin, tall + 2.0 * margin), wide, tall, margin, off: [margin + end + pad - x0, base], ink, end }
    }

    /// The strips stacked, moved to alternate sides.
    pub(super) fn stack(&self, s: &[Strip]) -> Stack {
        if let [one] = s {
            return Stack { size: one.size, at: vec![[0, 0]], all: [one.wide, one.tall] };
        }
        let gap = if let Craft::Emboss { .. } = self.craft { 0.22 } else { 0.12 } * self.cap;
        let side = |r: usize| 0.35 * self.cap * if r % 2 == 1 { 1.0 } else { -1.0 };
        let m = s.iter().map(|s| s.margin).fold(0.0, f64::max);
        let wide = s.iter().enumerate().map(|(r, s)| s.wide + 2.0 * side(r).abs()).fold(0.0, f64::max);
        let tall = s.iter().map(|s| s.tall).sum::<f64>() + gap * (s.len() as f64 - 1.0);
        let mut y = m;
        let at = s.iter().enumerate().map(|(r, s)| {
            let x = m + 0.5 * (wide - s.wide) + side(r);
            let at = [rint(x - s.margin) as i32, rint(y - s.margin) as i32];
            y += s.tall + gap;
            at
        }).collect();
        Stack { size: sheet(wide + 2.0 * m, tall + 2.0 * m), at, all: [wide, tall] }
    }

    /// The width of the rim round its letters.
    pub(super) fn rim(&self) -> f64 {
        match &self.craft {
            Craft::Sticker { rim: Some((_, w)), .. } | Craft::Brush { rim: Some((_, w)), .. } => w * self.px,
            _ => 0.0,
        }
    }

    /// How far its letters stand from the sheet's first px.
    pub(super) fn off(&self, ink: &[f64; 4]) -> [f64; 2] {
        let cap = self.cap;
        let [x0, y0, ..] = ink;
        match self.craft {
            Craft::Sticker { .. } => {
                let m = self.rim() + 0.3 * cap;
                [m - x0, m - y0 + 0.1 * cap]
            }
            Craft::Cutpaper { .. } => [0.6 * cap + 0.48 * cap - x0, 0.6 * cap + 0.4 * cap - y0],
            _ => {
                let m = 0.3 * cap + self.rim();
                [m - x0, m - y0]
            }
        }
    }

    /// The size of the sheet it is drawn on.
    pub(super) fn sheet(&self) -> [u32; 2] {
        let cap = self.cap;
        let around = |more: [f64; 2]| {
            let [x0, y0, x1, y1] = self.set().ink;
            sheet(x1 - x0 + more[0], y1 - y0 + more[1])
        };
        match self.craft {
            Craft::Emboss { .. } | Craft::Masking { .. } => self.stack(&self.strips()).size,
            Craft::Sticker { .. } => {
                let m = 2.0 * (self.rim() + 0.3 * cap);
                around([m, m + 0.2 * cap])
            }
            Craft::Cutpaper { .. } => around([2.0 * (0.48 + 0.6) * cap, 2.0 * (0.4 + 0.6) * cap]),
            Craft::Brush { .. } => {
                let m = 2.0 * (0.3 * cap + self.rim());
                around([m, m])
            }
        }
    }

    /// The size it is shown at.
    pub(super) fn shown(&self) -> [u32; 2] {
        less(self.sheet())
    }

    /// The letters' coverages, each on its own.
    pub(super) fn masks(&self, letters: &[Letter]) -> Result<Vec<Plane>> {
        let kind = Type::new(Font::open(&self.font)?, self.em);
        Ok(letters
            .iter()
            .map(|l| {
                let mut m = Plane::new(l.size[0] as usize, l.size[1] as usize);
                kind.draw_glyph(&mut m, l.pen.map(f64::from), GlyphId(l.glyph));
                m
            })
            .collect())
    }

    /// The letters' coverages on one sheet.
    pub(super) fn lettered(&self, letters: &[Letter], size: [u32; 2], off: [f64; 2]) -> Result<Plane> {
        let mut out = Plane::new(size[0] as usize, size[1] as usize);
        for (l, m) in letters.iter().zip(self.masks(letters)?) {
            mask::paste(&mut out, &m, l.at[0] + off[0], l.at[1] + off[1]);
        }
        Ok(out)
    }

    /// A sticker's letters in their words' colours, each a little turned and bounced, and its die cut: the letters grown by
    /// the rim, its holes filled and its bays closed.
    pub(super) fn cut_out(&self) -> Result<Cut> {
        let Craft::Sticker { colors, rim: with } = &self.craft else { bail!("only a sticker is cut out") };
        let (set, size, rim) = (self.set(), self.sheet(), self.rim());
        let (w, h) = (size[0] as usize, size[1] as usize);
        let off = self.off(&set.ink);
        let mut rng = Rng::new(self.seed);
        let start = rng.integers(0, colors.len() as i64) as usize;
        let mut px = vec![[0.0f32; 4]; w * h];
        for (l, m) in set.letters.iter().zip(self.masks(&set.letters)?) {
            let (m, [dx, dy]) = mask::turned(&m, rng.uniform(-3.0, 3.0));
            let bounce = rng.uniform(-0.035, 0.035) * self.cap;
            let c = colors[(start + l.word) % colors.len()];
            mask::over(w, h, &m, l.at[0] + off[0] + dx, l.at[1] + off[1] + dy + bounce, |i, a| {
                let p = &mut px[i];
                for k in 0..3 {
                    p[k] = p[k] * (1.0 - a) + c[k] * a;
                }
                p[3] = p[3].max(a);
            });
        }
        for p in &mut px {
            if p[3] > 0.0 {
                let a = p[3].max(1e-6);
                (0..3).for_each(|k| p[k] /= a);
            }
        }
        let cut = with.is_some().then(|| {
            let letters = Plane { w, h, data: px.iter().map(|p| p[3]).collect() };
            let grown = mask::fill_holes(&mask::grow(&letters, rim));
            let closed = mask::close(&grown, (rint(0.9 * rim) as i64).max(1));
            mask::fill_holes(&mask::blur(closed, 0.6 * FINE))
        });
        Ok(Cut { letters: px, cut })
    }

    /// The four corners of a cut-paper label, cut by hand, and (one label in three) where its last is folded over: the two
    /// ends of the fold and where the corner comes to lie. `rng` goes on with the letters.
    pub(super) fn label(&self, ink: &[f64; 4], rng: &mut Rng) -> ([[f64; 2]; 4], Option<[[f64; 2]; 3]>) {
        let cap = self.cap;
        let (l, t) = (0.6 * cap, 0.6 * cap);
        let (r, b) = (l + (ink[2] - ink[0]) + 2.0 * 0.48 * cap, t + (ink[3] - ink[1]) + 2.0 * 0.4 * cap);
        let j = 0.05 * cap;
        let corners = [[l, t], [r, t], [r, b], [l, b]].map(|[x, y]| {
            let dx = rng.uniform(-j, j);
            [x + dx, y + rng.uniform(-j, j)]
        });
        let fold = self.seed.is_multiple_of(3).then(|| {
            let c = corners[2];
            let toward = |p: [f64; 2]| {
                let d = [p[0] - c[0], p[1] - c[1]];
                let n = d[0].hypot(d[1]);
                [c[0] + d[0] / n * 0.6 * cap, c[1] + d[1] / n * 0.6 * cap]
            };
            let (a, b) = (toward(corners[3]), toward(corners[1]));
            let n = normal(a, b);
            let far = 2.0 * (n[0] * (c[0] - a[0]) + n[1] * (c[1] - a[1]));
            [a, b, [c[0] - far * n[0], c[1] - far * n[1]]]
        });
        (corners, fold)
    }
}

/// The unit vector across the line from `a` to `b`.
pub(super) fn normal(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = [b[0] - a[0], b[1] - a[1]];
    let n = d[0].hypot(d[1]);
    [-d[1] / n, d[0] / n]
}
