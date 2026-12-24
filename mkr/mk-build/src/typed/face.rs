//! A font as a text of the build is set with it: its letters' outlines in straight pieces, filled once each, and where a
//! string's letters stand. The size 1 is the height of the font's box, not its em; the pen moves by the font's advances
//! alone, without kerning.

use super::fill::{Filled, fill};
use anyhow::Result;
use glam::DVec2;
use mk_base::text::fonts::label_font;
use mk_base::text::glyphs::{CAP_REFS, Cover, cap_refs, codepoints};
use mk_base::text::outline::{Contour, Font, Seg, spelled};
use mk_base::text::typeset::Align;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Straight pieces of a curved one.
const PIECES: usize = 12;

/// A letter at size 1, from the pen, y up from the baseline.
#[derive(Clone, Debug, Default)]
pub struct Glyph {
    pub outlines: Vec<Vec<DVec2>>,
    pub filled: Filled,
    /// Its corners; none for one that draws nothing.
    pub bounds: Option<[DVec2; 2]>,
    /// The corners of the box round the points its outlines are drawn through, without what bulges between two: what the
    /// letter turns and stretches about is measured on it.
    pub knots: [DVec2; 2],
    pub advance: f64,
}

pub struct Face {
    pub name: String,
    /// Its file.
    pub path: PathBuf,
    font: Arc<Font>,
    scale: f64,
    cover: Option<Cover>,
    glyphs: Mutex<HashMap<char, Arc<Glyph>>>,
    cap: OnceLock<Option<f64>>,
}

impl std::fmt::Debug for Face {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.name)
    }
}

/// A face kept as its name and its file, opened again when read: once a process, so the texts of one font share its letters.
pub(super) mod by_file {
    use super::*;
    use serde::de::Error;
    use serde::{Deserializer, Serializer};

    type Shelf = Mutex<HashMap<(String, PathBuf), Arc<Face>>>;

    pub fn serialize<S: Serializer>(f: &Arc<Face>, s: S) -> Result<S::Ok, S::Error> {
        (&f.name, &f.path).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<Face>, D::Error> {
        static SHELF: OnceLock<Shelf> = OnceLock::new();
        let key = <(String, PathBuf)>::deserialize(d)?;
        let mut shelf = SHELF.get_or_init(Shelf::default).lock().expect("no opener of faces panics");
        if let Some(f) = shelf.get(&key) {
            return Ok(f.clone());
        }
        let (face, _) = Face::open(&key.1, &key.0).map_err(|e| D::Error::custom(format_args!("font {}: {e:#}", key.0)))?;
        Ok(shelf.entry(key).or_insert(face).clone())
    }
}

/// One letter of a set string.
#[derive(Clone, Debug)]
pub struct Letter {
    pub glyph: Arc<Glyph>,
    /// Its pen, at size 1.
    pub at: DVec2,
}

/// How a string is set.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Set {
    pub align: Align,
    /// Half the size is added to every advance for each 1 over 1.
    pub tracking: f64,
    /// Times the width of a space.
    pub words: f64,
    /// Between two lines, in sizes.
    pub leading: f64,
}

fn pieces(c: &Contour, scale: f64) -> Vec<DVec2> {
    let mut out: Vec<DVec2> = Vec::new();
    let mut from = c.start;
    for s in &c.segs {
        let mut curve = |c1: DVec2, c2: DVec2, to: DVec2| {
            out.extend((0..PIECES).map(|i| {
                let t = i as f64 / PIECES as f64;
                let u = 1.0 - t;
                (from * (u * u * u) + c1 * (3.0 * u * u * t) + c2 * (3.0 * u * t * t) + to * (t * t * t)) * scale
            }));
        };
        match *s {
            Seg::Line(to) if to == from => {}
            Seg::Line(_) => out.push(from * scale),
            Seg::Quad(c, to) => curve(from + (c - from) * (2.0 / 3.0), to + (c - to) * (2.0 / 3.0), to),
            Seg::Cubic(c1, c2, to) => curve(c1, c2, to),
        }
        from = s.end();
    }
    if from != c.start {
        out.push(from * scale);
    }
    out
}

impl Face {
    /// The font of a file, `name` what a report calls it. A second answer: why the characters it lacks are not known.
    pub fn open(path: &Path, name: &str) -> Result<(Arc<Face>, Option<anyhow::Error>)> {
        let font = Font::open(path)?;
        let file = path.to_str().map_or(path, |p| Path::new(spelled(p).0));
        let (cover, why) = match codepoints(file) {
            Ok(c) => (c, None),
            Err(e) => (None, Some(e)),
        };
        let [_, y0, _, y1] = font.bounds();
        // the outlines come in ems
        let scale = font.units_per_em() / (y1 - y0);
        Ok((Arc::new(Face { name: name.into(), path: path.into(), font, scale, cover, glyphs: Mutex::default(), cap: OnceLock::new() }), why))
    }

    pub fn cover(&self) -> Option<&Cover> {
        self.cover.as_ref()
    }

    /// The face that draws what a font lacks: the machine's own for labels.
    fn other() -> Option<&'static Arc<Face>> {
        static OTHER: OnceLock<Option<Arc<Face>>> = OnceLock::new();
        OTHER.get_or_init(|| label_font().and_then(|p: PathBuf| Some(Face::open(&p, "labels").ok()?.0))).as_ref()
    }

    /// A character's letter; what neither the font nor the machine's font for labels has draws nothing.
    pub fn glyph(&self, c: char) -> Arc<Glyph> {
        if let Some(g) = self.glyphs.lock().expect("no reader of glyphs panics").get(&c) {
            return g.clone();
        }
        let made = match self.font.outline(c) {
            Some(drawn) => {
                let outlines: Vec<Vec<DVec2>> = drawn.iter().map(|c| pieces(c, self.scale)).filter(|o| o.len() > 1).collect();
                let mut points = outlines.iter().flatten();
                let bounds = points.next().map(|&p| points.fold([p, p], |[lo, hi], &q| [lo.min(q), hi.max(q)]));
                let through = drawn.iter().flat_map(|c| [c.start].into_iter().chain(c.segs.iter().map(Seg::end))).map(|p| p * self.scale);
                let knots = through.fold([DVec2::INFINITY, DVec2::NEG_INFINITY], |[lo, hi], p| [lo.min(p), hi.max(p)]);
                let filled = fill(outlines.iter().map(Vec::as_slice));
                Arc::new(Glyph { outlines, filled, bounds, knots, advance: self.font.advance(c).unwrap_or(0.0) * self.scale })
            }
            None => match Face::other().filter(|f| !std::ptr::eq(self, &***f) && !c.is_control()) {
                Some(f) => f.glyph(c),
                None => Arc::default(),
            },
        };
        self.glyphs.lock().expect("no reader of glyphs panics").entry(c).or_insert(made).clone()
    }

    /// The height of a flat-topped capital the font has itself.
    pub fn cap(&self) -> Result<f64> {
        let cap = self.cap.get_or_init(|| {
            cap_refs(self.cover()).into_iter().find_map(|c| self.glyph(c).bounds).map(|[lo, hi]| hi.y - lo.y)
        });
        cap.ok_or_else(|| {
            let refs = CAP_REFS.map(String::from).join(" ");
            anyhow::anyhow!("the font has none of {refs} to take a cap height from")
        })
    }

    /// Every character of `text` in its order, a line break too, with where its pen stands at size 1: the first line's
    /// baseline at 0, `align` about x = 0.
    pub fn set(&self, text: &str, how: &Set) -> Vec<Letter> {
        let gap = 0.5 * (how.tracking - 1.0);
        let mut out: Vec<Letter> = Vec::with_capacity(text.len());
        for (row, line) in text.split('\n').enumerate() {
            if row > 0 {
                let at = out.last().map_or(DVec2::ZERO, |l| l.at);
                out.push(Letter { glyph: Arc::default(), at });
            }
            let (first, mut x) = (out.len(), 0.0);
            for c in line.chars() {
                let glyph = self.glyph(c);
                let step = glyph.advance * if c == ' ' { how.words } else { 1.0 } + gap;
                out.push(Letter { glyph, at: DVec2::new(x, -(row as f64) * how.leading) });
                x += step;
            }
            let width = if out.len() > first { x - gap } else { 0.0 };
            let shift = match how.align {
                Align::Left => 0.0,
                Align::Center => 0.5 * width,
                Align::Right => width,
            };
            out[first..].iter_mut().for_each(|l| l.at.x -= shift);
        }
        out
    }

    /// The box round what a string draws at size 1: x0, y0, x1, y1; `None` when it draws nothing.
    pub fn ink(&self, text: &str, how: &Set) -> Option<[f64; 4]> {
        let boxes = self.set(text, how).into_iter().filter_map(|l| l.glyph.bounds.map(|b| b.map(|p| p + l.at)));
        boxes.reduce(|[lo, hi], [a, b]| [lo.min(a), hi.max(b)]).map(|[lo, hi]| [lo.x, lo.y, hi.x, hi.y])
    }
}
