//! What a font file draws: outlines, advances and kerning, in em units (1.0 is the font's size, y up, the baseline at 0).
//!
//! A file is read once and kept for the life of the process ([`Font::open`]): a run uses few fonts, and every part that
//! draws with one shares it.

use anyhow::{Context, Result, anyhow, bail};
use glam::DVec2;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use ttf_parser::gpos::{PairAdjustment, PositioningSubtable};
use ttf_parser::gsub::{SingleSubstitution, SubstitutionSubtable};
use ttf_parser::opentype_layout::{ChainedContextLookup, ContextLookup, SequenceLookupRecord};
use ttf_parser::{Face, LazyArray16, OutlineBuilder, Tag};

pub use ttf_parser::GlyphId;

/// One piece of a contour, from where the last one ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seg {
    Line(DVec2),
    /// control point, end
    Quad(DVec2, DVec2),
    /// two control points, end
    Cubic(DVec2, DVec2, DVec2),
}

impl Seg {
    pub fn end(&self) -> DVec2 {
        match *self {
            Seg::Line(p) | Seg::Quad(_, p) | Seg::Cubic(_, _, p) => p,
        }
    }
}

/// A closed contour. A straight piece back to `start` is written out only where the font has it: close it yourself when
/// the last piece ends elsewhere.
#[derive(Clone, Debug, PartialEq)]
pub struct Contour {
    pub start: DVec2,
    pub segs: Vec<Seg>,
}

/// A face of a font file, at the axes it was opened with.
pub struct Font {
    face: Face<'static>,
    em: f64,
    /// what the `kern` feature of `GPOS` looks its pairs up in: each lookup's tables
    pairs: Vec<Vec<PairAdjustment<'static>>>,
    /// the lookups of `GSUB` every text goes through, in the font's order
    swaps: Vec<u16>,
}

/// An axis of a variable font.
#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    /// `wght`, `opsz`
    pub tag: String,
    pub min: f64,
    pub default: f64,
    pub max: f64,
}

type Shelf = Mutex<HashMap<(PathBuf, String), Arc<Font>>>;

/// A font as a project names it: the file or the asset, and what stands behind an `@`, the axes of a variable font
/// (`fraunces@wght=640,opsz=72`); empty when there are none.
pub fn spelled(name: &str) -> (&str, &str) {
    name.rsplit_once('@').filter(|(_, axes)| axes.contains('=')).unwrap_or((name, ""))
}

/// The file of a font with its axes behind it, as [`Font::open`] takes them.
pub fn at_axes(file: PathBuf, axes: &str) -> PathBuf {
    if axes.is_empty() {
        return file;
    }
    let mut whole = file.into_os_string();
    whole.push("@");
    whole.push(axes);
    whole.into()
}

impl Font {
    /// The font of a file (a collection's first), at the axes behind its name ([`spelled`]), read once a process.
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Font>> {
        let path = path.as_ref();
        let Some((file, axes)) = path.to_str().map(spelled).filter(|s| !s.1.is_empty()) else {
            return Font::open_at(path, &[]);
        };
        let axis = |a| -> Option<(&str, f64)> {
            let (tag, v) = str::split_once(a, '=')?;
            Some((tag.trim(), v.trim().parse().ok().filter(|v: &f64| v.is_finite())?))
        };
        let read = axes.split(',').map(|a| axis(a).ok_or_else(|| anyhow!("{file}: the axis {a:?} is not TAG=NUMBER (wght=640)")));
        Font::open_at(file, &read.collect::<Result<Vec<_>>>()?)
    }

    /// The font of a variable file at some of its axes (`[("wght", 640.0)]`), the others at their defaults.
    pub fn open_at(path: impl AsRef<Path>, axes: &[(&str, f64)]) -> Result<Arc<Font>> {
        static SHELF: OnceLock<Shelf> = OnceLock::new();
        let path = path.as_ref();
        crate::reads::note(path);
        let key = (path.to_owned(), axes.iter().map(|(t, v)| format!("{t}={v},")).collect::<String>());
        let mut shelf = SHELF.get_or_init(Shelf::default).lock().map_err(|_| anyhow!("a font could not be read before"))?;
        if let Some(f) = shelf.get(&key) {
            return Ok(f.clone());
        }
        let named = || path.display().to_string();
        let font = Arc::new(Font::of(std::fs::read(path).with_context(named)?, axes).with_context(named)?);
        shelf.insert(key, font.clone());
        Ok(font)
    }

    /// The font of a file's bytes. They are kept for the life of the process.
    pub fn of(data: Vec<u8>, axes: &[(&str, f64)]) -> Result<Font> {
        Font::of_static(Box::leak(data.into_boxed_slice()), axes)
    }

    pub(crate) fn of_static(data: &'static [u8], axes: &[(&str, f64)]) -> Result<Font> {
        let mut face = Face::parse(data, 0).map_err(|e| anyhow!("not a font: {e}"))?;
        for (tag, v) in axes {
            // the face takes a tag it does not have without a word
            let known = <&[u8; 4]>::try_from(tag.as_bytes()).ok().map(Tag::from_bytes);
            let known = known.filter(|t| face.variation_axes().into_iter().any(|a| a.tag == *t));
            if known.and_then(|t| face.set_variation(t, *v as f32)).is_none() {
                let have = face.variation_axes().into_iter().map(|a| format!("{} {} to {}", a.tag, a.min_value, a.max_value));
                let have: Vec<String> = have.collect();
                bail!("the font has no axis {tag} (have {})", if have.is_empty() { "none".into() } else { have.join(", ") });
            }
        }
        let tables = face.tables().clone();
        let lookups = |t: &ttf_parser::opentype_layout::LayoutTable<'static>, features: &[&[u8; 4]]| {
            // the features of Latin text, else those of any script
            let script = [b"latn", b"DFLT"].iter().find_map(|s| t.scripts.find(Tag::from_bytes(s)));
            let script = script.or_else(|| t.scripts.get(0));
            let language = script.and_then(|s| s.default_language.or_else(|| s.languages.get(0)));
            let of = language.into_iter().flat_map(|l| l.feature_indices.into_iter()).filter_map(|i| t.features.get(i));
            let mut at: Vec<u16> = of.filter(|f| features.iter().any(|t| f.tag == Tag::from_bytes(t))).flat_map(|f| f.lookup_indices.into_iter()).collect();
            at.sort_unstable();
            at.dedup();
            at
        };
        let mut pairs = Vec::new();
        for l in tables.gpos.iter().flat_map(|t| lookups(t, &[b"kern"]).into_iter().filter_map(|i| t.lookups.get(i))) {
            let tables = l.subtables.into_iter::<PositioningSubtable>().filter_map(|s| match s {
                PositioningSubtable::Pair(p) => Some(p),
                _ => None,
            });
            pairs.push(tables.collect());
        }
        let swaps = tables.gsub.map(|t| lookups(&t, &[b"ccmp", b"rlig", b"calt", b"clig", b"liga"])).unwrap_or_default();
        let em = face.units_per_em() as f64;
        Ok(Font { face, em, pairs, swaps })
    }

    pub fn units_per_em(&self) -> f64 {
        self.em
    }

    /// The box round every glyph the font says it has, in font units: x0, y0, x1, y1.
    pub fn bounds(&self) -> [f64; 4] {
        let b = self.face.global_bounding_box();
        [b.x_min, b.y_min, b.x_max, b.y_max].map(f64::from)
    }

    /// How far the font's lines reach above the baseline.
    pub fn ascent(&self) -> f64 {
        self.face.ascender() as f64 / self.em
    }

    /// How far they reach below it: a positive number.
    pub fn descent(&self) -> f64 {
        -self.face.descender() as f64 / self.em
    }

    /// The gap the font asks for between two lines, beside their ascent and descent.
    pub fn line_gap(&self) -> f64 {
        self.face.line_gap() as f64 / self.em
    }

    /// The axes of a variable font; empty for any other.
    pub fn axes(&self) -> Vec<Axis> {
        let axis = |a: ttf_parser::VariationAxis| Axis {
            tag: a.tag.to_string(),
            min: a.min_value as f64,
            default: a.def_value as f64,
            max: a.max_value as f64,
        };
        self.face.variation_axes().into_iter().map(axis).collect()
    }

    /// The glyph of a character; `None` when the font lacks it.
    pub fn glyph(&self, c: char) -> Option<GlyphId> {
        self.face.glyph_index(c)
    }

    /// The outline of a character: no contours for a space. `None` when the font lacks it.
    pub fn outline(&self, c: char) -> Option<Vec<Contour>> {
        self.glyph(c).map(|g| self.outline_of(g))
    }

    /// The outline of a glyph.
    pub fn outline_of(&self, g: GlyphId) -> Vec<Contour> {
        let mut b = Builder { em: self.em, out: Vec::new() };
        self.face.outline_glyph(g, &mut b);
        b.out.retain(|c| !c.segs.is_empty());
        b.out
    }

    /// How far a character moves the pen; `None` when the font lacks it.
    pub fn advance(&self, c: char) -> Option<f64> {
        self.glyph(c).map(|g| self.advance_of(g))
    }

    pub fn advance_of(&self, g: GlyphId) -> f64 {
        self.face.glyph_hor_advance(g).unwrap_or(0) as f64 / self.em
    }

    /// How much further (negative: closer) `b` stands after `a`: by the font's `GPOS` table, else its `kern` table.
    pub fn kerning(&self, a: char, b: char) -> f64 {
        match (self.glyph(a), self.glyph(b)) {
            (Some(a), Some(b)) => self.kerning_of(a, b),
            _ => 0.0,
        }
    }

    pub fn kerning_of(&self, a: GlyphId, b: GlyphId) -> f64 {
        if self.pairs.is_empty() {
            return self.kern_table(a, b);
        }
        // every lookup counts, of its tables the first that holds the pair
        let by = |p: &PairAdjustment| match p {
            PairAdjustment::Format1 { coverage, sets } => Some(sets.get(coverage.get(a)?)?.get(b)?.0.x_advance),
            PairAdjustment::Format2 { coverage, classes, matrix } => {
                coverage.get(a)?;
                Some(matrix.get((classes.0.get(a), classes.1.get(b)))?.0.x_advance)
            }
        };
        self.pairs.iter().filter_map(|l| l.iter().find_map(by)).map(|x| x as f64).sum::<f64>() / self.em
    }

    /// The kerning of the `kern` table alone: what a reader that does not know `GPOS` sets by.
    pub fn kern_table(&self, a: GlyphId, b: GlyphId) -> f64 {
        let tables = self.face.tables().kern.map(|k| k.subtables);
        let level = tables.into_iter().flatten().filter(|t| t.horizontal && !t.has_cross_stream && !t.variable);
        level.filter_map(|t| t.glyphs_kerning(a, b)).map(|k| k as f64).sum::<f64>() / self.em
    }

    /// The glyphs of a line of text: its ligatures joined (`fi`), and the forms its letters take beside each other. A
    /// character the font lacks is its glyph 0, the box.
    pub fn glyphs(&self, text: &str) -> Vec<GlyphId> {
        let mut out: Vec<GlyphId> = text.chars().map(|c| self.glyph(c).unwrap_or(GlyphId(0))).collect();
        for swap in &self.swaps {
            let mut at = 0;
            while at < out.len() {
                at = self.swapped(*swap, &mut out, at, 0).unwrap_or(at + 1);
            }
        }
        out
    }

    /// What lookup `swap` of `GSUB` makes of the glyphs from `at` on: where it goes on after them; `None`: nothing.
    fn swapped(&self, swap: u16, g: &mut Vec<GlyphId>, at: usize, depth: usize) -> Option<usize> {
        let first = *g.get(at)?;
        let lookup = self.face.tables().gsub?.lookups.get(swap)?;
        lookup.subtables.into_iter::<SubstitutionSubtable>().find_map(|s| match s {
            SubstitutionSubtable::Single(s) => {
                let i = s.coverage().get(first)?;
                g[at] = match s {
                    SingleSubstitution::Format1 { delta, .. } => GlyphId(first.0.wrapping_add_signed(delta)),
                    SingleSubstitution::Format2 { substitutes, .. } => substitutes.get(i)?,
                };
                Some(at + 1)
            }
            SubstitutionSubtable::Multiple(m) => {
                let s = m.sequences.get(m.coverage.get(first)?)?.substitutes;
                g.splice(at..=at, s);
                Some(at + s.len() as usize)
            }
            SubstitutionSubtable::Ligature(l) => {
                let after = &g[at + 1..];
                let (joined, n) = l.ligature_sets.get(l.coverage.get(first)?)?.into_iter().find_map(|l| {
                    let n = l.components.len() as usize;
                    let fits = n <= after.len() && l.components.into_iter().zip(after).all(|(c, g)| c == *g);
                    fits.then_some((l.glyph, n))
                })?;
                g.splice(at..=at + n, [joined]);
                Some(at + 1)
            }
            // forms by what stands beside: which glyphs, and the lookups to put them through
            SubstitutionSubtable::Context(_) | SubstitutionSubtable::ChainContext(_) if depth < 8 => {
                let (n, then) = beside(&s, g, at)?;
                let before = g.len();
                for r in then {
                    self.swapped(r.lookup_list_index, g, at + r.sequence_index as usize, depth + 1);
                }
                Some((at + n + g.len()).saturating_sub(before).max(at + 1))
            }
            _ => None,
        })
    }
}

/// How many glyphs from `at` on a contextual table takes where they and those round them are as it says, and the lookups
/// it puts them through.
fn beside(s: &SubstitutionSubtable<'static>, g: &[GlyphId], at: usize) -> Option<(usize, LazyArray16<'static, SequenceLookupRecord>)> {
    let first = g[at];
    // `n` glyphs after the first, and before it (the nearest first), each as `is` says
    let ahead = |from: usize, n: u16, is: &dyn Fn(u16, GlyphId) -> bool| (0..n).all(|i| g.get(from + i as usize).is_some_and(|g| is(i, *g)));
    let behind = |n: u16, is: &dyn Fn(u16, GlyphId) -> bool| (0..n).all(|i| at.checked_sub(i as usize + 1).is_some_and(|j| is(i, g[j])));
    match s {
        SubstitutionSubtable::Context(c) => match c {
            ContextLookup::Format1 { coverage, sets } => sets.get(coverage.get(first)?)?.into_iter().find_map(|r| {
                ahead(at + 1, r.input.len(), &|i, g| r.input.get(i) == Some(g.0)).then_some((r.input.len() as usize + 1, r.lookups))
            }),
            ContextLookup::Format2 { coverage, classes, sets } => {
                coverage.get(first)?;
                sets.get(classes.get(first))?.into_iter().find_map(|r| {
                    ahead(at + 1, r.input.len(), &|i, g| r.input.get(i) == Some(classes.get(g))).then_some((r.input.len() as usize + 1, r.lookups))
                })
            }
            ContextLookup::Format3 { coverage, coverages, lookups } => {
                coverage.get(first)?;
                let fits = ahead(at + 1, coverages.len(), &|i, g| coverages.get(i).is_some_and(|c| c.contains(g)));
                fits.then_some((coverages.len() as usize + 1, *lookups))
            }
        },
        SubstitutionSubtable::ChainContext(c) => match c {
            ChainedContextLookup::Format1 { coverage, sets } => sets.get(coverage.get(first)?)?.into_iter().find_map(|r| {
                let n = r.input.len() as usize + 1;
                let fits = ahead(at + 1, r.input.len(), &|i, g| r.input.get(i) == Some(g.0))
                    && ahead(at + n, r.lookahead.len(), &|i, g| r.lookahead.get(i) == Some(g.0))
                    && behind(r.backtrack.len(), &|i, g| r.backtrack.get(i) == Some(g.0));
                fits.then_some((n, r.lookups))
            }),
            ChainedContextLookup::Format2 { coverage, backtrack_classes, input_classes, lookahead_classes, sets } => {
                coverage.get(first)?;
                sets.get(input_classes.get(first))?.into_iter().find_map(|r| {
                    let n = r.input.len() as usize + 1;
                    let fits = ahead(at + 1, r.input.len(), &|i, g| r.input.get(i) == Some(input_classes.get(g)))
                        && ahead(at + n, r.lookahead.len(), &|i, g| r.lookahead.get(i) == Some(lookahead_classes.get(g)))
                        && behind(r.backtrack.len(), &|i, g| r.backtrack.get(i) == Some(backtrack_classes.get(g)));
                    fits.then_some((n, r.lookups))
                })
            }
            ChainedContextLookup::Format3 { coverage, backtrack_coverages, input_coverages, lookahead_coverages, lookups } => {
                coverage.get(first)?;
                let n = input_coverages.len() as usize + 1;
                let fits = ahead(at + 1, input_coverages.len(), &|i, g| input_coverages.get(i).is_some_and(|c| c.contains(g)))
                    && ahead(at + n, lookahead_coverages.len(), &|i, g| lookahead_coverages.get(i).is_some_and(|c| c.contains(g)))
                    && behind(backtrack_coverages.len(), &|i, g| backtrack_coverages.get(i).is_some_and(|c| c.contains(g)));
                fits.then_some((n, *lookups))
            }
        },
        _ => None,
    }
}

struct Builder {
    em: f64,
    out: Vec<Contour>,
}

impl Builder {
    fn at(&self, x: f32, y: f32) -> DVec2 {
        DVec2::new(x as f64, y as f64) / self.em
    }

    fn put(&mut self, s: Seg) {
        if let Some(c) = self.out.last_mut() {
            c.segs.push(s);
        }
    }
}

impl OutlineBuilder for Builder {
    fn move_to(&mut self, x: f32, y: f32) {
        let start = self.at(x, y);
        self.out.push(Contour { start, segs: Vec::new() });
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.put(Seg::Line(self.at(x, y)));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.put(Seg::Quad(self.at(x1, y1), self.at(x, y)));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.put(Seg::Cubic(self.at(x1, y1), self.at(x2, y2), self.at(x, y)));
    }

    fn close(&mut self) {}
}
