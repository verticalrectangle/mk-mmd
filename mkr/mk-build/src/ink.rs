//! Ink: handwriting as a ribbon mesh in which every vertex knows when the nib passed it (docs/design.md: Text, Ink).
//!
//! A stroke is one pen-down polyline: points in page millimetres (from the top-left corner as read: x right, y down) and the
//! clip time (seconds, never decreasing) at which the nib is on each point. [`ribbon`] turns all strokes into one mesh in
//! the page's surface frame (x right, y up, z out of the paper): per stroke a strip of quads of one width riding the
//! polyline, `lift` above the paper, with a square cap half a width long at both ends, and the write time of the
//! cross-section as the value `tw` of its two vertices. A shader that shows a fragment once the scene clock has passed its
//! `tw` shows the ink exactly behind the nib: attributes interpolate along every quad, so the front moves smoothly between
//! points and between frames, and a nib that crosses 3-10 mm per frame still leaves legible letters.
//!
//! The strokes of a project come from its own reference data (`strokes` file: the writing schedule) or, coarsely, from a pen
//! track's `down` runs ([`from_track`]). Counts and indices grade A, positions within 1e-9 of the Python.

use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g};
use serde_json::Value;
use std::path::Path;

/// Ribbon width (m): a fine fountain-pen nib.
pub const WIDTH: f64 = 0.00042;
/// Metres above the surface (no z-fighting with the paper).
pub const LIFT: f64 = 0.00018;
/// The longest miter at a bend, in half widths: sharper bends get thinner, never spiky.
pub const MITER: f64 = 2.0;
/// A one-point stroke is a segment this many widths long (+ the caps: a dot),
const DOT: f64 = 0.1;
/// written in this many seconds.
const DOT_S: f64 = 1e-3;
/// Points closer than this many widths to their predecessor are one point.
const TOL: f64 = 0.002;

/// One pen-down polyline: clip seconds and page millimetres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stroke {
    pub t: Vec<f64>,
    pub p: Vec<DVec2>,
}

/// The ink as a mesh.
#[derive(Clone, Debug, Default)]
pub struct Ribbon {
    /// metres in the surface frame (x right, y up, z out); two per cross-section, left then right of the writing's way
    pub verts: Vec<DVec3>,
    /// counter-clockwise seen from +z
    pub faces: Vec<[u32; 4]>,
    /// seconds: when the nib is on the vertex's cross-section
    pub tw: Vec<f64>,
    pub strokes: usize,
    /// polyline points kept (repeated points merged, dots given a second one)
    pub points: usize,
}

// ------------------------------------------------------------------------------------------------------- strokes
/// The strokes of a document `{"unit": "mm", "strokes": [{"t": [...], "p": [[x, y], ...]}, ...]}`; `at` names it in
/// messages. `unit` may be left out (millimetres); strokes keep their order, the rest is checked: one [x, y] per time,
/// finite numbers, times that do not decrease.
pub fn parse(doc: &Value, at: &str) -> Result<Vec<Stroke>> {
    let Some(list) = doc.get("strokes").and_then(Value::as_array) else {
        bail!("{at}: needs a `strokes` list ({{\"unit\": \"mm\", \"strokes\": [{{\"t\": [...], \"p\": [[x, y], ...]}}]}})");
    };
    if let Some(unit) = doc.get("unit").filter(|u| u.as_str() != Some("mm")) {
        bail!("{at}: unit {}: strokes are in page millimetres (\"unit\": \"mm\")", unit.repr());
    }
    let mut out = Vec::with_capacity(list.len());
    for (k, s) in list.iter().enumerate() {
        let (Some(t), Some(p)) = (s.get("t"), s.get("p")) else {
            bail!("{at}: stroke {k}: needs `t` (times) and `p` (points)");
        };
        let words = || anyhow!("{at}: stroke {k}: `t` and `p` must be numbers");
        let t: Vec<f64> =
            t.as_array().and_then(|t| t.iter().map(Value::as_f64).collect::<Option<_>>()).ok_or_else(words)?;
        let rows = p.as_array().ok_or_else(words)?;
        if t.is_empty() {
            bail!("{at}: stroke {k}: needs at least one time and point");
        }
        let widths: Vec<usize> = rows.iter().map(|r| r.as_array().map_or(0, Vec::len)).collect();
        if widths.windows(2).any(|w| w[0] != w[1]) {
            return Err(words()); // points of different lengths
        }
        if rows.len() != t.len() || widths.iter().any(|w| *w != 2) {
            let shape = match widths.first() {
                Some(w) if *w > 0 => format!("[{}, {w}]", rows.len()),
                _ => format!("[{}]", rows.len()),
            };
            bail!("{at}: stroke {k}: {} times but `p` has shape {shape}: one [x, y] per time", t.len());
        }
        let p = rows
            .iter()
            .map(|r| Some(DVec2::new(r[0].as_f64()?, r[1].as_f64()?)))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(words)?;
        if !(t.iter().all(|t| t.is_finite()) && p.iter().all(|p| p.is_finite())) {
            bail!("{at}: stroke {k}: times and points must be finite numbers");
        }
        if t.windows(2).any(|w| w[1] < w[0]) {
            bail!("{at}: stroke {k}: times must not decrease along a stroke");
        }
        out.push(Stroke { t, p });
    }
    if out.is_empty() {
        bail!("{at}: no strokes");
    }
    Ok(out)
}

/// The size in millimetres of the page the strokes were made for (`"page": [w, h]`), or `None` when not given.
pub fn page_size(doc: &Value, at: &str) -> Result<Option<[f64; 2]>> {
    let Some(page) = doc.get("page").filter(|p| !p.is_null()) else { return Ok(None) };
    let size = match page.as_array().map(Vec::as_slice) {
        Some([w, h]) => w.as_f64().zip(h.as_f64()),
        _ => None,
    };
    match size {
        None => bail!("{at}: `page` must be [width, height] in millimetres"),
        Some((w, h)) if w > 0.0 && h > 0.0 => Ok(Some([w, h])),
        Some(_) => bail!("{at}: `page` must be positive [width, height] in millimetres"),
    }
}

/// The strokes of a file, and its page's size in millimetres.
pub fn load(path: &Path) -> Result<(Vec<Stroke>, Option<[f64; 2]>)> {
    let at = path.display().to_string();
    let text = mk_base::reads::read(path).map_err(|e| anyhow!("{at}: {e}"))?;
    let doc: Value = serde_json::from_slice(&text).map_err(|e| anyhow!("{at}: not valid JSON ({e})"))?;
    Ok((parse(&doc, &at)?, page_size(&doc, &at)?))
}

/// Coarse strokes from a pen track sampled once per frame: one stroke per run of samples with `down` set, through the nib
/// positions `p` (page millimetres) at the times `t`. Letters will not be legible.
pub fn from_track(t: &[f64], p: &[DVec2], down: &[bool]) -> Result<Vec<Stroke>> {
    if p.len() != t.len() || down.len() != t.len() {
        bail!(
            "a pen track needs one time, [x, y] and down flag per sample (got {} times, positions [{}, 2], {} flags)",
            t.len(),
            p.len(),
            down.len()
        );
    }
    if t.windows(2).any(|w| w[1] <= w[0]) {
        bail!("a pen track's times must increase");
    }
    let mut at = 0;
    let mut out = Vec::new();
    for run in down.chunk_by(|a, b| a == b) {
        if run[0] {
            out.push(Stroke { t: t[at..at + run.len()].to_vec(), p: p[at..at + run.len()].to_vec() });
        }
        at += run.len();
    }
    Ok(out)
}

/// The part of the ink written between `t0` and `t1` (clip seconds; `None` = unbounded): strokes outside are dropped, a
/// stroke that crosses a bound is cut exactly there (the cut point interpolated between its neighbours).
pub fn window(strokes: &[Stroke], t0: Option<f64>, t1: Option<f64>) -> Result<Vec<Stroke>> {
    let (t0, t1) = (t0.unwrap_or(f64::NEG_INFINITY), t1.unwrap_or(f64::INFINITY));
    if t1 < t0 {
        bail!("the ink window ends ({} s) before it starts ({} s)", g(t1), g(t0));
    }
    let mut out = Vec::new();
    for s in strokes {
        let n = s.t.len();
        if s.t[n - 1] < t0 || s.t[0] > t1 {
            continue;
        }
        let (lo, hi) = (np::searchsorted(&s.t, t0), np::searchsorted_right(&s.t, t1));
        let between = |i: usize, t: f64| s.p[i - 1] + (t - s.t[i - 1]) / (s.t[i] - s.t[i - 1]) * (s.p[i] - s.p[i - 1]);
        let mut cut = Stroke::default();
        // started before t0: begin exactly at t0
        if lo > 0 && (lo >= hi || s.t[lo] > t0) {
            cut.t.push(t0);
            cut.p.push(between(lo, t0));
        }
        cut.t.extend_from_slice(&s.t[lo.min(hi)..hi]);
        cut.p.extend_from_slice(&s.p[lo.min(hi)..hi]);
        // runs past t1: end exactly at t1
        if hi < n && cut.t.last().is_some_and(|t| *t < t1) {
            cut.t.push(t1);
            cut.p.push(between(hi, t1));
        }
        if !cut.t.is_empty() {
            out.push(cut);
        }
    }
    Ok(out)
}

/// Page millimetres where the nib is at time `t` (the end of the ink being written), or `None` between strokes.
pub fn front(strokes: &[Stroke], t: f64) -> Option<DVec2> {
    let s = strokes.iter().find(|s| s.t[0] <= t && t <= s.t[s.t.len() - 1])?;
    let i = np::searchsorted_right(&s.t, t);
    if i == s.t.len() {
        return s.p.last().copied();
    }
    Some((s.p[i] - s.p[i - 1]) / (s.t[i] - s.t[i - 1]) * (t - s.t[i - 1]) + s.p[i - 1])
}

/// Total length of the ink, millimetres.
pub fn length_mm(strokes: &[Stroke]) -> f64 {
    strokes.iter().map(|s| np::sum(&s.p.windows(2).map(|w| (w[1] - w[0]).length()).collect::<Vec<_>>())).sum()
}

// -------------------------------------------------------------------------------------------------------- frames
/// Page millimetres (from the top-left corner as read, y down) as metres in a surface's frame (origin at the middle of the
/// panel, x right, y up); `size` is the panel's in metres.
#[inline]
pub fn to_surface(p: DVec2, size: [f64; 2]) -> DVec2 {
    DVec2::new(p.x * 1e-3 - 0.5 * size[0], 0.5 * size[1] - p.y * 1e-3)
}

/// The inverse of [`to_surface`].
#[inline]
pub fn to_page(p: DVec2, size: [f64; 2]) -> DVec2 {
    DVec2::new((p.x + 0.5 * size[0]) * 1e3, (0.5 * size[1] - p.y) * 1e3)
}

// -------------------------------------------------------------------------------------------------------- ribbon
/// How a ribbon is made (metres; the miter in half widths).
#[derive(Clone, Copy, Debug)]
pub struct Nib {
    pub width: f64,
    pub lift: f64,
    pub miter: f64,
}

impl Default for Nib {
    fn default() -> Self {
        Nib { width: WIDTH, lift: LIFT, miter: MITER }
    }
}

/// All strokes as one ribbon mesh in the surface frame; `size` (m) is that of the panel the page millimetres map onto.
/// Repeated points merge (a pen resting in place), a one-point stroke becomes a dot, the strip is offset by half a width
/// along the bisector normal at every point, lengthened at bends so it keeps its width (up to `miter` half widths), and each
/// end gets a cap half a width long. Vertices alternate left, right of the direction of writing; both of a cross-section
/// carry its time.
pub fn ribbon(strokes: &[Stroke], size: [f64; 2], nib: Nib) -> Result<Ribbon> {
    let Nib { width, lift, miter } = nib;
    let mut out = Ribbon { strokes: strokes.len(), ..Default::default() };
    if strokes.is_empty() {
        return Ok(out);
    }
    if !(width > 0.0 && miter >= 1.0) {
        bail!("ink width must be positive and the miter at least 1");
    }
    let hw = 0.5 * width;
    let points: usize = strokes.iter().map(|s| s.t.len()).sum();
    out.verts.reserve(2 * (points + 2 * strokes.len()));
    out.tw.reserve(2 * (points + 2 * strokes.len()));
    out.faces.reserve(points + strokes.len());
    let (mut p, mut t, mut way) = (Vec::new(), Vec::new(), Vec::new());
    for s in strokes {
        p.clear();
        t.clear();
        // each point against the one before it in the page's list, kept or not
        let mut before: Option<DVec2> = None;
        for (q, at) in s.p.iter().map(|q| to_surface(*q, size)).zip(&s.t) {
            if before.is_none_or(|b| (q - b).length() > TOL * width) {
                p.push(q);
                t.push(*at);
            }
            before = Some(q);
        }
        if p.len() == 1 {
            // a dot: a second point a tenth of a width on
            p.push(p[0] + DVec2::new(DOT * width, 0.0));
            t.push(t[0] + DOT_S);
        }
        out.points += p.len();
        // the direction of writing on from each point but the last
        way.clear();
        way.extend(p.windows(2).map(|w| (w[1] - w[0]) / (w[1] - w[0]).length().max(1e-30)));
        let last = p.len() - 1;
        let row0 = (out.verts.len() / 2) as u32;
        let mut row = |at: DVec2, off: DVec2, t: f64| {
            out.verts.push((at + off).extend(lift));
            out.verts.push((at - off).extend(lift));
            out.tw.extend([t; 2]);
        };
        for i in 0..=last {
            let (into, on) = (way[i.max(1) - 1], way[i.min(last - 1)]);
            let bis = into + on;
            let long = bis.length();
            // the nib doubles back: stay square to the way in
            let (d, scale) = if long < 1e-6 {
                (into, 1.0)
            } else {
                let d = bis / long;
                (d, (1.0 / d.dot(on).max(1e-9)).min(miter))
            };
            let off = d.perp() * (hw * scale); // to the left of the direction of writing
            if i == 0 {
                row(p[0] - d * hw, off, t[0]);
            }
            row(p[i], off, t[i]);
            if i == last {
                row(p[i] + d * hw, off, t[i]);
            }
        }
        let rows = p.len() as u32 + 1;
        out.faces.extend((row0..row0 + rows).map(|r| [2 * r + 1, 2 * r + 3, 2 * r + 2, 2 * r]));
    }
    Ok(out)
}
