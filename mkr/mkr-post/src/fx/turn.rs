//! turn: one look's lines turning into another look (mkmmd.core.turn; mkmmd.gpufx.turn gives this frame's clock, the
//! wake sources in px and the sweeps' directions). The picture as it reaches the op is the first look (a [[medium]]
//! window's: the pencil), `other` the same frame in the shot's own look. Each pixel's wake time is the first time a
//! source reaches it; the picture's dark, unsaturated pixels woken by the clock are the woken lines, each grown thick
//! by its age (its source's `swell`, and towards the close its `fill` eased by `ease`), and seed a weighted jump flood (each pixel's
//! farthest-reaching thickened line); a pixel lies inside the other look where a thickened line covers it, ragged by a
//! noise that changes on the steps; a woken line takes the other look's colour, inside shows the other look, and a
//! graphite edge broken by the paper's grain is drawn outside the front (shaders/fx_turn.wgsl). With `strokes`, a wide
//! gap of page is coloured in by back-and-forth strokes of the other look's colour as its source's `colour` seconds
//! pass; `regions` (an object's face, by its homography) show the other look whole. Nothing is carried from frame to
//! frame.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_turn.wgsl");
/// The most wake sources, and directions over all sweeps.
const SOURCES: usize = 32;
const ANGLES: usize = 4096;

/// A wake source in px of this frame: its point, its start (seconds of the turn's clock), its speed (px a second),
/// its reach (px), half its spread (radians; pi or more: every way), its sweep's directions in `angles`, and how the
/// lines it wakes grow thick: `swell` px a second, `fill` px by the close; `colour`: seconds from a pixel's wake to its
/// wide gap coloured in by strokes (0: none).
#[derive(Debug, Clone, Deserialize)]
pub struct Source {
    pub x: f32,
    pub y: f32,
    pub t: f32,
    pub speed: f32,
    pub reach: f32,
    pub spread: f32,
    pub first: u32,
    pub count: u32,
    pub swell: f32,
    pub fill: f32,
    #[serde(default)]
    pub colour: f32,
}

/// The colouring-in (px): between two strokes' middles, a stroke's length, the half width of a gap of page from which
/// strokes colour it, and how much of the page's grain shows in a stroke (0 .. 1).
#[derive(Debug, Clone, Deserialize)]
pub struct Strokes {
    pub pitch: f32,
    pub length: f32,
    pub far: f32,
    pub grain: f32,
}

/// A region always the other look: the 3 x 3 (row-major) taking a pixel's centre to its face's (u, v) in 0 .. 1, and
/// how many px past its edges it reaches.
#[derive(Debug, Clone, Deserialize)]
pub struct Region {
    pub map: [f32; 9],
    pub grow: f32,
}

/// The front's drawn edge: its colour, width (px), how much the paper's grain breaks it (0 .. 1), how far its line
/// wanders (px).
#[derive(Debug, Clone, Deserialize)]
pub struct Edge {
    pub color: [f32; 3],
    pub width: f32,
    pub grain: f32,
    pub rag: f32,
}

/// The other look's frame (`other`), the strength (`mix`), the turn's clock on this frame (seconds), `closed`: the
/// whole frame the other look; the step rate, the ink's luma range (all line .. none), the clock at the close (`fin`,
/// none without one) and how late a line's thickness by it comes (`ease`, a power of the share of its time to the
/// close), the sources and the sweeps' directions (radians), this frame's step (the rag's noise) and the seed.
#[derive(Debug, Clone, Deserialize)]
pub struct Turn {
    pub other: String,
    pub mix: f32,
    pub clock: f32,
    pub closed: bool,
    pub rate: f32,
    pub ink: [f32; 2],
    #[serde(default)]
    pub fin: Option<f32>,
    #[serde(default = "one")]
    pub ease: f32,
    pub sources: Vec<Source>,
    #[serde(default)]
    pub angles: Vec<f32>,
    pub step: u32,
    pub seed: u32,
    pub edge: Edge,
    /// With a close: each gap of page closes by its own size, toward its middle line (thin slivers last), its half
    /// width looked for as far as `cap` px.
    #[serde(default)]
    pub slivers: bool,
    #[serde(default)]
    pub cap: f32,
    #[serde(default)]
    pub strokes: Option<Strokes>,
    #[serde(default)]
    pub regions: Vec<Region>,
}

fn one() -> f32 {
    1.0
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    step: u32,
    nsrc: u32,
    clock: f32,
    ease: f32,
    fin: f32,
    rate: f32,
    ink_lo: f32,
    ink_hi: f32,
    mix: f32,
    closed: u32,
    width: f32,
    grain: f32,
    rag: f32,
    seed: u32,
    tick: u32,
    flags: u32,
    cap: f32,
    nreg: u32,
    color: [f32; 4],
    stroke: [f32; 4],
}

impl Effect for Turn {
    fn inputs(&self) -> Vec<Input> {
        vec![Input::Png(self.other.clone(), Kind::Picture)]
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.sources.is_empty() || self.sources.len() > SOURCES || self.angles.len() > ANGLES {
            bail!("turn: {} wake sources (1 to {SOURCES}) and {} directions (at most {ANGLES})", self.sources.len(),
                  self.angles.len());
        }
        if let Some(s) = self.sources.iter().find(|s| s.first as usize + s.count as usize > self.angles.len()) {
            bail!("turn: a sweep reads directions {} .. {} of {}", s.first, s.first + s.count, self.angles.len());
        }
        if !(self.ink[1] > self.ink[0]) || !(self.rate > 0.0) {
            bail!("turn: ink {:?} (dark below light) and rate {} (above 0)", self.ink, self.rate);
        }
        if let Some(s) = &self.strokes {
            if !(s.pitch >= 1.0 && s.length >= 1.0 && s.far >= 0.0) {
                bail!("turn: strokes {} px apart (1 or more), {} px long (1 or more), from gaps {} px (0 or more)",
                      s.pitch, s.length, s.far);
            }
        }
        if self.regions.len() > SOURCES {
            bail!("turn: {} regions (at most {SOURCES})", self.regions.len());
        }
        let (w, h) = (cx.w, cx.h);
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let other = cx.upload(&self.inputs()[0], &inputs[0]);
        let e = &self.edge;
        let flags = (self.slivers && self.fin.is_some()) as u32 | if self.strokes.is_some() { 4 } else { 0 };
        let (stroke, cap) = match &self.strokes {
            Some(s) => ([s.pitch, s.length, s.far, s.grain.clamp(0.0, 1.0)], self.cap.max(s.far + 1.0)),
            None => ([0.0; 4], self.cap),
        };
        let base = Params {
            w, h, step: 0, nsrc: self.sources.len() as u32, clock: self.clock, ease: self.ease.max(0.01),
            fin: self.fin.unwrap_or(1.0e9), flags, cap: cap.max(1.0), nreg: self.regions.len() as u32,
            rate: self.rate, ink_lo: self.ink[0], ink_hi: self.ink[1], mix: self.mix.clamp(0.0, 1.0),
            closed: self.closed as u32, width: e.width.max(0.0), grain: e.grain.clamp(0.0, 1.0), rag: e.rag.max(0.0),
            seed: self.seed, tick: self.step, color: [e.color[0], e.color[1], e.color[2], 0.0], stroke,
        };
        let u = cx.uniform(&base);
        if self.closed {
            let k = cx.kernel("fx_turn", SRC, "lay");
            let nf = cx.table("turn.none", &[0f32; 4]);
            cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &other), (4, &lut), (9, &nf), (10, &nf), (14, &nf)],
                    cx.tiles());
            return Ok(Drawn::Dst);
        }
        let mut table: Vec<[f32; 4]> = Vec::with_capacity(3 * self.sources.len());
        for s in &self.sources {
            table.push([s.x, s.y, s.t, s.speed.max(1e-3)]);
            table.push([s.reach, s.spread, f32::from_bits(s.first), f32::from_bits(s.count)]);
            table.push([s.swell.max(0.0), s.fill.max(0.0), s.colour.max(0.0), 0.0]);
        }
        let sources = cx.table("turn.sources", &table);
        let mut rows: Vec<[f32; 4]> = Vec::with_capacity(3 * self.regions.len().max(1));
        for r in &self.regions {
            let m = &r.map;
            rows.push([m[0], m[1], m[2], r.grow.max(0.0)]);
            rows.push([m[3], m[4], m[5], 0.0]);
            rows.push([m[6], m[7], m[8], 0.0]);
        }
        if rows.is_empty() {
            rows.push([0.0; 4]);
        }
        let regions = cx.table("turn.regions", &rows);
        let angles = if self.angles.is_empty() { cx.table("turn.angles", &[0f32]) }
                     else { cx.table("turn.angles", &self.angles) };
        let n = w as u64 * h as u64;
        let wake = cx.scratch("turn.wake", n * 8);
        let margin = cx.scratch("turn.margin", n * 4);
        let thick = cx.scratch("turn.thick", n * 4);
        let seeds = [cx.scratch_at("turn.seed", 0, n * 4), cx.scratch_at("turn.seed", 1, n * 4)];
        let plain = [cx.scratch_at("turn.plain", 0, n * 4), cx.scratch_at("turn.plain", 1, n * 4)];
        let near = cx.scratch("turn.near", n * 4);
        let paint = cx.scratch("turn.paint", n * 4);
        let tiles = cx.tiles();
        let k = cx.kernel("fx_turn", SRC, "wake_time");
        cx.pass(&k, &[(0, &u), (7, &sources), (8, &angles), (9, &wake)], tiles);
        let seed = cx.kernel("fx_turn", SRC, "seed");
        let flood = cx.kernel("fx_turn", SRC, "flood");
        let floods = |cx: &mut Ctx, pair: &[wgpu::Buffer; 2], flags: u32| -> usize {
            cx.pass(&seed, &[(0, &u), (1, &src), (5, &pair[0]), (7, &sources), (9, &wake), (11, &thick)], tiles);
            let mut step = w.max(h).next_power_of_two() / 2;
            let mut at = 0;
            while step >= 1 {
                let us = cx.uniform(&Params { step, flags, ..base });
                cx.pass(&flood, &[(0, &us), (5, &pair[at]), (6, &pair[1 - at]), (11, &thick)], tiles);
                at = 1 - at;
                step /= 2;
            }
            at
        };
        let at = floods(cx, &seeds, base.flags);
        let pat = if base.flags & 5 != 0 {                  // slivers, strokes: the nearest line pixel and its distance
            let pat = floods(cx, &plain, base.flags | 2);
            let k = cx.kernel("fx_turn", SRC, "distance");
            cx.pass(&k, &[(0, &u), (12, &near), (13, &plain[pat])], tiles);
            pat
        } else {
            0
        };
        let k = cx.kernel("fx_turn", SRC, "inside");
        cx.pass(&k, &[(0, &u), (3, &other), (4, &lut), (5, &seeds[at]), (7, &sources), (9, &wake), (10, &margin),
                      (11, &thick), (12, &near), (13, &plain[pat]), (14, &paint), (15, &regions)], tiles);
        let k = cx.kernel("fx_turn", SRC, "lay");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &other), (4, &lut), (9, &wake), (10, &margin), (14, &paint)],
                tiles);
        Ok(Drawn::Dst)
    }
}
