//! The vector look drawn as line art in pencil, finished in mkr (docs/design.md: mkr's looks; the look itself is
//! mkmmd.core.shotstyle's `_vector_slots` and `_sketch`, which stay the reference): what the GPU stage (sketch_gpu.rs,
//! shaders/sketch.wgsl) needs from a job's `finish` record, and the random fields numpy draws there, drawn here by the
//! same seeds and draws (nprng.rs).
//!
//! `mk render` (mkmmd.render.compose.gpu_finish) gives a pencil look job a record in the request's looks
//! (`outputs.<output>.finish.<job>`):
//!
//!   {files: [PNG path],
//!    sketch: {paper: [r, g, b], ink: [r, g, b], boil, strokes, grain, hatch, seed, dense_hatch, dense_strokes,
//!             step: the drawing the frame shows (its clip second times `fps`, modulo 2^32),
//!             turns: [[cos, sin]] numpy's float32 cosine and sine of each dense stroke's angle},
//!    lines: {outline, inner}: px at 1080,
//!    shade_level: the least `shade` byte the look's light reaches (256: none),
//!    ids: [[group, hatch]] per material id (id 0 the background: [0, 0]; hatch 1 dense, 2 bare)}
//!
//! A vector look of flat fills and lines (neither sketch nor cutout) takes the same record with `fill` for `sketch`:
//! {background, line, inner: [r, g, b], tones: as cutout.rs's record}, and per material id [group, tone] (-1: none);
//! the GPU draws `_vector_slots`' fills (flat, lit or in shadow, drawn from the textures, cel) under the same lines.
//!
//! Each stroke's wobble (two grids), pressure (one) and grain (a float32 a pixel) come from its own generator,
//! `default_rng([seed, stroke, step])` (a dense stroke's `[seed, 1000 + stroke, step]`), in that order. The grids are
//! drawn here; the grain is drawn on the GPU, each thread from the state this module finds for its run of draws.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::cutout::Round;
use crate::nprng::Rng;

/// shotstyle.SKETCH_CELL: px at 1080 between two bends of the wobble (the pressure's: four times it).
pub const CELL: f64 = 48.0;
/// 64-bit draws a thread of the grain takes (sketch.wgsl CHUNK).
pub const CHUNK: usize = 64;
/// depth_breaks' step (metres) and share of the distance.
pub const BREAK_STEP: f64 = 0.01;
pub const BREAK_REL: f64 = 0.004;

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Pencil {
    pub paper: [f64; 3],
    pub ink: [f64; 3],
    pub boil: f64,
    pub strokes: u32,
    pub grain: f64,
    pub hatch: f64,
    pub seed: u64,
    pub dense_hatch: f64,
    pub dense_strokes: u32,
    pub step: u64,
    pub turns: Vec<[f32; 2]>,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Lines {
    pub outline: f64,
    pub inner: f64,
}

/// A pencil look job mkr finishes itself (the module docstring). Every field but `files` is what its picture is made
/// from (looks_gpu.rs digests the record so).
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Finish {
    pub files: Vec<PathBuf>,
    /// A pencil's numbers, or (`fill`) the flat look's colours: one of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sketch: Option<Pencil>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<Fill>,
    pub lines: Lines,
    pub shade_level: u32,
    /// Per material id: [line group, hatch] for a pencil, [line group, tone (-1: none)] for a flat fill.
    pub ids: Vec<[i64; 2]>,
}

/// A vector look of flat fills and lines (`_vector_slots`, `_flat`): the background's and the lines' colours, and the
/// tones as the cut-out's record gives them (cutout.rs `Tone`).
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Fill {
    pub background: [f64; 3],
    pub line: [f64; 3],
    pub inner: [f64; 3],
    pub tones: Vec<crate::cutout::Tone>,
}

/// The dilations of `_vector_slots` and `_sketch` at the passes' size: the inner lines, the figure's cover they stay
/// inside, the outline, `_lit`'s opening and closing, and the page left by a dense material's lines.
pub struct Widths {
    pub inner: Round,
    pub cover: Round,
    pub outline: Round,
    pub lit: Round,
    pub dense: Round,
}

/// dilate_round's disc, none (a dilation that leaves the mask as it is) as a square of 0 and no steps.
fn disc(r: f64) -> Round {
    Round::of(r).unwrap_or(Round { square: 0, steps: 0 })
}

/// px at 1080 on the passes' short side.
pub fn px_of(w: usize, h: usize) -> f64 {
    w.min(h) as f64 / 1080.0
}

impl Widths {
    pub fn of(fin: &Finish, w: usize, h: usize) -> Widths {
        let px = px_of(w, h);
        let r = disc(crate::cutout::SCALE as f64);
        Widths { inner: disc(fin.lines.inner * px / 2.0), cover: r, outline: disc(fin.lines.outline * px / 2.0), lit: r,
                 dense: disc((1.5 * px).max(1.0)) }
    }
}

/// _smooth_noise's tables along an axis of `n` pixels for a `cell`: per pixel (its cell, float32 bits of the cell's
/// weight and of the next's, 0), as numpy makes them in float64.
pub fn axis(n: usize, cell: f64) -> Vec<[u32; 4]> {
    (0..n).map(|k| {
        let u = k as f64 / cell;
        let i = u.floor();
        let f = u - i;
        let f = f * f * (3.0 - 2.0 * f);
        [i as u32, ((1.0 - f) as f32).to_bits(), (f as f32).to_bits(), 0]
    }).collect()
}

/// _smooth_noise's grid for `h` x `w` pixels and a cell (at least a pixel): (rows, columns).
pub fn grid_shape(w: usize, h: usize, cell: f64) -> (usize, usize) {
    let cell = cell.max(1.0);
    ((h as f64 / cell) as usize + 2, (w as f64 / cell) as usize + 2)
}

/// A generator's state and increment as the shader's four words each, least significant first.
pub fn words(v: u128) -> [u32; 4] {
    [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32]
}

/// The states before each run of CHUNK draws of `n` floats (two a 64-bit draw), from `rng` as it stands.
pub fn chunk_states(rng: &Rng, n: usize) -> Vec<[u32; 4]> {
    let (state, inc) = rng.pcg();
    let (mut a, mut c) = (1u128, 0u128);
    for _ in 0..CHUNK {
        a = a.wrapping_mul(crate::nprng::PCG_MULT);
        c = c.wrapping_mul(crate::nprng::PCG_MULT).wrapping_add(inc);
    }
    let runs = n.div_ceil(2).div_ceil(CHUNK);
    let mut s = state;
    (0..runs).map(|_| {
        let w = words(s);
        s = s.wrapping_mul(a).wrapping_add(c);
        w
    }).collect()
}

/// One stroke's random fields: its wobble's grids (dy, dx), its pressure's (none for a dense stroke), the state of
/// each run of its grain's draws (none without grain), and the generator's increment.
pub struct Fields {
    pub dy: Vec<f32>,
    pub dx: Vec<f32>,
    pub pressure: Vec<f32>,
    pub grain: Vec<[u32; 4]>,
    pub inc: [u32; 4],
}

/// The random fields of stroke `s` of the sketch (`dense`: of its dense strokes) for passes of `w` x `h`.
pub fn fields(p: &Pencil, s: u32, dense: bool, w: usize, h: usize) -> Fields {
    let px = px_of(w, h);
    let mut rng = Rng::new(&[p.seed, if dense { 1000 + s as u64 } else { s as u64 }, p.step]);
    let (gh, gw) = grid_shape(w, h, CELL * px);
    let dy = rng.grid(gh, gw);
    let dx = rng.grid(gh, gw);
    let pressure = if dense {
        Vec::new()
    } else {
        let (ph, pw) = grid_shape(w, h, 4.0 * CELL * px);
        rng.grid(ph, pw)
    };
    let grain = if p.grain > 0.0 { chunk_states(&rng, w * h) } else { Vec::new() };
    Fields { dy, dx, pressure, grain, inc: words(rng.pcg().1) }
}

/// A float64 as two float32 (hi, lo) whose sum is it to some 48 bits.
pub fn split(v: f64) -> [f32; 2] {
    let hi = v as f32;
    [hi, (v - hi as f64) as f32]
}

#[cfg(test)]
mod tests {
    use super::*;

    // _smooth_noise's tables and grid shape for 3840 x 2160 passes (numpy 2.5)
    #[test]
    fn noise_tables_as_numpy() {
        assert_eq!(grid_shape(2160, 3840, 96.0), (42, 24));
        assert_eq!(grid_shape(2160, 3840, 384.0), (12, 7));
        let t = axis(200, 96.0);
        // u = 150 / 96: f = 0.5625 -> 0.5625^2 (3 - 1.125)
        assert_eq!(t[150][0], 1);
        assert_eq!(f32::from_bits(t[150][2]), 0.59326171875);
        assert_eq!(f32::from_bits(t[150][1]), 0.40673828125);
        assert_eq!(t[96], [1, 1.0f32.to_bits(), 0, 0]);
    }

    // the grain's runs start where numpy's stream is: the n-th run's state is the generator's after n * CHUNK draws;
    // its floats are numpy's (default_rng([1, 0, 7]), uniform(-1, 1, (3, 4)), then random(5, dtype=float32))
    #[test]
    fn grain_runs_start_on_the_stream() {
        let mut rng = Rng::new(&[1, 0, 7]);
        rng.grid(3, 4);
        let mut r = Rng::new(&[1, 0, 7]);
        r.grid(3, 4);
        let v: Vec<f32> = (0..5).map(|_| r.next_f32()).collect();
        assert_eq!(v, vec![0.06529402732849121f32, 0.05419236421585083, 0.9095402956008911, 0.5787441730499268,
                           0.08561867475509644]);
        let runs = chunk_states(&rng, 2 * CHUNK * 3 + 1);
        assert_eq!(runs.len(), 4);
        for (k, w) in runs.iter().enumerate() {
            let mut r = Rng::new(&[1, 0, 7]);
            r.grid(3, 4);
            for _ in 0..k * CHUNK {
                r.next_u64();
            }
            assert_eq!(*w, words(r.pcg().0));
        }
    }
}
