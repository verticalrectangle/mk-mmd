//! A picture made of coats laid on a page, one over the next (docs/design.md: Shots: Looks): what a look's picture is
//! when it is not lit. A coat says what it covers (a drawing's surfaces or its lines, the coverage of a pass, a colour
//! picked out of one), what colour it is there, and how it lies: solid, or as wax on the tooth of the paper, pressed along
//! a line or in strokes back and forth. The crayon and the silhouette are lists of such coats (mk-film's
//! render/looks.rs), and have no code here. sheet_gpu.rs and shaders/sheet.wgsl draw them.
//!
//! A drawing's coats (`On::Surfaces`, `On::Lines`) come first: they are laid at the size of its passes, twice the
//! frame's, and boxed down to it; a pass's coats are laid on the frame.
//!
//! The random fields are numpy's, drawn by the same seeds in the same order as crayon and
//! shotstyle drew them: a line's by `default_rng([seed, stroke, step])` (its wander down, its wander across,
//! its broken edge, the drift of its pressure), a filling's part by part by `default_rng([seed, group, step, 3])` (how it
//! leans, its strokes' wander, the drift). A field is as large as what it is drawn on: the box round the drawing, or
//! round the part.

use std::path::PathBuf;

use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cutout::Tone;
use crate::nprng::Rng;
use crate::sketch::Lines;

/// px at 1080 between two bends of a hand's wander.
pub const WANDER_CELL: f64 = crate::sketch::CELL;
/// The paper's tooth: (cell down, cell across px at 1080, weight) of its fields, and its spread about its middle.
const TOOTH: [(f64, f64, f64); 3] = [(1.3, 1.3, 0.55), (1.6, 11.0, 0.3), (6.0, 6.0, 0.15)];
const TOOTH_SPREAD: f32 = 0.2;
const TOOTH_STREAM: u64 = 7007;

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Finish {
    pub files: Vec<PathBuf>,
    /// The page's colour, and the lights on it.
    pub page: [f64; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub glows: Vec<Glow>,
    /// What the surfaces' and the lines' coats read of the id, depth, shade and texture passes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drawing: Option<Drawing>,
    pub coats: Vec<Coat>,
}

/// The page moved toward `color` by `share` at `at`, less by a gaussian of `size` away from it (shares of the frame's
/// width and height, from its top left corner).
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Glow {
    pub color: [f64; 3],
    pub at: [f64; 2],
    pub size: [f64; 2],
    pub share: f64,
}

/// The surfaces and the lines of a look's passes at twice the frame's size (sketch.rs), and the hand that draws them.
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Drawing {
    pub lines: Lines,
    pub shade_level: u32,
    /// Per material id: its line group and its tone (-1: none).
    pub ids: Vec<[i64; 2]>,
    pub tones: Vec<Tone>,
    /// What the lines are drawn in: the first where no surface is near, else the one `ink_of` gives the nearest one's id.
    pub inks: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ink_of: Vec<u32>,
    pub seed: u64,
    /// How often it was drawn again before.
    pub step: u64,
    /// px at 1080 its lines wander by.
    pub boil: f64,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Coat {
    pub on: On,
    pub paint: Paint,
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub share: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wax: Option<Wax>,
    /// Laid in what the figures' coats before it left of the page, and no further.
    #[serde(default, skip_serializing_if = "is_false")]
    pub gap: bool,
    /// Part of the figure: what a `gap` leaves out and `Paint::Reversed` turns on.
    #[serde(default, skip_serializing_if = "is_false")]
    pub figure: bool,
}

#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum On {
    /// The drawing's surfaces, but for its lines.
    Surfaces,
    /// Its outline and inner lines, drawn by hand for the `stroke`th time, and what the light does not reach hatched
    /// `hatch` px apart (0: not).
    Lines { stroke: u64, hatch: f64 },
    /// A pass's `channel` less its channel `less`, `full` of it covering a pixel whole.
    Pass {
        pass: Pass,
        channel: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        less: Option<u32>,
        #[serde(default = "one", skip_serializing_if = "is_one")]
        full: f64,
    },
    /// How far a pass's colour lies from `from` toward `to` where it covers, shares under `floor` none of it, grown by
    /// `grow` px of a frame 1080 wide.
    Key {
        pass: Pass,
        from: [f64; 3],
        to: [f64; 3],
        floor: f64,
        grow: f64,
        #[serde(default = "one", skip_serializing_if = "is_one")]
        full: f64,
    },
}

/// A picture of the frame's size a job draws for its look (looks.rs).
#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Pass {
    Flat,
    Soft,
    Type,
    /// The objects knocked out of the figure, and the type on the screen that is.
    Knock,
}

#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Paint {
    /// The surface's tone (its fill: cutout.rs `Tone`).
    Tones,
    /// The drawing's `inks`.
    Inks,
    /// The pass's own colour.
    Own,
    Rgb([f64; 3]),
    /// One colour on the figure, another off it.
    Reversed { on: [f64; 3], off: [f64; 3] },
}

/// Wax laid on the tooth of the paper: the tops of its grain take it first, more of them the harder it is pressed. It is
/// pressed `pressure` hard, times what is left after the drift (`drift[0]` and as much as `drift[1]` either way) and the
/// form (`body[0]`, and `body[1]` more where the form is 1).
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Wax {
    pub form: Form,
    pub pressure: f64,
    /// How much of the paper shows through at the tooth (0: solid).
    pub tooth: f64,
    /// How gradually the grain takes it.
    pub soft: f64,
    pub drift: [f64; 2],
    /// px at 1080 between two bends of the drift.
    pub drift_cell: f64,
    pub body: [f64; 2],
}

#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Form {
    /// A line's: its middle, `gain` times a box of `blur` line widths each way over it (at most 1); its edge where that box
    /// and `rough` times a noise of `cell` px passes from `edge[0]` to `edge[1]`.
    Ridge { blur: f64, gain: f64, rough: f64, cell: f64, edge: [f64; 2] },
    /// Strokes back and forth `pitch` px apart, a stroke where it passes from `edge[0]` to `edge[1]` of the way to its
    /// middle, wandering by `wander` of the pitch over `cell` px, each part leaning its own way from `lean[0]` to
    /// `lean[0] + lean[1]` degrees.
    Strokes { pitch: f64, edge: [f64; 2], wander: f64, cell: f64, lean: [f64; 2] },
}

fn one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

fn is_false(v: &bool) -> bool {
    !*v
}

impl On {
    /// Laid at the size of the drawing's passes, before they are boxed down.
    pub fn drawn(&self) -> bool {
        matches!(self, On::Surfaces | On::Lines { .. })
    }
}

impl Finish {
    /// What a coat cannot be laid without.
    pub fn check(&self) -> Result<()> {
        let mut frame = false;
        for (i, c) in self.coats.iter().enumerate() {
            let drawn = c.on.drawn();
            if drawn && self.drawing.is_none() {
                bail!("coat {i} is laid on a drawing, and there is none");
            }
            if drawn && frame {
                bail!("coat {i} of the drawing comes after one of the frame");
            }
            frame |= !drawn;
            let fits = match c.paint {
                Paint::Tones => c.on == On::Surfaces,
                Paint::Inks => matches!(c.on, On::Lines { .. }),
                Paint::Own => matches!(c.on, On::Pass { .. }),
                Paint::Rgb(_) => true,
                Paint::Reversed { .. } => !drawn,
            };
            if !fits {
                bail!("coat {i}: {:?} has no {:?}", c.on, c.paint);
            }
            match (&c.wax, c.on) {
                (None, _) => {}
                (Some(Wax { form: Form::Ridge { .. }, .. }), On::Lines { .. }) => {}
                (Some(Wax { form: Form::Strokes { .. }, .. }), On::Surfaces) => {}
                (Some(w), on) => bail!("coat {i}: {:?} is not a form of {on:?}", w.form),
            }
        }
        Ok(())
    }
}

/// How the weights of a field's cells are worked out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weights {
    /// In float64, then float32 (shotstyle._smooth_noise).
    Double,
    /// In float32 (crayon.noise).
    Single,
}

/// A field's tables for a cell: per pixel along either axis its cell and the weights of that and the next (float32 bits).
pub fn ramp(n: usize, cell: f64, weights: Weights) -> Vec<[u32; 4]> {
    let cell = cell.max(1.0);
    match weights {
        Weights::Double => crate::sketch::axis(n, cell),
        Weights::Single => (0..n)
            .map(|k| {
                let u = k as f64 / cell;
                let i = u.floor();
                let f = (u - i) as f32;
                let f = f * f * (3.0 - 2.0 * f);
                [i as u32, (1.0 - f).to_bits(), f.to_bits(), 0]
            })
            .collect(),
    }
}

/// A field's cells along `n` pixels, for every n up to `most`.
pub fn cells(most: usize, cell: f64) -> Vec<u32> {
    (0..=most).map(|n| (n as f64 / cell.max(1.0)) as u32 + 2).collect()
}

/// The tooth of the paper for `w` x `h` passes at `px` pixels a px at 1080 (crayon.tooth): the same sheet for
/// the same seed.
pub fn tooth(w: usize, h: usize, px: f64, seed: u64) -> Vec<f32> {
    let px = mk_base::np::py_round(px, 3);
    let mut rng = Rng::new(&[seed, TOOTH_STREAM]);
    let fields: Vec<_> = TOOTH
        .iter()
        .map(|&(cy, cx, weight)| {
            let (cy, cx) = ((cy * px).max(1.0), (cx * px).max(1.0));
            let cols = (w as f64 / cx) as usize + 2;
            let grid: Vec<f32> = (0..((h as f64 / cy) as usize + 2) * cols).map(|_| rng.uniform(-1.0, 1.0) as f32).collect();
            (grid, cols, ramp(h, cy, Weights::Single), ramp(w, cx, Weights::Single), weight as f32)
        })
        .collect();
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (grid, cols, ys, xs, weight) in &fields {
            let [i, a, b, _] = ys[y];
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            let at = i as usize * cols;
            let line: Vec<f32> = (0..*cols).map(|c| grid[at + c] * a + grid[at + cols + c] * b).collect();
            for (o, [i, a, b, _]) in row.iter_mut().zip(xs) {
                let i = *i as usize;
                *o += *weight * (line[i] * f32::from_bits(*a) + line[i + 1] * f32::from_bits(*b));
            }
        }
    });
    let n = out.len() as f32;
    let mean = sum(&out) / n;
    let square: Vec<f32> = out.par_iter().map(|v| (v - mean) * (v - mean)).collect();
    let spread = f64::from((sum(&square) / n).sqrt()).max(1e-6) as f32;
    out.par_iter_mut().for_each(|v| *v = (0.5 + TOOTH_SPREAD * ((*v - mean) / spread)).clamp(0.0, 1.0));
    out
}

/// numpy's float32 sum of a whole array.
fn sum(a: &[f32]) -> f32 {
    mk_base::np::sum_f32(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coat(on: On, paint: Paint) -> Coat {
        Coat { on, paint, share: 1.0, wax: None, gap: false, figure: false }
    }

    #[test]
    fn a_drawings_coats_need_a_drawing_and_come_first() {
        let sheet = |coats| Finish { files: vec![], page: [0.0; 3], glows: vec![], drawing: None, coats };
        let pass = On::Pass { pass: Pass::Flat, channel: 3, less: None, full: 1.0 };
        assert!(sheet(vec![coat(pass, Paint::Own)]).check().is_ok());
        assert!(sheet(vec![coat(On::Surfaces, Paint::Tones)]).check().is_err());
        assert!(sheet(vec![coat(pass, Paint::Inks)]).check().is_err());
    }

    /// crayon.tooth((40, 30), 0.75, 3): four corners' values.
    #[test]
    fn the_tooth_is_numpys() {
        let t = tooth(30, 40, 0.75, 3);
        let at = |y: usize, x: usize| t[y * 30 + x];
        assert_eq!([at(0, 0), at(0, 29), at(39, 0), at(39, 29)].map(f32::to_bits), TOOTH_CORNERS);
    }
    const TOOTH_CORNERS: [u32; 4] = [0x3f36_7400, 0x3e16_bd20, 0x3f2b_1dc4, 0x3f44_63b4];
}
