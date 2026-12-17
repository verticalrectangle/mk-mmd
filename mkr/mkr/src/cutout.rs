//! The vector look's construction-paper cut-out finished in mkr (docs/design.md: mkr's looks; the look itself is
//! mkmmd.core.cutout, which stays the reference): what the GPU stage (cutout_gpu.rs) needs from a job's `finish` record
//! and from the numbers the GPU finds in its passes (PassStats: look_pack.wgsl), worked out exactly as numpy works it
//! out there.
//!
//! `mk render` (mkmmd/render/mkr.py, mkmmd.render.compose.gpu_finish) gives a look job it can finish here a record in the
//! request's looks (`outputs.<output>.finish.<job>`):
//!
//!   {files: [PNG path], step: the scissors' cut (cutout.boil_step), background: [r, g, b],
//!    cutout: {rough, grain, lift, seed, rim: {color, width} | null, shadow: {color, offset, blur, alpha} | null,
//!             tuck: metres, only when the look tucks a piece's growth and shadow under nearer surfaces},
//!    shade_level: the least `shade` byte the look's light reaches (256: none),
//!    ids: [[group, tone]] per material id (id 0 the background: [0, -1]),
//!    tones: [{kind: flat | lit | drawn, cel, colors: [[r, g, b]], at: [brightness steps], grey}],
//!    nearer: [metres] per group, when a rule gives a piece one (shotstyle.vector_table; none: all 0)}
//!
//! The random fields (the scissors' wander, the sheets' fibres, each piece's paper and lift) come from numpy's own
//! generators by the same seeds and draws (nprng.rs); the pieces are laid far to near by the median depth of each, less
//! its `nearer`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::looks::PassData;
use crate::nprng::Rng;

/// mkmmd.core.cutout's constants.
pub const PIECE_SHADOW: f64 = 0.45;
pub const ROUGH_CELLS: [(f64, f32); 2] = [(7.0, 0.7), (1.8, 0.3)];
/// The margin of the paper sheet the pieces' papers are cut from (cutout.compose's `pad`).
pub const PAD: usize = 64;
/// The vector passes are drawn at twice the frame's size (shotstyle.VECTOR_SCALE).
pub const SCALE: usize = 2;
/// A tone's kind on the GPU.
pub const KIND_FLAT: u32 = 0;
pub const KIND_LIT: u32 = 1;
pub const KIND_DRAWN: u32 = 2;

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Rim {
    pub color: [f64; 3],
    pub width: f64,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Shadow {
    pub color: [f64; 3],
    pub offset: [f64; 2],
    pub blur: f64,
    pub alpha: f64,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Spec {
    pub rough: f64,
    pub grain: f64,
    pub lift: f64,
    pub seed: u64,
    pub rim: Option<Rim>,
    pub shadow: Option<Shadow>,
    /// Metres a surface is nearer than a piece there before the piece's growth and shadow tuck under it (none: off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuck: Option<f64>,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Tone {
    pub kind: String,
    #[serde(default)]
    pub cel: bool,
    pub colors: Vec<[f64; 3]>,
    #[serde(default)]
    pub at: Vec<f64>,
    #[serde(default = "one")]
    pub grey: f64,
}

fn one() -> f64 {
    1.0
}

/// A look job mkr finishes itself (the module docstring). Every field but `files` is what its picture is made from
/// (looks_gpu.rs digests the record so).
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Finish {
    pub files: Vec<PathBuf>,
    pub step: u64,
    pub background: [f64; 3],
    pub cutout: Spec,
    pub shade_level: u32,
    pub ids: Vec<[i64; 2]>,
    pub tones: Vec<Tone>,
    /// Per group: the metres its piece is laid nearer than its median depth says (missing: 0).
    #[serde(default)]
    pub nearer: Vec<f64>,
}

/// A vector job's passes at twice the frame's size (looks.rs), top row first.
pub struct Passes<'a> {
    pub w: usize,
    pub h: usize,
    pub id: &'a [u8],
    pub depth: &'a [u8],
    pub shade: &'a [u8],
    pub tex: Option<&'a [u8]>,
    /// The type over the look, at the frame's size: straight RGBA.
    pub typ: Option<&'a [u8]>,
}

impl<'a> Passes<'a> {
    pub fn of(passes: &'a [PassData]) -> Result<Passes<'a>> {
        let get = |name: &str| passes.iter().find(|p| p.name == name);
        let id = get("id").context("no id pass")?;
        let (h, w) = (id.shape[0], id.shape[1]);
        let sized = |name: &str, per: usize| -> Result<Option<&'a [u8]>> {
            match get(name) {
                Some(p) if p.bytes.len() == w * h * per => Ok(Some(&p.bytes[..])),
                Some(p) => bail!("the {name} pass has {} bytes, not {} x {h} x {w}", p.bytes.len(), per),
                None => Ok(None),
            }
        };
        let typ = match get("type") {
            Some(p) if p.bytes.len() == (w / SCALE) * (h / SCALE) * 4 => Some(&p.bytes[..]),
            Some(_) => bail!("the type pass is not the frame's size"),
            None => None,
        };
        if passes.iter().any(|p| p.name == "matte") {
            bail!("a matte's passes are composed on the CPU");
        }
        Ok(Passes {
            w,
            h,
            id: sized("id", 2)?.context("id")?,
            depth: sized("depth", 4)?.context("no depth pass")?,
            shade: sized("shade", 1)?.context("no shade pass")?,
            tex: sized("tex", 3)?,
            typ,
        })
    }
}

/// Python's round(): to the nearest whole number, halves to the even one.
pub fn pyround(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// One of crayon.noise's fields: its grid of random values and, per row and per column of the picture, the grid cell
/// and the smoothstep weight (numpy's: the position in float64, the fraction and its weight in float32).
pub struct Noise {
    pub grid: Vec<f32>,
    pub cols: usize,
    pub ys: Vec<(u32, f32)>,
    pub xs: Vec<(u32, f32)>,
}

impl Noise {
    /// crayon.noise(rng, (rows, cols), (cy, cx)).
    pub fn new(rng: &mut Rng, rows: usize, cols: usize, cy: f64, cx: f64) -> Noise {
        Noise::shaped(rows, cols, cy, cx, |n| (0..n).map(|_| rng.uniform(-1.0, 1.0) as f32).collect())
    }

    /// `new` with the grid's values the next ones of `draws` (the same numbers as from its Rng).
    pub fn of(draws: &mut Draws, rows: usize, cols: usize, cy: f64, cx: f64) -> Noise {
        Noise::shaped(rows, cols, cy, cx, |n| draws.take(n).to_vec())
    }

    fn shaped(rows: usize, cols: usize, cy: f64, cx: f64, grid: impl FnOnce(usize) -> Vec<f32>) -> Noise {
        let (cy, cx) = (cy.max(1.0), cx.max(1.0));
        let (gh, gw) = ((rows as f64 / cy) as usize + 2, (cols as f64 / cx) as usize + 2);
        let axis = |n: usize, c: f64| -> Vec<(u32, f32)> {
            (0..n).map(|k| {
                let u = k as f64 / c;
                let i = u.floor();
                let f = (u - i) as f32;
                (i as u32, f * f * (3.0f32 - 2.0f32 * f))
            }).collect()
        };
        Noise { grid: grid(gh * gw), cols: gw, ys: axis(rows, cy), xs: axis(cols, cx) }
    }

    /// The field at (row, col), as numpy blends it (for tests).
    pub fn at(&self, y: usize, x: usize) -> f32 {
        let ((iy, fy), (ix, fx)) = (self.ys[y], self.xs[x]);
        let g = |r: u32, c: u32| self.grid[r as usize * self.cols + c as usize];
        let r0 = g(iy, ix) * (1.0 - fy) + g(iy + 1, ix) * fy;
        let r1 = g(iy, ix + 1) * (1.0 - fy) + g(iy + 1, ix + 1) * fy;
        r0 * (1.0 - fx) + r1 * fx
    }
}

/// The uniform draws of the Rngs the fields take, kept per seed: a field is the next `gh x gw` draws of its Rng, so the
/// fields of one seed are slices of one stream whatever their sizes (every look's sheet and textures, a boil step's
/// scissors), drawn once.
#[derive(Default)]
pub struct Streams {
    kept: Vec<(Vec<u64>, Rng, Vec<f32>)>,
}

/// One Rng's draws from its start (`Streams::draws`).
pub struct Draws<'a> {
    rng: &'a mut Rng,
    vals: &'a mut Vec<f32>,
    at: usize,
}

impl Draws<'_> {
    fn take(&mut self, n: usize) -> &[f32] {
        while self.vals.len() < self.at + n {
            self.vals.push(self.rng.uniform(-1.0, 1.0) as f32);
        }
        self.at += n;
        &self.vals[self.at - n..self.at]
    }
}

impl Streams {
    /// The draws of `Rng::new(entropy)`, from its first; the last few seeds' are kept.
    pub fn draws(&mut self, entropy: &[u64]) -> Draws<'_> {
        let i = match self.kept.iter().position(|k| k.0 == entropy) {
            Some(i) => i,
            None => {
                if self.kept.len() >= 4 {
                    self.kept.remove(0);
                }
                self.kept.push((entropy.to_vec(), Rng::new(entropy), Vec::new()));
                self.kept.len() - 1
            }
        };
        let (_, rng, vals) = &mut self.kept[i];
        Draws { rng, vals, at: 0 }
    }
}

/// crayon.fibres' four fields (mottle, the fibres' two, the fine grain) of a `rows` x `cols` sheet.
pub fn fibres(streams: &mut Streams, rows: usize, cols: usize, px: f64, seed: u64) -> [Noise; 4] {
    let mut d = streams.draws(&[seed, 1515]);
    let a = Noise::of(&mut d, rows, cols, 90.0 * px, 90.0 * px);
    let b = Noise::of(&mut d, rows, cols, 1.4 * px, 10.0 * px);
    let c = Noise::of(&mut d, rows, cols, 30.0 * px, 30.0 * px);
    let d = Noise::of(&mut d, rows, cols, 1.2 * px, 1.2 * px);
    [a, b, c, d]
}

/// The median of a group's depths as np.median takes it from float32 values, given its `n` values' middle ones: `hi`
/// at rank n / 2 and `lo` at rank n / 2 - 1 (the two middle ones' mean in float32 for an even n).
pub fn median_of(n: usize, hi: f32, lo: f32) -> f32 {
    if n % 2 == 1 {
        return hi;
    }
    (lo + hi) / 2.0
}

/// What a frame's plan needs of its passes (found on the GPU: cutout_gpu.rs, look_pack.wgsl): the largest material
/// id they hold, the figure's box (rows y0, y1 and columns x0, x1, inclusive, of the pixels of a group other than 0)
/// and each such group's median depth with the group, and its pixels (`counts`, as `medians`).
pub struct PassStats {
    pub top: u32,
    pub bbox: Option<[usize; 4]>,
    pub medians: Vec<(f32, u32)>,
    pub counts: Vec<u32>,
}

/// A piece as the cut-out laid it (looks_gpu.rs `OrderLog`, when the request asks): its group, its median depth (m),
/// its `nearer` (m), its pixels in the passes (at twice the frame's size) and its cut's box in the frame (x0, y0, x1,
/// y1, inclusive frame pixels; none: nothing was cut).
#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Laying(pub u32, pub f32, pub f64, pub u32, pub Option<[u32; 4]>);

/// A dilation by shotstyle.dilate_round's disc of radius `r`: a square of `square` px, then `steps` steps of a cross.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Round {
    pub square: u32,
    pub steps: u32,
}

impl Round {
    /// None when dilate_round leaves the mask as it is (r under half a pixel).
    pub fn of(r: f64) -> Option<Round> {
        if r < 0.5 {
            return None;
        }
        let a = pyround(0.414 * r).max(0);
        Some(Round { square: a as u32, steps: (pyround(r) - a).max(0) as u32 })
    }
}

/// A shadow as cutout.compose's `shadowed` casts it: shifted by (dx, dy) whole pixels, boxed `r` px each way twice,
/// `alpha` of it laid in `color`.
#[derive(Clone, Copy, Debug)]
pub struct Cast {
    pub dx: i32,
    pub dy: i32,
    pub r: u32,
    pub alpha: f32,
}

/// A shift held to this many pixels either way: past every window (a pass is at most 16384 px a side), so a mask
/// shifted that far is its border line held across the window, as cutout._shifted holds it; and the shader's sums of
/// a pixel and a shift stay well inside i32.
pub const SHIFT_MAX: i64 = 1 << 24;

/// Pixels held to what a window can be (any margin past this takes the whole pass, as on the CPU).
const MARGIN_MAX: f64 = 1e9;

fn margin(v: f64) -> usize {
    v.ceil().clamp(0.0, MARGIN_MAX) as usize
}

impl Cast {
    fn new(sh: &Shadow, h: usize, px: f64, scale: f64, alpha: f64) -> Cast {
        let r = pyround(0.5 * sh.blur * px * scale);
        let shift = |o: f64| pyround(o * h as f64 * scale).clamp(-SHIFT_MAX, SHIFT_MAX) as i32;
        Cast { dx: shift(sh.offset[0]), dy: shift(sh.offset[1]), r: if r < 1 { 0 } else { r as u32 }, alpha: alpha as f32 }
    }
}

/// The colours of the look's fills, as the GPU reads them.
pub struct Palette {
    /// Per material id: its line group (the piece) and its tone (u32::MAX: none).
    pub ids: Vec<[u32; 2]>,
    /// Per tone: kind, cel, number of brightness steps, first colour, first step table, grey (bits), last colour.
    pub tones: Vec<[u32; 8]>,
    pub colors: Vec<[f32; 4]>,
    /// Per brightness step of a drawn tone, 256 x 256 entries: for a texel's red and green bytes, the least blue byte
    /// whose brightness reaches the step (256: none).
    pub steps: Vec<u32>,
}

/// The texture pass's byte `v` as compose.look_passes reads it (float32 v / 255).
pub fn unit(v: u32) -> f32 {
    v as f32 / 255.0
}

/// For a step `at` of a drawn tone, per (red, green) byte the least blue byte whose brightness (the texel's float32
/// channels dotted with the luma weights in float64, as _vector_slots takes it) is at or over it.
fn step_table(at: f64) -> Vec<u32> {
    let c: Vec<f64> = (0..256).map(|v| unit(v) as f64).collect();
    let mut out = vec![256u32; 65536];
    for r in 0..256 {
        for g in 0..256 {
            let base = c[r] * 0.299 + c[g] * 0.587;
            // brightness grows with blue: the first that reaches `at`
            let (mut lo, mut hi) = (0usize, 256usize);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if base + c[mid] * 0.114 >= at { hi = mid } else { lo = mid + 1 }
            }
            out[r * 256 + g] = lo as u32;
        }
    }
    out
}

impl Palette {
    pub fn new(fin: &Finish, cache: &mut BTreeMap<u64, Vec<u32>>) -> Result<Palette> {
        Palette::of(&fin.ids, &fin.tones, cache)
    }

    /// The palette of a record's ids ([group, tone] per material id) and tones (a cut-out's or a flat look's).
    pub fn of(fin_ids: &[[i64; 2]], fin_tones: &[Tone], cache: &mut BTreeMap<u64, Vec<u32>>) -> Result<Palette> {
        let mut ids = Vec::with_capacity(fin_ids.len());
        for (i, &[g, t]) in fin_ids.iter().enumerate() {
            if g < 0 || (i > 0 && (t < 0 || t as usize >= fin_tones.len())) {
                bail!("finish: material id {i} has group {g}, tone {t}");
            }
            ids.push([g as u32, if t < 0 { u32::MAX } else { t as u32 }]);
        }
        if ids.is_empty() {
            ids.push([0, u32::MAX]);
        }
        let (mut tones, mut colors, mut steps) = (Vec::new(), Vec::new(), Vec::new());
        for t in fin_tones {
            let kind = match t.kind.as_str() {
                "flat" => KIND_FLAT,
                "lit" => KIND_LIT,
                "drawn" => KIND_DRAWN,
                k => bail!("finish: tone kind {k}"),
            };
            let need = match kind {
                KIND_FLAT => 1,
                KIND_LIT => 2,
                _ => t.at.len() + 1,
            };
            if t.colors.len() != need {
                bail!("finish: a {} tone with {} colours", t.kind, t.colors.len());
            }
            let first = colors.len() as u32;
            colors.extend(t.colors.iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]));
            let table = steps.len() as u32;
            if kind == KIND_DRAWN {
                for &a in &t.at {
                    steps.extend_from_slice(cache.entry(a.to_bits()).or_insert_with(|| step_table(a)));
                }
            }
            tones.push([kind, t.cel as u32, if kind == KIND_DRAWN { t.at.len() as u32 } else { 0 }, first, table,
                        (t.grey as f32).to_bits(), need as u32 - 1, 0]);
        }
        Ok(Palette { ids, tones, colors, steps })
    }
}

/// One piece of paper as the GPU lays it: its group, where its paper is cut from the sheet and how far it is lifted; and
/// what put it in its place in the order (its median depth, its `nearer`) and its pixels in the passes.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub group: u32,
    pub paper: [u32; 2],
    pub lift: [i32; 2],
    pub median: f32,
    pub nearer: f64,
    pub count: u32,
}

/// Everything about a frame of the cut-out the CPU works out (cutout.compose's numbers, its order and its fields).
pub struct Plan {
    /// The passes' size.
    pub w: usize,
    pub h: usize,
    pub px: f64,
    /// The box the figure is composed in (x0, y0, width, height), None when there is no figure.
    pub bbox: Option<[usize; 4]>,
    /// The background's sheet: four fields over the whole pass.
    pub sheet_seed: u64,
    /// The scissors' wander (dy's two fields, dx's two) and the pieces' sheet (four fields over the box and the pad).
    pub rough: Vec<Noise>,
    pub tex: Vec<Noise>,
    /// The rim's paper (piece 0's place on the sheet).
    pub rim_paper: [u32; 2],
    pub figure: Option<Round>,
    pub figure_cast: Option<Cast>,
    /// The pieces far to near (each drawn where its group is once cut).
    pub pieces: Vec<Piece>,
    pub grow: Option<Round>,
    pub spread_steps: u32,
    pub piece_cast: Option<Cast>,
    /// How far round its own pixels a piece's window reaches (its growth, lift and shadow).
    pub margin: usize,
}

impl Plan {
    pub fn new(w: usize, h: usize, stats: &PassStats, fin: &Finish, groups: &[[u32; 2]], streams: &mut Streams)
               -> Result<Plan> {
        let px = w.min(h) as f64 / 1080.0;
        let s = &fin.cutout;
        let top = stats.top as usize;
        // the CPU look indexes its tables with the ids and stops at one they do not hold
        if top >= groups.len() {
            bail!("the passes hold material id {top}, and the finish record's tables hold {} (ids 0 to {})",
                  groups.len(), groups.len() - 1);
        }
        // numpy seeds its generators with whole numbers of any size; these are carried exactly in 64 bits or not at all
        let seeded = |k: u64, add: u64| s.seed.checked_mul(k).and_then(|v| v.checked_add(add))
            .with_context(|| format!("cutout seed {} does not fit the 64 bits mkr seeds with", s.seed));
        let mut plan = Plan {
            w, h, px, bbox: None, sheet_seed: seeded(7919, 1)?, rough: Vec::new(), tex: Vec::new(), rim_paper: [0, 0],
            figure: None, figure_cast: None, pieces: Vec::new(), grow: None, spread_steps: 0, piece_cast: None, margin: 0,
        };
        let tex_seed = seeded(104729, 3)?;
        let Some([y0, y1, x0, x1]) = stats.bbox else {
            return Ok(plan);
        };
        let rim = s.rim.as_ref().map_or(0.0, |r| r.width * px);
        let reach = s.shadow.as_ref().map_or(0.0, |sh| (sh.offset[0].abs() + sh.offset[1].abs()) * h as f64 + 3.0 * sh.blur * px);
        if !reach.is_finite() {
            // cutout.compose's int(math.ceil(...)) raises on it too
            bail!("a cutout shadow offset past any float's reach");
        }
        let m = margin(rim + 2.0 * s.rough * px + 2.0 * s.lift * px + reach) + 4;
        let (by0, by1) = (y0.saturating_sub(m), (y1 + m + 1).min(h));
        let (bx0, bx1) = (x0.saturating_sub(m), (x1 + m + 1).min(w));
        let (bh, bw) = (by1 - by0, bx1 - bx0);
        plan.bbox = Some([bx0, by0, bw, bh]);
        let mut rng = streams.draws(&[s.seed, fin.step, 4242]);
        for _ in 0..2 {
            for (c, _) in ROUGH_CELLS {
                plan.rough.push(Noise::of(&mut rng, bh, bw, c * px, c * px));
            }
        }
        plan.tex = fibres(streams, bh + 2 * PAD, bw + 2 * PAD, px, tex_seed).into();
        let paper = |j: u64| {
            let mut r = Rng::new(&[s.seed, j, 99]);
            let oy = r.below(2 * PAD as u64) as u32;
            [oy, r.below(2 * PAD as u64) as u32]
        };
        plan.rim_paper = paper(0);
        if s.rim.is_some() || s.shadow.is_some() {
            plan.figure = if rim > 0.5 { Round::of(rim) } else { None };
            plan.figure_cast = s.shadow.as_ref().map(|sh| Cast::new(sh, h, px, 1.0, sh.alpha));
        }
        // far to near by the median depth of each piece's own pixels less its `nearer`, then by group
        let mut far: Vec<(f64, u32, usize)> = stats.medians.iter().enumerate()
            .map(|(i, &(m, g))| (m as f64 - fin.nearer.get(g as usize).copied().unwrap_or(0.0), g, i)).collect();
        far.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        let lift = s.lift * px;
        for &(_, g, i) in &far {
            let off = if lift >= 0.5 {
                let turn = Rng::new(&[s.seed, g as u64, 31]).uniform(0.0, 2.0 * std::f64::consts::PI);
                // `lift` is at most 40 px at 1080 (cutout.normalize): a few hundred pixels at the most
                [pyround(lift * turn.cos()) as i32, pyround(lift * turn.sin()) as i32]
            } else {
                [0, 0]
            };
            plan.pieces.push(Piece { group: g, paper: paper(g as u64), lift: off, median: stats.medians[i].0,
                                     nearer: fin.nearer.get(g as usize).copied().unwrap_or(0.0),
                                     count: stats.counts.get(i).copied().unwrap_or(0) });
        }
        if lift >= 0.5 {
            plan.grow = Round::of(lift);
            plan.spread_steps = lift.ceil() as u32;
        }
        plan.piece_cast = s.shadow.as_ref().map(|sh| Cast::new(sh, h, px, PIECE_SHADOW, 0.8 * sh.alpha));
        let shade = s.shadow.as_ref().map_or(0.0, |sh| PIECE_SHADOW * (reach + 2.0 * sh.blur * px));
        plan.margin = margin(2.0 * lift + shade) + 2;
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_as_python() {
        assert_eq!([pyround(2.5), pyround(3.5), pyround(-2.5), pyround(2.25)], [2, 4, -2, 2]);
        // dilate_round's octagon of a 1080 frame's 10 px rim at twice the size, of a 3 px lift, of the lit mask's 2 px
        assert_eq!(Round::of(20.0), Some(Round { square: 8, steps: 12 }));
        assert_eq!(Round::of(6.0), Some(Round { square: 2, steps: 4 }));
        assert_eq!(Round::of(2.0), Some(Round { square: 1, steps: 1 }));
        assert_eq!(Round::of(0.4), None);
    }

    #[test]
    fn medians_as_numpy() {
        assert_eq!(median_of(3, 2.0, 1.0), 2.0);
        assert_eq!(median_of(4, 3.0, 2.0), 2.5);
        assert_eq!(median_of(1, 1.0, f32::NAN), 1.0);
    }

    #[test]
    fn noise_cells_as_numpy() {
        // crayon.noise(np.random.default_rng([3, 1515]), (5, 7), 2.5): its grid is 4 x 4 and row 3 falls in cell 1
        let n = Noise::new(&mut Rng::new(&[3, 1515]), 5, 7, 2.5, 2.5);
        assert_eq!((n.grid.len(), n.cols), (16, 4));
        assert_eq!(n.ys[3].0, 1);
        assert!((n.ys[3].1 - 0.104).abs() < 1e-6);
        assert_eq!(n.at(0, 0), n.grid[0]);
    }

    #[test]
    fn pieces_carry_what_laid_them() {
        // piece 2 lies 3 mm behind piece 1 by its median and 4 mm nearer by its rule: laid after it, as numpy lays them
        let fin: Finish = serde_json::from_value(serde_json::json!({
            "files": [], "step": 0, "background": [1.0, 1.0, 1.0],
            "cutout": {"rough": 0.0, "grain": 0.0, "lift": 0.0, "seed": 3, "rim": null, "shadow": null},
            "shade_level": 256, "ids": [[0, -1], [1, 0], [2, 0], [3, 0]],
            "tones": [{"kind": "flat", "colors": [[0.0, 0.0, 0.0]]}], "nearer": [0.0, 0.0, 0.004, 0.0]})).unwrap();
        let stats = PassStats { top: 3, bbox: Some([10, 20, 10, 20]), medians: vec![(2.0, 1), (2.003, 2), (5.0, 3)],
                                counts: vec![100, 30, 7] };
        let ids = [[0, u32::MAX], [1, 0], [2, 0], [3, 0]];
        let plan = Plan::new(64, 64, &stats, &fin, &ids, &mut Streams::default()).unwrap();
        let got: Vec<_> = plan.pieces.iter().map(|p| (p.group, p.median, p.nearer, p.count)).collect();
        assert_eq!(got, vec![(3, 5.0, 0.0, 7), (1, 2.0, 0.0, 100), (2, 2.003, 0.004, 30)]);
    }
}
