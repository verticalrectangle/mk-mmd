//! stitch: the picture as counted cross-stitch on cloth (mkmmd.core.stitch; mkmmd.gpufx.stitch works out each frame's
//! coverage, step, floats, slip and wash). Each cell's colour is a vote of its pixels, each drawn to its nearest floss,
//! stitched as an X of two thread strokes over an even-weave; the cloth where the picture is its ground colour or the
//! bare layer covers the cell; the cells stitched in a needle's order up to the coverage, the picture as it is under
//! the rest. The cells' motion for the floats and the slipping cells is the library's optical flow (fx/farneback.rs)
//! on the picture at a quarter size, from the frame before (held) to this one; the cells' stitches are held from frame
//! to frame for the blocks that slip (shaders/fx_stitch.wgsl).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_stitch.wgsl");
/// The most floss colours, notes a frame's floats come from, and cells a float runs.
const COLORS: usize = 16;
/// The most floss colours of the half stitch.
const HALF: usize = 8;
/// The most stops of the wash's light.
const LIGHT: usize = 4;
const NOTES: usize = 8;
const LMAX: f32 = 80.0;
/// The needle's rows: each sets off this many cells' work after the one before it, at a pace drawn within this much of
/// one cell a step, one side this many cells behind the other.
const ROW_DELAY: f32 = 1.5;
const ROW_PACE: f32 = 0.5;
const SIDE_LAG: f32 = 4.0;

#[derive(Debug, Clone, Deserialize)]
pub struct Ground {
    pub color: [f32; 3],
    pub tol: f32,
}

/// The floats out on this frame: `notes` [note, age s, strength], their level, length (cells), sag (cells), share of
/// the anchors that let go, and the way they run where nothing moves (-1 left, 1 right).
#[derive(Debug, Clone, Deserialize)]
pub struct Floats {
    pub notes: Vec<[f32; 3]>,
    pub level: f32,
    pub length: f32,
    #[allow(dead_code)]
    pub life: f32,
    pub sag: f32,
    pub share: f32,
    pub dir: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Slip {
    pub level: f32,
    pub block: u32,
    pub hold: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Wash {
    pub level: f32,
    pub angle: f32,
    pub spread: f32,
}

/// A stitch on a frame: `key` names what it holds from frame to frame, `frame` the Blender frame; `cell` px, the floss
/// `colors`, the `cloth`, the `ground` colour left bare, the layers of the `keep` objects (laid over, never stitched)
/// and the `bare` ones; the `step` the cells' irregularities are drawn for, the `coverage` stitched in a needle's order
/// from `start` (px); mixed over the picture by `mix`.
#[derive(Debug, Clone, Deserialize)]
pub struct Stitch {
    pub key: String,
    pub frame: i64,
    pub mix: f32,
    pub cell: f32,
    pub colors: Vec<[f32; 3]>,
    /// The floss of the half stitch (none: `colors`).
    #[serde(default)]
    pub half: Vec<[f32; 3]>,
    pub cloth: [f32; 3],
    #[serde(default)]
    pub ground: Option<Ground>,
    #[serde(default)]
    pub keep: Option<String>,
    /// The layer of what is worked in full cross (the rest in half stitch); none: all of it.
    #[serde(default)]
    pub full: Option<String>,
    /// The spared point and its distance (x, y, r px): no float near it, the wash reaches it last.
    #[serde(default)]
    pub spare: Option<[f32; 3]>,
    #[serde(default)]
    pub bare: Option<String>,
    pub seed: u32,
    pub step: u32,
    pub coverage: f32,
    pub start: [f32; 2],
    #[serde(default)]
    pub floats: Option<Floats>,
    #[serde(default)]
    pub slip: Option<Slip>,
    #[serde(default)]
    pub wash: Option<Wash>,
    /// The entry can need the cells' motion on the next frame (it has floats or slips): keep this frame for it.
    #[serde(default)]
    pub motion: bool,
    /// The wash's light: the cloth's ramp from the night's cloth through these stops, the floss fading toward it (none:
    /// the cloth's own colour).
    #[serde(default)]
    pub light: Vec<[f32; 3]>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    cloth: [f32; 4],
    ground: [f32; 4],
    light: [f32; 4],
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,
    cell: f32,
    ox: f32,
    oy: f32,
    mix: f32,
    ncolors: u32,
    seed: u32,
    step: u32,
    flags: u32,
    c0: u32,
    pad3: u32,
    coverage: f32,
    total: f32,
    fl_level: f32,
    fl_length: f32,
    fl_sag: f32,
    fl_share: f32,
    fl_dir: i32,
    nnotes: u32,
    lmax: u32,
    mscale: f32,
    slip: f32,
    block: u32,
    hold: u32,
    bw: u32,
    wash: f32,
    wash_x: f32,
    wash_y: f32,
    spread: f32,
    bh: u32,
    spare_r: f32,
    spare_x: f32,
    spare_y: f32,
    nhalf: u32,
    nlight: u32,
    pad: [u32; 2],
}

fn rank(d: i32) -> i32 {
    if d > 0 { 2 * d - 1 } else { -2 * d }
}

/// A number in 0..1 drawn from `i` and `seed`.
fn draw01(i: u32, seed: u32) -> f32 {
    let mut z = (i ^ seed.wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B);
    z ^= z >> 13;
    z = z.wrapping_mul(0xC2B2_AE35);
    z ^= z >> 16;
    (z >> 8) as f32 / 16_777_216.0
}

/// The needle's rows (`gh` of them, `gw` cells wide, out from cell (`c0`, `r0`)): each row's [start, 1 / pace, left lag,
/// right lag] (a cell at distance d from column c0 is reached at start + (d + lag) / pace), and the work past the last
/// cell. Rows set off in turn out from row r0, alternately above and below; each runs out from column c0 at its own
/// pace (drawn by `seed`), alternately its left and its right side ahead: every row's front at its own place.
fn needle_rows(gw: u32, gh: u32, c0: u32, r0: u32, seed: u32) -> (Vec<[f32; 4]>, f32) {
    let far = (gw - 1 - c0).max(c0) as f32;
    let mut total = 0.0f32;
    let rows = (0..gh).map(|y| {
        let k = rank(y as i32 - r0 as i32);
        let inv = 1.0 / (1.0 - ROW_PACE * 0.5 + ROW_PACE * draw01(y, seed));
        let start = k as f32 * ROW_DELAY + draw01(y + 0x10000, seed) * ROW_DELAY;
        let (left, right) = if k % 2 == 0 { (0.0, SIDE_LAG) } else { (SIDE_LAG, 0.0) };
        total = total.max(start + (far + SIDE_LAG) * inv);
        [start, inv, left, right]
    }).collect();
    (rows, total + 1.0)
}

impl Effect for Stitch {
    fn inputs(&self) -> Vec<Input> {
        self.keep.iter().chain(self.bare.iter()).chain(self.full.iter()).map(|f| Input::Png(f.clone(), Kind::Luma)).collect()
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.colors.len() < 2 || self.colors.len() > COLORS || self.half.len() > HALF || self.cell < 2.0 {
            bail!("stitch: {} floss colours (2 to {COLORS}), {} for the half stitch (at most {HALF}), cell {} px",
                  self.colors.len(), self.half.len(), self.cell);
        }
        let (w, h) = (cx.w, cx.h);
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let gw = (w as f32 / self.cell).ceil() as u32;
        let gh = (h as f32 / self.cell).ceil() as u32;
        let ox = 0.5 * (w as f32 - gw as f32 * self.cell);
        let oy = 0.5 * (h as f32 - gh as f32 * self.cell);
        let c0 = ((self.start[0] - ox) / self.cell).floor().clamp(0.0, gw as f32 - 1.0) as u32;
        let r0 = ((self.start[1] - oy) / self.cell).floor().clamp(0.0, gh as f32 - 1.0) as u32;
        let (rows, total) = needle_rows(gw, gh, c0, r0, self.seed);
        let rows = cx.table("stitch.rows", &rows);
        if self.light.len() > LIGHT {
            bail!("stitch: a light of {} stops (at most {LIGHT})", self.light.len());
        }
        let light = self.light.last().copied().unwrap_or(self.cloth);
        let mut p = Params {
            cloth: [self.cloth[0], self.cloth[1], self.cloth[2], 0.0],
            light: [light[0], light[1], light[2], 0.0],
            w, h, gw, gh, cell: self.cell, ox, oy, mix: self.mix, ncolors: self.colors.len() as u32,
            seed: self.seed, step: self.step, c0, coverage: self.coverage,
            total, hold: 1, block: 1, bw: 1, bh: 1, fl_dir: -1,
            ..Default::default()
        };
        let mut files = inputs.iter();
        let mut layer = |cx: &mut Ctx, name: &Option<String>, label: &'static str| match name {
            Some(path) => cx.upload(&Input::Png(path.clone(), Kind::Luma), files.next().unwrap()),
            None => cx.table(label, &[0u32]),
        };
        let keep = layer(cx, &self.keep, "stitch.nokeep");
        let bare = layer(cx, &self.bare, "stitch.nobare");
        let full = layer(cx, &self.full, "stitch.nofull");
        if self.full.is_some() {
            p.flags |= 128;
        }
        if let Some([x, y, r]) = self.spare {
            (p.spare_x, p.spare_y, p.spare_r) = (x, y, r);
        }
        if let Some(g) = &self.ground {
            p.flags |= 1;
            p.ground = [g.color[0], g.color[1], g.color[2], g.tol];
        }
        if self.keep.is_some() {
            p.flags |= 2;
        }
        if self.bare.is_some() {
            p.flags |= 4;
        }
        let mut notes: Vec<[f32; 4]> = vec![[0.0; 4]];
        if let Some(f) = &self.floats {
            if f.notes.len() > NOTES {
                bail!("stitch: floats of {} notes on a frame (at most {NOTES})", f.notes.len());
            }
            p.flags |= 8;
            notes = f.notes.iter().map(|n| [n[0], n[1], n[2], 0.0]).collect();
            (p.fl_level, p.fl_length, p.fl_sag, p.fl_share, p.fl_dir) = (f.level, f.length, f.sag, f.share, f.dir);
            p.nnotes = f.notes.len() as u32;
            // the half stitch's runs are up to 1.8 times longer where something is built (fx_stitch.wgsl: float_len)
            let longer = if self.full.is_some() { 1.8 } else { 1.0 };
            p.lmax = (f.length * f.level.max(0.0) * longer).ceil().clamp(2.0, LMAX) as u32;
        }
        if let Some(s) = &self.slip {
            p.flags |= 16;
            (p.slip, p.block, p.hold) = (s.level, s.block.max(1), s.hold.max(1));
            p.bw = gw.div_ceil(p.block);
            p.bh = gh.div_ceil(p.block);
        }
        if let Some(ws) = &self.wash {
            p.flags |= 32;
            let a = ws.angle.to_radians();
            (p.wash, p.wash_x, p.wash_y, p.spread) = (ws.level, a.cos(), -a.sin(), ws.spread);
        }
        let cells = gw as u64 * gh as u64 * 16;
        // the cells' motion: the flow on the picture at a quarter size from the frame before (held) to this one
        let motion = cx.scratch("stitch.motion", cells);
        let (sw, sh) = ((w / 4).max(8), (h / 4).max(8));
        if self.motion || self.floats.is_some() || self.slip.is_some() {
            let (prev, of) = cx.held(&format!("{}.prev", self.key), plane_bytes(sw, sh));
            let cur = cx.scratch("stitch.cur", plane_bytes(sw, sh));
            figure::resize_area(cx, &src, (w, h), &cur, (sw, sh));
            if of == Some(self.frame - 1) {
                let flow = cx.scratch("stitch.flow", plane_bytes(sw, sh));
                super::farneback::flow(cx, &prev, &cur, (sw, sh), &flow);
                figure::resize_area(cx, &flow, (sw, sh), &motion, (gw, gh));
                p.flags |= 64;
                p.mscale = w as f32 / sw as f32;
            }
            figure::copy(cx, &cur, &prev, sw, sh);
            cx.hold(&format!("{}.prev", self.key), self.frame);
        }
        let pal: Vec<[f32; 4]> = self.colors.iter().chain(&self.half).chain(&self.light)
            .map(|c| [c[0], c[1], c[2], 0.0]).collect();
        p.nhalf = self.half.len() as u32;
        p.nlight = self.light.len() as u32;
        let pal = cx.table("stitch.pal", &pal);
        let notes = cx.table("stitch.notes", &notes);
        let fresh = cx.scratch("stitch.fresh", cells);
        let state = cx.scratch("stitch.state", cells);
        let fl = cx.scratch("stitch.fl", cells);
        let (held, held_of) = cx.held(&format!("{}.cells", self.key), cells);
        let groups = crate::gpu::tiles(gw, gh);
        let u = cx.uniform(&p);
        let k = cx.kernel("fx_stitch", SRC, "sample");
        cx.pass(&k, &[(0, &u), (1, &src), (3, &keep), (4, &lut), (5, &bare), (6, &fresh), (10, &pal), (15, &rows),
                      (16, &full)],
                groups);
        let k = cx.kernel("fx_stitch", SRC, "clean");
        cx.pass(&k, &[(0, &u), (6, &fresh), (13, &state)], groups);
        if self.slip.is_some() && held_of == Some(self.frame - 1) {
            let nb = p.bw as u64 * p.bh as u64 * 16;
            let (blocks, blocks_of) = cx.held(&format!("{}.blocks", self.key), nb);
            if blocks_of != Some(self.frame - 1) {
                cx.enc.clear_buffer(&blocks, 0, None);
            }
            let k = cx.kernel("fx_stitch", SRC, "blocks_step");
            cx.pass(&k, &[(0, &u), (6, &fresh), (8, &motion), (12, &blocks)], crate::gpu::tiles(p.bw, p.bh));
            cx.enc.copy_buffer_to_buffer(&state, 0, &fresh, 0, cells);
            let k = cx.kernel("fx_stitch", SRC, "carry");
            cx.pass(&k, &[(0, &u), (6, &fresh), (7, &held), (12, &blocks), (13, &state)], groups);
            cx.hold(&format!("{}.blocks", self.key), self.frame);
        }
        cx.enc.copy_buffer_to_buffer(&state, 0, &held, 0, cells);
        cx.hold(&format!("{}.cells", self.key), self.frame);
        if self.floats.is_some() {
            let k = cx.kernel("fx_stitch", SRC, "floats");
            cx.pass(&k, &[(0, &u), (8, &motion), (9, &fl), (11, &notes), (14, &state)], groups);
        } else {
            let none: Vec<[f32; 4]> = vec![[0.0, -1.0, -1.0, 0.0]; (gw * gh) as usize];
            let t = cx.table("stitch.nofl", &none);
            cx.enc.copy_buffer_to_buffer(&t, 0, &fl, 0, cells);
        }
        let k = cx.kernel("fx_stitch", SRC, "draw");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &keep), (4, &lut), (5, &bare), (9, &fl), (10, &pal),
                      (14, &state), (16, &full)], cx.tiles());
        cx.mark("stitch");
        Ok(Drawn::Dst)
    }
}
