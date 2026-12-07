//! dust: a floor under a skin of dust that strokes are written in (mkmmd.core.dust; mkmmd.gpufx.dust works out each
//! frame's numbers; shaders/fx_dust.wgsl). Every pixel is taken back to the floor through `inv` (frame pixels to floor
//! metres about the floor's middle); inside the floor's rectangle the page is drawn in two inks: the boards' seams, dim
//! and broken under a fine uneven speckle of dust; the strokes laid by now as bands of bare board with the dust banked
//! along both edges as a thin ink line (a rule one firm ridge with a narrow band cleared above it); the specks thrown
//! where the strokes were laid; softened by the breaths; laid on the picture where the figure (its layer) is not, mixed
//! in by the strength.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_dust.wgsl");

#[derive(Debug, Clone, Deserialize)]
pub struct Dust {
    pub layer: String,
    /// Frame pixels to floor metres (about the floor's middle), a 3 x 3 homography, rows.
    pub inv: [f32; 9],
    /// The floor rectangle's half size (m).
    pub half: [f32; 2],
    /// The strokes laid by now: [ax, ay, bx, by, age (s since laid), rule (0 or 1)], floor metres.
    #[serde(default)]
    pub segs: Vec<[f32; 6]>,
    /// Their bounding box (m).
    pub lo: [f32; 2],
    pub hi: [f32; 2],
    /// The boards' seams and butt ends: [ax, ay, bx, by].
    #[serde(default)]
    pub seams: Vec<[f32; 4]>,
    /// Thrown specks: [x, y, lift] (lift 1 just thrown, 0 settled).
    #[serde(default)]
    pub specks: Vec<[f32; 3]>,
    pub band: f32,
    pub bank: f32,
    pub ridge: f32,
    pub ridge_band: f32,
    pub seam: f32,
    pub dim: f32,
    pub density: f32,
    pub vary: f32,
    pub drift: f32,
    pub cell: f32,
    pub speck: [f32; 2],
    pub soft: f32,
    pub blown: f32,
    pub paper: [f32; 3],
    pub ink: [f32; 3],
    pub seed: u32,
    pub s: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    inv0: [f32; 4],
    inv1: [f32; 4],
    inv2: [f32; 4],
    paper: [f32; 4],
    ink: [f32; 4],
    bbox: [f32; 4],
    w: u32,
    h: u32,
    nsegs: u32,
    nseams: u32,
    nspecks: u32,
    seed: u32,
    half_x: f32,
    half_y: f32,
    band: f32,
    bank: f32,
    ridge: f32,
    ridge_band: f32,
    seam: f32,
    dim: f32,
    density: f32,
    vary: f32,
    drift: f32,
    cell: f32,
    speck_lo: f32,
    speck_hi: f32,
    soft: f32,
    blown: f32,
    s: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    pad4: f32,
}

impl Effect for Dust {
    fn inputs(&self) -> Vec<Input> {
        vec![Input::Png(self.layer.clone(), Kind::Luma)]
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let c4 = |c: [f32; 3]| [c[0], c[1], c[2], 0.0];
        let i = &self.inv;
        let reach = self.band * 0.5 + self.bank * 2.0 + self.ridge + self.ridge_band + 0.01;
        let p = Params {
            inv0: [i[0], i[1], i[2], 0.0],
            inv1: [i[3], i[4], i[5], 0.0],
            inv2: [i[6], i[7], i[8], 0.0],
            paper: c4(self.paper),
            ink: c4(self.ink),
            bbox: [self.lo[0] - reach, self.lo[1] - reach, self.hi[0] + reach, self.hi[1] + reach],
            w,
            h,
            nsegs: self.segs.len() as u32,
            nseams: self.seams.len() as u32,
            nspecks: self.specks.len() as u32,
            seed: self.seed,
            half_x: self.half[0],
            half_y: self.half[1],
            band: self.band,
            bank: self.bank,
            ridge: self.ridge,
            ridge_band: self.ridge_band,
            seam: self.seam,
            dim: self.dim,
            density: self.density,
            vary: self.vary,
            drift: self.drift,
            cell: self.cell,
            speck_lo: self.speck[0],
            speck_hi: self.speck[1],
            soft: self.soft,
            blown: self.blown,
            s: self.s,
            ..Default::default()
        };
        // segments: two words each (ends; age and rule); seams one word; specks one word
        let mut segs: Vec<[f32; 4]> = Vec::with_capacity(2 * self.segs.len() + 2);
        for g in &self.segs {
            segs.push([g[0], g[1], g[2], g[3]]);
            segs.push([g[4], g[5], 0.0, 0.0]);
        }
        let mut seams: Vec<[f32; 4]> = self.seams.clone();
        let mut specks: Vec<[f32; 4]> = self.specks.iter().map(|k| [k[0], k[1], k[2], 0.0]).collect();
        for v in [&mut segs, &mut seams, &mut specks] {
            if v.is_empty() {
                v.push([0.0; 4]);
            }
        }
        let fig = cx.upload(&Input::Png(self.layer.clone(), Kind::Luma), &files[0]);
        let u = cx.uniform(&p);
        let segs = cx.table("dust.segs", &segs);
        let seams = cx.table("dust.seams", &seams);
        let specks = cx.table("dust.specks", &specks);
        let tiles = cx.tiles();
        let kern = cx.kernel("fx_dust", SRC, "compose");
        cx.pass(&kern, &[(0, &u), (1, &src), (2, &dst), (3, &fig), (4, &segs), (5, &seams), (6, &specks)], tiles);
        cx.mark("dust");
        Ok(Drawn::Dst)
    }
}
