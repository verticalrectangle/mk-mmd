//! gradmap: the picture through a gradient map, its luma onto a list of colours (eralook.gradient_map, lut;
//! EraFx._gradmap; shaders/fx_gradmap.wgsl).

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::fields::Region;
use super::kit::{self, Source};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_gradmap", include_str!("../shaders/fx_gradmap.wgsl"));
/// The table's entries (eralook.lut).
const LUT: usize = 1024;

/// The map on this frame (`maps[map_step]`, dark to light), its strength (0..1) and the part it is kept to.
#[derive(Debug, Clone, Deserialize)]
pub struct Gradmap {
    pub colors: Vec<[f32; 3]>,
    pub s: f64,
    #[serde(default)]
    pub mask: Option<Region>,
}

/// eralook.lut: `colors` read evenly at LUT places from 0 to 1.
pub fn lut(colors: &[[f32; 3]]) -> Vec<[f32; 4]> {
    let last = colors.len() - 1;
    (0..LUT).map(|i| {
        let u = i as f64 / (LUT - 1) as f64 * last as f64;
        let j = (u as usize).min(last.saturating_sub(1));
        let (a, b, f) = (colors[j], colors[(j + 1).min(last)], u - j as f64);
        let at = |k: usize| (a[k] as f64 + (b[k] as f64 - a[k] as f64) * f) as f32;
        [at(0), at(1), at(2), 0.0]
    }).collect()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    mask: u32,
    s: f32,
}

impl Effect for Gradmap {
    fn inputs(&self) -> Vec<Input> {
        kit::region_input(&self.mask)
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.s <= 0.0 || self.colors.is_empty() {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let (reg, mask) = kit::region(cx, self.mask.as_ref(), files.first());
        let table = cx.table("gradmap", &lut(&self.colors));
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "gradmap", &Params { w, h, mask, s: self.s as f32 },
                  &[(1, &src), (2, &dst), (3, &table), (4, &reg)], (w, h));
        Ok(Drawn::Dst)
    }
}
