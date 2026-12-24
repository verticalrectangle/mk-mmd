//! streaks: an anamorphic lens's streaks from the picture's lights (post.Streaks; shaders/fx_streaks.wgsl), drawn
//! after the frame's effects and before its screen type.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{plane_bytes, resize_area, resize_linear};
use super::kit::{self, Source};
use super::{Ctx, Decoded, Drawn, Effect};

const SRC: Source = ("fx_streaks", include_str!("../shaders/fx_streaks.wgsl"));

/// `[post] streaks` as mk.toml has it with its defaults, `tint` its colour on this frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Streaks {
    pub strength: f64,
    pub threshold: f64,
    pub length: f64,
    pub core: f64,
    pub tint: [f32; 3],
    pub mix: f64,
    pub cap: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    core: u32,
    long: u32,
    threshold: f32,
    strength: f32,
    mix: f32,
    cap: f32,
    tint: [f32; 4],
}

/// Three boxes one after another as one line of weights, their peak 1 (Streaks._hblur).
fn weights(sigma: f64) -> Vec<f32> {
    let w = 2 * kit::round((4.0 * sigma * sigma + 1.0).sqrt() / 2.0) as usize + 1;
    let mut v = vec![1.0f64];
    for _ in 0..3 {
        let mut next = vec![0.0; v.len() + w - 1];
        for (i, a) in v.iter().enumerate() {
            next[i..i + w].iter_mut().for_each(|n| *n += a);
        }
        v = next;
    }
    let peak = v.iter().copied().fold(0.0, f64::max);
    v.iter().map(|a| (a / peak) as f32).collect()
}

impl Effect for Streaks {
    fn draw(&self, cx: &mut Ctx, _files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (sw, sh) = ((w / 4).max(1), (h / 2).max(1));
        let long = w.max(h) as f64 / 4.0;
        let (a, b) = (weights(self.core * long), weights(self.length * long));
        let p = Params { w, h, core: a.len() as u32, long: b.len() as u32, threshold: self.threshold as f32,
                         strength: self.strength as f32, mix: self.mix as f32, cap: self.cap as f32, tint: kit::v4(self.tint) };
        let taps = cx.table("streaks.taps", &[a, b].concat());
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let wide = cx.scratch("streaks.wide", plane_bytes(w, h));
        let (small, run) = (cx.scratch("streaks.small", plane_bytes(sw, sh)), cx.scratch("streaks.run", plane_bytes(sw, sh)));
        kit::pass(cx, SRC, "lights", &p, &[(1, &src), (2, &wide)], (w, h));
        resize_area(cx, &wide, (w, h), &small, (sw, sh));
        kit::pass(cx, SRC, "smear", &Params { w: sw, h: sh, ..p }, &[(1, &small), (2, &run), (3, &taps)], (sw, sh));
        resize_linear(cx, &run, (sw, sh), &wide, (w, h));
        kit::pass(cx, SRC, "lay", &p, &[(1, &src), (2, &dst), (4, &wide)], (w, h));
        Ok(Drawn::Dst)
    }
}
