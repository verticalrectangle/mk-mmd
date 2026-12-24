//! echoes: copies of a sheet's live sticker as it lay on frames before, each washed toward its ink and carried by a map of
//! its own, the farthest first; the sticker of this frame back over them where its sheet has laid it already.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;

use super::figure::{self, BORDER_CONSTANT, WarpSpec, plane_bytes};
use super::sheet::Sheet;
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input, kit};

const SRC: &str = "struct P { w: u32, h: u32, mode: u32, tint: f32, ink: vec4<f32> }
    @group(0) @binding(0) var<uniform> D: P;
    @group(0) @binding(1) var<storage, read> laid: array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read_write> o: array<vec4<f32>>;
    @compute @workgroup_size(16, 16)
    fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= D.w || id.y >= D.h) { return; }
        let i = id.y * D.w + id.x;
        let k = clamp(laid[i].w, 0.0, 1.0);
        if (k <= 0.0) { return; }
        let d = o[i];
        let own = laid[i].xyz / max(k, 1e-4);
        let c = D.ink.xyz + (own - D.ink.xyz) * (1.0 - D.tint);
        let a = k * D.ink.w;
        var rgb = d.xyz + (c - d.xyz) * a;
        if (D.mode == 1u) { rgb = 1.0 - (1.0 - d.xyz) * (1.0 - c * a); }
        if (D.mode == 2u) { rgb = min(d.xyz + c * a, vec3<f32>(1.0)); }
        o[i] = vec4<f32>(rgb, d.w);
    }
    @compute @workgroup_size(16, 16)
    fn over(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= D.w || id.y >= D.h) { return; }
        let i = id.y * D.w + id.x;
        o[i] = vec4<f32>(laid[i].xyz + o[i].xyz * (1.0 - laid[i].w), o[i].w);
    }";

#[derive(Debug, Clone, Deserialize)]
pub struct Copy {
    /// The sticker as its sheet laid it, cut from a picture file.
    pub sticker: Sheet,
    pub colour: [f32; 3],
    pub alpha: f32,
    /// Frame px to frame px (None: where it lay).
    #[serde(default)]
    pub warp: Option<WarpSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Echoes {
    pub copies: Vec<Copy>,
    /// 0 over, 1 screen, 2 add.
    pub blend: u32,
    pub tint: f32,
    #[serde(default)]
    pub over: Option<Sheet>,
}

impl Effect for Echoes {
    fn inputs(&self) -> Vec<Input> {
        self.copies.iter().map(|c| &c.sticker).chain(&self.over).flat_map(|s| s.inputs()).collect()
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let n = plane_bytes(w, h);
        let (src, out) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &out, w, h);
        let (lay, moved, small) = (cx.scratch("echo.lay", n), cx.scratch("echo.moved", n), cx.scratch("echo.small", n));
        let mut at = 0;
        let mut take = |s: &Sheet| {
            let from = at;
            at += s.inputs().len();
            &inputs[from..at]
        };
        let params = |c: [f32; 4]| {
            [f32::from_bits(w), f32::from_bits(h), f32::from_bits(self.blend), self.tint, c[0], c[1], c[2], c[3]]
        };
        for c in &self.copies {
            c.sticker.aside(cx, take(&c.sticker), &lay)?;
            let from = match &c.warp {
                None => &lay,
                Some(s) => {
                    let m = figure::inverse(&s.m);
                    match s.shrink {
                        Some([tw, th]) => {
                            figure::resize_area(cx, &lay, (w, h), &small, (tw, th));
                            warp(cx, &small, (tw, th), &moved, (w, h), &m, BORDER_CONSTANT, [0.0; 3]);
                        }
                        None => warp(cx, &lay, (w, h), &moved, (w, h), &m, BORDER_CONSTANT, [0.0; 3]),
                    }
                    &moved
                }
            };
            let [r, g, b] = c.colour;
            kit::pass(cx, ("fx_echoes", SRC), "copy", &params([r, g, b, c.alpha]), &[(1, from), (2, &out)], (w, h));
        }
        if let Some(s) = &self.over {
            s.aside(cx, take(s), &lay)?;
            kit::pass(cx, ("fx_echoes", SRC), "over", &params([0.0; 4]), &[(1, &lay), (2, &out)], (w, h));
        }
        cx.mark("echoes");
        Ok(Drawn::Dst)
    }
}
