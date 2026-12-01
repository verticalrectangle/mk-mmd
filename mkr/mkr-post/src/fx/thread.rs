//! thread: a cotton thread tied to a sheet's live sticker (mkmmd.thread.draw; SheetFx._thread). Python
//! (mkmmd.gpufx.thread) works out the thread's points as the CPU path does (its tie where the sheet lays the sticker,
//! its wave and lag) and, for its shadow and for the thread, the box it is drawn in and the cv2.polylines call
//! mkmmd.thread.coverage makes there (the points at SUPER times the size, in fixed point; the thickness). Here each is
//! drawn byte for byte as OpenCV draws it (fx/lines.rs), shrunk by area as cv2.resize does it (INTER_AREA by 2:
//! shaders/fx_thread.wgsl), blurred as cv2.GaussianBlur blurs the box (plane::blur) and laid over the picture in its
//! colour; the strength mixes the result in.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure;
use super::lines::{self, Segment};
use super::plane::{self, Area};
use super::{Ctx, Decoded, Drawn, Effect};

const SRC: &str = include_str!("../shaders/fx_thread.wgsl");
/// mkmmd.thread.SUPER: the line is drawn this many times larger and shrunk by area.
const SUPER: u32 = 2;

/// One mkmmd.thread._lay: the box (x0, y0, x1, y1, frame px) its coverage is worked out over, the polyline drawn there
/// (lines::Segment, 4 fractional bits, at SUPER times the box), the coverage's blur (cv2.GaussianBlur's sigma, px; 0:
/// none), its colour and alpha (float32).
#[derive(Debug, Clone, Deserialize)]
pub struct Lay {
    #[serde(rename = "box")]
    pub area: [u32; 4],
    pub segments: Vec<Segment>,
    pub blur: f64,
    pub color: [f32; 3],
    pub alpha: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Thread {
    /// The shadow (if any), then the thread.
    pub lays: Vec<Lay>,
    pub strength: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    bw: u32,
    bh: u32,
    x0: u32,
    y0: u32,
    alpha: f32,
    pad: f32,
    color: [f32; 4],
}

impl Effect for Thread {
    fn draw(&self, cx: &mut Ctx, _files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, w, h);
        for lay in &self.lays {
            let [x0, y0, x1, y1] = lay.area;
            let (bw, bh) = (x1 - x0, y1 - y0);
            let big = cx.scratch("thread.big", lines::mask_bytes(1, bw * SUPER, bh * SUPER));
            lines::draw(cx, &[&lay.segments[..]], 4, (bw * SUPER, bh * SUPER), &big);
            let at = Area::whole(bw, bh);
            let cov = cx.scratch("thread.cov", at.bytes());
            let c = lay.color;
            let u = cx.uniform(&Params { w, h, bw, bh, x0, y0, alpha: lay.alpha, pad: 0.0, color: [c[0], c[1], c[2], 0.0] });
            let lut = cx.lut.clone();
            let k = cx.kernel("fx_thread", SRC, "shrink");
            cx.pass(&k, &[(0, &u), (1, &big), (2, &lut), (3, &cov)], crate::gpu::tiles(bw, bh));
            if lay.blur > 0.0 {
                let tmp = cx.scratch("thread.tmp", at.bytes());
                plane::blur(cx, &cov, &cov, &tmp, &at, lay.blur);
            }
            let k = cx.kernel("fx_thread", SRC, "lay");
            cx.pass(&k, &[(0, &u), (4, &cov), (5, &dst)], crate::gpu::tiles(bw, bh));
        }
        if self.strength < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.strength);
        }
        Ok(Drawn::Dst)
    }
}
