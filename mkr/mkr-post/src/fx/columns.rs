//! columns: the melt, a game's screen wipe as a transition (mkmmd.core.wipe; mkmmd.cutfx.CutFx.melt_op gives each
//! column's place on this frame), and `hold`, which keeps the finished frame a melt shows (mkmmd.cutfx.CutFx.hold_op).
//! Drawn after the frame's effects on finished frames, in a pass that draws them in order: a picture slid down in
//! columns `width` px wide by whole pixels, the other above each column's top (shaders/fx_columns.wgsl). The kept
//! picture (`held`, kept by a `hold` op on frame `held_frame`) is the one slid down over this live frame (`over`: the
//! last frame before a cut, held still) or the one behind this frame sliding down (the wrap's frame 0). A frame drawn
//! alone has no kept picture: `incoming` (that frame's file) with `incoming_ops` (its frame effects) drawn on it first
//! stands in for it.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{copy, plane_bytes};
use super::{Ctx, Decoded, Drawn, Effect, Input, Op};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_columns.wgsl");
const UNPACK: &str = include_str!("../shaders/unpack.wgsl");

/// The kept picture's key and frame (or the file and ops standing in for it), whether it slides over this frame, the
/// columns' width (px) and each column's offset (px down).
#[derive(Debug, Clone, Deserialize)]
pub struct Columns {
    #[serde(default)]
    pub held: Option<String>,
    #[serde(default)]
    pub held_frame: i64,
    #[serde(default)]
    pub incoming: Option<String>,
    #[serde(default)]
    pub incoming_ops: Vec<Op>,
    #[serde(default)]
    pub over: bool,
    pub width: u32,
    pub offsets: Vec<i32>,
}

/// Keep the picture as it reaches this op (the frame finished: after its effects) under `key`, as of `frame`.
#[derive(Debug, Clone, Deserialize)]
pub struct Hold {
    pub key: String,
    pub frame: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    w: u32,
    h: u32,
    a: u32,
    b: u32,
}

impl Effect for Hold {
    fn draw(&self, cx: &mut Ctx, _inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (kept, _) = cx.held(&self.key, plane_bytes(w, h));
        let src = cx.src.clone();
        copy(cx, &src, &kept, w, h);
        cx.hold(&self.key, self.frame);
        Ok(Drawn::Src)
    }
}

impl Effect for Columns {
    fn inputs(&self) -> Vec<Input> {
        let mut v = Vec::new();
        if self.held.is_none() {
            if let Some(path) = &self.incoming {
                v.push(Input::Png(path.clone(), Kind::Picture));
                for op in &self.incoming_ops {
                    v.extend(op.effect().inputs());
                }
            }
        }
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        if self.width == 0 || self.offsets.is_empty() || (self.offsets.len() as u32) < w.div_ceil(self.width) {
            bail!("columns: {} offsets for columns {} px wide across {w} px", self.offsets.len(), self.width);
        }
        let bytes = plane_bytes(w, h);
        let groups = cx.tiles();
        let kept = match (&self.held, &self.incoming) {
            (Some(key), _) => {
                let (kept, at) = cx.held(key, bytes);
                if at != Some(self.held_frame) {
                    bail!("columns: frame {} is not kept under {key} (it holds {at:?}): the pass did not draw it first",
                          self.held_frame);
                }
                kept
            }
            (None, Some(path)) => stand_in(self, cx, path, inputs, bytes, groups)?,
            (None, None) => bail!("columns: neither a kept picture nor a file to stand in for it"),
        };
        let offsets = cx.table("columns.offsets", &self.offsets);
        let n = w.div_ceil(self.width);
        let u = cx.uniform(&Dims { w, h, a: self.width, b: n });
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let (top, back) = if self.over { (&kept, &src) } else { (&src, &kept) };
        let k = cx.kernel("fx_columns", SRC, "lay");
        cx.pass(&k, &[(0, &u), (1, top), (2, &dst), (3, back), (4, &offsets), (5, &src)], groups);
        Ok(Drawn::Dst)
    }
}

/// The kept picture as on a frame drawn alone: `path` unpacked, `incoming_ops` drawn on it (ping-pong, as the frame's).
fn stand_in(c: &Columns, cx: &mut Ctx, path: &str, inputs: &[Arc<Decoded>], bytes: u64, groups: (u32, u32))
            -> Result<wgpu::Buffer> {
    let (w, h) = (cx.w, cx.h);
    let packed = cx.upload(&Input::Png(path.to_owned(), Kind::Picture), &inputs[0]);
    let first = cx.scratch_at("columns_plate", 0, bytes);
    let unpack = cx.kernel("unpack", UNPACK, "unpack_picture");
    let dims = cx.uniform(&Dims { w, h, a: 0, b: 0 });
    let lut = cx.lut.clone();
    cx.pass(&unpack, &[(0, &dims), (1, &packed), (2, &lut), (3, &first)], groups);
    if c.incoming_ops.is_empty() {
        return Ok(first);
    }
    let pics = [first, cx.scratch_at("columns_plate", 1, bytes)];
    let mut cur = 0usize;
    let mut rest = &inputs[1..];
    for op in &c.incoming_ops {
        let n = op.effect().inputs().len();
        if rest.len() < n {
            bail!("columns: the kept picture's ops have fewer files than they name");
        }
        let (files, more) = rest.split_at(n);
        rest = more;
        let mut sub = Ctx {
            gpu: cx.gpu, enc: &mut *cx.enc, w, h, src: &pics[cur], dst: &pics[1 - cur], lut: cx.lut,
            levels: cx.levels, res: cx.res, stamps: None, staged: cx.staged,
        };
        if op.effect().draw(&mut sub, files)? == Drawn::Dst {
            cur = 1 - cur;
        }
    }
    Ok(pics[cur].clone())
}
