//! A remap kept inside a figure or outside it: the keys that dress the figure, and how mkr-post masks it.

use anyhow::Result;
use mkr_post::fx::figure::{Edge as PostEdge, Shadow as PostShadow};
use mkr_post::fx::masked::Masking;
use serde::Deserialize;

use super::chk::Chk;
use super::parts::{self, Edge, Rgb, Shadow};
use super::{FrameFx, Fx, Mask, f32s};

/// How far past a figure's edge the hole it leaves is filled, px at 1080.
const HOLE_MARGIN: f64 = 1.5;

#[derive(Debug, Clone, Deserialize)]
pub struct Masked {
    pub mask: Option<Mask>,
    pub edge: Option<Edge>,
    pub shadow: Option<Shadow>,
    pub back: Option<Rgb>,
}

pub fn check(c: &mut Chk) -> Result<()> {
    c.mask(false)?;
    let given: Vec<&str> = ["edge", "shadow", "back"].into_iter().filter(|k| !c.is_none(k)).collect();
    if !given.is_empty() && c.is_none("mask") {
        return Err(c.fail(format_args!("{} dress the figure a `mask` keeps or remaps: give the mask and its objects", given.join(", "))));
    }
    if !c.is_none("back") && c.str("mask") != "figure" {
        return Err(c.fail("back is the colour under the figure a figure mask remaps (mask = \"figure\")"));
    }
    parts::edge(c)?;
    parts::shadow(c)?;
    c.colour_opt("back")
}

/// A collage's edge and drop shadow in an output's px.
pub fn edge(cx: &FrameFx, e: &Option<Edge>) -> Option<PostEdge> {
    e.as_ref().map(|e| PostEdge { color: f32s(e.color), width: e.width * cx.px })
}

pub fn shadow(cx: &FrameFx, s: &Option<Shadow>) -> Option<PostShadow> {
    let h = cx.wh()[1];
    s.as_ref().map(|s| PostShadow { color: f32s(s.color), offset: s.offset.map(|v| v * h), blur: s.blur * cx.px, alpha: s.alpha })
}

impl Masked {
    pub fn at(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Option<Masking>> {
        let Some(mask) = self.mask else { return Ok(None) };
        let (edge, shadow) = (edge(cx, &self.edge), shadow(cx, &self.shadow));
        let mut reach = HOLE_MARGIN * cx.px + edge.as_ref().map_or(0.0, |e| e.width);
        if let Some(s) = &shadow {
            reach += s.offset[0].hypot(s.offset[1]) + 2.5 * s.blur;
        }
        let mask = if mask == Mask::Figure { "figure" } else { "ground" };
        Ok(Some(Masking { figure: cx.figure(fx, 0, frame)?, mask: mask.into(), reach, edge, shadow, back: self.back.map(f32s) }))
    }
}
