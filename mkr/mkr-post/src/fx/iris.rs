//! iris: another shot (or a clip's frame) through a round opening (iris.draw; shaders/fx_iris.wgsl): the picture
//! scaled to the circle, the glass of its rim (colours pulled apart, darker, two glints), an edge round it.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::cut::Stroke;
use super::vsticker::Video;
use super::kit::{self, Plate, Source};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_iris", include_str!("../shaders/fx_iris.wgsl"));
const MIN_RADIUS: f64 = 0.5;

/// The rim's glass: how wide it is (a share of the radius), how far its colours part (px), how dark it grows and to
/// which colour, its glints' colour.
#[derive(Debug, Clone, Deserialize)]
pub struct Rim {
    pub width: f64,
    pub fringe: f64,
    pub dark: f64,
    pub color: [f32; 3],
    pub light: [f32; 3],
}

/// The opening (iris.circle): its centre and radius (px), the inner picture scaled by `k` with its middle at
/// `at` (px), how strong the glints are.
#[derive(Debug, Clone, Deserialize)]
pub struct Iris {
    pub centre: [f64; 2],
    pub radius: f64,
    pub k: f64,
    pub at: [f64; 2],
    pub glint: f64,
    #[serde(default)]
    pub rim: Option<Rim>,
    #[serde(default)]
    pub edge: Option<Stroke>,
    #[serde(default)]
    pub plate: Plate,
    #[serde(default)]
    pub clip: Option<Video>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    rim: u32,
    pad: u32,
    centre: [f32; 2],
    r: f32,
    edge: f32,
    inner: f32,
    scale: f32,
    fringe: f32,
    dark: f32,
    glint: f32,
    line: f32,
    thick: f32,
    reach: f32,
    edge_colour: [f32; 4],
    colour: [f32; 4],
    light: [f32; 4],
}

impl Effect for Iris {
    fn inputs(&self) -> Vec<Input> {
        match &self.clip {
            Some(c) => vec![c.part.input()],
            None => self.plate.inputs(),
        }
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.radius < MIN_RADIUS {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let mut pic = match &self.clip {
            Some(c) if c.size == [w, h] => c.draw(cx, &files[0])?,
            Some(c) => bail!("iris: a clip's picture of {:?} for a {w} x {h} frame", c.size),
            None => self.plate.draw(cx, files)?,
        };
        if self.k != 1.0 || self.at != [(w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0] {
            pic = kit::warp_scaled(cx, &pic, self.at, self.k, 0);
        }
        let r = self.radius;
        let rim = self.rim.clone().unwrap_or(Rim { width: 1.0, fringe: 0.0, dark: 0.0, color: [0.0; 3], light: [0.0; 3] });
        let inner = r * (1.0 - rim.width);
        let line = inner + 0.8 * (r - inner);
        let thick = (0.1 * (r - inner)).max(1.2);
        let p = Params {
            w, h, rim: self.rim.is_some() as u32, pad: 0, centre: self.centre.map(|v| v as f32), r: r as f32,
            edge: self.edge.map_or(-1.0, |e| e.width as f32), inner: inner as f32, scale: (1.0 / (r * rim.width)) as f32,
            fringe: rim.fringe as f32, dark: rim.dark as f32, glint: self.glint as f32, line: line as f32,
            thick: thick as f32, reach: (thick * 3.0).min(line - inner) as f32,
            edge_colour: kit::v4(self.edge.map_or([0.0; 3], |e| e.color)), colour: kit::v4(rim.color), light: kit::v4(rim.light),
        };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "iris", &p, &[(1, &src), (2, &dst), (3, &pic)], (w, h));
        Ok(Drawn::Dst)
    }
}
