//! What the frame effects on a shot's plate read: the plate for the cut's frame, and their layers through the shot's own
//! camera (cut/layers.rs `quad_items` names them). Grade A.

use crate::cut::portal::Sprite as Ref;
use crate::cut::{CutPlan, Shape};
use crate::fx::Reads;
use crate::fx::run::{Clip, Cover, Motion, Pixels, Seen, Shot, Stem};
use crate::fx::tiles::Sprite;
use anyhow::Result;
use mk_base::text::outline::Font;
use std::sync::Arc;

pub struct OnPlate<'a> {
    base: &'a dyn Reads,
    pub shot: &'a str,
}

/// The shots a quad opens on whose plates have frame effects of their own.
pub fn plates<'a>(cut: &'a CutPlan, base: &'a dyn Reads) -> Vec<OnPlate<'a>> {
    let mut out: Vec<OnPlate> = Vec::new();
    for ins in &cut.inserts {
        if let Shape::Quad(q) = &ins.shape
            && cut.reads.iter().any(|r| r.shots.as_ref().is_some_and(|s| s.contains(&q.shot)))
            && !out.iter().any(|p| p.shot == q.shot)
        {
            out.push(OnPlate { base, shot: &q.shot });
        }
    }
    out
}

impl OnPlate<'_> {
    fn key(&self, key: &str) -> String {
        format!("{key}@{}", self.shot)
    }
}

impl Reads for OnPlate<'_> {
    fn frame(&self, g: i64) -> Option<String> {
        self.base.plate(self.shot, g).ok()
    }
    fn figure(&self, key: &str, g: i64) -> Result<String> {
        self.base.figure(&self.key(key), g)
    }
    fn plate(&self, shot: &str, g: i64) -> Result<String> {
        self.base.plate(shot, g)
    }
    fn bare(&self, key: &str, g: i64) -> Result<String> {
        self.base.bare(key, g)
    }
    fn slot(&self, key: &str) -> usize {
        self.base.slot(&self.key(key))
    }
    fn point(&self, slot: usize, g: i64) -> Result<Seen> {
        self.base.point(slot, g)
    }
    fn cover(&self, key: &str, g: i64) -> Result<Cover<'_>> {
        self.base.cover(&self.key(key), g)
    }
    fn motion(&self, g: i64, block: f64) -> Result<Motion> {
        self.base.motion(g, block)
    }
    fn font(&self, name: Option<&str>) -> Result<Arc<Font>> {
        self.base.font(name)
    }
    fn font_file(&self, name: Option<&str>) -> Result<String> {
        self.base.font_file(name)
    }
    fn file(&self, path: &str) -> Result<String> {
        self.base.file(path)
    }
    fn sprites(&self, refs: &[Ref]) -> Result<Vec<Arc<Sprite>>> {
        self.base.sprites(refs)
    }
    fn photographs(&self, refs: &[Ref]) -> Result<Vec<String>> {
        self.base.photographs(refs)
    }
    fn halves(&self, file: &str) -> Result<[String; 2]> {
        self.base.halves(file)
    }
    fn clip(&self, name: &str) -> Result<Clip> {
        self.base.clip(name)
    }
    fn shot(&self, shot: &Shot) -> Result<(mkr_post::fx::footage::Clip, [u32; 2])> {
        self.base.shot(shot)
    }
    fn pixels(&self, clip: &Clip, index: u32) -> Result<Pixels<'_>> {
        self.base.pixels(clip, index)
    }
    fn drawn(&self, picture: &str, ops: Vec<mkr_post::fx::Op>, area: [u32; 4]) -> Result<Vec<[f32; 3]>> {
        self.base.drawn(picture, ops, area)
    }
    fn stem(&self, timeline: &str, stem: &str) -> Result<Stem<'_>> {
        self.base.stem(timeline, stem)
    }
    fn hold(&self, transition: usize, grip: Option<usize>, g: i64) -> Result<[f64; 2]> {
        self.base.hold(transition, grip, g)
    }
    fn put(&self, tag: &str, v: Vec<f32>) -> Result<String> {
        self.base.put(tag, v)
    }
}
