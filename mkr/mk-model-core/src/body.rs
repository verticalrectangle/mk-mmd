//! What the body tells the parts built on it (`Part.info` of the body in Python).

use crate::skeleton::Landmarks;
use glam::{DVec2, DVec3, dvec3};
use std::f64::consts::TAU;

/// The ellipse the head's neck is built on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seam {
    pub z: f64,
    pub center: DVec2,
    /// Half width and half depth.
    pub rx: f64,
    pub ry: f64,
}

impl Seam {
    /// `n` points: point k at k / n of a turn from the front (-Y) towards +X.
    pub fn ring(&self, n: usize) -> Vec<DVec3> {
        let at = |k| TAU * k as f64 / n as f64;
        (0..n).map(|k| dvec3(self.center.x + self.rx * at(k).sin(), self.center.y - self.ry * at(k).cos(), self.z)).collect()
    }

    /// How far out a point stands across the ellipse: 1 on it.
    pub fn rho(&self, p: DVec3) -> f64 {
        ((p.x - self.center.x) / self.rx).hypot((p.y - self.center.y) / self.ry)
    }

    /// The horizontal way out of the ellipse at a point.
    pub fn out(&self, p: DVec3) -> DVec3 {
        dvec3((p.x - self.center.x) / (self.rx * self.rx), (p.y - self.center.y) / (self.ry * self.ry), 0.0)
    }
}

/// The skin's colours (sRGB 0..1) and material numbers, which the face continues.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub base: DVec3,
    pub blush: DVec3,
    pub blush_knee: DVec3,
    pub nail: DVec3,
    pub crease: DVec3,
    pub neck_shadow: DVec3,
    pub outline: DVec3,
    /// The shade, times the lit colour.
    pub shade: DVec3,
    /// Where on the ramp the shade starts, and how wide the step into it is.
    pub toon_edge: f64,
    pub toon_soft: f64,
    pub ambient: DVec3,
    pub specular: DVec3,
    pub shininess: f64,
    /// The share of `blush_knee` in the base everywhere.
    pub flush: f64,
    /// The shadow under the jaw: metres it reaches down from the seam, and how much of it there is.
    pub shadow_height: f64,
    pub shadow_strength: f64,
}

impl Look {
    /// The skin away from any mark: what the face matches.
    pub fn tone(&self) -> DVec3 {
        self.base * (1.0 - self.flush) + self.blush_knee * self.flush
    }
}

/// `[proportions.sections.foot]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foot {
    pub length: f64,
    pub width: f64,
    /// The sole's height: the shoe's inner floor.
    pub inner_floor_z: f64,
    /// The shoe's front and back.
    pub shoe_y: [f64; 2],
    /// The leg's centre line round the heel.
    pub bend_radius: f64,
    pub path_z: f64,
}

/// A cut of the torso.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub z: f64,
    pub half_width: f64,
    pub front: f64,
    pub back: f64,
}

/// The regions a skin divides into, by the bones that own it.
pub const REGIONS: [&str; 7] = ["torso", "neck", "head", "shoulder", "arm", "hand", "leg"];

#[derive(Clone, Debug, PartialEq)]
pub struct BodyInfo {
    /// The bones' heads, and `toe_end`, `tail_root`, `bust_front`.
    pub landmarks: Landmarks,
    /// Out of the skin at `tail_root`.
    pub tail_normal: DVec3,
    pub neck: Seam,
    pub look: Look,
    /// File names of the skin's texture and toon ramp.
    pub texture: String,
    pub toon: String,
    pub torso: Vec<Cut>,
    /// The vertices each of [`REGIONS`] owns.
    pub regions: [Vec<u32>; 7],
    /// The left hand: along it, across it towards the little finger, out of the palm.
    pub hand: [DVec3; 3],
    pub foot: Foot,
}
