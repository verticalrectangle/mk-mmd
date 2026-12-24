//! What a part knows of its rig that a PMX cannot hold (`rig`'s model layers): shapes a joint's angle drives,
//! and a garment's simulation copy. Bones go by their PMX names.

use crate::part::Part;
use anyhow::{Result, ensure};
use glam::DVec3;
use std::collections::HashSet;

/// What an angle is measured between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measured {
    /// The bone's direction and `toward`, carried by the other bone.
    Angle,
    /// How far the bone has turned about `toward` relative to the other bone.
    Twist,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Driver {
    pub kind: Measured,
    pub bone: String,
    /// The bone that carries `toward`.
    pub on: String,
    /// The direction or the axis, at rest.
    pub toward: DVec3,
    /// Degrees where the shape begins and where it is whole; the first may be the larger.
    pub from: f64,
    pub to: f64,
}

/// A morph a joint's angle drives: a sleeve bunching in the crook of an arm.
#[derive(Clone, Debug, PartialEq)]
pub struct Fold {
    pub morph: String,
    /// The garment; it gives way to a cloth of that name.
    pub piece: Option<String>,
    pub driver: Driver,
}

/// A garment's copy for the cloth solver, and the skin it collides with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cloth {
    /// Unique in the model.
    pub name: String,
    /// The materials whose faces follow the simulated cloth.
    pub materials: Vec<String>,
    /// The bones the weights index.
    pub bones: Vec<String>,
    pub sim: Vec<DVec3>,
    pub collide: Vec<DVec3>,
    /// Facing out.
    pub sim_faces: Vec<[i32; 4]>,
    /// 0..1: how firmly a vertex stays where its weights carry it.
    pub pins: Vec<f32>,
    /// 0..1: the least the free cloth is held there.
    pub holds: Vec<f32>,
    /// Whether the vertex collides with the skin.
    pub collides: Vec<u8>,
    /// A row a vertex, a column a bone.
    pub sim_weights: Vec<f32>,
    pub collide_faces: Vec<[i32; 3]>,
    pub collide_weights: Vec<f32>,
    /// Mass, stiffness and the like, which a scene may override.
    pub settings: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layers {
    pub folds: Vec<Fold>,
    pub cloth: Vec<Cloth>,
}

impl Layers {
    /// Every part's layers, in part order; an error for a name two of them share.
    pub fn collect(parts: &[Part]) -> Result<Layers> {
        let (mut out, mut folds, mut cloths) = (Layers::default(), HashSet::new(), HashSet::new());
        for p in parts {
            for f in &p.layers.folds {
                ensure!(folds.insert(&f.morph), "part {}: folds '{}' is declared twice", p.name, f.morph);
                out.folds.push(f.clone());
            }
            for c in &p.layers.cloth {
                ensure!(cloths.insert(&c.name), "part {}: cloth '{}' is declared twice", p.name, c.name);
                out.cloth.push(c.clone());
            }
        }
        Ok(out)
    }

    /// The layers `k` times bigger about the origin: the cloths' points; angles stay.
    pub(crate) fn scale(&mut self, k: f64) {
        self.cloth.iter_mut().flat_map(|c| c.sim.iter_mut().chain(&mut c.collide)).for_each(|p| *p *= k);
    }
}
