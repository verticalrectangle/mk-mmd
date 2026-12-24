//! What a part builder hands to the assembler (`model/part.py`): meshes, materials, bones, rigid bodies and joints.
//!
//! Model space: metres, Z up, the character faces -Y, feet on z = 0, centred on x = 0; the character's LEFT is +X.
//! Bones, morphs and materials go by their PMX (Japanese) names.

use crate::layers::Layers;
use anyhow::{Result, ensure};
use glam::DVec3;
use image::RgbaImage;
pub use mk_geo::geo::PartMesh as Mesh;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SphereMode {
    #[default]
    None,
    Mul,
    Add,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// Unique in the model.
    pub name: String,
    pub name_en: String,
    /// sRGB 0..1 and alpha.
    pub diffuse: [f64; 4],
    pub specular: [f64; 3],
    pub shininess: f64,
    pub ambient: [f64; 3],
    /// Texture file names; empty for none.
    pub texture: String,
    pub toon: String,
    pub sphere: String,
    pub sphere_mode: SphereMode,
    pub double_sided: bool,
    /// The outline.
    pub edge: bool,
    pub edge_color: [f64; 4],
    pub edge_size: f64,
    pub drop_shadow: bool,
    pub self_shadow_map: bool,
    pub self_shadow: bool,
    /// For anything with a texture that is not opaque (lashes, blush, frills).
    pub alpha_blend: bool,
    pub comment: String,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: String::new(), name_en: String::new(), diffuse: [1.0; 4], specular: [0.0; 3], shininess: 5.0,
            ambient: [0.5; 3], texture: String::new(), toon: String::new(), sphere: String::new(),
            sphere_mode: SphereMode::None, double_sided: false, edge: true, edge_color: [0.1, 0.05, 0.05, 1.0],
            edge_size: 1.0, drop_shadow: true, self_shadow_map: true, self_shadow: true, alpha_blend: false,
            comment: String::new(),
        }
    }
}

/// A bone that takes a share of another's rotation or movement.
#[derive(Clone, Debug, PartialEq)]
pub struct Grant {
    pub parent: String,
    pub rotate: bool,
    pub translate: bool,
    pub ratio: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IkLink {
    pub bone: String,
    /// Lowest and highest angles (degrees, the numbers PMXEditor shows).
    pub limit: Option<[[f64; 3]; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ik {
    pub target: String,
    pub iterations: u32,
    /// Degrees an iteration.
    pub angle: f64,
    pub chain: Vec<IkLink>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub name: String,
    pub head: DVec3,
    /// None with `tail_bone` set, or for a leaf.
    pub tail: Option<DVec3>,
    /// Empty for the root.
    pub parent: String,
    pub name_en: String,
    /// The bone this one points at, instead of `tail`.
    pub tail_bone: String,
    pub visible: bool,
    pub movable: bool,
    pub rotatable: bool,
    pub deform: bool,
    /// PMX transform order.
    pub layer: i32,
    pub after_physics: bool,
    /// The one axis a twist bone turns about.
    pub fixed_axis: Option<DVec3>,
    /// The bone's own x and z axes (arms, fingers).
    pub local: Option<[DVec3; 2]>,
    pub grant: Option<Grant>,
    pub ik: Option<Ik>,
    /// The semantic name of a standard bone (arm.L, index1.L), else empty.
    pub semantic: String,
}

impl Default for Bone {
    fn default() -> Self {
        Bone {
            name: String::new(), head: DVec3::ZERO, tail: None, parent: String::new(), name_en: String::new(),
            tail_bone: String::new(), visible: true, movable: false, rotatable: true, deform: true, layer: 0,
            after_physics: false, fixed_axis: None, local: None, grant: None, ik: None, semantic: String::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Panel {
    Eye,
    Brow,
    Mouth,
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Morph {
    pub name: String,
    pub panel: Panel,
    pub name_en: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Sphere { radius: f64 },
    /// Half extents.
    Box { half: DVec3 },
    /// `height` between the centres of the round ends, along the body's own z.
    Capsule { radius: f64, height: f64 },
}

impl Shape {
    fn scaled(self, k: f64) -> Shape {
        match self {
            Shape::Sphere { radius } => Shape::Sphere { radius: radius * k },
            Shape::Box { half } => Shape::Box { half: half * k },
            Shape::Capsule { radius, height } => Shape::Capsule { radius: radius * k, height: height * k },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Follows its bone.
    Static,
    Dynamic,
    DynamicBone,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RigidBody {
    pub name: String,
    pub bone: String,
    pub shape: Shape,
    pub location: DVec3,
    /// XYZ Euler angles (rad).
    pub rotation: DVec3,
    pub mode: Mode,
    /// 0..15
    pub group: u8,
    /// A bit for every group this body passes through.
    pub no_collide: u16,
    pub mass: f64,
    /// Linear, angular.
    pub damping: [f64; 2],
    pub friction: f64,
    pub bounce: f64,
}

impl RigidBody {
    pub fn new(name: impl Into<String>, bone: impl Into<String>, shape: Shape, location: DVec3, rotation: DVec3) -> Self {
        RigidBody {
            name: name.into(), bone: bone.into(), shape, location, rotation, mode: Mode::Static, group: 0, no_collide: 0,
            mass: 1.0, damping: [0.5; 2], friction: 0.5, bounce: 0.0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joint {
    pub name: String,
    /// The rigid bodies it ties together.
    pub a: String,
    pub b: String,
    pub location: DVec3,
    pub rotation: DVec3,
    pub move_lo: DVec3,
    pub move_hi: DVec3,
    /// rad
    pub rot_lo: DVec3,
    pub rot_hi: DVec3,
    pub spring_move: DVec3,
    pub spring_rot: DVec3,
}

/// A texture made with the part; `file` is what the materials name.
#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    pub file: String,
    pub image: RgbaImage,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub name: String,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    /// The bones this part adds (the body adds the standard skeleton).
    pub bones: Vec<Bone>,
    pub morphs: Vec<Morph>,
    pub bodies: Vec<RigidBody>,
    pub joints: Vec<Joint>,
    /// Display frame and its bones.
    pub frames: Vec<(String, Vec<String>)>,
    pub textures: Vec<Texture>,
    /// What a PMX cannot hold: driven shapes, cloth copies.
    pub layers: Layers,
    /// What the builder has to say; a line that begins with `WARNING` counts as a warning.
    pub notes: Vec<String>,
}

impl Part {
    /// An error for a malformed part: shapes, indices, names, weights.
    pub fn check(&self) -> Result<()> {
        for m in &self.meshes {
            let (at, n) = (format!("{}/{}", self.name, m.name), m.verts.len());
            ensure!(m.verts.iter().all(|v| v.is_finite()), "{at}: verts must be finite (n, 3)");
            for f in m.faces.iter() {
                let twice = (1..f.len()).any(|i| f[..i].contains(&f[i]));
                ensure!(f.len() >= 3 && !twice && f.iter().all(|&v| (v as usize) < n), "{at}: bad face {:?}", &f[..f.len().min(6)]);
            }
            m.validate()?;
            let unknown: Vec<_> = m.mats.iter().filter(|x| !self.materials.iter().any(|y| y.name == **x)).collect();
            ensure!(unknown.is_empty() || self.materials.is_empty(), "{at}: materials {unknown:?} not declared by the part");
            for (b, w) in &m.weights {
                ensure!(w.iter().all(|w| w.is_finite() && *w >= 0.0), "{at}: weights for {b} must be (n,) >= 0");
            }
        }
        let names: HashSet<_> = self.bones.iter().map(|b| &b.name).collect();
        ensure!(names.len() == self.bones.len(), "{}: duplicate bone names", self.name);
        Ok(())
    }

    /// The part `k` times bigger about the origin (the floor under the figure). Angles, masses, springs and materials stay.
    pub fn scale(&mut self, k: f64) {
        for m in &mut self.meshes {
            m.verts.iter_mut().for_each(|v| *v *= k);
            m.morphs.iter_mut().flat_map(|(_, d)| d).for_each(|v| *v *= k);
        }
        for b in &mut self.bones {
            b.head *= k;
            b.tail = b.tail.map(|t| t * k);
        }
        for b in &mut self.bodies {
            b.shape = b.shape.scaled(k);
            b.location *= k;
        }
        for j in &mut self.joints {
            j.location *= k;
            j.move_lo *= k;
            j.move_hi *= k;
        }
        self.layers.scale(k);
    }
}
