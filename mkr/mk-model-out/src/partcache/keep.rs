//! A part as bytes: every field one after another, lists with their length before them, textures as PNG.

use anyhow::{Context, Result, bail, ensure};
use glam::{DVec2, DVec3};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder, RgbaImage};
use mk_geo::geo::Faces;
use mk_model_core::layers::{Cloth, Driver, Fold, Layers, Measured};
use mk_model_core::part::{
    Bone, Grant, Ik, IkLink, Joint, Material, Mesh, Mode, Morph, Panel, Part, RigidBody, Shape, SphereMode, Texture,
};
use rayon::prelude::*;

/// Goes with every change of what is written here.
const VERSION: &[u8; 8] = b"mkpart01";

trait Keep: Sized {
    fn put(&self, to: &mut Vec<u8>);
    fn get(from: &mut &[u8]) -> Result<Self>;
}

fn take<'a>(from: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, rest) = from.split_at_checked(n).context("the entry ends early")?;
    *from = rest;
    Ok(head)
}

/// Values whose bytes are kept as they are, whole lists at once.
macro_rules! raw {
    ($($t:ty)*) => {$(
        impl Keep for $t {
            fn put(&self, to: &mut Vec<u8>) {
                to.extend_from_slice(bytemuck::bytes_of(self));
            }
            fn get(from: &mut &[u8]) -> Result<Self> {
                Ok(bytemuck::pod_read_unaligned(take(from, size_of::<$t>())?))
            }
        }
        impl Keep for Vec<$t> {
            fn put(&self, to: &mut Vec<u8>) {
                self.len().put(to);
                to.extend_from_slice(bytemuck::cast_slice(self));
            }
            fn get(from: &mut &[u8]) -> Result<Self> {
                let n = usize::get(from)?;
                let bytes = take(from, n.checked_mul(size_of::<$t>()).context("a list too long")?)?;
                let mut out = vec![<$t as bytemuck::Zeroable>::zeroed(); n];
                bytemuck::cast_slice_mut(&mut out).copy_from_slice(bytes);
                Ok(out)
            }
        }
    )*};
}
raw!(u8 u16 u32 i32 u64 f32 f64 DVec2 DVec3 [u32; 2] [i32; 3] [i32; 4] [f64; 2] [f64; 3] [f64; 4] [DVec3; 2] [[f64; 3]; 2]);

macro_rules! lists {
    ($($t:ty),*) => {$(
        impl Keep for Vec<$t> {
            fn put(&self, to: &mut Vec<u8>) {
                self.len().put(to);
                self.iter().for_each(|v| v.put(to));
            }
            fn get(from: &mut &[u8]) -> Result<Self> {
                let n = usize::get(from)?;
                (0..n).map(|_| Keep::get(from)).collect()
            }
        }
    )*};
}
lists!(
    String, Mesh, Material, Bone, Morph, RigidBody, Joint, IkLink, Fold, Cloth, (String, Vec<f64>), (String, Vec<DVec3>),
    (String, Vec<String>), ([u32; 2], f64)
);

impl Keep for usize {
    fn put(&self, to: &mut Vec<u8>) {
        (*self as u64).put(to);
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        Ok(usize::try_from(u64::get(from)?)?)
    }
}

impl Keep for bool {
    fn put(&self, to: &mut Vec<u8>) {
        to.push(*self as u8);
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        Ok(u8::get(from)? != 0)
    }
}

impl Keep for String {
    fn put(&self, to: &mut Vec<u8>) {
        self.len().put(to);
        to.extend_from_slice(self.as_bytes());
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        let n = usize::get(from)?;
        Ok(std::str::from_utf8(take(from, n)?)?.to_owned())
    }
}

impl<T: Keep> Keep for Option<T> {
    fn put(&self, to: &mut Vec<u8>) {
        self.is_some().put(to);
        if let Some(v) = self {
            v.put(to);
        }
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        bool::get(from)?.then(|| T::get(from)).transpose()
    }
}

impl<A: Keep, B: Keep> Keep for (A, B) {
    fn put(&self, to: &mut Vec<u8>) {
        self.0.put(to);
        self.1.put(to);
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        Ok((A::get(from)?, B::get(from)?))
    }
}

/// Choices without anything in them, by their place in the list.
macro_rules! choices {
    ($($t:ty: $($v:ident)*;)*) => {$(
        impl Keep for $t {
            fn put(&self, to: &mut Vec<u8>) {
                let all = [$(<$t>::$v),*];
                to.push(all.iter().position(|v| v == self).unwrap_or(all.len()) as u8);
            }
            fn get(from: &mut &[u8]) -> Result<Self> {
                [$(<$t>::$v),*].get(usize::from(u8::get(from)?)).copied().context("a choice that is not known")
            }
        }
    )*};
}
choices! {
    SphereMode: None Mul Add;
    Panel: Eye Brow Mouth Other;
    Mode: Static Dynamic DynamicBone;
    Measured: Angle Twist;
}

macro_rules! fields {
    ($($t:ident { $($f:ident)* })*) => {$(
        impl Keep for $t {
            fn put(&self, to: &mut Vec<u8>) {
                let $t { $($f),* } = self;
                $($f.put(to);)*
            }
            fn get(from: &mut &[u8]) -> Result<Self> {
                Ok($t { $($f: Keep::get(from)?),* })
            }
        }
    )*};
}
fields! {
    Faces { flat ends }
    Mesh { name verts faces uv face_mat mats weights morphs normals sharp subsurf crease smooth }
    Material {
        name name_en diffuse specular shininess ambient texture toon sphere sphere_mode double_sided edge edge_color edge_size
        drop_shadow self_shadow_map self_shadow alpha_blend comment
    }
    Grant { parent rotate translate ratio }
    IkLink { bone limit }
    Ik { target iterations angle chain }
    Bone {
        name head tail parent name_en tail_bone visible movable rotatable deform layer after_physics fixed_axis local grant ik
        semantic
    }
    Morph { name panel name_en }
    RigidBody { name bone shape location rotation mode group no_collide mass damping friction bounce }
    Joint { name a b location rotation move_lo move_hi rot_lo rot_hi spring_move spring_rot }
    Driver { kind bone on toward from to }
    Fold { morph piece driver }
    Cloth { name materials bones sim collide sim_faces pins holds collides sim_weights collide_faces collide_weights settings }
    Layers { folds cloth }
}

impl Keep for serde_json::Map<String, serde_json::Value> {
    fn put(&self, to: &mut Vec<u8>) {
        serde_json::Value::Object(self.clone()).to_string().put(to);
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        Ok(serde_json::from_str(&String::get(from)?)?)
    }
}

impl Keep for Shape {
    fn put(&self, to: &mut Vec<u8>) {
        match self {
            Shape::Sphere { radius } => (0u8, *radius).put(to),
            Shape::Box { half } => (1u8, *half).put(to),
            Shape::Capsule { radius, height } => (2u8, [*radius, *height]).put(to),
        }
    }
    fn get(from: &mut &[u8]) -> Result<Self> {
        Ok(match u8::get(from)? {
            0 => Shape::Sphere { radius: f64::get(from)? },
            1 => Shape::Box { half: DVec3::get(from)? },
            2 => {
                let [radius, height] = Keep::get(from)?;
                Shape::Capsule { radius, height }
            }
            _ => bail!("a shape that is not known"),
        })
    }
}

fn packed(im: &RgbaImage) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let to = PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Sub);
    to.write_image(im, im.width(), im.height(), ExtendedColorType::Rgba8)?;
    Ok(out)
}

pub(super) fn write(p: &Part, info: &[u8]) -> Result<Vec<u8>> {
    let Part { name, meshes, materials, bones, morphs, bodies, joints, frames, textures, layers, notes } = p;
    let pictures = textures.par_iter().map(|t| packed(&t.image)).collect::<Result<Vec<_>>>()?;
    let mut to = VERSION.to_vec();
    name.put(&mut to);
    meshes.put(&mut to);
    materials.put(&mut to);
    bones.put(&mut to);
    morphs.put(&mut to);
    bodies.put(&mut to);
    joints.put(&mut to);
    frames.put(&mut to);
    layers.put(&mut to);
    notes.put(&mut to);
    info.to_vec().put(&mut to);
    textures.len().put(&mut to);
    for (t, png) in textures.iter().zip(&pictures) {
        t.file.put(&mut to);
        png.put(&mut to);
    }
    Ok(to)
}

pub(super) fn read(mut from: &[u8]) -> Result<(Part, Vec<u8>)> {
    let from = &mut from;
    ensure!(take(from, VERSION.len())? == VERSION, "an entry of another version");
    let mut part = Part {
        name: Keep::get(from)?,
        meshes: Keep::get(from)?,
        materials: Keep::get(from)?,
        bones: Keep::get(from)?,
        morphs: Keep::get(from)?,
        bodies: Keep::get(from)?,
        joints: Keep::get(from)?,
        frames: Keep::get(from)?,
        layers: Keep::get(from)?,
        notes: Keep::get(from)?,
        textures: Vec::new(),
    };
    let info = Keep::get(from)?;
    let n = usize::get(from)?;
    let packed = (0..n).map(|_| Ok((String::get(from)?, Vec::<u8>::get(from)?))).collect::<Result<Vec<_>>>()?;
    let picture = |(file, png): (String, Vec<u8>)| {
        let image = image::load_from_memory_with_format(&png, image::ImageFormat::Png)?.into_rgba8();
        Ok(Texture { file, image })
    };
    part.textures = packed.into_par_iter().map(picture).collect::<Result<_>>()?;
    Ok((part, info))
}
