#![cfg(feature = "conspace")]
//! The `conspace` module against Blender 4.2's own conversions and blends (tests/blender/conspace_cases.py wrote
//! tests/data/conspace).

mod common;

use std::path::Path;

use mkr_rig::bone::{BoneRest, InheritScale, Parent, ParentTransform};
use mkr_rig::conspace::{BoneSpaces, ObjectSpaces, Space, blend, convert_bone, convert_object};
use mkr_rig::math::{DMat4, mat4_rows};
use serde::Deserialize;
use serde::de::DeserializeOwned;

const TOL: f64 = 2e-5;

#[derive(Deserialize)]
struct Bone {
    name: String,
    matrix_local: [f64; 16],
    length: f64,
    use_inherit_rotation: bool,
    inherit_scale: String,
    use_local_location: bool,
    use_connect: bool,
    parent_matrix_local: Option<[f64; 16]>,
    parent_matrix: Option<[f64; 16]>,
    matrix: [f64; 16],
}

impl Bone {
    fn rest(&self) -> BoneRest {
        BoneRest {
            matrix_local: mat4_rows(&self.matrix_local),
            length: self.length,
            inherit_rotation: self.use_inherit_rotation,
            inherit_scale: InheritScale::from_name(&self.inherit_scale).unwrap(),
            local_location: self.use_local_location,
            connected: self.use_connect,
        }
    }

    /// The bone's spaces, its parent at Blender's evaluated pose.
    fn spaces(&self, armature_world: DMat4) -> BoneSpaces {
        let rest = self.rest();
        let parent = self.parent_matrix_local.map(|r| (mat4_rows(&r), mat4_rows(&self.parent_matrix.unwrap())));
        let parent = ParentTransform::new(&rest, parent.as_ref().map(|(rest, pose)| Parent { rest, pose }));
        BoneSpaces { armature_world, rest: rest.matrix_local, parent }
    }
}

fn load<T: DeserializeOwned>(name: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/conspace").join(name);
    serde_json::from_slice(&common::read(&path).unwrap()).unwrap()
}

fn diff(a: &DMat4, b: &DMat4) -> f64 {
    (a.to_cols_array().iter().zip(b.to_cols_array().iter())).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn space(name: &str) -> Space {
    Space::from_name(name).unwrap()
}

#[derive(Deserialize)]
struct Conversion {
    #[serde(default)]
    bone: String,
    from: String,
    to: String,
    matrix: [f64; 16],
    result: [f64; 16],
}

#[derive(Deserialize)]
struct ConvertFile {
    armature_world: [f64; 16],
    bones: Vec<Bone>,
    conversions: Vec<Conversion>,
}

#[test]
fn bone_conversions_match_blender() {
    let mut worst = 0.0f64;
    let mut n = 0;
    for file in ["convert_scaled.json", "convert_sheared.json"] {
        let f: ConvertFile = load(file);
        let world = mat4_rows(&f.armature_world);
        for c in &f.conversions {
            let bone = f.bones.iter().find(|b| b.name == c.bone).unwrap();
            let got = convert_bone(&bone.spaces(world), None, &mat4_rows(&c.matrix), space(&c.from), space(&c.to)).unwrap();
            let want = mat4_rows(&c.result);
            let d = diff(&got, &want);
            assert!(d < TOL, "{file} {} {} -> {}: off by {d}\nours {got}\nblender {want}", c.bone, c.from, c.to);
            worst = worst.max(d);
            n += 1;
        }
    }
    println!("{n} bone conversions: largest difference {worst:.2e}");
}

#[derive(Deserialize)]
struct ObjectCase {
    name: String,
    matrix_basis: [f64; 16],
    parent_matrix_world: Option<[f64; 16]>,
    matrix_parent_inverse: Option<[f64; 16]>,
    conversions: Vec<Conversion>,
}

#[derive(Deserialize)]
struct ObjectsFile {
    objects: Vec<ObjectCase>,
}

#[test]
fn object_conversions_match_blender() {
    let f: ObjectsFile = load("objects.json");
    let mut worst = 0.0f64;
    for o in &f.objects {
        let spaces = match o.parent_matrix_world {
            Some(p) => ObjectSpaces::Parented(mat4_rows(&p) * mat4_rows(&o.matrix_parent_inverse.unwrap())),
            None => ObjectSpaces::Free(mat4_rows(&o.matrix_basis)),
        };
        for c in &o.conversions {
            let got = convert_object(&spaces, &mat4_rows(&c.matrix), space(&c.from), space(&c.to)).unwrap();
            let want = mat4_rows(&c.result);
            let d = diff(&got, &want);
            assert!(d < TOL, "{} {} -> {}: off by {d}\nours {got}\nblender {want}", o.name, c.from, c.to);
            worst = worst.max(d);
        }
    }
    println!("object conversions: largest difference {worst:.2e}");
}

#[test]
fn custom_space_is_an_error() {
    let spaces = ObjectSpaces::Free(DMat4::IDENTITY);
    assert!(convert_object(&spaces, &DMat4::IDENTITY, Space::World, Space::Custom).is_err());
    assert!(Space::from_name("SOMEWHERE").is_err());
}

#[derive(Deserialize)]
struct OwnerCase {
    owner: Bone,
    owner_space: String,
    target: Bone,
}

#[derive(Deserialize)]
struct ObjectOwner {
    target: Bone,
    matrix_world: [f64; 16],
}

#[derive(Deserialize)]
struct OwnerFile {
    armature_world: [f64; 16],
    bone_owners: Vec<OwnerCase>,
    object_owner: ObjectOwner,
}

/// Copy Transforms from a target in LOCAL_OWNER_ORIENT: the owner ends with the target's matrix in that space, taken as
/// a matrix of the owner's space.
#[test]
fn owner_orient_matches_blender() {
    let f: OwnerFile = load("owner_orient.json");
    let world = mat4_rows(&f.armature_world);
    let mut worst = 0.0f64;
    for c in &f.bone_owners {
        let owner = c.owner.spaces(world);
        let target_world = world * mat4_rows(&c.target.matrix);
        let m = convert_bone(&c.target.spaces(world), Some(&owner.rest), &target_world, Space::World, Space::LocalOwnerOrient)
            .unwrap();
        let owner_world = convert_bone(&owner, None, &m, space(&c.owner_space), Space::World).unwrap();
        let got = world.inverse() * owner_world;
        let want = mat4_rows(&c.owner.matrix);
        let d = diff(&got, &want);
        assert!(d < TOL, "owner {} in {}: off by {d}\nours {got}\nblender {want}", c.owner.name, c.owner_space);
        worst = worst.max(d);
    }
    let o = &f.object_owner;
    let target_world = world * mat4_rows(&o.target.matrix);
    let got = convert_bone(&o.target.spaces(world), None, &target_world, Space::World, Space::LocalOwnerOrient).unwrap();
    let want = mat4_rows(&o.matrix_world);
    let d = diff(&got, &want);
    assert!(d < TOL, "object owner: off by {d}\nours {got}\nblender {want}");
    worst = worst.max(d);
    println!("owner orient: largest difference {worst:.2e}");
}

#[derive(Deserialize)]
struct BlendObject {
    name: String,
    new: [f64; 16],
    results: Vec<[f64; 16]>,
}

#[derive(Deserialize)]
struct BlendBone {
    owner: String,
    new: [f64; 16],
    results: Vec<[f64; 16]>,
}

#[derive(Deserialize)]
struct BlendFile {
    influences: Vec<f64>,
    objects: Vec<BlendObject>,
    armature_world: [f64; 16],
    bones: Vec<BlendBone>,
}

/// Copy Transforms in world space at several influences: the owner's world matrix is the blend of its own (the
/// result at influence 0) and the target's.
#[test]
fn blend_matches_blender() {
    let f: BlendFile = load("blend.json");
    assert_eq!(f.influences[0], 0.0);
    let mut worst = 0.0f64;
    for o in &f.objects {
        let old = mat4_rows(&o.results[0]);
        let new = mat4_rows(&o.new);
        for (t, r) in f.influences.iter().zip(&o.results) {
            let got = blend(&old, &new, *t);
            let want = mat4_rows(r);
            let d = diff(&got, &want);
            assert!(d < TOL, "{} at {t}: off by {d}\nours {got}\nblender {want}", o.name);
            worst = worst.max(d);
        }
    }
    let world = mat4_rows(&f.armature_world);
    for b in &f.bones {
        let old = world * mat4_rows(&b.results[0]);
        let new = world * mat4_rows(&b.new);
        for (t, r) in f.influences.iter().zip(&b.results) {
            let got = world.inverse() * blend(&old, &new, *t);
            let want = mat4_rows(r);
            let d = diff(&got, &want);
            assert!(d < TOL, "{} at {t}: off by {d}\nours {got}\nblender {want}", b.owner);
            worst = worst.max(d);
        }
    }
    println!("blend: largest difference {worst:.2e}");
}

// Bit equality with Blender's 32-bit numbers: `bits_<family>_<k>.json` (see the case script for the layout).

mod bits {
    use super::*;
    use glam::Mat4;
    use mkr_rig::bone::{BoneRest32, Channels, Parent32, ParentTransform32, Rotation, matrix_basis_f32, mul_f32, pose_matrix_f32};
    use mkr_rig::conspace::{BoneSpaces32, blend_f32, convert_bone_f32};
    use mkr_rig::math::DVec3;

    const INHERIT: [&str; 6] = ["FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE", "NONE_LEGACY"];
    const SPACES: [Space; 4] = [Space::World, Space::Pose, Space::LocalWithParent, Space::Local];

    #[derive(Deserialize)]
    struct Bits {
        world: String,
        parent: Vec<i64>,
        inherit: Vec<usize>,
        flags: Vec<u32>,
        kind: Vec<u32>,
        target: Vec<i64>,
        bones: String,
        conv_bone: Vec<usize>,
        conv_from: Vec<usize>,
        conv_to: Vec<usize>,
        conv: String,
    }

    fn hex_floats(s: &str) -> Vec<f32> {
        (0..s.len() / 8)
            .map(|i| {
                let b: Vec<u8> = (0..4).map(|k| u8::from_str_radix(&s[i * 8 + k * 2..i * 8 + k * 2 + 2], 16).unwrap()).collect();
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    fn rows32(r: &[f32]) -> Mat4 {
        Mat4::from_cols_array(&r[..16].try_into().unwrap()).transpose()
    }

    fn steps(a: &Mat4, b: &Mat4) -> u32 {
        a.to_cols_array()
            .iter()
            .zip(b.to_cols_array().iter())
            .map(|(x, y)| (x.to_bits() as i32 as i64 - y.to_bits() as i32 as i64).unsigned_abs() as u32)
            .max()
            .unwrap()
    }

    /// Per family: each conversion pair, and each kind of constrained bone (Blender's own parent and target matrices
    /// fed in, so each case is one step), bit-compared.
    #[test]
    fn spaces_and_blend_bit_equal_blender() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/conspace");
        let mut tally: std::collections::BTreeMap<String, (usize, usize, u32)> = Default::default();
        let mut count = |key: String, s: u32| {
            let e = tally.entry(key).or_default();
            e.0 += (s == 0) as usize;
            e.1 += 1;
            e.2 = e.2.max(s);
        };
        for family in ["near", "far", "scaled"] {
            for k in 0.. {
                let path = dir.join(format!("bits_{family}_{k}.json"));
                if !common::exists(&path) {
                    break;
                }
                let f: Bits = serde_json::from_slice(&common::read(&path).unwrap()).unwrap();
                let world = rows32(&hex_floats(&f.world));
                let floats = hex_floats(&f.bones);
                let per = floats.len() / f.parent.len();
                let row = |i: usize| &floats[i * per..(i + 1) * per];
                let d = |s: &[f32]| s.iter().map(|&v| v as f64).collect::<Vec<_>>();
                let rests: Vec<BoneRest32> = (0..f.parent.len())
                    .map(|i| {
                        let r = row(i);
                        let rest = BoneRest {
                            matrix_local: mat4_rows(&d(&r[13..29]).try_into().unwrap()),
                            length: r[12] as f64,
                            inherit_rotation: f.flags[i] & 1 != 0,
                            inherit_scale: InheritScale::from_name(INHERIT[f.inherit[i]]).unwrap(),
                            local_location: f.flags[i] & 2 != 0,
                            connected: f.flags[i] & 4 != 0,
                        };
                        BoneRest32::new(&rest, &d(&r[0..9]).try_into().unwrap(), d(&r[9..12]).try_into().unwrap())
                    })
                    .collect();
                let blender = |i: usize| rows32(&row(i)[40..56]);
                let blender_poses: Vec<Mat4> = (0..f.parent.len()).map(blender).collect();
                let parent_of = |i: usize| {
                    (f.parent[i] >= 0).then(|| {
                        let p = f.parent[i] as usize;
                        Parent32 { rest: &rests[p], pose: &blender_poses[p] }
                    })
                };
                let spaces = |i: usize| {
                    BoneSpaces32::new(world, rests[i].matrix_local, ParentTransform32::new(&rests[i], parent_of(i)))
                };
                for i in 0..f.parent.len() {
                    let r = row(i);
                    let channels = Channels {
                        location: DVec3::new(r[29] as f64, r[30] as f64, r[31] as f64),
                        rotation: Rotation::Quaternion([r[32] as f64, r[33] as f64, r[34] as f64, r[35] as f64]),
                        scale: DVec3::new(r[36] as f64, r[37] as f64, r[38] as f64),
                    };
                    let before = pose_matrix_f32(&rests[i], parent_of(i), &matrix_basis_f32(&channels, rests[i].connected));
                    let sp = spaces(i);
                    // The constraint stack's input (world) and its result taken back to pose space.
                    let owner_world = mul_f32(&world, &before);
                    let result_world = match f.kind[i] {
                        0 | 1 => owner_world,
                        2 => {
                            let t = f.target[i] as usize;
                            blend_f32(&owner_world, &mul_f32(&world, &blender_poses[t]), r[39])
                        }
                        _ => {
                            let t = f.target[i] as usize;
                            let target = convert_bone_f32(&spaces(t), None, &mul_f32(&world, &blender_poses[t]), Space::World, Space::Pose).unwrap();
                            convert_bone_f32(&sp, None, &target, Space::Pose, Space::World).unwrap()
                        }
                    };
                    let mut pose = if f.kind[i] == 0 { before } else { mul_f32(&sp.armature_world_inverse, &result_world) };
                    if f.kind[i] != 0 && rests[i].connected {
                        pose.w_axis = before.w_axis.truncate().extend(pose.w_axis.w);
                    }
                    let kind = ["no constraint", "muted constraint", "Copy Transforms world, influence < 1", "Copy Transforms pose"];
                    count(format!("{family}: {}", kind[f.kind[i] as usize]), steps(&pose, &blender(i)));
                }
                let conv = hex_floats(&f.conv);
                for (n, &b) in f.conv_bone.iter().enumerate() {
                    let (from, to) = (SPACES[f.conv_from[n]], SPACES[f.conv_to[n]]);
                    let m = rows32(&conv[n * 32..]);
                    let want = rows32(&conv[n * 32 + 16..]);
                    let got = convert_bone_f32(&spaces(b), None, &m, from, to).unwrap();
                    count(format!("{family}: {from:?} -> {to:?}"), steps(&got, &want));
                }
            }
        }
        let mut bad = Vec::new();
        for (key, (eq, n, worst)) in &tally {
            println!("{key}: {eq} of {n} bit-equal (largest difference {worst} float steps)");
            if eq != n {
                bad.push(key.clone());
            }
        }
        assert!(bad.is_empty(), "not bit-equal: {bad:?}");
    }
}
