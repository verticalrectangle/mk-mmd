#![cfg(feature = "bone")]
//! The `bone` module against Blender 4.2's own pose matrices (tests/blender/bone_cases.py wrote tests/data/bone).

mod common;

use std::path::Path;

use mkr_rig::bone::{
    BoneRest, Channels, InheritScale, Parent, ParentTransform, Rotation, basis_from_pose, head_tail, matrix_basis,
};
use mkr_rig::math::{DMat4, DVec3, mat4_rows};
use serde::Deserialize;

#[derive(Deserialize)]
struct Bone {
    name: String,
    parent: Option<usize>,
    matrix_local: [f64; 16],
    length: f64,
    use_inherit_rotation: bool,
    inherit_scale: String,
    use_local_location: bool,
    use_connect: bool,
}

#[derive(Deserialize)]
struct Chan {
    rotation_mode: String,
    location: [f64; 3],
    rotation_quaternion: [f64; 4],
    rotation_euler: [f64; 3],
    rotation_axis_angle: [f64; 4],
    scale: [f64; 3],
}

#[derive(Deserialize)]
struct Pose {
    channels: Vec<Chan>,
    matrix_basis: Vec<[f64; 16]>,
    matrix: Vec<[f64; 16]>,
    head: Vec<[f64; 3]>,
    tail: Vec<[f64; 3]>,
}

#[derive(Deserialize)]
struct Rig {
    bones: Vec<Bone>,
    poses: Vec<Pose>,
}

const TOL: f64 = 2e-5;

fn mat_diff(a: &DMat4, b: &DMat4) -> f64 {
    (a.to_cols_array().iter().zip(b.to_cols_array().iter())).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn vec_diff(a: DVec3, b: [f64; 3]) -> f64 {
    (a - DVec3::from(b)).abs().max_element()
}

fn rigs() -> Vec<(String, Rig)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/bone");
    let mut out: Vec<_> = common::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("rig_")))
        .map(|p| (p.display().to_string(), serde_json::from_slice(&common::read(&p).unwrap()).unwrap()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!out.is_empty());
    out
}

fn rest(b: &Bone) -> BoneRest {
    BoneRest {
        matrix_local: mat4_rows(&b.matrix_local),
        length: b.length,
        inherit_rotation: b.use_inherit_rotation,
        inherit_scale: InheritScale::from_name(&b.inherit_scale).unwrap(),
        local_location: b.use_local_location,
        connected: b.use_connect,
    }
}

fn channels(c: &Chan) -> Channels {
    Channels {
        location: DVec3::from(c.location),
        rotation: Rotation::from_mode(&c.rotation_mode, c.rotation_quaternion, c.rotation_euler, c.rotation_axis_angle)
            .unwrap(),
        scale: DVec3::from(c.scale),
    }
}

/// Every bone of every pose, its basis from its channels and its pose matrix from its chain computed here, against
/// Blender's; and the basis back from the pose matrix.
#[test]
fn pose_matrices_match_blender() {
    let (mut worst_basis, mut worst_pose, mut worst_trip, mut worst_blender_trip) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut count = 0;
    for (file, rig) in rigs() {
        let rests: Vec<BoneRest> = rig.bones.iter().map(rest).collect();
        for (p, pose) in rig.poses.iter().enumerate() {
            let mut ours: Vec<DMat4> = Vec::with_capacity(rig.bones.len());
            for (i, bone) in rig.bones.iter().enumerate() {
                let what = format!("{file} pose {p} bone {}", bone.name);
                let basis = matrix_basis(&channels(&pose.channels[i]), bone.use_connect);
                let d = mat_diff(&basis, &mat4_rows(&pose.matrix_basis[i]));
                assert!(d < TOL, "{what}: matrix_basis off by {d}");
                worst_basis = worst_basis.max(d);

                let parent = bone.parent.map(|j| {
                    assert!(j < i);
                    Parent { rest: &rests[j].matrix_local, pose: &ours[j] }
                });
                let transform = ParentTransform::new(&rests[i], parent);
                let m = transform.apply(&basis);
                let blender = mat4_rows(&pose.matrix[i]);
                let d = mat_diff(&m, &blender);
                assert!(d < TOL, "{what} ({:?} {:?}): matrix off by {d}\nours {m}\nblender {blender}", bone.inherit_scale, bone.use_inherit_rotation);
                worst_pose = worst_pose.max(d);

                let (head, tail) = head_tail(&m, bone.length);
                let d = vec_diff(head, pose.head[i]).max(vec_diff(tail, pose.tail[i]));
                assert!(d < TOL, "{what}: head or tail off by {d}");
                worst_pose = worst_pose.max(d);

                let back = transform.inverse().apply(&m);
                let d = mat_diff(&back, &basis);
                assert!(d < 1e-9, "{what}: round trip off by {d}");
                worst_trip = worst_trip.max(d);

                // The inverse on Blender's own matrices: the parent's and the bone's pose give back its basis.
                let blender_parent = bone.parent.map(|j| mat4_rows(&pose.matrix[j]));
                let back = basis_from_pose(
                    &rests[i],
                    bone.parent.map(|j| Parent { rest: &rests[j].matrix_local, pose: blender_parent.as_ref().unwrap() }),
                    &blender,
                );
                let mut want = mat4_rows(&pose.matrix_basis[i]);
                if bone.use_connect {
                    // Blender's basis leaves out a connected bone's location; the pose-to-bone conversion has it.
                    want.w_axis = back.w_axis;
                }
                let d = mat_diff(&back, &want);
                assert!(d < TOL, "{what}: basis from Blender's pose off by {d}");
                worst_blender_trip = worst_blender_trip.max(d);

                ours.push(m);
                count += 1;
            }
        }
    }
    println!(
        "{count} bones: basis {worst_basis:.2e}, pose {worst_pose:.2e}, round trip {worst_trip:.2e}, basis from Blender's pose {worst_blender_trip:.2e}"
    );
}

// Bit equality with Blender's 32-bit numbers: `bits_<family>_<k>.json` (see the case script for the layout).

use mkr_rig::bone::{BoneRest32, Parent32, head_tail_f32, matrix_basis_f32, pose_matrix_f32};

const INHERIT: [&str; 6] = ["FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE", "NONE_LEGACY"];
const ROTATION: [&str; 8] = ["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "AXIS_ANGLE"];
const FAMILIES: [&str; 9] =
    ["full", "full_far", "full_quarter", "euler", "axis_angle", "scale_modes", "hinge", "no_local_location", "connected"];

#[derive(Deserialize)]
struct Bits {
    parent: Vec<i64>,
    mode: Vec<usize>,
    inherit: Vec<usize>,
    flags: Vec<u32>,
    floats: String,
}

fn hex_floats(s: &str) -> Vec<f32> {
    (0..s.len() / 8)
        .map(|i| {
            let b: Vec<u8> = (0..4).map(|k| u8::from_str_radix(&s[i * 8 + k * 2..i * 8 + k * 2 + 2], 16).unwrap()).collect();
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
        .collect()
}

fn rows32(r: &[f32]) -> glam::Mat4 {
    glam::Mat4::from_cols_array(&r[..16].try_into().unwrap()).transpose()
}

/// The largest difference in float steps between two lists of numbers (0: every bit equal, the sign of zero included).
fn steps(a: &[f32], b: &[f32]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x.to_bits() as i32 as i64 - y.to_bits() as i32 as i64).unsigned_abs() as u32).max().unwrap()
}

/// Every bone of every family computed in 32 bits down its chain (its parent's pose our own), against Blender's bits.
#[test]
fn pose_matrices_bit_equal_blender() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/bone");
    let mut failures = Vec::new();
    for family in FAMILIES {
        let (mut equal, mut total, mut worst) = (0usize, 0usize, 0u32);
        for k in 0.. {
            let path = dir.join(format!("bits_{family}_{k}.json"));
            if !common::exists(&path) {
                break;
            }
            let f: Bits = serde_json::from_slice(&common::read(&path).unwrap()).unwrap();
            let floats = hex_floats(&f.floats);
            let per = floats.len() / f.parent.len();
            let mut rests: Vec<BoneRest32> = Vec::new();
            let mut poses: Vec<glam::Mat4> = Vec::new();
            for i in 0..f.parent.len() {
                let r = &floats[i * per..(i + 1) * per];
                let d = |s: &[f32]| s.iter().map(|&v| v as f64).collect::<Vec<_>>();
                let rest = BoneRest {
                    matrix_local: mat4_rows(&d(&r[13..29]).try_into().unwrap()),
                    length: r[12] as f64,
                    inherit_rotation: f.flags[i] & 1 != 0,
                    inherit_scale: InheritScale::from_name(INHERIT[f.inherit[i]]).unwrap(),
                    local_location: f.flags[i] & 2 != 0,
                    connected: f.flags[i] & 4 != 0,
                };
                let rest = BoneRest32::new(&rest, &d(&r[0..9]).try_into().unwrap(), d(&r[9..12]).try_into().unwrap());
                let rot = d(&r[32..36]);
                let channels = Channels {
                    location: DVec3::new(r[29] as f64, r[30] as f64, r[31] as f64),
                    rotation: Rotation::from_mode(
                        ROTATION[f.mode[i]],
                        rot.clone().try_into().unwrap(),
                        [rot[0], rot[1], rot[2]],
                        rot.try_into().unwrap(),
                    )
                    .unwrap(),
                    scale: DVec3::new(r[36] as f64, r[37] as f64, r[38] as f64),
                };
                let basis = matrix_basis_f32(&channels, rest.connected);
                let parent = (f.parent[i] >= 0).then(|| {
                    let p = f.parent[i] as usize;
                    Parent32 { rest: &rests[p], pose: &poses[p] }
                });
                let pose = pose_matrix_f32(&rest, parent, &basis);
                let (_, tail) = head_tail_f32(&pose, rest.length);
                let want = rows32(&r[39..55]);
                let s = steps(&pose.to_cols_array(), &want.to_cols_array()).max(steps(&tail.to_array(), &r[55..58]));
                total += 1;
                if s == 0 {
                    equal += 1;
                }
                worst = worst.max(s);
                rests.push(rest);
                poses.push(pose);
            }
        }
        println!("{family}: {equal} of {total} bones bit-equal (largest difference {worst} float steps)");
        if equal != total {
            failures.push(family);
        }
    }
    assert!(failures.is_empty(), "not bit-equal: {failures:?}");
}

/// The bench (`~/mk-scratch/native/scenes/bench13` against the truth dump `~/mk-scratch/native/truth/bench13`): every
/// pose bone without an active constraint and in no IK chain, its pose matrix from the 32-bit path fed with the
/// channels' values on every frame, bit-compared with Blender's. A parent that is computed here too gives our own
/// matrix; a constrained one (or one in an IK chain) gives the dump's, which isolates this step. A bone whose constraints
/// Blender all skips (muted, or influence 0) still goes through world space and back (the armature's world from the
/// dump). Measured: 100 % on every armature but one, whose 32 misses (4 IK-target bones, frames 2 to 45) each turn
/// bit-equal with one location component one float step off: the curves' interpolated value, not this step.
#[cfg(all(feature = "anim", feature = "truth"))]
#[test]
#[ignore]
fn bench13_bones_bit_equal() {
    use mkr_rig::anim::Animation;
    use mkr_rig::bone::{inverse_f32, mul_f32};
    use mkr_rig::scene::{Owner, Scene};
    use mkr_rig::truth::Truth;

    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap());
    let scene = Scene::read(home.join("mk-scratch/native/scenes/bench13")).unwrap();
    let truth = Truth::read(home.join("mk-scratch/native/truth/bench13")).unwrap();
    let anim = Animation::new(&scene).unwrap();

    struct Bn {
        rest: BoneRest32,
        parent: Option<usize>,
        ours: bool,
        /// The bone has constraints (skipped or not): its matrix goes through world space and back.
        round_trip: bool,
        mode: String,
        srcs: Vec<(Option<usize>, f64)>,
    }
    struct Arm {
        name: String,
        /// The armature object's index in the truth's objects.
        object: usize,
        truth_index: Vec<usize>,
        bones: Vec<Bn>,
    }
    let mut arms = Vec::new();
    for ob in scene.objects.iter().filter(|o| o.pose.is_some()) {
        let Some(t) = truth.armature(&ob.name) else { continue };
        let data = scene.armatures.iter().find(|a| Some(a.name.as_str()) == ob.data.as_deref()).unwrap();
        if data.pose_position == "REST" {
            continue;
        }
        let pose = ob.pose.as_ref().unwrap();
        let index: std::collections::HashMap<&str, usize> =
            data.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
        let parent: Vec<Option<usize>> = data.bones.iter().map(|b| b.parent.as_deref().map(|p| index[p])).collect();
        // A constraint Blender skips (muted, or of influence 0 and not animated) leaves the bone ours; it still sends
        // the bone's matrix through world space and back.
        let owner = Owner { collection: "objects".into(), name: ob.name.clone(), embedded: None };
        let skipped = |pb: &mkr_rig::scene::PoseBone, c: &mkr_rig::scene::Constraint| {
            let path = format!("pose.bones[\"{}\"].constraints[\"{}\"].influence", pb.name, c.name);
            c.mute || (c.influence == 0.0 && anim.slot(&owner, &path, 0).is_none())
        };
        let mut free: Vec<bool> = pose.bones.iter().map(|pb| pb.constraints.iter().all(|c| skipped(pb, c))).collect();
        for (b, pb) in pose.bones.iter().enumerate() {
            for c in pb.constraints.iter().filter(|c| c.kind == "IK" && !c.mute) {
                let n = c.props.0.get("chain_count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let mut at = Some(b);
                let mut k = 0;
                while let Some(x) = at {
                    free[x] = false;
                    k += 1;
                    if n != 0 && k > n {
                        break;
                    }
                    at = parent[x];
                }
            }
        }
        let owner = Owner { collection: "objects".into(), name: ob.name.clone(), embedded: None };
        let mut bones = Vec::new();
        for (b, (db, pb)) in data.bones.iter().zip(&pose.bones).enumerate() {
            let rest = BoneRest {
                matrix_local: mat4_rows(&db.matrix_local),
                length: db.length,
                inherit_rotation: db.use_inherit_rotation,
                inherit_scale: InheritScale::from_name(&db.inherit_scale).unwrap(),
                local_location: db.use_local_location,
                connected: db.use_connect,
            };
            let base = format!("pose.bones[\"{}\"]", pb.name);
            let (rot_path, rot) = match pb.rotation_mode.as_str() {
                "QUATERNION" => ("rotation_quaternion", pb.rotation_quaternion),
                "AXIS_ANGLE" => ("rotation_axis_angle", pb.rotation_axis_angle),
                _ => ("rotation_euler", [pb.rotation_euler[0], pb.rotation_euler[1], pb.rotation_euler[2], 0.0]),
            };
            let mut srcs = Vec::new();
            for (path, stored, n) in [("location", &pb.location[..], 3), (rot_path, &rot[..], if rot_path == "rotation_euler" { 3 } else { 4 }), ("scale", &pb.scale[..], 3)] {
                for i in 0..4 {
                    srcs.push(if i < n { (anim.slot(&owner, &format!("{base}.{path}"), i), stored[i]) } else { (None, 0.0) });
                }
            }
            bones.push(Bn {
                rest: BoneRest32::new(&rest, &db.matrix, db.head),
                parent: parent[b],
                ours: free[b],
                round_trip: !pb.constraints.is_empty(),
                mode: pb.rotation_mode.clone(),
                srcs,
            });
        }
        let truth_index = data.bones.iter().map(|b| t.bones.iter().position(|n| *n == b.name).unwrap()).collect();
        arms.push(Arm { name: ob.name.clone(), object: truth.object_index(&ob.name).unwrap(), truth_index, bones });
    }
    let part = anim.part(arms.iter().flat_map(|a| a.bones.iter().filter(|b| b.ours).flat_map(|b| b.srcs.iter().filter_map(|s| s.0))));
    let mut state = anim.state();
    let mut values: Vec<f64> = (0..anim.len()).map(|s| anim.stored(s)).collect();

    let mut equal: Vec<Vec<usize>> = arms.iter().map(|a| vec![0; a.bones.len()]).collect();
    let mut worst: Vec<Vec<u32>> = arms.iter().map(|a| vec![0; a.bones.len()]).collect();
    let mut not_f32 = 0usize;
    // Misses on a frame where some channel value is not a float32 (the curves' interpolation's, not this step's).
    let mut miss_not_f32 = 0usize;
    let nf = truth.frames.len();
    for (f, &frame) in truth.frames.iter().enumerate() {
        anim.eval_part(&part, &mut state, frame, &mut values).unwrap();
        for (a, arm) in arms.iter().enumerate() {
            let theirs = truth.bone_matrices(&arm.name, f).unwrap();
            let world = rows32(truth.matrix_world.item(f, arm.object));
            let world_inverse = inverse_f32(&world);
            let truth_of = |b: usize| -> glam::Mat4 { rows32(&theirs[arm.truth_index[b] * 16..arm.truth_index[b] * 16 + 16]) };
            let mut ours = vec![glam::Mat4::IDENTITY; arm.bones.len()];
            for (b, bn) in arm.bones.iter().enumerate() {
                if !bn.ours {
                    ours[b] = truth_of(b);
                    continue;
                }
                let v: Vec<f64> = bn.srcs.iter().map(|&(s, x)| s.map_or(x, |s| values[s])).collect();
                let inexact = v.iter().filter(|x| (**x as f32) as f64 != **x).count();
                not_f32 += inexact;
                let channels = Channels {
                    location: DVec3::new(v[0], v[1], v[2]),
                    rotation: Rotation::from_mode(&bn.mode, [v[4], v[5], v[6], v[7]], [v[4], v[5], v[6]], [v[4], v[5], v[6], v[7]]).unwrap(),
                    scale: DVec3::new(v[8], v[9], v[10]),
                };
                let basis = matrix_basis_f32(&channels, bn.rest.connected);
                let parent = bn.parent.map(|p| Parent32 { rest: &arm.bones[p].rest, pose: &ours[p] });
                let mut m = pose_matrix_f32(&bn.rest, parent, &basis);
                if bn.round_trip {
                    let before = m;
                    m = mul_f32(&world_inverse, &mul_f32(&world, &m));
                    if bn.rest.connected {
                        m.w_axis = before.w_axis.truncate().extend(m.w_axis.w);
                    }
                }
                let s = steps(&m.to_cols_array(), &truth_of(b).to_cols_array());
                if s == 0 {
                    equal[a][b] += 1;
                } else if inexact > 0 {
                    miss_not_f32 += 1;
                }
                worst[a][b] = worst[a][b].max(s);
                ours[b] = m;
            }
        }
    }
    let (mut all_eq, mut all_n) = (0usize, 0usize);
    for (a, arm) in arms.iter().enumerate() {
        let bones: Vec<usize> = (0..arm.bones.len()).filter(|&b| arm.bones[b].ours).collect();
        let eq: usize = bones.iter().map(|&b| equal[a][b]).sum();
        all_eq += eq;
        all_n += bones.len() * nf;
        println!(
            "{}: {} of {} bones ours, {eq} / {} matrices bit-equal ({:.4}%), worst {} steps",
            arm.name,
            bones.len(),
            arm.bones.len(),
            bones.len() * nf,
            100.0 * eq as f64 / (bones.len() * nf).max(1) as f64,
            bones.iter().map(|&b| worst[a][b]).max().unwrap_or(0)
        );
        for &b in bones.iter().filter(|&&b| equal[a][b] < nf).take(10) {
            let bn = &arm.bones[b];
            println!(
                "  bone {b}: {} / {nf}, up to {} steps; parent ours {:?}, {} {:?}",
                equal[a][b],
                worst[a][b],
                bn.parent.map(|p| arm.bones[p].ours),
                bn.mode,
                bn.rest.inherit_scale
            );
        }
    }
    println!(
        "all: {all_eq} / {all_n} ({:.4}%); channel values not float32: {not_f32}; misses on frames with such values: {miss_not_f32}",
        100.0 * all_eq as f64 / all_n.max(1) as f64
    );
}
