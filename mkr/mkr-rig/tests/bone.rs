#![cfg(feature = "bone")]
//! The `bone` module against Blender 4.2's own pose matrices (tests/blender/bone_cases.py wrote tests/data/bone).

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
    let mut out: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .map(|p| (p.display().to_string(), serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap()))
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
