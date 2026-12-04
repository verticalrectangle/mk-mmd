//! Object world matrices and camera projections against Blender's (`tests/blender/object_cases.py` wrote
//! `tests/data/object/`): hierarchies four deep in every rotation mode, objects on posed bones, cameras of both kinds.
#![cfg(feature = "object")]

use std::collections::HashMap;

use mkr_rig::math::{mat4_rows, quat_wxyz, DMat4, DVec3, RotationMode};
use mkr_rig::object::*;
use serde::Deserialize;

const TOL: f64 = 2e-5;

#[derive(Deserialize)]
struct Obj {
    name: String,
    location: [f64; 3],
    rotation_mode: String,
    rotation_euler: [f64; 3],
    rotation_quaternion: [f64; 4],
    rotation_axis_angle: [f64; 4],
    scale: [f64; 3],
    delta_location: [f64; 3],
    delta_rotation_euler: [f64; 3],
    delta_rotation_quaternion: [f64; 4],
    delta_scale: [f64; 3],
    parent: Option<String>,
    parent_type: String,
    parent_bone: String,
    matrix_parent_inverse: [f64; 16],
    matrix_basis: [f64; 16],
    matrix_world: [f64; 16],
}

#[derive(Deserialize)]
struct Bone {
    length: f64,
    use_relative_parent: bool,
    matrix: [f64; 16],
    matrix_local: [f64; 16],
}

#[derive(Deserialize)]
struct Scene {
    objects: Vec<Obj>,
    #[serde(default)]
    bones: HashMap<String, HashMap<String, Bone>>,
}

fn load<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/object").join(name);
    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
}

fn max_diff(a: &DMat4, b: &DMat4) -> f64 {
    (*a - *b).to_cols_array().iter().fold(0.0, |m, d| m.max(d.abs()))
}

fn channels(o: &Obj) -> Channels {
    Channels {
        location: DVec3::from(o.location),
        rotation_mode: RotationMode::from_blender(&o.rotation_mode).unwrap(),
        rotation_euler: DVec3::from(o.rotation_euler),
        rotation_quaternion: quat_wxyz(o.rotation_quaternion),
        rotation_axis_angle: o.rotation_axis_angle,
        scale: DVec3::from(o.scale),
        delta_location: DVec3::from(o.delta_location),
        delta_rotation_euler: DVec3::from(o.delta_rotation_euler),
        delta_rotation_quaternion: quat_wxyz(o.delta_rotation_quaternion),
        delta_scale: DVec3::from(o.delta_scale),
    }
}

/// Every object's basis and world (each world from the worlds we computed for its parents); the largest difference.
fn check_scene(file: &str) -> (f64, usize) {
    let scene: Scene = load(file);
    let mut worlds: HashMap<&str, DMat4> = HashMap::new();
    let mut worst = 0.0f64;
    for o in &scene.objects {
        let basis = matrix_basis(&channels(o));
        let d = max_diff(&basis, &mat4_rows(&o.matrix_basis));
        assert!(d < TOL, "{file} {}: basis off by {d}", o.name);
        worst = worst.max(d);
        let world = match &o.parent {
            None => world_matrix(&basis, None),
            Some(p) => {
                let parent_world = worlds[p.as_str()];
                let parent = match ParentKind::from_blender(&o.parent_type, false).unwrap() {
                    ParentKind::Object => Parent::Object(parent_world),
                    ParentKind::Bone => {
                        let b = &scene.bones[p][&o.parent_bone];
                        Parent::Bone {
                            armature: parent_world,
                            bone: BoneParent {
                                matrix: mat4_rows(&b.matrix),
                                length: b.length,
                                use_relative_parent: b.use_relative_parent,
                                matrix_local: mat4_rows(&b.matrix_local),
                            },
                        }
                    }
                };
                world_matrix(&basis, Some((&parent, &mat4_rows(&o.matrix_parent_inverse))))
            }
        };
        let d = max_diff(&world, &mat4_rows(&o.matrix_world));
        assert!(d < TOL, "{file} {} ({} to {:?}): world off by {d}", o.name, o.parent_type, o.parent);
        worst = worst.max(d);
        worlds.insert(&o.name, world);
    }
    (worst, scene.objects.len())
}

#[test]
fn hierarchies_in_every_rotation_mode_match_blender() {
    let (worst, n) = check_scene("hierarchy.json");
    eprintln!("hierarchy: {n} objects, largest difference {worst:e}");
}

#[test]
fn objects_on_posed_bones_match_blender() {
    let (worst, n) = check_scene("bones.json");
    eprintln!("bones: {n} objects, largest difference {worst:e}");
}

#[derive(Deserialize)]
struct Projection {
    x: u32,
    y: u32,
    scale_x: f64,
    scale_y: f64,
    matrix: [f64; 16],
    view_projection: [f64; 16],
}

#[derive(Deserialize)]
struct Cam {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    lens: f64,
    ortho_scale: f64,
    sensor_width: f64,
    sensor_height: f64,
    sensor_fit: String,
    shift_x: f64,
    shift_y: f64,
    clip_start: f64,
    clip_end: f64,
    matrix_world: [f64; 16],
    projections: Vec<Projection>,
}

#[derive(Deserialize)]
struct Cams {
    cameras: Vec<Cam>,
}

#[test]
fn camera_projections_match_blender() {
    let cams: Cams = load("cameras.json");
    let mut worst = 0.0f64;
    for c in &cams.cameras {
        let cam = Camera {
            kind: CameraType::from_blender(&c.kind).unwrap(),
            lens: c.lens,
            ortho_scale: c.ortho_scale,
            sensor_width: c.sensor_width,
            sensor_height: c.sensor_height,
            sensor_fit: SensorFit::from_blender(&c.sensor_fit).unwrap(),
            shift_x: c.shift_x,
            shift_y: c.shift_y,
            clip_start: c.clip_start,
            clip_end: c.clip_end,
        };
        let view = view_matrix(&mat4_rows(&c.matrix_world));
        for p in &c.projections {
            let proj = projection_matrix(&cam, p.x, p.y, p.scale_x, p.scale_y).unwrap();
            let d = max_diff(&proj, &mat4_rows(&p.matrix));
            assert!(d < TOL, "{} {}x{} {}:{}: projection off by {d}", c.name, p.x, p.y, p.scale_x, p.scale_y);
            let dv = max_diff(&(proj * view), &mat4_rows(&p.view_projection));
            assert!(dv < TOL, "{} {}x{}: view projection off by {dv}", c.name, p.x, p.y);
            worst = worst.max(d).max(dv);
        }
    }
    eprintln!("cameras: largest difference {worst:e}");
}

#[test]
fn what_is_not_implemented_is_refused() {
    assert!(ParentKind::from_blender("VERTEX", false).is_err());
    assert!(ParentKind::from_blender("VERTEX_3", false).is_err());
    assert!(ParentKind::from_blender("OBJECT", true).is_err());
    assert_eq!(ParentKind::from_blender("ARMATURE", true).unwrap(), ParentKind::Object);
    assert!(RotationMode::from_blender("XYZW").is_err());
    let pano = Camera {
        kind: CameraType::from_blender("PANO").unwrap(),
        lens: 50.0,
        ortho_scale: 6.0,
        sensor_width: 36.0,
        sensor_height: 24.0,
        sensor_fit: SensorFit::Auto,
        shift_x: 0.0,
        shift_y: 0.0,
        clip_start: 0.1,
        clip_end: 100.0,
    };
    assert!(projection_matrix(&pano, 1920, 1080, 1.0, 1.0).is_err());
}
