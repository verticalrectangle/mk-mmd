//! Object world matrices and camera projections against Blender's (`tests/blender/object_cases.py` wrote
//! `tests/data/object/`): hierarchies four deep in every rotation mode, objects on posed bones, cameras of both kinds.
#![cfg(feature = "object")]

mod common;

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
    serde_json::from_slice(&common::read(&path).unwrap()).unwrap()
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

// Bit equality with Blender's 32-bit numbers: `bits_<family>_<k>.json`, each a scene of its own written as float32
// bits (see the case script).

const MODES: [&str; 8] = ["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "AXIS_ANGLE"];

#[derive(Deserialize)]
struct BitsBones {
    pose: String,
    length: String,
    local: String,
}

#[derive(Deserialize)]
struct Bits {
    mode: Vec<usize>,
    parent: Vec<i64>,
    bone: Vec<i64>,
    channels: String,
    parent_inverse: String,
    world: String,
    bones: Option<BitsBones>,
}

fn floats(hex: &str) -> Vec<f32> {
    hex.as_bytes()
        .chunks(8)
        .map(|c| {
            let b: Vec<u8> = (0..4).map(|i| u8::from_str_radix(std::str::from_utf8(&c[2 * i..2 * i + 2]).unwrap(), 16).unwrap()).collect();
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
        .collect()
}

/// Row-major float32 rows as a 64-bit matrix (exact).
fn mat_at(v: &[f32], i: usize) -> DMat4 {
    let mut m = [0.0; 16];
    for (k, x) in v[16 * i..16 * i + 16].iter().enumerate() {
        m[k] = *x as f64;
    }
    mat4_rows(&m)
}

/// How many of a family's parented (or, unparented families, all) matrices come out bit-equal, and the largest
/// difference in float32 steps of those that do not.
fn bits_family(family: &str) -> (usize, usize, u32) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/object");
    let (mut equal, mut total, mut steps) = (0, 0, 0u32);
    for k in 0.. {
        let path = dir.join(format!("bits_{family}_{k}.json"));
        if !common::exists(&path) {
            break;
        }
        let f: Bits = serde_json::from_slice(&common::read(&path).unwrap()).unwrap();
        let (ch, inv, world) = (floats(&f.channels), floats(&f.parent_inverse), floats(&f.world));
        let bones = f.bones.as_ref().map(|b| (floats(&b.pose), floats(&b.length), floats(&b.local)));
        let only_children = f.parent.iter().any(|&p| p >= 0);
        let mut ours: Vec<DMat4> = Vec::with_capacity(f.mode.len());
        for i in 0..f.mode.len() {
            let c = &ch[30 * i..30 * i + 30];
            let v = |k: usize| c[k] as f64;
            let v3 = |k: usize| DVec3::new(v(k), v(k + 1), v(k + 2));
            let channels = Channels {
                location: v3(0),
                rotation_mode: RotationMode::from_blender(MODES[f.mode[i]]).unwrap(),
                rotation_euler: v3(3),
                rotation_quaternion: quat_wxyz([v(6), v(7), v(8), v(9)]),
                rotation_axis_angle: [v(10), v(11), v(12), v(13)],
                scale: v3(14),
                delta_location: v3(17),
                delta_rotation_euler: v3(20),
                delta_rotation_quaternion: quat_wxyz([v(23), v(24), v(25), v(26)]),
                delta_scale: v3(27),
            };
            let basis = matrix_basis_f32(&channels);
            let m = match f.parent[i] {
                p if p < 0 => world_matrix_f32(&basis, None),
                p => {
                    let up = ours[p as usize];
                    let parent = match f.bone[i] {
                        j if j < 0 => Parent::Object(up),
                        j => {
                            let (pose, length, local) = bones.as_ref().unwrap();
                            let j = j as usize;
                            Parent::Bone {
                                armature: up,
                                bone: BoneParent {
                                    matrix: mat_at(pose, j),
                                    length: length[j] as f64,
                                    use_relative_parent: false,
                                    matrix_local: mat_at(local, j),
                                },
                            }
                        }
                    };
                    world_matrix_f32(&basis, Some((&parent, &mat_at(&inv, i))))
                }
            };
            let m = m.as_dmat4();
            if !only_children || f.parent[i] >= 0 {
                let theirs = mat_at(&world, i);
                let d = (m.to_cols_array().iter().zip(theirs.to_cols_array().iter()))
                    .map(|(a, b)| ((*a as f32).to_bits() as i64 - (*b as f32).to_bits() as i64).unsigned_abs() as u32)
                    .max()
                    .unwrap();
                total += 1;
                if d == 0 {
                    equal += 1;
                }
                steps = steps.max(d);
            }
            ours.push(m);
        }
    }
    (equal, total, steps)
}

#[test]
fn object_matrices_are_bit_equal_to_blenders_32_bit_ones() {
    for family in ["unparented", "unparented_far", "near_axes", "one_deep", "three_deep", "three_deep_far", "bone"] {
        let (equal, total, steps) = bits_family(family);
        eprintln!("{family}: {equal} / {total} bit-equal, the rest within {steps} float32 steps");
        assert!(total > 0, "{family}: no case");
        assert_eq!(equal, total, "{family}: {} not bit-equal (up to {steps} float32 steps)", total - equal);
    }
}

/// The bench (`~/mk-scratch/native/scenes/bench13` against the truth dump `~/mk-scratch/native/truth/bench13`): every
/// object without constraints, its world from the 32-bit path fed with the stored channel values on every frame,
/// bit-compared with Blender's. `chain`: the object's ancestors are all without constraints and computed here too (a
/// bone parent's pose matrix is the dump's); `fed`: an ancestor has constraints, so the parent's world is the dump's.
/// Cameras each on their own line, with their parent chain and the constraints on it. An object hidden in the viewport
/// is not evaluated (Blender's matrix stays the saved one) and is skipped.
#[cfg(all(feature = "anim", feature = "truth"))]
#[test]
#[ignore]
fn bench13_objects_bit_equal() {
    use mkr_rig::anim::Animation;
    use mkr_rig::scene::{Owner, Scene};
    use mkr_rig::truth::Truth;

    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap());
    let scene = Scene::read(home.join("mk-scratch/native/scenes/bench13")).unwrap();
    let truth = Truth::read(home.join("mk-scratch/native/truth/bench13")).unwrap();
    let anim = Animation::new(&scene).unwrap();
    let index: HashMap<&str, usize> = scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect();
    let n = scene.objects.len();

    // Which objects are ours to compute: in the scene, no constraints, a parent kind implemented, the parent known.
    #[derive(Clone, Copy, PartialEq)]
    enum Way {
        Skip,
        Chain,
        Fed,
    }
    let mut way = vec![Way::Skip; n];
    let mut order: Vec<usize> = Vec::new();
    fn visit(i: usize, scene: &Scene, index: &HashMap<&str, usize>, way: &mut [Way], seen: &mut [bool], order: &mut Vec<usize>) {
        if seen[i] {
            return;
        }
        seen[i] = true;
        let ob = &scene.objects[i];
        let up = ob.parent.as_deref().map(|p| index[p]);
        if let Some(p) = up {
            visit(p, scene, index, way, seen, order);
        }
        let free = ob.in_scene
            && !ob.hide_viewport
            && ob.constraints.is_empty()
            && ParentKind::from_blender(&ob.parent_type, false).is_ok();
        way[i] = match (free, up) {
            (false, _) => Way::Skip,
            (true, None) => Way::Chain,
            (true, Some(p)) if way[p] == Way::Chain => Way::Chain,
            (true, Some(_)) => Way::Fed,
        };
        order.push(i);
    }
    let mut seen = vec![false; n];
    for i in 0..n {
        visit(i, &scene, &index, &mut way, &mut seen, &mut order);
    }

    // Each object's 30 channels: a slot or the stored value.
    const PATHS: [(&str, usize); 9] = [
        ("location", 3), ("rotation_euler", 3), ("rotation_quaternion", 4), ("rotation_axis_angle", 4), ("scale", 3),
        ("delta_location", 3), ("delta_rotation_euler", 3), ("delta_rotation_quaternion", 4), ("delta_scale", 3),
    ];
    let srcs: Vec<Vec<(Option<usize>, f64)>> = scene
        .objects
        .iter()
        .map(|ob| {
            let owner = Owner { collection: "objects".into(), name: ob.name.clone(), embedded: None };
            let stored: Vec<f64> = [
                &ob.location[..], &ob.rotation_euler, &ob.rotation_quaternion, &ob.rotation_axis_angle, &ob.scale,
                &ob.delta_location, &ob.delta_rotation_euler, &ob.delta_rotation_quaternion, &ob.delta_scale,
            ]
            .concat();
            let mut k = 0;
            let mut out = Vec::with_capacity(30);
            for (path, len) in PATHS {
                for i in 0..len {
                    out.push((anim.slot(&owner, path, i), stored[k]));
                    k += 1;
                }
            }
            out
        })
        .collect();
    let part = anim.part(order.iter().filter(|&&i| way[i] != Way::Skip).flat_map(|&i| srcs[i].iter().filter_map(|s| s.0)));
    let mut state = anim.state();
    let mut values = vec![0.0; anim.len()];
    for (s, v) in values.iter_mut().enumerate() {
        *v = anim.stored(s);
    }

    let truth_of: Vec<Option<usize>> = scene.objects.iter().map(|o| truth.object_index(&o.name)).collect();
    let arm_data: HashMap<&str, &mkr_rig::scene::Armature> = scene.armatures.iter().map(|a| (a.name.as_str(), &**a)).collect();
    let mut equal = vec![0usize; n];
    let mut steps = vec![0u32; n];
    let mut not_f32 = 0usize;
    let mut first_miss: Vec<Option<(f64, DMat4, DMat4, Vec<f64>)>> = vec![None; n];
    let mut world = vec![DMat4::IDENTITY; n];
    let frames = truth.frames.clone();
    for (f, &frame) in frames.iter().enumerate() {
        anim.eval_part(&part, &mut state, frame, &mut values).unwrap();
        for &i in &order {
            if way[i] == Way::Skip {
                continue;
            }
            let ob = &scene.objects[i];
            let v: Vec<f64> = srcs[i].iter().map(|&(s, x)| s.map_or(x, |s| values[s])).collect();
            not_f32 += v.iter().filter(|x| (**x as f32) as f64 != **x).count();
            let v3 = |k: usize| DVec3::new(v[k], v[k + 1], v[k + 2]);
            let c = Channels {
                location: v3(0),
                rotation_mode: RotationMode::from_blender(&ob.rotation_mode).unwrap(),
                rotation_euler: v3(3),
                rotation_quaternion: quat_wxyz([v[6], v[7], v[8], v[9]]),
                rotation_axis_angle: [v[10], v[11], v[12], v[13]],
                scale: v3(14),
                delta_location: v3(17),
                delta_rotation_euler: v3(20),
                delta_rotation_quaternion: quat_wxyz([v[23], v[24], v[25], v[26]]),
                delta_scale: v3(27),
            };
            let basis = matrix_basis_f32(&c);
            let theirs = |j: usize| {
                let r = truth.matrix_world.item(f, truth_of[j].unwrap());
                mat4_rows(&std::array::from_fn(|k| r[k] as f64))
            };
            let m = match ob.parent.as_deref().map(|p| index[p]) {
                None => world_matrix_f32(&basis, None),
                Some(p) => {
                    let up = if way[i] == Way::Chain { world[p] } else { theirs(p) };
                    let parent = match ParentKind::from_blender(&ob.parent_type, false).unwrap() {
                        ParentKind::Object => Parent::Object(up),
                        ParentKind::Bone => {
                            let pob = &scene.objects[p];
                            let data = arm_data[pob.data.as_deref().unwrap()];
                            let b = data.bones.iter().find(|b| b.name == ob.parent_bone).unwrap();
                            let pose = truth
                                .bone_matrix(&pob.name, &ob.parent_bone, f)
                                .or_else(|| truth.bone_matrix(&data.name, &ob.parent_bone, f))
                                .unwrap();
                            Parent::Bone {
                                armature: up,
                                bone: BoneParent {
                                    matrix: mat4_rows(&std::array::from_fn(|k| pose[k] as f64)),
                                    length: b.length,
                                    use_relative_parent: b.use_relative_parent,
                                    matrix_local: mat4_rows(&b.matrix_local),
                                },
                            }
                        }
                    };
                    world_matrix_f32(&basis, Some((&parent, &mat4_rows(&ob.matrix_parent_inverse))))
                }
            }
            .as_dmat4();
            world[i] = m;
            let t = theirs(i);
            let d = m
                .to_cols_array()
                .iter()
                .zip(t.to_cols_array().iter())
                .map(|(a, b)| ((*a as f32).to_bits() as i64 - (*b as f32).to_bits() as i64).unsigned_abs() as u32)
                .max()
                .unwrap();
            if d == 0 {
                equal[i] += 1;
            } else if first_miss[i].is_none() {
                first_miss[i] = Some((frame, m, t, v.clone()));
            }
            steps[i] = steps[i].max(d);
        }
    }
    let nf = frames.len();
    println!("{nf} frames; channel values that are not float32: {not_f32}");
    for (name, w) in [("chain", Way::Chain), ("fed", Way::Fed)] {
        let objs: Vec<usize> = (0..n).filter(|&i| way[i] == w).collect();
        let eq: usize = objs.iter().map(|&i| equal[i]).sum();
        let whole = objs.iter().filter(|&&i| equal[i] == nf).count();
        println!(
            "{name}: {} objects, {eq} / {} matrices bit-equal ({:.4}%), {whole} objects on every frame, worst {} steps",
            objs.len(),
            objs.len() * nf,
            100.0 * eq as f64 / (objs.len() * nf).max(1) as f64,
            objs.iter().map(|&i| steps[i]).max().unwrap_or(0)
        );
        for &i in objs.iter().filter(|&&i| equal[i] < nf).take(20) {
            let ob = &scene.objects[i];
            println!("  {} {} {}: {} / {nf}, up to {} steps", ob.kind, ob.name, ob.rotation_mode, equal[i], steps[i]);
            if let Some((frame, ours, theirs, v)) = &first_miss[i] {
                println!("    first on frame {frame}: parent {:?} ({})\n    ours   {:?}\n    theirs {:?}\n    channels {:?}",
                    ob.parent, ob.parent_type, mkr_rig::math::rows_mat4(ours), mkr_rig::math::rows_mat4(theirs), v);
            }
        }
    }
    println!("skipped (constraints, hidden in the viewport, or not in the scene): {}", (0..n).filter(|&i| way[i] == Way::Skip).count());
    for (i, ob) in scene.objects.iter().enumerate().filter(|(_, o)| o.kind == "CAMERA") {
        let mut chain = Vec::new();
        let mut up = Some(i);
        while let Some(j) = up {
            let o = &scene.objects[j];
            let cons: Vec<&str> = o.constraints.iter().map(|c| c.kind.as_str()).collect();
            chain.push(format!("{} ({} {}{}{})", o.name, o.kind, o.rotation_mode, if cons.is_empty() { "" } else { " " }, cons.join(",")));
            up = o.parent.as_deref().map(|p| index[p]);
        }
        let share = match way[i] {
            Way::Skip => "not computed".to_string(),
            w => format!("{}{} / {nf} bit-equal, up to {} steps", if w == Way::Fed { "fed: " } else { "" }, equal[i], steps[i]),
        };
        println!("camera {}: {share}; chain {}", ob.name, chain.join(" <- "));
    }
}

// The write direction: `Object.matrix_world = M` (`place_<family>_<k>.json`, see the case script), bit for bit.

#[derive(Deserialize)]
struct PlaceFile {
    mode: Vec<usize>,
    kind: Vec<u8>,
    before: String,
    #[serde(rename = "M")]
    m: String,
    parent_world: String,
    parent_inverse: String,
    after: String,
    basis: String,
    local: String,
    world: String,
    pose: Option<String>,
    length: Option<String>,
    rest: Option<String>,
}

fn channels_of(c: &[f32], mode: usize) -> Channels {
    let v = |k: usize| c[k] as f64;
    let v3 = |k: usize| DVec3::new(v(k), v(k + 1), v(k + 2));
    Channels {
        location: v3(0),
        rotation_mode: RotationMode::from_blender(MODES[mode]).unwrap(),
        rotation_euler: v3(3),
        rotation_quaternion: quat_wxyz([v(6), v(7), v(8), v(9)]),
        rotation_axis_angle: [v(10), v(11), v(12), v(13)],
        scale: v3(14),
        delta_location: v3(17),
        delta_rotation_euler: v3(20),
        delta_rotation_quaternion: quat_wxyz([v(23), v(24), v(25), v(26)]),
        delta_scale: v3(27),
    }
}

fn channel_floats(c: &Channels) -> [f32; 30] {
    let q = |q: mkr_rig::math::DQuat| [q.w, q.x, q.y, q.z];
    let mut out = [0.0f32; 30];
    let all: Vec<f64> = [
        &c.location.to_array()[..], &c.rotation_euler.to_array(), &q(c.rotation_quaternion), &c.rotation_axis_angle,
        &c.scale.to_array(), &c.delta_location.to_array(), &c.delta_rotation_euler.to_array(),
        &q(c.delta_rotation_quaternion), &c.delta_scale.to_array(),
    ]
    .concat();
    for (o, v) in out.iter_mut().zip(all) {
        *o = v as f32;
    }
    out
}

/// What a 64-bit evaluation rounded once gives (the inverse, the decomposition and the conversions in 64 bits): the
/// baseline the 32-bit path is measured against.
fn place_f64(m: &DMat4, c: &Channels, frame: Option<DMat4>) -> [f32; 30] {
    let rel = frame.map_or(*m, |f| f.inverse() * *m);
    let mut cols = [rel.x_axis.truncate(), rel.y_axis.truncate(), rel.z_axis.truncate()];
    let mut size = cols.map(|v| v.length());
    if cols[0].cross(cols[1]).dot(cols[2]) < 0.0 {
        size = size.map(|s| -s);
    }
    for (v, s) in cols.iter_mut().zip(size) {
        *v /= s;
    }
    let rot = mkr_rig::math::DMat3::from_cols(cols[0], cols[1], cols[2]);
    let q = mkr_rig::math::DQuat::from_mat3(&rot);
    let mut out = *c;
    out.location = rel.w_axis.truncate() - c.delta_location;
    out.scale = DVec3::from(size) / c.delta_scale;
    match c.rotation_mode {
        RotationMode::Quaternion => {
            let q = c.delta_rotation_quaternion.normalize().conjugate() * q;
            out.rotation_quaternion = if q.w < 0.0 { -q } else { q };
        }
        RotationMode::AxisAngle => {
            let (axis, angle) = q.to_axis_angle();
            out.rotation_axis_angle = [angle, axis.x, axis.y, axis.z];
        }
        RotationMode::Euler(order) => {
            let d = order.mat3(c.delta_rotation_euler.to_array());
            out.rotation_euler = DVec3::from(order.angles(&(d.transpose() * rot)));
        }
    }
    channel_floats(&out)
}

#[test]
fn placing_by_world_matrix_stores_blenders_bits() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/object");
    let families = ["free", "free_far", "gimbal", "inverse", "inverse_far", "object", "object_far", "bone", "bone_far"];
    let parts: [(&str, std::ops::Range<usize>); 3] = [("location", 0..3), ("rotation", 3..14), ("scale", 14..17)];
    // (family, what) -> [ours equal, 64-bit baseline equal, total]
    let mut tally: std::collections::BTreeMap<(String, String), [usize; 3]> = Default::default();
    for family in families {
        for k in 0.. {
            let path = dir.join(format!("place_{family}_{k}.json"));
            if !common::exists(&path) {
                break;
            }
            let f: PlaceFile = serde_json::from_slice(&common::read(&path).unwrap()).unwrap();
            let (before, after) = (floats(&f.before), floats(&f.after));
            let (m, pw, pi) = (floats(&f.m), floats(&f.parent_world), floats(&f.parent_inverse));
            let (basis, local, world) = (floats(&f.basis), floats(&f.local), floats(&f.world));
            let bones = f.pose.as_ref().map(|p| (floats(p), floats(f.length.as_ref().unwrap()), floats(f.rest.as_ref().unwrap())));
            for i in 0..f.mode.len() {
                let current = channels_of(&before[30 * i..30 * i + 30], f.mode[i]);
                let parent = match f.kind[i] {
                    0 => None,
                    1 => Some(Parent::Object(mat_at(&pw, i))),
                    kind => {
                        let (pose, length, rest) = bones.as_ref().unwrap();
                        Some(Parent::Bone {
                            armature: mat_at(&pw, i),
                            bone: BoneParent {
                                matrix: mat_at(pose, i),
                                length: length[i] as f64,
                                use_relative_parent: kind == 3,
                                matrix_local: mat_at(rest, i),
                            },
                        })
                    }
                };
                let inverse = mat_at(&pi, i);
                let mi = mat_at(&m, i);
                let placed = apply_world(&mi.as_mat4(), &current, parent.as_ref().map(|p| (p, &inverse)));
                let ours = channel_floats(&placed.channels);
                let frame = parent.as_ref().map(|p| parent_matrix(p) * inverse);
                let base = place_f64(&mi, &current, frame);
                let theirs = &after[30 * i..30 * i + 30];
                let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                let mode = match f.mode[i] {
                    0 => "quaternion",
                    7 => "axis-angle",
                    _ => "euler",
                };
                let mut add = |what: String, ok: bool, base_ok: bool| {
                    let t = tally.entry((family.to_string(), what)).or_default();
                    t[0] += ok as usize;
                    t[1] += base_ok as usize;
                    t[2] += 1;
                };
                for (name, r) in &parts {
                    let what = if *name == "rotation" { format!("rotation {mode}") } else { name.to_string() };
                    add(what, same(&ours[r.clone()], &theirs[r.clone()]), same(&base[r.clone()], &theirs[r.clone()]));
                }
                add("all channels".into(), same(&ours, theirs), same(&base, theirs));
                let mat = |m: &mkr_rig::math::DMat4| mkr_rig::math::rows_mat4(m).map(|x| x as f32);
                let blender = |v: &[f32]| mat(&mat_at(v, i));
                add("matrix_basis".into(), same(&mat(&placed.matrix_basis.as_dmat4()), &blender(&basis)), false);
                add("matrix_local".into(), same(&mat(&placed.matrix_local.as_dmat4()), &blender(&local)), false);
                add("matrix_world".into(), same(&mat(&placed.matrix_world.as_dmat4()), &blender(&world)), false);
            }
        }
    }
    let mut bad = Vec::new();
    for ((family, what), [ok, base, total]) in &tally {
        eprintln!("{family:12} {what:22} {ok:4} / {total:4} bit-equal (64-bit rounded: {base})");
        if ok != total {
            bad.push(format!("{family} {what}: {ok} / {total}"));
        }
    }
    assert!(tally.len() > 50, "the place files are missing");
    assert!(bad.is_empty(), "not bit-equal: {bad:?}");
}
