#![cfg(feature = "truth")]
//! The small dump `tests/blender/truth_cases.py` made: its layout against values read through Blender's plain API
//! (`check.json`), and the comparison finding a planted difference.

use mkr_rig::truth::{Comparison, Kind, Truth};
use serde_json::Value;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/truth/small")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().flat_map(|x| match x {
        Value::Array(_) => floats(x),
        _ => vec![x.as_f64().unwrap()],
    }).collect()
}

fn close(ours: &[f32], want: &[f64], what: &str) {
    assert_eq!(ours.len(), want.len(), "{what}");
    for (a, b) in ours.iter().zip(want) {
        assert!((*a as f64 - b).abs() <= 1e-6 * b.abs().max(1.0), "{what}: {ours:?} against {want:?}");
    }
}

#[test]
fn shapes() {
    let t = Truth::read(dir()).unwrap();
    assert_eq!(t.frames, (1..=20).map(|f| f as f64).collect::<Vec<_>>());
    assert_eq!(t.objects, ["Target", "RigOne", "RigTwo", "Blob", "Cam", "Wire", "Arc"]);
    assert_eq!(t.matrix_world.shape, [20, 7, 16]);
    assert_eq!(t.hide_render.shape, [20, 7]);
    let names: Vec<_> = t.armatures.iter().map(|a| (a.name.as_str(), a.bones.len(), a.matrices.shape.clone())).collect();
    assert_eq!(names, [("RigOne", 4, vec![20, 4, 16]), ("RigTwo", 2, vec![20, 2, 16])]);
    assert_eq!(t.shape_keys.len(), 1);
    assert_eq!(t.shape_keys[0].blocks, ["Basis", "Smile", "Frown"]);
    assert_eq!(t.shape_keys[0].user, "Blob");
    assert_eq!(t.cameras[0].1.shape, [20, 6]);
    assert_eq!(t.curves.iter().map(|c| (c.0.as_str(), c.1.shape.clone())).collect::<Vec<_>>(), [
        ("Wire", vec![20, 4, 4]),
        ("Arc", vec![20, 6, 4]),
    ]);
    assert_eq!(t.influence_keys.len(), 3);
}

#[test]
fn values_match_blender_api() {
    let t = Truth::read(dir()).unwrap();
    let check: Value = serde_json::from_slice(&std::fs::read(dir().join("check.json")).unwrap()).unwrap();
    for rec in check.as_array().unwrap() {
        let frame = rec["frame"].as_f64().unwrap();
        let f = t.frame_index(frame).unwrap();
        for (name, m) in rec["bones"].as_object().unwrap() {
            let (arm, bone) = name.split_once('/').unwrap();
            close(t.bone_matrix(arm, bone, f).unwrap(), &floats(m), name);
        }
        for (name, m) in rec["objects"].as_object().unwrap() {
            close(t.matrix_world(name, f).unwrap(), &floats(m), name);
            assert_eq!(t.hide_render(name, f).unwrap(), rec["hide_render"][name].as_bool().unwrap(), "{name} {frame}");
        }
        for (block, v) in rec["keys"].as_object().unwrap() {
            close(&[t.key_value("Key", block, f).unwrap()], &[v.as_f64().unwrap()], block);
        }
        close(t.camera("Cam", f).unwrap(), &floats(&rec["camera"]), "camera");
        close(t.curve_points("Wire", f).unwrap(), &floats(&rec["wire"]), "wire");
        for (label, v) in rec["influences"].as_object().unwrap() {
            let parts: Vec<_> = label.split('/').collect();
            let bone = (!parts[1].is_empty()).then_some(parts[1]);
            close(&[t.influence(parts[0], bone, parts[2], f).unwrap()], &[v.as_f64().unwrap()], label);
        }
    }
    // The target is hidden from render on frames 8 to 13.
    let target: Vec<bool> = (0..20).map(|f| t.hide_render("Target", f).unwrap()).collect();
    assert_eq!(target, (1..=20).map(|f| (8..14).contains(&f)).collect::<Vec<_>>());
}

#[test]
fn comparison_finds_planted_difference() {
    let t = Truth::read(dir()).unwrap();
    assert_eq!(t.compare(&t, 5).unwrap().max(), 0.0);

    let mut c = Comparison::new(3);
    for f in 0..t.frames.len() {
        for a in &t.armatures {
            let mut ours: Vec<[f64; 16]> = (0..a.bones.len())
                .map(|i| std::array::from_fn(|k| a.matrices.item(f, i)[k] as f64))
                .collect();
            if a.name == "RigTwo" && t.frames[f] == 12.0 {
                ours[1][7] += 0.01; // head's y translation
            }
            if a.name == "RigOne" && t.frames[f] == 3.0 {
                ours[2][0] += 0.002;
            }
            c.bones(&t, &a.name, f, &ours).unwrap();
        }
        let m: [f64; 16] = std::array::from_fn(|k| t.matrix_world("Cam", f).unwrap()[k] as f64);
        c.matrix_world(&t, "Cam", f, &m).unwrap();
        let k: Vec<f64> = t.shape_keys[0].values.frame(f).iter().map(|&v| v as f64).collect();
        c.shape_key(&t, "Key", f, &k).unwrap();
    }
    let r = c.report();
    let w = r.worst().unwrap();
    assert_eq!((w.kind, w.name.as_str(), w.frame, w.component), (Kind::Bone, "RigTwo/head", 12.0, 7));
    assert!((w.diff - 0.01).abs() < 1e-6, "{r}");
    assert_eq!(r.worst.len(), 2, "{r}");
    assert_eq!((r.worst[1].name.as_str(), r.worst[1].frame), ("RigOne/tip", 3.0));
    assert_eq!(r.max(), w.diff);
    assert!(r.to_string().contains("\"RigTwo/head\" frame 12"), "{r}");

    // A dump against itself with one value changed.
    let mut other = t.clone();
    let i = other.object_index("Blob").unwrap();
    other.matrix_world.data[(5 * 7 + i) * 16 + 3] += 0.5;
    let r = t.compare(&other, 4).unwrap();
    let w = r.worst().unwrap();
    assert_eq!((w.kind, w.name.as_str(), w.frame, w.component, r.worst.len()), (Kind::MatrixWorld, "Blob", 6.0, 3, 1));
}

/// Two dumps of one scene against each other (`TRUTH_A`, `TRUTH_B`: their folders), e.g. Blender against itself:
/// `TRUTH_A=... TRUTH_B=... cargo test ... --features truth -- --ignored compare_dumps --nocapture`.
#[test]
#[ignore]
fn compare_dumps() {
    let a = Truth::read(std::env::var("TRUTH_A").unwrap()).unwrap();
    let b = Truth::read(std::env::var("TRUTH_B").unwrap()).unwrap();
    let r = a.compare(&b, 10).unwrap();
    println!("{r}");
    assert_eq!(r.max(), 0.0);
}

#[test]
fn empty_families() {
    let t = Truth::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/truth/empty")).unwrap();
    assert_eq!(t.frames, [1.0, 2.0, 3.0]);
    assert_eq!(t.objects, ["Lone", "Bare", "Void"]);
    assert_eq!(t.matrix_world("Lone", 2).unwrap()[3], 1.0);
    assert!(t.shape_keys.is_empty() && t.cameras.is_empty() && t.influence_keys.is_empty());
    assert_eq!(t.influences.shape, [3, 0]);
    assert_eq!(t.armatures[0].matrices.shape, [3, 0, 16]);
    assert!(t.bone_matrices("Bare", 2).unwrap().is_empty());
    assert_eq!(t.curves[0].1.shape, [3, 0, 4]);
    assert!(t.curve_points("Void", 2).unwrap().is_empty());
    let mut c = Comparison::new(2);
    c.bones(&t, "Bare", 1, &[]).unwrap();
    c.curve_points(&t, "Void", 1, &[]).unwrap();
    let r = t.compare(&t, 2).unwrap();
    assert_eq!((r.max(), r.frames), (0.0, 3));
}

/// Every dump folder named in `TRUTH_DIRS` (colon-separated) reads.
#[test]
#[ignore]
fn read_dumps() {
    for d in std::env::var("TRUTH_DIRS").unwrap().split(':') {
        let t = Truth::read(d).unwrap();
        println!("{d}: {} frames, {} objects, {} armatures, {} keys, {} cameras, {} curves, {} influences",
            t.frames.len(), t.objects.len(), t.armatures.len(), t.shape_keys.len(), t.cameras.len(), t.curves.len(), t.influence_keys.len());
    }
}
