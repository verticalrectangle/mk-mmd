#![cfg(feature = "con_track")]
//! Limit Rotation, Damped Track, Locked Track and Track To against Blender's numbers
//! (`tests/data/con_track/*.json`, written by `tests/blender/con_track_cases.py`).

use mkr_rig::con_track::*;
use mkr_rig::math::{mat4_rows, DMat4};
use serde_json::Value;

const TOL: f64 = 2e-5;

fn mat(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    mat4_rows(&a.try_into().unwrap())
}

fn cases(group: &str) -> Vec<Value> {
    let path = format!("{}/tests/data/con_track/{group}.json", env!("CARGO_MANIFEST_DIR"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn diff(a: &DMat4, b: &DMat4) -> f64 {
    a.to_cols_array().iter().zip(b.to_cols_array()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// Runs every case of the groups, failing with the worst ones; returns the largest difference.
fn check(groups: &[&str], eval: impl Fn(&Value) -> DMat4) -> f64 {
    let mut worst = 0.0f64;
    let mut worst_name = String::new();
    let mut bad = Vec::new();
    for group in groups {
        for case in cases(group) {
            let got = eval(&case);
            let d = diff(&got, &mat(&case["expect"]));
            if d > worst {
                worst = d;
                worst_name = case["name"].as_str().unwrap().to_string();
            }
            if !(d <= TOL) {
                bad.push(format!("{} {d:.3e}", case["name"].as_str().unwrap()));
            }
        }
    }
    eprintln!("{groups:?}: largest difference {worst:.3e} ({worst_name})");
    assert!(bad.is_empty(), "{} cases differ: {:#?}", bad.len(), bad);
    worst
}

fn track(case: &Value) -> TrackAxis {
    TrackAxis::from_blender(case["settings"]["track_axis"].as_str().unwrap()).unwrap()
}

/// The target's position, checking a bone target's matrix against the one Blender used.
fn target(case: &Value) -> DMat4 {
    let t = mat(&case["target"]);
    if let Some(b) = case.get("bone_target") {
        let m = mat(&b["armature"])
            * bone_target_matrix(
                &mat(&b["pose"]),
                b["length"].as_f64().unwrap(),
                b["head_tail"].as_f64().unwrap(),
                false,
            )
            .unwrap();
        assert!(diff(&m, &t) < TOL, "{}: bone target {}", case["name"], diff(&m, &t));
    }
    t
}

#[test]
fn limit_rotation_cases() {
    check(&["limit_rotation", "limit_rotation_bone"], |case| {
        let s = &case["settings"];
        let ax = |k: &str| ["x", "y", "z"].map(|a| s[format!("{k}_{a}")].clone());
        let settings = LimitRotation {
            use_limit: ax("use_limit").map(|v| v.as_bool().unwrap()),
            min: ax("min").map(|v| v.as_f64().unwrap()),
            max: ax("max").map(|v| v.as_f64().unwrap()),
            euler_order: LimitRotation::euler_order_from_blender(s["euler_order"].as_str().unwrap()).unwrap(),
            use_legacy_behavior: s["use_legacy_behavior"].as_bool().unwrap(),
        };
        let order = EulerOrder::of_rotation_mode(case["owner_rotation_mode"].as_str().unwrap()).unwrap();
        limit_rotation(&mat(&case["owner"]), &settings, order).unwrap()
    });
}

#[test]
fn damped_track_cases() {
    check(&["damped_track", "damped_track_bone", "damped_track_bench"], |case| {
        damped_track(&mat(&case["owner"]), target(case).w_axis.truncate(), track(case))
    });
}

#[test]
fn locked_track_cases() {
    check(&["locked_track", "locked_track_bone"], |case| {
        let lock = LockAxis::from_blender(case["settings"]["lock_axis"].as_str().unwrap()).unwrap();
        locked_track(&mat(&case["owner"]), target(case).w_axis.truncate(), track(case), lock)
    });
}

#[test]
fn track_to_cases() {
    check(&["track_to"], |case| {
        let s = &case["settings"];
        let up = UpAxis::from_blender(s["up_axis"].as_str().unwrap()).unwrap();
        track_to(&mat(&case["owner"]), &target(case), track(case), up, s["use_target_z"].as_bool().unwrap())
    });
}

#[test]
fn unknown_settings_are_errors() {
    assert!(TrackAxis::from_blender("TRACK_W").is_err());
    assert!(LockAxis::from_blender("LOCK_W").is_err());
    assert!(UpAxis::from_blender("UP_W").is_err());
    assert!(LimitRotation::euler_order_from_blender("XXY").is_err());
    assert!(EulerOrder::of_rotation_mode("SPIN").is_err());
    assert!(bone_target_matrix(&DMat4::IDENTITY, 1.0, 0.5, true).is_err());
}
