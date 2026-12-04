#![cfg(feature = "con_copy")]
//! Copy Transforms, Copy Rotation, Copy Location and Transformation against Blender's numbers
//! (`tests/data/con_copy/*.json`, written by `tests/blender/con_copy_cases.py`).

use anyhow::{Context, Result};
use mkr_rig::con_copy::*;
use mkr_rig::math::{mat4_rows, DMat4, EulerOrder};
use serde_json::Value;

const TOL: f64 = 2e-5;

fn mat(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    mat4_rows(&a.try_into().unwrap())
}

fn s<'a>(set: &'a Value, key: &str) -> &'a str {
    set[key].as_str().unwrap_or_else(|| panic!("setting {key}"))
}

fn b(set: &Value, key: &str) -> bool {
    set[key].as_bool().unwrap_or_else(|| panic!("setting {key}"))
}

fn f(set: &Value, key: &str) -> f64 {
    set[key].as_f64().unwrap_or_else(|| panic!("setting {key}"))
}

fn xyz(set: &Value, prefix: &str, suffix: &str) -> [f64; 3] {
    ["x", "y", "z"].map(|a| f(set, &format!("{prefix}{a}{suffix}")))
}

fn flags(set: &Value, prefix: &str) -> [bool; 3] {
    ["x", "y", "z"].map(|a| b(set, &format!("{prefix}{a}")))
}

fn evaluate(case: &Value) -> Result<DMat4> {
    let set = &case["settings"];
    let owner = mat(&case["owner"]);
    let mut target = mat(&case["target"]);
    if let Some(bone) = case["target_bone"].as_object() {
        target = bone_target_at(
            &target,
            bone["length"].as_f64().unwrap(),
            // Transformation has no head_tail: its bone target is at the head.
            set["head_tail"].as_f64().unwrap_or(0.0),
            set["use_bbone_shape"].as_bool().unwrap_or(false),
            bone["bbone_segments"].as_u64().unwrap() as u32,
        )?;
    }
    let order = EulerOrder::of_rotation_mode(case["owner_rotation_mode"].as_str().unwrap())?;
    Ok(match case["type"].as_str().unwrap() {
        "COPY_TRANSFORMS" => {
            let c = CopyTransforms {
                mix_mode: TransformsMix::from_name(s(set, "mix_mode"))?,
                remove_target_shear: b(set, "remove_target_shear"),
            };
            copy_transforms(&owner, &target, &c)
        }
        "COPY_ROTATION" => {
            let c = CopyRotation {
                use_axis: flags(set, "use_"),
                invert: flags(set, "invert_"),
                mix_mode: RotationMix::from_name(s(set, "mix_mode"))?,
                euler_order: EulerOrder::setting(s(set, "euler_order"))?,
            };
            copy_rotation(&owner, &target, &c, order)
        }
        "COPY_LOCATION" => {
            let c = CopyLocation {
                use_axis: flags(set, "use_"),
                invert: flags(set, "invert_"),
                use_offset: b(set, "use_offset"),
            };
            copy_location(&owner, &target, &c)
        }
        "TRANSFORM" => {
            let map_from = TransformChannel::from_name(s(set, "map_from"))?;
            let map_to = TransformChannel::from_name(s(set, "map_to"))?;
            let suffix = |ch| match ch {
                TransformChannel::Location => "",
                TransformChannel::Rotation => "_rot",
                TransformChannel::Scale => "_scale",
            };
            let c = Transformation {
                map_from,
                from_min: xyz(set, "from_min_", suffix(map_from)),
                from_max: xyz(set, "from_max_", suffix(map_from)),
                from_rotation_mode: FromRotationMode::from_name(s(set, "from_rotation_mode"))?,
                map_to,
                to_min: xyz(set, "to_min_", suffix(map_to)),
                to_max: xyz(set, "to_max_", suffix(map_to)),
                map_to_from: [
                    axis_from_name(s(set, "map_to_x_from"))?,
                    axis_from_name(s(set, "map_to_y_from"))?,
                    axis_from_name(s(set, "map_to_z_from"))?,
                ],
                to_euler_order: EulerOrder::setting(s(set, "to_euler_order"))?,
                mix_mode: LocationMix::from_name(s(set, "mix_mode"))?,
                mix_mode_rot: TransformRotationMix::from_name(s(set, "mix_mode_rot"))?,
                mix_mode_scale: ScaleMix::from_name(s(set, "mix_mode_scale"))?,
                use_motion_extrapolate: b(set, "use_motion_extrapolate"),
            };
            transformation(&owner, &target, &c, order)
        }
        other => anyhow::bail!("constraint {other}"),
    })
}

fn check(file: &str) {
    let path = format!("{}/tests/data/con_copy/{file}.json", env!("CARGO_MANIFEST_DIR"));
    let data: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let mut worst = (0.0f64, String::new());
    let mut failed = Vec::new();
    for case in data["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let got = evaluate(case).with_context(|| name.to_string()).unwrap();
        let want = mat(&case["expected"]);
        let diff = (got - want).to_cols_array().iter().fold(0.0f64, |m, d| m.max(d.abs()));
        if diff > worst.0 {
            worst = (diff, name.to_string());
        }
        if !(diff <= TOL) {
            failed.push(format!("{name}: {diff:.3e} settings {}", case["settings"]));
        }
    }
    println!("{file}: largest difference {:.3e} ({})", worst.0, worst.1);
    assert!(failed.is_empty(), "{} cases off by more than {TOL}:\n{}", failed.len(), failed.join("\n"));
}

#[test]
fn copy_transforms_objects() {
    check("copy_transforms");
}

#[test]
fn copy_rotation_objects() {
    check("copy_rotation");
}

#[test]
fn copy_location_objects() {
    check("copy_location");
}

#[test]
fn transformation_objects() {
    check("transformation");
}

#[test]
fn transformation_from_rotation_objects() {
    check("transformation_rotation");
}

#[test]
fn bones_in_their_spaces() {
    check("bones");
}

#[test]
fn bbone_shape_is_not_implemented() {
    let err = bone_target_at(&DMat4::IDENTITY, 1.0, 0.5, true, 4).unwrap_err();
    assert!(err.to_string().contains("use_bbone_shape"));
}
