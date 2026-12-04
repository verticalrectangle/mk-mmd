#![cfg(feature = "con_more")]
//! Child Of, Limit Location, Limit Scale, Copy Scale and Limit Distance against Blender's numbers
//! (`tests/data/con_more/*.json`, written by `tests/blender/con_more_cases.py`).

mod common;

use anyhow::{Context, Result};
use mkr_rig::con_copy::bone_target_at;
use mkr_rig::con_more::*;
use mkr_rig::math::{mat4_rows, DMat4, EulerOrder};
use serde_json::Value;

const TOL: f64 = 2e-5;

fn mat(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    mat4_rows(&a.try_into().unwrap())
}

fn b(set: &Value, key: &str) -> bool {
    set[key].as_bool().unwrap_or_else(|| panic!("setting {key}"))
}

fn f(set: &Value, key: &str) -> f64 {
    set[key].as_f64().unwrap_or_else(|| panic!("setting {key}"))
}

fn flags(set: &Value, prefix: &str) -> [bool; 3] {
    ["x", "y", "z"].map(|a| b(set, &format!("{prefix}{a}")))
}

fn values(set: &Value, prefix: &str) -> [f64; 3] {
    ["x", "y", "z"].map(|a| f(set, &format!("{prefix}{a}")))
}

fn limits(set: &Value) -> Limits {
    Limits {
        use_min: flags(set, "use_min_"),
        use_max: flags(set, "use_max_"),
        min: values(set, "min_"),
        max: values(set, "max_"),
    }
}

/// The case's result and the matrix Blender gave to compare it with.
fn evaluate(case: &Value) -> Result<(DMat4, DMat4)> {
    let set = &case["settings"];
    let owner = mat(&case["owner"]);
    let target = || -> Result<DMat4> {
        let t = mat(&case["target"]);
        match case["target_bone"].as_object() {
            Some(bone) => bone_target_at(
                &t,
                bone["length"].as_f64().unwrap(),
                set["head_tail"].as_f64().unwrap_or(0.0),
                set["use_bbone_shape"].as_bool().unwrap_or(false),
                bone["bbone_segments"].as_u64().unwrap() as u32,
            ),
            None => Ok(t),
        }
    };
    let expected = mat(&case["expected"]);
    Ok(match case["type"].as_str().unwrap() {
        "CHILD_OF" => {
            let c = ChildOf {
                use_location: flags(set, "use_location_"),
                use_rotation: flags(set, "use_rotation_"),
                use_scale: flags(set, "use_scale_"),
                inverse_matrix: mat(&set["inverse_matrix"]),
                set_inverse_pending: b(set, "set_inverse_pending"),
            };
            let order = |key: &str| EulerOrder::of_rotation_mode(case[key].as_str().unwrap());
            let got = child_of(&owner, &target()?, &c, order("target_rotation_mode")?, order("owner_rotation_mode")?)?;
            // Its result is the world matrix: in another owner space the case holds that too.
            let want = if case["expected_world"].is_null() { expected } else { mat(&case["expected_world"]) };
            (got, want)
        }
        "LIMIT_LOCATION" => (limit_location(&owner, &limits(set)), expected),
        "LIMIT_SCALE" => (limit_scale(&owner, &limits(set)), expected),
        "COPY_SCALE" => {
            let c = CopyScale {
                use_axis: flags(set, "use_"),
                power: f(set, "power"),
                use_make_uniform: b(set, "use_make_uniform"),
                use_offset: b(set, "use_offset"),
                use_add: b(set, "use_add"),
            };
            (copy_scale(&owner, &target()?, &c), expected)
        }
        "LIMIT_DISTANCE" => {
            let c = LimitDistance {
                distance: f(set, "distance"),
                limit_mode: LimitMode::from_name(set["limit_mode"].as_str().unwrap())?,
            };
            (limit_distance(&owner, &target()?, &c)?, expected)
        }
        other => anyhow::bail!("constraint {other}"),
    })
}

fn check(file: &str) {
    let path = format!("{}/tests/data/con_more/{file}.json", env!("CARGO_MANIFEST_DIR"));
    let data: Value = serde_json::from_str(&common::read_to_string(&path).unwrap()).unwrap();
    let mut worst = std::collections::BTreeMap::<String, (f64, String, usize)>::new();
    let mut failed = Vec::new();
    for case in data["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (got, want) = evaluate(case).with_context(|| name.to_string()).unwrap();
        let diff = (got - want).to_cols_array().iter().fold(0.0f64, |m, d| m.max(d.abs()));
        let w = worst.entry(case["type"].as_str().unwrap().to_string()).or_insert((0.0, String::new(), 0));
        w.2 += 1;
        if diff > w.0 {
            (w.0, w.1) = (diff, name.to_string());
        }
        if !(diff <= TOL) {
            failed.push(format!("{name}: {diff:.3e} settings {}", case["settings"]));
        }
    }
    for (kind, (d, name, n)) in &worst {
        println!("{file}: {kind} {n} cases, largest difference {d:.3e} ({name})");
    }
    assert!(failed.is_empty(), "{} cases off by more than {TOL}:\n{}", failed.len(), failed.join("\n"));
}

#[test]
fn child_of_objects() {
    check("child_of_objects");
}

#[test]
fn child_of_bones() {
    check("child_of_bones");
}

#[test]
fn limit_location_objects() {
    check("limit_location_objects");
}

#[test]
fn limit_location_bones() {
    check("limit_location_bones");
}

#[test]
fn limit_scale_objects() {
    check("limit_scale_objects");
}

#[test]
fn limit_scale_bones() {
    check("limit_scale_bones");
}

#[test]
fn copy_scale_objects() {
    check("copy_scale_objects");
}

#[test]
fn copy_scale_bones() {
    check("copy_scale_bones");
}

#[test]
fn limit_distance_objects() {
    check("limit_distance_objects");
}

#[test]
fn limit_distance_bones() {
    check("limit_distance_bones");
}

/// The settings the library and the scenes make.
#[test]
fn survey_settings() {
    check("survey");
}

/// Child Of with every channel off; Copy Scale made uniform from no axis.
#[test]
fn edges() {
    check("edges");
}

#[test]
fn unset_inputs_are_errors() {
    let c = ChildOf {
        use_location: [true; 3],
        use_rotation: [true; 3],
        use_scale: [true; 3],
        inverse_matrix: DMat4::IDENTITY,
        set_inverse_pending: true,
    };
    let err = child_of(&DMat4::IDENTITY, &DMat4::IDENTITY, &c, EulerOrder::Xyz, EulerOrder::Xyz).unwrap_err();
    assert!(err.to_string().contains("set_inverse_pending"));
    let c = LimitDistance { distance: 0.0, limit_mode: LimitMode::Inside };
    let err = limit_distance(&DMat4::IDENTITY, &DMat4::IDENTITY, &c).unwrap_err();
    assert!(err.to_string().contains("distance 0"));
    assert!(LimitMode::from_name("LIMITDIST_ELSEWHERE").is_err());
}
