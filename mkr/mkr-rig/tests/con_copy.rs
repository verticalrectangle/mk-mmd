#![cfg(feature = "con_copy")]
//! Copy Transforms, Copy Rotation, Copy Location and Transformation against Blender's numbers
//! (`tests/data/con_copy/*.json`, written by `tests/blender/con_copy_cases.py`).

mod common;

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
    let data: Value = serde_json::from_str(&common::read_to_string(&path).unwrap()).unwrap();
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

// Bit equality with Blender's 32-bit numbers: `bits_<family>_<k>.json` (see the case script for the layout).
mod bits {
    use super::*;
    use glam::{Mat4, Vec4};
    use std::collections::BTreeMap;

    fn hex_floats(s: &str) -> Vec<f32> {
        (0..s.len() / 8)
            .map(|i| {
                let b: Vec<u8> = (0..4).map(|k| u8::from_str_radix(&s[i * 8 + k * 2..i * 8 + k * 2 + 2], 16).unwrap()).collect();
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    /// The first three rows (row-major), the last 0 0 0 1.
    fn rows12(r: &[f32]) -> Mat4 {
        let mut a = [0.0f32; 16];
        a[..12].copy_from_slice(&r[..12]);
        a[15] = 1.0;
        Mat4::from_cols_array(&a).transpose()
    }

    /// The largest difference in float steps.
    fn steps(a: &Mat4, b: &Mat4) -> u32 {
        a.to_cols_array()
            .iter()
            .zip(b.to_cols_array().iter())
            .map(|(x, y)| (x.to_bits() as i32 as i64 - y.to_bits() as i32 as i64).unsigned_abs() as u32)
            .max()
            .unwrap()
    }

    /// `a b` as Blender forms a 4x4 product in 32 bits (each entry's four products summed in pairs).
    fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
        let col = |c: Vec4| (a.x_axis * c.x + a.y_axis * c.y) + (a.z_axis * c.z + a.w_axis * c.w);
        Mat4::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis), col(b.w_axis))
    }

    fn per_case<'a>(v: &'a Value, i: usize) -> &'a str {
        match v {
            Value::String(s) => s,
            Value::Array(a) => a[i].as_str().unwrap(),
            _ => panic!("{v}"),
        }
    }

    fn bits3(s: &str) -> [bool; 3] {
        let b = s.as_bytes();
        [b[0] == b'1', b[1] == b'1', b[2] == b'1']
    }

    enum Con {
        Transforms(CopyTransforms),
        Rotation(CopyRotation),
        Location(CopyLocation),
        Transformation(Transformation),
    }

    /// The constraint of a settings string, and the setting it is tallied under.
    fn parse(ty: &str, s: &str, ranges: &[f32]) -> (Con, String) {
        let p: Vec<&str> = s.split(',').collect();
        match ty {
            "COPY_TRANSFORMS" => (
                Con::Transforms(CopyTransforms {
                    mix_mode: TransformsMix::from_name(p[0]).unwrap(),
                    remove_target_shear: p[1] == "1",
                }),
                format!("mix {} shear {}", p[0], p[1]),
            ),
            "COPY_ROTATION" => (
                Con::Rotation(CopyRotation {
                    mix_mode: RotationMix::from_name(p[0]).unwrap(),
                    euler_order: EulerOrder::setting(p[1]).unwrap(),
                    use_axis: bits3(p[2]),
                    invert: bits3(p[3]),
                }),
                format!("mix {}", p[0]),
            ),
            "COPY_LOCATION" => (
                Con::Location(CopyLocation { use_axis: bits3(p[0]), invert: bits3(p[1]), use_offset: p[2] == "1" }),
                "all".to_string(),
            ),
            "TRANSFORM" => {
                let r = |k: usize| std::array::from_fn(|i| f64::from(ranges[3 * k + i]));
                let c = Transformation {
                    map_from: TransformChannel::from_name(p[0]).unwrap(),
                    map_to: TransformChannel::from_name(p[1]).unwrap(),
                    from_rotation_mode: FromRotationMode::from_name(p[2]).unwrap(),
                    to_euler_order: EulerOrder::setting(p[3]).unwrap(),
                    mix_mode: LocationMix::from_name(p[4]).unwrap(),
                    mix_mode_rot: TransformRotationMix::from_name(p[5]).unwrap(),
                    mix_mode_scale: ScaleMix::from_name(p[6]).unwrap(),
                    use_motion_extrapolate: p[7] == "1",
                    map_to_from: [p[8], p[9], p[10]].map(|a| axis_from_name(a).unwrap()),
                    from_min: r(0),
                    from_max: r(1),
                    to_min: r(2),
                    to_max: r(3),
                };
                let from = if p[0] == "ROTATION" { format!("ROTATION/{}", p[2]) } else { p[0].to_string() };
                let mix = match p[1] {
                    "LOCATION" => p[4],
                    "ROTATION" => p[5],
                    _ => p[6],
                };
                (Con::Transformation(c), format!("{from} to {} {mix}", p[1]))
            }
            other => panic!("{other}"),
        }
    }

    /// Every case: the 32-bit functions on Blender's own input bits, the output compared bit for bit. Tallied per
    /// family (the reference scene's settings: `*_bench*`) and, for the families of every option, per setting.
    #[test]
    fn bit_equal_blender() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/con_copy");
        let mut tally: BTreeMap<String, (usize, usize, u32)> = BTreeMap::new();
        let mut files: Vec<_> = common::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("bits_"))
            .collect();
        files.sort();
        assert!(!files.is_empty());
        for path in files {
            let f: Value = serde_json::from_slice(&common::read(&path).unwrap()).unwrap();
            let family = f["family"].as_str().unwrap();
            let ty = f["type"].as_str().unwrap();
            let n = f["n"].as_u64().unwrap() as usize;
            let bone = f["bone"].as_bool().unwrap_or(false);
            let data = hex_floats(f["data"].as_str().unwrap());
            let ranges = f["ranges"].as_str().map(hex_floats).unwrap_or_default();
            let stride = if bone { 50 } else { 36 };
            assert_eq!(data.len(), n * stride, "{}", path.display());
            for i in 0..n {
                let d = &data[i * stride..(i + 1) * stride];
                let r = if ranges.len() == 12 { &ranges[..] } else if ranges.is_empty() { &[][..] } else { &ranges[i * 12..i * 12 + 12] };
                let (con, setting) = parse(ty, per_case(&f["settings"], i), r);
                let order = EulerOrder::of_rotation_mode(per_case(&f["modes"], i)).unwrap();
                let owner = rows12(&d[0..12]);
                let (target, want) = if bone {
                    let (world, pose, length, head_tail) = (rows12(&d[12..24]), rows12(&d[24..36]), d[36], d[37]);
                    let at = bone_target_at_f32(&pose, length, head_tail, false, 1).unwrap();
                    (mul4(&world, &at), rows12(&d[38..50]))
                } else {
                    (rows12(&d[12..24]), rows12(&d[24..36]))
                };
                let got = match &con {
                    Con::Transforms(c) => copy_transforms_f32(&owner, &target, c),
                    Con::Rotation(c) => copy_rotation_f32(&owner, &target, c, order),
                    Con::Location(c) => copy_location_f32(&owner, &target, c),
                    Con::Transformation(c) => transformation_f32(&owner, &target, c, order),
                };
                let s = steps(&got, &want);
                let key = if family.contains("bench") { family.to_string() } else { format!("{family}: {setting}") };
                let e = tally.entry(key).or_default();
                e.1 += 1;
                if s == 0 {
                    e.0 += 1;
                }
                e.2 = e.2.max(s);
            }
        }
        let mut bad = Vec::new();
        for (key, (eq, n, worst)) in &tally {
            println!("{key}: {eq} of {n} bit-equal ({:.1}%, largest difference {worst} float steps)", 100.0 * *eq as f64 / *n as f64);
            if eq != n {
                bad.push(key.clone());
            }
        }
        assert!(bad.is_empty(), "not bit-equal: {bad:?}");
    }
}
