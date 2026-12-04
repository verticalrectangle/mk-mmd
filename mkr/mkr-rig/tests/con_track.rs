#![cfg(feature = "con_track")]
//! Limit Rotation, Damped Track, Locked Track and Track To against Blender's numbers
//! (`tests/data/con_track/*.json`, written by `tests/blender/con_track_cases.py`).

mod common;

use mkr_rig::con_track::*;
use mkr_rig::math::{mat4_rows, DMat4, EulerOrder};
use serde_json::Value;

const TOL: f64 = 2e-5;

fn mat(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    mat4_rows(&a.try_into().unwrap())
}

fn cases(group: &str) -> Vec<Value> {
    let path = format!("{}/tests/data/con_track/{group}.json", env!("CARGO_MANIFEST_DIR"));
    let v: Value = serde_json::from_str(&common::read_to_string(&path).unwrap()).unwrap();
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
            euler_order: EulerOrder::setting(s["euler_order"].as_str().unwrap()).unwrap(),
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
    assert!(EulerOrder::setting("XXY").is_err());
    assert!(EulerOrder::of_rotation_mode("SPIN").is_err());
    assert!(bone_target_matrix(&DMat4::IDENTITY, 1.0, 0.5, true).is_err());
}

// Bit equality with Blender's 32-bit numbers: `bits_<family>_<k>.json` (see the case script for the layout). Each test
// prints, per setting, the share of cases whose every float is Blender's to the bit.
mod bits {
    use super::*;
    use glam::Mat4;
    use mkr_rig::math::EulerOrder;
    use std::collections::BTreeMap;
    use std::path::Path;

    pub struct File {
        pub nint: usize,
        pub nfloat: usize,
        pub ints: Vec<i64>,
        pub floats: Vec<f32>,
        /// The armature's world matrix (the bone families).
        #[cfg_attr(not(all(feature = "bone", feature = "conspace")), allow(dead_code))]
        pub world: Option<Mat4>,
    }

    impl File {
        pub fn len(&self) -> usize {
            self.ints.len() / self.nint
        }
        pub fn int(&self, i: usize) -> &[i64] {
            &self.ints[i * self.nint..(i + 1) * self.nint]
        }
        pub fn float(&self, i: usize) -> &[f32] {
            &self.floats[i * self.nfloat..(i + 1) * self.nfloat]
        }
    }

    fn hex_floats(s: &str) -> Vec<f32> {
        (0..s.len() / 8)
            .map(|i| {
                let b: Vec<u8> = (0..4).map(|k| u8::from_str_radix(&s[i * 8 + k * 2..i * 8 + k * 2 + 2], 16).unwrap()).collect();
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    pub fn rows32(r: &[f32]) -> Mat4 {
        Mat4::from_cols_array(&r[..16].try_into().unwrap()).transpose()
    }

    /// The largest difference between two matrices in float steps (0: bit-equal).
    pub fn steps(a: &Mat4, b: &Mat4) -> u32 {
        a.to_cols_array()
            .iter()
            .zip(b.to_cols_array().iter())
            .map(|(x, y)| (x.to_bits() as i32 as i64 - y.to_bits() as i32 as i64).unsigned_abs() as u32)
            .max()
            .unwrap()
    }

    /// Every file of a family.
    pub fn files(family: &str) -> Vec<File> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/con_track");
        let mut out = Vec::new();
        for k in 0.. {
            let path = dir.join(format!("bits_{family}_{k}.json"));
            if !common::exists(&path) {
                break;
            }
            let v: Value = serde_json::from_slice(&common::read(&path).unwrap()).unwrap();
            out.push(File {
                nint: v["nint"].as_u64().unwrap() as usize,
                nfloat: v["nfloat"].as_u64().unwrap() as usize,
                ints: v["ints"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect(),
                floats: hex_floats(v["floats"].as_str().unwrap()),
                world: v.get("world").map(|w| rows32(&hex_floats(w.as_str().unwrap()))),
            });
        }
        out
    }

    /// Per setting: bit-equal cases, cases, largest difference in float steps.
    #[derive(Default)]
    pub struct Tally(pub BTreeMap<String, (usize, usize, u32)>);

    impl Tally {
        pub fn count(&mut self, key: String, s: u32) {
            let e = self.0.entry(key).or_default();
            e.0 += (s == 0) as usize;
            e.1 += 1;
            e.2 = e.2.max(s);
        }

        pub fn report(&self) {
            assert!(!self.0.is_empty(), "no cases");
            let mut bad = Vec::new();
            for (key, (eq, n, worst)) in &self.0 {
                println!("{key}: {eq} of {n} bit-equal ({:.2}%; largest difference {worst} float steps)", 100.0 * *eq as f64 / *n as f64);
                if eq != n {
                    bad.push(key.clone());
                }
            }
            assert!(bad.is_empty(), "not bit-equal: {bad:?}");
        }
    }

    const TRACKS: [TrackAxis; 6] = [TrackAxis::X, TrackAxis::Y, TrackAxis::Z, TrackAxis::NegX, TrackAxis::NegY, TrackAxis::NegZ];
    const TRACK_NAMES: [&str; 6] = ["X", "Y", "Z", "-X", "-Y", "-Z"];
    const ORDERS: [&str; 7] = ["AUTO", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"];
    const MODES: [&str; 8] = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "QUATERNION", "AXIS_ANGLE"];

    #[test]
    fn limit_rotation_objects_bit_equal() {
        let mut tally = Tally::default();
        for family in ["limit_object", "limit_object_far", "limit_object_gimbal"] {
            for f in files(family) {
                for i in 0..f.len() {
                    let (n, x) = (f.int(i), f.float(i));
                    let s = LimitRotation {
                        use_limit: [n[0] != 0, n[1] != 0, n[2] != 0],
                        min: [x[0] as f64, x[2] as f64, x[4] as f64],
                        max: [x[1] as f64, x[3] as f64, x[5] as f64],
                        euler_order: EulerOrder::setting(ORDERS[n[3] as usize]).unwrap(),
                        use_legacy_behavior: n[4] != 0,
                    };
                    let order = EulerOrder::of_rotation_mode(MODES[n[5] as usize]).unwrap();
                    let got = limit_rotation_f32(&rows32(&x[6..22]), &s, order).unwrap();
                    let key = format!(
                        "{family}: order {}{}",
                        ORDERS[n[3] as usize],
                        if s.use_legacy_behavior { ", legacy" } else { "" }
                    );
                    tally.count(key, steps(&got, &rows32(&x[22..38])));
                }
            }
        }
        tally.report();
    }

    fn tracking(families: [&str; 2], name: &str, eval: impl Fn(&Mat4, &Mat4, &[i64]) -> Mat4, key: impl Fn(&[i64]) -> String) {
        let mut tally = Tally::default();
        for family in families {
            for f in files(family) {
                for i in 0..f.len() {
                    let (n, x) = (f.int(i), f.float(i));
                    let got = eval(&rows32(&x[0..16]), &rows32(&x[16..32]), n);
                    tally.count(format!("{family}: {name} {}", key(n)), steps(&got, &rows32(&x[32..48])));
                }
            }
        }
        tally.report();
    }

    #[test]
    fn damped_track_objects_bit_equal() {
        tracking(
            ["damped_object", "damped_object_far"],
            "track",
            |o, t, n| damped_track_f32(o, t.w_axis.truncate(), TRACKS[n[0] as usize]),
            |n| TRACK_NAMES[n[0] as usize].to_string(),
        );
    }

    #[test]
    fn locked_track_objects_bit_equal() {
        tracking(
            ["locked_object", "locked_object_far"],
            "track",
            |o, t, n| locked_track_f32(o, t.w_axis.truncate(), TRACKS[n[0] as usize], [LockAxis::X, LockAxis::Y, LockAxis::Z][n[1] as usize]),
            |n| format!("{} lock {}", TRACK_NAMES[n[0] as usize], TRACK_NAMES[n[1] as usize]),
        );
    }

    #[test]
    fn track_to_objects_bit_equal() {
        tracking(
            ["trackto_object", "trackto_object_far"],
            "track",
            |o, t, n| track_to_f32(o, t, TRACKS[n[0] as usize], [UpAxis::X, UpAxis::Y, UpAxis::Z][n[1] as usize], n[2] != 0),
            |n| format!("{} up {}{}", TRACK_NAMES[n[0] as usize], TRACK_NAMES[n[1] as usize], if n[2] != 0 { " target z" } else { "" }),
        );
    }

    /// Bones constrained as on the bench, with Blender's own parent poses fed in: the constraint stack's input formed
    /// from the pose before (armature world times it, then to owner space) and its result taken back to pose space, as
    /// Blender does round each constraint, with the `conspace` and `bone` modules' 32-bit steps.
    #[cfg(all(feature = "bone", feature = "conspace"))]
    mod bones {
        use super::*;
        use glam::Vec3;
        use mkr_rig::bone::{BoneRest, BoneRest32, InheritScale, Parent32, ParentTransform32, mul_f32};
        use mkr_rig::conspace::{BoneSpaces32, Space, convert_bone_f32};

        const INHERIT: [&str; 6] = ["FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE", "NONE_LEGACY"];
        /// The bench's six Limit Rotation settings, in the case script's order (BENCH_LIMITS).
        fn bench_limit(v: usize) -> LimitRotation {
            let r = |deg: f64| (deg.to_radians() as f32) as f64;
            let y = |lo: f64, hi: f64| LimitRotation {
                use_limit: [false, true, false],
                min: [0.0, lo, 0.0],
                max: [0.0, hi, 0.0],
                euler_order: None,
                use_legacy_behavior: false,
            };
            match v {
                0 => y(-r(85.0), r(85.0)),
                1 => y(-r(75.0), r(75.0)),
                2 => LimitRotation { euler_order: Some(EulerOrder::Yxz), ..y(-r(15.0), r(15.0)) },
                3 => LimitRotation {
                    use_limit: [true, false, false],
                    min: [r(0.5), 0.0, 0.0],
                    max: [(std::f64::consts::PI as f32) as f64, 0.0, 0.0],
                    ..y(0.0, 0.0)
                },
                4 => y(-r(85.0), r(75.0)),
                _ => y(-r(75.0), r(85.0)),
            }
        }
        const BENCH_NAMES: [&str; 6] = ["Y ±85°", "Y ±75°", "Y ±15° YXZ", "X 0.5°..180°", "Y -85°..75°", "Y -75°..85°"];

        fn rests(f: &File) -> Vec<BoneRest32> {
            (0..f.len())
                .map(|i| {
                    let (n, x) = (f.int(i), f.float(i));
                    let d = |s: &[f32]| s.iter().map(|&v| v as f64).collect::<Vec<_>>();
                    let rest = BoneRest {
                        matrix_local: mkr_rig::math::mat4_rows(&d(&x[13..29]).try_into().unwrap()),
                        length: x[12] as f64,
                        inherit_rotation: n[2] & 1 != 0,
                        inherit_scale: InheritScale::from_name(INHERIT[n[1] as usize]).unwrap(),
                        local_location: n[2] & 2 != 0,
                        connected: n[2] & 4 != 0,
                    };
                    BoneRest32::new(&rest, &d(&x[0..9]).try_into().unwrap(), d(&x[9..12]).try_into().unwrap())
                })
                .collect()
        }

        /// Runs `step` (owner space `space`) on every constrained bone of the families; per setting the share of bones
        /// whose pose after (the last 16 floats of a bone) is Blender's to the bit.
        fn run(families: [&str; 2], space: Space, step: impl Fn(&Mat4, &[i64], &[f32]) -> (Mat4, String)) {
            let mut tally = Tally::default();
            for family in families {
                for f in files(family) {
                    let world = f.world.unwrap();
                    let rests = rests(&f);
                    let poses: Vec<Mat4> = (0..f.len()).map(|i| rows32(&f.float(i)[29..45])).collect();
                    for i in 0..f.len() {
                        let (n, x) = (f.int(i), f.float(i));
                        if n[3] < 0 {
                            continue;
                        }
                        let parent = (n[0] >= 0).then(|| Parent32 { rest: &rests[n[0] as usize], pose: &poses[n[0] as usize] });
                        let sp = BoneSpaces32::new(world, rests[i].matrix_local, ParentTransform32::new(&rests[i], parent));
                        let before = poses[i];
                        let input = convert_bone_f32(&sp, None, &mul_f32(&world, &before), Space::World, space).unwrap();
                        let (out, key) = step(&input, n, x);
                        let mut pose = mul_f32(&sp.armature_world_inverse, &convert_bone_f32(&sp, None, &out, space, Space::World).unwrap());
                        if rests[i].connected {
                            pose.w_axis = before.w_axis.truncate().extend(pose.w_axis.w);
                        }
                        tally.count(format!("{family}: {key}"), steps(&pose, &rows32(&x[x.len() - 16..])));
                    }
                }
            }
            tally.report();
        }

        #[test]
        fn limit_rotation_bench_bones_bit_equal() {
            run(["limit_bone", "limit_bone_far"], Space::Local, |input, n, _| {
                let v = n[3] as usize;
                (limit_rotation_f32(input, &bench_limit(v), EulerOrder::Xyz).unwrap(), BENCH_NAMES[v].to_string())
            });
        }

        #[test]
        fn locked_track_bench_bones_bit_equal() {
            run(["locked_bone", "locked_bone_far"], Space::World, |input, _, x| {
                let target: Vec3 = rows32(&x[45..61]).w_axis.truncate();
                (locked_track_f32(input, target, TrackAxis::X, LockAxis::Y), "track X lock Y".to_string())
            });
        }
    }
}
