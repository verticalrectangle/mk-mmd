#![cfg(feature = "scenediff")]
//! Two scene files compared: the small scene of `tests/data/scene/small` against itself, against a copy in another
//! order (the same), and against copies with one thing changed each (a key's value, a key's count, a constraint's
//! order, a missing object, a hashed name, a custom property), made here. `bench13` (ignored: run with `--ignored
//! --nocapture`, release) compares two reads of the bench's scene file and times it.

use std::path::{Path, PathBuf};
use std::time::Instant;

use mkr_rig::scenediff::{self, Options, Report, Side};
use serde_json::{Value, json};

fn small() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/scene/small")
}

/// A copy of the small scene named `name`: its `scene.json` text through `text`, then its tree through `doc`, its key
/// values through `values`.
fn copy(name: &str, text: impl FnOnce(String) -> String, doc: impl FnOnce(&mut Value), values: impl FnOnce(&mut [f32])) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("scenediff").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for e in std::fs::read_dir(small()).unwrap() {
        let e = e.unwrap();
        std::fs::copy(e.path(), dir.join(e.file_name())).unwrap();
    }
    let t = text(std::fs::read_to_string(dir.join("scene.json")).unwrap());
    let mut d: Value = serde_json::from_str(&t).unwrap();
    doc(&mut d);
    std::fs::write(dir.join("scene.json"), serde_json::to_vec(&d).unwrap()).unwrap();
    let raw = std::fs::read(dir.join("key_value.f32")).unwrap();
    let mut v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    values(&mut v);
    std::fs::write(dir.join("key_value.f32"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    dir
}

fn edit(name: &str, doc: impl FnOnce(&mut Value)) -> PathBuf {
    copy(name, |t| t, doc, |_| {})
}

fn compare(a: &Path, b: &Path, map: &[&str], opt: &Options) -> Report {
    let map: Vec<String> = map.iter().map(|s| s.to_string()).collect();
    let (a, b) = (Side::read(a, &map).unwrap(), Side::read(b, &map).unwrap());
    scenediff::diff(&a, &b, opt).unwrap()
}

fn lines(r: &Report) -> Vec<&str> {
    r.diffs.iter().map(|d| d.line.as_str()).collect()
}

fn object<'v>(d: &'v mut Value, name: &str) -> &'v mut Value {
    d["objects"].as_array_mut().unwrap().iter_mut().find(|o| o["name"] == name).unwrap()
}

/// F-curve `path[index]` of action `action`: its index and its keys' start.
fn curve(action: &str, path: &str, index: i64) -> (usize, usize) {
    let d: Value = serde_json::from_slice(&std::fs::read(small().join("scene.json")).unwrap()).unwrap();
    let act = d["actions"].as_array().unwrap().iter().find(|a| a["name"] == action).unwrap();
    for i in act["fcurves"].as_array().unwrap() {
        let i = i.as_u64().unwrap() as usize;
        let fc = &d["fcurves"][i];
        if fc["data_path"] == path && fc["array_index"] == index {
            return (i, fc["keys"][0].as_u64().unwrap() as usize);
        }
    }
    panic!("no curve {path}[{index}] in {action}");
}

#[test]
fn small_against_itself() {
    let r = compare(&small(), &small(), &[], &Options::default());
    assert!(r.same(), "{:#?}", lines(&r));
    for (kind, c) in &r.counts {
        assert_eq!((c.only_a, c.only_b, c.differ), (0, 0, 0), "{kind}");
    }
    // Every kind the small scene holds is there (not how many: other modules' cases extend it).
    for kind in ["object", "pose_bone", "constraint", "bone", "action", "fcurve", "anim", "driver", "variable"] {
        assert!(r.counts(kind).same > 0, "{kind}");
    }
}

/// The order of objects, actions, the curves in the file, a collection's members, drivers: not meaning.
#[test]
fn another_order_is_the_same() {
    let b = edit("order", |d| {
        for key in ["objects", "actions", "anim", "cameras", "curves"] {
            d[key].as_array_mut().unwrap().reverse();
        }
        d["collections"][0]["objects"].as_array_mut().unwrap().reverse();
        // The curves in reverse, every index into them renumbered.
        let n = d["fcurves"].as_array().unwrap().len();
        d["fcurves"].as_array_mut().unwrap().reverse();
        let renumber = |v: &mut Value| *v = json!(n - 1 - v.as_u64().unwrap() as usize);
        for a in d["actions"].as_array_mut().unwrap() {
            a["fcurves"].as_array_mut().unwrap().iter_mut().for_each(renumber);
        }
        for ad in d["anim"].as_array_mut().unwrap() {
            for dr in ad["drivers"].as_array_mut().unwrap() {
                renumber(&mut dr["fcurve"]);
            }
            for t in ad["nla_tracks"].as_array_mut().unwrap() {
                for s in t["strips"].as_array_mut().unwrap() {
                    s["fcurves"].as_array_mut().unwrap().iter_mut().for_each(renumber);
                }
            }
        }
    });
    let r = compare(&small(), &b, &[], &Options::default());
    assert!(r.same(), "{:#?}", lines(&r));
}

#[test]
fn a_key_value() {
    let (_, start) = curve("RigAction", "pose.bones[\"upper\"].rotation_quaternion", 2);
    let b = copy("key", |t| t, |_| {}, |v| v[start + 1] += 0.0125);
    let r = compare(&small(), &b, &[], &Options::default());
    assert_eq!(r.diffs.len(), 1, "{:#?}", lines(&r));
    let d = &r.diffs[0];
    assert!(
        d.line.starts_with("action 'RigAction' fcurve pose.bones[\"upper\"].rotation_quaternion[2]: key 1 (frame "),
        "{}",
        d.line
    );
    assert!(d.line.contains(": value ") && d.line.contains("; 1 of ") && d.line.ends_with(" keys apart"), "{}", d.line);
    let (abs, _) = d.num.unwrap();
    assert!((abs - 0.0125).abs() < 1e-6, "{abs}");
    assert_eq!(d.path, "action/RigAction/fcurve/pose.bones[\"upper\"].rotation_quaternion[2]/keys");
    assert_eq!((r.counts("action").differ, r.counts("action").only_a, r.counts("action").only_b), (1, 0, 0));
    assert_eq!(r.counts("fcurve").differ, 1);
    // Ignored by its path.
    let opt = Options { ignore: vec!["action/RigAction/*/keys".into()], ..Options::default() };
    assert!(compare(&small(), &b, &[], &opt).same());
    // Within the tolerance; NaN against NaN.
    let near = copy("key_near", |t| t, |_| {}, |v| v[start + 1] = f32::from_bits(v[start + 1].to_bits() + 1));
    assert!(compare(&small(), &near, &[], &Options::default()).same());
    let nan_a = copy("key_nan_a", |t| t, |_| {}, |v| v[start] = f32::NAN);
    let nan_b = copy("key_nan_b", |t| t, |_| {}, |v| v[start] = -f32::NAN);
    assert!(compare(&nan_a, &nan_b, &[], &Options::default()).same());
    assert!(!compare(&small(), &nan_b, &[], &Options::default()).same());
}

#[test]
fn a_key_count() {
    let (i, _) = curve("StepB", "location", 0);
    let b = edit("count", |d| {
        let k = &mut d["fcurves"][i]["keys"][1];
        *k = json!(k.as_u64().unwrap() - 1);
    });
    let r = compare(&small(), &b, &[], &Options::default());
    assert_eq!(r.diffs.len(), 1, "{:#?}", lines(&r));
    assert!(r.diffs[0].line.starts_with("action 'StepB' fcurve location[0]: 3 keys against 2 (frames "), "{}", r.diffs[0].line);
}

#[test]
fn a_constraint_order() {
    let stack = |d: &mut Value, names: [&str; 2]| {
        let bones = object(d, "Rig")["pose"]["bones"].as_array_mut().unwrap();
        let tip = bones.iter_mut().find(|b| b["name"] == "tip").unwrap();
        let ik = tip["constraints"][0].clone();
        let cons: Vec<Value> = names
            .iter()
            .map(|n| {
                let mut c = ik.clone();
                c["name"] = json!(n);
                c["props"]["name"] = json!(n);
                c
            })
            .collect();
        tip["constraints"] = json!(cons);
    };
    let a = edit("stack_a", |d| stack(d, ["IK", "IK2"]));
    let b = edit("stack_b", |d| stack(d, ["IK2", "IK"]));
    let r = compare(&a, &b, &[], &Options::default());
    assert_eq!(lines(&r), ["object 'Rig' pose_bone 'tip': constraints order from 0: 'IK', 'IK2' against 'IK2', 'IK'"]);
    assert_eq!(r.counts("pose_bone").differ, 1);
    assert_eq!(r.counts("constraint").differ, 0);
    // A property of one of them.
    let c = edit("stack_c", |d| {
        stack(d, ["IK", "IK2"]);
        let bones = object(d, "Rig")["pose"]["bones"].as_array_mut().unwrap();
        bones.iter_mut().find(|b| b["name"] == "tip").unwrap()["constraints"][1]["props"]["chain_count"] = json!(5);
    });
    let r = compare(&a, &c, &[], &Options::default());
    assert_eq!(r.diffs.len(), 1, "{:#?}", lines(&r));
    assert!(
        r.diffs[0].line.starts_with("object 'Rig' pose_bone 'tip' constraint 'IK2': props.chain_count "),
        "{}",
        r.diffs[0].line
    );
}

#[test]
fn a_missing_object() {
    let b = edit("missing", |d| {
        d["objects"].as_array_mut().unwrap().retain(|o| o["name"] != "Holder");
        d["collections"][0]["objects"].as_array_mut().unwrap().retain(|o| o != "Holder");
    });
    let r = compare(&small(), &b, &[], &Options::default());
    let c = r.counts("object");
    assert_eq!((c.only_a, c.only_b, c.differ), (1, 0, 0));
    let l = lines(&r);
    assert!(l.contains(&"object 'Holder': only in A"), "{l:#?}");
    assert!(l.contains(&"collection 'Scene Collection': objects only in A ['Holder']"), "{l:#?}");
    let r = compare(&b, &small(), &[], &Options::default());
    assert_eq!(r.counts("object").only_b, 1);
}

/// A name with a per-run hash in it: different without `--map`, the same with it.
#[test]
fn a_hashed_name() {
    let a = copy("hash_a", |t| t.replace("Spinner", "mmd_bind8739169719994"), |_| {}, |_| {});
    let b = copy("hash_b", |t| t.replace("Spinner", "mmd_bind-9223363297650549922"), |_| {}, |_| {});
    let r = compare(&a, &b, &[], &Options::default());
    assert_eq!((r.counts("object").only_a, r.counts("object").only_b), (1, 1));
    let r = compare(&a, &b, &["mmd_bind*"], &Options::default());
    assert!(r.same(), "{:#?}", lines(&r));
    // Mapping leaves other names alone and numbers in the order of first appearance.
    let t = scenediff::map_names("a mmd_bind12 mmd_bind_ctrl mmd_bind-7.L mmd_bind12", &["mmd_bind*".into()]).unwrap();
    assert_eq!(t, "a mmd_bind#0 mmd_bind_ctrl mmd_bind#1.L mmd_bind#0");
    assert!(scenediff::map_names("", &["*x".into()]).is_err());
}

/// Custom properties made up here on the file's first object, so the case does not depend on what the small scene
/// holds.
#[test]
fn a_custom_property() {
    let set = |d: &mut Value, gain: f64, tint: f64, max: f64, new: bool| {
        let o = &mut d["objects"][0];
        o["custom"]["case_gain"] = json!(gain);
        o["custom"]["case_tint"] = json!([0.1, tint, 0.3]);
        o["custom_ranges"]["case_gain"] = json!([-1.0, max]);
        if new {
            o["custom"]["case_new"] = json!("x");
        }
    };
    let a = edit("custom_a", |d| set(d, 1.5, 0.2, 2.0, false));
    let b = edit("custom_b", |d| set(d, 1.75, 0.25, 3.0, true));
    let first = {
        let d: Value = serde_json::from_slice(&std::fs::read(small().join("scene.json")).unwrap()).unwrap();
        d["objects"][0]["name"].as_str().unwrap().to_string()
    };
    let r = compare(&a, &b, &[], &Options::default());
    let l = lines(&r);
    let want: Vec<String> = [
        "custom.case_gain 1.5 against 1.75 (2.5e-1)",
        "custom.case_new only in B ('x')",
        "custom.case_tint [0.1, 0.2, 0.3] against [0.1, 0.25, 0.3] (5.0e-2 at [1])",
        "custom_ranges.case_gain [-1, 2] against [-1, 3] (1.0e0 at [1])",
    ]
    .iter()
    .map(|s| format!("object '{first}': {s}"))
    .collect();
    assert_eq!(l, want);
    let c = r.counts("object");
    assert_eq!((c.only_a, c.only_b, c.differ), (0, 0, 1));
    // A difference marks only the records it is in.
    for kind in ["file", "scene", "collection", "action", "anim"] {
        assert_eq!(r.counts(kind).differ, 0, "{kind}");
    }
    // The worst numeric first.
    let worst: Vec<&str> = r.worst(2).into_iter().map(|i| r.diffs[i].line.as_str()).collect();
    assert_eq!(worst, [l[3], l[0]]);
    // Left out by a glob, or by another kind.
    let opt = Options { ignore: vec![format!("object/{first}/custom*")], ..Options::default() };
    assert!(compare(&a, &b, &[], &opt).same());
    let opt = Options { only: vec!["action".into(), "anim".into()], ..Options::default() };
    assert!(compare(&a, &b, &[], &opt).same());
    let mut out = Vec::new();
    r.write(&mut out, 2).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("DIFFERENT: 4 differences"), "{text}");
}

/// The bench's scene file against itself (two reads), timed.
#[test]
#[ignore]
fn bench13() {
    let dir = Path::new(env!("HOME")).join("mk-scratch/native/scenes/bench13");
    let t = Instant::now();
    let (a, b) = rayon::join(|| Side::read(&dir, &[]).unwrap(), || Side::read(&dir, &[]).unwrap());
    let read = t.elapsed();
    let t = Instant::now();
    let r = scenediff::diff(&a, &b, &Options::default()).unwrap();
    println!("read {read:?}, compared {:?}", t.elapsed());
    assert!(r.same(), "{:#?}", lines(&r));
    assert_eq!(r.counts("object").same, a.scene.objects.len());
    // The actions' curves and the drivers' (no NLA strip curves on the bench).
    assert_eq!(r.counts("fcurve").same + r.counts("driver").same, a.scene.fcurves.len());
}
