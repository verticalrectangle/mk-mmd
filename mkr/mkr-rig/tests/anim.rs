#![cfg(feature = "anim")]
//! The property store against Blender (tests/blender/anim_cases.py): every keyed and driven property of the `props`
//! scene on a dozen frames; a driver cycle; the store's range table against Blender's RNA. `bench13` (ignored; run
//! in release with `--ignored --nocapture`) builds the bench's store, prints its slots, its `Unsupported` list and
//! the time a frame takes.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mkr_rig::anim::{Animation, FLOAT_RANGES};
use mkr_rig::math::{mat4_rows, DMat4, DVec3, EulerOrder, RotationMode};
use mkr_rig::scene::{Owner, Scene};
use mkr_rig::shapes::{ObjectTarget, Target};
use serde_json::Value;

const TOLERANCE: f64 = 2e-5;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/anim")
}

fn expect_of(name: &str) -> Value {
    serde_json::from_str(&common::read_to_string(data().join(format!("{name}_expect.json"))).unwrap()).unwrap()
}

fn expect() -> Value {
    expect_of("props")
}

fn owner(v: &Value) -> Owner {
    Owner {
        collection: v["collection"].as_str().unwrap().into(),
        name: v["name"].as_str().unwrap().into(),
        embedded: v["embedded"].as_str().map(Into::into),
    }
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn mat(v: &Value) -> DMat4 {
    mat4_rows(&nums(v).try_into().unwrap())
}

fn vec3(v: &Value) -> DVec3 {
    let a = nums(v);
    DVec3::new(a[0], a[1], a[2])
}

/// What kind of property an entry is, for the per-family report.
fn family(e: &Value) -> String {
    if !e["driver"].is_null() {
        return "driver".into();
    }
    let path = e["path"].as_str().unwrap();
    let rna = &e["rna"];
    if path.starts_with("[\"") {
        return format!("custom {}", rna["type"].as_str().unwrap().to_lowercase());
    }
    match rna["type"].as_str().unwrap() {
        "FLOAT" => {
            let last = path.rsplit('.').next().unwrap();
            let lo = rna["hard_min"].as_f64().unwrap_or_else(|| rna["hard_min"].as_str().unwrap().parse().unwrap());
            if last.starts_with("influence") || last == "value" || lo > -f32::MAX as f64 {
                "float clamped".into()
            } else {
                "float".into()
            }
        }
        t => t.to_lowercase(),
    }
}

#[test]
fn props() {
    let scene = Scene::read(data().join("props")).unwrap();
    let anim = Animation::new(&scene).unwrap();
    let e = expect();
    let frames = nums(&e["frames"]);
    let mut state = anim.state();
    let mut per_frame = vec![vec![0.0; anim.len()]; frames.len()];
    for (k, &f) in frames.iter().enumerate() {
        anim.eval_with(&mut state, f, &mut per_frame[k]).unwrap();
    }
    // The transform drivers, their target (the mover) as Blender evaluated it.
    let mover = scene.objects.iter().position(|o| o.name == "Mover").unwrap();
    for (i, td) in anim.transform_drivers().iter().enumerate() {
        for (k, &f) in frames.iter().enumerate() {
            let m = &e["mover"][k];
            let targets: Vec<Target> = td
                .targets
                .iter()
                .map(|t| {
                    assert_eq!((t.object, t.bone), (mover, None), "{}", td.what);
                    Target::Object(ObjectTarget {
                        world: mat(&m["matrix_world"]),
                        parent: None,
                        basis: mat(&m["matrix_basis"]),
                        location: vec3(&m["location"]),
                        rotation_mode: RotationMode::Euler(EulerOrder::Xyz),
                        euler: vec3(&m["rotation_euler"]),
                    })
                })
                .collect();
            anim.eval_transform_driver(i, &mut state, f, &targets, &mut per_frame[k]).unwrap();
        }
    }
    let (worst, failures) = compare(&anim, &e, &per_frame);
    for (fam, (d, at)) in &worst {
        println!("{fam:16} largest difference {d:.2e} of the scale ({at})");
    }
    for u in anim.unsupported() {
        println!("unsupported: {}: {}", u.what, u.why);
    }
    for i in anim.ignored() {
        println!("ignored: {i}");
    }
    assert!(failures.is_empty(), "{} differences:\n{}", failures.len(), failures.join("\n"));
    // The muted curve, the curve without keys, the deleted bone's, the missing constraint's: no slots.
    let raw = Owner { collection: "objects".into(), name: "Raw".into(), embedded: None };
    assert_eq!(anim.slot(&raw, "location", 0), None);
    assert_eq!(anim.slot(&raw, "location", 2), None);
    assert_eq!(anim.ignored().len(), 4, "{:?}", anim.ignored());
    // A random frame order gives what frames in order give.
    let mut fresh = anim.state();
    let mut values = vec![0.0; anim.len()];
    for k in (0..frames.len()).rev() {
        anim.eval_with(&mut fresh, frames[k], &mut values).unwrap();
        for (s, (&a, &b)) in values.iter().zip(&per_frame[k]).enumerate() {
            if anim.transform_drivers().iter().all(|t| t.slot != s) {
                assert_eq!(a.to_bits(), b.to_bits(), "slot {:?} at {}", anim.slots()[s], frames[k]);
            }
        }
    }
}

/// Every property `e` lists against `per_frame` (the store's values on its frames): the largest difference by
/// family, and the differences beyond the tolerance.
fn compare(anim: &Animation, e: &Value, per_frame: &[Vec<f64>]) -> (BTreeMap<String, (f64, String)>, Vec<String>) {
    let frames = nums(&e["frames"]);
    let mut worst: BTreeMap<String, (f64, String)> = BTreeMap::new();
    let mut failures = Vec::new();
    for p in e["properties"].as_array().unwrap() {
        let o = owner(&p["owner"]);
        let path = p["path"].as_str().unwrap();
        let index = p["index"].as_u64().unwrap() as usize;
        let what = format!("{} '{}' {path}[{index}]", o.collection, o.name);
        let slot = anim.slot(&o, path, index);
        if !p["resolves"].as_bool().unwrap() {
            assert!(slot.is_none(), "{what}: names nothing in Blender, has a slot");
            continue;
        }
        let d = &p["driver"];
        if !d.is_null() && !d["is_simple_expression"].as_bool().unwrap() && !d["is_valid"].as_bool().unwrap() {
            // Python's: not run by a factory-startup Blender, so nothing to compare.
            assert!(anim.unsupported().iter().any(|u| u.what.contains(path)), "{what}: not marked unsupported");
            continue;
        }
        let want = nums(&p["values"]);
        let fam = family(p);
        // Blender's 32-bit values: within TOLERANCE of the property's scale (its largest magnitude, at least 1).
        let scale = want.iter().fold(1.0f64, |m, w| m.max(w.abs()));
        for (k, &w) in want.iter().enumerate() {
            let got = match slot {
                Some(s) => per_frame[k][s],
                // Nothing writes it: Blender's value must hold still, at what it was saved as.
                None => want[1],
            };
            let diff = (got - w).abs() / scale;
            let entry = worst.entry(fam.clone()).or_insert((0.0, String::new()));
            if diff > entry.0 {
                *entry = (diff, format!("{what} at {}", frames[k]));
            }
            if diff > TOLERANCE {
                failures.push(format!("{what} at frame {}: ours {got}, Blender {w} (slot {slot:?})", frames[k]));
            }
        }
    }
    (worst, failures)
}

/// Bones and shape keys through NLA strips (scaled, repeated, held, blended in, an animated influence, an action on
/// top by COMBINE, a strip time keyed as the stepped stage keys it).
#[test]
fn nla() {
    for name in ["nla_bones", "nla_keys"] {
        let scene = Scene::read(data().join(name)).unwrap();
        let anim = Animation::new(&scene).unwrap();
        assert!(anim.unsupported().is_empty(), "{name}: {:?}", anim.unsupported());
        let e = expect_of(name);
        let frames = nums(&e["frames"]);
        let mut state = anim.state();
        let per_frame: Vec<Vec<f64>> = frames
            .iter()
            .map(|&f| {
                let mut v = vec![0.0; anim.len()];
                anim.eval_with(&mut state, f, &mut v).unwrap();
                v
            })
            .collect();
        let (worst, failures) = compare(&anim, &e, &per_frame);
        for (fam, (d, at)) in &worst {
            println!("{name}: {fam:16} largest difference {d:.2e} of the scale ({at})");
        }
        assert!(failures.is_empty(), "{name}: {} differences:\n{}", failures.len(), failures.join("\n"));
    }
}

#[test]
fn cycle() {
    let scene = Scene::read(data().join("cycle")).unwrap();
    let err = Animation::new(&scene).unwrap_err().to_string();
    assert!(err.contains("cycle") && err.contains("CycleA") && err.contains("CycleB"), "{err}");
}

/// The store's float ranges are Blender's RNA hard ranges.
#[test]
fn ranges() {
    let e = expect();
    let rna: BTreeMap<(String, String), (f64, f64)> = e["ranges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let n = |v: &Value| v.as_f64().unwrap_or_else(|| v.as_str().unwrap().parse().unwrap());
            ((r[0].as_str().unwrap().into(), r[1].as_str().unwrap().into()), (n(&r[2]), n(&r[3])))
        })
        .collect();
    for &(kind, name, lo, hi) in FLOAT_RANGES {
        // (what the recording listed: a datablock's own properties, not those of a struct in it)
        if name.contains('.') {
            continue;
        }
        let &(rlo, rhi) = rna.get(&(kind.into(), name.into())).unwrap_or_else(|| panic!("{kind} {name}: not in RNA"));
        let same = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(1.0);
        assert!(same(lo, rlo) && same(hi, rhi), "{kind} {name}: ours [{lo}, {hi}], RNA [{rlo}, {rhi}]");
    }
}

const BENCH: &str = "mk-scratch/native/scenes/bench13";

#[test]
#[ignore]
fn bench13() {
    let home = std::env::var("HOME").unwrap();
    let t = Instant::now();
    let scene = Scene::read(Path::new(&home).join(BENCH)).unwrap();
    println!("Scene::read {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let anim = Animation::new(&scene).unwrap();
    println!("Animation::new {:.3} s: {} slots, {:.1} MB held", t.elapsed().as_secs_f64(), anim.len(), anim.memory() as f64 / 1e6);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for s in anim.slots() {
        let mut k = String::new();
        let mut quoted = false;
        for c in s.path.chars() {
            match c {
                '"' => {
                    quoted = !quoted;
                    if quoted {
                        k.push_str("..");
                    }
                }
                _ if quoted => {}
                c if c.is_ascii_digit() => {
                    if !k.ends_with('#') {
                        k.push('#')
                    }
                }
                c => k.push(c),
            }
        }
        *kinds.entry(format!("{} {k}", scene.anim[s.owner].owner.collection)).or_default() += 1;
    }
    for (k, n) in &kinds {
        println!("{n:6} {k}");
    }
    let mut why: BTreeMap<&str, usize> = BTreeMap::new();
    for u in anim.unsupported() {
        *why.entry(u.why.as_str()).or_default() += 1;
    }
    println!("unsupported: {}", anim.unsupported().len());
    for (w, n) in &why {
        println!("  {n:5} {w}");
    }
    for u in anim.unsupported().iter().take(5) {
        println!("  e.g. {}: {}", u.what, u.why);
    }
    println!("ignored: {}", anim.ignored().len());
    for i in anim.ignored().iter().take(5) {
        println!("  e.g. {i}");
    }
    println!("transform drivers: {}", anim.transform_drivers().len());

    let mut state = anim.state();
    let mut values = vec![0.0; anim.len()];
    for f in [1.0, 1000.0, 3101.0, 1500.5] {
        anim.eval_with(&mut state, f, &mut values).unwrap();
        let bad: Vec<_> = values.iter().enumerate().filter(|(_, v)| !v.is_finite()).take(5).collect();
        assert!(bad.is_empty(), "frame {f}: not finite {bad:?}");
    }
    let (a, b) = (scene.scene.frame_start as usize, scene.scene.frame_end as usize);
    let frames: Vec<f64> = (a..=b).map(|f| f as f64).collect();
    let mut sink = 0.0;
    for pass in 0..2 {
        let mut state = anim.state();
        let t = Instant::now();
        for &f in &frames {
            anim.eval_with(&mut state, f, &mut values).unwrap();
            sink += values[values.len() / 2];
        }
        let in_order = t.elapsed().as_secs_f64() / frames.len() as f64;
        // A fixed shuffle (an LCG).
        let mut shuffled = frames.clone();
        let mut x: u64 = 13;
        for i in (1..shuffled.len()).rev() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            shuffled.swap(i, (x >> 33) as usize % (i + 1));
        }
        let t = Instant::now();
        for &f in &shuffled {
            anim.eval_with(&mut state, f, &mut values).unwrap();
            sink += values[values.len() / 3];
        }
        let random = t.elapsed().as_secs_f64() / frames.len() as f64;
        let t = Instant::now();
        for &f in &frames {
            anim.eval_with(&mut state, f + 0.5, &mut values).unwrap();
            sink += values[0];
        }
        let half = t.elapsed().as_secs_f64() / frames.len() as f64;
        let t = Instant::now();
        for _ in 0..1000 {
            anim.eval_with(&mut state, 1500.25, &mut values).unwrap();
            sink += values[1];
        }
        let hot = t.elapsed().as_secs_f64() / 1000.0;
        println!("pass {pass}: one frame again and again (keys in cache) {:.1} us", hot * 1e6);
        println!(
            "pass {pass}: {} frames, one thread: in order {:.1} us a frame, random order {:.1} us, half frames in order {:.1} us",
            frames.len(),
            in_order * 1e6,
            random * 1e6,
            half * 1e6
        );
    }
    println!("(checksum {sink})");
}

/// Other scenes' stores, when their scene files exist (`~/mk-scratch/native/scenes/<name>`): `Animation::new`
/// succeeds; prints the `Unsupported` list, the NLA's size and the time a frame takes.
#[test]
#[ignore]
fn other_scenes() {
    let home = std::env::var("HOME").unwrap();
    for name in ["famous", "cabin_essence"] {
        let dir = Path::new(&home).join("mk-scratch/native/scenes").join(name);
        if !dir.join("scene.json").exists() {
            continue;
        }
        let scene = Scene::read(&dir).unwrap();
        let t = Instant::now();
        let anim = Animation::new(&scene).unwrap();
        let (groups, channels, curves) = anim.nla_size();
        println!(
            "{name}: Animation::new {:.3} s, {} slots, {:.1} MB; NLA: {groups} animation data, {channels} channels, {curves} curves",
            t.elapsed().as_secs_f64(),
            anim.len(),
            anim.memory() as f64 / 1e6
        );
        let mut why: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for u in anim.unsupported() {
            why.entry(u.why.as_str()).or_default().push(u.what.as_str());
        }
        println!("{name}: unsupported {}", anim.unsupported().len());
        for (w, whats) in &why {
            println!("  {:5} {w}  (e.g. {})", whats.len(), whats[..whats.len().min(3)].join("; "));
        }
        println!("{name}: ignored {}, transform drivers {}", anim.ignored().len(), anim.transform_drivers().len());
        let (a, b) = (scene.scene.frame_start as i64, scene.scene.frame_end as i64);
        let mut state = anim.state();
        let mut values = vec![0.0; anim.len()];
        let t = Instant::now();
        for f in a..=b {
            anim.eval_with(&mut state, f as f64, &mut values).unwrap();
        }
        let per = t.elapsed().as_secs_f64() / (b - a + 1) as f64;
        let bad = values.iter().filter(|v| !v.is_finite()).count();
        println!("{name}: frames {a}..{b} in order, one thread: {:.1} us a frame ({bad} values not finite on the last)", per * 1e6);
    }
}
