#![cfg(feature = "values")]
//! `values` against Blender: `tests/data/values/scene_N/` (scene files `tests/blender/values_cases.py` built and
//! dumped) and `scene_N_expect.json` (Blender's evaluated values on a dozen frames: `hide_render`, shape key
//! blocks, cameras, curve points after keys and hooks, animated influences; and the matrices the hooks need).
//! `bench13` (ignored, with the `truth` feature: `--release --features values,truth -- --ignored`) runs every frame of the bench against its truth dump.

use std::path::{Path, PathBuf};
use mkr_rig::anim::Animation;
use mkr_rig::math::{mat4_rows, DMat4};
use mkr_rig::scene::Scene;
use mkr_rig::values::{influence_path, quote, Values};
use serde_json::Value;

const TOL: f64 = 2e-5;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/values")
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn mat(v: &Value) -> DMat4 {
    mat4_rows(&f64s(v).try_into().unwrap())
}

fn names(v: &Value) -> Vec<&str> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect()
}

fn case(n: u32) {
    let scene = Scene::read(data().join(format!("scene_{n}"))).unwrap();
    let e: Value = serde_json::from_slice(&std::fs::read(data().join(format!("scene_{n}_expect.json"))).unwrap()).unwrap();
    let anim = Animation::new(&scene).unwrap();
    let values = Values::new(&scene, &anim).unwrap();

    // The one thing it does not compute: the non-relative key's mix.
    let unsupported: Vec<&str> = values.unsupported().iter().map(|u| u.what.as_str()).collect();
    assert_eq!(unsupported, ["shape key 'SourceKeys'"], "{:?}", values.unsupported());

    let objects = names(&e["objects"]);
    let index = |name: &str| scene.objects.iter().position(|o| o.name == name).unwrap();
    let armatures: Vec<usize> = e["armatures"].as_array().unwrap().iter().map(|a| index(a["name"].as_str().unwrap())).collect();
    for (a, &o) in e["armatures"].as_array().unwrap().iter().zip(&armatures) {
        let ours: Vec<&str> = scene.objects[o].pose.as_ref().unwrap().bones.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(ours, names(&a["bones"]));
    }
    let layout = values.layout();
    // Layout lists are in `Scene::objects` order (the scene file's), Blender's in the scene's: matched by name.
    let by_name = |list: &[usize], want: &[&str]| -> Vec<usize> {
        assert_eq!(list.len(), want.len());
        want.iter().map(|n| list.iter().position(|&i| scene.objects[i].name == *n).unwrap()).collect()
    };
    let cams = names(&e["cameras"]);
    let cam_at = by_name(&layout.cameras, &cams);
    let curves = names(&e["curves"]);
    let curve_at = by_name(&layout.curves, &curves);
    // Influences in the dump's order, by owner and path.
    let infl: Vec<(String, Option<String>, String)> = e["influences"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            let (b, c) = influence_path(i["path"].as_str().unwrap()).unwrap();
            (i["owner"].as_str().unwrap().to_string(), b, c)
        })
        .collect();
    let ours: Vec<(String, Option<String>, String)> = layout
        .influences
        .iter()
        .map(|i| {
            let o = &scene.objects[i.object];
            let (bone, stack) = match i.bone {
                Some(b) => {
                    let pb = &o.pose.as_ref().unwrap().bones[b];
                    (Some(pb.name.clone()), &pb.constraints)
                }
                None => (None, &o.constraints),
            };
            (o.name.clone(), bone, stack[i.constraint].name.clone())
        })
        .collect();
    assert_eq!(ours.len(), infl.len());
    let infl_at: Vec<usize> = infl.iter().map(|k| ours.iter().position(|o| o == k).unwrap()).collect();
    let keys: Vec<usize> = e["shape_keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| {
            let i = scene.shape_keys.iter().position(|s| s.name == k["name"].as_str().unwrap()).unwrap();
            let blocks: Vec<&str> = scene.shape_keys[i].blocks.iter().map(|b| b.name.as_str()).collect();
            assert_eq!(blocks, names(&k["blocks"]));
            i
        })
        .collect();

    let mut out = values.new_frame();
    out.matrix_world = vec![DMat4::IDENTITY; scene.objects.len()];
    let mut slots = vec![0.0; anim.len()];
    let mut worst = (0.0f64, String::new());
    let mut check = |what: String, ours: f64, theirs: f64| {
        let d = (ours - theirs).abs();
        assert!(d <= TOL, "{what}: ours {ours} Blender {theirs}");
        if d > worst.0 {
            worst = (d, what);
        }
    };
    for (frame, fr) in e["frames"].as_array().unwrap().iter().zip(e["per_frame"].as_array().unwrap()) {
        let frame = frame.as_f64().unwrap();
        anim.eval(frame, &mut slots).unwrap();
        values.eval(&slots, &mut out).unwrap();
        for (i, name) in objects.iter().enumerate() {
            let o = index(name);
            assert_eq!(out.hide_render[o], fr["hide_render"][i].as_bool().unwrap(), "hide_render {name} frame {frame}");
            out.matrix_world[o] = mat(&fr["matrix_world"][i]);
        }
        out.bones = fr["bones"].as_array().unwrap().iter().map(|a| a.as_array().unwrap().iter().map(mat).collect()).collect();
        values.hooks(&armatures, &mut out).unwrap();
        for (k, (&ki, theirs)) in keys.iter().zip(fr["shape_keys"].as_array().unwrap()).enumerate() {
            for (b, t) in f64s(theirs).iter().enumerate() {
                let name = format!("{}/{}", e["shape_keys"][k]["name"], e["shape_keys"][k]["blocks"][b]);
                check(format!("shape key {name} frame {frame}"), out.shape_keys[ki][b], *t);
            }
        }
        for (c, theirs) in fr["cameras"].as_array().unwrap().iter().enumerate() {
            for (f, t) in f64s(theirs).iter().enumerate() {
                check(format!("camera {} [{f}] frame {frame}", cams[c]), out.cameras[cam_at[c]][f], *t);
            }
        }
        for (c, theirs) in fr["curves"].as_array().unwrap().iter().enumerate() {
            let theirs = theirs.as_array().unwrap();
            assert_eq!(out.curves[curve_at[c]].len(), theirs.len(), "curve {}", curves[c]);
            for (p, t) in theirs.iter().enumerate() {
                for (a, t) in f64s(t).iter().enumerate() {
                    check(format!("curve {} point {p} [{a}] frame {frame}", curves[c]), out.curves[curve_at[c]][p][a], *t);
                }
            }
        }
        for (i, t) in f64s(&fr["influences"]).iter().enumerate() {
            check(format!("influence {:?} frame {frame}", infl[i]), out.influences[infl_at[i]], *t);
        }
    }
    eprintln!("scene_{n}: largest difference {:.3e} ({})", worst.0, worst.1);
}

#[test]
fn scene_1() {
    case(1);
}

#[test]
fn scene_2() {
    case(2);
}

#[test]
fn paths() {
    let q = quote(r#"a"b\c"#);
    assert_eq!(q, r#""a\"b\\c""#);
    let p = format!("pose.bones[{q}].constraints[\"IK\"].influence");
    assert_eq!(influence_path(&p), Some((Some(r#"a"b\c"#.to_string()), "IK".to_string())));
    assert_eq!(influence_path(r#"constraints["x"].influence"#), Some((None, "x".to_string())));
    assert_eq!(influence_path(r#"constraints["x"].influencer"#), None);
    assert_eq!(influence_path(r#"pose.bones["b"].location"#), None);
}

#[cfg(feature = "truth")]
#[test]
#[ignore]
fn bench13() {
    use mkr_rig::truth::{Comparison, Kind, Truth};
    use std::time::Instant;
    let home = std::env::var("HOME").unwrap();
    let scene_dir = std::env::var("VALUES_SCENE").unwrap_or(format!("{home}/mk-scratch/native/scenes/bench13"));
    let truth_dir = std::env::var("VALUES_TRUTH").unwrap_or(format!("{home}/mk-scratch/native/truth/bench13"));
    let scene = Scene::read(&scene_dir).unwrap();
    let t = Instant::now();
    let truth = Truth::read(&truth_dir).unwrap();
    eprintln!("truth read in {:.1} s", t.elapsed().as_secs_f64());
    let anim = Animation::new(&scene).unwrap();
    let t = Instant::now();
    let values = Values::new(&scene, &anim).unwrap();
    eprintln!("Values::new {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    for u in values.unsupported() {
        eprintln!("unsupported: {}: {}", u.what, u.why);
    }
    assert!(values.unsupported().is_empty());
    // The bench's hooks name no points: they move nothing.
    let idle = Values::idle_hooks(&scene).unwrap();
    assert_eq!(idle.len(), 4, "{idle:?}");
    assert!(!values.has_hooks());

    let objects: Vec<usize> = truth.objects.iter().map(|n| scene.objects.iter().position(|o| &o.name == n).unwrap()).collect();
    let keys: Vec<(usize, &str)> = truth
        .shape_keys
        .iter()
        .map(|k| {
            let i = scene.shape_keys.iter().position(|s| s.name == k.name).unwrap();
            let blocks: Vec<&String> = scene.shape_keys[i].blocks.iter().map(|b| &b.name).collect();
            assert_eq!(blocks, k.blocks.iter().collect::<Vec<_>>(), "{}", k.name);
            (i, k.name.as_str())
        })
        .collect();
    let layout = values.layout();
    let cams: Vec<&str> = layout.cameras.iter().map(|&i| scene.objects[i].name.as_str()).collect();
    assert_eq!(cams.len(), truth.cameras.len());
    let curves: Vec<&str> = layout.curves.iter().map(|&i| scene.objects[i].name.as_str()).collect();
    assert_eq!(curves.len(), truth.curves.len());
    let infl: Vec<(&str, Option<&str>, &str)> = layout
        .influences
        .iter()
        .map(|i| {
            let o = &scene.objects[i.object];
            match i.bone {
                Some(b) => {
                    let pb = &o.pose.as_ref().unwrap().bones[b];
                    (o.name.as_str(), Some(pb.name.as_str()), pb.constraints[i.constraint].name.as_str())
                }
                None => (o.name.as_str(), None, o.constraints[i.constraint].name.as_str()),
            }
        })
        .collect();
    let want: Vec<(&str, Option<&str>, &str)> =
        truth.influence_keys.iter().map(|k| (k.owner.as_str(), k.bone.as_deref(), k.constraint.as_str())).collect();
    assert_eq!(infl.len(), want.len());
    assert!(want.iter().all(|w| infl.contains(w)));

    let mut c = Comparison::new(12);
    let mut out = values.new_frame();
    let mut slots = vec![0.0; anim.len()];
    let (mut t_anim, mut t_values) = (0.0, 0.0);
    for (f, &frame) in truth.frames.iter().enumerate() {
        let t0 = Instant::now();
        anim.eval(frame, &mut slots).unwrap();
        let t1 = Instant::now();
        values.eval(&slots, &mut out).unwrap();
        let t2 = Instant::now();
        t_anim += (t1 - t0).as_secs_f64();
        t_values += (t2 - t1).as_secs_f64();
        c.frames += 1;
        for (name, &o) in truth.objects.iter().zip(&objects) {
            c.hide_render(&truth, name, f, out.hide_render[o]).unwrap();
        }
        for &(i, name) in &keys {
            c.shape_key(&truth, name, f, &out.shape_keys[i]).unwrap();
        }
        for (i, name) in cams.iter().enumerate() {
            c.camera(&truth, name, f, &out.cameras[i]).unwrap();
        }
        for (i, name) in curves.iter().enumerate() {
            c.curve_points(&truth, name, f, &out.curves[i]).unwrap();
        }
        for (i, &(o, b, n)) in infl.iter().enumerate() {
            c.influence(&truth, o, b, n, f, out.influences[i]).unwrap();
        }
    }
    let n = truth.frames.len() as f64;
    eprintln!("a frame: Animation::eval {:.3} ms, Values::eval {:.4} ms", t_anim / n * 1e3, t_values / n * 1e3);
    let report = c.report();
    eprintln!("{report}");
    for &(k, m) in &report.max_by_kind {
        if k == Kind::HideRender {
            assert_eq!(m, 0.0, "hide_render differs");
        } else {
            assert!(m <= TOL, "{k}: {m:.3e}");
        }
    }
}
