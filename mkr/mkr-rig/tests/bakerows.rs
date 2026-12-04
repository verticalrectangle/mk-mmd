#![cfg(feature = "bakerows")]
//! The bake's per-frame rows: a tiny bake made here (a plan read off its bake.json against the small scene file of
//! `tests/data/scene/small`, frames made up) checked against the formulas computed here; and the bench
//! (`#[ignore]`): its rows from Blender's truth dump into `~/mk-scratch/native/rows/bench.bake`, which
//! `python -m mkmmd.bakediff` then compares with Blender's bake.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use mkr_rig::anim::Animation;
use mkr_rig::bakerows::{self, Frames, Inputs, Plan, Src, TruthFrames};
use mkr_rig::curvemesh::Tube;
use mkr_rig::frame::{Frame, Layout};
use mkr_rig::math::{mat4_rows, DMat3, DMat4, DQuat, DVec3, DVec4};
use mkr_rig::scene::Scene;
use mkr_rig::truth::Truth;
use serde_json::{json, Value};

const N: usize = 6;
const FRAME0: f64 = 10.0;

/// Made-up values of the small scene's objects on frame `FRAME0 + k`.
struct Fake {
    layout: Layout,
    objects: Vec<String>,
    bones: usize,
    blocks: usize,
    points: Vec<usize>,
}

impl Fake {
    fn new(scene: &Scene) -> Fake {
        let of = |k: &str| scene.objects.iter().enumerate().filter(|(_, o)| o.kind == k).map(|(i, _)| i).collect();
        let layout = Layout { armatures: of("ARMATURE"), cameras: of("CAMERA"), curves: of("CURVE"), influences: vec![] };
        let points = layout
            .curves
            .iter()
            .map(|&o| {
                let cu = scene.curve(scene.objects[o].data.as_deref().unwrap()).unwrap();
                cu.splines.iter().map(|s| s.points.len() + 3 * s.bezier_points.len()).sum()
            })
            .collect();
        Fake {
            layout,
            objects: scene.objects.iter().map(|o| o.name.clone()).collect(),
            bones: scene.armatures[0].bones.len(),
            blocks: scene.shape_keys[0].blocks.len(),
            points,
        }
    }
}

fn world(i: usize, k: f64) -> DMat4 {
    DMat4::from_scale_rotation_translation(
        DVec3::splat(1.0 + 0.1 * i as f64),
        DQuat::from_axis_angle(DVec3::new(1.0, 2.0, 3.0).normalize(), 0.3 * k + 0.1 * i as f64),
        DVec3::new(i as f64 + 100.0, 0.5 * k + i as f64, -k),
    )
}

impl Frames for Fake {
    type State = ();
    fn state(&self) {}
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn new_frame(&self) -> Frame {
        Frame {
            frame: 0.0,
            matrix_world: vec![DMat4::IDENTITY; self.objects.len()],
            hide_render: vec![false; self.objects.len()],
            bones: vec![vec![DMat4::IDENTITY; self.bones]],
            shape_keys: vec![vec![0.0; self.blocks]],
            cameras: vec![[0.0; 6]],
            curves: self.points.iter().map(|&p| vec![[0.0; 4]; p]).collect(),
            influences: vec![],
            slots: vec![],
        }
    }
    fn frame(&self, _: &mut (), frame: f64, out: &mut Frame) -> Result<()> {
        let k = frame - FRAME0;
        for (i, name) in self.objects.iter().enumerate() {
            out.matrix_world[i] = if name == "Holder" { world(i, 0.0) } else { world(i, k) };
            out.hide_render[i] = match name.as_str() {
                "Face" => k == 2.0,
                "Dancer" => k < 2.0,
                "Switch" => k == 5.0,
                "Wire" => k == 1.0,
                _ => false,
            };
        }
        for (b, m) in out.bones[0].iter_mut().enumerate() {
            *m = DMat4::from_translation(DVec3::new(b as f64, 0.1 * k, 0.0)) * DMat4::from_rotation_x(0.2 * k * b as f64 + 0.05);
        }
        out.shape_keys[0] = vec![1.0, 0.1 * k, if k < 3.0 { 0.0 } else { 0.2 }];
        out.cameras[0] = [50.0 + k, 0.01 * k, -0.02, 36.0, 0.1 + 0.01 * k, 100.0];
        for (c, pts) in out.curves.iter_mut().enumerate() {
            for (p, q) in pts.iter_mut().enumerate() {
                *q = [p as f64 + c as f64, 0.1 * k.min(3.0) * p as f64, 1.0, 1.0];
            }
        }
        Ok(())
    }
}

/// The bake's axes, its own way: `A M Aᵀ`.
fn gl(m: DMat4) -> DMat4 {
    let a = mat4_rows(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    a * m * a.transpose()
}

fn affine(m: DMat4) -> Vec<f64> {
    (0..4).flat_map(|j| m.col(j).truncate().to_array()).collect()
}

fn xyz(v: DVec3) -> Vec<f64> {
    vec![v.x, v.z, -v.y]
}

fn template(dir: &Path) {
    let frames_of = |v: &[i64]| json!(v);
    let doc = json!({
        "version": 5, "fps": 60.0, "frame0": 10, "frames": N, "duration": 0.1, "freezes": [],
        "armatures": [{"name": "Rig", "bones": ["root", "upper", "lower", "tip", "side"], "offset": 0}],
        "nodes": [
            {"name": "Face", "vertices": "world", "frames": 6, "offset": 360, "armature": "Rig"},
            {"name": "Holder", "vertices": "local", "frames": 1, "offset": 444, "armature": null}
        ],
        "shown": [],
        "morphs": [{"name": "Face", "count": 2, "offset": 432}],
        "cameras": [{"name": "Cam", "sensor": 36.0, "sensor_height": 24.0, "fit": "AUTO", "offset": 456, "clip_at": 546}],
        "by_frame": [{"name": "Wire", "materials": [], "geoms": [[558, 2, 570, 1]], "frames": [0, 0, -1, 0, 0, 0]}],
        "objects": [{"name": "Face", "shows": []}, {"name": "Dancer", "shows": []}, {"name": "Switch", "shows": []}],
        "blocks": [],
        "rings": {"table": null, "points": {}, "errors": {}},
        "looks": {"tints": [{"object": "Switch", "prop": "level", "offset": 574}], "lut": null},
        "lit": {
            "screen": null, "left_out": [], "lights": [], "materials": {}, "groups": {}, "world": null,
            "meshes": [
                {"name": "Face", "kind": "skinned", "instance": null, "aspect": null, "shown": null,
                 "object_attrs": {"OBJECT:pass_index": {"offset": 580, "frames": 1}},
                 "matrix": {"offset": 584, "frames": 6},
                 "morphs": {"names": ["Smile", "Frown"], "deltas": 0, "values": 656}, "by_frame": null},
                {"name": "Switch", "kind": "static", "instance": null, "aspect": null, "shown": null,
                 "object_attrs": {"OBJECT:gain": {"offset": 668, "frames": 6}},
                 "matrix": {"offset": 692, "frames": 1}, "morphs": null, "by_frame": null},
                {"name": "Arc", "kind": "by_frame", "instance": null, "aspect": null, "shown": 704,
                 "object_attrs": {}, "matrix": {"offset": 710, "frames": 6}, "morphs": null,
                 "by_frame": {"geoms": [], "frames": frames_of(&[-1, 0, -1, 1, -1, 2])}},
                {"name": "Wire", "kind": "by_frame", "instance": null, "aspect": null, "shown": 781, "materials": ["x"],
                 "object_attrs": {}, "matrix": {"offset": 781, "frames": 6}, "morphs": null,
                 "by_frame": {"geoms": [], "frames": frames_of(&[0, 0, 0, 0, 0, 0])}}
            ],
            "points": {
                "p0": {"expr": "Vector((1.0, 2.0, 3.0))", "offset": 782, "frames": [[1, 3, "a"]], "errors": []},
                "p1": {"expr": "obj('Dancer').loc", "offset": 800, "frames": [[0, 6, "a"]], "errors": []},
                "p2": {"expr": "bone('tip', 'Rig').tail", "offset": 818, "frames": [[2, 4, "a"], [4, 5, "b"]], "errors": []},
                "p3": {"expr": "(lambda o: o.matrix_world @ Vector(o.data.splines[0].points[2].co[:3]))(bpy.data.objects['Wire'].evaluated_get(bpy.context.evaluated_depsgraph_get()))",
                       "offset": 836, "frames": [[0, 6, "a"]], "errors": []}
            },
            "cameras": {"Cam": {"type": "PERSP", "offset": 854}},
            "objects": {"Pole": {"offset": 902, "frames": 6}, "Holder": {"offset": 974, "frames": 1}}
        },
        "per_frame": []
    });
    std::fs::remove_dir_all(dir).ok();
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("bake.json"), serde_json::to_string(&doc).unwrap()).unwrap();
    let bin: Vec<u8> = (0..986).flat_map(|i| (i as f32).to_le_bytes()).collect();
    std::fs::write(dir.join("bake.bin"), bin).unwrap();
    std::fs::write(dir.join("lit.bin"), b"static").unwrap();
}

struct Out {
    doc: Value,
    bin: Vec<f32>,
}

impl Out {
    /// `rows` rows of `row` floats at float offset `at`.
    fn rows(&self, at: &Value, rows: usize, row: usize) -> &[f32] {
        let at = at.as_u64().unwrap() as usize;
        &self.bin[at..at + rows * row]
    }
}

fn close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let ok = (w.is_nan() && g.is_nan()) || (*g as f64 - w).abs() <= 1e-6 * w.abs().max(1.0);
        assert!(ok, "{what}[{i}]: {g} against {w}");
    }
}

#[test]
fn small_bake() {
    let scene = Scene::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/scene/small")).unwrap();
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("bakerows");
    let (src, dst) = (tmp.join("src.bake"), tmp.join("out.bake"));
    template(&src);
    let plan = Plan::from_bake(&src, &scene, &Inputs::default()).unwrap();
    assert!(matches!(plan.tints[0].value, Src::Unfed(_)), "a keyed custom property without the store is unfed");
    assert_eq!(plan.lit_meshes[0].attrs[0].value[3], Src::Const(1.0));
    let fake = Fake::new(&scene);
    let report = bakerows::write(&plan, &scene, &fake, &src, &dst).unwrap();
    let out = Out {
        doc: serde_json::from_str(&std::fs::read_to_string(dst.join("bake.json")).unwrap()).unwrap(),
        bin: std::fs::read(dst.join("bake.bin")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
    };
    let lit = std::fs::read(dst.join("lit.bin")).unwrap();
    assert_eq!(&lit[..6], b"static", "lit.bin's static part kept");
    let d = &out.doc;
    let idx = |name: &str| scene.objects.iter().position(|o| o.name == name).unwrap();
    let w = |name: &str, k: usize| fake_frame(&fake, k).matrix_world[idx(name)];
    let mut marks: Vec<(u64, u64, String)> = Vec::new();
    let mut mark = |at: &Value, row: usize, scope: &str| marks.push((at.as_u64().unwrap(), row as u64, scope.to_string()));

    // joints: gl(W P B⁻¹ W⁻¹)
    let rest: Vec<DMat4> = scene.armatures[0].bones.iter().map(|b| mat4_rows(&b.matrix_local)).collect();
    let joints = out.rows(&d["armatures"][0]["offset"], N, 5 * 12);
    for k in 0..N {
        let fr = fake_frame(&fake, k);
        let wr = fr.matrix_world[idx("Rig")];
        for b in 0..5 {
            let want = affine(gl(wr * fr.bones[0][b] * rest[b].inverse() * wr.inverse()));
            close(&joints[(k * 5 + b) * 12..(k * 5 + b + 1) * 12], &want, &format!("joints k {k} bone {b}"));
        }
    }
    mark(&d["armatures"][0]["offset"], 60, "armature:Rig");

    // nodes: Face in world space moves since frame0; Holder still, held once
    let face = &d["nodes"][0];
    assert_eq!(face["frames"], N);
    let want: Vec<f64> = (0..N).flat_map(|k| affine(gl(w("Face", k)) * gl(w("Face", 0)).inverse())).collect();
    close(out.rows(&face["offset"], N, 12), &want, "nodes/Face");
    mark(&face["offset"], 12, "mesh:Face");
    assert_eq!(d["nodes"][1]["frames"], 1);
    close(out.rows(&d["nodes"][1]["offset"], 1, 12), &affine(gl(w("Holder", 0))), "nodes/Holder");
    // shown: only Face (hidden on k 2); the template's empty list rebuilt
    assert_eq!(d["shown"].as_array().unwrap().len(), 1);
    assert_eq!(d["shown"][0]["name"], "Face");
    close(out.rows(&d["shown"][0]["offset"], N, 1), &[1.0, 1.0, 0.0, 1.0, 1.0, 1.0], "shown/Face");
    mark(&d["shown"][0]["offset"], 1, "");
    let want: Vec<f64> = (0..N).flat_map(|k| fake_frame(&fake, k).shape_keys[0][1..].to_vec()).collect();
    close(out.rows(&d["morphs"][0]["offset"], N, 2), &want, "morphs/Face");
    mark(&d["morphs"][0]["offset"], 2, "mesh:Face");

    // cameras and clip
    let cam = &d["cameras"][0];
    let want: Vec<f64> = (0..N)
        .flat_map(|k| {
            let f = fake_frame(&fake, k).cameras[0];
            let mut r = affine(gl(w("Cam", k)));
            r.extend([f[0], f[1], f[2]]);
            r
        })
        .collect();
    close(out.rows(&cam["offset"], N, 15), &want, "cameras/Cam");
    let want: Vec<f64> = (0..N).flat_map(|k| [0.1 + 0.01 * k as f64, 100.0]).collect();
    close(out.rows(&cam["clip_at"], N, 2), &want, "camera_clip/Cam");
    mark(&cam["offset"], 15, "camera:Cam");
    mark(&cam["clip_at"], 2, "camera:Cam");

    // by-frame geometry: the curve made on each frame it shows, in the world (bake.bin) and in its own space (lit),
    // a frame equal to the last stored geometry sharing it, equal triangles shared
    let data = scene.curve(scene.objects[idx("Wire")].data.as_deref().unwrap()).unwrap();
    let tube = Tube::new(data).unwrap();
    let mesh = |k: usize| {
        let pts = &fake_frame(&fake, k).curves[1];
        let (mut p, mut nn, mut t) = (vec![[0f32; 3]; tube.max_vertices()], vec![[0f32; 3]; tube.max_vertices()], vec![[0u32; 3]; tube.max_triangles()]);
        let s = tube.eval(pts, 0.019999999552965164, &mut tube.work(), &mut p, &mut nn, &mut t).unwrap();
        (p[..s.vertices].to_vec(), nn[..s.vertices].to_vec(), t[..s.triangles].to_vec())
    };
    let v3 = |a: [f32; 3]| DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
    let bf = &d["by_frame"][0];
    assert_eq!(bf["frames"], json!([0, -1, 1, 2, 3, 4]));
    let geoms = bf["geoms"].as_array().unwrap();
    assert_eq!(geoms.len(), 5);
    assert!(geoms.iter().all(|g| g[2] == geoms[0][2]), "one triangle array, shared");
    for (gi, k) in [(0usize, 0usize), (1, 2), (4, 5)] {
        let (p, nn, t) = mesh(k);
        let g = &geoms[gi];
        let wm = w("Wire", k);
        let inv_t = DMat3::from_mat4(wm).inverse().transpose();
        let want: Vec<f64> = p
            .iter()
            .zip(&nn)
            .flat_map(|(&p, &n)| [xyz(wm.transform_point3(v3(p))), xyz((inv_t * v3(n)).normalize())].concat())
            .collect();
        assert_eq!(g[1].as_u64().unwrap() as usize, p.len());
        close(out.rows(&g[0], p.len(), 6), &want, &format!("by_frame/Wire/vertices k {k}"));
        let want: Vec<f64> = t.iter().flat_map(|t| [t[0] as f64, t[1] as f64, t[2] as f64, 0.0]).collect();
        close(out.rows(&g[2], t.len(), 4), &want, "by_frame/Wire/triangles");
    }
    let lw = &d["lit"]["meshes"][3];
    assert_eq!(lw["by_frame"]["frames"], json!([0, -1, 1, 2, 2, 2]), "object space: frames 3 to 5 alike");
    close(out.rows(&lw["shown"], N, 1), &[1.0, 0.0, 1.0, 1.0, 1.0, 1.0], "lit Wire shown");
    mark(&lw["shown"], 1, "");
    let want: Vec<f64> = [0, 0, 2, 3, 4, 5].iter().flat_map(|&k| affine(gl(w("Wire", k)))).collect();
    close(out.rows(&lw["matrix"]["offset"], N, 12), &want, "lit Wire matrix");
    mark(&lw["matrix"]["offset"], 12, "mesh:Wire");
    let lg = &lw["by_frame"]["geoms"][2];
    let (p, nn, t) = mesh(4);
    let litf = |at: &Value, n: usize| -> Vec<f32> {
        let at = at.as_u64().unwrap() as usize;
        lit[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    assert_eq!(lg["vertices"].as_u64().unwrap() as usize, p.len());
    let want: Vec<f64> = p.iter().flat_map(|&p| xyz(v3(p))).collect();
    close(&litf(&lg["attributes"]["position"]["offset"], 3 * p.len()), &want, "lit Wire position");
    let want: Vec<f64> = nn.iter().flat_map(|&n| xyz(v3(n).normalize())).collect();
    close(&litf(&lg["attributes"]["normal"]["offset"], 3 * p.len()), &want, "lit Wire normal");
    let at = lg["triangles"]["offset"].as_u64().unwrap() as usize;
    let got: Vec<u32> = lit[at..at + 12 * t.len()].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got, t.concat(), "lit Wire triangles");
    assert_eq!(lw["by_frame"]["geoms"][0]["triangles"]["offset"], lg["triangles"]["offset"], "equal triangles shared");

    // a tint fed by nothing: copied
    close(out.rows(&d["looks"]["tints"][0]["offset"], N, 1), &(574..580).map(f64::from).collect::<Vec<_>>(), "tints");
    mark(&d["looks"]["tints"][0]["offset"], 1, "");

    // shows
    assert_eq!(d["objects"][0]["shows"], json!([[0, 2], [3, 6]]));
    assert_eq!(d["objects"][1]["shows"], json!([[2, 6]]));
    assert_eq!(d["objects"][2]["shows"], json!([[0, 5]]));

    // lit meshes
    let lf = &d["lit"]["meshes"][0];
    let pi = &lf["object_attrs"]["OBJECT:pass_index"];
    assert_eq!(pi["frames"], 1);
    close(out.rows(&pi["offset"], 1, 4), &[0.0, 0.0, 0.0, 1.0], "object_attrs pass_index");
    close(out.rows(&lf["shown"], N, 1), &[1.0, 1.0, 0.0, 1.0, 1.0, 1.0], "lit Face shown");
    mark(&lf["shown"], 1, "");
    assert_eq!(lf["matrix"]["frames"], N);
    let want: Vec<f64> = (0..N).flat_map(|k| affine(gl(w("Face", k)))).collect();
    close(out.rows(&lf["matrix"]["offset"], N, 12), &want, "lit Face matrix");
    mark(&lf["matrix"]["offset"], 12, "mesh:Face");
    let want: Vec<f64> = (0..N).flat_map(|k| fake_frame(&fake, k).shape_keys[0][1..3].to_vec()).collect();
    close(out.rows(&lf["morphs"]["values"], N, 2), &want, "lit Face morph values");
    mark(&lf["morphs"]["values"], 2, "mesh:Face");
    let ls = &d["lit"]["meshes"][1];
    let gain = &ls["object_attrs"]["OBJECT:gain"];
    assert_eq!(gain["frames"], N);
    close(out.rows(&gain["offset"], N, 4), &(668..692).map(f64::from).collect::<Vec<_>>(), "copied gain");
    mark(&gain["offset"], 4, "mesh:Switch");
    // Switch's keyed hide_render: hidden on k 5 (no mk_aspect)
    close(out.rows(&ls["shown"], N, 1), &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0], "lit Switch shown");
    mark(&ls["shown"], 1, "");
    assert_eq!(ls["matrix"]["frames"], N);
    mark(&ls["matrix"]["offset"], 12, "mesh:Switch");
    // a by-frame mesh: shown where it has a geometry; a hidden frame's matrix the last shown one's (first's before)
    let la = &d["lit"]["meshes"][2];
    close(out.rows(&la["shown"], N, 1), &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0], "lit Arc shown");
    mark(&la["shown"], 1, "");
    let want: Vec<f64> = [1, 1, 1, 3, 3, 5].iter().flat_map(|&k| affine(gl(w("Arc", k)))).collect();
    close(out.rows(&la["matrix"]["offset"], N, 12), &want, "lit Arc matrix");
    mark(&la["matrix"]["offset"], 12, "mesh:Arc");

    // points: NaN off their frames
    let pts = &d["lit"]["points"];
    let nan = [f64::NAN; 3];
    let want: Vec<f64> = (0..N).flat_map(|k| if (1..3).contains(&k) { vec![1.0, 3.0, -2.0] } else { nan.to_vec() }).collect();
    close(out.rows(&pts["p0"]["offset"], N, 3), &want, "p0");
    let want: Vec<f64> = (0..N).flat_map(|k| xyz(w("Dancer", k).w_axis.truncate())).collect();
    close(out.rows(&pts["p1"]["offset"], N, 3), &want, "p1");
    let tip = scene.armatures[0].bones.iter().position(|b| b.name == "tip").unwrap();
    let want: Vec<f64> = (0..N)
        .flat_map(|k| {
            if (2..5).contains(&k) {
                let p = fake_frame(&fake, k).bones[0][tip] * DVec4::new(0.0, 0.5, 0.0, 1.0);
                xyz((w("Rig", k) * p).truncate())
            } else {
                nan.to_vec()
            }
        })
        .collect();
    close(out.rows(&pts["p2"]["offset"], N, 3), &want, "p2 (a bone's tail)");
    let want: Vec<f64> = (0..N)
        .flat_map(|k| xyz(w("Wire", k).transform_point3(DVec3::new(2.0 + 1.0, 0.1 * (k as f64).min(3.0) * 2.0, 1.0))))
        .collect();
    close(out.rows(&pts["p3"]["offset"], N, 3), &want, "p3 (a curve point)");
    for p in ["p0", "p1", "p2", "p3"] {
        mark(&pts[p]["offset"], 3, "");
    }

    // the lit camera: its depth of field, the distance to its focus object along its view axis
    let want: Vec<f64> = (0..N)
        .flat_map(|k| {
            let c = w("Cam", k);
            let z = c.z_axis.truncate().normalize();
            let dist = z.dot(c.w_axis.truncate() - w("Goal", k).w_axis.truncate()).abs();
            [1.0, dist, 2.799999952316284, 0.0, 0.0, 1.0, 6.0, 36.0]
        })
        .collect();
    close(out.rows(&d["lit"]["cameras"]["Cam"]["offset"], N, 8), &want, "lit.cameras/Cam");
    mark(&d["lit"]["cameras"]["Cam"]["offset"], 8, "camera:Cam");
    let lo = &d["lit"]["objects"];
    assert_eq!(lo["Pole"]["frames"], N);
    assert_eq!(lo["Holder"]["frames"], 1);
    mark(&lo["Pole"]["offset"], 12, "");

    // every per-frame row marked, nothing else
    let mut got: Vec<(u64, u64, String)> = d["per_frame"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| (m[0].as_u64().unwrap(), m[1].as_u64().unwrap(), m.get(2).and_then(Value::as_str).unwrap_or("").to_string()))
        .collect();
    got.sort();
    marks.sort();
    assert_eq!(got, marks);
    assert_eq!(report.marks, marks.len());
    assert_eq!(report.copied.len(), 3, "the tint, the gain and the Bezier arc: {:?}", report.copied);
    // the layout keeps the source's order: Holder's held node before the camera rows, the lit objects last
    assert!(d["nodes"][1]["offset"].as_u64() < cam["offset"].as_u64());
    assert!(lo["Holder"]["offset"].as_u64().unwrap() + 12 == out.bin.len() as u64);
}

fn fake_frame(f: &Fake, k: usize) -> Frame {
    let mut fr = f.new_frame();
    f.frame(&mut (), FRAME0 + k as f64, &mut fr).unwrap();
    fr
}

#[test]
fn held_once() {
    // allclose: within atol + rtol |first row|, NaN never
    assert!(bakerows::held(&[1.0, 2.0, 1.0 + 9e-8, 2.0 + 2e-5], 2, 1e-5, 1e-7));
    assert!(!bakerows::held(&[1.0, 2.0, 1.0 + 2e-5, 2.0], 2, 1e-5, 1e-7));
    assert!(!bakerows::held(&[f64::NAN, f64::NAN], 1, 1e-5, 1e-7));
    assert_eq!(bakerows::ranges([false, true, true, false, true]), [[1, 3], [4, 5]]);
    assert_eq!(bakerows::ranges([true; 3]), [[0, 3]]);
}

fn home(p: &str) -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap()).join(p)
}

/// The bench build's one file with this extension (its bake folder, its wear table).
fn bench_build(ext: &str) -> PathBuf {
    let build = home("mk-scratch/perf/bench13/proj/build");
    std::fs::read_dir(&build)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|x| x == ext))
        .unwrap_or_else(|| panic!("{}: no .{ext}", build.display()))
}

/// The bench's wear table where its scene's Mesh Cache modifiers name it, and where the copy of its build keeps it.
fn bench_wear(scene: &Scene) -> (String, String) {
    let file = scene
        .objects
        .iter()
        .flat_map(|o| o.modifiers.iter())
        .find(|m| m.kind == "MESH_CACHE")
        .map(|m| mkr_rig::meshcache::Settings::from_modifier(m).unwrap().file)
        .expect("the bench's scene has a Mesh Cache modifier");
    let from = Path::new(&file).parent().unwrap().to_string_lossy().into_owned();
    (from, bench_build("wear").to_string_lossy().into_owned())
}

/// The bench: rerun with `cargo test --release -p mkr-rig --no-default-features --features bakerows --offline --test
/// bakerows -- --ignored --nocapture`, then `cd ~/mk-scratch/native/wt && uv run python -m mkmmd.bakediff
/// ~/mk-scratch/perf/bench13/proj/build/<its>.bake ~/mk-scratch/native/rows/bench.bake`. Its points' semantic
/// bone names come from `~/mk-scratch/native/rows/bone_names.json` (`rows/bone_names.py`: mkmmd.core.bonemap).
#[test]
#[ignore = "needs the bench's bake, scene file and truth dump"]
fn bench() {
    let src = bench_build("bake");
    let out = home("mk-scratch/native/rows/bench.bake");
    let t = Instant::now();
    let scene = Scene::read(home("mk-scratch/native/scenes/bench13")).unwrap();
    let t_scene = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let truth = Truth::read(home("mk-scratch/native/truth/bench13")).unwrap();
    let t_truth = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let anim = Animation::new(&scene).unwrap();
    let t_anim = t.elapsed().as_secs_f64();
    let names: HashMap<String, HashMap<String, String>> =
        serde_json::from_reader(std::fs::File::open(home("mk-scratch/native/rows/bone_names.json")).unwrap()).unwrap();
    let t = Instant::now();
    let inputs = Inputs {
        anim: Some(&anim),
        bone_names: names,
        meshes: Some(home("mk-scratch/native/cache/straps")),
        remap: vec![bench_wear(&scene)],
        ..Inputs::default()
    };
    let plan = Plan::from_bake(&src, &scene, &inputs).unwrap();
    let t_plan = t.elapsed().as_secs_f64();
    let frames = TruthFrames::new(&truth, &scene, Some(&anim)).unwrap();
    let r = bakerows::write(&plan, &scene, &frames, &src, &out).unwrap();
    println!(
        "read: scene {t_scene:.2} s, truth {t_truth:.2} s, anim {t_anim:.2} s, plan (bake.json) {t_plan:.2} s; \
         compute {:.2} s (summed over the threads: frames {:.2} s, rows {:.2} s, joints' writes {:.2} s), \
         write {:.2} s, static copy {:.2} s; bake.bin {} bytes, {} marks",
        r.compute_s, r.frames_cpu_s, r.rows_cpu_s, r.joints_write_cpu_s, r.write_s, r.copy_s, r.bytes, r.marks
    );
    for f in &r.families {
        println!("{f:?}");
    }
    let mut why: HashMap<&str, usize> = HashMap::new();
    for (_, w) in &r.copied {
        *why.entry(w.as_str()).or_default() += 1;
    }
    println!("copied: {why:?}");
    for n in &r.notes {
        println!("note: {n}");
    }
}

/// The small scene's values for the clip search: Face (shape keys, and an Armature modifier added on Rig) moving
/// under Cam, which looks straight down at it; Wire far behind the camera; Arc (a Bezier wire) always hidden; Face
/// hidden on frame 11.
struct ClipFake<'a> {
    anim: &'a Animation<'a>,
    layout: Layout,
    objects: Vec<String>,
    rest: Vec<DMat4>,
    points: Vec<usize>,
}

impl<'a> ClipFake<'a> {
    fn new(scene: &Scene, anim: &'a Animation<'a>) -> ClipFake<'a> {
        let f = Fake::new(scene);
        ClipFake {
            anim,
            layout: f.layout,
            objects: f.objects,
            rest: scene.armatures[0].bones.iter().map(|b| mat4_rows(&b.matrix_local)).collect(),
            points: f.points,
        }
    }

    /// Face's world matrix, bone b's deform (pose · rest⁻¹) and Cam's world matrix on frame f.
    fn face(f: f64) -> DMat4 {
        let k = f - FRAME0;
        DMat4::from_translation(DVec3::new(0.05 * k, -0.03 * k, 0.1 * k)) * DMat4::from_rotation_z(0.1 * k)
    }
    fn deform(b: usize, f: f64) -> DMat4 {
        let k = f - FRAME0;
        DMat4::from_translation(DVec3::new(0.01 * b as f64 * k, 0.01 * b as f64, 0.02 * k * (b % 2) as f64))
            * DMat4::from_rotation_x(0.03 * b as f64 * k)
    }
    fn cam(f: f64) -> DMat4 {
        DMat4::from_translation(DVec3::new(0.05 * (f - FRAME0), 0.0, 4.0 + 0.1 * (f - FRAME0)))
    }
}

impl Frames for ClipFake<'_> {
    type State = mkr_rig::anim::State;
    fn state(&self) -> Self::State {
        self.anim.state()
    }
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn new_frame(&self) -> Frame {
        Frame {
            frame: 0.0,
            matrix_world: vec![DMat4::IDENTITY; self.objects.len()],
            hide_render: vec![false; self.objects.len()],
            bones: vec![vec![DMat4::IDENTITY; self.rest.len()]],
            shape_keys: vec![vec![0.0; 3]],
            cameras: vec![[0.0; 6]],
            curves: self.points.iter().map(|&p| vec![[0.0; 4]; p]).collect(),
            influences: vec![],
            slots: vec![0.0; self.anim.len()],
        }
    }
    fn frame(&self, st: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()> {
        let k = frame - FRAME0;
        for (i, name) in self.objects.iter().enumerate() {
            out.matrix_world[i] = match name.as_str() {
                "Face" => Self::face(frame),
                "Cam" => Self::cam(frame),
                "Wire" => DMat4::from_translation(DVec3::new(0.0, 0.0, 50.0)),
                _ => DMat4::IDENTITY,
            };
            out.hide_render[i] = match name.as_str() {
                "Face" => frame == 11.0,
                "Wire" => frame == 12.0,
                "Arc" => true,
                _ => false,
            };
        }
        for (b, m) in out.bones[0].iter_mut().enumerate() {
            *m = Self::deform(b, frame) * self.rest[b];
        }
        out.shape_keys[0] = vec![0.0, 0.3 + 0.1 * k, 0.5];
        out.cameras[0] = [50.0, 0.0, 0.0, 36.0, 0.1, 100.0];
        for (c, pts) in out.curves.iter_mut().enumerate() {
            for (p, q) in pts.iter_mut().enumerate() {
                *q = [p as f64 + c as f64, 0.1 * p as f64, 0.0, 1.0];
            }
        }
        out.frame = frame;
        self.anim.eval_with(st, frame, &mut out.slots)
    }
}

/// The clip stage's search on the bake's inputs (`clipwalk`) and the `camera_clip` rows it makes: the small scene with
/// a skinned, shape-keyed mesh moving under a camera that looks straight at it, against the depths computed here from
/// the same values (the nearest vertex's depth: every vertex is inside the view); a frame it is hidden on (nothing seen:
/// clip_start 1 m), frames searched before the bake's first, rows after the last key holding it; who, report, Reach.
#[test]
fn clip_search() {
    use mkr_rig::bakerows::clipwalk::{self, Meshes};
    use mkr_rig::meshcache::{Mesh, NormalsDomain};
    let small = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/scene/small");
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("clipwalk");
    let dir = tmp.join("scene");
    std::fs::remove_dir_all(&tmp).ok();
    std::fs::create_dir_all(&dir).unwrap();
    for e in std::fs::read_dir(&small).unwrap() {
        let p = e.unwrap().path();
        if p.is_file() {
            std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
    }
    // Face deformed by Rig; the shot table: Cam over frames 8 to 13 for output "o"
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(small.join("scene.json")).unwrap()).unwrap();
    let face = doc["objects"].as_array_mut().unwrap().iter_mut().find(|o| o["name"] == "Face").unwrap();
    face["modifiers"] = json!([{"type": "ARMATURE", "name": "Armature", "props": {
        "show_viewport": true, "show_render": true, "object": {"id_type": "OBJECT", "name": "Rig"},
        "use_vertex_groups": true, "use_bone_envelopes": false, "use_deform_preserve_volume": false,
        "use_multi_modifier": false, "vertex_group": "", "invert_vertex_group": false}}]);
    let shots = json!([{"name": "s", "keyed": [8, 13], "cameras": {"o": "Cam"}}]);
    doc["scene"]["custom"]["mk_shots"] = Value::String(shots.to_string());
    std::fs::write(dir.join("scene.json"), doc.to_string()).unwrap();
    let scene = Scene::read(&dir).unwrap();
    let anim = Animation::new(&scene).unwrap();

    // Face's mesh: two triangles, each vertex on one or two bones; Smile lifts it toward the camera, Frown moves it in x
    let bones: Vec<String> = scene.armatures[0].bones.iter().map(|b| b.name.clone()).collect();
    let basis: [[f32; 3]; 4] = [[-0.3, -0.2, 0.0], [0.3, -0.2, 0.05], [0.3, 0.25, 0.1], [-0.3, 0.2, -0.05]];
    let groups: [&[(usize, f32)]; 4] = [&[(0, 1.0)], &[(1, 1.0)], &[(2, 0.5), (3, 0.5)], &[(4, 0.7), (0, 0.3)]];
    let blocks = [[0.0f32; 3], [0.0, 0.0, 0.1], [0.05, 0.0, 0.0]];
    let mesh = Mesh {
        object: "Face".into(),
        name: "FaceData".into(),
        positions: basis.to_vec(),
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]],
        corner_verts: vec![0, 1, 2, 0, 2, 3],
        corner_edges: vec![0, 1, 4, 4, 2, 3],
        face_offsets: vec![0, 3, 6],
        sharp_edges: vec![false; 5],
        sharp_faces: vec![false; 2],
        normals_domain: NormalsDomain::Point,
        custom_normals: None,
        vertex_groups: bones.clone(),
        deform_offsets: vec![0, 1, 2, 4, 6],
        deform_groups: groups.iter().flat_map(|g| g.iter().map(|x| x.0 as u32)).collect(),
        deform_weights: groups.iter().flat_map(|g| g.iter().map(|x| x.1)).collect(),
        shape_keys: Some(vec!["Basis".into(), "Smile".into(), "Frown".into()]),
        shape_key_positions: blocks.iter().flat_map(|d| basis.iter().map(move |p| [p[0] + d[0], p[1] + d[1], p[2] + d[2]])).collect(),
        tri_corners: vec![[0, 1, 2], [3, 4, 5]],
        tri_faces: vec![0, 1],
        rest_corner_normals: vec![0.0; 18],
    };
    let meshes = Meshes::from_meshes(&scene, vec![("Face".into(), mesh)]).unwrap();
    let frames = ClipFake::new(&scene, &anim);
    let inputs = Inputs { anim: Some(&anim), ..Inputs::default() };
    let outputs = vec![("o".to_string(), Some([1080.0, 1920.0]))];
    let c = clipwalk::search(&scene, &inputs, &meshes, &frames, &outputs).unwrap();

    // the depths here: Face's vertices keyed, skinned (Rig's world the identity: Σ w D (W v) / Σ w), in Cam's axes
    let world_vertices = |f: f64| -> Vec<DVec3> {
        let keys = [0.3 + 0.1 * (f - FRAME0), 0.5];
        (0..4)
            .map(|v| {
                let mut p = DVec3::from(basis[v].map(f64::from));
                for (b, &x) in blocks[1..].iter().zip(&keys) {
                    p += DVec3::from(b.map(f64::from)) * x;
                }
                let q = ClipFake::face(f).transform_point3(p);
                let total: f64 = groups[v].iter().map(|g| g.1 as f64).sum();
                groups[v].iter().map(|&(b, w)| ClipFake::deform(b, f).transform_point3(q) * (w as f64 / total)).sum()
            })
            .collect()
    };
    let near = |f: i64| -> f64 {
        if f == 11 {
            return 1.0; // Face hidden: nothing seen
        }
        let cam = ClipFake::cam(f as f64).w_axis.z;
        let depth = world_vertices(f as f64).iter().map(|p| cam - p.z).fold(f64::INFINITY, f64::min);
        (0.5 * depth).max(0.001).min(50.0)
    };
    let [(cam, keys)] = c.run.keys.as_slice() else { panic!("one camera keyed: {:?}", c.run.keys) };
    assert_eq!(cam, "Cam");
    assert_eq!(keys.iter().map(|k| k.0).collect::<Vec<_>>(), (8..=13).collect::<Vec<_>>());
    for &(f, got) in keys {
        let want = near(f);
        assert!((got - want).abs() <= 1e-6 * want, "frame {f}: clip_start {got} against {want}");
    }
    for (f, seen) in &c.run.frames {
        let who = seen[0].who.map(|w| c.names[w].as_str());
        assert_eq!(who, if *f == 11 { None } else { Some("Face") }, "frame {f}");
    }
    let r = c.report().text();
    assert!(r.starts_with(r#"{"in": "bake", "cameras": 1, "frames": 6, "near_m": ["#) && r.ends_with(r#""touching": 0}"#), "{r}");
    // Reach: Face's world box over the frames of block 0 it is drawn on, Wire's (its mesh, drawn on every frame)
    let names: Vec<&str> = c.run.reach.names.iter().map(|&n| c.names[n].as_str()).collect();
    assert_eq!(names, ["Face", "Wire"]);
    let face_box = c.run.reach.blocks[0].idx.iter().position(|&i| i == 0).unwrap();
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for f in [8.0, 9.0, 10.0, 12.0, 13.0] {
        // the corners of its object-space box, in the world
        let inv = ClipFake::face(f).inverse();
        let local: Vec<DVec3> = world_vertices(f).iter().map(|&p| inv.transform_point3(p)).collect();
        let (l, h) = local.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &p| (l.min(p), h.max(p)));
        for i in 0..8 {
            let p = DVec3::new(if i & 1 == 0 { l.x } else { h.x }, if i & 2 == 0 { l.y } else { h.y }, if i & 4 == 0 { l.z } else { h.z });
            let q = ClipFake::face(f).transform_point3(p);
            (lo, hi) = (lo.min(q), hi.max(q));
        }
    }
    let b = &c.run.reach.blocks[0];
    let got: Vec<f32> = [b.lo[face_box], b.hi[face_box]].concat().iter().map(|&x| x as f32).collect();
    close(&got, &[lo.to_array(), hi.to_array()].concat(), "reach Face");

    // the bake's camera_clip rows: frames 10 to 15, after the last key (13) its value
    let (src, dst) = (tmp.join("src.bake"), tmp.join("out.bake"));
    template(&src);
    let mut bake: Value = serde_json::from_str(&std::fs::read_to_string(src.join("bake.json")).unwrap()).unwrap();
    bake["outputs"] = json!([{"name": "o", "size": [1080, 1920]}]);
    std::fs::write(src.join("bake.json"), bake.to_string()).unwrap();
    let mut plan = Plan::from_bake(&src, &scene, &inputs).unwrap();
    assert_eq!(plan.outputs, outputs);
    assert_eq!(c.rows(&mut plan, &scene).unwrap(), 1);
    bakerows::write(&plan, &scene, &frames, &src, &dst).unwrap();
    let out: Value = serde_json::from_str(&std::fs::read_to_string(dst.join("bake.json")).unwrap()).unwrap();
    let bin: Vec<f32> =
        std::fs::read(dst.join("bake.bin")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let at = out["cameras"][0]["clip_at"].as_u64().unwrap() as usize;
    let want: Vec<f64> = (0..N as i64).flat_map(|k| [near((10 + k).min(13)), 100.0]).collect();
    close(&bin[at..at + 2 * N], &want, "camera_clip/Cam");
}

/// The clip stage's search on the bench against Blender's: every camera's `camera_clip` rows from the native search
/// (`clipwalk`) against the ones in Blender's bake (what Blender's search found riding its walk). Frames from the
/// evaluator, or from Blender's truth dump with `MK_CLIP_FRAMES=truth`; the mesh dumps from
/// `~/mk-scratch/native/clipwire/meshes` (`clipwire/dump_meshes.py`). Writes `clipwire/bench_clip.json` (per camera
/// and frame both values, per live frame what the search found) and prints the table per camera. Rerun with
/// `cargo test --release -p mkr-rig --no-default-features --features bakerows --offline --test bakerows bench_clip --
/// --ignored --nocapture`.
#[test]
#[ignore = "needs the bench's bake, scene file, mesh dumps (and truth dump)"]
fn bench_clip() {
    use mkr_rig::bakerows::clipwalk::{self, Meshes};
    use std::os::unix::fs::FileExt;
    let src = bench_build("bake");
    let scene = Scene::read(home("mk-scratch/native/scenes/bench13")).unwrap();
    let anim = Animation::new(&scene).unwrap();
    let inputs = Inputs {
        anim: Some(&anim),
        bone_names: HashMap::new(),
        meshes: Some(home("mk-scratch/native/clipwire/meshes")),
        remap: vec![bench_wear(&scene)],
        ..Inputs::default()
    };
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(src.join("bake.json")).unwrap()).unwrap();
    let mut plan = Plan::default();
    plan.frame0 = doc["frame0"].as_f64().unwrap();
    plan.frames = doc["frames"].as_u64().unwrap() as usize;
    plan.outputs = doc["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (o["name"].as_str().unwrap().to_string(), Some([o["size"][0].as_f64().unwrap(), o["size"][1].as_f64().unwrap()])))
        .collect();
    for c in doc["cameras"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let object = scene.objects.iter().position(|o| o.name == name).unwrap();
        plan.cameras.push(bakerows::Camera { name: name.into(), object, order: 0, clip: None });
    }
    let t = Instant::now();
    let meshes = Meshes::read(&scene, inputs.meshes.as_deref()).unwrap();
    let truth_frames = std::env::var("MK_CLIP_FRAMES").as_deref() == Ok("truth");
    let drawn: Vec<i64> = std::env::var("MK_CLIP_DRAWN").map(|l| l.split(',').map(|s| s.parse().unwrap()).collect()).unwrap_or_default();
    fn go<F: Frames>(scene: &Scene, inputs: &Inputs, meshes: &Meshes, frames: &F, outputs: &[(String, Option<[f64; 2]>)], drawn: &[i64]) -> (clipwalk::Clip, Value) {
        let c = clipwalk::search(scene, inputs, meshes, frames, outputs).unwrap();
        let mut d = serde_json::Map::new();
        for &f in drawn {
            let got = clipwalk::drawn_on(scene, inputs, meshes, frames, f).unwrap();
            let rows: Vec<Value> = got.iter().map(|(n, lo, hi, k)| json!([n, lo.to_array(), hi.to_array(), k])).collect();
            d.insert(f.to_string(), Value::Array(rows));
        }
        (c, Value::Object(d))
    }
    let (c, drawn_lists) = if truth_frames {
        let truth = Truth::read(home("mk-scratch/native/truth/bench13")).unwrap();
        let frames = TruthFrames::new(&truth, &scene, Some(&anim)).unwrap();
        go(&scene, &inputs, &meshes, &frames, &plan.outputs, &drawn)
    } else {
        let ev = mkr_rig::eval::Evaluator::new(&scene, false).unwrap();
        go(&scene, &inputs, &meshes, &ev, &plan.outputs, &drawn)
    };
    let t_all = t.elapsed().as_secs_f64();
    c.rows(&mut plan, &scene).unwrap();
    let tm = &c.times;
    println!(
        "frames from {}: mesh dumps {:.2} s, things {:.2} s, walk {:.2} s ({} evaluations {:.2} s; made {:?} (skinned, \
         cached, curves) in {:.2?} s; summed over {} threads); total {t_all:.2} s",
        if truth_frames { "the truth dump" } else { "the evaluator" },
        meshes.read_s, tm.build_s, tm.walk_s, tm.evals, tm.eval_cpu_s, tm.made, tm.make_cpu_s, tm.threads
    );
    println!("report {}", c.report().text());
    let bin = std::fs::File::open(src.join("bake.bin")).unwrap();
    let n = plan.frames;
    let mut out = serde_json::Map::new();
    let mut table = Vec::new();
    for (cam, rec) in plan.cameras.iter().zip(doc["cameras"].as_array().unwrap()) {
        let at = rec["clip_at"].as_u64().unwrap();
        let mut b = vec![0u8; n * 8];
        bin.read_exact_at(&mut b, at * 4).unwrap();
        let blender: Vec<f32> = b.chunks_exact(4).step_by(2).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let native = cam.clip.as_ref().expect("every bench camera keyed");
        let (mut abs, mut rel, mut at_frame, mut over) = (0f64, 0f64, 0usize, 0usize);
        for k in 0..n {
            let (a, b) = (blender[k] as f64, native[k] as f64);
            let d = (a - b).abs();
            let r = d / a.abs().max(1e-12);
            if r > 1e-4 {
                over += 1;
            }
            if r > rel {
                (rel, at_frame) = (r, k);
            }
            abs = abs.max(d);
        }
        table.push((cam.name.clone(), abs, rel, plan.frame0 as usize + at_frame, over));
        out.insert(cam.name.clone(), json!({"blender": blender, "native": native}));
    }
    let seen: Vec<Value> = c
        .run
        .frames
        .iter()
        .flat_map(|(f, s)| {
            let cams = &c.live[f];
            s.iter().zip(cams).map(|(x, l)| json!([f, l.camera, x.depth.map(|d| if d.is_finite() { d } else { -1.0 }), x.who.map(|w| c.names[w].clone())])).collect::<Vec<_>>()
        })
        .collect();
    let file = home("mk-scratch/native/clipwire/bench_clip.json");
    std::fs::write(&file, serde_json::to_string(&json!({"rows": out, "seen": seen, "frame0": plan.frame0})).unwrap()).unwrap();
    println!("{:24} {:>12} {:>12} {:>7} {:>6}", "camera", "max |d| m", "max rel", "frame", ">1e-4");
    for (name, abs, rel, f, over) in &table {
        println!("{name:24} {abs:12.3e} {rel:12.3e} {f:7} {over:6}");
    }
    if !drawn.is_empty() {
        std::fs::write(home("mk-scratch/native/clipwire/bench_drawn.json"), serde_json::to_string(&drawn_lists).unwrap()).unwrap();
    }
}
