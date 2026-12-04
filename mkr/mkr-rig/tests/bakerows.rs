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

/// The bench: rerun with `cargo test --release -p mkr-rig --no-default-features --features bakerows --offline --test
/// bakerows -- --ignored --nocapture`, then `cd ~/mk-scratch/native/wt && uv run python -m mkmmd.bakediff
/// ~/mk-scratch/perf/bench13/proj/build/stars_calling.bake ~/mk-scratch/native/rows/bench.bake`. Its points' semantic
/// bone names come from `~/mk-scratch/native/rows/bone_names.json` (`rows/bone_names.py`: mkmmd.core.bonemap).
#[test]
#[ignore = "needs the bench's bake, scene file and truth dump"]
fn bench() {
    let src = home("mk-scratch/perf/bench13/proj/build/stars_calling.bake");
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
        remap: vec![(
            "/home/alexis/Videos/stars_calling/build/stars_calling.wear".into(),
            home("mk-scratch/perf/bench13/proj/build/stars_calling.wear").to_string_lossy().into_owned(),
        )],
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
