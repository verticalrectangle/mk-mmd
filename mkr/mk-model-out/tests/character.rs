//! A small character whose parts the Python recorded: put together, written as VRM and glTF, posed and measured.
mod gold;

use glam::DVec3;
use gold::{Arrays, apart, bytes, data, folder, json};
use mk_base::npz::write_npz;
use mk_base::npz::{Array, Data};
use mk_model::pmx;
use mk_model_core::layers::Layers;
use mk_model_out::assemble::{Assembled, Options, assemble};
use mk_model_out::{glb, lab, vrm};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn assembled(a: &Arrays) -> Assembled {
    let o = Options { name: "mq", name_en: "En", comment: "a comment", ..Default::default() };
    assemble(&gold::parts(&json(a, "parts"), a), &o).unwrap()
}

/// The recorded PMX and its textures in a folder.
fn written(a: &Arrays, name: &str) -> PathBuf {
    let d = folder(name);
    std::fs::create_dir_all(d.join("tex")).unwrap();
    for k in a.keys().filter_map(|k| k.strip_prefix("tex:")) {
        std::fs::write(d.join("tex").join(k), bytes(a, &format!("tex:{k}"))).unwrap();
    }
    std::fs::write(d.join("mq.pmx"), bytes(a, "pmx")).unwrap();
    d
}

/// A .glb's document, and for each view of its chunk what the Python recorded: floats or bytes, how many, and their sum.
fn chunk(path: &Path, views: &Array) -> (Value, Vec<[f64; 3]>) {
    let b = std::fs::read(path).unwrap();
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    assert_eq!(word(8), b.len());
    let n = word(12);
    let doc: Value = serde_json::from_slice(&b[20..20 + n]).unwrap();
    let blob = &b[28 + n..];
    let floats = views.rows::<3>().unwrap();
    let list = doc["bufferViews"].as_array().unwrap();
    assert_eq!(list.len(), floats.len());
    let of = |(v, want): (&Value, &[f64; 3])| {
        let at = v["byteOffset"].as_u64().unwrap() as usize;
        let z = &blob[at..at + v["byteLength"].as_u64().unwrap() as usize];
        let v: Vec<f64> = if want[0] == 1.0 {
            z.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()).into()).collect()
        } else {
            z.iter().map(|b| f64::from(*b)).collect()
        };
        [want[0], v.len() as f64, v.iter().enumerate().map(|(i, v)| v * ((i % 97) as f64 + 1.0)).sum()]
    };
    let got = list.iter().zip(&floats).map(of).collect();
    (doc, got)
}

fn same_file(path: &Path, doc: &Value, views: &Array) {
    let (got, sums) = chunk(path, views);
    let mut out = Vec::new();
    apart(&got, doc, "", 1e-5, &mut out);
    assert!(out.is_empty(), "{out:#?}");
    for (i, (g, w)) in sums.iter().zip(views.rows::<3>().unwrap()).enumerate() {
        let most = if w[0] == 1.0 { 1e-5 * w[1] } else { 0.0 };
        assert!(g[1] == w[1] && (g[2] - w[2]).abs() <= most, "view {i}: {g:?} / {w:?}");
    }
}

#[test]
fn the_parts_make_the_pythons_pmx() {
    let a = data("character.npz");
    let got = assembled(&a);
    let mut want = pmx::from_bytes(&bytes(&a, "pmx")).unwrap();
    let said = json(&a, "stats");
    assert_eq!(json!(got.stats), said["stats"]);
    assert_eq!(json!(got.warnings), said["warnings"]);
    assert_eq!(json!(got.textures), said["textures"]);
    let far = |a: &[[f32; 3]], b: &[[f32; 3]]| {
        assert_eq!(a.len(), b.len());
        a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    };
    assert!(far(&got.pmx.vertices.pos, &want.vertices.pos) < 1e-5);
    assert!(far(&got.pmx.vertices.normal, &want.vertices.normal) < 1e-5);
    // a last bit in a place that is about zero is no difference
    want.vertices.pos.clone_from(&got.pmx.vertices.pos);
    want.vertices.normal.clone_from(&got.pmx.vertices.normal);
    let g = &got.pmx;
    assert_eq!((&g.materials, &g.bones, &g.frames), (&want.materials, &want.bones, &want.frames));
    assert_eq!((&g.bodies, &g.joints), (&want.bodies, &want.joints));
    assert!(g.morphs == want.morphs && g.faces == want.faces);
    let (v, w) = (&g.vertices, &want.vertices);
    assert!(v.uv == w.uv && v.edge_scale == w.edge_scale, "uv, edges");
    for i in 0..v.len() {
        // bones of one weight may stand in either order
        let of = |v: &pmx::Vertices| {
            let mut on: Vec<_> = v.bones[i].iter().zip(&v.weights[i]).map(|(b, w)| (*b, w.to_bits())).collect();
            on.sort_unstable();
            (v.kind[i], on)
        };
        assert_eq!(of(v), of(w), "vertex {i}");
    }
    let file = pmx::to_bytes(&got.pmx).unwrap();
    assert!(pmx::from_bytes(&file).unwrap() == got.pmx, "it reads back as it was written");
}

#[test]
fn the_vrm_is_the_pythons() {
    let a = data("character.npz");
    let d = written(&a, "vrm");
    let model = mk_model::read(d.join("mq.pmx")).unwrap();
    let out = d.join("mq.vrm");
    let report = vrm::write(&out, &model, &d, 0.08, &assembled(&a).layers, &vrm::config(None).unwrap(), Some("mq")).unwrap();
    same_file(&out, &json(&a, "vrm"), &a["vrm_views"]);
    let mut report = json!(report);
    report.as_object_mut().unwrap().remove("vrm");
    assert_eq!(report, json(&a, "vrm_report"));
}

#[test]
fn a_vrm_key_that_is_not_known_is_an_error() {
    let read = |t: &str| vrm::config(Some(&t.parse().unwrap())).map_err(|e| e.to_string());
    let c = read("outline = 0.002\n[meta]\nauthors = [\"me\"]\n[springs.hair]\ndrag = 0.9\n[expressions]\nhappy = [[\"a\", 1]]").unwrap();
    let hair = c.springs.iter().find(|s| s.0 == "hair").unwrap().1;
    assert_eq!((c.outline, hair.stiffness, hair.drag), (0.002, 0.9, 0.9));
    assert_eq!((&c.meta["authors"], &c.meta["modification"]), (&json!(["me"]), &json!("prohibited")));
    assert_eq!(c.expressions, [("happy".to_owned(), vec![("a".to_owned(), 1.0)])]);
    assert!(read("[springs.hair]\nstiffnes = 1.0").unwrap_err().starts_with("[vrm.springs.hair] stiffnes: unknown key"));
    assert!(read("[expressions]\nglad = []").unwrap_err().starts_with("[vrm.expressions] glad: not a VRM preset (happy, "));
}

#[test]
fn layers_come_back_from_a_rig_json() {
    let a = data("character.npz");
    let d = folder("rig_layers");
    let layers = assembled(&a).layers;
    let scene = |jp: &str| format!("scene {jp}");
    let (mut arrays, mut cloth) = (Vec::new(), Vec::new());
    for c in &layers.cloth {
        let mut put = |k: &str, shape: &[usize], data: Data| arrays.push((format!("{}.{k}", c.name), Array::new(shape, data)));
        let points = |v: &[DVec3]| Data::F64(v.iter().flat_map(|v| v.to_array()).collect());
        let (n, m, nb) = (c.sim.len(), c.collide.len(), c.bones.len());
        put("sim", &[n, 3], points(&c.sim));
        put("collide", &[m, 3], points(&c.collide));
        put("sim_faces", &[c.sim_faces.len(), 4], Data::I32(c.sim_faces.concat()));
        put("collide_faces", &[c.collide_faces.len(), 3], Data::I32(c.collide_faces.concat()));
        put("pins", &[n], Data::F32(c.pins.clone()));
        put("holds", &[n], Data::F32(c.holds.clone()));
        put("collides", &[n], Data::U8(c.collides.clone()));
        put("sim_weights", &[n, nb], Data::F32(c.sim_weights.clone()));
        put("collide_weights", &[m, nb], Data::F32(c.collide_weights.clone()));
        let bones: Vec<String> = c.bones.iter().map(|b| scene(b)).collect();
        cloth.push(json!({"name": c.name, "materials": c.materials, "bones": bones, "settings": c.settings, "file": "mq.cloth.npz"}));
    }
    write_npz(&d.join("mq.cloth.npz"), arrays.iter().map(|(k, a)| (k.as_str(), a)), true).unwrap();
    let mut folds = json(&a, "parts")[0]["rig"]["folds"].clone();
    let mut bones = serde_json::Map::new();
    let named = layers.cloth.iter().flat_map(|c| &c.bones).chain(layers.folds.iter().flat_map(|f| [&f.driver.bone, &f.driver.on]));
    named.for_each(|b| drop(bones.insert(scene(b), json!({"jp": b}))));
    for f in folds.as_array_mut().unwrap() {
        for k in ["bone", "ref"] {
            f["driver"][k] = scene(f["driver"][k].as_str().unwrap()).into();
        }
    }
    let rig = json!({"bones": bones, "folds": folds, "cloth": cloth});
    std::fs::write(d.join("mq.rig.json"), rig.to_string()).unwrap();
    assert!(!layers.cloth.is_empty() && layers.folds.len() == 2);
    assert!(vrm::rig_layers(&d.join("mq.rig.json")).unwrap() == layers);
    std::fs::write(d.join("bare.rig.json"), "{}").unwrap();
    assert!(vrm::rig_layers(&d.join("bare.rig.json")).unwrap() == Layers::default());
}

#[test]
fn the_glb_is_the_pythons() {
    let a = data("character.npz");
    let d = written(&a, "glb");
    let m = lab::load(&d.join("mq.pmx"), None, 0.08).unwrap();
    let (v, n) = m.deform(Some("tpose"), &[]).unwrap();
    let out = d.join("mq.glb");
    let all = glb::write(&out, &m, &v, &n, Some("x"), Some(json!({"pose": "tpose"})), None).unwrap();
    same_file(&out, &json(&a, "glb"), &a["glb_views"]);
    // a part of it brings its own vertices alone, so a viewer frames it
    let keep: Vec<bool> = m.tri_mat.iter().map(|t| *t == 0).collect();
    let part = glb::write(&out, &m, &v, &n, None, None, Some(&keep)).unwrap();
    assert!(part.materials == 1 && part.vertices < all.vertices && part.triangles < all.triangles);
    let none = glb::write(&out, &m, &v, &n, None, None, Some(&vec![false; keep.len()])).unwrap_err();
    assert_eq!(none.to_string(), "mq: no drawn triangles to write");
}

#[test]
fn the_lab_poses_and_measures_as_the_python() {
    let a = data("character.npz");
    let d = written(&a, "lab");
    let m = lab::load(&d.join("mq.pmx"), None, 0.08).unwrap();
    let (fist, _) = m.deform(Some("fist"), &[]).unwrap();
    let far = fist.iter().zip(a["fist"].rows::<3>().unwrap()).map(|(a, b)| a.distance(b.into())).fold(0.0, f64::max);
    assert!(far < 2e-5, "{far}");
    for (at, want) in json(&a, "measure").as_object().unwrap() {
        let (region, side) = at.split_once(' ').unwrap();
        let (got, _) = lab::measure(&m, region, side.chars().next().unwrap(), None).unwrap();
        let got: serde_json::Map<String, Value> = got.into_iter().map(|(k, v)| (k, v.into())).collect();
        let mut out = Vec::new();
        apart(&got.into(), want, at, 0.1001, &mut out);
        assert!(out.is_empty(), "{out:#?}");
    }
    let no = m.deform(Some("nope"), &[]).unwrap_err().to_string();
    assert!(no.starts_with("mq: no pose or morph 'nope'; poses: rest, relaxed"), "{no}");
}

#[test]
fn a_red_line_on_a_screenshot_reads_back_in_millimetres() {
    let a = data("character.npz");
    let d = written(&a, "trace");
    let mut m = lab::load(&d.join("mq.pmx"), None, 0.08).unwrap();
    m.lit.iter_mut().enumerate().for_each(|(i, c)| *c = DVec3::new(120.0, 230.0 - 20.0 * i as f64, 140.0)); // nothing red but the line
    let o = lab::SheetOptions { region: "body", views: &["front", "outer"], size: 400, ..Default::default() };
    let s = lab::sheet(&[m], &o).unwrap();
    let png = d.join("body.png");
    s.picture.save(&png).unwrap();
    s.cover.save(d.join("body.mask.png")).unwrap();
    std::fs::write(d.join("body.json"), s.layout.to_string()).unwrap();
    let cell = &s.layout["cells"][0];
    let [x, y, w, h] = std::array::from_fn(|i| cell["box"][i].as_u64().unwrap() as u32);
    // the lower half of the first cell, 1.6 times as large, inside a window's border
    let crop = image::imageops::crop_imm(&s.picture, x, y + h / 4, w, 3 * h / 4).to_image();
    let big = image::imageops::resize(&crop, w * 8 / 5, 3 * h / 4 * 8 / 5, image::imageops::FilterType::Triangle);
    for mm in [15.0, -15.0] {
        let mut shot = image::RgbImage::from_pixel(big.width() + 80, big.height() + 80, image::Rgb([52, 50, 48]));
        image::imageops::replace(&mut shot, &big, 40, 40);
        let off = mm / 1000.0 * s.layout["px_per_m"].as_f64().unwrap();
        for row in h / 2..h * 31 / 50 {
            let left = (0..w).find(|i| s.cover.get_pixel(x + i, y + row).0[0] > 127).unwrap();
            let (px, py) = ((f64::from(left) + off) * 1.6 + 40.0, (f64::from(row - h / 4)) * 1.6 + 40.0);
            for (dx, dy) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dy| (dx, dy))) {
                shot.put_pixel((px as i32 + dx) as u32, (py as i32 + dy) as u32, image::Rgb([255, 0, 0]));
            }
        }
        let marked = d.join(format!("marked{mm}.png"));
        shot.save(&marked).unwrap();
        let got = lab::trace(&marked, &png, &s.layout, None, 10.0).unwrap();
        println!("{mm}: {} {}", got["inset_mm"], got["registration"]);
        assert_eq!(got["cell"], cell["label"]);
        assert!((got["registration"]["scale"].as_f64().unwrap() - 0.625).abs() < 0.002, "{}", got["registration"]);
        let mean = got["inset_mm"]["mean"].as_f64().unwrap();
        assert!((mean - mm).abs() < 2.0, "{mm} mm drawn, {mean} read: {}", got["registration"]);
    }
    s.picture.save(d.join("clean.png")).unwrap();
    let none = lab::trace(&d.join("clean.png"), &png, &s.layout, None, 2.0).unwrap_err().to_string();
    assert_eq!(none, "no red line in the marked image (draw it in pure red)");
}
