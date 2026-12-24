//! Parts taken out of a PMX, its textures' colours edited, and the project its pictures are taken by: the Python's.
mod gold;

use glam::DVec3;
use gold::{bytes, data, folder, json};
use mk_base::pyjson::to_toml;
use mk_model_core::part::Shape;
use mk_model_out::pmx_recolor::{Rule, recolor};
use mk_model_out::pmx_take::{Change, Options, Taken, part_materials, take_from};
use mk_model_out::shoot;
use serde_json::{Value, json};
use std::path::Path;

fn names(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect()
}

fn near(a: DVec3, b: &Value) -> bool {
    (0..3).all(|i| (a[i] - b[i].as_f64().unwrap()).abs() < 1e-5)
}

fn rules(v: &Value) -> Vec<Rule> {
    let rule = |r: &Value| match to_toml(r) {
        Some(toml::Value::Table(t)) => Rule::read(&t).unwrap(),
        _ => panic!("not a table: {r}"),
    };
    v.as_array().unwrap().iter().map(rule).collect()
}

#[test]
fn materials_come_out_with_their_bones_morphs_and_bodies() {
    let (a, model) = (data("take.npz"), mk_model::pmx::from_bytes(&bytes(&data("character.npz"), "pmx")).unwrap());
    let q = json(&a, "take");
    let (mats, skip, keep) = (names(&q["mats"]), names(&q["skip"]), names(&q["keep"]));
    let o = Options {
        scale: 0.9, head: Some(("頭", 1.2)), bodies: true, skip_morphs: &skip, keep_bones: &keep, drop_bones: &["左腕".into()],
        ..Default::default()
    };
    let t = take_from(&model, Path::new("nowhere"), "mq.pmx", &mats, &o).unwrap();
    let verts = a["verts"].rows::<3>().unwrap();
    assert_eq!(t.verts.len(), verts.len());
    assert!(t.verts.iter().zip(verts).all(|(v, w)| v.distance(w.into()) < 1e-5));
    assert_eq!(t.bones.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), names(&q["bones"]));
    assert!(t.bones.iter().zip(q["heads"].as_array().unwrap()).all(|(b, h)| near(b.head, h)));
    assert_eq!(t.weights.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), names(&q["weights"]));
    assert_eq!(t.dropped_bones, names(&q["dropped"]));
    let morph = |m: &mk_model_out::pmx_take::TakeMorph| match &m.change {
        Change::Vertex { ids, .. } => json!([m.name, "vertex", ids.len()]),
        Change::Material(_) => json!([m.name, "material", 0]),
        Change::Group(_) => json!([m.name, "group", 0]),
    };
    assert_eq!(t.morphs.iter().map(morph).collect::<Value>(), q["morphs"]);
    assert_eq!(t.bodies.len(), q["bodies"].as_array().unwrap().len());
    for (b, w) in t.bodies.iter().zip(q["bodies"].as_array().unwrap()) {
        let size = match b.shape {
            Shape::Sphere { radius } => DVec3::new(radius, 0.0, 0.0),
            Shape::Box { half } => half,
            Shape::Capsule { radius, height } => DVec3::new(radius, height, 0.0),
        };
        assert!(b.name == w[0] && near(b.location, &w[1]) && near(b.rotation, &w[2]) && near(size, &w[3]), "{b:?} / {w}");
    }
    assert_eq!(t.joints.iter().map(|j| j.name.as_str()).collect::<Vec<_>>(), names(&q["joints"]));
    assert_eq!(json!(t.faces.iter().map(|f| f.1.len()).collect::<Vec<_>>()), q["faces"]);
    let p = t.piece(&mats[1..]).unwrap();
    assert_eq!(json!([p.mesh.verts.len(), p.mesh.morphs.iter().map(|m| &m.0).collect::<Vec<_>>()]), q["piece"]);

    let said = |names: &[&str], o: &Options| take_from(&model, Path::new(""), "mq.pmx", names, o).unwrap_err().to_string();
    let no = said(&["nope", &mats[0]], &o);
    assert!(no.starts_with("take: materials ['nope'] are not in mq.pmx (it has ['skin', "), "{no}");
    let no = said(&[&mats[0]], &Options { head: Some(("nope", 1.0)), ..o });
    assert_eq!(no, "take: head bone 'nope' is not a bone of mq.pmx");
    assert!(t.piece(&["hair"]).unwrap_err().to_string().starts_with("material 'hair' was not taken (have ["));
}

#[test]
fn colours_are_edited_to_the_byte() {
    let a = data("take.npz");
    let [h, w] = [a["image"].shape[0], a["image"].shape[1]].map(|v| v as u32);
    let mut im = image::RgbaImage::from_raw(w, h, bytes(&a, "image")).unwrap();
    let edited = bytes(&a, "edited");
    for (i, (rule, want)) in rules(&json(&a, "rules")).iter().zip(edited.chunks_exact(im.len())).enumerate() {
        im = recolor(&im, std::slice::from_ref(rule));
        assert!(im.as_raw() == want, "rule {i}");
    }
}

#[test]
fn a_picture_named_twice_is_written_once() {
    let (d, c) = (folder("materials"), data("character.npz"));
    let mut model = mk_model::pmx::from_bytes(&bytes(&c, "pmx")).unwrap();
    std::fs::create_dir_all(d.join("Tex")).unwrap();
    // two names for one picture, and a folder in other letters than the model's
    for f in &model.textures {
        std::fs::write(d.join("Tex").join(&f[4..]), bytes(&c, "tex:mannequin_skin.png")).unwrap();
    }
    model.materials[1].texture = 0;
    model.materials[0].texture = 1;
    let t = take_from(&model, &d, "mq.pmx", &["skin", "shirt"], &Options::default()).unwrap();
    let mut files = Vec::new();
    let mut taken = Taken::default();
    let rule = Rule { texture: model.textures[1].clone(), val: Some(mk_model_out::pmx_recolor::Curve::Times(0.5)), ..Default::default() };
    let mut save = |stem: &str, im: &image::RgbaImage| {
        files.push((format!("body_{stem}.png"), im.get_pixel(0, 0).0));
        Ok(format!("body_{stem}.png"))
    };
    let first = part_materials(&t, None, std::slice::from_ref(&rule), &[], "", &mut taken, &mut save).unwrap();
    let again = part_materials(&t, Some(&["shirt"]), std::slice::from_ref(&rule), &[], "", &mut taken, &mut save).unwrap();
    assert!(first[0].texture == first[1].texture && first[1] == again[0] && !first[0].texture.is_empty());
    let missing = Rule { texture: "tex/none.png".into(), ..Default::default() };
    let no = part_materials(&t, None, &[missing], &[], "", &mut taken, &mut save).unwrap_err().to_string();
    assert!(no.starts_with("recolor rule texture 'tex/none.png' is not in "), "{no}");
    let plain = image::load_from_memory(&bytes(&c, "tex:mannequin_skin.png")).unwrap().to_rgba8().get_pixel(0, 0).0;
    assert_eq!(files.len(), 1);
    assert!(files[0].1[0] < plain[0] / 2 + 2, "{:?} from {plain:?}", files[0].1);
}

#[test]
fn a_model_is_framed_by_its_own_measures() {
    let a = data("shoot.npz");
    let model = mk_model::pmx::from_bytes(&bytes(&data("character.npz"), "pmx")).unwrap();
    let m = shoot::measure_pmx(&model, Path::new("mq.pmx"), 0.08).unwrap();
    let mut out = Vec::new();
    gold::apart(&json!(m), &json(&a, "measure"), "", 1e-9, &mut out);
    assert!(out.is_empty(), "{out:?}");
    let views = shoot::views_of(Some("turn,face,feet")).unwrap();
    let plan = shoot::shots(&m, &views, &["まばたき".into(), "a \"b\"".into()]);
    let got = shoot::project("/m/a.pmx", Some("/m/a.rig.json"), &plan, 900, "#cfd2da", "Standard");
    let want = String::from_utf8(bytes(&a, "project")).unwrap();
    // but for the first line, which names its writer
    let lines = |s: &str| s.lines().skip(1).map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(lines(&got), lines(&want));
    assert!(got.parse::<toml::Table>().is_ok());
    let no = shoot::views_of(Some("front,behind")).unwrap_err().to_string();
    assert!(no.starts_with("view 'behind': one of front, 3q, side,") && no.ends_with("or a set: turn, head, all"), "{no}");
}
