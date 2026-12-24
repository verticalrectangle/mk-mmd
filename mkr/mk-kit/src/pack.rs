//! A part as one file, `x.part` (docs/design.md: Packed parts): a prop made elsewhere, carried with everything a build
//! reads of it. A zip file of `part.json`, the scene's fragment, each mesh, the bake's capture and its pictures.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::ImageEncoder;
use mk_base::zip::{self, Packed, Zip};
use mk_scene::part::{Part, Picture, Pixels};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::sync::Arc;

use crate::kit::{Card, Clock};
use crate::request::merge_extra;

/// The form of the file, told in its `part.json`.
const VERSION: i64 = 1;

/// The file of a part. `clock`: the frames it was made on. `root`: the project's folder, which the pictures it names by a
/// path of the project's are in.
pub fn write(part: &Part, clock: Clock, root: Option<&Path>) -> Result<Vec<u8>> {
    let mut part = part.clone();
    let mut pictures = Vec::new();
    if let Some(lit) = part.lit.as_mut().map(Arc::make_mut) {
        for (name, r) in &mut lit.images {
            let at = || format!("image {name}");
            let (bytes, kind) = match lit.pictures.iter().find(|p| p.0 == *name) {
                Some((_, p)) => encoded(p)?,
                None => {
                    let file = r["project_file"].as_str().or(r["file"].as_str()).with_context(|| format!("image {name}: it names no file"))?;
                    let home = if file.starts_with("images/") { part.folder.as_deref() } else { root };
                    let path = home.unwrap_or(Path::new("")).join(file);
                    let kind = path.extension().map_or("png".into(), |e| e.to_string_lossy().to_ascii_lowercase());
                    (mk_base::reads::read(&path).with_context(|| path.display().to_string()).with_context(at)?, kind)
                }
            };
            // named by what it shows: two parts' pictures of one name are the same one or not by their files
            let file = format!("images/{}.{kind}", &blake3::hash(&bytes).to_hex()[..32]);
            r["file"] = file.as_str().into();
            r.as_object_mut().expect("a record").shift_remove("project_file");
            if let Some(i) = part.meta.images.iter_mut().find(|i| i.0 == *name) {
                i.1 = Some(file.clone());
            }
            pictures.push((file, bytes));
        }
        lit.pictures.clear();
    }
    pictures.sort();
    pictures.dedup();
    let mut more = Map::new();
    more.insert("packed".into(), VERSION.into());
    more.insert("clock".into(), json!({
        "frame_start": clock.start, "frame_end": clock.end, "fps": clock.fps, "fps_base": clock.fps_base, "frame0": clock.frame0,
        "frame": clock.frame,
    }));
    let entries = files(&part, &more)?.into_par_iter().map(|(n, b)| Packed::new(n, b, true));
    let shown = pictures.into_par_iter().map(|(n, b)| Packed::new(n, b, false));
    zip::write(entries.chain(shown).collect::<Result<Vec<_>>>()?)
}

/// A picture as an image file, and its kind.
fn encoded(p: &Picture) -> Result<(Vec<u8>, String)> {
    let mut out = Vec::new();
    let mut png = |b: &[u8], c| image::codecs::png::PngEncoder::new(&mut out).write_image(b, p.size[0], p.size[1], c);
    match &p.pixels {
        Pixels::File(b, kind) => return Ok((b.clone(), kind.clone())),
        // a part's file is packed as small as it goes
        Pixels::Packed(b, _) => image::load_from_memory_with_format(b, image::ImageFormat::Png)?.write_with_encoder(image::codecs::png::PngEncoder::new(&mut out))?,
        Pixels::Bytes(b) => png(b.as_flattened(), image::ExtendedColorType::Rgba8)?,
        // as the bake keeps them
        Pixels::Floats(f) => {
            let deep: Vec<u16> = f.as_flattened().iter().map(|x| (x.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16).collect();
            png(bytemuck::cast_slice(&deep), image::ExtendedColorType::Rgba16)?;
        }
    }
    Ok((out, "png".into()))
}

/// The part in a file's bytes as the prop `name`. `own`: the card file that names it, whose keys win over the part's own
/// card. Its keys keep their seconds when the film's clock is another than the one it was made on.
pub fn read(bytes: &[u8], name: &str, clock: Clock, own: Map<String, Value>, extra: &Value) -> Result<Part> {
    let zip = Zip::parse(bytes)?;
    let about: Value = serde_json::from_slice(&zip.get("part.json").context("it is no packed part")?)?;
    match about["packed"].as_i64() {
        Some(VERSION) => {}
        Some(v) if v > VERSION => bail!("it is a packed part of form {v}, newer than this mk reads ({VERSION}): update mk"),
        v => bail!("it is a packed part of form {}, older than this mk reads ({VERSION}): pack it again with `mk part`", v.unwrap_or(0)),
    }
    let mut part = Part::parse(|n| Ok(zip.get(n)?.into_owned()))?;
    ensure!(part.meta.root.is_some(), "it has no root object");
    part.meta.apart = true;
    part.meta.key = blake3::hash(bytes).to_hex()[..32].to_owned();
    if let Some(lit) = part.lit.as_mut().map(Arc::make_mut) {
        for (name, r) in &lit.images {
            let file = r["file"].as_str().with_context(|| format!("image {name}: it names no file"))?;
            let size = [0, 1].map(|i| r["size"][i].as_u64().unwrap_or(0) as u32);
            let kind = file.rsplit('.').next().unwrap_or("png").to_owned();
            lit.pictures.push((name.clone(), Arc::new(Picture { size, pixels: Pixels::File(zip.get(file)?.into_owned(), kind) })));
        }
    }
    let was = part.meta.root.clone().unwrap_or_default();
    part.call(name)?;
    in_time(&mut part, &about["clock"], clock)?;

    let mut card = std::mem::take(&mut part.meta.card);
    if !card.is_object() {
        card = Card::Object(Map::new());
    }
    for c in card["colliders"].as_array_mut().into_iter().flatten() {
        for k in ["object", "tag"] {
            if c[k] == was.as_str() {
                c[k] = name.into();
            }
        }
    }
    card.as_object_mut().expect("made one").extend(own);
    merge_extra(&mut card, extra);
    part.meta.returns = json!({"$tuple": [{"$id": ["objects", name]}, card]});
    part.meta.card = card;
    Ok(part)
}

/// Its keys at the same seconds of a film with another clock than the part was made on.
fn in_time(part: &mut Part, was: &Value, clock: Clock) -> Result<()> {
    let of = |k: &str| was[k].as_f64();
    let (Some(fps), Some(zero)) = (of("fps"), of("frame0").or(of("frame_start"))) else { return Ok(()) };
    let rate = clock.rate() / (fps / of("fps_base").unwrap_or(1.0));
    let to = |f: f32| (clock.zero() + (f64::from(f) - zero) * rate) as f32;
    if rate == 1.0 && zero == clock.zero() {
        return Ok(());
    }
    let s = &mut part.scene;
    ensure!(s.anim.iter().all(|a| a.nla_tracks.is_empty()), "its keys lie in strips, which are not moved to another film's clock");
    for a in &mut s.actions {
        a.frame_range = a.frame_range.map(|f| f64::from(to(f as f32)));
        // a driver's curve runs over what it reads, not over time
        for &c in &a.fcurves {
            let c = &mut s.fcurves[c];
            if let Some(mut k) = c.own.as_deref().cloned() {
                k.frame.iter_mut().for_each(|f| *f = to(*f));
                for h in &mut k.ext_f32 {
                    (h[0], h[2]) = (to(h[0]), to(h[2]));
                }
                c.set_own(k);
            }
        }
    }
    Ok(())
}

/// The files of a part's folder, by their paths in it; `more` joins `part.json`.
pub(crate) fn files(part: &Part, more: &Map<String, Value>) -> Result<Vec<(String, Vec<u8>)>> {
    let Some(lit) = &part.lit else { bail!("no capture") };
    if part.world.is_some() || !part.settings.is_empty() {
        bail!("it sets the world or the renderer, which only a set may");
    }
    let mut out = scene(part, more.get("clock").and_then(|c| c["frame"].as_f64()).unwrap_or(1.0))?;
    let mut meshes = Map::new();
    // objects that show one mesh have one dump
    let mut dumped: HashMap<String, String> = HashMap::new();
    for (object, m) in &part.meshes {
        let data = part.scene.objects.iter().find(|o| o.name == *object).and_then(|o| o.data.clone()).unwrap_or_default();
        if let Some(at) = dumped.get(&data) {
            meshes.insert(object.clone(), json!(at));
            continue;
        }
        let at = format!("meshes/{:03}", dumped.len());
        let keys = part.scene.meshes.iter().find(|x| x.name == data).and_then(|x| x.shape_keys.as_deref());
        let blocks = keys.and_then(|k| part.scene.shape_keys.iter().find(|s| s.name == k)).map_or(&[][..], |s| &s.blocks);
        let [json, bin] = m.dump(object, &data, blocks)?;
        out.extend([(format!("{at}/mesh.json"), json), (format!("{at}/mesh.bin"), bin)]);
        meshes.insert(object.clone(), json!(at));
        dumped.insert(data, at);
    }
    out.push(("lit.bin".into(), lit.blob.to_vec()));
    out.push(("lit.json".into(), serde_json::to_vec(&json!({
        "file": "lit.bin", "meshes": lit.meshes, "objects": lit.objects, "materials": lit.materials, "groups": lit.groups,
        "images": lit.images, "node_objects": lit.node_objects,
    }))?));
    let m = &part.meta;
    let table = |v: &[(String, Vec<String>)]| -> Map<String, Value> { v.iter().map(|(k, v)| (k.clone(), json!(v))).collect() };
    let objects: Vec<&str> = part.scene.objects.iter().map(|o| &*o.name).collect();
    let mut doc = json!({
        "format": 1, "kind": m.kind, "name": m.name, "root": m.root, "root_world": m.root_world, "objects": objects, "card": m.card,
        "report": m.report, "materials": if m.materials_by_name { "by_name" } else { "unique" }, "returns": m.returns, "deps": {},
        "meshes": meshes, "order": table(&m.order), "renamed": {},
        "images": m.images.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<_, _>>(),
        "material_ids": m.material_ids.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<_, _>>(),
    });
    let all = doc.as_object_mut().expect("made as one");
    if !m.follows.is_empty() {
        all.insert("follows".into(), json!(m.follows));
    }
    if !m.measure.is_null() {
        all.insert("measure".into(), m.measure.clone());
    }
    all.extend(more.clone());
    out.push(("part.json".into(), serde_json::to_vec(&doc)?));
    Ok(out)
}

/// The files of its fragment; `at`: the frame it was made on.
fn scene(part: &Part, at: f64) -> Result<Vec<(String, Vec<u8>)>> {
    let s = &part.scene;
    let (mut frame, mut value, mut interp, mut ext, mut kinds) =
        (Vec::<f32>::new(), Vec::<f32>::new(), Vec::<u8>::new(), Vec::<[f32; 7]>::new(), Vec::<[u8; 3]>::new());
    let mut curves = Vec::with_capacity(s.fcurves.len());
    for c in &s.fcurves {
        let mut v = serde_json::to_value(c)?;
        let k = c.own.as_deref().context("a curve of a part without keys of its own")?;
        v["keys"] = json!([frame.len(), k.frame.len()]);
        v["ext"] = if k.ext_f32.is_empty() { Value::Null } else { json!(ext.len()) };
        frame.extend_from_slice(&k.frame);
        value.extend_from_slice(&k.value);
        interp.extend_from_slice(&k.interp);
        ext.extend_from_slice(&k.ext_f32);
        kinds.extend_from_slice(&k.ext_u8);
        curves.push(v);
    }
    // a keyed `hide_render` stands in the record as it is on the part's frame
    let mut objects = list(&s.objects)?;
    for a in &s.anim {
        let of = s.actions.iter().find(|x| Some(&x.name) == a.action.as_ref());
        let key = of.into_iter().flat_map(|x| &x.fcurves).map(|&c| &s.fcurves[c]).find(|c| c.data_path == "hide_render");
        let (Some(k), true) = (key.and_then(|c| c.own.as_deref()), a.owner.collection == "objects") else { continue };
        let i = k.frame.partition_point(|f| *f as f64 <= at).max(1) - 1;
        let hidden = k.value.get(i).is_some_and(|v| *v != 0.0);
        for o in objects.as_array_mut().into_iter().flatten().filter(|o| o["name"] == a.owner.name.as_str()) {
            o["hide_render"] = json!(hidden);
            if let Some(p) = o["props"].as_object_mut().filter(|p| p.contains_key("hide_render")) {
                p.insert("hide_render".into(), json!(hidden));
            }
        }
    }
    // an action without a range of its own says the one its keys span
    let mut actions = list(&s.actions)?;
    for (v, a) in actions.as_array_mut().into_iter().flatten().zip(&s.actions).filter(|x| !x.1.use_frame_range) {
        let keys = || a.fcurves.iter().filter_map(|&c| s.fcurves[c].own.as_deref()).flat_map(|k| k.frame.first().into_iter().chain(k.frame.last()));
        if keys().next().is_some() {
            v["frame_range"] = json!([keys().copied().fold(f32::INFINITY, f32::min), keys().copied().fold(f32::NEG_INFINITY, f32::max)]);
        }
    }
    let array = |file: &str, dtype: &str, shape: &[usize]| json!({"file": file, "dtype": dtype, "shape": shape});
    let (n, m) = (frame.len(), ext.len());
    let mut handles = array("key_ext.f32", "float32", &[m, 7]);
    handles["columns"] = json!(["handle_left_x", "handle_left_y", "handle_right_x", "handle_right_y", "back", "amplitude", "period"]);
    let mut types = array("key_ext.u8", "uint8", &[m, 3]);
    types["columns"] = json!(["handle_left_type", "handle_right_type", "easing"]);
    let doc = json!({
        "format": 1, "fragment": true, "blender": "4.2.3 LTS", "file": "",
        "enums": {
            "interpolation": {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2, "BACK": 3, "BOUNCE": 4, "CIRC": 5, "CUBIC": 6, "ELASTIC": 7,
                              "EXPO": 8, "QUAD": 9, "QUART": 10, "QUINT": 11, "SINE": 12},
            "easing": {"AUTO": 0, "EASE_IN": 1, "EASE_OUT": 2, "EASE_IN_OUT": 3},
            "handle_type": {"FREE": 0, "AUTO": 1, "VECTOR": 2, "ALIGNED": 3, "AUTO_CLAMPED": 4},
        },
        "objects": objects, "armatures": list(&s.armatures)?, "meshes": list(&s.meshes)?, "shape_keys": list(&s.shape_keys)?,
        "curves": list(&s.curves)?, "cameras": list(&s.cameras)?, "lights": list(&s.lights)?, "actions": actions,
        "anim": list(&s.anim)?, "materials": list(&s.materials)?, "node_groups": s.node_groups,
        "collections": s.collections.iter().map(|c| {
            let mut v = serde_json::to_value(&c.collection)?;
            v["own"] = json!(c.own);
            v["layer_collection"] = serde_json::to_value(&c.layer_collection)?;
            Ok(v)
        }).collect::<Result<Vec<_>>>()?,
        "fcurves": curves,
        "arrays": {
            "key_frame": array("key_frame.f32", "float32", &[n]), "key_value": array("key_value.f32", "float32", &[n]),
            "key_interp": array("key_interp.u8", "uint8", &[n]), "key_ext_f32": handles, "key_ext_u8": types,
        },
    });
    let of = |name: &str, bytes: &[u8]| (format!("scene/{name}"), bytes.to_vec());
    Ok(vec![
        ("scene/scene.json".into(), serde_json::to_vec(&doc)?),
        of("key_frame.f32", bytemuck::cast_slice(&frame)),
        of("key_value.f32", bytemuck::cast_slice(&value)),
        of("key_interp.u8", &interp),
        of("key_ext.f32", bytemuck::cast_slice(&ext)),
        of("key_ext.u8", kinds.as_flattened()),
    ])
}

fn list<T: Serialize>(v: &[T]) -> Result<Value> {
    Ok(serde_json::to_value(v)?)
}
