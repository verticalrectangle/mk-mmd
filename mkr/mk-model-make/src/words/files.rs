//! What a part takes from files: meshes and pictures, a model someone else made.
//!
//! `npz(path)`: the arrays of an .npz by name. `picture_file(path)`: a picture's pixels (h, w, 4), 0..255.
//! `file_digest(root, path)`: a text that is the same for files of the same content (None: no such file); `path` as a PMX writes
//! it, against the folder `root`. `digest(pixels)`: the same for pixels. `safe_stem(path)`: a file's name as plain small ASCII.
//! `recoloured(pixels, rules)`: the spec's `recolor` tables, in their order.
//! `taken(path, materials, unit, scale, head, skip_morphs, keep_bones, drop_bones)`: what `pmx_take.take` is made from.

use super::*;
use anyhow::Context;
use image::RgbaImage;
use mk_base::npz::{self, Data};
use mk_model_core::spec::Source;
use mk_model_out::pmx_recolor::{Rule, recolor};
use mk_model_out::pmx_take::{Change, Options, TakeMaterial, TakeMorph, Toon, find_file, safe_stem as stem, take};
use std::path::{Path, PathBuf};

pub const WORDS: &[Word] = &[
    ("npz", arrays), ("picture_file", picture_file), ("file_digest", file_digest), ("digest", digest), ("safe_stem", safe_stem),
    ("recoloured", recoloured), ("taken", taken),
];

fn text<'a>(c: &'a Call, i: usize, name: &str) -> Res<&'a str> {
    c.need(i, name)?.need_str(name)
}

fn arrays(c: &Call) -> Res<Value> {
    c.only(&["path"])?;
    let path = text(c, 0, "path")?;
    let read = || {
        let bytes = Source::new(path, Path::new(""))?.read()?.with_context(|| format!("{path} does not exist"))?;
        npz::parse_npz(&bytes).with_context(|| path.to_owned())
    };
    let one = |a: &npz::Array| -> anyhow::Result<Value> {
        Ok(match &a.data {
            Data::Text(t) => value::list(t, |t| t.as_str().into()),
            Data::F64(_) | Data::F32(_) => Array::floats(a.f64()?, &a.shape).value(),
            _ => Array::ints(a.i64()?, &a.shape).value(),
        })
    };
    let all: anyhow::Result<Vec<_>> = read().map_err(failed)?.iter().map(|(k, a)| Ok((k.clone(), one(a)?))).collect();
    Ok(value::dict(all.map_err(failed)?))
}

fn image(c: &Call, i: usize) -> Res<RgbaImage> {
    let a = array(c, i, "pixels")?;
    crate::host::picture(&a).ok_or_else(|| value_error(format!("pixels (h, w, 4) are needed, not {:?}", a.shape())))
}

fn picture_file(c: &Call) -> Res<Value> {
    c.only(&["path"])?;
    let im = mk_model_out::picture::open(Path::new(text(c, 0, "path")?)).map_err(failed)?;
    Ok(pixels(&im.into_rgba8()))
}

fn file_digest(c: &Call) -> Res<Value> {
    c.only(&["root", "path"])?;
    let (root, path) = (text(c, 0, "root")?, text(c, 1, "path")?);
    let file = if Path::new(path).is_absolute() { Some(PathBuf::from(path)) } else { find_file(Path::new(root), path) };
    let hash = file.and_then(|f| std::fs::read(f).ok()).map(|b| blake3::hash(&b).to_string());
    Ok(hash.map_or(Value::None, |h| h.as_str().into()))
}

fn digest(c: &Call) -> Res<Value> {
    c.only(&["pixels"])?;
    let im = image(c, 0)?;
    let mut h = blake3::Hasher::new();
    h.update(&im.width().to_le_bytes()).update(&im.height().to_le_bytes()).update(&im);
    Ok(h.finalize().to_string().as_str().into())
}

fn safe_stem(c: &Call) -> Res<Value> {
    c.only(&["path"])?;
    Ok(stem(Path::new(text(c, 0, "path")?)).as_str().into())
}

fn recoloured(c: &Call) -> Res<Value> {
    c.only(&["pixels", "rules"])?;
    let mut rules = Vec::new();
    for r in c.need(1, "rules")?.items()? {
        let t: toml::Table = serde_json::from_value(r.to_json()).map_err(failed)?;
        rules.push(Rule::read(&t).map_err(failed)?);
    }
    Ok(pixels(&recolor(&image(c, 0)?, &rules)))
}

fn material(m: &TakeMaterial) -> Value {
    let path = |p: Option<&Path>| p.map_or(Value::None, |p| p.to_string_lossy().as_ref().into());
    let mut d = value::material_value(&m.look);
    for (k, v) in [
        ("texture", path(m.texture.as_deref())),
        ("sphere", path(m.sphere.as_deref())),
        ("toon", path(if let Toon::File(f) = &m.toon { Some(f) } else { None })),
    ] {
        value::put(&mut d, k, v);
    }
    if let Value::Dict(d) = &d {
        d.change().take(&"alpha_blend".into()); // hangs on the edited picture
    }
    d
}

fn morph(m: &TakeMorph) -> Value {
    let (kind, ids, by) = match &m.change {
        Change::Vertex { ids, by } => ("vertex", of_ints(ids.iter().map(|v| *v as i64).collect()), value::rows(by)),
        Change::Material(_) => ("material", Value::None, Value::None),
        Change::Group(_) => ("group", Value::None, Value::None),
    };
    value::dict([
        ("name", m.name.as_str().into()), ("name_en", m.name_en.as_str().into()), ("panel", value::panel_name(m.panel).into()),
        ("kind", kind.into()), ("ids", ids), ("offsets", by),
    ])
}

fn taken(c: &Call) -> Res<Value> {
    c.only(&["path", "materials", "unit", "scale", "head", "skip_morphs", "keep_bones", "drop_bones"])?;
    let names = |i: usize, name: &str| -> Res<Vec<String>> {
        c.need(i, name)?.items()?.iter().map(|v| v.need_str(name).map(str::to_owned)).collect()
    };
    let (path, materials) = (text(c, 0, "path")?, names(1, "materials")?);
    let (skip, keep, cut) = (names(5, "skip_morphs")?, names(6, "keep_bones")?, names(7, "drop_bones")?);
    let head = match c.need(4, "head")? {
        Value::Dict(d) => {
            let d = d.get();
            let bone = d.named("bone").and_then(|b| b.str()).ok_or_else(|| value_error("head needs a bone"))?.to_owned();
            Some((bone, d.named("factor").and_then(Value::number).unwrap_or(1.0)))
        }
        _ => None,
    };
    let o = Options {
        unit: c.number(2, "unit", 0.08)?,
        scale: c.number(3, "scale", 1.0)?,
        head: head.as_ref().map(|h| (h.0.as_str(), h.1)),
        skip_morphs: &skip,
        bodies: false,
        keep_bones: &keep,
        drop_bones: &cut,
    };
    let t = take(Path::new(path), &materials, &o).map_err(failed)?;
    Ok(value::dict([
        ("verts", value::rows(&t.verts)),
        ("normals", value::rows(&t.normals)),
        ("uv", of_rows(t.uv.iter().map(|v| v.to_array()).collect())),
        ("faces", value::dict(t.faces.iter().map(|(k, f)| {
            (k, Array::ints(f.iter().flatten().map(|v| *v as i64).collect(), &[f.len(), 3]).value())
        }))),
        ("weights", value::dict(t.weights.iter().map(|(k, w)| (k, of_floats(w.clone()))))),
        ("materials", value::dict(t.materials.iter().map(|m| (&m.look.name, material(m))))),
        ("bones", value::list(&t.bones, value::bone_value)),
        ("morphs", value::list(&t.morphs, morph)),
        ("frames", value::frames(&t.frames)),
        ("head_weight", of_floats(t.head_weight.clone())),
        ("root", t.root.to_string_lossy().as_ref().into()),
    ]))
}
