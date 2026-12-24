//! The rig description (rig.json): everything mk knows about a model's rig besides its meshes, as one data model that
//! every maker writes and every reader reads (docs/design.md: Model description).
//!
//! It is organised in layers. The first five are read off any PMX that is imported (an mk-built character or anyone's);
//! `mk model` adds the last two, which a PMX cannot hold, from what its part builders declare:
//!
//! | layer | rig.json keys | what it is |
//! |---|---|---|
//! | identity | schema source scale comment kind quirks stats | the file, its import scale, what it is |
//! | skeleton | map missing missing_required bones fingers measure | bones (`jp` the PMX name), semantic names; a bone's `grant`: the helper bone takes `ratio` of another bone's rotation (or move) |
//! | colliders | bodies | rigid bodies, static and dynamic, their geometry in the bone's rest frame |
//! | dynamics | chains | the bones dynamic bodies move, one chain per root hanging from a non-simulated bone; `ties`: the chains joints between their bodies tie to it sideways (a sheet) |
//! | morphs | morphs morph_list | shape keys and morph panels, semantic names |
//! | folds | folds | shapes a joint angle drives (`driver`) |
//! | cloth | cloth | a garment's simulation copy (arrays in `<model>.cloth.npz` beside the PMX) |
//!
//! Bone names in rig.json have the 左/右 prefixes turned into .L/.R suffixes; a part builder names bones by their PMX
//! names, and [`merge`] translates its layers when the build writes rig.json. [`SCHEMA`] counts the description's
//! versions: 2 added `grant`, `ties`, `folds` and `cloth`. Readers take what is there: a key a model lacks means the model
//! has none of it. Grade A.

use anyhow::{Result, anyhow, bail};
use mk_base::npz::Array;
use mk_base::pyjson::Repr;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const SCHEMA: i64 = 2;
/// The layers `mk model` adds (a PMX cannot hold them).
pub const MODEL_LAYERS: [&str; 2] = ["folds", "cloth"];

/// The entries of each model layer, in the order the layers were met.
pub type Layers = Vec<(String, Vec<Value>)>;

/// PMX name to description name of the described model's bones.
pub fn blender_names(rig: &Map<String, Value>) -> HashMap<&str, &str> {
    let bones = rig.get("bones").and_then(Value::as_object);
    bones
        .into_iter()
        .flatten()
        .filter_map(|(name, b)| {
            let pmx = b.get("jp")?.as_str().filter(|s| !s.is_empty())?;
            Some((pmx, name.as_str()))
        })
        .collect()
}

fn text<'a>(entry: &'a Value, key: &str) -> &'a str {
    entry.get(key).and_then(Value::as_str).unwrap_or("")
}

fn renamed(layer: &str, entry: &Value, names: &HashMap<&str, &str>) -> Result<Value> {
    let bone = |v: &mut Value, at: String| match v.as_str().and_then(|pmx| names.get(pmx)) {
        Some(name) => {
            *v = Value::from(*name);
            Ok(())
        }
        None => Err(anyhow!("rig layer {at}: no bone {} in the model", v.repr())),
    };
    let mut out = entry.clone();
    if layer == "folds" {
        for k in ["bone", "ref"] {
            let v = out.get_mut("driver").and_then(|d| d.get_mut(k));
            if let Some(v) = v.filter(|v| v.as_str().is_some_and(|s| !s.is_empty())) {
                bone(v, format!("folds[{}].driver.{k}", text(entry, "morph")))?;
            }
        }
    } else {
        let at = format!("cloth[{}].bones", text(entry, "name"));
        for b in out.get_mut("bones").and_then(Value::as_array_mut).into_iter().flatten() {
            bone(b, at.clone())?;
        }
    }
    Ok(out)
}

/// `rig` with the model layers `layers` (bone names PMX, as the part builders give them) added in the description's bone
/// names. An error for an unknown layer or a bone the model lacks.
pub fn merge(rig: &Map<String, Value>, layers: &[(String, Vec<Value>)]) -> Result<Map<String, Value>> {
    let names = blender_names(rig);
    let mut out = rig.clone();
    out.insert("schema".into(), SCHEMA.into());
    for (layer, entries) in layers {
        if !MODEL_LAYERS.contains(&layer.as_str()) {
            bail!("unknown rig layer {} (layers mk model adds: {})", layer.repr(), MODEL_LAYERS.join(", "));
        }
        if !entries.is_empty() {
            let rows = entries.iter().map(|e| renamed(layer, e, &names)).collect::<Result<Vec<_>>>()?;
            out.insert(layer.clone(), rows.into());
        }
    }
    Ok(out)
}

/// `rig` with its cloth entries pointing at `file` (`<model>.cloth.npz` beside the PMX) and the arrays that go into it,
/// as `<cloth>.<array>`. `arrays` holds each entry's own, in the entries' order (its simulation and collision points,
/// faces, pins, weights): rig.json keeps their names only.
pub fn cloth_split(
    rig: &Map<String, Value>,
    arrays: Vec<Vec<(String, Array)>>,
    file: &str,
) -> (Map<String, Value>, BTreeMap<String, Array>) {
    let mut out = rig.clone();
    let mut all = BTreeMap::new();
    let entries = out.get_mut("cloth").and_then(Value::as_array_mut);
    for (e, mine) in entries.into_iter().flatten().filter_map(Value::as_object_mut).zip(arrays) {
        let cloth = e.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
        let mut keys = Vec::with_capacity(mine.len());
        for (k, a) in mine {
            let key = format!("{cloth}.{k}");
            keys.push(key.clone());
            all.insert(key, a);
        }
        keys.sort_unstable();
        e.insert("file".into(), file.into());
        e.insert("arrays".into(), keys.into());
    }
    (out, all)
}

/// The entries of every part's `rig` layers (`parts`: name and layers), in part order. An error for an unknown layer or a
/// name two entries share (a fold's morph, a cloth's name).
pub fn collect<'a>(parts: impl IntoIterator<Item = (&'a str, &'a [(String, Vec<Value>)])>) -> Result<Layers> {
    let mut out: Layers = Vec::new();
    let mut seen = HashSet::new();
    for (part, layers) in parts {
        for (layer, entries) in layers {
            if !MODEL_LAYERS.contains(&layer.as_str()) {
                bail!("part {part}: unknown rig layer {} (have {})", layer.repr(), MODEL_LAYERS.join(", "));
            }
            for e in entries {
                let name = e.get(if layer == "folds" { "morph" } else { "name" });
                if !seen.insert((layer.as_str(), name.and_then(Value::as_str))) {
                    bail!("part {part}: {layer} {} is declared twice", name.repr());
                }
                match out.iter_mut().find(|(l, _)| l == layer) {
                    Some((_, rows)) => rows.push(e.clone()),
                    None => out.push((layer.clone(), vec![e.clone()])),
                }
            }
        }
    }
    Ok(out)
}
