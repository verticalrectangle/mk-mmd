//! sets: `[[set]]` entries (library set builders; docs/design.md: Sets). Keys: name, kind (the builder), at [x, y, z],
//! yaw (degrees), and the builder's own.

use crate::parts::{Parts, text};
use anyhow::{Result, anyhow};
use mk_base::pyjson::{Repr, sorted};
use mk_ctx::{Ctx, Report, Set};
use mk_scene::{Collection, Object, Scene};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub fn run(ctx: &mut Ctx, parts: &Parts) -> Result<Report> {
    ctx.sc.make_collection("Sets", None)?;
    let mut out = Report::new();
    for spec in ctx.entries("set").cloned().collect::<Vec<_>>() {
        let (name, kind) = (text(&spec, "name", "set")?, text(&spec, "kind", "set")?);
        let made = ctx.sc.merge(parts.take("set", name)?, None)?;
        let [root, own, card] = made.returns["$tuple"].as_array().map_or(&[][..], Vec::as_slice) else {
            return Err(anyhow!("set {}: its part returned {}", name.repr(), made.returns));
        };
        let root = ctx.sc.returned::<Object>(root)?;
        let own = own["$id"][1].as_str().unwrap_or(name);
        let card = card.as_object().cloned().unwrap_or_default();
        let names = |v: Option<&Value>| -> Vec<Value> {
            v.and_then(Value::as_array).into_iter().flatten().map(|s| s["name"].clone()).collect()
        };
        let mut paths: Vec<&String> = card.get("paths").and_then(Value::as_object).into_iter().flat_map(|p| p.keys()).collect();
        paths.sort();
        let report = json!({
            "kind": kind,
            "paths": paths,
            "surfaces": names(card.get("use").and_then(|u| u.get("surface"))),
            "lights": card.get("lights").and_then(Value::as_array).map_or(0, Vec::len),
            "objects": objects_in(&ctx.sc, own).len(),
        });
        out.insert(name.into(), report);
        ctx.sets.insert(name, Set::new(name, root, card));
        ctx.log(format_args!("set {name} {kind}"));
    }
    Ok(out)
}

/// The path `name` of a set, as a vehicle or a prop names it (`set:path`).
pub(crate) fn path_of(ctx: &Ctx, who: &str, at: &str) -> Result<(String, String)> {
    let (set, path) = at.split_once(':').unwrap_or((at, ""));
    let s = ctx.sets.get(set).ok_or_else(|| anyhow!("{who}: no set {}", set.repr()))?;
    if s.path_card(path).is_none() {
        let have = s.card.get("paths").and_then(Value::as_object).into_iter().flat_map(|p| p.keys());
        return Err(anyhow!("{who}: set {} has no path {} ({})", set.repr(), path.repr(), sorted(have)));
    }
    Ok((set.into(), path.into()))
}

/// The objects of a collection and of those in it, each once.
fn objects_in<'a>(sc: &'a Scene, collection: &str) -> BTreeSet<&'a str> {
    let (mut out, mut stack) = (BTreeSet::new(), vec![collection]);
    while let Some(c) = stack.pop().and_then(|c| sc.find::<Collection>(c)) {
        out.extend(sc[c].objects.iter().map(String::as_str));
        stack.extend(sc[c].children.iter().map(String::as_str));
    }
    out
}
