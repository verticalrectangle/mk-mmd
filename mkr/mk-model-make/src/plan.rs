//! Which parts are built and in what order, and whether they fit together (`build.plan`, `build.check_refs`).

use anyhow::{Result, bail};
use mk_base::pyjson::Repr;
use mk_model_core::part::{Part, RigidBody};
use mk_model_core::spec::{Source, Spec};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use toml::Value;

/// The parts there are, and which others each one asks for things.
const NEEDS: &[(&str, &[&str])] = &[
    ("bangles", &["body"]),
    ("body", &[]),
    ("bubble_skirt", &["body"]),
    ("choker", &["body", "head"]),
    ("glasses", &["body", "head"]),
    ("gown", &["body"]),
    ("hair", &["body", "head"]),
    ("hair_bow", &["body", "head", "hair"]),
    ("hangings", &["body"]),
    ("head", &["body"]),
    ("horns", &["body", "head"]),
    ("leaf", &["body", "head"]),
    ("mannequin", &[]),
    ("mannequin_hair", &["mannequin"]),
    ("mannequin_skirt", &["mannequin"]),
    ("mob_cap", &["body", "head"]),
    ("outfit", &["body"]),
    ("pants", &["body"]),
    ("shirt", &["body"]),
    ("skirt", &["body"]),
    ("smock", &["body"]),
    ("sneakers", &["body"]),
    ("socks", &["body"]),
    ("sweater", &["body"]),
    ("tail", &["body"]),
    ("zori", &["body"]),
];

/// The spec's own part files: `parts/` beside it. A file there comes before the one of its name in the binary.
pub fn folder(spec: &Spec) -> Option<PathBuf> {
    match spec.files.last()? {
        Source::File(p) => Some(p.parent()?.join("parts")).filter(|p| p.is_dir()),
        Source::Base { .. } => None,
    }
}

/// What `[model.needs]` says a part needs, or what the part's maker says; the body, for a part of the spec's own.
pub fn needs(name: &str, spec: &Spec) -> Result<Vec<String>> {
    if let Some(Value::Array(given)) = spec.table("model.needs").get(name) {
        return Ok(given.iter().filter_map(Value::as_str).map(Into::into).collect());
    }
    match NEEDS.iter().find(|n| n.0 == name) {
        Some((_, n)) => Ok(n.iter().map(|n| n.to_string()).collect()),
        None if folder(spec).is_some_and(|f| f.join(name).with_extension("shape").exists()) => Ok(vec!["body".into()]),
        None => bail!("no part builder '{name}'; there are {}", NEEDS.iter().map(|n| n.0).collect::<Vec<_>>().join(", ")),
    }
}

/// The parts to build, in the spec's order: all of `parts`, or those of `only` and what they need of them.
pub fn plan(spec: &Spec, parts: &[String], only: &[String]) -> Result<Vec<String>> {
    if only.is_empty() {
        for p in parts {
            needs(p, spec)?;
        }
        return Ok(parts.to_vec());
    }
    let unknown: Vec<String> = only.iter().filter(|o| !parts.contains(o)).cloned().collect();
    if !unknown.is_empty() {
        bail!("--only {}: not in [model] parts {}", unknown.repr(), parts.repr());
    }
    let (mut want, mut todo) = (HashSet::new(), only.to_vec());
    while let Some(p) = todo.pop() {
        if !want.contains(&p) {
            todo.extend(needs(&p, spec)?.into_iter().filter(|n| parts.contains(n)));
            want.insert(p);
        }
    }
    Ok(parts.iter().filter(|p| want.contains(*p)).cloned().collect())
}

/// Whether the parts' names agree with each other: an error for a name two of them give or one that nobody gives; what else
/// is odd is said.
pub fn check(parts: &[Part]) -> Result<Vec<String>> {
    let (mut errors, mut said) = (Vec::new(), Vec::new());
    fn whose<'a>(what: &str, names: impl Iterator<Item = (&'a str, &'a str)>, errors: &mut Vec<String>) -> HashMap<&'a str, &'a str> {
        let mut out = HashMap::new();
        for (part, name) in names {
            if let Some(other) = out.insert(name, part) {
                errors.push(format!("{what} '{name}' defined by both '{other}' and '{part}'"));
            }
        }
        out
    }
    let bones = whose("bone", parts.iter().flat_map(|p| p.bones.iter().map(|b| (p.name.as_str(), b.name.as_str()))), &mut errors);
    let mats = whose("material", parts.iter().flat_map(|p| p.materials.iter().map(|m| (p.name.as_str(), m.name.as_str()))), &mut errors);
    let of_bodies = |b: &'_ [RigidBody]| b.iter().map(|b| b.name.clone()).collect::<Vec<_>>();
    let mut bodies: HashMap<String, &str> = HashMap::new();
    for p in parts {
        for name in of_bodies(&p.bodies) {
            if let Some(other) = bodies.insert(name.clone(), &p.name) {
                errors.push(format!("rigid body '{name}' defined by both '{other}' and '{}'", p.name));
            }
        }
    }
    let morphs: HashSet<&str> = parts.iter().flat_map(|p| &p.morphs).map(|m| m.name.as_str()).collect();
    let mut joints = HashSet::new();
    for p in parts {
        let at = &p.name;
        for b in &p.bones {
            if b.parent.is_empty() {
                if b.name != "全ての親" {
                    said.push(format!("{at}: bone '{}' has no parent", b.name));
                }
            } else if !bones.contains_key(b.parent.as_str()) {
                errors.push(format!("{at}: bone '{}' has unknown parent '{}'", b.name, b.parent));
            }
            if !b.tail_bone.is_empty() && !bones.contains_key(b.tail_bone.as_str()) {
                errors.push(format!("{at}: bone '{}' tail_bone '{}' is not a bone", b.name, b.tail_bone));
            }
            if let Some(g) = b.grant.as_ref().filter(|g| !bones.contains_key(g.parent.as_str())) {
                errors.push(format!("{at}: bone '{}' grant parent '{}' is not a bone", b.name, g.parent));
            }
            for name in b.ik.iter().flat_map(|k| [&k.target].into_iter().chain(k.chain.iter().map(|l| &l.bone))) {
                if !bones.contains_key(name.as_str()) {
                    errors.push(format!("{at}: IK of '{}' refers to unknown bone '{name}'", b.name));
                }
            }
        }
        for m in &p.meshes {
            for (b, _) in m.weights.iter().filter(|w| !bones.contains_key(w.0.as_str())) {
                errors.push(format!("{at}/{}: weights for unknown bone '{b}'", m.name));
            }
            for name in m.mats.iter().filter(|n| !mats.contains_key(n.as_str())) {
                errors.push(format!("{at}/{}: unknown material '{name}'", m.name));
            }
            for (k, _) in m.morphs.iter().filter(|k| !morphs.contains(k.0.as_str())) {
                said.push(format!("{at}/{}: morph '{k}' is not declared in any part's `morphs` (it will go to the 'other' panel)", m.name));
            }
        }
        for b in p.bodies.iter().filter(|b| !b.bone.is_empty() && !bones.contains_key(b.bone.as_str())) {
            errors.push(format!("{at}: rigid body '{}' is attached to unknown bone '{}'", b.name, b.bone));
        }
        for j in &p.joints {
            for name in [&j.a, &j.b].into_iter().filter(|n| !bodies.contains_key(*n)) {
                errors.push(format!("{at}: joint '{}' refers to unknown rigid body '{name}'", j.name));
            }
            if !joints.insert(&j.name) {
                errors.push(format!("{at}: duplicate joint name '{}'", j.name));
            }
        }
    }
    if errors.is_empty() {
        return Ok(said);
    }
    const MOST: usize = 30;
    let more = if errors.len() > MOST { format!("\n  ... and {} more", errors.len() - MOST) } else { String::new() };
    errors.truncate(MOST);
    bail!("model check failed:\n  {}{more}", errors.join("\n  "))
}
