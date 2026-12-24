//! What other keys on a property change in a scene: the objects that move, show or shine otherwise, and the materials with
//! them ([`Moved::of`]); and the last bake's records of those made again ([`records`], [`put`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{Result, anyhow};
use mkr_rig::anim::Animation;
use mkr_rig::bakerows::clipwalk::Clip;
use mkr_rig::scene::{Generic, Owner, Scene as Doc};
use serde_json::{Map, Value};

use crate::read::list;

/// A property other keys were given: its owner's collection and name (`objects`, a prop's root) and its path.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Keyed {
    pub collection: String,
    pub name: String,
    pub path: String,
}

/// What follows such a change.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Moved {
    /// Objects whose place changes.
    pub moved: BTreeSet<String>,
    /// These, and the ones whose own properties do (whether they show, a light's strength).
    pub objects: BTreeSet<String>,
    pub materials: BTreeSet<String>,
}

const PLACE: [&str; 9] = [
    "location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "rotation_mode", "scale", "delta_location",
    "delta_rotation_euler", "delta_scale",
];

impl Moved {
    /// `Err(why)`: it reaches something whose bake is more than rows (a shape, a figure, a camera).
    pub fn of(doc: &Doc, keyed: &[Keyed]) -> std::result::Result<Moved, String> {
        let mut m = Moved::default();
        // properties, by owner and path
        let mut touched: BTreeSet<Keyed> = keyed.iter().cloned().collect();
        let mut fresh: Vec<Keyed> = keyed.to_vec();
        loop {
            for k in std::mem::take(&mut fresh) {
                match k.collection.as_str() {
                    "objects" if PLACE.contains(&k.path.as_str()) => {
                        m.moved.insert(k.name.clone());
                        m.objects.insert(k.name);
                    }
                    // a property of its own shows only through what a driver makes of it
                    "objects" if k.path.starts_with("[\"") => {}
                    "objects" => {
                        m.objects.insert(k.name);
                    }
                    "lights" => m.objects.extend(doc.objects.iter().filter(|o| o.kind == "LIGHT" && o.data.as_deref() == Some(&k.name)).map(|o| o.name.clone())),
                    "materials" => {
                        m.materials.insert(k.name);
                    }
                    c => return Err(format!("{c} {} follows it", k.name)),
                }
            }
            let before = (m.moved.len(), touched.len());
            for o in &doc.objects {
                let on = |n: Option<&str>| n.is_some_and(|n| m.moved.contains(n));
                let bones = || o.pose.iter().flat_map(|p| &p.bones).flat_map(|b| &b.constraints);
                if bones().any(|c| on(c.target.as_deref())) {
                    return Err(format!("the figure {} reaches for it", o.name));
                }
                for f in &o.modifiers {
                    let of = |k: &str| f.id(k).ok().flatten().map(|i| i.name.clone());
                    if ["object", "target", "mirror_object", "offset_object"].iter().any(|k| on(of(k).as_deref())) {
                        return Err(format!("the shape of {} follows it", o.name));
                    }
                }
                if !m.moved.contains(&o.name) && (on(o.parent.as_deref()) || o.constraints.iter().any(|c| on(c.target.as_deref()))) {
                    if o.kind == "ARMATURE" || o.kind == "CAMERA" {
                        return Err(format!("{} rides on it", o.name));
                    }
                    m.moved.insert(o.name.clone());
                    m.objects.insert(o.name.clone());
                }
            }
            for a in &doc.anim {
                for d in &a.drivers {
                    let reads = |t: &mkr_rig::scene::DriverTarget| t.id.as_ref().is_some_and(|i| {
                        m.moved.contains(&i.name) && t.data_path.is_empty()
                            || touched.iter().any(|k| k.name == i.name && t.data_path.starts_with(&k.path))
                            || m.moved.contains(&i.name) && PLACE.iter().any(|p| t.data_path.starts_with(p))
                    });
                    if d.variables.iter().flat_map(|v| &v.targets).any(reads) {
                        let k = Keyed { collection: a.owner.collection.clone(), name: a.owner.name.clone(), path: doc.fcurves[d.fcurve].data_path.clone() };
                        if touched.insert(k.clone()) {
                            fresh.push(k);
                        }
                    }
                }
            }
            if fresh.is_empty() && before == (m.moved.len(), touched.len()) {
                break;
            }
        }
        for o in doc.objects.iter().filter(|o| m.objects.contains(&o.name)) {
            if o.kind == "ARMATURE" || o.kind == "CAMERA" || o.modifiers.iter().any(|f| f.kind == "ARMATURE" || f.kind == "NODES" || f.kind == "HOOK") {
                return Err(format!("{} changes its shape as it moves", o.name));
            }
        }
        let kept_clear = |o: &&mkr_rig::scene::Object| o.custom.0.get("mk_colliders").and_then(|v| v.as_str()).is_some_and(|c| c != "[]");
        if let Some(o) = doc.objects.iter().filter(|o| m.moved.contains(&o.name)).map(|o| &**o).find(kept_clear) {
            return Err(format!("hair and cloth are kept clear of {}", o.name));
        }
        // what is out of sight stays where a frame that showed it left it: which one that was, the whole build knows
        let placed = |o: &str| touched.iter().any(|k| k.collection == "objects" && k.name == o && PLACE.contains(&k.path.as_str()));
        if let Some(o) = doc.objects.iter().find(|o| o.hide_viewport && m.moved.contains(&o.name) && !placed(&o.name)) {
            return Err(format!("{} is out of sight on the first frame", o.name));
        }
        for c in &doc.cameras {
            if c.id("dof.focus_object").ok().flatten().is_some_and(|i| m.moved.contains(&i.name)) {
                return Err("a camera's focus follows it".into());
            }
        }
        Ok(m)
    }

    /// The properties of the scene these records read: `anim`'s slots of their owners.
    pub fn slots(&self, doc: &Doc, anim: &Animation) -> Vec<usize> {
        let data: HashSet<&str> = doc.objects.iter().filter(|o| self.objects.contains(&o.name)).filter_map(|o| o.data.as_deref()).collect();
        let mine = |o: &Owner| match o.collection.as_str() {
            "objects" => self.objects.contains(&o.name),
            "materials" => self.materials.contains(&o.name),
            _ => data.contains(o.name.as_str()),
        };
        anim.slots().iter().enumerate().filter(|(_, s)| mine(&doc.anim[s.owner].owner)).map(|s| s.0).collect()
    }
}

/// The lists a bake names an object's rows in, each entry with its `name`.
const LISTS: [&[&str]; 6] = [&["nodes"], &["morphs"], &["objects"], &["blocks"], &["lit", "meshes"], &["lit", "lights"]];
/// The same as tables, by name.
const TABLES: [&[&str]; 1] = [&["lit", "objects"]];

fn at<'a>(v: &'a mut Value, way: &[&str]) -> &'a mut Value {
    way.iter().fold(v, |v, k| &mut v[*k])
}

fn named(v: &Value) -> &str {
    v["name"].as_str().unwrap_or("")
}

/// Whether an expression may read one of `objects`: it holds the name of one, or looks at more than what it names.
fn may_read(expr: &str, objects: &BTreeSet<String>) -> bool {
    let all = expr.split("objects").skip(1).any(|rest| !rest.starts_with(['[', '\'', '"']) && !rest.starts_with(".get("));
    all || expr.contains("ray_cast") || objects.iter().any(|o| expr.contains(o.as_str()))
}

/// Puts the last bake's records of what `m` holds into the bare document `part`; `Err(why)`: rows that are more than theirs.
pub fn records(last: &mut Value, part: &mut Value, m: &Moved) -> std::result::Result<(), String> {
    if let Some(b) = list(&last["by_frame"]).iter().find(|b| m.objects.contains(named(b))) {
        return Err(format!("{} is another shape on each frame", named(b)));
    }
    let exprs = last["lit"]["points"].as_object().into_iter().flatten().filter_map(|(_, p)| p["expr"].as_str());
    if let Some(e) = exprs.into_iter().find(|e| may_read(e, &m.objects)) {
        return Err(format!("a point an effect is drawn at may lie on it: {e}"));
    }
    if list(&last["looks"]["tints"]).iter().any(|t| m.objects.contains(t["object"].as_str().unwrap_or(""))) {
        return Err("a look's tint reads it".into());
    }
    for way in LISTS {
        let mine: Vec<Value> = list(at(last, way)).iter().filter(|r| m.objects.contains(named(r))).cloned().collect();
        if mine.iter().any(|r| r["armature"].is_string()) {
            return Err("it is skinned to a figure".into());
        }
        if !mine.is_empty() {
            *at(part, way) = mine.into();
        }
    }
    for (way, names) in TABLES.iter().map(|w| (*w, &m.objects)).chain([(&["lit", "materials"][..], &m.materials)]) {
        let mine: Map<String, Value> = at(last, way).as_object().into_iter().flatten().filter(|(n, _)| names.contains(*n)).map(|(n, r)| (n.clone(), r.clone())).collect();
        *at(part, way) = mine.into();
    }
    Ok(())
}

/// Every place in bake.bin a record names.
fn places(v: &Value, out: &mut BTreeSet<u64>) {
    match v {
        Value::Array(l) => l.iter().for_each(|v| places(v, out)),
        Value::Object(t) => {
            for (k, v) in t {
                match (k.as_str(), v.as_u64()) {
                    ("offset" | "clip_at" | "shown" | "values", Some(n)) => {
                        out.insert(n);
                    }
                    _ => places(v, out),
                }
            }
        }
        _ => {}
    }
}

/// Puts the records a walk made of [`records`]' into the last bake, and the walk's marks of moving rows.
pub fn put(last: &mut Value, part: &mut Value, m: &Moved) -> Result<()> {
    let mut gone = BTreeSet::new();
    for way in LISTS.into_iter().chain([&["cameras"][..]]) {
        let new: HashMap<String, Value> = list(at(part, way)).iter().map(|r| (named(r).to_owned(), r.clone())).collect();
        for r in at(last, way).as_array_mut().into_iter().flatten() {
            if let Some(n) = new.get(named(r)) {
                places(r, &mut gone);
                *r = n.clone();
            }
        }
    }
    for way in TABLES.into_iter().chain([&["lit", "materials"][..]]) {
        let new = at(part, way).take();
        for (n, r) in new.as_object().into_iter().flatten() {
            let old = &mut at(last, way)[n.as_str()];
            places(old, &mut gone);
            *old = r.clone();
        }
    }
    // the still ones that always show are not in the list: it is the nodes' order that counts
    let mut shown: BTreeMap<String, Value> = list(&last["shown"]).iter().map(|s| (named(s).to_owned(), s.clone())).collect();
    for n in &m.objects {
        shown.remove(n).iter().for_each(|s| places(s, &mut gone));
    }
    shown.extend(list(&part["shown"]).iter().map(|s| (named(s).to_owned(), s.clone())));
    last["shown"] = list(&last["nodes"]).iter().filter_map(|n| shown.get(named(n)).cloned()).collect();
    let marks = last["per_frame"].as_array_mut().ok_or_else(|| anyhow!("a bake without per_frame"))?;
    crate::short::strike(marks, &gone);
    marks.extend(part["per_frame"].as_array_mut().into_iter().flatten().map(Value::take));
    Ok(())
}

/// The objects of a walked document that show on no frame, where a whole bake would leave their records out.
pub fn never(part: &Value) -> Option<String> {
    let on = |r: &&Value| r["shows"].as_array().is_some_and(Vec::is_empty);
    list(&part["objects"]).iter().find(on).map(|r| named(r).to_owned())
}

/// What a search of some things alone, or of some frames alone, found, into the last one: `nearer`, only where it is nearer.
/// The cameras whose near end is another now.
pub fn merge(old: &mut Clip, new: Clip, nearer: bool) -> Result<BTreeSet<String>> {
    let mut changed = BTreeSet::new();
    let mut at = |n: usize| old.names.iter().position(|o| *o == new.names[n]).unwrap_or_else(|| {
        old.names.push(new.names[n].clone());
        old.names.len() - 1
    });
    for (f, seen) in &new.run.frames {
        let (Some(all), Ok(row)) = (old.live.get(f), old.run.frames.binary_search_by_key(f, |r| r.0)) else {
            return Err(anyhow!("frame {f} was not searched by the last bake"));
        };
        for (l, s) in new.live[f].iter().zip(seen) {
            let i = all.iter().position(|a| a == l).ok_or_else(|| anyhow!("camera '{}' was not live on frame {f} in the last bake", l.camera))?;
            let was = &mut old.run.frames[row].1[i];
            if nearer && s.depth.unwrap_or(f64::INFINITY) >= was.depth.unwrap_or(f64::INFINITY) {
                continue;
            }
            *was = *s;
            was.who = s.who.map(&mut at);
            let keys = match old.run.keys.iter_mut().find(|k| k.0 == l.camera) {
                Some(k) => &mut k.1,
                None => {
                    old.run.keys.push((l.camera.clone(), Vec::new()));
                    &mut old.run.keys.last_mut().expect("just pushed").1
                }
            };
            match (keys.binary_search_by_key(f, |k| k.0), s.near) {
                (Ok(k), Some(n)) if keys[k].1.to_bits() == n.to_bits() => continue,
                (Ok(k), Some(n)) => keys[k].1 = n,
                (Ok(k), None) => drop(keys.remove(k)),
                (Err(k), Some(n)) => keys.insert(k, (*f, n)),
                (Err(_), None) => continue,
            }
            if let Some(d) = new.data.get(&l.camera) {
                old.data.insert(l.camera.clone(), d.clone());
            }
            changed.insert(l.camera.clone());
        }
    }
    Ok(changed)
}

/// Where the last search's nearest thing was one of `m`: these frames of these cameras are searched whole.
pub fn lost(old: &Clip, m: &Moved) -> HashSet<(i64, String)> {
    let mine: HashSet<usize> = old.names.iter().enumerate().filter(|(_, n)| m.objects.contains(*n)).map(|n| n.0).collect();
    let rows = old.run.frames.iter().flat_map(|(f, row)| row.iter().zip(old.live.get(f).into_iter().flatten()).map(move |(s, l)| (*f, s, l)));
    rows.filter(|(_, s, _)| s.who.is_some_and(|w| mine.contains(&w))).map(|(f, _, l)| (f, l.camera.clone())).collect()
}

/// The document's `shows` of no use here; kept for what names an object that never showed.
pub fn unknown(doc: &Doc, last: &Value, m: &Moved, shows: &[bool]) -> Option<String> {
    let there: HashSet<&str> = list(&last["objects"]).iter().chain(list(&last["lit"]["lights"])).map(named).collect();
    let drawn = |k: &str| ["MESH", "CURVE", "LIGHT"].contains(&k);
    let mine = doc.objects.iter().zip(shows).filter(|(o, s)| **s && m.objects.contains(&o.name) && drawn(&o.kind));
    mine.map(|x| x.0.name.clone()).find(|n| !there.contains(n.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_reads_what_it_names_and_what_it_does_not() {
        let mug = BTreeSet::from(["mug".to_owned(), "mug_tea".to_owned()]);
        let reads = |e: &str| may_read(e, &mug);
        assert!(!reads("bpy.data.objects['page'].matrix_world @ Vector((0, 0, 1))"));
        assert!(reads("bpy.data.objects['mug_tea'].location"));
        assert!(reads("max((o.location for o in bpy.data.objects), key=len)"));
        assert!(reads("scene.ray_cast(depsgraph, arm('her').location, (0, 0, -1))[1]"));
    }
}
