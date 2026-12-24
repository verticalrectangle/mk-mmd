//! Collider specs (docs/design.md: Colliders) made the solvers' items: what `[colliders]`, a prop's card and `[sim]` name,
//! each in the frame of the bone or object it rides on. An object's scale and bounds are read where the scene stands.
//! Within 1e-6 of the Python (`scene_shapes: resolve_collider`).

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};
use mk_base::bonemap;
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix4, Vector3};
use mk_scene::{Object, ObjectId, Scene, Val};
use mkr_solve::geom::{Item, Solid, Source};
use serde_json::Value;

use crate::rig::{BoneMap, bone, pmx_name, resolve_bone, rest};

/// An armature object by its name, or by a part of its own or its model's name; with no name, the scene's only one (of a
/// model, when there are others).
pub fn find_armature(sc: &Scene, name: &str) -> Result<ObjectId> {
    let mut arms: Vec<ObjectId> = sc.ids::<Object>().into_iter().filter(|&o| sc[o].kind == "ARMATURE").collect();
    arms.sort_by(|&a, &b| sc[a].name.cmp(&sc[b].name));
    let names = |of: &[ObjectId]| of.iter().map(|&a| sc[a].name.as_str()).collect::<Vec<_>>().repr();
    if !name.is_empty() {
        if let Some(&a) = arms.iter().find(|&&a| sc[a].name == name) {
            return Ok(a);
        }
        let low = name.to_lowercase();
        let has = |o: ObjectId| sc[o].name.to_lowercase().contains(&low);
        let hits: Vec<ObjectId> = arms.iter().copied().filter(|&a| has(a) || sc.parent(a).is_some_and(has)).collect();
        return match hits[..] {
            [one] => Ok(one),
            _ => Err(anyhow!("armature {}: {} matches among {}", name.repr(), hits.len(), names(&arms))),
        };
    }
    let mut own: Vec<ObjectId> = arms.iter().copied().filter(|&a| is_model(sc, a)).collect();
    if own.is_empty() {
        own = arms;
    }
    match own[..] {
        [one] => Ok(one),
        _ => Err(anyhow!("{} armatures in the scene, name one: {}", own.len(), names(&own))),
    }
}

/// Whether an armature is an MMD model's: one of its first bones has a PMX name.
pub fn is_model(sc: &Scene, arm: ObjectId) -> bool {
    sc[arm].pose.as_ref().is_some_and(|p| p.bones.iter().take(20).any(|b| !pmx_name(b).is_empty()))
}

/// Resolves collider specs, the armatures' bone maps kept from one to the next.
#[derive(Default)]
pub struct Resolver {
    maps: HashMap<ObjectId, BoneMap>,
}

const FINGER_RADIUS: [(&str, f64); 6] =
    [("thumb", 0.010), ("index", 0.009), ("middle", 0.009), ("ring", 0.0085), ("little", 0.008), ("palm", 0.016)];

fn number(spec: &Value, key: &str, default: f64) -> Result<f64> {
    match &spec[key] {
        Value::Null => Ok(default),
        v => v.as_f64().ok_or_else(|| anyhow!("collider {key} = {}: a number is needed", v.repr())),
    }
}

fn need(spec: &Value, key: &str) -> Result<f64> {
    spec[key].as_f64().ok_or_else(|| anyhow!("{}", key.repr()))
}

fn point(spec: &Value, key: &str) -> Result<Option<[f64; 3]>> {
    let Some(v) = spec.get(key) else { return Ok(None) };
    let p: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(Value::as_f64).collect());
    match p.as_deref() {
        Some(&[x, y, z]) => Ok(Some([x, y, z])),
        _ => bail!("collider {key} = {}: a point [x, y, z] is needed", v.repr()),
    }
}

fn need_point(spec: &Value, key: &str) -> Result<[f64; 3]> {
    point(spec, key)?.ok_or_else(|| anyhow!("{}", key.repr()))
}

/// A placement without a turn.
fn at(c: [f64; 3]) -> [[f64; 4]; 4] {
    [[1.0, 0.0, 0.0, c[0]], [0.0, 1.0, 0.0, c[1]], [0.0, 0.0, 1.0, c[2]], [0.0, 0.0, 0.0, 1.0]]
}

fn vector(p: [f64; 3]) -> Vector3 {
    Vector3::from(p)
}

fn inverse(m: Matrix4) -> Result<Matrix4> {
    m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

impl Resolver {
    pub fn new() -> Resolver {
        Resolver::default()
    }

    fn map(&mut self, sc: &Scene, arm: ObjectId) -> &BoneMap {
        self.maps.entry(arm).or_insert_with(|| BoneMap::read(sc, arm))
    }

    /// One spec as items. `arm`: the armature of a spec that names none ("" the scene's only one).
    pub fn resolve(&mut self, sc: &mut Scene, spec: &Value, arm: &str) -> Result<Vec<Item>> {
        let mut items = self.items(sc, spec, arm)?;
        if let Some(f) = spec["families"].as_array().filter(|f| !f.is_empty()) {
            let families: Vec<String> = f.iter().filter_map(Value::as_str).map(str::to_owned).collect();
            items.iter_mut().for_each(|it| it.families = Some(families.clone()));
        }
        Ok(items)
    }

    fn items(&mut self, sc: &mut Scene, spec: &Value, arm: &str) -> Result<Vec<Item>> {
        let kind = spec["type"].as_str().ok_or_else(|| anyhow!("'type'"))?;
        let text = |key: &str| spec[key].as_str().filter(|s| !s.is_empty());
        let arm = text("armature").unwrap_or(arm);
        let tag = text("tag").or(text("object")).or(text("bone")).unwrap_or(kind);
        let rnd = number(spec, "rnd", 0.0)?;
        let world: Source = ("world".into(), String::new(), String::new());
        let item = |source: &Source, tag: &str, solid: Solid| Item { source: source.clone(), tag: tag.to_owned(), model: None, families: None, solid };
        if kind == "floor" {
            return Ok(vec![item(&world, "floor", Solid::Floor { z: number(spec, "z", 0.0)? })]);
        }
        if kind == "prop" {
            // Every collider of a prop's card, kept on its root when the scene was saved.
            let name = spec["prop"].as_str().unwrap_or("");
            let Some(Val::Str(kept)) = sc.find::<Object>(name).and_then(|r| sc[r].custom.0.get("mk_colliders")) else {
                bail!("collider spec {}: no prop {} with stored colliders (rebuild)", spec.repr(), spec["prop"].repr());
            };
            let specs: Vec<Value> = serde_json::from_str(kept)?;
            let mut out = Vec::new();
            for s in &specs {
                out.extend(self.resolve(sc, s, arm)?);
            }
            return Ok(out);
        }
        if let Some(name) = spec.get("object") {
            let name = name.as_str().unwrap_or("");
            let ob = sc.get::<Object>(name)?;
            return on_object(sc, spec, ob, kind, rnd, |solid| item(&("object".into(), String::new(), name.to_owned()), tag, solid));
        }
        if kind == "cylinder" && spec.get("center").is_some() {
            let solid = Solid::Cylinder { M: at(need_point(spec, "center")?), R: need(spec, "R")?, hh: need(spec, "half_h")?, rnd };
            return Ok(vec![item(&world, tag, solid)]);
        }
        if !matches!(kind, "capsule" | "fingers") {
            bail!("collider spec {}: give an object, a world center, bone+to, bone+a+b, fingers or floor", spec.repr());
        }
        let arm = find_armature(sc, arm)?;
        let own = sc[arm].name.clone();
        let mw = sc.world(arm)?;
        let rides = |b: &str| -> Source { ("bone".into(), own.clone(), b.to_owned()) };
        let mut pairs: Vec<(String, String, f64)> = Vec::new();
        let named = |key: &str| spec[key].as_str().ok_or_else(|| anyhow!("{}", key.repr()));
        if kind == "capsule" {
            let b0 = resolve_bone(sc, arm, self.map(sc, arm), named("bone")?)?;
            if let Some(a) = point(spec, "a")? {
                // A segment of the model's rest space riding on a bone.
                let inv = inverse(mw * rest(sc, arm, &b0)?)?;
                let [a, b] = [a, need_point(spec, "b")?].map(|p| (inv * (mw * vector(p))).to_f64());
                return Ok(vec![item(&rides(&b0), tag, Solid::Capsule { a, b, R: need(spec, "R")? })]);
            }
            let b1 = resolve_bone(sc, arm, self.map(sc, arm), named("to")?)?;
            pairs.push((b0, b1, need(spec, "R")?));
        } else {
            // Every finger segment, and the palm: the wrist to the fingers' bases.
            let radius = |k: &str| {
                let own = FINGER_RADIUS.iter().find(|r| r.0 == k).map_or(0.0, |r| r.1);
                number(&spec["radius"], k, own)
            };
            let sides: Vec<&str> = match spec.get("sides") {
                Some(s) => s.as_array().into_iter().flatten().filter_map(Value::as_str).collect(),
                None => vec!["L", "R"],
            };
            let map = self.map(sc, arm);
            for side in sides {
                for (finger, stems) in bonemap::FINGERS {
                    let names: Vec<&str> = stems.iter().filter_map(|s| map.get(&format!("{s}.{side}"))).collect();
                    let r = radius(finger)?;
                    pairs.extend(names.windows(2).map(|w| (w[0].to_owned(), w[1].to_owned(), r)));
                }
                let Some(wrist) = map.get(&format!("wrist.{side}")) else { continue };
                for base in ["index1", "middle1", "little1"] {
                    if let Some(b) = map.get(&format!("{base}.{side}")) {
                        pairs.push((wrist.to_owned(), b.to_owned(), radius("palm")?));
                    }
                }
            }
        }
        let tag = spec["tag"].as_str().unwrap_or("hand");
        pairs.iter().map(|(b0, b1, r)| {
            let inv = inverse(mw * rest(sc, arm, b0)?)?;
            let e = inv * (mw * vector(bone(sc, arm, b1)?.head_local));
            Ok(item(&rides(b0), tag, Solid::Capsule { a: [0.0; 3], b: e.to_f64(), R: *r }))
        }).collect()
    }
}

/// A shape round an object, in its own frame, its scale in the numbers.
fn on_object(sc: &mut Scene, spec: &Value, ob: ObjectId, kind: &str, rnd: f64, item: impl Fn(Solid) -> Item) -> Result<Vec<Item>> {
    let scale = sc.world(ob)?.to_scale().to_f64();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for c in sc.bounds(ob)? {
        for k in 0..3 {
            let x = c[k] as f64 * scale[k];
            lo[k] = lo[k].min(x);
            hi[k] = hi[k].max(x);
        }
    }
    let middle: [f64; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) / 2.0);
    let half: [f64; 3] = std::array::from_fn(|k| (hi[k] - lo[k]) / 2.0);
    let solid = match kind {
        "box" => Solid::Box { M: at(middle), half, rnd },
        "cylinder" => Solid::Cylinder {
            M: at(point(spec, "center")?.unwrap_or_default()),
            R: number(spec, "R", half[0].max(half[1]))?,
            hh: number(spec, "half_h", half[2])?,
            rnd,
        },
        "capsule" => Solid::Capsule { a: need_point(spec, "a")?, b: need_point(spec, "b")?, R: need(spec, "R")? },
        "sphere" => Solid::Sphere {
            c: point(spec, "c")?.unwrap_or(middle),
            R: number(spec, "R", half[0].max(half[1]).max(half[2]))?,
        },
        "ring" => {
            // A torus about the object's own z: capsules round it.
            let n = spec["segments"].as_f64().map_or(16, |n| n as usize);
            let (r, tube) = (need(spec, "radius")? * scale[0], need(spec, "tube")? * scale[0]);
            let p = |i: usize| {
                let a = 2.0 * std::f64::consts::PI * (i % n) as f64 / n as f64;
                [r * a.cos(), r * a.sin(), 0.0]
            };
            return Ok((0..n).map(|i| item(Solid::Capsule { a: p(i), b: p(i + 1), R: tube })).collect());
        }
        _ => bail!("collider type {} on an object: box cylinder capsule sphere ring", kind.repr()),
    };
    Ok(vec![item(solid)])
}
