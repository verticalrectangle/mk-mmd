//! The `MK_rig` extension: what VRM cannot hold, in glTF's axes with nodes by number.

use super::material::Mats;
use super::{Chain, Posed, f64s, list, quat, r6, vec};
use crate::glb::{Bin, gl};
use crate::pmx_take::{to_model, turn_of};
use anyhow::{Context, Result, anyhow};
use glam::{DMat3, DQuat, DVec3};
use mk_base::npz::{Array, Data, read_npz};
use mk_base::pyjson;
use mk_model::pmx::{self, Item, Offsets, Tail};
use mk_model_core::layers::{Cloth, Driver, Fold, Layers, Measured};
use mk_model_core::pose::Rigid;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub(super) fn rig(
    p: &Posed, target_of: &[Option<usize>], chains: &[Chain], grants: Vec<Value>, mats: &Mats, layers: &Layers, bin: &mut Bin,
    warn: &mut Vec<String>,
) -> Result<Value> {
    let m = p.pmx;
    let rest: Vec<Value> = p
        .turns
        .iter()
        .map(|(&b, turn)| {
            let up = p.turn(p.m.rig.parents[b]);
            json!({"node": b, "rotation": quat(up * turn.transpose() * up.transpose())})
        })
        .collect();
    let limit = |l: &([f32; 3], [f32; 3])| json!([list(f64s(l.0)), list(f64s(l.1))]);
    let ik: Vec<Value> = m
        .bones
        .iter()
        .enumerate()
        .filter_map(|(b, bone)| Some((b, bone.ik.as_ref()?)))
        .map(|(b, ik)| {
            let links: Vec<Value> = ik.links.iter().map(|l| json!({"node": l.bone, "limit": l.limit.as_ref().map(limit)})).collect();
            json!({"node": b, "target": ik.target, "loops": ik.loops, "angle": r6(ik.angle.into()), "links": links})
        })
        .collect();
    let item = |i: &Item| match i {
        Item::Bone(b) => json!(["bone", b]),
        Item::Morph(i) => json!(["morph", m.morphs[*i as usize].name]),
    };
    let frames: Vec<Value> = m
        .frames
        .iter()
        .map(|f| json!({"jp": f.name, "en": f.name_en, "special": f.special, "items": f.items.iter().map(item).collect::<Vec<_>>()}))
        .collect();
    let node = |name: &str, at: &str| {
        // of two bones of a name the later one
        p.m.bones.iter().rposition(|b| b == name).ok_or_else(|| anyhow!("{at}: no bone '{name}' in the model"))
    };
    let mut folds = Vec::with_capacity(layers.folds.len());
    for f in &layers.folds {
        let d = &f.driver;
        let at = format!("fold {}", f.morph);
        let (bone, on) = (node(&d.bone, &at)?, node(&d.on, &at)?);
        let (kind, toward) = match d.kind {
            Measured::Angle => ("angle", "dir"),
            Measured::Twist => ("twist", "axis"),
        };
        let mut e = json!({"morph": f.morph, "piece": f.piece, "driver": {"kind": kind, "bone": bone, "ref": on, "from": d.from, "to": d.to}});
        e["driver"][toward] = vec(p.at[on].turn * d.toward);
        match m.morphs.iter().rposition(|m| m.name == f.morph).and_then(|i| target_of[i]) {
            Some(t) => e["target"] = t.into(),
            None => warn.push(format!("fold {}: no such vertex morph", f.morph)),
        }
        folds.push(e);
    }
    let cloth = layers
        .cloth
        .iter()
        .map(|c| {
            let nodes = c.bones.iter().map(|b| node(b, &format!("cloth {}", c.name))).collect::<Result<Vec<_>>>()?;
            Ok(cloth(c, nodes, p, bin))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "schema": 1, "unit": p.unit, "source": {"jp": m.name, "en": m.name_en, "comment": m.comment, "comment_en": m.comment_en},
        "rest": {"pose": "tpose", "pmx_rest": rest}, "bones": (0..m.bones.len()).map(|b| bone(p, b)).collect::<Vec<_>>(), "ik": ik,
        "grants": grants, "morphs": m.morphs.iter().zip(target_of).map(|(s, t)| morph(p, s, *t)).collect::<Vec<_>>(),
        "materials": mats.kept, "physics": physics(p), "chains": tied(p, chains), "folds": folds, "cloth": cloth, "frames": frames,
    }))
}

fn bone(p: &Posed, b: usize) -> Value {
    let bone = &p.pmx.bones[b];
    let turned = |v: [f32; 3]| vec(p.at[b].turn * to_model(v));
    let mut e = json!({
        "node": b, "jp": bone.name, "en": bone.name_en, "layer": bone.layer,
        "flags": {
            "rotatable": bone.rotatable, "movable": bone.movable, "visible": bone.visible, "controllable": bone.controllable,
            "after_physics": bone.after_physics,
        },
    });
    match bone.tail {
        Tail::Bone(t) if p.bone(t).is_some() => e["tail_node"] = t.into(),
        _ => e["tail"] = vec(p.tails[b] - p.heads[b]),
    }
    if let Some(a) = bone.fixed_axis {
        e["fixed_axis"] = turned(a);
    }
    if let Some((x, z)) = bone.local_axes {
        e["local_x"] = turned(x);
        e["local_z"] = turned(z);
    }
    e
}

/// The rotation of a PMX bone morph in model space: PMX's left-handed axes swap y and z.
fn pmx_turn(q: [f32; 4]) -> DMat3 {
    let [x, y, z, w] = f64s(q);
    let r = DMat3::from_quat(DQuat::from_xyzw(x, y, z, w).normalize());
    let swap = DMat3::from_cols(DVec3::X, DVec3::Z, DVec3::Y);
    swap * r * swap
}

fn morph(p: &Posed, s: &pmx::Morph, target: Option<usize>) -> Value {
    let mut e = json!({"jp": s.name, "en": s.name_en, "panel": s.panel, "kind": s.offsets.kind()});
    if let Some(t) = target {
        e["target"] = t.into();
        return e;
    }
    let offsets: Vec<Value> = match &s.offsets {
        // a vertex morph that moves nothing
        Offsets::Vertex(_) => Vec::new(),
        Offsets::Group(o) | Offsets::Flip(o) => o.iter().map(|(i, r)| json!([i, r6((*r).into())])).collect(),
        Offsets::Bone(o) => {
            o.iter().map(|&(b, t, q)| json!({"node": b, "move": vec(to_model(t) * p.unit), "turn": quat(pmx_turn(q))})).collect()
        }
        Offsets::Material(o) => o
            .iter()
            .map(|o| {
                json!([
                    o.index, o.add as u8, list(f64s(o.diffuse)), list(f64s(o.specular)), r6(o.shininess.into()), list(f64s(o.ambient)),
                    list(f64s(o.edge_color)), r6(o.edge_size.into()), list(f64s(o.texture)), list(f64s(o.sphere)), list(f64s(o.toon)),
                ])
            })
            .collect(),
        Offsets::Uv(_, o) => o.iter().map(|&(v, d)| json!([v, list(f64s(d))])).collect(),
        Offsets::Impulse(o) => {
            o.iter().map(|o| json!([o.body, o.local as u8, list(f64s(o.velocity)), list(f64s(o.torque))])).collect()
        }
    };
    e["offsets"] = offsets.into();
    e
}

fn physics(p: &Posed) -> Value {
    let metres = |v: [f32; 3]| list(f64s(v).map(|v| v * p.unit));
    let bodies: Vec<Value> = p
        .pmx
        .bodies
        .iter()
        .map(|b| {
            let on = p.bone(b.bone);
            json!({
                "jp": b.name, "en": b.name_en, "node": on, "shape": (["sphere", "box", "capsule"][usize::from(b.shape)]),
                "size": metres(b.size), "center": vec(p.place(on, b.pos)), "rotation": quat(p.turn(on) * turn_of(b.rot)),
                "group": b.group, "mask": b.mask, "mass": r6(b.mass.into()),
                "damping": list(f64s([b.linear_damping, b.angular_damping])), "restitution": r6(b.restitution.into()),
                "friction": r6(b.friction.into()), "mode": (["bone", "physics", "physics_bone"][usize::from(b.mode)]),
            })
        })
        .collect();
    let joints: Vec<Value> = p
        .pmx
        .joints
        .iter()
        .map(|j| {
            let on = body_bone(p, j.body_a);
            json!({
                "jp": j.name, "en": j.name_en, "kind": j.kind, "bodies": [j.body_a, j.body_b], "center": vec(p.place(on, j.pos)),
                "rotation": quat(p.turn(on) * turn_of(j.rot)), "move": [metres(j.move_lo), metres(j.move_hi)],
                "turn": [list(f64s(j.rot_lo)), list(f64s(j.rot_hi))], "spring_move": list(f64s(j.spring_move)),
                "spring_turn": list(f64s(j.spring_rot)),
            })
        })
        .collect();
    json!({"bodies": bodies, "joints": joints})
}

fn body_bone(p: &Posed, body: i32) -> Option<usize> {
    p.bone(p.pmx.bodies.get(usize::try_from(body).ok()?)?.bone)
}

/// The chains, each with the ones that joints between their bodies tie it to sideways: a sheet.
fn tied(p: &Posed, chains: &[Chain]) -> Vec<Value> {
    let of: HashMap<usize, usize> = chains.iter().enumerate().flat_map(|(k, c)| c.bones.iter().map(move |b| (*b, k))).collect();
    let mut ties: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for j in &p.pmx.joints {
        let [a, b] = [j.body_a, j.body_b].map(|b| body_bone(p, b).and_then(|b| of.get(&b).copied()));
        if let (Some(a), Some(b)) = (a, b)
            && a != b
        {
            ties.entry(a).or_default().insert(b);
            ties.entry(b).or_default().insert(a);
        }
    }
    let chain = |(k, c): (usize, &Chain)| {
        let mut e = json!({"spring": k, "family": c.family, "nodes": c.bones});
        if let Some(t) = ties.get(&k) {
            e["ties"] = json!(t);
        }
        e
    };
    chains.iter().enumerate().map(chain).collect()
}

/// Points carried by dense weights, a column a bone; one that hangs on nothing stays.
fn skinned(points: &[DVec3], weights: &[f32], bones: &[Rigid]) -> Vec<[f32; 3]> {
    let row = |(p, w): (&DVec3, &[f32])| {
        let sum: f64 = w.iter().map(|w| f64::from(*w)).sum();
        let at = if sum > 0.0 {
            let on = w.iter().zip(bones).filter(|(w, _)| **w != 0.0);
            on.map(|(w, b)| f64::from(*w) / sum.max(1e-12) * (b.turn * *p + b.shift)).sum()
        } else {
            *p
        };
        gl(at).as_vec3().to_array()
    };
    points.iter().zip(weights.chunks_exact(bones.len().max(1))).map(row).collect()
}

fn cloth(c: &Cloth, nodes: Vec<usize>, p: &Posed, bin: &mut Bin) -> Value {
    let bones: Vec<Rigid> = nodes.iter().map(|&b| p.at[b]).collect();
    let mut arrays = Map::new();
    let mut put = |name: &str, bytes: &[u8], dtype: &str, shape: &[usize]| {
        let columns = shape.get(1).copied().unwrap_or(1);
        arrays.insert(name.into(), json!({"bufferView": bin.view(bytes, None), "dtype": dtype, "shape": shape, "columns": columns}));
    };
    let (n, k, nb) = (c.sim.len(), c.collide.len(), nodes.len());
    use bytemuck::cast_slice as raw;
    put("sim", raw(&skinned(&c.sim, &c.sim_weights, &bones)), "float32", &[n, 3]);
    put("collide", raw(&skinned(&c.collide, &c.collide_weights, &bones)), "float32", &[k, 3]);
    put("sim_faces", raw(&c.sim_faces), "int32", &[c.sim_faces.len(), 4]);
    put("pins", raw(&c.pins), "float32", &[n]);
    put("holds", raw(&c.holds), "float32", &[n]);
    put("collides", &c.collides, "uint8", &[n]);
    put("sim_weights", raw(&c.sim_weights), "float32", &[n, nb]);
    put("collide_faces", raw(&c.collide_faces), "int32", &[c.collide_faces.len(), 3]);
    put("collide_weights", raw(&c.collide_weights), "float32", &[k, nb]);
    let material = |name: &String| p.pmx.materials.iter().position(|m| m.name == *name);
    json!({
        "name": c.name, "materials": c.materials.iter().map(material).collect::<Vec<_>>(), "nodes": nodes, "settings": c.settings,
        "arrays": arrays,
    })
}

// ------------------------------------------------------------------------------------------------ from a rig.json
fn text(v: &Value, key: &str) -> Result<String> {
    v[key].as_str().map(str::to_owned).with_context(|| format!("no {key}"))
}

fn fold(f: &Value, jp: &dyn Fn(&str) -> String) -> Result<Fold> {
    let d = &f["driver"];
    let (kind, toward) = match d["kind"].as_str() {
        Some("angle") => (Measured::Angle, "dir"),
        Some("twist") => (Measured::Twist, "axis"),
        _ => return Err(anyhow!("a driver is an angle or a twist")),
    };
    let number = |v: &Value| v.as_f64().context("a number is missing in its driver");
    let toward = &d[toward];
    Ok(Fold {
        morph: text(f, "morph")?,
        piece: f["piece"].as_str().map(str::to_owned),
        driver: Driver {
            kind,
            bone: jp(&text(d, "bone")?),
            on: jp(&text(d, "ref")?),
            toward: DVec3::new(number(&toward[0])?, number(&toward[1])?, number(&toward[2])?),
            from: number(&d["from"])?,
            to: number(&d["to"])?,
        },
    })
}

fn copy(c: &Value, arrays: &BTreeMap<String, Array>, jp: &dyn Fn(&str) -> String) -> Result<Cloth> {
    let name = text(c, "name")?;
    let array = |k: &str| arrays.get(&format!("{name}.{k}")).with_context(|| format!("no {k} in its arrays"));
    let points = |k: &str| Ok::<_, anyhow::Error>(array(k)?.rows::<3>()?.into_iter().map(DVec3::from).collect());
    let floats = |k: &str| match &array(k)?.data {
        Data::F32(v) => Ok(v.clone()),
        Data::F64(v) => Ok(v.iter().map(|v| *v as f32).collect()),
        _ => Err(anyhow!("{k}: not numbers")),
    };
    let whole = |k: &str| Ok::<_, anyhow::Error>(array(k)?.i64()?.into_iter().map(|v| v as i32).collect::<Vec<_>>());
    let names = |k: &str| c[k].as_array().into_iter().flatten().filter_map(Value::as_str);
    Ok(Cloth {
        materials: names("materials").map(str::to_owned).collect(),
        bones: names("bones").map(jp).collect(),
        sim: points("sim")?,
        collide: points("collide")?,
        sim_faces: whole("sim_faces")?.as_chunks().0.to_vec(),
        pins: floats("pins")?,
        holds: floats("holds")?,
        collides: array("collides")?.i64()?.into_iter().map(|v| v as u8).collect(),
        sim_weights: floats("sim_weights")?,
        collide_faces: whole("collide_faces")?.as_chunks().0.to_vec(),
        collide_weights: floats("collide_weights")?,
        settings: c["settings"].as_object().cloned().unwrap_or_default(),
        name,
    })
}

/// The layers as rig.json has them, bones by their PMX names: `folds` and `cloth`, and each cloth's arrays, which go into a file
/// beside it.
pub fn rig_entries(l: &Layers) -> (Vec<(String, Vec<Value>)>, Vec<Vec<(String, Array)>>) {
    let fold = |f: &Fold| {
        let (kind, toward) = match f.driver.kind {
            Measured::Angle => ("angle", "dir"),
            Measured::Twist => ("twist", "axis"),
        };
        let d = &f.driver;
        let mut out = json!({"morph": f.morph});
        if let Some(p) = &f.piece {
            out["piece"] = json!(p);
        }
        out["driver"] = json!({"kind": kind, "bone": d.bone, "ref": d.on, toward: d.toward.to_array(), "from": d.from, "to": d.to});
        out
    };
    let cloth = |c: &Cloth| json!({"name": c.name, "materials": c.materials, "bones": c.bones, "settings": c.settings});
    let arrays = |c: &Cloth| {
        let (sim, skin, bones) = (c.sim.len(), c.collide.len(), c.bones.len());
        let places = |v: &[DVec3]| Array::new([v.len(), 3], v.iter().flat_map(|v| v.to_array()).collect::<Vec<f64>>());
        let all = [
            ("sim", places(&c.sim)),
            ("collide", places(&c.collide)),
            ("sim_faces", Array::new([c.sim_faces.len(), 4], c.sim_faces.as_flattened().to_vec())),
            ("pins", Array::new([sim], c.pins.clone())),
            ("holds", Array::new([sim], c.holds.clone())),
            ("collides", Array::new([sim], c.collides.clone())),
            ("sim_weights", Array::new([sim, bones], c.sim_weights.clone())),
            ("collide_faces", Array::new([c.collide_faces.len(), 3], c.collide_faces.as_flattened().to_vec())),
            ("collide_weights", Array::new([skin, bones], c.collide_weights.clone())),
        ];
        all.map(|(k, a)| (k.to_owned(), a)).into()
    };
    let entries = [("folds", l.folds.iter().map(fold).collect()), ("cloth", l.cloth.iter().map(cloth).collect())];
    (entries.map(|(k, v)| (k.to_owned(), v)).into(), l.cloth.iter().map(arrays).collect())
}

/// The layers of a written rig.json, bones by their PMX names again, and the cloths' arrays from the file it names.
pub fn rig_layers(path: &Path) -> Result<Layers> {
    let rig = pyjson::read(path)?;
    let jp = |n: &str| rig["bones"][n]["jp"].as_str().filter(|j| !j.is_empty()).unwrap_or(n).to_owned();
    let mut out = Layers::default();
    for f in rig["folds"].as_array().into_iter().flatten() {
        out.folds.push(fold(f, &jp).with_context(|| format!("{}: fold {}", path.display(), f["morph"]))?);
    }
    for c in rig["cloth"].as_array().into_iter().flatten() {
        let said = || format!("{}: cloth {}", path.display(), c["name"]);
        let arrays = read_npz(&path.with_file_name(text(c, "file").with_context(said)?))?;
        out.cloth.push(copy(c, &arrays, &jp).with_context(said)?);
    }
    Ok(out)
}
