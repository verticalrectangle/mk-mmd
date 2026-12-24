//! A shape file as a prop of a scene: its forms as objects, its paints as materials, what moves as keys, its card.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use glam::{DVec3, EulerRot, Vec3};
use mk_geo::Poly;
use mk_kit::{Card, Data, Interp, Kit, Mat, Obj};
use mk_mat::graph::{In, Out};
use serde_json::{Map, Value as Json, json};
use mk_base::table::Table;

use super::motion::{Motion, Setting, Unit, apart, own, sample, thin, units};
use super::source::Source;
use super::{Bench, INKS, Ink, Paint, Thing};
use crate::forms::Place;
use crate::formula;

/// Of a place, and of a number that runs from 0 to 1.
const NEAR: f64 = 2e-6;

fn place(p: &Place) -> mk_kit::Place {
    // turned about x, then y, then z
    let (z, y, x) = p.turn.to_euler(EulerRot::ZYX);
    mk_kit::Place::at(p.at.to_array()).rad([x, y, z])
}

/// The names a file gives to a `param(...)`.
fn knobs(text: &str) -> Vec<&str> {
    let named = text.lines().filter_map(|l| l.split_once('=')).filter(|(_, v)| v.trim_start().starts_with("param("));
    named.map(|(n, _)| n.trim()).filter(|n| !n.is_empty() && n.chars().all(|c| c.is_alphanumeric() || c == '_')).collect()
}

/// Makes the part. `slots`: the table the prop was given; an entry named as one of the file's `param`s sets it, the others are
/// colours and what the file reads of `slots`.
pub fn build(k: &mut Kit, slots: &Table, source: &Source) -> Result<Card> {
    let data = serde_json::to_value(slots.tab())?;
    let given = HashMap::from([("slots".to_owned(), data.clone())]);
    let colors = k.mats(slots)?.colors;
    let (zero, rate) = (k.clock.zero(), k.clock.rate());
    let mut bench = Bench::new(colors.clone(), source.home.clone());
    bench.shape.given.clone_from(&given);
    let now = (k.clock.frame as f64 - zero) / rate;
    let mut run = |sets: &[(String, Json)]| {
        // the file may write in the kit itself: it is lent for the run
        let empty = Kit::for_prop(&k.name, k.clock, k.palette.clone());
        bench.shape.kit = Some(std::mem::replace(k, empty));
        let made = bench.run(&source.text, &source.file, sets, now);
        *k = bench.shape.kit.take().expect("the kit that was lent");
        made.map(|m| (m, bench.shape.direct)).map_err(|e| anyhow!("{e}"))
    };
    let named = knobs(&source.text);
    let entries = data.as_object().into_iter().flatten();
    let sets: Vec<(String, Json)> = entries.filter(|(n, _)| named.contains(&n.as_str())).map(|(n, v)| (n.clone(), v.clone())).collect();
    let (made, direct) = run(&sets)?;
    let thing = made.thing;
    let wrong: Vec<&str> = thing.checks.iter().filter(|c| !c.holds).map(|c| c.says.as_str()).collect();
    if !wrong.is_empty() {
        bail!("{} ({}): does not hold: {}", k.name, source.file, wrong.join("; "));
    }

    if direct {
        // the file said the scene itself, and its card
        return Ok(thing.card.into());
    }
    let frames: Vec<f64> = k.frames().into_iter().map(f64::from).collect();
    let motion = if thing.timed {
        let times: Vec<f64> = frames.iter().map(|f| (f - zero) / rate).collect();
        sample(&Setting { source, sets: &sets, colors: &colors, given: &given }, &thing, &times)?
    } else {
        Motion::default()
    };

    let mats = materials(k, slots, &thing, &motion, &frames)?;
    let all = units(&thing);
    let mut objects: Vec<Obj> = Vec::with_capacity(all.len());
    for (i, u) in all.iter().enumerate() {
        let bend = motion.bends.get(i).and_then(Option::as_ref);
        let same = bend.is_none().then(|| all[..i].iter().position(|o| Arc::ptr_eq(&o.mesh, &u.mesh) && o.angle == u.angle)).flatten();
        let still = same.filter(|j| motion.bends.get(*j).is_none_or(Option::is_none));
        let name = k.of(&u.name);
        let o = match still {
            Some(j) => k.instance(&name, objects[j], k.root, place(&u.place)),
            None => {
                let (mut p, used) = finished(u, &mats);
                if let Some(b) = bend {
                    p.v.clone_from(&b.rest);
                }
                k.poly_object(&name, &p, k.root, &used, place(&u.place))
            }
        };
        objects.push(o);
        if let Some(b) = bend {
            for (s, (shape, w)) in b.shapes.iter().zip(&b.weights).enumerate() {
                let key = format!("move{}", s + 1);
                let to: Vec<DVec3> = b.rest.iter().zip(shape).map(|(p, d): (_, &Vec3)| *p + d.as_dvec3()).collect();
                let keys = k.shape_key(o, &key, &to, 1.0);
                line(k, keys.into(), &format!("key_blocks[\"{key}\"].value"), &frames, w);
            }
        }
        if let Some(p) = motion.places.get(i).and_then(Option::as_ref) {
            moves(k, o, p, &frames);
        }
    }

    let mut colliders = Vec::new();
    let mut names: Vec<String> = thing.colliders.iter().enumerate().map(|(i, (f, _))| if f.name.is_empty() { (i + 1).to_string() } else { f.name.clone() }).collect();
    apart(names.iter_mut());
    for ((f, round), name) in thing.colliders.iter().zip(&names) {
        let u = Unit { name: String::new(), place: f.place, mesh: own(f), angle: 35.0 };
        let name = k.of(&format!("col_{name}"));
        let o = k.poly_object(&name, &finished(&u, &[None]).0, k.root, &[], place(&u.place));
        k.as_collider(o);
        colliders.push(json!({"type": "box", "object": name, "rnd": round}));
    }
    lamps(k, &thing, &motion, &frames);

    let six = |p: DVec3| -> Json { p.to_array().map(|x| mk_base::np::py_round(x, 6)).to_vec().into() };
    let mut card = Map::new();
    let b: Vec<(DVec3, DVec3)> = thing.forms.iter().filter(|f| !f.is_empty()).map(|f| f.bounds()).collect::<Result<_>>()?;
    if !b.is_empty() {
        let (lo, hi) = b.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        card.insert("size".into(), six(hi - lo));
    }
    card.insert("origin".into(), json!("floor_center"));
    card.insert("front".into(), json!("-Y"));
    card.insert("use".into(), thing.uses.clone().into());
    card.insert("colliders".into(), colliders.into());
    card.insert("params".into(), made.knobs.iter().map(|p| (p.name.clone(), p.value.clone())).collect::<Map<_, _>>().into());
    card.insert("objects".into(), all.iter().map(|u| Json::from(k.of(&u.name))).collect::<Vec<_>>().into());
    card.extend(thing.card);
    Ok(card.into())
}

/// A unit's mesh as it is stored: smooth but for its sharp edges, its materials' numbers those of the slots it uses.
fn finished(u: &Unit, mats: &[Option<Mat>]) -> (Poly, Vec<Mat>) {
    let mut p = (*u.mesh).clone().shaded(true);
    p.sharp = mk_geo::bevel::hard_edges(&p, u.angle.to_radians()).into_iter().collect();
    let mut used: Vec<u16> = p.mat.clone();
    used.sort_unstable();
    used.dedup();
    used.retain(|m| mats.get(*m as usize).copied().flatten().is_some());
    p.mat.iter_mut().for_each(|m| *m = used.binary_search(m).unwrap_or(0) as u16);
    (p, used.into_iter().filter_map(|m| mats[m as usize]).collect())
}

fn line(k: &mut Kit, d: Data, path: &str, frames: &[f64], w: &[f64]) {
    key(k, d, path, frames, &w.iter().map(|x| [*x]).collect::<Vec<_>>(), 1e-4);
}
/// Straight lines through as few of the values as say them all.
fn key<const N: usize>(k: &mut Kit, d: Data, path: &str, frames: &[f64], v: &[[f64; N]], near: f64) {
    let keep = thin(v, near);
    let f: Vec<f64> = keep.iter().map(|i| frames[*i]).collect();
    let v: Vec<[f64; N]> = keep.iter().map(|i| v[*i]).collect();
    k.key_vec(d, path, &f, &v, Interp::Linear);
}
fn moves(k: &mut Kit, o: Obj, p: &[Place], frames: &[f64]) {
    key(k, o.into(), "location", frames, &p.iter().map(|p| p.at.to_array()).collect::<Vec<_>>(), NEAR);
    if p.iter().any(|q| q.turn.dot(p[0].turn).abs() < 1.0 - 1e-13) {
        let q: Vec<[f64; 4]> = p.iter().map(|p| [p.turn.w, p.turn.x, p.turn.y, p.turn.z]).collect();
        k.quat(o, q[0]);
        key(k, o.into(), "rotation_quaternion", frames, &q, NEAR);
    }
}

fn lamps(k: &mut Kit, thing: &Thing, motion: &Motion, frames: &[f64]) {
    for (i, l) in thing.lamps.iter().enumerate() {
        let name = k.of(&l.name);
        let o = k.light(&name, &l.kind.to_uppercase(), k.root, l.at.to_array());
        k.aim(o, l.to.to_array());
        let d = k.light_of(o);
        k.set(d, "energy", l.energy);
        k.set(d, "color", l.colour.to_array());
        match l.kind.as_str() {
            "area" => k.set(d, "size", l.size),
            "sun" => k.set(d, "angle", l.angle.to_radians()),
            _ => k.set(d, "shadow_soft_size", l.size),
        }
        if l.kind == "spot" {
            k.set(d, "spot_size", l.angle.to_radians());
        }
        if let Some(v) = motion.lamps.get(i).and_then(Option::as_ref) {
            key(k, d.into(), "energy", frames, &v.iter().map(|l| [l.energy]).collect::<Vec<_>>(), 1e-3 * l.energy.abs().max(1e-3));
            key(k, d.into(), "color", frames, &v.iter().map(|l| l.colour.to_array()).collect::<Vec<_>>(), 1e-3);
            key(k, o.into(), "location", frames, &v.iter().map(|l| l.at.to_array()).collect::<Vec<_>>(), NEAR);
        }
    }
}

/// The materials by the paints' numbers. A number that changes over time is a property of the root its material reads.
fn materials(k: &mut Kit, slots: &Table, thing: &Thing, motion: &Motion, frames: &[f64]) -> Result<Vec<Option<Mat>>> {
    let painted: HashSet<u16> = units(thing).iter().flat_map(|u| u.mesh.mat.iter().copied()).collect();
    let paints: Vec<(usize, &Paint)> = thing.paints.iter().enumerate().filter(|p| painted.contains(&p.1.number)).collect();
    let mut names: HashSet<String> = HashSet::new();
    let paints: Vec<(usize, &Paint, String)> = paints.into_iter().map(|(i, p)| {
        let mut n = p.name.clone();
        while !names.insert(n.clone()) {
            n = format!("{}_{}", p.name, p.number);
        }
        (i, p, n)
    }).collect();

    let prop = |mat: &str, ink: usize, part: usize| format!("{mat}_{}{}", INKS[ink], ["", "_g", "_b"][part]);
    for (i, _, name) in &paints {
        for ink in 0..INKS.len() {
            let Some(v) = motion.inks.get(&(*i, ink)) else { continue };
            for part in 0..if matches!(INKS[ink], "base" | "emit") { 3 } else { 1 } {
                let n = prop(name, ink, part);
                k.prop(&n, v[0][part], None, None);
                key(k, k.root.into(), &format!("[\"{n}\"]"), frames, &v.iter().map(|v| [v[part]]).collect::<Vec<_>>(), 1e-4);
            }
        }
    }

    let mats = k.mats(slots)?;
    let fps = k.clock.rate();
    let most = thing.paints.iter().map(|p| p.number).max().unwrap_or(0) as usize;
    let mut out: Vec<Option<Mat>> = vec![None; most + 1];
    for (i, p, name) in &paints {
        let m = mats.new_mat(name);
        let value = |ink: &str| -> Option<In> {
            let at = INKS.iter().position(|n| *n == ink).expect("one of INKS");
            let colour = matches!(ink, "base" | "emit");
            Some(match p.inks[at].as_ref()? {
                Ink::By(f) => formula::node(f, &m, fps).out(if colour { "Color" } else { "Value" }).into(),
                Ink::Flat(_) if motion.inks.contains_key(&(*i, at)) => {
                    let parts: Vec<Out> = (0..if colour { 3 } else { 1 }).map(|c| mats.param(&m, &prop(name, at, c))).collect();
                    match parts[..] {
                        [r, g, b] => m.node("ShaderNodeCombineColor").set(0, r).set(1, g).set(2, b).out(0).into(),
                        _ => parts[0].into(),
                    }
                }
                Ink::Flat(v) if colour => In::V4([v.x, v.y, v.z, 1.0]),
                Ink::Flat(v) => In::Num(v.x),
            })
        };
        let b = mk_mat::kit::principled(&m, m.get("Material Output"), &[]);
        b.set("Base Color", value("base").unwrap_or(In::V4([0.5, 0.5, 0.5, 1.0])));
        b.set("Roughness", value("rough").unwrap_or(In::Num(0.5)));
        for (ink, input) in [
            ("metal", "Metallic"), ("coat", "Coat Weight"), ("alpha", "Alpha"), ("glass", "Transmission Weight"), ("sheen", "Sheen Weight"),
        ] {
            if let Some(v) = value(ink) {
                b.set(input, v);
            }
        }
        // a glow without a colour of its own has the base's
        let (emit, glow) = (value("emit"), value("glow"));
        if emit.is_some() || glow.is_some() {
            b.set("Emission Color", emit.or_else(|| value("base")).unwrap_or(In::V4([1.0; 4])));
            b.set("Emission Strength", glow.unwrap_or(In::Num(1.0)));
        }
        if let Some(h) = value("bump") {
            // the height is in metres
            let n = m.node("ShaderNodeBump").set("Strength", 1.0).set("Distance", 1.0).set("Height", h);
            b.set("Normal", n.out("Normal"));
        }
        if let Some(Ink::Flat(c)) = p.ink("base") {
            m.viewport([c.x, c.y, c.z]);
        }
        out[p.number as usize] = Some(k.material(m));
    }
    if painted.contains(&0) && !paints.is_empty() || paints.is_empty() && !painted.is_empty() {
        let plain = mats.simple_mat("plain", [0.5, 0.5, 0.5, 1.0], &[]);
        out[0] = Some(k.material(plain));
    }
    Ok(out)
}
