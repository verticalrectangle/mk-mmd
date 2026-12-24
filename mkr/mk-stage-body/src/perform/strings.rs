//! Strings that ring (docs/design.md: Playing a worn guitar): the strings of a worn guitar-like prop keyed as its pick hand
//! plays them. The maths is [`mk_build::strings`].
//!
//! Each string the card names (its own mesh with a ring of vertices at every wire and press point) gets shape keys for what
//! it does in the clip: `press_<fret>` (held down behind that wire) and `ring_<fret>` (vibrating from that wire, or the nut
//! for 0, to the saddle: a spindle of the string's swing, its value the amplitude over [`REF`]), keyed on the frames they
//! move, and the custom properties its material reads: `mk_amp` (m, the blur's half-width at the antinode), `mk_u0` (where
//! the vibrating length starts, 0 at the nut, 1 at the saddle), `mk_phase` (the shimmer) and `mk_r` (its radius); the vertex
//! attribute `mk_u` holds every vertex's place along it. The strings' materials get a coverage mix ([`ring_material`]): a
//! still string is opaque; a ringing one is a translucent band, its middle as covered as a string swept over its blur is
//! there, denser toward its edges where the string turns, with a faint shimmer along it.

use super::clock::Clock;
use crate::own_number;
use super::strum::Playing;
use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_build::fretting::{Note, PRESS, State};
use mk_build::strings::{self as cs, Sounding, StringFrames};
use mk_build::strum::{Params, Stroke};
use mk_ctx::{Ctx, Side, Table};
use mk_scene::{AttributeData, Domain, Interp, KeyOptions, KeyWrite, Material, MaterialId, ObjectId, Scene};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::sync::OnceLock;

/// m: the amplitude a `ring_<fret>` key's value 1 shows; its slider goes to [`SLIDER`].
const REF: f64 = 0.004;
const SLIDER: f64 = 4.0;

/// {string number: object} of the neck's strings that name an object of the scene.
fn objects(sc: &Scene, neck: &Table, at: &str) -> Result<Vec<(i64, ObjectId)>> {
    let strings = neck.get("strings").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let mut out = Vec::with_capacity(strings.len());
    for (i, s) in strings.iter().enumerate().rev() {
        let Some(name) = s.get("object").and_then(Value::as_str).filter(|n| !n.is_empty()) else { continue };
        let k = (strings.len() - i) as i64;
        match sc.find::<mk_scene::Object>(name).filter(|o| sc[*o].kind == "MESH") {
            Some(o) => out.push((k, o)),
            None => bail!("{at}: the card's string {k} names {}, which is not a mesh of the scene", name.repr()),
        }
    }
    Ok(out)
}

/// The frames a linear curve needs keys on: every one it is not 0 on and the 0 just before and after each such run, the first
/// and the last always, so the curve is pinned.
fn keyed(v: &[f64]) -> Vec<usize> {
    let on = |i: usize| v.get(i).is_some_and(|x| *x != 0.0);
    (0..v.len()).filter(|&i| i == 0 || i + 1 == v.len() || on(i) || on(i + 1) || on(i - 1)).collect()
}

/// A string's shapes and curves, ready to write.
struct Rung {
    /// Each vertex's place along the string.
    u: Vec<f32>,
    /// (shape key, its positions, its values).
    shapes: Vec<(String, Vec<[f32; 3]>, Vec<f64>)>,
    amp: Vec<f64>,
    from: Vec<f64>,
    phase: Vec<f64>,
}

/// Keys the strings the pick hand plays with `strokes`: the presses of the fretting hand on them, each string's hits and
/// rings, the shape keys and properties on every frame of the build. The report's numbers; None when the strum says `ring =
/// false` or the card names no string object.
pub fn play(ctx: &mut Ctx, p: &Playing, strokes: &mut [Stroke], clock: &Clock) -> Result<Option<Value>> {
    let at = p.at;
    let Some((card, neck)) = p.neck else { return Ok(None) };
    let wrong = |e: anyhow::Error| anyhow!("{at}: {e}");
    let scale = crate::read::num(card, "scale", 0.65)?;
    let Some(params) = cs::ring_params(p.first, scale).map_err(wrong)? else { return Ok(None) };
    let objects = objects(&ctx.sc, card, at)?;
    if objects.is_empty() {
        ctx.warn(format_args!("{at}: the card of {} names no string objects (neck strings[].object): no string rings", p.prop.repr()));
        return Ok(None);
    }
    let n = neck.strings.len();
    // the fretting hand on this neck: the pose stage's
    let grip = Side::BOTH.iter().filter_map(|s| p.m.necks[*s].as_ref()).find(|g| g.prop == p.prop);
    let (states, press): (&[State], f64) = grip.map_or((&[], PRESS), |g| (&g.states, g.press));
    let line: &[Note] = grip.and_then(|g| g.placed.as_deref()).unwrap_or(&[]);
    let presses = cs::presses(states);
    let picking = strokes.iter().any(|s| s.string.is_some());
    let mut centres = Vec::with_capacity(n);
    let along = p.zone.centre.dot(p.zone.along);
    for s in 1..=n as i64 {
        centres.push((s, (neck.string_point(s, along).map_err(wrong)? - p.zone.centre).dot(p.zone.across)));
    }
    let keep: &Params = &p.keep;
    let sounding = Sounding(states);
    let mut hits = cs::hits(strokes, &centres, p.sigma, keep, |s, t| sounding.rings(s, t)).map_err(wrong)?;
    hits.extend(cs::slur_hits(line));
    hits.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.string.cmp(&b.string)).then(a.gain.total_cmp(&b.gain)));
    let mut chords = Vec::new();
    if picking {
        chords = cs::chord_spans(strokes, keep);
        chords.extend(cs::held_spans(line, HELD_PAD));
    }
    let rings = cs::rings(&presses, &hits, picking, &chords);
    let frets = |s: i64, f: i64| cs::fret_u(neck, s, f).unwrap_or(0.0);
    let shown = cs::frames(&rings, &presses, &clock.ts, &params, frets, n);

    let sc = &mut ctx.sc;
    let back = sc.world(p.root)?.inverted().ok_or_else(|| anyhow!("{at}: the prop's root is flat"))?;
    let mut read = Vec::with_capacity(objects.len());
    for (s, ob) in objects {
        // the string's own space -> the prop's frame (rigid)
        let own = DMat4::from(back) * DMat4::from(sc.world(ob)?);
        read.push((s, ob, own, sc.geometry(ob)?));
    }
    let made: Vec<Rung> = read
        .par_iter()
        .map(|(s, _, own, mesh)| {
            let basis = mesh.shape_keys.first().map_or(&mesh.positions, |k| &k.1);
            rung(neck, *s, &shown[*s as usize - 1], own, &mesh.positions, basis, press)
        })
        .collect::<Result<_>>()
        .map_err(wrong)?;
    let mut report = Table::new();
    let mut count = 0;
    for ((s, ob, ..), r) in read.iter().zip(&made) {
        let d = &shown[*s as usize - 1];
        sc.attribute(*ob, "mk_u", Domain::Point, AttributeData::Float(r.u.clone()))?;
        own_number(sc, *ob, "mk_r", neck.string(*s)?.radius);
        for key in ["mk_amp", "mk_u0", "mk_phase"] {
            own_number(sc, *ob, key, 0.0);
        }
        count += write(sc, *ob, r, clock)?;
        let mut mats: Vec<String> = sc[*ob].material_slots.iter().filter_map(|m| m.material.clone()).collect();
        mats.sort_unstable();
        mats.dedup();
        for m in mats {
            if let Some(m) = sc.find::<Material>(&m) {
                ring_material(sc, m)?;
            }
        }
        let mine: Vec<i64> = rings.iter().filter(|r| r.string == *s).map(|r| r.fret).collect();
        if !mine.is_empty() || !d.press.is_empty() {
            let mut frets = mine.clone();
            frets.sort_unstable();
            frets.dedup();
            let mut held: Vec<i64> = d.press.iter().map(|p| p.0).collect();
            held.sort_unstable();
            report.insert(s.to_string(), json!({"rings": mine.len(), "frets": frets, "held": held}));
        }
    }
    Ok(Some(json!({"played": report, "hits": hits.len(), "keys": count, "amp_mm": py_round(params.amp * 1e3, 2)})))
}

/// s: how long a note of a held chord goes on past the last one ([`cs::held_spans`]).
const HELD_PAD: f64 = 0.03;

fn rung(
    neck: &mk_build::fretting::Neck,
    s: i64,
    d: &StringFrames,
    own: &DMat4,
    at: &[[f32; 3]],
    basis: &[[f32; 3]],
    press: f64,
) -> Result<Rung> {
    let points: Vec<DVec3> = at.iter().map(|p| own.transform_point3(DVec3::from_array(p.map(f64::from)))).collect();
    let axis = cs::axis(neck, s)?;
    let back = own.inverse();
    let moved = |off: Vec<DVec3>| -> Vec<[f32; 3]> {
        let place = |(b, o): (&[f32; 3], DVec3)| {
            (DVec3::from_array(b.map(f64::from)) + back.transform_vector3(o)).to_array().map(|x| x as f32)
        };
        basis.iter().zip(off).map(place).collect()
    };
    let mut shapes = Vec::new();
    let mut held: Vec<&(i64, Vec<f64>)> = d.press.iter().collect();
    held.sort_by_key(|p| p.0);
    for (fret, v) in held {
        shapes.push((format!("press_{fret}"), moved(cs::press_offsets(neck, s, &points, *fret, press)?), v.clone()));
    }
    let on = |i: usize| d.amp[i] > 0.0;
    let mut frets: Vec<i64> = (0..d.amp.len()).filter(|&i| on(i)).map(|i| d.fret[i]).collect();
    frets.sort_unstable();
    frets.dedup();
    for fret in frets {
        let wide = moved(cs::ring_offsets(neck, s, &points, cs::fret_u(neck, s, fret)?, REF)?);
        let v = (0..d.amp.len()).map(|i| if on(i) && d.fret[i] == fret { d.amp[i] / REF } else { 0.0 }).collect();
        shapes.push((format!("ring_{fret}"), wide, v));
    }
    let while_on = |v: &[f64]| (0..v.len()).map(|i| if on(i) { v[i] } else { 0.0 }).collect();
    Ok(Rung {
        u: points.iter().map(|p| cs::u_of(axis, *p) as f32).collect(),
        shapes,
        amp: d.amp.clone(),
        from: while_on(&d.u0),
        phase: while_on(&d.phase),
    })
}

/// Writes a string's shapes and all its curves; how many keys.
fn write(sc: &mut Scene, ob: ObjectId, r: &Rung, clock: &Clock) -> Result<usize> {
    let mut curves: Vec<(mk_scene::Data, String, Vec<f64>, Vec<f64>, Interp)> = Vec::with_capacity(r.shapes.len() + 3);
    let pick = |v: &[f64]| -> (Vec<f64>, Vec<f64>) { keyed(v).into_iter().map(|i| (clock.frames[i], v[i])).unzip() };
    for (name, at, v) in &r.shapes {
        let keys = sc.shape_key(ob, name, at, SLIDER)?;
        let (f, v) = pick(v);
        curves.push((keys.into(), format!("key_blocks[\"{name}\"].value"), f, v, Interp::Linear));
    }
    let own = [("mk_amp", &r.amp, Interp::Linear), ("mk_u0", &r.from, Interp::Constant), ("mk_phase", &r.phase, Interp::Constant)];
    for (name, v, interp) in own {
        let (f, v) = pick(v);
        curves.push((ob.into(), format!("[\"{name}\"]"), f, v, interp));
    }
    let writes: Vec<KeyWrite> = curves
        .iter()
        .map(|(owner, path, frames, values, interp)| KeyWrite {
            owner: *owner, path, index: 0, frames, values, options: KeyOptions::interp(*interp),
        })
        .collect();
    sc.key_many(&writes)?;
    Ok(writes.iter().map(|w| w.frames.len()).sum())
}

/// The coverage mix of a string's material, as nodes and links to add to its record: `{prefix, nodes, links, settings}`,
/// `@surface` standing for what fed the output's Surface.
fn mix() -> &'static Value {
    static MIX: OnceLock<Value> = OnceLock::new();
    MIX.get_or_init(|| serde_json::from_str(include_str!("../../data/ring.json")).expect("the mix's own file"))
}

/// Puts the coverage mix into a string's material once: opacity 1 for a still string or any object without `mk_amp`, else c +
/// (1 - c) x a rim on its front faces, c = min(1, 2 r / (pi a)) the middle of the band where the swing is a wide. Whether it
/// changed the material: not one without nodes, one that has it, or one whose output is fed by nothing.
pub fn ring_material(sc: &mut Scene, m: MaterialId) -> Result<bool> {
    let Some(record) = sc.lit(m).filter(|r| r["tree"].is_object()) else { return Ok(false) };
    if !sc[m].use_nodes {
        return Ok(false);
    }
    let mix = mix();
    let last = format!("{}_mix", mix["prefix"].as_str().unwrap_or(""));
    let nodes = record["tree"]["nodes"].as_array().map_or(&[][..], Vec::as_slice);
    if nodes.iter().any(|n| n["name"] == *last) {
        return Ok(false);
    }
    let mut outs = nodes.iter().filter(|n| n["bl_idname"] == "ShaderNodeOutputMaterial");
    let first = outs.clone().next();
    let Some(out) = outs.find(|n| n["props"]["is_active_output"] == true).or(first).map(|n| n["name"].clone()) else {
        return Ok(false);
    };
    let links = record["tree"]["links"].as_array().map_or(&[][..], Vec::as_slice);
    let feeds = |l: &Value| l[2] == out && l[3] == "Surface";
    let Some(source) = links.iter().find(|l| feeds(l)).cloned() else { return Ok(false) };
    let mut record = (**record).clone();
    let tree = &mut record["tree"];
    let links = tree["links"].as_array_mut().expect("read above");
    links.retain(|l| !(l[2] == out && l[3] == "Surface"));
    for l in mix["links"].as_array().into_iter().flatten() {
        let mut l = l.clone();
        if l[0] == "@surface" {
            (l[0], l[1]) = (source[0].clone(), source[1].clone());
        }
        if l[2] == "Material Output" {
            l[2] = out.clone(); // the mix's own output: this material's active one
        }
        links.push(l);
    }
    tree["nodes"].as_array_mut().expect("read above").extend(mix["nodes"].as_array().into_iter().flatten().cloned());
    if let (Some(to), Some(more)) = (record["settings"].as_object_mut(), mix["settings"].as_object()) {
        to.extend(more.clone());
    }
    sc.set_lit(m, record);
    Ok(true)
}
