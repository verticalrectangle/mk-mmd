//! vehicles: props that drive along a set's path (docs/design.md: Vehicles). A `[[vehicle]]` names `prop`, `path`
//! (`set:path`), `lane` (a lane's name, or metres left of the middle), and optionally `speed` (m/s, or keys [t, m/s]), `at`
//! (metres along the path at second 0) or `meet` {vehicle, t, ahead}, `dir`, `leave`, `height`, `roll`, `pitch`,
//! `steer_ratio`, `wheelbase`. The prop's card may list `wheels` ({object, radius, axis}), which turn with the way, and a
//! `steering` wheel ({object, axis, ratio, wheelbase}), which follows the road's curve.

use crate::parts::text;
use crate::sets::path_of;
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use mk_base::xf::{Quaternion, Vector3};
use mk_build::path::speed_profile;
use mk_ctx::keys::{How, continuous, key_vec};
use mk_ctx::prop::vec3;
use mk_ctx::{Ctx, Report, Table, Vehicle};
use mk_scene::{Interp, Object, ObjectId, Scene};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, PI};

const G: f64 = 9.81;

fn number(t: &Table, key: &str, default: f64, who: &str) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| v.as_f64().ok_or_else(|| anyhow!("{who}: {key} = {}: expected a number", v.repr())))
}

/// How far left of the middle a lane is.
fn lane_offset(card: &Value, lane: Option<&Value>, who: &str) -> Result<f64> {
    let Some(lane) = lane else { return Ok(0.0) };
    if let Some(x) = lane.as_f64() {
        return Ok(x);
    }
    let lanes = card["lanes"].as_array().map_or(&[][..], Vec::as_slice);
    let found = lanes.iter().find(|l| l["name"] == *lane).and_then(|l| l["offset"].as_f64());
    let have = || lanes.iter().filter_map(|l| l["name"].as_str()).collect::<Vec<_>>().repr();
    found.ok_or_else(|| anyhow!("{who}: lane {} not in path lanes {}", lane.repr(), have()))
}

/// 1 when the vehicle drives with the path, -1 against it: the card's `dir` of a named lane, else the table's `dir`.
fn direction(card: &Value, spec: &Table, who: &str) -> Result<f64> {
    if let Some(Value::String(lane)) = spec.get("lane") {
        if let Some(l) = card["lanes"].as_array().into_iter().flatten().find(|l| l["name"] == *lane) {
            return Ok(if l["dir"].as_f64().unwrap_or(1.0) < 0.0 { -1.0 } else { 1.0 });
        }
    }
    let d = number(spec, "dir", 1.0, who)?;
    if d.abs() != 1.0 {
        bail!("{who}: dir = 1 or -1, not {d}");
    }
    Ok(d)
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let frames = ctx.frames();
    let rel: Vec<f64> = frames.iter().map(|f| f - ctx.frame0 as f64).collect();
    for spec in ctx.entries("vehicle").cloned().collect::<Vec<_>>() {
        let name = text(&spec, "prop", "vehicle")?;
        let who = format!("vehicle {}", name.repr());
        let prop = ctx.props.get(name).cloned().ok_or_else(|| anyhow!("vehicle: no prop {}", name.repr()))?;
        let at = text(&spec, "path", "vehicle")?;
        let (set, path) = path_of(ctx, &who, at)?;
        let set = ctx.sets.get_mut(&set).expect("path_of found it");
        let card = set.path_card(&path).cloned().unwrap_or_default();
        let path = set.path(&mut ctx.sc, &path)?;

        let keys: Vec<[f64; 2]> = match spec.get("speed") {
            Some(Value::Array(l)) => {
                let key = |k: &Value| Some([k[0].as_f64()?, k[1].as_f64()?]);
                l.iter().map(|k| key(k).ok_or_else(|| anyhow!("{who}: speed: {} is not [t, m/s]", k.repr()))).collect::<Result<_>>()?
            }
            _ => {
                let v = number(&spec, "speed", 20.0, &who)?;
                vec![[-1e6, v], [1e6, v]]
            }
        };
        let (mut s, v) = speed_profile(&keys, ctx.fps, &rel);
        let sign = direction(&card, &spec, &who)?;
        // along the path: an oncoming car's way falls
        s.iter_mut().for_each(|s| *s *= sign);
        let mut start = number(&spec, "at", 0.0, &who)?;
        if let Some(m) = spec.get("meet").and_then(Value::as_object).filter(|m| !m.is_empty()) {
            let other = m.get("vehicle").and_then(Value::as_str).and_then(|o| ctx.vehicles.get(o)).ok_or_else(|| {
                let named = m.get("vehicle").map_or("None".into(), |v| v.repr());
                anyhow!("{who}: meet.vehicle {named} is not an earlier [[vehicle]] (have {})", sorted(ctx.vehicles.names()))
            })?;
            let t = m.get("t").and_then(Value::as_f64).ok_or_else(|| anyhow!("{who}: meet needs `t`, clip seconds"))?;
            let f = ctx.frame(t);
            let i = (0..frames.len()).min_by(|&a, &b| (frames[a] - f).abs().total_cmp(&(frames[b] - f).abs())).unwrap_or(0);
            start = other.s[i] + number(m, "ahead", 0.0, &who)? - s[i];
        }
        s.iter_mut().for_each(|s| *s += start);
        let off_path: Vec<bool> = s.iter().map(|&s| s < 0.0 || s > path.length).collect();
        let leaves = off_path.contains(&true);
        if leaves {
            let (lo, hi) = s.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
            if !spec.get("leave").is_some_and(|l| *l != Value::Bool(false)) {
                bail!(
                    "{who} leaves the path: arc length {lo:.0}..{hi:.0} m, path {:.0} m (adjust `at`, `meet`, `speed` or the \
                     path length; traffic: leave = true)",
                    path.length
                );
            }
            if !off_path.contains(&false) {
                bail!("{who} is never on the path (arc length {lo:.0}..{hi:.0} m)");
            }
            s.iter_mut().for_each(|s| *s = s.clamp(0.0, path.length));
        }
        let off = lane_offset(&card, spec.get("lane"), &who)?;
        let height = number(&spec, "height", 0.0, &who)?;
        let pos: Vec<DVec3> = s.iter().map(|&s| path.offset(s, off, height)).collect();
        let head = np::unwrap(&s.iter().map(|&s| path.heading(s)).collect::<Vec<_>>());
        let curve: Vec<f64> = s.iter().map(|&s| path.curvature(s, 2.0)).collect();
        let lat: Vec<f64> = v.iter().zip(&curve).map(|(v, k)| v * v * k).collect();
        let lon = np::gradient(&v, 1.0);
        let (roll, pitch) = (number(&spec, "roll", 1.2, &who)?, number(&spec, "pitch", 0.8, &who)?);
        // yaw about Z, then lean out of the turn (about the forward axis) and pitch about the left one: a positive X tips
        // the nose down, so it goes up under acceleration and dives under braking; the prop's -Y faces the way it drives
        let turn: Vec<[f64; 3]> = (0..s.len())
            .map(|i| {
                let roll = (roll * lat[i] / G).to_radians() * sign;
                let pitch = (pitch * (lon[i] * ctx.fps) / G).to_radians();
                [-pitch, -roll, head[i] + FRAC_PI_2 + if sign < 0.0 { PI } else { 0.0 }]
            })
            .collect();
        let sc = &mut ctx.sc;
        sc.set_rotation_mode(prop.root, "XYZ");
        let places: Vec<[f64; 3]> = pos.iter().map(DVec3::to_array).collect();
        key_vec(sc, prop.root, "location", &frames, &places, How::LINEAR)?;
        key_vec(sc, prop.root, "rotation_euler", &frames, &turn, How::LINEAR)?;
        if leaves {
            // after the transform's keys: they make the object's action
            key_hidden(sc, prop.root, &frames, &off_path)?;
        }
        let most = lat.iter().fold(0.0f64, |m, a| m.max(a.abs()));
        let mut info = json!({
            "path": at,
            "lane_offset": off,
            "from_m": np::py_round(s[0], 1),
            "to_m": np::py_round(s[s.len() - 1], 1),
            "max_lat_g": np::py_round(most / G, 3),
        });
        for w in prop.card.get("wheels").and_then(Value::as_array).into_iter().flatten() {
            let ob = object(sc, w, &who, "wheel object")?;
            let r = w["radius"].as_f64().filter(|r| *r != 0.0).ok_or_else(|| anyhow!("{who}: a wheel without a radius"))?;
            // about the axis to the car's left: the tyre's top moves forward
            spin(sc, ob, axis(w, [1.0, 0.0, 0.0])?, &frames, s.iter().map(|s| sign * s / r))?;
        }
        if let Some(sw) = prop.card.get("steering").and_then(Value::as_object).filter(|t| !t.is_empty()) {
            let ob = object(sc, &prop.card["steering"], &who, "steering object")?;
            let ratio = number(&spec, "steer_ratio", number(sw, "ratio", 14.0, &who)?, &who)?;
            let base = number(&spec, "wheelbase", number(sw, "wheelbase", 2.6, &who)?, &who)?;
            let turned: Vec<f64> = curve.iter().map(|k| (base * k).atan() * ratio * sign).collect();
            spin(sc, ob, axis(&prop.card["steering"], [0.0, 0.0, 1.0])?, &frames, turned.iter().copied())?;
            let most = turned.iter().fold(0.0f64, |m, d| m.max(d.abs()));
            info["steer_deg_max"] = np::py_round(most.to_degrees(), 1).into();
        }
        ctx.log(format_args!("vehicle {name} {}", info.repr()));
        ctx.vehicles.insert(name, Vehicle { s, v, pos });
        out.insert(name.into(), info);
    }
    Ok(out)
}

fn object(sc: &Scene, card: &Value, who: &str, what: &str) -> Result<ObjectId> {
    let name = card["object"].as_str().unwrap_or_default();
    sc.find::<Object>(name).ok_or_else(|| anyhow!("{who}: {what} {} missing", name.repr()))
}

fn axis(card: &Value, default: [f64; 3]) -> Result<Vector3> {
    Ok(card.get("axis").map_or(Ok(default.into()), vec3)?.normalized())
}

/// Keys an object's turn about its own `axis`, from how it stands.
fn spin(sc: &mut Scene, ob: ObjectId, axis: Vector3, frames: &[f64], angles: impl Iterator<Item = f64>) -> Result<()> {
    sc.set_rotation_mode(ob, "QUATERNION");
    let rest: Quaternion = sc.object(ob).rotation_quaternion.into();
    let mut turns: Vec<[f64; 4]> = angles.map(|a| (rest * Quaternion::from_axis_angle(axis, a)).0.map(f64::from)).collect();
    continuous(&mut turns);
    key_vec(sc, ob, "rotation_quaternion", frames, &turns, How::LINEAR)
}

/// Keys whether everything under `root` (its body, lamps, wheels, beams) is hidden, on the frames where that changes.
fn key_hidden(sc: &mut Scene, root: ObjectId, frames: &[f64], hidden: &[bool]) -> Result<()> {
    let (mut stack, mut all) = (vec![root], Vec::new());
    while let Some(o) = stack.pop() {
        all.push(o);
        stack.extend(sc.children(o));
    }
    let change: Vec<usize> = (0..frames.len()).filter(|&i| i == 0 || hidden[i] != hidden[i - 1]).collect();
    for o in all {
        for &i in &change {
            let x = sc.edit(o);
            (x.hide_render, x.hide_viewport) = (hidden[i], hidden[i]);
            for path in ["hide_render", "hide_viewport"] {
                sc.key_insert(o, path, frames[i], None)?;
            }
        }
        for path in ["hide_render", "hide_viewport"] {
            if let Some(c) = sc.fcurve(o, path, 0) {
                let mut keys = sc.curve_keys(c);
                keys.interp.fill(Interp::Constant as u8);
                sc.put(c, &keys)?;
            }
        }
    }
    Ok(())
}
