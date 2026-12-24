//! motion: VMD motions on a member's NLA (docs/design.md: Motion), optionally retimed to the song's beats, limited to some
//! bones, mirrored, or with their own legs. Each entry of `[[motion.<cast>]]` is a track of its own under the active action,
//! a later entry's above an earlier one's: the pose's and perform's keys win where both key a bone, except on a member with a
//! hand a `free` move lets go, whose own keys compose with its strips. Once the strips are laid, the hands let go to them are
//! keyed again where the strips have them.

mod action;

use crate::read::num;
use action::{Legs, actions};
use anyhow::{Result, anyhow, bail};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, Style, dumps};
use mk_base::timeline;
use mk_build::vmd;
use mk_ctx::rig::morph_holders;
use mk_ctx::keys::shape_keys;
use mk_ctx::{Ctx, Report, Table};
use mk_scene::{ActionId, Data, Interp, KeyOptions, StripId};
use serde_json::{Value, json};
use std::path::PathBuf;

/// What a strip plays before and after its own frames.
fn extend(word: &str) -> Option<&'static str> {
    Some(match word {
        "hold" => "HOLD",
        "forward" => "HOLD_FORWARD",
        "none" => "NOTHING",
        _ => return None,
    })
}

/// The file of a motion: a path from the project's folder, or a slug of the assets' registry.
fn vmd_path(ctx: &Ctx, name: &str) -> Result<PathBuf> {
    let p = ctx.path(name);
    if mk_base::reads::is_file(&p) {
        return Ok(p);
    }
    let list = ctx.assets.join("registry.json");
    if mk_base::reads::is_file(&list) {
        let all = mk_base::pyjson::read(&list)?;
        let hit = all.as_array().into_iter().flatten().find(|e| e["slug"] == name).and_then(|e| e["path"].as_str());
        if let Some(p) = hit {
            return Ok(p.into());
        }
    }
    bail!("motion {}: no such file or registry slug", name.repr())
}

/// How a strip plays its action, in the scene's frames.
struct Playing<'a> {
    start: f64,
    scale: f64,
    /// The action's frames it plays.
    span: (f64, f64),
    track: &'a str,
    blend: (f64, f64),
    extend: &'static str,
    influence: f64,
}

/// Lays a strip; its first and last frame.
fn strip(ctx: &mut Ctx, owner: impl Into<Data>, action: ActionId, p: &Playing) -> Result<(f64, f64)> {
    let sc = &mut ctx.sc;
    let id: StripId = sc.make_strip(owner, action, mk_base::np::rint(p.start) as i32, Some(p.track))?;
    sc.edit_strip(&id, |s| {
        s.action_frame_start = p.span.0 as f32 as f64;
        s.action_frame_end = p.span.1 as f32 as f64;
    })?;
    sc.edit_strip(&id, |s| s.scale = p.scale as f32 as f64)?;
    sc.edit_strip(&id, |s| {
        // exact (fractional) start, duration kept
        let long = s.frame_end - s.frame_start;
        s.frame_start = p.start as f32 as f64;
        s.frame_end = (s.frame_start + long) as f32 as f64;
        s.use_auto_blend = false;
    })?;
    sc.edit_strip(&id, |s| {
        s.blend_in = p.blend.0 as f32 as f64;
        s.blend_out = p.blend.1 as f32 as f64;
        s.blend_type = "REPLACE".into();
        s.extrapolation = p.extend.into();
    })?;
    if p.influence < 1.0 {
        // a share of the motion: the influence keyed, eased over the blends (the curve is read then, not the blends)
        sc.edit_strip(&id, |s| s.use_animated_influence = true)?;
        let s = sc.strip(&id).ok_or_else(|| anyhow!("the strip {} is gone", id.name))?;
        let (a, b) = (s.frame_start, s.frame_end);
        let edge = |blend: f64| if blend != 0.0 { 0.0 } else { p.influence };
        let mut keys: Vec<(f64, f64)> = Vec::with_capacity(4);
        for (f, v) in [(a, edge(p.blend.0)), (a + p.blend.0, p.influence), (b - p.blend.1, p.influence), (b, edge(p.blend.1))] {
            match keys.iter_mut().find(|k| k.0 == f) {
                Some(k) => k.1 = v,
                None => keys.push((f, v)),
            }
        }
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (f, v): (Vec<f64>, Vec<f64>) = keys.into_iter().unzip();
        let curve = sc.strip_curve(&id, "influence").ok_or_else(|| anyhow!("the strip {} has no influence curve", id.name))?;
        sc.key_curve(curve, &f, &v, KeyOptions::interp(Interp::Bezier))?;
    }
    let s = sc.strip(&id).ok_or_else(|| anyhow!("the strip {} is gone", id.name))?;
    Ok((s.frame_start, s.frame_end))
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let all = ctx.data.get("motion").and_then(Value::as_object).cloned().unwrap_or_default();
    for (name, items) in &all {
        if !ctx.cast.contains(name) {
            bail!("[motion.{name}]: no cast member {}", name.repr());
        }
        let items = match items {
            Value::Array(a) => a.clone(),
            one => vec![one.clone()],
        };
        let mut told = Vec::with_capacity(items.len());
        for (i, it) in items.iter().enumerate() {
            let at = format!("motion.{name}[{i}]");
            let it = it.as_object().ok_or_else(|| anyhow!("{at}: expected a table"))?;
            let info = entry(ctx, name, i, it, &at)?;
            ctx.log(format_args!("motion {name} {}", dumps(&info, Style::UTF8)?));
            told.push(Value::Object(info));
        }
        out.insert(name.clone(), told.into());
    }
    if let Some(handed) = crate::pose::free_hands(ctx)?.filter(|h| !h.is_empty()) {
        out.insert("free_hands".into(), handed.into());
    }
    Ok(out)
}

fn entry(ctx: &mut Ctx, name: &str, i: usize, it: &Table, at: &str) -> Result<Table> {
    let told = it.get("vmd").and_then(Value::as_str).ok_or_else(|| anyhow!("{at}: `vmd` names a motion"))?;
    let path = vmd_path(ctx, told)?;
    let file = path.file_name().map_or_else(String::new, |f| f.to_string_lossy().into_owned());
    let stem = path.file_stem().map_or_else(String::new, |f| f.to_string_lossy().into_owned());
    let key: String = format!("{name}_{i}_{stem}").chars().take(50).collect();
    let mirrored = it.get("mirror").is_some_and(crate::read::truthy);
    let legs = match it.get("legs").map_or(Some("ik"), Value::as_str) {
        Some("ik") => Legs::Ik,
        Some("fk") => Legs::Fk,
        _ => bail!("{at} legs = {}: \"ik\" or \"fk\"", it["legs"].repr()),
    };
    let data = mk_base::reads::read(&path)?;
    let data = if mirrored { vmd::mirror(&data)? } else { data };
    let motion = vmd::parse(&data)?;
    let m = ctx.cast.get(name).expect("a member").clone();
    let acts = actions(ctx, &m, &motion, &key, legs, it.get("bones"))?;
    let Some(acts) = acts else { bail!("motion {}: no bone keys", path.display()) };
    let (from, to) = (num(it, "from", acts.range[0])?, num(it, "to", acts.range[1])?);
    let mut info = Table::new();
    info.insert("vmd".into(), file.clone().into());
    info.insert("source".into(), json!([from, to]));
    if mirrored {
        info.insert("mirror".into(), true.into());
    }
    let fit: Vec<&str> = ["bpm", "per_beat"].into_iter().filter(|k| it.contains_key(*k)).collect();
    for k in &fit {
        if it[*k].as_f64().is_none_or(|v| v <= 0.0) {
            bail!("{at} {k} = {}: a positive number", it[*k].repr());
        }
    }
    let (scale, start);
    if it.get("retime").is_some_and(|r| r == "beats") {
        let tl = ctx.timeline(it, &format!("{at} retime = \"beats\""))?;
        let (beats, _) = timeline::beats(&tl);
        let bpm = it.get("bpm").and_then(Value::as_f64);
        let got = motion
            .beat_fit(&beats, ctx.fps, num(it, "start", 0.0)?, from, bpm, num(it, "per_beat", 1.0)?)
            .map_err(|e| anyhow!("retime=beats: {e}"))?;
        (scale, start) = (got.scale, ctx.frame0 as f64 + got.start);
        if let Value::Object(mut more) = serde_json::to_value(&got)? {
            info.append(&mut more);
        }
    } else if !fit.is_empty() {
        bail!("{at} {}: they fit the motion to the song's beats, with retime = \"beats\"", fit.join(" and "));
    } else {
        (scale, start) = (num(it, "scale", 1.0)?, ctx.frame(num(it, "start", 0.0)?));
    }
    if let Some(l) = &acts.legs {
        if l.sides.is_empty() {
            bail!("{at} legs = \"fk\": {file} keys no leg rotation (its legs are its IK bones' already)");
        }
        info.insert("legs".into(), json!({"fk": l.sides, "lowered_m": py_round(l.drop, 3), "rests": l.rests}));
    }
    let word = it.get("extend").map_or(Some("hold"), Value::as_str);
    let Some(extend) = word.and_then(extend) else {
        bail!("{at} extend = {}: hold or forward or none", it["extend"].repr());
    };
    let share = match it.get("influence") {
        None => 1.0,
        Some(v) => v.as_f64().filter(|s| 0.0 < *s && *s <= 1.0).ok_or_else(|| {
            anyhow!("{at} influence = {}: the share of the motion it plays, above 0 and at most 1", v.repr())
        })?,
    };
    let blend = (num(it, "blend_in", 0.0)? * ctx.fps, num(it, "blend_out", 0.0)? * ctx.fps);
    let track = format!("motion{i}");
    let how = Playing { start, scale, span: (from, to), track: &track, blend, extend, influence: share };
    let (a, b) = strip(ctx, m.arm, acts.masked, &how)?;
    info.insert("strip".into(), json!([py_round(a, 2), py_round(b, 2)]));
    if share < 1.0 {
        info.insert("influence".into(), share.into());
    }
    if let Some(morph) = acts.morph.filter(|_| it.get("morphs").is_none_or(crate::read::truthy)) {
        let track = format!("morph{i}");
        for o in morph_holders(&mut ctx.sc, m.arm) {
            if let Some(k) = shape_keys(&ctx.sc, o) {
                strip(ctx, k, morph, &Playing { track: &track, blend: (0.0, 0.0), influence: 1.0, ..how })?;
            }
        }
        info.insert("morphs".into(), true.into());
    }
    Ok(info)
}
