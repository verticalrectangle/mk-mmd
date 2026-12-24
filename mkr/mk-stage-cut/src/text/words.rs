//! Sung words and calls as type (docs/design.md: Text, Lyrics, Calls): one text a word, its timeline read here and nowhere
//! else. A word never reaches a log line, an error, a report or a property: its object carries `mk_lyric = [line, word]`.
//!
//! A ring laid round a point of the scene has an empty, `<name>_ring`, keyed on every frame its words are up where that
//! point is: in the world for type of the scene, in the picture of the cut's camera for screen type.

use super::place::place;
use super::{Desk, of_text};
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np;
use mk_base::pyjson::{Repr, from_toml};
use mk_base::table::truthy;
use mk_base::text::screen::screen;
use mk_base::text::typeset::Align;
use mk_base::text::wordtype::{self, Ink, Spec, Stage};
use mk_base::xf::Vector3;
use mk_build::typed::face::Set;
use mk_build::{calltype, lanes};
use mk_ctx::camera::shot_table;
use mk_ctx::keys::{How, key_vec};
use mk_ctx::targets::Target;
use mk_ctx::{Ctx, RingPoints};
use mk_scene::{Object, Request, Then};
use serde_json::{Map, Value as Json, json};
use std::cell::RefCell;
use std::sync::Arc;
use toml::{Table, Value};

/// The words of an entry as texts, and the report.
pub(crate) type Words = (Vec<Spec>, Json);

/// The timeline of an entry's words.
pub(crate) fn timeline(ctx: &Ctx, desk: &mut Desk, name: &str, spec: &Table) -> Result<Arc<Json>> {
    let named = spec.get("lyrics").and_then(|l| l.get("timeline")).and_then(Value::as_str).filter(|s| !s.is_empty());
    let named = named.ok_or_else(|| anyhow!("text {}: lyrics needs `timeline` = the path of the timeline JSON", name.repr()))?;
    let path = ctx.path(named);
    if let Some(t) = desk.timelines.get(&path) {
        return Ok(t.clone());
    }
    let text = mk_base::reads::read(&path).map_err(|e| anyhow!("text {}: cannot read the timeline {}: {e}", name.repr(), path.display()))?;
    // the reader's message holds a position, never what stands there
    let t: Json = serde_json::from_slice(&text)
        .map_err(|e| anyhow!("text {}: the timeline {} is not valid JSON (line {})", name.repr(), path.display(), e.line()))?;
    Ok(desk.timelines.entry(path).or_insert(Arc::new(t)).clone())
}

/// The [audio] hits file; `asks`: what of the entry reads it.
pub(crate) fn hits(ctx: &Ctx, name: &str, asks: &str, table: &str) -> Result<Map<String, Json>> {
    let rel = ctx.data.get("audio").and_then(|a| a.get("hits")).and_then(Json::as_str).filter(|h| !h.is_empty());
    let rel = rel.ok_or_else(|| {
        anyhow!("text {}: {asks} reads the [audio] hits file and the project names none (`mk timeline hits` writes it)", name.repr())
    })?;
    lanes::load(&ctx.path(rel)).map_err(|e| anyhow!("text {}: {table}: {e}", name.repr()))
}

/// The panel of an entry's surface or box; every surface of a list is looked at.
fn panel(ctx: &Ctx, name: &str, spec: &Table, output: Option<&str>) -> Result<Option<[f64; 2]>> {
    let mut first = None;
    let mut look = |e: &Table| -> Result<()> {
        let p = place(ctx, name, e, output)?.panel;
        first.get_or_insert(p);
        Ok(())
    };
    match spec.get("on") {
        Some(Value::Array(l)) => {
            for on in l {
                let mut e = spec.clone();
                e.insert("on".into(), on.clone());
                look(&e)?;
            }
        }
        _ => look(spec)?,
    }
    Ok(first.flatten())
}

/// The words of `lyrics` or of `calls`.
pub(crate) fn expand(ctx: &mut Ctx, desk: &mut Desk, name: &str, spec: &Table, output: Option<&str>, multi: bool) -> Result<Words> {
    let sung = spec.contains_key("lyrics");
    let number = |k: &str, d: f64| spec.get(k).map_or(Ok(d), |v| mk_base::table::number(v, format_args!("text {}: {k}", name.repr())));
    let (tracking, words, leading) = (number("tracking", 1.0)?, number("word_spacing", 1.0)?, number("leading", 1.5)?);
    let tl = if sung { Some(timeline(ctx, desk, name, spec)?) } else { None };
    let lane = spec.get("calls").and_then(|c| c.get("lane")).is_some();
    let hits = if !sung && lane { Some(hits(ctx, name, "calls.lane", "calls")?) } else { None };
    let shots: Vec<(String, f64, f64)> = ctx.entries("shot")
        .filter_map(|s| Some((s.get("name")?.as_str()?.to_owned(), s.get("from")?.as_f64()?, s.get("to")?.as_f64()?))).collect();
    let (fps, frame0, end) = (ctx.fps, ctx.frame0, ctx.time((ctx.end + 1) as f64));
    let lyrics = spec.get("lyrics");
    // each zone's panel is asked for on its own; bullets have their box
    let own = lyrics.is_some_and(|l| l.get("zones").is_some() || l.get("bullets").is_some_and(truthy));
    let whole = if own { None } else { panel(ctx, name, spec, output)? };

    let (ctx_, desk_) = (RefCell::new(&mut *ctx), RefCell::new(desk));
    let measure = |s: &str, font: Option<&str>, own: Option<&Value>| -> Result<Ink> {
        let font = font.map(|f| Value::String(f.into()));
        let face = desk_.borrow_mut().face(&ctx_.borrow(), font.as_ref().or(spec.get("font")))?;
        let cap = face.cap()?;
        let tracking = own.map_or(Ok(tracking), |v| mk_base::table::number(v, "tracking"))?;
        let ink = face.ink(s, &Set { align: Align::Center, tracking, words, leading: leading * cap });
        let [x0, y0, x1, y1] = ink.ok_or_else(|| anyhow!("the font draws nothing for one of the words"))?;
        Ok(Ink { w: x1 - x0, y0, y1, cap })
    };
    let panel_of = |e: &Table| panel(&ctx_.borrow(), name, e, output);
    let marks = |at: &Value, times: &[f64]| {
        points(&mut ctx_.borrow_mut(), at, times).map_err(|e| anyhow!("text {}: lyrics bullets at: {e}", name.repr()))
    };
    let stage = Stage {
        fps,
        frame0,
        panel: whole,
        measure: Some(&measure),
        shots: &shots,
        panel_of: sung.then_some(&panel_of),
        marks: sung.then_some(&marks),
    };
    let (mut specs, mut report, track, first, cut) = if let Some(tl) = &tl {
        let (specs, s) = wordtype::expand(spec, tl, &stage).map_err(|e| of_text(name, e))?;
        (specs, serde_json::to_value(&s)?, s.ring_track, s.first_frame, s.cut_frame)
    } else {
        let (specs, s) = calltype::expand(spec, &stage, hits.as_ref(), Some(end)).map_err(|e| of_text(name, e))?;
        (specs, serde_json::to_value(&s)?, s.ring_track, s.first_frame, s.cut_frame)
    };
    // the clip's frames as the scene's
    let later = |t: &mut Json| {
        for k in ["first_frame", "last_frame", "cut_frame"] {
            if let Some(v) = t.get_mut(k)
                && let Some(f) = v.as_i64()
            {
                *v = (f + frame0).into();
            }
        }
    };
    later(&mut report);
    for k in ["blocks", "rings"] {
        report.get_mut(k).and_then(Json::as_array_mut).into_iter().flatten().for_each(later);
    }
    if let Some((target, _)) = track {
        let up = first.map(|f| [f + frame0, cut + frame0]).filter(|f| !specs.is_empty() && f[1] > f[0]);
        if let Some(frames) = up {
            let on_screen = screen(spec)?.is_some();
            let ring = follow(ctx, name, &target, frames, output, multi, on_screen)?;
            for o in specs.iter_mut().filter_map(|s| s.kinetic.orbit.as_mut()) {
                o.track = Some(ring.clone());
            }
            report["ring_track"] = json!({"object": ring, "frames": frames});
        }
    }
    let many = |k: &str| report[k].as_array().map_or(0, Vec::len);
    let extra = |n: usize, what: &str| if n > 0 { format!(", {n} {what}(s)") } else { String::new() };
    let r = |k: &str| report[k].repr();
    if sung {
        let past = if report["bullets"].as_i64().unwrap_or(0) > 0 { ", flying past their target" } else { "" };
        ctx.log(format_args!(
            "lyrics {name} {} word(s) of line(s) {}, Blender frames {}..{}, cut at {}{}{}{past}",
            r("words"), r("lines"), r("first_frame"), r("last_frame"), r("cut_frame"), extra(many("blocks"), "shot"), extra(many("rings"), "ring")
        ));
    } else {
        let gone = if many("skipped") > 0 { format!(", {} never on screen", many("skipped")) } else { String::new() };
        ctx.log(format_args!(
            "calls {name} {} call(s) of {} on {} hit(s), Blender frames {}..{}, gone by {}{gone}",
            r("calls"), r("words"), r("hits"), r("first_frame"), r("last_frame"), r("cut_frame")
        ));
    }
    Ok((specs, report))
}

/// The world point of a target at each clip second, on the frame of each.
fn points(ctx: &mut Ctx, target: &Value, times: &[f64]) -> Result<Vec<[f64; 3]>> {
    if times.is_empty() {
        return Ok(Vec::new());
    }
    let frames: Vec<f64> = times.iter().map(|t| ctx.frame(*t).round_ties_even()).collect();
    Ok(walk(ctx, target, &frames)?.into_iter().map(|p| p.0.map(f64::from)).collect())
}

fn walk(ctx: &mut Ctx, target: &Value, frames: &[f64]) -> Result<Vec<Vector3>> {
    let target = Target::read(ctx, &from_toml(target))?;
    let mut req = Request::new();
    target.ask(&mut req);
    if req.is_empty()
        && let Target::Fixed(p) = target
    {
        return Ok(vec![p; frames.len()]);
    }
    target.points(&ctx.sc.sample(&req, frames, Then::Back)?)
}

/// The keyed empty a ring turns about; its name.
fn follow(ctx: &mut Ctx, name: &str, target: &Value, [f0, f1]: [i64; 2], output: Option<&str>, multi: bool, on_screen: bool) -> Result<String> {
    let at = format!("text {}", name.repr());
    let ename = format!("{name}_ring{}", output.filter(|_| multi).map_or(String::new(), |o| format!("@{o}")));
    if ctx.sc.find::<Object>(&ename).is_some() {
        bail!("{at}: an object named {} exists already (the empty the ring turns about)", ename.repr());
    }
    let seen = ring_points(ctx, target, f0, f1).map_err(|e| anyhow!("{at}: ring center: {e}"))?;
    ctx.camera_placed |= on_screen;
    let rows: Vec<[f64; 3]> = if on_screen {
        let o = output.unwrap_or_default();
        let uv = seen.screen.get(o).ok_or_else(|| {
            anyhow!("{at}: a screen ring round a point of the scene needs the cut's cameras for output {} (a [[shot]])", o.repr())
        })?;
        uv.iter().map(|p| [p[0], p[1], 0.0]).collect()
    } else {
        seen.world.iter().map(|p| p.0.map(f64::from)).collect()
    };
    let coll = ctx.sc.make_collection("Text", None)?;
    let ob = ctx.sc.make_empty(&ename, Some(coll), None)?;
    ctx.sc.edit(ob).props.0.set("empty_display_size", 0.05);
    let frames: Vec<f64> = (f0..=f1).map(|f| f as f64).collect();
    key_vec(&mut ctx.sc, ob, "location", &frames, &rows, How::LINEAR)?;
    Ok(ename)
}

/// Where a target is on every frame, and its place in the picture of the camera cutting on it for each output. Behind the
/// camera it keeps the last place it was seen at.
fn ring_points(ctx: &mut Ctx, target: &Value, f0: i64, f1: i64) -> Result<Arc<RingPoints>> {
    let key = (serde_json::to_string(&from_toml(target))?, f0, f1);
    if let Some(p) = ctx.ring_points.get(&key) {
        return Ok(p.clone());
    }
    let frames: Vec<f64> = (f0..=f1).map(|f| f as f64).collect();
    let world = walk(ctx, target, &frames)?;
    let mut cut: Vec<Json> = shot_table(&ctx.sc).into_iter().filter(|s| s["plate"].as_bool() != Some(true) && !s["plate"].is_string()).collect();
    let from = |s: &Json| s["from"].as_f64().unwrap_or(0.0);
    cut.sort_by(|a, b| np::order(from(a), from(b)));
    let outputs: std::collections::BTreeSet<&String> = cut.iter().filter_map(|s| s["cameras"].as_object()).flat_map(|c| c.keys()).collect();
    let mut out = RingPoints { world, ..Default::default() };
    for o in outputs {
        let size = ctx.project.outputs.iter().find(|x| x.name == *o).map(|x| x.size.map(f64::from));
        let size = size.unwrap_or_else(|| ctx.project.outputs.first().map_or([1.0, 1.0], |x| x.size.map(f64::from)));
        let camera = |f: f64| {
            let i = cut.partition_point(|s| from(s) <= f).max(1) - 1;
            cut[i]["cameras"][o.as_str()].as_str().unwrap_or("")
        };
        let mut uv: Vec<Option<[f64; 2]>> = vec![None; frames.len()];
        let mut names: Vec<&str> = frames.iter().map(|f| camera(*f)).collect();
        let by_frame = names.clone();
        names.sort_unstable();
        names.dedup();
        for name in names {
            let Some(cam) = ctx.sc.find::<Object>(name) else { continue };
            let rows: Vec<usize> = (0..frames.len()).filter(|i| by_frame[*i] == name).collect();
            let at: Vec<f64> = rows.iter().map(|i| frames[*i]).collect();
            let p: Vec<DVec3> = rows.iter().map(|i| DVec3::from_array(out.world[*i].0.map(f64::from))).collect();
            for (i, v) in rows.into_iter().zip(ctx.sc.view(cam, &at, &p, Some(size))?) {
                uv[i] = (v.z > 0.0).then(|| [(v.x - 0.5) * size[0] / size[1], v.y - 0.5]);
            }
        }
        let mut last = uv.iter().flatten().next().copied().unwrap_or_default();
        out.screen.insert(o.clone(), uv.into_iter().map(|p| {
            last = p.unwrap_or(last);
            last
        }).collect());
    }
    Ok(ctx.ring_points.entry(key).or_insert(Arc::new(out)).clone())
}
