//! props: `[[prop]]` entries placed in order, then the `[[scatter]]` clutter (docs/design.md: Prop card, PMX props,
//! Placement). Every card leaves with `bounds` {min, max} (the visible geometry in the prop's own frame), `size` and
//! `layers`.

use crate::parts::{Card, Parts, picks, text};
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_ctx::keys::{How, key_prop};
use mk_ctx::prop::vec3;
use mk_ctx::{Ctx, Prop, Report, Table, form_warn, place};
use mk_scene::{Object, ObjectId, Val};
use serde_json::{Value, json};

pub fn run(ctx: &mut Ctx, parts: &Parts) -> Result<Report> {
    ctx.sc.make_collection("Props", None)?;
    let mut out = Report::new();
    for spec in ctx.entries("prop").cloned().collect::<Vec<_>>() {
        let report = prop(ctx, parts, &spec)?;
        out.insert(text(&spec, "name", "prop")?.into(), report);
    }
    for spec in ctx.entries("scatter").cloned().collect::<Vec<_>>() {
        scatter(ctx, parts, &spec, &mut out)?;
    }
    // a set's object riding a prop's: tied here, once the prop exists
    let rides = |s: &mk_ctx::Set| s.card.get("ride").and_then(Value::as_array).cloned().unwrap_or_default();
    for r in ctx.sets.values().flat_map(rides).collect::<Vec<_>>() {
        ride(ctx, &r)?;
    }
    ctx.sc.update()?;
    Ok(out)
}

/// The prop's part in the scene, measured; nothing is placed yet.
fn merged(ctx: &mut Ctx, parts: &Parts, name: &str) -> Result<Prop> {
    let part = parts.take("prop", name)?;
    let measure = part.meta.measure.clone();
    let made = ctx.sc.merge(part, None)?;
    let [root, card] = made.returns["$tuple"].as_array().map_or(&[][..], Vec::as_slice) else {
        bail!("prop {}: its part returned {}", name.repr(), made.returns);
    };
    let mut p = Prop::new(name, ctx.sc.returned::<Object>(root)?, card.as_object().cloned().unwrap_or_default());
    measured(&mut p.card, &measure)?;
    Ok(p)
}

/// `bounds`, `size` and `layers` on a card from what was measured of the prop alone when it was made; a prop without
/// geometry takes them from the card's `size` and `origin`.
fn measured(card: &mut Table, measure: &Value) -> Result<()> {
    if !card.contains_key("bounds") {
        let (mut lo, mut hi): (DVec3, DVec3) = (vec3(&measure["local_bounds"][0])?.into(), vec3(&measure["local_bounds"][1])?.into());
        if let (true, Some(size)) = (lo == hi, card.get("size").filter(|s| !s.is_null())) {
            let origin = card.get("origin").and_then(Value::as_str).unwrap_or("floor_center");
            (lo, hi) = mk_build::place::bounds_from_size(vec3(size)?.into(), origin);
        }
        let round = |v: DVec3| v.to_array().map(|x| py_round(x, 4));
        card.insert("bounds".into(), json!({"min": round(lo), "max": round(hi)}));
        card.entry("size").or_insert_with(|| json!(round(hi - lo)));
    }
    if !card.contains_key("layers") {
        card.insert("layers".into(), measure["local_layers"].clone());
    }
    Ok(())
}

fn report(of: &str, card: &Table) -> Table {
    let uses: Table = card
        .get("use")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(k, v)| (k.clone(), v.as_array().into_iter().flatten().map(|u| u["name"].clone()).collect()))
        .collect();
    let colliders = card.get("colliders").cloned().unwrap_or_else(|| json!([]));
    let mut out = Table::new();
    out.insert("card".into(), of.into());
    out.insert("size".into(), card.get("size").cloned().unwrap_or_default());
    out.insert("uses".into(), uses.into());
    out.insert("colliders".into(), colliders.as_array().map_or(0, Vec::len).into());
    out.insert("collider_specs".into(), colliders);
    if let Some(left) = card.get("stats").and_then(|s| s.get("left_out")) {
        out.insert("left_out".into(), left.clone());
    }
    out
}

fn prop(ctx: &mut Ctx, parts: &Parts, spec: &Table) -> Result<Value> {
    let (name, of) = (text(spec, "name", "prop")?, text(spec, "card", "prop")?);
    let who = format!("prop {}", name.repr());
    let has = |k: &str| spec.get(k).is_some_and(|v| !v.is_null());
    if ctx.props.contains(name) {
        bail!("{who}: the name is used twice");
    }
    if has("place") && (has("at") || has("rot")) {
        bail!("{who}: give `place` or `at`/`rot`, not both (yaw is the rule's default facing)");
    }
    let p = merged(ctx, parts, name)?;
    if let Some(up) = spec.get("parent").and_then(Value::as_str).filter(|u| !u.is_empty()) {
        let up_id = ctx.sc.find::<Object>(up).ok_or_else(|| anyhow!("{who}: parent {} not found (props are built in order)", up.repr()))?;
        ctx.sc.set_parent(p.root, Some(up_id))?;
    }
    // a model's `scale` resized it when it was made
    let card = Card::read(ctx, name, of)?;
    let scale = spec.get("scale").filter(|_| !card.is_model());
    if has("slots") && !matches!(card, Card::Library(_) | Card::File(..)) {
        ctx.warn(format_args!("{who}: slots are ignored, it keeps its own materials"));
    }
    if let Some(left) = p.card.get("stats").and_then(|s| s["left_out"].as_array()).filter(|l| !l.is_empty()) {
        let left: Vec<&str> = left.iter().filter_map(Value::as_str).collect();
        ctx.warn(format_args!("{who}: {of} holds what mk does not take: {}", left.join("; ")));
    }
    let yaw = spec.get("yaw").and_then(Value::as_f64).unwrap_or(0.0);
    let mut rep = report(of, &p.card);
    if !has("place") {
        explicit(ctx, p.root, spec, &who, yaw)?;
        if let Some(s) = scale {
            let k = s.as_f64().filter(|k| *k > 0.0).ok_or_else(|| anyhow!("{who}: scale = {}: a positive number", s.repr()))?;
            // use points, surfaces and object colliders follow the root; bounds stay local
            ctx.sc.edit(p.root).scale = [f64::from(k as f32); 3];
        }
    } else if scale.is_some() {
        bail!("{who}: give `at` with `scale`: `place` fits the prop by its unscaled footprint");
    } else {
        let rule = spec["place"].as_object().ok_or_else(|| anyhow!("{who}: place = {}: expected a table", spec["place"].repr()))?;
        let at = place::solve(ctx, &p, rule, &who, yaw)?;
        place::apply(&mut ctx.sc, p.root, &at)?;
        rep.insert("placement".into(), at.report());
        place::log(ctx, &at);
    }
    ctx.props.insert(name, p.clone());
    ctx.log(format_args!("prop {name} {of}"));
    form_warn::guard(ctx, &p, of);
    Ok(rep.into())
}

/// `at` = [x, y, z] (world) and `yaw` / `rot` (degrees); or `at` = {path = "set:path", s, offset, z}: a point beside a
/// set's path, and then `yaw` turns the prop from facing the traffic that comes along it (yaw 0: its front, -Y, looks back
/// along the path at the cars coming).
fn explicit(ctx: &mut Ctx, root: ObjectId, spec: &Table, who: &str, yaw: f64) -> Result<()> {
    let mut turn: DVec3 = spec.get("rot").map_or(Ok([0.0, 0.0, yaw].into()), vec3)?.into();
    let at: DVec3 = match spec.get("at") {
        None => DVec3::ZERO,
        Some(Value::Object(at)) => {
            let path = at.get("path").and_then(Value::as_str);
            let path = path.ok_or_else(|| anyhow!("{who}: `at` is [x, y, z] or {{path = \"set:path\", s, offset, z}}"))?;
            let p = mk_ctx::targets::path_point(ctx, &spec["at"])?;
            let (set, name) = path.split_once(':').unwrap_or((path, ""));
            let along = ctx.sets.get_mut(set).expect("path_point read it").path(&mut ctx.sc, name)?;
            turn.z += along.heading(at.get("s").and_then(Value::as_f64).unwrap_or(0.0)).to_degrees() - 90.0;
            p.into()
        }
        Some(at) => vec3(at)?.into(),
    };
    let o = ctx.sc.edit(root);
    o.location = single(at);
    o.rotation_euler = single(DVec3::from_array(turn.to_array().map(f64::to_radians)));
    Ok(())
}

/// As the scene keeps them, in 32 bits.
fn single(v: DVec3) -> [f64; 3] {
    v.to_array().map(|x| f64::from(x as f32))
}

fn scatter(ctx: &mut Ctx, parts: &Parts, spec: &Table, out: &mut Report) -> Result<()> {
    let cards = picks(spec)?;
    let name = text(spec, "name", "scatter")?;
    let who = format!("scatter {}", name.repr());
    let mut built = Vec::with_capacity(cards.len());
    for (item, _) in &cards {
        if ctx.props.contains(item) {
            bail!("{who}: the prop name {} is used twice", item.repr());
        }
        built.push(merged(ctx, parts, item)?);
    }
    let places = place::solve_scatter(ctx, &built, spec, &who)?;
    for (((item, of), p), at) in cards.iter().zip(built).zip(places) {
        place::apply(&mut ctx.sc, p.root, &at)?;
        let mut rep = report(of, &p.card);
        rep.insert("placement".into(), at.report());
        rep.insert("scatter".into(), name.into());
        out.insert(item.clone(), rep.into());
        ctx.props.insert(item, p.clone());
        place::log(ctx, &at);
        ctx.log(format_args!("prop {item} {of}"));
        form_warn::guard(ctx, &p, of);
    }
    Ok(())
}

/// A set's `ride` entry ({object, target, axes, frames, influence, limit}): `object` follows `target`'s world location on
/// `axes` as an offset, its influence held from each of `frames` to the next; `limit` ({axis: [lo, hi]}) then keeps its
/// location within those in its parent's frame.
fn ride(ctx: &mut Ctx, r: &Value) -> Result<()> {
    let named = |k: &str| r[k].as_str().unwrap_or_default();
    let (Some(ob), Some(_)) = (ctx.sc.find::<Object>(named("object")), ctx.sc.find::<Object>(named("target"))) else {
        ctx.warn(format_args!("props: {} cannot ride {}: no such object", named("object"), named("target").repr()));
        return Ok(());
    };
    let axes = |a: &str| match &r["axes"] {
        Value::String(s) => s.contains(a),
        v => v.as_array().is_some_and(|l| l.iter().any(|x| x == a)),
    };
    ctx.sc.add_constraint(ob, "COPY_LOCATION", |c| {
        c.name = "mk_ride".into();
        c.target = Some(named("target").into());
        c.props.0.set("use_offset", true);
        for a in ["x", "y", "z"] {
            c.props.0.set(&format!("use_{a}"), axes(a));
        }
    })?;
    let numbers = |k: &str| r[k].as_array().into_iter().flatten().filter_map(Value::as_f64).collect::<Vec<_>>();
    key_prop(&mut ctx.sc, ob, "constraints[\"mk_ride\"].influence", 0, &numbers("frames"), &numbers("influence"), How::CONSTANT)?;
    if let Some(limit) = r["limit"].as_object().filter(|l| !l.is_empty()) {
        let at = |v: &Value| Val::Num(f64::from(v.as_f64().unwrap_or(0.0) as f32));
        ctx.sc.add_constraint(ob, "LIMIT_LOCATION", |c| {
            c.name = "mk_ride_limit".into();
            c.props.0.set("owner_space", "LOCAL");
            for (a, v) in limit {
                c.props.0.set(&format!("use_min_{a}"), true);
                c.props.0.set(&format!("use_max_{a}"), true);
                c.props.0.set(&format!("min_{a}"), at(&v[0]));
                c.props.0.set(&format!("max_{a}"), at(&v[1]));
            }
        })?;
    }
    Ok(())
}
