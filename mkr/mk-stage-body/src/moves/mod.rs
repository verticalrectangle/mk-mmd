//! moves: `[[move.<cast>]]` (docs/design.md: Moves) compiled by [`mk_build::moves`] into the tables the pose and perform
//! stages read: the hand keys into `[pose.<cast>.hands.L/R] keys` (their goals riding the chest, so leans, tilts and sways
//! carry them) with the `ik` keys of a hand a `free` move lets go; lean, tilt, turn and head keys, twitches, expressions,
//! legs and mouth into `[perform.<cast>]`. The pose stage calls [`apply`] first and [`attach_held`] last.

mod member;

pub(crate) use member::arm_rest;
pub use member::{chest_of, marks};

use crate::own_number;
use crate::read::truthy;
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, Style, dumps};
use mk_base::xf::{EulerOrder, Matrix4};
use mk_build::lanes;
use mk_build::moves::{self as mv, tables};
use mk_ctx::{Ctx, HeldProp, MovePlan, MoveProp, Named, Report, Side, Sides, Table, targets};
use mk_ctx::rig::attach_to_bone;
use mk_scene::{ObjectId, Request, Then};
use serde_json::{Map, Value, json};

/// The clip seconds of the project's beats and downbeats; none without a timeline.
fn beats(ctx: &Ctx) -> Result<(Vec<f64>, Vec<f64>)> {
    let path = ctx.path(mk_ctx::ctx::TIMELINE);
    if !mk_base::reads::is_file(&path) {
        return Ok(Default::default());
    }
    let tl = mk_base::pyjson::read(&path)?;
    let list = |k: &str| tl.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect();
    Ok((list("beats"), list("downbeats")))
}

/// The props the member's gag and mosh moves hold (`prop`, a wotagei's `props = {L, R}`). A held prop rides the member, so
/// nothing of its own places it.
fn held_props(ctx: &Ctx, name: &str, entries: &[Value]) -> Result<Named<MoveProp>> {
    let mut out = Named::default();
    for e in entries.iter().filter_map(Value::as_object) {
        let both = e.get("props").and_then(Value::as_object).into_iter().flat_map(Map::values);
        for prop in e.get("prop").into_iter().chain(both).filter_map(Value::as_str) {
            if out.contains(prop) {
                continue;
            }
            let Some(p) = ctx.props.get(prop) else {
                let mut have: Vec<&str> = ctx.props.names().collect();
                have.sort_unstable();
                let have = if have.is_empty() { "none".to_owned() } else { have.join(", ") };
                bail!("move.{name}: prop {} is no [[prop]] (props: {have})", prop.repr());
            };
            let spec = ctx.entries("prop").rfind(|s| s.get("name").and_then(Value::as_str) == Some(prop));
            let own = ["attach", "wear", "anchor_to", "place"];
            if let Some(own) = own.into_iter().find(|k| spec.and_then(|s| s.get(*k)).is_some_and(truthy)) {
                bail!(
                    "move.{name}: prop {} is held by a move and has `{own}` of its own: the move puts it in her hand (or on \
                     her chest)",
                    prop.repr()
                );
            }
            let corner = |k: &str| p.card.get("bounds")?.get(k).and_then(|v| mk_ctx::prop::vec3(v).ok());
            let corner = |k: &str| corner(k).map(DVec3::from);
            let bounds = corner("min").zip(corner("max"));
            let card_use = p.card.get("use").and_then(Value::as_object).cloned().unwrap_or_default();
            out.insert(prop, MoveProp { card_use, bounds, scale: ctx.sc[p.root].scale[0] });
        }
    }
    Ok(out)
}

/// The number `key` of a table.
fn float_or(t: &Table, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| v.as_f64().ok_or_else(|| anyhow!("{key} = {}: expected a number", v.repr())))
}

/// The entries with their lanes and their targets read: hits into clip seconds, a `target` into the member's own frame as it
/// stands now.
fn read_entries(ctx: &mut Ctx, name: &str, root: ObjectId, entries: &[Value]) -> Result<Vec<Value>> {
    let lane = |e: &Value| ["hits", "accents"].iter().any(|k| e.get(*k).is_some_and(Value::is_object));
    let file = ctx.data.get("audio").and_then(|a| a.get("hits")?.as_str()).filter(|f| !f.is_empty()).map(|f| ctx.path(f));
    let hits = match file.filter(|_| entries.iter().any(lane)) {
        Some(f) => Some(lanes::load(&f)?),
        None => None,
    };
    let mut out = Vec::with_capacity(entries.len());
    for (i, e) in entries.iter().enumerate() {
        let Value::Object(t) = e else {
            out.push(e.clone());
            continue;
        };
        let at = format!("move.{name}[{i}] ({})", t.get("name").map_or_else(|| "None".into(), Repr::repr));
        let mut t = tables::read_lanes(t, &at, hits.as_ref())?.into_owned();
        if let Some(target) = t.get("target").filter(|v| !v.is_null()).cloned() {
            let p = targets::point(ctx, &target).map_err(|e| anyhow!("{at} target: {e}"))?;
            let own = ctx.sc.world(root)?.inverted().ok_or_else(|| anyhow!("{at} target: her root is flat"))? * p;
            t.insert("target".into(), json!(own.to_f64().map(|c| py_round(c, 4))));
        }
        out.push(t.into());
    }
    Ok(out)
}

/// The keys of a member's moves, `strips` where the motion strips have the hands let go to them (left, right).
pub fn compile_plan(plan: &MovePlan, strips: [Option<&mv::Strip>; 2]) -> Result<mv::Compiled> {
    let props: Table = plan
        .props
        .iter()
        .map(|(n, p)| {
            let bounds = p.bounds.map(|(lo, hi)| json!({"min": lo.to_array(), "max": hi.to_array()}));
            (n.to_owned(), json!({"use": p.card_use, "bounds": bounds, "scale": p.scale}))
        })
        .collect();
    mv::compile(
        &plan.entries,
        &mv::Stage {
            marks: &plan.marks,
            beats: &plan.beats,
            downbeats: &plan.downbeats,
            yaw: plan.yaw,
            clear: Some(&*plan.clear),
            cloth: Some(&*plan.cloth),
            strip: strips,
            winks: plan.winks.as_ref().map(|w| w.0.each_ref().map(String::as_str)),
            props: &props,
        },
    )
}

/// How the moves hold their props, from [`mv::Compiled::held`].
fn held_of(held: &Table) -> Named<HeldProp> {
    let frame = |v: &Value| -> Matrix4 {
        let x = |v: &Value| v.as_f64().unwrap_or(0.0);
        let mut m = Matrix4::from([[0.0f64; 4]; 4]);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = x(&v[0][i][j]) as f32;
            }
            m[i][3] = x(&v[1][i]) as f32;
        }
        m[3][3] = 1.0;
        m
    };
    let mut out = Named::default();
    for (prop, h) in held {
        let how = match h["side"].as_str().and_then(Side::read) {
            Some(side) if h["bone"] == "wrist" => HeldProp::Wrist { side, rel: frame(&h["rel"]) },
            _ => HeldProp::Chest { pose: frame(&h["pose"]) },
        };
        out.insert(prop.as_str(), how);
    }
    out
}

/// A table inside a table, made when it is not there.
fn sub<'a>(t: &'a mut Table, key: &str) -> Result<&'a mut Table> {
    let v = t.entry(key).or_insert_with(|| Value::Object(Table::new()));
    v.as_object_mut().ok_or_else(|| anyhow!("{key}: expected a table"))
}

/// Lays every member's compiled moves into the pose and perform tables of `ctx.data` (a gag move's legs and mouth too), and
/// sets the root properties of the props they fire (a carrot's bites).
pub fn apply(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let all = match ctx.data.get("move") {
        None => return Ok(out),
        Some(Value::Object(t)) => t.clone(),
        Some(v) if !truthy(v) => return Ok(out),
        Some(_) => bail!("[[move.<cast>]]: expected entries named after cast members"),
    };
    let mut clock = None;
    for (name, entries) in &all {
        let Some(m) = ctx.cast.get(name) else {
            let mut have: Vec<&str> = ctx.cast.names().collect();
            have.sort_unstable();
            bail!("[[move.{name}]]: no cast member {} (cast: {})", name.repr(), have.join(", "));
        };
        let (root, chest) = (m.root, chest_of(&m.bones));
        let (beats, downbeats) = match &clock {
            Some(c) => c,
            None => clock.insert(beats(ctx)?),
        };
        let yaw = f64::from(ctx.sc.world(root)?.to_euler(EulerOrder::Xyz, None).angles[2]).to_degrees();
        let entries = entries.as_array().ok_or_else(|| anyhow!("[[move.{name}]]: expected an array of tables"))?;
        let entries = read_entries(ctx, name, root, entries)?;
        let body = member::read(ctx, name)?;
        let mut plan = MovePlan {
            marks: body.marks,
            beats: beats.clone(),
            downbeats: downbeats.clone(),
            yaw,
            clear: body.clear,
            cloth: body.cloth,
            winks: body.winks,
            props: held_props(ctx, name, &entries)?,
            free: Sides::default(),
            held: Named::default(),
            entries,
        };
        let res = compile_plan(&plan, [None; 2]).map_err(|e| anyhow!("move.{name}: {e}"))?;
        for e in plan.entries.iter().filter_map(Value::as_object).filter(|e| e.get("name").is_some_and(|n| n == "free")) {
            let side = e.get("hand").and_then(Value::as_str).map_or(Some(Side::R), Side::read);
            if let Some(side) = side {
                let t = float_or(e, "t", 0.0)?;
                plan.free[side].push((t, t + float_or(e, "dur", 1.0)?));
            }
        }
        plan.held = held_of(&res.held);
        let report = lay(ctx, name, chest, plan.entries.len(), &res)?;
        ctx.cast.get_mut(name).expect("read above").moves = Some(plan);
        let mut told = report.clone();
        told.remove("places");
        ctx.log(format_args!("moves {name} {}", dumps(&Value::Object(told), Style::PLAIN)?));
        out.insert(name.clone(), report.into());
    }
    Ok(out)
}

/// Writes a member's compiled moves into her tables; her part of the report.
fn lay(ctx: &mut Ctx, name: &str, chest: &str, entries: usize, res: &mv::Compiled) -> Result<Table> {
    let pose = sub(sub(&mut ctx.data, "pose")?, name)?;
    for (side, keys) in Side::BOTH.into_iter().zip(&res.hands) {
        if keys.is_empty() {
            continue;
        }
        let s = side.letter();
        let hand = sub(sub(pose, "hands")?, s)?;
        if ["at", "keys", "grip", "rest", "ik"].iter().any(|k| hand.contains_key(*k)) {
            bail!("[pose.{name}.hands.{s}] places that hand and [[move.{name}]] moves it");
        }
        hand.insert("keys".into(), tables::hand_keys(name, keys, chest).into());
        hand.entry("ride").or_insert_with(|| format!("cast:{name}.{chest}").into());
        let ik = &res.ik[side as usize];
        if !ik.is_empty() {
            hand.insert("ik".into(), json!(ik));
        }
    }
    let perf = sub(sub(&mut ctx.data, "perform")?, name)?;
    for (key, keys) in mv::BODY.into_iter().zip(&res.body).filter(|(_, k)| !k.is_empty()) {
        if perf.get(key).is_some_and(truthy) {
            bail!("[perform.{name}] {key} and [[move.{name}]] both key it");
        }
        perf.insert(key.into(), json!(keys));
    }
    let twitch = res.twitch.iter().map(|t| json!({"bones": ["head"], "deg": t.deg, "axis": t.axis, "dur": t.dur, "t": t.t}));
    let faces = res.expressions.iter().map(|(m, k)| json!({"morph": m, "keys": k}));
    for (key, more) in [("twitch", twitch.collect::<Vec<_>>()), ("expressions", faces.collect())] {
        if !more.is_empty() {
            match perf.entry(key).or_insert_with(|| Value::Array(Vec::new())) {
                Value::Array(a) => a.extend(more),
                v => *v = more.into(),
            }
        }
    }
    mv::join_legs(perf, res.perform.clone()).map_err(|e| anyhow!("[perform.{name}] {e}"))?;
    for (prop, values) in &res.props {
        let root = ctx.props.get(prop).ok_or_else(|| anyhow!("move.{name}: no prop {}", prop.repr()))?.root;
        for (key, v) in values.as_object().into_iter().flatten() {
            own_number(&mut ctx.sc, root, key, v.as_f64().unwrap_or(0.0));
        }
    }
    let sides = |f: &dyn Fn(usize) -> Option<Value>| -> Table {
        Side::BOTH.into_iter().filter_map(|s| Some((s.letter().to_owned(), f(s as usize)?))).collect()
    };
    let places = |k: usize| {
        let of = res.places[k].iter().map(|(n, p)| {
            (n.clone(), json!({"moved_mm": p.moved_mm, "wrist_deg": p.wrist_deg, "twist_deg": p.twist_deg}))
        });
        Some(Value::Object(of.collect()))
    };
    let mut out = Table::new();
    out.insert("moves".into(), entries.into());
    out.insert("hand_keys".into(), sides(&|k| Some(res.hands[k].len()).filter(|n| *n > 0).map(Value::from)).into());
    out.insert("free".into(), sides(&|k| Some(res.ik[k].len()).filter(|n| *n > 0).map(|n| (n / 4).into())).into());
    out.insert("expressions".into(), res.expressions.len().into());
    out.insert("twitches".into(), res.twitch.len().into());
    out.insert("places".into(), sides(&places).into());
    if !res.perform.is_empty() {
        let mut keys: Vec<&String> = res.perform.keys().collect();
        keys.sort_unstable();
        out.insert("perform".into(), json!(keys));
    }
    if !res.held.is_empty() {
        out.insert("held".into(), res.held.iter().map(|(p, h)| (p.clone(), h["bone"].clone())).collect::<Table>().into());
    }
    if !res.props.is_empty() {
        out.insert("props".into(), res.props.clone().into());
    }
    Ok(out)
}

/// Bone-parents the props the members' moves hold: one in a fist to the wrist of its hand, placed as the moves have it in the
/// hand's frame; a hugged one to the chest as it stands in the settled pose, where the hands' goals that ride the chest are
/// read too. {prop: "<cast>:<bone>"}.
pub fn attach_held(ctx: &mut Ctx) -> Result<Table> {
    let mut done = Table::new();
    let settled = ctx.settled() as f64;
    let Ctx { sc, cast, props, .. } = ctx;
    for (name, m) in cast.iter() {
        let Some(plan) = &m.moves else { continue };
        for (prop, how) in plan.held.iter() {
            let root = props.get(prop).ok_or_else(|| anyhow!("move.{name}: no prop {}", prop.repr()))?.root;
            let scale = plan.props.get(prop).map_or(1.0, |p| p.scale);
            let flat = || anyhow!("move.{name}: prop {}: the bone it rides is flat", prop.repr());
            let (bone, rel) = match how {
                HeldProp::Wrist { side, rel } => {
                    let bone = m.bones.side("wrist", *side)?;
                    let wrist = sc.world(m.arm)? * mk_ctx::rig::rest(sc, m.arm, bone)?;
                    let palm = mk_ctx::rig::palm_normal(sc, m, *side)?;
                    let at = tables::in_hand(&wrist, palm, rel.to_3x3(), rel.translation(), scale);
                    (bone, at.ok_or_else(flat)?)
                }
                HeldProp::Chest { pose } => {
                    let bone = m.bones.need(chest_of(&m.bones))?;
                    let mut req = Request::new();
                    req.world(m.arm).world(m.root).bones(m.arm, &[bone], true, false, false);
                    let got = sc.sample_as(&req, &[settled], Then::Back, false)?;
                    let head = got.matrix_world(m.arm)?[0] * got.bones(m.arm)?.matrix[0];
                    let at = head.inverted().ok_or_else(flat)? * got.matrix_world(m.root)?[0];
                    let place = Matrix4::from_translation(pose.translation());
                    (bone, at * place * pose.to_3x3().to_4x4() * Matrix4::scale(scale, None))
                }
            };
            attach_to_bone(sc, root, m.arm, bone, &rel)?;
            done.insert(prop.to_owned(), format!("{name}:{bone}").into());
        }
    }
    Ok(done)
}

/// Reads the members' bodies again for the moves already compiled: a recorded state has none (`mk_ctx::state`).
pub fn read_bodies(ctx: &mut Ctx) -> Result<()> {
    let names: Vec<String> = ctx.cast.iter().filter(|(_, m)| m.moves.is_some()).map(|(n, _)| n.to_owned()).collect();
    for name in names {
        let body = member::read(ctx, &name)?;
        if let Some(plan) = ctx.cast.get_mut(&name).and_then(|m| m.moves.as_mut()) {
            (plan.clear, plan.cloth) = (body.clear, body.cloth);
        }
    }
    Ok(())
}
