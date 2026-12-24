//! The cast root's own way: turning round and spinning (`step_turn`, `spin`), walking and tumbling (`walk`, `tumble`), keyed
//! before the gaze is sampled, so the head keeps to its targets through a turn and spots through a spin. The chest, the
//! head, the feet and the hips follow from the plans these return.

use super::clock::Clock;
use super::legs::{ball, leg_bones};
use crate::read::{given, truthy};
use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_base::xf::{Euler, EulerOrder, Matrix3, Vector3};
use mk_build::perform as pf;
use mk_build::perform::air::{tumble_plan, tumble_rotation};
use mk_build::perform::turn::{Leg, TurnPlan, turn_plan};
use mk_build::perform::walk::{WalkPlan, walk_plan};
use mk_ctx::keys::{How, key_prop};
use mk_ctx::rig::bone;
use mk_ctx::{Ctx, Member, Side, Table};
use mk_scene::ObjectId;
use serde_json::{Value, json};

/// A plan of turns, and each foot's own across: what its heel lifts about.
pub struct Turned {
    pub plan: TurnPlan,
    pub across: [Option<Vector3>; 2],
}

/// A plan of a walk, and where each ankle is on the floor at rest, relative to the root.
pub struct Walked {
    pub plan: WalkPlan,
    pub feet: [Option<DVec2>; 2],
}

/// The order of a root's Euler angles; an error names what cannot turn it.
fn euler_order(ctx: &Ctx, root: ObjectId, what: &str, not: &str) -> Result<EulerOrder> {
    let mode = &ctx.sc[root].rotation_mode;
    EulerOrder::from_blender(mode).map_err(|_| anyhow!("{what}: the root {} turns in {mode}, not {not}", ctx.sc.name(root).repr()))
}

/// Where the root stands in the armature's frame, and each ankle's IK bone there as the pose stage put it.
fn stance(ctx: &mut Ctx, m: &Member, own: &Matrix3) -> Result<(Vector3, [Option<Vector3>; 2])> {
    let to_arm = ctx.sc.world(m.arm)?.inverted().ok_or_else(|| anyhow!("{}: her armature is flat", m.name))?;
    let centre = to_arm * ctx.sc.world(m.root)?.translation();
    let mut feet = [None; 2];
    for s in Side::BOTH {
        if let Some(ik) = m.bones.get(&s.of("leg_ik")) {
            let set = m.base.as_ref().and_then(|b| b.feet[s]).unwrap_or_default();
            feet[s as usize] = Some(Vector3::from(bone(&ctx.sc, m.arm, ik)?.head_local) + *own * set);
        }
    }
    Ok((centre, feet))
}

fn plan_point(p: Vector3, centre: Vector3) -> DVec2 {
    DVec2::new(f64::from(p[0]) - f64::from(centre[0]), f64::from(p[1]) - f64::from(centre[1]))
}

/// The world's turn undone by the root's parent: what its keys are in.
fn parent_turn(ctx: &mut Ctx, root: ObjectId) -> Result<Matrix3> {
    match ctx.sc.parent(root) {
        Some(p) => Ok(ctx.sc.world(p)?.to_3x3().normalized()),
        None => Ok(Matrix3::IDENTITY),
    }
}

fn inverse(m: Matrix3) -> Result<Matrix3> {
    m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

/// `step_turn` and `spin`: the root's yaw, and its travel for turns that `move` and spins on the ground (about the toes of a
/// foot). A spin is in the air where `air` spans or `rise` lift the body.
pub fn turn(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock, info: &mut Table) -> Result<Option<Turned>> {
    let (turns, spins) = (given(spec, "step_turn"), given(spec, "spin"));
    if turns.is_none() && spins.is_none() {
        return Ok(None);
    }
    let at = format!("perform.{}", m.name);
    let turns = match turns {
        None => &[][..],
        Some(Value::Array(a)) => a,
        Some(_) => bail!("{at}.step_turn: a list of turns [{{t, deg, dur, first, lift, dip, move}}]"),
    };
    let one;
    let spins: &[Value] = match spins {
        None => &[],
        Some(Value::Array(a)) => a,
        Some(v) => {
            one = [v.clone()];
            &one
        }
    };
    let what = format!("{at}: step_turn / spin");
    if m.root == m.arm {
        bail!("{what}: the member has no root object to turn");
    }
    euler_order(ctx, m.root, &what, "in Euler angles")?;
    let own = ctx.sc.world(m.arm)?.to_3x3().normalized(); // the character's frame before the turns
    let back = inverse(own)?;
    let (centre, ankles) = stance(ctx, m, &back)?;
    let mut legs = [Leg::default(); 2];
    let mut across = [None; 2];
    for s in Side::BOTH {
        let Some(p) = ankles[s as usize] else { continue };
        let leg = &mut legs[s as usize];
        leg.foot = Some(plan_point(p, centre));
        // the point a spin on this foot turns on: the ball of the foot where its toes bend, else their tip
        let toe = ball(ctx, m, s)?.or_else(|| ["toe_ik", "toe"].iter().find_map(|k| m.bones.get(&s.of(k)).map(str::to_owned)));
        let Some(toe) = toe else { continue };
        let ankle = Vector3::from(bone(&ctx.sc, m.arm, m.bones.side("leg_ik", s)?)?.head_local);
        let d = Vector3::from(bone(&ctx.sc, m.arm, &toe)?.head_local) - ankle;
        if d.to_2d().length() > 1e-6 {
            across[s as usize] = Some(Vector3::new(-d[1], d[0], 0.0).normalized());
            let out = m.base.as_ref().and_then(|b| b.toes[s]).unwrap_or(0.0).to_radians();
            let xy = mk_base::xf::Matrix2::rotation(out) * d.to_2d(); // turned out as posed
            leg.toe = Some(DVec3::new(xy[0].into(), xy[1].into(), -f64::from(d[2])));
        }
    }
    let wrong = |e: anyhow::Error| {
        let key = if e.to_string().starts_with("spin") { "spin" } else { "step_turn" };
        anyhow!("{at}.{key}: {e}")
    };
    let aloft = match spins {
        [] => None,
        _ => Some(pf::aloft(&clock.ts, given(spec, "air"), given(spec, "rise")).map_err(wrong)?),
    };
    let whole = ["leg", "knee", "ankle"].iter().all(|b| Side::BOTH.iter().all(|s| m.bones.has(&s.of(b))));
    if !spins.is_empty() && whole {
        // a spin on a foot keeps that leg as straight as it stands
        let bones = leg_bones(ctx, m, &own, &format!("{at}.spin"))?;
        legs.iter_mut().zip(bones).for_each(|(l, b)| l.hip = Some(b.hip));
    }
    let plan = turn_plan(&clock.ts, turns, spins, &legs, aloft.as_deref()).map_err(wrong)?;

    let parent = inverse(parent_turn(ctx, m.root)?)?;
    let loc0 = Vector3::from(ctx.sc.object(m.root).location);
    let shift = |s: DVec2| loc0 + parent * (own * Vector3::from([s.x, s.y, 0.0])); // as the steps carry it
    let locs: Vec<Vector3> = plan.body.iter().map(|b| shift(b.shift)).collect();
    let moved: Vec<usize> =
        (0..3).filter(|&i| locs.iter().any(|v| (f64::from(v[i]) - f64::from(loc0[i])).abs() > 1e-9)).collect();
    let name = ctx.sc.name(m.root).to_owned();
    for (path, i) in std::iter::once(("rotation_euler", 2)).chain(moved.iter().map(|i| ("location", *i))) {
        let same = |k: &Table| {
            k.get("target").is_some_and(|t| t == name.as_str())
                && k.get("prop").is_some_and(|p| p == path)
                && k.get("index").and_then(Value::as_i64).unwrap_or(0) == i as i64
        };
        if ctx.entries("key").any(same) {
            bail!("{at}: a [[key]] also keys {} {path}[{i}], which the turns key: keep one of them", name.repr());
        }
        if ctx.sc.fcurve(m.root, path, i as i32).is_some() {
            bail!("{at}: {} {path}[{i}] is already keyed by an earlier stage", name.repr());
        }
    }
    let yaw0 = ctx.sc.object(m.root).rotation_euler[2];
    let yaw: Vec<f64> = plan.body.iter().map(|b| yaw0 + b.yaw).collect();
    key_prop(&mut ctx.sc, m.root, "rotation_euler", 2, &clock.frames, &yaw, How::LINEAR)?;
    for i in moved {
        let v: Vec<f64> = locs.iter().map(|v| v[i].into()).collect();
        key_prop(&mut ctx.sc, m.root, "location", i as i32, &clock.frames, &v, How::LINEAR)?;
    }
    let deg = py_round(plan.body.last().map_or(0.0, |b| b.yaw.to_degrees()), 1);
    if !turns.is_empty() {
        let lead = plan.body.iter().filter(|b| b.own == 0.0).map(|b| b.chest.abs().to_degrees()).fold(0.0, f64::max);
        let feet: Vec<&str> = Side::BOTH.into_iter().filter(|s| plan.feet[*s as usize].is_some()).map(Side::letter).collect();
        let gap = plan.gap.is_finite().then(|| py_round(plan.gap * 1000.0, 1));
        let told = json!({"turns": turns.len(), "deg": deg, "chest_lead_deg": py_round(lead, 1), "feet": feet, "feet_gap_mm": gap});
        info.insert("step_turn".into(), told);
    }
    if !spins.is_empty() {
        info.insert("spin".into(), json!({"spins": plan.spins, "deg": deg}));
    }
    Ok(Some(Turned { plan, across }))
}

/// `walk` and `tumble`: the root's travel (a walk's body, its hops' heights) and its turns in the air about the hips. A
/// [[key]] on the root's location or rotation adds on top only when it is `relative`.
pub fn walk(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock, turned: bool, info: &mut Table) -> Result<Option<Walked>> {
    let (walk, tumble) = (given(spec, "walk"), given(spec, "tumble"));
    if walk.is_none() && tumble.is_none() {
        return Ok(None);
    }
    let at = format!("perform.{}", m.name);
    if turned {
        bail!(
            "{at}: walk / tumble and step_turn / spin all move the root, and a turn inside a walk is not supported: face the walk \
             with [[cast]] yaw, or give step_turn / spin without a walk or tumble"
        );
    }
    let what = format!("{at}: walk / tumble");
    if m.root == m.arm {
        bail!("{what}: the member has no root object to move");
    }
    let order = euler_order(ctx, m.root, &what, "Euler angles")?;
    refuse_keys(ctx, m.root, &at, "walk / tumble key", "(offsets on top of the walk)")?;
    let own = ctx.sc.world(m.arm)?.to_3x3().normalized(); // the character's frame at rest
    let back = inverse(own)?;
    let (centre, ankles) = stance(ctx, m, &back)?;
    let mut off = vec![DVec3::ZERO; clock.len()]; // the root's offset in the character's axes
    let mut out = None;
    if let Some(w) = walk {
        let w = w.as_object().ok_or_else(|| anyhow!("{at}.walk: a table {{steps, hops, stride, ...}}"))?;
        let feet = ankles.map(|p| p.map(|p| plan_point(p, centre)));
        let plan = walk_plan(&clock.ts, w, &feet).map_err(|e| anyhow!("{at}.walk: {e}"))?;
        off.iter_mut().zip(&plan.body).for_each(|(o, b)| *o += b.shift.extend(b.height));
        let sides: Vec<&str> = Side::BOTH.into_iter().filter(|s| feet[*s as usize].is_some()).map(Side::letter).collect();
        let metres = plan.body.last().map_or(0.0, |b| b.shift.length());
        let hop = plan.body.iter().map(|b| b.height).fold(f64::NEG_INFINITY, f64::max);
        info.insert(
            "walk".into(),
            json!({"steps": plan.steps, "hops": plan.hops, "feet": sides, "metres": py_round(metres, 3),
                   "hop_mm": py_round(hop * 1000.0, 1)}),
        );
        out = Some(Walked { plan, feet });
    }
    let mut turns: Option<Vec<Matrix3>> = None;
    if let Some(t) = tumble {
        let one;
        let list = match t {
            Value::Array(a) => a,
            v => {
                one = vec![v.clone()];
                &one
            }
        };
        let plan = tumble_plan(&clock.ts, list).map_err(|e| anyhow!("{at}.tumble: {e}"))?;
        let hips = Vector3::from(bone(&ctx.sc, m.arm, m.bones.need("center")?)?.head_local) - centre; // from the root
        let rot: Vec<Matrix3> = plan.iter().map(|a| tumble_rotation(*a).into()).collect();
        for (o, r) in off.iter_mut().zip(&rot) {
            *o += DVec3::from(hips - *r * hips); // turned about the hips, not the feet
        }
        let axes = ["flip", "cartwheel", "twist"].into_iter().enumerate();
        let told = axes.filter(|(i, _)| plan.iter().any(|a| a[*i] != 0.0));
        let last = plan.last().copied().unwrap_or_default();
        info.insert("tumble".into(), told.map(|(i, n)| (n.to_owned(), json!(py_round(last[i].to_degrees(), 1)))).collect::<Table>().into());
        turns = Some(rot);
    }
    let held = parent_turn(ctx, m.root)?;
    let parent = inverse(held)?;
    let loc0 = Vector3::from(ctx.sc.object(m.root).location);
    let locs: Vec<Vector3> = off.iter().map(|o| loc0 + parent * (own * Vector3::from(*o))).collect();
    for i in 0..3 {
        let v: Vec<f64> = locs.iter().map(|v| v[i].into()).collect();
        key_prop(&mut ctx.sc, m.root, "location", i as i32, &clock.frames, &v, How::LINEAR)?;
    }
    if let Some(turns) = turns {
        let stood = ctx.sc.world(m.root)?.to_3x3().normalized(); // the root's turn in the world at rest
        let mut before = Euler { angles: ctx.sc.object(m.root).rotation_euler.map(|x| x as f32), order };
        let mut angles = Vec::with_capacity(turns.len());
        for r in turns {
            let world = own * r * back * stood; // the character's turn, in the world
            before = (parent * world).to_euler(order, Some(before));
            angles.push(before.angles);
        }
        for i in 0..3 {
            let v: Vec<f64> = angles.iter().map(|a| a[i].into()).collect();
            key_prop(&mut ctx.sc, m.root, "rotation_euler", i as i32, &clock.frames, &v, How::LINEAR)?;
        }
    }
    Ok(out)
}

/// Refuses a [[key]] that keys the root's place or turn outright, which `who` ("walk / tumble key") do.
pub fn refuse_keys(ctx: &Ctx, root: ObjectId, at: &str, who: &str, more: &str) -> Result<()> {
    let name = ctx.sc.name(root);
    for k in ctx.entries("key") {
        let prop = k.get("prop").and_then(Value::as_str).unwrap_or("");
        let on = k.get("target").is_some_and(|t| t == name) && ["location", "rotation_euler"].contains(&prop);
        if on && !k.get("relative").is_some_and(truthy) {
            let more = if more.is_empty() { String::new() } else { format!(" {more}") };
            bail!("{at}: a [[key]] keys {} {prop} outright, which {who}: give it `relative = true`{more}", name.repr());
        }
    }
    Ok(())
}
