//! A member on the threads of a `library:marionette` prop (docs/design.md: Marionettes; the maths is
//! [`mk_build::marionette`]). [`prepare`] runs before the gaze is sampled (so she can look up at the cross): it reads her
//! settled pose, puts the cross over her head and the leg bar in front of her and keys them, ties the threads' ends to her
//! bones and gives her channels. [`hands`] runs after the strum: it turns the worn guitar with the hand bar, swings a hand
//! whose thread is cut on its arm, and keys the hand bar to follow the picking hand (the thread does the strumming). The
//! threads themselves are drawn by the marionette stage, once everything is keyed.

use super::clock::Clock;
use super::strum::to_quaternion;
use super::swing::{carrier, keyed};
use super::travel::refuse_keys;
use crate::read::{given, num, point, tables, truthy};
use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, from_toml};
use mk_base::timeline;
use mk_base::xf::{Euler, EulerOrder, Matrix3, Matrix4, Quaternion, Vector3};
use mk_build::marionette::arm::RestArm;
use mk_build::marionette::free::Phase;
use mk_build::marionette::threads::{self as th, Carried, Drop, ENDS, Frames, Goal, Moves, Skin};
use mk_build::marionette::world::{Aims, Arm, Played, ReachAim, Rig, SeatAim, world_plan};
use mk_build::marionette::{Arms, Body, Leg, PARTS, Part, Plan, SLACK_BACK, body_plan, check, cross_plan};
use mk_build::pose_math::armtwist::palm_down;
use mk_ctx::keys::{How, continuous, key_bone_arm, key_prop, key_vec};
use mk_ctx::prop::vec3;
use mk_ctx::rig::{bone, rest};
use mk_ctx::{Ctx, Member, Prop, Side, Table, Target};
use mk_scene::{Object, ObjectId, Request, Sample, Scene, Then};
use serde_json::{Value, json};
use std::collections::HashSet;

/// The bones the threads are tied to, or that place them.
const NEEDED: [&str; 12] = [
    "head", "upper_body2", "wrist.L", "wrist.R", "knee.L", "knee.R", "arm.L", "arm.R", "leg.L", "leg.R", "ankle.L", "ankle.R",
];
/// What a marionette that lies, flies or falls needs besides.
const WORLD: [&str; 12] = [
    "center", "elbow.L", "elbow.R", "wrist.L", "wrist.R", "index1.L", "little1.L", "middle1.L", "shoulder.L", "shoulder.R",
    "leg_ik.L", "leg_ik.R",
];

/// Her on her threads.
pub struct Mario {
    plan: Plan,
    prop: Prop,
    /// Her frame at the settled pose, no scale (x her left, y behind her, z up), and its turn.
    frame: Matrix4,
    turn: Quaternion,
    shoulders: [Vector3; 2],
    home: [f64; 3],
    body: Channels,
}

enum Channels {
    Hung(Box<Body>),
    World(Box<(Played, Rig)>),
}

impl Mario {
    pub fn body(&self) -> &Body {
        match &self.body {
            Channels::Hung(b) => b,
            Channels::World(w) => &w.0.body,
        }
    }
}

fn inverse(m: Matrix4) -> Result<Matrix4> {
    m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

/// The card's numbers under `marionette`.
pub fn card(p: &Prop) -> &Value {
    &p.card["marionette"]
}

pub fn anchor(p: &Prop, part: Part) -> Result<Vector3> {
    vec3(&card(p)["anchors"][part.name()]["point"])
}

pub fn bar(ctx: &Ctx, p: &Prop, which: &str) -> Result<ObjectId> {
    ctx.sc.get(card(p)["bars"][which].as_str().unwrap_or(""))
}

/// A member's marionette table checked, and its prop; None without one.
pub fn read(ctx: &mut Ctx, m: &Member, spec: &Table) -> Result<Option<(Plan, Prop)>> {
    let Some(t) = given(spec, "marionette").and_then(Value::as_object) else { return Ok(None) };
    let at = format!("perform.{}.marionette", m.name);
    let beats = match ctx.timeline(t, &at) {
        Ok(tl) => timeline::beats(&tl).0,
        Err(e) if ["rock", "tilt", "turn", "sway", "knees"].iter().any(|k| t.get(*k).is_some_and(Value::is_object)) => {
            return Err(e);
        }
        Err(_) => Vec::new(),
    };
    let own = mk_base::pyjson::to_toml(&Value::Object(t.clone())).ok_or_else(|| anyhow!("{at}: a table"))?;
    let mut plan = check::normalize(&own, &beats).map_err(|e| {
        if e.to_string().starts_with("marionette") { anyhow!("perform.{}.{e}", m.name) } else { anyhow!("{at}: {e}") }
    })?;
    let Some(prop) = ctx.props.get(&plan.prop).filter(|p| p.card.contains_key("marionette")).cloned() else {
        bail!("{at}: prop = {} is no library:marionette prop (props: {})", plan.prop.repr(), ctx.props.sorted());
    };
    if plan.control && !plan.world.free {
        // on a control: the threads it has; the others never drawn
        if let Some(have) = card(&prop)["threads"].as_array() {
            plan.parts = PARTS.into_iter().filter(|p| have.iter().any(|h| h == p.name())).collect();
        }
    }
    Ok(Some((plan, prop)))
}

/// A place and a turn from a matrix, its scale left out.
pub fn frame_of(m: &Matrix4) -> (Matrix4, Quaternion) {
    let (loc, rot, _) = m.decompose();
    (Matrix4::from_translation(loc) * rot.to_matrix().to_4x4(), rot)
}

/// The heads of her bones at the settled pose in her frame.
pub struct Settled<'a> {
    pub m: &'a Member,
    pub got: &'a Sample,
    pub row: usize,
    pub into: Matrix4,
    pub world: Matrix4,
}

impl Settled<'_> {
    pub fn has(&self, sem: &str) -> bool {
        self.m.bones.has(sem)
    }

    pub fn at(&self, sem: &str) -> Result<Vector3> {
        let b = self.got.bones(self.m.arm)?;
        let head = b.head[self.row * b.names.len() + b.index(self.m.bones.need(sem)?)?];
        Ok(self.into * (self.world * Vector3::from(head)))
    }
}

/// Keys the cross and the leg bar over her, ties the threads to her and gives her channels. None without a `marionette`
/// table, and for a member with no control (tails alone: the threads are tied to her, nothing of her is keyed).
pub fn prepare(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock) -> Result<Option<Mario>> {
    let Some((plan, prop)) = read(ctx, m, spec)? else { return Ok(None) };
    let at = format!("perform.{}.marionette", m.name);
    let missing: Vec<&str> = NEEDED.into_iter().filter(|b| !m.bones.has(b)).collect();
    if !missing.is_empty() {
        bail!("{at}: the model has no {} bone (the threads are tied there)", missing.join(", "));
    }
    let in_world = plan.control && plan.world.on;
    let settled = ctx.settled() as f64;
    let mut names: Vec<&str> = NEEDED.iter().filter_map(|b| m.bones.get(b)).collect();
    let mut aims = None;
    let mut req = Request::new();
    if in_world {
        // her root's parent, and the aims' walk over the frames
        names.extend(WORLD.iter().filter_map(|b| m.bones.get(b)));
        if let Some(p) = ctx.sc.parent(m.root) {
            req.world(p);
        }
        aims = Some(Aiming::read(ctx, m, &plan, &mut req)?);
    }
    names.sort_unstable();
    names.dedup();
    req.world(m.root).world(m.arm).world(prop.root).bones(m.arm, &names, false, true, false);
    let mut frames = if in_world { clock.frames.clone() } else { Vec::new() };
    frames.push(settled); // the settled pose: the last row
    let got = ctx.sc.sample(&req, &frames, Then::Back)?;
    let row = frames.len() - 1;
    let (frame, turn) = frame_of(&got.matrix_world(m.root)?[row]);
    let into = inverse(frame)?;
    let world = got.matrix_world(m.arm)?[row];
    let her = Settled { m, got: &got, row, into, world };
    let mut heads = std::collections::HashMap::new();
    for b in NEEDED {
        heads.insert(b, her.at(b)?);
    }
    let ends = th::ends(|b| heads[b], Some(plan.crown));
    if !plan.control {
        tie(ctx, m, &prop, &ends, &frame, settled as i32)?; // tails, no control: tied on, drawn after stepped
        return Ok(None);
    }
    let eye = anchor(&prop, Part::Head)?;
    let top = ends[0];
    let home = Vector3::from([
        f64::from(top[0]) - f64::from(eye[0]),
        f64::from(top[1]) - f64::from(eye[1]),
        f64::from(top[2]) + plan.height - f64::from(eye[2]),
    ]);
    let numbers = card(&prop);
    let leg_home = home + vec3(&numbers["leg_bar"]["home"])?;
    let mut legs = Vec::with_capacity(2);
    for s in Side::BOTH {
        let head = |b: &str| Ok::<_, anyhow::Error>(world * Vector3::from(bone(&ctx.sc, m.arm, m.bones.side(b, s)?)?.head_local));
        let (hip, knee, ankle) = (head("leg")?, head("knee")?, head("ankle")?);
        let toe = ["toe", "toe_ik"].iter().find_map(|t| m.bones.get(&s.of(t)));
        let foot = match toe {
            Some(t) => (world * Vector3::from(bone(&ctx.sc, m.arm, t)?.tail_local) - ankle).length(),
            None => 0.14,
        };
        legs.push(Leg { thigh: (knee - hip).length(), shin: (ankle - knee).length(), foot: foot.max(0.08) });
    }
    let legs = [legs[0], legs[1]];
    let half = crate::read::float(&numbers["leg_bar"]["half"])?;
    let cross = cross_plan(&clock.ts, &plan, half);
    let to_prop = got.matrix_world(prop.root)?[row];
    let by = Frames {
        f: frame,
        to_prop: inverse(to_prop)?,
        turn: to_prop.to_quaternion().inverted() * turn,
    };
    let shoulders = [heads["arm.L"], heads["arm.R"]];
    let no_legs = !plan.parts.iter().any(|p| matches!(p, Part::KneeL | Part::KneeR));
    let mut home_at = home.to_f64();
    tie(ctx, m, &prop, &ends, &frame, settled as i32)?;
    let body = if in_world {
        let aims = aims.expect("read above").aims(ctx, &got, &into, row)?;
        let (played, rig) = in_the_world(ctx, m, spec, &plan, &prop, clock, &her, &cross, legs, &ends, &aims, &by, no_legs)?;
        let stood = ctx.sc.frame_current();
        ctx.sc.goto(stood)?; // her new keys applied where the scene stands
        home_at = played.cross.at.pos[0].to_array();
        Channels::World(Box::new((played, rig)))
    } else {
        let body = body_plan(&clock.ts, &plan, &cross, &legs, None);
        let keys = th::bar_keys(&cross, home, leg_home, &by);
        for (which, k) in ["cross", "leg"].into_iter().zip(&keys) {
            let ob = bar(ctx, &prop, which)?;
            key_moves(ctx, ob, k, clock, true)?;
        }
        for which in bars(&prop) {
            let ob = bar(ctx, &prop, &which)?;
            hide(&mut ctx.sc, ob, clock, |i| !cross.shown[i] || (which == "leg" && no_legs))?;
        }
        Channels::Hung(Box::new(body))
    };
    let home = home_at.map(|v| py_round(v, 3));
    Ok(Some(Mario { plan, prop, frame, turn, shoulders, home, body }))
}

fn bars(p: &Prop) -> Vec<String> {
    card(p)["bars"].as_object().into_iter().flat_map(|b| b.keys().cloned()).collect()
}

/// Keys an object's place and turn on every frame; `near`: each turn on the side of the one before.
fn key_moves(ctx: &mut Ctx, ob: ObjectId, k: &Moves, clock: &Clock, near: bool) -> Result<()> {
    ctx.sc.set_rotation_mode(ob, "QUATERNION");
    let at: Vec<[f64; 3]> = k.loc.iter().map(|v| v.to_f64()).collect();
    let mut q: Vec<[f64; 4]> = k.rot.iter().map(|q| q.to_f64()).collect();
    if near {
        continuous(&mut q);
    }
    key_vec(&mut ctx.sc, ob, "location", &clock.frames, &at, How::LINEAR)?;
    key_vec(&mut ctx.sc, ob, "rotation_quaternion", &clock.frames, &q, How::LINEAR)
}

fn hide(sc: &mut Scene, ob: ObjectId, clock: &Clock, hidden: impl Fn(usize) -> bool) -> Result<()> {
    let v: Vec<f64> = (0..clock.len()).map(|i| f64::from(u8::from(hidden(i)))).collect();
    key_prop(sc, ob, "hide_render", 0, &clock.frames, &v, How::CONSTANT)
}

/// The threads' ends, tied to her bones where they meet her at the settled pose.
pub fn tie(ctx: &mut Ctx, m: &Member, prop: &Prop, ends: &[Vector3; 6], frame: &Matrix4, on: i32) -> Result<()> {
    let mut tied = Vec::with_capacity(ends.len());
    for (part, (sem, _)) in PARTS.into_iter().zip(ENDS) {
        let e: ObjectId = ctx.sc.get(&format!("{}_end_{}", prop.name, part.name()))?;
        ctx.sc.set_parent_bone(e, m.arm, m.bones.need(sem)?)?;
        ctx.sc.edit(e).matrix_parent_inverse = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
        tied.push(e);
    }
    // one frame change there and back for all of them: each costs the whole scene
    let stood = ctx.sc.frame_current();
    ctx.sc.goto(on)?;
    for (e, p) in tied.into_iter().zip(ends) {
        ctx.sc.place(e, &Matrix4::from_translation(*frame * *p), None)?;
    }
    ctx.sc.goto(stood)?;
    Ok(())
}

/// The targets of `reach`, `land`, the seat and the scissors, asked for on every frame.
pub struct Aiming {
    /// Each with the empty it rides on her, when it is flown on her.
    pub reach: Vec<(Target, Option<ObjectId>)>,
    pub land: Option<Target>,
    /// The seat's prop and its use point; the scissors' prop.
    pub seat: Option<(ObjectId, Table)>,
    pub scissors: Option<(ObjectId, Option<Vector3>)>,
}

impl Aiming {
    pub fn read(ctx: &mut Ctx, m: &Member, p: &Plan, req: &mut Request) -> Result<Aiming> {
        let w = &p.world;
        let mut reach = Vec::with_capacity(w.reach.len());
        for r in &w.reach {
            let v = from_toml(&r.at);
            let target = Target::read(ctx, &v)?;
            target.ask(req);
            let on = rides(ctx, m, &v, &target);
            if let Some(pv) = on {
                req.world(pv);
            }
            reach.push((target, on));
        }
        let land = w.land.as_ref().map(|l| Target::read(ctx, &from_toml(&l.at))).transpose()?;
        if let Some(t) = &land {
            t.ask(req);
        }
        let (mut seat, mut scissors) = (None, None);
        if w.free {
            if let Some(s) = &w.seat {
                let (name, place) = s.at.split_once(':').unwrap_or((&s.at, ""));
                let Some(p) = ctx.props.get(name) else {
                    bail!("marionette.seat = {}: no prop {} (props: {})", s.at.repr(), name.repr(), ctx.props.sorted());
                };
                req.world(p.root);
                seat = Some((p.root, p.use_point("sit", Some(place).filter(|u| !u.is_empty()))?.clone()));
            }
            if let Some(s) = &w.scissors {
                let Some(p) = ctx.props.get(&s.prop) else {
                    bail!("marionette.scissors.prop = {}: no such prop (props: {})", s.prop.repr(), ctx.props.sorted());
                };
                req.world(p.root);
                let grips = p.uses("grip");
                let g = grips.iter().find(|g| g["name"] == "hold").or(grips.first());
                scissors = Some((p.root, g.and_then(|g| g.get("point")).map(vec3).transpose()?));
            }
        }
        Ok(Aiming { reach, land, seat, scissors })
    }

    /// Where they are in her rest frame (`into` from the world): on every frame but the settled one, its `row` the last.
    fn aims(&self, _ctx: &Ctx, got: &Sample, into: &Matrix4, row: usize) -> Result<Aims> {
        let own = |p: &[Vector3]| -> Vec<DVec3> { p[..row].iter().map(|p| (*into * *p).into()).collect() };
        let mut out = Aims::default();
        for (t, on) in &self.reach {
            let at = own(&t.points(got)?);
            out.reach.push(Some(match on {
                // a target flown on her goes where she goes: where it hangs on her, and its offset from there
                Some(pv) => {
                    let on: Vec<DVec3> = got.matrix_world(*pv)?[..row].iter().map(|w| (*into * w.translation()).into()).collect();
                    let rel = at.iter().zip(&on).map(|(a, b)| *a - *b).collect();
                    ReachAim::OnHer { on, rel }
                }
                None => ReachAim::At(at),
            }));
        }
        if let Some(t) = &self.land {
            out.land = own(&t.points(got)?);
        }
        if let Some((root, u)) = &self.seat {
            let w = got.matrix_world(*root)?[row];
            let hip = w * vec3(u.get("hip").ok_or_else(|| anyhow!("marionette.seat: the seat has no `hip`"))?)?;
            let facing = (w.to_3x3() * u.get("facing").map_or(Ok(Vector3::new(0.0, -1.0, 0.0)), vec3)?).normalized();
            let floor = (w * Vector3::from([0.0, 0.0, num(u, "floor_z", 0.0)?]))[2];
            out.seat = Some(SeatAim {
                hip: (*into * hip).into(),
                facing: (into.to_3x3() * facing).into(),
                floor: (*into * Vector3::new(hip[0], hip[1], floor))[2].into(),
            });
        }
        if let Some((root, grip)) = &self.scissors {
            let w = got.matrix_world(*root)?[row];
            out.scissors = Some((*into * grip.map_or(w.translation(), |g| w * g)).into());
        }
        Ok(out)
    }
}

/// The empty a flown prop rides on her (its `[[flight]]` pivot, parented to her bones or her root).
fn rides(ctx: &Ctx, m: &Member, v: &Value, t: &Target) -> Option<ObjectId> {
    let mut on: Vec<ObjectId> = Vec::new();
    if let Some(p) = v.as_str().and_then(|s| ctx.props.get(s.split(':').next()?)) {
        on.push(p.root);
    }
    match t {
        Target::On { object, .. } | Target::Between { object, .. } | Target::Origin(object) => on.push(*object),
        _ => {}
    }
    on.into_iter().flat_map(|o| &ctx.sc[o].constraints).find_map(|c| {
        let pivot = ctx.sc.find::<Object>(c.target.as_deref()?)?;
        let parent = ctx.sc.parent(pivot)?;
        (parent == m.arm || parent == m.root).then_some(pivot)
    })
}

/// The world plan: her measures, her root keyed (a turn about her hips and a move), the bars, the surface she rests on and
/// where a yank takes her thread.
#[allow(clippy::too_many_arguments)]
fn in_the_world(
    ctx: &mut Ctx,
    m: &Member,
    spec: &Table,
    plan: &Plan,
    prop: &Prop,
    clock: &Clock,
    her: &Settled,
    cross: &mk_build::marionette::Cross,
    legs: [Leg; 2],
    ends: &[Vector3; 6],
    aims: &Aims,
    by: &Frames,
    no_legs: bool,
) -> Result<(Played, Rig)> {
    let name = &m.name;
    let at = format!("perform.{name}.marionette");
    if m.root == m.arm {
        bail!("{at}: she lies, flies and falls by her root, and the member has none to move");
    }
    let mode = ctx.sc[m.root].rotation_mode.clone();
    let order = EulerOrder::from_blender(&mode)
        .map_err(|_| anyhow!("{at}: the root {} turns in {mode}, not Euler angles", ctx.sc.name(m.root).repr()))?;
    if ["walk", "tumble", "step_turn", "spin"].iter().any(|k| given(spec, k).is_some()) {
        bail!(
            "{at}: lie, float, release, land, yank and knot move her root, as walk, tumble, step_turn and spin do: give her one of \
             them (a fall's tumble is `release.tumble`)"
        );
    }
    if ctx.section("pose", name).is_some_and(|p| ["sit", "feet", "hips"].iter().any(|k| given(p, k).is_some())) {
        bail!(
            "{at}: a marionette that lies or flies stands where her threads put her: drop `sit`, `feet` and `hips` from \
             [pose.{name}]"
        );
    }
    refuse_keys(ctx, m.root, &at, "the marionette keys", "")?;
    let need = ["center", "elbow.L", "elbow.R", "wrist.L", "wrist.R", "index1.L", "little1.L", "middle1.L"];
    let shoulders = ["shoulder.L", "shoulder.R"].into_iter().filter(|_| plan.world.free);
    if let Some(b) = need.into_iter().chain(shoulders).find(|b| !her.has(b)) {
        bail!("{at}: the model has no {b} bone (her body and her hands move on it)");
    }
    let turn = (her.into.to_3x3(), her.world.to_3x3());
    let sc = &ctx.sc;
    let still = |b: &str| -> Result<DVec3> {
        Ok((turn.0 * (turn.1 * Vector3::from(bone(sc, m.arm, m.bones.need(b)?)?.head_local))).into())
    };
    let both = |f: &dyn Fn(Side) -> Result<DVec3>| Ok::<_, anyhow::Error>([f(Side::L)?, f(Side::R)?]);
    let now = |b: &str| her.at(b).map(DVec3::from);
    let arm = |s: Side| -> Result<Arm> {
        let elbow = still(&s.of("elbow"))?;
        Ok(Arm { upper: (elbow - still(&s.of("arm"))?).length(), fore: (still(&s.of("wrist"))? - elbow).length() })
    };
    let wrist = still("wrist.L")?;
    let palm = palm_down((still("index1.L")? - wrist).cross(still("little1.L")? - wrist), DVec3::Z); // rests down
    let clavicles = if plan.world.free { both(&|s| now(&s.of("shoulder")))? } else { [DVec3::ZERO; 2] };
    let rig = Rig {
        pivot: now("center")?,
        crown: ends[0].into(),
        hang: ends[1].into(),
        shoulders: both(&|s| now(&s.of("arm")))?,
        clavicles,
        hips: both(&|s| now(&s.of("leg")))?,
        ankles: both(&|s| if her.has(&s.of("leg_ik")) { now(&s.of("leg_ik")) } else { now(&s.of("ankle")) })?,
        arms: [arm(Side::L)?, arm(Side::R)?],
        legs,
        rest: RestArm {
            upper: still("elbow.L")? - still("arm.L")?,
            fore: wrist - still("elbow.L")?,
            dir: still("middle1.L")? - wrist,
            palm: palm / palm.length(),
        },
        head_anchor: anchor(prop, Part::Head)?.into(),
        leg_home: point(&card(prop)["leg_bar"]["home"])?,
        hull: outline(ctx, m, &her.into, her.got.frames[her.row])?,
    };
    let played = world_plan(&clock.ts, plan, cross, &rig, aims);

    // her root: a body point q goes to F (pos + R q)
    let base = her.into * her.got.matrix_world(m.root)?[her.row];
    let to_parent = match ctx.sc.parent(m.root) {
        Some(p) => {
            let own = ctx.sc[m.root].matrix_parent_inverse;
            let own = Matrix4::from(std::array::from_fn::<[f64; 4], 4, _>(|i| std::array::from_fn(|j| own[4 * i + j])));
            inverse(her.got.matrix_world(p)?[her.row] * own)?
        }
        None => Matrix4::IDENTITY,
    };
    let stood = ctx.sc.object(m.root).rotation_euler;
    let first = keyed(&mut ctx.sc, m.root, "rotation_euler", &[her.got.frames[her.row]], stood)?[0]; // where she has settled
    let first = Euler { angles: first.map(|x| x as f32), order };
    let (locs, turns) = th::root_keys(&played.root, &by.f, &base, &to_parent, first);
    let locs: Vec<[f64; 3]> = locs.iter().map(|v| v.to_f64()).collect();
    let turns: Vec<[f64; 3]> = turns.iter().map(|e| e.angles.map(f64::from)).collect();
    key_vec(&mut ctx.sc, m.root, "location", &clock.frames, &locs, How::LINEAR)?;
    key_vec(&mut ctx.sc, m.root, "rotation_euler", &clock.frames, &turns, How::LINEAR)?;

    // the bars, the surface under her, where a yank takes the head thread: keyed in the prop root's frame
    for (which, b) in [("cross", &played.cross), ("leg", &played.leg)] {
        let ob = bar(ctx, prop, which)?;
        key_moves(ctx, ob, &by.moves(&b.at.pos, &b.at.rot), clock, true)?;
        hide(&mut ctx.sc, ob, clock, |i| !b.shown[i] || (which == "leg" && no_legs))?;
    }
    let hand = bar(ctx, prop, "hand")?;
    hide(&mut ctx.sc, hand, clock, |i| !played.cross.shown[i])?;
    for (kind, pts) in [("rest", &played.rest), ("grab", &played.grab)] {
        let Some(ob) = ctx.sc.find::<Object>(&format!("{}_{kind}", prop.name)) else {
            ctx.log(format_args!("perform {name}: the prop {} has no {kind} object (an older build of it)", prop.name.repr()));
            continue;
        };
        let mut k = by.moves(pts, &[]);
        k.rot = vec![by.turn; pts.len()];
        key_moves(ctx, ob, &k, clock, false)?;
    }
    Ok((played, rig))
}

/// Her outline seen from her side at the settled pose: the skin her head, torso and legs carry.
fn outline(ctx: &mut Ctx, m: &Member, into: &Matrix4, frame: f64) -> Result<Vec<glam::DVec2>> {
    let data = &ctx.sc[ctx.sc.armature_of(m.arm)?];
    let under = |top: &[&str]| -> HashSet<String> {
        let mut out: HashSet<String> = top.iter().map(|b| (*b).to_owned()).collect();
        for b in &data.bones {
            // a parent comes before its children
            if b.parent.as_ref().is_some_and(|p| out.contains(p)) {
                out.insert(b.name.clone());
            }
        }
        out
    };
    let arms: Vec<&str> = ["arm.L", "arm.R"].iter().filter_map(|b| m.bones.get(b)).collect();
    let mut loose = under(&arms);
    let chains = m.rig.as_ref().and_then(|r| r.get("chains")?.as_array());
    let hanging = chains.into_iter().flatten().filter_map(|c| c["bones"].as_array()).flatten().filter_map(Value::as_str);
    loose.extend(hanging.map(str::to_owned));
    let head = under(&m.bones.get("head").into_iter().collect::<Vec<_>>());
    let bones: HashSet<String> = data.bones.iter().map(|b| b.name.clone()).collect();
    let mut read = Vec::with_capacity(m.meshes.len());
    for &o in &m.meshes {
        let (g, now) = (ctx.sc.geometry(o)?, ctx.sc.mesh(o, Some(frame))?);
        if now.vertices.len() != g.positions.len() {
            continue;
        }
        let own = DMat4::from(*into * now.matrix_world);
        let points: Vec<DVec3> = now.vertices.iter().map(|p| own.transform_point3(DVec3::from_array(p.map(f64::from)))).collect();
        let kind: Vec<Carried> = g
            .vertex_groups
            .iter()
            .map(|n| match n {
                n if !bones.contains(n) => Carried::Nothing, // mmd_tools adds groups that are no bone, weighted 1
                n if loose.contains(n) => Carried::Loose,
                n if head.contains(n) => Carried::Head,
                _ => Carried::Body,
            })
            .collect();
        read.push((g, points, kind));
    }
    let skins: Vec<Skin> = read
        .iter()
        .map(|(g, points, kind)| Skin {
            points, start: &g.deform_offsets, group: &g.deform_groups, weight: &g.deform_weights, kind,
        })
        .collect();
    let hull = th::outline(&skins);
    if hull.is_empty() {
        let names: Vec<&str> = m.meshes.iter().map(|o| ctx.sc.name(*o)).collect();
        bail!("perform.{}.marionette: no skin of her head, body and legs to lie on (meshes: {})", m.name, names.repr());
    }
    Ok(hull)
}

/// The grip of a hand's pose table (`guitar:strum`), empty without one.
fn grip(m: &Member, s: Side) -> &str {
    m.hands[s].as_ref().and_then(|h| h.hand.get("grip")?.as_str()).unwrap_or("")
}

/// After the strum: the guitar turned with the hand bar, the hands whose threads are cut or let go swung on their arms, the
/// hand bar following the picking hand; in the world her hands where the plan has them.
pub fn hands(ctx: &mut Ctx, m: &Member, spec: &Table, p: &Mario, clock: &Clock) -> Result<Table> {
    let report = |v: Value| if let Value::Object(t) = v { t } else { Table::new() };
    let mut out = report(serde_json::to_value(&p.body().report)?);
    if !p.plan.slack.is_empty() {
        let slack = p.plan.slack.iter().map(|e| {
            let up: Table = e.up.iter().map(|(part, t)| (part.name().to_owned(), json!(t))).collect();
            json!([e.t, up])
        });
        out.insert("slack".into(), slack.collect());
    }
    if let Channels::World(w) = &p.body {
        if w.0.free.is_none() {
            out.append(&mut report(serde_json::to_value(&w.0.world)?));
        }
        if let Some(f) = &w.0.free {
            let share = |k: Phase| py_round(f.phase.iter().filter(|p| **p == k).count() as f64 / f.phase.len().max(1) as f64, 3);
            let phases = [(Phase::Seated, "seated"), (Phase::Free, "free"), (Phase::Haul, "haul"), (Phase::Fall, "fall")];
            let phases: Table = phases.into_iter().map(|(k, n)| (n.to_owned(), json!(share(k)))).collect();
            out.insert("phases".into(), phases.into());
            out.insert("hover_m".into(), py_round(f.hover_m, 2).into());
            let landings: Table = f.landings_mps.iter().map(|(t, v)| (format!("{t:.3}"), json!(v))).collect();
            out.insert("landings_mps".into(), landings.into());
            let mut times = report(serde_json::to_value(&f.moments)?);
            times.retain(|_, t| t.as_array().is_some_and(|t| !t.is_empty()));
            times.values_mut().for_each(|t| mk_base::pyjson::rounded(t, 3));
            out.insert("times".into(), times.into());
        }
    }
    out.insert("home".into(), json!(p.home));
    if let Channels::World(w) = &p.body {
        world_hands(ctx, m, p, &w.0, &w.1, clock, &mut out)?;
        return Ok(out);
    }
    let body = p.body();
    let strummed = tables(spec, "strum").first().and_then(|s| s.get("prop")?.as_str());
    if let Some(guitar) = p.plan.guitar.as_deref().or(strummed) {
        out.insert("guitar".into(), turn_guitar(ctx, m, &body.guitar, guitar, clock)?);
        out.insert("hand_bar".into(), hand_bar(ctx, m, p, guitar, clock)?);
    }
    for c in &p.plan.cuts {
        for s in Side::BOTH.into_iter().filter(|s| c.threads.contains(&wrist(*s)) && m.ik[*s].is_some()) {
            if !grip(m, s).ends_with(":neck") {
                // a hand on a neck holds on to it
                out.insert(format!("hang_{}", s.letter()), hang(ctx, m, p, s, c.t, c.hang, c.back, clock)?);
            }
        }
    }
    for e in p.plan.slack.iter().filter(|e| e.drop) {
        // let go, both hands drop off what they play (the fretting hand too) until drawn up again
        for (part, up) in &e.up {
            let Some(s) = Side::BOTH.into_iter().find(|s| wrist(*s) == *part) else { continue };
            if m.ik[s].is_some() && p.plan.parts.contains(part) {
                let back = Some((*up, up + SLACK_BACK));
                out.insert(format!("slack_{}", s.letter()), hang(ctx, m, p, s, e.t, e.hang[s as usize], back, clock)?);
            }
        }
    }
    Ok(out)
}

fn wrist(s: Side) -> Part {
    if s.right() { Part::WristR } else { Part::WristL }
}

/// Turns the worn guitar about its face normal through the point between her hands: the hand bar's tilt lifts one hand and
/// lowers the other. The hands ride it. Keys on top of the root's own turn (a strum's neck kick).
fn turn_guitar(ctx: &mut Ctx, m: &Member, angle: &[f64], name: &str, clock: &Clock) -> Result<Value> {
    let most = angle.iter().map(|a| a.abs()).fold(0.0, f64::max);
    let Some(g) = ctx.props.get(name).filter(|_| most >= 1e-4) else { return Ok(Value::Null) };
    let Some(normal) = g.uses("grip").iter().find_map(|u| u.get("normal").filter(|n| truthy(n))) else { return Ok(Value::Null) };
    let (root, normal) = (g.root, vec3(normal)?.normalized());
    let goals: Vec<ObjectId> = Side::BOTH.iter().filter_map(|s| m.ik[*s].map(|k| k.target)).collect();
    let mut req = Request::new();
    req.world(root);
    for o in &goals {
        req.world(*o);
    }
    let settled = ctx.settled() as f64;
    let got = ctx.sc.sample(&req, &[settled], Then::Back)?; // where she has settled
    let stood = got.matrix_world(root)?[0];
    let into = inverse(stood)?;
    let mut pivot = Vector3::default();
    for o in &goals {
        pivot += into * got.matrix_world(*o)?[0].translation();
    }
    if !goals.is_empty() {
        pivot = pivot / goals.len() as f64;
    }
    let sign = th::neck_up(&stood.to_3x3().normalized(), normal);
    to_quaternion(&mut ctx.sc, root);
    let (loc, rot, scale) = {
        let o = ctx.sc.object(root);
        (o.location, o.rotation_quaternion, Vector3::from(o.scale))
    };
    let keys = Moves {
        rot: keyed(&mut ctx.sc, root, "rotation_quaternion", &clock.frames, rot)?.into_iter().map(Quaternion::from).collect(),
        loc: keyed(&mut ctx.sc, root, "location", &clock.frames, loc)?.into_iter().map(Vector3::from).collect(),
    };
    let angle: Vec<f64> = angle.iter().map(|a| sign * a).collect();
    let k = th::guitar_keys(&keys, normal, &angle, pivot, scale);
    let mut q: Vec<[f64; 4]> = k.rot.iter().map(|q| q.to_f64()).collect();
    continuous(&mut q);
    key_vec(&mut ctx.sc, root, "rotation_quaternion", &clock.frames, &q, How::LINEAR)?;
    let at: Vec<[f64; 3]> = k.loc.iter().map(|v| v.to_f64()).collect();
    key_vec(&mut ctx.sc, root, "location", &clock.frames, &at, How::LINEAR)?;
    Ok(json!({"deg": py_round(most.to_degrees(), 1)}))
}

/// A hand whose thread is cut or let go drops off what it played and swings on its arm into its hang, in the frame its goal
/// rides, turning with the arm (so the forearm is not wrung); with `back` it goes back to its own keys over that window.
#[allow(clippy::too_many_arguments)]
fn hang(
    ctx: &mut Ctx,
    m: &Member,
    p: &Mario,
    s: Side,
    t: f64,
    hang: [f64; 3],
    back: Option<(f64, f64)>,
    clock: &Clock,
) -> Result<Value> {
    let goal = m.ik[s].expect("checked").target;
    let mut req = Request::new();
    req.world(goal).basis(goal);
    let settled = ctx.settled() as f64;
    let got = ctx.sc.sample(&req, &[settled], Then::Back)?; // where she has settled
    let frame = carrier(&got, goal, 0)?; // the frame the goal's keys are in
    let shoulder = inverse(frame)? * (p.frame * p.shoulders[s as usize]);
    let turn = frame.to_3x3().inverted().ok_or_else(|| anyhow!("{}: her hand's goal is flat", m.name))? * p.turn.to_matrix();
    let off = DVec3::from(turn * Vector3::from(hang));
    ctx.sc.set_rotation_mode(goal, "QUATERNION");
    let (loc, rot) = (ctx.sc.object(goal).location, ctx.sc.object(goal).rotation_quaternion);
    let loc: Vec<DVec3> =
        keyed(&mut ctx.sc, goal, "location", &clock.frames, loc)?.into_iter().map(DVec3::from_array).collect();
    let rot: Vec<Quaternion> =
        keyed(&mut ctx.sc, goal, "rotation_quaternion", &clock.frames, rot)?.into_iter().map(Quaternion::from).collect();
    let (at, turned) = th::hang_hand(&clock.ts, &loc, &rot, shoulder.into(), &Drop { t, hang: off, back });
    let at: Vec<[f64; 3]> = at.iter().map(|v| v.to_array()).collect();
    let mut q: Vec<[f64; 4]> = turned.iter().map(|q| q.to_f64()).collect();
    continuous(&mut q);
    key_vec(&mut ctx.sc, goal, "location", &clock.frames, &at, How::LINEAR)?;
    key_vec(&mut ctx.sc, goal, "rotation_quaternion", &clock.frames, &q, How::LINEAR)?;
    Ok(json!({"t": t, "drop_mm": py_round(off.length() * 1000.0, 1)}))
}

/// The hand bar follows the picking hand: its end over that hand goes up and down with the hand's strokes (the thread does the
/// strumming) while that thread holds, the bar turning about the other hand's eye so that thread keeps its pull.
fn hand_bar(ctx: &mut Ctx, m: &Member, p: &Mario, name: &str, clock: &Clock) -> Result<Value> {
    let Some(root) = ctx.props.get(name).map(|g| g.root) else { return Ok(Value::Null) };
    let picks = |s: &Side| m.ik[*s].is_some_and(|k| ctx.sc.parent(k.target) == Some(root)) && grip(m, *s).ends_with(":strum");
    let Some(side) = [Side::R, Side::L].into_iter().find(picks) else { return Ok(Value::Null) };
    let other = if side.right() { Side::L } else { Side::R };
    let ob = bar(ctx, &p.prop, "hand")?;
    let mut pivot = anchor(&p.prop, wrist(other))?;
    pivot[2] = 0.0;
    let lever = crate::read::float(&card(&p.prop)["anchors"][wrist(side).name()]["point"][0])? - f64::from(pivot[0]);
    let goal = m.ik[side].expect("checked").target;
    let still = ctx.sc.object(goal).location;
    let loc = keyed(&mut ctx.sc, goal, "location", &clock.frames, still)?;
    let turn = ctx.sc.world(root)?.to_3x3();
    let first = DVec3::from_array(loc[0]);
    let up: Vec<f64> = loc.iter().map(|l| f64::from((turn * Vector3::from(DVec3::from_array(*l) - first))[2])).collect();
    let angle = th::strokes(&clock.ts, &p.plan, side.right(), &up, lever);
    let keys = th::hand_bar_keys(&angle, vec3(&card(&p.prop)["hand_bar"]["at"])?, pivot);
    ctx.sc.set_rotation_mode(ob, "QUATERNION");
    let q: Vec<[f64; 4]> = keys.rot.iter().map(|q| q.to_f64()).collect();
    let at: Vec<[f64; 3]> = keys.loc.iter().map(|v| v.to_f64()).collect();
    key_vec(&mut ctx.sc, ob, "rotation_quaternion", &clock.frames, &q, How::LINEAR)?;
    key_vec(&mut ctx.sc, ob, "location", &clock.frames, &at, How::LINEAR)?;
    let most = angle.iter().map(|a| a.abs()).fold(0.0, f64::max);
    Ok(json!({"side": side.letter(), "deg": py_round(most.to_degrees(), 1)}))
}

/// Her hands where the world plan has them: each arm IK's goal keyed on every frame from the wrist, the hand's direction and
/// its palm, and its elbow's pole. With `arms = "guitar"` they stay on the guitar she wears, whose grips key them.
fn world_hands(ctx: &mut Ctx, m: &Member, p: &Mario, w: &Played, rig: &Rig, clock: &Clock, out: &mut Table) -> Result<()> {
    let name = &m.name;
    let at = format!("perform.{name}.marionette");
    for s in Side::BOTH {
        let letter = s.letter();
        let Some(ik) = m.ik[s] else {
            ctx.warn(format_args!(
                "{at}: her {letter} hand has no arm IK, so its thread cannot move it: give [pose.{name}.hands.{letter}] an `at` \
                 (anywhere)"
            ));
            continue;
        };
        let held = grip(m, s);
        if p.plan.world.arms == Arms::Guitar {
            if !held.ends_with(":neck") && !held.ends_with(":strum") {
                bail!(
                    "{at}: arms = \"guitar\" leaves her hands on the guitar she wears: give [pose.{name}.hands.{letter}] its grip \
                     there (\"<guitar>:neck\" or \"<guitar>:strum\")"
                );
            }
            continue;
        }
        let own = m.hands[s].as_ref().ok_or_else(|| anyhow!("{at}: the pose stage left no arm rig for her {letter} hand"))?;
        if own.ride.is_some() || !(held.is_empty() || held == "rest") {
            bail!(
                "{at}: her {letter} hand rides or grips something, and her threads move it: give it an `at` alone (or `arms = \
                 \"guitar\"` to play the guitar she wears)"
            );
        }
        let Some(h) = w.hands.as_ref().map(|h| &h[s as usize]) else { continue };
        let head = |k: &str| Ok::<_, anyhow::Error>(Vector3::from(bone(&ctx.sc, m.arm, m.bones.side(k, s)?)?.head_local));
        let hand = m.bones.side("wrist", s)?;
        let goal = Goal {
            wrist: head("wrist")?,
            index: head("index1")?,
            little: head("little1")?,
            rest: rest(&ctx.sc, m.arm, hand)?.to_3x3().normalized(),
            length: bone(&ctx.sc, m.arm, hand)?.length,
            to_goal: own.par_inv,
            to_pole: own.pole_inv,
        };
        let k = th::hand_keys(h, &goal, &p.frame, &p.turn.to_matrix());
        key_moves(ctx, ik.target, &k.goal, clock, true)?;
        let pole: Vec<[f64; 3]> = k.pole.iter().map(|v| v.to_f64()).collect();
        key_vec(&mut ctx.sc, ik.pole, "location", &clock.frames, &pole, How::LINEAR)?;
        if !h.shrug.is_empty() {
            // set free: a raised hand lifts its shoulder, about her front-to-back axis
            let turn = |m: Matrix4| m.to_3x3().normalized();
            let flat = |m: Matrix3| m.inverted().ok_or_else(|| anyhow!("{at}: her frame is flat"));
            let own = flat(turn(ctx.sc.world(m.root)?))? * turn(ctx.sc.world(m.arm)?);
            let axis = (flat(own)? * Vector3::new(0.0, 1.0, 0.0)).normalized();
            let sign = if s.right() { -1.0 } else { 1.0 };
            let q: Vec<Quaternion> = h.shrug.iter().map(|a| Quaternion::from_axis_angle(axis, -sign * a)).collect();
            key_bone_arm(&mut ctx.sc, m.arm, m.bones.side("shoulder", s)?, &clock.frames, &q, How::LINEAR)?;
        }
        out.insert(format!("hand_{letter}"), serde_json::to_value(th::hand_report(h, s.right(), rig, &w.root.rot))?);
    }
    Ok(())
}
