//! The hips and the feet: bounce, crouch, rise, kick, air, a step turn's or a spin's feet, a walk's feet, the rock's hips, a
//! groove, keyed legs and a marionette's weight move the `center` bone and the leg IK bones on top of the offsets the pose
//! stage gave them, eased in over the settle like them.

use super::clock::{Clock, beat_marks};
use super::legs::{ball, leg_bones, soft_knees};
use super::swing::arm_swing;
use super::travel::{Turned, Walked};
use crate::read::{given, num};
use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_base::timeline;
use mk_base::xf::{Quaternion, Vector, Vector3};
use mk_build::legkeys;
use mk_build::marionette::Body as Hung;
use mk_build::perform::air::{air_plan, kick_beats, kicks_spec};
use mk_build::perform::tables::{Window, beat_tables, rocks};
use mk_build::perform::{self as pf, Grooving};
use mk_ctx::keys::{How, key_bone_arm, key_bone_locs};
use mk_ctx::rig::bone;
use mk_ctx::{Ctx, Member, Side, Table};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, TAU};

const LEFT: Vector3 = Vector([1.0, 0.0, 0.0]);
const BACK: Vector3 = Vector([0.0, 1.0, 0.0]);
const UP: Vector3 = Vector([0.0, 0.0, 1.0]);

/// What the stage's other parts have her body do.
#[derive(Clone, Copy)]
pub struct Doing<'a> {
    pub turned: Option<&'a Turned>,
    pub walked: Option<&'a Walked>,
    pub groove: Option<&'a [Grooving]>,
    pub hung: Option<&'a Hung>,
}

fn peak(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().map(f64::abs).fold(0.0, f64::max)
}

fn most(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

fn mm(v: f64) -> f64 {
    py_round(v * 1000.0, 1)
}

fn about(axis: Vector3, angle: f64) -> Quaternion {
    Quaternion::from_axis_angle(axis, angle)
}

/// The air spans' `kicks` that land `every` n beats without beats of their own get them from their timeline: every n-th beat
/// counted from a downbeat.
fn air_beats(ctx: &mut Ctx, span: &Value, at: &str) -> Result<Value> {
    let Some(kicks) = span.get("kicks").and_then(Value::as_object).filter(|k| given(k, "every").is_some() && !k.contains_key("beats"))
    else {
        return Ok(span.clone());
    };
    let (beats, downbeats) = timeline::beats(&*ctx.timeline(kicks, &format!("{at}.kicks"))?);
    let every = kicks["every"].as_i64().or_else(|| kicks["every"].as_f64().map(|x| x as i64));
    let every = every.ok_or_else(|| anyhow!("{at}: kicks every = {}: a whole number", kicks["every"].repr()))?;
    let lands = kick_beats(&beats, &downbeats, every).map_err(|e| anyhow!("{at}: {e}"))?;
    let mut own = kicks.clone();
    own.retain(|k, _| k != "every" && k != "timeline");
    own.insert("beats".into(), json!(lands));
    let mut span = span.clone();
    span["kicks"] = own.into();
    Ok(span)
}

/// One foot's part: its leg IK bone, its ankle's offsets on top of the base (armature axes), its yaw from the hips and its
/// heel's lift.
struct Foot {
    ik: String,
    off: Vec<DVec3>,
    yaw: Vec<f64>,
    heel: Vec<f64>,
    /// The toes' joint, where they stay flat on the floor under a heel that lifts.
    flat: Option<String>,
}

pub fn body(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock, doing: Doing, info: &mut Table) -> Result<()> {
    let name = &m.name;
    let Doing { turned, walked, groove, hung } = doing;
    let keys = ["bounce", "rise", "kick", "crouch", "air", "legs"].map(|k| given(spec, k));
    let [bounce, rise, kick, crouch, air, keyed] = keys;
    let mut swaying = Vec::new();
    for (t, w) in rocks(spec, "rock", name)? {
        let hips = num(t, "hips", 0.0)?;
        if hips != 0.0 {
            swaying.push((hips, num(t, "period", 4.0)?, num(t, "phase", 0.0)?, w));
        }
    }
    let feet_walk = walked.filter(|w| w.plan.sides.iter().any(Option::is_some));
    let mut spans: Vec<Value> = match air {
        Some(Value::Array(a)) => a.clone(),
        Some(v) => vec![v.clone()],
        None => Vec::new(),
    };
    spans.extend(walked.iter().flat_map(|w| &w.plan.air).map(|(a, b)| json!({"from": a, "to": b})));
    let any = bounce.or(rise).or(kick).or(crouch).or(keyed).is_some() || !swaying.is_empty() || !spans.is_empty();
    if !any && turned.is_none() && feet_walk.is_none() && groove.is_none() && hung.is_none() {
        return Ok(());
    }
    let ts = &clock.ts;
    let n = clock.len();
    // armature offsets to world ones: key_bone_locs turns them back
    let own = ctx.sc.world(m.arm)?.to_3x3().normalized();
    let base = m.base.as_ref();
    let centre0 = base.map_or(Vector3::default(), |b| b.center);
    let toes0 = Side::BOTH.map(|s| base.and_then(|b| b.toes[s]).unwrap_or(0.0).to_radians());
    let (mut lift, mut dip, mut side, mut behind) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let add = |to: &mut [f64], v: &mut dyn FnMut(usize) -> f64| to.iter_mut().enumerate().for_each(|(i, x)| *x += v(i));

    for (b, at) in beat_tables(spec, "bounce", name)? {
        let (beats, accent) = beat_marks(ctx, b, &at, 1.6)?;
        let (depth, window) = (num(b, "depth", 0.03)?, Window::read(b, 0.15)?);
        let pulse = pf::beat_pulse(ts, &beats, num(b, "attack", 0.05)?, num(b, "decay", 0.16)?, accent.as_deref());
        add(&mut dip, &mut |i| depth * window.at(ts[i]) * pulse[i]);
    }
    if bounce.is_some() {
        info.insert("bounce_mm".into(), mm(most(dip.iter().copied())).into());
    }
    if let Some(c) = crouch {
        let down = pf::eased_keys(ts, c)?;
        add(&mut dip, &mut |i| down[i]);
        info.insert("crouch_mm".into(), mm(peak(down)).into());
    }
    if let Some(t) = turned {
        // a spin on a foot: the hips over it, then its toes
        add(&mut dip, &mut |i| t.plan.body[i].dip);
        add(&mut side, &mut |i| t.plan.body[i].hips.x);
        add(&mut behind, &mut |i| t.plan.body[i].hips.y);
    }
    if let Some(w) = feet_walk {
        add(&mut dip, &mut |i| w.plan.body[i].dip);
    }
    for (hips, period, phase, window) in &swaying {
        add(&mut side, &mut |i| hips * window.at(ts[i]) * (TAU * ts[i] / period + phase).sin());
    }
    if !swaying.is_empty() {
        info.insert("hips_mm".into(), mm(peak(swaying.iter().map(|s| s.0))).into());
    }
    if let Some(g) = groove {
        // the weight from foot to foot (the knees: below)
        add(&mut side, &mut |i| g[i].side);
        let told = json!({
            "shift_mm": mm(peak(g.iter().map(|g| g.side))), "dip_mm": mm(most(g.iter().map(|g| g.dip))),
            "roll_deg": py_round(peak(g.iter().map(|g| g.roll)).to_degrees(), 1),
            "heel_deg": py_round(most(g.iter().flat_map(|g| g.heel)).to_degrees(), 1),
        });
        info.insert("groove".into(), told);
    }
    if let Some(w) = feet_walk
        && w.plan.body.iter().any(|b| b.sway != 0.0)
    {
        add(&mut side, &mut |i| w.plan.body[i].sway); // the strut: over the foot that is down
        info.insert("sway_mm".into(), mm(peak(w.plan.body.iter().map(|b| b.sway))).into());
    }
    if let Some(r) = rise {
        lift = pf::eased_keys(ts, r)?;
        info.insert("rise_mm".into(), mm(peak(lift.iter().copied())).into());
    }
    let legs = keyed.map(|k| legkeys::plan(ts, k, &format!("perform.{name}.legs"))).transpose()?;
    if let Some(l) = &legs {
        // her own keyed feet, hips and pelvis (a dancer's legs)
        add(&mut side, &mut |i| l.hips[i].x);
        add(&mut behind, &mut |i| l.hips[i].y);
        add(&mut dip, &mut |i| -l.hips[i].z);
        let far = |s: Side| mm(most(l.feet[s as usize].offset.iter().map(|o| o.length())));
        info.insert("legs".into(), json!({"L": far(Side::L), "R": far(Side::R)}));
    }
    if let Some(h) = hung {
        // hung on threads: lifted, swung, dropped into the knees
        add(&mut lift, &mut |i| h.rise[i]);
        add(&mut side, &mut |i| h.side[i]);
        add(&mut behind, &mut |i| h.behind[i]);
        add(&mut dip, &mut |i| h.dip[i]);
    }
    let mut kicking: Option<(Side, Vec<DVec3>)> = None;
    if let Some(k) = kick {
        let at = format!("perform.{name}.kick");
        let k = k.as_object().ok_or_else(|| anyhow!("{at}: expected a table"))?;
        let foot = k.get("foot").map_or(Some(Side::L), |f| f.as_str().and_then(Side::read));
        let foot = foot.ok_or_else(|| anyhow!("{at}: foot = \"L\" or \"R\", not {}", k["foot"].repr()))?;
        let (beats, accent) = beat_marks(ctx, k, &at, 1.6)?;
        let (hold, window) = (num(k, "hold", 0.0)?, Window::read(k, 0.15)?);
        let pulse = pf::beat_pulse(ts, &beats, num(k, "attack", 0.06)?, num(k, "decay", 0.18)?, accent.as_deref());
        let way: Vec<f64> = (0..n).map(|i| (hold + (1.0 - hold) * pulse[i].min(1.5)) * window.at(ts[i])).collect();
        let reach = DVec3::new(0.0, num(k, "back", 0.08)?, num(k, "height", 0.12)?);
        let told = json!({"foot": foot.letter(), "peak_mm": mm(most(way.iter().copied()) * reach.length())});
        info.insert("kick".into(), told);
        kicking = Some((foot, way.iter().map(|w| *w * reach).collect()));
    }
    let mut aloft = None;
    if !spans.is_empty() {
        let at = format!("perform.{name}.air");
        let wrong = |e: anyhow::Error| anyhow!("{at}: {e}");
        let mut own_spans = Vec::with_capacity(spans.len());
        for s in &spans {
            own_spans.push(air_beats(ctx, s, &at)?);
        }
        let mut kicks = false;
        for s in own_spans.iter().filter_map(Value::as_object) {
            kicks |= kicks_spec(s.get("kicks"), "kicks").map_err(wrong)?.is_some();
        }
        let bones = if kicks { Some(leg_bones(ctx, m, &own, &at)?) } else { None };
        let (plan, kicked) = air_plan(ts, &own_spans, bones.as_ref()).map_err(wrong)?;
        let mut told = Table::new();
        for s in Side::BOTH {
            let l = &plan[s as usize];
            let point = py_round(most(l.pitch.iter().copied()).to_degrees(), 1);
            told.insert(s.letter().into(), json!({"tuck_mm": mm(most(l.offset.iter().map(|o| o.z))), "point_deg": point}));
        }
        if !kicked.is_empty() {
            told.insert("kicks".into(), kicked.into());
        }
        info.insert("air".into(), told.into());
        aloft = Some(plan);
    }

    let stepping = rise.is_some() || kicking.is_some() || !spans.is_empty() || turned.is_some() || feet_walk.is_some();
    let stepping = stepping || groove.is_some() || hung.is_some() || legs.is_some();
    let mut feet: [Option<Foot>; 2] = [None, None];
    for s in Side::BOTH.into_iter().filter(|_| stepping) {
        let k = s as usize;
        let Some(ik) = m.bones.get(&s.of("leg_ik")).map(str::to_owned) else { continue };
        let mut off: Vec<DVec3> = lift.iter().map(|z| DVec3::new(0.0, 0.0, *z)).collect();
        let more = |off: &mut [DVec3], v: &dyn Fn(usize) -> DVec3| off.iter_mut().enumerate().for_each(|(i, o)| *o += v(i));
        if let Some((_, reach)) = kicking.as_ref().filter(|k| k.0 == s) {
            more(&mut off, &|i| reach[i]);
        }
        if let Some(a) = &aloft {
            more(&mut off, &|i| a[k].offset[i]);
        }
        if let Some(h) = hung {
            more(&mut off, &|i| h.feet[k][i]);
        }
        let (mut yaw, mut heel) = (vec![0.0; n], vec![0.0; n]);
        if let Some((body, foot)) = turned.and_then(|t| Some((&t.plan.body, t.plan.feet[k].as_ref()?))) {
            // about the moving point turned about: the floor point turned into the hips' frame
            let first = foot[0].at - body[0].shift;
            more(&mut off, &|i| {
                let turned = DVec2::from_angle(-body[i].yaw).rotate(foot[i].at - body[i].shift);
                (turned - first).extend(foot[i].lift)
            });
            for i in 0..n {
                yaw[i] = foot[i].yaw - body[i].yaw;
                heel[i] = foot[i].pitch;
            }
        }
        if let Some((step, rest)) = feet_walk.and_then(|w| Some((w.plan.sides[k].as_ref()?, w.feet[k]?))) {
            more(&mut off, &|i| (step[i].foot - rest).extend(step[i].lift)); // relative to the root it carries
        }
        if let Some(l) = &legs {
            // a keyed foot off the floor goes with the hips (a leg held out behind stays long as she sinks into her standing
            // knee); one on the floor stays planted, none goes under it
            let own = &l.feet[k];
            more(&mut off, &|i| {
                own.offset[i] + legkeys::ride_move(own.offset[i].z, own.point[i], lift[i], side[i], behind[i], dip[i])
            });
        }
        let ball = ball(ctx, m, s)?;
        if groove.is_some() || legs.is_some() {
            // the free heel comes up (a groove's, a dancer's rise): the ankle rises and goes forward, the foot pitching about
            // the toes' joint where the toes have their own skin (they stay flat on the floor), else about their tip
            let head = |b: &str| Ok::<_, anyhow::Error>(Vector3::from(bone(&ctx.sc, m.arm, b)?.head_local));
            let ankle = m.bones.get(&s.of("ankle")).map(head).transpose()?.unwrap_or(Vector3::new(0.0, 0.0, 0.1));
            let (run, high) = match &ball {
                Some(b) => {
                    let toe = head(b)?;
                    (f64::from(toe[1] - ankle[1]).abs(), f64::from(ankle[2] - toe[2]).max(0.0))
                }
                None => {
                    let tip = ["toe_ik", "toe"].iter().find_map(|t| m.bones.get(&s.of(t))).map(head).transpose()?;
                    (tip.map_or(0.1, |t| f64::from(t[1] - ankle[1]).abs()), f64::from(ankle[2]).max(0.02))
                }
            };
            let (sin, cos) = toes0[k].sin_cos(); // along the foot, as the pose turned it out
            for i in 0..n {
                let h = groove.map_or(0.0, |g| g[i].heel[k]) + legs.as_ref().map_or(0.0, |l| l.feet[k].heel[i]);
                let forward = run * (h.cos() - 1.0) - high * h.sin();
                off[i].z += run * h.sin() + high * (h.cos() - 1.0);
                off[i].x += -sin * forward;
                off[i].y += cos * forward;
                heel[i] += h;
            }
        }
        let flat = ball.filter(|_| heel.iter().any(|h| *h != 0.0));
        feet[k] = Some(Foot { ik, off, yaw, heel, flat });
    }

    // the pelvis, on top of the pose's own turn: a groove's standing hip up and free one forward; a walk's hip forward with
    // its foot, the free one low; keyed legs'
    let gait = walked.map(|w| &w.plan.body).filter(|b| b.iter().any(|b| b.twist != 0.0 || b.list != 0.0));
    let tilting = legs.as_ref().filter(|l| l.pelvis.iter().any(|p| *p != DVec3::ZERO));
    let mut pelvis: Option<Vec<Quaternion>> = None;
    if groove.is_some() || gait.is_some() || tilting.is_some() {
        let q0 = base.map_or(Quaternion::IDENTITY, |b| b.lower_body);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut yaw = groove.map_or(0.0, |g| g[i].yaw) + gait.map_or(0.0, |b| b[i].twist);
            let mut roll = groove.map_or(0.0, |g| g[i].roll) + gait.map_or(0.0, |b| b[i].list);
            let mut pitch = 0.0;
            if let Some(l) = &legs {
                roll += l.pelvis[i].x;
                yaw += l.pelvis[i].y;
                pitch = l.pelvis[i].z;
            }
            let own = Quaternion::IDENTITY.slerp(q0, clock.settle[i])?;
            out.push(about(UP, yaw) * about(BACK, roll) * about(LEFT, pitch) * own);
        }
        pelvis = Some(out);
    }
    if let Some(g) = groove {
        let off: Vec<DVec3> = (0..n).map(|i| DVec3::new(side[i], behind[i], lift[i] - dip[i])).collect();
        let moved = [0, 1].map(|k: usize| feet[k].as_ref().map(|f| &f.off[..]));
        let turn = pelvis.as_deref().expect("a groove turns it");
        if let Some(soft) = soft_knees(ctx, m, &own, clock, &off, turn, moved, g)? {
            // her knees soft under it: the hips come down for that
            add(&mut dip, &mut |i| soft.need[i]);
            let on: Vec<usize> = (0..n).filter(|&i| g[i].win > 0.99).collect();
            if !on.is_empty() {
                let both = || soft.bend.iter().flat_map(|b| on.iter().map(|&i| b[i].to_degrees()));
                let told = info["groove"].as_object_mut().expect("written above");
                told.insert("sink_mm".into(), mm(most(soft.need.iter().copied())).into());
                let least = both().fold(f64::INFINITY, f64::min);
                told.insert("knee_deg".into(), json!([py_round(least, 1), py_round(most(both()), 1)]));
            }
        }
        add(&mut dip, &mut |i| g[i].dip); // the beat in the knees, under that
    }

    let frames = &clock.frames;
    let (up_w, left_w, back_w) = (own * UP, own * LEFT, own * BACK);
    let centre: Vec<Vector3> = (0..n)
        .map(|i| {
            centre0 * clock.settle[i] as f32
                + up_w * (lift[i] - dip[i]) as f32
                + left_w * side[i] as f32
                + back_w * behind[i] as f32
        })
        .collect();
    key_bone_locs(&mut ctx.sc, m.arm, m.bones.need("center")?, frames, &centre, How::LINEAR)?;
    if let Some((q, b)) = pelvis.as_ref().zip(m.bones.get("lower_body")) {
        key_bone_arm(&mut ctx.sc, m.arm, b, frames, q, How::LINEAR)?;
    }
    let reach = legs.is_some().then(|| leg_bones(ctx, m, &own, &format!("perform.{name}.legs"))).transpose()?;
    for s in Side::BOTH {
        let k = s as usize;
        let Some(foot) = &feet[k] else { continue };
        let f0 = base.and_then(|b| b.feet[s]).unwrap_or_default();
        let at: Vec<Vector3> =
            (0..n).map(|i| f0 * clock.settle[i] as f32 + own * Vector3::from(foot.off[i])).collect();
        key_bone_locs(&mut ctx.sc, m.arm, &foot.ik, frames, &at, How::LINEAR)?;
        let pitch: Vec<f64> =
            (0..n).map(|i| aloft.as_ref().map_or(0.0, |a| a[k].pitch[i]) + hung.map_or(0.0, |h| h.point[k][i])).collect();
        let across = turned.and_then(|t| t.across[k]).unwrap_or(LEFT); // a spin's heel lifts about the foot's own across
        // a keyed foot pointed along its leg: its toes turned from where the pose's yaw left them toward the line from her hip
        // joint to the ankle
        let mut point: Option<Vec<Quaternion>> = None;
        if let Some((l, reach)) = legs.as_ref().zip(reach.as_ref()).filter(|(l, _)| l.feet[k].point.iter().any(|p| *p != 0.0))
            && let Some((ankle, toe)) = m.bones.get(&s.of("ankle")).zip(m.bones.get(&s.of("toe")))
        {
            let head = |b: &str| Ok::<_, anyhow::Error>(Vector3::from(bone(&ctx.sc, m.arm, b)?.head_local));
            let t0 = DVec3::from(head(toe)? - head(ankle)?);
            let aims = (0..n).map(|i| {
                let flat = DVec2::from_angle(foot.yaw[i] + toes0[k] * clock.settle[i]).rotate(t0.truncate());
                let hips = DVec3::new(side[i], behind[i], lift[i] - dip[i]);
                let q = legkeys::aim(flat.extend(t0.z), foot.off[i] - reach[k].hip - hips, l.feet[k].point[i] / FRAC_PI_2);
                Quaternion::from([q.w, q.x, q.y, q.z])
            });
            point = Some(aims.collect());
        }
        let turning = turned.is_some_and(|t| t.plan.feet[k].is_some());
        if turning || pitch.iter().chain(&foot.heel).any(|x| *x != 0.0) || point.is_some() {
            // the foot's yaw and its toes, on top of the pose's
            let q: Vec<Quaternion> = (0..n)
                .map(|i| {
                    let q = about(UP, foot.yaw[i] + toes0[k] * clock.settle[i]) * about(LEFT, pitch[i]) * about(across, foot.heel[i]);
                    point.as_ref().map_or(q, |p| p[i] * q)
                })
                .collect();
            key_bone_arm(&mut ctx.sc, m.arm, &foot.ik, frames, &q, How::LINEAR)?;
        }
        if let Some(ball) = &foot.flat {
            // toes that bend stay flat on the floor under a heel that lifts
            let q: Vec<Quaternion> = foot.heel.iter().map(|h| about(across, -h)).collect();
            key_bone_arm(&mut ctx.sc, m.arm, ball, frames, &q, How::LINEAR)?;
        }
    }
    if let Some(w) = walked.filter(|w| w.plan.sides.iter().flatten().flatten().any(|s| s.swing != 0.0)) {
        let sides = arm_swing(ctx, m, w, clock)?;
        info.insert("arm_swing".into(), json!(sides));
    }
    Ok(())
}

/// The members' `groove`: a table or a list of them, each over its own `from`..`to`, summed. What the chest's lean back must
/// carry to keep her head still is the height of her head over her hips at rest.
pub fn groove(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock) -> Result<Option<Vec<Grooving>>> {
    let Some(v) = given(spec, "groove") else { return Ok(None) };
    let list = v.as_array();
    let tables: Vec<Value> = list.cloned().unwrap_or_else(|| vec![v.clone()]);
    let mut spine = 0.5;
    if let Some((head, low)) = m.bones.get("head").zip(m.bones.get("upper_body")) {
        let z = |b: &str| Ok::<_, anyhow::Error>(Vector3::from(bone(&ctx.sc, m.arm, b)?.head_local)[2]);
        let tall = f64::from(z(head)?) - f64::from(z(low)?);
        spine = (tall * f64::from(ctx.sc.world(m.arm)?.to_scale()[2])).max(0.1);
    }
    let mut total: Option<Vec<Grooving>> = None;
    for (i, t) in tables.iter().enumerate() {
        let at = format!("perform.{}.groove{}", m.name, list.map_or(String::new(), |_| format!("[{i}]")));
        let t = t.as_object().ok_or_else(|| anyhow!("{at} = {}: expected a table", t.repr()))?;
        if let Some(f) = t.get("first").filter(|f| *f != "L" && *f != "R") {
            bail!("{at}: first = \"L\" or \"R\" (the foot her weight goes to first), not {}", f.repr());
        }
        let how = pf::Groove::read(t)?;
        let (beats, accent) = beat_marks(ctx, t, &at, how.downbeat_accent)?;
        let g = pf::groove(&clock.ts, &beats, accent.as_deref(), spine, &how);
        match &mut total {
            None => total = Some(g),
            Some(sum) => sum.iter_mut().zip(&g).for_each(|(a, b)| *a = added(a, b)),
        }
    }
    Ok(total)
}

fn added(a: &Grooving, b: &Grooving) -> Grooving {
    Grooving {
        w: a.w + b.w,
        side: a.side + b.side,
        dip: a.dip + b.dip,
        roll: a.roll + b.roll,
        yaw: a.yaw + b.yaw,
        tilt: a.tilt + b.tilt,
        turn: a.turn + b.turn,
        lean: a.lean + b.lean,
        nod: a.nod + b.nod,
        head_tilt: a.head_tilt + b.head_tilt,
        heel: [a.heel[0] + b.heel[0], a.heel[1] + b.heel[1]],
        soft: a.soft + b.soft,
        win: a.win + b.win,
    }
}
