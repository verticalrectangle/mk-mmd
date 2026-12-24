//! perform: a member's life on top of her pose (docs/design.md: Perform): gaze (the eyes lead, head and neck follow),
//! breathing, sway, nod, bobs, startles, blinks and lids, expressions, lip sync, twitches; and by their own modules her way
//! through the world ([`travel`]), her hips and feet ([`body`]), her playing hands ([`strum`], [`sticks`], [`drum`]) and her
//! threads ([`marionette`]).
//!
//! `[perform.<cast>]` tables, times in clip seconds. Everything is composed in the armature's frame (correct for members that
//! ride vehicles) and keyed on every frame, linear.

mod body;
mod clock;
mod drum;
mod face;
mod legs;
pub mod marionette;
mod squash;
mod sticks;
mod strings;
mod strum;
mod swing;
mod travel;

use crate::read::{given, need, num, tables};
use anyhow::{Result, anyhow, bail};
use body::Doing;
use clock::{Clock, beat_marks};
use glam::DVec3;
use mk_base::pyjson::{Repr, Style, dumps};
use mk_base::xf::{Matrix4, Quaternion, Vector, Vector3};
use mk_build::perform::tables::{Window, beat_tables, rocks, spun};
use mk_build::perform::{self as pf, HeadLimits, Look};
use mk_ctx::keys::{How, key_bone_arm};
use mk_ctx::{Ctx, Member, Report, Table, Target};
use mk_scene::{Request, Then};
use serde_json::Value;
use std::f64::consts::TAU;

const LEFT: Vector3 = Vector([1.0, 0.0, 0.0]);
const BACK: Vector3 = Vector([0.0, 1.0, 0.0]);
const UP: Vector3 = Vector([0.0, 0.0, 1.0]);
const FORWARD: Vector3 = Vector([0.0, -1.0, 0.0]);

/// What `body = false` keeps: the face alone, the spine, head and eyes left to a motion.
const FACE: [&str; 8] = ["blink", "body", "expressions", "lids", "mouth", "sing", "squash", "twitch"];

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    ctx.check_tables("perform")?;
    let mut out = Report::new();
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    for name in names {
        let Some(spec) = ctx.section("perform", &name).cloned() else { continue };
        if spec.is_empty() {
            ctx.warn(format_args!(
                "perform.{name}: the table is empty, so nothing is performed (give it keys, or remove it)"
            ));
            continue;
        }
        let clock = Clock::new(ctx, ctx.window(&name));
        let info = member(ctx, &name, &spec, &clock)?;
        ctx.log(format_args!("perform {name} {}", dumps(&info, Style::UTF8)?));
        out.insert(name, info.into());
    }
    Ok(out)
}

fn member(ctx: &mut Ctx, name: &str, spec: &Table, clock: &Clock) -> Result<Table> {
    let m = ctx.cast.get(name).expect("a member").clone();
    let body = match spec.get("body") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => bail!("perform.{name}.body: true or false (false: the face alone, the body left to its motion)"),
    };
    // a marionette of tails alone (no control, no `from`) keys none of her: it only ties threads to her
    let tails = !body && spec.get("marionette").and_then(Value::as_object).is_some_and(|t| !t.contains_key("from"));
    if !body {
        let mut moving: Vec<&str> = spec.keys().map(String::as_str).filter(|k| !FACE.contains(k)).collect();
        moving.retain(|k| !(tails && *k == "marionette"));
        moving.sort_unstable();
        if !moving.is_empty() {
            let kept: Vec<&str> = FACE.into_iter().filter(|k| *k != "body").collect();
            bail!(
                "perform.{name}: body = false leaves the spine, head and eyes to the member's motion: drop {} (the face's keys \
                 stay: {})",
                moving.join(", "),
                kept.join(", ")
            );
        }
    }
    let mut way = Table::new();
    let turned = travel::turn(ctx, &m, spec, clock, &mut way)?; // the root turns before the gaze is sampled
    let walked = travel::walk(ctx, &m, spec, clock, turned.is_some(), &mut way)?; // and walks, hops and tumbles
    // on threads: the cross keyed before the gaze
    let mario = if body || tails { marionette::prepare(ctx, &m, spec, clock)? } else { None };
    let hung = mario.as_ref().map(|p| p.body());

    let gaze = Gaze::read(ctx, &m, spec, clock, turned.as_ref())?;
    let groove = if body { body::groove(ctx, &m, spec, clock)? } else { None };
    let mut info = Table::new();
    info.insert("gaze_events".into(), gaze.events.into());
    info.insert("glances".into(), gaze.glances.into());
    info.insert("frames".into(), clock.len().into());
    info.append(&mut way);
    let doing = Doing { turned: turned.as_ref(), walked: walked.as_ref(), groove: groove.as_deref(), hung };
    let life = Life::read(ctx, name, spec, clock, &gaze, doing)?;
    if body {
        key_spine(ctx, &m, spec, clock, &gaze, &life, turned.as_ref())?;
        body::body(ctx, &m, spec, clock, doing, &mut info)?;
    }
    info.insert("body".into(), body.into());
    face::face(ctx, &m, spec, clock, &gaze, &mut info)?;
    if given(spec, "strum").is_some() {
        info.insert("strum".into(), strum::strum(ctx, &m, spec, clock)?.into());
    }
    if let Some(d) = given(spec, "drum") {
        info.insert("drum".into(), drum::drum(ctx, &m, d, clock)?.into());
    }
    if given(spec, "sticks").is_some() {
        info.insert("sticks".into(), sticks::play(ctx, &m, &tables(spec, "sticks"))?.into());
    }
    if let Some(s) = given(spec, "squash") {
        info.insert("squash".into(), squash::squash(ctx, &m, s, clock)?);
    }
    if let Some(p) = &mario {
        // after the strum: the guitar, a cut hand, the hand bar
        info.insert("marionette".into(), marionette::hands(ctx, &m, spec, p, clock)?.into());
    }
    Ok(info)
}

/// Where she looks: the head's and the eyes' look points on every frame (1 m from the eyes, armature axes).
pub struct Gaze {
    eyes: Vec<Vector3>,
    head: Vec<DVec3>,
    eye: Vec<DVec3>,
    /// 0..1: how much a gaze event has her, and a glance.
    away: Vec<f64>,
    glancing: Vec<f64>,
    /// Degrees the head lifts during glances.
    lift: Vec<f64>,
    events: usize,
    glances: usize,
    /// The blinks that go with the gaze: their times.
    pub blinks: Vec<f64>,
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-9)
}

/// CRC-32 of a name: the seed of its wander.
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |c, b| (0..8).fold(c ^ u32::from(*b), |c, _| (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())))
}

/// The entries of a list, in the order of their `t`.
fn by_time<'a>(spec: &'a Table, key: &str) -> Result<Vec<(f64, &'a Table)>> {
    let mut out = tables(spec, key).into_iter().map(|e| Ok((need(e, "t")?, e))).collect::<Result<Vec<_>>>()?;
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

impl Gaze {
    fn read(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock, turned: Option<&travel::Turned>) -> Result<Gaze> {
        let (events, glances) = (by_time(spec, "gaze")?, by_time(spec, "glance")?);
        let at = |e: &Table| e.get("at").cloned().ok_or_else(|| anyhow!("perform.{}: a gaze without `at`", m.name));
        // the idle look: ahead at eye height, 3 m, without a target
        let idle = spec.get("look").filter(|v| !v.is_null()).map(|v| Target::read(ctx, v)).transpose()?;
        let mut refs = Vec::with_capacity(events.len() + glances.len());
        for (_, e) in events.iter().chain(&glances) {
            refs.push(Target::read(ctx, &at(e)?)?);
        }
        let (eyes, idle, seen) = sample(ctx, m, clock, idle.as_ref(), &refs)?;
        let n = clock.len();
        let toward = |p: &[Vector3]| -> Vec<DVec3> {
            p.iter().zip(&eyes).map(|(p, e)| unit(DVec3::from(*p) - DVec3::from(*e))).collect()
        };
        // unit directions from the eyes: targets at any distance blend evenly
        let ahead: Vec<DVec3> = match &idle {
            Some(p) => toward(p),
            None => toward(&eyes.iter().map(|e| *e + FORWARD * 3.0f32).collect::<Vec<_>>()),
        };
        let seen: Vec<Vec<DVec3>> = seen.iter().map(|p| toward(p)).collect();

        let looks = |shift: f64, list: &[Look]| pf::look_weights(&clock.each(|t| t + shift), list);
        let mut on = Vec::with_capacity(events.len());
        for (t, e) in &events {
            on.push(Look { on: *t, hold: t + num(e, "hold", 1.0)?, rise: num(e, "rise", 0.3)?, fall: num(e, "back", 0.4)? });
        }
        let mut brief = Vec::with_capacity(glances.len());
        for (t, g) in &glances {
            brief.push(Look { on: *t, hold: t + num(g, "dur", 0.8)?, rise: num(g, "rise", 0.12)?, fall: num(g, "fall", 0.25)? });
        }
        let (w, w_eye) = (looks(0.0, &on), looks(0.07, &on)); // the eyes lead the head
        let (g, g_eye) = (looks(0.0, &brief), looks(0.05, &brief));
        let sum = |w: &[Vec<f64>], i: usize| w.iter().map(|w| w[i]).sum::<f64>();
        // a point 1 m along the blended direction; a glance takes the eyes where no gaze event has them
        let blend = |w: &[Vec<f64>], g: &[Vec<f64>]| -> Vec<DVec3> {
            (0..n)
                .map(|i| {
                    let free = 1.0 - sum(w, i);
                    let mut d = ahead[i] * free;
                    for (w, seen) in w.iter().zip(&seen) {
                        d += seen[i] * w[i];
                    }
                    for (g, seen) in g.iter().zip(&seen[events.len()..]) {
                        let w = g[i] * free;
                        d = d * (1.0 - w) + seen[i] * w;
                    }
                    DVec3::from(eyes[i]) + unit(d)
                })
                .collect()
        };
        let mut eye = blend(&w_eye, &g_eye);
        pf::lowpass(&mut eye, 1.5);
        let mut head = blend(&w, &[]);
        pf::lowpass(&mut head, 3.0);
        let wander = pf::drift(n, i64::from(crc32(m.name.as_bytes()) % 1000), 40.0, DVec3::new(0.02, 0.01, 0.015));
        head.iter_mut().zip(&wander).for_each(|(h, d)| *h += *d * 0.3);
        if let Some(t) = turned.filter(|t| t.plan.body.iter().any(|b| b.own != 0.0)) {
            // a spin has the head: it spots, then whips round
            for (i, b) in t.plan.body.iter().enumerate() {
                let e = DVec3::from(eyes[i]);
                head[i] = spun(head[i], e, b.look, b.own);
                eye[i] = spun(eye[i], e, b.eye, b.own);
            }
        }
        let mut lift = vec![0.0; n];
        if !glances.is_empty() {
            let mut deg = Vec::with_capacity(glances.len());
            for (_, g) in &glances {
                deg.push(num(g, "pitch", 2.75)?);
            }
            lift = (0..n).map(|i| g.iter().zip(&deg).map(|(g, d)| g[i] * d).sum()).collect();
            pf::lowpass(&mut lift, 3.0);
        }
        let blinks = |list: &[(f64, &Table)], late: f64| -> Vec<f64> {
            let own = list.iter().filter(|(_, e)| e.get("blink").is_none_or(crate::read::truthy));
            own.map(|(t, _)| t + late).collect()
        };
        let mut told = blinks(&events, 0.03);
        told.extend(blinks(&glances, 0.02));
        Ok(Gaze {
            away: (0..n).map(|i| sum(&w, i)).collect(),
            glancing: (0..n).map(|i| sum(&g, i)).collect(),
            eyes,
            head,
            eye,
            lift,
            events: events.len(),
            glances: glances.len(),
            blinks: told,
        })
    }

    /// 0..1: how much of her base lids a look leaves.
    pub fn lids(&self, i: usize) -> f64 {
        (1.0 - self.away[i]) * (1.0 - self.glancing[i].min(1.0))
    }
}

type Points = Vec<Vector3>;

/// The gaze's walk: the middle of her eyes, the idle target and every other one on every frame, in the armature's frame. The
/// scene is left on the last frame.
fn sample(ctx: &mut Ctx, m: &Member, clock: &Clock, idle: Option<&Target>, refs: &[Target]) -> Result<(Points, Option<Points>, Vec<Points>)> {
    let mut eyes: Vec<&str> = ["eye.L", "eye.R"].iter().filter_map(|k| m.bones.get(k)).collect();
    if eyes.is_empty() {
        eyes.push(m.bones.need("head")?);
    }
    let mut req = Request::new();
    req.world(m.arm).bones(m.arm, &eyes, false, true, false).world(m.root);
    for r in idle.into_iter().chain(refs) {
        r.ask(&mut req);
    }
    let got = ctx.sc.sample(&req, &clock.frames, Then::Last)?;
    let b = got.bones(m.arm)?;
    let at = eyes.iter().map(|e| b.index(e)).collect::<Result<Vec<_>>>()?;
    let share = (1.0 / eyes.len() as f64) as f32;
    let middle = b.head.chunks_exact(b.names.len()).map(|f| at.iter().fold(Vector3::default(), |s, &k| s + Vector3::from(f[k])) * share);
    let back: Vec<Matrix4> = got
        .matrix_world(m.arm)?
        .iter()
        .map(|w| w.inverted().ok_or_else(|| anyhow!("{}: her armature is flat", m.name)))
        .collect::<Result<_>>()?;
    let own = |t: &Target| -> Result<Points> { Ok(t.points(&got)?.iter().zip(&back).map(|(p, w)| *w * *p).collect()) };
    let middle = middle.collect();
    Ok((middle, idle.map(own).transpose()?, refs.iter().map(own).collect::<Result<_>>()?))
}

/// How her spine and head move, radians: `lean` forward, `turn` and `tilt` toward her left.
struct Life {
    lean: Vec<f64>,
    turn: Vec<f64>,
    tilt: Vec<f64>,
    head_tilt: Vec<f64>,
    head_turn: Vec<f64>,
    /// The head's own, down: nod, bobs, keys, less the lift of a glance.
    nod: Vec<f64>,
    breath: Vec<f64>,
    sway: Vec<f64>,
}

impl Life {
    fn read(ctx: &mut Ctx, name: &str, spec: &Table, clock: &Clock, gaze: &Gaze, doing: Doing) -> Result<Life> {
        let ts = &clock.ts;
        let n = clock.len();
        let empty = Table::new();
        let table = |k: &str| spec.get(k).and_then(Value::as_object).unwrap_or(&empty);
        let (br, sw, nd) = (table("breath"), table("sway"), table("nod"));
        let (per_min, deg) = (num(br, "per_min", 16.5)?, num(br, "deg", 0.6)?);
        let breath = clock.each(|t| pf::breathing(t, per_min, deg, 0.0));
        let (period, deg) = (num(sw, "period", 2.5)?, num(sw, "deg", 0.37)?);
        let sway = clock.each(|t| pf::sway(t, period, deg, 0.8));
        let (period, deg) = (num(nd, "period", 2.3)?, num(nd, "deg", 0.48)?.to_radians());
        let mut nod: Vec<f64> = (0..n).map(|i| deg * (TAU * ts[i] / period).sin() * (1.0 - gaze.away[i])).collect();
        for (b, at) in beat_tables(spec, "bob", name)? {
            let (beats, accent) = beat_marks(ctx, b, &at, 1.6)?;
            let (deg, window) = (num(b, "deg", 1.5)?.to_radians(), Window::read(b, 0.15)?);
            let pulse = pf::beat_pulse(ts, &beats, 0.06, 0.22, accent.as_deref());
            (0..n).for_each(|i| nod[i] += window.at(ts[i]) * deg * pulse[i]);
        }
        let keyed = |k: &str| -> Result<Vec<f64>> {
            let mut v = match spec.get(k) {
                Some(v) => pf::eased_keys(ts, v)?,
                None => vec![0.0; n],
            };
            v.iter_mut().for_each(|x| *x = x.to_radians());
            Ok(v)
        };
        let jolts = match spec.get("startle") {
            Some(v) => pf::startles(ts, &crate::read::floats(v)?, 4.5, 0.35),
            None => vec![0.0; n],
        };
        let mut lean = keyed("lean")?;
        let (mut turn, mut tilt) = (keyed("turn")?, keyed("tilt")?);
        let (mut head_tilt, head_nod, mut head_turn) = (keyed("head_tilt")?, keyed("head_nod")?, keyed("head_turn")?);
        for i in 0..n {
            nod[i] += head_nod[i] - gaze.lift[i].to_radians();
            lean[i] -= jolts[i];
            if let Some(t) = doing.turned {
                turn[i] += t.plan.body[i].chest; // the chest leads a step_turn or a spin
            }
            if let Some(w) = doing.walked {
                turn[i] += w.plan.body[i].chest_turn; // a walk: the chest against the pelvis
                tilt[i] += w.plan.body[i].chest_tilt;
            }
            if let Some(g) = doing.groove {
                // the weight from foot to foot: the chest leans back over the hips, the head rights itself and nods late
                tilt[i] += g[i].tilt;
                turn[i] += g[i].turn;
                lean[i] += g[i].lean;
                head_tilt[i] += g[i].head_tilt;
                nod[i] += g[i].nod;
            }
            if let Some(h) = doing.hung {
                // a marionette: moved from outside, late and loose
                lean[i] += h.lean[i];
                tilt[i] += h.tilt[i];
                turn[i] += h.turn[i];
                head_tilt[i] += h.head_tilt[i];
                nod[i] += h.head_nod[i];
                head_turn[i] += h.head_turn[i];
            }
        }
        for key in ["rock", "head_rock"] {
            for (t, window) in rocks(spec, key, name)? {
                let (period, deg, phase) = (num(t, "period", 4.0)?, num(t, "deg", 0.0)?.to_radians(), num(t, "phase", 0.0)?);
                let to = match (key, t.get("axis").map_or(Some("side"), Value::as_str)) {
                    ("rock", Some("side")) => &mut tilt,
                    ("rock", Some("front")) => &mut lean,
                    ("rock", Some("turn")) => &mut turn,
                    (_, Some("side")) => &mut head_tilt,
                    (_, Some("front")) => &mut nod,
                    (_, Some("turn")) => &mut head_turn,
                    _ => bail!("perform.{name}.{key}: axis = \"side\", \"front\" or \"turn\", not {}", t["axis"].repr()),
                };
                (0..n).for_each(|i| to[i] += deg * (TAU * ts[i] / period + phase).sin() * window.at(ts[i]));
            }
        }
        Ok(Life { lean, turn, tilt, head_tilt, head_turn, nod, breath, sway })
    }
}

/// Keys the spine, the head and the eyes: her base pose, her life on it, and the turn to what she looks at shared by the neck,
/// the head and the eyes.
fn key_spine(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock, gaze: &Gaze, life: &Life, turned: Option<&travel::Turned>) -> Result<()> {
    let (k_head, k_neck) = (num(spec, "head_share", 0.7)?, num(spec, "neck_share", 0.35)?);
    let eye_max = num(spec, "eye_max", 24.0)?.to_radians();
    let mut limits = HeadLimits::default();
    if let Some(l) = spec.get("head_limits").and_then(Value::as_object) {
        limits = HeadLimits { yaw: num(l, "yaw", limits.yaw)?, up: num(l, "up", limits.up)?, down: num(l, "down", limits.down)? };
    }
    let two = m.bones.has("upper_body2");
    let base = |k: &str| m.base.as_ref().and_then(|b| b.spine.get(k)).copied().unwrap_or(Quaternion::IDENTITY);
    let [b1, b2, b3, b4] = ["upper_body", "upper_body2", "neck", "head"].map(base);
    let q = Quaternion::from_axis_angle;
    let toward = |b: Quaternion, t: f64| Quaternion::IDENTITY.slerp(b, t);
    let n = clock.len();
    let mut keys: [Vec<Quaternion>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
    for i in 0..n {
        let s = clock.settle[i];
        let mut q1 = q(UP, life.turn[i]) * q(BACK, life.tilt[i]) * q(LEFT, life.lean[i]) * q(UP, life.sway[i]) * toward(b1, s)?;
        let breath = q(LEFT, life.breath[i]);
        let mut q2 = if two { breath * toward(b2, s)? } else { breath * Quaternion::IDENTITY };
        if !two {
            (q1, q2) = (q1 * q2, Quaternion::IDENTITY); // breathing goes to the only chest bone
        }
        let chest = q1 * q2;
        let neck0 = chest * toward(b3, s)?;
        let head0 = neck0 * toward(b4, s)?;
        let look = (Vector3::from(gaze.head[i]) - gaze.eyes[i]).normalized();
        // a spin turns the head all the way to its spot
        let share = k_head + (1.0 - k_head) * turned.map_or(0.0, |t| t.plan.body[i].own);
        let ahead = head0 * FORWARD;
        let up = (head0 * UP).normalized();
        let aim = pf::clamp_look(ahead.normalized().into(), up.into(), look.into(), share, &limits);
        let full = ahead.rotation_difference(aim.map_or(look, Vector3::from));
        let neck = toward(full, share * k_neck)? * neck0;
        let head = q(UP, life.head_turn[i]) * q(BACK, life.head_tilt[i]) * q(LEFT, life.nod[i]) * toward(full, share)? * head0;
        let mut eye = (head * FORWARD).rotation_difference((Vector3::from(gaze.eye[i]) - gaze.eyes[i]).normalized());
        let angle = eye.angle();
        if angle > eye_max {
            eye = toward(eye, eye_max / angle)?;
        }
        let of = [q1, q2, chest.inverted() * neck, neck.inverted() * head, head.inverted() * (eye * head)];
        keys.iter_mut().zip(of).for_each(|(k, q)| k.push(q));
    }
    let [q1, q2, neck, head, eye] = &keys;
    for (bone, q) in [("upper_body", q1), ("upper_body2", q2), ("neck", neck), ("head", head), ("eye.L", eye), ("eye.R", eye)] {
        if let Some(b) = m.bones.get(bone) {
            key_bone_arm(&mut ctx.sc, m.arm, b, &clock.frames, q, How::LINEAR)?;
        }
    }
    Ok(())
}
