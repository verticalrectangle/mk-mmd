//! pose: each member's base pose (`[pose.<cast>]`, docs/design.md), eased in from the rest pose over the first
//! `settle_frames` of the pre-roll: the root on its seat, the hips, spine and head, the feet, the hands on their arms' IK
//! and what they hold. World-axis rotations are keyed with [`mk_ctx::keys`].

mod attach;
mod free;
mod grip;
mod hand;
mod keyed;
mod rig;

pub use free::free_hands;
pub use grip::picked_notes;
pub use hand::hand_rest;

use crate::read::{num, truthy};
use anyhow::{Result, anyhow, bail};
use grip::Card;
use hand::Read;
use keyed::{Goal, keys_of, time_of, use_of};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, Style, dumps};
use mk_base::xf::{Matrix3, Matrix4, Quaternion, Vector3};
use mk_build::drape;
use mk_build::fretting::{self as fr, Change};
use mk_build::pose_math::spine::{Head, spine};
use mk_build::pose_math::{armreach, keypress};
use mk_build::strum::{self, Technique};
use mk_ctx::keys::{How, key_bone_arm, key_bone_locs, key_bone_quats, key_prop};
use mk_ctx::prop::vec3;
use mk_ctx::rig::{attach_to_bone, axes, bone, resolve_bone, rest, world_head};
use mk_ctx::{BasePose, Ctx, HandRig, Member, Named, NeckGrip, Prop, Report, Seat, Side, Sides, Table, targets, wear};
use mk_scene::{Object, ObjectId, Request, Scene, Then};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::fmt;

/// The share of a lean and of a turn that `upper_body` takes; `upper_body2` takes the rest.
const SHARE: f64 = 0.6;

/// One arm of a member as it is posed. Displayed as its table's name.
pub(crate) struct Arm<'a> {
    pub m: &'a Member,
    pub side: Side,
    /// World directions: her back, and outward on this side.
    pub back: Vector3,
    pub out: Vector3,
}

impl fmt::Display for Arm<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "pose.{}.hands.{}", self.m.name, self.side.letter())
    }
}

fn table_of<'a>(t: &'a Table, key: &str) -> Option<&'a Table> {
    t.get(key).and_then(Value::as_object).filter(|t| !t.is_empty())
}

fn turn(axis: [f32; 3], deg: f64) -> Quaternion {
    Quaternion::from_axis_angle(axis.into(), deg.to_radians())
}

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// The seat of `sit`, slid by `sit_offset` (metres, in the seat prop's frame; the world's for a table), and the prop's use
/// entry or the table itself.
fn seat_of(ctx: &mut Ctx, spec: &Value, offset: Option<&Value>) -> Result<(Seat, Table)> {
    let off = offset.map_or(Ok(Vector3::ZERO), vec3)?;
    let (prop, u) = match spec {
        Value::String(s) => {
            let (p, u) = use_of(ctx, "sit", s, "sit")?;
            (Some(p), u)
        }
        Value::Object(t) => (None, t.clone()),
        v => bail!("sit = {}: \"prop:seat\" or a table {{hip, facing, ...}}", v.repr()),
    };
    let hip = u.get("hip").ok_or_else(|| anyhow!("sit {}: no `hip`", spec.repr())).and_then(vec3)? + off;
    let facing = u.get("facing").map_or(Ok(Vector3::new(0.0, -1.0, 0.0)), vec3)?;
    let z = num(&u, "floor_z", 0.0)?;
    let (hip, facing, floor_z) = match &prop {
        None => (hip, facing, z),
        Some(p) => {
            let floor = p.world(&mut ctx.sc, [0.0, 0.0, z].into())?;
            (p.world(&mut ctx.sc, hip)?, p.world_dir(&mut ctx.sc, facing)?, f64::from(floor[2]))
        }
    };
    let seat = Seat {
        hip,
        facing: Vector3::new(facing[0], facing[1], 0.0).normalized(),
        floor_z,
        pelvis: num(&u, "pelvis_deg", 6.0)?,
        back: num(&u, "back_deg", 0.0)?,
        prop: prop.map(|p| p.name),
    };
    Ok((seat, u))
}

/// Stands the root under the seat's hip point, facing its way; it rides the seat's prop.
fn place_root(sc: &mut Scene, root: ObjectId, seat: &Seat, prop: Option<&Prop>) -> Result<()> {
    let yaw = f64::from(seat.facing[0]).atan2(-f64::from(seat.facing[1]));
    let at = [f64::from(seat.hip[0]), f64::from(seat.hip[1]), seat.floor_z];
    let want = Matrix4::from_translation(at.into()) * Matrix4::rotation(yaw, Z.into());
    let Some(p) = prop else {
        sc.place(root, &want, None)?;
        return sc.update();
    };
    let inv = sc.world(p.root)?.inverted().ok_or_else(|| anyhow!("the seat {} is flat", p.name.repr()))?;
    sc.set_parent(root, Some(p.root))?;
    sc.edit(root).matrix_parent_inverse = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    sc.set_basis(root, &(inv * want))?;
    sc.update()
}

/// Eases a bone from rest to a rotation (the armature's axes) over the settle.
fn ease_turn(ctx: &mut Ctx, arm: ObjectId, bone: &str, q: Quaternion) -> Result<()> {
    let frames = [ctx.start as f64, ctx.settled() as f64];
    key_bone_arm(&mut ctx.sc, arm, bone, &frames, &[Quaternion::IDENTITY, q], How::BEZIER)
}

/// Eases a bone from rest to an offset (world) over the settle.
fn ease_loc(ctx: &mut Ctx, arm: ObjectId, bone: &str, by: Vector3) -> Result<()> {
    let frames = [ctx.start as f64, ctx.settled() as f64];
    key_bone_locs(&mut ctx.sc, arm, bone, &frames, &[Vector3::ZERO, by], How::BEZIER)
}

/// `[[pose.<cast>.drape]]`: each bone of a chain points along a direction of the author's choosing (a skirt over the lap, a
/// scarf), by the least rotation from its rest direction, whatever the bones above it do. How many bones were keyed.
fn drape_chains(ctx: &mut Ctx, m: &Member, specs: &Value) -> Result<usize> {
    let mut req = Request::new();
    req.all_bones(m.arm, true, false, false);
    let got = ctx.sc.sample_as(&req, &[ctx.settled() as f64], Then::Back, false)?;
    let posed = got.bones(m.arm)?;
    let frames = [ctx.start as f64, ctx.settled() as f64];
    let mut n = 0;
    for (k, d) in specs.as_array().into_iter().flatten().enumerate() {
        let at = |e: anyhow::Error| anyhow!("pose.{}.drape[{k}]: {e}", m.name);
        let list = |key: &str| d[key].as_array().ok_or_else(|| at(anyhow!("no list `{key}`")));
        let named = list("chain")?.iter().map(|b| resolve_bone(&ctx.sc, m.arm, &m.bones, b.as_str().unwrap_or("")));
        let chain: Vec<String> = named.collect::<Result<_>>().map_err(at)?;
        let dirs = list("dirs")?.iter().map(|d| Ok(vec3(d)?.into())).collect::<Result<Vec<_>>>().map_err(at)?;
        let mut ways = Vec::with_capacity(chain.len());
        for b in &chain {
            let b = bone(&ctx.sc, m.arm, b)?;
            ways.push((Vector3::from(b.tail_local) - Vector3::from(b.head_local)).into());
        }
        let first = chain.first().ok_or_else(|| at(anyhow!("an empty chain")))?;
        let parent = match bone(&ctx.sc, m.arm, first)?.parent.clone() {
            None => Matrix3::IDENTITY,
            Some(p) => {
                let still = rest(&ctx.sc, m.arm, &p)?.to_3x3().normalized().inverted();
                posed.matrix[posed.index(&p)?].to_3x3().normalized() * still.ok_or_else(|| at(anyhow!("{p} is flat at rest")))?
            }
        };
        let (turns, _) = drape::chain_keys(&ways, &dirs, parent.into()).map_err(at)?;
        let scale: Vec<f64> = match d.get("scale").and_then(Value::as_array).filter(|s| !s.is_empty()) {
            Some(s) => s.iter().filter_map(Value::as_f64).collect(),
            None => vec![1.0; chain.len()],
        };
        if scale.len() != chain.len() {
            return Err(at(anyhow!("{} scales for {} bones", scale.len(), chain.len())));
        }
        for ((b, r), s) in chain.iter().zip(turns).zip(scale) {
            ease_turn(ctx, m.arm, b, Matrix3::from(r).to_quaternion())?;
            if (s - 1.0).abs() > 1e-9 {
                // bunched cloth: the bone is shorter
                key_prop(&mut ctx.sc, m.arm, &format!("pose.bones[\"{b}\"].scale"), 1, &frames, &[1.0, s], How::BEZIER)?;
            }
            n += 1;
        }
    }
    Ok(n)
}

/// Where the feet go: a goal for each ankle in the world (only x and y count: the height is the model's own), None for one
/// that stays under the hips or goes before the seat.
fn feet_of(ctx: &mut Ctx, name: &str, feet: Option<&Value>, seat: Option<&(Seat, Table)>) -> Result<Sides<Option<Vector3>>> {
    let flat = |p: &Prop, ctx: &mut Ctx, u: &Table, s: Side| -> Result<Option<Vector3>> {
        let at = u.get(s.letter()).and_then(Value::as_array).filter(|l| l.len() >= 2);
        let at = at.and_then(|l| Some([l[0].as_f64()?, l[1].as_f64()?, 0.0]));
        let at = at.ok_or_else(|| anyhow!("prop {}: use.feet gives no `{}` [x, y]", p.name.repr(), s.letter()))?;
        p.world(&mut ctx.sc, at.into()).map(Some)
    };
    let of = match feet {
        None => return Ok(Sides::default()),
        Some(Value::String(f)) if f == "floor" => return Ok(Sides::default()),
        Some(Value::String(f)) if f == "seat" => {
            let Some((seat, u)) = seat else {
                bail!(
                    "pose.{name}.feet = \"seat\" is the feet of the seat the character sits on, and there is no `sit`: write feet \
                     = \"floor\" (standing: the feet stay on the floor under the hips), \"prop:feet\" or {{L = [x, y], R = [x, \
                     y]}}"
                );
            };
            let Some(p) = seat.prop.as_ref().and_then(|p| ctx.props.get(p)).cloned() else { return Ok(Sides::default()) };
            // the seat's own feet, else the only feet
            let own = u.get("name").and_then(Value::as_str);
            let own = p.use_point("feet", own).or_else(|_| p.use_point("feet", None)).ok().cloned();
            own.map(|u| (p, u))
        }
        Some(Value::String(f)) => {
            let (prop, _) = f.split_once(':').unwrap_or((f, ""));
            if !ctx.props.contains(prop) {
                let have: Vec<&str> = ctx.props.names().collect();
                bail!("pose.{name}.feet = {}: no prop {} (props: {})", f.repr(), prop.repr(), mk_base::pyjson::sorted(have));
            }
            Some(use_of(ctx, format_args!("pose.{name}.feet"), f, "feet")?)
        }
        Some(Value::Object(t)) if t.contains_key("L") && t.contains_key("R") => {
            let mut out = Sides::default();
            for s in Side::BOTH {
                out[s] = Some(match &t[s.letter()] {
                    Value::Array(l) if l.len() >= 2 => {
                        let n = |i: usize| l[i].as_f64().ok_or_else(|| anyhow!("pose.{name}.feet: expected [x, y]"));
                        [n(0)?, n(1)?, 0.0].into()
                    }
                    v => targets::point(ctx, v)?,
                });
            }
            return Ok(out);
        }
        Some(_) => bail!("pose.{name}.feet: a table gives both feet, {{L = [x, y], R = [x, y]}} (or a target each)"),
    };
    let Some((p, u)) = of else { return Ok(Sides::default()) };
    Ok(Sides([flat(&p, ctx, &u, Side::L)?, flat(&p, ctx, &u, Side::R)?]))
}

/// Keys the legs' IK goals to `feet` and `lift`, and turns the feet out by `toes`.
fn feet(ctx: &mut Ctx, m: &Member, spec: &Table, seat: Option<&(Seat, Table)>, base: &mut BasePose, info: &mut Table) -> Result<()> {
    let (name, arm) = (&m.name, m.arm);
    let [lat, back, _] = axes(&mut ctx.sc, m)?;
    let on_seat = json!("seat");
    let feet = spec.get("feet").or(seat.map(|_| &on_seat)).filter(|f| truthy(f));
    let none = Table::new();
    let lift = match spec.get("lift").filter(|l| truthy(l)) {
        None => &none,
        Some(Value::Object(l)) if l.keys().all(|k| k == "L" || k == "R") => l,
        Some(l) => bail!("pose.{name}.lift = {}: {{L = m, R = m}}, how far above its rest height each ankle goes", l.repr()),
    };
    if feet.is_some() || !lift.is_empty() {
        let at = feet_of(ctx, name, feet, seat)?;
        for s in Side::BOTH {
            let Some(ik) = m.bones.get(&s.of("leg_ik")) else { continue };
            let rise = num(lift, s.letter(), 0.0)?;
            if at[s].is_none() && seat.is_none() && rise == 0.0 {
                continue; // standing on the floor: the foot stays under the hips
            }
            let still = world_head(&mut ctx.sc, arm, ik)?;
            let to = match (at[s], seat) {
                (Some(p), _) => p,
                (None, None) => still,
                (None, Some((seat, _))) => {
                    // in front of the knee, legs as relaxed as the seat allows
                    let leg = (still - world_head(&mut ctx.sc, arm, m.bones.side("leg", s)?)?).length();
                    seat.hip - back * leg * 0.55f64 + lat * (if s.right() { -0.1f64 } else { 0.1 })
                }
            };
            let goal = Vector3::from([f64::from(to[0]), f64::from(to[1]), f64::from(still[2]) + rise]);
            ease_loc(ctx, arm, ik, goal - still)?;
            base.feet[s] = Some(goal - still);
        }
    }
    for (s, deg) in table_of(spec, "toes").into_iter().flatten() {
        let deg = deg.as_f64().ok_or_else(|| anyhow!("pose.{name}.toes.{s} = {}: expected degrees", deg.repr()))?;
        if let Some((side, ik)) = Side::read(s).and_then(|s| Some((s, m.bones.get(&s.of("leg_ik"))?))).filter(|_| deg != 0.0) {
            ease_turn(ctx, arm, ik, turn(Z, deg))?;
            base.toes[side] = Some(deg);
        }
        let toes = info.entry("toes").or_insert_with(|| json!({}));
        toes[s.as_str()] = deg.into();
    }
    Ok(())
}

/// Keys the root on its seat, the hips, the spine and the head, and the feet.
fn body(ctx: &mut Ctx, m: &Member, spec: &Table, info: &mut Table) -> Result<Option<Seat>> {
    let seat = match spec.get("sit").filter(|s| truthy(s)) {
        Some(s) => Some(seat_of(ctx, s, spec.get("sit_offset"))?),
        None => None,
    };
    if let Some((s, _)) = &seat {
        let p = s.prop.as_ref().and_then(|p| ctx.props.get(p));
        place_root(&mut ctx.sc, m.root, s, p)?;
    }
    // `hips` slides and turns the pelvis of a standing body too: her frame into the world, the armature's axes
    let none = Table::new();
    let hp = table_of(spec, "hips");
    let h = hp.unwrap_or(&none);
    let shift = h.get("shift").map_or(Ok(Vector3::ZERO), vec3)?;
    let shift = ctx.sc.world(m.root)?.to_3x3().normalized() * shift;
    let [yaw, roll, pitch] = [num(h, "yaw", 0.0)?, num(h, "roll", 0.0)?, num(h, "pitch", 0.0)?];
    let turned = turn(Z, yaw) * turn(Y, roll) * turn(X, pitch);
    let turns = [yaw, roll, pitch].iter().any(|v| *v != 0.0);
    let mut centre = Vector3::ZERO;
    let mut pelvis = if turns { turned } else { Quaternion::IDENTITY };
    if let Some((s, _)) = &seat {
        let (l, r) = (m.bones.need("leg.L")?, m.bones.need("leg.R")?);
        let hips = (world_head(&mut ctx.sc, m.arm, l)? + world_head(&mut ctx.sc, m.arm, r)?) / 2.0f64;
        centre = s.hip - hips + shift;
        ease_loc(ctx, m.arm, m.bones.need("center")?, centre)?;
        pelvis = turned * turn(X, -s.pelvis);
        ease_turn(ctx, m.arm, m.bones.need("lower_body")?, pelvis)?;
        info.insert("hip_offset".into(), json!(centre.to_f64().map(|v| py_round(v, 4))));
    } else if let Some(h) = hp {
        if shift.length() > 0.0 {
            ease_loc(ctx, m.arm, m.bones.need("center")?, shift)?;
            centre = shift;
        }
        if turns {
            ease_turn(ctx, m.arm, m.bones.need("lower_body")?, turned)?;
        }
        info.insert("hips".into(), h.clone().into());
    }

    let lean = num(spec, "lean", 0.0)? + seat.as_ref().map_or(0.0, |s| -s.0.back);
    let h = table_of(spec, "head").unwrap_or(&none);
    let still = Head::default();
    let head = Head {
        roll: num(h, "roll", still.roll)?,
        yaw: num(h, "yaw", still.yaw)?,
        pitch: num(h, "pitch", still.pitch)?,
        neck: num(h, "neck", still.neck)?,
    };
    let shares = (num(spec, "lean_share", SHARE)?, num(spec, "turn_share", SHARE)?);
    let sp = spine(m.bones.has("upper_body2"), lean, num(spec, "turn", 0.0)?, &head, shares)?;
    let mut added = Named::default();
    for (sem, q) in [("upper_body", Some(sp.upper_body)), ("neck", Some(sp.neck)), ("head", Some(sp.head)), ("upper_body2", sp.upper_body2)] {
        if let Some(q) = q {
            ease_turn(ctx, m.arm, m.bones.need(sem)?, q)?;
            added.insert(sem, q);
        }
    }
    let mut base = BasePose {
        spine: added,
        chain: [sp.chest_at, sp.neck_at, sp.head_at],
        center: centre,
        lower_body: pelvis,
        feet: Sides::default(),
        toes: Sides::default(),
    };
    feet(ctx, m, spec, seat.as_ref(), &mut base, info)?;
    let seat = seat.map(|s| s.0);
    let own = ctx.cast.get_mut(&m.name).expect("a posed member");
    (own.base, own.seat) = (Some(base), seat.clone());
    Ok(seat)
}

/// A frame the wrist's miss is measured on.
type Probe = Vec<(String, Side, Vec<f64>)>;

/// A hand's grip over the clip, whatever holds.
struct Gripped {
    grip: grip::Grip,
    goals: Vec<Goal>,
    fingers: Vec<(f64, Named<Quaternion>)>,
    pluck: Option<mk_ctx::Pluck>,
    how: How,
}

/// Solves what a hand holds and says where that takes it.
fn hold(ctx: &mut Ctx, read: &mut Read, arm: &Arm, h: &Table, card: &Card, pole: Vector3, probe: &mut Vec<f64>) -> Result<Gripped> {
    let f1 = ctx.settled() as f64;
    let (neck, strums) = (card.is("neck"), card.is("strum"));
    let specs = match card.entry.as_ref().filter(|_| strums) {
        Some(u) => grip::strum_specs(ctx, &arm.m.name, arm.side, u, &arm.to_string())?,
        None => None,
    };
    let plucks = strums && specs.is_some_and(|s| s.1 == Technique::Fingers);
    let picks = strums && !plucks;
    let keys = h.get("keys").and_then(Value::as_array).filter(|k| !k.is_empty());
    if let Some(keys) = keys {
        if !(neck || picks) {
            bail!(
                "{arm}: grip and keys cannot be combined (only a neck grip takes keys: {{t, fret, chord}}, and a pick hand's \
                 strum grip places it lets go to)"
            );
        }
        if picks {
            strum::let_go(keys).map_err(|e| anyhow!("{arm}: {e}"))?;
        }
    }
    let mut changes: Vec<Change<(Matrix4, Named<Quaternion>)>> = Vec::new();
    let (mut pluck, mut how) = (None, How::BEZIER);
    let mut g = match card.both() {
        Some((p, u)) if neck => {
            let f = grip::neck_grips(ctx, read, arm, h, u, pole)?;
            changes = f.changes;
            // the strings it holds down, for the strings that ring
            let rings = NeckGrip {
                prop: p.name.clone(),
                entry: u.clone(),
                states: f.states,
                press: num(h, "press", fr::PRESS)?,
                placed: f.placed,
            };
            ctx.cast.get_mut(&arm.m.name).expect("a posed member").necks[arm.side] = Some(rings);
            f.grip
        }
        Some(card) if plucks => {
            let (g, stations) = grip::pluck_grips(ctx, read, arm, h, card, pole)?;
            pluck = Some(stations);
            g
        }
        _ => grip::grip(ctx, read, arm, h, pole)?,
    };
    let (mut goals, mut fingers): (Vec<Goal>, Vec<_>) =
        fr::change_keys((g.goal, g.bones.clone()), &changes, f1).into_iter().map(|(f, (m, b))| ((f, m), (f, b))).unzip();
    if let Some(pen) = &g.pen {
        goals = grip::pen_goals(ctx, arm, h, pen)?; // the nib follows a track: a goal on every frame
        how = How::LINEAR;
        probe.extend(goals.iter().map(|g| g.0).filter(|f| *f >= f1).step_by(6));
    } else {
        probe.extend(changes.iter().map(|c| c.land.ceil())); // reach at every landing
    }
    if let Some((ob, at)) = g.pick {
        attach_to_bone(&mut ctx.sc, ob, arm.m.arm, arm.m.bones.side("wrist", arm.side)?, &at)?;
    }
    if let Some(card) = card.both().filter(|_| (neck || strums) && g.pen.is_none()) {
        let turned = grip::turn_pole(ctx, arm, card, &goals, &g.goal, pluck.as_ref())?;
        if turned != 0.0 {
            g.digest.insert("pole_turn_deg".into(), turned.into());
        }
    }
    ctx.log(format_args!("grip {} {} {}", arm.m.name, arm.side.letter(), dumps(&g.digest, Style::PLAIN)?));
    if let Some((p, _)) = card.both().filter(|_| picks && keys.is_some()) {
        // where the pick hand lets go of the strings, and back; its fingers too
        goals.extend(keyed::let_go_goals(ctx, arm, h, &g.goal, p)?);
        for k in keys_of(h) {
            probe.push(ctx.frame(time_of(k)?).ceil());
        }
        fingers = keyed::let_go_fingers(ctx, read, arm, h, fingers)?;
    }
    Ok(Gripped { grip: g, goals, fingers, pluck, how })
}

/// Where the elbow's pole stands before a grip or a move says otherwise, `at` the shoulder in the settled pose.
fn home_pole(ctx: &mut Ctx, arm: &Arm, h: &Table, card: &Card, at: Vector3) -> Result<Vector3> {
    if let Some(p) = h.get("pole").filter(|p| !p.is_null()) {
        return targets::point(ctx, p);
    }
    let [out, back, down] = if card.is("strum") {
        [0.45, 0.12, 0.08] // a strumming elbow: out to the side, over the body's edge
    } else if card.is("neck") {
        [0.15, 0.08, 0.40] // a fretting elbow hangs under the shoulder
    } else {
        armreach::POLE
    };
    Ok(at + arm.out * out + arm.back * back - Vector3::from(Z) * down)
}

/// Rigs and keys one hand.
#[expect(clippy::too_many_arguments, reason = "the hand's, the member's and the report's")]
fn pose_hand(
    ctx: &mut Ctx,
    read: &mut Read,
    arm: &Arm,
    h: &Table,
    rig: rig::Rig,
    seat: Option<&Seat>,
    shoulder: Vector3,
    info: &mut Table,
    probe: &mut Vec<f64>,
) -> Result<()> {
    let (m, s) = (arm.m, arm.side.letter());
    let (f0, target, pole) = (ctx.start as f64, rig.ik.target, rig.ik.pole);
    ctx.cast.get_mut(&m.name).expect("a posed member").ik[arm.side] = Some(rig.ik);
    let card = Card::of(ctx, h);
    let home = home_pole(ctx, arm, h, &card, shoulder)?;
    ctx.sc.edit(pole).location = home.to_f64();
    if let Some(p) = seat.and_then(|s| s.prop.as_ref()).and_then(|p| ctx.props.get(p)) {
        rig::reparent(&mut ctx.sc, &[target, pole], p.root)?;
    }
    // a goal rides what the hand says: an object (a wheel) or a bone of hers (her chest); a hand on a neck or strings goes
    // with the prop, a writing one with its page
    let named = h.get("ride").and_then(Value::as_str).map(str::to_owned);
    let held = card.both().filter(|_| card.is("neck") || card.is("strum")).map(|(p, _)| p.root);
    let page = h.get("strokes").and_then(|s| s.get("on")?.as_str()).and_then(|on| ctx.props.get(on.split(':').next()?));
    let object = held.or(page.map(|p| p.root)).map(|r| ctx.sc[r].name.clone());
    let mut ride = None;
    let mut ride_inv = None;
    if let Some(on) = named.or(object).filter(|r| !r.is_empty()) {
        if on.starts_with("cast:") {
            let (b, head_inv) = rig::ride_bone(ctx, arm, &on)?;
            let stood = head_inv.inverted().ok_or_else(|| anyhow!("{arm}: ride {}: the bone is flat", on.repr()))?;
            attach_to_bone(&mut ctx.sc, target, m.arm, &b, &Matrix4::IDENTITY)?;
            attach_to_bone(&mut ctx.sc, pole, m.arm, &b, &(head_inv * Matrix4::from_translation(home)))?;
            ride_inv = Some(keyed::tail_of(&ctx.sc, m.arm, &b)? * head_inv);
            info.entry("ride").or_insert_with(|| json!({}))[s] = b.as_str().into();
            ride = Some((b, stood));
        } else {
            let ob = ctx.sc.find::<Object>(&on).ok_or_else(|| anyhow!("{arm}: ride object {} not found", on.repr()))?;
            // a prop she wears goes where she goes: her elbow with it, or a step leaves the pole behind and twists the arm
            let worn = card.prop.as_ref().and_then(|p| ctx.props.get(&p.name));
            let worn = worn.is_some_and(|p| p.root == ob && p.worn.as_ref().is_some_and(|w| w.cast == m.name));
            let with = [target, pole];
            rig::reparent(&mut ctx.sc, &with[..if worn { 2 } else { 1 }], ob)?;
        }
    }
    if h.get("notes").is_some_and(|n| !n.is_null()) && !card.is("neck") {
        bail!("{arm}: `notes` is a fretting hand's bass line: it needs a neck grip (grip = \"<prop>:neck\")");
    }
    let grips = h.get("grip").is_some_and(truthy);
    if let Some(presses) = h.get("presses").filter(|p| !p.is_null()) {
        if grips {
            bail!("{arm}: `presses` curl the hand's own `fingers`: not with a grip");
        }
        let flat = json!("flat");
        let own = h.get("fingers").filter(|v| truthy(v)).unwrap_or(&flat);
        let keys = h.get("keys").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
        keypress::check_keys(own, presses, keys, &format!("{arm}.presses"))?;
    }
    let mut gripped = if grips { Some(hold(ctx, read, arm, h, &card, home, probe)?) } else { None };
    let targets;
    let (goals, how) = match &gripped {
        Some(g) => (&g.goals, g.how),
        None => {
            targets = keyed::hand_targets(ctx, arm, h)?;
            (&targets, How::BEZIER)
        }
    };
    let under = |ctx: &mut Ctx, o: ObjectId| -> Result<Matrix4> {
        let Some(p) = ctx.sc.parent(o) else { return Ok(Matrix4::IDENTITY) };
        ctx.sc.world(p)?.inverted().ok_or_else(|| anyhow!("{arm}: {} is flat", ctx.sc[p].name))
    };
    let par_inv = ride_inv.map_or_else(|| under(ctx, target), Ok)?;
    let pole_inv = ride_inv.map_or_else(|| under(ctx, pole), Ok)?;
    keyed::key_goal(&mut ctx.sc, target, goals, &par_inv, how)?;
    let sight = keyed::sight_ride(ctx, arm, h, target)?;
    if !sight.is_empty() {
        let runs: Vec<[f64; 2]> = sight.iter().map(|r| [py_round(r.0, 1), py_round(r.1, 1)]).collect();
        info.entry("sight").or_insert_with(|| json!({}))[s] = json!(runs);
    }
    let full = rig.cons.into_iter().map(|(b, c)| {
        let share = rig::influence(&ctx.sc, m.arm, &b, &c)?;
        Ok((b, c, share))
    });
    let full: Vec<(String, String, f64)> = full.collect::<Result<_>>()?;
    let mut pluck = gripped.as_mut().and_then(|g| g.pluck.take());
    for (_, st) in pluck.iter_mut().flat_map(|p| &mut p.stations) {
        st.local = par_inv * st.goal;
    }
    keyed::key_move_poles(ctx, arm, pole, h, home, &pole_inv)?;
    keyed::key_ik(ctx, arm, &keyed::Held { full: &full, fore: &rig.fore, bend: rig.bend }, h.get("ik"), &[])?;
    let done = HandRig {
        ik: rig.ik,
        fore: rig.fore,
        bend: rig.bend,
        par_inv,
        ride,
        pole_loc: ctx.sc.object(pole).location.into(),
        pole_world: home,
        pole_inv,
        hand: h.clone(),
        back: arm.back,
        out_dir: arm.out,
        full,
        pluck,
    };
    ctx.cast.get_mut(&m.name).expect("a posed member").hands[arm.side] = Some(done);
    if let Some(ik) = h.get("ik").filter(|k| !k.is_null()) {
        // a hand let go follows the member's strips (a walk's arm swing), which compose with its own keys
        ctx.sc.anim_mut(m.arm)?.action_blend_type = "COMBINE".into();
        info.entry("ik").or_insert_with(|| json!({}))[s] = ik.as_array().map_or(0, Vec::len).into();
    }
    if let Some(g) = gripped {
        info.entry("grip").or_insert_with(|| json!({}))[s] = g.grip.digest.into();
        let frames: Vec<f64> = std::iter::once(f0).chain(g.fingers.iter().map(|k| k.0)).collect();
        for (b, _) in g.fingers[0].1.iter() {
            let q = |k: &Named<Quaternion>| k.get(b).copied().ok_or_else(|| anyhow!("{arm}: a grip leaves {b} out"));
            let quats = std::iter::once(Ok(Quaternion::IDENTITY)).chain(g.fingers.iter().map(|k| q(&k.1))).collect::<Result<Vec<_>>>()?;
            key_bone_quats(&mut ctx.sc, m.arm, b, &frames, &quats, How::BEZIER)?;
        }
    } else if shaped(h) {
        hand::key_fingers(ctx, read, m, arm.side, h, None)?;
    }
    Ok(())
}

/// Whether a hand's table shapes its fingers.
fn shaped(h: &Table) -> bool {
    let has = |t: &Table, k: &str| t.get(k).is_some_and(truthy);
    has(h, "fingers") || h.get("presses").is_some_and(truthy) || keys_of(h).iter().any(|k| has(k, "fingers"))
}

/// Poses one member; her part of the report.
fn pose_member(ctx: &mut Ctx, m: &Member, spec: &Table, probe: &mut Probe) -> Result<Table> {
    let mut info = Table::new();
    let seat = body(ctx, m, spec, &mut info)?;
    if let Some(k) = spec.get("knees").filter(|k| truthy(k)) {
        info.insert("knees".into(), rig::knee_poles(ctx, m, k)?);
    }
    if let Some(d) = spec.get("drape").filter(|d| truthy(d)) {
        info.insert("drape_bones".into(), drape_chains(ctx, m, d)?.into());
    }
    // what she wears (a guitar on its strap) is on its bone before the hands go to it
    let worn = wear::apply(ctx, &m.name)?;
    if !worn.is_empty() {
        info.insert("wear".into(), worn.into());
    }

    let [lat, back, _] = axes(&mut ctx.sc, m)?;
    let mut hands = Vec::with_capacity(2);
    for side in Side::BOTH {
        let Some(h) = table_of(spec, "hands").and_then(|h| table_of(h, side.letter())) else { continue };
        let arm = Arm { m, side, back, out: if side.right() { -lat } else { lat } };
        let h = if h.get("steady").is_some_and(|s| !s.is_null()) { grip::steady(ctx, &arm, h)? } else { h.clone() };
        hands.push((arm, h));
    }
    // both arms rigged first, so what the hands read comes after one change of the scene's objects
    let rigs = hands.iter().map(|(a, _)| rig::arm_ik(ctx, a)).collect::<Result<Vec<_>>>()?;
    // where the settled pose has the shoulders (a seat lowers them), both in one read: no arm's rig or keys move them
    let uppers = hands.iter().map(|(a, _)| m.bones.side("arm", a.side)).collect::<Result<Vec<_>>>()?;
    let mut shoulders = Vec::with_capacity(2);
    if !hands.is_empty() {
        let got = mk_ctx::rig::settled(&mut ctx.sc, m.arm, &uppers, ctx.start + ctx.settle, &[])?;
        let bones = got.bones(m.arm)?;
        for b in &uppers {
            shoulders.push(got.matrix_world(m.arm)?[0] * Vector3::from(bones.head[bones.index(b)?]));
        }
    }
    let mut read = Read::default();
    for (((arm, h), rig), at) in hands.iter().zip(rigs).zip(shoulders) {
        let mut frames = vec![ctx.settled() as f64];
        pose_hand(ctx, &mut read, arm, h, rig, seat.as_ref(), at, &mut info, &mut frames)?;
        probe.push((m.name.clone(), arm.side, frames));
    }
    let frames = [ctx.start as f64, ctx.settled() as f64];
    for (s, shape) in table_of(spec, "fingers").into_iter().flatten() {
        let side = Side::read(s).ok_or_else(|| anyhow!("pose.{}.fingers.{s}: L or R", m.name))?;
        for (b, q) in read.shape(&mut ctx.sc, m, side, shape)?.iter() {
            key_bone_quats(&mut ctx.sc, m.arm, b, &frames, &[Quaternion::IDENTITY, *q], How::BEZIER)?;
        }
    }
    Ok(info)
}

/// Reads the meshes the hands' skin is taken from side by side: the scene keeps each.
fn read_meshes(ctx: &Ctx) {
    let shapes = |name: &str| ctx.section("pose", name).is_some_and(|p| p.contains_key("hands") || p.contains_key("fingers"));
    let moved = |name: &str| ctx.data.get("move").is_some_and(|m| m.get(name).is_some());
    let all: Vec<ObjectId> = ctx.cast.iter().filter(|(n, _)| shapes(n) || moved(n)).flat_map(|(_, m)| m.meshes.iter().copied()).collect();
    let sc = &ctx.sc;
    // one that cannot be read says so where it is used
    all.par_iter().for_each(|&o| drop(sc.geometry(o)));
}

/// Poses the cast.
pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    read_meshes(ctx);
    let moves = crate::moves::apply(ctx)?;
    if !moves.is_empty() {
        out.insert("moves".into(), moves.into());
    }
    ctx.check_tables("pose")?;
    let mut probe = Probe::new();
    ctx.sc.goto(ctx.start as i32)?; // vehicles may have moved the props: one consistent frame
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    for name in names {
        let m = ctx.cast.get(&name).expect("a member").clone();
        let spec = ctx.section("pose", &name).cloned();
        let there = spec.is_some();
        let Some(spec) = spec.filter(|s| !s.is_empty()) else {
            // nothing to pose, but a prop she wears is still put on her
            let worn = wear::apply(ctx, &name)?;
            if !worn.is_empty() {
                out.insert(name, json!({"wear": worn}));
            } else if there {
                ctx.log(format_args!(
                    "WARNING pose.{name}: the table is empty, so nothing is posed (give it keys, or remove it)"
                ));
            }
            continue;
        };
        let info = pose_member(ctx, &m, &spec, &mut probe)?;
        ctx.log(format_args!("pose {name}"));
        out.insert(name, info.into());
    }
    out.insert("attached".into(), attach::attach_props(ctx)?.into());
    // what the gag moves hold: in a fist, hugged to the chest
    let held = crate::moves::attach_held(ctx)?;
    if !held.is_empty() {
        out.insert("held".into(), held.into());
    }
    // worn props' leads hang from their jacks to the floor
    let cables = wear::fit_cables(ctx)?;
    if !cables.is_empty() {
        out.insert("cables".into(), cables.into());
    }
    let errors = attach::ik_errors(ctx, &probe)?;
    if !errors.is_empty() {
        out.insert("ik_error_mm".into(), errors.into());
    }
    Ok(out)
}
