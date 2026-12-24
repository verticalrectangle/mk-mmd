//! Where a hand goes, and its keys: the goal its arm's IK follows, how much of the IK it feels, the elbow's pole.

use super::Arm;
use crate::read::{num, truthy};
use super::rig::{hand_matrix, key_pole_at, ride_bone};
use anyhow::{Result, anyhow, bail};
use mk_base::np::interp1;
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix4, Quaternion, Vector3};
use mk_build::pose_math::spine::eased;
use mk_ctx::keys::{How, key_bone_quats, key_prop, key_vec};
use mk_ctx::prop::vec3;
use mk_ctx::rig::{attach_to_bone, bone, resolve_bone, settled_head, world_head};
use mk_ctx::{Ctx, Named, Prop, Table, targets};
use mk_scene::{ObjectId, Scene};
use serde_json::Value;

/// Seconds a hand held with the head is handed to it and back in.
const SIGHT_RAMP: f64 = 0.1;

/// A goal on a frame.
pub type Goal = (f64, Matrix4);

/// The value on frame `f`, an earlier one there replaced.
pub fn put<T>(keys: &mut Vec<(f64, T)>, f: f64, v: T) {
    match keys.iter_mut().find(|k| k.0 == f) {
        Some(k) => k.1 = v,
        None => keys.push((f, v)),
    }
}

/// A hand's `keys`, as they are written.
pub fn keys_of(h: &Table) -> Vec<&Table> {
    h.get("keys").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_object).collect()
}

/// A key's clip second.
pub fn time_of(k: &Table) -> Result<f64> {
    k.get("t").and_then(Value::as_f64).ok_or_else(|| anyhow!("keys: {} has no time `t`", Value::Object(k.clone()).repr()))
}

/// A hand's `keys` in time order.
pub fn timed(h: &Table) -> Result<Vec<(f64, &Table)>> {
    let mut out: Vec<(f64, &Table)> = keys_of(h).into_iter().map(|k| Ok((time_of(k)?, k))).collect::<Result<_>>()?;
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

/// The direction `key` of the first table that gives one.
fn direction(tables: &[&Table], key: &str) -> Result<Option<Vector3>> {
    tables.iter().find_map(|t| t.get(key)).filter(|v| !v.is_null()).map(vec3).transpose()
}

/// (frames, shares) of a hand's arm IK: none at the pre-roll's start, all of it from the settle's end on, or as much as
/// the hand's `ik` keys say ([[t, share], ...], eased between keys and held outside them; the share at the settle's end is
/// the one the settle reaches).
pub fn ik_shares(ctx: &Ctx, arm: &Arm, ik: Option<&Value>) -> Result<(Vec<f64>, Vec<f64>)> {
    let (f0, f1) = (ctx.start as f64, ctx.settled() as f64);
    let Some(ik) = ik.filter(|v| !v.is_null()) else { return Ok((vec![f0, f1], vec![0.0, 1.0])) };
    let pair = |k: &Value| match k.as_array().map(Vec::as_slice) {
        Some([t, v]) => Some((t.as_f64()?, v.as_f64()?)),
        _ => None,
    };
    let keys: Option<Vec<(f64, f64)>> = ik.as_array().filter(|l| !l.is_empty()).and_then(|l| l.iter().map(pair).collect());
    let Some(keys) = keys else { bail!("{arm}.ik: expected [[t, share], ...] (clip seconds, shares 0..1)") };
    if keys.iter().any(|k| !(0.0..=1.0).contains(&k.1)) || keys.windows(2).any(|w| w[1].0 < w[0].0) {
        bail!("{arm}.ik: shares are 0..1 and the keys in time order");
    }
    let (at, vs): (Vec<f64>, Vec<f64>) = keys.iter().map(|k| (ctx.frame(k.0), k.1)).unzip();
    let (mut frames, mut shares) = (vec![f0, f1], vec![0.0, interp1(f1, &at, &vs)]);
    for (f, v) in at.into_iter().zip(vs).filter(|k| k.0 > f1) {
        frames.push(f);
        shares.push(v);
    }
    Ok((frames, shares))
}

/// Keys a hand's goal empty, its goals (world) read in its parent's frame.
pub fn key_goal(sc: &mut Scene, target: ObjectId, goals: &[Goal], par_inv: &Matrix4, how: How) -> Result<()> {
    let mut goals: Vec<&Goal> = goals.iter().collect();
    goals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let frames: Vec<f64> = goals.iter().map(|g| g.0).collect();
    let local: Vec<Matrix4> = goals.iter().map(|g| *par_inv * g.1).collect();
    let locs: Vec<[f64; 3]> = local.iter().map(|m| m.translation().to_f64()).collect();
    let mut rots: Vec<[f64; 4]> = local.iter().map(|m| m.to_quaternion().to_f64()).collect();
    mk_ctx::keys::continuous(&mut rots);
    key_vec(sc, target, "location", &frames, &locs, how)?;
    key_vec(sc, target, "rotation_quaternion", &frames, &rots, how)
}

/// Carries the hand with the head over each run of its keys marked `sight` (a place seen through: a ring held at the eye).
/// A second goal `<name>_sight.<side>` rides the head and holds those keys' goals, read in the head's frame as it stands in
/// the settled pose, and the hand's goal copies it from the run's first key to its last, handed over in [`SIGHT_RAMP`]
/// before and after: riding the chest, the ring would slide off the eye with every nod. Keyed again when the moves are
/// compiled again. Returns the runs (first frame, last frame).
pub fn sight_ride(ctx: &mut Ctx, arm: &Arm, h: &Table, target: ObjectId) -> Result<Vec<(f64, f64)>> {
    let keys = keys_of(h);
    let ramp = SIGHT_RAMP * ctx.fps;
    let sees = |k: &Table| k.get("sight").is_some_and(truthy);
    let mut runs: Vec<(f64, f64)> = Vec::new();
    for (i, k) in keys.iter().enumerate().filter(|(_, k)| sees(k)) {
        let f = ctx.frame(time_of(k)?);
        match runs.last_mut() {
            // two holds too close to hand over between are one
            Some(run) if sees(keys[i.max(1) - 1]) || f - run.1 <= 2.0 * ramp => run.1 = f,
            _ => runs.push((f, f)),
        }
    }
    runs.retain(|r| r.1 - r.0 > 1e-6);
    const NAME: &str = "mk_sight";
    let share = format!("constraints[\"{NAME}\"].influence");
    let there = ctx.sc.constraint(target, NAME)?.is_some();
    if runs.is_empty() {
        if there {
            ctx.sc.edit_constraint(target, NAME, |c| c.influence = 0.0)?;
            let at = [ctx.settled() as f64];
            key_prop(&mut ctx.sc, target, &share, 0, &at, &[0.0], How::CONSTANT)?;
        }
        return Ok(runs);
    }
    let (head, head_inv) = ride_bone(ctx, arm, &format!("cast:{}.head", arm.m.name))?;
    let name = format!("{}_sight.{}", arm.m.name, arm.side.letter());
    let helper = match ctx.sc.find(&name) {
        Some(o) => o,
        None => {
            let rig = ctx.sc.make_collection("Rig", None)?;
            let o = ctx.sc.make_empty(&name, Some(rig), None)?;
            super::rig::shown(&mut ctx.sc, o, 0.03);
            ctx.sc.set_rotation_mode(o, "QUATERNION");
            attach_to_bone(&mut ctx.sc, o, arm.m.arm, &head, &Matrix4::IDENTITY)?;
            o
        }
    };
    let held: Vec<&Table> = keys.into_iter().filter(|k| sees(k)).collect();
    let goals = key_goals(ctx, arm, h, &held)?;
    let to_tail = tail_of(&ctx.sc, arm.m.arm, &head)?;
    key_goal(&mut ctx.sc, helper, &goals, &(to_tail * head_inv), How::BEZIER)?;
    if !there {
        ctx.sc.add_constraint(target, "COPY_TRANSFORMS", |c| (c.name, c.target) = (NAME.into(), Some(name)))?;
    }
    let frames: Vec<f64> = runs.iter().flat_map(|&(a, b)| [a - ramp, a, b, b + ramp]).collect();
    let shares = [0.0, 1.0, 1.0, 0.0].repeat(runs.len());
    key_prop(&mut ctx.sc, target, &share, 0, &frames, &shares, How::BEZIER)?;
    Ok(runs)
}

/// From a bone's head frame to its tail's, where what hangs on it stands.
pub fn tail_of(sc: &Scene, arm: ObjectId, name: &str) -> Result<Matrix4> {
    Ok(Matrix4::from_translation([0.0, -bone(sc, arm, name)?.length, 0.0].into()))
}

/// The IK goals of keys that give a place.
fn key_goals(ctx: &mut Ctx, arm: &Arm, h: &Table, keys: &[&Table]) -> Result<Vec<Goal>> {
    let at = key_points(ctx, arm, keys, "at")?;
    keys.iter()
        .zip(at)
        .map(|(k, at)| {
            let dir = direction(&[k, h], "dir")?.unwrap_or(-arm.back);
            Ok((ctx.frame(time_of(k)?), hand_matrix(&mut ctx.sc, arm, at, dir, direction(&[k, h], "palm")?)?))
        })
        .collect()
}

/// What a hand's arm rig is keyed by.
pub struct Held<'a> {
    pub full: &'a [(String, String, f64)],
    pub fore: &'a str,
    pub bend: Quaternion,
}

/// Keys a hand's arm rig on its IK shares: each constraint's influence (that share of its full one) and the forearm's
/// pre-bend. `unbent`: stretches of frames where a strip bends the elbow and the hand is let go to it, the IK easing off
/// and on inside them; the pre-bend is off from one end to the other (the IK starts from the strip's own bent arm there)
/// and back a frame outside. Returns (frames, shares).
pub fn key_ik(ctx: &mut Ctx, arm: &Arm, rig: &Held, ik: Option<&Value>, unbent: &[(f64, f64)]) -> Result<(Vec<f64>, Vec<f64>)> {
    let (frames, shares) = ik_shares(ctx, arm, ik)?;
    let sc = &mut ctx.sc;
    for (b, name, full) in rig.full {
        let path = format!("pose.bones[\"{b}\"].constraints[\"{name}\"].influence");
        let values: Vec<f64> = shares.iter().map(|s| full * s).collect();
        key_prop(sc, arm.m.arm, &path, 0, &frames, &values, How::BEZIER)?;
        sc.edit_constraint((arm.m.arm, b.as_str()), name, |c| c.influence = *full)?;
    }
    let mut bend = Vec::with_capacity(frames.len());
    for (f, s) in frames.iter().zip(&shares) {
        put(&mut bend, *f, *s);
    }
    for &(a, b) in unbent {
        bend.retain(|k| !(a - 1.0 < k.0 && k.0 < b + 1.0));
        for (f, s) in [(a - 1.0, 1.0), (a, 0.0), (b, 0.0), (b + 1.0, 1.0)] {
            put(&mut bend, f, s);
        }
    }
    bend.sort_by(|a, b| a.0.total_cmp(&b.0));
    let at: Vec<f64> = bend.iter().map(|k| k.0).collect();
    let quats: Vec<Quaternion> = bend.iter().map(|k| Quaternion::IDENTITY.slerp(rig.bend, k.1)).collect::<Result<_>>()?;
    key_bone_quats(sc, arm.m.arm, rig.fore, &at, &quats, How::BEZIER)?;
    Ok((frames, shares))
}

/// A bone's keys scaled by the IK share: on its own frames, the shares' and every frame where the share is under one, each
/// rotation that share of the way from none.
pub fn faded(frames: &[f64], quats: Vec<Quaternion>, at: &[f64], shares: &[f64]) -> Result<(Vec<f64>, Vec<Quaternion>)> {
    let share = |f: f64| eased(at, shares, f, |a, b, w| a + (b - a) * w);
    let mut out: Vec<f64> = frames.iter().chain(at).copied().collect();
    let (lo, hi) = at.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &f| (a.min(f), b.max(f)));
    out.extend((lo.ceil() as i64..=hi.floor() as i64).map(|f| f as f64).filter(|&f| share(f) < 1.0 - 1e-6));
    out.sort_by(f64::total_cmp);
    out.dedup();
    let turn = |f: f64| {
        let q = eased(frames, &quats, f, |a, b, w| a.slerp(b, w).unwrap_or(b));
        Quaternion::IDENTITY.slerp(q, share(f))
    };
    let quats = out.iter().map(|&f| turn(f)).collect::<Result<_>>()?;
    Ok((out, quats))
}

/// The world points of the targets `what` (`at` or `pole`) of a hand's keys. A key that names the bone it goes with
/// (`carry`: the moves' places, made from the body at rest) is moved by how far the settled base pose has taken that
/// bone's head from rest, so a seat or a hip shift takes it along. That is measured once, before any strip plays under the
/// base pose, and kept on the member.
pub fn key_points(ctx: &mut Ctx, arm: &Arm, keys: &[&Table], what: &str) -> Result<Vec<Vector3>> {
    let (rig, name) = (arm.m.arm, arm.m.name.as_str());
    let carried = |ctx: &Ctx, b: &str| ctx.cast.get(name).and_then(|m| m.carried.get(b).copied());
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        let carry = k.get("carry").and_then(Value::as_str).filter(|b| !b.is_empty());
        let moved = match carry {
            None => Vector3::ZERO,
            Some(b) => match carried(ctx, b) {
                Some(v) => v,
                None => {
                    let on = resolve_bone(&ctx.sc, rig, &arm.m.bones, b)?;
                    let v = settled_head(&mut ctx.sc, rig, &on, ctx.start + ctx.settle)? - world_head(&mut ctx.sc, rig, &on)?;
                    ctx.cast.get_mut(name).expect("a posed member").carried.insert(b, v);
                    v
                }
            },
        };
        let at = k.get(what).ok_or_else(|| anyhow!("{arm}: a key has no `{what}`: {}", Value::Object((*k).clone()).repr()))?;
        out.push(targets::point(ctx, at)? + moved);
    }
    Ok(out)
}

/// World point on a prop's `use.rest` entry: a plane's centre (and `offset` in the prop's frame), or a point `along` an
/// edge.
pub fn rest_point(sc: &mut Scene, p: &Prop, u: &Table, h: &Table) -> Result<Vector3> {
    let of = |k: &str| u.get(k).ok_or_else(|| anyhow!("{}: a use.rest entry without `{k}`", p.name)).and_then(vec3);
    if u.get("type").is_some_and(|t| t == "plane") || !u.contains_key("a") {
        let offset = h.get("offset").map_or(Ok(Vector3::ZERO), vec3)?;
        return p.world(sc, of("center")? + offset);
    }
    let (a, b) = (p.world(sc, of("a")?)?, p.world(sc, of("b")?)?);
    Ok(a.lerp(b, num(h, "along", 0.5)? as f32))
}

/// A `prop:use` reference's prop and use entry.
pub fn use_of(ctx: &Ctx, at: impl std::fmt::Display, reference: &str, kind: &str) -> Result<(Prop, Table)> {
    let (name, point) = reference.split_once(':').unwrap_or((reference, ""));
    let p = ctx.props.get(name).ok_or_else(|| anyhow!("{at}: {}: no prop {}", reference.repr(), name.repr()))?;
    Ok((p.clone(), p.use_point(kind, Some(point).filter(|p| !p.is_empty()))?.clone()))
}

/// The goals of a hand without a grip: lying on an edge or a plane, at a point, or moving keys.
pub fn hand_targets(ctx: &mut Ctx, arm: &Arm, h: &Table) -> Result<Vec<Goal>> {
    let f1 = ctx.settled() as f64;
    let mut goals = Vec::new();
    if let Some(rest) = h.get("rest").and_then(Value::as_str).filter(|r| !r.is_empty()) {
        let (p, u) = use_of(ctx, arm, rest, "rest")?;
        let sc = &mut ctx.sc;
        let normal = p.world_dir(sc, u.get("normal").map_or(Ok(Vector3::new(0.0, 0.0, 1.0)), vec3)?)?;
        let at = rest_point(sc, &p, &u, h)? + normal * num(h, "lift", 0.03)?;
        let dir = direction(&[h], "dir")?.unwrap_or(-arm.back + arm.out * 0.3f64);
        let palm = direction(&[h], "palm")?.unwrap_or(Vector3::new(0.0, 0.0, -1.0));
        goals.push((f1, hand_matrix(sc, arm, at, dir, Some(palm))?));
    }
    if let Some(at) = h.get("at").filter(|v| !v.is_null()) {
        let at = targets::point(ctx, at)?;
        let dir = direction(&[h], "dir")?.unwrap_or(-arm.back);
        goals.push((f1, hand_matrix(&mut ctx.sc, arm, at, dir, direction(&[h], "palm")?)?));
    }
    goals.extend(key_goals(ctx, arm, h, &keys_of(h))?);
    if goals.is_empty() {
        bail!("{arm}: give at, rest, grip or keys");
    }
    Ok(goals)
}

/// The goals of a pick hand's keys beside its strum grip: a grip key puts it back on the strings (`goal`, the grip's); a
/// place key takes it `off` that many metres from there in the frame of the instrument `prop` (x across the strings, -y off
/// its face, z up the neck), turned as on the strings, or its wrist to `at`, pointing along `dir` with the palm to `palm`
/// (turned as on the strings when it gives neither).
pub fn let_go_goals(ctx: &mut Ctx, arm: &Arm, h: &Table, goal: &Matrix4, prop: &Prop) -> Result<Vec<Goal>> {
    let keys = keys_of(h);
    let placed: Vec<&Table> = keys.iter().copied().filter(|k| k.get("at").is_some_and(|v| !v.is_null())).collect();
    let mut points = key_points(ctx, arm, &placed, "at")?.into_iter();
    let mut next = || points.next().ok_or_else(|| anyhow!("{arm}: a place key gives `at` or `off`"));
    let length = bone(&ctx.sc, arm.m.arm, arm.m.bones.side("wrist", arm.side)?)?.length;
    let turn = ctx.sc.world(prop.root)?.to_3x3().normalized();
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        let f = ctx.frame(time_of(k)?);
        let mut m = *goal;
        let (dir, palm) = (direction(&[k], "dir")?, direction(&[k], "palm")?);
        if k.get("grip").is_some_and(truthy) {
        } else if let Some(off) = k.get("off").filter(|v| !v.is_null()) {
            m.set_translation(goal.translation() + turn * vec3(off)?);
        } else if dir.is_none() && palm.is_none() {
            m = goal.to_3x3().to_4x4();
            m.set_translation(next()?);
            m = m * Matrix4::from_translation([0.0, length, 0.0].into());
        } else {
            let dir = dir.unwrap_or_else(|| goal.to_3x3() * Vector3::new(0.0, 1.0, 0.0));
            m = hand_matrix(&mut ctx.sc, arm, next()?, dir, palm)?;
        }
        out.push((f, m));
    }
    Ok(out)
}

/// A pick hand's finger keys (the grip's) with its let-go keys' shapes: a key's `fingers` reached at its time, the grip's
/// back on the strings, a key without either holding the shape before it. Every shape names every bone (one a shape leaves
/// out keeps its last turn).
pub fn let_go_fingers(
    ctx: &mut Ctx,
    read: &mut super::hand::Read,
    arm: &Arm,
    h: &Table,
    mut shapes: Vec<(f64, Named<Quaternion>)>,
) -> Result<Vec<(f64, Named<Quaternion>)>> {
    let f1 = ctx.settled() as f64;
    let grip = shapes[shapes.len() - 1].1.clone();
    for k in keys_of(h) {
        let f = ctx.frame(time_of(k)?).max(f1);
        if k.get("grip").is_some_and(truthy) {
            shapes.push((f, grip.clone()));
        } else if let Some(shape) = k.get("fingers").filter(|v| truthy(v)) {
            shapes.push((f, (*read.shape(&mut ctx.sc, arm.m, arm.side, shape)?).clone()));
        }
    }
    let mut bones: Vec<String> = shapes.iter().flat_map(|s| s.1.names()).map(str::to_owned).collect();
    bones.sort_unstable();
    bones.dedup();
    shapes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut last = vec![Quaternion::IDENTITY; bones.len()];
    Ok(shapes
        .into_iter()
        .map(|(f, s)| {
            let mut full = Named::default();
            for (b, last) in bones.iter().zip(&mut last) {
                let q = s.get(b).copied().unwrap_or(*last);
                // the short way round from the shape before
                *last = if q.dot(*last) < 0.0 { -q } else { q };
                full.insert(b.as_str(), *last);
            }
            (f, full)
        })
        .collect())
}

/// Keys the elbow's pole on a hand's keys when one of them holds the elbow its own way (a key's `pole`): that pole on its
/// keys and the hand's own (`home`, world) on the others, eased between them as the goal is, in the pole's parent frame.
pub fn key_move_poles(ctx: &mut Ctx, arm: &Arm, pole: ObjectId, h: &Table, home: Vector3, pole_inv: &Matrix4) -> Result<()> {
    let keys = timed(h)?;
    let own = |k: &Table| k.get("pole").is_some_and(|p| !p.is_null());
    let held: Vec<&Table> = keys.iter().map(|k| k.1).filter(|k| own(k)).collect();
    if held.is_empty() {
        return Ok(());
    }
    let mut at = key_points(ctx, arm, &held, "pole")?.into_iter();
    let mut want = Vec::with_capacity(keys.len());
    for (t, k) in keys {
        let p = if own(k) { at.next().expect("one a held key") } else { home };
        put(&mut want, ctx.frame(t), (*pole_inv * p).to_f64());
    }
    key_pole_at(&mut ctx.sc, pole, want, How::BEZIER)
}
