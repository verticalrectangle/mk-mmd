//! The arm rig: a goal empty, an elbow's pole, and the constraints that take a hand there.

use super::Arm;
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix3, Matrix4, Quaternion, Vector3};
use mk_build::pose_math::armtwist;
use mk_ctx::keys::key_vec;
use mk_ctx::rig::{bone, palm_normal, resolve_bone, rest, rest_rot, settled};
use mk_ctx::{ArmIk, Ctx, Member, Side, Table};
use mk_scene::{Bone, IdRef, ObjectId, Scene};
use serde_json::{Value, json};

/// Degrees the wrist turns the hand about its own length past the forearm's twist bone, at most.
const WRIST_ROLL: f64 = 15.0;
/// Degrees a place keeps its arm's twists inside the human range (the moves' margin).
pub const TWIST_MARGIN: f64 = 10.0;
const UPPER: (f64, f64) = armtwist::UPPER;
const FOREARM: (f64, f64) = armtwist::FOREARM;
/// Degrees the upper arm's twist bone turns under the IK, at most: the human range less twice the margin, which leaves room
/// for the IK's own turn of the arm bone (up to about 10 at a hand-over).
const ARM_TWIST: (f64, f64) = (UPPER.0 + 2.0 * TWIST_MARGIN, UPPER.1 - 2.0 * TWIST_MARGIN);
/// And whatever drives the arm: a motion strip's own shrug while a hand is let go.
const ARM_RANGE: (f64, f64) = (UPPER.0 + TWIST_MARGIN, UPPER.1 - TWIST_MARGIN);
/// Degrees the forearm's twist bone turns, whatever drives it: the range less what the wrist may add.
const FORE_RANGE: (f64, f64) = (FOREARM.0 + WRIST_ROLL, FOREARM.1 - WRIST_ROLL);

const Y: [f32; 3] = [0.0, 1.0, 0.0];

/// An arm's rig as made: its empties, the (bone, constraint) pairs the settle ramps up, the forearm and its pre-bend.
pub struct Rig {
    pub ik: ArmIk,
    pub cons: Vec<(String, String)>,
    pub fore: String,
    pub bend: Quaternion,
}

/// An empty's drawn size.
pub fn shown(sc: &mut Scene, o: ObjectId, size: f32) {
    sc.edit(o).props.0.set("empty_display_size", f64::from(size));
}

fn object(name: &str) -> IdRef {
    IdRef { id_type: "OBJECT".into(), name: name.into(), library: None }
}

fn heads(b: &Bone) -> (Vector3, Vector3) {
    (b.head_local.into(), b.tail_local.into())
}

/// The fold (a rotation in the armature's space) of a bone by [`armtwist::PREBEND`] degrees toward `way`, and as its own.
fn fold(sc: &Scene, arm: ObjectId, name: &str, way: Vector3) -> Result<(Matrix3, Quaternion)> {
    let (head, tail) = heads(bone(sc, arm, name)?);
    let along = (tail - head).normalized();
    let mut axis = along.cross(way);
    if axis.length() < 1e-6 {
        axis = along.cross(Vector3::new(0.0, 0.0, 1.0)); // a forearm straight ahead at rest folds up
    }
    let b = rest(sc, arm, name)?.to_3x3().normalized();
    let q = Quaternion::from_axis_angle(axis.normalized(), armtwist::PREBEND.to_radians()).to_matrix();
    Ok((q, super::hand::local(b, q)?))
}

/// The forearm folded toward the model's front. The IK starts from the pose it is given, and from a straight rest arm it
/// bends the elbow whichever way the solve drifts: started folded the way an elbow folds, it keeps that fold, so the pole
/// alone decides where the elbow points.
pub fn prebend(sc: &Scene, arm: ObjectId, fore: &str) -> Result<(Matrix3, Quaternion)> {
    fold(sc, arm, fore, Vector3::new(0.0, -1.0, 0.0))
}

/// The way (unit, armature space) the elbow points from the shoulder-hand line in the pose the IK starts from: the rest arm,
/// its forearm folded by `fold` about the elbow.
pub fn rest_bend(sc: &Scene, arm: ObjectId, base: &str, fore: &str, fold: &Matrix3) -> Result<Vector3> {
    let (head, _) = heads(bone(sc, arm, base)?);
    let (knee, tail) = heads(bone(sc, arm, fore)?);
    let axis = (knee + *fold * (tail - knee) - head).normalized();
    Ok(((knee - head) - axis * (knee - head).dot(axis)).normalized())
}

/// The IK's pole angle (radians) that makes this limb's joint point at its pole. Blender measures it about the line from the
/// chain's root to the target, from the root bone's x axis, which rigs roll differently on the two sides. This is the one
/// under which the pose the solver starts from solves with the pole where its joint points.
fn pole_angle(sc: &Scene, arm: ObjectId, base: &str, fore: &str, fold: &Matrix3) -> Result<f64> {
    let (head, tail) = heads(bone(sc, arm, base)?);
    let (knee, end) = heads(bone(sc, arm, fore)?);
    let reach = knee + *fold * (end - knee) - head;
    let pole = knee + rest_bend(sc, arm, base, fore, fold)? * reach.length();
    let projected = reach.cross(pole - head).cross(tail - head);
    let x = rest(sc, arm, base)?.to_3x3().col(0);
    let angle = x.angle(projected).ok_or_else(|| anyhow!("{base}: a limb without length has no pole"))?;
    Ok(if x.cross(projected).dot(tail - head) > 0.0 { -angle } else { angle })
}

/// Holds a bone's turn about its own length (its local y) within `limits` (degrees, + supination or external rotation on
/// either side); `axis` the arm's direction out along it at rest, which decides the sign.
fn limit(sc: &mut Scene, a: &Arm, name: &str, limits: (f64, f64), axis: Vector3, tag: &str, order: &str) -> Result<()> {
    let along = rest(sc, a.m.arm, name)?.to_3x3().col(1).dot(axis) >= 0.0;
    let k = if a.side.right() == along { 1.0 } else { -1.0 };
    let (lo, hi) = (k * limits.0, k * limits.1);
    let kind = "constraint/bone/LIMIT_ROTATION";
    sc.add_constraint((a.m.arm, name), "LIMIT_ROTATION", |c| {
        c.name = tag.into();
        let p = &mut c.props.0;
        p.set("owner_space", "LOCAL");
        p.set("use_limit_y", true);
        p.set("min_y", Scene::clamped(kind, "min_y", lo.min(hi).to_radians()));
        p.set("max_y", Scene::clamped(kind, "max_y", lo.max(hi).to_radians()));
        p.set("euler_order", order);
    })?;
    Ok(())
}

/// Makes the arm's rig. The goal `<name>_hand.<side>` is the wrist bone's tail and orientation. A position-only IK on the
/// forearm (its chain up to the upper arm) puts the forearm's tail where the goal says the wrist's head is and bends the
/// elbow toward the pole; the wrist copies the goal's rotation. The forearm's twist bone, when there is one, rolls with the
/// hand (a forearm pronates, a wrist only bends) within [`FORE_RANGE`], and the wrist turns the hand on past that at most
/// [`WRIST_ROLL`]: a goal that asks more leaves the hand short of its roll instead of wringing the sleeve. The upper arm's
/// twist bone stays within [`ARM_RANGE`], and within [`ARM_TWIST`] while the IK holds the arm. (A single IK that also matched
/// the hand's rotation let the solver swing the elbow away from the pole.)
pub fn arm_ik(ctx: &mut Ctx, a: &Arm) -> Result<Rig> {
    let sc = &mut ctx.sc;
    let (m, arm) = (a.m, a.m.arm);
    let (wrist, upper) = (m.bones.side("wrist", a.side)?, m.bones.side("arm", a.side)?);
    let up = |sc: &Scene, b: &str| -> Result<Option<String>> { Ok(bone(sc, arm, b)?.parent.clone()) };
    let fore = match m.bones.get(&a.side.of("elbow")) {
        Some(b) => b.to_owned(),
        None => up(sc, wrist)?.ok_or_else(|| anyhow!("{}: {wrist} hangs from nothing", m.name))?,
    };
    let (mut chain, mut at) = (1, fore.clone());
    while at != upper {
        at = up(sc, &at)?.ok_or_else(|| anyhow!("{}: {fore} does not hang from {upper}", m.name))?;
        chain += 1;
    }
    let coll = sc.make_collection("Rig", None)?;
    let s = a.side.letter();
    let empty = |sc: &mut Scene, what: &str, size: f32| -> Result<(ObjectId, String)> {
        let name = format!("{}_{what}.{s}", m.name);
        let o = sc.make_empty(&name, Some(coll), None)?;
        shown(sc, o, size);
        Ok((o, name))
    };
    let (target, target_name) = empty(sc, "hand", 0.05)?;
    let (pole, pole_name) = empty(sc, "elbow", 0.04)?;
    let (reach, reach_name) = empty(sc, "wrist", 0.02)?;
    sc.set_rotation_mode(target, "QUATERNION");
    let (wrist_head, wrist_tail) = heads(bone(sc, arm, wrist)?);
    let (fore_head, fore_tail) = heads(bone(sc, arm, &fore)?);
    let upper_head = heads(bone(sc, arm, upper)?).0;
    let rest_inv = rest(sc, arm, wrist)?.to_3x3().normalized().inverted().ok_or_else(|| anyhow!("{wrist} is flat at rest"))?;
    // where the forearm's tail goes: rigid with the hand's goal
    let reach_at = rest_inv * (fore_tail - wrist_tail);
    sc.set_parent(reach, Some(target))?;
    sc.edit(reach).location = reach_at.to_f64();

    let (turn, bend) = prebend(sc, arm, &fore)?;
    let angle = pole_angle(sc, arm, upper, &fore, &turn)?;
    let mut cons = Vec::new();
    let mut add = |sc: &mut Scene, b: &str, kind: &str, with: &mut dyn FnMut(&mut mk_scene::Constraint)| -> Result<()> {
        cons.push((b.to_owned(), sc.add_constraint((arm, b), kind, |c| with(c))?));
        Ok(())
    };
    add(sc, &fore, "IK", &mut |c| {
        (c.name, c.target) = ("mk_arm_ik".into(), Some(reach_name.clone()));
        let p = &mut c.props.0;
        p.set("pole_target", object(&pole_name));
        p.set("pole_angle", Scene::clamped("constraint/bone/IK", "pole_angle", angle));
        p.set("chain_count", chain);
        p.set("use_rotation", false);
        p.set("iterations", 500);
    })?;
    let world = |c: &mut mk_scene::Constraint| {
        c.props.0.set("owner_space", "WORLD");
        c.props.0.set("target_space", "WORLD");
    };
    add(sc, wrist, "COPY_ROTATION", &mut |c| {
        (c.name, c.target) = ("mk_hand_rot".into(), Some(target_name.clone()));
        world(c);
    })?;
    // the wrist stays on the forearm's end: rigs put it a fraction of a millimetre off the twist bone's axis, so rolling
    // that bone would slide the hand off it
    let rig_name = sc[arm].name.clone();
    add(sc, wrist, "COPY_LOCATION", &mut |c| {
        (c.name, c.target, c.subtarget) = ("mk_wrist_on_arm".into(), Some(rig_name.clone()), fore.clone());
        c.props.0.set("head_tail", 1.0);
        world(c);
    })?;
    if let Some(twist) = m.bones.get(&a.side.of("arm_twist")) {
        // the IK turns the arm bone; this one keeps what it is given
        let b = sc.edit_bone(arm, twist)?;
        (b.lock_ik_x, b.lock_ik_y, b.lock_ik_z) = (true, true, true);
        let along = fore_head - upper_head;
        limit(sc, a, twist, ARM_RANGE, along, "mk_arm_twist_range", "AUTO")?;
        limit(sc, a, twist, ARM_TWIST, along, "mk_arm_twist_limit", "AUTO")?;
        cons.push((twist.to_owned(), "mk_arm_twist_limit".into()));
    }
    if let Some(twist) = m.bones.get(&a.side.of("wrist_twist")).filter(|t| *t != fore) {
        // where the twist bone's x axis points when it follows the hand
        let (aim, aim_name) = empty(sc, "twist", 0.02)?;
        sc.set_parent(aim, Some(target))?;
        let x = rest(sc, arm, twist)?.to_3x3().col(0);
        sc.edit(aim).location = (reach_at + (rest_inv * x) * 0.2f64).to_f64();
        let name = sc.add_constraint((arm, twist), "LOCKED_TRACK", |c| {
            (c.name, c.target) = ("mk_forearm_twist".into(), Some(aim_name));
            c.props.0.set("lock_axis", "LOCK_Y");
            c.props.0.set("track_axis", "TRACK_X");
        })?;
        cons.push((twist.to_owned(), name));
        let along = wrist_head - fore_head;
        limit(sc, a, twist, FORE_RANGE, along, "mk_forearm_limit", "AUTO")?;
        limit(sc, a, wrist, (-WRIST_ROLL, WRIST_ROLL), along, "mk_wrist_roll", "YXZ")?;
    }
    Ok(Rig { ik: ArmIk { target, pole }, cons, fore, bend })
}

/// Bends each knee of `knees = {L = [x, y, z], R = ..}` toward that point of her own frame, a pole empty
/// `<name>_knee.<side>` riding her root: cross-legged, the knees go out to the sides where the IK alone folds them up in
/// front of her chest. Returns the points.
pub fn knee_poles(ctx: &mut Ctx, m: &Member, knees: &Value) -> Result<Value> {
    let name = &m.name;
    let Some(knees) = knees.as_object() else {
        bail!(
            "pose.{name}.knees = {}: a table {{L = [x, y, z], R = [x, y, z]}} of points of her own frame (x her left, y behind, \
             z up)",
            knees.repr()
        );
    };
    let sc = &mut ctx.sc;
    let coll = sc.make_collection("Rig", None)?;
    let mut out = Table::new();
    for (s, p) in knees {
        let at: Option<[f64; 3]> = p.as_array().and_then(|l| l.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok());
        let (Some(side), Some(at)) = (Side::read(s), at) else {
            bail!("pose.{name}.knees.{s}: a point [x, y, z] of her own frame (x her left, y behind, z up)");
        };
        let ik = |b: &str| -> Option<String> {
            let pose = sc[m.arm].pose.as_ref()?.bones.iter().find(|x| x.name == b)?;
            Some(pose.constraints.iter().find(|c| c.kind == "IK")?.name.clone())
        };
        let (leg, knee) = (m.bones.get(&side.of("leg")), m.bones.get(&side.of("knee")));
        let (Some(leg), Some((knee, ik))) = (leg, knee.and_then(|k| Some((k, ik(k)?)))) else {
            bail!("pose.{name}.knees: the model has no leg IK on its {s} knee");
        };
        // the shin folded back
        let (turn, _) = fold(sc, m.arm, knee, Y.into())?;
        let pole_name = format!("{name}_knee.{s}");
        let pole = sc.make_empty(&pole_name, Some(coll), None)?;
        shown(sc, pole, 0.04);
        sc.set_parent(pole, Some(m.root))?;
        sc.edit(pole).location = Vector3::from(at).to_f64();
        let angle = pole_angle(sc, m.arm, leg, knee, &turn)?;
        sc.edit_constraint((m.arm, knee), &ik, |c| {
            c.props.0.set("pole_target", object(&pole_name));
            c.props.0.set("pole_angle", Scene::clamped("constraint/bone/IK", "pole_angle", angle));
        })?;
        out.insert(s.clone(), json!(at.map(|v| mk_base::np::py_round(v, 3))));
    }
    sc.update()?;
    Ok(out.into())
}

/// The IK's goal for a wrist whose head is at `at`, the hand pointing along `dir` and the palm facing `palm` (rolled about
/// the hand's axis; else the least rotation from rest). A goal acts on the bone's tail, so it is the head's frame moved along
/// the bone by its length.
pub fn hand_matrix(sc: &mut Scene, a: &Arm, at: Vector3, dir: Vector3, palm: Option<Vector3>) -> Result<Matrix4> {
    let wrist = a.m.bones.side("wrist", a.side)?;
    let b = rest_rot(sc, a.m.arm, wrist)?;
    let y = Vector3::from(Y);
    let mut r = (b * y).normalized().rotation_difference(dir.normalized()).to_matrix() * b;
    if let Some(palm) = palm {
        let inv = b.inverted().ok_or_else(|| anyhow!("{wrist} is flat at rest"))?;
        let own = inv * palm_normal(sc, a.m, a.side)?;
        let axis = (r * y).normalized();
        let now = (r * own).normalized();
        let want = palm - palm.dot(axis) * axis;
        let now = now - now.dot(axis) * axis;
        if want.length() > 1e-6 && now.length() > 1e-6 {
            let (want, now) = (want.normalized(), now.normalized());
            let turn = now.cross(want).dot(axis).atan2(now.dot(want));
            r = Quaternion::from_axis_angle(axis, turn).to_matrix() * r;
        }
    }
    let mut m = r.to_4x4();
    m.set_translation(at);
    Ok(m * Matrix4::from_translation([0.0, bone(sc, a.m.arm, wrist)?.length, 0.0].into()))
}

/// Parents objects (none the parent of another) keeping where they stand in the world.
pub fn reparent(sc: &mut Scene, objects: &[ObjectId], parent: ObjectId) -> Result<()> {
    sc.update()?;
    let at = objects.iter().map(|&o| sc.world(o)).collect::<Result<Vec<_>>>()?;
    for &o in objects {
        sc.set_parent(o, Some(parent))?;
        sc.edit(o).matrix_parent_inverse = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    }
    sc.update()?;
    for (&o, at) in objects.iter().zip(&at) {
        sc.place(o, at, None)?;
    }
    Ok(())
}

/// The bone a hand's `ride = "cast:NAME.BONE"` names and the inverse of its head's frame in the world as it stands in the
/// settled base pose. NAME is the posed character, BONE any of its bones that is no part of an arm (the arm's IK would
/// depend on itself).
pub fn ride_bone(ctx: &mut Ctx, a: &Arm, reference: &str) -> Result<(String, Matrix4)> {
    let (m, name) = (a.m, &a.m.name);
    let own = reference.strip_prefix("cast:").and_then(|r| r.split_once('.')).filter(|(who, b)| who == name && !b.is_empty());
    let Some((_, want)) = own else {
        bail!(
            "{a}: ride {} must be cast:{name}.BONE, a bone of the posed character (its chest: cast:{name}.upper_body2)",
            reference.repr()
        );
    };
    let b = resolve_bone(&ctx.sc, m.arm, &m.bones, want).map_err(|e| anyhow!("{a}: ride {}: {e}", reference.repr()))?;
    let tops: Vec<&str> = Side::BOTH.iter().filter_map(|s| m.bones.get(&s.of("arm"))).collect();
    let mut up = Some(b.clone());
    while let Some(p) = up {
        if tops.contains(&p.as_str()) {
            bail!(
                "{a}: ride {} is part of an arm, whose IK would depend on itself (ride the chest: cast:{name}.upper_body2)",
                reference.repr()
            );
        }
        up = bone(&ctx.sc, m.arm, &p)?.parent.clone();
    }
    let at = settled(&mut ctx.sc, m.arm, &[&b], ctx.start + ctx.settle, &[])?.bones(m.arm)?.matrix[0];
    let head = ctx.sc.world(m.arm)? * at;
    Ok((b, head.inverted().ok_or_else(|| anyhow!("{a}: ride {}: the bone is flat", reference.repr()))?))
}

/// Keys the pole's place.
pub fn key_pole_at(sc: &mut Scene, pole: ObjectId, want: Vec<(f64, [f64; 3])>, how: mk_ctx::keys::How) -> Result<()> {
    let (frames, rows): (Vec<f64>, Vec<[f64; 3]>) = want.into_iter().unzip();
    key_vec(sc, pole, "location", &frames, &rows, how)
}

/// The value of a constraint's influence now.
pub fn influence(sc: &Scene, arm: ObjectId, bone: &str, name: &str) -> Result<f64> {
    Ok(sc.constraint((arm, bone), name)?.ok_or_else(|| anyhow!("{bone}: no constraint {name}"))?.influence)
}
