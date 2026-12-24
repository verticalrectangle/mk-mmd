//! A VMD made into actions for a model, as mmd_tools' import makes them: a bone action, a morph action, the bone action kept to
//! some bones, and its legs' own way for the leg IK bones.

use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix3, Matrix4, Quaternion, Vector3};
use mk_build::footplant;
use mk_build::vmd::{BoneTrack, Motion};
use mk_ctx::keys::shape_keys;
use mk_ctx::rig::{bone, morph_holders, pmx_name, resolve_bone, rest};
use mk_ctx::{Ctx, Member, Side};
use mk_scene::{ActionId, Interp, KeyOptions, Keys, Scene};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

/// Metres a unit of a VMD.
const SCALE: f64 = 0.08;

const UPPER: [&str; 20] = [
    "upper_body", "upper_body2", "upper_body3", "neck", "head", "eyes", "eye", "shoulder_p", "shoulder", "shoulder_c", "arm",
    "arm_twist", "elbow", "wrist_twist", "wrist", "thumb", "index", "middle", "ring", "little",
];
const LOWER: [&str; 16] = [
    "center", "groove", "waist", "lower_body", "leg", "knee", "ankle", "toe", "leg_ik", "toe_ik", "leg_ik_parent", "leg_d",
    "knee_d", "ankle_d", "toe_ex", "waist_cancel",
];
/// Not the fingers.
const ARMS: [&str; 8] = ["shoulder_p", "shoulder", "shoulder_c", "arm", "arm_twist", "elbow", "wrist_twist", "wrist"];

/// Which legs a motion moves: the leg IK bones' keys as they are, or keyed where its own leg rotations put the ankles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Legs {
    Ik,
    Fk,
}

pub struct Followed {
    pub sides: Vec<&'static str>,
    /// Metres the body was moved down.
    pub drop: f64,
    /// The rests held, by side.
    pub rests: Map<String, Value>,
}

pub struct Actions {
    pub range: [f64; 2],
    /// The bone action, or its copy with the chosen bones alone.
    pub masked: ActionId,
    pub morph: Option<ActionId>,
    pub legs: Option<Followed>,
}

/// The actions of a motion for a member; None when it keys no bone.
pub fn actions(ctx: &mut Ctx, m: &Member, motion: &Motion, key: &str, legs: Legs, which: Option<&Value>) -> Result<Option<Actions>> {
    let Some(act) = bone_action(&mut ctx.sc, m, motion, &format!("{key}_bone"))? else { return Ok(None) };
    let morph = morph_action(&mut ctx.sc, m, motion, &format!("{key}_morph"))?;
    let range = ctx.sc.action_range(act);
    let legs = if legs == Legs::Fk { Some(follow_legs(&mut ctx.sc, m, act, range)?) } else { None };
    let masked = mask(&mut ctx.sc, m, act, which)?;
    Ok(Some(Actions { range, masked, morph, legs }))
}

/// A bone's local axes as a VMD's (y up, z toward the viewer) are turned into them.
fn local_axes(rest: &Matrix4) -> Matrix3 {
    let r = rest.to_3x3();
    Matrix3::from([r.0[0], r.0[2], r.0[1]]).transposed()
}

/// Which of a VMD's x, y and z eases each local axis: the one it lies nearest to.
fn eases(axes: &Matrix3) -> [usize; 3] {
    let mut order: Vec<(f32, usize, usize)> =
        (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| (-axes[i][j].abs(), i, j)).collect();
    order.sort_by(|a, b| a.partial_cmp(b).expect("a number"));
    let mut of = [0, 1, 2];
    let (_, i, j) = order[0];
    if i != j {
        of.swap(i, j);
    }
    let (_, i, j) = *order.iter().find(|k| k.1 != i && k.2 != j).expect("nine of them");
    if of[i] != j {
        let k = of.iter().position(|x| *x == j).expect("a permutation");
        of.swap(i, k);
    }
    of
}

/// A track's keys: a value each, eased into each from the one before by `ease` (x1, y1, x2, y2 of 0..127).
fn track(frames: &[f64], values: &[f64], ease: impl Fn(usize) -> [u8; 4]) -> Keys {
    let n = frames.len();
    let single = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| f64::from(*x as f32)).collect() };
    let (f, v) = (single(frames), single(values));
    let at: Vec<[f64; 2]> = f.iter().zip(&v).map(|(f, v)| [*f, *v]).collect();
    let mut k = Keys {
        interp: vec![Interp::Bezier as u8; n],
        left: at.clone(),
        right: at,
        left_type: vec![0; n],
        right_type: vec![0; n],
        easing: vec![0; n],
        frame: f,
        value: v,
        ..Default::default()
    };
    for i in 1..n {
        let (df, dv) = ((k.frame[i] - k.frame[i - 1]) as f32, (k.value[i] - k.value[i - 1]) as f32);
        let mut e = ease(i);
        if f64::from(dv.abs()) < 1e-4 || (e[0] == e[1] && e[2] == e[3]) {
            e = [20, 20, 107, 107]; // a straight line, or as good as one
        }
        let part = |d: f32, x: u8| (f64::from(d) * f64::from(x) / 127.0) as f32;
        let point = |x: u8, y: u8| {
            [k.frame[i - 1] as f32 + part(df, x), k.value[i - 1] as f32 + part(dv, y)].map(f64::from)
        };
        let (right, left) = (point(e[0], e[1]), point(e[2], e[3]));
        k.right[i - 1] = right;
        k.left[i] = left;
    }
    k.left[0] = [k.frame[0] - 1.0, k.value[0]];
    k.right[n - 1] = [k.frame[n - 1] + 1.0, k.value[n - 1]];
    k
}

fn bone_action(sc: &mut Scene, m: &Member, motion: &Motion, name: &str) -> Result<Option<ActionId>> {
    // by the bones' PMX names, their own where they have none
    let mut bones: HashMap<String, String> = HashMap::new();
    for b in sc[m.arm].pose.as_ref().map_or(&[][..], |p| &p.bones) {
        let known = pmx_name(b);
        bones.insert(if known.is_empty() { b.name.clone() } else { known.to_owned() }, b.name.clone());
    }
    let tracks: Vec<(&String, &BoneTrack)> =
        motion.bones.iter().filter(|(_, t)| !t.frames.is_empty()).filter_map(|(n, t)| Some((bones.get(n)?, t))).collect();
    if motion.bones.is_empty() {
        return Ok(None);
    }
    let act = sc.make_action(name)?;
    sc.edit(act).id_root = "OBJECT".into();
    sc.select(m.root);
    for (b, t) in tracks {
        let axes = local_axes(&rest(sc, m.arm, b)?);
        let easing = eases(&axes);
        let frames: Vec<f64> = t.frames.iter().map(|f| *f as f64).collect();
        let at: Vec<[f64; 3]> = t.pos.iter().map(|p| (axes * Vector3::from(*p) * SCALE).to_f64()).collect();
        let mut turn: Vec<Quaternion> = Vec::with_capacity(t.quat.len());
        let to = axes.to_quaternion();
        for [x, y, z, w] in &t.quat {
            let mut q = (to * Quaternion::new(*w, *x, *y, *z) * to.conjugated()).normalized();
            if let Some(before) = turn.last() {
                // the short way from the key before
                let far = |s: f64| (0..4).map(|c| (f64::from(before[c]) - s * f64::from(q[c])).powi(2)).sum::<f64>();
                if far(-1.0) < far(1.0) {
                    q = -q;
                }
            }
            turn.push(q);
        }
        // a track on the far side of the rest turned to the near side: the same rotations, but a strip that blends with the
        // rest pose or another strip turns the short way
        if turn.iter().map(|q| f64::from(q[0])).sum::<f64>() < 0.0 {
            turn.iter_mut().for_each(|q| *q = -*q);
        }
        let ease = |i: usize, c: usize| t.ease[i][c];
        for c in 0..3 {
            let v: Vec<f64> = at.iter().map(|p| p[c]).collect();
            let curve = sc.curve_in(act, &format!("pose.bones[\"{b}\"].location"), c as i32, Some(b))?;
            sc.put(curve, &track(&frames, &v, |i| ease(i, easing[c])))?;
        }
        for c in 0..4 {
            let v: Vec<f64> = turn.iter().map(|q| q[c].into()).collect();
            let curve = sc.curve_in(act, &format!("pose.bones[\"{b}\"].rotation_quaternion"), c as i32, Some(b))?;
            sc.put(curve, &track(&frames, &v, |i| ease(i, 3)))?;
        }
    }
    Ok(Some(act))
}

fn morph_action(sc: &mut Scene, m: &Member, motion: &Motion, name: &str) -> Result<Option<ActionId>> {
    let Some(holder) = morph_holders(sc, m.arm).into_iter().find(|o| shape_keys(sc, *o).is_some()) else { return Ok(None) };
    let keys = shape_keys(sc, holder).expect("found by it");
    let have: HashSet<String> = sc[keys].blocks.iter().map(|b| b.name.clone()).collect();
    let tracks: Vec<_> = motion.morphs.iter().filter(|(n, t)| have.contains(n) && !t.frames.is_empty()).collect();
    if tracks.is_empty() {
        return Ok(None);
    }
    let act = sc.make_action(name)?;
    sc.edit(act).id_root = "KEY".into();
    // the sliders take what the motion asks of them, on the holders and every mesh alike
    let mut blocks = Vec::new();
    for o in morph_holders(sc, m.arm).into_iter().chain(m.meshes.iter().copied()) {
        if let Some(k) = shape_keys(sc, o).filter(|k| !blocks.contains(k)) {
            blocks.push(k);
        }
    }
    for k in blocks {
        for (n, t) in &tracks {
            let (low, high) = t.weights.iter().fold((f32::MAX, f32::MIN), |(a, b), w| (a.min(*w), b.max(*w)));
            let (low, high) = (f64::from(low.floor()), f64::from(high.ceil()));
            let wide = |b: &mk_scene::KeyBlock| b.name == *n && (b.slider_min > low || b.slider_max < high);
            if let Some(i) = sc[k].blocks.iter().position(wide) {
                let b = &mut sc.edit(k).blocks[i];
                (b.slider_min, b.slider_max) = (b.slider_min.min(low), b.slider_max.max(high));
            }
        }
    }
    for (n, t) in tracks {
        let frames: Vec<f64> = t.frames.iter().map(|f| *f as f64).collect();
        let v: Vec<f64> = t.weights.iter().map(|w| f64::from(*w)).collect();
        let curve = sc.curve_in(act, &format!("key_blocks[\"{n}\"].value"), 0, None)?;
        sc.key_curve(curve, &frames, &v, KeyOptions::interp(Interp::Linear))?;
    }
    Ok(Some(act))
}

/// The body group stem of a semantic name: index2.L -> index, thumb_tip.R -> thumb, upper_body2 -> upper_body2.
fn stem(sem: &str) -> String {
    let s = sem.split('.').next().unwrap_or("");
    if UPPER.contains(&s) || LOWER.contains(&s) {
        return s.to_owned();
    }
    s.replace("_tip", "").trim_end_matches(|c: char| c.is_ascii_digit()).to_owned()
}

/// The action itself for `all` bones, else a copy with those of a group ("upper", "lower", "arms") or of a list of groups and
/// bone names.
fn mask(sc: &mut Scene, m: &Member, act: ActionId, which: Option<&Value>) -> Result<ActionId> {
    let names: Vec<&str> = match which {
        None => return Ok(act),
        Some(Value::String(s)) if s == "all" => return Ok(act),
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
        Some(v) => bail!("bones = {}: all, upper, lower, arms or a list", v.repr()),
    };
    let group = |n: &str| -> Option<&[&str]> {
        Some(match n {
            "upper" => &UPPER,
            "lower" => &LOWER,
            "arms" => &ARMS,
            _ => return None,
        })
    };
    let mut keep: HashSet<String> = HashSet::new();
    for n in &names {
        match group(n) {
            Some(g) => keep.extend(m.bones.iter().filter(|(s, _)| g.contains(&stem(s).as_str())).map(|(_, b)| b.to_owned())),
            None if which.is_some_and(Value::is_string) => bail!("bones = {}: all, upper, lower, arms or a list", n.repr()),
            None => drop(keep.insert(resolve_bone(sc, m.arm, &m.bones, n)?)),
        }
    }
    let told = which.and_then(Value::as_str).unwrap_or("sel");
    let name = format!("{}_{told}", sc.name(act));
    let copy = sc.make_action(&name)?;
    sc.edit(copy).id_root = "OBJECT".into();
    let curves: Vec<_> = sc[act].fcurves.clone();
    for c in curves {
        let from = sc.curve_id(c);
        let (path, index, group) = (sc[from].data_path.clone(), sc[from].array_index, sc[from].group.clone());
        let of = path.strip_prefix("pose.bones[\"").and_then(|p| p.split('"').next());
        if of.is_none_or(|b| keep.contains(b)) {
            let keys = sc.curve_keys(from);
            let to = sc.curve_in(copy, &path, index, group.as_deref())?;
            sc.put(to, &keys)?;
        }
    }
    Ok(copy)
}

/// Keys the leg IK bones where the motion's own legs put the ankles, so a motion that keys the legs' rotations and not their IK
/// bones steps, kicks, turns and jumps as it was made. The IK bone goes with the ankle as one rigid body, linear on every
/// frame, so its child the toe IK brings the ankle's pitch along. A motion made on a body with other legs floats its feet or
/// sinks them: when it keys both legs the whole body is moved down by how far the lower foot is above where it rests on the
/// motion's lowest tenth of frames; and a resting foot that slides is held where it landed.
fn follow_legs(sc: &mut Scene, m: &Member, act: ActionId, range: [f64; 2]) -> Result<Followed> {
    let quats = |b: &str| format!("pose.bones[\"{b}\"].rotation_quaternion");
    let mut out = Followed { sides: Vec::new(), drop: 0.0, rests: Map::new() };
    let mut legs = Vec::new();
    for s in Side::BOTH {
        let names = ["leg", "knee", "ankle", "leg_ik"].map(|b| m.bones.get(&s.of(b)).map(str::to_owned));
        let [Some(leg), Some(knee), Some(ankle), Some(ik)] = names else { continue };
        let mut keyed = false;
        for b in [&leg, &knee] {
            for c in 0..4 {
                if let Some(k) = sc.action_curve(act, &quats(b), c) {
                    keyed |= sc.curve_keys(k).len() > 1;
                }
            }
        }
        if keyed {
            legs.push((s, ankle, ik));
        }
    }
    if legs.is_empty() {
        return Ok(out);
    }
    let center = m.bones.get("center").map(str::to_owned);
    let frames: Vec<f64> = (range[0] as i64..=(range[1] + 0.999) as i64).map(|f| f as f64).collect();
    let mut chains = Chains { sc, m, act, frames: &frames, done: HashMap::new() };
    let mut goals = Vec::with_capacity(2);
    let flat = || anyhow!("Matrix.invert(ed): matrix does not have an inverse");
    for (s, ankle, ik) in &legs {
        let (at_ankle, at_ik) = (rest(chains.sc, m.arm, ankle)?, rest(chains.sc, m.arm, ik)?);
        let rigid = at_ankle.inverted().ok_or_else(flat)? * at_ik; // the IK bone on the ankle
        let posed: Vec<Matrix4> = chains.posed(ankle)?.iter().map(|p| *p * rigid).collect();
        let parent = bone(chains.sc, m.arm, ik)?.parent.clone();
        let under = match &parent {
            Some(p) => chains.posed(p)?.to_vec(),
            None => vec![Matrix4::IDENTITY; frames.len()],
        };
        goals.push((*s, ik.clone(), posed, under, at_ik));
    }
    let hips = match &center {
        Some(c) => {
            let parent = bone(chains.sc, m.arm, c)?.parent.clone();
            let under = match &parent {
                Some(p) => chains.posed(p)?.to_vec(),
                None => vec![Matrix4::IDENTITY; frames.len()],
            };
            Some((c.clone(), chains.posed(c)?.to_vec(), under))
        }
        None => None,
    };
    if hips.is_some() && goals.len() == 2 {
        // a foot left on its IK bone stands
        let over = |g: &(Side, String, Vec<Matrix4>, Vec<Matrix4>, Matrix4), k: usize| g.2[k][2][3] - g.4[2][3];
        let mut above: Vec<f32> = (0..frames.len()).map(|k| over(&goals[0], k).min(over(&goals[1], k))).collect();
        above.sort_by(f32::total_cmp);
        out.drop = above[(0.1 * (above.len() - 1) as f64) as usize].into();
    }
    let down = Matrix4::from_translation([0.0, 0.0, -out.drop].into());
    for (s, ik, posed, under, at_ik) in &goals {
        // moving the centre moves the IK bone's parent when it hangs under it
        let mut up = bone(sc, m.arm, ik)?.parent.clone();
        while up.is_some() && up != center {
            up = bone(sc, m.arm, up.as_deref().expect("some"))?.parent.clone();
        }
        let carried = up.is_some();
        let mut moved: Vec<Matrix4> = posed.iter().map(|p| down * *p).collect();
        let mut at: Vec<DVec3> = moved.iter().map(|m| m.translation().into()).collect();
        let spans = footplant::plant(&mut at, at_ik.translation()[2].into(), &footplant::Rest::default());
        out.rests.insert(s.letter().into(), json!(spans.len()));
        out.sides.push(s.letter());
        let (mut locs, mut turns): (Vec<[f64; 3]>, Vec<Quaternion>) = (Vec::new(), Vec::new());
        for ((m4, at), under) in moved.iter_mut().zip(&at).zip(under) {
            m4.set_translation((*at).into());
            let parent = if carried { down * *under } else { *under };
            let own = local(sc, m, ik, &parent)?.inverted().ok_or_else(flat)? * *m4;
            let (loc, mut q, _) = own.decompose();
            if turns.last().is_some_and(|p| p.dot(q) < 0.0) {
                q = -q; // the same hemisphere as the frame before
            }
            locs.push(loc.to_f64());
            turns.push(q);
        }
        key(sc, act, ik, "location", &frames, &locs)?;
        let q: Vec<[f64; 4]> = turns.iter().map(|q| q.to_f64()).collect();
        key(sc, act, ik, "rotation_quaternion", &frames, &q)?;
    }
    if let Some((c, posed, under)) = hips.filter(|_| out.drop != 0.0) {
        let mut locs = Vec::with_capacity(frames.len());
        for (p, under) in posed.iter().zip(&under) {
            let own = local(sc, m, &c, under)?.inverted().ok_or_else(flat)? * (down * *p);
            locs.push(own.translation().to_f64());
        }
        key(sc, act, &c, "location", &frames, &locs)?;
    }
    out.sides.sort_unstable();
    Ok(out)
}

/// What a bone's own channels are relative to, its parent posed at `parent` (armature space).
fn local(sc: &Scene, m: &Member, b: &str, parent: &Matrix4) -> Result<Matrix4> {
    let own = rest(sc, m.arm, b)?;
    match &bone(sc, m.arm, b)?.parent {
        Some(p) => {
            let back = rest(sc, m.arm, p)?.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?;
            Ok(*parent * (back * own))
        }
        None => Ok(own),
    }
}

fn key<const N: usize>(sc: &mut Scene, act: ActionId, b: &str, what: &str, frames: &[f64], rows: &[[f64; N]]) -> Result<()> {
    for c in 0..N {
        let v: Vec<f64> = rows.iter().map(|r| r[c]).collect();
        let curve = sc.curve_in(act, &format!("pose.bones[\"{b}\"].{what}"), c as i32, Some(b))?;
        sc.key_curve(curve, frames, &v, KeyOptions::interp(Interp::Linear))?;
    }
    Ok(())
}

/// Bones posed by an action's keys alone, each on every frame, worked out once.
struct Chains<'a> {
    sc: &'a mut Scene,
    m: &'a Member,
    act: ActionId,
    frames: &'a [f64],
    done: HashMap<String, Vec<Matrix4>>,
}

impl Chains<'_> {
    fn values<const N: usize>(&mut self, b: &str, what: &str, still: [f64; N]) -> Result<Vec<[f64; N]>> {
        let mut out = vec![still; self.frames.len()];
        for c in 0..N {
            if let Some(k) = self.sc.action_curve(self.act, &format!("pose.bones[\"{b}\"].{what}"), c as i32) {
                let v = self.sc.curve_values(k, self.frames)?;
                out.iter_mut().zip(v).for_each(|(o, v)| o[c] = v);
            }
        }
        Ok(out)
    }

    fn posed(&mut self, b: &str) -> Result<&[Matrix4]> {
        if !self.done.contains_key(b) {
            let parent = bone(self.sc, self.m.arm, b)?.parent.clone();
            let under = match &parent {
                Some(p) => self.posed(p)?.to_vec(),
                None => vec![Matrix4::IDENTITY; self.frames.len()],
            };
            let turn = self.values(b, "rotation_quaternion", [1.0, 0.0, 0.0, 0.0])?;
            let at = self.values(b, "location", [0.0; 3])?;
            let mut own = Vec::with_capacity(self.frames.len());
            for ((q, l), p) in turn.into_iter().zip(at).zip(&under) {
                let basis = Matrix4::from_translation(l.into()) * Quaternion::from(q).normalized().to_matrix().to_4x4();
                own.push(local(self.sc, self.m, b, p)? * basis);
            }
            self.done.insert(b.to_owned(), own);
        }
        Ok(&self.done[b])
    }
}
