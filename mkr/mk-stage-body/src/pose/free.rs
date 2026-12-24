//! Hands let go to motion strips (docs/design.md: Moves, `free`), once the motion stage has laid the strips.

use super::hand::{Fade, Read, key_fingers};
use super::keyed::{self, Held};
use super::rig::{key_pole_at, prebend, rest_bend};
use super::{Arm, shaped};
use crate::moves::{chest_of, compile_plan};
use anyhow::{Result, anyhow};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::float;
use mk_base::xf::{Matrix4, Quaternion, Vector3};
use mk_build::moves::{self as mv, HandKey, Strip, tables};
use mk_build::pose_math::armtwist;
use mk_build::pose_math::spine::swivel;
use mk_ctx::keys::How;
use mk_ctx::rig::{bone, palm_normal, rest, rest_rot};
use mk_ctx::{Ctx, HandRig, Member, Side, Table};
use mk_scene::{ObjectId, Request, Scene, Then};
use serde_json::{Value, json};
use std::collections::HashSet;

/// Metres from the shoulder, at least, that a pole on its way between a strip's elbow and home passes.
const POLE_OUT: f64 = 0.55;
/// Degrees a strip's arm keeps inside the human range for a let-go hand to join or leave it (the IK's arm on the strip's
/// hand differs by a few).
const STRIP_MARGIN: f64 = 5.0;
/// Degrees of elbow fold: an arm folded less than the first shows the side its elbow points by its upper arm's turn, one
/// folded more than the second by where its elbow is.
const STRAIGHT_FOLD: (f64, f64) = (10.0, 30.0);
/// How often a stretch's poles are corrected by what the IK's elbow misses the strip's by.
const ROUNDS: usize = 3;

/// The names of the bones some NLA strip of the armature plays.
fn driven(sc: &Scene, arm: ObjectId) -> HashSet<String> {
    let mut out = HashSet::new();
    for st in sc.anim(arm).into_iter().flat_map(|a| &a.nla_tracks).flat_map(|t| &t.strips) {
        for c in curves(sc, st) {
            if let Some(b) = c.strip_prefix("pose.bones[\"").and_then(|p| p.split('"').next()) {
                if !out.contains(b) {
                    out.insert(b.to_owned());
                }
            }
        }
    }
    out
}

/// The paths a strip's action keys.
fn curves<'a>(sc: &'a Scene, st: &'a mk_scene::NlaStrip) -> impl Iterator<Item = &'a str> {
    let action = st.action.as_deref().and_then(|a| sc.find::<mk_scene::Action>(a));
    action.into_iter().flat_map(|a| &sc[a].fcurves).map(|&c| sc[sc.curve_id(c)].data_path.as_str())
}

/// A pole `0.3` m from the elbow `e` across the shoulder (`s`) - wrist (`w`) line, so the IK bends the elbow where `e` is
/// and turns the upper arm as it is turned: across the line toward `e` for a folded arm, and for one too straight to show
/// its side (a motion's arm out in a T: there it swings round on a millimetre) the way `turned` says it points, blended
/// between the folds of [`STRAIGHT_FOLD`].
fn pole_of(s: Vector3, e: Vector3, w: Vector3, turned: Vector3) -> Option<Vector3> {
    let axis = (w - s).normalized();
    let across = (e - s) - axis * (e - s).dot(axis);
    let side = turned - axis * turned.dot(axis);
    let bent = (e - s).length() > 1e-6 && (w - e).length() > 1e-6;
    let fold = if bent { (e - s).angle(w - e).unwrap_or(0.0).to_degrees() } else { 0.0 };
    let k = ((fold - STRAIGHT_FOLD.0) / (STRAIGHT_FOLD.1 - STRAIGHT_FOLD.0)).clamp(0.0, 1.0);
    let k = k * k * (3.0 - 2.0 * k);
    let unit = |v: Vector3| if v.length() > 1e-6 { v.normalized() } else { Vector3::ZERO };
    let way = unit(across) * k + unit(side) * (1.0 - k);
    (way.length() > 1e-6).then(|| e + way.normalized() * 0.3f64)
}

/// An arm's bones at rest as its twists read them.
struct Twists {
    chest: DMat3,
    high: DMat3,
    elbow: DMat3,
    wrist: DMat3,
    upper: DVec3,
    fore: DVec3,
    right: bool,
}

/// The same bones' poses on a frame (armature space): the chest, the arm's twist bone (else the arm), the elbow, the wrist,
/// and the way the upper arm points.
struct Posed {
    chest: Matrix4,
    high: Matrix4,
    elbow: Matrix4,
    wrist: Matrix4,
    upper: DVec3,
}

impl Twists {
    /// (forearm, upper arm, elevation) degrees: the hand against the elbow and the upper arm against the chest, +
    /// supination or external rotation, and how far the upper arm is raised from the chest's down.
    fn at(&self, p: &Posed) -> [f64; 3] {
        let turn = |m: &Matrix4| DMat3::from(m.to_3x3().normalized());
        let (chest, high, elbow, wrist) = (turn(&p.chest), turn(&p.high), turn(&p.elbow), turn(&p.wrist));
        let fore = armtwist::relative_twist((&elbow, &wrist), (&self.elbow, &self.wrist), self.fore, self.right);
        let upper = armtwist::relative_twist((&chest, &high), (&self.chest, &self.high), self.upper, self.right);
        let down = chest * (self.chest.transpose() * armtwist::DOWN);
        [fore, upper, armtwist::elevation(p.upper, down)]
    }
}

/// Where the member's strips have a hand over its free spans, at their ends and on every frame between.
struct Samples {
    /// The wrist joint, the way the hand points and its palm faces, in her own frame.
    strip: Strip,
    /// World poles that bend the IK's elbow where the strip has it; None for an arm that is straight all along.
    pole: Option<Vec<Vector3>>,
    /// The shoulder, the elbow and the wrist, world.
    arm: Vec<[Vector3; 3]>,
}

/// Reads the strips' arm: each place in the frame of the bone the goal rides as that bone stands in the settled pose, so a
/// strip that turns the chest under the arm carries the goal with it. The arm's rig is muted meanwhile. `inv`: the world
/// into her own frame.
fn strip_samples(ctx: &mut Ctx, arm: &Arm, rig: &HandRig, spans: &[(f64, f64)], inv: &Matrix4) -> Result<Samples> {
    let (m, side, ob) = (arm.m, arm.side, arm.m.arm);
    let [wrist, upper, elbow] = [m.bones.side("wrist", side)?, m.bones.side("arm", side)?, m.bones.side("elbow", side)?];
    let high = m.bones.get(&side.of("arm_twist")).unwrap_or(upper);
    let chest = m.bones.need(chest_of(&m.bones))?;
    let mut times: Vec<f64> = Vec::new();
    for &(a, b) in spans {
        let inside = (ctx.frame(a).ceil() as i64..=ctx.frame(b).floor() as i64).map(|f| ctx.time(f as f64));
        times.extend([a, b].into_iter().chain(inside).map(|t| py_round(t, 6)));
    }
    times.sort_by(f64::total_cmp);
    times.dedup();

    let sc = &mut ctx.sc;
    let own = |sc: &Scene, b: &str| Ok::<_, anyhow::Error>(DMat3::from(rest(sc, ob, b)?.to_3x3().normalized()));
    let head = |sc: &Scene, b: &str| Ok::<_, anyhow::Error>(DVec3::from(bone(sc, ob, b)?.head_local));
    let twists = Twists {
        chest: own(sc, chest)?,
        high: own(sc, high)?,
        elbow: own(sc, elbow)?,
        wrist: own(sc, wrist)?,
        upper: head(sc, elbow)? - head(sc, upper)?,
        fore: head(sc, wrist)? - head(sc, elbow)?,
        right: side.right(),
    };
    let flat = |b: &str| anyhow!("{arm}: {b} is flat at rest");
    let palm = rest_rot(sc, ob, wrist)?.inverted().ok_or_else(|| flat(wrist))? * palm_normal(sc, m, side)?;
    let (fold, _) = prebend(sc, ob, &rig.fore)?;
    let bend = rest(sc, ob, upper)?.to_3x3().inverted().ok_or_else(|| flat(upper))? * rest_bend(sc, ob, upper, &rig.fore, &fold)?;

    // the strip's arm: the rig's constraints and the forearm's pre-bend muted for the walk
    let path = format!("pose.bones[\"{}\"].rotation_quaternion", rig.fore);
    let bent: Vec<_> = (0..4).filter_map(|i| sc.fcurve(ob, &path, i)).collect();
    let bent: Vec<_> = bent.into_iter().map(|c| (c, sc[c].mute)).collect();
    let mut was = Vec::with_capacity(rig.full.len());
    for (b, c, _) in &rig.full {
        was.push(sc.constraint((ob, b.as_str()), c)?.is_some_and(|c| c.mute));
    }
    let set = |sc: &mut Scene, still: bool| -> Result<()> {
        for ((b, c, _), was) in rig.full.iter().zip(&was) {
            sc.edit_constraint((ob, b.as_str()), c, |c| c.mute = still || *was)?;
        }
        for (c, was) in &bent {
            sc.edit_fcurve(*c).mute = still || *was;
        }
        Ok(())
    };
    set(sc, true)?;
    let mut names = vec![wrist, upper, elbow, high, chest, rig.fore.as_str()];
    names.extend(rig.ride.as_ref().map(|r| r.0.as_str()));
    let mut req = Request::new();
    req.world(ob).bones(ob, &names, true, true, false);
    let frames: Vec<f64> = times.iter().map(|&t| ctx.frame(t)).collect();
    let got = ctx.sc.sample_as(&req, &frames, Then::Back, false);
    set(&mut ctx.sc, false)?;
    let got = got?;

    let (world, bones) = (got.matrix_world(ob)?, got.bones(ob)?);
    let n = bones.names.len();
    let place = |b: &str| bones.index(b);
    let [iw, iu, ie, ih, ic, jf] = [place(wrist)?, place(upper)?, place(elbow)?, place(high)?, place(chest)?, place(&rig.fore)?];
    let turn = inv.to_3x3().normalized();
    let mut out = Samples { strip: Strip::default(), pole: None, arm: Vec::with_capacity(times.len()) };
    let mut ok = Vec::with_capacity(times.len());
    let mut poles = Vec::with_capacity(times.len());
    for (i, w) in world.iter().enumerate() {
        let matrix = |j: usize| bones.matrix[i * n + j];
        let head = |j: usize| Vector3::from(bones.head[i * n + j]);
        let x = match &rig.ride {
            Some((b, stood)) => *stood * (*w * matrix(place(b)?)).inverted().ok_or_else(|| anyhow!("{arm}: {b} is flat"))?,
            None => Matrix4::IDENTITY,
        };
        let hand = x * *w * matrix(iw);
        let r = hand.to_3x3().normalized();
        out.strip.at.push((*inv * hand.translation()).into());
        out.strip.dir.push((turn * (r * Vector3::new(0.0, 1.0, 0.0))).into());
        out.strip.palm.push((turn * (r * palm)).into());
        let (s, e) = (x * (*w * head(iu)), x * (*w * head(jf)));
        let turned = (x * *w * matrix(iu)).to_3x3().normalized() * bend;
        poles.push(pole_of(s, e, hand.translation(), turned));
        let way = DVec3::from(head(ie)) - DVec3::from(head(iu));
        let posed = Posed { chest: matrix(ic), high: matrix(ih), elbow: matrix(ie), wrist: matrix(iw), upper: way };
        ok.push(mv::overtwist(&twists.at(&posed), STRIP_MARGIN) <= 0.0);
        out.arm.push([s, e, hand.translation()]);
    }
    out.strip.t = times;
    out.strip.ok = Some(ok);
    // a straight arm keeps its neighbour's
    if let Some(mut last) = poles.iter().flatten().next().copied() {
        let mut keep = |p: Option<Vector3>| {
            last = p.unwrap_or(last);
            last
        };
        out.pole = Some(poles.into_iter().map(&mut keep).collect());
    }
    Ok(out)
}

/// Clip seconds [from, to] where a strip twists the arm past the human range within the spans the hand is let go to it.
fn past_range(s: &Strip, spans: &[(f64, f64)]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    for (&t, ok) in s.t.iter().zip(s.ok.iter().flatten()) {
        if *ok || !spans.iter().any(|&(a, b)| a - 1e-6 <= t && t <= b + 1e-6) {
            continue;
        }
        match out.last_mut() {
            Some(l) if t - l[1] < 0.05 => l[1] = py_round(t, 3),
            _ => out.push([py_round(t, 3); 2]),
        }
    }
    out
}

/// Whether some strip plays one of `bones` at its full influence on every one of the frames: inside it, past its blend in
/// and before its blend out (or on its influence curve), or in a hold beyond it that has no blend.
fn fully_played(sc: &Scene, arm: ObjectId, bones: [&str; 2], frames: &[f64]) -> Result<bool> {
    let paths = bones.map(|b| format!("pose.bones[\"{b}\"]"));
    let mut full = vec![false; frames.len()];
    let tracks = sc.anim(arm).into_iter().flat_map(|a| &a.nla_tracks).filter(|t| !t.mute);
    for st in tracks.flat_map(|t| &t.strips).filter(|s| !s.mute) {
        if !curves(sc, st).any(|c| paths.iter().any(|p| c.starts_with(p))) {
            continue;
        }
        let (a, b) = (st.frame_start, st.frame_end);
        if st.use_animated_influence {
            let curve = st.fcurves.iter().map(|&c| sc.curve_id(c)).find(|&c| sc[c].data_path == "influence");
            let Some(curve) = curve else { continue };
            for ((full, f), v) in full.iter_mut().zip(frames).zip(sc.curve_values(curve, frames)?) {
                *full |= a - 1e-3 <= *f && *f <= b + 1e-3 && v >= 0.999;
            }
            continue;
        }
        let before = st.extrapolation == "HOLD" && st.blend_in == 0.0;
        let after = st.extrapolation.starts_with("HOLD") && st.blend_out == 0.0;
        for (full, &f) in full.iter_mut().zip(frames) {
            *full |= if f < a {
                before
            } else if f > b {
                after
            } else {
                a + st.blend_in - 1e-3 <= f && f <= b - st.blend_out + 1e-3
            };
        }
    }
    Ok(full.into_iter().all(|f| f))
}

/// A stretch of a hand's keys on a strip: the key before, the samples its keys stand on, the key after.
struct Run {
    before: Option<f64>,
    on: Vec<usize>,
    after: Option<f64>,
}

/// Keys the elbow's pole of a hand on a strip: on its keys there where the strip bends the elbow, and back where it stood
/// on the hand's keys before and after each stretch, so the IK bends the elbow as the strip does where it lets go and takes
/// over. The IK aims its elbow at the pole only to some degrees, so at each stretch's ends the pole is turned about the
/// shoulder-wrist line by what the IK's elbow misses the strip's by, [`ROUNDS`] times, and between them by a share of both.
/// Only for a goal riding a bone (its pole rides it too). How many stretches there are.
fn key_pole(ctx: &mut Ctx, m: &Member, rig: &HandRig, s: &Samples, keys: &[HandKey]) -> Result<usize> {
    let (Some((ride, stood)), Some(poles)) = (&rig.ride, &s.pole) else { return Ok(0) };
    let index = |t: f64| {
        let near = |x: &f64| py_round(*x, 4) == py_round(t, 4);
        s.strip.t.iter().rposition(near).ok_or_else(|| anyhow!("{}: a key at {} s is on no sample", m.name, float(t)))
    };
    let mut runs: Vec<Run> = Vec::new();
    let mut open = false;
    for (i, k) in keys.iter().enumerate() {
        if k.strip {
            if !open {
                runs.push(Run { before: i.checked_sub(1).map(|i| keys[i].t), on: Vec::new(), after: None });
            }
            runs.last_mut().expect("just opened").on.push(index(k.t)?);
        } else if open {
            runs.last_mut().expect("open").after = Some(k.t);
        }
        open = k.strip;
    }
    if runs.is_empty() {
        return Ok(0);
    }
    let back = rig.par_inv.inverted().ok_or_else(|| anyhow!("{}: {ride} is flat", m.name))?;
    // where the hand's own keys have the pole (a move's place may hold the elbow its own way), or where it stands: read
    // before the stretches are keyed into it
    let mut homes = Vec::with_capacity(runs.len());
    for r in &runs {
        let mut keyed = |t: Option<f64>| -> Result<Option<Vector3>> {
            let Some(f) = t.map(|t| ctx.frame(t)) else { return Ok(None) };
            let mut at = rig.pole_loc;
            for i in 0..3 {
                if let Some(v) = ctx.sc.curve(rig.ik.pole, "location", i as i32, &[f])? {
                    at[i] = v[0] as f32;
                }
            }
            Ok(Some(at))
        };
        homes.push([keyed(r.before)?, keyed(r.after)?]);
    }
    // halfway between the strip's pole and the hand's own, pushed out from the shoulder: the pole goes round the arm on its
    // way, not through it (straight across, the IK's elbow flips where the pole passes the arm's line)
    let outside = |shoulder: Vector3, p: Vector3, home: Vector3| {
        let d = (p + back * home) * 0.5f64 - shoulder;
        rig.par_inv * (shoulder + d.normalized() * d.length().max(POLE_OUT))
    };
    let mut turns = vec![[0.0f64; 2]; runs.len()];
    let lay = |ctx: &mut Ctx, turns: &[[f64; 2]]| -> Result<()> {
        for ((r, [a, b]), [hb, ha]) in runs.iter().zip(turns).zip(&homes) {
            let (first, last) = (r.on[0], r.on[r.on.len() - 1]);
            let (t0, t1) = (s.strip.t[first], s.strip.t[last]);
            let turned = |i: usize| {
                let w = if t1 > t0 { (s.strip.t[i] - t0) / (t1 - t0) } else { 0.0 };
                let [shoulder, _, wrist] = s.arm[i];
                let q = Quaternion::from_axis_angle((wrist - shoulder).normalized(), a + (b - a) * w);
                shoulder + q * (poles[i] - shoulder)
            };
            let mut want = Vec::with_capacity(r.on.len() + 4);
            for &i in &r.on {
                keyed::put(&mut want, ctx.frame(s.strip.t[i]), (rig.par_inv * turned(i)).to_f64());
            }
            if let (Some(t), Some(home)) = (r.before, *hb) {
                let half = outside(s.arm[first][0], turned(first), home);
                for (f, p) in [(ctx.frame(t), home), (ctx.frame(0.5 * (t + t0)), half)] {
                    if want.iter().all(|k| k.0 != f) {
                        want.push((f, p.to_f64()));
                    }
                }
            }
            if let (Some(t), Some(home)) = (r.after, *ha) {
                let half = outside(s.arm[last][0], turned(last), home);
                keyed::put(&mut want, ctx.frame(0.5 * (t1 + t)), half.to_f64());
                keyed::put(&mut want, ctx.frame(t), home.to_f64());
            }
            want.sort_by(|a, b| a.0.total_cmp(&b.0));
            key_pole_at(&mut ctx.sc, rig.ik.pole, want, How::BEZIER.merged())?;
        }
        Ok(())
    };
    let ends: Vec<(usize, usize, usize)> =
        runs.iter().enumerate().flat_map(|(r, run)| [(r, 0, run.on[0]), (r, 1, run.on[run.on.len() - 1])]).collect();
    let frames: Vec<f64> = ends.iter().map(|e| ctx.frame(s.strip.t[e.2])).collect();
    let mut req = Request::new();
    req.world(m.arm).bones(m.arm, &[rig.fore.as_str(), ride], true, true, false);
    let then = Then::At(frames[frames.len() - 1].floor() as i32);
    for _ in 0..ROUNDS {
        lay(ctx, &turns)?;
        let got = ctx.sc.sample_as(&req, &frames, then, false)?;
        let (world, bones) = (got.matrix_world(m.arm)?, got.bones(m.arm)?);
        let (jf, jr, n) = (bones.index(&rig.fore)?, bones.index(ride)?, bones.names.len());
        for (row, &(r, end, i)) in ends.iter().enumerate() {
            let carried = (world[row] * bones.matrix[row * n + jr]).inverted().ok_or_else(|| anyhow!("{ride} is flat"))?;
            let elbow = *stood * carried * (world[row] * Vector3::from(bones.head[row * n + jf]));
            turns[r][end] += swivel(s.arm[i][0], s.arm[i][2], elbow, s.arm[i][1]);
        }
    }
    lay(ctx, &turns)?;
    Ok(runs.len())
}

/// Where the strips have each let-go hand over its free spans is sampled, the member's moves are compiled again with it
/// (the goal follows the strip there and joins and leaves it at the human pace), and the hand's goal, its IK shares, its
/// fingers and its elbow's pole are keyed again: the IK lets go and takes over on the strip's own hand with the elbow where
/// the strip has it, and finger bones a strip plays give way to it meanwhile. A hand whose arm no strip plays keeps its goal
/// at its rest place. {cast: {side: report}}, None when no hand was let go.
pub fn free_hands(ctx: &mut Ctx) -> Result<Option<Table>> {
    let mut out = Table::new();
    let stood = ctx.sc.frame_current();
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    for name in names {
        let m = ctx.cast.get(&name).expect("a member").clone();
        let Some(plan) = m.moves.as_ref().filter(|p| p.free.0.iter().any(|f| !f.is_empty())) else { continue };
        let played = driven(&ctx.sc, m.arm);
        let mut hands: Vec<(Arm, &HandRig)> = Vec::new();
        for side in Side::BOTH {
            let Some(rig) = m.hands[side].as_ref().filter(|_| !plan.free[side].is_empty()) else { continue };
            if played.contains(&rig.fore) || m.bones.get(&side.of("arm")).is_some_and(|b| played.contains(b)) {
                hands.push((Arm { m: &m, side, back: rig.back, out: rig.out_dir }, rig));
            }
        }
        if hands.is_empty() {
            continue;
        }
        ctx.sc.goto(ctx.start as i32)?; // targets are read where the pose stage read them
        let inv = ctx.sc.world(m.root)?.inverted().ok_or_else(|| anyhow!("{name}: her root is flat"))?;
        let mut strips = [None, None];
        for (arm, rig) in &hands {
            strips[arm.side as usize] = Some(strip_samples(ctx, arm, rig, &plan.free[arm.side], &inv)?);
        }
        let of = strips.each_ref().map(|s| s.as_ref().map(|s| &s.strip));
        let res = compile_plan(plan, of).map_err(|e| anyhow!("move.{name}: {e}"))?;
        ctx.sc.goto(ctx.start as i32)?;
        let mut read = Read::default();
        for (arm, rig) in &hands {
            let (side, s) = (arm.side, arm.side.letter());
            let keys = &res.hands[side as usize];
            let ik = &res.ik[side as usize];
            let mut h = rig.hand.clone();
            h.insert("keys".into(), tables::hand_keys(&name, keys, chest_of(&m.bones)).into());
            h.insert("ik".into(), if ik.is_empty() { Value::Null } else { json!(ik) });
            let goals = keyed::hand_targets(ctx, arm, &h)?;
            keyed::key_goal(&mut ctx.sc, rig.ik.target, &goals, &rig.par_inv, How::BEZIER)?;
            keyed::sight_ride(ctx, arm, &h, rig.ik.target)?;
            keyed::key_move_poles(ctx, arm, rig.ik.pole, &h, rig.pole_world, &rig.pole_inv)?;
            let spans: Vec<(f64, f64)> = ik.chunks_exact(4).map(|k| (k[0][0], k[3][0])).collect();
            let unbent: Vec<(f64, f64)> = spans.iter().map(|&(a, b)| (ctx.frame(a), ctx.frame(b))).collect();
            let held = Held { full: &rig.full, fore: &rig.fore, bend: rig.bend };
            let (frames, shares) = keyed::key_ik(ctx, arm, &held, h.get("ik"), &unbent)?;
            if shaped(&h) {
                key_fingers(ctx, &mut read, &m, side, &h, Some(Fade { frames: &frames, shares: &shares, driven: &played }))?;
            }
            let upper = m.bones.side("arm", side)?;
            for (&(a, b), &(fa, fb)) in spans.iter().zip(&unbent) {
                let on: Vec<f64> = (fa.ceil() as i64..=fb.floor() as i64).map(|f| f as f64).collect();
                if !fully_played(&ctx.sc, m.arm, [&rig.fore, upper], &on)? {
                    ctx.log(format_args!(
                        "WARNING {arm}: let go at {a}-{b} s where no motion strip plays the arm fully (one eases in or out there, or \
                         none plays): the IK lets go of a half-played arm; let a strip of the arm cover the span, eased in before \
                         and out after"
                    ));
                }
            }
            let sampled = strips[side as usize].as_ref().expect("sampled above");
            let twisted = past_range(&sampled.strip, &spans);
            if !twisted.is_empty() {
                let at: Vec<String> = twisted.iter().map(|[a, b]| format!("{a}-{b}")).collect();
                ctx.log(format_args!(
                    "WARNING {arm}: let go to a strip that twists the arm past a human arm's range at {} s (armtwist): \
                     let the hand go over another stretch of the motion",
                    at.join(", ")
                ));
            }
            let pole = key_pole(ctx, &m, rig, sampled, keys)?;
            let mut told = json!({"spans": spans, "samples": sampled.strip.t.len(), "pole": pole});
            if !twisted.is_empty() {
                told["twisted"] = json!(twisted);
            }
            ctx.log(format_args!("pose {name}.{s}: let go on the strips over {}", told["spans"]));
            out.entry(name.clone()).or_insert_with(|| json!({}))[s] = told;
        }
    }
    ctx.sc.goto(stood)?;
    Ok((!out.is_empty()).then_some(out))
}
