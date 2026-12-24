//! A walk's arms: each swings from its shoulder on top of where the pose stage keyed its hand's goal.

use super::clock::Clock;
use super::travel::Walked;
use anyhow::{Result, anyhow};
use glam::DVec3;
use mk_base::xf::{Matrix4, Quaternion, Vector3};
use mk_build::perform::walk::{Arm, swing_arm};
use mk_ctx::keys::{How, continuous, key_vec};
use mk_ctx::rig::{bone, resolve_bone};
use mk_ctx::{Ctx, Member, Side};
use mk_scene::{ObjectId, Request, Sample, Scene, Then};

/// The values an object's keys of `path` have on every frame, what it stands at where a channel has none.
pub fn keyed<const N: usize>(sc: &mut Scene, ob: ObjectId, path: &str, frames: &[f64], still: [f64; N]) -> Result<Vec<[f64; N]>> {
    let mut out = vec![still; frames.len()];
    for c in 0..N {
        if let Some(v) = sc.curve(ob, path, c as i32, frames)? {
            out.iter_mut().zip(v).for_each(|(o, v)| o[c] = v);
        }
    }
    Ok(out)
}

/// What an object's own keys are relative to, from a walk asked for its `world` and its `basis`.
pub fn carrier(got: &Sample, ob: ObjectId, row: usize) -> Result<Matrix4> {
    let own = got.matrix_basis(ob)?[row].inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?;
    Ok(got.matrix_world(ob)?[row] * own)
}

fn inverse(m: Matrix4) -> Result<Matrix4> {
    m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

/// Swings each arm whose hand's goal rides the member's own body, in the frame the goal rides in as it stands at the settled
/// pose (a goal riding the chest swings with it). The sides swung. A side without arm IK is left alone, and so is a hand held
/// at a place of the world (her shoulder leaves it as she walks); both are logged.
pub fn arm_swing(ctx: &mut Ctx, m: &Member, walked: &Walked, clock: &Clock) -> Result<Vec<&'static str>> {
    let own = ctx.sc.world(m.arm)?.to_3x3().normalized();
    let (forward, left) = (own * Vector3::new(0.0, -1.0, 0.0), own * Vector3::new(1.0, 0.0, 0.0));
    let ts: Vec<f64> = clock.frames.iter().map(|f| f / ctx.fps).collect();
    let mut sides = Vec::with_capacity(2);
    let mut req = Request::new();
    req.world(m.arm);
    for s in Side::BOTH {
        let Some(step) = &walked.plan.sides[s as usize] else { continue };
        let Some(ik) = m.ik[s] else {
            ctx.log(format_args!(
                "perform {}: walk arms: no arm IK on side {} (give the hand a pose, e.g. a `rest` move)", m.name, s.letter()
            ));
            continue;
        };
        if ctx.sc.parent(ik.target) != Some(m.arm) {
            ctx.log(format_args!(
                "perform {}: walk arms: the {} hand's goal does not ride her body, it stays where it is held", m.name, s.letter()
            ));
            continue;
        }
        let bones = ["arm", "elbow", "wrist"].map(|b| resolve_bone(&ctx.sc, m.arm, &m.bones, &s.of(b)));
        let [upper, fore, wrist] = bones;
        let bones = [upper?, fore?, wrist?];
        for o in [ik.target, ik.pole] {
            req.world(o).basis(o);
        }
        req.bones(m.arm, &bones[..1], false, true, false);
        sides.push((s, ik, bones, step.iter().map(|s| s.swing).collect::<Vec<f64>>()));
    }
    let settled = ctx.settled();
    let stood = ctx.sc.frame_current();
    // the settled pose: the goals' and poles' channels are read there
    let got = ctx.sc.sample(&req, &[settled as f64], Then::At(settled as i32))?;
    let world = got.matrix_world(m.arm)?[0];
    let walking: Vec<f64> = walked.plan.body.iter().map(|b| b.swinging).collect();
    let mut swung = Vec::with_capacity(2);
    for (s, ik, bones, off) in sides {
        let sc = &mut ctx.sc;
        let frame = carrier(&got, ik.target, 0)?; // the frame the goal's keys are in
        let (into, scale) = (inverse(frame)?, f64::from(frame.to_scale()[0]));
        let turn = frame.to_3x3().normalized().inverted().ok_or_else(|| anyhow!("{}: her hand's goal is flat", m.name))?;
        let mut rest = Vec::with_capacity(3);
        for b in &bones {
            rest.push(world * Vector3::from(bone(sc, m.arm, b)?.head_local));
        }
        let heads = got.bones(m.arm)?;
        let shoulder = into * (world * Vector3::from(heads.head[heads.index(&bones[0])?]));
        // the wrist's joint from the goal, in its axes
        let joint: ObjectId = sc.get(&format!("{}_wrist.{}", m.name, s.letter()))?;
        let hold = Vector3::from(sc.object(joint).location);
        let (still, turned) = (sc.object(ik.target).location, sc.object(ik.target).rotation_quaternion);
        let loc = keyed(sc, ik.target, "location", &clock.frames, still)?;
        let rot: Vec<Quaternion> = keyed(sc, ik.target, "rotation_quaternion", &clock.frames, turned)?
            .into_iter()
            .map(|q| {
                let size = q.iter().fold(0.0, |s, x| s + x * x).sqrt();
                Quaternion::from(q.map(|x| x / size))
            })
            .collect();
        let wrist: Vec<DVec3> = loc.iter().zip(&rot).map(|(l, q)| DVec3::from_array(*l) + DVec3::from(*q * hold)).collect();
        let to_goal = into * carrier(&got, ik.pole, 0)?; // the pole's keys, read in the goal's frame
        let still = sc.object(ik.pole).location;
        let pole = keyed(sc, ik.pole, "location", &clock.frames, still)?;
        let pole: Vec<DVec3> = pole.into_iter().map(|p| (to_goal * Vector3::from(p)).into()).collect();
        let arm = Arm {
            shoulder: shoulder.into(),
            upper: (rest[1] - rest[0]).length() / scale,
            fore: (rest[2] - rest[1]).length() / scale,
            forward: (turn * forward).into(),
            left: (turn * left).into(),
            right_side: s.right(),
        };
        let off: Vec<f64> = off.iter().map(|x| x / scale).collect();
        let got = swing_arm(&ts, &arm, &wrist, &pole, &off, &walking);
        let turned: Vec<Quaternion> = got
            .iter()
            .zip(&rot)
            .map(|(g, q)| Quaternion::from([g.turn.w, g.turn.x, g.turn.y, g.turn.z]) * *q)
            .collect();
        let at: Vec<[f64; 3]> = got.iter().zip(&turned).map(|(g, q)| (g.wrist - DVec3::from(*q * hold)).to_array()).collect();
        let mut q: Vec<[f64; 4]> = turned.iter().map(|q| q.to_f64()).collect();
        continuous(&mut q);
        key_vec(sc, ik.target, "location", &clock.frames, &at, How::LINEAR)?;
        key_vec(sc, ik.target, "rotation_quaternion", &clock.frames, &q, How::LINEAR)?;
        if sc.parent(ik.pole) == Some(m.arm) {
            // it goes round the shoulder with the arm
            let back = inverse(to_goal)?;
            let p: Vec<[f64; 3]> = got.iter().map(|g| (back * Vector3::from(g.pole)).to_f64()).collect();
            key_vec(sc, ik.pole, "location", &clock.frames, &p, How::LINEAR)?;
        }
        swung.push(s.letter());
    }
    ctx.sc.goto(stood)?;
    Ok(swung)
}
