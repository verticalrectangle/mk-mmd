//! What the stage reads of a member's legs, and her knees kept soft while she grooves.

use super::clock::Clock;
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np;
use mk_base::xf::{Matrix3, Quaternion, Vector3};
use mk_build::perform::air::LegBones;
use mk_build::perform::{Grooving, leg_reach};
use mk_ctx::rig::{bone, world_head};
use mk_ctx::{Ctx, Member, Side};

/// The toes' joint of a foot whose toes have their own skin: the ball of the foot, what a heel lifts about while they stay
/// flat on the floor. None for a foot in one piece (it rises on the tip of its toes).
pub fn ball(ctx: &Ctx, m: &Member, side: Side) -> Result<Option<String>> {
    let Some(toe) = m.bones.get(&side.of("toe")) else { return Ok(None) };
    for &o in &m.meshes {
        if ctx.sc.geometry(o)?.vertex_groups.iter().any(|g| g == toe) {
            return Ok(Some(toe.to_owned()));
        }
    }
    Ok(None)
}

/// Her legs, left and right, from the rest skeleton and the pose stage's world offsets of the hips and the feet; `own` the
/// armature's turn.
pub fn leg_bones(ctx: &mut Ctx, m: &Member, own: &Matrix3, at: &str) -> Result<[LegBones; 2]> {
    let back = own.inverted().ok_or_else(|| anyhow!("{at}: her armature is flat"))?;
    let hips = m.base.as_ref().map_or(Vector3::default(), |b| b.center);
    let mut out = Vec::with_capacity(2);
    for s in Side::BOTH {
        let names = ["leg", "knee", "ankle"].map(|b| m.bones.get(&s.of(b)));
        let [Some(hip), Some(knee), Some(ankle)] = names else {
            bail!("{at}: kicks bend the legs, and the {} leg has no hip, knee or ankle bone", s.letter());
        };
        let mut head = |b: &str| world_head(&mut ctx.sc, m.arm, b);
        let (hip, knee, ankle) = (head(hip)?, head(knee)?, head(ankle)?);
        let foot = m.base.as_ref().and_then(|b| b.feet[s]).unwrap_or_default();
        out.push(LegBones {
            hip: (back * (hip + hips - ankle - foot)).into(),
            thigh: (knee - hip).length(),
            shin: (ankle - knee).length(),
        });
    }
    Ok([out[0], out[1]])
}

/// How far the hips come down for soft knees, a moment each (m), and the knees' bend with that and the beat's dip on top.
pub struct Soft {
    pub need: Vec<f64>,
    /// Radians.
    pub bend: [Vec<f64>; 2],
}

/// While she grooves her knees are never locked: her hips come down until neither leg is straighter than the groove's `soft`,
/// taken in by its window. `off` are the hips' offsets and `feet` the ankles' (armature axes, m, on top of the pose stage's),
/// `pelvis` the pelvis's turn (armature axes) about its bone's head. A pelvis that tilts over a standing leg hangs from that
/// hip: the leg is a strut, so the tilt lowers her (the free hip drops twice as far) instead of pushing the standing foot off
/// the floor. None for a skeleton without the bones.
pub fn soft_knees(
    ctx: &mut Ctx,
    m: &Member,
    own: &Matrix3,
    clock: &Clock,
    off: &[DVec3],
    pelvis: &[Quaternion],
    feet: [Option<&[DVec3]>; 2],
    groove: &[Grooving],
) -> Result<Option<Soft>> {
    let names = Side::BOTH.map(|s| ["leg", "knee", "ankle"].map(|b| m.bones.get(&s.of(b))));
    let (Some(low), [Some(left), Some(right)]) = (m.bones.get("lower_body"), feet) else { return Ok(None) };
    if names.iter().flatten().any(Option::is_none) {
        return Ok(None);
    }
    let back = own.inverted().ok_or_else(|| anyhow!("{}: her armature is flat", m.name))?;
    let world = ctx.sc.world(m.arm)?;
    let sc = &ctx.sc;
    let at = |b: &str| -> Result<Vector3> {
        Ok(back * (world * Vector3::from(bone(sc, m.arm, b)?.head_local) - world.translation()))
    };
    let pivot = DVec3::from(at(low)?);
    let hips = DVec3::from(back * m.base.as_ref().map_or(Vector3::default(), |b| b.center));
    let mut legs = Vec::with_capacity(2);
    for (s, own_feet) in Side::BOTH.into_iter().zip([left, right]) {
        let [hip, knee, ankle] = names[s as usize].map(|b| b.expect("checked"));
        let (hip, knee, ankle) = (DVec3::from(at(hip)?), DVec3::from(at(knee)?), DVec3::from(at(ankle)?));
        let (bends, reach) = leg_reach(hip, knee, ankle, 301);
        let arm = Vector3::from(Vector3::from(hip) - Vector3::from(pivot));
        let foot = DVec3::from(back * m.base.as_ref().and_then(|b| b.feet[s]).unwrap_or_default());
        let v: Vec<DVec3> = (0..clock.len())
            .map(|i| {
                let st = clock.settle[i];
                let hip = pivot + hips * st + off[i] + DVec3::from(pelvis[i] * arm);
                hip - (ankle + foot * st + own_feet[i])
            })
            .collect();
        legs.push((v, bends, reach));
    }
    let need: Vec<f64> = (0..clock.len())
        .map(|i| {
            // a smooth max(0, the two legs'), to the millimetre
            let over = legs.iter().map(|(v, bends, reach)| {
                let far = np::interp1(groove[i].soft, bends, reach); // hip to ankle with the knee bent `soft`
                let v = v[i];
                let over = v.z - (far * far - v.x * v.x - v.y * v.y).max(0.0).sqrt();
                (over / 0.001).clamp(-60.0, 60.0).exp()
            });
            0.001 * over.sum::<f64>().ln_1p() * groove[i].win.clamp(0.0, 1.0)
        })
        .collect();
    let bend = [0, 1].map(|k: usize| {
        let (v, bends, reach) = &legs[k];
        let (far, by): (Vec<f64>, Vec<f64>) = (reach.iter().rev().copied().collect(), bends.iter().rev().copied().collect());
        (0..clock.len())
            .map(|i| np::interp1((v[i] - DVec3::Z * (need[i] + groove[i].dip)).length(), &far, &by))
            .collect()
    });
    Ok(Some(Soft { need, bend }))
}
