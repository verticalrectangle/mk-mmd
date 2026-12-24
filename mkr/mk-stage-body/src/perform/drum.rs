//! drum: the fingers of one hand tap on the beats (a driver drumming on the wheel). Each finger lifts at its base joint (the
//! middle joint by a share of it) about its own flexion axis, from where its keys hold it, and falls back onto the beat; the
//! little finger leads the index.

use super::clock::{Clock, beat_marks};
use crate::read::num;
use anyhow::{Result, anyhow, bail};
use mk_base::bonemap;
use mk_base::pyjson::{Repr, sorted};
use mk_base::xf::Quaternion;
use mk_build::perform::tap;
use mk_ctx::keys::{How, key_bone_quats};
use mk_ctx::rig::{palm_normal, rest_rot, world_head};
use mk_ctx::{Ctx, Member, Side, Table};
use serde_json::{Value, json};

/// The order a tap ripples in.
const FINGERS: [&str; 4] = ["little", "ring", "middle", "index"];
/// The share of the lift the middle joint takes.
const MID: f64 = 0.35;

pub fn drum(ctx: &mut Ctx, m: &Member, spec: &Value, clock: &Clock) -> Result<Table> {
    let at = format!("perform.{}.drum", m.name);
    let d = spec.as_object().ok_or_else(|| anyhow!("{at}: expected a table"))?;
    let side = d.get("hand").map_or(Some(Side::R), |h| h.as_str().and_then(Side::read));
    let side = side.ok_or_else(|| anyhow!("{at}: hand = \"L\" or \"R\", not {}", d["hand"].repr()))?;
    let mut fingers = FINGERS.to_vec();
    if let Some(f) = d.get("fingers").and_then(Value::as_array) {
        let told: Vec<&str> = f.iter().filter_map(Value::as_str).collect();
        let mut bad: Vec<&str> = told.iter().copied().filter(|f| !FINGERS.contains(f)).collect();
        bad.dedup();
        if !bad.is_empty() {
            bail!("{at}: fingers {}: unknown (have {})", sorted(bad), FINGERS.to_vec().repr());
        }
        fingers.retain(|f| told.contains(f));
    }
    let (beats, accent) = beat_marks(ctx, d, &at, 1.6)?;
    let (lo, hi) = (num(d, "from", clock.ts[0])?, num(d, "to", clock.ts[clock.len() - 1])?);
    let keep: Vec<usize> = (0..beats.len()).filter(|&i| lo <= beats[i] && beats[i] <= hi).collect();
    if keep.is_empty() {
        let shown = mk_base::pyjson::float;
        ctx.warn(format_args!("{at}: no beat between {} and {} s: nothing is drummed", shown(lo), shown(hi)));
        return Ok(Table::new());
    }
    let beats: Vec<f64> = keep.iter().map(|&i| beats[i]).collect();
    let accent: Option<Vec<f64>> = accent.map(|a| keep.iter().map(|&i| a[i]).collect());
    let (lift, deg, roll) = (num(d, "lift", 0.16)?, num(d, "deg", 25.0)?, num(d, "roll", 0.02)?);
    let first = beats[0] - (lift + roll * (fingers.len() as f64 - 1.0)) - 0.05;
    let last = hi.max(beats[beats.len() - 1]) + 0.05;
    let on: Vec<usize> = (0..clock.len()).filter(|&i| first <= clock.ts[i] && clock.ts[i] <= last).collect();
    let (frames, ts): (Vec<f64>, Vec<f64>) = on.iter().map(|&i| (clock.frames[i], clock.ts[i])).unzip();
    let palm = palm_normal(&mut ctx.sc, m, side)?;
    for (k, finger) in fingers.iter().enumerate() {
        let joints = bonemap::FINGERS.iter().find(|f| f.0 == *finger).map_or(&[][..], |f| &f.1[..]);
        let bones: Vec<String> = joints.iter().take(3).filter_map(|j| m.bones.get(&side.of(j)).map(str::to_owned)).collect();
        if bones.len() < 2 {
            continue;
        }
        let along = world_head(&mut ctx.sc, m.arm, &bones[1])? - world_head(&mut ctx.sc, m.arm, &bones[0])?;
        let axis = along.normalized().cross(palm).normalized();
        let early = roll * (fingers.len() - 1 - k) as f64;
        let lands: Vec<f64> = beats.iter().map(|b| b - early).collect();
        let up = tap(&ts, &lands, lift, accent.as_deref());
        for (b, share) in bones.iter().zip([1.0, MID]) {
            let own = rest_rot(&mut ctx.sc, m.arm, b)?;
            let back = own.inverted().ok_or_else(|| anyhow!("{at}: bone {} is flat", b.repr()))?;
            let path = format!("pose.bones[\"{b}\"].rotation_quaternion");
            let pose = ctx.sc.object(m.arm).pose.as_ref().and_then(|p| p.bones.iter().find(|p| p.name == *b));
            let still = pose.ok_or_else(|| anyhow!("{at}: no bone {}", b.repr()))?.rotation_quaternion;
            let held = super::swing::keyed(&mut ctx.sc, m.arm, &path, &frames, still)?;
            let q: Vec<Quaternion> = held
                .into_iter()
                .zip(&up)
                .map(|(q, e)| {
                    let turn = Quaternion::from_axis_angle(axis, -(deg * share * e).to_radians());
                    (back * turn.to_matrix() * own).to_quaternion() * Quaternion::from(q).normalized()
                })
                .collect();
            key_bone_quats(&mut ctx.sc, m.arm, b, &frames, &q, How::LINEAR.merged())?;
        }
    }
    let span = [frames[0] as i64, frames[frames.len() - 1] as i64];
    let told = json!({"hand": side.letter(), "fingers": fingers, "taps": beats.len(), "deg": deg, "frames": span});
    let Value::Object(told) = told else { unreachable!() };
    Ok(told)
}
