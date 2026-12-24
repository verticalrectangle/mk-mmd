//! Keyed legs (`[perform.<cast>] legs`): a dancer's feet and pelvis moved by keys of her own, in her own frame, on top of
//! everything else that moves them (a spin's turned stance, a marionette's hang, a kick).
//!
//! A foot's keys are `[t, x, y, z, point, heel]`: its ankle's offset in metres from where the pose stands it (x her left, y
//! behind her, z up), the foot pointed `point` degrees of the way onto its leg's line (90: the toes carry the line from her
//! hip joint through the ankle on, [`aim`]) and its heel raised `heel` degrees about the ball of the foot. `hips` keys `[t,
//! x, y, z]` move the hips (the `center` bone) with the feet left where they are, so the knees take it; `pelvis` keys `[t,
//! roll, yaw, pitch]` turn the pelvis (the `lower_body` bone): its left side down, toward her left, tipped forward. Every
//! column is eased as a lean's keys are, held before the first key and after the last; columns left off a key are 0. Grade B.

use crate::maths::Eased;
use crate::nums::{smooth, unknown_keys};
use anyhow::{Result, anyhow, bail};
use glam::{DQuat, DVec3};
use mk_base::pyjson::Repr;
use serde_json::Value;

pub const KEYS: [&str; 4] = ["L", "R", "hips", "pelvis"];
/// m: a keyed foot whose toes are this far off the floor (or more) goes with the hips.
pub const RIDE: f64 = 0.05;
/// m: ankle to toes, so pointing a foot `point` drops its toes TOE * sin(point).
pub const TOE: f64 = 0.10;

/// Eased columns of key rows [t, v1, v2, ...] over `ts` (missing trailing values 0), each times `scale`.
fn columns<const W: usize>(ts: &[f64], rows: &Value, scale: [f64; W], at: &str) -> Result<Vec<[f64; W]>> {
    let Some(rows) = rows.as_array().filter(|r| !r.is_empty()) else { bail!("{at}: a list of keys [t, ...] is needed") };
    let mut keys = Vec::with_capacity(rows.len());
    for r in rows {
        let row = r.as_array().filter(|v| (2..=W + 1).contains(&v.len()));
        let row = row.and_then(|v| v.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>());
        keys.push(row.ok_or_else(|| anyhow!("{at}: a key is [t, ...] with 1 to {W} values, not {}", r.repr()))?);
    }
    let curves: [Eased; W] = std::array::from_fn(|c| {
        let column: Vec<[f64; 2]> = keys.iter().map(|k| [k[0], k.get(c + 1).copied().unwrap_or(0.0)]).collect();
        Eased::new(&column)
    });
    Ok(ts.iter().map(|&t| std::array::from_fn(|c| curves[c].at(t) * scale[c])).collect())
}

/// One foot's keys over time.
#[derive(Clone, Debug, Default)]
pub struct Foot {
    /// m
    pub offset: Vec<DVec3>,
    /// rad
    pub point: Vec<f64>,
    pub heel: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The left foot's and the right's.
    pub feet: [Foot; 2],
    /// m
    pub hips: Vec<DVec3>,
    /// rad: roll, yaw, pitch.
    pub pelvis: Vec<DVec3>,
}

/// The curves of a `legs` table over `ts`; what it leaves out is zeros.
pub fn plan(ts: &[f64], spec: &Value, at: &str) -> Result<Plan> {
    let Some(spec) = spec.as_object() else { bail!("{at}: a table {{L, R, hips, pelvis}} of key lists") };
    if let Some(bad) = unknown_keys(spec, &KEYS).first() {
        bail!("{at}: unknown key {} (known: {})", bad.repr(), KEYS.join(", "));
    }
    let n = ts.len();
    let rad = 1f64.to_radians();
    let foot = |side: &str| -> Result<Foot> {
        let Some(rows) = spec.get(side) else {
            return Ok(Foot { offset: vec![DVec3::ZERO; n], point: vec![0.0; n], heel: vec![0.0; n] });
        };
        let c = columns(ts, rows, [1.0, 1.0, 1.0, rad, rad], &format!("{at}.{side}"))?;
        Ok(Foot {
            offset: c.iter().map(|r| DVec3::new(r[0], r[1], r[2])).collect(),
            point: c.iter().map(|r| r[3]).collect(),
            heel: c.iter().map(|r| r[4]).collect(),
        })
    };
    let three = |key: &str, scale: f64| -> Result<Vec<DVec3>> {
        let Some(rows) = spec.get(key) else { return Ok(vec![DVec3::ZERO; n]) };
        Ok(columns(ts, rows, [scale; 3], &format!("{at}.{key}"))?.into_iter().map(DVec3::from_array).collect())
    };
    Ok(Plan { feet: [foot("L")?, foot("R")?], hips: three("hips", 1.0)?, pelvis: three("pelvis", rad)? })
}

/// The share (0..1) of the hips' move a keyed foot takes: 0 while its toes are on the floor (planted: the knee takes a
/// sinking hip), 1 once they are [`RIDE`] clear of it (a leg held out keeps its length and line as she sinks or shifts),
/// eased between. The toes' clearance is the foot's keyed height `z` plus the whole body's `lift` (in the air every foot
/// rides) less what pointing it `point` (rad) drops its toes.
pub fn ride(z: f64, point: f64, lift: f64) -> f64 {
    smooth((z + lift - TOE * point.sin()) / RIDE)
}

/// The offset a keyed foot takes from the hips' move (`side`, `behind`, `dip` down), in the share [`ride`] gives it; never so
/// far down that its toes would go under the floor (a foot stepping while she sinks comes down onto the floor, not through
/// it).
pub fn ride_move(z: f64, point: f64, lift: f64, side: f64, behind: f64, dip: f64) -> DVec3 {
    let r = ride(z, point, lift);
    let clear = (z + lift - TOE * point.sin()).max(0.0);
    DVec3::new(r * side, r * behind, -(r * dip).min(clear))
}

/// The rotation that points a foot: it turns the foot's toe direction `toe` (from the ankle to the toes) toward the line of
/// its leg `leg` (from the hip joint to the ankle) by `share` (0..1) of the angle between them, so at 1 the foot carries the
/// leg's line on, the ankle stretched (never a hook at the end of the line).
pub fn aim(toe: DVec3, leg: DVec3, share: f64) -> DQuat {
    let a = toe / toe.length();
    let b = leg / leg.length().max(1e-9);
    let axis = a.cross(b);
    let s = axis.length();
    let half = s.atan2(a.dot(b)) * share.clamp(0.0, 1.0) / 2.0;
    let axis = if s > 1e-9 { axis / s } else { DVec3::X };
    let (sin, cos) = half.sin_cos();
    let v = axis * sin;
    DQuat::from_xyzw(v.x, v.y, v.z, cos)
}
