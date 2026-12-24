//! `joint_limits` and `arm_sweep`: the angles of a pose against what a body does.

use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::pyjson::Repr;
use mk_build::pose_math::armtwist as at;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, argmax, round, sides};
use super::motion::turn;
use super::need::{Bones, Need, unscaled};
use super::{Compute, Run};

/// The range of each joint, degrees.
const LIMITS: [(&str, (f64, f64)); 11] = [
    ("elbow_fold", (0.0, 170.0)),
    ("elbow_back", (0.0, 20.0)),
    ("knee_bend", (-8.0, 165.0)),
    ("knee_side", (-20.0, 20.0)),
    ("wrist", (0.0, 110.0)),
    ("neck_swing", (0.0, 75.0)),
    ("neck_twist", (0.0, 85.0)),
    ("spine_swing", (0.0, 75.0)),
    ("spine_twist", (0.0, 60.0)),
    ("forearm_twist", at::FOREARM),
    ("arm_twist", at::UPPER),
];

fn between(a: DVec3, b: DVec3) -> f64 {
    (a.dot(b) / (a.length() * b.length() + 1e-12)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// The bend of segment `s` from `t` toward the direction `b`, and how far it goes sideways (degrees).
fn signed(t: DVec3, s: DVec3, b: DVec3) -> (f64, f64) {
    let (t, s) = (t.normalize(), s.normalize());
    let bp = b - b.dot(t) * t;
    let bp = bp / bp.length().max(1e-9);
    let bend = s.dot(bp).atan2(s.dot(t)).to_degrees();
    (bend, s.dot(t.cross(bp)).clamp(-1.0, 1.0).asin().to_degrees())
}

/// How far a rotation carries an axis from itself, and how far it turns about it (degrees).
fn swing_twist(r: &DMat3, axis: DVec3) -> (f64, f64) {
    let q = glam::DQuat::from_mat3(r);
    let tw = 2.0 * q.xyz().dot(axis).abs().atan2(q.w.abs()).to_degrees();
    let tw = if tw > 180.0 { 360.0 - tw } else { tw };
    ((*r * axis).dot(axis).clamp(-1.0, 1.0).acos().to_degrees(), tw)
}

/// The runs of consecutive checked frames over a limit, the ten worst in order: first, last, worst frame, degrees over.
fn spans(over: &[f64], frames: &[i64]) -> Value {
    let mut out: Vec<(i64, i64, i64, f64)> = Vec::new();
    let mut k = 0;
    while k < over.len() {
        if over[k] <= 0.0 {
            k += 1;
            continue;
        }
        let start = k;
        while k < over.len() && over[k] > 0.0 {
            k += 1;
        }
        let j = start + argmax(over[start..k].iter().copied());
        out.push((frames[start], frames[k - 1], frames[j], mk_base::np::py_round(over[j], 1)));
    }
    out.sort_by(|a, b| b.3.total_cmp(&a.3));
    out.truncate(10);
    out.sort_by_key(|s| (s.0, s.1));
    json!(out)
}

/// A bone on a frame: its turn, its head, and its turn at rest.
struct Joint<'a>(Bones<'a>);

impl Joint<'_> {
    fn head(&self, k: usize) -> DVec3 {
        self.0.head(k, 0)
    }
    fn turn(&self, k: usize) -> DMat3 {
        unscaled(self.0.at(k, 0)).0
    }
    fn rest(&self) -> DMat3 {
        unscaled(self.0.rest(0)).0
    }
    fn rest_head(&self) -> DVec3 {
        self.0.rest(0).w_axis.truncate()
    }
}

struct Series {
    name: String,
    values: Vec<f64>,
    /// How much wider the upper bound is on each frame, and the arm's elevation it comes from.
    widen: Option<Vec<(f64, f64)>>,
}

pub fn joint_limits<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let sides = sides(args);
    need.bones(&arm, ["lower_body", "upper_body", "?upper_body2", "neck", "head"]);
    for s in &sides {
        need.bones(&arm, ["arm", "?arm_twist", "elbow", "wrist", "?middle1", "leg", "knee", "ankle"].map(|b| format!("{b}.{s}")));
    }
    let mut limits: Vec<(String, Value)> = LIMITS.iter().map(|(n, l)| (n.to_string(), json!([l.0, l.1]))).collect();
    for (k, v) in args.get("limits").and_then(Value::as_object).into_iter().flatten() {
        match limits.iter_mut().find(|l| l.0 == *k) {
            Some(l) => l.1 = v.clone(),
            None => limits.push((k.clone(), v.clone())),
        }
    }
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let n = run.frames.len();
        if n == 0 {
            bail!("joint_limits: no frames");
        }
        let get = |name: &str| data.bones(&arm, &[name], run.rows).map(Joint);
        let chest = get(if data.has(&arm, "?upper_body2")? { "upper_body2" } else { "upper_body" })?;
        let place: Vec<DMat3> = (0..n).map(|k| turn(chest.0.place(k))).collect();
        let back: Vec<DMat3> = place.iter().map(DMat3::inverse).collect();
        // The world rotation of a bone since rest.
        let since = |j: &Joint, k: usize| j.turn(k) * j.rest().transpose() * back[k];
        let front = |k: usize| place[k] * DVec3::NEG_Y;
        let each = |f: &(dyn Fn(usize) -> f64 + Sync)| -> Vec<f64> { (0..n).into_par_iter().map(f).collect() };
        let mut series: Vec<Series> = Vec::new();
        let mut put = |name: String, values: Vec<f64>| series.push(Series { name, values, widen: None });
        let mut widened = Vec::new();
        for s in &sides {
            let right = s == "R";
            let bone = |b: &str| get(&format!("{b}.{s}"));
            let (sh, el, wr) = (bone("arm")?, bone("elbow")?, bone("wrist")?);
            let hinge = if data.has(&arm, &format!("?arm_twist.{s}"))? { bone("arm_twist")? } else { bone("arm")? };
            let upper = |k: usize| el.head(k) - sh.head(k);
            let fore = |k: usize| wr.head(k) - el.head(k);
            put(format!("elbow_fold.{s}"), each(&|k| between(upper(k), fore(k))));
            // Bent backward only where the bend is clearly in the plane of the upper arm's front: MMD motions put the upper
            // arm's turn into the elbow (a ball joint there), so bends out of that plane are normal.
            put(format!("elbow_back.{s}"), each(&|k| {
                let (bend, side) = signed(upper(k), fore(k), since(&hinge, k) * front(k));
                if side.abs() < 30.0 && bend < 0.0 && bend > -90.0 { -bend } else { 0.0 }
            }));
            if data.has(&arm, &format!("?middle1.{s}"))? {
                let mid = bone("middle1")?;
                put(format!("wrist.{s}"), each(&|k| between(fore(k), mid.head(k) - wr.head(k))));
            }
            // How far the arm turns about itself: the hand about the forearm against the elbow, the upper arm's distal bone
            // about its length against the chest, each against the rest pose.
            let unit = |v: DVec3| v / v.length().max(1e-12);
            let (along_fore, along_upper) = (unit(wr.rest_head() - el.rest_head()), unit(el.rest_head() - sh.rest_head()));
            let twist = |a: &Joint, b: &Joint, axis: DVec3, k: usize| at::relative_twist((&a.turn(k), &b.turn(k)), (&a.rest(), &b.rest()), axis, right);
            put(format!("forearm_twist.{s}"), each(&|k| twist(&el, &wr, along_fore, k)));
            put(format!("arm_twist.{s}"), each(&|k| twist(&chest, &hinge, along_upper, k)));
            let since_rest = chest.rest().transpose() * at::DOWN;
            widened.push((format!("arm_twist.{s}"), (0..n).map(|k| {
                let e = at::elevation(upper(k), chest.turn(k) * since_rest);
                (at::upper_limits(e).1 - at::UPPER.1, e)
            }).collect::<Vec<_>>()));
            let (hip, knee, ankle) = (bone("leg")?, bone("knee")?, bone("ankle")?);
            let shin = |k: usize| signed(knee.head(k) - hip.head(k), ankle.head(k) - knee.head(k), since(&hip, k) * -front(k));
            put(format!("knee_bend.{s}"), each(&|k| shin(k).0));
            put(format!("knee_side.{s}"), each(&|k| shin(k).1));
        }
        let (head, low, spine) = (get("head")?, get("lower_body")?, get("upper_body")?);
        let rel = |a: &Joint, b: &Joint, k: usize| swing_twist(&(since(a, k).transpose() * since(b, k)), place[k] * DVec3::Z);
        put("neck_swing".into(), each(&|k| rel(&chest, &head, k).0));
        put("neck_twist".into(), each(&|k| rel(&chest, &head, k).1));
        put("spine_swing".into(), each(&|k| rel(&low, &spine, k).0));
        put("spine_twist".into(), each(&|k| rel(&low, &spine, k).1));
        for (name, w) in widened {
            series.iter_mut().filter(|s| s.name == name).for_each(|s| s.widen = Some(w.clone()));
        }

        let (mut worst, mut at_what) = (0.0, None);
        let mut detail = Table::new();
        for s in &series {
            let joint = s.name.split('.').next().unwrap_or("");
            let l = &limits.iter().find(|l| l.0 == joint).expect("every series has its limits").1;
            let (Some(lo), Some(hi)) = (l[0].as_f64(), l[1].as_f64()) else {
                return Err(anyhow!("joint_limits: limits {joint} = {}: [least, most] degrees", l.repr()));
            };
            let over: Vec<f64> = s.values.iter().enumerate().map(|(k, v)| {
                let top = hi + s.widen.as_ref().map_or(0.0, |w| w[k].0);
                (v - top).max(0.0) + (lo - v).max(0.0)
            }).collect();
            let least = s.values.iter().copied().fold(f64::INFINITY, f64::min);
            let most = s.values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut e = Table::new();
            e.insert("min".into(), round(least, 1));
            e.insert("max".into(), round(most, 1));
            e.insert("limits".into(), l.clone());
            let k = argmax(over.iter().copied());
            if over[k] > 0.0 {
                e.insert("over_deg".into(), round(over[k], 1));
                let first: Vec<i64> = over.iter().zip(run.frames).filter(|(o, _)| **o > 0.0).map(|(_, &f)| f).take(10).collect();
                e.insert("frames".into(), json!(first));
                e.insert("at_frame".into(), json!(run.frames[k]));
                e.insert("spans".into(), spans(&over, run.frames));
                if let Some(w) = &s.widen {
                    e.insert("elevation_deg".into(), round(w[k].1, 1));
                }
                if over[k] > worst {
                    worst = over[k];
                    at_what = Some((s.name.clone(), run.frames[k]));
                }
            }
            detail.insert(s.name.clone(), Value::Object(e));
        }
        detail.insert("at_frame".into(), json!(at_what.as_ref().map(|a| a.1)));
        detail.insert("worst".into(), json!(at_what.map(|a| a.0)));
        Ok((worst, detail))
    }))
}

pub fn arm_sweep<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    need.bones(&arm, ["upper_body", "?upper_body2", "elbow.L", "wrist.L", "elbow.R", "wrist.R"]);
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let chest = Joint(data.bones(&arm, &[if data.has(&arm, "?upper_body2")? { "upper_body2" } else { "upper_body" }], run.rows)?);
        let (mut worst, mut detail) = (0.0, Table::new());
        detail.insert("at_frame".into(), Value::Null);
        for (s, out) in [("L", 1.0), ("R", -1.0)] {
            let j = data.bones(&arm, &[format!("elbow.{s}"), format!("wrist.{s}")], run.rows)?;
            let deg: Vec<f64> = (0..run.frames.len()).map(|k| {
                let left = (chest.turn(k) * chest.rest().transpose()).x_axis;
                let fore = j.head(k, 1) - j.head(k, 0);
                (out * fore.dot(left) / fore.length().max(1e-9)).clamp(-1.0, 1.0).asin().to_degrees()
            }).collect();
            let (lo, hi) = (argmax(deg.iter().map(|d| -d)), argmax(deg.iter().copied()));
            detail.insert(format!("forearm.{s}"), json!({
                "in_deg": round(deg[lo], 1), "out_deg": round(deg[hi], 1), "frames": [run.frames[lo], run.frames[hi]],
            }));
            if deg[hi] - deg[lo] > worst {
                worst = deg[hi] - deg[lo];
                detail.insert("at_frame".into(), json!(run.frames[lo]));
            }
        }
        Ok((worst, detail))
    }))
}
