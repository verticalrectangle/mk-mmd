//! Metrics on a cast member's hands while its moves hold them (docs/design.md: Moves), with the rules the moves library
//! keeps: `wrist_bend`, `hand_mirror`, `mic_palm`, `hand_room`.
//!
//! The hands ride the upper body (the pose stage keys their places on it), so they are measured in its frame: the world
//! with the upper body's motion undone, in the armature's axes (x its left, y behind it, z up; a mirror image is x turned
//! over). A move holds a hand from its `t` to `t + dur`, and a hand counts while it is still at its place there: one
//! setting off early for its next move is travelling, which the rules do not cover.

use anyhow::{Result, bail};
use glam::{DMat4, DVec3};
use mk_base::np::gradient_at;
use mk_base::pyjson::{Repr, from_toml};
use mk_build::moves::{self, Hands};
use mk_build::{gags, mosh};
use mkr_solve::geom::{Rig, Shapes};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, argmax, round, sides, text};
use super::need::{Data, Need, posed_shapes, unscaled};
use super::props::TRUNK;
use super::{Compute, Run};

/// The bone the hands ride: `upper_body2` when the rig has it.
const RIDE: [&str; 2] = ["?upper_body2", "upper_body"];
/// Millimetres a frame: a hand moving less than this in the ride frame holds its place.
const STILL: f64 = 1.5;
/// How far (m) the butterfly holds the right hand in front of the left, where its wrists cross.
const CROSS: f64 = 0.05;

/// A hand of a move: when it holds it, which, the places it goes to, whether both hands mirror each other.
struct Play {
    span: [f64; 2],
    side: &'static str,
    name: String,
    places: Vec<String>,
    both: bool,
}

/// The cast member's moves, one entry a hand.
fn plays(ctx: &Context, args: &Table) -> Result<Vec<Play>> {
    let p = ctx.need("hand metrics read the cast member's [[move.<cast>]]: run them in a project")?;
    let member = ctx.member(args)?;
    let who = member.get("name").and_then(toml::Value::as_str).unwrap_or("");
    let entries: Vec<Table> = p.data.get("move").and_then(|m| m.get(who)).and_then(toml::Value::as_array)
        .into_iter().flatten().filter_map(|e| from_toml(e).as_object().cloned()).collect();
    let name = |e: &Table| text(e, "name").unwrap_or("").to_owned();
    // A hand that rests at the mic stays there through a two-hand move, unless the move raises it.
    let mut mic = [false; 2];
    for e in entries.iter().filter(|e| name(e) == "rest") {
        match text(e, "hand") {
            Some("L") => mic[0] = text(e, "place") == Some("mic"),
            Some("R") => mic[1] = text(e, "place") == Some("mic"),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for e in &entries {
        let name = name(e);
        let Some(m) = moves::find(&name).filter(|_| name != "rest") else { continue };
        let Some(t) = e.get("t").and_then(Value::as_f64) else { bail!("'t'") };
        let span = [t, t + e.get("dur").and_then(Value::as_f64).unwrap_or(1.0)];
        let mut put = |right: bool, places: Vec<String>, both: bool| {
            out.push(Play { span, side: if right { "R" } else { "L" }, name: name.clone(), places, both });
        };
        let places: Vec<String> = match &m.hand {
            Hands::Gag => {
                gags::rows(e, mic).into_iter().for_each(|(r, p, b)| put(r, p, b));
                continue;
            }
            Hands::Mosh => {
                mosh::rows(e, mic).into_iter().for_each(|(r, p, b)| put(r, p, b));
                continue;
            }
            Hands::Places(p) => p.iter().map(|p| p.0.to_owned()).collect(),
            Hands::Beats { place, off_place, .. } => {
                let mut p = vec![place.to_string(), off_place.unwrap_or(place).to_string()];
                p.sort();
                p.dedup();
                p
            }
            _ => continue,
        };
        let hands: Vec<bool> = if m.both {
            [false, true].into_iter().filter(|&r| m.mic_ok || !mic[r as usize]).collect()
        } else {
            vec![text(e, "hand") != Some("L")]
        };
        let both = hands.len() == 2;
        hands.iter().for_each(|&r| put(r, places.clone(), both));
    }
    if out.is_empty() {
        bail!("{who} has no hand moves ([[move.{who}]])");
    }
    Ok(out)
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-12)
}

/// What the four metrics share: the member's armature, the hands asked for, its moves.
struct HandCheck {
    metric: &'static str,
    arm: String,
    sides: Vec<String>,
    plays: Vec<Play>,
}

/// On the check's frames, the world to the ride frame, and which move holds each hand still at its place.
struct Held {
    ride: Vec<DMat4>,
    by: Vec<(String, Vec<Option<usize>>)>,
}

impl HandCheck {
    fn new(metric: &'static str, args: &Table, ctx: &Context, need: &mut Need, bones: &[&str], keep: impl Fn(&Play) -> bool) -> Result<HandCheck> {
        let (arm, _) = ctx.cast(args)?;
        let sides = if metric == "hand_mirror" { vec!["L".to_owned(), "R".to_owned()] } else { sides(args) };
        need.bones(&arm, RIDE);
        for s in &sides {
            need.bones(&arm, ["wrist"].iter().chain(bones).map(|b| format!("{b}.{s}")));
        }
        let mut plays = plays(ctx, args)?;
        plays.retain(keep);
        Ok(HandCheck { metric, arm, sides, plays })
    }

    fn held(&self, ctx: &Context, data: &Data, frames: &[i64], rows: &[usize]) -> Result<Held> {
        let body = data.bones(&self.arm, &RIDE, rows)?;
        let ride: Vec<DMat4> = (0..frames.len()).map(|k| {
            let rigid = |m: &DMat4| {
                let (r, p) = unscaled(m);
                DMat4::from_mat3_translation(r, p)
            };
            let a = body.place(k);
            // The ride bone at rest, where the armature is on the frame.
            rigid(a).inverse() * rigid(&(*a * *body.rest(0))) * rigid(body.at(k, 0)).inverse()
        }).collect();
        let at: Vec<f64> = frames.iter().map(|&f| f as f64).collect();
        let p = ctx.need("hand metrics need a project")?;
        let mut by = Vec::with_capacity(self.sides.len());
        for s in &self.sides {
            let w = data.bones(&self.arm, &[format!("wrist.{s}")], rows)?;
            let q: Vec<DVec3> = (0..frames.len()).map(|k| ride[k].transform_point3(w.head(k, 0)) * 1000.0).collect();
            let mut still = vec![true; q.len()];
            if q.len() > 1 {
                let v: [Vec<f64>; 3] = std::array::from_fn(|c| gradient_at(&q.iter().map(|q| q[c]).collect::<Vec<_>>(), &at));
                still.iter_mut().enumerate().for_each(|(k, s)| *s = DVec3::new(v[0][k], v[1][k], v[2][k]).length() < STILL);
            }
            let held = (0..frames.len()).map(|k| {
                let t = p.time(at[k]);
                let on = |m: &Play| m.side == s && m.span[0] - 1e-6 <= t && t <= m.span[1] + 1e-6;
                if still[k] { self.plays.iter().rposition(on) } else { None }
            }).collect();
            by.push((s.clone(), held));
        }
        if by.iter().all(|h: &(String, Vec<Option<usize>>)| h.1.iter().all(Option::is_none)) {
            bail!("{}: no move holds a hand still at its place in the checked frames", self.metric);
        }
        Ok(Held { ride, by })
    }

    fn name(&self, m: usize) -> &str {
        &self.plays[m].name
    }
}

/// The places of a side's bones on a frame.
fn points(data: &Data, arm: &str, side: &str, bones: &[&str], rows: &[usize]) -> Result<Vec<Vec<DVec3>>> {
    let names: Vec<String> = bones.iter().map(|b| format!("{b}.{side}")).collect();
    let b = data.bones(arm, &names, rows)?;
    Ok((0..rows.len()).map(|k| (0..b.len()).map(|j| b.head(k, j)).collect()).collect())
}

/// The worst a hand did, and where.
struct Worst {
    value: f64,
    frame: i64,
    side: String,
    of: String,
}

fn told(w: Option<Worst>, metric: &str) -> Result<(f64, Table)> {
    let Some(w) = w else { bail!("{metric}: no move holds a hand still at its place in the checked frames") };
    let mut d = Table::new();
    d.insert("at_frame".into(), json!(w.frame));
    d.insert("side".into(), json!(w.side));
    d.insert("move".into(), json!(w.of));
    Ok((w.value, d))
}

pub fn wrist_bend<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    const BONES: [&str; 3] = ["elbow", "wrist", "middle1"];
    let h = HandCheck::new("wrist_bend", args, ctx, need, &BONES, |_| true)?;
    Ok(Box::new(move |run: &mut Run| {
        let held = h.held(ctx, run.data(), run.frames, run.rows)?;
        let mut worst: Option<Worst> = None;
        for (s, by) in &held.by {
            let p = points(run.data(), &h.arm, s, &BONES, run.rows)?;
            for (k, m) in by.iter().enumerate().filter_map(|(k, m)| Some((k, (*m)?))) {
                let [el, wr, mid] = p[k][..] else { bail!("wrist_bend: a hand without its bones") };
                let deg = unit(wr - el).dot(unit(mid - wr)).clamp(-1.0, 1.0).acos().to_degrees();
                if worst.as_ref().is_none_or(|w| deg > w.value) {
                    worst = Some(Worst { value: deg, frame: run.frames[k], side: s.clone(), of: h.name(m).to_owned() });
                }
            }
        }
        told(worst, "wrist_bend")
    }))
}

pub fn hand_mirror<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    const BONES: [&str; 3] = ["elbow", "wrist", "middle1"];
    let h = HandCheck::new("hand_mirror", args, ctx, need, &BONES, |p| p.both)?;
    Ok(Box::new(move |run: &mut Run| {
        let held = h.held(ctx, run.data(), run.frames, run.rows)?;
        let [(_, left), (_, right)] = &held.by[..] else { bail!("hand_mirror: needs both hands") };
        let (l, r) = (points(run.data(), &h.arm, "L", &BONES, run.rows)?, points(run.data(), &h.arm, "R", &BONES, run.rows)?);
        let over = DVec3::new(-1.0, 1.0, 1.0);
        let mut each: Vec<(f64, f64, usize, usize)> = Vec::new(); // mm, degrees, frame, move
        for k in 0..run.frames.len() {
            let (Some(m), Some(_)) = (left[k], right[k]) else { continue };
            let at = |p: DVec3| held.ride[k].transform_point3(p);
            let (wl, ml, wr, mr) = (at(l[k][1]), at(l[k][2]), at(r[k][1]), at(r[k][2]));
            let cross = DVec3::Y * if h.name(m) == "butterfly" { CROSS } else { 0.0 };
            let mm = (wl - wr * over - cross).length().max((ml - mr * over - cross).length()) * 1000.0;
            let deg = unit(ml - wl).dot(unit((mr - wr) * over)).clamp(-1.0, 1.0).acos().to_degrees();
            each.push((mm, deg, k, m));
        }
        if each.is_empty() {
            bail!("hand_mirror: no two-hand move holds both hands at their places in the checked frames");
        }
        let (mm, deg, k, m) = each[argmax(each.iter().map(|e| e.0))];
        let mut d = Table::new();
        d.insert("at_frame".into(), json!(run.frames[k]));
        d.insert("move".into(), json!(h.name(m)));
        d.insert("deg".into(), round(deg, 2));
        d.insert("deg_max".into(), round(each.iter().map(|e| e.1).fold(f64::NEG_INFINITY, f64::max), 2));
        d.insert("frames".into(), json!(each.len()));
        Ok((mm, d))
    }))
}

pub fn mic_palm<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    const BONES: [&str; 4] = ["wrist", "middle1", "index1", "little1"];
    let h = HandCheck::new("mic_palm", args, ctx, need, &BONES, |p| p.places.iter().any(|p| moves::aims(p)))?;
    Ok(Box::new(move |run: &mut Run| {
        let held = h.held(ctx, run.data(), run.frames, run.rows)?;
        let mut worst: Option<Worst> = None;
        for (s, by) in &held.by {
            // The palm lies on this side of the fingers crossed with the index to the little knuckle, and toward the body on
            // that side of x.
            let (palm, inward) = if s == "L" { (-1.0, 1.0) } else { (1.0, -1.0) };
            let p = points(run.data(), &h.arm, s, &BONES, run.rows)?;
            for (k, m) in by.iter().enumerate().filter_map(|(k, m)| Some((k, (*m)?))) {
                let [wr, mid, ind, lit] = p[k][..] else { bail!("mic_palm: a hand without its bones") };
                let [wr, mid, ind, lit] = [wr, mid, ind, lit].map(|p| held.ride[k].transform_point3(p));
                let n = palm * unit(unit(mid - wr).cross(unit(lit - ind)));
                let share = -inward * n.x;
                if worst.as_ref().is_none_or(|w| share < w.value) {
                    worst = Some(Worst { value: share, frame: run.frames[k], side: s.clone(), of: h.name(m).to_owned() });
                }
            }
        }
        told(worst, "mic_palm")
    }))
}

/// A model's collision bodies on some of its bones.
pub fn bodies_on(rig: &super::context::RigFile, arm: &str, bones: &[&str]) -> (Shapes, Vec<String>) {
    let wanted: Vec<String> = bones.iter().map(|b| rig.bone(b).to_owned()).filter(|b| rig.rig.bones.contains_key(b)).collect();
    let own = |r: &Rig| r.bodies.iter().map(|b| {
        let on = b.bone.as_ref().is_some_and(|b| wanted.contains(b));
        if on { b.clone() } else { Default::default() }
    }).collect::<Vec<_>>();
    let mut shapes = Shapes::default();
    shapes.add_model(&own(&rig.rig), arm, &Default::default());
    shapes.finish();
    (shapes, wanted)
}

pub fn hand_room<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    const BONES: [&str; 7] = ["wrist", "?index1", "?middle1", "?little1", "?index3", "?middle3", "?little3"];
    // `?wrist` and the like carry their mark before the name, whatever the side after it.
    let h = HandCheck::new("hand_room", args, ctx, need, &BONES, |p| !p.places.iter().any(|p| moves::touches(p)))?;
    let (_, rig) = ctx.cast(args)?;
    let Some(rig) = rig else { bail!("hand_room: needs the model's rig.json (cast with rig/asset)") };
    let (shapes, wanted) = bodies_on(&rig, &h.arm, &TRUNK);
    if shapes.items.is_empty() {
        bail!("hand_room: the model has no collision bodies on {}", wanted.repr());
    }
    need.bones(&h.arm, shapes.sources.iter().map(|s| s.2.as_str()));
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let held = h.held(ctx, data, run.frames, run.rows)?;
        let riders = data.riders(&shapes.sources, run.rows)?;
        let hands: Vec<Vec<Vec<DVec3>>> = held.by.iter().map(|(s, _)| points(data, &h.arm, s, &BONES, run.rows)).collect::<Result<_>>()?;
        let each: Vec<Option<(f64, usize, usize)>> = (0..run.frames.len()).into_par_iter().map(|k| {
            let on: Vec<usize> = (0..held.by.len()).filter(|&i| held.by[i].1[k].is_some()).collect();
            if on.is_empty() {
                return None;
            }
            let world = posed_shapes(&shapes, &riders, k, run.rows[k]);
            let mut best = (f64::NEG_INFINITY, 0, 0);
            for i in on {
                for p in &hands[i][k] {
                    for (j, s) in world.iter().enumerate() {
                        let d = s.depth(p.to_array(), 0.0).0;
                        if d > best.0 {
                            best = (d, i, j);
                        }
                    }
                }
            }
            Some(best)
        }).collect();
        let k = argmax(each.iter().map(|e| e.map_or(f64::NEG_INFINITY, |e| e.0)));
        let Some((deep, i, j)) = each[k] else { bail!("hand_room: no move holds a hand still at its place in the checked frames") };
        let (s, by) = &held.by[i];
        let (_, mut d) = told(Some(Worst { value: 0.0, frame: run.frames[k], side: s.clone(), of: h.name(by[k].expect("held there")).to_owned() }), "")?;
        let body = shapes.labels[j].model.and_then(|m| rig.rig.bodies[m].bone.as_deref()).unwrap_or("?");
        d.insert("nearest".into(), json!(format!("body:{body}")));
        Ok((-deep * 1000.0, d))
    }))
}
