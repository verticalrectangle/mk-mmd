//! sticks: a drummer plays a kit prop hit for hit (docs/design.md: Perform, Sticks; the maths is [`mk_build::sticks`]). Both
//! hands grip the kit's sticks, each stick is bound to its fist where the pose's grip holds it, and the hands' IK goals are
//! keyed on every frame so the tip of each stick is ON its drum's struck point at each hit, lifted before it and coming off
//! after it; the kick's hits lift and drop the foot on its pedal, and the other foot comes up with the hat's pedal while the
//! card's `open` windows hold the hat open.

use super::swing::keyed;
use crate::read::{float, floats};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::{py_round, rint};
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix3, Quaternion, Vector3};
use mk_build::sticks::fist::{Fist, held};
use mk_build::sticks::{self as st, Held};
use mk_build::stepped;
use mk_ctx::keys::{How, continuous, key_bone_locs, key_vec};
use mk_ctx::rig::attach_to_bone;
use mk_ctx::{Ctx, Member, Side, Table};
use mk_scene::{ObjectId, Request, Then};
use serde_json::{Value, json};

/// At most this many passes of [`true_tips`] (a hand short of its roll follows a move about halfway).
const PASSES: usize = 10;
/// m: a strike whose tip is this close is left as it is.
const CLOSE: f64 = 0.0005;

/// A hand with its stick.
struct Hand {
    side: Side,
    goal: ObjectId,
    stick: ObjectId,
    /// The stick's tip in its own frame.
    tip: Vector3,
    /// The goal's place on every frame, the frame each one shows, and the strikes (time, target).
    locs: Vec<DVec3>,
    step: Vec<usize>,
    strikes: Vec<(f64, String)>,
}

/// The pairs [[a, b], ...] of a table's key.
fn spans(v: Option<&Value>) -> Result<Vec<(f64, f64)>> {
    let list = v.and_then(Value::as_array).into_iter().flatten();
    list.map(|p| match floats(p)?[..] {
        [a, b] => Ok((a, b)),
        _ => bail!("{}: expected [from, to]", p.repr()),
    })
    .collect()
}

pub fn play(ctx: &mut Ctx, m: &Member, specs: &[&Table]) -> Result<Table> {
    let name = &m.name;
    let at = format!("perform.{name}.sticks");
    let wrong = |e: anyhow::Error| anyhow!("{at}: {e}");
    let Some(&first) = specs.first() else { bail!("{at}: a table {{prop, hits, from, to, ...}} or a list of them") };
    let p = st::params(first).map_err(wrong)?;
    for s in &specs[1..] {
        st::params(s).map_err(wrong)?;
    }
    let windows = st::windows(specs.iter().copied()).map_err(wrong)?;
    let source = first.get("hits").cloned().unwrap_or(Value::Null);
    let source = source.as_str().map_or(source.clone(), |s| ctx.path(s).to_string_lossy().into_owned().into());
    let hits = st::read_hits(&source, None).map_err(wrong)?;
    let wanted = first.get("prop").and_then(Value::as_str).unwrap_or("");
    let Some(prop) = ctx.props.get(wanted).cloned() else {
        bail!("{at}: give `prop` = the name of the drum kit (props: {})", ctx.props.sorted());
    };
    let kit_name = prop.name.repr();
    let hits: Vec<(f64, String)> = st::looped(&hits, first.get("loop").map(float).transpose()?)
        .into_iter()
        .map(|(t, lane)| (ctx.time(rint(ctx.frame(t))), lane)) // ON a frame
        .collect();
    let holds = spans(first.get("hold"))?;
    let plan = st::assign(&hits, &windows, p.fill);
    let word = |table: &str, key: &str, default: &str| -> String {
        first.get(table).and_then(|t| t.get(key)?.as_str()).unwrap_or(default).to_owned()
    };
    let mut targets: Vec<(&str, DVec3)> = Vec::with_capacity(4);
    for target in ["snare", "hat", "hat_open", "cymbal"] {
        let anchor = word("targets", target, target);
        let point = prop.uses("anchor").iter().find(|u| u["name"] == anchor.as_str()).and_then(|u| u.get("point"));
        match point {
            Some(v) => targets.push((target, crate::read::point(v)?)),
            None if plan.left.iter().chain(&plan.right).any(|s| s.1 == target) => {
                bail!("{at}: the kit {kit_name} has no use.anchor {} to strike ({target})", anchor.repr());
            }
            None => {}
        }
    }
    let settled = ctx.settled();
    let from = windows.iter().map(|w| w.0).fold(f64::INFINITY, f64::min) - 0.8;
    let to = windows.iter().map(|w| w.1).fold(f64::NEG_INFINITY, f64::max) + 0.8;
    let lo = (settled + 1).max(ctx.frame(from).floor() as i64);
    let hi = ctx.end.min(ctx.frame(to).ceil() as i64);
    let frames: Vec<i64> = (lo..=hi).collect();
    let fr: Vec<f64> = frames.iter().map(|f| *f as f64).collect();
    let times: Vec<f64> = fr.iter().map(|f| ctx.time(*f)).collect();
    let mut out = Table::new();
    out.insert("hits".into(), hits.len().into());
    out.insert("dropped".into(), plan.dropped.len().into());
    let ends: Vec<i64> = frames.first().into_iter().chain(frames.last()).copied().collect();
    out.insert("frames".into(), json!(ends));

    // the goals ride the kit, outside her root: the stepped stage cannot hold them, so they are keyed on her steps here
    let step = stepped_rows(ctx, name, &frames)?;
    let kit = ctx.sc.world(prop.root)?;
    let mut hands = Vec::with_capacity(2);
    for side in Side::BOTH {
        let s = side.letter();
        let Some(ik) = m.ik[side] else {
            bail!(
                "{at}: the {s} hand needs `[pose.{name}.hands.{s}]` (`at` before her, a curled hand: the stick is put through its \
                 fingers)"
            );
        };
        if ctx.sc.parent(ik.target) != Some(prop.root) {
            bail!("{at}: the {s} hand's goal must ride the kit {kit_name} (seat her on it: `sit = \"{}:seat\"`)", prop.name);
        }
        let default = st::GRIPS[side as usize];
        let grip = word("grips", s, default);
        let Some(g) = prop.uses("grip").iter().find(|u| u["name"] == grip.as_str()) else {
            bail!("{at}: the kit {kit_name} has no use.grip {} (a stick)", grip.repr());
        };
        let (Some(tip), Some(object)) = (g.get("tip"), g.get("object").and_then(Value::as_str)) else {
            bail!("{at}: the kit's grip {} needs `tip` and `object` (the stick)", grip.repr());
        };
        let Some(stick) = ctx.sc.find::<mk_scene::Object>(object) else { bail!("{at}: no stick object {}", object.repr()) };
        let own = crate::read::point(tip)? - crate::read::point(&g["center"])?;
        let axis = kit.to_3x3() * Vector3::from(own);
        let length = axis.length();
        let turn = ctx.sc.world(stick)?.to_3x3().normalized().inverted().ok_or_else(|| anyhow!("{at}: the stick is flat"))?;
        let axis = turn * axis.normalized();
        let bound = bind(ctx, m, side, stick, axis, length, prop.root, &p).map_err(wrong)?;
        let (still, turned) = (ctx.sc.object(ik.target).location, ctx.sc.object(ik.target).rotation_quaternion);
        let loc0 = keyed(&mut ctx.sc, ik.target, "location", &[settled as f64], still)?[0];
        let q0 = Quaternion::from(keyed(&mut ctx.sc, ik.target, "rotation_quaternion", &[settled as f64], turned)?[0]);
        let turn0: DMat3 = q0.to_matrix().into();
        let strikes = if side.right() { &plan.right } else { &plan.left };
        let how = Held { grip: bound.0, tip: bound.1, goal_loc: DVec3::from_array(loc0), goal_rot: turn0 };
        let find = |t: &str| targets.iter().find(|e| e.0 == t).map(|e| e.1);
        let goals = st::goal_path(&times, strikes, &holds, &windows, &how, find, &p, &plan.fills).map_err(wrong)?;
        let mut quats: Vec<[f64; 4]> = goals.iter().map(|g| Matrix3::from(g.rot).to_quaternion().to_f64()).collect();
        continuous(&mut quats);
        let stood = Matrix3::from(turn0).to_quaternion().to_f64();
        if quats.first().is_some_and(|q| q.iter().zip(stood).fold(0.0, |s, (a, b)| s + a * b) < 0.0) {
            quats.iter_mut().for_each(|q| *q = q.map(|x| -x));
        }
        let strikes: Vec<(f64, String)> = strikes.iter().map(|s| (s.0, s.1.to_string())).collect();
        if !fr.is_empty() {
            let locs: Vec<DVec3> = goals.iter().map(|g| g.loc).collect();
            let shown: Vec<[f64; 4]> = step.iter().map(|&i| quats[i]).collect();
            let hand = Hand {
                side, goal: ik.target, stick, tip: axis * length, locs, step: step.clone(), strikes: strikes.clone(),
            };
            key_places(ctx, &hand, &fr)?;
            key_vec(&mut ctx.sc, ik.target, "rotation_quaternion", &fr, &shown, How::CONSTANT.merged())?;
            hands.push(hand);
        }
        let on = times.iter().filter(|x| strikes.iter().any(|s| (*x - s.0).abs() < 0.5 / ctx.fps)).count();
        let mut struck: Vec<&str> = strikes.iter().map(|s| s.1.as_str()).collect();
        struck.sort_unstable();
        struck.dedup();
        out.insert(s.into(), json!({"strikes": strikes.len(), "targets": struck, "on_frames": on}));
    }
    for (side, miss, moved) in true_tips(ctx, prop.root, &mut hands, &fr, &times, &targets)? {
        let told = out[side.letter()].as_object_mut().expect("written above");
        told.insert("tip_miss_mm".into(), py_round(miss * 1000.0, 1).into());
        told.insert("tip_moved_mm".into(), py_round(moved * 1000.0, 1).into());
    }

    let up = ctx.sc.world(m.arm)?.to_3x3().normalized() * Vector3::new(0.0, 0.0, 1.0);
    let up = DVec3::from(up);
    let foot = if p.right_foot { Side::R } else { Side::L };
    let other = if p.right_foot { Side::L } else { Side::R };
    let pedal = |ctx: &mut Ctx, side: Side, lift: &[f64]| -> Result<Option<f64>> {
        let Some(ik) = m.bones.get(&side.of("leg_ik")).filter(|_| !fr.is_empty()) else { return Ok(None) };
        let base = DVec3::from(m.base.as_ref().and_then(|b| b.feet[side]).unwrap_or_default());
        let at: Vec<Vector3> = lift.iter().map(|h| (base + up * *h).into()).collect();
        key_bone_locs(&mut ctx.sc, m.arm, ik, &fr, &at, How::LINEAR.merged())?;
        Ok(Some(py_round(lift.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 1000.0, 1)))
    };
    if !plan.kick.is_empty() {
        let lift = st::foot_lift(&times, &plan.kick, &holds, p.kick, p.long);
        if let Some(top) = pedal(ctx, foot, &lift)? {
            out.insert("kick".into(), json!({"foot": foot.letter(), "kicks": plan.kick.len(), "lift_mm": top}));
        }
    }
    let opens = spans(prop.card.get("open"))?; // the hat's foot: up with its pedal while the hat is open
    if !opens.is_empty() && p.hat > 0.0 {
        let lift = st::hat_lift(&times, &opens, p.hat, st::HAT_EASE);
        if let Some(top) = pedal(ctx, other, &lift)? {
            out.insert("hat".into(), json!({"foot": other.letter(), "opens": opens.len(), "lift_mm": top}));
        }
    }
    Ok(out)
}

/// For each frame the row of the one whose pose it shows on the member's stepped windows.
fn stepped_rows(ctx: &Ctx, name: &str, frames: &[i64]) -> Result<Vec<usize>> {
    let mut windows = Vec::new();
    if let Some(entries) = ctx.data.get("stepped").filter(|e| crate::read::truthy(e)) {
        let cast: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
        windows = stepped::normalize(entries, &cast, ctx.fps, ctx.frame0, Some(ctx.end))?;
        windows.retain(|w| w.cast.iter().any(|c| c == name));
    }
    Ok(held(frames, &windows))
}

/// Puts a stick through the fist that holds it on the settled frame and bone-parents it to the hand; its grip and tip in the
/// kit's frame then: the stick's rest that the hand's goal path turns.
#[allow(clippy::too_many_arguments)]
fn bind(
    ctx: &mut Ctx,
    m: &Member,
    side: Side,
    stick: ObjectId,
    own: Vector3,
    length: f64,
    kit: ObjectId,
    p: &st::Params,
) -> Result<(DVec3, DVec3)> {
    let wrist = m.bones.side("wrist", side)?.to_owned();
    let mut req = Request::new();
    req.world(m.arm).world(kit).all_bones(m.arm, true, true, false);
    let frame = ctx.settled() as f64;
    let got = ctx.sc.sample(&req, &[frame], Then::Back)?; // the settled frame; the scene left where it was
    let world = got.matrix_world(m.arm)?[0];
    let bones = got.bones(m.arm)?;
    let head = |k: &str| -> Option<DVec3> {
        let b = bones.index(m.bones.get(&side.of(k))?).ok()?;
        Some((world * Vector3::from(bones.head[b])).into())
    };
    let mut fist = Fist { wrist: head("wrist").unwrap_or_default(), ..Default::default() };
    for (i, f) in ["index", "middle", "ring", "little"].into_iter().enumerate() {
        let (a, b) = (head(&format!("{f}1")), head(&format!("{f}2")));
        let Some((a, b)) = a.zip(b) else {
            if i == 0 {
                break; // no index finger: no stick
            }
            continue;
        };
        fist.knuckles.push([a, b]);
        fist.ends.extend(head(&format!("{f}3")));
    }
    let s = side.letter();
    let put = fist.hold(own.into(), length, &got.matrix_world(kit)?[0], p.inset, p.aim).map_err(|e| anyhow!("the {s} hand has {e}"))?;
    let hand = world * bones.matrix[bones.index(&wrist)?];
    let rel = hand.inverted().ok_or_else(|| anyhow!("the {s} hand is flat"))? * put.place;
    attach_to_bone(&mut ctx.sc, stick, m.arm, &wrist, &rel)?;
    Ok((put.grip, put.tip))
}

fn key_places(ctx: &mut Ctx, h: &Hand, fr: &[f64]) -> Result<()> {
    let at: Vec<[f64; 3]> = h.step.iter().map(|&i| h.locs[i].to_array()).collect();
    key_vec(&mut ctx.sc, h.goal, "location", fr, &at, How::CONSTANT.merged())
}

/// Moves each strike's step so the stick's tip is ON its head as the arm really holds it: the hand stops short of its goal's
/// roll where the forearm's twist limit holds it, and the stick is bound to the hand as it stood on the settled frame, so the
/// goal path's tip can miss by centimetres. Each pass evaluates the strike frames still missing by more than [`CLOSE`], moves
/// that step's goal by the miss (moving the goal also changes how far the hand falls short of its roll, so a miss shrinks by
/// about half a pass) and keys the goals again; a last pass measures. (side, the worst miss left, the largest move), metres.
fn true_tips(
    ctx: &mut Ctx,
    kit: ObjectId,
    hands: &mut [Hand],
    fr: &[f64],
    times: &[f64],
    targets: &[(&str, DVec3)],
) -> Result<Vec<(Side, f64, f64)>> {
    let world = ctx.sc.world(kit)?;
    let turn = world.to_3x3().inverted().ok_or_else(|| anyhow!("the kit is flat"))?;
    let first: Vec<Vec<DVec3>> = hands.iter().map(|h| h.locs.clone()).collect();
    let mut req = Request::new();
    // each hand's strikes that fall on a frame: (row, target, miss)
    let mut due: Vec<Vec<(usize, Vector3, f64)>> = Vec::with_capacity(hands.len());
    for h in hands.iter() {
        req.world(h.stick);
        let mut own = Vec::with_capacity(h.strikes.len());
        for (t, target) in &h.strikes {
            let j = (0..times.len()).fold(0, |k, i| if (times[i] - t).abs() < (times[k] - t).abs() { i } else { k });
            if (times[j] - t).abs() <= 0.5 / ctx.fps {
                let at = targets.iter().find(|e| e.0 == target).expect("a struck target").1;
                own.push((j, world * Vector3::from(at), 1.0));
            }
        }
        due.push(own);
    }
    for pass in 0..=PASSES {
        let last = pass == PASSES;
        let on: Vec<(usize, usize)> = due
            .iter()
            .enumerate()
            .flat_map(|(h, d)| d.iter().enumerate().filter(|(_, d)| last || d.2 > CLOSE).map(move |(k, _)| (h, k)))
            .collect();
        let mut moved = false;
        if !on.is_empty() {
            let frames: Vec<f64> = on.iter().map(|&(h, k)| fr[due[h][k].0]).collect();
            let got = ctx.sc.sample(&req, &frames, Then::Back)?;
            for (row, (h, k)) in on.into_iter().enumerate() {
                let hand = &mut hands[h];
                let (j, target, miss) = &mut due[h][k];
                let off = *target - got.matrix_world(hand.stick)?[row] * hand.tip;
                *miss = off.length();
                if !last && *miss > CLOSE {
                    hand.locs[hand.step[*j]] += DVec3::from(turn * off);
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
        for h in hands.iter() {
            key_places(ctx, h, fr)?;
        }
    }
    let stood = ctx.sc.frame_current();
    ctx.sc.goto(stood)?; // evaluated where it stands, with the keys made last
    let far = |a: &[DVec3], b: &[DVec3]| a.iter().zip(b).map(|(a, b)| a.distance(*b)).fold(0.0, f64::max);
    let worst = |d: &[(usize, Vector3, f64)]| d.iter().map(|d| d.2).fold(0.0, f64::max);
    Ok(hands.iter().zip(&due).zip(&first).map(|((h, d), f)| (h.side, worst(d), far(&h.locs, f))).collect())
}
