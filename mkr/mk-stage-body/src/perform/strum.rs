//! strum: the pick or plucking hand of a guitar-like prop plays it (docs/design.md: Perform, Strum; the maths is
//! [`mk_build::strum`]). With a pick the hand's IK goal is keyed so that the pick's tip strokes across the strings, part of
//! the way made by turning the hand; with the fingers the hand goes between the stations the pose stage solved.

use super::clock::Clock;
use super::strings;
use super::swing::{carrier, keyed};
use crate::read::{floats, given, num, point};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, Style, dumps, g};
use mk_base::xf::{Matrix3, Matrix4, Quaternion, Vector3};
use mk_build::fretting::Neck;
use mk_build::perform::beat_pulse;
use mk_build::strum::{self as sm, Params, Pluck, Pose, Stroke, Technique};
use mk_ctx::keys::{How, continuous, key_bone_quats, key_vec};
use mk_ctx::rig::bone;
use mk_ctx::{Ctx, Member, Side, Table};
use mk_scene::{ObjectId, Request, Sample, Scene, Then};
use serde_json::{Value, json};

/// A windmill's arm straightens this share of the way (to 0.97 of its length) as it goes over the top.
const REACH: f64 = 0.7;
/// ... and its elbow is this share of the turn behind the hand there (a flung arm's elbow follows).
const ELBOW: f64 = 0.06;

/// The strum point of a card: the middle of the strings where they are struck, along them, across them, out of the face.
#[derive(Clone, Copy)]
pub struct Zone {
    pub centre: DVec3,
    pub along: DVec3,
    pub across: DVec3,
    pub normal: DVec3,
}

impl Zone {
    fn read(entry: &Table) -> Result<Zone> {
        let at = |k: &str| point(entry.get(k).ok_or_else(|| anyhow!("the strum point has no `{k}`"))?);
        let unit = |k: &str| at(k).map(|v| v / v.length());
        Ok(Zone { centre: at("center")?, along: unit("along")?, across: unit("across")?, normal: unit("normal")? })
    }
}

/// A hand's strokes on a prop.
pub struct Playing<'a> {
    pub m: &'a Member,
    pub side: Side,
    pub prop: &'a str,
    pub root: ObjectId,
    /// The first table of this hand, whose numbers the path goes by.
    pub first: &'a Table,
    pub keep: Params,
    /// Half the strings' width at the strum point.
    pub sigma: f64,
    pub zone: Zone,
    pub neck: Option<&'a (Table, Neck)>,
    pub at: &'a str,
}

/// {side: its numbers}.
pub fn strum(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock) -> Result<Table> {
    let name = &m.name;
    let specs = crate::read::tables(spec, "strum");
    let mut out = Table::new();
    let mut sides: Vec<(Side, Vec<Table>)> = Vec::new();
    for s in specs {
        let hand = s.get("hand").map_or(Some(Side::R), |h| h.as_str().and_then(Side::read));
        let hand = hand.ok_or_else(|| anyhow!("perform.{name}.strum: hand = \"L\" or \"R\", not {}", s["hand"].repr()))?;
        match sides.iter_mut().find(|e| e.0 == hand) {
            Some(e) => e.1.push(s.clone()),
            None => sides.push((hand, vec![s.clone()])),
        }
    }
    for (side, mut entries) in sides {
        let letter = side.letter();
        let at = format!("perform.{name}.strum ({letter})");
        let Some(ik) = m.ik[side] else {
            bail!("{at}: the pick hand needs `[pose.{name}.hands.{letter}] grip = \"<prop>:strum\"` (no arm IK on that side)");
        };
        let wanted = entries[0].get("prop").and_then(Value::as_str).unwrap_or("");
        let Some(prop) = ctx.props.get(wanted) else {
            bail!("{at}: give `prop` = the name of the guitar the hand grips (props: {})", ctx.props.sorted());
        };
        if ctx.sc.parent(ik.target) != Some(prop.root) {
            bail!("{at}: the hand's goal must ride the prop {} (a grip on its strum zone does by default)", prop.name.repr());
        }
        let grip = entries[0].get("grip").and_then(Value::as_str).unwrap_or("strum");
        let entry = prop.use_point("grip", Some(grip))?.clone();
        let wrong = |e: anyhow::Error| anyhow!("{at}: {e}");
        let technique = sm::technique(&entries[0], Some(&entry)).map_err(wrong)?;
        let told = if technique == Technique::Fingers { "fingers" } else { "pick" };
        entries.iter_mut().for_each(|e| drop(e.insert("technique".into(), told.into())));
        let zone = Zone::read(&entry).map_err(wrong)?;
        let neck = prop.uses("grip").iter().find(|g| g["type"] == "neck").and_then(Value::as_object);
        let neck = neck.map(|t| Ok::<_, anyhow::Error>((t.clone(), Neck::read(t)?))).transpose().map_err(wrong)?;
        let sigma = match (entries[0].get("sigma"), &neck) {
            (Some(s), _) => crate::read::float(s)?,
            (None, Some((_, n))) => {
                // half the width of the strings at the strum centre
                let at = |s: i64| Ok::<_, anyhow::Error>(n.string_point(s, zone.centre.dot(zone.along))?.dot(zone.across));
                (at(1)? - at(n.strings.len() as i64)?).abs() / 2.0
            }
            _ => 0.0225,
        };
        let (prop_name, root) = (prop.name.clone(), prop.root);
        let timeline = ctx.timeline(&entries[0], &at)?;
        let mut picked = None;
        if entries.iter().any(sm::picking) {
            let notes = match &neck {
                Some((n, _)) => crate::pose::picked_notes(ctx, name, side, &prop_name, n, &entry, &at)?,
                None => bail!("{at}: rhythm = \"notes\" picks the other hand's notes, and {} has no neck", prop_name.repr()),
            };
            picked = Some(notes);
        }
        let mut strokes: Vec<Stroke> = Vec::new();
        for e in &entries {
            let more = sm::plan(e, technique, &timeline, Some(ctx.duration), picked.as_deref(), Some(&entries[0])).map_err(wrong)?;
            strokes.extend(more);
        }
        strokes.sort_by(|a, b| a.t.total_cmp(&b.t));
        let keep = sm::params(&entries[0], technique).map_err(wrong)?;
        if strokes.is_empty() {
            ctx.warn(format_args!("{at}: no strokes (rhythm and window select no strike time)"));
            out.insert(letter.into(), json!({"strokes": 0}));
            continue;
        }
        let picks = technique == Technique::Pick;
        let first = &entries[0];
        let hand = ctx.section("pose", name).and_then(|p| p.get("hands")?.get(letter)?.get("keys")?.as_array());
        if let Some(keys) = hand.filter(|k| picks && !k.is_empty()) {
            // the places the pick hand lets go to (pose stage)
            let window = sm::window(&mut strokes, &keep);
            if let (Some((from, to)), Some((a, b))) = (window, sm::clashes(&sm::let_go(keys)?, window).first()) {
                bail!(
                    "{at}: the hand strums from {from:.2} to {to:.2} s (its approach and retreat too) and is off the strings from \
                     {} to {} s ([pose.{name}.hands.{letter}] keys): end the strum before it lets go or bring it back first",
                    g(*a),
                    g(*b)
                );
            }
        }
        let mills = given(first, "windmill").filter(|_| picks).map(floats).transpose()?.unwrap_or_default();
        let mill_dur = num(first, "windmill_dur", 0.5)?;
        if !mills.is_empty() {
            // the strokes a windmill goes round instead of: not played
            for i in sm::windmilled(&strokes, &mills, mill_dur).1 {
                (strokes[i].ghost, strokes[i].accent) = (true, false);
            }
        }
        let playing = Playing { m, side, prop: &prop_name, root, first, keep, sigma, zone, neck: neck.as_ref(), at: &at };
        let mut told =
            if picks { pick(ctx, &playing, &mut strokes, &mills, mill_dur)? } else { pluck(ctx, &playing, &strokes)? };
        if picked.is_some() {
            let of: Vec<i64> = strokes.iter().filter_map(|s| s.string).collect();
            let mut strings = of.clone();
            strings.sort_unstable();
            strings.dedup();
            told.insert("picked".into(), json!({"strokes": of.len(), "strings": strings}));
        }
        if let Some(deg) = given(first, "kick") {
            let on: Vec<f64> = strokes.iter().filter(|s| s.accent).map(|s| s.t).collect();
            told.insert("kick".into(), neck_kick(ctx, root, zone.normal, &on, crate::read::float(deg)?, clock)?);
        }
        if let Some(rung) = strings::play(ctx, &playing, &mut strokes, clock)? {
            told.insert("strings".into(), rung); // the strings it plays ring
        }
        ctx.log(format_args!("strum {name} {letter} {}", dumps(&told, Style::PLAIN)?));
        out.insert(letter.into(), told.into());
    }
    Ok(out)
}

/// The scene's frames a hand is keyed on for clip seconds `from`..`to`: none before the settled pose.
fn span(ctx: &Ctx, (from, to): (f64, f64), more: i64) -> (Vec<f64>, Vec<f64>) {
    let first = (ctx.settled() + 1).max(ctx.frame(from).floor() as i64 - more);
    let last = ctx.end.min(ctx.frame(to).ceil() as i64 + more);
    (first..=last).map(|f| (f as f64, ctx.time(f as f64))).unzip()
}

fn about(axis: DVec3, angle: f64) -> DMat3 {
    Quaternion::from_axis_angle(axis.into(), angle).to_matrix().into()
}

/// A bone's head in a prop's frame once the pose has settled.
fn in_prop(ctx: &mut Ctx, m: &Member, root: ObjectId, bone: &str) -> Result<DVec3> {
    let mut req = Request::new();
    req.world(root).world(m.arm).bones(m.arm, &[bone], false, true, false);
    let at = ctx.settled() as f64;
    let got = ctx.sc.sample(&req, &[at], Then::Back)?;
    let back = got.matrix_world(root)?[0].inverted().ok_or_else(|| anyhow!("{}: the prop's root is flat", m.name))?;
    Ok((back * (got.matrix_world(m.arm)?[0] * Vector3::from(got.bones(m.arm)?.head[0]))).into())
}

fn degrees(v: impl Iterator<Item = f64>) -> f64 {
    py_round(v.map(f64::abs).fold(0.0, f64::max).to_degrees(), 1)
}

/// The goal's keys on some frames: places, and turns as (w, x, y, z).
struct Goals {
    at: Vec<[f64; 3]>,
    turn: Vec<[f64; 4]>,
}

/// A pick hand's goal over its strokes, keyed on every frame from the first approach to the last retreat. The tip is where the
/// path has it; a strumming hand turns in the plane of the strum as a forearm swung from the elbow and a loose wrist turn it,
/// so it is the arm that strums and not a hand sliding along a rail.
fn pick(ctx: &mut Ctx, p: &Playing, strokes: &mut [Stroke], mills: &[f64], mill_dur: f64) -> Result<Table> {
    let (m, side, keep, z) = (p.m, p.side, &p.keep, p.zone);
    let ik = m.ik[side].expect("checked");
    let window = sm::window(strokes, keep).expect("strokes");
    let (frames, ts) = span(ctx, window, 0);
    let path = sm::path(strokes, &ts, p.sigma, keep);
    let settled = [ctx.settled() as f64];
    let (still, turned) = (ctx.sc.object(ik.target).location, ctx.sc.object(ik.target).rotation_quaternion);
    let loc0 = DVec3::from_array(keyed(&mut ctx.sc, ik.target, "location", &settled, still)?[0]);
    let q0 = Quaternion::from(keyed(&mut ctx.sc, ik.target, "rotation_quaternion", &settled, turned)?[0]);
    let turn0: DMat3 = q0.to_matrix().into();
    let length = bone(&ctx.sc, m.arm, m.bones.side("wrist", side)?)?.length;
    let pivot = loc0 - turn0 * DVec3::new(0.0, length, 0.0); // the wrist's head: the goal acts on the tail
    let mut plane: Option<(DVec3, Vec<f64>)> = None;
    let mut told_turn = None;
    let (axis, share, lever) = if sm::picking(p.first) {
        // picking a line: the stroke is a turn of the hand about the wrist
        match sm::wrist_turn(pivot, z.centre, z.across) {
            Some((axis, lever)) => (axis, keep.share, lever),
            None => (z.along, 0.0, 1.0),
        }
    } else {
        // a strum: a turn about the strings' direction, where it goes sideways, and in the strum's own plane the forearm's
        // swing from the elbow and the wrist's own part, each where its lever lies across the stroke (a forearm that comes
        // down along it, a hand hanging from a wrist above the strings: the whole arm carries the stroke then)
        let (share, lever) = sm::turn_share(keep.share, pivot, z.centre, z.along, z.across);
        let elbow = match m.bones.get(&side.of("elbow")) {
            Some(b) => Some(in_prop(ctx, m, p.root, &b.to_owned())?),
            None => None,
        };
        let from_elbow = elbow.and_then(|e| Some((sm::wrist_turn(e, z.centre, z.across)?, e)));
        let from_wrist = sm::wrist_turn(pivot, z.centre, z.across).map(|t| (t, pivot));
        let (lo, hi) = sm::TURN_SIDEWAYS;
        let across = |t: &Option<((DVec3, f64), DVec3)>| {
            t.map_or(0.0, |((_, lever), joint)| {
                super::clock::smooth((lever / (z.centre - joint).length().max(1e-6) - lo) / (hi - lo))
            })
        };
        let (f_e, f_w) = (across(&from_elbow), across(&from_wrist));
        let mut told = (0.0, 0.0);
        if f_e > 0.0 || f_w > 0.0 {
            let lever = |f: f64, t: &Option<((DVec3, f64), DVec3)>| if f > 0.0 { t.map_or(0.0, |t| t.0.1) } else { 0.0 };
            let k = if f_e > 0.0 { from_elbow } else { from_wrist }.expect("its share is above 0").0.0;
            let t = sm::hand_turn(strokes, &ts, p.sigma, lever(f_e, &from_elbow), lever(f_w, &from_wrist), keep);
            let way = if from_wrist.is_none_or(|w| w.0.0.dot(k) >= 0.0) { 1.0 } else { -1.0 };
            let turn = t.swing.iter().zip(&t.wrist).map(|(s, w)| (f_e * s + way * f_w * w).clamp(-0.6, 0.6)).collect();
            plane = Some((k, turn));
            if f_e > 0.0 {
                told.0 = degrees(t.swing.iter().map(|s| f_e * s));
            }
            if f_w > 0.0 {
                told.1 = degrees(t.wrist.iter().map(|w| f_w * w));
            }
        }
        told_turn = Some(told);
        (z.along, share, lever)
    };
    let mut goals = Goals { at: Vec::with_capacity(ts.len()), turn: Vec::with_capacity(ts.len()) };
    for i in 0..ts.len() {
        let mut r = about(axis, if share != 0.0 { (share * path.u[i] / lever).clamp(-0.6, 0.6) } else { 0.0 });
        if let Some((k, turn)) = &plane {
            r = about(*k, turn[i]) * r;
        }
        let tip = z.centre + path.u[i] * z.across + path.h[i] * z.normal; // where the path wants the pick's tip
        let moved = tip - (pivot + r * (z.centre - pivot));
        goals.at.push((pivot + r * (loc0 - pivot) + moved).to_array());
        goals.turn.push(Matrix3::from(r * turn0).to_quaternion().to_f64());
    }
    continuous(&mut goals.turn);
    let first = goals.turn[0].iter().zip(q0.to_f64()).fold(0.0, |s, (a, b)| s + a * b);
    if first < 0.0 {
        goals.turn.iter_mut().for_each(|q| *q = q.map(|x| -x));
    }
    let done = if mills.is_empty() { Vec::new() } else { windmill(ctx, p, &frames, &ts, &mut goals, strokes, mills, mill_dur)? };
    key_vec(&mut ctx.sc, ik.target, "location", &frames, &goals.at, How::LINEAR.merged())?;
    key_vec(&mut ctx.sc, ik.target, "rotation_quaternion", &frames, &goals.turn, How::LINEAR.merged())?;
    let down = strokes.iter().filter(|s| s.down).count();
    let widest = path.u.iter().map(|u| u.abs()).fold(0.0, f64::max);
    let Value::Object(mut out) = json!({
        "technique": "pick", "strokes": strokes.len(), "down": down, "up": strokes.len() - down,
        "ghost": strokes.iter().filter(|s| s.ghost).count(), "frames": ends(&frames), "sigma_mm": py_round(p.sigma * 1e3, 1),
        "turn_share": py_round(share, 2), "first": firsts(strokes), "max_u_mm": py_round(widest * 1e3, 1),
    }) else {
        unreachable!()
    };
    if let Some((swing, wrist)) = told_turn {
        out.insert("swing_deg".into(), swing.into());
        out.insert("wrist_deg".into(), wrist.into());
    }
    if !done.is_empty() {
        out.insert("windmills".into(), done.into());
    }
    Ok(out)
}

fn ends(frames: &[f64]) -> [i64; 2] {
    [frames[0] as i64, frames[frames.len() - 1] as i64]
}

fn firsts(strokes: &[Stroke]) -> Vec<f64> {
    strokes.iter().take(6).map(|s| py_round(s.t, 3)).collect()
}

/// Fingerstyle: the plucking hand from the stations the pose stage solved: its goal at the station of the string it plays and
/// each finger's joints in its pose (hover, cross at the stroke's time, rest), blended a frame at a time; the thumb, ring and
/// little fingers keep each station's.
fn pluck(ctx: &mut Ctx, p: &Playing, strokes: &[Stroke]) -> Result<Table> {
    let (m, side, at) = (p.m, p.side, p.at);
    let Some(pl) = m.hands[side].as_ref().and_then(|h| h.pluck.as_ref()) else {
        bail!(
            "{at}: technique \"fingers\": the pose stage solved no plucking stations for this hand (give it `[pose.<cast>.hands.{}] \
             grip = \"<prop>:strum\"`)",
            side.letter()
        );
    };
    let station = |s: i64| pl.stations.iter().find(|e| e.0 == s).map(|e| &e.1);
    let mut missing: Vec<i64> = strokes.iter().filter_map(|s| s.string).filter(|s| station(*s).is_none()).collect();
    missing.sort_unstable();
    missing.dedup();
    if !missing.is_empty() {
        bail!("{at}: strings {} have no plucking station (the pose stage planned other notes)", json!(missing).repr());
    }
    let travel = |s: i64, f: Pluck| station(s)?.travel.iter().find(|e| e.0 == f).map(|e| e.1);
    let keys = sm::pluck_keys(strokes, travel, &p.keep).map_err(|e| anyhow!("{at}: {e}"))?;
    let (frames, ts) = span(ctx, sm::pluck_window(&keys).expect("strokes"), 1);
    let place = sm::station_track(&keys.station, &ts);
    let of = |s: i64| station(s).expect("a station of a stroke");
    let ik = m.ik[side].expect("checked");
    let (mut locs, mut turns) = (Vec::with_capacity(ts.len()), Vec::with_capacity(ts.len()));
    for (a, b, w) in &place {
        let (a, b) = (&of(*a).local, &of(*b).local);
        locs.push(a.translation().lerp(b.translation(), *w as f32).to_f64());
        turns.push(a.to_quaternion().slerp(b.to_quaternion(), *w)?.to_f64());
    }
    continuous(&mut turns);
    key_vec(&mut ctx.sc, ik.target, "location", &frames, &locs, How::LINEAR.merged())?;
    key_vec(&mut ctx.sc, ik.target, "rotation_quaternion", &frames, &turns, How::LINEAR.merged())?;
    let mut tracks = [(Pluck::Index, sm::pose_track(&keys.index, &ts)), (Pluck::Middle, sm::pose_track(&keys.middle, &ts))];
    for (f, track) in &mut tracks {
        // the stroke at a steady fingertip speed through the string
        for (blend, (s0, s1, _)) in track.iter_mut().zip(&place) {
            let stroke = matches!((blend.0, blend.1), (Pose::Hover, Pose::Cross) | (Pose::Cross, Pose::Rest));
            if stroke && s0 == s1 {
                let curve = of(*s0).curves.iter().find(|c| c.0 == *f && c.1 == blend.0);
                if let Some(c) = curve.filter(|c| !c.2.is_empty()) {
                    blend.2 = sm::retime(blend.2, &c.2);
                }
            }
        }
    }
    let posed = |s: i64, f: Pluck, pose: Pose| of(s).poses.iter().find(|p| p.0 == f && p.1 == pose).map(|p| &p.2);
    let some = of(place[0].0);
    for (b, _) in some.bones.iter() {
        let track = tracks.iter().find(|(f, _)| posed(place[0].0, *f, Pose::Hover).is_some_and(|q| q.contains(b)));
        let at_station = |s: i64, i: usize| -> Result<Quaternion> {
            let none = || anyhow!("{at}: station {s} has no bone {}", b.repr());
            match track {
                None => of(s).bones.get(b).copied().ok_or_else(none),
                Some((f, track)) => {
                    let (from, to, w) = track[i];
                    let q = |pose| posed(s, *f, pose).and_then(|q| q.get(b)).copied().ok_or_else(none);
                    q(from)?.slerp(q(to)?, w)
                }
            }
        };
        let quats: Vec<Quaternion> = place
            .iter()
            .enumerate()
            .map(|(i, (s0, s1, w))| at_station(*s0, i)?.slerp(at_station(*s1, i)?, *w))
            .collect::<Result<_>>()?;
        key_bone_quats(&mut ctx.sc, m.arm, b, &frames, &quats, How::LINEAR.merged())?;
    }
    let by = |f: Pluck| strokes.iter().filter(|s| s.finger == Some(f)).count();
    let mut stations: Vec<i64> = pl.stations.iter().map(|s| s.0).collect();
    stations.sort_unstable();
    let Value::Object(out) = json!({
        "technique": "fingers", "strokes": strokes.len(),
        "fingers": {"index": by(Pluck::Index), "middle": by(Pluck::Middle)},
        "stations": stations, "frames": ends(&frames), "first": firsts(strokes),
    }) else {
        unreachable!()
    };
    Ok(out)
}

fn bone_at(got: &Sample, arm: ObjectId, name: &str) -> Result<(Vector3, Vector3)> {
    let b = got.bones(arm)?;
    let k = b.index(name)?;
    Ok((b.head[k].into(), b.tail[k].into()))
}

/// |tail - head| as Blender gives a pose bone's length: 32-bit, each square rounded.
fn length((head, tail): (Vector3, Vector3)) -> f64 {
    let d = tail - head;
    f64::from(((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt())
}

/// Windmills: over the seconds before a down stroke (the one nearest each time) the pick hand swings a full circle. Its goal
/// (as at that strike) turns once about an axis through the shoulder along the guitar's face normal, reaching out over the top
/// and coming down onto the strings at the strike, which then plays as planned; the arm IK follows, and the elbow's pole goes
/// round with the goal, so the whole arm turns from the shoulder and the hand keeps its turn on the forearm. The circle eases
/// in from wherever the strumming has the hand.
#[allow(clippy::too_many_arguments)]
fn windmill(
    ctx: &mut Ctx,
    p: &Playing,
    frames: &[f64],
    ts: &[f64],
    goals: &mut Goals,
    strokes: &[Stroke],
    times: &[f64],
    dur: f64,
) -> Result<Vec<Value>> {
    let (m, side, at) = (p.m, p.side, p.at);
    let ik = m.ik[side].expect("checked");
    let stood = ctx.sc.frame_current();
    let axis = Vector3::from(p.zone.normal).normalized();
    let flat = || anyhow!("{at}: a windmill needs matrices with an inverse");
    let inverse = |x: Matrix4| x.inverted().ok_or_else(flat);
    let mut done = Vec::with_capacity(times.len());
    let mut poles: std::collections::BTreeMap<usize, [f64; 3]> = Default::default();
    for &tw in times {
        let downs = strokes.iter().filter(|s| s.down && (s.t - tw).abs() <= 0.12);
        let near = downs.reduce(|a, b| if (b.t - tw).abs() < (a.t - tw).abs() { b } else { a });
        let Some(strike) = near.map(|s| s.t) else {
            bail!("{at}: windmill {}: no down stroke within 0.12 s of it (the strike it comes down on)", mk_base::pyjson::float(tw));
        };
        let j = (0..ts.len()).fold(0, |k, i| if (ts[i] - strike).abs() < (ts[k] - strike).abs() { i } else { k });
        let (p_s, q_s) = (DVec3::from_array(goals.at[j]), Quaternion::from(goals.turn[j]));
        let mut names = Vec::with_capacity(4);
        for b in ["arm", "elbow", "wrist"] {
            names.push(m.bones.side(b, side)?);
        }
        let head = m.bones.get("head");
        names.extend(head);
        let mut req = Request::new();
        for o in [ik.target, ik.pole] {
            req.world(o).basis(o);
        }
        req.world(m.arm).world(p.root).bones(m.arm, &names, false, true, true);
        // her shoulder as she stands and leans while it goes round (the body is keyed before the strum)
        let mid = mk_base::np::rint(ctx.frame(strike - 0.5 * dur));
        let got = ctx.sc.sample(&req, &[mid], Then::At(mid as i32))?;
        let world = got.matrix_world(m.arm)?[0];
        let joints: Vec<Vector3> =
            names[..3].iter().map(|b| Ok(world * bone_at(&got, m.arm, b)?.0)).collect::<Result<_>>()?;
        let shoulder = joints[0];
        let full = (joints[1] - joints[0]).length() + (joints[2] - joints[1]).length() + length(bone_at(&got, m.arm, names[2])?);
        let (of_goal, of_pole) = (carrier(&got, ik.target, 0)?, carrier(&got, ik.pole, 0)?);
        let pole0 = Vector3::from(ctx.sc.object(ik.pole).location);
        let normal = got.matrix_world(p.root)?[0].to_3x3().normalized() * axis;
        let to_goal = inverse(of_goal)?;
        let centre = DVec3::from(to_goal * shoulder);
        let turn_in = |x: &Matrix4| x.to_3x3().normalized().inverted().ok_or_else(flat);
        let (goal_turn, pole_turn) = (turn_in(&of_goal)?, turn_in(&of_pole)?);
        let g_axis = (goal_turn * normal).normalized();
        let up = DVec3::from(goal_turn * Vector3::new(0.0, 0.0, 1.0));
        let pole_c = inverse(of_pole)? * shoulder;
        let pole_axis = (pole_turn * normal).normalized();
        let out = (REACH * (0.97 * full / (p_s - centre).length().max(1e-6) - 1.0)).max(0.0); // further out over the top
        let mut skull = None; // the middle of her head, and how near her arm comes to it
        if let Some(h) = head {
            let ends = bone_at(&got, m.arm, h)?;
            skull = Some((DVec3::from(to_goal * (world * ((ends.0 + ends.1) * 0.5f64))), 0.5 * length(ends)));
        }
        let turned = |th: f64| {
            let r = Quaternion::from_axis_angle(g_axis, th);
            let half = (0.5 * th).sin();
            (centre + (1.0 + out * half * half) * DVec3::from(r * Vector3::from(p_s - centre)), r * q_s)
        };
        let sign = if (turned(-0.25).0 - p_s).dot(up) > 0.0 { 1.0 } else { -1.0 }; // the hand comes down onto the strings
        let t0 = strike - dur;
        let mut near = f64::INFINITY;
        for k in (0..ts.len()).filter(|&k| ts[k] >= t0 && ts[k] <= ts[j]) {
            let r = ((ts[k] - t0) / dur).min(1.0);
            let th = -sign * std::f64::consts::TAU * (1.0 - r.powf(1.6)); // slow out of the strumming, fast down onto the strike
            let (to, q) = turned(th);
            let w = super::clock::smooth((r / 0.15).min(1.0));
            let now = DVec3::from_array(goals.at[k]) * (1.0 - w) + to * w;
            goals.at[k] = now.to_array();
            goals.turn[k] = Quaternion::from(goals.turn[k]).slerp(q, w)?.to_f64();
            if let Some((s, _)) = skull {
                // her arm, as the line from her shoulder to her hand
                let arm = now - centre;
                let on = ((s - centre).dot(arm) / arm.dot(arm).max(1e-12)).clamp(0.0, 1.0);
                near = near.min((centre + on * arm - s).length());
            }
            let half = (0.5 * th).sin();
            let trail = th * (1.0 + ELBOW * half * half); // the elbow a little behind the hand over the top
            let round = pole_c + Quaternion::from_axis_angle(pole_axis, trail) * (pole0 - pole_c);
            poles.insert(k, pole0.lerp(round, w as f32).to_f64());
        }
        let clear = skull.filter(|_| near.is_finite()).map(|_| py_round(near * 100.0, 1));
        if let (Some(clear), Some((_, r))) = (clear, skull)
            && near < 2.0 * r
        {
            ctx.warn(format_args!(
                "{at}: windmill {}: her arm passes {} cm from the middle of her head, across her face: the circle lies in the \
                 plane of the strings, in front of her, and on a small player or a guitar worn high that is where her head is. Look \
                 at it frame by frame, or leave it out",
                g(tw),
                g(clear)
            ));
        }
        done.push(json!({"t": py_round(strike, 3), "head_cm": clear}));
    }
    ctx.sc.goto(stood)?;
    if !poles.is_empty() {
        let (fr, at): (Vec<f64>, Vec<[f64; 3]>) = poles.into_iter().map(|(k, p)| (frames[k], p)).unzip();
        key_vec(&mut ctx.sc, ik.pole, "location", &fr, &at, How::LINEAR.merged())?;
    }
    continuous(&mut goals.turn);
    Ok(done)
}

/// Turns an object to quaternions, as it stands; its rotation.
pub fn to_quaternion(sc: &mut Scene, ob: ObjectId) -> Quaternion {
    let q = sc.rotation(ob);
    if sc[ob].rotation_mode != "QUATERNION" {
        sc.set_rotation_mode(ob, "QUATERNION");
        sc.edit(ob).rotation_quaternion = q.to_f64();
    }
    q
}

/// The guitar's neck kicks up on the accented strokes: the prop's root turns `deg` about its face normal on each, easing back.
/// The hands ride the prop, so they go with it.
fn neck_kick(ctx: &mut Ctx, root: ObjectId, normal: DVec3, times: &[f64], deg: f64, clock: &Clock) -> Result<Value> {
    to_quaternion(&mut ctx.sc, root);
    let base = Quaternion::from(ctx.sc.object(root).rotation_quaternion);
    let axis = Vector3::from(normal).normalized();
    let turn = ctx.sc.world(root)?.to_3x3().normalized();
    let sign = if mk_build::marionette::threads::neck_up(&turn, axis) > 0.0 { 1.0 } else { -1.0 }; // the neck goes up
    let pulse = beat_pulse(&clock.ts, times, 0.04, 0.2, None);
    let mut q: Vec<[f64; 4]> =
        pulse.iter().map(|p| (base * Quaternion::from_axis_angle(axis, sign * deg.to_radians() * p)).to_f64()).collect();
    continuous(&mut q);
    key_vec(&mut ctx.sc, root, "rotation_quaternion", &clock.frames, &q, How::LINEAR)?;
    Ok(json!({"accents": times.len(), "deg": deg}))
}
