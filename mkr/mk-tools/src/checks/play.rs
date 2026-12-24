//! `string_play`: every note a cast member plays on a worn guitar-like prop, played as planned (docs/design.md: Playing a
//! worn guitar, Strings that ring). The notes are the project's own: the strum spec replayed on its timeline with the
//! fretting hand's shapes, each string a stroke lets go of a note. Per note the scene must show:
//!
//! - the note's string ringing from its fret, and in a line played one note at a time no other string starting with it;
//! - a fretted note's finger on it: its skin within `finger_mm` across the string, between the wire and the press window
//!   behind it, and touching it (`touch_mm`);
//! - the pick's tip, or a plucking fingertip's skin, crossing the string within `time_ms` and `pick_mm` of its axis;
//! - for a slurred note the fretting finger's own action instead: a pull-off's finger leaves the string sideways, a
//!   hammer-on's comes down onto it.
//!
//! The value is the number of notes that miss any of them.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_build::fretting::{self as fr, Chord, FINGERS, Mark, Neck, Place, Slur, State};
use mk_build::strings as cs;
use mk_build::strum::{self as sm, Pluck};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, argmax, number, round, text};
use super::need::{Need, Region, Skin};
use super::props::{Player, at_time, crossing, entries, pick_tips, vector};
use super::{Compute, Run};

/// How far (mm) a pull-off's skin passes across from the string, a hammer-on's lies over it as it lands, and the least it
/// falls from.
const PULL: f64 = 2.0;
const HAMMER: f64 = 3.0;
const FALL: f64 = 6.0;
/// How far from its fret's place (a share of the string) a note may ring.
const AT_FRET: f64 = 2e-3;

/// A moment of a string, for the maps: microseconds and which.
type Moment = (i64, i64);

fn moment(t: f64, string: i64) -> Moment {
    ((t * 1e6).round_ties_even() as i64, string)
}

/// The fretting hand's shape at `t`.
fn shape_at(states: &[State], t: f64) -> Option<&State> {
    let mut best: Option<&State> = None;
    for s in states.iter().filter(|s| s.t.is_none_or(|at| at - s.travel <= t)) {
        let of = |s: &State| s.t.unwrap_or(-1e9);
        if best.is_none_or(|b| of(s) > of(b)) {
            best = Some(s);
        }
    }
    best
}

/// The finger that holds a string down at a fret.
fn holding(s: &State, string: i64, fret: i64) -> Option<usize> {
    s.chord.fingers.iter().find(|p| !p.hovers() && p.string == string && s.fret + p.frets == fret).map(|p| p.finger)
}

/// When a fretting finger sounds a slurred note, and for a hammer-on the most (m) it was over the string in the 0.15 s
/// before. `skin`: its fingertip's on every frame, in the prop's frame.
fn slur_action(kind: Slur, ts: &[f64], t: f64, skin: &[Vec<DVec3>], neck: &Neck, string: i64) -> Result<(Option<f64>, Option<f64>)> {
    let g = neck.string(string)?;
    let (nut, bridge) = (g.nut, g.bridge);
    let d = (bridge - nut).normalize();
    let side = (neck.across - neck.across.dot(d) * d).normalize();
    let up = d.cross(side);
    let up = if up.dot(neck.normal) > 0.0 { up } else { -up };
    let (za, zb) = (nut.dot(neck.along), bridge.dot(neck.along));
    let near: Vec<usize> = (0..ts.len()).filter(|&k| (ts[k] - t).abs() <= 0.15).collect();
    let values: Vec<f64> = near.iter().map(|&k| {
        let off = skin[k].iter().map(|p| *p - (nut + (p.dot(neck.along) - za) / (zb - za) * (bridge - nut)));
        match kind {
            Slur::Pull => {
                // The centroid of its lowest skin, as the grip solver weighs a pad.
                let rows: Vec<(f64, f64)> = off.map(|o| (o.dot(up), o.dot(side))).collect();
                let low = rows.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
                let (sum, all) = rows.iter().fold((0.0, 0.0), |(s, a), (h, x)| {
                    let w = (-(h - low) / 0.0012).exp();
                    (s + w * x, a + w)
                });
                sum / all
            }
            Slur::Hammer => off.map(|o| (o - o.dot(d) * d).length()).fold(f64::INFINITY, f64::min) - g.radius,
        }
    }).collect();
    let tt: Vec<f64> = near.iter().map(|&k| ts[k]).collect();
    Ok(match kind {
        Slur::Pull => (crossing(&tt, |k| values[k], PULL * 1e-3, 1.0, t, 0.12), None),
        Slur::Hammer => {
            let before = values.iter().zip(&tt).filter(|(_, at)| **at < t - 1e-6).map(|(v, _)| *v).fold(f64::NEG_INFINITY, f64::max);
            (crossing(&tt, |k| values[k], HAMMER * 1e-3, -1.0, t, 0.12), Some(if before.is_finite() { before } else { 0.0 }))
        }
    })
}

/// The skin of each region in the prop's frame, a list of points a frame.
fn skins(sk: &Skin, place: &[DMat4], prop: &[DMat4], rows: &[usize]) -> HashMap<String, Vec<Vec<DVec3>>> {
    sk.regions.iter().enumerate().filter_map(|(i, name)| {
        let own: Vec<usize> = (0..sk.region.len()).filter(|&v| sk.region[v] == i as i32).collect();
        let points = |&r: &usize| {
            let m = prop[r].inverse() * place[r];
            let posed = sk.posed(r);
            own.iter().map(|&v| m.transform_point3(DVec3::from_array(posed[v].map(f64::from)))).collect()
        };
        (!own.is_empty()).then(|| (name.clone(), rows.par_iter().map(points).collect()))
    }).collect()
}

struct Limits {
    finger: f64,
    touch: f64,
    time: f64,
    pick: f64,
}

pub fn string_play<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let p = ctx.need("strum: needs a project (its [perform.<cast>] strum spec and timeline)")?;
    let who = Player::of(p, args, "string_play")?;
    let (arm, _) = ctx.cast(&Table::from_iter([("cast".to_owned(), json!(who.cast))]))?;
    let frets = who.frets();
    let pick = who.pick(args);
    need.strings(&who.prop);
    need.bones::<&str>(&arm, []);
    need.object(&who.prop);
    need.object(&pick);
    let region = |name: String, bone: String| Region { name, bones: vec![bone], stop: vec![] };
    let mut regions = Vec::new();
    if frets {
        regions.extend(FINGERS.map(|f| region(format!("fret.{f}"), format!("{f}3.{}", who.other))));
    }
    regions.extend(["index", "middle"].map(|f| region(format!("pluck.{f}"), format!("{f}3.{}", who.side))));
    let skin = need.skin_in(&arm, regions, who.spans(p));
    let lim = Limits {
        finger: number(args, "finger_mm", 3.0)?,
        touch: number(args, "touch_mm", 2.5)?,
        time: number(args, "time_ms", 8.0)?,
        pick: number(args, "pick_mm", 5.0)?,
    };
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let Some((entry, card)) = entries(data.uses(&who.prop)?, text(&who.specs[0], "grip").unwrap_or("strum")) else {
            bail!("string_play: prop {} needs use.grip entries `strum` and one of type neck", who.prop.repr());
        };
        let neck = Neck::read(card)?;
        let n = neck.strings.len();
        let ts: Vec<f64> = run.frames.iter().map(|&f| p.time(f as f64)).collect();
        if ts.len() < 4 {
            bail!("string_play: no note falls inside the checked frames");
        }
        let [amp, u0] = data.strings(&who.prop);
        let ring = |k: usize, string: usize| (amp[string][run.rows[k]], u0[string][run.rows[k]]);
        if amp.len() != n || (0..ts.len()).any(|k| (0..n).any(|j| ring(k, j).0 < 0.0)) {
            bail!("string_play: the card of {} does not name {n} string objects of the scene", who.prop.repr());
        }
        let unit = |k: &str| vector(entry, k).map(DVec3::normalize);
        let (a, c) = (unit("along")?, unit("across")?);
        let centre = vector(entry, "center")?;
        let along = centre.dot(a);
        let centres: Vec<(i64, f64)> =
            (1..=n as i64).map(|s| Ok((s, (neck.string_point(s, along)? - centre).dot(c)))).collect::<Result<_>>()?;
        let sigma = (centres[0].1 - centres[n - 1].1).abs() / 2.0;
        // The plan: strokes, the fretting hand's shapes, the strings each stroke lets go of.
        let (states, placed) = if frets {
            fr::hand_states(&who.fretting, &neck, who.lane_hits(p, "string_play")?.as_ref())
                .map_err(|e| anyhow!("string_play: the fretting hand: {e:#}"))?
        } else {
            (vec![], None)
        };
        let technique = sm::technique(&who.specs[0], Some(entry))?;
        let picking = who.picking();
        let mut strokes = who.strokes(p, technique, &neck, entry)?;
        let params = sm::params(&who.specs[0], technique)?;
        let scale = card.get("scale").and_then(Value::as_f64).unwrap_or(0.65);
        // A ringing string flickers frame to frame by this much.
        let flicker = cs::ring_params(&who.specs[0], scale).map_err(|e| anyhow!("string_play: {e:#}"))?.map_or(0.0, |r| 2.0 * r.shimmer);
        let pressed = cs::presses(&states);
        let slurs: HashMap<Moment, Slur> =
            placed.iter().flatten().filter_map(|x| Some((moment(x.t, x.string), x.slur?))).collect();
        let strummed = who.specs.iter().any(|s| !sm::picking(s));
        let sounding = cs::Sounding(&states);
        // Which stroke lets go of each string, and when its last note sounds.
        let mut owner: HashMap<Moment, usize> = HashMap::new();
        let mut last = vec![f64::NEG_INFINITY; strokes.len()];
        for i in 0..strokes.len() {
            for h in cs::hits(&mut strokes[i..=i], &centres, sigma, &params, |_, _| true)? {
                owner.insert(moment(h.t, h.string), i);
                last[i] = last[i].max(h.t);
            }
        }
        let mut hits = cs::hits(&mut strokes, &centres, sigma, &params, |s, t| !strummed || sounding.rings(s, t))?;
        if let Some(placed) = placed.as_ref().filter(|_| !slurs.is_empty()) {
            hits.extend(cs::slur_hits(placed)); // sounded by the fretting hand: no stroke
            hits.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.string.cmp(&b.string)));
        }
        let prop = data.object(&who.prop)?;
        let part = skins(data.skin(skin)?, &data.arm(&arm)?.place, prop, run.rows);
        let tip = entry.get("pick").and_then(|p| p["tip"].as_f64()).unwrap_or(0.008);
        let tips = pick_tips(prop, data.object(&pick)?, run.rows, tip);
        let press = who.fretting.get("press").and_then(Value::as_f64).unwrap_or(fr::PRESS);
        let dt = 1.0 / p.fps;
        let mut worst = [0.0f64; 4]; // finger, touch, time, pick
        let mut rows: Vec<Table> = Vec::new();
        let (mut fretted_notes, mut slurred, mut strings) = (0, 0, Vec::new());
        for h in hits.iter().filter(|h| ts[0] + dt <= h.t && h.t <= ts[ts.len() - 1] - 2.0 * dt) {
            let (t, string) = (h.t, h.string);
            let col = n - string as usize;
            let fret = cs::fretted(&pressed, string, t);
            let mut row = Table::from_iter([
                ("t".to_owned(), round(t, 3)),
                ("string".to_owned(), json!(string)),
                ("fret".to_owned(), json!(fret)),
                ("miss".to_owned(), Value::Null),
            ]);
            let mut miss: Vec<&str> = Vec::new();
            strings.push(string);
            fretted_notes += (fret != 0) as usize;
            let k = ts.partition_point(|x| *x < t + 1e-6); // the first frame after the note
            let (loud, from) = ring(k, col);
            if loud <= 0.0 {
                miss.push("silent");
            } else if (from - cs::fret_u(&neck, string, fret)?).abs() > AT_FRET {
                miss.push("wrong_fret");
            }
            // No other string starts: a still one, or one that jumps more than a ringing string flickers (one kept ringing
            // under a finger left down dies away through the next note and is not struck again). The strings of notes
            // sounded together start with it, and a strum's beside a picked line are its own.
            let own = owner.get(&moment(t, string)).copied();
            let mine = own.and_then(|i| strokes[i].strings.clone()).unwrap_or_else(|| vec![string]);
            let starts = |j: usize| ring(k, j).0 > ring(k - 1, j).0 * (1.0 + flicker) + 1e-6;
            if picking && k > 0 && own.is_none_or(|i| strokes[i].string.is_some())
                && (0..n).any(|j| !mine.contains(&((n - j) as i64)) && starts(j))
            {
                miss.push("other_string");
            }
            let (nut, bridge) = cs::axis(&neck, string)?;
            let ax = (bridge - nut).normalize();
            if fret != 0 {
                let held = shape_at(&states, t).and_then(|s| Some((s, holding(s, string, fret)?)));
                let skin = held.and_then(|(_, f)| part.get(&format!("fret.{}", FINGERS[f])));
                match (held, skin) {
                    (Some((s, finger)), Some(skin)) => {
                        let chord = Chord { name: None, fingers: vec![Place { finger, string, frets: fret - s.fret, mark: None }] };
                        let target = fr::finger_targets(&neck, &chord, s.fret, fr::PRESS)?.remove(0);
                        // Notes sounded together: judged when the last one sounds.
                        let at = own.filter(|&i| strokes[i].strings.as_ref().is_some_and(|s| !s.is_empty())).map_or(t, |i| last[i]);
                        let points = &skin[argmax(ts.iter().map(|x| -(x - at).abs()))];
                        let axis = cs::pressed_axis(&neck, string, fret, press)?;
                        let mut near = (f64::INFINITY, DVec3::ZERO, DVec3::ZERO);
                        for q in points {
                            let off = *q - axis.at(cs::u_of((nut, bridge), *q));
                            let off = off - off.dot(ax) * ax;
                            let gap = off.length() - target.radius;
                            if gap < near.0 {
                                near = (gap, off, *q);
                            }
                        }
                        let (gap, off, q) = near;
                        let s = q.dot(a);
                        let past = (target.lo - s).max(s - target.hi).max(0.0) * 1000.0;
                        let (finger_mm, touch_mm) = (py_round((off.dot(c) * 1000.0).abs().max(past), 2), py_round(gap * 1000.0, 2));
                        row.insert("finger_mm".into(), json!(finger_mm));
                        row.insert("touch_mm".into(), json!(touch_mm));
                        (worst[0], worst[1]) = (worst[0].max(finger_mm), worst[1].max(touch_mm));
                        if finger_mm > lim.finger || touch_mm > lim.touch {
                            miss.push("finger");
                        }
                    }
                    _ => miss.push("no_finger"),
                }
            }
            if let Some(&kind) = slurs.get(&moment(t, string)) {
                // The fretting finger's action, not a stroke.
                slurred += 1;
                row.insert("slur".into(), json!(kind.name()));
                let finger = shape_at(&states, t).and_then(|s| match kind {
                    Slur::Pull => s.chord.fingers.iter().find(|p| p.mark == Some(Mark::Flick) && p.string == string).map(|p| p.finger),
                    Slur::Hammer => holding(s, string, fret),
                });
                let (mut cross, mut fell) = (None, None);
                if let Some(skin) = finger.and_then(|f| part.get(&format!("fret.{}", FINGERS[f]))) {
                    (cross, fell) = slur_action(kind, &ts, t, skin, &neck, string)?;
                }
                let late = cross.map(|x| py_round((x - t) * 1000.0, 1));
                if let Some(ms) = late {
                    row.insert("time_ms".into(), json!(ms));
                    worst[2] = worst[2].max(ms.abs());
                }
                if let Some(f) = fell {
                    row.insert("fell_mm".into(), round(f * 1000.0, 1));
                }
                if late.is_none_or(|ms| ms.abs() > lim.time) || fell.is_some_and(|f| f < FALL * 1e-3) {
                    miss.push(kind.name());
                }
            } else {
                let finger = own.and_then(|i| strokes[i].finger).map(|f| if f == Pluck::Index { "pluck.index" } else { "pluck.middle" });
                let fingertip: Option<Vec<DVec3>> = finger.and_then(|f| part.get(f)).map(|skin| {
                    // Its skin nearest the string.
                    skin.iter().map(|p| p[argmax(p.iter().map(|q| -(*q - nut).cross(ax).length()))]).collect()
                });
                let point = fingertip.as_ref().unwrap_or(&tips);
                // The string where the point is along it: the strings fan out toward the bridge.
                let (za, zb) = (nut.dot(a), bridge.dot(a));
                let across = |k: usize| (point[k] - (nut + (point[k].dot(a) - za) / (zb - za) * (bridge - nut))).dot(c);
                match crossing(&ts, across, 0.0, own.map_or(1.0, |i| strokes[i].dir()), t, 0.12) {
                    None => miss.push("no_strike"),
                    Some(x) => {
                        let far = (at_time(x, &ts, point) - nut).cross(ax).length() * 1000.0;
                        let ms = py_round((x - t) * 1000.0, 1);
                        row.insert("time_ms".into(), json!(ms));
                        row.insert("pick_mm".into(), round(far, 2));
                        (worst[2], worst[3]) = (worst[2].max(ms.abs()), worst[3].max(far));
                        if ms.abs() > lim.time || far > lim.pick {
                            miss.push("strike");
                        }
                    }
                }
            }
            row.insert("miss".into(), json!(miss));
            rows.push(row);
        }
        if rows.is_empty() {
            bail!("string_play: no note falls inside the checked frames");
        }
        let missed: Vec<&Table> = rows.iter().filter(|r| r["miss"].as_array().is_some_and(|m| !m.is_empty())).collect();
        strings.sort_unstable();
        strings.dedup();
        let mut d = Table::new();
        d.insert("notes".into(), json!(rows.len()));
        d.insert("missed".into(), json!(missed.len()));
        d.insert("worst".into(), json!({
            "finger_mm": round(worst[0], 2), "touch_mm": round(worst[1], 2), "time_ms": round(worst[2], 2), "pick_mm": round(worst[3], 2),
        }));
        d.insert("limits".into(), json!({"finger_mm": lim.finger, "touch_mm": lim.touch, "time_ms": lim.time, "pick_mm": lim.pick}));
        d.insert("strings".into(), json!(strings));
        d.insert("fretted".into(), json!(fretted_notes));
        d.insert("misses".into(), json!(&missed[..missed.len().min(8)]));
        if !slurs.is_empty() {
            d.insert("slurred".into(), json!(slurred));
        }
        if let Some(m) = missed.first() {
            d.insert("at_frame".into(), json!(mk_base::np::rint(p.frame(m["t"].as_f64().unwrap_or(0.0))) as i64));
        }
        Ok((missed.len() as f64, d))
    }))
}
