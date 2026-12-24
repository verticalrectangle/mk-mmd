//! The clock: a member's `[[move]]` entries laid out as each hand's plays, its way home between them, and the keys halfway
//! through a trip that would fold or wring the arm.

use super::{
    BODY, Clear, HELD, Hands, MIRRORED, Marks, POLE_OFF, POLE_TURN, Resolved, SHOULDER_ROOM, Shape, TWIST_STEP, arm_for,
    bend, forearm, is_sighted, library, natural, overtwist, pole_point, resolve, twisted,
};
use crate::nums::{Table, float, float_or, have, nearest_rotation, rotation, square, turned, unit_or};
use crate::pose_math::armtwist::basis;
use crate::{gags, mosh, perform};
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np::{py_mod, py_round};
use mk_base::pyjson::{Repr, g};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// s: a move's lean or tilt takes this long to come in, and to go back.
const EASE: f64 = 0.12;
/// s: the shortest move of a hand from one place to another takes this ...
const TRAVEL_MIN: f64 = 0.1;
/// ... plus its wrist's way at this pace, m/s (eased in and out: it peaks near twice that) ...
const TRAVEL_SPEED: f64 = 1.6;
/// ... or as long as turning its palm or its fingers' way at this pace takes, deg/s.
const TURN_SPEED: f64 = 600.0;
/// s: a hand stays at its rest place at least this long, or it goes straight on to the next move.
const REST_MIN: f64 = 0.15;
/// s: a `free` move takes this long to let the arm IK go, and to take it back.
const FREE_EASE: f64 = 0.25;
/// s: a hand thrown by a reaction is on its way at least this long, plus its wrist's way at this pace, m/s.
const FLING_MIN: f64 = 0.06;
const FLING_SPEED: f64 = 4.5;

const KEYS: [&str; 12] =
    ["name", "t", "dur", "hand", "morph", "value", "face", "body", "hits", "prop", "chore", "accents"];
const REST_PLACES: [&str; 6] = ["rest", "dainty", "mic", "behind", "clasp", "skirt"];
/// A pose for two, and where a hand there alone rests.
const LONE: [(&str, &str); 3] = [("dainty", "dainty_one"), ("behind", "behind_one"), ("clasp", "clasp_one")];
/// The semantic wink that shuts the left eye, and the right (a model may swap them).
const WINKS: [&str; 2] = ["wink_l", "wink_r"];
const SIDES: [&str; 2] = ["L", "R"];

fn lone(place: &str) -> Option<&'static str> {
    LONE.iter().find(|l| l.0 == place).map(|l| l.1)
}

/// Where a motion strip has a hand over the spans its `free` moves let it go: the wrist joint, the way the hand points and the
/// way its palm faces at each clip second, in the character's frame.
#[derive(Clone, Debug, Default)]
pub struct Strip {
    pub t: Vec<f64>,
    pub at: Vec<DVec3>,
    pub dir: Vec<DVec3>,
    pub palm: Vec<DVec3>,
    /// False where the strip twists the arm past the human range: the hand joins the strip after such a start and leaves it
    /// before such an end.
    pub ok: Option<Vec<bool>>,
}

/// What the build knows of a member and its clip.
#[derive(Clone, Copy)]
pub struct Stage<'a> {
    pub marks: &'a Marks,
    /// Clip seconds: a beat move pats on each inside it; a bounce's accents by default.
    pub beats: &'a [f64],
    pub downbeats: &'a [f64],
    /// Degrees: the member's (hand directions are turned into the world).
    pub yaw: f64,
    /// What a hand stays off, its body and clothes; and the same with a skirt the sim moves.
    pub clear: Option<&'a Clear<'a>>,
    pub cloth: Option<&'a Clear<'a>>,
    pub strip: [Option<&'a Strip>; 2],
    /// The semantic winks that shut the left eye and the right.
    pub winks: Option<[&'a str; 2]>,
    /// The cards of the props its moves hold: {name: {"use", "bounds", "scale"}}.
    pub props: &'a Table,
}

/// A key of a hand.
#[derive(Clone, Debug, PartialEq)]
pub struct HandKey {
    pub t: f64,
    /// Where the wrist goes, in the character's frame.
    pub at: [f64; 3],
    /// The way the hand points and the way its palm faces, in the world.
    pub dir: [f64; 3],
    pub palm: [f64; 3],
    pub fingers: Option<Value>,
    /// On a motion strip: the fingers are the strip's.
    pub strip: bool,
    /// Held with the head.
    pub sight: bool,
    /// The elbow held its own way there.
    pub pole: Option<[f64; 3]>,
}

impl HandKey {
    /// The key as a project would write it.
    pub fn json(&self) -> Value {
        let mut out = json!({"t": self.t, "at": self.at, "dir": self.dir, "palm": self.palm});
        if self.strip {
            out["strip"] = true.into();
        }
        if let Some(f) = &self.fingers {
            out["fingers"] = f.clone();
        }
        if self.sight {
            out["sight"] = true.into();
        }
        if let Some(p) = self.pole {
            out["pole"] = json!(p);
        }
        out
    }
}

/// A key with what the trips between keys are judged by.
#[derive(Clone)]
struct Raw {
    key: HandKey,
    d: DVec3,
    p: DVec3,
    /// One of two fists on one handle.
    rigid: bool,
}

/// How a place came out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceReport {
    pub moved_mm: f64,
    pub wrist_deg: f64,
    /// The forearm's and the upper arm's twists.
    pub twist_deg: [f64; 2],
}

/// A head's flick on the clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twitching {
    pub t: f64,
    pub deg: f64,
    pub axis: [f64; 3],
    pub dur: f64,
}

type Keys = Vec<[f64; 2]>;

/// The keys of one cast member's moves.
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    pub hands: [Vec<HandKey>; 2],
    /// The share of its arm's IK a hand feels, for a hand a `free` move lets go.
    pub ik: [Keys; 2],
    /// Degrees, in [`BODY`]'s order.
    pub body: [Keys; 6],
    pub twitch: Vec<Twitching>,
    /// (semantic morph, keys).
    pub expressions: Vec<(String, Keys)>,
    /// What came of each place a hand used.
    pub places: [Vec<(String, PlaceReport)>; 2],
    /// The keys of its legs and its mouth, as the `[perform]` table has them.
    pub perform: Table,
    /// The props it holds: where each rides the hand that holds it, or the hugged one's pose.
    pub held: Table,
    /// The props' root properties (a carrot's bites): {prop: {property: value}}.
    pub props: Table,
}

/// Where a hand is on the clock: a named place, or a sample of its strip.
#[derive(Clone, Debug, PartialEq)]
enum Spot {
    Named(String),
    Strip(usize),
}

impl Spot {
    fn named(name: &str) -> Spot {
        Spot::Named(name.to_owned())
    }

    /// As an error message names it.
    fn said(&self) -> String {
        match self {
            Spot::Named(n) => n.repr(),
            Spot::Strip(_) => "the strip".to_owned(),
        }
    }
}

type Seq = Vec<(f64, Spot, DVec3)>;

/// A hand's play of a move: its places on their times (with their offsets).
#[derive(Clone, Debug)]
struct Play {
    t0: f64,
    t1: f64,
    seq: Seq,
    react: bool,
}

/// Where a hand rests from a clip time on (None: the start); `own`: the change is the hand's own (a rest entry's `t`), not its
/// partner's leaving or joining the pose.
type Home = (Option<f64>, &'static str, bool);

/// The places of both hands, each made natural once.
struct Book<'a> {
    stage: Stage<'a>,
    made: [BTreeMap<String, Resolved>; 2],
}

/// Where a hand is and how it is turned.
#[derive(Clone, Copy)]
struct Stand {
    at: DVec3,
    d: DVec3,
    p: DVec3,
}

impl Book<'_> {
    fn at(&mut self, side: usize, spot: &Spot) -> Result<Resolved> {
        match spot {
            Spot::Strip(i) => {
                let s = self.stage.strip[side].expect("a play on a strip has one");
                let (dir, palm) = (unit_or(s.dir[*i]), unit_or(s.palm[*i]));
                Ok(Resolved { at: s.at[*i], dir, palm, shape: None, moved: 0.0, bend: 0.0, pole: None })
            }
            Spot::Named(name) => {
                if let Some(r) = self.made[side].get(name) {
                    return Ok(r.clone());
                }
                let s = &self.stage;
                let r = resolve(name, side == 1, s.marks, s.clear, s.cloth)?;
                self.made[side].insert(name.clone(), r.clone());
                Ok(r)
            }
        }
    }

    fn stand(&mut self, side: usize, spot: &Spot, off: DVec3) -> Result<Stand> {
        if let Spot::Named(name) = spot
            && let Some(r) = self.made[side].get(name)
        {
            return Ok(Stand { at: r.at + off, d: r.dir, p: r.palm });
        }
        self.at(side, spot).map(|r| Stand { at: r.at + off, d: r.dir, p: r.palm })
    }

    fn home(&mut self, side: usize, name: &str) -> Result<Stand> {
        self.stand(side, &Spot::named(name), DVec3::ZERO)
    }

    fn step(&mut self, side: usize, s: &(f64, Spot, DVec3)) -> Result<Stand> {
        self.stand(side, &s.1, s.2)
    }

    /// The places the plays use, made on every core at once.
    fn prepare(&mut self, plays: &[Vec<Play>; 2]) -> Result<()> {
        let mut want: Vec<(usize, &str)> = Vec::new();
        for (side, plays) in plays.iter().enumerate() {
            for (_, spot, _) in plays.iter().flat_map(|p| &p.seq) {
                if let Spot::Named(n) = spot
                    && !self.made[side].contains_key(n)
                {
                    want.push((side, n));
                }
            }
        }
        want.sort_unstable();
        want.dedup();
        let s = &self.stage;
        let make = |(side, name): (usize, &str)| {
            Ok((side, name.to_owned(), resolve(name, side == 1, s.marks, s.clear, s.cloth)?))
        };
        for (side, name, r) in want.into_par_iter().map(make).collect::<Result<Vec<_>>>()? {
            self.made[side].insert(name, r);
        }
        Ok(())
    }
}

/// Lays `v` with the same key's values.
fn lay<T>(list: &mut Vec<(String, Vec<T>)>, key: &str, v: impl IntoIterator<Item = T>) {
    let at = list.iter().position(|e| e.0 == key).unwrap_or_else(|| {
        list.push((key.to_owned(), Vec::new()));
        list.len() - 1
    });
    list[at].1.extend(v);
}

/// What a move holds of the body: a value over its span, or a curve of its own (from 0 back to 0).
enum Held {
    Value(f64),
    Curve(Keys),
}

struct BodyKeys {
    t0: f64,
    t1: f64,
    vals: Vec<(usize, Held)>,
    what: String,
}

fn moves_like(f: impl Fn(&super::Move) -> bool) -> String {
    library::all().filter(|m| f(&m.1)).map(|m| m.0).collect::<Vec<_>>().join(", ")
}

/// The keys of one cast member's moves.
///
/// `entries` are its `[[move]]` tables {name, t, dur = 1, hand = "R", morph, value, hits, ...}, and `{name = "rest", hand,
/// place, t}` where that hand waits from clip time t on (default "rest"; without `t` from the start). Two moves that key the
/// same one of [`BODY`] at once are refused.
pub fn compile(entries: &[Value], stage: &Stage) -> Result<Compiled> {
    let Stage { marks, beats, .. } = *stage;
    let (rests, told) = rests_of(entries)?;
    let mic = [0, 1].map(|sd: usize| rests[sd][0].1 == "mic"); // a hand at the mic holds it all clip long
    let homes = homes_of(&rests); // where each hand waits, a pair's lone places too
    let entries: Vec<Value> =
        entries.iter().filter(|e| e.get("name").is_none_or(|n| n != "rest")).cloned().collect();
    let mut plays: [Vec<Play>; 2] = Default::default();
    let mut frees: [Vec<(f64, f64, f64)>; 2] = Default::default(); // (t0, t1, joined) of the spans a hand is let go
    let mut out = Compiled::default();
    let bites = gags::bite_numbers(&entries, beats); // each prop's bites, numbered on across the chomps
    let mut grips = gags::Grips::default();
    let mut fixed: [BTreeMap<String, Resolved>; 2] = Default::default(); // a gag's prop places, solved with their grips
    let mut legs: Vec<gags::Legs> = Vec::new();
    let mut mouths: Vec<(f64, f64)> = Vec::new();
    let mut curves: Vec<(String, Keys)> = Vec::new();
    let mut faces: Vec<(String, Vec<[f64; 3]>)> = Vec::new();
    let mut body: Vec<BodyKeys> = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        let known = |k: &String| KEYS.contains(&k.as_str()) || mosh::KEYS.contains(&k.as_str());
        let named = |e: &Table| e.contains_key("name") && e.contains_key("t") && e.keys().all(known);
        let what = match e.as_object() {
            Some(e) => format!("move {i} ({})", e.get("name").map_or("None".to_owned(), Repr::repr)),
            None => format!("move {i}"),
        };
        let Some(e) = e.as_object().filter(|e| named(e)) else {
            bail!("{what}: expected {{{}, {}}}", KEYS.join(", "), mosh::KEYS.join(", "));
        };
        let name = e["name"].as_str().unwrap_or("");
        let Some(m) = library::find(name) else {
            bail!("{what}: no such move (have {})", library::move_names().join(", "));
        };
        let number = |k: &str, d: f64| float_or(e, k, d).map_err(|e| anyhow!("{what}: {e}"));
        let (t0, dur) = (number("t", 0.0)?, number("dur", 1.0)?);
        let hand = e.get("hand").map_or(Some(1), |h| SIDES.iter().position(|s| h == s));
        let Some(hand) = hand.filter(|_| dur > 0.0) else {
            bail!("{what}: dur must be positive and hand \"L\" or \"R\"");
        };
        let t1 = t0 + dur;
        let mut sides: Vec<usize> = if m.both { vec![0, 1] } else { vec![hand] };
        if m.both {
            if let Some(sd) = sides.iter().find(|sd| mic[**sd] && m.two_hands) {
                bail!("{what}: needs both hands free, and the {} hand holds the mic", SIDES[*sd]);
            }
            if !m.mic_ok {
                sides.retain(|sd| !mic[*sd]); // the mic hand keeps the mic at the mouth
            }
        }
        let on_beats = |m: &super::Move| matches!(m.hand, Hands::Beats { .. }) || m.hits;
        if e.contains_key("hits") && !on_beats(m) {
            bail!("{what}: hits are for a move played on beats ({})", moves_like(on_beats));
        }
        for k in ["prop", "chore", "accents"] {
            if e.contains_key(k) && m.hand != Hands::Gag && !m.keys.contains(&k) {
                let mut names: Vec<&str> = gags::MOVES.iter().map(|m| m.0).collect();
                names.sort_unstable();
                bail!("{what}: `{k}` is for a gag move ({})", names.join(", "));
            }
        }
        for k in mosh::KEYS {
            if e.contains_key(*k) && !m.keys.contains(k) {
                bail!("{what}: `{k}` is for {}", moves_like(|m| m.keys.contains(k)));
            }
        }
        match &m.hand {
            Hands::None => {}
            Hands::Free => {
                if mic[hand] {
                    bail!("{what}: the {} hand holds the mic and is never let go", SIDES[hand]);
                }
                // on the strip, or its goal waits at rest; let go from where it joins
                let mut seq = stage.strip[hand].map_or_else(Vec::new, |s| strip_seq(s, t0, t1));
                let joined = seq.first().map_or(t0, |s| s.0);
                if seq.is_empty() {
                    seq.push((t0, Spot::named(home_at(&homes[hand], t0)), DVec3::ZERO));
                }
                plays[hand].push(Play { t0, t1, seq, react: false });
                frees[hand].push((t0, t1, joined));
            }
            Hands::Places(places) => {
                for &side in &sides {
                    let seq = places.iter().map(|(p, share)| (t0 + share * dur, Spot::named(p), DVec3::ZERO)).collect();
                    plays[side].push(Play { t0, t1, seq, react: m.react });
                }
            }
            Hands::Beats { place, on, off_place, off, every } => {
                let bs = match e.get("hits") {
                    Some(h) => {
                        let hits = h.as_array().filter(|a| !a.is_empty() && a.iter().all(Value::is_number));
                        let Some(hits) = hits else { bail!("{what}: hits is a list of clip seconds") };
                        let mut bs = hits.iter().map(float).collect::<Result<Vec<_>>>()?;
                        bs.sort_by(f64::total_cmp);
                        if bs[0] < t0 - 1e-6 || bs[bs.len() - 1] >= t1 - 1e-6 {
                            bail!("{what}: its hits must fall inside it ({} .. {} s)", t0.repr(), t1.repr());
                        }
                        bs
                    }
                    None => {
                        let inside = beats.iter().copied().filter(|b| t0 - 1e-6 <= *b && *b < t1 - 1e-6);
                        let bs: Vec<f64> = inside.step_by(*every).collect();
                        if bs.is_empty() {
                            bail!(
                                "{what}: no beat between {} and {} s (the member's timeline gives the beats)",
                                t0.repr(),
                                t1.repr()
                            );
                        }
                        bs
                    }
                };
                let (on, off) = (DVec3::from_array(*on), DVec3::from_array(*off));
                let rest = off_place.unwrap_or(place);
                let mut seq: Seq = Vec::new();
                if rest != *place && bs[0] - t0 > 1e-6 {
                    seq.push((t0, Spot::named(rest), off)); // the wind-up
                }
                for (k, b) in bs.iter().enumerate() {
                    let next = bs.get(k + 1).copied().unwrap_or(t1);
                    seq.push((*b, Spot::named(place), on));
                    seq.push((0.5 * (b + next), Spot::named(rest), off));
                }
                for &side in &sides {
                    plays[side].push(Play { t0, t1, seq: seq.clone(), react: m.react });
                }
            }
            Hands::Gag | Hands::Mosh => {
                let ask = gags::Ask {
                    entry: e,
                    def: m,
                    t0,
                    t1,
                    beats,
                    downbeats: stage.downbeats,
                    right: hand == 1,
                    mic,
                    marks,
                    props: stage.props,
                    clear: stage.clear,
                    bites: &bites,
                };
                let got = if m.hand == Hands::Mosh { mosh::plan(ask, &mut grips) } else { gags::plan(ask, &mut grips) };
                let got = got.map_err(|x| anyhow!("{what}: {x}"))?;
                for (side, (seq, places)) in got.plays.into_iter().zip(got.places).enumerate() {
                    if !seq.is_empty() {
                        let seq = seq.into_iter().map(|(t, n, off)| (t, Spot::Named(n), off)).collect();
                        plays[side].push(Play { t0, t1, seq, react: false });
                    }
                    fixed[side].extend(places);
                }
                legs.push(got.legs);
                for (morph, keys) in got.curves {
                    lay(&mut curves, &morph, keys);
                }
                mouths.extend(got.mouth);
                for (prop, vals) in got.values {
                    if let Value::Object(t) = out.props.entry(prop).or_insert_with(|| Table::new().into()) {
                        t.extend(vals);
                    }
                }
                if !got.body.is_empty() && e.get("body").is_none_or(crate::nums::truthy) {
                    let vals = got.body.into_iter().map(|(k, c)| (k, Held::Curve(c))).collect(); // a headbang's nods
                    body.push(BodyKeys { t0, t1, vals, what: what.clone() });
                }
            }
        }
        let flip = if m.mirror && hand == 1 { -1.0 } else { 1.0 };
        let keeps = |k: &str, said: &str| {
            e.get(k).map_or(Some(true), Value::as_bool).ok_or_else(|| anyhow!("{what}: {said}"))
        };
        let own_body = keeps(
            "body",
            "body = false leaves the move's own lean, tilt, turn and head keys out, so the project keys the body itself \
             (true, the default, keeps them)",
        )?;
        if own_body && m.body != [0.0; 6] {
            let vals = m.body.iter().enumerate().map(|(k, v)| (k, Held::Value(v * if MIRRORED[k] { flip } else { 1.0 })));
            body.push(BodyKeys { t0, t1, vals: vals.collect(), what: what.clone() });
        }
        if let Some(tw) = m.twitch {
            out.twitch.push(Twitching { t: t0, deg: tw.deg * flip, axis: tw.axis, dur: tw.dur });
        }
        if name == "face" && !e.contains_key("morph") {
            bail!("{what}: a face needs `morph` (a morph's semantic name)");
        }
        let own_face =
            keeps("face", "face = false leaves the move's own face out (true, the default, keeps it)")?;
        if own_face {
            for (morph, value) in m.face {
                lay(&mut faces, morph, [[t0, t1, *value]]);
            }
            if m.wink {
                lay(&mut faces, stage.winks.unwrap_or(WINKS)[1 - hand], [[t0, t1, 1.0]]); // the other eye
            }
        }
        if let Some(morph) = e.get("morph") {
            let morph = morph.as_str().map_or_else(|| morph.repr(), str::to_owned);
            lay(&mut faces, &morph, [[t0, t1, number("value", 1.0)?]]);
        }
    }
    let mut book = Book { stage: *stage, made: fixed };
    book.prepare(&plays)?;
    let moved = plays.clone();
    for (a, b, two) in paired(&homes[0]) {
        // a pose for two: alone, its lone place
        for side in 0..2 {
            let after = b.map(|b| home_at(&homes[side], b));
            let more = alone(&moved[side], &moved[1 - side], side, &mut book, two, (a, b), after)?;
            plays[side].extend(more);
        }
    }
    for side in 0..2 {
        let mut left: Vec<(f64, f64)> = Vec::new(); // a free move's start: when it leaves the strip
        plays[side].sort_by(|a, b| a.t0.total_cmp(&b.t0));
        let hand = Hand { side, homes: &homes[side], told: told[side], mic: mic[side] };
        out.hands[side] = hand.keys(&plays[side], &mut book, &mut left)?;
        let report = |r: &Resolved| {
            let tw = twisted(side == 1, marks, r.at, r.dir, r.palm, r.pole);
            PlaceReport {
                moved_mm: py_round(r.moved * 1000.0, 1),
                wrist_deg: py_round(r.bend, 1),
                twist_deg: [py_round(tw[0], 1), py_round(tw[1], 1)],
            }
        };
        out.places[side] = book.made[side].iter().map(|(n, r)| (n.clone(), report(r))).collect();
        let end = |t0: f64, t1: f64| left.iter().rev().find(|l| l.0 == t0).map_or(t1, |l| l.1);
        let spans: Vec<(f64, f64)> =
            frees[side].iter().map(|(t0, t1, join)| (*join, end(*t0, *t1))).filter(|(a, b)| b - a > 1e-3).collect();
        out.ik[side] = ik_keys(&spans);
    }
    body.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    for (key, name) in BODY.iter().enumerate() {
        let moves = |b: &&BodyKeys| {
            b.vals.iter().filter(|v| v.0 == key).any(|(_, v)| match v {
                Held::Curve(c) => !c.is_empty(),
                Held::Value(v) => *v != 0.0,
            })
        };
        let on: Vec<&BodyKeys> = body.iter().filter(moves).collect();
        for p in on.windows(2) {
            if p[1].t0 < p[0].t1 - 1e-6 {
                bail!("{} and {} both move the body ({name}) at {} s", p[0].what, p[1].what, p[1].t0.repr());
            }
        }
    }
    let kept = |t: f64, v: f64| [py_round(t, 4), py_round(v, 3)];
    for b in &body {
        let (t0, t1) = (b.t0, b.t1);
        for (key, v) in &b.vals {
            match v {
                Held::Curve(c) => out.body[*key].extend(c.iter().map(|k| kept(k[0], k[1]))),
                Held::Value(0.0) => {}
                Held::Value(v) => {
                    let mid = 0.5 * (t0 + t1);
                    let keys = [(t0, 0.0), ((t0 + EASE).min(mid), *v), ((t1 - EASE).max(mid), *v), (t1, 0.0)];
                    out.body[*key].extend(keys.map(|(t, v)| kept(t, v)));
                }
            }
        }
    }
    for (morph, _) in &curves {
        lay(&mut faces, morph, []);
    }
    let order = |a: &[f64], b: &[f64]| {
        a.iter().zip(b).map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal)
    };
    for (morph, mut spans) in faces {
        spans.sort_by(|a, b| order(a, b));
        let mut merged: Vec<[f64; 3]> = Vec::new();
        for s in spans {
            match merged.last_mut() {
                Some(m) if s[0] < m[1] + 0.12 => (m[1], m[2]) = (m[1].max(s[1]), m[2].max(s[2])), // held through
                _ => merged.push(s),
            }
        }
        let mut keys: Keys = Vec::new();
        for [t0, t1, v] in merged {
            keys.extend([[t0 - 0.06, 0.0], [t0 + 0.04, v], [(t1 - 0.06).max(t0 + 0.05), v], [t1 + 0.06, 0.0]]);
        }
        // a gag's timed face (a yawn, a bite) beside them
        keys.extend(curves.iter().filter(|c| c.0 == morph).flat_map(|c| &c.1));
        keys.sort_by(|a, b| order(a, b));
        let mut all: Keys = Vec::new();
        for k in keys {
            match all.last_mut() {
                Some(last) if (k[0] - last[0]).abs() < 1e-3 => last[1] = last[1].max(k[1]),
                _ => all.push(k),
            }
        }
        out.expressions.push((morph, all.iter().map(|k| kept(k[0], k[1])).collect()));
    }
    out.perform = gags::legs(&legs, &mouths);
    out.held = gags::attachments(&grips);
    Ok(out)
}

/// Lays a member's moves' legs and mouth ([`Compiled::perform`]) into its `[perform.<cast>]` table: `air` and `mouth` spans
/// join the project's own; `rise` and `crouch` add to them (several curves, summed), so a pogo can follow a leap and a
/// landing the project keys itself; a `bounce` or a `walk` the project keys as well is refused.
pub fn join_legs(perf: &mut Table, legs: Table) -> Result<()> {
    for (key, v) in legs {
        let own = perf.get(&key).filter(|v| crate::nums::truthy(v)).cloned();
        let joined = match (key.as_str(), own) {
            ("air" | "mouth", own) => {
                let mut list = match own {
                    Some(Value::Array(a)) => a,
                    Some(one) => vec![one],
                    None => Vec::new(),
                };
                list.extend(v.as_array().into_iter().flatten().cloned());
                list.into()
            }
            ("rise" | "crouch", Some(own)) => {
                let mut list: Vec<Value> = perform::curves(&own)?.into_iter().map(|c| json!(c)).collect();
                list.push(v);
                list.into()
            }
            (_, Some(_)) => {
                let by = if key == "walk" { "run_in_place" } else { "bounce" };
                bail!("{key} and [[move]] both key it (a {by})");
            }
            _ => v,
        };
        perf.insert(key, joined);
    }
    Ok(())
}

/// [t, share] keys of a hand's arm IK over the spans a `free` move lets it go: all of it outside them, none inside, eased at
/// each end (half the span when it is shorter); spans that touch are one.
pub fn ik_keys(spans: &[(f64, f64)]) -> Keys {
    let mut spans = spans.to_vec();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (t0, t1) in spans {
        match merged.last_mut() {
            Some(m) if t0 <= m.1 + 1e-6 => m.1 = m.1.max(t1),
            _ => merged.push((t0, t1)),
        }
    }
    let keys = |(t0, t1): (f64, f64)| {
        let e = FREE_EASE.min(0.5 * (t1 - t0));
        [[t0, 1.0], [t0 + e, 0.0], [t1 - e, 0.0], [t1, 1.0]].map(|[t, v]| [py_round(t, 4), v])
    };
    merged.into_iter().flat_map(keys).collect()
}

/// Seconds a hand takes from one place to another: its wrist's way, or turning its fingers' way or its palm.
fn travel(a: &Stand, b: &Stand) -> f64 {
    let turn = bend(a.d, b.d).max(bend(a.p, b.p));
    (TRAVEL_MIN + (b.at - a.at).length() / TRAVEL_SPEED).max(turn / TURN_SPEED)
}

/// Seconds a hand thrown from one place to another by a reaction takes.
fn fling(a: &Stand, b: &Stand) -> f64 {
    FLING_MIN + (b.at - a.at).length() / FLING_SPEED
}

type Rests = [Vec<(Option<f64>, &'static str)>; 2];

/// Where each hand waits from clip time t on, as its rest entries say (the first from the start: "rest" unless an entry
/// without `t` says otherwise), and the hands given a rest entry of their own. A hand that rests at the mic holds it from the
/// start to the end.
fn rests_of(entries: &[Value]) -> Result<(Rests, [bool; 2])> {
    let (mut out, mut told) = (Rests::default(), [false; 2]);
    for e in entries {
        let Some(e) = e.as_object().filter(|e| e.get("name").is_some_and(|n| n == "rest")) else { continue };
        let side = e.get("hand").and_then(|h| SIDES.iter().position(|s| h == s));
        let place = e.get("place").and_then(|p| REST_PLACES.iter().find(|r| p == *r));
        let t = match have(e, "t") {
            None => Some(None),
            Some(t) => t.as_f64().map(Some),
        };
        let known = e.keys().all(|k| ["name", "hand", "place", "t"].contains(&k.as_str()));
        let (Some(side), Some(place), Some(t), true) = (side, place, t, known) else {
            bail!(
                "rest = {}: expected {{name = \"rest\", hand = \"L\" | \"R\", place = {}, t = the clip seconds it waits \
                 there from (default: the start)}}",
                Value::from(e.clone()).repr(),
                REST_PLACES.join(" | ")
            );
        };
        out[side].push((t, place));
        told[side] = true;
    }
    for (rs, sd) in out.iter_mut().zip(SIDES) {
        let when = |t: Option<f64>| t.unwrap_or(f64::NEG_INFINITY);
        rs.sort_by(|a, b| when(a.0).total_cmp(&when(b.0)));
        if let Some(p) = rs.windows(2).find(|p| p[0].0 == p[1].0) {
            let from = p[0].0.map_or("the start".to_owned(), |t| format!("{} s", g(t)));
            bail!("the {sd} hand has two rest places from {from}");
        }
        if rs.first().is_none_or(|r| r.0.is_some()) {
            rs.insert(0, (None, "rest"));
        }
        if rs.len() > 1 && rs.iter().any(|r| r.1 == "mic") {
            bail!(
                "the {sd} hand rests at the mic: it holds the mic from the start to the end, so its rest place cannot change"
            );
        }
    }
    Ok((out, told))
}

/// Where each hand waits from clip time t on: its rest places with a pose for two at its lone place while the other hand
/// rests elsewhere.
fn homes_of(rests: &Rests) -> [Vec<Home>; 2] {
    let base = |sd: usize, t: Option<f64>| {
        let since = |r: &&(Option<f64>, &'static str)| t.is_some_and(|t| r.0.is_some_and(|at| at <= t));
        rests[sd][1..].iter().rev().find(since).unwrap_or(&rests[sd][0]).1
    };
    [0, 1].map(|sd| {
        let now = |t: Option<f64>| {
            let p = base(sd, t);
            lone(p).filter(|_| base(1 - sd, t) != p).unwrap_or(p)
        };
        let mine = |t: f64| rests[sd][1..].iter().any(|r| r.0 == Some(t));
        let mut times: Vec<f64> = rests.iter().flat_map(|r| &r[1..]).filter_map(|r| r.0).collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let mut out: Vec<Home> = vec![(None, now(None), true)];
        for t in times {
            let p = now(Some(t));
            if p != out[out.len() - 1].1 {
                out.push((Some(t), p, mine(t)));
            }
        }
        out
    })
}

/// The place a hand waits at at clip time t.
fn home_at(homes: &[Home], t: f64) -> &'static str {
    homes.iter().rev().find(|h| h.0.is_none_or(|at| at <= t + 1e-9)).unwrap_or(&homes[0]).1
}

/// The stretches both hands rest together at a pose for two (None: from the start, to the end), from the left hand's homes: a
/// hand rests there, not at its lone place, only while the other one does too.
fn paired(homes: &[Home]) -> Vec<(Option<f64>, Option<f64>, &'static str)> {
    let end = |i: usize| homes.get(i + 1).and_then(|h| h.0);
    homes.iter().enumerate().filter(|(_, h)| lone(h.1).is_some()).map(|(i, h)| (h.0, end(i), h.1)).collect()
}

/// The plays that rest a hand at a pose for two whose partner rests there too at its lone place while it is alone: the partner
/// away from the pose (from when it sets off on a move, or is let go, to when it is back), outside this hand's own moves and
/// the trips they need. It glides there from the two-hand spot as its partner leaves, arriving as the partner gets to its
/// move, and is back on the spot as its partner is. The partner's absences closer than the hand's round trip and a moment are
/// one, and a stretch shorter than [`REST_MIN`] is left out. `span` the clip seconds both rest at the pose, the hand leaving
/// its lone place in time to be at `after`, where it rests next, at its end.
fn alone(
    mine: &[Play],
    theirs: &[Play],
    side: usize,
    book: &mut Book,
    two: &'static str,
    span: (Option<f64>, Option<f64>),
    after: Option<&str>,
) -> Result<Vec<Play>> {
    let other = 1 - side;
    let single = lone(two).expect("a pose for two");
    let one = book.home(side, single)?;
    let trip = travel(&book.home(side, two)?, &one);
    let lo = span.0.unwrap_or(f64::NEG_INFINITY);
    let hi = match (span.1, after) {
        (Some(t), Some(after)) => t - travel(&one, &book.home(side, after)?),
        _ => f64::INFINITY,
    };
    let mut theirs: Vec<&Play> = theirs.iter().collect();
    theirs.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    let mut away: Vec<[f64; 3]> = Vec::new(); // it leaves, it is back, it gets to its move
    for p in theirs {
        let home = book.home(other, two)?;
        let (first, last) = (&p.seq[0], &p.seq[p.seq.len() - 1]);
        let a = if p.react { p.t0 } else { first.0 - travel(&home, &book.stand(other, &first.1, DVec3::ZERO)?) };
        let b = p.t1 + travel(&book.stand(other, &last.1, DVec3::ZERO)?, &home);
        match away.last_mut() {
            Some(m) if a - m[1] < REST_MIN + 2.0 * trip => m[1] = m[1].max(b),
            _ => away.push([a, b, first.0.max(a + trip)]),
        }
    }
    let mut own: Vec<(f64, f64)> = Vec::new();
    for p in mine {
        let (first, last) = (&p.seq[0], &p.seq[p.seq.len() - 1]);
        let from = if p.react { p.t0 } else { first.0 - travel(&one, &book.stand(side, &first.1, DVec3::ZERO)?) };
        own.push((from, p.t1 + travel(&book.stand(side, &last.1, DVec3::ZERO)?, &one)));
    }
    let mut out = Vec::new();
    for [a, b, there] in away {
        let mut pieces = vec![(a.max(lo), (b - trip).min(hi))];
        for &(c, d) in &own {
            let cut = |(p, r): (f64, f64)| [(p, r.min(c)), (p.max(d), r)].into_iter().filter(|q| q.1 > q.0);
            pieces = pieces.into_iter().flat_map(cut).collect();
        }
        for (p, r) in pieces {
            if r - p < REST_MIN {
                continue;
            }
            let arrive = there.max(p + trip);
            // from the two-hand spot, with its partner
            let glide = ((p - a).abs() < 1e-9 || (p - lo).abs() < 1e-9) && arrive < r;
            let mut seq: Seq = Vec::new();
            if glide {
                seq.push((p, Spot::named(two), DVec3::ZERO));
            }
            seq.push((if glide { arrive } else { p }, Spot::named(single), DVec3::ZERO));
            out.push(Play { t0: p, t1: r, seq, react: false });
        }
    }
    Ok(out)
}

/// The places of a hand on a strip over a free move's span: its samples there, less those at either end where the strip twists
/// the arm past the human range (a dance's shrug the span starts in), unless the strip is past the range all through.
fn strip_seq(s: &Strip, t0: f64, t1: f64) -> Seq {
    let inside = (0..s.t.len()).filter(|&i| t0 - 1e-6 <= s.t[i] && s.t[i] <= t1 + 1e-6);
    let mut seq: Seq = inside.map(|i| (s.t[i], Spot::Strip(i), DVec3::ZERO)).collect();
    if let Some(ok) = &s.ok {
        let fine = |x: &(f64, Spot, DVec3)| matches!(x.1, Spot::Strip(i) if ok[i]);
        if let (Some(a), Some(b)) = (seq.iter().position(fine), seq.iter().rposition(fine)) {
            seq.truncate(b + 1);
            seq.drain(..a);
        }
    }
    seq
}

/// What an entry of a hand's plan is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Move,
    /// A change of its rest place: its own, or its partner's.
    Own,
    Partner,
}

struct Entry {
    t0: f64,
    t1: f64,
    seq: Seq,
    react: bool,
    kind: Kind,
}

impl Entry {
    fn first(&self) -> &(f64, Spot, DVec3) {
        &self.seq[0]
    }

    fn last(&self) -> &(f64, Spot, DVec3) {
        &self.seq[self.seq.len() - 1]
    }

    fn trip(&self, a: &Stand, b: &Stand) -> f64 {
        if self.react { fling(a, b) } else { travel(a, b) }
    }
}

/// One hand of a member.
struct Hand<'a> {
    side: usize,
    homes: &'a [Home],
    /// It has a rest entry of its own.
    told: bool,
    /// It holds the mic in every move.
    mic: bool,
}

impl Hand<'_> {
    /// The keys of the hand: its moves' places on their times, travelling between them at a human pace, home to its rest place
    /// between two moves when it can stay there a moment. A reacting move's hand leaves where it is on t0 and arrives when it
    /// is flung there. A rest place of its own it reaches on its time, setting off early as for a move: a move it plays across
    /// that time, or one that leaves it too little time to get there or to go on from there, is refused; one that starts on
    /// that time takes it there after it. A change of its partner's it makes when it is free, as soon as it can, and leaves
    /// out when its next move comes too soon. A hand with no move waits at its rest place when it has one of its own, else it
    /// is left alone. A free move on a strip keeps the hand on the strip to the end of the move, or leaves it at the last
    /// sample from which the hand still gets to the next move on time; `left` gets (the move's t0, when it leaves).
    fn keys(&self, spans: &[Play], book: &mut Book, left: &mut Vec<(f64, f64)>) -> Result<Vec<HandKey>> {
        let (side, homes) = (self.side, self.homes);
        let name = SIDES[side];
        let mut keys: Vec<Raw> = Vec::new();
        if spans.is_empty() && homes.len() == 1 {
            if homes[0].1 != "rest" || self.told {
                self.key(&mut keys, book, 0.0, &Spot::named(homes[0].1), DVec3::ZERO)?; // it waits there from the start
            }
            return Ok(via(keys, side == 1, &book.stage));
        }
        if let Some(p) = spans.windows(2).find(|p| p[1].t0 < p[0].t1 - 1e-6) {
            bail!("the {name} hand plays two moves at once (at {} and {} s)", p[0].t0.repr(), p[1].t0.repr());
        }
        let mut plan: Vec<Entry> = spans
            .iter()
            .map(|p| Entry { t0: p.t0, t1: p.t1, seq: p.seq.clone(), react: p.react, kind: Kind::Move })
            .collect();
        for &(t, p, own) in &homes[1..] {
            let t = t.expect("a change has its time");
            if spans.iter().any(|s| (s.seq[0].0 - t).abs() < 1e-6) {
                continue; // a move on its time: it goes there after it
            }
            let busy = spans.iter().find(|s| s.t0 + 1e-6 < t && t < s.t1 - 1e-6);
            if let Some(b) = busy.filter(|_| own) {
                bail!(
                    "the {name} hand plays a move from {} to {} s and its rest place changes to {} at {} s: change it before \
                     the move or after it",
                    g(b.t0),
                    g(b.t1),
                    p.repr(),
                    g(t)
                );
            }
            if busy.is_none() {
                let kind = if own { Kind::Own } else { Kind::Partner };
                plan.push(Entry { t0: t, t1: t, seq: vec![(t, Spot::named(p), DVec3::ZERO)], react: false, kind });
            }
        }
        plan.sort_by(|a, b| a.t0.total_cmp(&b.t0));
        let mut plan = self.partners(plan, book)?;
        // the place it rests at before entry k: where the last rest change took it, or after a move the one at its end
        let home = |plan: &[Entry], k: usize| match k.checked_sub(1).map(|k| &plan[k]) {
            None => Spot::named(homes[0].1),
            Some(e) if e.kind != Kind::Move => e.first().1.clone(),
            Some(e) => Spot::named(home_at(homes, e.t1)),
        };
        let at_home = |book: &mut Book, plan: &[Entry], k: usize| book.stand(side, &home(plan, k), DVec3::ZERO);
        let mut straight = vec![false]; // from entry k - 1 straight on to entry k
        for k in 1..plan.len() {
            if plan[k - 1].kind != Kind::Move {
                straight.push(false); // at a rest place it changed to: it is home
                continue;
            }
            let (last, rest) = (book.step(side, plan[k - 1].last())?, at_home(book, &plan, k)?);
            let need = travel(&last, &rest) + REST_MIN;
            straight.push(if plan[k].react {
                plan[k].t0 - plan[k - 1].t1 < need // it leaves on t0 from where it is by then
            } else {
                let next = book.step(side, plan[k].first())?;
                plan[k].first().0 - plan[k - 1].t1 < need + travel(&rest, &next)
            });
        }
        for k in 0..plan.len() {
            if plan[k].react {
                let from =
                    if straight[k] { book.step(side, plan[k - 1].last())? } else { at_home(book, &plan, k)? };
                let arrive = plan[k].t0 + fling(&from, &book.step(side, plan[k].first())?);
                plan[k].seq.iter_mut().for_each(|s| s.0 = s.0.max(arrive)); // it arrives when its fling gets it there
            }
        }
        for k in 0..plan.len() {
            let entry = &plan[k];
            let (first_t, first) = (entry.first().0, book.step(side, entry.first())?);
            if !straight[k] {
                // it sets off from home to arrive on time
                let rest = home(&plan, k);
                let mut leave = first_t - entry.trip(&book.stand(side, &rest, DVec3::ZERO)?, &first);
                if let Some(before) = k.checked_sub(1).map(|k| &plan[k]).filter(|b| b.kind != Kind::Move)
                    && leave < before.t0 - 1e-6
                {
                    bail!(
                        "the {name} hand needs {:.2} s to get from its rest place {} (at {} s) to {} (at {} s) and has {:.2} \
                         s: change the rest place earlier or start the move later",
                        first_t - leave,
                        rest.said(),
                        g(before.t0),
                        entry.first().1.said(),
                        g(first_t),
                        first_t - before.t0
                    );
                }
                if k == 0 {
                    leave = leave.max(0.0);
                }
                if leave < first_t - 1e-6 {
                    self.key(&mut keys, book, leave, &rest, DVec3::ZERO)?;
                }
            }
            let on = matches!(entry.first().1, Spot::Strip(_)); // on a strip: it stays as long as it can
            let mut seq = &entry.seq[..];
            let next = plan.get(k + 1).filter(|_| straight[k + 1]);
            if let Some(next) = next.filter(|_| on) {
                let nt = next.first().0;
                let dest = book.step(side, next.first())?;
                let mut keep = None;
                for (j, s) in seq.iter().enumerate() {
                    if s.0 + next.trip(&book.step(side, s)?, &dest) <= nt + 1e-6 {
                        keep = Some(j);
                    }
                }
                let Some(keep) = keep else {
                    bail!(
                        "the {name} hand needs {:.2} s to get from the strip (at {} s) to {} (at {} s): let it go later or \
                         start the next move later",
                        next.trip(&first, &dest),
                        g(first_t),
                        next.first().1.said(),
                        g(nt)
                    );
                };
                seq = &seq[..=keep];
            }
            for (t, spot, off) in seq {
                self.key(&mut keys, book, *t, spot, *off)?;
            }
            let (lt, last_spot, last_off) = &seq[seq.len() - 1];
            if on {
                left.push((entry.t0, *lt));
            }
            let last = book.stand(side, last_spot, *last_off)?;
            // the last place holds to the end of the move ...
            let mut end = if on || entry.kind != Kind::Move { *lt } else { entry.t1 };
            if let Some(next) = next {
                let nt = next.first().0;
                let need = next.trip(&last, &book.step(side, next.first())?);
                end = end.min(nt - need); // ... or the hand leaves it in time for the next
                if end < lt - 1e-6 {
                    let then = if next.kind != Kind::Move {
                        "change the rest place later or end the move sooner"
                    } else {
                        "start the next move later"
                    };
                    bail!(
                        "the {name} hand needs {need:.2} s to get from {} (at {} s) to {} (at {} s) and has {:.2} s: {then}",
                        last_spot.said(),
                        g(*lt),
                        next.first().1.said(),
                        g(nt),
                        nt - lt
                    );
                }
            }
            if end - lt > 1e-6 {
                self.key(&mut keys, book, end, last_spot, *last_off)?;
            }
            if entry.kind == Kind::Move && next.is_none() {
                let back = home_at(homes, entry.t1);
                let t = entry.t1.max(*lt) + travel(&last, &book.home(side, back)?);
                self.key(&mut keys, book, t, &Spot::named(back), DVec3::ZERO)?;
            }
        }
        Ok(via(keys, side == 1, &book.stage))
    }

    /// The plan with its partner's changes made when there is time, or left out.
    fn partners(&self, plan: Vec<Entry>, book: &mut Book) -> Result<Vec<Entry>> {
        let side = self.side;
        // the next entry of its own after each: when it starts, whether it is thrown there, where
        let mut nexts: Vec<Option<(f64, bool, (f64, Spot, DVec3))>> = Vec::with_capacity(plan.len());
        let mut next = None;
        for e in plan.iter().rev() {
            nexts.push(next.clone());
            if e.kind != Kind::Partner {
                next = Some((e.first().0, e.react, e.first().clone()));
            }
        }
        nexts.reverse();
        let mut kept: Vec<Entry> = Vec::with_capacity(plan.len());
        for (e, next) in plan.into_iter().zip(nexts) {
            if e.kind != Kind::Partner {
                kept.push(e);
                continue;
            }
            let place = e.first().1.clone();
            let to = book.stand(side, &place, DVec3::ZERO)?;
            let (t, resting) = match kept.last() {
                None => (e.t0, Spot::named(self.homes[0].1)),
                Some(p) if p.kind != Kind::Move => {
                    let from = book.stand(side, &p.first().1, DVec3::ZERO)?;
                    (e.t0.max(p.t0 + travel(&from, &to)), p.first().1.clone())
                }
                Some(p) => {
                    let from = book.step(side, p.last())?;
                    (e.t0.max(p.t1 + travel(&from, &to)), Spot::named(home_at(self.homes, p.t1)))
                }
            };
            if place == resting {
                continue; // there already
            }
            if let Some((nt, react, first)) = next {
                let go = if react { 0.0 } else { travel(&to, &book.step(side, &first)?) };
                if t + REST_MIN + go > nt + 1e-6 {
                    continue; // no time before its next move
                }
            }
            let seq = vec![(t, place, DVec3::ZERO)];
            kept.push(Entry { t0: t, t1: t, seq, react: false, kind: Kind::Partner });
        }
        Ok(kept)
    }

    fn key(&self, keys: &mut Vec<Raw>, book: &mut Book, t: f64, spot: &Spot, off: DVec3) -> Result<()> {
        let r = book.at(self.side, spot)?;
        let named = |f: fn(&str) -> bool| matches!(spot, Spot::Named(n) if f(n));
        let key = HandKey {
            t: py_round(t, 4),
            at: round4(r.at + off),
            dir: in_world(r.dir, book.stage.yaw),
            palm: in_world(r.palm, book.stage.yaw),
            // a mic hand never lets go of the mic
            fingers: r.shape.as_ref().map(|s| if self.mic { Shape::Named("curled").spec().clone() } else { s.spec().clone() }),
            strip: r.shape.is_none(),
            sight: named(is_sighted),
            pole: r.pole.map(round4),
        };
        keys.push(Raw { key, d: r.dir, p: r.palm, rigid: named(mosh::rigid) });
        Ok(())
    }
}

fn round4(v: DVec3) -> [f64; 3] {
    v.to_array().map(|x| py_round(x, 4))
}

/// A direction of the character's frame in the world.
fn in_world(d: DVec3, yaw: f64) -> [f64; 3] {
    let (s, c) = yaw.to_radians().sin_cos();
    round4(DVec3::new(c * d.x - s * d.y, s * d.x + c * d.y, d.z))
}

/// (dir, palm) halfway along the shortest turn from one hand orientation to another: the chordal mean of the two rotations,
/// which for two of them is the midpoint of the turn. Halfway through a half turn, where no mean is nearest, the first is
/// turned a quarter about the half turn's axis (the Python's answer there was rounding noise).
fn halfway(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> (DVec3, DVec3) {
    let (ra, rb) = (basis(a.0, a.1), basis(b.0, b.1));
    let sum = ra + rb;
    let r = nearest_rotation(sum).unwrap_or_else(|| {
        // only what lies along the axis is left of the sum
        let longest = |a: DVec3, b: DVec3| if b.length_squared() > a.length_squared() { b } else { a };
        rotation(unit_or(longest(longest(sum.x_axis, sum.y_axis), sum.z_axis)), std::f64::consts::FRAC_PI_2) * ra
    });
    (r.x_axis, r.y_axis)
}

/// The keys with one halfway through every trip whose hand, turned halfway from one end's orientation to the other's, would
/// bend too far from the forearm the arm has there or twist the arm past the human range, or whose elbow's pole swings far
/// round the shoulder ([`midway`]); the two halves are checked again, twice. Interpolating only the two ends' orientations
/// while the arm swings round under them folds the hand over its wrist on the way (a hand going up to the hair from beside the
/// hip) or wrings the forearm, and a pole keyed straight across from behind the back to in front passes by the shoulder, where
/// the IK's elbow flips round. A hand holding its place needs none; a trip to or from a strip is checked for the bend only; a
/// trip between two keys of a hand that holds one handle with the other gets none, so both fists stay on it.
fn via(keys: Vec<Raw>, right: bool, stage: &Stage) -> Vec<HandKey> {
    let between: Vec<Vec<HandKey>> = keys
        .par_windows(2)
        .map(|k| {
            let mut out = Vec::new();
            halfway_keys(&k[0], &k[1], right, stage, 2, &mut out);
            out
        })
        .collect();
    let mut between = between.into_iter();
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        out.push(k.key);
        out.extend(between.next().into_iter().flatten());
    }
    out
}

fn halfway_keys(a: &Raw, b: &Raw, right: bool, stage: &Stage, depth: usize, out: &mut Vec<HandKey>) {
    let (ka, kb) = (&a.key, &b.key);
    let same = ka.at == kb.at && ka.dir == kb.dir && ka.palm == kb.palm;
    if depth == 0 || kb.t - ka.t < 1e-3 || (ka.strip && kb.strip) || (a.rigid && b.rigid) || same {
        return; // (along a strip the hand is the strip's)
    }
    let Some((w, d, p, pole)) = midway(a, b, right, stage.marks, !(ka.strip || kb.strip)) else { return };
    let key = HandKey {
        t: py_round(0.5 * (ka.t + kb.t), 4),
        at: round4(w),
        dir: in_world(d, stage.yaw),
        palm: in_world(p, stage.yaw),
        fingers: None,
        strip: false,
        sight: false,
        pole: pole.map(round4),
    };
    let k = Raw { key, d, p, rigid: false };
    halfway_keys(a, &k, right, stage, depth - 1, out);
    out.push(k.key.clone());
    halfway_keys(&k, b, right, stage, depth - 1, out);
}

/// None when the hand halfway between two keys (the wrist halfway round the shoulder, at the mean of the two ends' distances
/// from it, the hand turned halfway, its elbow's pole halfway between the two keys' poles) bends little enough from its
/// forearm and, with `twist`, keeps the arm's twists in the human range and close enough to the keys' on either side that they
/// turn the short way between them; else (wrist, dir, palm, pole) of a key there that does: its elbow turned to bring the upper
/// arm's twist nearest the middle of the two keys', the hand turned toward its forearm and rolled about its own length to the
/// middle of their forearm twists. Two poles far apart round the shoulder have their halfway point round it too, on the
/// outside (and a key there even when the hand is fine), not on the straight line between them; so do two keys whose twists
/// are far apart, so the IK turns the arm through the middle. The wrist goes round the shoulder as an arm swings: a trip whose
/// straight line passes close by it gets the halfway key round it even when the hand is fine there too.
fn midway(a: &Raw, b: &Raw, right: bool, marks: &Marks, twist: bool) -> Option<(DVec3, DVec3, DVec3, Option<DVec3>)> {
    let s = marks.arm[right as usize];
    let out = if right { DVec3::NEG_X } else { DVec3::X };
    let point = DVec3::from_array;
    let way = |v: DVec3, long: f64| if long > 1e-6 { v / long } else { DVec3::ZERO };
    let (ra, rb) = (point(a.key.at) - s, point(b.key.at) - s);
    let (la, lb) = (ra.length(), rb.length());
    let go = rb - ra;
    let k = (-ra.dot(go) / go.dot(go).max(1e-12)).clamp(0.0, 1.0);
    let close = (ra + k * go).length() < SHOULDER_ROOM * la.min(lb); // the straight way by the shoulder
    let m = way(ra, la) + way(rb, lb);
    let w = s + 0.5 * (la + lb) * unit_or(if m.length() > 1e-6 { m } else { out });
    let (d, p) = halfway((a.d, a.p), (b.d, b.p));
    let (pa, pb) = (a.key.pole.map(point), b.key.pole.map(point));
    let (mut pole, mut round) = (None, false);
    if pa.is_some() || pb.is_some() {
        // the poles as seen round the arm's line (the elbow's swivel), not the shoulder
        let home = pole_point(right, marks, None);
        let (va, vb) = (pa.unwrap_or(home) - s, pb.unwrap_or(home) - s);
        let u = unit_or(w - s);
        let (ra, rb) = (square(va, u), square(vb, u));
        let (la, lb) = (ra.length(), rb.length());
        round = la < 1e-6 || lb < 1e-6 || ra.dot(rb) < la * lb * POLE_TURN.to_radians().cos();
        pole = Some(if round {
            let mut m = way(ra, la) + way(rb, lb); // round the arm's line, on its outer side
            if m.length() < 1e-6 {
                m = square(out, u);
            }
            s + 0.5 * (va + vb).dot(u) * u + unit_or(m) * (0.5 * (la + lb)).max(POLE_OFF)
        } else {
            s + 0.5 * (va + vb)
        });
    }
    let f = forearm(right, marks, w, pole);
    if !twist {
        if bend(d, f) <= HELD {
            return (round || close).then_some((w, d, p, pole));
        }
        let (d, p) = natural(d, p, f, HELD);
        return Some((w, d, p, pole));
    }
    let of = |k: &Raw, pole: Option<DVec3>| twisted(right, marks, point(k.key.at), k.d, k.p, pole);
    let (ta, tb, tw) = (of(a, pa), of(b, pb), twisted(right, marks, w, d, p, pole));
    let near = |x: &[f64; 3], y: &[f64; 3]| (0..2).all(|i| (x[i] - y[i]).abs() < TWIST_STEP);
    if bend(d, f) <= HELD && overtwist(&tw, 0.0) <= 0.0 && near(&tw, &ta) && near(&tw, &tb) {
        // the ends far apart: keyed through the middle, as the IK might take the other way
        return (round || !near(&ta, &tb) || close).then_some((w, d, p, pole));
    }
    let toward = [None, Some(0.5 * (ta[1] + tb[1]))];
    let arm = arm_for(right, marks, w, &|f| natural(d, p, f, HELD), pole, HELD, Some(d), toward);
    let (d, p) = rolled(right, marks, w, arm.dir, arm.palm, arm.pole, 0.5 * (ta[0] + tb[0]));
    Some((w, d, p, arm.pole))
}

/// (dir, palm) of the hand rolled about its own length until its forearm twists `target` degrees.
fn rolled(
    right: bool,
    marks: &Marks,
    wrist: DVec3,
    d: DVec3,
    p: DVec3,
    pole: Option<DVec3>,
    target: f64,
) -> (DVec3, DVec3) {
    let (d, mut p) = (unit_or(d), p);
    for _ in 0..4 {
        let err = target - twisted(right, marks, wrist, d, p, pole)[0];
        let err = py_mod(err + 180.0, 360.0) - 180.0;
        if err.abs() < 0.5 {
            break;
        }
        p = turned(p, d, if right { err } else { -err }.to_radians()); // + is supination about the arm
    }
    (d, unit_or(square(p, d)))
}
