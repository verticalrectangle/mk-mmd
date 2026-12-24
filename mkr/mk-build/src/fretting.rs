//! Fretting: chord shapes as finger tables, single notes along a bass line, and the fingertip targets they give on a prop
//! card's neck.
//!
//! A SHAPE is a table of fingers: `finger -> [string, frets]` (string 1 = the highest ... n = the lowest of the card's n
//! strings, as players number them; `frets` = how many frets above the POSITION fret the finger presses, 0 = on it). The
//! position fret is the fret under the index finger's reach in the shape's own numbering: a power chord at 5 has its index
//! on fret 5 and its ring and little fingers on fret 7; the open chords are written for position 1. Strings no finger
//! presses are left alone (open or muted). Fingers a shape does not use hover over the board, relaxed. A finger given as
//! `[string, frets, "hover"]` hovers just over its string at that fret without pressing it (the finger that let go of a
//! note while an open string rings).
//!
//! A BASS LINE (`notes`, [`line`]) is a list of notes (clip seconds, MIDI pitch) that one fretting hand plays one at a time:
//! each note gets a string and fret ([`place`]: the least hand travel over the whole line, one finger per fret, open strings
//! allowed; a note written `[t, midi, string]` keeps to that string and `[t, midi, "index"]` to that finger, the player's
//! choice where the record shows it), and each change of note becomes a shape keyed at the note's time ([`hand_keys`]).
//!
//! NOTES AT ONE TIME ([`together`]): a double stop, an octave shape, sounded by one pick stroke through their strings (a
//! string the stroke crosses between them is muted) and held as one shape: `place` puts them at one position, each on a
//! string of its own under a finger of its own. A hand table may give `keys` beside `notes` ([`hand_states`]): the keyed
//! chords, and the line's notes between them.
//!
//! SLURS AND KEPT FINGERS (`notes.keep`, [`keep_keys`]): a note marked "pull" or "hammer" is sounded by the fretting hand
//! alone from the note before on its string. With `keep = true` every finger has a course of its own, as a player keeps
//! them: down behind a higher fret of its string, lifted clear when free, down just ahead of its note; a pull-off's finger
//! plucks its string as it leaves it, a hammer-on's falls from above ON the note.
//!
//! The card's `use.grip` entry of `type = "neck"` is in the prop's frame (metres): [`Neck`]. The NECK FRAME of a position
//! fret is a right-handed frame on the board: origin on the centre line under that fret's wire, x along the strings toward
//! the nut, z out of the board, y = z cross x. Grade A for strings, frets, fingers and times.

use crate::nums::{Table, float, float_or, floats, have, int, need, unit, unknown_keys, vec3, vec3_at, whole};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::{py_round, rint};
use mk_base::pyjson::{Repr, sorted};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const FINGERS: [&str; 4] = ["index", "middle", "ring", "little"];
/// m: a fret wire stands this far out of the board when the card does not say.
pub const FRET_HEIGHT: f64 = 0.0012;
/// A fingertip presses this share of the gap between two wires behind the wire it plays ...
pub const PRESS: f64 = 0.30;
/// ... and may sit anywhere between these shares of the gap (from the playing wire).
pub const PRESS_RANGE: (f64, f64) = (0.12, 0.70);
/// m: a hovering finger's pad stays this far over the top of its string.
pub const HOVER: f64 = 0.003;
/// The share of a keyed change's move the fingers take to ease off the strings, and to land again.
pub const LIFT: f64 = 0.25;
/// m: a "lift" finger's pad over the top of its string: free, seen to lift in a medium shot.
pub const LIFT_H: f64 = 0.010;
/// m: a "flick" finger's pad (a pull-off's, as it leaves the string it plucked): this far beside its string toward the
/// highest one (the floor side of a worn neck), and over it. Larger than life (a real one is about half), to be seen.
pub const FLICK: (f64, f64) = (0.011, 0.005);
/// m: a string's radius when the card does not say.
pub const STRING_RADIUS: f64 = 0.0006;

/// What a finger that does not simply press its string does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// Just over its string.
    Hover,
    /// [`LIFT_H`] over its string.
    Lift,
    /// Beside its string, toward the highest one.
    Flick,
    /// Pressing behind a higher finger on its string.
    Keep,
}

const MARKS: [(&str, Mark); 4] =
    [("hover", Mark::Hover), ("lift", Mark::Lift), ("flick", Mark::Flick), ("keep", Mark::Keep)];

impl Mark {
    fn name(self) -> &'static str {
        MARKS.iter().find(|m| m.1 == self).unwrap().0
    }

    /// Over the string, not pressing it.
    pub fn free(self) -> bool {
        self != Mark::Keep
    }
}

/// One finger of a shape: an index of [`FINGERS`], its string, its frets above the position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub finger: usize,
    pub string: i64,
    pub frets: i64,
    pub mark: Option<Mark>,
}

impl Place {
    pub fn hovers(&self) -> bool {
        self.mark.is_some_and(Mark::free)
    }
}

const fn at(finger: usize, string: i64, frets: i64) -> Place {
    Place { finger, string, frets, mark: None }
}

/// The named chords: their pressing fingers, and the open strings each lets ring (its standard voicing; the others are
/// muted).
const CHORDS: [(&str, &[Place], &[i64]); 9] = [
    ("power", &[at(0, 6, 0), at(2, 5, 2), at(3, 4, 2)], &[]), // root on the low E, fifth, octave
    ("power5", &[at(0, 5, 0), at(2, 4, 2), at(3, 3, 2)], &[]), // root on the A string
    ("E", &[at(0, 3, 0), at(1, 5, 1), at(2, 4, 1)], &[6, 2, 1]),
    ("A", &[at(0, 4, 1), at(1, 3, 1), at(2, 2, 1)], &[5, 1]),
    ("D", &[at(0, 3, 1), at(1, 1, 1), at(2, 2, 2)], &[4]),
    ("G", &[at(1, 6, 2), at(0, 5, 1), at(2, 1, 2)], &[4, 3, 2]),
    ("C", &[at(2, 5, 2), at(1, 4, 1), at(0, 2, 0)], &[3, 1]),
    ("Em", &[at(1, 5, 1), at(2, 4, 1)], &[6, 3, 2, 1]),
    ("Am", &[at(1, 4, 1), at(2, 3, 1), at(0, 2, 0)], &[5, 1]),
];

/// The names of the chords, as an error lists them.
pub fn chord_names() -> String {
    sorted(CHORDS.iter().map(|c| c.0))
}

/// A checked shape: a named chord or a table's fingers in the table's order.
#[derive(Clone, Debug)]
pub struct Chord {
    pub name: Option<&'static str>,
    pub fingers: Vec<Place>,
}

impl PartialEq for Chord {
    /// The same shape: the same name, or the same fingers in any order.
    fn eq(&self, o: &Chord) -> bool {
        self.name == o.name
            && self.fingers.len() == o.fingers.len()
            && self.fingers.iter().all(|p| o.fingers.contains(p))
    }
}

impl Chord {
    fn of(fingers: Vec<Place>) -> Chord {
        Chord { name: None, fingers }
    }

    /// The open strings a named chord lets ring.
    pub fn open(&self) -> &'static [i64] {
        CHORDS.iter().find(|c| Some(c.0) == self.name).map_or(&[], |c| c.2)
    }

    /// The fingers that press a string.
    pub fn pressing(&self) -> impl Iterator<Item = &Place> {
        self.fingers.iter().filter(|p| !p.hovers())
    }

    pub fn json(&self) -> Value {
        if let Some(name) = self.name {
            return name.into();
        }
        let row = |p: &Place| match p.mark {
            None => json!([p.string, p.frets]),
            Some(m) => json!([p.string, p.frets, m.name()]),
        };
        self.fingers.iter().map(|p| (FINGERS[p.finger].to_owned(), row(p))).collect::<Table>().into()
    }
}

/// A chord's name or a table `{finger: [string, frets]}` (or `[string, frets, mark]`) read for a neck of `strings` strings.
/// An error for an unknown name, finger, string or mark, or two pressing fingers on one string (but a "keep" one behind
/// another that presses it higher).
pub fn shape(chord: &Value, strings: usize) -> Result<Chord> {
    let n = strings as i64;
    let table = match chord {
        Value::String(s) => {
            let Some((name, fingers, _)) = CHORDS.iter().find(|c| c.0 == s) else {
                bail!("unknown chord {} (have {}); or give a table {{finger = [string, frets]}}", s.repr(), chord_names());
            };
            if fingers.iter().any(|p| p.string > n) {
                let s = s.repr();
                bail!("chord {s} is for six strings, the neck has {strings}: give a table {{finger = [string, frets]}}");
            }
            return Ok(Chord { name: Some(name), fingers: fingers.to_vec() });
        }
        Value::Object(t) if !t.is_empty() => t,
        _ => bail!("a chord is a name or a table {{finger = [string, frets]}}, got {}", chord.repr()),
    };
    let mut fingers: Vec<Place> = Vec::new();
    for (name, spec) in table {
        let Some(finger) = FINGERS.iter().position(|f| f == name) else {
            bail!("chord finger {} must be one of ('index', 'middle', 'ring', 'little')", name.repr());
        };
        let list = spec.as_array().map_or(&[][..], Vec::as_slice);
        let (Some(Ok(string)), Some(Ok(frets))) = (list.first().map(int), list.get(1).map(int)) else {
            bail!("chord {name} = {}: expected [string 1-{strings}, frets above the position fret]", spec.repr());
        };
        let mark = match list.get(2) {
            None | Some(Value::Null) => Ok(None),
            Some(m) => MARKS.iter().find(|k| m == k.0).map(|k| Some(k.1)).ok_or(()),
        };
        let (Ok(mark), true) = (mark, (1..=n).contains(&string) && frets >= 0 && list.len() <= 3) else {
            bail!(
                "chord {name} = {}: string must be 1..{strings}, the frets 0 or more, and a third element one of \
                 'hover', 'lift', 'flick', 'keep'",
                spec.repr()
            );
        };
        fingers.push(Place { finger, string, frets, mark });
    }
    for (i, p) in fingers.iter().enumerate().filter(|(_, p)| p.mark.is_none()) {
        if fingers[..i].iter().any(|q| q.mark.is_none() && q.string == p.string) {
            bail!("two fingers on one string in {}", chord.repr());
        }
    }
    for p in fingers.iter().filter(|p| p.mark == Some(Mark::Keep)) {
        if !fingers.iter().any(|q| !q.hovers() && q.string == p.string && q.frets > p.frets) {
            let name = FINGERS[p.finger];
            bail!(
                "chord {name} = {}: a 'keep' finger stays down behind another that presses its string at a higher fret, \
                 and none does",
                table[name].repr()
            );
        }
    }
    Ok(Chord::of(fingers))
}

/// `chord` eased off the strings: every finger of the shape hovering over its place, the hand otherwise as it is. A keyed
/// change passes through it on the way to the next shape.
pub fn lifted(chord: &Chord) -> Chord {
    Chord::of(chord.fingers.iter().map(|p| Place { mark: Some(Mark::Hover), ..*p }).collect())
}

/// One keyed change of a fretting hand: the frame it lands on, the frames it moves over, its value, and the values it
/// passes through at shares of the move (the shapes eased off the strings).
#[derive(Clone, Debug)]
pub struct Change<V> {
    pub land: f64,
    pub frames: f64,
    pub value: V,
    pub via: Vec<(f64, V)>,
}

/// (frame, value) keys of one channel of a fretting hand over its keyed changes: `first` its value from frame `start` (the
/// end of the settle). The shape before holds until the move starts (never before start + 0.5), the passing values follow
/// at their shares of the move and the next shape lands on its frame.
pub fn change_keys<V: Clone>(first: V, changes: &[Change<V>], start: f64) -> Vec<(f64, V)> {
    let mut out = vec![(start, first)];
    for c in changes {
        let t0 = (c.land - c.frames).max(start + 0.5);
        let before = out[out.len() - 1].1.clone();
        out.push((t0, before));
        if c.land > t0 {
            out.extend(c.via.iter().map(|(s, v)| (t0 + s * (c.land - t0), v.clone())));
        }
        out.push((c.land, c.value.clone()));
    }
    out
}

/// A string of the neck: its axis from the nut's slot to the saddle.
#[derive(Clone, Copy, Debug)]
pub struct StringLine {
    pub nut: DVec3,
    pub bridge: DVec3,
    pub radius: f64,
}

/// A card's neck in the prop's frame (metres).
#[derive(Clone, Debug)]
pub struct Neck {
    /// Unit: toward the nut; the lowest string to the highest; out of the board.
    pub along: DVec3,
    pub across: DVec3,
    pub normal: DVec3,
    /// The board's surface under each fret wire, 0 = the nut.
    pub frets: Vec<DVec3>,
    /// The place of every wire along `along`.
    pub wires: Vec<f64>,
    /// The lowest first.
    pub strings: Vec<StringLine>,
    pub fret_height: f64,
    /// The neck solid under the board: its width and depth at the nut and at the last fret, the superellipse's power.
    pub section: Option<([f64; 2], [f64; 2], f64)>,
    /// The MIDI pitch of each open string, the lowest first.
    pub tuning: Option<Vec<i64>>,
}

impl Neck {
    pub fn read(entry: &Table) -> Result<Neck> {
        let frame = need(entry, "frame")?.as_object().ok_or_else(|| anyhow!("the neck's `frame` is a table"))?;
        let axis = |k: &str| vec3_at(frame, k).map(unit);
        let (along, across, normal) = (axis("along")?, axis("across")?, axis("normal")?);
        let list = |k: &str| need(entry, k)?.as_array().ok_or_else(|| anyhow!("the neck's `{k}` is a list"));
        let frets = list("frets")?.iter().map(vec3).collect::<Result<Vec<_>>>()?;
        let string = |s: &Value| {
            let s = s.as_object().ok_or_else(|| anyhow!("a neck's string is a table {{nut, bridge, radius}}"))?;
            let radius = float_or(s, "radius", STRING_RADIUS)?;
            Ok(StringLine { nut: vec3_at(s, "nut")?, bridge: vec3_at(s, "bridge")?, radius })
        };
        let pair = |v: Vec<f64>| <[f64; 2]>::try_from(v).map_err(|_| anyhow!("the neck's section: [nut, last fret]"));
        let section = match have(entry, "section").and_then(Value::as_object) {
            None => None,
            Some(s) => Some((
                pair(floats(need(s, "width")?)?)?,
                pair(floats(need(s, "depth")?)?)?,
                float_or(s, "p", 2.6)?,
            )),
        };
        Ok(Neck {
            along,
            across,
            normal,
            wires: frets.iter().map(|p| p.dot(along)).collect(),
            frets,
            strings: list("strings")?.iter().map(string).collect::<Result<_>>()?,
            fret_height: float_or(entry, "fret_height", FRET_HEIGHT)?,
            section,
            tuning: have(entry, "tuning").and_then(Value::as_array).map(|t| t.iter().map(int).collect()).transpose()?,
        })
    }

    /// String 1 is the highest, n the lowest.
    pub fn string(&self, string: i64) -> Result<&StringLine> {
        let n = self.strings.len() as i64;
        if !(1..=n).contains(&string) {
            bail!("string {string} is not on the neck (1..{n})");
        }
        Ok(&self.strings[(n - string) as usize])
    }

    /// The point on a string at the along-coordinate `s`.
    pub fn string_point(&self, string: i64, s: f64) -> Result<DVec3> {
        let st = self.string(string)?;
        let (za, zb) = (st.nut.dot(self.along), st.bridge.dot(self.along));
        Ok(st.nut + (s - za) / (zb - za) * (st.bridge - st.nut))
    }

    fn last(&self) -> i64 {
        self.frets.len() as i64 - 1
    }
}

/// The neck frame at the position fret, in the prop frame: the board's point under that wire, and the axes (columns: along
/// toward the nut, z cross x, out of the board).
pub fn neck_frame(neck: &Neck, fret: i64) -> Result<(DVec3, DMat3)> {
    let n = neck.last();
    if !(0..=n).contains(&fret) {
        bail!("fret {fret} is not on the neck (0..{n})");
    }
    let z = unit(crate::nums::square(neck.normal, neck.along));
    Ok((neck.frets[fret as usize], DMat3::from_cols(neck.along, z.cross(neck.along), z)))
}

/// Where a fingertip goes, in the prop's frame.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub finger: usize,
    pub string: i64,
    /// The wire it plays.
    pub fret: i64,
    /// On the string, `press` of the gap behind the wire, at the height of the string pressed onto the wire; a finger over
    /// its string is over (or beside) it where it lies, unpressed.
    pub point: DVec3,
    /// The along-coordinates the pad may sit between.
    pub lo: f64,
    pub hi: f64,
    /// The string's.
    pub radius: f64,
    pub hover: bool,
}

/// The fingertip targets of `chord` with the index finger's position at `fret`, one per finger the shape uses. An error
/// when a finger would leave the neck or sit on the nut (positions start at 1).
pub fn finger_targets(neck: &Neck, chord: &Chord, fret: i64, press: f64) -> Result<Vec<Target>> {
    if fret < 1 {
        bail!("the position fret starts at 1 (fret 0 is the nut)");
    }
    let normal = neck.normal;
    let side = unit(crate::nums::square(neck.across, normal)); // across the board toward the highest string
    let one = |p: &Place| {
        let (k, n) = (fret + p.frets, neck.last());
        if k > n {
            bail!("{} would play fret {k}, the neck has {n}", FINGERS[p.finger]);
        }
        let k = k as usize;
        let (wire, gap) = (neck.wires[k], neck.wires[k - 1] - neck.wires[k]);
        let mut point = neck.string_point(p.string, wire + press * gap)?;
        let r = neck.string(p.string)?.radius;
        point += match p.mark {
            Some(Mark::Lift) => normal * (r + LIFT_H),
            Some(Mark::Flick) => normal * (r + FLICK.1) + side * FLICK.0,
            Some(Mark::Hover) => normal * (r + HOVER), // over the string as it lies (it rings open under the pad)
            // the pressed string lies on the wire's crown
            _ => normal * (neck.fret_height + r) - (point - neck.frets[k]).dot(normal) * normal,
        };
        Ok(Target {
            finger: p.finger,
            string: p.string,
            fret: k as i64,
            point,
            lo: wire + PRESS_RANGE.0 * gap,
            hi: wire + PRESS_RANGE.1 * gap,
            radius: r,
            hover: p.hovers(),
        })
    };
    chord.fingers.iter().map(one).collect()
}

/// (width, depth) of the neck solid at the along-coordinate `s` (linear between the nut and the last fret, held beyond): the
/// board's width and the depth from the board's surface to the back of the neck.
pub fn section_at(neck: &Neck, s: f64) -> Result<(f64, f64)> {
    let (w, d, _) = neck.section.ok_or_else(|| anyhow!("the card's neck has no `section`"))?;
    let (a, b) = (neck.wires[0], neck.wires[neck.wires.len() - 1]);
    let t = ((s - a) / (b - a)).clamp(0.0, 1.0);
    Ok((w[0] + t * (w[1] - w[0]), d[0] + t * (d[1] - d[0])))
}

/// The neck problem the grip solver takes (style "neck"), everything in the neck frame of the position fret (metres):
///
/// ```text
/// targets   [{finger, string, fret, point, x [lo, hi], radius}]: the pads' contact points and the range along the neck a
///           pad may sit in
/// strings   [[nut, bridge, radius]] per string (the lowest first)
/// section   {x [x_a, x_b], width [..], depth [..], p}: the neck solid below z = 0 over the span the hand can reach
/// frets     x of every fret wire (index 0 = the nut); fret_height; position (the fret)
/// slots     x of the `press` point of the frets p .. p + 3 (one finger per fret; null past the neck): where a free finger
///           hovers, and the thumb's place behind the index and middle fingers
/// ```
///
/// and that frame in the prop's frame.
pub fn solver_prop(neck: &Neck, chord: &Chord, fret: i64, press: f64) -> Result<(Table, (DVec3, DMat3))> {
    let (origin, r) = neck_frame(neck, fret)?;
    let o = origin.dot(r.x_axis);
    let to_n = |p: DVec3| (r.transpose() * (p - origin)).to_array();
    let targets: Vec<Value> = finger_targets(neck, chord, fret, press)?
        .iter()
        .map(|t| {
            json!({"finger": FINGERS[t.finger], "string": t.string, "fret": t.fret, "point": to_n(t.point),
                   "x": [t.lo - o, t.hi - o], "radius": t.radius})
        })
        .collect();
    let xs: Vec<f64> = neck.wires.iter().map(|z| z - o).collect();
    let n = neck.last();
    let slot = |k: i64| {
        let k = k as usize;
        xs[k] + press * (xs[k - 1] - xs[k])
    };
    let x_lo = xs[n.min(fret + 5) as usize] - 0.02; // the hand reaches 5 frets toward the body
    let x_hi = xs[(fret - 3).max(0) as usize] + 0.03; // and 3 toward the nut
    let ((wa, da), (wb, db)) = (section_at(neck, x_lo + o)?, section_at(neck, x_hi + o)?);
    let strings: Vec<Value> =
        neck.strings.iter().map(|s| json!([to_n(s.nut), to_n(s.bridge), s.radius])).collect();
    let slots: Vec<Option<f64>> = (fret..fret + 4).map(|k| (k <= n).then(|| slot(k))).collect();
    let prop = json!({
        "targets": targets, "strings": strings,
        "section": {"x": [x_lo, x_hi], "width": [wa, wb], "depth": [da, db], "p": neck.section.map(|s| s.2)},
        "frets": xs, "fret_height": neck.fret_height, "position": fret, "slots": slots,
    });
    let Value::Object(prop) = prop else { unreachable!() };
    Ok((prop, (origin, r)))
}

// ======================================================================================= bass lines: one note at a time

pub const NOTES_KEYS: [&str; 9] = ["lane", "times", "tuning", "from", "to", "octave", "min_db", "position", "keep"];
/// s: a hand moves to its next shape over this long before the note (the hand's `move` overrides) ...
pub const MOVE: f64 = 0.12;
/// ... and never over more than this share of the time since the note before.
const MOVE_SHARE: f64 = 0.75;
/// m of travel a shift of position costs on top of its length (stay put when it is all the same).
const SHIFT: f64 = 0.005;
/// m of travel an open string costs (a fretted note shows the line; an open one saves a shift).
const OPEN: f64 = 0.004;
/// m per string crossed (a tie-breaker).
const CROSS: f64 = 0.0005;
/// m per fret (prefer the lower of two equal places).
const LOW: f64 = 1e-5;
/// s (kept fingers): a finger comes down onto its note from [`LIFT_H`] over it this long before the note ...
const DOWN: f64 = 0.07;
/// ... a hammer-on's this long.
const FALL: f64 = 0.045;
/// s: a pull-off's finger lets go of its fret this long before the note, beside it ON the note ...
const FLICK_LEAD: f64 = 0.018;
/// ... and lifted clear this long after it: the flick held for two steps of a 12 pose take.
const FLICK_AFTER: f64 = 0.17;
/// s: a finger above a picked note on its string lets go this long before the note.
const RELEASE: f64 = 0.02;
/// s: the finger of a note on another string lifts this long after the next note.
const LET_GO: f64 = 0.07;
/// s: a free finger travels to its next place over at most this long.
const GLIDE: f64 = 0.25;

/// How a note is sounded by the fretting hand from the note before on its string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slur {
    /// Down to a lower fret or the open string.
    Pull,
    /// Up to a higher one.
    Hammer,
}

impl Slur {
    fn read(v: &Value) -> Option<Slur> {
        match v.as_str()? {
            "pull" => Some(Slur::Pull),
            "hammer" => Some(Slur::Hammer),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        if self == Slur::Pull { "pull" } else { "hammer" }
    }
}

/// A note of a line as it is written: its time, its pitch, how it is slurred, and the string and finger it is pinned to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Written {
    pub t: f64,
    pub midi: i64,
    pub slur: Option<Slur>,
    pub string: Option<i64>,
    pub finger: Option<usize>,
}

fn finger_named(v: &Value) -> Option<usize> {
    FINGERS.iter().position(|f| v == f)
}

/// The notes of a notes table in time order: `times` = [[t, midi], ...] (clip seconds, MIDI note numbers; after them an item
/// may carry a slur mark, the string it is played on and the finger that frets it), or `lane` = a note lane of the hits
/// file (`hits`, {lane: [{t, db, midi}]}), the hits at or above `min_db`; both inside `from`..`to` (clip seconds, both
/// included), every pitch rounded to a semitone after adding `octave` octaves.
pub fn notes_of(spec: &Value, hits: Option<&Table>) -> Result<Vec<Written>> {
    let Some(spec) = spec.as_object() else {
        let form = "a table {lane = \"bass_notes\" | times = [[t, midi], ...], tuning, from, to, octave}";
        bail!("notes = {}: {form}", spec.repr());
    };
    if let Some(bad) = unknown_keys(spec, &NOTES_KEYS).first() {
        bail!("notes: unknown key {} (have {})", bad.repr(), NOTES_KEYS.join(", "));
    }
    let (from, to) = (float_or(spec, "from", f64::NEG_INFINITY)?, float_or(spec, "to", f64::INFINITY)?);
    let octave = spec.get("octave").map_or(Some(0), whole).ok_or_else(|| {
        let v = spec["octave"].repr();
        anyhow!("notes: octave = {v}: a whole number of octaves (-1 plays the line an octave lower)")
    })?;
    let mut out: Vec<Written> = Vec::new();
    let mut add = |t: f64, midi: f64, slur, string, finger| {
        out.push(Written { t, midi: rint(midi + (12 * octave) as f64) as i64, slur, string, finger });
    };
    match (have(spec, "lane"), have(spec, "times")) {
        (None, Some(times)) => {
            for (i, item) in times.as_array().into_iter().flatten().enumerate() {
                let list = item.as_array().map_or(&[][..], Vec::as_slice);
                let (Some(Ok(t)), Some(Ok(midi))) = (list.first().map(float), list.get(1).map(float)) else {
                    bail!("notes: times[{i}] = {}: expected [t, midi]", item.repr());
                };
                let extra = &list[2..];
                let slurs: Vec<Slur> = extra.iter().filter_map(Slur::read).collect();
                let fingers: Vec<usize> = extra.iter().filter_map(finger_named).collect();
                let pins: Vec<i64> = extra.iter().filter_map(whole).collect();
                let most = slurs.len().max(fingers.len()).max(pins.len());
                if slurs.len() + fingers.len() + pins.len() != extra.len() || most > 1 {
                    bail!(
                        "notes: times[{i}] = {}: a third element says how the note is slurred from the one before on its \
                         string ('pull' or 'hammer'), the string it is played on (1 = the highest) or the finger that \
                         frets it ({}), one of each at most",
                        item.repr(),
                        FINGERS.join(", ")
                    );
                }
                add(t, midi, slurs.first().copied(), pins.first().copied(), fingers.first().copied());
            }
        }
        (Some(lane), None) => {
            let named = lane.repr();
            let Some(hits) = hits else {
                bail!("notes: lane {named} reads the [audio] hits file (write it with `mk timeline hits --notes`)");
            };
            let Some(rows) = lane.as_str().and_then(|l| hits.get(l)).and_then(Value::as_array) else {
                let mut have: Vec<&str> = hits.keys().map(String::as_str).collect();
                have.sort_unstable();
                bail!("notes: no lane {named} in the hits file (have {})", have.join(", "));
            };
            let min_db = have(spec, "min_db").map(float).transpose()?;
            for (i, h) in rows.iter().enumerate() {
                let number = |k: &str| h.get(k).and_then(Value::as_f64);
                let (Some(t), Some(midi)) = (number("t"), number("midi")) else {
                    bail!(
                        "notes: lane {named} hit {i} has no pitch ({{t, midi}}): give a note lane (`mk timeline hits \
                         --notes NAME=STEM:LO-HI`)"
                    );
                };
                if min_db.is_none_or(|least| number("db").is_some_and(|db| db >= least)) {
                    add(t, midi, None, None, None);
                }
            }
        }
        _ => bail!("notes: give `lane` (a note lane of the [audio] hits file) or `times` ([[t, midi], ...]), one of them"),
    }
    out.retain(|n| from - 1e-9 <= n.t && n.t <= to + 1e-9);
    out.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.midi.cmp(&b.midi)));
    if out.is_empty() {
        let end = |k: &str, d: &str| spec.get(k).map_or(d.to_owned(), |v| v.as_str().map_or(v.repr(), str::to_owned));
        bail!("notes: no note inside {}..{}", end("from", "-inf"), end("to", "inf"));
    }
    Ok(out)
}

/// The indices of the notes grouped by time: the notes of a group share their time (to the microsecond) and are sounded
/// together, one pick stroke through their strings; every other note is a group of its own.
pub fn together(notes: &[Written]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, n) in notes.iter().enumerate() {
        match out.last_mut() {
            Some(g) if (notes[g[0]].t - n.t).abs() <= 1e-6 => g.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
}

/// A note with its place on the neck.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    pub t: f64,
    pub midi: i64,
    /// 1 = the highest.
    pub string: i64,
    /// 0 = open.
    pub fret: i64,
    /// The fret under the index finger.
    pub position: i64,
    /// None on an open string.
    pub finger: Option<usize>,
    pub slur: Option<Slur>,
    /// The notes sounded together share their group's place in the line.
    pub group: Option<usize>,
    /// The arpeggio's number, for a note picked from a held chord ([`hand_states`]).
    pub held: Option<usize>,
}

/// The notes of a placed line as they are sounded, in time order: a note alone or the notes sounded together.
pub fn sounded(placed: &[Note]) -> impl Iterator<Item = &[Note]> {
    placed.chunk_by(|a, b| a.group.is_some() && a.group == b.group)
}

/// The MIDI pitch of every open string, the lowest first: the notes table's `tuning`, else the card's.
pub fn tuning_of(spec: &Table, neck: &Neck) -> Result<Vec<i64>> {
    let n = neck.strings.len();
    let tuning = match have(spec, "tuning") {
        None => neck.tuning.clone().ok_or_else(|| {
            anyhow!(
                "notes: give `tuning` (the MIDI pitch of each of the {n} open strings, the lowest first, e.g. [28, 33, 38, \
                 43] for a bass): the card has none"
            )
        })?,
        Some(v) => v
            .as_array()
            .and_then(|a| a.iter().map(|x| int(x).ok()).collect::<Option<Vec<_>>>())
            .ok_or_else(|| anyhow!("notes: tuning = {}: MIDI note numbers, the lowest string first", v.repr()))?,
    };
    if tuning.len() != n {
        bail!("notes: tuning has {} strings, the neck {n}", tuning.len());
    }
    Ok(tuning)
}

fn listed(notes: &[&Written]) -> String {
    let first: Vec<String> = notes.iter().take(6).map(|n| format!("t {:.3} (MIDI {})", n.t, n.midi)).collect();
    first.join(", ") + if notes.len() > 6 { " ..." } else { "" }
}

/// Where a fretting hand plays each note of a line. `tuning` is the open strings' MIDI pitches (the lowest first), `wires`
/// the along-coordinate of every wire (0 = the nut). One finger per fret: a note on fret f at position p is played by finger
/// f - p, so p is f - 3 .. f; an open string leaves the position as it is. `position` is the lowest the hand may go (a line
/// kept up the neck, near the body), so a fretted note there is on that fret or higher. The places minimise, over the whole
/// line (dynamic programming), the hand's travel along the neck plus [`SHIFT`] for every shift, [`OPEN`] for every open
/// string, [`CROSS`] per string crossed and [`LOW`] per fret. A slurred note is on the string of the note before at the
/// same position; a pinned one on its string and under its finger. `groups` ([`together`]; None: every note alone) are the
/// notes sounded together: one position for them, a string and a finger of its own for each, the travel measured from the
/// group's first note.
pub fn place(
    notes: &[Written],
    tuning: &[i64],
    wires: &[f64],
    position: i64,
    groups: Option<&[Vec<usize>]>,
) -> Result<Vec<Note>> {
    let (n_frets, ns) = (wires.len() as i64 - 1, tuning.len() as i64);
    if n_frets < 4 {
        bail!("a neck with fewer than four frets cannot be played one finger per fret");
    }
    let (lo, hi) = (*tuning.iter().min().unwrap(), *tuning.iter().max().unwrap() + n_frets);
    let bad: Vec<&Written> = notes.iter().filter(|n| !(lo..=hi).contains(&n.midi)).collect();
    if !bad.is_empty() {
        bail!(
            "notes not on the neck (MIDI {lo}..{hi} with tuning {tuning:?}): {}; shift the line with `octave` or leave them \
             out with `from` / `to`",
            listed(&bad)
        );
    }
    let pos = position;
    if !(1..=n_frets).contains(&pos) {
        bail!("position {position}: a fret of the neck, 1..{n_frets}");
    }
    #[derive(Clone, Copy)]
    struct Spot {
        string: i64,
        fret: i64,
        position: i64,
    }
    let mut spots: Vec<Vec<Spot>> = Vec::with_capacity(notes.len());
    for n in notes {
        let mut c = Vec::new();
        for (i, open) in tuning.iter().enumerate() {
            let (fret, string) = (n.midi - open, ns - i as i64);
            let positions = match fret {
                0 => pos..=n_frets,
                f if pos <= f && f <= n_frets => pos.max(f - 3)..=f,
                _ => continue,
            };
            c.extend(positions.map(|position| Spot { string, fret, position }));
        }
        spots.push(c);
    }
    let said = |n: &Written| format!("note at t {:.3} (MIDI {})", n.t, n.midi);
    for (n, c) in notes.iter().zip(&mut spots) {
        let Some(pin) = n.string else { continue };
        if !(1..=ns).contains(&pin) {
            bail!("{} is pinned to string {pin}: the neck has strings 1..{ns}", said(n));
        }
        c.retain(|c| c.string == pin);
        if c.is_empty() {
            bail!("{} is pinned to string {pin}: it is not on that string from position {pos} up", said(n));
        }
    }
    for (n, c) in notes.iter().zip(&mut spots) {
        let Some(finger) = n.finger else { continue };
        c.retain(|c| c.fret > 0 && c.fret - c.position == finger as i64);
        if c.is_empty() {
            bail!(
                "{} is pinned to the {} finger: no fret of its string puts it under that finger from position {pos} up",
                said(n),
                FINGERS[finger]
            );
        }
    }
    let low: Vec<&Written> = notes.iter().zip(&spots).filter(|(_, c)| c.is_empty()).map(|(n, _)| n).collect();
    if !low.is_empty() {
        bail!(
            "notes with no string and fret from position {pos} up: {}; lower `position`, or shift the line with `octave`",
            listed(&low)
        );
    }
    for (k, n) in notes.iter().enumerate() {
        let Some(slur) = n.slur else { continue };
        if k == 0 || (n.midi < notes[k - 1].midi) != (slur == Slur::Pull) || n.midi == notes[k - 1].midi {
            bail!(
                "{} is marked '{}': a pull-off goes down from the note before on its string, a hammer-on up, and the first \
                 note of a line is picked",
                said(n),
                slur.name()
            );
        }
    }
    let alone: Vec<Vec<usize>>;
    let units: &[Vec<usize>] = match groups {
        Some(g) => g,
        None => {
            alone = (0..notes.len()).map(|k| vec![k]).collect();
            &alone
        }
    };
    for (i, g) in units.iter().enumerate() {
        let k = if g.len() > 1 {
            g.iter().copied().find(|&k| notes[k].slur.is_some())
        } else {
            (i > 0 && units[i - 1].len() > 1 && notes[g[0]].slur.is_some()).then_some(g[0])
        };
        if let Some(k) = k {
            bail!(
                "{} is marked '{}': notes sounded together are picked, and a slurred note follows one note alone on its \
                 string",
                said(&notes[k]),
                notes[k].slur.unwrap().name()
            );
        }
    }
    // the places of a group: one position, a string and a finger each
    let chords = |g: &[usize]| -> Result<Vec<Vec<Spot>>> {
        let mut out: Vec<Vec<Spot>> = vec![Vec::new()];
        for &k in g {
            let mut next = Vec::new();
            for had in &out {
                for c in &spots[k] {
                    let fits = had.iter().all(|h| {
                        h.position == c.position && h.string != c.string && (h.fret == 0 || c.fret == 0 || h.fret != c.fret)
                    });
                    if fits {
                        next.push(had.iter().copied().chain([*c]).collect());
                    }
                }
            }
            out = next;
        }
        if out.is_empty() {
            let midi: Vec<String> = g.iter().map(|&k| format!("MIDI {}", notes[k].midi)).collect();
            bail!(
                "notes at t {:.3} ({}) are sounded together: no position from {pos} up plays them on strings of their own, \
                 a finger each",
                notes[g[0]].t,
                midi.join(", ")
            );
        }
        Ok(out)
    };
    let places: Vec<Vec<Vec<Spot>>> = units.iter().map(|g| chords(g)).collect::<Result<_>>()?;
    let own = |cc: &Vec<Spot>| cc.iter().map(|c| if c.fret == 0 { OPEN } else { 0.0 } + LOW * c.fret as f64).sum::<f64>();
    let step = |a: Spot, b: Spot| {
        (wires[a.position as usize] - wires[b.position as usize]).abs()
            + if a.position != b.position { SHIFT } else { 0.0 }
            + CROSS * (a.string - b.string).abs() as f64
    };
    let mut cost: Vec<f64> = places.first().map_or_else(Vec::new, |p| p.iter().map(own).collect());
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(units.len());
    for i in 1..units.len() {
        let n = &notes[units[i][0]];
        let mut from = Vec::with_capacity(places[i].len());
        let mut next = Vec::with_capacity(places[i].len());
        for cc in &places[i] {
            let b = cc[0];
            let mut best = (f64::INFINITY, 0);
            for (j, (a, c)) in places[i - 1].iter().zip(&cost).enumerate() {
                let a = a[0];
                if n.slur.is_some() && (a.string != b.string || a.position != b.position) {
                    continue; // one string, one hand: both notes under the fingers
                }
                let t = step(a, b) + c;
                if t < best.0 {
                    best = (t, j);
                }
            }
            from.push(best.1);
            next.push(best.0 + own(cc));
        }
        if !next.iter().any(|c| c.is_finite()) {
            bail!(
                "{} is marked '{}': no string plays it and the note before under one hand (from position {pos} up)",
                said(n),
                n.slur.map_or("", Slur::name)
            );
        }
        back.push(from);
        cost = next;
    }
    let mut j = (0..cost.len()).fold(0, |b, j| if cost[j] < cost[b] { j } else { b });
    let mut path = vec![j];
    for b in back.iter().rev() {
        j = b[j];
        path.push(j);
    }
    path.reverse();
    let mut out = vec![None; notes.len()];
    for (gi, ((g, cc), j)) in units.iter().zip(&places).zip(path).enumerate() {
        for (&k, c) in g.iter().zip(&cc[j]) {
            out[k] = Some(Note {
                t: notes[k].t,
                midi: notes[k].midi,
                string: c.string,
                fret: c.fret,
                position: c.position,
                finger: (c.fret > 0).then(|| (c.fret - c.position) as usize),
                slur: notes[k].slur,
                group: (g.len() > 1).then_some(gi),
                held: None,
            });
        }
    }
    Ok(out.into_iter().flatten().collect())
}

/// One shape of a fretting hand: `chord` at position `fret` in place at clip time `t` (None: from the start), reached over
/// `travel` seconds before it.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub t: Option<f64>,
    pub fret: i64,
    pub chord: Chord,
    pub travel: f64,
}

/// The fretting hand's shapes along a placed line, the first the shape the hand starts in. On an open string the finger of
/// the note before lets go and hovers where it was (the index over the open string when that finger is not under the hand
/// any more). Notes sounded together are one shape, a finger on each. A note that needs no change makes no key; `travel`
/// (the seconds the hand takes to the next shape) is cut to [`MOVE_SHARE`] of the time since the note before, so the hand
/// leaves a note after it sounded.
pub fn hand_keys(placed: &[Note], travel: f64) -> Vec<State> {
    let mut keys: Vec<State> = Vec::new();
    let (mut last, mut before): (Option<(i64, i64)>, Option<f64>) = (None, None);
    let hover = |finger, string, frets| Chord::of(vec![Place { finger, string, frets, mark: Some(Mark::Hover) }]);
    for u in sounded(placed) {
        let n = &u[0];
        let p = n.position;
        let pressed: Vec<Place> = u.iter().filter_map(|x| Some(at(x.finger?, x.string, x.fret - p))).collect();
        let chord = if let Some(x) = u.iter().find(|x| x.fret > 0) {
            last = Some((x.string, x.fret));
            Chord::of(pressed)
        } else if let Some((string, fret)) = last.filter(|(_, f)| (0..=3).contains(&(f - p))) {
            hover((fret - p) as usize, string, fret - p)
        } else {
            hover(0, n.string, 0)
        };
        if keys.last().is_none_or(|k| k.fret != p || k.chord != chord) {
            let mv = before.map_or(travel, |t| travel.min(MOVE_SHARE * (n.t - t)));
            keys.push(State { t: Some(n.t), fret: p, chord, travel: py_round(mv, 4) });
        }
        before = Some(n.t);
    }
    keys
}

/// The fretting hand's shapes along a placed line played as a player keeps the fingers (`notes.keep`), the first the shape
/// the hand starts in. Every finger has a course of its own, and every moment one of them changes is a key of the whole
/// hand, each finger as it last was:
///
/// - a fretted note's finger is lifted over its place [`DOWN`] s before the note ([`FALL`] before a hammer-on) and presses
///   ON it; it stays down while the line stays on its string at or above its fret ("keep" behind a higher finger);
/// - when the next note is lower on the same string (a pull-off to it, or a picked one), its finger comes down with this
///   note, behind it: the first finger down under the third before a pull-off to it;
/// - a finger above the note on its string lets go before the note sounds: a pull-off's plucks the string as it leaves it,
///   "flick" ON the note, lifted [`FLICK_AFTER`] s later; any other lifts [`RELEASE`] s before;
/// - a finger on another string lifts [`LET_GO`] s after the note;
/// - a free finger stays lifted over its last place (over its first note's before it plays); a finger the line never uses has
///   no place (the grip solver's own hover);
/// - notes sounded together are one shape: their fingers go down together ON them, and none lets go of its string for
///   another of them.
///
/// Each time is cut to the middle of the gap to the note before or after. On a change of position the fingers that do not
/// play the note let go at it. A key's move is its change's, never more than 0.9 of the time since the key before.
pub fn keep_keys(placed: &[Note]) -> Vec<State> {
    #[derive(Clone, Copy, PartialEq)]
    enum Doing {
        Press,
        Lift,
        Flick,
    }
    type Course = Option<(Doing, i64, i64)>; // what the finger does, its string, its fret
    #[derive(Default)]
    struct Plan {
        course: [Vec<(f64, Course, f64)>; 4],
        now: [Course; 4],
    }
    impl Plan {
        fn put(&mut self, f: usize, t: f64, to: Course, mv: f64) {
            let seq = &mut self.course[f];
            while seq.last().is_some_and(|k| k.0 >= t - 1e-6) {
                seq.pop(); // a later decision replaces what was planned from then on
            }
            seq.push((t, to, mv));
            self.now[f] = to;
        }
    }
    let Some(first) = placed.first() else { return Vec::new() };
    let mut plan = Plan::default();
    for n in placed {
        if let Some(f) = n.finger
            && plan.now[f].is_none()
        {
            plan.now[f] = Some((Doing::Lift, n.string, n.fret));
        }
    }
    let start = plan.now;
    let units: Vec<&[Note]> = sounded(placed).collect();
    for (i, u) in units.iter().enumerate() {
        let n = &u[0];
        let prev = i.checked_sub(1).map(|i| &units[i][0]);
        let next = units.get(i + 1).map(|u| &u[0]);
        let alone = u.len() == 1 && units.get(i + 1).is_none_or(|u| u.len() == 1);
        let mine = |f: usize| u.iter().any(|x| x.finger == Some(f));
        let after = next.map_or(f64::INFINITY, |x| 0.5 * (x.t - n.t));
        let ahead = |lead: f64| prev.map_or(n.t - lead, |p| (n.t - lead).max(0.5 * (p.t + n.t)));
        if prev.is_some_and(|p| p.position != n.position) {
            for g in (0..4).filter(|&g| !mine(g)) {
                if plan.now[g].is_some() {
                    plan.put(g, n.t, None, DOWN); // a shift: the others let go at the note
                }
            }
        }
        for x in *u {
            for g in 0..4 {
                let Some((Doing::Press, string, fret)) = plan.now[g] else { continue };
                if string != x.string || fret <= x.fret {
                    continue; // only those above the note on its string
                }
                let pulled = |p: &Note| p.finger == Some(g) && p.fret == fret;
                if x.slur == Some(Slur::Pull) && prev.is_some_and(pulled) {
                    plan.put(g, n.t, Some((Doing::Flick, string, fret)), FLICK_LEAD);
                    plan.put(g, n.t + FLICK_AFTER.min(1.2 * after), Some((Doing::Lift, string, fret)), GLIDE);
                } else {
                    plan.put(g, n.t, Some((Doing::Lift, string, fret)), RELEASE);
                }
            }
        }
        let mut press = |f: usize, string: i64, fret: i64, lead: f64| {
            if plan.now[f] != Some((Doing::Press, string, fret)) {
                plan.put(f, ahead(lead), Some((Doing::Lift, string, fret)), GLIDE);
                plan.put(f, n.t, Some((Doing::Press, string, fret)), lead);
            }
        };
        for x in *u {
            if let Some(f) = x.finger {
                press(f, x.string, x.fret, if x.slur == Some(Slur::Hammer) { FALL } else { DOWN });
            }
        }
        if let Some(x) = next.filter(|_| alone)
            && x.string == n.string
            && 0 < x.fret
            && x.fret < n.fret
            && x.position == n.position
            && let Some(f) = x.finger
        {
            press(f, n.string, x.fret, DOWN); // the next note below on this string: down now
        }
        for g in (0..4).filter(|&g| !mine(g)) {
            if let Some((Doing::Press, string, fret)) = plan.now[g]
                && u.iter().all(|x| x.string != string)
            {
                plan.put(g, n.t + LET_GO.min(after), Some((Doing::Lift, string, fret)), GLIDE);
            }
        }
    }
    let chord_of = |states: &[Course; 4], p: i64| -> Vec<Place> {
        let mut out = Vec::new();
        for (finger, st) in states.iter().enumerate() {
            let Some((kind, string, fret)) = *st else { continue };
            if !(0..=3).contains(&(fret - p)) {
                continue;
            }
            let behind = || {
                states.iter().flatten().any(|o| o.0 == Doing::Press && o.1 == string && o.2 > fret)
            };
            let mark = match kind {
                Doing::Press => behind().then_some(Mark::Keep),
                Doing::Lift => Some(Mark::Lift),
                Doing::Flick => Some(Mark::Flick),
            };
            out.push(Place { finger, string, frets: fret - p, mark });
        }
        out
    };
    // nothing on the strings (open notes only): the index over the string
    let held = |tau: f64, chord: Vec<Place>| {
        if !chord.is_empty() {
            return Chord::of(chord);
        }
        let u = units[units.partition_point(|u| u[0].t <= tau + 1e-6).saturating_sub(1)];
        Chord::of(vec![Place { finger: 0, string: u[0].string, frets: 0, mark: Some(Mark::Lift) }])
    };
    let p0 = first.position;
    let chord = held(f64::NEG_INFINITY, chord_of(&start, p0));
    let mut keys = vec![State { t: Some(first.t), fret: p0, chord, travel: 0.0 }];
    // every change's rounded time and the seconds it takes
    let mut times: Vec<(f64, f64)> =
        plan.course.iter().flatten().map(|(t, _, mv)| (py_round(*t, 4), *mv)).collect();
    times.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (mut done, mut states) = ([0; 4], start);
    let mut last = None;
    for same in times.chunk_by(|a, b| a.0 == b.0) {
        let (tau, mut mv) = same[0]; // the position and every finger as it last was at the key's time
        let p = placed[placed.partition_point(|n| n.t <= tau + 1e-4).saturating_sub(1)].position;
        for f in 0..4 {
            while let Some((_, to, _)) = plan.course[f].get(done[f]).filter(|k| py_round(k.0, 4) <= tau) {
                states[f] = *to;
                done[f] += 1;
            }
        }
        let chord = held(tau, chord_of(&states, p));
        let before = &keys[keys.len() - 1];
        if before.fret == p && before.chord == chord {
            continue;
        }
        if let Some(last) = last {
            mv = mv.min(0.9 * (tau - last));
        }
        keys.push(State { t: Some(tau), fret: p, chord, travel: py_round(mv, 4) });
        last = Some(tau);
    }
    keys
}

/// A bass line on a card's neck: the placed notes, the hand's keys ([`hand_keys`], or [`keep_keys`] with `keep = true`) and
/// the notes as written, in the placed notes' order. `hits` is the hits file's lanes when the table names a `lane`. A
/// slurred note needs `keep`: the fretting fingers play it.
pub fn line(spec: &Value, neck: &Neck, hits: Option<&Table>, travel: f64) -> Result<(Vec<Note>, Vec<State>, Vec<Written>)> {
    let notes = notes_of(spec, hits)?;
    let none = Table::new();
    let table = spec.as_object().unwrap_or(&none);
    let position = table.get("position").map_or(Some(1), whole).ok_or_else(|| {
        anyhow!("notes: position = {}: a whole fret number (the lowest the index finger goes)", table["position"].repr())
    })?;
    let keep = table.get("keep").map_or(Some(false), Value::as_bool).ok_or_else(|| {
        anyhow!("notes: keep = {}: true (the fingers kept as a player keeps them) or false", table["keep"].repr())
    })?;
    if !keep && notes.iter().any(|n| n.slur.is_some()) {
        bail!(
            "notes: a slurred note ([t, midi, \"pull\"] or \"hammer\") is played by the fretting fingers alone, kept as a \
             player keeps them: give keep = true"
        );
    }
    let groups = have(table, "times").map(|_| together(&notes)).filter(|g| g.iter().any(|g| g.len() > 1));
    let placed = place(&notes, &tuning_of(table, neck)?, &neck.wires, position, groups.as_deref())?;
    let keys = if keep { keep_keys(&placed) } else { hand_keys(&placed, travel) };
    Ok((placed, keys, notes))
}

/// The shapes of a fretting hand over time as the pose stage solves and keys them, and the placed notes of its line.
///
/// `h` is the hand's table: `notes` (a bass line, [`line`]: one finger per note, the first note's shape from the start), else
/// `fret` and `chord` at the start and `keys` = [{t, fret, chord, move}] (a key without fret or chord keeps the one before;
/// without both in the table the first key is the start). `notes` beside `keys` plays the line between the keyed chords (a
/// rhythm part's chords and a lead's fills on one hand); a run of notes no key comes between whose every note is pinned to
/// its string and sounded there by the chord in place ([`plays`]) is an arpeggio: it makes no key, the hand holds the chord,
/// and each of its notes carries the run's number (its strings ring on together). A move defaults to the hand's `move`.
pub fn hand_states(h: &Table, neck: &Neck, hits: Option<&Table>) -> Result<(Vec<State>, Option<Vec<Note>>)> {
    let travel = float_or(h, "move", MOVE)?;
    let strings = neck.strings.len();
    if let (Some(notes), None) = (have(h, "notes"), have(h, "keys")) {
        if have(h, "fret").is_some() || have(h, "chord").is_some() {
            bail!("`notes` chooses the string and fret of every note: leave out fret, chord and keys");
        }
        let (placed, mut keys, _) = line(notes, neck, hits, travel)?;
        (keys[0].t, keys[0].travel) = (None, 0.0);
        return Ok((keys, Some(placed)));
    }
    let mut keys: Vec<(f64, &Table)> = Vec::new();
    for k in have(h, "keys").and_then(Value::as_array).into_iter().flatten() {
        let k = k.as_object().ok_or_else(|| anyhow!("keys: {} is not a table {{t, fret, chord, move}}", k.repr()))?;
        keys.push((float(need(k, "t")?)?, k));
    }
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    let whole_shape = |t: &Table| -> Result<Option<(i64, Chord)>> {
        match (have(t, "fret"), have(t, "chord")) {
            (Some(f), Some(c)) => Ok(Some((int(f)?, shape(c, strings)?))),
            _ => Ok(None),
        }
    };
    let (start, later) = match (whole_shape(h)?, keys.first()) {
        (Some(s), _) => (s, &keys[..]),
        (None, Some((_, k))) if whole_shape(k)?.is_some() => (whole_shape(k)?.unwrap(), &keys[1..]),
        _ => bail!("a neck grip needs `fret` and `chord` (or keys that start with both), or `notes`"),
    };
    let mut states = vec![State { t: None, fret: start.0, chord: start.1, travel: 0.0 }];
    for (t, k) in later {
        let last = &states[states.len() - 1];
        let fret = k.get("fret").map_or(Ok(last.fret), int)?;
        let chord = k.get("chord").map_or_else(|| Ok(last.chord.clone()), |c| shape(c, strings))?;
        states.push(State { t: Some(*t), fret, chord, travel: float_or(k, "move", travel)? });
    }
    let Some(notes) = have(h, "notes") else { return Ok((states, None)) };
    if notes.get("keep").is_some_and(crate::nums::truthy) {
        bail!("`notes` beside `keys` plays a line between keyed chords, one shape a note: leave out keep");
    }
    let (mut placed, _, written) = line(notes, neck, hits, travel)?;
    let marks: Vec<f64> = states[1..].iter().filter_map(|s| s.t).collect();
    let mut played = Vec::new();
    let (mut from, mut run) = (0, 0);
    while from < placed.len() {
        let mut to = from + 1; // the runs of notes no key comes between
        while to < placed.len() && !marks.iter().any(|m| placed[to - 1].t < *m && *m <= placed[to].t) {
            to += 1;
        }
        let notes = &mut placed[from..to];
        // the chord in place: the last state at or before the run, the first of those at one time
        let mut inside = &states[0];
        for s in &states[1..] {
            if s.t.is_some_and(|t| t <= notes[0].t + 1e-6 && inside.t.is_none_or(|b| t > b)) {
                inside = s;
            }
        }
        let holds = |(n, w): (&Note, &Written)| w.string.is_some() && plays(&inside.chord, inside.fret, n);
        if notes.iter().zip(&written[from..to]).all(holds) {
            notes.iter_mut().for_each(|n| n.held = Some(run)); // the hand holds the chord, the pick picks its strings
        } else {
            played.extend(hand_keys(notes, travel));
        }
        (from, run) = (to, run + 1);
    }
    states.extend(played);
    states[1..].sort_by(|a, b| a.t.unwrap_or(0.0).total_cmp(&b.t.unwrap_or(0.0)));
    Ok((states, Some(placed)))
}

/// True when the shape `chord` at position `fret` sounds a placed note where it is: a pressing finger on the note's string
/// at the note's fret, or the note on an open string no pressing finger holds.
pub fn plays(chord: &Chord, fret: i64, note: &Note) -> bool {
    let held: HashMap<i64, i64> = chord.pressing().map(|p| (p.string, fret + p.frets)).collect();
    held.get(&note.string).copied().unwrap_or(0) == note.fret
}
