//! Strumming and picking: which strokes a pick hand makes and where its pick tip is at every moment.
//!
//! A STROKE is one pass of the pick across the strings: a strike time `t` (clip seconds: the pick meets the first string), a
//! direction (down: across the strings from the lowest to the highest) and an amplitude. The pick tip's place is `u` along
//! the strum axis (metres from the strum centre, + the down stroke's way) and `h` above the string plane (- pressed into
//! the strings), both measured from the REST pose of the grip, so a hand that is not strumming has u = h = 0.
//!
//! ```text
//! t - lead              the pick leaves the far side of the strings and accelerates ...
//! t                     ... meets the first string at the speed of the sweep ...
//! t .. t + attack       ... and sweeps across the strings at that speed (the audible spread of a strum, 60-90 ms)
//! t + attack + follow   leaves the last string and eases to the far side
//! ```
//!
//! Strokes that alternate share their turn-round, so a run of eighth notes is one continuous oscillation. A stroke in the
//! same direction as the one before first has to go back over the strings, and that return is lifted off them. After a pause
//! longer than `approach + retreat` the hand goes back to rest and comes in again. [`plan`] chooses the strokes from the
//! rhythm, [`path`] evaluates the tip's place over time.
//!
//! PICKING (`rhythm = "notes"`) plays one string per stroke: the notes of a bass line, each centred on its string (`c`) with
//! a narrow contact (`w`), small and strictly alternating, down first and again after a pause the hand rests in.
//!
//! FINGERSTYLE (`technique = "fingers"`) plays a bass line with REST STROKES: the index and middle fingers alternate (the
//! index first after a pause), each fingertip swinging from hovering over its note's string on the side toward the higher
//! strings, through the string toward the lower ones to rest on the next lower string; `t` is when the fingertip crosses
//! the string's axis. The hand's poses come from the grip style `pluck`, one STATION per string: [`pluck_keys`] says which
//! pose each finger is in and at which station the hand is at every moment. Grade A for the strokes, B for the paths.

use crate::fretting::{self as fr, Neck, Note};
use crate::nums::{Table, float, float_or, floats, full, have, need, smooth, square, unit, vec3, vec3_at};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g, sorted};
use mk_base::rng::Rng;
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::ops::Range;

/// The numbers of a hand's path.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// m: the full sweep of a normal stroke, centred on the strum centre.
    pub span: f64,
    /// m: how far the pick tip is pressed into the strings at the strike.
    pub depth: f64,
    /// m: how high above the strings the pick is at the far ends of the sweep.
    pub lift: f64,
    /// s: from the first string to the last (with the fingers: a rest stroke's swing).
    pub attack: f64,
    /// s: the run-up before the first string and the follow-through after the last.
    pub lead: f64,
    pub follow: f64,
    /// s: rest -> the first stroke's start, the last stroke's end -> rest.
    pub approach: f64,
    pub retreat: f64,
    /// m: how high the pick goes over the strings when it comes back for a stroke in the same direction.
    pub return_lift: f64,
    /// Amplitude and depth of an accented stroke (the first beat of a bar), and of an up stroke relative to a down one.
    pub accent_gain: f64,
    pub up_scale: f64,
    /// s: a strike this close to an accent time is accented.
    pub accent_window: f64,
    /// s: onsets closer than this are one stroke.
    pub min_gap: f64,
    /// Beats: how close to a beat or an offbeat a strike must be to take its direction from it.
    pub beat_tol: f64,
    /// The share of the sideways travel the hand makes by turning about the wrist.
    pub share: f64,
    /// m: a ghost stroke (one of the rhythm's that `hits` leaves out) passes this high over the strings ...
    pub ghost_lift: f64,
    /// ... on this share of a stroke's travel: the hand keeps time, the strings keep still.
    pub ghost_scale: f64,
    /// The share of the forearm's swing from the elbow the hand turns with (0: it stays square to the strings).
    pub swing: f64,
    /// How loose the wrist is: the hand falls behind the forearm and flicks through at the turn (0: stiff).
    pub loose: f64,
    /// A player's own unevenness in how far each stroke goes (0: a machine's strokes).
    pub human: f64,
    /// s (fingers): the finger rests on the next string at most this long, then lifts ...
    pub hold: f64,
    /// ... back to hovering over this long.
    pub recover: f64,
    /// s (fingers): the hand moves to another station over this long, done when the stroke that needs it starts.
    pub shift: f64,
    /// s (fingers): a gap this long between two notes starts the alternation again with the index.
    pub pause: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            span: 0.09,
            depth: 0.003,
            lift: 0.014,
            attack: 0.075,
            lead: 0.09,
            follow: 0.09,
            approach: 0.30,
            retreat: 0.30,
            return_lift: 0.022,
            accent_gain: 1.25,
            up_scale: 0.85,
            accent_window: 0.06,
            min_gap: 0.09,
            beat_tol: 0.22,
            share: 0.6,
            ghost_lift: 0.007,
            ghost_scale: 0.8,
            swing: 1.0,
            loose: 1.0,
            human: 1.0,
            hold: 0.25,
            recover: 0.12,
            shift: 0.12,
            pause: 0.8,
        }
    }
}

impl Params {
    /// Picking single strings: small strokes 13 mm either side of a string, the hand turning about the wrist, exact.
    fn pick(self) -> Params {
        Params {
            span: 0.026,
            depth: 0.002,
            lift: 0.006,
            attack: 0.012,
            lead: 0.05,
            follow: 0.05,
            approach: 0.25,
            retreat: 0.25,
            return_lift: 0.008,
            accent_gain: 1.15,
            up_scale: 1.0,
            min_gap: 0.05,
            share: 0.85,
            swing: 0.0,
            loose: 0.0,
            human: 0.0,
            ..self
        }
    }

    /// Rest strokes: a steady swing, as wide on an accent (the string's own amplitude is the strings' business).
    pub fn fingers(self) -> Params {
        Params { attack: 0.11, accent_gain: 1.0, up_scale: 1.0, min_gap: 0.05, ..self }
    }

    fn slots(&mut self) -> [(&'static str, &mut f64); 24] {
        [
            ("span", &mut self.span),
            ("depth", &mut self.depth),
            ("lift", &mut self.lift),
            ("attack", &mut self.attack),
            ("lead", &mut self.lead),
            ("follow", &mut self.follow),
            ("approach", &mut self.approach),
            ("retreat", &mut self.retreat),
            ("return_lift", &mut self.return_lift),
            ("accent_gain", &mut self.accent_gain),
            ("up_scale", &mut self.up_scale),
            ("accent_window", &mut self.accent_window),
            ("min_gap", &mut self.min_gap),
            ("beat_tol", &mut self.beat_tol),
            ("share", &mut self.share),
            ("ghost_lift", &mut self.ghost_lift),
            ("ghost_scale", &mut self.ghost_scale),
            ("swing", &mut self.swing),
            ("loose", &mut self.loose),
            ("human", &mut self.human),
            ("hold", &mut self.hold),
            ("recover", &mut self.recover),
            ("shift", &mut self.shift),
            ("pause", &mut self.pause),
        ]
    }

    /// These numbers with a table's own on top.
    pub fn with(mut self, own: &Table) -> Result<Params> {
        for (key, slot) in self.slots() {
            if let Some(v) = have(own, key) {
                *slot = float(v).map_err(|e| anyhow!("{key} = {e}"))?;
            }
        }
        Ok(self)
    }
}

/// A plucking finger's poses, in the order a rest stroke goes through them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    Hover,
    Cross,
    Rest,
}

impl Pose {
    pub fn name(self) -> &'static str {
        ["hover", "cross", "rest"][self as usize]
    }
}

/// m: the fingertip's place across from its string in each pose (+ toward the higher strings).
pub type Travel = [f64; 3];
pub const TRAVEL: Travel = [0.008, 0.0, -0.015];
/// s: the shortest move between stations.
const MIN_SHIFT: f64 = 0.04;
/// m: a picked string's contact half-width is its radius plus this (the pick's half thickness).
const CONTACT: f64 = 0.0005;
/// m per radian: a turn about the wrist that moves the tip less sideways than this is left out.
const TURN_MIN: f64 = 0.03;
/// The share of the turn's tip motion that goes sideways: no turn below the first, all above.
pub const TURN_SIDEWAYS: (f64, f64) = (0.5, 0.85);
/// s between two strikes -> the share of a stroke the wrist makes: fast strumming is the wrist's.
const WRIST: ([f64; 2], [f64; 2]) = ([0.10, 0.25], [0.5, 0.2]);
/// A loose wrist: the hand is this many s behind the forearm, by this many degrees at most, rounded over this many s.
const TRAIL: (f64, f64, f64) = (0.022, 14.0, 0.012);
/// The spread of one stroke's travel, of its slow drift, and how much of the drift the next stroke keeps.
const HUMAN: (f64, f64, f64) = (0.05, 0.06, 0.85);

/// The finger that plucks a rest stroke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pluck {
    Index,
    Middle,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    pub t: f64,
    pub down: bool,
    pub amp: f64,
    pub accent: bool,
    /// m: this stroke's own depth (a spec's), else the path's.
    pub depth: Option<f64>,
    /// Filled in by [`timing`].
    pub attack: f64,
    pub lead: f64,
    pub follow: f64,
    /// m: a picked string's place on the strum axis and the half-width of its contact (None: a strum, across them all).
    pub at: Option<(f64, f64)>,
    /// The picked string (1 = the highest).
    pub string: Option<i64>,
    pub finger: Option<Pluck>,
    /// The hand makes it over the strings: nothing is played.
    pub ghost: bool,
    /// Picked notes sounded together: the strings they ring (`string` the lowest).
    pub strings: Option<Vec<i64>>,
    /// Its spec's path numbers where they are not the hand's: picking in a hand that strums.
    pub own: Option<Box<Params>>,
}

impl Stroke {
    pub fn new(t: f64, down: bool, amp: f64) -> Stroke {
        Stroke {
            t,
            down,
            amp,
            accent: false,
            depth: None,
            attack: 0.0,
            lead: 0.0,
            follow: 0.0,
            at: None,
            string: None,
            finger: None,
            ghost: false,
            strings: None,
            own: None,
        }
    }

    /// + for a down stroke.
    pub fn dir(&self) -> f64 {
        if self.down { 1.0 } else { -1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Technique {
    Pick,
    Fingers,
}

/// True for a spec that picks single strings.
pub fn picking(spec: &Table) -> bool {
    spec.get("rhythm").is_some_and(|r| r == "notes")
}

/// The strum spec's own `technique`, else the card strum entry's (a bass's is "fingers"), else a pick.
pub fn technique(spec: &Table, entry: Option<&Table>) -> Result<Technique> {
    let t = have(spec, "technique").or_else(|| entry.and_then(|e| full(e, "technique")));
    match t.map(|t| (t, t.as_str())) {
        None | Some((_, Some("pick"))) => Ok(Technique::Pick),
        Some((_, Some("fingers"))) => Ok(Technique::Fingers),
        Some((t, _)) => bail!(
            "technique {}: \"fingers\" (rest strokes with the index and middle fingers, a bass line) or \"pick\"",
            t.repr()
        ),
    }
}

/// The path numbers of a spec: the defaults, picking's and the fingers' on top where they apply, then the spec's own.
pub fn params(spec: &Table, technique: Technique) -> Result<Params> {
    let mut p = Params::default();
    if picking(spec) {
        p = p.pick();
    }
    if technique == Technique::Fingers {
        p = p.fingers();
    }
    p.with(spec)
}

/// Cubic Hermite from p0 (start slope m0) to p1 (end slope m1) at t in 0..1.
pub fn hermite(p0: f64, m0: f64, p1: f64, m1: f64, t: f64) -> f64 {
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * p1 + (t3 - t2) * m1
}

// ======================================================================================================= which strokes

/// The beat nearest to `t` and the signed distance to it in beats (the spacing around that beat is the unit).
pub fn nearest_beat(t: f64, beats: &[f64]) -> Result<(usize, f64)> {
    if beats.len() < 2 {
        bail!("the timeline needs at least two beats");
    }
    let mut k = np::searchsorted(beats, t).min(beats.len() - 1);
    if k > 0 && (beats[k - 1] - t).abs() <= (beats[k] - t).abs() {
        k -= 1;
    }
    let (lo, hi) = (k.saturating_sub(1), (k + 1).min(beats.len() - 1));
    Ok((k, (t - beats[k]) / ((beats[hi] - beats[lo]) / (hi - lo) as f64)))
}

/// Which strikes go down: one on a beat does, one on the offbeat (half a beat later) goes up, any other (a sixteenth, a
/// pickup) alternates with the stroke before it (the first goes down).
pub fn directions(times: &[f64], beats: &[f64], beat_tol: f64) -> Result<Vec<bool>> {
    let mut out: Vec<bool> = Vec::with_capacity(times.len());
    for &t in times {
        let ph = nearest_beat(t, beats)?.1.abs();
        out.push(if ph <= beat_tol {
            true
        } else if (ph - 0.5).abs() <= beat_tol {
            false
        } else {
            !out.last().copied().unwrap_or(false)
        });
    }
    Ok(out)
}

/// Strike times on a grid of `per_beat` strokes per beat (2 = eighths) and each one's place in its beat (0 = on it), for
/// the grid's points inside t0..t1.
pub fn beat_grid(beats: &[f64], per_beat: usize, t0: f64, t1: f64) -> Result<Vec<(f64, usize)>> {
    if beats.len() < 2 || per_beat < 1 {
        bail!("a beat grid needs at least two beats and one stroke per beat");
    }
    let between = |b: &[f64]| {
        let (a, d) = (b[0], b[1] - b[0]);
        (0..per_beat).map(move |i| (a + i as f64 * d / per_beat as f64, i))
    };
    let last = (beats[beats.len() - 1], 0);
    let inside = |p: &(f64, usize)| p.0 >= t0 - 1e-9 && p.0 <= t1 + 1e-9;
    Ok(beats.windows(2).flat_map(between).chain([last]).filter(inside).collect())
}

/// What a strum follows.
#[derive(Clone, Debug, PartialEq)]
pub enum Rhythm {
    /// The timeline's onsets of a stem.
    Onsets(String),
    /// Strokes per bar of four beats.
    Beats(usize),
    Times(Vec<f64>),
    /// The bass line the fretting hand plays, one string per stroke.
    Notes,
}

/// `"onsets:other"`, `"beats:8"` (eight strokes per bar of four beats: eighths), a list of strike times or `"notes"`.
pub fn parse_rhythm(rhythm: &Value) -> Result<Rhythm> {
    if rhythm.is_array() {
        return Ok(Rhythm::Times(floats(rhythm)?));
    }
    let text = rhythm.as_str().unwrap_or("");
    if text == "notes" {
        return Ok(Rhythm::Notes);
    }
    match text.split_once(':') {
        Some(("onsets", stem)) if !stem.is_empty() => return Ok(Rhythm::Onsets(stem.to_owned())),
        Some(("beats", n)) if n.bytes().all(|b| b.is_ascii_digit()) => {
            if let Some(n) = n.parse::<usize>().ok().filter(|n| *n >= 4 && n % 4 == 0) {
                return Ok(Rhythm::Beats(n));
            }
        }
        _ => {}
    }
    bail!(
        "rhythm {}: expected \"onsets:<stem>\", \"beats:<strokes per bar: 4, 8, 16>\" (beats:8 = eighths), \"notes\" (the \
         fretting hand's bass line) or a list of times",
        rhythm.repr()
    )
}

/// A note as a pick plays it: when, where its string is on the strum axis and the half-width of the pick's contact with it,
/// its string, and all the strings of notes sounded together (the lowest first).
#[derive(Clone, Debug, PartialEq)]
pub struct PickNote {
    pub t: f64,
    pub c: f64,
    pub w: f64,
    pub string: i64,
    pub strings: Option<Vec<i64>>,
}

/// The strokes of one strum spec over a timeline (clip seconds), in time order:
///
/// ```text
/// rhythm   see [`parse_rhythm`]; "notes" plays the `notes` given ([`pick_notes`])
/// from, to the window (default the whole clip): only strikes inside it are played
/// accent   "downbeats" | "beats" | a list of times: strikes within `accent_window` of those are accented
/// hits     the same: only the strikes near those are PLAYED; the rhythm's others are ghost strokes, made over the strings
///          (the hand keeps its swing going on every eighth and meets the strings where the chords are)
/// seed     of the player's unevenness (how far each stroke goes, stroke to stroke and drifting; default 1)
/// + the path numbers accent_gain, up_scale, accent_window, min_gap, beat_tol, ghost_scale, human
/// ```
///
/// Directions come from the beat grid; picked notes alternate strictly, down first and down again after a pause long
/// enough for the hand to rest. Notes played with the fingers all go toward the lower strings and alternate the index and
/// middle fingers, the index first and again after a gap longer than `pause`. Strikes closer than `min_gap` are one stroke
/// (the earlier). `hand` is the first spec of the hand (whose path numbers the hand's path takes): when one picks and the
/// other strums, every stroke of this spec carries its own.
pub fn plan(
    spec: &Table,
    technique: Technique,
    timeline: &Value,
    duration: Option<f64>,
    notes: Option<&[PickNote]>,
    hand: Option<&Table>,
) -> Result<Vec<Stroke>> {
    let p = params(spec, technique)?;
    let own = hand.filter(|h| picking(h) != picking(spec)).map(|_| Box::new(p.clone()));
    let fingers = technique == Technique::Fingers;
    let (beats, downbeats) = mk_base::timeline::beats(timeline);
    let t0 = float_or(spec, "from", f64::NEG_INFINITY)?;
    let t1 = float_or(spec, "to", duration.unwrap_or(f64::INFINITY))?;
    let said = spec.get("rhythm").cloned().unwrap_or_else(|| "beats:8".into());
    let rhythm = parse_rhythm(&said)?;
    if fingers && rhythm != Rhythm::Notes {
        bail!(
            "technique \"fingers\" plucks a bass line one note at a time: give rhythm = \"notes\" (the fretting hand's \
             `notes`), or technique = \"pick\" to play rhythm = {}",
            said.repr()
        );
    }
    let mut picked: Vec<&PickNote> = Vec::new();
    let mut strikes: Vec<(f64, usize)> = match &rhythm {
        Rhythm::Onsets(stem) => {
            let all = timeline.get("onsets").and_then(Value::as_object);
            let Some(on) = all.and_then(|a| have(a, stem)) else {
                let have = sorted(all.into_iter().flat_map(Table::keys));
                bail!("the timeline has no onsets for {} (have {have}): run `mk timeline onsets`", stem.repr());
            };
            floats(on)?.into_iter().map(|t| (t, 0)).collect()
        }
        Rhythm::Beats(n) => beat_grid(&beats, n / 4, t0, t1)?,
        Rhythm::Times(t) => t.iter().map(|t| (*t, 0)).collect(),
        Rhythm::Notes => {
            let Some(notes) = notes else {
                bail!("rhythm \"notes\" picks the bass line the fretting hand plays (its `notes`): none was given");
            };
            if fingers && notes.iter().any(|n| n.strings.is_some()) {
                bail!(
                    "technique \"fingers\" plucks a bass line one note at a time: notes sounded together are picked \
                     (technique = \"pick\")"
                );
            }
            picked = notes.iter().collect();
            picked.sort_by(|a, b| a.t.total_cmp(&b.t));
            picked.iter().enumerate().map(|(i, n)| (n.t, i)).collect() // (the note's place, for a while)
        }
    };
    strikes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut before = f64::NEG_INFINITY;
    strikes.retain(|&(t, _)| {
        let keep = t >= t0 - 1e-9 && t <= t1 + 1e-9 && t - before >= p.min_gap; // doubled onsets are one stroke
        if keep {
            before = t;
        }
        keep
    });
    if strikes.is_empty() {
        return Ok(Vec::new());
    }
    let times: Vec<f64> = strikes.iter().map(|s| s.0).collect();
    let down: Vec<bool> = match rhythm {
        Rhythm::Notes => {
            let rest = if fingers { p.pause } else { p.lead + p.attack + p.follow + p.approach + p.retreat + 0.1 };
            let mut out: Vec<bool> = Vec::with_capacity(times.len());
            for (i, t) in times.iter().enumerate() {
                out.push(i == 0 || t - times[i - 1] > rest || !out[i - 1]); // alternating, down after every rest
            }
            out
        }
        Rhythm::Beats(_) => strikes.iter().map(|s| s.1 % 2 == 0).collect(),
        _ if beats.len() >= 2 => directions(&times, &beats, p.beat_tol)?,
        _ => (0..times.len()).map(|i| i % 2 == 0).collect(),
    };
    let accents = marks(spec, "accent", &beats, &downbeats)?;
    let hits = marks(spec, "hits", &beats, &downbeats)?;
    let near = |m: &Option<Vec<f64>>, t: f64| {
        m.as_ref().is_some_and(|m| m.iter().any(|x| (x - t).abs() <= p.accent_window))
    };
    let seed = spec.get("seed").map_or(Ok(1), crate::nums::int)?;
    let (mut rng, mut slow) = (Rng::new([seed, 7919]), 0.0);
    let (spread, wander, keep) = HUMAN;
    let depth = have(spec, "depth").map(float).transpose()?;
    let mut out = Vec::with_capacity(times.len());
    for (i, (&t, &down)) in times.iter().zip(&down).enumerate() {
        let ghost = hits.is_some() && !near(&hits, t);
        let accent = !ghost && near(&accents, t);
        let down = down && !fingers; // every rest stroke pulls toward the lower strings
        let mut amp = if accent { p.accent_gain } else { 1.0 } * if down { 1.0 } else { p.up_scale };
        if ghost {
            amp *= p.ghost_scale;
        }
        if p.human > 0.0 {
            // no two strokes of a hand go quite as far
            slow = keep * slow + (1.0 - keep * keep).sqrt() * rng.standard_normal();
            let one = rng.standard_normal().clamp(-2.0, 2.0);
            amp *= 1.0 + p.human * (spread * one + wander * f64::clamp(slow, -2.0, 2.0));
        }
        let mut s = Stroke { accent, depth, ghost, own: own.clone(), ..Stroke::new(t, down, amp) };
        if let Some(n) = (rhythm == Rhythm::Notes).then(|| picked[strikes[i].1]) {
            s.at = Some((n.c, n.w));
            s.string = Some(n.string);
            s.strings = n.strings.clone();
            s.finger = fingers.then_some(Pluck::Middle);
        }
        out.push(s);
    }
    if fingers {
        for (s, first) in out.iter_mut().zip(&down_of(&times, p.pause)) {
            s.finger = Some(if *first { Pluck::Index } else { Pluck::Middle });
        }
    }
    Ok(out)
}

/// Alternating from true, true again after every gap longer than `rest`.
fn down_of(times: &[f64], rest: f64) -> Vec<bool> {
    let mut out: Vec<bool> = Vec::with_capacity(times.len());
    for (i, t) in times.iter().enumerate() {
        out.push(i == 0 || t - times[i - 1] > rest || !out[i - 1]);
    }
    out
}

/// The times a spec's `accent` or `hits` names ("downbeats", "beats" or a list of times), None for none.
fn marks(spec: &Table, key: &str, beats: &[f64], downbeats: &[f64]) -> Result<Option<Vec<f64>>> {
    match have(spec, key) {
        None | Some(Value::Bool(false)) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "downbeats" => Ok(Some(downbeats.to_vec())),
            "beats" => Ok(Some(beats.to_vec())),
            _ => bail!("{key} {}: expected \"downbeats\", \"beats\" or a list of times", s.repr()),
        },
        Some(v) if v.is_array() => floats(v).map(Some),
        Some(v) => Ok(Some(vec![float(v)?])),
    }
}

/// The strokes a windmill takes the place of: before the down stroke nearest each of `times` (within 0.12 s: the one it
/// comes down on, which is played) the hand goes round for `dur` seconds, away from the strings, so the strokes struck in
/// that time are not played. The strike time each windmill comes down on (None where no down stroke is near), and the
/// places of those strokes in the list.
pub fn windmilled(strokes: &[Stroke], times: &[f64], dur: f64) -> (Vec<Option<f64>>, Vec<usize>) {
    let (mut lands, mut gone) = (Vec::new(), Vec::new());
    for &tw in times {
        let land = strokes
            .iter()
            .filter(|s| s.down && (s.t - tw).abs() <= 0.12)
            .min_by(|a, b| (a.t - tw).abs().total_cmp(&(b.t - tw).abs()))
            .map(|s| s.t);
        lands.push(land);
        let Some(land) = land else { continue };
        for (i, s) in strokes.iter().enumerate() {
            if land - dur < s.t && s.t < land - 1e-6 && !gone.contains(&i) {
                gone.push(i);
            }
        }
    }
    (lands, gone)
}

/// A placed bass line as the pick plays it: per note the place of its string on the strum axis of the card's strum entry
/// (metres from its centre along `across`, at the centre's along-coordinate) and the half-width of the pick's contact with
/// it. A slurred note is the fretting hand's alone: no stroke, so the strokes alternate over the picked notes. Notes sounded
/// together are one stroke through their strings: `c` midway between the outer two, `w` half the width from the near side
/// of one to the far side of the other (a string between them is crossed too: the fretting hand mutes it).
pub fn pick_notes(placed: &[Note], neck: &Neck, entry: &Table) -> Result<Vec<PickNote>> {
    let (a, c) = (unit(vec3_at(entry, "along")?), unit(vec3_at(entry, "across")?));
    let centre = vec3_at(entry, "center")?;
    let s = centre.dot(a);
    let across = |string: i64| Ok::<f64, anyhow::Error>((neck.string_point(string, s)? - centre).dot(c));
    let mut out = Vec::new();
    for group in fr::sounded(placed) {
        let n = &group[0];
        if group.len() > 1 {
            let mut strings: Vec<i64> = group.iter().map(|n| n.string).collect();
            strings.sort_unstable_by(|a, b| b.cmp(a));
            let (mut lo, mut hi, mut r) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
            for &string in &strings {
                let at = across(string)?;
                (lo, hi, r) = (lo.min(at), hi.max(at), r.max(neck.string(string)?.radius));
            }
            let w = 0.5 * (hi - lo) + r + CONTACT;
            out.push(PickNote { t: n.t, c: 0.5 * (lo + hi), w, string: strings[0], strings: Some(strings) });
        } else if n.slur.is_none() {
            let w = neck.string(n.string)?.radius + CONTACT;
            out.push(PickNote { t: n.t, c: across(n.string)?, w, string: n.string, strings: None });
        }
    }
    Ok(out)
}

// =================================================================================================== where the pick is

/// Where on the strum axis a stroke strikes and the half-width of what it crosses: a picked string's own place and contact,
/// else the strum's 0 and `sigma` (half the width of the strings).
pub fn geometry(stroke: &Stroke, sigma: f64) -> (f64, f64) {
    stroke.at.unwrap_or((0.0, sigma))
}

/// Half the travel of a stroke that crosses a width 2 sigma about its centre: it always clears it by a few millimetres.
pub fn half_travel(stroke: &Stroke, span: f64, sigma: f64) -> f64 {
    (0.5 * span * stroke.amp).max(sigma + 0.008)
}

/// The pick tip's height over the strings at the sideways place u of a stroke centred on c: pressed in across the width 2
/// sigma it strikes, rising to `lift` over the stretch from there to the far end of the sweep (`half` from c).
pub fn height(u: f64, half: f64, sigma: f64, depth: f64, lift: f64, c: f64) -> f64 {
    let q = ((u - c).abs() - sigma) / (half - sigma).max(1e-6);
    -depth + (lift + depth) * smooth(q)
}

/// How deep a stroke goes into the strings (a ghost stroke over them).
pub fn depth_of(stroke: &Stroke, p: &Params) -> f64 {
    if stroke.ghost {
        return -p.ghost_lift;
    }
    stroke.depth.unwrap_or(p.depth)
        * if stroke.accent { p.accent_gain } else { 1.0 }
        * if stroke.down { 1.0 } else { p.up_scale }
}

/// The share of the sideways travel the pick hand makes by turning about its wrist (about an axis along the strings through
/// `pivot`, the wrist's head), and the tip's sideways travel per radian of that turn (m). The turn moves the tip sideways
/// when the wrist is out of the face over the pick (a forearm rotation), into the face when the wrist hangs above the
/// strings on the bass side; it is faded out as its sideways part falls, so a hand does not swing out of the face to make up
/// for a turn that pushes the tip into it (the arm carries the stroke instead).
pub fn turn_share(share: f64, pivot: DVec3, centre: DVec3, along: DVec3, across: DVec3) -> (f64, f64) {
    let (a, c) = (unit(along), unit(across));
    let r = square(centre - pivot, a);
    let kappa = a.cross(r).dot(c);
    let lever = r.length();
    if kappa.abs() <= TURN_MIN || lever < 1e-9 {
        return (0.0, kappa);
    }
    let (lo, hi) = TURN_SIDEWAYS;
    (share * smooth((kappa.abs() / lever - lo) / (hi - lo)), kappa)
}

/// The turn a picking hand makes about its wrist: the axis square to the sweep across the strings and to the lever from the
/// wrist to the pick's tip at `centre`, and that lever (metres across the strings per radian). None for a lever shorter
/// than [`TURN_MIN`].
pub fn wrist_turn(pivot: DVec3, centre: DVec3, across: DVec3) -> Option<(DVec3, f64)> {
    let c = unit(across);
    let r = square(centre - pivot, c);
    let lever = r.length();
    (lever >= TURN_MIN).then(|| (unit(r.cross(c)), lever))
}

/// How a pick hand turns in the plane of a strum, rad per time; + carries the tip the down strokes' way.
#[derive(Clone, Debug, Default)]
pub struct HandTurn {
    pub swing: Vec<f64>,
    pub wrist: Vec<f64>,
}

/// A strum is swung from the elbow and the hand goes with the forearm instead of sliding along the strings square to them:
/// `swing` is the share `swing` of that turn (`lever_arm`: the metres from the elbow to the tip across the swing). The wrist
/// makes part of every stroke itself, the more the faster the strokes come (`lever_hand`: metres from the wrist to the
/// tip), and a loose one lets the hand fall behind the forearm on the way and flick through at the turn: `wrist`. With
/// swing = loose = 0 the hand stays square.
pub fn hand_turn(
    strokes: &mut [Stroke],
    ts: &[f64],
    sigma: f64,
    lever_arm: f64,
    lever_hand: f64,
    p: &Params,
) -> HandTurn {
    let zeros = || vec![0.0; ts.len()];
    if strokes.is_empty() || ts.is_empty() || (p.swing <= 0.0 && p.loose <= 0.0) {
        return HandTurn { swing: zeros(), wrist: zeros() };
    }
    let h = 0.002;
    let grid = np::arange(ts[0] - 0.1, ts[ts.len() - 1] + 0.1 + h, h);
    let u = path(strokes, &grid, sigma, p).u;
    let n = strokes.len();
    let t_s: Vec<f64> = strokes.iter().map(|s| s.t).collect();
    let by_hand = lever_hand > TURN_MIN;
    let share: Vec<f64> = if by_hand {
        let gap = |i: usize| {
            let before = if i > 0 { t_s[i] - t_s[i - 1] } else { f64::INFINITY };
            let after = if i + 1 < n { t_s[i + 1] - t_s[i] } else { f64::INFINITY };
            if n > 1 { before.min(after) } else { 1.0 }
        };
        let of: Vec<f64> = (0..n).map(|i| np::interp1(gap(i), &WRIST.0, &WRIST.1)).collect();
        np::interp(&grid, &t_s, &of)
    } else {
        vec![0.0; grid.len()]
    };
    let swing = if lever_arm > TURN_MIN {
        let arm: Vec<f64> = share.iter().zip(&u).map(|(s, u)| p.swing * (1.0 - s) * u / lever_arm).collect();
        np::interp(ts, &grid, &arm)
    } else {
        zeros()
    };
    let wrist = if by_hand {
        let (lag, limit, soft) = TRAIL;
        let limit = limit.to_radians();
        let taps = 2 * (np::rint(soft / h) as usize).max(1) + 1;
        let window: Vec<f64> =
            (0..taps).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (taps - 1) as f64).cos()).collect();
        let whole = np::sum(&window);
        let window: Vec<f64> = window.iter().map(|w| w / whole).collect();
        let trail: Vec<f64> =
            np::gradient(&u, h).iter().map(|v| limit * (-p.loose * lag * v / lever_hand / limit).tanh()).collect();
        let mut wrist = np::convolve(&trail, &window, np::Mode::Same);
        for ((w, s), u) in wrist.iter_mut().zip(&share).zip(&u) {
            *w += p.swing * s * u / lever_hand;
        }
        np::interp(ts, &grid, &wrist)
    } else {
        zeros()
    };
    HandTurn { swing, wrist }
}

/// Fills in each stroke's attack, lead and follow-through: neighbours share the time between their strikes.
pub fn timing(strokes: &mut [Stroke], p: &Params) {
    for s in strokes.iter_mut() {
        let q = s.own.as_deref().unwrap_or(p);
        (s.attack, s.lead, s.follow) = (q.attack, q.lead, q.follow);
    }
    for i in 1..strokes.len() {
        let (a, b) = strokes.split_at_mut(i);
        let (a, b) = (&mut a[i - 1], &mut b[0]);
        a.attack = a.attack.min((b.t - a.t - 0.03).max(0.02));
        let free = (b.t - a.t) - a.attack;
        a.follow = if a.down != b.down {
            a.own.as_deref().unwrap_or(p).follow.min(0.5 * free) // turn-round: one continuous oscillation
        } else {
            f64::min(0.06, 0.2 * free) // the return in between is a move of its own
        };
        b.lead = a.follow;
    }
}

/// Where each stroke's run-up starts and its follow-through ends: an alternating pair turns round at the farther of the two
/// strokes' far ends (the one that clears both).
pub fn extremes(strokes: &[Stroke], span: f64, sigma: f64) -> Vec<(f64, f64)> {
    let mut ends: Vec<(f64, f64)> = strokes
        .iter()
        .map(|s| {
            let (c, w) = geometry(s, sigma);
            let half = half_travel(s, s.own.as_ref().map_or(span, |o| o.span), w);
            (c - s.dir() * half, c + s.dir() * half)
        })
        .collect();
    for i in 1..strokes.len() {
        let d = strokes[i - 1].dir();
        if strokes[i - 1].down != strokes[i].down {
            let e = d * (d * ends[i - 1].1).max(d * ends[i].0);
            (ends[i - 1].1, ends[i].0) = (e, e);
        }
    }
    ends
}

/// The pick tip's place per time, metres from the rest pose.
#[derive(Clone, Debug, Default)]
pub struct Path {
    pub u: Vec<f64>,
    pub h: Vec<f64>,
    /// Between the first and last string of a stroke.
    pub contact: Vec<bool>,
    /// The stroke a time belongs to, None between strokes and at rest.
    pub stroke: Vec<Option<u32>>,
}

/// The places of the rising times `ts` from `lo` to `hi` (`lo` and `hi` themselves as asked).
fn span_of(ts: &[f64], lo: f64, from: bool, hi: f64, to: bool) -> Range<usize> {
    let a = ts.partition_point(|t| if from { *t < lo } else { *t <= lo });
    let b = ts.partition_point(|t| if to { *t <= hi } else { *t < hi });
    a..b.max(a)
}

/// The pick tip's place at the rising times `ts` for `strokes` (their timing is filled in). `sigma` = half the width of the
/// strings (a picked stroke crosses only its own string). A picked stroke comes in from rest and goes back to it over the
/// strings, lifted by `return_lift`.
pub fn path(strokes: &mut [Stroke], ts: &[f64], sigma: f64, p: &Params) -> Path {
    let n = ts.len();
    let mut out = Path { u: vec![0.0; n], h: vec![0.0; n], contact: vec![false; n], stroke: vec![None; n] };
    if strokes.is_empty() {
        return out;
    }
    timing(strokes, p);
    let ends = extremes(strokes, p.span, sigma);
    struct End {
        t: f64,
        u: f64,
        h: f64,
        /// A picked stroke's hand rises over the strings to and from rest.
        bump: f64,
    }
    let mut info: Vec<(End, End)> = Vec::with_capacity(strokes.len());
    for (i, (s, &(u_s, u_e))) in strokes.iter().zip(&ends).enumerate() {
        let (c, w) = geometry(s, sigma);
        let q = s.own.as_deref().unwrap_or(p); // a picked stroke of a hand that strums too has its own numbers
        let (half, depth) = (half_travel(s, q.span, w), depth_of(s, q));
        let tip = |u: f64| height(u, half, w, depth, q.lift, c);
        let (u_1, u_2) = (c - s.dir() * w, c + s.dir() * w);
        let (t_s, t_1, t_2, t_e) = (s.t - s.lead, s.t, s.t + s.attack, s.t + s.attack + s.follow);
        let v = (u_2 - u_1) / s.attack;
        let slope = |time: f64, dist: f64| (v.abs() * time).min(3.0 * dist.abs()).copysign(dist); // never overshooting
        let mut lay = |r: Range<usize>, contact: Option<bool>, at: &dyn Fn(f64) -> f64| {
            for k in r {
                let u = at(ts[k]);
                (out.u[k], out.h[k], out.stroke[k]) = (u, tip(u), Some(i as u32));
                if let Some(c) = contact {
                    out.contact[k] = c;
                }
            }
        };
        let m1 = slope(s.lead, u_1 - u_s);
        let m0 = slope(s.follow, u_e - u_2);
        lay(span_of(ts, t_s, true, t_1, false), None, &|t| {
            hermite(u_s, 0.0, u_1, m1, (t - t_s) / (t_1 - t_s).max(1e-9))
        });
        lay(span_of(ts, t_1, true, t_2, false), Some(!s.ghost), &|t| u_1 + v * (t - t_1));
        lay(span_of(ts, t_2, true, t_e, true), None, &|t| {
            hermite(u_2, m0, u_e, 0.0, (t - t_2) / (t_e - t_2).max(1e-9))
        });
        let bump = if s.at.is_some() { q.return_lift } else { 0.0 };
        info.push((End { t: t_s, u: u_s, h: tip(u_s), bump }, End { t: t_e, u: u_e, h: tip(u_e), bump }));
    }
    let mut leg = |t0: f64, t1: f64, (u0, h0): (f64, f64), (u1, h1): (f64, f64), bump: f64| {
        if t1 <= t0 + 1e-9 {
            return;
        }
        for k in span_of(ts, t0, false, t1, false) {
            if out.stroke[k].is_none() {
                let r = (ts[k] - t0) / (t1 - t0);
                let e = smooth(r);
                out.u[k] = u0 + (u1 - u0) * e;
                out.h[k] = h0 + (h1 - h0) * e + bump * (PI * r).sin();
            }
        }
    };
    for i in 0..=info.len() {
        let (a, b) = (i.checked_sub(1).map(|i| &info[i].1), info.get(i).map(|e| &e.0));
        let rest = (0.0, 0.0);
        if let (Some(a), Some(b)) = (a, b)
            && b.t - a.t <= p.approach + p.retreat + 0.1
        {
            // straight over; across the strings the return is lifted
            let bump = if (b.u - a.u).abs() > 0.5 * p.span { p.return_lift } else { 0.0 };
            leg(a.t, b.t, (a.u, a.h), (b.u, b.h), bump);
            continue;
        }
        if let Some(a) = a {
            leg(a.t, a.t + p.retreat, (a.u, a.h), rest, a.bump);
        }
        if let Some(b) = b {
            leg(b.t - p.approach, b.t, rest, (b.u, b.h), b.bump);
        }
    }
    out
}

/// The first and last clip time the plan moves the pick (the first approach and the last retreat), None without strokes.
pub fn window(strokes: &mut [Stroke], p: &Params) -> Option<(f64, f64)> {
    timing(strokes, p);
    let (a, b) = (strokes.first()?, strokes.last()?);
    Some((a.t - a.lead - p.approach, b.t + b.attack + b.follow + p.retreat))
}

/// The clip seconds (leave, back) a pick hand is off the strings, from the `keys` of its strum grip: a key with `at` (a
/// target) or `off` (metres from where the grip holds it, in the prop's frame) is a place the hand goes to (a wave, a peace
/// sign by the face), `{t, grip = true}` has it on the strings. It leaves from the grip key before a run of places and is
/// back on the grip key after it (infinity when none comes). The keys start on the strings (the first is a grip key: where
/// the hand leaves them, else it would drift off from the end of the settle).
pub fn let_go(keys: &[Value]) -> Result<Vec<(f64, f64)>> {
    let mut spans = Vec::new();
    let (mut leave, mut last): (Option<f64>, Option<f64>) = (None, None);
    let none = Table::new();
    for (i, k) in keys.iter().enumerate() {
        let k = k.as_object().unwrap_or(&none);
        let t = float(k.get("t").ok_or_else(|| anyhow!("keys[{i}]: every key needs its clip second `t`"))?)?;
        let said = g(t);
        if last.is_some_and(|last| t <= last) {
            bail!("keys[{i}] (t = {said}): the keys go in time order");
        }
        let on = full(k, "grip").is_some();
        let at = have(k, "at").is_some() as u8 + have(k, "off").is_some() as u8;
        if on as u8 + at != 1 {
            bail!("keys[{i}] (t = {said}): a key is either a place (`at` or `off`) or back on the strings (`grip = true`)");
        }
        if at > 0 && i == 0 {
            bail!("keys[0] (t = {said}): the hand starts on the strings: put {{t, grip = true}} where it leaves them");
        }
        if at > 0 {
            leave = leave.or(last);
        } else if let Some(from) = leave.take() {
            spans.push((from, t));
        }
        last = Some(t);
    }
    spans.extend(leave.map(|from| (from, f64::INFINITY)));
    Ok(spans)
}

/// The let-go spans that overlap the clip seconds the strum keys the hand.
pub fn clashes(spans: &[(f64, f64)], window: Option<(f64, f64)>) -> Vec<(f64, f64)> {
    let Some((first, last)) = window else { return Vec::new() };
    spans.iter().copied().filter(|(a, b)| *a < last && *b > first).collect()
}

// ================================================================================== the plucking hand (fingerstyle)

/// The clip time of each pose of one rest stroke: the fingertip swings at a steady speed from hovering through its string to
/// its rest, timed so that it crosses the string's axis at the stroke's `t` and the whole swing takes `attack` seconds.
/// `travel` is where the fingertip is across from the string in each pose.
pub fn stroke_times(t: f64, attack: f64, travel: Option<Travel>) -> [f64; 3] {
    let u = travel.filter(|u| u[0] > u[1] && u[1] > u[2]).unwrap_or(TRAVEL);
    let v = (u[0] - u[2]) / attack;
    u.map(|u| t - u / v)
}

/// Where the plucking hand is, each list in time order.
#[derive(Clone, Debug, Default)]
pub struct PluckKeys {
    pub index: Vec<(f64, Pose)>,
    pub middle: Vec<(f64, Pose)>,
    /// (t, string) of the hand's stations.
    pub station: Vec<(f64, i64)>,
}

/// The keys of strokes played with the fingers. A stroke swings from hovering through its string (at the stroke's t) to rest
/// on the next lower string ([`stroke_times`], with the fingertip's places the station's solve measured, `travel(string,
/// finger)`), its `attack` cut to 0.45 of the time to the finger's stroke before and after; the finger stays at rest `hold`
/// (less when its next stroke needs the time) and lifts back over `recover`, where it waits. The hand is at the station of
/// the string it plays (its moves between stations are eased, the others hold) and moves to the next note's station after a
/// crossing, done when the stroke that needs it starts.
pub fn pluck_keys(
    strokes: &[Stroke],
    travel: impl Fn(i64, Pluck) -> Option<Travel>,
    p: &Params,
) -> Result<PluckKeys> {
    let mut out = PluckKeys::default();
    let mut strokes: Vec<&Stroke> = strokes.iter().collect();
    strokes.sort_by(|a, b| a.t.total_cmp(&b.t));
    if strokes.is_empty() {
        return Ok(out);
    }
    if let Some(bad) = strokes.iter().find(|s| s.finger.is_none()) {
        bail!("the stroke at {:.3} s has no finger: plan it with technique = \"fingers\"", bad.t);
    }
    let mut when = vec![[0.0; 3]; strokes.len()];
    for (finger, keys) in [(Pluck::Index, &mut out.index), (Pluck::Middle, &mut out.middle)] {
        let own: Vec<usize> = (0..strokes.len()).filter(|&i| strokes[i].finger == Some(finger)).collect();
        for (j, &i) in own.iter().enumerate() {
            let s = strokes[i];
            let mut attack = p.attack;
            if j > 0 {
                attack = attack.min(0.45 * (s.t - strokes[own[j - 1]].t));
            }
            if let Some(&next) = own.get(j + 1) {
                attack = attack.min(0.45 * (strokes[next].t - s.t));
            }
            when[i] = stroke_times(s.t, attack, s.string.and_then(|n| travel(n, finger)));
        }
        for (j, &i) in own.iter().enumerate() {
            let [hover, cross, rest] = when[i];
            let (hold, recover) = match own.get(j + 1) {
                Some(&next) => {
                    let free = (when[next][0] - rest).max(0.0); // lift off and wait for the next
                    let recover = p.recover.min(0.6 * free);
                    (p.hold.min((free - recover).max(0.0)), recover)
                }
                None => (p.hold, p.recover),
            };
            keys.extend([
                (hover, Pose::Hover),
                (cross, Pose::Cross),
                (rest, Pose::Rest),
                (rest + hold, Pose::Rest),
                (rest + hold + recover, Pose::Hover),
            ]);
        }
    }
    let string = |s: &Stroke| s.string.unwrap_or(0);
    out.station.push((when[0][0] - p.shift, string(strokes[0])));
    for i in 1..strokes.len() {
        let (_, at) = out.station[out.station.len() - 1];
        if string(strokes[i]) == at {
            continue;
        }
        let struck = strokes[i - 1].t;
        let b = when[i][0].max(struck + MIN_SHIFT);
        let a = struck.max((b - MIN_SHIFT).min((b - p.shift).max(when[i - 1][2])));
        out.station.extend([(a, at), (b, string(strokes[i]))]);
    }
    Ok(out)
}

/// The two keyed values a track blends between and the weight of the second.
pub type Blend<V> = (V, V, f64);

/// Per time what a track blends, held before the first key and after the last; eased between keys, linear between the pairs
/// `linear` says.
fn track<V: Copy + PartialEq>(keys: &[(f64, V)], ts: &[f64], linear: impl Fn(V, V) -> bool) -> Vec<Blend<V>> {
    ts.iter()
        .map(|&t| {
            let j = keys.partition_point(|k| k.0 <= t).saturating_sub(1);
            let (ta, va) = keys[j];
            match keys.get(j + 1) {
                Some(&(tb, vb)) if t >= keys[0].0 && vb != va && tb > ta + 1e-9 => {
                    let x = (t - ta) / (tb - ta);
                    (va, vb, if linear(va, vb) { x } else { smooth(x) })
                }
                _ => (va, va, 0.0),
            }
        })
        .collect()
}

/// Per time what one finger's keys blend: the stroke itself is linear in time, so the fingertip crosses the string at a
/// steady speed; the lift back to hovering is eased.
pub fn pose_track(keys: &[(f64, Pose)], ts: &[f64]) -> Vec<Blend<Pose>> {
    if keys.is_empty() {
        return vec![(Pose::Hover, Pose::Hover, 0.0); ts.len()];
    }
    track(keys, ts, |a, b| matches!((a, b), (Pose::Hover, Pose::Cross) | (Pose::Cross, Pose::Rest)))
}

/// Per time what the hand's station keys blend.
pub fn station_track(keys: &[(f64, i64)], ts: &[f64]) -> Vec<Blend<i64>> {
    track(keys, ts, |_, _| false)
}

/// The blend weight that puts the fingertip where a steady swing has it a share `w` of the way through a stroke's segment:
/// `us` the fingertip's place across the string at evenly spaced blend weights 0..1 of the segment (the station's solve
/// measures them). Without a measurement that only rises or only falls the weight is `w` itself.
pub fn retime(w: f64, us: &[f64]) -> f64 {
    let n = us.len();
    if n < 2 || !(us.windows(2).all(|p| p[1] < p[0]) || us.windows(2).all(|p| p[1] > p[0])) {
        return w;
    }
    let grid = np::linspace(0.0, 1.0, n);
    let target = us[0] + (us[n - 1] - us[0]) * w;
    if us[n - 1] > us[0] {
        np::interp1(target, us, &grid)
    } else {
        let turned: Vec<f64> = us.iter().map(|u| -u).collect();
        np::interp1(-target, &turned, &grid)
    }
}

/// The first and last clip time the plucking hand moves, None without keys.
pub fn pluck_window(keys: &PluckKeys) -> Option<(f64, f64)> {
    let times = || {
        let poses = keys.index.iter().chain(&keys.middle).map(|k| k.0);
        poses.chain(keys.station.iter().map(|k| k.0))
    };
    times().next()?;
    Some((times().fold(f64::INFINITY, f64::min), times().fold(f64::NEG_INFINITY, f64::max)))
}

/// The station frame's axes (columns) in the prop's frame for a strum entry: x across the strings toward the higher ones, y
/// along them toward the nut, z out of the face.
pub fn pluck_frame(entry: &Table) -> Result<DMat3> {
    let get = |k: &str, d: DVec3| entry.get(k).map_or(Ok(d), vec3);
    let z = unit(get("normal", DVec3::NEG_Y)?);
    let y = square(get("along", DVec3::Z)?, z);
    if y.length() < 1e-6 {
        bail!("the strum entry's `along` lies along its `normal`");
    }
    let y = unit(y);
    let x = y.cross(z);
    if x.dot(get("across", DVec3::X)?) <= 0.0 {
        bail!("the strum entry's `across` (lowest string -> highest) must be along x `along` cross `normal`");
    }
    Ok(DMat3::from_cols(x, y, z))
}

/// The station problem of the grip style `pluck` for `string` (1 = the highest), from the strum entry's `fingers` table
/// {zone: [along0, along1] (where the fingers pluck), anchor: {center, normal, size} (where the thumb rests while the lowest
/// string rings: the pickup cover's top beyond it), face: {point, normal} (the surface under the strings), blocks: [{center,
/// size}] (boxes standing on it)}, all in the prop's frame; and the station's frame, its origin on the string's axis in the
/// middle of the zone. The thumb rests on the anchor when the string is the lowest, on the lowest string otherwise.
pub fn pluck_prop(card: &Table, neck: &Neck, entry: &Table, string: i64) -> Result<(Table, (DVec3, DMat3))> {
    let fg = full(entry, "fingers").and_then(Value::as_object);
    let Some((fg, zone, face)) = fg.and_then(|f| Some((f, have(f, "zone")?, have(f, "face")?.as_object()?))) else {
        let name = entry.get("name").map_or("'strum'".to_owned(), Repr::repr);
        bail!(
            "the card's strum entry {name} has no `fingers` table (zone, anchor, face): it is played with a pick (technique \
             = \"pick\")"
        );
    };
    let n = neck.strings.len() as i64;
    neck.string(string)?;
    let anchor = have(fg, "anchor").and_then(Value::as_object);
    if string == n && anchor.is_none() {
        bail!("the strum entry's `fingers` has no `anchor` (where the thumb rests while the lowest string rings)");
    }
    let r = pluck_frame(entry)?;
    let mut zone = floats(zone)?;
    zone.sort_by(f64::total_cmp);
    let mid = 0.5 * (zone[0] + zone[1]);
    let o = neck.string_point(string, mid)?;
    let back = r.transpose();
    let put = |t: &Table, k: &str| Ok::<_, anyhow::Error>((back * (vec3_at(t, k)? - o)).to_array());
    let turn = |t: &Table, k: &str| Ok::<_, anyhow::Error>((back * vec3_at(t, k)?).to_array());
    let table = |v: &Value| v.as_object().cloned().unwrap_or_default();
    let mut strings = Vec::new();
    for s in need(card, "strings")?.as_array().into_iter().flatten().map(table) {
        let radius = float_or(&s, "radius", fr::STRING_RADIUS)?;
        strings.push(json!({"a": put(&s, "nut")?, "b": put(&s, "bridge")?, "radius": radius}));
    }
    let axes = [r.x_axis, r.y_axis, r.z_axis].map(|a| a.to_array());
    let mut blocks = Vec::new();
    for b in full(fg, "blocks").and_then(Value::as_array).into_iter().flatten().map(table) {
        blocks.push(json!({"center": put(&b, "center")?, "axes": axes, "size": floats(need(&b, "size")?)?}));
    }
    let anchor = match anchor.filter(|_| string == n) {
        Some(a) => json!({"type": "plane", "center": put(a, "center")?, "normal": turn(a, "normal")?,
                          "size": floats(need(a, "size")?)?}),
        None => json!({"type": "string", "string": 0}),
    };
    let prop = json!({
        "strings": strings, "string": n - string, "zone": [zone[0] - mid, zone[1] - mid],
        "face": {"point": put(face, "point")?, "normal": turn(face, "normal")?}, "blocks": blocks, "anchor": anchor,
    });
    let Value::Object(prop) = prop else { unreachable!() };
    Ok((prop, (o, r)))
}
