//! Strings that ring: which strings of a worn guitar-like prop vibrate when and over what length, and how a fretted string
//! bends down under the finger. The perform stage keys it, the `string_play` check replays it.
//!
//! Strings are numbered as players number them (1 = the highest). Along a string, u runs from 0 at the nut to 1 at the
//! saddle.
//!
//! - A [`Press`]: a fretting finger holds the string down just behind a wire ([`presses`]: from the fretting hand's shapes).
//! - A [`Hit`]: the pick or a finger lets go of the string ([`hits`]: from the strokes of a strum plan, each string at the
//!   moment the pick or the fingertip crosses it).
//! - A [`Ring`]: the string vibrates between a wire (0: the nut) and the saddle, its amplitude decaying, until the next hit on
//!   it, the finger that frets it letting go, or the next note of a line played one note at a time ([`rings`]).
//!
//! What each frame shows is [`frames`]. The shape: a pressed string runs straight from the nut down to the finger, along the
//! wire's crown to the wire and straight up to the saddle; a ringing one is a spindle around that axis whose section is an
//! ellipse of half-axes r + a p(u) across the board and r + [`ECC`] a p(u) out of it, p(u) = sin(pi (u - u0) / (1 - u0)): the
//! time-averaged shape of a string swinging (mostly sideways, a little up and down) in its first mode, as a camera at 30
//! frames a second sees it. Grade A for strings and frets, B for the shapes.

use crate::fretting::{Neck, Note, State};
use crate::nums::{Table, smooth, unknown_keys};
use crate::strum::{self as sm, Stroke};
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::Value;
use std::f64::consts::PI;

/// m of blur half-width at the antinode per metre of the scale: 2.4 mm on a 30 inch bass.
pub const AMP: f64 = 0.0031;
/// Out of the board a string swings this share of its sideways swing.
pub const ECC: f64 = 0.45;
/// s: a finger comes down over this long before its shape lands, lets go over this long ...
const PRESS_IN: f64 = 0.05;
const PRESS_OUT: f64 = 0.04;
/// ... and never over more than this share of the move (the hand lifts its fingers in the first quarter of a change and
/// lands them in the last).
const PRESS_SHARE: f64 = 0.25;
/// A string held down at least this share sounds from that fret.
const FULL: f64 = 0.5;
/// m: below this a string is still.
const MIN_AMP: f64 = 1e-5;
/// m: a strum crosses the strings within its sweep and this far past its edges (the outer ones).
const EDGE: f64 = 0.002;
/// A slurred note (pulled off by a fingertip, hammered on) rings on this much of a picked one.
pub const SLUR_GAIN: f64 = 0.7;
const RING_KEYS: [&str; 4] = ["amp", "decay", "damp", "shimmer"];

/// How strings ring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingParams {
    /// m: the blur's half-width at the antinode.
    pub amp: f64,
    /// s: the amplitude falls to 1/e this long after the string is let go.
    pub decay: f64,
    /// s: a string a finger lets go of (or the next note mutes) stops over this long.
    pub damp: f64,
    /// The amplitude flickers this share frame to frame (a camera catching the swing at random).
    pub shimmer: f64,
}

/// The numbers of a strum spec's `ring` (true or absent: the defaults; false: no string rings, None; a table: its numbers
/// win) for a neck of `scale` metres.
pub fn ring_params(spec: &Table, scale: f64) -> Result<Option<RingParams>> {
    let mut out = RingParams { amp: AMP * scale, decay: 0.9, damp: 0.06, shimmer: 0.06 };
    let ring = match spec.get("ring") {
        None | Some(Value::Null | Value::Bool(true)) => return Ok(Some(out)),
        Some(Value::Bool(false)) => return Ok(None),
        Some(Value::Object(t)) => t,
        Some(v) => bail!("ring = {}: true, false or a table {{amp, decay, damp, shimmer}}", v.repr()),
    };
    if let Some(bad) = unknown_keys(ring, &RING_KEYS).first() {
        bail!("ring: unknown key {} (have {})", bad.repr(), RING_KEYS.join(", "));
    }
    for (k, v) in ring {
        let x = v
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .ok_or_else(|| anyhow!("ring {k} = {}: a number >= 0", v.repr()))?;
        *match k.as_str() {
            "amp" => &mut out.amp,
            "decay" => &mut out.decay,
            "damp" => &mut out.damp,
            _ => &mut out.shimmer,
        } = x;
    }
    if out.decay <= 0.0 {
        bail!("ring decay must be > 0 seconds");
    }
    Ok(Some(out))
}

// ================================================================================================= presses, hits, rings

/// A finger holds `string` down behind wire `fret` from `on` to `off` (clip seconds), coming down over `ease_in` seconds
/// before `on` and letting go over `ease_out` after `off`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Press {
    pub string: i64,
    pub fret: i64,
    pub on: f64,
    pub off: f64,
    pub ease_in: f64,
    pub ease_out: f64,
}

/// The presses of a fretting hand's shapes. A pressing finger holds its string from its shape's landing until the next shape
/// starts moving; a finger that stays on the same string and fret through a change keeps holding it; one over its string
/// holds nothing.
pub fn presses(states: &[State]) -> Vec<Press> {
    let mut out: Vec<Press> = Vec::new();
    let mut held: Vec<usize> = Vec::new();
    for (i, s) in states.iter().enumerate() {
        let land = s.t.unwrap_or(f64::NEG_INFINITY);
        let next = states.get(i + 1);
        let leave = next.map_or(f64::INFINITY, |n| n.t.unwrap_or(f64::NEG_INFINITY) - n.travel);
        let mut now: Vec<(i64, i64)> = s.chord.pressing().map(|p| (p.string, s.fret + p.frets)).collect();
        now.sort_unstable();
        now.dedup();
        held.retain(|&k| now.contains(&(out[k].string, out[k].fret)));
        for (string, fret) in now {
            match held.iter().find(|&&k| (out[k].string, out[k].fret) == (string, fret)) {
                Some(&k) => out[k].off = leave,
                None => {
                    let ease_in = if s.t.is_some() { PRESS_IN.min(PRESS_SHARE * s.travel) } else { 0.0 };
                    held.push(out.len());
                    out.push(Press { string, fret, on: land, off: leave, ease_in, ease_out: 0.0 });
                }
            }
        }
        if let Some(n) = next {
            held.iter().for_each(|&k| out[k].ease_out = PRESS_OUT.min(PRESS_SHARE * n.travel));
        }
    }
    out.sort_by(|a, b| a.on.total_cmp(&b.on).then(a.string.cmp(&b.string)));
    out
}

impl Press {
    /// How far it holds its string down at `t` (0..1).
    pub fn value(&self, t: f64) -> f64 {
        let up = if t >= self.on {
            1.0
        } else if self.ease_in > 0.0 {
            smooth((t - (self.on - self.ease_in)) / self.ease_in)
        } else {
            0.0
        };
        let down = if t <= self.off {
            1.0
        } else if self.ease_out > 0.0 {
            1.0 - smooth((t - self.off) / self.ease_out)
        } else {
            0.0
        };
        up * down
    }
}

/// The fret `string` sounds from at `t`: the highest one a finger holds it down at (a share [`FULL`] or more), 0 (open) when
/// none.
pub fn fretted(presses: &[Press], string: i64, t: f64) -> i64 {
    presses.iter().filter(|p| p.string == string && p.value(t) >= FULL).map(|p| p.fret).max().unwrap_or(0).max(0)
}

/// Which strings a strum lets ring: those the fretting hand's shape at the time holds down and the open strings its named
/// chord lets ring (a chord table rings only the strings it presses); every string when there is no fretting hand.
#[derive(Clone, Copy, Debug)]
pub struct Sounding<'a>(pub &'a [State]);

impl Sounding<'_> {
    pub fn rings(&self, string: i64, t: f64) -> bool {
        let starts = |s: &State| s.t.map_or(f64::NEG_INFINITY, |at| at - s.travel) <= t;
        let Some(first) = self.0.first() else { return true };
        let state = self.0.iter().rev().find(|s| starts(s)).filter(|_| starts(first)).unwrap_or(first);
        state.chord.pressing().any(|p| p.string == string) || state.chord.open().contains(&string)
    }
}

/// A string let go of: when, which, how hard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f64,
    pub string: i64,
    pub gain: f64,
}

fn sort_hits(hits: &mut [Hit]) {
    hits.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.string.cmp(&b.string)).then(a.gain.total_cmp(&b.gain)));
}

/// When each stroke lets go of each string it plays, in time order. `strokes` are a strum plan's (their timing is filled in
/// here as [`sm::path`] fills it), `centres` each string and its place on the strum axis, `sigma` half the width of the
/// strings, `p` the path numbers, `ring(string, t)` whether a strum sounds that string ([`Sounding`]). A picked note sounds
/// when the pick's tip crosses its string's axis, a plucked one at its `t`; picked notes sounded together each as the pick
/// crosses its string, a string the stroke crosses between them not at all (the fretting hand mutes it); a strum crosses
/// every string within its sweep one after another, from its `t` to `t + attack`. The gain is the stroke's amplitude.
pub fn hits(
    strokes: &mut [Stroke],
    centres: &[(i64, f64)],
    sigma: f64,
    p: &sm::Params,
    ring: impl Fn(i64, f64) -> bool,
) -> Result<Vec<Hit>> {
    sm::timing(strokes, p);
    let mut out = Vec::new();
    for s in strokes.iter().filter(|s| !s.ghost) {
        let (c, w) = sm::geometry(s, sigma);
        let start = c - s.dir() * w;
        let share = |at: f64| (at - start) * s.dir() / (2.0 * w);
        let mut hit = |t: f64, string: i64| out.push(Hit { t, string, gain: s.amp });
        if let Some(strings) = &s.strings {
            for string in strings {
                let Some((_, at)) = centres.iter().find(|c| c.0 == *string) else {
                    let have = sorted_numbers(centres);
                    bail!("string {string} has no place on the strum axis (have {have})");
                };
                hit(s.t + share(*at).clamp(0.0, 1.0) * s.attack, *string);
            }
        } else if let Some(string) = s.string {
            hit(if s.finger.is_some() { s.t } else { s.t + 0.5 * s.attack }, string);
        } else {
            for &(string, at) in centres {
                let share = share(at);
                let edge = EDGE / (2.0 * w); // the outer strings lie on the edges
                if -edge <= share && share <= 1.0 + edge {
                    let t = s.t + share.clamp(0.0, 1.0) * s.attack;
                    if ring(string, t) {
                        hit(t, string);
                    }
                }
            }
        }
    }
    sort_hits(&mut out);
    Ok(out)
}

fn sorted_numbers(centres: &[(i64, f64)]) -> String {
    let mut n: Vec<i64> = centres.iter().map(|c| c.0).collect();
    n.sort_unstable();
    format!("{n:?}")
}

/// The slurred notes of a placed line: the fretting hand sounds each ON its time, [`SLUR_GAIN`] of a picked note. With a
/// stroke plan's [`hits`] they make the line's hits.
pub fn slur_hits(placed: &[Note]) -> Vec<Hit> {
    placed.iter().filter(|n| n.slur.is_some()).map(|n| Hit { t: n.t, string: n.string, gain: SLUR_GAIN }).collect()
}

/// The spans of the strokes that sound several strings at once (a strum, or picked notes sounded together), from the first
/// string to the last as [`hits`] times them: one note each, for [`rings`].
pub fn chord_spans(strokes: &mut [Stroke], p: &sm::Params) -> Vec<(f64, f64)> {
    sm::timing(strokes, p);
    let several = |s: &&Stroke| !s.ghost && (s.string.is_none() || s.strings.is_some());
    strokes.iter().filter(several).map(|s| (s.t, s.t + s.attack)).collect()
}

/// The arpeggios of a placed line (the runs of notes picked from a held chord): from a run's first note to `pad` s past its
/// last (never past half the gap to the next note), so that for [`rings`] they are one chord and ring on together.
pub fn held_spans(placed: &[Note], pad: f64) -> Vec<(f64, f64)> {
    let mut notes: Vec<&Note> = placed.iter().collect();
    notes.sort_by(|a, b| a.t.total_cmp(&b.t));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (i, n) in notes.iter().enumerate().filter(|(_, n)| n.held.is_some()) {
        let next = notes.get(i + 1).map_or(f64::INFINITY, |n| n.t);
        let end = n.t + pad.min(0.5 * (next - n.t));
        match out.last_mut() {
            Some(last) if i > 0 && notes[i - 1].held == n.held => last.1 = end,
            _ => out.push((n.t - 1e-4, end)),
        }
    }
    out
}

/// A string vibrates from t0 until t1 (infinity: left to ring out) between wire `fret` and the saddle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    pub t0: f64,
    pub t1: f64,
    pub string: i64,
    pub fret: i64,
    pub gain: f64,
}

/// The rings of the hits on strings held down as `presses` says: each from its hit at the fret it is held at then until the
/// next hit on that string, the moment the finger that holds it there lets go (when it was fretted) or, `mono` (a line played
/// one note at a time), the next note on any string; the hits inside one span of `chords` ([`chord_spans`], [`held_spans`])
/// are one note and do not stop each other.
pub fn rings(presses: &[Press], hits: &[Hit], mono: bool, chords: &[(f64, f64)]) -> Vec<Ring> {
    let mut hs = hits.to_vec();
    sort_hits(&mut hs);
    hs.iter()
        .enumerate()
        .map(|(i, h)| {
            let fret = fretted(presses, h.string, h.t);
            let end = chords.iter().find(|(a, b)| a - 1e-6 <= h.t && h.t <= b + 1e-6).map(|c| c.1);
            let stops = |o: &&Hit| {
                o.string == h.string || (mono && o.t > h.t + 1e-6 && end.is_none_or(|end| o.t > end + 1e-6))
            };
            let mut t1 = hs[i + 1..].iter().find(stops).map_or(f64::INFINITY, |o| o.t);
            if fret > 0 {
                let off = presses
                    .iter()
                    .filter(|p| {
                        (p.string, p.fret) == (h.string, fret) && p.on - p.ease_in <= h.t && h.t <= p.off + p.ease_out
                    })
                    .map(|p| p.off)
                    .reduce(f64::min);
                if let Some(off) = off {
                    t1 = t1.min(off.max(h.t));
                }
            }
            Ring { t0: h.t, t1, string: h.string, fret, gain: h.gain }
        })
        .collect()
}

/// What the frames show of one string.
#[derive(Clone, Debug, Default)]
pub struct StringFrames {
    /// m: the half-width the blur reaches midway along the vibrating length.
    pub amp: Vec<f64>,
    /// Where the vibrating length starts (it runs to 1).
    pub u0: Vec<f64>,
    pub fret: Vec<i64>,
    /// For the shimmer.
    pub phase: Vec<f64>,
    /// The share (0..1) each fret is held down on it, for the frets that ever are.
    pub press: Vec<(i64, Vec<f64>)>,
}

/// `n` values in -1..1, the same for the same seed (a string's shimmer frame to frame).
fn noise(n: usize, seed: i64) -> Vec<f64> {
    Rng::new(seed).uniforms(-1.0, 1.0, n)
}

/// What the frames at the clip times `ts` show, per string 1..`strings`. `u_of_fret(string, fret)` is the u of a wire on a
/// string ([`fret_u`]). A string shows the last ring that started at or before the frame, its amplitude amp * gain *
/// exp(-(t - t0) / decay), eased to nothing over `damp` after its t1, flickering by `shimmer`.
pub fn frames(
    rings: &[Ring],
    presses: &[Press],
    ts: &[f64],
    p: &RingParams,
    u_of_fret: impl Fn(i64, i64) -> f64 + Sync,
    strings: usize,
) -> Vec<StringFrames> {
    (1..=strings as i64)
        .into_par_iter()
        .map(|string| {
            let mut mine: Vec<&Ring> = rings.iter().filter(|r| r.string == string).collect();
            mine.sort_by(|a, b| {
                let rest = |r: &Ring| (r.t1, r.fret as f64, r.gain);
                a.t0.total_cmp(&b.t0).then_with(|| rest(a).partial_cmp(&rest(b)).unwrap())
            });
            let starts: Vec<f64> = mine.iter().map(|r| r.u(&u_of_fret)).collect();
            let shimmer = if p.shimmer != 0.0 { noise(ts.len(), 7919 * string + 17) } else { Vec::new() };
            let mut out = StringFrames::default();
            for (i, &t) in ts.iter().enumerate() {
                let k = mine.partition_point(|r| r.t0 <= t);
                let Some(r) = k.checked_sub(1).map(|k| mine[k]) else {
                    out.amp.push(0.0);
                    out.u0.push(0.0);
                    out.fret.push(0);
                    continue;
                };
                let mut a = p.amp * r.gain * (-(t - r.t0) / p.decay).exp();
                if r.t1.is_finite() {
                    a *= 1.0 - if p.damp > 0.0 { smooth((t - r.t1) / p.damp) } else { (t >= r.t1) as u8 as f64 };
                }
                if let Some(n) = shimmer.get(i) {
                    a *= 1.0 + p.shimmer * n;
                }
                out.amp.push(if a < MIN_AMP { 0.0 } else { a });
                out.u0.push(starts[k - 1]);
                out.fret.push(r.fret);
            }
            out.phase =
                noise(ts.len(), 104729 * string + 3).iter().map(|n| np::round(n.abs() * 100.0, 3)).collect();
            for p in presses.iter().filter(|p| p.string == string) {
                let at = match out.press.iter().position(|h| h.0 == p.fret) {
                    Some(at) => at,
                    None => {
                        out.press.push((p.fret, vec![0.0; ts.len()]));
                        out.press.len() - 1
                    }
                };
                let held = &mut out.press[at].1;
                if ts.is_sorted() {
                    // only the frames it holds: nothing outside its easing
                    let from = ts.partition_point(|t| *t < p.on - p.ease_in);
                    let to = ts.partition_point(|t| *t <= p.off + p.ease_out).max(from);
                    for (h, t) in held[from..to].iter_mut().zip(&ts[from..to]) {
                        *h = h.max(p.value(*t));
                    }
                } else {
                    for (h, t) in held.iter_mut().zip(ts) {
                        *h = h.max(p.value(*t));
                    }
                }
            }
            out
        })
        .collect()
}

impl Ring {
    fn u(&self, u_of_fret: &impl Fn(i64, i64) -> f64) -> f64 {
        u_of_fret(self.string, self.fret)
    }
}

// ================================================================================================ the shape of a string

/// The string's axis points at the nut and at the saddle, the prop's frame.
pub fn axis(neck: &Neck, string: i64) -> Result<(DVec3, DVec3)> {
    let s = neck.string(string)?;
    Ok((s.nut, s.bridge))
}

/// The place of a point along the string, by projection on its axis: 0 at the nut, 1 at the saddle (beyond them outside: the
/// headstock, the tail).
pub fn u_of((a, b): (DVec3, DVec3), p: DVec3) -> f64 {
    let d = b - a;
    (p - a).dot(d) / d.dot(d)
}

/// The u of the along-coordinate `s` (the neck's `along`) on the string.
pub fn u_at(neck: &Neck, string: i64, s: f64) -> Result<f64> {
    let (a, b) = axis(neck, string)?;
    let (a, b) = (a.dot(neck.along), b.dot(neck.along));
    Ok((a - s) / (a - b))
}

/// The u of wire `fret` (0: the nut) on the string: where its vibrating length starts when it is held there.
pub fn fret_u(neck: &Neck, string: i64, fret: i64) -> Result<f64> {
    if fret == 0 {
        return Ok(0.0);
    }
    let wire = usize::try_from(fret).ok().and_then(|f| neck.wires.get(f));
    u_at(neck, string, *wire.ok_or_else(|| anyhow!("fret {fret} is not on the neck"))?)
}

/// Where a string's axis lies while a finger holds it down behind a wire: straight from the nut to the finger, along the
/// wire's crown to the wire, straight to the saddle.
#[derive(Clone, Copy, Debug)]
pub struct PressedAxis {
    ends: (DVec3, DVec3),
    u: [f64; 4],
    at: [DVec3; 4],
}

pub fn pressed_axis(neck: &Neck, string: i64, fret: i64, press: f64) -> Result<PressedAxis> {
    let zs = &neck.wires;
    if !(1..zs.len() as i64).contains(&fret) {
        bail!("fret {fret} is not a wire of the neck (1..{})", zs.len() - 1);
    }
    let k = fret as usize;
    let ends = axis(neck, string)?;
    let r = neck.string(string)?.radius;
    let finger = zs[k] + press * (zs[k - 1] - zs[k]);
    // the axis held down at a coordinate: at the wire crown's height plus the string's radius
    let held = |s: f64| {
        let p = neck.string_point(string, s)?;
        let n = neck.normal;
        Ok::<_, anyhow::Error>(p - (p - neck.frets[k]).dot(n) * n + n * (neck.fret_height + r))
    };
    Ok(PressedAxis {
        ends,
        u: [0.0, u_at(neck, string, finger)?, fret_u(neck, string, fret)?, 1.0],
        at: [ends.0, held(finger)?, held(zs[k])?, ends.1],
    })
}

impl PressedAxis {
    /// The axis at `u`; outside 0..1 where it lies anyway.
    pub fn at(&self, u: f64) -> DVec3 {
        let (a, b) = self.ends;
        if !(0.0..=1.0).contains(&u) {
            return a + u * (b - a);
        }
        let k = (1..3).find(|&k| u < self.u[k]).unwrap_or(3);
        let f = (u - self.u[k - 1]) / (self.u[k] - self.u[k - 1]);
        self.at[k - 1] + f * (self.at[k] - self.at[k - 1])
    }

    /// How far a point of the string's surface moves when the finger holds the string down: its ring moves with the axis.
    pub fn offset(&self, point: DVec3) -> DVec3 {
        let (a, b) = self.ends;
        let u = u_of(self.ends, point);
        self.at(u) - (a + u * (b - a))
    }
}

/// How far each point of the string's surface (prop frame) moves when a finger holds it down behind wire `fret`.
pub fn press_offsets(neck: &Neck, string: i64, points: &[DVec3], fret: i64, press: f64) -> Result<Vec<DVec3>> {
    let axis = pressed_axis(neck, string, fret, press)?;
    Ok(points.iter().map(|p| axis.offset(*p)).collect())
}

/// sin(pi (u - u0) / (1 - u0)) on u0..1, 0 elsewhere: the first mode of a string vibrating from u0 to the saddle.
pub fn profile(u: f64, u0: f64) -> f64 {
    let s = (u - u0) / (1.0 - u0).max(1e-9);
    if (0.0..=1.0).contains(&s) { (PI * s).sin() } else { 0.0 }
}

/// How far each point of the string's surface (prop frame) moves when it rings `wide` metres wide at its antinode with its
/// vibrating length from u0 to the saddle: its offset from the axis grows by the profile across the board (square to the
/// string) and by [`ECC`] of it out of it, so the ring of points becomes the ellipse the swinging string sweeps.
pub fn ring_offsets(neck: &Neck, string: i64, points: &[DVec3], u0: f64, wide: f64) -> Result<Vec<DVec3>> {
    let (a, b) = axis(neck, string)?;
    let unit = crate::nums::unit;
    let d = unit(b - a);
    let ex = unit(crate::nums::square(neck.across, d));
    let mut ey = unit(d.cross(ex));
    if ey.dot(neck.normal) < 0.0 {
        ey = -ey;
    }
    Ok(points
        .iter()
        .map(|&p| {
            let u = u_of((a, b), p);
            let r = p - (a + u * (b - a));
            let r = r / r.length().max(1e-12);
            wide * profile(u, u0) * (r.dot(ex) * ex + ECC * r.dot(ey) * ey)
        })
        .collect())
}
