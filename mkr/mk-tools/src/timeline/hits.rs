//! Hit lanes (docs/design.md: Timeline, hit lanes): the moments a project keys things on, from the cached Demucs stems of a
//! timeline's song span, in clip seconds, as `[audio] hits` takes them (a JSON object of named lists). Grade B against
//! `hits`.
//!
//! Three kinds of lane:
//! * onsets: when a band of a stem is struck: the spectral-flux detector of note onsets ([`S::band_onsets`]) with a shorter
//!   separation, so 16th-note rolls stay apart; each hit {t, db}, `db` the band's level just after the hit against the
//!   lane's loudest (0 = the loudest, -24 quieter). A hit must lift the band's level by [`MIN_JUMP`] dB over the moment
//!   before it (a fluctuation in the decay of a hit is none), hits more than [`RANGE_DB`] under the loudest are dropped, and
//!   between the onset lanes of one stem a hit that another lane has at the same moment (within [`SAME_S`]) far more
//!   prominently (by [`DOMINANCE`] dB, each against its own lane's loudest) is that lane's, leaking into this band: a kick's
//!   thump in the snare's band. Hits of two lanes at once (a kick and a snare together) both stay.
//! * gaps: when a stem (or the whole mix) falls silent: its level more than `drop_db` under its own running median (over
//!   [`GAP_WIN_S`]) for at least `min_s`; each {t, dur, db}: when the silence starts, how long it lasts, and how deep it is
//!   (dB under the median, negative).
//! * notes: onsets of a melodic stem with the pitch each note starts on: {t, db, midi} (`midi` the fundamental, a fraction
//!   of a semitone; the harmonic product spectrum of the 70 ms after the onset). A pitch is an estimate: an octave off on a
//!   weak fundamental happens.
//!
//! Default lanes ([`Lanes::default`]): kick, snare, hat (drums), stop (the mix), bass_out (bass), notes (other).

use std::path::Path;

use anyhow::{Result, bail};
use mk_base::np::{py_round, rint};
use mk_base::pyjson::g;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::analyze::Span;
use super::signal::{self as S, HOP, SR, Stereo};
use super::stems::{self, Stems};

const STEMS: [&str; 5] = ["drums", "bass", "other", "vocals", "mix"];
/// s: hits closer than this are one (16ths stay apart up to 250 bpm).
const MIN_SEP: f64 = 0.06;
/// dB: hits quieter than the lane's loudest by more than this are leakage.
const RANGE_DB: f64 = 24.0;
/// Samples of the window the band's level is read with (23 ms: a 16th roll stays apart).
const LEVEL_N: usize = 1024;
/// s after a hit over which its level is read ...
const LEVEL_S: f64 = 0.05;
/// ... and the stretch before it (s before the hit) it must rise from ...
const BEFORE_S: (f64, f64) = (0.035, 0.012);
/// ... by at least this (dB).
const MIN_JUMP: f64 = 4.0;
/// s: hits of two lanes this close are one moment.
const SAME_S: f64 = 0.015;
/// dB: a hit this much more prominent in a sibling lane is that lane's.
const DOMINANCE: f64 = 12.0;
/// s: the running median a gap is measured against.
const GAP_WIN_S: f64 = 3.0;
/// s after a note onset whose spectrum gives its pitch.
const PITCH_S: (f64, f64) = (0.01, 0.08);
/// Hz: the fundamentals a note may have.
const PITCH_RANGE: (f64, f64) = (55.0, 2000.0);

/// One moment of a lane (clip seconds).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hit {
    pub t: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dur: Option<f64>,
    pub db: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Onsets,
    Gaps,
    Notes,
}

/// A lane: a stem and either its band (Hz: floor, ceiling) or, for gaps, the drop (dB) and the least length (s).
#[derive(Clone, Debug, PartialEq)]
pub struct Lane {
    pub name: String,
    pub kind: Kind,
    pub stem: String,
    pub a: f64,
    pub b: f64,
}

impl Lane {
    fn new(name: &str, kind: Kind, stem: &str, a: f64, b: f64) -> Self {
        Lane { name: name.into(), kind, stem: stem.into(), a, b }
    }

    /// A lane given on the command line: `NAME=STEM:LO-HI` for onsets and notes, `NAME=STEM:DROP:SECONDS` for gaps.
    pub fn parse(text: &str, kind: Kind) -> Result<Lane> {
        let number = |s: &str| s.trim().parse::<f64>().ok();
        let parts = text.split_once('=').and_then(|(name, rest)| rest.split_once(':').map(|(stem, val)| (name, stem, val)));
        if let Some((name, stem, val)) = parts {
            if !STEMS.contains(&stem) {
                bail!("'{text}': stem '{stem}' is none of {}", STEMS.join(", "));
            }
            let pair = val.split_once(if kind == Kind::Gaps { ':' } else { '-' });
            if let Some((a, b)) = pair.and_then(|(a, b)| Some((number(a)?, number(b)?))) {
                return Ok(Lane::new(name.trim(), kind, stem, a, b));
            }
        }
        bail!("'{text}': expected {}", if kind == Kind::Gaps { "NAME=STEM:DROP_DB:SECONDS" } else { "NAME=STEM:LO-HI" })
    }

    fn meta(&self) -> Value {
        match self.kind {
            Kind::Gaps => json!({"kind": "gaps", "stem": self.stem, "drop_db": self.a, "min_s": self.b}),
            k => json!({"kind": if k == Kind::Onsets { "onsets" } else { "notes" }, "stem": self.stem,
                        "band": [self.a, self.b], "range_db": RANGE_DB}),
        }
    }
}

/// The lanes to compute, in the order they are written.
#[derive(Clone, Debug)]
pub struct Lanes(pub Vec<Lane>);

impl Default for Lanes {
    fn default() -> Self {
        Lanes(vec![
            Lane::new("kick", Kind::Onsets, "drums", 35.0, 150.0),
            Lane::new("snare", Kind::Onsets, "drums", 180.0, 1000.0),
            Lane::new("hat", Kind::Onsets, "drums", 7000.0, 16000.0),
            Lane::new("stop", Kind::Gaps, "mix", 10.0, 0.08),
            Lane::new("bass_out", Kind::Gaps, "bass", 14.0, 0.12),
            Lane::new("notes", Kind::Notes, "other", 200.0, 4000.0),
        ])
    }
}

impl Lanes {
    /// `lane` added after the others of its kind; one of the same name goes.
    pub fn set(&mut self, lane: Lane) {
        self.0.retain(|l| l.name != lane.name);
        let at = self.0.partition_point(|l| l.kind as u8 <= lane.kind as u8);
        self.0.insert(at, lane);
    }
}

/// The part of a signal a lane is read in: the clip starts `pre` s into it and lasts `duration`.
#[derive(Clone, Copy)]
pub struct Clip {
    pub pre: f64,
    pub duration: f64,
}

/// The hits {t, db} of a band in a mono signal.
pub fn onset_lane(x: &[f32], lo: f64, hi: f64, clip: Clip) -> Result<Vec<Hit>> {
    if !(0.0 < lo && lo < hi) {
        bail!("band {}-{} Hz: the floor must be positive and below the ceiling", g(lo), g(hi));
    }
    // A hit is no strum: no walking back.
    let how = S::Onsets { lo, hi, min_sep: MIN_SEP, start_frac: 1.01 };
    let (times, _) = S::band_onsets(x, SR, how, S::onset_latency(SR, lo, hi));
    if times.is_empty() {
        return Ok(Vec::new());
    }
    let level = S::band_db(x, lo, hi, SR, LEVEL_N);
    let hops = |s: f64| rint(s / HOP) as usize;
    let found: Vec<(f64, f64)> = times
        .iter()
        .filter_map(|t| {
            let i = hops(*t).min(level.len() - 1);
            let peak = level[i..(i + hops(LEVEL_S) + 1).min(level.len())].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let before = &level[i.saturating_sub(hops(BEFORE_S.0))..i.saturating_sub(hops(BEFORE_S.1)).max(1)];
            let before = before.iter().sum::<f64>() / before.len() as f64;
            let c = t - clip.pre;
            // A rise, not a wobble in the decay of the last hit.
            (c >= 0.0 && c <= clip.duration && peak - before >= MIN_JUMP).then_some((c, peak))
        })
        .collect();
    let top = found.iter().map(|f| f.1).fold(f64::NEG_INFINITY, f64::max);
    Ok(found
        .into_iter()
        .filter(|(_, p)| p - top >= -RANGE_DB)
        .map(|(t, p)| Hit { t: py_round(t, 3), dur: None, db: py_round(p - top, 1), midi: None })
        .collect())
}

/// Where a mono signal falls more than `drop_db` under its running median for at least `min_s`. A gap that starts before the
/// clip or runs past it is cut to it.
pub fn gap_lane(x: &[f32], drop_db: f64, min_s: f64, clip: Clip) -> Result<Vec<Hit>> {
    if drop_db <= 0.0 || min_s <= 0.0 {
        bail!("gap: drop {} dB and length {} s must be positive", g(drop_db), g(min_s));
    }
    let level = S::rms_db(x, SR, HOP);
    let half = (rint(GAP_WIN_S / HOP) as usize | 1).max(3) / 2;
    let under: Vec<f64> =
        S::running_median(&level, half, 1, false).iter().zip(&level).map(|((med, _), l)| l - med).collect();
    let mut out = Vec::new();
    let mut i = 0;
    for run in under.chunk_by(|a, b| (*a < -drop_db) == (*b < -drop_db)) {
        let (first, end) = (i, i + run.len());
        i = end;
        let a = (first as f64 * HOP - clip.pre).max(0.0);
        let b = (end as f64 * HOP - clip.pre).min(clip.duration);
        if run[0] < -drop_db && b - a >= min_s - 1e-9 {
            let deepest = run.iter().copied().fold(f64::INFINITY, f64::min);
            out.push(Hit { t: py_round(a, 3), dur: Some(py_round(b - a, 3)), db: py_round(deepest, 1), midi: None });
        }
    }
    Ok(out)
}

/// The fundamental (MIDI note number, fractional) of a mono signal just after `t` s: the harmonic product spectrum (the
/// spectrum times itself compressed 2, 3 and 4 times), peaked inside [`PITCH_RANGE`]; None when the stretch is silent or too
/// short.
pub fn pitch(x: &[f32], t: f64) -> Option<f64> {
    const N: usize = 1 << 15;
    let at = |s: f64| (rint((t + s) * SR).max(0.0) as usize).min(x.len());
    let seg = &x[at(PITCH_S.0)..at(PITCH_S.1)];
    if seg.len() < 256 || seg.iter().all(|v| *v == 0.0) {
        return None;
    }
    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(N);
    let (mut time, mut freq) = (plan.make_input_vec(), plan.make_output_vec());
    for ((o, v), w) in time.iter_mut().zip(seg).zip(S::hanning(seg.len())) {
        *o = *v as f64 * w;
    }
    plan.process(&mut time, &mut freq).expect("the buffers are the plan's own");
    let mag: Vec<f64> = freq.iter().map(|c| c.norm_sqr().sqrt()).collect();
    let hps = |i: usize| match mag.get(4 * i) {
        Some(m4) => mag[i] * mag[2 * i] * mag[3 * i] * m4,
        None => 0.0,
    };
    let sel = S::bins(N, SR, |f| (PITCH_RANGE.0..=PITCH_RANGE.1).contains(&f));
    let i = sel.reduce(|a, b| if hps(b) > hps(a) { b } else { a })?;
    if hps(i) == 0.0 {
        return None;
    }
    // The peak's vertex, between bins.
    let [y0, y1, y2] = [i - 1, i, i + 1].map(|k| (hps(k) + 1e-300).ln());
    let den = y0 - 2.0 * y1 + y2;
    let at = i as f64 + if den < 0.0 { 0.5 * (y0 - y2) / den } else { 0.0 };
    Some(69.0 + 12.0 * (at * SR / N as f64 / 440.0).log2())
}

/// Each onset lane without its stem's leakage between lanes: a hit that a sibling lane (same stem) has within [`SAME_S`] and
/// [`DOMINANCE`] dB more prominently is dropped.
fn separate(lanes: &[Lane], hits: &mut [Vec<Hit>]) {
    let onset = |i: usize| lanes[i].kind == Kind::Onsets;
    let keep: Vec<Vec<Hit>> = (0..lanes.len())
        .map(|i| {
            let sibling = |o: usize| o != i && onset(i) && onset(o) && lanes[o].stem == lanes[i].stem;
            let sibs: Vec<&Hit> = (0..lanes.len()).filter(|&o| sibling(o)).flat_map(|o| &hits[o]).collect();
            let leaks = |h: &Hit| sibs.iter().any(|g| (g.t - h.t).abs() <= SAME_S && g.db - h.db >= DOMINANCE);
            hits[i].iter().filter(|h| !leaks(h)).cloned().collect()
        })
        .collect();
    hits.iter_mut().zip(keep).for_each(|(h, k)| *h = k);
}

/// Every lane of an analysed window (its stems and the `mix` they were made from), in the lanes' order.
pub fn lanes(st: &Stems, mix: &Stereo, clip: Clip, lanes: &Lanes) -> Result<Vec<Vec<Hit>>> {
    let mut hits = lanes
        .0
        .par_iter()
        .map(|l| {
            let Some(stem) = (if l.stem == "mix" { Some(mix) } else { st.get(&l.stem) }) else {
                bail!("lane '{}': no stem '{}' (have bass, drums, mix, other, vocals)", l.name, l.stem);
            };
            let x = S::mono(stem);
            match l.kind {
                Kind::Onsets => onset_lane(&x, l.a, l.b, clip),
                Kind::Gaps => gap_lane(&x, l.a, l.b, clip),
                Kind::Notes => Ok(onset_lane(&x, l.a, l.b, clip)?
                    .into_par_iter()
                    .filter_map(|h| pitch(&x, h.t + clip.pre).map(|m| Hit { midi: Some(py_round(m, 1)), ..h }))
                    .collect()),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    separate(&lanes.0, &mut hits);
    Ok(hits)
}

/// [`lanes`] for an existing timeline, from its cached stems: the song span is read again the way `analyse` read it.
pub fn timeline_hits(tl: &Value, cache: &Path, context: f64, spec: &Lanes, log: &mut dyn FnMut(&str)) -> Result<Vec<Vec<Hit>>> {
    let span = Span::of(tl)?;
    let w = span.window(context)?;
    log("stems");
    lanes(&stems::stems(&w.mix, cache)?, &w.mix, Clip { pre: w.pre, duration: span.duration }, spec)
}

/// The stems of the window a timeline was analysed on, that window, and the seconds of song before clip time 0 in them;
/// from the stem cache only (an error when they are not there: nothing is separated).
pub fn cached_stems(tl: &Value, cache: &Path) -> Result<(Stems, Stereo, f64)> {
    let span = Span::of(tl)?;
    let w = span.read(span.context[0].max(span.context[1]))?;
    match stems::cached(&w.mix, cache)? {
        Some(st) => Ok((st, w.mix, w.pre)),
        None => bail!("the timeline's stems are not cached: run `mk timeline analyze` (it separates and caches them)"),
    }
}

/// The hits file: each lane's hits under its name.
pub fn to_json(spec: &Lanes, hits: &[Vec<Hit>]) -> Value {
    Value::Object(spec.0.iter().zip(hits).map(|(l, h)| (l.name.clone(), json!(h))).collect())
}

/// Numbers only, per lane: how many, per beat (with `beats`), for gaps their total length, and how the lane was read.
pub fn summary(spec: &Lanes, hits: &[Vec<Hit>], beats: &[f64]) -> Value {
    let extent = |v: &mut dyn Iterator<Item = f64>| v.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    let mut out = Map::new();
    for (lane, hits) in spec.0.iter().zip(hits) {
        let mut s = Map::new();
        s.insert("count".into(), json!(hits.len()));
        if beats.len() > 1 && !hits.is_empty() {
            s.insert("per_beat".into(), json!(py_round(hits.len() as f64 / beats.len() as f64, 2)));
        }
        if lane.kind == Kind::Gaps && !hits.is_empty() {
            s.insert("seconds".into(), json!(py_round(hits.iter().filter_map(|h| h.dur).sum(), 3)));
        }
        if lane.kind == Kind::Notes && !hits.is_empty() {
            let (lo, hi) = extent(&mut hits.iter().filter_map(|h| h.midi));
            s.insert("midi".into(), json!([lo, hi]));
        }
        if let Value::Object(meta) = lane.meta() {
            s.extend(meta);
        }
        out.insert(lane.name.clone(), Value::Object(s));
    }
    Value::Object(out)
}
