//! The pooled numbers of a set as performance parameters.
//!
//! `recommend` is shaped like a `[perform.<cast>]` table and holds only what the clips support; `why` has a reason, a
//! range, a count and a confidence for each; `skipped` says why one has no value. A value is the usual one (a median, a
//! pooled rate), its range what to vary it in (10th to 90th percentile of eight samples or more, else lowest to highest).

use mk_base::np;
use mk_base::pyjson::g;
use mk_build::maths::smoothstep;
use mk_build::perform::lowpass;
use serde_json::{Map, Value, json};

use super::dsp::{median, sig_to};

/// Less face time than this gives no rate, in seconds.
const LEAST_FACE_S: f64 = 20.0;
/// To turn a rise of the shoulders into a pitch of the chest: their width, and how far they are above its pivot.
const SHOULDERS_M: f64 = 0.38;
const LEVER_M: f64 = 0.25;
/// A swing under this many times the jitter is next to none.
const NOISE: f64 = 1.5;
/// Frames the performance stage's head and eyes follow behind ([`lowpass`]).
pub const HEAD_BEHIND: f64 = 3.0;
const EYES_BEHIND: f64 = 1.5;
/// The quickest rise asked for, in seconds, and the slowest.
const RISE: [f64; 2] = [0.1, 3.0];

/// Seconds a turn takes from 10 to 90 % when it is asked to rise over `rise` s and followed `behind` frames late.
pub fn turn_time(rise: f64, fps: f64, behind: f64) -> f64 {
    let n = np::rint((rise + 12.0 * behind / fps + 2.0) * fps) as usize;
    let at: Vec<f64> = (0..n).map(|i| i as f64 / fps).collect();
    let mut y: Vec<f64> = at.iter().map(|t| smoothstep(t / rise.max(1e-3))).collect();
    lowpass(&mut y, behind);
    let ends = np::interp(&[0.1, 0.9], &y, &at);
    ends[1] - ends[0]
}

/// The rise to ask for so that the turn takes `seconds` from 10 to 90 %; the quickest when following alone is slower.
pub fn rise_for(seconds: f64, fps: f64, behind: f64) -> f64 {
    let [mut a, mut b] = RISE;
    if turn_time(a, fps, behind) >= seconds {
        return a;
    }
    for _ in 0..30 {
        let m = (a + b) / 2.0;
        if turn_time(m, fps, behind) < seconds { a = m } else { b = m }
    }
    (a + b) / 2.0
}

/// What the clips say of the performance.
#[derive(Default)]
pub struct Advice {
    pub values: Map<String, Value>,
    pub why: Map<String, Value>,
    pub skipped: Map<String, Value>,
}

/// What one value stands on.
struct Ground<'a> {
    n: u64,
    basis: &'a str,
    range: Option<[f64; 2]>,
    tentative: bool,
    note: Option<String>,
}

impl Ground<'_> {
    /// Of a pooled entry: its count, what was counted, and its spread.
    fn of(d: &Value) -> Ground<'_> {
        Ground { n: count(d), basis: d["n_basis"].as_str().unwrap_or_default(), range: range(d), tentative: false, note: None }
    }

    fn noted(self, when: bool, note: impl FnOnce() -> String) -> Self {
        Ground { note: when.then(note), ..self }
    }

    fn ranged(self, range: Option<[f64; 2]>) -> Self {
        Ground { range, ..self }
    }

    fn tentative(self) -> Self {
        Ground { tentative: true, ..self }
    }
}

impl Advice {
    fn add(&mut self, path: &str, value: f64, why: String, on: Ground) {
        let v = json!(sig_to(value, 3));
        match path.split_once('.') {
            Some((table, key)) => self.values.entry(table).or_insert(json!({}))[key] = v,
            None => drop(self.values.insert(path.into(), v)),
        }
        let sure = if on.tentative || on.n < 8 { "low" } else if on.n < 20 { "medium" } else { "high" };
        let why = on.note.map_or(why.clone(), |n| format!("{why} [{n}]"));
        let range = on.range.map(|r| r.map(|v| sig_to(v, 3)));
        self.why.insert(path.into(), json!({"why": why, "range": range, "n": on.n, "n_basis": on.basis, "confidence": sure}));
    }

    fn skip(&mut self, path: &str, why: impl Into<String>) {
        self.skipped.insert(path.into(), Value::String(why.into()));
    }
}

fn count(d: &Value) -> u64 {
    d["n"].as_u64().unwrap_or(0)
}

/// A number of an entry, 0 where it has none.
fn num(d: &Value, key: &str) -> f64 {
    d[key].as_f64().unwrap_or(0.0)
}

fn range(d: &Value) -> Option<[f64; 2]> {
    let ends = if count(d) >= 8 { ["p10", "p90"] } else { ["min", "max"] };
    if count(d) < 2 {
        return None;
    }
    let [a, b] = ends.map(|k| d[k].as_f64());
    Some([a?, b?])
}

/// The parameters the pooled numbers `p` give, for a performance of `fps` frames a second.
pub fn recommend(p: &Value, fps: f64) -> Advice {
    let mut r = Advice::default();
    if p["clips"]["with_face"].as_array().is_none_or(Vec::is_empty) {
        for k in ["blink.per_min", "lids", "gaze", "head_share", "eye_max", "nod"] {
            r.skip(k, "no clip has a usable face (tracked in >= 50 % of the frames and >= 100 px wide)");
        }
    } else {
        lids(&mut r, p);
        gaze(&mut r, &p["gaze"], fps);
        head(&mut r, &p["head"]);
        mouth(&mut r, &p["mouth"]);
    }
    body(&mut r, &p["body"]);
    r
}

fn lids(r: &mut Advice, p: &Value) {
    let b = &p["blinks"]["spontaneous_rate_per_min"];
    let (n, seen) = (count(b), num(b, "observed_seconds"));
    if seen < LEAST_FACE_S {
        r.skip("blink.per_min", format!("only {seen:.0} s of usable face time outside gaze shifts (needs {} s)", g(LEAST_FACE_S)));
    } else if n == 0 {
        r.skip("blink.per_min", format!(
            "no blink in {seen:.0} s of usable face time: the rate is below ~{:.0}/min (staring, or eyes too small): keep the \
             performance default", 60.0 / seen
        ));
    } else {
        let why = format!(
            "pooled blinks outside gaze shifts: {n} in {seen:.0} s over {} clip(s) (blinks within 0.4 s of a gaze shift are left \
             out because the performance stage adds a blink to each gaze event)", b["n_clips"]
        );
        r.add("blink.per_min", num(b, "value"), why, Ground::of(b).ranged(range(&p["blinks"]["spontaneous_rate_by_clip"])));
    }
    let l = &p["lids"]["rest_level"];
    if count(l) == 0 {
        return r.skip("lids", "no clip had a resting lid level");
    }
    let shut = 100.0 * num(&p["lids"]["eyes_shut_share"], "median");
    let why = format!(
        "median resting lid closure score away from blinks (0 open .. 1 shut): {:.2} over {} clip(s); eyes shut for {shut:.0} % \
         of the time (median)", num(l, "median"), count(l)
    );
    r.add("lids", num(l, "median").clamp(0.0, 0.6), why, Ground::of(l));
}

fn gaze(r: &mut Advice, p: &Value, fps: f64) {
    let rate = &p["shift_rate_per_10s"];
    let seen = num(rate, "observed_seconds");
    if seen < LEAST_FACE_S {
        r.skip("gaze", format!("only {seen:.0} s of tracked gaze (needs {} s; gaze is undefined while the eyes are shut)", g(LEAST_FACE_S)));
    } else {
        let by = &p["shift_rate_by_clip"];
        let ends = (count(by) >= 2).then(|| [num(by, "min") / 2.0, num(by, "max") / 2.0]);
        let why = format!(
            "{} gaze shifts in {seen:.0} s over {} clip(s) = {:.2} shifts / 10 s; a performance gaze event is an out-and-back pair of \
             shifts, hence half", count(rate), rate["n_clips"], num(rate, "value")
        );
        r.add("gaze.rate_per_10s", num(rate, "value") / 2.0, why, Ground::of(rate).ranged(ends));
        turns(r, p, fps);
    }
    let h = &p["head_share"];
    if count(h) >= 3 {
        let why = format!("median share of the settled gaze change taken by the head over {} shifts of >= 10 deg", count(h));
        r.add("head_share", num(h, "median").clamp(0.0, 1.0), why, Ground::of(h));
    } else {
        r.skip("head_share", format!("{} shift(s) of >= 10 deg with a settled head (needs 3)", count(h)));
    }
    let e = &p["eye_in_head_p95"];
    if count(e) > 0 {
        let why = format!(
            "95th percentile of the eye-in-head angle (eyes open), median over {} clip(s); full-scale blendshape score taken as 30 deg",
            count(e)
        );
        r.add("eye_max", num(e, "median").clamp(8.0, 40.0), why, Ground::of(e).noted(true, || "blendshape angles are approximate".into()));
    }
}

/// How quick the turns of the gaze are, and how long it stays.
fn turns(r: &mut Advice, p: &Value, fps: f64) {
    let (head, eyes, hold) = (&p["head_rise"], &p["rise_gaze"], &p["hold"]);
    if count(eyes) == 0 {
        r.skip("gaze.rise_s", "no gaze shift was measured");
        return r.skip("gaze.hold_s", "no gaze shift was measured");
    }
    let (d, what, behind) = if count(head) >= 3 { (head, "head", HEAD_BEHIND) } else { (eyes, "gaze", EYES_BEHIND) };
    let rise = rise_for(num(d, "median"), fps, behind);
    let why = format!(
        "median {what} 10-90 % time {:.2} s over {} shifts; the performance stage's own follower already takes {:.2} s at {} fps, so \
         the smoothstep envelope needs this rise to reproduce the turn", num(d, "median"), count(d), turn_time(RISE[0], fps, behind), g(fps)
    );
    let on = Ground::of(d).ranged(range(d).map(|e| e.map(|s| rise_for(s, fps, behind))));
    r.add("gaze.rise_s", rise, why, on.noted(rise <= RISE[0], || "at the 0.1 s floor: the follower alone is as slow as the measured turns".into()));
    if count(hold) == 0 {
        return r.skip("gaze.hold_s", "no fixation was bounded by two shifts");
    }
    let why = format!(
        "median time spent in a fixation between two shifts {:.2} s over {} holds, plus the rise (the performance 'hold' runs from the \
         start of the turn to the start of the return)", num(hold, "median"), count(hold)
    );
    r.add("gaze.hold_s", num(hold, "median") + rise, why, Ground::of(hold).ranged(range(hold).map(|e| e.map(|s| s + rise))));
}

fn head(r: &mut Advice, p: &Value) {
    let (amp, period, noise) = (&p["nod_amp"], &p["nod_period"], &p["nod_noise"]);
    if count(amp) > 0 && count(period) > 0 {
        let jitter = num(noise, "median");
        let why = format!(
            "sinusoid-equivalent amplitude of head pitch in the 0.2-1.5 Hz band away from gaze shifts, median over {} clip(s)", count(amp)
        );
        let near = num(amp, "median") < NOISE * jitter;
        r.add("nod.deg", num(amp, "median"), why, Ground::of(amp).noted(near, || format!("close to landmark jitter ({jitter} deg): almost still")));
        let why = format!("dominant period of that band (spectral peak if distinct, else centroid), median over {} clip(s)", count(period));
        r.add("nod.period", num(period, "median"), why, Ground::of(period));
    } else {
        r.skip("nod", "no clip had long enough stretches of tracked head pitch away from gaze shifts (3 s)");
    }
    let bob = &p["bob_amp"];
    if count(bob) > 0 && num(bob, "median") >= 2.0 * num(&p["bob_noise"], "median") && num(bob, "median") > 0.3 {
        let why = format!(
            "head pitch amplitude in the 1-3.5 Hz band (period {} s), median over {} clip(s): rhythmic head bobbing well above landmark \
             jitter (the beat comes from the timeline, not from the clip)", num(&p["bob_period"], "median"), count(bob)
        );
        r.add("bob.deg", num(bob, "median"), why, Ground::of(bob));
    } else {
        r.skip("bob", "no rhythmic head motion above landmark jitter in the 1-3.5 Hz band");
    }
}

fn mouth(r: &mut Advice, p: &Value) {
    let talks = |id: &String| p["moving_share"]["by_clip"][id].as_f64().is_some_and(|v| v >= 0.15);
    let peaks = p["peak_p90_when_moving"]["by_clip"].as_object().into_iter().flatten();
    let peaks: Vec<f64> = peaks.filter(|(id, _)| talks(id)).filter_map(|(_, v)| v.as_f64()).collect();
    if peaks.is_empty() {
        return r.skip("sing.mouth", "no clip shows the mouth moving (talking / singing) for at least 15 % of the time");
    }
    let why = format!(
        "90th percentile of jawOpen over frames where the mouth moves, median over the {} clip(s) with the mouth moving >= 15 % of the \
         time; used 1:1 as the vowel morphs' peak weight", peaks.len()
    );
    let ends = (peaks.len() >= 2).then(|| [peaks.iter().copied().fold(f64::MAX, f64::min), peaks.iter().copied().fold(f64::MIN, f64::max)]);
    let on = Ground { n: peaks.len() as u64, basis: "clips", range: ends, tentative: false, note: None };
    r.add("sing.mouth", median(&peaks), why, on);
}

fn body(r: &mut Advice, p: &Value) {
    let (amp, period) = (&p["shoulder_sway_amp"], &p["shoulder_sway_period"]);
    if count(amp) > 0 {
        let jitter = num(&p["shoulder_sway_noise"], "median");
        let why = format!("sinusoid-equivalent amplitude of the shoulder-line angle in the 0.15-1 Hz band, median over {} clip(s)", count(amp));
        let near = num(amp, "median") < NOISE * jitter;
        r.add("sway.deg", num(amp, "median"), why, Ground::of(amp).noted(near, || format!("close to pose-landmark jitter ({jitter} deg): almost still")));
        r.add("sway.period", num(period, "median"), format!("dominant period of that band, median over {} clip(s)", count(period)), Ground::of(period));
    } else {
        r.skip("sway", "no clip shows both shoulders for 60 % of its length");
    }
    let (rate, amp) = (&p["breathing_rate"], &p["breathing_amp"]);
    if count(rate) == 0 {
        return r.skip("breath", "breathing is not resolvable in these clips (no distinct 0.15-0.7 Hz peak in the shoulder-midpoint \
                                 height): keep the performance defaults");
    }
    let why = format!(
        "spectral peak (0.15-0.7 Hz) of the shoulder-midpoint height, median over {} clip(s) where it was distinct", count(rate)
    );
    r.add("breath.per_min", num(rate, "median"), why, Ground::of(rate).tentative());
    let rise = num(amp, "median") / 100.0 * SHOULDERS_M;
    let why = format!(
        "shoulder rise {:.2} % of the shoulder width = {:.1} mm on a {SHOULDERS_M} m wide pair of shoulders, turned into a chest pitch \
         about a pivot {LEVER_M} m below them", num(amp, "median"), 1000.0 * rise
    );
    r.add("breath.deg", rise.atan2(LEVER_M).to_degrees(), why, Ground::of(amp).ranged(None).tentative());
}
