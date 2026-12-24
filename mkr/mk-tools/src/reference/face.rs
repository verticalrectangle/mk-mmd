//! Head pose, blinks, eyelid rest level, gaze shifts, mouth activity and head oscillations of one clip, from the face's
//! expressions, points and transform. Grade B against `face`.
//!
//! Degrees: pitch_up + = chin up (looking down is negative), relative to the camera axis; yaw + = nose towards image-right;
//! roll + = top of the head towards image-left (counter-clockwise on screen). Eye-in-head angles use the same signs. Gaze =
//! head + eye-in-head.

use glam::{DMat3, DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::g;
use serde_json::{Value, json};

use super::dsp::{
    self, count, crossing, describe, dilate, events, frames, gsmooth, interp_gaps, median, only, percentile, picked, runs,
    scalar, scalar_with, share, sig, sig_to,
};
use super::see::face::rotation;
use super::track::Track;

/// Places of the expressions read here.
mod shape {
    pub const BLINK: [usize; 2] = [9, 10];
    pub const DOWN: [usize; 2] = [11, 12];
    pub const IN: [usize; 2] = [13, 14];
    pub const OUT: [usize; 2] = [15, 16];
    pub const UP: [usize; 2] = [17, 18];
    pub const JAW: usize = 25;
    pub const SMILE: [usize; 2] = [44, 45];
}

/// Assumed eye rotation at a look expression of 1.0 (+-30 %; iris points suggest 16-40).
pub const EYE_FULL_DEG: f64 = 30.0;
/// Beyond this the face is near profile: lid, eye and mouth scores are unreliable.
const YAW_MAX: f64 = 55.0;
/// Lid closure score above which the lids cover the iris: no eye direction (0.35-0.5 is a downcast gaze).
const CLOSED: f64 = 0.5;
/// Least rise of the lid closure score over its local baseline for a blink.
pub const BLINK_DEPTH: f64 = 0.25;
pub const BLINK_FWHM_S: [f64; 2] = [0.06, 0.6];
/// A fixation: the gaze stays within this of its running median for ...
pub const FIX_RADIUS_DEG: f64 = 4.0;
/// ... at least this long.
pub const FIX_MIN_S: f64 = 0.2;
/// A gaze shift: two neighbouring fixations at least this far apart.
pub const SHIFT_MIN_DEG: f64 = 6.0;
/// A blink within this of a gaze shift counts as part of it.
pub const SHIFT_NEAR_S: f64 = 0.4;
/// Nose tip moving more than this many face widths between two tracked frames ...
const FACE_JUMP_WIDTHS: f64 = 0.7;
/// ... plus this many per second of gap = the tracker changed person.
const FACE_JUMP_PER_S: f64 = 4.0;
/// jawOpen above this = mouth open.
const MOUTH_OPEN: f64 = 0.12;
/// jawOpen range within 0.5 s above this = the mouth is moving (talking / singing).
const MOUTH_MOVING: f64 = 0.08;
/// Mean mouthSmileLeft/Right above this = smiling.
pub const SMILE: f64 = 0.3;

/// Pitch up, yaw and roll in degrees of a head's transform (rows first), its scale left out: yaw about the head's vertical
/// axis, then pitch about its lateral axis, then roll about the nose axis. NaN for a transform that is not there.
pub fn head_angles(m: &[f32; 16]) -> [f64; 3] {
    let m = m.map(f64::from);
    let row = |i: usize| DVec3::new(m[i * 4], m[i * 4 + 1], m[i * 4 + 2]);
    if !(0..3).all(|i| row(i).is_finite()) {
        return [f64::NAN; 3];
    }
    // The transposed matrix has the rows as columns.
    let r = rotation(DMat3::from_cols(row(0), row(1), row(2)));
    let [x, y, z] = [r.x_axis, r.y_axis, r.z_axis];
    [y.z.clamp(-1.0, 1.0).asin(), x.z.atan2(z.z), y.x.atan2(y.y)].map(f64::to_degrees)
}

/// A brief peak of the lids' closure.
#[derive(Clone, Debug)]
pub struct Blink {
    pub t: f64,
    /// The rise over the baseline, and the score at the peak.
    pub depth: f64,
    pub level: f64,
    /// Width at half height, and at a fifth.
    pub fwhm_s: f64,
    pub total_s: Option<f64>,
}

/// Blinks = brief peaks of the lid closure score above its local baseline. An opening over 0.5 s keeps closures wider than
/// that and slow changes of lid level (gaze moving down, squinting) as the baseline, so only narrower events remain. An
/// event is a run of rise above 40 % of [`BLINK_DEPTH`] whose peak reaches it, with a width at half height inside
/// [`BLINK_FWHM_S`], clear of gaps and the series' ends.
pub fn detect_blinks(score: &[f64], fps: f64) -> Vec<Blink> {
    let n = score.len();
    let x = interp_gaps(score, frames(0.2, fps));
    let valid = dsp::finite(&x);
    if (count(&valid) as f64) < 2.0 * fps {
        return Vec::new();
    }
    let middle = median(&picked(&x, &valid));
    let filled: Vec<f64> = x.iter().map(|v| if v.is_finite() { *v } else { middle }).collect();
    let smooth = gsmooth(&filled, (0.025 * fps).max(0.7));
    let base = dsp::opening(&smooth, frames(0.5, fps) | 1);
    let rise: Vec<f64> =
        (0..n).map(|i| if valid[i] { (smooth[i] - base[i]).max(0.0) } else { 0.0 }).collect();
    let mut out = Vec::new();
    for r in runs(&rise.iter().map(|v| *v > 0.4 * BLINK_DEPTH).collect::<Vec<_>>()) {
        let peak = r.clone().reduce(|a, b| if rise[b] > rise[a] { b } else { a }).expect("a run is not empty");
        let around = &valid[r.start.saturating_sub(2)..(r.end + 2).min(n)];
        if rise[peak] < BLINK_DEPTH || r.start == 0 || r.end == n || around.contains(&false) {
            continue;
        }
        let width = |share: f64| {
            let at = |forward| crossing(&rise, peak, share * rise[peak], forward);
            Some((at(true)? - at(false)?) / fps)
        };
        let Some(half) = width(0.5).filter(|w| (BLINK_FWHM_S[0].max(1.5 / fps)..=BLINK_FWHM_S[1]).contains(w)) else {
            continue;
        };
        out.push(Blink { t: peak as f64 / fps, depth: rise[peak], level: smooth[peak], fwhm_s: half, total_s: width(0.2) });
    }
    out
}

/// A series of directions (yaw, pitch) in degrees; NaN where there is none.
type Gaze = Vec<DVec2>;

const NOWHERE: DVec2 = DVec2::NAN;

/// The eyes' direction in the head from the look expressions; none where the lids cover the eye (the network says "looking
/// down" for closed lids).
fn eye_in_head(tr: &Track, closure: &[f64], fps: f64) -> Gaze {
    let s = |i: usize| tr.shape(i);
    let ([dl, dr], [il, ir], [ol, or], [ul, ur]) =
        (shape::DOWN.map(s), shape::IN.map(s), shape::OUT.map(s), shape::UP.map(s));
    // A frame without closure has no eyes either.
    let shut: Vec<bool> = closure.iter().map(|c| c.is_nan() || *c > CLOSED).collect();
    let shut = dilate(&shut, frames(0.06, fps).max(1));
    (0..tr.n)
        .map(|i| {
            let yaw = (ol[i] + ir[i] - il[i] - or[i]) / 2.0;
            let pitch = (ul[i] + ur[i] - dl[i] - dr[i]) / 2.0;
            if shut[i] { NOWHERE } else { DVec2::new(yaw, pitch) * EYE_FULL_DEG }
        })
        .collect()
}

/// The median of each component.
fn middle(g: &[DVec2]) -> DVec2 {
    let of = |f: fn(&DVec2) -> f64| median(&g.iter().map(f).collect::<Vec<_>>());
    DVec2::new(of(|v| v.x), of(|v| v.y))
}

/// The median of what is there of a stretch, None with fewer than two.
fn settled(g: &[DVec2]) -> Option<DVec2> {
    let v: Vec<DVec2> = g.iter().copied().filter(|v| v.is_finite()).collect();
    (v.len() >= 2).then(|| middle(&v))
}

/// A stretch the gaze rests: frames `from..to` around `at`.
#[derive(Clone, Copy, Debug)]
pub struct Fixation {
    pub from: usize,
    pub to: usize,
    pub at: DVec2,
}

/// Values kept in order, for the median of a growing stretch.
struct Sorted(Vec<f64>);

impl Sorted {
    fn put(&mut self, v: f64) {
        let at = self.0.partition_point(|x| *x < v);
        self.0.insert(at, v);
    }

    fn median(&self) -> f64 {
        let (v, m) = (&self.0, self.0.len() / 2);
        if v.len() % 2 == 1 { v[m] } else { (v[m - 1] + v[m]) / 2.0 }
    }
}

/// Stretches of at least [`FIX_MIN_S`] where the samples stay within [`FIX_RADIUS_DEG`] of their running median (a lone
/// outlier is tolerated), never spanning a gap.
pub fn fixations(g: &[DVec2], fps: f64) -> Vec<Fixation> {
    let n = g.len();
    let least = frames(FIX_MIN_S, fps).max(3);
    let mut out = Vec::new();
    let mut i = 0;
    while i + least <= n {
        let first = &g[i..i + least];
        let at = middle(first);
        // A gap makes the distance NaN, which is not within.
        if !first.iter().all(|v| v.distance(at) <= FIX_RADIUS_DEG) {
            i += 1;
            continue;
        }
        let (mut xs, mut ys) = (Sorted(Vec::new()), Sorted(Vec::new()));
        first.iter().for_each(|v| (xs.put(v.x), ys.put(v.y)).0);
        let mut j = i + least;
        while j < n && g[j].is_finite() {
            xs.put(g[j].x);
            ys.put(g[j].y);
            let at = DVec2::new(xs.median(), ys.median());
            let far = |v: &DVec2| v.distance(at) > FIX_RADIUS_DEG;
            if far(&g[j]) && g.get(j + 1).filter(|v| v.is_finite()).is_none_or(far) {
                break;
            }
            j += 1;
        }
        out.push(Fixation { from: i, to: j, at: middle(&g[i..j]) });
        i = j;
    }
    out
}

/// The gaze going from one fixation to the next.
#[derive(Clone, Debug)]
pub struct Shift {
    /// Distance between the two fixations' middles (deg).
    pub amp: f64,
    /// When the gaze has covered 10 % and 90 % of it.
    pub t_on: f64,
    pub t_off: f64,
    pub rise_gaze_s: f64,
    pub peak_deg_s: f64,
    /// Mostly up or down.
    pub vertical: bool,
    /// How far the head turned between the ends of the two fixations, and its share of the shift.
    pub head_amp: Option<f64>,
    pub head_share: Option<f64>,
    /// The head's 10 -> 90 % time, when it moved 3 deg or more.
    pub head_rise_s: Option<f64>,
    /// How long the gaze then stayed, when another shift ends it.
    pub dwell_s: Option<f64>,
}

/// When a progress curve passes 10 % and 90 % around sample `centre`, looking inside `within`; in samples.
fn rise(s: &[f64], centre: usize, within: std::ops::Range<usize>) -> Option<(f64, f64)> {
    let within = within.start..within.end.min(s.len());
    if within.len() < 3 {
        return None;
    }
    let part = &s[within.clone()];
    let c = centre.saturating_sub(within.start).min(part.len() - 1);
    let (a, b) = (crossing(part, c, 0.1, false)?, crossing(part, c, 0.9, true)?);
    (b >= a).then_some((a + within.start as f64, b + within.start as f64))
}

/// The place in `r` where `s` is nearest to a half; places without a value come last.
fn halfway(s: &[f64], r: std::ops::Range<usize>) -> usize {
    let off = |i: usize| if s[i].is_nan() { 8.5 } else { (s[i] - 0.5).abs() };
    let start = r.start;
    r.reduce(|a, b| if off(b) < off(a) { b } else { a }).unwrap_or(start)
}

/// The gaze's shifts. The gaze is split into fixations; neighbouring ones closer than [`SHIFT_MIN_DEG`] are one. A shift is
/// the way between two that are that far or more apart and were tracked all the way between (at most 2.5 s).
pub fn gaze_shifts(gaze: &[DVec2], head: &[DVec2], fps: f64) -> Vec<Shift> {
    let n = gaze.len();
    let smooth = |g: &[DVec2]| -> Gaze {
        let of = |f: fn(&DVec2) -> f64| {
            gsmooth(&interp_gaps(&g.iter().map(f).collect::<Vec<_>>(), frames(0.25, fps)), (0.025 * fps).max(0.7))
        };
        of(|v| v.x).into_iter().zip(of(|v| v.y)).map(|(x, y)| DVec2::new(x, y)).collect()
    };
    let (gs, hs) = (smooth(gaze), smooth(head));
    let whole = |a: usize, b: usize| gs[a..(b + 1).min(n)].iter().all(|v| v.is_finite());
    let mut fx: Vec<Fixation> = Vec::new();
    for f in fixations(&gs, fps) {
        if let Some(p) = fx.last_mut()
            && f.from - p.to <= (0.5 * fps) as usize
            && whole(p.to, f.from)
            && f.at.distance(p.at) < SHIFT_MIN_DEG
        {
            p.to = f.to;
            p.at = middle(&gs[p.from..p.to]);
            continue;
        }
        fx.push(f);
    }
    // The head needs time after the eyes: the last 0.3 s of a fixation stand for settled.
    let last = frames(0.3, fps).max(2);
    let end = |f: &Fixation| settled(&hs[f.to.saturating_sub(last).max(f.from)..f.to]);
    let mut out: Vec<(usize, Shift)> = Vec::new();
    for (k, pair) in fx.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        let (e, s0) = (a.to, b.from);
        let d = b.at - a.at;
        let amp = d.length();
        if (s0 - e) as f64 > 2.5 * fps || !whole(e, s0) || amp < SHIFT_MIN_DEG {
            continue;
        }
        let along = |g: &[DVec2], from: DVec2, d: DVec2| -> Vec<f64> { g.iter().map(|v| (*v - from).dot(d) / d.length_squared()).collect() };
        let s = along(&gs, a.at, d);
        let (from, to) = ((a.from + a.to) / 2, (b.from + b.to) / 2);
        let (on, off) = rise(&s, halfway(&s, e..s0 + 1), from..to + 1).unwrap_or((e as f64, s0.min(n - 1) as f64));
        let (lo, hi) = ((e.max(3) - 2).max(1), (s0 + 2).min(n - 1));
        let peak = if hi > lo { dsp::largest((lo..hi).map(|i| gs[i + 1].distance(gs[i - 1]))) * fps / 2.0 } else { 0.0 };
        let mut sh = Shift {
            amp,
            t_on: on / fps,
            t_off: off / fps,
            rise_gaze_s: (off - on) / fps,
            peak_deg_s: peak,
            vertical: d.y.abs() > d.x.abs(),
            head_amp: None,
            head_share: None,
            head_rise_s: None,
            dwell_s: None,
        };
        let after = if (b.to - b.from) as f64 >= 0.4 * fps { end(&b) } else { None };
        if let (Some(before), Some(after)) = (end(&a), after) {
            let hd = after - before;
            sh.head_amp = Some(hd.length());
            sh.head_share = Some((hd.length() / amp).min(1.0));
            if hd.length() >= 3.0 {
                let hp = along(&hs, before, hd);
                sh.head_rise_s = rise(&hp, halfway(&hp, e..b.to.min(n)), from..b.to).map(|r| (r.1 - r.0) / fps);
            }
        }
        out.push((k, sh));
    }
    // The fixation between two shifts is a complete hold.
    for i in 1..out.len() {
        if out[i].0 == out[i - 1].0 + 1 {
            let f = fx[out[i].0];
            out[i - 1].1.dwell_s = Some((f.to - f.from) as f64 / fps);
        }
    }
    out.into_iter().map(|s| s.1).collect()
}

/// Mouth openness and activity from jawOpen; None with less than 2 s of it.
fn mouth_activity(jaw: &[f64], valid: &[bool], fps: f64, smile: &[f64]) -> Value {
    let j = interp_gaps(jaw, frames(0.2, fps));
    let ok: Vec<bool> = j.iter().zip(valid).map(|(v, k)| *k && v.is_finite()).collect();
    let seen = count(&ok);
    if (seen as f64) < 2.0 * fps {
        return Value::Null;
    }
    let middle = median(&picked(&j, &ok));
    let filled: Vec<f64> = j.iter().map(|v| if v.is_finite() { *v } else { middle }).collect();
    let swing = dsp::swing(&filled, frames(0.5, fps) | 1);
    let moving: Vec<bool> = ok.iter().zip(&swing).map(|(k, s)| *k && *s > MOUTH_MOVING).collect();
    // Consecutive tracked frames only.
    let steps: Vec<f64> = (1..j.len()).filter(|&i| ok[i] && ok[i - 1]).map(|i| (j[i] - j[i - 1]).abs()).collect();
    let level = picked(&j, &ok);
    let of_time = "fraction of tracked time";
    let mut res = json!({
        "definition": format!("jawOpen blendshape (0 closed .. 1 wide open); moving = range > {MOUTH_MOVING} within 0.5 s, open = above {MOUTH_OPEN}"),
        "observed_seconds": scalar(seen as f64 / fps, "s", seen, "frames"),
        "open_share": scalar(level.iter().filter(|v| **v > MOUTH_OPEN).count() as f64 / seen as f64, of_time, seen, "frames"),
        "moving_share": scalar(count(&moving) as f64 / seen as f64, of_time, seen, "frames"),
        "activity": scalar(dsp::mean(&steps) * fps, "jawOpen units / s (mean |d jawOpen / dt|)", seen, "frames"),
    });
    let s = picked(smile, &ok);
    if s.len() as f64 > fps {
        let much = s.iter().filter(|v| **v > SMILE).count() as f64 / s.len() as f64;
        res["smile"] = json!({
            "level": describe(&s, "mean mouthSmileLeft/Right"),
            "share_smiling": scalar(much, &format!("fraction of tracked time with the smile score above {SMILE}"), s.len(), "frames"),
        });
    }
    if count(&moving) as f64 >= fps {
        let level = picked(&j, &moving);
        res["level_when_moving"] = describe(&level, "jawOpen");
        res["peak_p90_when_moving"] =
            scalar(percentile(&level, 90.0), "jawOpen (90th percentile over moving frames)", level.len(), "frames");
        if let Some(o) = dsp::oscillation(&j, fps, &moving, 0.7, (fps / 2.0 - 1.0).min(8.0), 1.5, None) {
            res["cycle_period_s"] = scalar_with(
                o.period_s,
                "s (dominant open-close period while moving)",
                o.segments,
                "segments",
                "peak_distinct",
                json!(o.distinct),
            );
        }
    }
    res
}

fn stat(x: &[f64], keep: &[bool]) -> Value {
    let v = picked(x, keep);
    if v.len() <= 5 {
        return Value::Null;
    }
    json!({"mean": sig(dsp::mean(&v)), "std": sig(dsp::deviation(&v)), "p5": sig(percentile(&v, 5.0)),
           "p95": sig(percentile(&v, 95.0)), "unit": "deg", "n": v.len(), "n_basis": "frames"})
}

/// A clip's face frame by frame, and its events: what a sheet is drawn from.
pub struct Seen {
    pub blinks: Vec<Blink>,
    pub shifts: Vec<Shift>,
    pub pitch: Vec<f64>,
    pub yaw: Vec<f64>,
    pub roll: Vec<f64>,
    pub closure: Vec<f64>,
    pub jaw: Vec<f64>,
    pub ok: Vec<bool>,
}

/// Everything about the face of one clip. `usable`: the frames that may be used (no cuts). None when the face is tracked in
/// less than 30 % of the clip (profile views, tiny or hidden faces).
pub fn analyze(tr: &Track, usable: &[bool]) -> Option<(Value, Seen)> {
    let (n, fps) = (tr.n, tr.fps);
    let px = |f: usize, i: usize| DVec2::from(tr.face_at(f, i)) * DVec2::new(tr.w, tr.h);
    let raw: Vec<bool> = (0..n).map(|f| usable[f] && tr.face_at(f, 0)[0].is_finite()).collect();
    let width: Vec<f64> = (0..n).map(|f| px(f, 454).distance(px(f, 234))).collect();
    // Two people in the frame: the tracker may hop from one face to the other, with or without a gap in between. No head
    // moves that far between two tracked frames: the frames after such a jump are dropped for longer than any gap gets
    // bridged, so no event spans two people.
    let there: Vec<usize> = (0..n).filter(|f| raw[*f]).collect();
    let jumps: Vec<usize> = there
        .windows(2)
        .filter(|w| {
            let hop = px(w[1], 1).distance(px(w[0], 1)) / width[w[1]].max(1.0);
            hop > FACE_JUMP_WIDTHS + FACE_JUMP_PER_S * (w[1] - w[0]) as f64 / fps
        })
        .map(|w| w[1])
        .collect();
    let mut ok = raw;
    for &j in &jumps {
        ok[j..(j + (0.3 * fps).ceil() as usize + 1).min(n)].fill(false);
    }
    if share(&ok) < 0.30 {
        return None;
    }
    let angles: Vec<[f64; 3]> =
        tr.head.iter().zip(usable).map(|(m, u)| if *u { head_angles(m) } else { [f64::NAN; 3] }).collect();
    let [pitch, yaw, roll] = [0, 1, 2].map(|k| angles.iter().map(|a| a[k]).collect::<Vec<f64>>());
    let frontal: Vec<bool> = ok.iter().zip(&yaw).map(|(k, y)| *k && y.abs() <= YAW_MAX).collect();
    let both = |of: [usize; 2]| -> Vec<f64> {
        let [a, b] = of.map(|i| tr.shape(i));
        a.iter().zip(b).map(|(a, b)| (a + b) / 2.0).collect()
    };
    let closure = only(&both(shape::BLINK), &frontal);
    let seen = count(&ok);
    let mut res = json!({
        "coverage": scalar(share(&ok), "fraction of frames", n, "frames"),
        "tracked_seconds": scalar(seen as f64 / fps, "s", seen, "frames"),
        "face_width_px": scalar(median(&picked(&width, &ok)), "px (cheek to cheek)", seen, "frames"),
        "identity_jumps": jumps.len(),
    });

    let blinks = detect_blinks(&closure, fps);
    let eyes = eye_in_head(tr, &closure, fps);
    let head: Gaze = (0..n).map(|i| if frontal[i] { DVec2::new(yaw[i], pitch[i]) } else { NOWHERE }).collect();
    let gaze: Gaze = head.iter().zip(&eyes).map(|(h, e)| *h + *e).collect();
    let shifts = gaze_shifts(&gaze, &head, fps);
    let near: Vec<bool> = (0..n)
        .map(|i| {
            let t = i as f64 / fps;
            shifts.iter().any(|s| s.t_on - SHIFT_NEAR_S <= t && t <= s.t_off + SHIFT_NEAR_S)
        })
        .collect();
    res["blinks"] = blinks_report(&blinks, &closure, &frontal, &near, shifts.len(), fps);
    res["lids"] = lids_report(&blinks, &closure, &frontal, fps);
    res["gaze"] = gaze_report(&shifts, &gaze, &eyes, &frontal, fps);

    // Head pose, and its oscillations away from gaze shifts.
    let level: Vec<bool> = yaw.iter().map(|y| y.abs() <= 45.0).collect();
    let and = |a: &[bool], b: &[bool]| -> Vec<bool> { a.iter().zip(b).map(|(a, b)| *a && *b).collect() };
    let speed = (count(&frontal) > 5).then(|| {
        let of = |x: &[f64]| np::gradient(&gsmooth(&interp_gaps(x, frames(0.2, fps)), 1.0), 1.0);
        let v: Vec<f64> = of(&pitch).iter().zip(of(&yaw)).map(|(a, b)| a.hypot(b) * fps).collect();
        events(&picked(&v, &frontal), "deg/s (yaw+pitch angular speed)")
    });
    res["head_pose"] = json!({
        "convention": super::measure::HEAD_SIGNS,
        "pitch_up": stat(&pitch, &frontal), "yaw": stat(&yaw, &ok), "roll": stat(&roll, &and(&frontal, &level)),
        "speed_deg_s": speed,
    });
    let idle: Vec<bool> = (0..n).map(|i| frontal[i] && !near[i] && pitch[i].is_finite()).collect();
    let noise = (fps >= 20.0).then_some(4.0);
    let swing = |x: &[f64], keep: &[bool], lo: f64, hi: f64, least: f64, what: &str| {
        dsp::oscillation(x, fps, keep, lo, hi, least, noise).map(|o| o.report("deg", what))
    };
    res["head_motion"] = json!({
        "frames_used": scalar(count(&idle) as f64 / fps, "s (face tracked, no gaze shift within 0.4 s)", count(&idle), "frames"),
        "nod": swing(&pitch, &idle, 0.2, 1.5, 3.0, "head pitch, 0.2-1.5 Hz band, away from gaze shifts"),
        "sway_yaw": swing(&yaw, &idle, 0.15, 1.0, 6.0, "head yaw, 0.15-1 Hz band, away from gaze shifts"),
        "sway_roll": swing(&roll, &and(&idle, &level), 0.15, 1.0, 6.0, "head roll, 0.15-1 Hz band, away from gaze shifts"),
        "bob": swing(&pitch, &idle, 1.0, (fps / 2.0 - 1.0).min(3.5), 2.0, "head pitch, 1-3.5 Hz band (rhythmic head bobbing)"),
    });
    let jaw = tr.shape(shape::JAW);
    res["mouth"] = mouth_activity(&only(&jaw, &frontal), &frontal, fps, &only(&both(shape::SMILE), &frontal));
    Some((res, Seen { blinks, shifts, pitch, yaw, roll, closure, jaw, ok }))
}

fn blinks_report(blinks: &[Blink], closure: &[f64], frontal: &[bool], near: &[bool], shifts: usize, fps: f64) -> Value {
    let n = closure.len();
    let valid = dsp::finite(&interp_gaps(closure, frames(0.2, fps)));
    let seen = count(&valid) as f64 / fps;
    let alone_s = (0..n).filter(|i| valid[*i] && !near[*i]).count() as f64 / fps;
    let alone = blinks.iter().filter(|b| !near[frames(b.t, fps).min(n - 1)]).count();
    let with = blinks.len() - alone;
    let between: Vec<f64> = blinks
        .windows(2)
        .filter(|w| !frontal[(w[0].t * fps) as usize..((w[1].t * fps) as usize + 1).min(n)].contains(&false))
        .map(|w| w[1].t - w[0].t)
        .collect();
    let rate = |k: usize, s: f64, least: f64| if s > 0.0 && s >= least { 60.0 * k as f64 / s } else { f64::NAN };
    let of = |f: fn(&Blink) -> f64| blinks.iter().map(f).collect::<Vec<_>>();
    let total: Vec<f64> = blinks.iter().filter_map(|b| b.total_s).collect();
    let [lo, hi] = BLINK_FWHM_S;
    json!({
        "definition": format!(
            "brief peaks of the lid closure score (mean eyeBlinkLeft/Right) over its local baseline (opening over 0.5 s): rise >= \
             {BLINK_DEPTH}, width at half height {lo}-{hi} s; closures wider than 0.5 s (eyes shut while singing, laughing) are not blinks"
        ),
        "observed_seconds": scalar(seen, "s", count(&valid), "frames"),
        "count": scalar(blinks.len() as f64, "blinks", blinks.len(), "events"),
        "rate_per_min": scalar(rate(blinks.len(), seen, 0.0), "blinks/min over all observed time", blinks.len(), "events"),
        "spontaneous": {
            "definition": format!("blinks further than {SHIFT_NEAR_S} s from a gaze shift (the performance stage adds a blink to each gaze event itself)"),
            "count": alone, "observed_seconds": sig(alone_s),
            "rate_per_min": scalar_with(rate(alone, alone_s, 3.0), "blinks/min outside gaze shifts", alone, "events", "observed_seconds", sig(alone_s)),
        },
        "at_gaze_shift": {
            "count": with,
            "per_shift": scalar_with(if shifts > 0 { with as f64 / shifts as f64 } else { f64::NAN },
                                     &format!("blinks within {SHIFT_NEAR_S} s of a shift, per shift"), with, "events", "shifts", json!(shifts)),
        },
        "duration_fwhm": events(&of(|b| b.fwhm_s), "s (width at half height)"),
        "duration_total_20pct": events(&total, "s (width at 20 % of the closure)"),
        "depth": events(&of(|b| b.depth), "closure score rise"),
        "interval": events(&between, "s"),
        "times_s": blinks.iter().map(|b| sig_to(b.t, 3)).collect::<Vec<_>>(),
    })
}

/// How far the lids are closed away from blinks.
fn lids_report(blinks: &[Blink], closure: &[f64], frontal: &[bool], fps: f64) -> Value {
    let mut at = vec![false; closure.len()];
    blinks.iter().for_each(|b| at[frames(b.t, fps)] = true);
    let around = dilate(&at, frames(0.3, fps));
    let rest: Vec<f64> = closure.iter().zip(&around).filter(|(c, a)| !**a && **c < CLOSED).map(|(c, _)| *c).collect();
    if rest.len() <= 5 {
        return Value::Null;
    }
    let shut: Vec<bool> = closure.iter().map(|c| *c > 0.5).collect();
    let long: Vec<usize> = runs(&shut).iter().map(|r| r.len()).filter(|l| *l as f64 / fps >= 0.4).collect();
    json!({
        "definition": format!("lid closure score (0 open .. 1 shut) away from blinks, eyes visibly open (< {CLOSED:.2}); shut = above 0.5 for >= 0.4 s"),
        "rest_level": scalar(median(&rest), "closure score (median)", rest.len(), "frames"),
        "p10_p90": [sig(percentile(&rest, 10.0)), sig(percentile(&rest, 90.0))],
        "eyes_shut_share": scalar(long.iter().sum::<usize>() as f64 / count(frontal).max(1) as f64, "fraction of tracked time", long.len(), "episodes"),
    })
}

fn gaze_report(shifts: &[Shift], gaze: &[DVec2], eyes: &[DVec2], frontal: &[bool], fps: f64) -> Value {
    let seen = gaze.iter().filter(|g| g.is_finite()).count();
    let seconds = seen as f64 / fps;
    let n = shifts.len();
    let all = |f: fn(&Shift) -> f64| shifts.iter().map(f).collect::<Vec<_>>();
    let some = |f: fn(&Shift) -> Option<f64>| shifts.iter().filter_map(f).collect::<Vec<_>>();
    let big: Vec<f64> = shifts.iter().filter(|s| s.amp >= 10.0).filter_map(|s| s.head_share).collect();
    let far = picked(&eyes.iter().map(|e| e.length()).collect::<Vec<_>>(), frontal);
    let eye = |f: fn(&DVec2) -> f64| stat(&eyes.iter().map(f).collect::<Vec<_>>(), frontal);
    let up = if n > 0 { shifts.iter().filter(|s| s.vertical).count() as f64 / n as f64 } else { f64::NAN };
    json!({
        "definition": format!(
            "gaze = head yaw/pitch + eye-in-head from the look blendshapes (x {} deg per score unit, assumed); fixations = stays within {} deg \
             for >= {} s; a shift = the transition between two fixations >= {} deg apart; a hold = the time spent in a fixation between two \
             shifts; undefined while the eyes are shut",
            g(EYE_FULL_DEG), g(FIX_RADIUS_DEG), g(FIX_MIN_S), g(SHIFT_MIN_DEG)
        ),
        "observed_seconds": scalar(seconds, "s", seen, "frames"),
        "shifts": {
            "count": n,
            "rate_per_10s": scalar_with(if seconds >= 3.0 { 10.0 * n as f64 / seconds } else { f64::NAN }, "gaze shifts / 10 s", n, "events", "observed_seconds", sig(seconds)),
            "amplitude": events(&all(|s| s.amp), "deg"),
            "peak_speed": events(&all(|s| s.peak_deg_s), "deg/s"),
            "rise_gaze": events(&all(|s| s.rise_gaze_s), "s (gaze 10 -> 90 %)"),
            "head_rise": events(&some(|s| s.head_rise_s), "s (head 10 -> 90 %, shifts where the head moves >= 3 deg)"),
            "head_amp": events(&some(|s| s.head_amp), "deg"),
            "head_share": events(&big, "share of the settled gaze change taken by the head (shifts >= 10 deg)"),
            "vertical_share": scalar(up, "share of shifts mostly up/down", n, "events"),
            "times_s": shifts.iter().map(|s| sig_to(s.t_on, 3)).collect::<Vec<_>>(),
        },
        "hold": events(&some(|s| s.dwell_s), "s (time in a fixation between two shifts)"),
        "eye_in_head": {
            "yaw": eye(|e| e.x), "pitch": eye(|e| e.y),
            "p95_magnitude": scalar(if far.len() > 10 { percentile(&far, 95.0) } else { f64::NAN },
                                    "deg (95th percentile of the eye-in-head angle, eyes open)", far.len(), "frames"),
        },
    })
}
