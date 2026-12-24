//! Shoulder sway and a breathing proxy from the body's points, hand speed and stillness from the hands'. All places have
//! the camera's motion taken out. Grade B against `body`.

use glam::DVec2;
use mk_base::np;
use mk_base::pyjson::g;
use serde_json::{Value, json};

use super::dsp::{self, count, frames, gsmooth, interp_gaps, median, only, percentile, picked, runs, share, sig, with_values};
use super::track::{HAND, Track};

/// First to little finger's knuckle, to scale hand motion to millimetres (assumption, +-10 %).
const HAND_WIDTH_MM: f64 = 80.0;
/// Palm speed below this = at rest (hand widths / s).
pub const REST_HW_S: f64 = 0.25;
/// A gesture: palm speed above 0.2 hw/s with a peak of at least this ...
const GESTURE_PEAK_HW_S: f64 = 0.6;
/// ... and a net travel of at least this many hand widths.
const GESTURE_MIN_TRAVEL_HW: f64 = 0.4;
/// The wrist and the four knuckles.
const PALM: [usize; 5] = [0, 5, 9, 13, 17];
const SHOULDERS: [usize; 2] = [11, 12];
/// Hz.
const BREATH_BAND: [f64; 2] = [0.15, 0.7];
const SWAY_BAND: [f64; 2] = [0.15, 1.0];
/// A breath lifts the shoulders by well under this share of their width.
const BREATH_MAX_PCT: f64 = 1.5;

/// The shoulder line's angle in degrees (an undirected line: folded into -90..90 so a person seen from behind does not wrap,
/// positive: subject-left shoulder lower on screen), its middle's height in shoulder widths, and its width in pixels; NaN where
/// either shoulder is not clearly in sight.
fn shoulders(tr: &Track, f: usize, cam: DVec2) -> [f64; 3] {
    let [l, r] = SHOULDERS.map(|i| tr.body_at(f, i));
    let [a, b] = [l, r].map(|p| DVec2::new(p[0] * tr.w, p[1] * tr.h) - cam);
    let d = a - b;
    let width = d.length();
    if !(l[3].min(r[3]) > 0.5 && width > 0.06 * tr.w) {
        return [f64::NAN; 3];
    }
    let turn = (d.y.atan2(d.x).to_degrees() + 90.0).rem_euclid(180.0) - 90.0;
    [turn, (a.y + b.y) / 2.0 / width.max(1.0), width]
}

/// Shoulder sway and breathing. Null when the shoulders are in sight in less than 60 % of the clip (face close-ups).
pub fn analyze(tr: &Track, cam: &[DVec2], usable: &[bool]) -> Value {
    let fps = tr.fps;
    let all: Vec<[f64; 3]> = (0..tr.n).map(|f| if usable[f] { shoulders(tr, f, cam[f]) } else { [f64::NAN; 3] }).collect();
    let [turn, high, width] = [0, 1, 2].map(|k| all.iter().map(|a| a[k]).collect::<Vec<f64>>());
    let ok = dsp::finite(&turn);
    if share(&ok) < 0.6 {
        return Value::Null;
    }
    let note = "; amp = sinusoid-equivalent amplitude sqrt(2 * band variance), noise_amp = what landmark jitter alone would give in this band";
    let sway = dsp::oscillation(&turn, fps, &ok, SWAY_BAND[0], SWAY_BAND[1], 6.0, Some(3.0)).map(|o| {
        let at: Vec<f64> = (0..tr.n).filter(|f| ok[*f]).map(|f| f as f64).collect();
        let v = dsp::without_line(&at, &picked(&turn, &ok));
        let band = format!("shoulder-line angle in the image plane, {}-{} Hz band{note}", g(SWAY_BAND[0]), g(SWAY_BAND[1]));
        let mut r = o.report("deg", &band);
        r["std_linear_detrended"] = sig(dsp::deviation(&v));
        r["p5_p95"] = json!([sig(percentile(&v, 5.0)), sig(percentile(&v, 95.0))]);
        r
    });
    // Breathing: the shoulders' height, slow drift of posture taken out; only ever "tentative".
    let still = gsmooth(&high, 2.0 * fps);
    let lift: Vec<f64> = high.iter().zip(still).map(|(a, b)| a - b).collect();
    let breath = dsp::oscillation(&only(&lift, &ok), fps, &ok, BREATH_BAND[0], BREATH_BAND[1], 8.0, None).map(|o| {
        let rate = o.peak_period_s.map(|p| 60.0 / p);
        let seen = o.distinct
            && o.prominence >= 4.0
            && rate.is_some_and(|r| (9.0..=35.0).contains(&r))
            && 100.0 * o.amp <= BREATH_MAX_PCT;
        json!({
            "rate_per_min": dsp::maybe(rate), "amp_pct_shoulder_width": sig(100.0 * o.amp), "peak_distinct": o.distinct,
            "peak_prominence": sig(o.prominence), "seconds": sig(o.seconds),
            "visible": if seen { json!("tentative") } else { json!(false) },
            "definition": format!(
                "spectral peak (0.15-0.7 Hz) of the shoulder-midpoint height, plausible only when distinct (prominence >= 4), 9-35 /min and <= \
                 {} % of the shoulder width (more is body motion); posture and arm motion mask breathing at 720p, so 'tentative' is the best it \
                 gets", g(BREATH_MAX_PCT)
            ),
        })
    });
    json!({
        "coverage": {"value": sig(share(&ok)), "unit": "fraction of frames"},
        "shoulder_width_px": {"value": sig(median(&picked(&width, &ok))), "unit": "px"},
        "shoulder_sway": sway,
        "breathing": breath,
    })
}

/// The middle of a palm in pixels; NaN when there is no hand.
fn palm(tr: &Track, hand: &[[f32; 3]]) -> DVec2 {
    PALM.iter().map(|&i| DVec2::new(hand[i][0] as f64 * tr.w, hand[i][1] as f64 * tr.h)).sum::<DVec2>() / PALM.len() as f64
}

/// Which of a frame's hands feeds each of two continuous slots: the tracker returns up to two hands in any order; they are
/// chained by where the palms are (what was seen over 1 s ago is forgotten, and the left one takes the left slot).
pub fn associate_hands(tr: &Track, usable: &[bool]) -> Vec<[Option<usize>; 2]> {
    let mut last: [Option<(DVec2, usize)>; 2] = [None; 2];
    let mut left = 0;
    let mut out = vec![[None; 2]; tr.n];
    for (f, slots) in out.iter_mut().enumerate().filter(|(f, _)| usable[*f]) {
        let p = [0, 1].map(|k| palm(tr, tr.hand_at(f, k)));
        let there: Vec<usize> = (0..2).filter(|k| tr.hand_at(f, *k)[0][0].is_finite()).collect();
        let cost = |s: usize, k: usize| match last[s] {
            Some((at, when)) if (f - when) as f64 <= tr.fps => p[k].distance(at),
            _ => 0.5 * tr.w,
        };
        let pairs: Vec<(usize, usize)> = match there[..] {
            [_, _] => {
                let (plain, crossed) = (cost(0, 0) + cost(1, 1), cost(0, 1) + cost(1, 0));
                let leftmost = if p[0].x <= p[1].x { 0 } else { 1 };
                // A tie: the leftmost hand takes the left slot.
                let first = if (plain - crossed).abs() < 1e-6 {
                    if leftmost == 0 { left } else { 1 - left }
                } else {
                    (plain >= crossed) as usize
                };
                left = if leftmost == 0 { first } else { 1 - first };
                vec![(0, first), (1, 1 - first)]
            }
            [k] => {
                let (a, b) = (cost(0, k), cost(1, k));
                let slot = if (a - b).abs() < 1e-6 {
                    let is_left = last[1 - left].is_none_or(|(at, _)| p[k].x <= at.x);
                    if is_left { left } else { 1 - left }
                } else {
                    (a >= b) as usize
                };
                vec![(k, slot)]
            }
            _ => continue,
        };
        for (k, s) in pairs {
            slots[s] = Some(k);
            last[s] = Some((p[k], f));
        }
    }
    out
}

/// A palm's quick way from one place to another.
#[derive(Clone, Debug)]
pub struct Gesture {
    pub t: f64,
    pub dur_s: f64,
    pub travel_hw: f64,
    pub peak_hw_s: f64,
}

/// Runs of palm speed above 0.2 hw/s that peak high and travel far enough.
fn gestures(speed: &[f64], way: &[DVec2], hand: f64, fps: f64) -> Vec<Gesture> {
    let fast: Vec<bool> = speed.iter().map(|s| *s > 0.2).collect();
    runs(&fast)
        .into_iter()
        .map(|r| Gesture {
            t: r.start as f64 / fps,
            dur_s: r.len() as f64 / fps,
            travel_hw: way[r.clone()].iter().map(|p| p.distance(way[r.start])).fold(0.0, f64::max) / hand,
            peak_hw_s: dsp::largest(speed[r].iter().copied()),
        })
        .filter(|g| g.peak_hw_s >= GESTURE_PEAK_HW_S && g.travel_hw >= GESTURE_MIN_TRAVEL_HW)
        .collect()
}

/// Speed and stillness of the hands, both slots together, and the gestures. `tracked` is false when no hand was found in at
/// least 10 % of the clip.
pub fn analyze_hands(tr: &Track, cam: &[DVec2], usable: &[bool]) -> (Value, Vec<Gesture>) {
    let fps = tr.fps;
    let who = associate_hands(tr, usable);
    let (mut slots, mut speeds, mut found) = (Vec::new(), Vec::new(), Vec::new());
    let mut seen = vec![false; tr.n];
    for s in [0, 1] {
        let nothing = [[f32::NAN; 3]; HAND];
        let hand = |f: usize| who[f][s].map_or(&nothing[..], |k| tr.hand_at(f, k));
        let breadth: Vec<f64> = (0..tr.n)
            .map(|f| {
                let h = hand(f);
                ((h[5][0] - h[17][0]) as f64 * tr.w).hypot((h[5][1] - h[17][1]) as f64 * tr.h)
            })
            .collect();
        let wide = picked(&breadth, &vec![true; tr.n]);
        let size = if wide.len() > 5 { percentile(&wide, 90.0) } else { f64::NAN };
        let raw: Vec<DVec2> = (0..tr.n).map(|f| palm(tr, hand(f)) - cam[f]).collect();
        let smooth = |of: fn(&DVec2) -> f64| {
            gsmooth(&interp_gaps(&raw.iter().map(of).collect::<Vec<_>>(), frames(0.3, fps)), 0.1 * fps)
        };
        let (x, y) = (smooth(|p| p.x), smooth(|p| p.y));
        let speed: Vec<f64> =
            np::gradient(&x, 1.0).iter().zip(np::gradient(&y, 1.0)).map(|(a, b)| a.hypot(b) * fps / size).collect();
        let vis = dsp::finite(&speed);
        if share(&vis) < 0.10 {
            slots.push(Value::Null);
            continue;
        }
        seen.iter_mut().zip(&vis).for_each(|(s, v)| *s |= v);
        let way: Vec<DVec2> = x.into_iter().zip(y).map(|(x, y)| DVec2::new(x, y)).collect();
        let own = gestures(&speed, &way, size, fps);
        let v = picked(&speed, &vis);
        slots.push(json!({
            "visible_s": sig(count(&vis) as f64 / fps), "hand_width_px": sig(size), "still_share": sig(still(&v)),
            "speed_median_mm_s": sig(median(&v) * HAND_WIDTH_MM), "gestures": own.len(),
        }));
        speeds.extend(v);
        found.extend(own);
    }
    if speeds.is_empty() {
        let none = json!({"value": 0.0, "unit": "fraction of frames with at least one hand"});
        return (json!({"tracked": false, "visible_share": none}), Vec::new());
    }
    let seconds = speeds.len() as f64 / fps;
    let mm: Vec<f64> = speeds.iter().map(|v| v * HAND_WIDTH_MM).collect();
    let long: Vec<f64> = found.iter().map(|g| g.dur_s).collect();
    let far: Vec<f64> = found.iter().map(|g| g.travel_hw * HAND_WIDTH_MM).collect();
    let res = json!({
        "tracked": true,
        "visible_share": {"value": sig(share(&seen)), "unit": "fraction of frames with at least one hand"},
        "visible_hand_seconds": {"value": sig(seconds), "unit": "s, both hands counted"},
        "still_share": {"value": sig(still(&speeds)), "unit": format!("fraction of visible hand time with palm speed < {REST_HW_S} hand widths/s")},
        "speed_hw_s": dsp::describe(&speeds, "hand widths/s (palm centre)"),
        "speed_mm_s": dsp::describe(&mm, &format!("mm/s (hand breadth = {} mm)", g(HAND_WIDTH_MM))),
        "gestures": {
            "definition": format!("palm speed > 0.2 hand widths/s, peak >= {GESTURE_PEAK_HW_S} hand widths/s, travel >= {GESTURE_MIN_TRAVEL_HW} hand widths"),
            "count": found.len(), "per_10s": sig(10.0 * found.len() as f64 / seconds),
            "duration": with_values(&long, "s", 100), "travel": with_values(&far, "mm", 100),
        },
        "slots": slots,
    });
    (res, found)
}

fn still(speed: &[f64]) -> f64 {
    speed.iter().filter(|v| **v < REST_HW_S).count() as f64 / speed.len() as f64
}
