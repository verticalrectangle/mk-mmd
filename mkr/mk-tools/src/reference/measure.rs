//! What a set's tracks say: each clip measured, the clips pooled, the parameters they give.
//!
//! A clip has `qc` (camera drift, coverage, the face's size, cuts, repeated frames, warnings), `face`, `body` and `hands`.
//! Every number has its unit, its count `n` and what was counted (`n_basis`), so that thin evidence shows. Clips are pooled
//! by their own numbers (median and quartiles over clips), by events (over every event of every clip) and by rates (all
//! events over all the time watched). Grade B against `measure`.

use anyhow::Result;
use glam::DVec2;
use mk_base::pyjson::g;
use serde_json::{Map, Value, json};

use super::body::{self, Gesture, REST_HW_S};
use super::dsp::{describe, frames, median, percentile, scalar, scalar_with, sig, sig_to};
use super::face::{self, BLINK_DEPTH, BLINK_FWHM_S, EYE_FULL_DEG, FIX_MIN_S, FIX_RADIUS_DEG, SHIFT_MIN_DEG, SHIFT_NEAR_S, SMILE, Seen};
use super::recommend::recommend;
use super::track::{BODY, Track};
use crate::common::local_time;

/// Pixels from cheek to cheek below which the lids are a few pixels high: blinks and gaze are not trusted.
const FACE_LEAST_PX: f64 = 100.0;
const DRIFT_WARN_PCT: f64 = 5.0;
/// A frame this like the last one is the same one again (a clip whose frame rate was changed).
const REPEATED: f64 = 0.05;
pub const HEAD_SIGNS: &str = "pitch_up + = chin up (looking down is negative) relative to the camera axis; yaw + = nose towards \
                              image-right; roll + = top of head towards image-left";

// -------------------------------------------------------------------------------------------------- one clip
/// Frames that begin another shot: a lone spike of the change from frame to frame, at least 6 times the usual change of the
/// frames that change, over 3 grey levels, and 2.5 times any change within three frames of it.
pub fn cuts(changed: &[f64]) -> Vec<usize> {
    let moving: Vec<f64> = changed.iter().copied().filter(|v| *v > REPEATED).collect();
    if moving.len() < 10 {
        return Vec::new();
    }
    let least = (6.0 * median(&moving)).max(3.0);
    let alone = |i: usize| {
        let near = changed[i.saturating_sub(3)..i].iter().chain(&changed[i + 1..(i + 4).min(changed.len())]);
        changed[i] > 2.5 * near.copied().fold(f64::NAN, f64::max)
    };
    (0..changed.len()).filter(|&i| changed[i] > least && alone(i)).collect()
}

/// The frames that may be used: none within a tenth of a second of a cut, where the tracking starts anew.
pub fn usable(n: usize, cuts: &[usize], fps: f64) -> Vec<bool> {
    let pad = frames(0.1, fps).max(1);
    let mut ok = vec![true; n];
    for &c in cuts {
        ok[c.saturating_sub(pad)..(c + pad + 1).min(n)].fill(false);
    }
    ok
}

/// How far the camera has gone, in pixels, without the leaps at cuts.
pub fn camera(cam: &[[f32; 2]], cuts: &[usize]) -> Vec<DVec2> {
    let at = |i: usize| DVec2::from(cam[i].map(f64::from));
    let mut gone = DVec2::ZERO;
    (0..cam.len())
        .map(|i| {
            let step = if i == 0 || cuts.contains(&i) { DVec2::ZERO } else { at(i) - at(i - 1) };
            if step.is_finite() {
                gone += step;
            }
            gone
        })
        .collect()
}

/// A clip's events and series, what its sheet is made from.
pub struct Clip {
    pub face: Option<Seen>,
    pub gestures: Vec<Gesture>,
}

/// Everything about one clip of a set.
pub fn clip(entry: &Value, t: &Track) -> (Value, Clip) {
    let (n, fps) = (t.n, t.fps);
    let changed: Vec<f64> = t.fdiff.iter().map(|v| *v as f64).collect();
    let cuts = cuts(&changed);
    let usable = usable(n, &cuts, fps);
    let cam = camera(&t.cam, &cuts);
    let (mut face, seen) = face::analyze(t, &usable).unzip();
    if let Some(f) = &mut face {
        let good = num(f, "coverage").is_some_and(|c| c >= 0.5) && num(f, "face_width_px").is_some_and(|w| w >= FACE_LEAST_PX);
        f["usable"] = json!(good);
    }
    let face = face.unwrap_or_default();
    let body = body::analyze(t, &cam, &usable);
    let (hands, gestures) = body::analyze_hands(t, &cam, &usable);
    let qc = quality(t, &changed, &cam, &cuts, [&face, &body, &hands]);
    let res = json!({
        "id": entry["id"], "url": entry["url"], "author": entry["author"], "why": entry["why"], "fps": sig(fps),
        "duration_s": sig(n as f64 / fps), "frames": n, "size_px": [t.w as u32, t.h as u32], "qc": qc, "face": face, "body": body, "hands": hands,
    });
    (res, Clip { face: seen, gestures })
}

fn quality(t: &Track, changed: &[f64], cam: &[DVec2], cuts: &[usize], [face, body, hands]: [&Value; 3]) -> Value {
    let n = t.n;
    let p95 = percentile(&cam.iter().map(|c| c.length()).collect::<Vec<_>>(), 95.0);
    let drift = 100.0 * p95 / t.w;
    let fits = median(&t.cam_inl.iter().map(|v| *v as f64).filter(|v| v.is_finite()).collect::<Vec<_>>());
    let again = changed.iter().filter(|v| **v < REPEATED).count() as f64 / n as f64;
    let rate = t.fps * (1.0 - again);
    let seen = t.body.iter().skip(11).step_by(BODY).filter(|p| p[0].is_finite()).count() as f64 / n as f64;
    let mut warn = Vec::new();
    if drift > DRIFT_WARN_PCT {
        warn.push(format!("camera drift p95 is {drift:.1} % of the width: tracks are stabilised, but look at the sheet"));
    }
    if fits < 0.3 {
        warn.push(format!("the camera model fits only {:.0} % of the background features: drift numbers are unreliable", 100.0 * fits));
    }
    if !cuts.is_empty() {
        warn.push(format!("{} hard cut(s): frames around them are ignored, statistics span several shots", cuts.len()));
    }
    if again > 0.1 {
        warn.push(format!("{:.0} % of the frames repeat the previous one (frame-rate conversion): effective {rate:.0} fps", 100.0 * again));
    }
    if face.is_null() {
        warn.push("the face is tracked in under 30 % of the clip (profile view, hidden or tiny face): no face statistics".into());
    } else if face["usable"] == false {
        warn.push(format!(
            "face statistics are not trusted: face tracked in {:.0} % of the frames, {:.0} px wide (needs >= 50 % and >= {FACE_LEAST_PX} px)",
            100.0 * num(face, "coverage").unwrap_or(0.0), num(face, "face_width_px").unwrap_or(0.0)
        ));
    }
    if let Some(k) = face["identity_jumps"].as_u64().filter(|k| *k > 0) {
        warn.push(format!(
            "the face tracker jumped between people {k} time(s) (several faces in the frame): the frames after each jump are dropped, \
             so coverage and blink counts are lower"
        ));
    }
    if body.is_null() {
        warn.push("shoulders are visible in under 60 % of the clip: no body statistics".into());
    }
    if hands["tracked"] == false {
        warn.push("no hand is tracked in at least 10 % of the clip".into());
    }
    json!({
        "camera_drift_p95": scalar_with(p95, "px (cumulative global translation, stabilised out of the hand and shoulder tracks)", n, "frames",
                                        "pct_of_width", json!(sig_to(drift, 3))),
        "camera_fit_inlier_ratio": scalar(fits, "fraction of background features that follow the camera model", n, "frames"),
        "pose_coverage": scalar(seen, "fraction of frames", n, "frames"),
        "duplicate_frames": scalar_with(again, "fraction of frames identical to the previous one", n, "frames", "effective_fps", sig(rate)),
        "cuts_s": cuts.iter().map(|c| sig_to(*c as f64 / t.fps, 3)).collect::<Vec<_>>(),
        "warnings": warn,
    })
}

// ------------------------------------------------------------------------------------------------- pooling
/// What stands at `a.b.c` of a clip's result.
fn at<'a>(v: &'a Value, path: &str) -> &'a Value {
    path.split('.').fold(v, |v, k| &v[k])
}

/// A number there, or the value of an entry there.
fn num(v: &Value, path: &str) -> Option<f64> {
    let v = at(v, path);
    v.as_f64().or_else(|| v["value"].as_f64())
}

/// Clips pooled: their ids and results.
type Clips<'a> = Vec<(&'a String, &'a Value)>;

/// A clip's own number at `path`, over the clips.
fn by_clip(clips: &Clips, path: &str, unit: &str) -> Value {
    let all: Vec<(&String, f64)> = clips.iter().filter_map(|(id, r)| Some((*id, num(r, path)?))).collect();
    let mut out = describe(&all.iter().map(|v| v.1).collect::<Vec<_>>(), unit);
    out["n_basis"] = json!("clips");
    out["by_clip"] = all.into_iter().map(|(id, v)| (id.clone(), sig(v))).collect::<Map<_, _>>().into();
    out
}

/// Every event of the lists at `path`.
fn by_event(clips: &Clips, path: &str, unit: &str) -> Value {
    let lists: Vec<&Vec<Value>> = clips.iter().filter_map(|(_, r)| at(r, path)["values"].as_array()).filter(|v| !v.is_empty()).collect();
    let all: Vec<f64> = lists.iter().flat_map(|l| l.iter().filter_map(Value::as_f64)).collect();
    let mut out = describe(&all, unit);
    out["n_basis"] = json!("events");
    out["n_clips"] = json!(lists.len());
    out
}

/// The sums of two numbers over the clips that have both, and how many do.
fn sums(clips: &Clips, a: &str, b: &str) -> (f64, f64, usize) {
    let both = clips.iter().filter_map(|(_, r)| Some((num(r, a)?, num(r, b)?)));
    both.fold((0.0, 0.0, 0), |s, v| (s.0 + v.0, s.1 + v.1, s.2 + 1))
}

/// Events at `events` in `per` seconds of those at `seconds`.
fn rate(clips: &Clips, events: &str, seconds: &str, per: f64, unit: &str) -> Value {
    let timed: Clips = clips.iter().filter(|c| num(c.1, seconds).is_some_and(|s| s > 0.0)).copied().collect();
    let (n, s, clips) = sums(&timed, events, seconds);
    let value = if s > 0.0 { sig(per * n / s) } else { Value::Null };
    json!({"value": value, "unit": unit, "n": n as u64, "n_basis": "events", "observed_seconds": sig(s), "n_clips": clips})
}

/// The clips of a set (id: result) pooled; what is said of faces comes from the clips whose face can be trusted.
pub fn pool(results: &Map<String, Value>) -> Value {
    let those = |keep: &dyn Fn(&Value) -> bool| -> Clips { results.iter().filter(|(_, r)| keep(r)).collect() };
    let all = those(&|_| true);
    let face = those(&|r| r["face"]["usable"] == true);
    let body = those(&|r| !r["body"].is_null());
    let hands = those(&|r| r["hands"]["tracked"] == true);
    let breath = those(&|r| at(r, "body.breathing.visible") == "tentative");
    let ids = |c: &Clips| c.iter().map(|v| v.0.clone()).collect::<Vec<_>>();
    let total = |c: &Clips, path: &str| sig(c.iter().filter_map(|(_, r)| num(r, path)).sum());
    let f = |path: &str, unit: &str| by_clip(&face, &format!("face.{path}"), unit);
    let e = |path: &str, unit: &str| by_event(&face, &format!("face.{path}"), unit);
    let b = |path: &str, unit: &str| by_clip(&body, &format!("body.{path}"), unit);
    let h = |path: &str, unit: &str| by_clip(&hands, &format!("hands.{path}"), unit);
    let (with, shifts, both) = sums(&face, "face.blinks.at_gaze_shift.count", "face.gaze.shifts.count");
    json!({
        "clips": {
            "ids": ids(&all), "with_face": ids(&face), "with_body": ids(&body), "with_hands": ids(&hands),
            "seconds": {"all": total(&all, "duration_s"), "face_tracked": total(&face, "face.tracked_seconds")},
        },
        "blinks": {
            "rate_per_min": rate(&face, "face.blinks.count", "face.blinks.observed_seconds", 60.0, "blinks/min, all observed time"),
            "rate_by_clip": f("blinks.rate_per_min", "blinks/min"),
            "spontaneous_rate_per_min": rate(&face, "face.blinks.spontaneous.count", "face.blinks.spontaneous.observed_seconds", 60.0,
                                             "blinks/min outside gaze shifts (what perform.blink.per_min should be)"),
            "spontaneous_rate_by_clip": f("blinks.spontaneous.rate_per_min", "blinks/min"),
            "per_gaze_shift": {
                "value": if shifts > 0.0 { sig(with / shifts) } else { Value::Null },
                "unit": format!("blinks within {SHIFT_NEAR_S} s of a gaze shift, per shift"),
                "n": with as u64, "n_basis": "events", "per": shifts as u64, "n_clips": both,
            },
            "duration_fwhm": e("blinks.duration_fwhm", "s"),
            "duration_total_20pct": e("blinks.duration_total_20pct", "s"),
            "depth": e("blinks.depth", "closure score rise"),
            "interval": e("blinks.interval", "s"),
        },
        "lids": {
            "rest_level": f("lids.rest_level", "closure score (0 open .. 1 shut)"),
            "eyes_shut_share": f("lids.eyes_shut_share", "fraction of tracked time"),
        },
        "gaze": {
            "shift_rate_per_10s": rate(&face, "face.gaze.shifts.count", "face.gaze.observed_seconds", 10.0, "gaze shifts / 10 s"),
            "shift_rate_by_clip": f("gaze.shifts.rate_per_10s", "shifts / 10 s"),
            "amplitude": e("gaze.shifts.amplitude", "deg"),
            "peak_speed": e("gaze.shifts.peak_speed", "deg/s"),
            "rise_gaze": e("gaze.shifts.rise_gaze", "s"),
            "head_rise": e("gaze.shifts.head_rise", "s"),
            "head_share": e("gaze.shifts.head_share", "share of the gaze change taken by the head"),
            "hold": e("gaze.hold", "s"),
            "eye_in_head_p95": f("gaze.eye_in_head.p95_magnitude", "deg"),
        },
        "head": {
            "convention": HEAD_SIGNS,
            "pitch_up_mean": f("head_pose.pitch_up.mean", "deg"), "pitch_up_std": f("head_pose.pitch_up.std", "deg"),
            "yaw_mean": f("head_pose.yaw.mean", "deg"), "yaw_std": f("head_pose.yaw.std", "deg"),
            "roll_mean": f("head_pose.roll.mean", "deg"), "roll_std": f("head_pose.roll.std", "deg"),
            "speed_median": f("head_pose.speed_deg_s.median", "deg/s"),
            "nod_amp": f("head_motion.nod.amp", "deg (sinusoid-equivalent, 0.2-1.5 Hz)"),
            "nod_period": f("head_motion.nod.period_s", "s"),
            "nod_noise": f("head_motion.nod.noise_amp", "deg (landmark jitter in the band)"),
            "sway_yaw_amp": f("head_motion.sway_yaw.amp", "deg (0.15-1 Hz)"),
            "sway_yaw_period": f("head_motion.sway_yaw.period_s", "s"),
            "sway_roll_amp": f("head_motion.sway_roll.amp", "deg (0.15-1 Hz)"),
            "sway_roll_period": f("head_motion.sway_roll.period_s", "s"),
            "bob_amp": f("head_motion.bob.amp", "deg (1-3.5 Hz)"),
            "bob_period": f("head_motion.bob.period_s", "s"),
            "bob_noise": f("head_motion.bob.noise_amp", "deg (landmark jitter in the band)"),
        },
        "mouth": {
            "moving_share": f("mouth.moving_share", "fraction of tracked time"),
            "open_share": f("mouth.open_share", "fraction of tracked time"),
            "activity": f("mouth.activity", "jawOpen units / s"),
            "peak_p90_when_moving": f("mouth.peak_p90_when_moving", "jawOpen"),
            "cycle_period": f("mouth.cycle_period_s", "s"),
            "smile_share": f("mouth.smile.share_smiling", &format!("fraction of tracked time with a smile score above {SMILE}")),
        },
        "body": {
            "shoulder_sway_amp": b("shoulder_sway.amp", "deg (sinusoid-equivalent, 0.15-1 Hz)"),
            "shoulder_sway_period": b("shoulder_sway.period_s", "s"),
            "shoulder_sway_noise": b("shoulder_sway.noise_amp", "deg (landmark jitter in the band)"),
            "breathing_rate": by_clip(&breath, "body.breathing.rate_per_min", "breaths/min (tentative)"),
            "breathing_amp": by_clip(&breath, "body.breathing.amp_pct_shoulder_width", "% of shoulder width (tentative)"),
            "breathing_visible_clips": breath.len(),
        },
        "hands": {
            "visible_share": h("visible_share", "fraction of frames with a hand"),
            "still_share": h("still_share", "fraction of visible hand time at rest"),
            "speed_median_mm_s": h("speed_mm_s.median", "mm/s (hand breadth = 80 mm)"),
            "speed_p90_mm_s": h("speed_mm_s.p90", "mm/s"),
            "gesture_rate": rate(&hands, "hands.gestures.count", "hands.visible_hand_seconds", 10.0, "gestures / 10 s of visible hand time"),
            "gesture_duration": by_event(&hands, "hands.gestures.duration", "s"),
            "gesture_travel": by_event(&hands, "hands.gestures.travel", "mm"),
        },
        "qc": {"camera_drift_pct_of_width": by_clip(&all, "qc.camera_drift_p95.pct_of_width", "% of the frame width (p95)")},
    })
}

/// What the numbers mean and where they end.
fn meta() -> Value {
    let [lo, hi] = BLINK_FWHM_S;
    let eye = g(EYE_FULL_DEG);
    json!({
        "purpose": "how real people move in reference clips, as parameters for the performance stage (mk build, [perform.<cast>])",
        "tracking": "MediaPipe's networks: face (478 landmarks, 52 blendshapes, facial transformation matrix; looked for on an enlarged \
                     square around the head), hands (2), body (full); the camera's translation is the similarity most corners of the \
                     background follow from frame to frame (stabilised out of hand and shoulder tracks)",
        "units": "angles in degrees, times in seconds, hand lengths in mm assuming an 80 mm index-MCP to pinky-MCP breadth (+-10 %) or in \
                  hand widths, rates per minute or per 10 s as named; every entry carries n and n_basis (frames, events, clips)",
        "conventions": {
            "pitch_up": "+ = chin up; looking down is negative; relative to the camera axis (depends on camera height)",
            "yaw": "+ = nose towards image-right", "roll": "+ = top of the head towards image-left (counter-clockwise on screen)",
            "gaze": format!("head yaw/pitch + eye-in-head from the look blendshapes; eye-in-head = look score x {eye} deg (assumed, +-30 %)"),
        },
        "definitions": {
            "blink": format!("brief peak of the lid closure score (mean eyeBlinkLeft/Right) over its local baseline: rise >= {BLINK_DEPTH}, \
                              width at half height {lo}-{hi} s"),
            "gaze_shift": format!("transition between two fixations (gaze within {} deg for >= {FIX_MIN_S} s) at least {} deg apart; hold = \
                                   time spent in a fixation between two shifts", g(FIX_RADIUS_DEG), g(SHIFT_MIN_DEG)),
            "oscillation_amplitude": "sinusoid-equivalent amplitude sqrt(2 * band variance) of the stated band; noise_amp is what white \
                                      landmark jitter alone would give in the band",
            "hand_rest": format!("palm speed below {REST_HW_S} hand widths/s"),
        },
        "literature": [{
            "what": "spontaneous blink rate by activity (150 healthy volunteers)",
            "source": "Bentivoglio et al. 1997, Movement Disorders 12(6):1028-1034, doi:10.1002/mds.870120629",
            "values_blinks_per_min": {"reading": 4.5, "rest": 17, "conversation": 26, "reading_5_to_95_percent": [0.7, 22]},
            "used_for": "sanity check: most people blink 8-30 times a minute while talking or looking around, far less while reading or staring",
        }],
        "limitations": [
            "faces in profile or under ~100 px are not trusted (qc.warnings says so per clip); car-interior clips shot from the side give no \
             face data",
            format!("blendshape eye angles are a learned approximation: eye-in-head degrees assume a full-scale score of {eye} deg; closed \
                     lids read as 'looking down' and are excluded"),
            "head angles are relative to each camera's axis; camera heights differ between clips",
            "blink timing is limited by the frame rate (a blink lasts ~5 frames at 30 fps); clips with repeated frames have a lower effective \
             rate",
            "shoulder sway and breathing are near the pose-landmark jitter (see noise_amp); breathing is at best 'tentative'",
            "counts are small: read n and n_basis, and treat recommendations as tuning targets, not constants",
        ],
    })
}

/// Some fields of an entry, null where it has none.
fn picked(v: &Value, keys: &[&str]) -> Value {
    keys.iter().map(|k| (k.to_string(), v[*k].clone())).collect::<Map<_, _>>().into()
}

/// Measures the clips (their entries and tracks), pools them and reads the parameters: everything the file holds.
pub fn measure(clips: &[(Value, Track)], project: Option<&str>, set: &str, fps: f64) -> Result<Value> {
    let results: Map<String, Value> = clips.iter().map(|(e, t)| (e["id"].to_string(), clip(e, t).0)).collect();
    let pooled = pool(&results);
    let advice = recommend(&pooled, fps);
    let keys = ["id", "url", "author", "author_url", "license", "license_url", "why"];
    let sources: Vec<Value> = clips.iter().map(|(e, _)| picked(e, &keys)).collect();
    Ok(json!({
        "schema": 1, "generated": local_time("%Y-%m-%d")?, "set": set, "project": project, "sources": sources, "meta": meta(),
        "clips": results, "pooled": pooled, "recommend": advice.values, "why": advice.why, "skipped": advice.skipped,
    }))
}

/// What the command prints of it: the parameters and why, a row a clip, the headlines of the pooled numbers.
pub fn digest(out: &Value) -> Value {
    let row = |r: &Value| {
        let (f, b, h) = (&r["face"], &r["body"], &r["hands"]);
        let good = f["usable"] == true;
        let face = if good { "usable" } else if f.is_null() { "none" } else { "partial" };
        let mut row = json!({"id": r["id"], "seconds": r["duration_s"], "fps": r["fps"], "face": face});
        if good {
            row["blinks_per_min"] = json!(num(f, "blinks.rate_per_min"));
            row["gaze_shifts_per_10s"] = json!(num(f, "gaze.shifts.rate_per_10s"));
            row["nod_deg"] = at(f, "head_motion.nod.amp").clone();
            row["mouth_moving_share"] = json!(num(f, "mouth.moving_share"));
        }
        if !b.is_null() {
            row["shoulder_sway_deg"] = at(b, "shoulder_sway.amp").clone();
        }
        if h["tracked"] == true {
            row["hands_still_share"] = json!(num(h, "still_share"));
        }
        row["camera_drift_pct"] = at(r, "qc.camera_drift_p95.pct_of_width").clone();
        row["warnings"] = at(r, "qc.warnings").clone();
        row
    };
    let p = &out["pooled"];
    // A spread's headline is its median, a rate's its value.
    let head = |path: &str| {
        let v = at(p, path);
        let keys: &[&str] =
            if v.get("median").is_some() { &["median", "iqr", "n", "n_basis", "unit"] } else { &["value", "n", "n_basis", "unit", "observed_seconds"] };
        keys.iter().filter_map(|k| Some((k.to_string(), v.get(k)?.clone()))).collect::<Map<_, _>>()
    };
    let rows: Vec<Value> = out["clips"].as_object().into_iter().flatten().map(|(_, r)| row(r)).collect();
    let sources: Vec<Value> =
        out["sources"].as_array().into_iter().flatten().map(|s| picked(s, &["id", "author", "url", "license"])).collect();
    json!({
        "set": out["set"], "project": out["project"], "out": out["out"], "clips": rows, "recommend": out["recommend"], "why": out["why"],
        "skipped": out["skipped"],
        "pooled": {
            "clips_with_face": at(p, "clips.with_face"), "face_seconds": at(p, "clips.seconds.face_tracked"),
            "blink_rate_per_min": head("blinks.rate_per_min"), "blink_rate_by_clip": head("blinks.rate_by_clip"),
            "blink_spontaneous_per_min": head("blinks.spontaneous_rate_per_min"), "blink_duration_fwhm": head("blinks.duration_fwhm"),
            "lids_rest_level": head("lids.rest_level"), "gaze_shifts_per_10s": head("gaze.shift_rate_per_10s"),
            "gaze_hold": head("gaze.hold"), "gaze_head_rise": head("gaze.head_rise"), "gaze_head_share": head("gaze.head_share"),
            "eye_in_head_p95": head("gaze.eye_in_head_p95"), "head_pitch_std": head("head.pitch_up_std"),
            "head_yaw_std": head("head.yaw_std"), "head_roll_std": head("head.roll_std"), "nod_amp": head("head.nod_amp"),
            "nod_period": head("head.nod_period"), "mouth_moving_share": head("mouth.moving_share"),
            "shoulder_sway_amp": head("body.shoulder_sway_amp"), "shoulder_sway_period": head("body.shoulder_sway_period"),
            "hands_still_share": head("hands.still_share"), "hand_speed_median_mm_s": head("hands.speed_median_mm_s"),
        },
        "sources": sources, "untracked": out["untracked"],
        "full": "`--full` prints everything; the file has it too (definitions, limitations, event lists)",
    })
}
