//! What `mk ref` reads off a clip whose behaviour is known: a made-up track with planted blinks, turns of the gaze, nods,
//! talk, sway and hands; how clips pool and what they recommend; the files taken, the sets kept, the photos fetched.

use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::path::Path;

use glam::{DMat3, DVec2};
use mk_film::pintrack::fit::Similarity;
use mk_film::pintrack::image::Grey;
use mk_tools::common::Usage;
use mk_tools::reference::body::{analyze, analyze_hands};
use mk_tools::reference::camera::{Ground, background, dominant, moved};
use mk_tools::reference::dsp::{describe, events, oscillation};
use mk_tools::reference::face::{self, gaze_shifts, head_angles};
use mk_tools::reference::measure::{camera, clip, cuts, measure, pool, usable};
use mk_tools::reference::pexels::{File, files, smallest, summary};
use mk_tools::reference::photos::{Ask, GAP, fetch, plain, slug, width_served};
use mk_tools::reference::recommend::{HEAD_BEHIND, recommend, rise_for, turn_time};
use mk_tools::reference::store::{Clean, Put, Set, set_name};
use mk_tools::reference::track::{BODY, FACE, HAND, SHAPES, Track};
use mk_tools::reference::web::{Miss, Web, Wire};
use serde_json::{Map, Value, json};

const FPS: f64 = 30.0;
const W: f64 = 1280.0;
const H: f64 = 720.0;

fn near(got: f64, want: f64, by: f64) {
    assert!((got - want).abs() <= by, "{got} is not within {by} of {want}");
}

fn num(v: &Value, path: &str) -> f64 {
    let v = path.split('.').fold(v, |v, k| &v[k]);
    v.as_f64().unwrap_or_else(|| panic!("{path}: {v}"))
}

/// Numbers that look random, normally spread.
struct Noise(u64);

impl Noise {
    fn even(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn of(&mut self, spread: f64) -> f64 {
        spread * (-2.0 * (1.0 - self.even()).ln()).sqrt() * (TAU * self.even()).cos()
    }
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn turned(yaw: f64, pitch: f64, roll: f64) -> DMat3 {
    let [y, p, r] = [yaw, -pitch, roll].map(f64::to_radians);
    DMat3::from_rotation_y(y) * DMat3::from_rotation_x(p) * DMat3::from_rotation_z(r)
}

fn rows(m: DMat3) -> [f32; 16] {
    let mut out = [0.0; 16];
    (0..3).for_each(|i| (0..3).for_each(|k| out[i * 4 + k] = m.row(i)[k] as f32));
    (out[11], out[15]) = (-30.0, 1.0);
    out
}

/// What the person of a made-up clip does. Times in seconds, angles in degrees.
#[derive(Default)]
struct Does<'a> {
    seconds: f64,
    blinks: &'a [f64],
    shut: Option<[f64; 2]>,
    looks_down: Option<[f64; 2]>,
    /// How far, how long a swing.
    nods: Option<[f64; 2]>,
    /// When, to what yaw and pitch.
    gaze: &'a [[f64; 3]],
    /// From, to, how wide, how often a second.
    talks: Option<[f64; 4]>,
    sways: Option<[f64; 2]>,
    /// Still until, moving until, how far in pixels, how long a swing.
    hand: Option<[f64; 4]>,
    /// The camera: how far in pixels, how long a swing.
    pans: Option<[f64; 2]>,
    cut: Option<f64>,
    /// When the tracker takes up another person.
    hops: Option<f64>,
}

impl Does<'_> {
    fn track(&self) -> Track {
        let n = (self.seconds * FPS) as usize;
        let mut r = Noise(1);
        let mut t = Track { fps: FPS, w: W, h: H, n, ..Track::default() };
        let mut aim = Vec::new();
        let (mut head, k) = (DVec2::ZERO, 1.0 - (-1.0 / (0.12 * FPS)).exp());
        let swing = |s: Option<[f64; 2]>, at: f64| s.map_or(0.0, |[far, long]| far * (TAU * at / long).sin());
        for i in 0..n {
            let at = i as f64 / FPS;
            let mut lid = 0.06 + r.of(0.01);
            for b in self.blinks {
                let p = if at <= *b { smooth((at - b + 0.07) / 0.07) } else { 1.0 - smooth((at - b) / 0.12) };
                lid = lid.max(0.06 + 0.62 * p);
            }
            for (s, level, long) in [(self.shut, 0.6, 0.2), (self.looks_down, 0.28, 1.0)] {
                let [a, b] = s.unwrap_or([f64::INFINITY; 2]);
                lid = lid.max(0.06 + level * smooth((at - a) / long) * (1.0 - smooth((at - b) / long)));
            }
            let mut to = DVec2::ZERO;
            for [from, yaw, pitch] in self.gaze {
                to = to.lerp(DVec2::new(*yaw, *pitch), smooth((at - from) / 0.12));
            }
            aim.push(to);
            // The head comes three frames after the eyes, and takes 0.7 of the way.
            head += (0.7 * aim[i.saturating_sub(3)] - head) * k;
            let eyes = (to - head + DVec2::new(r.of(0.3), r.of(0.3))) / face::EYE_FULL_DEG;
            let mut s = [0.0f32; SHAPES];
            for (at, v) in [(9, lid), (10, lid), (15, eyes.x), (14, eyes.x), (13, -eyes.x), (16, -eyes.x), (17, eyes.y), (18, eyes.y), (11, -eyes.y), (12, -eyes.y)] {
                s[at] = v.clamp(0.0, 1.0) as f32;
            }
            let talk = self.talks.filter(|t| (t[0]..t[1]).contains(&at)).map_or(0.0, |t| t[2] * (0.5 + 0.5 * (TAU * t[3] * at).sin()));
            s[25] = (0.01 + r.of(0.003).abs() + talk) as f32;
            t.shapes.extend(s);
            let pitch = head.y + 3.0 + swing(self.nods, at) + r.of(0.1);
            t.head.push(rows(turned(head.x + r.of(0.1), pitch, 2.0 + r.of(0.1)) * 1.7));
            let hop = if self.hops.is_some_and(|h| at >= h) { 0.3 } else { 0.0 };
            t.face.extend((0..FACE).map(|p| [hop + match p { 234 => 0.45, 454 => 0.55, _ => 0.5 }, 0.4, 0.0]));
            let mut body = [[f32::NAN; 4]; BODY];
            let lean = if self.sways.is_some() { (swing(self.sways, at) + r.of(0.05)).to_radians() } else { 0.0 };
            for (side, p) in [(1.0, 11), (-1.0, 12)] {
                body[p] = [((640.0 + side * 150.0 * lean.cos()) / W) as f32, ((400.0 + side * 150.0 * lean.sin()) / H) as f32, 0.0, 1.0];
            }
            t.body.extend(body);
            let cam = swing(self.pans, at);
            t.cam.push([cam as f32, 0.0]);
            let mut hands = [[f32::NAN; 3]; 2 * HAND];
            if let Some([still, moving, far, long]) = self.hand {
                let x = 800.0 + cam + if (still..moving).contains(&at) { far * (TAU * (at - still) / long).sin() } else { 0.0 };
                for (p, h) in hands.iter_mut().take(HAND).enumerate() {
                    let [dx, dy] = match p { 0 => [0.0, 60.0], 5 => [-50.0, -10.0], 9 => [-17.0, -15.0], 13 => [17.0, -15.0], 17 => [50.0, -10.0], _ => [0.0; 2] };
                    *h = [((x + dx) / W) as f32, ((400.0 + dy) / H) as f32, 0.0];
                }
            }
            t.hands.extend(hands);
            t.fdiff.push(if self.cut == Some(at) { 40.0 } else { (0.8 + r.of(0.1)).abs() as f32 });
        }
        t.cam_inl = vec![0.95; n];
        t
    }

    fn face(&self) -> (Value, face::Seen) {
        let t = self.track();
        face::analyze(&t, &vec![true; t.n]).expect("a face")
    }
}

// ---------------------------------------------------------------------------------------------------- series
#[test]
fn a_head_s_turn_is_read_whatever_its_scale() {
    for [y, p, r] in [[0.0; 3], [20.0, 0.0, 0.0], [-35.0, 10.0, 5.0], [10.0, -25.0, -12.0], [40.0, 30.0, 20.0]] {
        let got = head_angles(&rows(turned(y, p, r) * 2.3));
        got.iter().zip([p, y, r]).for_each(|(g, w)| near(*g, w, 1e-4));
    }
    assert!(head_angles(&[f32::NAN; 16]).iter().all(|v| v.is_nan()));
}

#[test]
fn a_swing_is_told_from_noise_and_drift() {
    let mut r = Noise(3);
    let mut made = |seconds: f64, far: f64, long: f64, noise: f64| -> Vec<f64> {
        (0..(seconds * FPS) as usize).map(|i| 5.0 + far * (TAU * i as f64 / FPS / long).sin() + r.of(noise)).collect()
    };
    let read = |x: &[f64], lo, hi, least| oscillation(x, FPS, &vec![true; x.len()], lo, hi, least, Some(4.0)).expect("long enough");
    let o = read(&made(20.0, 1.5, 2.5, 0.15), 0.2, 1.5, 3.0);
    assert!(o.distinct && o.noise_amp.is_some_and(|n| n < 0.15));
    near(o.period_s, 2.5, 0.125);
    near(o.amp, 1.5, 0.15);
    assert!(!read(&made(30.0, 0.0, 1.0, 1.0), 0.2, 1.5, 3.0).distinct);
    let drift = read(&made(30.0, 8.0, 25.0, 0.3), 0.15, 1.0, 6.0);
    assert!(!drift.distinct && drift.amp < 0.3);
    // A second without data parts a series in two.
    let x = made(30.0, 1.0, 2.0, 0.0);
    let ok: Vec<bool> = (0..x.len()).map(|i| !(300..330).contains(&i)).collect();
    let o = oscillation(&x, FPS, &ok, 0.2, 1.5, 3.0, None).expect("two stretches");
    assert_eq!(o.segments, 2);
    near(o.seconds, 29.0, 0.1);
    assert!(oscillation(&x, FPS, &ok, 0.2, 1.5, 25.0, None).is_none());
}

#[test]
fn a_list_is_described_without_what_is_missing() {
    let d = describe(&[1.0, 2.0, 3.0, 4.0, 100.0, f64::NAN], "s");
    assert_eq!((&d["n"], &d["median"], &d["iqr"], &d["max"]), (&json!(5), &json!(3.0), &json!([2.0, 4.0]), &json!(100.0)));
    assert_eq!(describe(&[], "s"), json!({"n": 0, "unit": "s"}));
}

// ------------------------------------------------------------------------------------------------------ face
#[test]
fn blinks_are_found_and_slow_lids_are_not_blinks() {
    let planted = [4.0, 9.5, 15.2, 21.0, 26.4, 33.3, 38.0, 44.1, 50.5, 55.0];
    let does = Does { seconds: 60.0, blinks: &planted, shut: Some([28.0, 29.2]), looks_down: Some([40.0, 43.0]), ..Does::default() };
    let (res, seen) = does.face();
    assert_eq!(seen.blinks.len(), planted.len());
    seen.blinks.iter().zip(planted).for_each(|(b, at)| near(b.t, at, 1.5 / FPS));
    assert!(seen.blinks.iter().all(|b| b.depth > 0.5));
    let b = &res["blinks"];
    near(num(b, "duration_fwhm.median"), 0.11, 0.04);
    assert_eq!((num(b, "spontaneous.count"), num(b, "at_gaze_shift.count")), (10.0, 0.0));
    near(num(&res, "lids.rest_level.value"), 0.06, 0.02);
    near(num(&res, "lids.eyes_shut_share.value"), 1.2 / 60.0, 0.01);
    near(num(b, "rate_per_min.value"), 10.0, 0.8);
}

#[test]
fn turns_of_the_gaze_are_counted_with_their_holds() {
    let gaze = [[6.0, 14.0, 0.0], [12.5, -8.0, 6.0], [21.0, 0.0, 0.0], [30.0, 20.0, -5.0], [44.0, -12.0, 0.0]];
    let (res, seen) = Does { seconds: 52.0, gaze: &gaze, blinks: &[6.1, 35.0], ..Does::default() }.face();
    assert_eq!(seen.shifts.len(), 5);
    for ((s, at), amp) in seen.shifts.iter().zip(gaze).zip([14.0, 22.8, 10.0, 20.6, 32.4]) {
        near(s.t_on, at[0], 0.35);
        near(s.amp, amp, 1.5);
    }
    let holds: Vec<f64> = seen.shifts.iter().filter_map(|s| s.dwell_s).collect();
    assert_eq!(holds.len(), 4);
    holds.iter().zip([6.5, 8.5, 9.0, 14.0]).for_each(|(h, w)| near(*h, w, 0.7));
    near(num(&res, "gaze.shifts.head_share.median"), 0.7, 0.12);
    assert!(num(&res, "gaze.shifts.rise_gaze.median") < 0.5);
    // The blink with the first turn is part of it.
    assert_eq!((num(&res, "blinks.at_gaze_shift.count"), num(&res, "blinks.spontaneous.count")), (1.0, 1.0));
}

#[test]
fn small_wiggles_are_no_turns_and_shut_eyes_look_nowhere() {
    let mut r = Noise(8);
    let wiggle: Vec<DVec2> = (0..1200)
        .map(|i| i as f64 / FPS)
        .map(|t| DVec2::new(2.0 * (TAU * t / 3.0).sin() + r.of(0.4), 1.5 * (TAU * t / 5.0).sin() + r.of(0.4)))
        .collect();
    for (step, turns) in [(0.0, 0), (5.0, 0), (8.0, 1)] {
        let g: Vec<DVec2> = wiggle.iter().enumerate().map(|(i, v)| *v + DVec2::X * if i > 600 { step } else { 0.0 }).collect();
        assert_eq!(gaze_shifts(&g, &g, FPS).len(), turns, "a step of {step} deg");
    }
    let (res, _) = Does { seconds: 40.0, gaze: &[[10.0, 15.0, 0.0]], shut: Some([18.0, 21.0]), ..Does::default() }.face();
    assert_eq!(num(&res, "gaze.shifts.count"), 1.0);
    assert!(num(&res, "gaze.observed_seconds.value") < 37.5);
}

#[test]
fn nods_and_talk_are_measured() {
    let (res, _) = Does { seconds: 60.0, nods: Some([1.2, 2.5]), talks: Some([20.0, 30.0, 0.3, 4.0]), ..Does::default() }.face();
    let nod = &res["head_motion"]["nod"];
    near(num(nod, "period_s"), 2.5, 0.2);
    near(num(nod, "amp"), 1.2, 0.15);
    assert!(num(nod, "noise_amp") < 0.36);
    near(num(&res, "head_pose.pitch_up.mean"), 3.0, 0.3);
    near(num(&res, "head_pose.roll.mean"), 2.0, 0.2);
    let m = &res["mouth"];
    near(num(m, "moving_share.value"), 10.5 / 60.0, 0.03);
    near(num(m, "peak_p90_when_moving.value"), 0.29, 0.03);
    near(num(m, "cycle_period_s.value"), 0.25, 0.04);
    let quiet = Does { seconds: 30.0, ..Does::default() }.face().0;
    assert!(num(&quiet, "mouth.moving_share.value") == 0.0 && quiet["mouth"].get("peak_p90_when_moving").is_none());
}

#[test]
fn a_hop_to_another_face_parts_the_series() {
    let (res, _) = Does { seconds: 40.0, blinks: &[5.0, 20.0, 30.0], hops: Some(20.0), ..Does::default() }.face();
    assert_eq!((num(&res, "identity_jumps"), num(&res, "blinks.count.value")), (1.0, 2.0));
    near(num(&res, "coverage.value"), 1.0 - 10.0 / 1200.0, 0.003);
}

// ------------------------------------------------------------------------------------------- body and camera
#[test]
fn shoulders_sway_and_hands_rest() {
    let mut t = Does { seconds: 40.0, sways: Some([2.0, 2.5]), ..Does::default() }.track();
    let (still, all) = (vec![DVec2::ZERO; t.n], vec![true; t.n]);
    let sway = analyze(&t, &still, &all)["shoulder_sway"].clone();
    near(num(&sway, "amp"), 2.0, 0.2);
    near(num(&sway, "period_s"), 2.5, 0.2);
    assert!(num(&sway, "noise_amp") < 0.2);
    t.body.iter_mut().for_each(|p| p[3] = 0.2);
    assert!(analyze(&t, &still, &all).is_null());
    assert_eq!(analyze_hands(&t, &still, &all).0["tracked"], false);

    let t = Does { seconds: 60.0, hand: Some([20.0, 40.0, 150.0, 4.0]), ..Does::default() }.track();
    let (still, all) = (vec![DVec2::ZERO; t.n], vec![true; t.n]);
    let (res, _) = analyze_hands(&t, &still, &all);
    near(num(&res, "still_share.value"), 2.0 / 3.0, 0.08);
    let quickest = 150.0 * TAU / 4.0 / 100.0 * 80.0;
    near(num(&res, "speed_mm_s.p90"), quickest, 0.25 * quickest);
    assert!((8.0..=11.0).contains(&num(&res, "gestures.count")));
    // A hand at rest under a camera that pans.
    let t = Does { seconds: 60.0, hand: Some([0.0, 0.0, 0.0, 4.0]), pans: Some([120.0, 10.0]), ..Does::default() }.track();
    assert!(num(&analyze_hands(&t, &camera(&t.cam, &[]), &all).0, "still_share.value") > 0.95);
    assert!(num(&analyze_hands(&t, &still, &all).0, "still_share.value") < 0.3);
}

#[test]
fn the_camera_is_what_most_points_did() {
    let mut r = Noise(5);
    let (mut p, mut q) = (Vec::new(), Vec::new());
    for i in 0..270 {
        let at = [640.0 * r.even(), 640.0 * r.even()];
        let by = if i < 160 { [3.2, -1.5] } else { [-9.0, 6.0] };
        p.push(at.map(|v| v as f32));
        q.push([(at[0] + by[0] + r.of(0.15)) as f32, (at[1] + by[1] + r.of(0.15)) as f32]);
    }
    let (s, share) = dominant(&p, &q).expect("a move");
    let there = s.at([320.0, 320.0]);
    near(there[0], 323.2, 0.1);
    near(there[1], 318.5, 0.1);
    near(share, 160.0 / 270.0, 0.08);
    assert!(dominant(&p[..5], &q[..5]).is_none());
}

/// Blots of grey, smooth, over a plane: a picture that can be followed.
fn blots(seed: u64) -> impl Fn(f64, f64) -> f64 {
    let mut r = Noise(seed);
    let waves: Vec<[f64; 3]> = (0..40).map(|_| [r.of(0.25), r.of(0.25), TAU * r.even()]).collect();
    move |x, y| 128.0 + 14.0 * waves.iter().map(|[a, b, c]| (a * x + b * y + c).sin()).sum::<f64>()
}

#[test]
fn the_camera_follows_the_ground_and_not_who_walks_on_it() {
    let (ground, person) = (blots(1), blots(2));
    let (mut gone, mut last) = (Similarity::NONE, None);
    let mut body = [[f32::NAN; 4]; BODY];
    for k in 0..25 {
        let (left, top) = (120.0 + (6.0 * (k as f64 / 4.0).sin()).trunc(), 60.0 + (3 * k / 2) as f64);
        let mut data = Vec::new();
        for y in 0..320 {
            for x in 0..480 {
                let (x, y) = (x as f64, y as f64);
                let v = if (left..left + 200.0).contains(&x) && (top..top + 190.0).contains(&y) {
                    person(x - left, y - top)
                } else {
                    ground(x + 1.6 * k as f64, y - 0.9 * k as f64)
                };
                data.push(v.clamp(0.0, 255.0) as u8);
            }
        }
        let now = Ground::of(Grey { w: 480, h: 320, data });
        if let Some(before) = &last {
            gone = moved(before, &now, &body).expect("corners to follow").0.after(&gone);
        }
        last = Some(now);
        for (i, p) in body.iter_mut().enumerate() {
            let u = i as f64 / 32.0;
            *p = [((left + 200.0 * u) / 480.0) as f32, ((top + 190.0 * u) / 320.0) as f32, 0.0, 0.9];
        }
    }
    // Twice, as the pictures are half the clip's size.
    let gone = gone.at([0.0, 0.0]);
    near(gone[0], -2.0 * 24.0 * 1.6, 4.0);
    near(gone[1], 2.0 * 24.0 * 0.9, 4.0);
}

#[test]
fn corners_are_looked_for_beside_the_body() {
    let spread = |a: f32, b: f32| (0..BODY).map(|i| [0.5 + (i as f32 / 32.0 - 0.5) * a, 0.5 + (i as f32 / 32.0 - 0.5) * b, 0.0, 0.9]).collect::<Vec<_>>();
    let m = background(&spread(0.2, 0.6), 320, 180).expect("room beside it");
    assert_eq!((m.data[90 * 320 + 160], m.data[5 * 320 + 5]), (0, 255));
    assert!(background(&spread(0.96, 0.96), 320, 180).is_none());
}

#[test]
fn a_cut_is_a_lone_leap() {
    let mut r = Noise(6);
    let mut f: Vec<f64> = (0..600).map(|_| (0.8 + r.of(0.1)).abs()).collect();
    f[100..110].fill(6.0); // a quick pan
    (200..600).step_by(2).for_each(|i| f[i] = 0.0); // frames shown twice
    (f[400], f[1]) = (45.0, f64::NAN);
    assert_eq!(cuts(&f), [400]);
    let ok = usable(600, &[400], FPS);
    assert!(!ok[400] && !ok[398] && ok[380] && ok[420]);
    let cam: Vec<[f32; 2]> = (0..100).map(|i| [i as f32 + if i >= 50 { 500.0 } else { 0.0 }, 0.0]).collect();
    let gone = camera(&cam, &[50]);
    near(gone[99].x, 98.0, 1.0);
    near(gone[10].x, 10.0, 1e-9);
}

// ------------------------------------------------------------------------------------------ clips and sets
#[test]
fn a_clip_has_every_part_and_drops_its_cuts() {
    let does = Does {
        seconds: 40.0, blinks: &[5.0, 15.0, 30.0], nods: Some([1.0, 2.5]), sways: Some([1.5, 2.5]), hand: Some([0.0, 40.0, 100.0, 3.0]),
        talks: Some([10.0, 20.0, 0.25, 3.0]), gaze: &[[8.0, 12.0, 0.0], [25.0, -10.0, 0.0]], cut: Some(12.0), ..Does::default()
    };
    let (r, _) = clip(&json!({"id": 7, "url": "u", "author": "a"}), &does.track());
    assert_eq!((&r["id"], &r["duration_s"], &r["face"]["usable"]), (&json!(7), &json!(40.0), &json!(true)));
    near(num(&r, "face.face_width_px.value"), 128.0, 2.0);
    assert_eq!((num(&r, "face.blinks.count.value"), &r["qc"]["cuts_s"]), (3.0, &json!([12.0])));
    assert_eq!((num(&r, "qc.camera_drift_p95.value"), num(&r, "qc.duplicate_frames.value")), (0.0, 0.0));
    let said = r["qc"]["warnings"].to_string();
    assert!(said.contains("hard cut") && !said.contains("face statistics"), "{said}");
    near(num(&r, "body.shoulder_sway.amp"), 1.5, 0.25);
    assert_eq!(r["hands"]["tracked"], true);
}

#[test]
fn a_track_with_next_to_nothing_in_it_is_measured_too() {
    let nothing = |n: usize| Track {
        fps: FPS, w: W, h: H, n, roi: None, face: vec![[f32::NAN; 3]; n * FACE], shapes: vec![f32::NAN; n * SHAPES], head: vec![[f32::NAN; 16]; n],
        hands: vec![[f32::NAN; 3]; n * 2 * HAND], body: vec![[f32::NAN; 4]; n * BODY], cam: vec![[0.0; 2]; n], cam_inl: vec![f32::NAN; n],
        fdiff: vec![f32::NAN; n],
    };
    for t in [nothing(2), nothing(90), Does { seconds: 0.2, ..Does::default() }.track()] {
        let out = measure(&[(json!({"id": 1}), t)], None, "main", FPS).expect("a result");
        assert!(out["recommend"].get("blink").is_none() && out["skipped"]["sway"].is_string());
    }
}

/// A clip's result with the few numbers pooling reads.
fn pooled(blinks: usize, shifts: usize, holds: &[f64], rises: &[f64], shares: &[f64]) -> Value {
    let e = |v: &[f64]| events(v, "s");
    json!({"duration_s": 60.0, "hands": {"tracked": false}, "body": null, "face": {
        "usable": true, "tracked_seconds": {"value": 60.0},
        "blinks": {"count": {"value": blinks}, "observed_seconds": {"value": 60.0}, "rate_per_min": {"value": blinks},
                   "spontaneous": {"count": blinks, "observed_seconds": 60.0, "rate_per_min": {"value": blinks}}, "at_gaze_shift": {"count": 0},
                   "duration_fwhm": e(&vec![0.2; blinks])},
        "lids": {"rest_level": {"value": 0.1}, "eyes_shut_share": {"value": 0.0}},
        "gaze": {"observed_seconds": {"value": 60.0},
                 "shifts": {"count": shifts, "rate_per_10s": {"value": shifts as f64 / 6.0}, "rise_gaze": e(&vec![0.2; shifts]), "head_rise": e(rises),
                            "head_share": e(shares)},
                 "hold": e(holds), "eye_in_head": {"p95_magnitude": {"value": 18.0}}}}})
}

#[test]
fn pooled_clips_become_parameters() {
    let mut two = Map::new();
    two.insert("1".into(), pooled(20, 12, &[1.0, 1.2, 0.8, 1.4], &[0.45, 0.5, 0.55, 0.6], &[0.6, 0.7, 0.8]));
    let mut short = pooled(10, 6, &[], &[], &[]);
    short["face"]["blinks"]["observed_seconds"] = json!({"value": 30.0});
    two.insert("2".into(), short);
    let p = pool(&two);
    // By the time watched, not the mean of the clips' rates.
    let rate = &p["blinks"]["rate_per_min"];
    assert_eq!((num(rate, "value"), num(rate, "n"), num(rate, "observed_seconds"), num(rate, "n_clips")), (20.0, 30.0, 90.0, 2.0));
    assert_eq!((num(&p, "blinks.rate_by_clip.median"), num(&p, "blinks.duration_fwhm.n")), (15.0, 30.0));

    let a = recommend(&p, FPS);
    let v = Value::Object(a.values);
    for (path, want) in [("blink.per_min", 15.0), ("gaze.rate_per_10s", 0.75), ("head_share", 0.7), ("eye_max", 18.0), ("lids", 0.1)] {
        near(num(&v, path), want, 1e-9);
    }
    // What is asked of the performance gives the turn that was measured.
    near(turn_time(num(&v, "gaze.rise_s"), FPS, HEAD_BEHIND), 0.525, 0.02);
    near(num(&v, "gaze.hold_s"), 1.1 + num(&v, "gaze.rise_s"), 0.01);
    assert_eq!(a.why["blink.per_min"]["confidence"], "high");
    assert!(["sway", "breath", "bob", "sing.mouth", "nod"].iter().all(|k| a.skipped[*k].is_string()));
    assert_eq!(rise_for(0.1, FPS, 3.0), 0.1); // following alone is slower
}

// ---------------------------------------------------------------------------------------------------- pexels
fn file(w: u32, h: u32, fps: f64, size: u64) -> Value {
    json!({"file_type": "video/mp4", "width": w, "height": h, "fps": fps, "size": size, "link": "u", "quality": "hd"})
}

#[test]
fn the_smallest_file_that_is_big_enough_is_taken() {
    let all = |v: Vec<Value>| files(&json!({"video_files": v}));
    let wide = all(vec![
        file(640, 360, 25.0, 3_000_000), file(1280, 720, 25.0, 5_000_000), file(1280, 720, 50.0, 9_000_000),
        file(1920, 1080, 25.0, 12_000_000), file(3840, 2160, 25.0, 90_000_000), json!({"file_type": "video/webm", "width": 1280, "height": 720, "link": "x"}),
    ]);
    let pick = |f: &[File], h, most| smallest(f, h, most).map(|f| (f.w, f.fps));
    assert_eq!(wide.len(), 5);
    assert_eq!(pick(&wide, 720, 150_000_000), Some((1280, 50.0)));
    assert_eq!(pick(&wide, 1000, 150_000_000), Some((1920, 25.0)));
    assert_eq!(pick(&wide, 2000, 50_000_000), None);
    let tall = all(vec![file(360, 640, 25.0, 1), file(720, 1280, 25.0, 1), file(1080, 1920, 25.0, 1)]);
    assert_eq!(pick(&tall, 720, 150_000_000), Some((720, 25.0)));
    let s = summary(&json!({"id": 5, "user": {"name": "A"}, "video_files": [file(426, 226, 25.0, 1), file(1366, 720, 25.0, 3_000_000)]}), 720);
    assert_eq!((&s["pick"], &s["renditions"]), (&json!("1366x720@25 3.0MB"), &json!(["1366x720@25 3.0MB"])));
}

#[test]
fn a_set_remembers_its_clips_and_is_cleaned() {
    let at = tempdir("set");
    let set = Set::new(&at, Some("t")).expect("a name");
    let entry = |author: &str| json!({"id": 1, "author": author, "files": []}).as_object().cloned().expect("a map");
    assert!(set.need_clips().is_err_and(|e| e.is::<Usage>()));
    assert_eq!(set.put(entry("A"), Some("front-on")).expect("kept"), Put::Added);
    assert_eq!(set.put(entry("B"), None).expect("kept"), Put::Updated);
    let clips = set.clips().expect("clips");
    assert_eq!((clips.len(), &clips[0]["author"], &clips[0]["why"]), (1, &json!("B"), &json!("front-on")));
    let t = Does { seconds: 1.0, ..Does::default() }.track();
    for f in [set.video(1), set.track(1)] {
        std::fs::create_dir_all(f.parent().expect("a folder")).expect("made");
        std::fs::write(f, [0; 100]).expect("written");
    }
    let freed = set.clean(Clean { tracks: false, forget: false }).expect("cleaned");
    assert_eq!((&freed["videos_bytes"], set.track(1).exists(), set.file().exists()), (&json!(100), true, true));
    t.write(&set.track(1)).expect("written");
    let back = Track::read(&set.track(1)).expect("a track");
    assert_eq!((back.n, back.roi, back.face == t.face, back.cam == t.cam), (30, None, true, true));
    assert!(["../x", "", "a b", ".x"].iter().map(|n| set_name(Some(n))).filter(|n| n.is_err()).count() == 3);
    std::fs::remove_dir_all(at).ok();
}

fn tempdir(name: &str) -> std::path::PathBuf {
    let at = std::env::temp_dir().join(format!("mk-reference-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&at).ok();
    std::fs::create_dir_all(&at).expect("a folder");
    at
}

// ---------------------------------------------------------------------------------------------------- photos
/// A stand-in for Wikimedia: its answers in advance, or those of a small collection; and a clock that only waits.
#[derive(Default)]
struct Fake {
    first: VecDeque<Result<Vec<u8>, Miss>>,
    asked: Vec<String>,
    waits: Vec<f64>,
    broken: bool,
}

/// Title, kind, width, licence.
const SHELF: [(&str, &str, u32, &str); 6] = [
    ("Red car front.jpg", "image/jpeg", 4000, "CC BY-SA 4.0"),
    ("Car drawing.svg", "image/svg+xml", 4000, "CC0"),
    ("Small car.jpg", "image/jpeg", 640, "CC0"),
    ("Secret car.jpg", "image/jpeg", 3000, ""),
    ("Blue car.png", "image/png", 2000, "Public domain"),
    ("Green car.jpg", "image/jpeg", 1600, "CC BY 2.0"),
];

impl Wire for Fake {
    fn ask(&mut self, url: &str, _: Option<&str>, _: u64) -> Result<Vec<u8>, Miss> {
        self.asked.push(url.into());
        if let Some(r) = self.first.pop_front() {
            return r;
        }
        if url.contains("list=search") {
            // Three titles a page.
            let from: usize = url.split("sroffset=").nth(1).and_then(|s| s.split('&').next()?.parse().ok()).unwrap_or(0);
            let titles: Vec<Value> = SHELF.iter().skip(from).take(3).map(|s| json!({"title": format!("File:{}", s.0)})).collect();
            let mut said = json!({"query": {"search": titles}});
            if from + 3 < SHELF.len() {
                said["continue"] = json!({"sroffset": from + 3});
            }
            return Ok(said.to_string().into_bytes());
        }
        if url.contains("prop=imageinfo") {
            let pages: Vec<Value> = SHELF
                .iter()
                .map(|(t, kind, w, terms)| json!({"title": format!("File:{t}"), "imageinfo": [{
                    "url": "https://up.example/x", "thumburl": "https://thumb.example/x", "descriptionurl": format!("https://c.example/{t}"),
                    "mime": kind, "width": w, "height": 900, "extmetadata": {
                        "LicenseShortName": {"value": terms}, "Artist": {"value": "<a href=\"//x\">Alice &amp; Co</a>"}}}]}))
                .collect();
            return Ok(json!({"query": {"pages": pages}}).to_string().into_bytes());
        }
        if self.broken {
            return Ok(b"<html>".to_vec());
        }
        let mut out = Vec::new();
        image::RgbImage::from_pixel(96, 72, image::Rgb([200, 30, 30]))
            .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Jpeg)
            .expect("a picture");
        Ok(out)
    }

    fn wait(&mut self, seconds: f64) {
        self.waits.push(seconds);
    }

    fn now(&self) -> f64 {
        self.waits.iter().sum()
    }
}

fn photos(web: &mut Web<Fake>, at: &Path, query: &str, n: usize) -> anyhow::Result<Value> {
    fetch(web, at, &Ask { query, n, min_width: 1000, width: 1000 })
}

#[test]
fn photographs_are_kept_with_their_licences() {
    let at = tempdir("photos");
    let mut web = Web::new(Fake::default(), GAP);
    let r = photos(&mut web, &at, " red  car ", 2).expect("a report");
    assert_eq!((num(&r, "added"), num(&r, "width"), &r["query"]), (2.0, 1280.0, &json!("red car")));
    assert_eq!(r["skipped"], json!({"not_a_photo": 1, "too_small": 1, "no_licence_data": 1}));
    assert_eq!((&r["photos"][0]["file"], &r["photos"][0]["author"]), (&json!("red_car_front.jpg"), &json!("Alice & Co")));
    assert!(["red_car_front.jpg", "blue_car.png", "SOURCES.json", "contact_sheet.jpg"].iter().all(|f| at.join(f).exists()));
    assert!(web.wire.waits.iter().all(|w| *w <= GAP) && web.wire.waits.len() == web.wire.asked.len() - 1);
    // Again: nothing new is asked for. Another query adds its own, under names of their own.
    let asked = web.wire.asked.len();
    assert_eq!(num(&photos(&mut web, &at, "red car", 2).expect("a report"), "added"), 0.0);
    assert_eq!(web.wire.asked.len(), asked);
    let r = photos(&mut web, &at, "green", 5).expect("a report");
    assert_eq!((num(&r, "added"), num(&r, "count"), num(&r, "skipped.already_in_set")), (1.0, 3.0, 2.0));
    assert!(r["short"].is_string());
    std::fs::remove_dir_all(&at).ok();
}

#[test]
fn what_is_no_picture_is_told_and_not_kept() {
    let at = tempdir("broken");
    let mut web = Web::new(Fake { broken: true, ..Fake::default() }, GAP);
    let r = photos(&mut web, &at, "car", 1).expect("a report");
    assert_eq!((num(&r, "added"), r["failed"].as_array().map(Vec::len), at.join("red_car_front.jpg").exists()), (0.0, Some(3), false));
    for (query, n) in [("  ", 1), ("car", 0)] {
        assert!(photos(&mut web, &at, query, n).is_err_and(|e| e.is::<Usage>()));
    }
    std::fs::remove_dir_all(&at).ok();
}

#[test]
fn a_busy_server_is_left_alone_for_as_long_as_it_says() {
    let busy = |after| Err(Miss::Code(429, after));
    let get = |first: Vec<Result<Vec<u8>, Miss>>| {
        let mut web = Web::new(Fake { first: first.into(), ..Fake::default() }, 0.0);
        let got = web.get("https://x.example/a?key=1", None, 10);
        (got, web.wire.waits)
    };
    let (got, waits) = get(vec![busy(Some(7.0)), busy(None), Err(Miss::Lost("off".into())), busy(Some(500.0)), Ok(b"ok".to_vec())]);
    assert_eq!((got.expect("an answer"), waits), (b"ok".to_vec(), vec![7.0, 4.0, 8.0, 60.0]));
    let (got, waits) = get(vec![Err(Miss::Code(403, None))]);
    let said = got.expect_err("refused").to_string();
    assert!(said.contains("403") && !said.contains("key=1") && waits.is_empty(), "{said}");
    assert!(get(vec![Err(Miss::Code(404, None))]).0.is_err_and(|e| e.is::<Usage>()));
    assert!(get((0..5).map(|_| busy(None)).collect()).0.is_err_and(|e| e.to_string().contains("5 tries")));
    assert!(get(vec![Err(Miss::TooBig)]).0.is_err());
    // One that lags says so in an answer.
    let lag = json!({"error": {"code": "maxlag", "lag": 3}}).to_string().into_bytes();
    let at = tempdir("lag");
    let mut web = Web::new(Fake { first: vec![Ok(lag)].into(), ..Fake::default() }, 0.0);
    assert_eq!(num(&photos(&mut web, &at, "car", 1).expect("a report"), "added"), 1.0);
    assert_eq!(web.wire.waits, [5.0]);
    std::fs::remove_dir_all(&at).ok();
}

#[test]
fn names_and_widths_are_plain() {
    assert_eq!([1, 1000, 1280, 9000].map(width_served), [20, 1280, 1280, 3840]);
    assert_eq!(slug("Red Car (front), 1985.JPG"), "red_car_front_1985");
    assert_eq!(slug("\u{8eca}.jpg"), "photo");
    assert_eq!(plain("<b>A</b> &amp;\n B&#233; & <i>c"), "A & B\u{e9} & c");
}
