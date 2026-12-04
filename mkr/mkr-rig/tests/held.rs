#![cfg(feature = "held")]
//! `held` against the stepped stage's own `hold_all` run in Blender: the cases `tests/blender/held_cases.py` wrote.

mod common;

use mkr_rig::fcurve::{Extrapolation, ValueKind};
use mkr_rig::handles::Smoothing;
use mkr_rig::held::{self, HoldCurve, KeyRow, Keys, KeysMut, Scratch, Setting, Window};
use serde::Deserialize;

type Row = [f64; 13];

#[derive(Deserialize)]
struct Win {
    to: f64,
    steps: Vec<f64>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    extrapolation: String,
    smoothing: String,
    discrete: bool,
    integer: bool,
    windows: Vec<Win>,
    before: Vec<Row>,
    after: Vec<Row>,
    strip: Option<[f64; 4]>,
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

fn cases() -> Vec<Case> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/held");
    let mut paths: Vec<_> = common::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        let f: File = serde_json::from_slice(&common::read(&p).unwrap()).unwrap();
        out.extend(f.cases);
    }
    assert!(!out.is_empty(), "held cases missing from {}", dir.display());
    out
}

/// A case's keys as the scene file's columns.
struct Columns {
    frame: Vec<f32>,
    value: Vec<f32>,
    interp: Vec<u8>,
    f: Vec<[f32; 7]>,
    u: Vec<[u8; 3]>,
}

impl Columns {
    fn new(rows: &[Row]) -> Self {
        Self {
            frame: rows.iter().map(|r| r[0] as f32).collect(),
            value: rows.iter().map(|r| r[1] as f32).collect(),
            interp: rows.iter().map(|r| r[6] as u8).collect(),
            f: rows.iter().map(|r| [2, 3, 4, 5, 10, 11, 12].map(|i| r[i] as f32)).collect(),
            u: rows.iter().map(|r| [r[7] as u8, r[8] as u8, r[9] as u8]).collect(),
        }
    }
    fn keys(&self) -> Keys<'_> {
        Keys { frame: &self.frame, value: &self.value, interp: &self.interp, ext: Some((&self.f, &self.u)) }
    }
}

fn setting(c: &Case) -> Setting {
    Setting {
        extrapolation: Extrapolation::from_blender(&c.extrapolation).unwrap(),
        kind: ValueKind { discrete: c.discrete, integer: c.integer },
        smoothing: Smoothing::from_blender(&c.smoothing).unwrap(),
    }
}

/// Whether Blender's key `k` of `after` is one a window wrote (at a window's key frame).
fn added(c: &Case, frame: f64) -> bool {
    c.windows.iter().any(|w| w.steps.iter().map(|s| s - 0.5).chain([w.to - 0.5]).any(|f| f as f32 as f64 == frame))
}

/// Every case: key count, frames, interpolation, handle types and easing exact; back, amplitude, period as Blender's
/// (0); values and handle coordinates within 2e-5 (frames absolute; values of the larger of 1 and the range of the
/// curve's values and handles), by family. A case `handles` refuses (CONT_ACCEL with mixed handle types) is an `Err`
/// and is listed.
#[test]
fn agrees_with_blender() {
    // (largest difference, where) per family.
    let names = ["values, one read", "values, Bezier in several windows", "handles of added keys", "handles of kept keys"];
    let mut worst = vec![(0.0f64, String::new()); 4];
    let mut refused = Vec::new();
    let mut scratch = Scratch::default();
    let all = cases();
    for c in &all {
        let cols = Columns::new(&c.before);
        let wins: Vec<Window> = c.windows.iter().map(|w| Window { steps: &w.steps, to: w.to }).collect();
        let got = match held::hold(cols.keys(), setting(c), &wins, &mut scratch) {
            Ok(k) => k.to_vec(),
            Err(e) => {
                let e = format!("{e:#}");
                assert!(c.smoothing == "CONT_ACCEL" && e.contains("CONT_ACCEL"), "{}: {e}", c.name);
                refused.push(c.name.clone());
                continue;
            }
        };
        let n = held::held_len(cols.keys(), &wins, &mut scratch).unwrap();
        assert_eq!(n, got.len(), "{}: held_len", c.name);
        let frames: Vec<f32> = got.iter().map(|k| k.co[0]).collect();
        let want: Vec<f32> = c.after.iter().map(|r| r[0] as f32).collect();
        assert_eq!(frames, want, "{}: key frames", c.name);
        let ys = c.after.iter().chain(&c.before).flat_map(|r| [r[1], r[3], r[5]]);
        let (lo, hi) = ys.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), y| (l.min(y), h.max(y)));
        let scale = (hi - lo).max(1.0);
        let several_bezier = c.windows.len() > 1 && c.before.iter().any(|r| r[6] == 2.0);
        for (k, (g, r)) in got.iter().zip(&c.after).enumerate() {
            assert_eq!(g.interp, r[6] as u8, "{}: key {k} interpolation", c.name);
            assert_eq!(g.handle_types, [r[7] as u8, r[8] as u8], "{}: key {k} handle types", c.name);
            assert_eq!(g.easing, r[9] as u8, "{}: key {k} easing", c.name);
            assert_eq!([g.back, g.amplitude, g.period], [r[10] as f32, r[11] as f32, r[12] as f32], "{}: key {k}", c.name);
            let value = (g.co[1] as f64 - r[1]).abs() / scale;
            let handle = [
                (g.left[0] as f64 - r[2]).abs(),
                (g.left[1] as f64 - r[3]).abs() / scale,
                (g.right[0] as f64 - r[4]).abs(),
                (g.right[1] as f64 - r[5]).abs() / scale,
            ]
            .into_iter()
            .fold(0.0f64, f64::max);
            let at = |what: &str| format!("{} key {k} at {}: {what}", c.name, r[0]);
            for (fam, d, what) in [
                (several_bezier as usize, value, format!("value ours {} Blender {}", g.co[1], r[1])),
                (if added(c, r[0]) { 2 } else { 3 }, handle, format!("handles ours {:?} {:?} Blender {:?}", g.left, g.right, &r[2..6])),
            ] {
                if d > worst[fam].0 {
                    worst[fam] = (d, at(&what));
                }
                assert!(d <= 2e-5, "{}: {} ({d:e})", names[fam], at(&what));
            }
        }
    }
    println!("{} cases, {} refused by handles (CONT_ACCEL with mixed handle types): {:?}", all.len(), refused.len(), refused);
    for (n, (d, w)) in names.iter().zip(&worst) {
        println!("largest difference, {n}: {d:e} ({w})");
    }
}

/// The batch gives what `hold` gives, curve by curve.
#[test]
fn batch_is_hold() {
    // The cases `handles` accepts (the batch is an `Err` on the first it refuses).
    let mut s = Scratch::default();
    let all: Vec<Case> = cases()
        .into_iter()
        .filter(|c| {
            let wins: Vec<Window> = c.windows.iter().map(|w| Window { steps: &w.steps, to: w.to }).collect();
            held::hold(Columns::new(&c.before).keys(), setting(c), &wins, &mut s).is_ok()
        })
        .collect();
    let cols: Vec<Columns> = all.iter().map(|c| Columns::new(&c.before)).collect();
    let wins: Vec<Vec<Window>> =
        all.iter().map(|c| c.windows.iter().map(|w| Window { steps: &w.steps, to: w.to }).collect()).collect();
    let curves: Vec<HoldCurve> = all
        .iter()
        .zip(&cols)
        .zip(&wins)
        .map(|((c, k), w)| HoldCurve { keys: k.keys(), setting: setting(c), windows: w })
        .collect();
    let counts = held::held_counts(&curves).unwrap();
    let total: usize = counts.iter().sum();
    let (mut f, mut v, mut i, mut e, mut u) =
        (vec![0f32; total], vec![0f32; total], vec![0u8; total], vec![[0f32; 7]; total], vec![[0u8; 3]; total]);
    held::hold_batch(&curves, &counts, KeysMut { frame: &mut f, value: &mut v, interp: &mut i, ext_f32: &mut e, ext_u8: &mut u })
        .unwrap();
    let mut s = Scratch::default();
    let mut at = 0;
    for c in &curves {
        let rows = held::hold(c.keys, c.setting, c.windows, &mut s).unwrap();
        for k in rows {
            assert_eq!((f[at].to_bits(), v[at].to_bits(), i[at], u[at]), (k.co[0].to_bits(), k.co[1].to_bits(), k.interp, [k.handle_types[0], k.handle_types[1], k.easing]));
            at += 1;
        }
    }
    assert_eq!(at, total);
}

/// `clock` gives the keys `_clock` writes on a strip (frames, values, interpolation, handle types).
#[test]
fn strip_clock() {
    let mut n = 0;
    for c in cases().iter().filter(|c| c.strip.is_some()) {
        let [fs, fe, a0, a1] = c.strip.unwrap();
        let keys = held::clock([fs as f32, a0 as f32], [fe as f32, a1 as f32], Smoothing::from_blender(&c.smoothing).unwrap())
            .unwrap();
        for (k, r) in keys.iter().zip(&c.before) {
            assert_eq!((k.co, k.interp, k.handle_types), ([r[0] as f32, r[1] as f32], r[6] as u8, [r[7] as u8, r[8] as u8]), "{}", c.name);
            let h = [k.left[0], k.left[1], k.right[0], k.right[1]];
            for (a, b) in h.iter().zip(&r[2..6]) {
                assert!((*a as f64 - b).abs() <= 2e-5, "{}: clock handles ours {h:?} Blender {:?}", c.name, &r[2..6]);
            }
        }
        n += 1;
    }
    assert!(n >= 4);
}

#[test]
fn not_implemented_is_named() {
    let keys = Keys { frame: &[1.0, 9.0], value: &[0.0, 1.0], interp: &[4, 1], ext: None };
    let set = Setting { extrapolation: Extrapolation::Constant, kind: ValueKind::default(), smoothing: Smoothing::ContAccel };
    let w = [Window { steps: &[2.0, 4.0], to: 6.0 }];
    let e = held::hold(keys, set, &w, &mut Scratch::default()).unwrap_err().to_string();
    assert!(e.contains("BOUNCE"), "{e}");
    let w = [Window { steps: &[2.0, 4.0], to: 4.0 }];
    assert!(held::hold(keys, set, &w, &mut Scratch::default()).is_err());
    let keys = Keys { frame: &[9.0, 1.0], value: &[0.0, 1.0], interp: &[1, 1], ext: None };
    let w = [Window { steps: &[2.0], to: 6.0 }];
    assert!(held::hold(keys, set, &w, &mut Scratch::default()).unwrap_err().to_string().contains("sorted"));
}

/// The bench's load: 66,000 curves of 30 keys (a key every 10 frames, one curve in ten Bezier; CONT_ACCEL,
/// AUTO_CLAMPED, as the build's curves), two windows, on all cores (`held_cases.py --bench N` times the stage's Python on the same curves).
#[test]
#[ignore]
fn bench() {
    let n = 66_000;
    let steps = |a: i64, b: i64| -> Vec<f64> { (a..b).step_by(5).map(|f| f as f64).collect() };
    let (s1, s2) = (steps(40, 100), steps(150, 230));
    let wins = [Window { steps: &s1, to: 100.0 }, Window { steps: &s2, to: 230.0 }];
    let cols: Vec<Columns> = (0..n)
        .map(|c| {
            let rows: Vec<Row> = (0..30)
                .map(|k| {
                    let x = 1.0 + 10.0 * k as f64;
                    let y = (0.37 * c as f64 + 0.5 * k as f64).sin() * (1 + c % 7) as f64;
                    let ip = if c % 10 == 0 { 2.0 } else { 1.0 };
                    [x, y, x - 3.0, y, x + 3.0, y, ip, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0]
                })
                .collect();
            Columns::new(&rows)
        })
        .collect();
    let set = Setting { extrapolation: Extrapolation::Constant, kind: ValueKind::default(), smoothing: Smoothing::ContAccel };
    let curves: Vec<HoldCurve> = cols.iter().map(|k| HoldCurve { keys: k.keys(), setting: set, windows: &wins }).collect();
    for rep in 0..3 {
        let t = std::time::Instant::now();
        let counts = held::held_counts(&curves).unwrap();
        let t1 = t.elapsed();
        let total: usize = counts.iter().sum();
        let (mut f, mut v, mut i, mut e, mut u) =
            (vec![0f32; total], vec![0f32; total], vec![0u8; total], vec![[0f32; 7]; total], vec![[0u8; 3]; total]);
        let t2 = std::time::Instant::now();
        held::hold_batch(&curves, &counts, KeysMut { frame: &mut f, value: &mut v, interp: &mut i, ext_f32: &mut e, ext_u8: &mut u })
            .unwrap();
        println!(
            "rep {rep}: {n} curves, {total} keys held: count {t1:?}, fill {:?}, total {:?} on {} threads",
            t2.elapsed(),
            t.elapsed(),
            rayon::current_num_threads()
        );
    }
    let _ = KeyRow::default();
}
