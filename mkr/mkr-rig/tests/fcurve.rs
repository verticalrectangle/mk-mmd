#![cfg(feature = "fcurve")]
//! `fcurve` against Blender's `FCurve.evaluate`: the cases `tests/blender/fcurve_cases.py` wrote.

use mkr_rig::fcurve::{Curve, Extrapolation, Interpolation, Key, ValueKind};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    extrapolation: String,
    discrete: bool,
    integer: bool,
    keys: Vec<(f64, f64, f64, f64, f64, f64, String)>,
    frames: Vec<f64>,
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

fn cases() -> Vec<Case> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fcurve");
    let mut paths: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        let f: File = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        out.extend(f.cases);
    }
    assert!(out.len() > 50, "fcurve cases missing from {}", dir.display());
    out
}

fn curve(c: &Case) -> Curve {
    let keys = c
        .keys
        .iter()
        .map(|(x, y, lx, ly, rx, ry, ip)| Key {
            frame: *x,
            value: *y,
            left: [*lx, *ly],
            right: [*rx, *ry],
            interpolation: Interpolation::from_blender(ip).unwrap(),
        })
        .collect();
    let kind = ValueKind { discrete: c.discrete, integer: c.integer };
    Curve::new(keys, Extrapolation::from_blender(&c.extrapolation).unwrap(), kind, &[]).unwrap()
}

/// Every case's every frame within 2e-5, relative to the curve's value range where that is above 1; `eval` and
/// `sample` give the same numbers.
#[test]
fn agrees_with_blender() {
    // Per group (the case name before its number): the largest difference relative to the range, and where.
    let mut worst: std::collections::BTreeMap<String, (f64, String)> = Default::default();
    // At high frame numbers, the largest difference in steps of a 32-bit float at the value: Blender's 32-bit time
    // cubic, followed, keeps us within 6; solved from 64-bit coefficients it was 4.4e-5 at a value of 40 (12 steps).
    let (mut high_ulps, mut high_abs) = (0.0f64, 0.0f64);
    for c in cases() {
        let cu = curve(&c);
        let lo = c.values.iter().chain(c.keys.iter().map(|k| &k.1)).fold(f64::INFINITY, |a, &b| a.min(b));
        let hi = c.values.iter().chain(c.keys.iter().map(|k| &k.1)).fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let scale = (hi - lo).max(1.0);
        let mut sampled = vec![0.0; c.frames.len()];
        cu.sample(&c.frames, &mut sampled);
        for (i, (&f, &want)) in c.frames.iter().zip(&c.values).enumerate() {
            let got = cu.eval(f);
            assert_eq!(got.to_bits(), sampled[i].to_bits(), "{} at {f}: eval {got} sample {}", c.name, sampled[i]);
            let err = (got - want).abs() / scale;
            let group = c.name.trim_end_matches(|ch: char| ch.is_ascii_digit()).to_string();
            let w = worst.entry(group).or_default();
            if err >= w.0 {
                *w = (err, format!("{} at {f}: ours {got} Blender {want}", c.name));
            }
            assert!(err <= 2e-5, "{} at frame {f}: ours {got}, Blender {want} (relative {err:e})", c.name);
            if c.name.starts_with("high_") {
                let ulp = (want.abs().max(1.0) as f32).to_bits();
                let ulp = (f32::from_bits(ulp + 1) - f32::from_bits(ulp)) as f64;
                let ulps = (got - want).abs() / ulp;
                high_ulps = high_ulps.max(ulps);
                high_abs = high_abs.max((got - want).abs());
                assert!(ulps <= 8.0, "{} at frame {f}: ours {got}, Blender {want} ({ulps} f32 steps)", c.name);
            }
        }
    }
    for (group, (err, at)) in &worst {
        println!("{group:<24} largest difference {err:.2e}: {at}");
    }
    println!("high frames: largest difference {high_abs:.2e} ({high_ulps:.1} f32 steps)");
}

#[test]
fn not_implemented_is_named() {
    let e = Interpolation::from_blender("BOUNCE").unwrap_err().to_string();
    assert!(e.contains("BOUNCE"), "{e}");
    let e = Curve::new(Vec::new(), Extrapolation::Constant, ValueKind::default(), &["CYCLES"]).unwrap_err().to_string();
    assert!(e.contains("CYCLES"), "{e}");
}

/// The bench's common curve: a linear key on every frame of a 3101-frame shot, sampled on every frame.
#[test]
fn sample_every_frame() {
    let n = 3101;
    let keys: Vec<Key> = (0..n)
        .map(|i| {
            let x = (i + 1) as f64;
            let y = (i as f64 * 0.37).sin();
            Key { frame: x, value: y, left: [x - 0.3, y], right: [x + 0.3, y], interpolation: Interpolation::Linear }
        })
        .collect();
    let cu = Curve::new(keys.clone(), Extrapolation::Constant, ValueKind::default(), &[]).unwrap();
    let frames: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    let mut out = vec![0.0; n];
    let t = std::time::Instant::now();
    let reps = 200;
    for _ in 0..reps {
        cu.sample(std::hint::black_box(&frames), &mut out);
    }
    println!("sample: {n} frames of a {n}-key linear curve in {:?}", t.elapsed() / reps);
    for (k, v) in keys.iter().zip(&out) {
        assert_eq!(k.value, *v);
    }
}
