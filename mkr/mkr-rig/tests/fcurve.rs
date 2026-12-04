#![cfg(feature = "fcurve")]
//! `fcurve` against Blender's `FCurve.evaluate`: the cases `tests/blender/fcurve_cases.py` wrote.

mod common;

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
    /// Blender's values as float32 bits (the `bits` cases).
    #[serde(default)]
    bits: Vec<u32>,
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

fn cases() -> Vec<Case> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fcurve");
    let mut paths: Vec<_> = common::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        let f: File = serde_json::from_slice(&common::read(&p).unwrap()).unwrap();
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
    // At high frame numbers, the largest difference in steps of a 32-bit float at the value: Blender's 32-bit order,
    // followed, gives 0; the time cubic solved from 64-bit coefficients was 4.4e-5 at a value of 40 (12 steps).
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

/// The `bits` cases: our value, as a float32, has Blender's bits, on every frame of every interpolation. Prints the
/// share bit-equal by what the frame falls on (a segment's interpolation, the extrapolation, a key), and the same for
/// the other cases (Blender's values there are float32 too), which are held to `agrees_with_blender` only.
#[test]
fn bit_equal_with_blender() {
    let mut tally: std::collections::BTreeMap<(bool, &str), (usize, usize)> = Default::default();
    let mut misses = Vec::new();
    for c in cases() {
        let cu = curve(&c);
        let keys = cu.keys();
        let held = !c.bits.is_empty();
        let bits: Vec<u32> = if held { c.bits.clone() } else { c.values.iter().map(|&v| (v as f32).to_bits()).collect() };
        for (&f, &bits) in c.frames.iter().zip(&bits) {
            let got = cu.eval(f) as f32;
            let i = keys.partition_point(|k| k.frame <= f);
            let class = if keys.iter().any(|k| ((f as f32) - k.frame as f32).abs() <= 1e-4) {
                "on a key"
            } else if i == 0 || i == keys.len() {
                "extrapolation"
            } else {
                match keys[i - 1].interpolation {
                    Interpolation::Linear => "linear",
                    Interpolation::Constant => "constant",
                    Interpolation::Bezier => "Bezier",
                }
            };
            let t = tally.entry((held, class)).or_default();
            t.1 += 1;
            if got.to_bits() == bits {
                t.0 += 1;
            } else if held {
                misses.push(format!("{} at {f} ({class}): ours {got:e}, Blender {:e}", c.name, f32::from_bits(bits)));
            }
        }
    }
    for ((held, class), (equal, all)) in tally.iter().rev() {
        let set = if *held { "bits cases" } else { "other cases" };
        println!("{set:<12} {class:<14} bit-equal {equal} of {all} ({:.2} %)", 100.0 * *equal as f64 / *all as f64);
    }
    assert!(misses.is_empty(), "{} values not bit-equal: {:#?}", misses.len(), &misses[..misses.len().min(20)]);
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
