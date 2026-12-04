#![cfg(feature = "handles")]
//! `handles` against Blender's `FCurve.update()`: the cases `tests/blender/handles_cases.py` wrote.

mod common;

use mkr_rig::handles::{
    normalise_keys, recalc_handles, recalc_handles_many, CurveRange, Cycles, Ends, HandleType, Smoothing,
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, Clone)]
struct State {
    f: Vec<f64>,
    v: Vec<f64>,
    lt: Vec<u8>,
    rt: Vec<u8>,
    ip: Vec<u8>,
    lx: Vec<f64>,
    ly: Vec<f64>,
    rx: Vec<f64>,
    ry: Vec<f64>,
}

#[derive(Deserialize)]
struct Modifier {
    #[serde(rename = "type")]
    kind: String,
    mute: bool,
    use_restricted_range: bool,
    use_influence: bool,
    mode_before: Option<String>,
    mode_after: Option<String>,
    cycles_before: Option<i64>,
    cycles_after: Option<i64>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    family: String,
    smoothing: String,
    extrapolation: String,
    mods: Vec<Modifier>,
    #[serde(rename = "in")]
    before: State,
    #[serde(rename = "out")]
    after: State,
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

fn f32r(v: f64) -> f64 {
    v as f32 as f64
}

fn cases() -> Vec<Case> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/handles");
    let mut paths: Vec<_> = common::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        let f: File = serde_json::from_slice(&common::read(&p).unwrap()).unwrap();
        out.extend(f.cases);
    }
    assert!(!out.is_empty(), "handles cases missing from {}", dir.display());
    for c in &mut out {
        for s in [&mut c.before, &mut c.after] {
            for a in [&mut s.f, &mut s.v, &mut s.lx, &mut s.ly, &mut s.rx, &mut s.ry] {
                a.iter_mut().for_each(|x| *x = f32r(*x)); // the shortest decimal back to Blender's float
            }
        }
    }
    out
}

fn ends(c: &Case) -> Ends {
    let first = c.mods.first().filter(|m| m.kind == "CYCLES");
    let cycles = first.map(|m| Cycles {
        mode_before: m.mode_before.as_deref().unwrap(),
        mode_after: m.mode_after.as_deref().unwrap(),
        cycles_before: m.cycles_before.unwrap(),
        cycles_after: m.cycles_after.unwrap(),
        use_restricted_range: m.use_restricted_range,
        mute: m.mute,
        use_influence: m.use_influence,
    });
    Ends::new(&c.extrapolation, cycles.as_ref()).unwrap()
}

/// A case's keys after `normalise_keys`, with their stored handles moved along.
struct Keys {
    f: Vec<f64>,
    v: Vec<f64>,
    lt: Vec<HandleType>,
    rt: Vec<HandleType>,
    ip: Vec<u8>,
    h: Vec<[f64; 4]>,
}

fn normalised(c: &Case) -> Keys {
    let b = &c.before;
    let kept = normalise_keys(&b.f).unwrap();
    let mut k = Keys { f: vec![], v: vec![], lt: vec![], rt: vec![], ip: vec![], h: vec![] };
    for kp in kept {
        let i = kp.from;
        let d = kp.frame - b.f[i];
        k.f.push(kp.frame);
        k.v.push(b.v[i]);
        k.lt.push(HandleType::from_rna(b.lt[i]).unwrap());
        k.rt.push(HandleType::from_rna(b.rt[i]).unwrap());
        k.ip.push(b.ip[i]);
        k.h.push([f32r(b.lx[i] + d), b.ly[i], f32r(b.rx[i] + d), b.ry[i]]);
    }
    k
}

/// The keys `update()` leaves (order, merges, the frame a merge keeps, which key's data) are `normalise_keys`'s,
/// exactly.
#[test]
fn keys_as_blender_leaves_them() {
    let mut merged = 0;
    for c in cases() {
        let k = normalised(&c);
        let a = &c.after;
        assert_eq!(k.f.len(), a.f.len(), "{}: {} keys, Blender {}", c.name, k.f.len(), a.f.len());
        merged += c.before.f.len() - a.f.len();
        for i in 0..a.f.len() {
            let ours = (k.f[i], k.v[i], k.lt[i], k.rt[i], k.ip[i]);
            let bl = (a.f[i], a.v[i], HandleType::from_rna(a.lt[i]).unwrap(), HandleType::from_rna(a.rt[i]).unwrap(), a.ip[i]);
            assert_eq!(ours, bl, "{} key {i}", c.name);
        }
    }
    println!("keys merged over the cases: {merged}");
    assert!(merged > 50);
}

/// The handles' error relative to the case's scale beyond one 32-bit step of Blender's stored number: frames to the
/// key's gap on that side, values to the larger of the value range and the handle's height above its key.
fn handle_error(k: &Keys, ours: &[[f64; 4]], bl: &State) -> (f64, usize) {
    let n = k.f.len();
    let lo = k.v.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = k.v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = hi - lo;
    let ulp = |v: f64| {
        let a = (v.abs() as f32).to_bits();
        (f32::from_bits(a + 1) - f32::from_bits(a)) as f64
    };
    let mut worst = (0.0f64, 0usize);
    for i in 0..n {
        let gl = if i > 0 { k.f[i] - k.f[i - 1] } else if n > 1 { k.f[1] - k.f[0] } else { 1.0 };
        let gr = if i + 1 < n { k.f[i + 1] - k.f[i] } else { gl };
        let b = [bl.lx[i], bl.ly[i], bl.rx[i], bl.ry[i]];
        for q in 0..4 {
            let scale = if q % 2 == 0 {
                if q == 0 { gl } else { gr }
            } else {
                range.max((b[q] - k.v[i]).abs())
            };
            let d = ((ours[i][q] - b[q]).abs() - ulp(b[q])).max(0.0);
            let e = if d == 0.0 { 0.0 } else { d / scale };
            if e > worst.0 {
                worst = (e, i);
            }
        }
    }
    worst
}

fn family(c: &Case) -> String {
    let t = |v: &[u8]| v.iter().all(|&x| x == 4);
    let auto = if t(&c.before.lt) && t(&c.before.rt) { "AUTO_CLAMPED" } else { "mixed" };
    format!("{}/{}/{}", c.family, c.smoothing, auto)
}

/// Every case's every handle within 2e-5 (`handle_error`), or refused with an `Err` that names what it does not
/// implement. What the build writes (`build`, `insert`, `long`: CONT_ACCEL, AUTO_CLAMPED) is never refused.
#[test]
fn handles_as_blender_computes_them() {
    let mut worst: BTreeMap<String, (f64, String)> = BTreeMap::new();
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut refusals: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();
    // Handle frames of AUTO, AUTO_CLAMPED and VECTOR sides: (bit-equal, all) for end keys and for the others.
    let (mut end_bits, mut mid_bits) = ((0usize, 0usize), (0usize, 0usize));
    let mut y_bits: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut end_misses: Vec<String> = Vec::new();
    for c in cases() {
        let mut k = normalised(&c);
        let fam = family(&c);
        let cnt = counts.entry(fam.clone()).or_default();
        cnt.0 += 1;
        let sm = Smoothing::from_blender(&c.smoothing).unwrap();
        let r = recalc_handles(&k.f, &k.v, &k.lt, &k.rt, sm, ends(&c), &mut k.h);
        if let Err(e) = r {
            let msg = e.to_string();
            assert!(
                !matches!(c.family.as_str(), "build" | "insert"),
                "{}: the build's curve refused: {msg}",
                c.name
            );
            assert!(msg.contains("not implemented"), "{}: {msg}", c.name);
            cnt.1 += 1;
            *refusals.entry(msg.split(" (").next().unwrap().to_string()).or_default() += 1;
            continue;
        }
        let n = k.f.len();
        for i in 0..n {
            for (side, t) in [(0usize, k.lt[i]), (2, k.rt[i])] {
                if !matches!(t, HandleType::Auto | HandleType::AutoClamped | HandleType::Vector) {
                    continue;
                }
                let bl = if side == 0 { c.after.lx[i] } else { c.after.rx[i] };
                let same = k.h[i][side].to_bits() == bl.to_bits();
                let tally = if i == 0 || i + 1 == n { &mut end_bits } else { &mut mid_bits };
                tally.0 += same as usize;
                tally.1 += 1;
                if !same && (i == 0 || i + 1 == n) && n > 1 {
                    end_misses.push(format!("{} key {i} side {side}: ours {} Blender {bl}", c.name, k.h[i][side]));
                }
                let bly = if side == 0 { c.after.ly[i] } else { c.after.ry[i] };
                let samey = k.h[i][side + 1].to_bits() == bly.to_bits();
                let ty = y_bits.entry(format!("{} {:?}", c.smoothing, t)).or_default();
                ty.0 += samey as usize;
                ty.1 += 1;
            }
        }
        let (e, at) = handle_error(&k, &k.h, &c.after);
        let w = worst.entry(fam).or_default();
        if e >= w.0 {
            *w = (e, format!("{} key {at}", c.name));
        }
        if e > 2e-5 {
            failures.push(format!(
                "{} key {at}: ours {:?}, Blender {:?} (relative {e:e})",
                c.name,
                k.h[at],
                [c.after.lx[at], c.after.ly[at], c.after.rx[at], c.after.ry[at]]
            ));
        }
    }
    for (fam, (n, refused)) in &counts {
        let (e, at) = worst.get(fam).cloned().unwrap_or_default();
        println!("{fam:<36} {n:>4} cases, {refused:>3} refused; largest difference {e:.1e} ({at})");
    }
    for (msg, n) in &refusals {
        println!("refused {n:>3}: {msg}");
    }
    for f in failures.iter().take(30) {
        println!("FAIL {f}");
    }
    println!("handle frames bit-equal: end keys {} of {}, other keys {} of {}", end_bits.0, end_bits.1, mid_bits.0, mid_bits.1);
    for (k, (same, all)) in &y_bits {
        println!("handle values bit-equal, {k}: {same} of {all}");
    }
    for m in end_misses.iter().take(20) {
        println!("END {m}");
    }
    assert!(failures.is_empty(), "{} cases beyond 2e-5", failures.len());
    assert!(end_misses.is_empty(), "{} end-key handle frames not Blender's bits", end_misses.len());
}

/// The batch form gives the single form's numbers, bit for bit.
#[test]
fn many_is_one_by_one() {
    let mut f = vec![];
    let mut v = vec![];
    let mut lt = vec![];
    let mut rt = vec![];
    let mut h = vec![];
    let mut want = vec![];
    let mut curves = vec![];
    for c in cases() {
        let mut k = normalised(&c);
        let sm = Smoothing::from_blender(&c.smoothing).unwrap();
        let e = ends(&c);
        let before = k.h.clone();
        if recalc_handles(&k.f, &k.v, &k.lt, &k.rt, sm, e, &mut k.h).is_err() {
            continue;
        }
        curves.push(CurveRange { start: f.len(), count: k.f.len(), smoothing: sm, ends: e });
        f.extend(&k.f);
        v.extend(&k.v);
        lt.extend(&k.lt);
        rt.extend(&k.rt);
        h.extend(before);
        want.extend(k.h);
    }
    curves.reverse(); // any order
    recalc_handles_many(&f, &v, &lt, &rt, &curves, &mut h).unwrap();
    for (i, (a, b)) in h.iter().zip(&want).enumerate() {
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "key {i}: {a:?} {b:?}");
    }
}

/// What is not implemented says what it is.
#[test]
fn not_implemented_is_named() {
    use HandleType::*;
    let f = [1.0, 2.0, 4.0];
    let v = [0.0, 1.0, 0.5];
    let mut h = [[0.0; 4]; 3];
    let e = recalc_handles(&f, &v, &[AutoClamped, Vector, Free], &[AutoClamped; 3], Smoothing::ContAccel, Ends::CONSTANT, &mut h)
        .unwrap_err()
        .to_string();
    assert!(e.contains("CONT_ACCEL") && e.contains("VECTOR") && e.contains("FREE"), "{e}");
    let cyc = Ends { linear: false, cyclic: true };
    let e = recalc_handles(&f, &v, &[Auto; 3], &[Auto; 3], Smoothing::ContAccel, cyc, &mut h).unwrap_err().to_string();
    assert!(e.contains("AUTO") && e.contains("cyclic"), "{e}");
    let e = recalc_handles(&[1.0, 1.005, 2.0], &v, &[Auto; 3], &[Auto; 3], Smoothing::None, Ends::CONSTANT, &mut h)
        .unwrap_err()
        .to_string();
    assert!(e.contains("normalise_keys"), "{e}");
    let e = Smoothing::from_blender("SOMETHING").unwrap_err().to_string();
    assert!(e.contains("SOMETHING"), "{e}");
}

/// 60,000 curves of 30 keys, the build's kind (CONT_ACCEL, AUTO_CLAMPED), on all cores.
#[test]
fn many_curves_time() {
    let (curves_n, keys) = (60_000usize, 30usize);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = curves_n * keys;
    let mut f = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let mut curves = Vec::with_capacity(curves_n);
    for c in 0..curves_n {
        let mut x = 1.0 + (rnd() * 100.0).floor();
        for _ in 0..keys {
            f.push(x);
            v.push(f32r(rnd() * 2.0 - 1.0));
            x += 1.0 + (rnd() * 4.0).floor();
        }
        curves.push(CurveRange { start: c * keys, count: keys, smoothing: Smoothing::ContAccel, ends: Ends::CONSTANT });
    }
    let types = vec![HandleType::AutoClamped; n];
    let mut h = vec![[0.0; 4]; n];
    let t = std::time::Instant::now();
    recalc_handles_many(&f, &v, &types, &types, &curves, &mut h).unwrap();
    let dt = t.elapsed();
    println!("{curves_n} curves of {keys} keys on {} threads: {dt:?}", rayon::current_num_threads());
    assert!(h.iter().all(|r| r.iter().all(|x| x.is_finite())));
}

/// A scene file's curves (`MKR_HANDLES_SCENE` = a scene dump's folder, docs/native_build.md) against the handles
/// Blender stored there: every curve with Bezier keys recomputed, handles compared bit for bit. Not a case file: run
/// it on a dump, `cargo test ... --test handles -- --ignored --nocapture scene_file_bits`.
#[test]
#[ignore]
fn scene_file_bits() {
    let Ok(dir) = std::env::var("MKR_HANDLES_SCENE") else { return };
    let dir = std::path::Path::new(&dir);
    let s: serde_json::Value = serde_json::from_slice(&common::read(dir.join("scene.json")).unwrap()).unwrap();
    let arr = |name: &str| -> (Vec<u8>, Vec<usize>) {
        let a = &s["arrays"][name];
        let bytes = common::read(dir.join(a["file"].as_str().unwrap())).unwrap();
        (bytes, a["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect())
    };
    let f32s = |b: &[u8]| -> Vec<f64> { b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect() };
    let kf = f32s(&arr("key_frame").0);
    let kv = f32s(&arr("key_value").0);
    let ke = f32s(&arr("key_ext_f32").0);
    let ku = arr("key_ext_u8").0;
    let (mut same, mut all, mut curves_differ) = ([0usize; 4], [0usize; 4], 0usize);
    for (fi, fc) in s["fcurves"].as_array().unwrap().iter().enumerate() {
        let Some(e0) = fc["ext"].as_u64().map(|v| v as usize) else { continue };
        let st = fc["keys"][0].as_u64().unwrap() as usize;
        let n = fc["keys"][1].as_u64().unwrap() as usize;
        let lt: Vec<HandleType> = (0..n).map(|k| HandleType::from_rna(ku[(e0 + k) * 3]).unwrap()).collect();
        let rt: Vec<HandleType> = (0..n).map(|k| HandleType::from_rna(ku[(e0 + k) * 3 + 1]).unwrap()).collect();
        let want: Vec<[f64; 4]> = (0..n).map(|k| std::array::from_fn(|q| ke[(e0 + k) * 7 + q])).collect();
        let mut h = want.clone();
        let sm = Smoothing::from_blender(fc["auto_smoothing"].as_str().unwrap_or("CONT_ACCEL")).unwrap();
        let ends = Ends::new(fc["extrapolation"].as_str().unwrap(), None).unwrap();
        if fc["modifiers"].as_array().is_some_and(|m| !m.is_empty()) {
            continue;
        }
        if recalc_handles(&kf[st..st + n], &kv[st..st + n], &lt, &rt, sm, ends, &mut h).is_err() {
            continue;
        }
        let mut differ = false;
        for k in 0..n {
            for q in 0..4 {
                all[q] += 1;
                if h[k][q].to_bits() == want[k][q].to_bits() {
                    same[q] += 1;
                } else {
                    differ = true;
                    if curves_differ < 10 {
                        println!("curve {fi} {} key {k} [{q}]: ours {} Blender {}", fc["data_path"], h[k][q], want[k][q]);
                    }
                }
            }
        }
        curves_differ += differ as usize;
    }
    println!("bit-equal: left frame {}/{}, left value {}/{}, right frame {}/{}, right value {}/{}; curves differing {curves_differ}",
        same[0], all[0], same[1], all[1], same[2], all[2], same[3], all[3]);
}
