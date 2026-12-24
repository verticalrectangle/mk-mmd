//! Strands solves from input to result (strands: `simulate`'s frame, `_hand_back`, `local_quats`,
//! `report`): the groups of every solve on all threads, then each solve's keys, penetration and report.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Result, ensure};
use mk_base::np;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::geom::{self, V3, conj, norm, qmul, sub};
use crate::strands_cpu::{self as cpu, Group, Record};
use crate::strands_setup::{Input, Model};
use crate::team::Board;

/// A loop's second run hands the clip back to the first over this long.
const LOOP_FADE_S: f64 = 0.5;

/// What a solve gives: over frames and bones (the order of the rig's chains) the bones' own rotations to key
/// (w x y z, sign-continuous) and the particles, per frame [deepest, median, bones deeper than 2 mm] penetration, and
/// the report.
pub struct Output {
    pub quats: Vec<[f64; 4]>,
    pub x: Vec<V3>,
    pub pen: Vec<V3>,
    pub report: Map<String, Value>,
}

/// Why a solve gave nothing.
#[derive(Debug)]
pub enum Failed {
    BadInput(anyhow::Error),
    NonFinite(String),
}

/// `f(0..n)` on every processor thread, the results in order; a thread takes the next as it is done with one.
pub fn each<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    (0..n).into_par_iter().with_max_len(1).map(f).collect()
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Failed::BadInput(e) => write!(f, "strands: bad input: {e:#}"),
            Failed::NonFinite(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for Failed {}

/// Solve inputs made in this process, side by side: a result for each, in their order.
pub fn solve_all(inputs: Vec<Input>) -> Vec<Result<Output, Failed>> {
    let inputs: Vec<Mutex<Option<Input>>> = inputs.into_iter().map(|i| Mutex::new(Some(i))).collect();
    solve(inputs.len(), |i| Ok(inputs[i].lock().unwrap().take().expect("an input is read once")))
}

/// Solve every input `read` gives, side by side.
pub fn solve(n: usize, read: impl Fn(usize) -> Result<Input> + Sync + Send) -> Vec<Result<Output, Failed>> {
    let t0 = Instant::now();
    let models: Vec<Result<Model>> = each(n, |i| {
        crate::simd::check()?;
        Model::new(read(i)?)
    });
    let setup = t0.elapsed().as_secs_f64();
    // the heaviest groups first, so none is left to run alone at the end
    let mut jobs: Vec<(usize, usize, Group)> = Vec::new();
    for (i, m) in models.iter().enumerate() {
        if let Ok(m) = m {
            jobs.extend(cpu::groups(m).into_iter().enumerate().map(|(k, g)| (i, k, g)));
        }
    }
    jobs.sort_by_key(|(i, _, g)| std::cmp::Reverse(g.weight * models[*i].as_ref().map_or(0, |m| m.frames)));
    let mut parts: Vec<Vec<(usize, OnceLock<(Record, Option<Record>)>)>> = (0..n).map(|_| Vec::new()).collect();
    for (i, k, _) in &jobs {
        parts[*i].push((*k, OnceLock::new()));
    }
    for p in &mut parts {
        p.sort_by_key(|p| p.0);
    }
    let boards: Vec<Board> = jobs.iter().map(|_| Board::default()).collect();
    let running = AtomicUsize::new(jobs.len());
    let one = |j: usize| {
        let (i, k, g) = &jobs[j];
        let Ok(m) = &models[*i] else { unreachable!("only a model has groups") };
        // SAFETY: a model is only made after `simd::check` asked for the processor's features.
        let r = unsafe { cpu::run(m, g, &boards[j]) };
        let _ = parts[*i][*k].1.set(r);
        running.fetch_sub(1, Ordering::Release);
    };
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let j = next.fetch_add(1, Ordering::Relaxed);
            if j >= jobs.len() {
                break;
            }
            one(j);
        }
        // nothing left to start: help the groups still running
        let mut idle = 0;
        while running.load(Ordering::Acquire) > 0 {
            let mut helped = false;
            for b in &boards {
                while b.help() {
                    helped = true;
                }
            }
            idle = if helped { 0 } else { idle + 1 };
            if idle > 2000 {
                std::thread::yield_now(); // (another program may want the processor more)
            } else {
                std::hint::spin_loop();
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
    let run = t0.elapsed().as_secs_f64() - setup;
    let work: Vec<Mutex<Option<(Result<Model>, Vec<(Record, Option<Record>)>)>>> = models
        .into_iter()
        .zip(parts)
        .map(|(m, p)| Mutex::new(Some((m, p.into_iter().filter_map(|p| p.1.into_inner()).collect()))))
        .collect();
    each(n, |i| {
        let (m, parts) = work[i].lock().unwrap().take().unwrap();
        let m = m.map_err(Failed::BadInput)?;
        let t1 = Instant::now();
        let mut out = finish(&m, parts)?;
        let r3 = |v: f64| np::py_round(v, 3);
        out.report.insert(
            "seconds".into(),
            json!({"setup": r3(setup), "run": r3(run), "finish": r3(t1.elapsed().as_secs_f64()), "total": r3(t0.elapsed().as_secs_f64())}),
        );
        Ok(out)
    })
}

/// Every group's record put together, over frames and the model's bones.
struct Whole {
    frames: usize,
    x: Vec<V3>,
    q: Vec<[f64; 4]>,
    depth: Vec<f64>,
    shape: Vec<u32>,
}

fn whole(m: &Model, parts: &[&Record], first: usize) -> Result<Whole, Failed> {
    let n = m.bones.len();
    let frames = m.frames - first;
    let mut w = Whole {
        frames,
        x: vec![[0.0; 3]; frames * n],
        q: vec![[0.0; 4]; frames * n],
        depth: vec![0.0; frames * n],
        shape: vec![0; frames * n],
    };
    for f in 0..frames {
        for r in parts {
            let at = f * r.bones.len();
            for (k, &b) in r.bones.iter().enumerate() {
                w.x[f * n + b] = r.x[at + k];
                w.q[f * n + b] = r.q[at + k];
                w.depth[f * n + b] = r.depth[at + k];
                w.shape[f * n + b] = r.shape[at + k];
            }
        }
        let fine = |b: usize| w.x[f * n + b].iter().chain(&w.q[f * n + b]).all(|v| v.is_finite());
        if !(0..n).all(fine) {
            let bad = m.chains.iter().flatten().filter(|&&b| !fine(b)).take(6).map(|&b| &m.chain.bones[b]);
            return Err(Failed::NonFinite(format!(
                "strands: non-finite state at frame {}: {}",
                m.input.spec.frames[0] + (first + f) as i64,
                crate::wind::names(bad)
            )));
        }
    }
    Ok(w)
}

fn finish(m: &Model, parts: Vec<(Record, Option<Record>)>) -> Result<Output, Failed> {
    let n = m.bones.len();
    let mut w = whole(m, &parts.iter().map(|p| &p.0).collect::<Vec<_>>(), 0)?;
    let mut looped = None;
    if let Some(k) = m.loop_at {
        let again = whole(m, &parts.iter().filter_map(|p| p.1.as_ref()).collect::<Vec<_>>(), k)?;
        looped = Some(hand_back(m, &mut w, again, k));
    }
    drop(parts);
    // ---- the penetration of each frame and what is deepest in what
    let mut pen = Vec::with_capacity(w.frames);
    let mut worst = Vec::with_capacity(w.frames);
    let mut row = vec![0.0; n];
    for (depth, shape) in w.depth.chunks_exact(n).zip(w.shape.chunks_exact(n)) {
        let mut b = 0;
        for i in 0..n {
            row[i] = depth[i].max(0.0);
            if depth[i] > depth[b] {
                b = i;
            }
        }
        pen.push([row[b], median(&mut row), depth.iter().filter(|&&d| d > 0.002).count() as f64]);
        worst.push((depth[b], b, shape[b]));
    }
    // ---- the bones' own turns: beyond their parents', in their rest frames
    let rest: Vec<[f64; 4]> = m.input.bone_rest.iter().map(geom::mat_to_quat).collect();
    let mut quats = vec![[0.0; 4]; w.frames * n];
    for f in 0..w.frames {
        for ((s, _, back), list) in m.anchor.iter().zip(&m.chains) {
            // (as the bones' frames were made from it: rest frames are a hair from orthonormal)
            let mut parent = geom::mat_to_quat(&geom::mul(&geom::quat_to_mat(m.input.src_quat[f * m.sources + s]), back));
            for &b in list {
                let d = w.q[f * n + b];
                let q = qmul(qmul(conj(rest[b]), qmul(conj(parent), d)), rest[b]);
                parent = d;
                let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                let turned = if f == 0 {
                    // the first key's largest part is positive, the others follow their neighbour
                    q.iter().copied().fold(0.0, |a: f64, v| if v.abs() > a.abs() { v } else { a }) < 0.0
                } else {
                    let p = quats[(f - 1) * n + b];
                    p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0.0
                };
                quats[f * n + b] = q.map(|v| if turned { -v / l } else { v / l });
            }
        }
    }
    let rep = report(m, &w, &pen, &worst).map_err(Failed::BadInput)?;
    let mut info = Map::new();
    info.insert("bones".into(), json!(m.chain.bones));
    info.insert("frames".into(), json!(m.input.spec.frames));
    info.insert("engine".into(), "cpu".into());
    info.insert("report".into(), rep);
    if let Some(l) = looped {
        info.insert("loop".into(), l);
    }
    Ok(Output { quats, x: w.x, pen, report: info })
}

/// numpy's median, in place.
fn median(v: &mut [f64]) -> f64 {
    let k = v.len() / 2;
    let odd = v.len() % 2 == 1;
    let (low, &mut mid, _) = v.select_nth_unstable_by(k, f64::total_cmp);
    if odd { mid } else { (low.iter().copied().fold(f64::NEG_INFINITY, f64::max) + mid) / 2.0 }
}

/// numpy's percentile (linear between neighbours), in place.
fn percentile(v: &mut [f64], q: f64) -> f64 {
    let at = q / 100.0 * (v.len() - 1) as f64;
    let i = at.floor() as usize;
    let (_, &mut a, above) = v.select_nth_unstable_by(i, f64::total_cmp);
    let b = above.iter().copied().fold(f64::INFINITY, f64::min);
    if at > i as f64 { a + (b - a) * (at - i as f64) } else { a }
}

/// A loop's second run (from frame `k`, seeded with the first run's end) ends where it ends, not where the first did:
/// from the frames on which the two lie nearest the first run's take over again, crossfaded, so the clip ends as the
/// first run did and frame 0 goes on from that end.
fn hand_back(m: &Model, w: &mut Whole, again: Whole, k: usize) -> Value {
    let n = m.bones.len();
    let frames = w.frames;
    let r2 = |v: f64| np::py_round(v * 1000.0, 2);
    let apart = |w: &Whole, f: usize| (0..n).map(|b| norm(sub(again.x[(f - k) * n + b], w.x[f * n + b]))).fold(0.0, f64::max);
    let f0 = m.input.spec.frames[0];
    let mut out = Map::new();
    out.insert("frame".into(), json!(f0 + k as i64));
    out.insert("residual_mm".into(), json!(r2(apart(w, frames - 1))));
    let fade = (np::rint(LOOP_FADE_S * m.input.spec.fps) as usize).max(2);
    let a = k + 2; // after frame 0
    let take = |w: &mut Whole, from: usize, to: usize| {
        let (i, j) = (from * n, to * n);
        let (p, q) = ((from - k) * n, (to - k) * n);
        w.x[i..j].copy_from_slice(&again.x[p..q]);
        w.q[i..j].copy_from_slice(&again.q[p..q]);
        w.depth[i..j].copy_from_slice(&again.depth[p..q]);
        w.shape[i..j].copy_from_slice(&again.shape[p..q]);
    };
    if frames.saturating_sub(a) <= fade {
        take(w, k, frames);
        out.insert("switch".into(), Value::Null);
        out.insert("switch_mm".into(), Value::Null);
        return out.into();
    }
    let d: Vec<f64> = (a..frames).map(|f| apart(w, f)).collect();
    let win: Vec<f64> = d.windows(fade).map(|v| v.iter().copied().fold(0.0, f64::max)).collect();
    let at = (0..win.len()).fold(0, |b, i| if win[i] < win[b] { i } else { b });
    let s = a + at;
    take(w, k, s);
    for i in 0..fade {
        let t = i as f64 / (fade as f64 - 1.0);
        let t = t * t * (3.0 - 2.0 * t); // 0 -> 1: the first run takes over
        for b in 0..n {
            let (o, p) = ((s + i) * n + b, (s + i - k) * n + b);
            let (q1, q2) = (w.q[o], again.q[p]);
            let sign = if q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3] < 0.0 { -1.0 } else { 1.0 };
            let q: [f64; 4] = std::array::from_fn(|c| q2[c] * (1.0 - t) + q1[c] * sign * t);
            let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            w.q[o] = q.map(|v| v / l);
            w.x[o] = std::array::from_fn(|c| again.x[p][c] * (1.0 - t) + w.x[o][c] * t);
            if i < fade / 2 {
                (w.depth[o], w.shape[o]) = (again.depth[p], again.shape[p]);
            }
        }
    }
    out.insert("switch".into(), json!([f0 + s as i64, f0 + (s + fade) as i64 - 1]));
    out.insert("switch_mm".into(), json!(r2(win[at])));
    out.into()
}

/// Per family over the report's window, in the chain anchor's frame: the median change of velocity from frame to frame
/// against the median speed (mm), and how deep the strands lie in shapes.
fn report(m: &Model, w: &Whole, pen: &[V3], worst: &[(f64, usize, u32)]) -> Result<Value> {
    let n = m.bones.len();
    let spec = &m.input.spec;
    let f0 = spec.frames[0];
    let window = spec.window.unwrap_or(spec.frames);
    let (a, b) = (window[0] - f0, window[1] - f0 + 1);
    ensure!(
        a >= 0 && b <= w.frames as i64 && b - a >= 3,
        "strands: report window ({}, {}) needs >= 3 frames inside ({}, {})",
        window[0],
        window[1],
        spec.frames[0],
        spec.frames[1]
    );
    let (a, b) = (a as usize, b as usize);
    let mut lists: BTreeMap<&str, Vec<(usize, &Vec<usize>)>> = BTreeMap::new();
    for (c, list) in m.chains.iter().enumerate() {
        lists.entry(m.chain.family[list[0]].as_str()).or_default().push((m.anchor[c].0, list));
    }
    let mut out = Map::new();
    let r = np::py_round;
    for (family, chains) in lists {
        let count: usize = chains.iter().map(|c| c.1.len()).sum();
        let (mut acc, mut vel) = (Vec::with_capacity(count * (b - a - 2)), Vec::with_capacity(count * (b - a - 1)));
        let (mut one, mut two) = (vec![[0.0; 3]; count], vec![[0.0; 3]; count]); // the last frame and the one before
        for f in a..b {
            let mut k = 0;
            for (s, list) in &chains {
                let rot = geom::quat_to_mat(m.input.src_quat[f * m.sources + s]);
                let at = m.input.src_pos[f * m.sources + s];
                for &i in *list {
                    let x = geom::scale(geom::tmul_v(&rot, sub(w.x[f * n + i], at)), 1000.0);
                    if f > a {
                        vel.push(norm(sub(x, one[k])));
                    }
                    if f > a + 1 {
                        acc.push(norm(std::array::from_fn(|c| x[c] - 2.0 * one[k][c] + two[k][c])));
                    }
                    two[k] = one[k];
                    one[k] = x;
                    k += 1;
                }
            }
        }
        let (ma, mv) = (median(&mut acc), median(&mut vel));
        out.insert(
            family.into(),
            json!({"jerk_mm": r(ma, 3), "speed_mm": r(mv, 3), "ratio": r(ma / mv.max(1e-6), 2),
                   "jerk_p95_mm": r(percentile(&mut acc, 95.0), 2)}),
        );
    }
    let k = (a..b).fold(a, |k, f| if pen[f][0] > pen[k][0] { f } else { k });
    let mut deep: Vec<(String, usize)> = Vec::new();
    for &(d, _, s) in &worst[a..b] {
        if d > 0.002 {
            let tag = m.label(s as usize);
            match deep.iter_mut().find(|t| t.0 == tag) {
                Some(t) => t.1 += 1,
                None => deep.push((tag, 1)),
            }
        }
    }
    deep.sort_by_key(|t| std::cmp::Reverse(t.1));
    let deep: Map<String, Value> = deep.into_iter().take(5).map(|(t, c)| (t, c.into())).collect();
    let into = if worst[k].0 > 0.0 { m.label(worst[k].2 as usize) } else { "-".into() };
    let mut mid: Vec<f64> = pen[a..b].iter().map(|p| p[1]).collect();
    out.insert(
        "penetration_mm".into(),
        json!({"max": r(pen[k][0] * 1000.0, 2), "at_frame": f0 + k as i64, "bone": m.chain.bones[worst[k].1], "into": into,
               "median": r(median(&mut mid) * 1000.0, 3), "frames_over_2mm_by_shape": deep}),
    );
    Ok(out.into())
}
