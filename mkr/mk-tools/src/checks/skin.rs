//! `skin_collapse`: the skin of the arms and legs against its rest shape, the candy wrapper of a twisted sleeve
//! (docs/design.md: Checks: Skin).
//!
//! Each limb segment of the meshes the armature deforms is cut by planes square to it, from its joint toward the next, at
//! [`SLICES`] places across a span of its length; on each cut the surface's mean distance from the segment (weighed by the
//! length of the cut) is the size of the cross-section, posed against the same cut at rest. A twist past what the rig's
//! weights can follow pulls the cut in; a cut grows when vertices fly out instead. The joints' own pinch at a deep bend
//! stays outside the span. Each mesh object is measured by itself, so a sleeve and the arm under it each count.

use std::time::Instant;

use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::np::linspace;
use mk_base::pyjson::Repr;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, list, round, sides};
use super::need::{Need, Region};
use super::{Compute, Run};

/// A segment: its bones (and all under them), where it stops, the joints it runs between.
type Limb = (&'static str, &'static [&'static str], &'static [&'static str], [&'static str; 2]);
const LIMBS: [Limb; 4] = [
    ("upper_arm", &["arm"], &["elbow"], ["arm", "elbow"]),
    ("forearm", &["elbow"], &["wrist"], ["elbow", "wrist"]),
    ("thigh", &["leg", "?leg_d"], &["knee", "?knee_d"], ["leg", "knee"]),
    ("shin", &["knee", "?knee_d"], &["ankle", "?ankle_d"], ["knee", "ankle"]),
];
const SLICES: usize = 11;
/// Metres of cut at rest under which a cut has too little of the mesh to measure.
const MIN_CUT: f64 = 0.02;
/// Points along a crossed triangle for its mean distance.
const SUB: usize = 5;

/// A segment on a frame: from `a` along the unit `u` for `length` metres.
#[derive(Clone, Copy)]
struct Axis {
    a: DVec3,
    u: DVec3,
    length: f64,
}

impl Axis {
    fn between(a: DVec3, b: DVec3) -> Axis {
        let d = b - a;
        Axis { a, u: d / d.length(), length: d.length() }
    }
}

/// Each cut's mean distance from the axis (NaN where nothing is cut) and its length.
fn cut(points: &[[f32; 3]], used: &[u32], tris: &[[u32; 3]], x: Axis, at: &[f64; SLICES], rel: &mut Vec<(DVec3, f64)>) -> [(f64, f64); SLICES] {
    rel.clear();
    rel.extend(used.iter().map(|&v| {
        let p = DVec3::from_array(points[v as usize].map(f64::from)) - x.a;
        let z = p.dot(x.u);
        (p - z * x.u, z) // off the line, along it
    }));
    let heights = at.map(|f| f * x.length);
    let mut sums = [(0.0, 0.0); SLICES];
    for t in tris {
        let c = t.map(|v| rel[v as usize]);
        let (lo, hi) = (c[0].1.min(c[1].1).min(c[2].1), c[0].1.max(c[1].1).max(c[2].1));
        // The cuts whose plane crosses it; a corner on the plane counts as above it.
        let first = heights.partition_point(|h| *h <= lo);
        for (k, h) in heights.iter().enumerate().skip(first).take_while(|(_, h)| **h <= hi) {
            let mut ends = [DVec3::ZERO; 2];
            let mut n = 0;
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let (za, zb) = (c[i].1 - h, c[j].1 - h);
                if (za < 0.0) != (zb < 0.0) && n < 2 {
                    ends[n] = c[i].0 + (c[j].0 - c[i].0) * (za / (za - zb));
                    n += 1;
                }
            }
            if n < 2 {
                continue;
            }
            let length = (ends[1] - ends[0]).length();
            let mean = (0..SUB).map(|i| ends[0].lerp(ends[1], i as f64 / (SUB - 1) as f64).length()).sum::<f64>() / SUB as f64;
            sums[k].0 += mean * length;
            sums[k].1 += length;
        }
    }
    sums.map(|(r, l)| (if l > 0.0 { r / l } else { f64::NAN }, l))
}

struct Worst {
    change: f64,
    ratio: f64,
    frame: usize,
    slice: usize,
    region: String,
    object: String,
    tris: Vec<[u32; 3]>,
    axis: Axis,
}

pub fn skin_collapse<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let sides = sides(args);
    let all: Vec<&str> = LIMBS.iter().map(|l| l.0).collect();
    let mut limbs = list(args, "limbs");
    if limbs.is_empty() {
        limbs = all.iter().map(|l| l.to_string()).collect();
    }
    let bad: Vec<&String> = limbs.iter().filter(|l| !all.contains(&l.as_str())).collect();
    if !bad.is_empty() {
        bail!("skin_collapse: unknown limbs {} (have {})", bad.repr(), all.repr());
    }
    let span: Vec<f64> = match args.get("span").and_then(Value::as_array) {
        Some(s) => s.iter().filter_map(Value::as_f64).collect(),
        None => vec![0.3, 0.8],
    };
    let &[from, to] = &span[..] else { bail!("skin_collapse: span {} must be two fractions 0 <= from < to <= 1", span.repr()) };
    if !(0.0 <= from && from < to && to <= 1.0) {
        bail!("skin_collapse: span {} must be two fractions 0 <= from < to <= 1", span.repr());
    }
    let mut regions = Vec::new();
    let mut joints = Vec::new();
    for s in &sides {
        for l in &limbs {
            let (name, bones, stop, ends) = LIMBS.iter().find(|x| x.0 == l).expect("checked above");
            let with = |b: &[&str]| b.iter().map(|b| format!("{b}.{s}")).collect::<Vec<_>>();
            regions.push(Region { name: format!("{name}.{s}"), bones: with(bones), stop: with(stop) });
            joints.push(ends.map(|b| format!("{b}.{s}")));
        }
    }
    need.bones(&arm, joints.iter().flatten());
    let skin = need.skin(&arm, regions);
    Ok(Box::new(move |run: &mut Run| {
        let start = Instant::now();
        let data = run.data();
        let sk = data.skin(skin)?;
        let at: [f64; SLICES] = linspace(from, to, SLICES).try_into().expect("as many as asked for");
        let skipped: Table = sk.skipped.iter().map(|(n, w)| (n.clone(), json!(w))).collect();
        let left_out = if skipped.is_empty() { String::new() } else { format!("; left out: {}", Value::Object(skipped.clone()).repr()) };
        if sk.triangles.is_empty() {
            bail!("skin_collapse: no skinned vertex of {arm} belongs to a limb ({}){left_out}", sk.regions.join(", "));
        }
        let place = &data.arm(&arm)?.place;
        let mut worst: Option<Worst> = None;
        let mut per = Table::new();
        for (g, (region, joint)) in sk.regions.iter().zip(&joints).enumerate() {
            let b = data.bones(&arm, joint, run.rows)?;
            let rest = Axis::between(b.rest(0).w_axis.truncate(), b.rest(1).w_axis.truncate());
            let axes: Vec<Axis> = run.rows.iter().enumerate().map(|(k, &r)| {
                let inv = place[r].inverse(); // the skin is in the armature's space
                Axis::between(inv.transform_point3(b.head(k, 0)), inv.transform_point3(b.head(k, 1)))
            }).collect();
            for (o, object) in sk.objects.iter().enumerate() {
                let own: Vec<[u32; 3]> = sk.triangles.iter()
                    .filter(|t| sk.object[t[0] as usize] == o as u32 && t.iter().any(|&v| sk.region[v as usize] == g as i32)).copied().collect();
                if own.is_empty() {
                    continue;
                }
                let mut used: Vec<u32> = own.iter().flatten().copied().collect();
                used.sort_unstable();
                used.dedup();
                let tris: Vec<[u32; 3]> =
                    own.iter().map(|t| t.map(|v| used.binary_search(&v).expect("one of its own") as u32)).collect();
                let at_rest = cut(&sk.rest, &used, &tris, rest, &at, &mut Vec::new());
                if at_rest.iter().all(|c| c.1 < MIN_CUT) {
                    continue;
                }
                let ratios: Vec<[f64; SLICES]> = run.rows.par_iter().zip(&axes).map_init(Vec::new, |rel, (&r, x)| {
                    let c = cut(sk.posed(r), &used, &tris, *x, &at, rel);
                    std::array::from_fn(|k| if at_rest[k].1 >= MIN_CUT { c[k].0 / at_rest[k].0 } else { f64::NAN })
                }).collect();
                let (mut low, mut high, mut most) = (f64::INFINITY, f64::NEG_INFINITY, (-1.0, 0, 0));
                for (f, row) in ratios.iter().enumerate() {
                    for (k, &r) in row.iter().enumerate().filter(|(_, r)| !r.is_nan()) {
                        (low, high) = (low.min(r), high.max(r));
                        if (r - 1.0).abs() > most.0 {
                            most = ((r - 1.0).abs(), f, k);
                        }
                    }
                }
                let (change, f, k) = most;
                if change < 0.0 {
                    continue;
                }
                let (loss, swell) = (mk_base::np::py_round((1.0 - low).max(0.0), 4), mk_base::np::py_round((high - 1.0).max(0.0), 4));
                let before = per.get(region).map(|e: &Value| e["loss"].as_f64().unwrap_or(0.0).max(e["swell"].as_f64().unwrap_or(0.0)));
                if before.is_none_or(|b| loss.max(swell) > b) {
                    per.insert(region.clone(), json!({
                        "loss": loss, "swell": swell, "at_frame": run.frames[f], "at": round(at[k], 2), "object": object,
                    }));
                }
                if worst.as_ref().is_none_or(|w| change > w.change) {
                    worst = Some(Worst {
                        change, ratio: ratios[f][k], frame: f, slice: k, region: region.clone(), object: object.clone(), tris: own, axis: axes[f],
                    });
                }
            }
        }
        let Some(w) = worst else {
            bail!("skin_collapse: no cut of {} crosses {} cm of mesh{left_out}", sk.regions.join(", "), MIN_CUT * 100.0);
        };
        // The bone most of the vertices round the worst cut follow.
        let posed = sk.posed(run.rows[w.frame]);
        let height = |v: u32| (DVec3::from_array(posed[v as usize].map(f64::from)) - w.axis.a).dot(w.axis.u) - at[w.slice] * w.axis.length;
        let mut round_it: Vec<u32> = w.tris.iter().filter(|t| {
            let z = t.map(height);
            z.iter().any(|z| *z < 0.0) && z.iter().any(|z| *z >= 0.0)
        }).flatten().copied().collect();
        round_it.sort_unstable();
        round_it.dedup();
        let mut votes = vec![0usize; sk.bones.len()];
        round_it.iter().filter_map(|&v| usize::try_from(sk.bone[v as usize]).ok()).for_each(|b| votes[b] += 1);
        let bone = votes.iter().enumerate().max_by_key(|(i, n)| (**n, std::cmp::Reverse(*i))).filter(|(_, n)| **n > 0).map(|(i, _)| &sk.bones[i]);
        let mut d = Table::new();
        d.insert("at_frame".into(), json!(run.frames[w.frame]));
        d.insert("kind".into(), json!(if w.ratio > 1.0 { "swell" } else { "collapse" }));
        d.insert("region".into(), json!(w.region));
        d.insert("object".into(), json!(w.object));
        d.insert("bone".into(), json!(bone));
        d.insert("at".into(), round(at[w.slice], 2));
        d.insert("regions".into(), Value::Object(per));
        d.insert("frames".into(), json!(run.frames.len()));
        d.insert("seconds".into(), round(start.elapsed().as_secs_f64(), 2));
        if !skipped.is_empty() {
            d.insert("skipped".into(), Value::Object(skipped));
        }
        Ok((w.change, d))
    }))
}
