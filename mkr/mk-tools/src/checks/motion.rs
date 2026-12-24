//! Metrics on sampled motion: `jitter`, `contact`, `penetration`, `foot_slide`, `ground`, `stillness`.

use std::collections::BTreeSet;

use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec2, DVec3};
use mk_base::np::{gradient, median, percentile};
use mk_base::pyjson::Repr;
use mk_base::families::{FAMILIES, HAIR_FAMILIES};
use mkr_solve::geom::{self, Chain, Chains, Rig, Shapes};
use mkr_solve::strands_setup::resolve_params;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, RigFile, Table, argmax, count, counted, list, number, peaks, round, text, words};
use super::need::{MeshAsk, Need, Region, posed_shapes, rest_shapes};
use super::{Compute, Run};

/// Median speed (mm a frame) below which a chain counts as still for the jitter ratio.
const STATIC_MM: f64 = 0.01;

// ------------------------------------------------------------------------------------------------ jitter
pub fn jitter<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let mut families = list(args, "family");
    if families.is_empty() {
        families = list(args, "families");
    }
    let bones = list(args, "bones");
    if families.is_empty() && bones.is_empty() {
        bail!("jitter: give family or bones");
    }
    let bad: Vec<&String> = families.iter().filter(|f| !FAMILIES.contains(&f.as_str())).collect();
    if !bad.is_empty() {
        bail!("jitter: unknown families {} (have {})", bad.repr(), FAMILIES[..].repr());
    }
    if !families.is_empty() {
        need.families(&arm, &families);
    }
    let reference = text(args, "ref").unwrap_or("head");
    need.bones(&arm, bones.iter().map(String::as_str).chain([reference]));
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let mut names = data.family(&arm, &families)?;
        let own = data.bones(&arm, &bones, run.rows)?;
        names.extend((0..own.len()).map(|j| own.name(j).to_owned()));
        let mut seen = BTreeSet::new();
        names.retain(|n| seen.insert(n.clone()));
        if names.is_empty() {
            bail!("jitter: no bones in families {}", families.repr());
        }
        let n = run.frames.len();
        if n < 4 {
            bail!("jitter: needs at least 4 frames");
        }
        let b = data.bones(&arm, &names, run.rows)?;
        let head = data.bones(&arm, &[reference], run.rows)?;
        // A chain's end is its last bone's tail.
        let reach: Vec<Option<f64>> =
            (0..b.len()).map(|j| (!b.children(j).iter().any(|c| seen.contains(c))).then(|| b.length(j))).collect();
        let w = b.len();
        let p: Vec<DVec3> = (0..n).into_par_iter().flat_map_iter(|k| {
            let inv = head.at(k, 0).inverse();
            let (b, reach) = (&b, &reach);
            (0..w).map(move |j| {
                let m = b.at(k, j);
                let at = reach[j].map_or(m.w_axis.truncate(), |l| m.transform_point3(DVec3::new(0.0, l, 0.0)));
                inv.transform_point3(at) * 1000.0
            })
        }).collect();
        let at = |k: usize, j: usize| p[k * w + j];
        let jerk: Vec<f64> = (2..n).flat_map(|k| (0..w).map(move |j| (k, j))).map(|(k, j)| (at(k, j) - 2.0 * at(k - 1, j) + at(k - 2, j)).length()).collect();
        let speed: Vec<f64> = (1..n).flat_map(|k| (0..w).map(move |j| (k, j))).map(|(k, j)| (at(k, j) - at(k - 1, j)).length()).collect();
        let (jm, sm) = (median(&jerk), median(&speed));
        let fps = ctx.project.map_or(30.0, |p| p.fps) as usize;
        let seconds: Vec<Value> = jerk.chunks(fps.max(1) * w).map(|c| round(percentile(c, 99.0), 1)).collect();
        let frame_max: Vec<f64> = jerk.chunks_exact(w).map(|r| r.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect();
        let bone95: Vec<f64> = (0..w).map(|j| percentile(&jerk.iter().skip(j).step_by(w).copied().collect::<Vec<_>>(), 95.0)).collect();
        let mut order: Vec<usize> = (0..w).collect();
        order.sort_by(|&a, &b| bone95[b].total_cmp(&bone95[a]));
        let inner = &run.frames[1..n - 1];
        let top = argmax(frame_max.iter().copied());
        let mut d = Table::new();
        d.insert("bones".into(), json!(w));
        d.insert("jerk_median_mm".into(), round(jm, 4));
        d.insert("speed_median_mm".into(), round(sm, 4));
        d.insert("jerk_p95_mm".into(), round(percentile(&jerk, 95.0), 2));
        d.insert("jerk_max_mm".into(), round(frame_max[top], 1));
        d.insert("at_frame".into(), json!(inner[top]));
        d.insert("peak_frames".into(), peaks(&frame_max, inner));
        d.insert("worst_bones".into(), json!(order.iter().take(3).map(|&j| &names[j]).collect::<Vec<_>>()));
        d.insert("jerk_p99_per_second_mm".into(), json!(seconds));
        if sm < STATIC_MM {
            d.insert("static".into(), json!(format!(
                "median speed {sm:.4} mm/frame: the chain is essentially still and the ratio sits at Blender's float32 noise; \
                 judge it by jerk_p95_mm / peak_frames instead"
            )));
        }
        Ok((jm / sm.max(1e-6), d))
    }))
}

// ------------------------------------------------------------------------------------------------ contact
fn unit(args: &Table) -> Result<(&str, f64)> {
    let u = text(args, "unit").unwrap_or("mm");
    match u {
        "m" => Ok((u, 1.0)),
        "cm" => Ok((u, 100.0)),
        "mm" => Ok((u, 1000.0)),
        _ => bail!("contact: unit must be one of {}", ["m", "cm", "mm"][..].repr()),
    }
}

pub fn contact<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let mut side = |key: &'static str| -> Result<Option<(&'a str, Option<usize>)>> {
        let Some(v) = args.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
        let e = v.as_str().ok_or_else(|| anyhow!("contact: {key} = {}: an expression or track:NAME.channel", v.repr()))?;
        Ok(Some((e, (!e.starts_with("track:")).then(|| need.expr(e)))))
    };
    let a = side("a")?.ok_or_else(|| anyhow!("contact: give a"))?;
    let b = side("b")?.ok_or_else(|| anyhow!("contact: give b"))?;
    let when = side("when")?;
    let (name, scale) = unit(args)?;
    Ok(Box::new(move |run: &mut Run| {
        let read = |(e, i): (&str, Option<usize>)| -> Result<Vec<Vec<f64>>> {
            match i {
                None => ctx.track(e, run.frames),
                Some(i) => {
                    let v = run.data().expr(i)?;
                    Ok(run.rows.iter().map(|&r| v[r].clone()).collect())
                }
            }
        };
        let (pa, pb) = (read(a)?, read(b)?);
        let mask = when.map(read).transpose()?;
        let axis = text(args, "component").map(|c| "xyz".find(c).ok_or_else(|| anyhow!("contact: component {}: x, y or z", c.repr()))).transpose()?;
        let (mut v, mut f) = (Vec::new(), Vec::new());
        for k in 0..run.frames.len() {
            if mask.as_ref().is_some_and(|m| !(m[k].first().copied().unwrap_or(0.0) > 0.5)) {
                continue;
            }
            let (x, y) = (&pa[k], &pb[k]);
            if x.len() != y.len() && y.len() != 1 && x.len() != 1 {
                bail!("contact: a has {} numbers, b {}", x.len(), y.len());
            }
            let n = x.len().max(y.len());
            let d: Vec<f64> = (0..n).map(|i| x[i.min(x.len() - 1)] - y[i.min(y.len() - 1)]).collect();
            if d.iter().any(|d| d.is_nan()) {
                continue;
            }
            let one = match axis {
                Some(i) => *d.get(i).ok_or_else(|| anyhow!("contact: the points have no component {i}"))?,
                None => d.iter().map(|d| d * d).sum::<f64>().sqrt(),
            };
            v.push(one * scale);
            f.push(run.frames[k]);
        }
        if v.is_empty() {
            bail!("contact: no frames where `when` holds and both points exist");
        }
        let far: Vec<f64> = v.iter().map(|x| x.abs()).collect();
        let k = argmax(far.iter().copied());
        let mut d = Table::new();
        d.insert("frames".into(), json!(v.len()));
        d.insert("median".into(), round(median(&v), 3));
        d.insert("p95".into(), round(percentile(&far, 95.0), 3));
        d.insert("max".into(), round(far[k], 3));
        d.insert("at_frame".into(), json!(f[k]));
        d.insert("worst_frames".into(), peaks(&far, &f));
        d.insert("unit".into(), json!(name));
        Ok((far[k], d))
    }))
}

// ------------------------------------------------------------------------------------------------ penetration
fn hair_and(more: &[&str]) -> Vec<String> {
    let mut f: Vec<String> = HAIR_FAMILIES.iter().chain(more).map(|s| s.to_string()).collect();
    f.sort();
    f
}

/// The bones whose own collision bodies are left out, as the solver leaves them: those of the chains measured and of every
/// chain the member's `[sim.<cast>]` simulates, whose bodies move with the strands instead of standing in their way.
fn skipped_bones(rig: &Rig, families: &[String], sim: Option<&Table>) -> BTreeSet<String> {
    let simmed = sim.map_or(vec![], |s| {
        let own = list(s, "families");
        if own.is_empty() { hair_and(&["ears", "tail"]) } else { own }
    });
    let of = |c: &&Chain| families.contains(&c.family) || simmed.contains(&c.family);
    rig.chains.iter().filter(of).flat_map(|c| c.bones.iter().cloned()).collect()
}

/// A chain's sample points at rest, and each one's bone.
pub fn chain_points(ch: &Chains) -> Vec<(DVec3, usize)> {
    (0..ch.len()).flat_map(|i| {
        let (h, e) = (DVec3::from_array(ch.head[i]), DVec3::from_array(ch.end[i]));
        geom::SAMPLES.map(|f| (h + f * (e - h), i))
    }).collect()
}

/// The rig with its chains cut as the solver takes them.
pub fn chains_of(rig: &RigFile, families: &[String]) -> Result<(Rig, Chains)> {
    let cut = Rig { bodies: rig.rig.bodies.clone(), chains: rig.split_chains(families)?, bones: rig.rig.bones.clone() };
    let ch = Chains::new(&cut, Some(families))?;
    Ok((cut, ch))
}

pub fn penetration<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, rig) = ctx.cast(args)?;
    let Some(rig) = rig else { bail!("penetration: needs the model's rig.json (cast with rig/asset, or rig = path)") };
    let mut families = list(args, "families");
    if families.is_empty() {
        families = hair_and(&["ears"]);
    }
    let sim: Option<Table> = text(args, "cast").and_then(|c| {
        let s = ctx.project?.data.get("sim")?.get(c)?;
        mk_base::pyjson::from_toml(s).as_object().cloned()
    }).filter(|s| !s.is_empty());
    let skip = skipped_bones(&rig.rig, &families, sim.as_ref());
    let (rig, chains) = chains_of(&rig, &families)?;
    if chains.is_empty() {
        bail!("penetration: no chains in families {}", families.repr());
    }
    need.bones(&arm, &chains.bones);
    let model_bodies = args.get("model_bodies").and_then(Value::as_bool).unwrap_or(true);
    let skip_ref: BTreeSet<&str> = skip.iter().map(String::as_str).collect();
    let mut shapes = Shapes::default();
    if model_bodies {
        shapes.add_model(&rig.bodies, &arm, &skip_ref);
        need.bones(&arm, shapes.sources.iter().map(|s| s.2.as_str()));
    }
    let idx = need.colliders(&ctx.colliders(args.get("colliders"))?, &arm);
    let user = sim.as_ref().and_then(|s| s.get("params")).cloned().unwrap_or_else(|| json!({}));
    let user = serde_json::from_value(user)?;
    // The radii: given, else what the solver used.
    let given = args.get("radius").and_then(Value::as_object).filter(|r| !r.is_empty());
    let mut radius = Vec::with_capacity(chains.len());
    for (f, r) in chains.family.iter().zip(&chains.radius) {
        let (scale, max) = match given {
            Some(g) => {
                let one = if g.values().any(Value::is_object) { g.get(f).and_then(Value::as_object) } else { Some(g) };
                let empty = Table::new();
                let one = one.unwrap_or(&empty);
                (number(one, "scale", 1.0)?, number(one, "max", f64::INFINITY)?)
            }
            None => {
                let p = resolve_params(f, &user)?;
                (p.radius, p.radius_max)
            }
        };
        radius.push((r * scale).min(max));
    }
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let mut shapes = shapes;
        for it in data.colliders(&idx)? {
            shapes.add_item(it);
        }
        shapes.finish();
        let labels: Vec<String> = shapes.labels.iter().map(|l| match l.model {
            Some(m) => format!("body:{}", rig.bodies[m].bone.as_deref().unwrap_or("")),
            None => l.tag.clone(),
        }).collect();
        let riders = data.riders(&shapes.sources, run.rows)?;
        let masks = args.get("use_masks").is_some_and(crate::common::truthy);
        let free = vec![number(args, "anchor_free", geom::ANCHOR_FREE)?; chains.len()];
        let on = geom::enables(&chains, &shapes, &rest_shapes(&shapes, &riders), &rig.bodies, &radius, masks, &free);
        let points = chain_points(&chains);
        let b = data.bones(&arm, &chains.bones, run.rows)?;
        let back: Vec<_> = (0..b.len()).map(|j| b.rest(j).inverse()).collect();
        let k = shapes.items.len();
        let deepest: Vec<(f64, usize, Option<usize>)> = (0..run.frames.len()).into_par_iter().map(|f| {
            let world = posed_shapes(&shapes, &riders, f, run.rows[f]);
            let posed: Vec<_> = (0..b.len()).map(|j| *b.at(f, j) * back[j]).collect();
            let mut best = (f64::NEG_INFINITY, 0, None);
            for &(p, own) in &points {
                let x = posed[own].transform_point3(p);
                let mut deep = (f64::NEG_INFINITY, None);
                for (s, shape) in world.iter().enumerate() {
                    let d = if on[own * k + s] { shape.depth(x.to_array(), radius[own]).0 } else { -1.0 };
                    if d > deep.0 {
                        deep = (d, Some(s));
                    }
                }
                if let Some(z) = shapes.floor {
                    let d = z + radius[own] - x.z;
                    if d > deep.0 {
                        deep = (d, Some(k));
                    }
                }
                if deep.0 > best.0 {
                    best = (deep.0, own, deep.1);
                }
            }
            best
        }).collect();
        let name = |s: Option<usize>| s.map(|s| labels.get(s).map_or("floor", String::as_str));
        let mut deep = Vec::new();
        for (d, _, s) in &deepest {
            if *d > 0.002 {
                count(&mut deep, name(*s).unwrap_or("None"), 1);
            }
        }
        let at = argmax(deepest.iter().map(|d| d.0));
        let mm: Vec<f64> = deepest.iter().map(|d| (d.0 * 1000.0).max(0.0)).collect();
        let mut d = Table::new();
        d.insert("at_frame".into(), json!(run.frames[at]));
        d.insert("bone".into(), json!(chains.bones[deepest[at].1]));
        d.insert("into".into(), json!(name(deepest[at].2)));
        d.insert("p95_mm".into(), round(percentile(&mm, 95.0), 3));
        d.insert("frames_over_2mm_by_shape".into(), counted(deep, 5));
        d.insert("points".into(), json!(points.len()));
        d.insert("shapes".into(), json!(labels.len()));
        Ok((mm[at], d))
    }))
}

// ------------------------------------------------------------------------------------------------ foot slide
pub fn foot_slide<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let mut points = list(args, "points");
    if points.is_empty() {
        points = ["ankle.L", "ankle.R", "?toe.L", "?toe.R"].map(str::to_owned).to_vec();
    }
    // An ankle's foot also stands on its ball.
    let ball = |p: &str| p.trim_start_matches('?').strip_prefix("ankle.").filter(|s| s.len() == 1).map(|s| format!("?toe.{s}"));
    need.bones(&arm, points.iter().cloned().chain(points.iter().filter_map(|p| ball(p))));
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let (floor, tol) = (number(args, "floor", 0.0)?, number(args, "tolerance", 0.015)?);
        let n = run.frames.len();
        let mut d = Table::new();
        let (mut worst, mut at) = (0.0, Value::Null);
        let mut done = BTreeSet::new();
        for p in &points {
            let b = data.bones(&arm, &[p], run.rows)?;
            if b.len() == 0 || n == 0 {
                continue;
            }
            let name = b.name(0);
            if !done.insert(name.to_owned()) {
                continue;
            }
            let a0 = *b.place(0);
            let rest = b.rest(0);
            let up_at_rest = |m: &glam::DMat4| a0.transform_point3(m.w_axis.truncate()).z - floor;
            // Each point of the foot that may be down: its places and how far over its rest height each is.
            let mut marks: Vec<Vec<(DVec3, f64)>> = Vec::new();
            let mut base = up_at_rest(rest);
            match ball(p) {
                None => marks.push((0..n).map(|k| (b.head(k, 0), b.head(k, 0).z - floor)).collect()),
                Some(toe) => {
                    // The sole under the ankle at rest, carried by the ankle.
                    base = 0.0;
                    let mut sole = a0.transform_point3(rest.w_axis.truncate());
                    sole.z = floor;
                    let own = rest.inverse().transform_point3(a0.inverse().transform_point3(sole));
                    marks.push((0..n).map(|k| {
                        let x = b.at(k, 0).transform_point3(own);
                        (x, x.z - floor)
                    }).collect());
                    let t = data.bones(&arm, &[toe], run.rows)?;
                    if t.len() > 0 {
                        let up = up_at_rest(t.rest(0));
                        marks.push((0..n).map(|k| (t.head(k, 0), t.head(k, 0).z - floor - up)).collect());
                    }
                }
            }
            let low: Vec<usize> = (0..n).map(|k| argmax(marks.iter().map(|m| -m[k].1))).collect();
            let z: Vec<f64> = (0..n).map(|k| marks[low[k]][k].1).collect();
            let mut vz = vec![0.0; n];
            let mut s = 0;
            while s < n {
                let mut e = s + 1;
                while e < n && run.frames[e] == run.frames[e - 1] + 1 {
                    e += 1;
                }
                if e - s > 1 {
                    vz[s..e].iter_mut().zip(gradient(&z[s..e], 1.0)).for_each(|(o, v)| *o = v.abs() * 1000.0);
                }
                s = e;
            }
            let planted: Vec<bool> = (0..n).map(|k| z[k] < base + tol && vz[k] < 2.0).collect();
            let step = |m: usize, k: usize| {
                let (a, b): (DVec2, DVec2) = (marks[m][k - 1].0.truncate(), marks[m][k].0.truncate());
                (b - a).length() * 1000.0
            };
            // Heel to ball: either may be the one that stays.
            let slide: Vec<f64> = (1..n).map(|k| {
                if !(planted[k] && planted[k - 1] && run.frames[k] == run.frames[k - 1] + 1) {
                    return f64::NAN;
                }
                if low[k] == low[k - 1] { step(low[k], k) } else { (0..marks.len()).map(|m| step(m, k)).fold(f64::INFINITY, f64::min) }
            }).collect();
            let held: Vec<f64> = slide.iter().copied().filter(|v| !v.is_nan()).collect();
            if held.len() < 3 {
                d.insert(name.into(), json!({"planted_frames": held.len()}));
                continue;
            }
            let p95 = percentile(&held, 95.0);
            let shown: Vec<f64> = slide.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
            if p95 >= worst {
                (worst, at) = (p95, json!(run.frames[1..][argmax(shown.iter().copied())]));
            }
            d.insert(name.into(), json!({
                "planted_frames": held.len(), "p95_mm_per_frame": round(p95, 3),
                "max_mm_per_frame": round(held.iter().copied().fold(0.0, f64::max), 3), "worst_frames": peaks(&shown, &run.frames[1..]),
            }));
        }
        d.insert("at_frame".into(), at);
        Ok((worst, d))
    }))
}

// ------------------------------------------------------------------------------------------------ ground
/// A triangle whose normal is flatter than this (its z part) is a wall, not ground.
const WALL: f64 = 0.2;
/// The ground under a point is the highest surface no more than this (m) above it.
const REACH: f64 = 0.25;

/// The surfaces a foot may stand on, found by their place in plan.
struct Ground {
    tris: Vec<[DVec3; 3]>,
    /// The triangles over each cell of a grid.
    cells: Vec<Vec<u32>>,
    lo: DVec2,
    size: f64,
    n: [usize; 2],
}

impl Ground {
    /// Of a mesh, where it lies under `lo..hi` in plan.
    fn new(v: &[DVec3], t: &[[u32; 3]], lo: DVec2, hi: DVec2) -> Ground {
        let flat = |t: &[u32; 3]| -> Option<[DVec3; 3]> {
            let [a, b, c] = t.map(|i| v[i as usize]);
            let n = (b - a).cross(c - a);
            let l = n.length();
            let (x0, x1) = (a.min(b).min(c), a.max(b).max(c));
            let over = x1.x >= lo.x && x0.x <= hi.x && x1.y >= lo.y && x0.y <= hi.y;
            (over && l > 1e-12 && n.z.abs() > WALL * l.max(1e-12)).then_some([a, b, c])
        };
        let tris: Vec<[DVec3; 3]> = t.iter().filter_map(flat).collect();
        let span = (hi - lo).max(DVec2::splat(1e-6));
        let size = (span.x * span.y / 4096.0).sqrt().max(span.max_element() / 512.0);
        let n = [(span.x / size) as usize + 1, (span.y / size) as usize + 1];
        let mut g = Ground { tris, cells: vec![vec![]; n[0] * n[1]], lo, size, n };
        for i in 0..g.tris.len() {
            let [a, b, c] = g.tris[i];
            let e = DVec2::splat(1e-6);
            let (p, q) = (g.cell(a.min(b).min(c).truncate() - e), g.cell(a.max(b).max(c).truncate() + e));
            for y in p[1]..=q[1] {
                for x in p[0]..=q[0] {
                    g.cells[y * n[0] + x].push(i as u32);
                }
            }
        }
        g
    }

    fn cell(&self, p: DVec2) -> [usize; 2] {
        let c = (p - self.lo) / self.size;
        [(c.x.max(0.0) as usize).min(self.n[0] - 1), (c.y.max(0.0) as usize).min(self.n[1] - 1)]
    }

    /// The height of the ground under a point; minus infinity where there is none.
    fn under(&self, p: DVec3, reach: f64) -> f64 {
        let [x, y] = self.cell(p.truncate());
        let mut out = f64::NEG_INFINITY;
        for &i in &self.cells[y * self.n[0] + x] {
            let [a, b, c] = self.tris[i as usize];
            let (v0, v1, q) = ((b - a).truncate(), (c - a).truncate(), (p - a).truncate());
            let den = v0.perp_dot(v1);
            if den.abs() < 1e-14 {
                continue;
            }
            let (u, w) = (q.perp_dot(v1) / den, v0.perp_dot(q) / den);
            let z = a.z + u * (b.z - a.z) + w * (c.z - a.z);
            if u >= -1e-9 && w >= -1e-9 && u + w <= 1.0 + 1e-9 && z <= p.z + reach && z > out {
                out = z;
            }
        }
        out
    }
}

pub fn ground<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let on = words(args.get("ground"));
    if on.is_empty() {
        bail!("ground: give `ground`, the set or prop the feet stand on (its root's name, or a list)");
    }
    let foot = |s: &str| Region { name: format!("foot.{s}"), bones: vec![format!("ankle.{s}")], stop: vec![] };
    need.bones(&arm, ["ankle.L", "ankle.R"]);
    let skin = need.skin(&arm, vec![foot("L"), foot("R")]);
    let mesh = need.mesh(MeshAsk { objects: vec![], props: on, exclude: vec![], frame: None });
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let (m, sk) = (data.mesh(mesh)?, data.skin(skin)?);
        let own: Vec<usize> = (0..sk.region.len()).filter(|&v| sk.region[v] >= 0).collect();
        if own.is_empty() {
            bail!("ground: no skin on the ankle and toe bones (a model without feet?)");
        }
        let reach = number(args, "reach", REACH)?;
        let place = &data.arm(&arm)?.place;
        let world: Vec<Vec<DVec3>> = run.rows.par_iter().map(|&r| {
            let posed = sk.posed(r);
            own.iter().map(|&v| place[r].transform_point3(DVec3::from_array(posed[v].map(f64::from)))).collect()
        }).collect();
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for p in world.iter().flatten().filter(|p| p.is_finite()) {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let g = Ground::new(&m.vertices, &m.triangles, lo.truncate(), hi.truncate());
        let deep: Vec<(f64, usize)> = world.par_iter().map(|p| {
            let mut best = (f64::NEG_INFINITY, 0);
            for (j, p) in p.iter().enumerate().filter(|(_, p)| p.is_finite()) {
                let d = g.under(*p, reach) - p.z;
                if d > best.0 {
                    best = (d, j);
                }
            }
            (if best.0.is_finite() { best.0.max(0.0) } else { 0.0 }, best.1)
        }).collect();
        let mm: Vec<f64> = deep.iter().map(|d| d.0 * 1000.0).collect();
        let k = argmax(mm.iter().copied());
        let mut d = Table::new();
        d.insert("at_frame".into(), json!(run.frames[k]));
        d.insert("foot".into(), json!(sk.regions[sk.region[own[deep[k].1]] as usize]));
        d.insert("p95_mm".into(), round(percentile(&mm, 95.0), 2));
        d.insert("frames_over_10mm".into(), json!(mm.iter().filter(|m| **m > 10.0).count()));
        d.insert("worst_frames".into(), peaks(&mm, run.frames));
        d.insert("ground".into(), json!(m.names));
        d.insert("vertices".into(), json!(own.len()));
        Ok((mm[k], d))
    }))
}

// ------------------------------------------------------------------------------------------------ stillness
/// A matrix's 3x3 part, its columns unit.
pub fn turn(m: &glam::DMat4) -> DMat3 {
    let c = |v: glam::DVec4| v.truncate().normalize_or_zero();
    DMat3::from_cols(c(m.x_axis), c(m.y_axis), c(m.z_axis))
}

pub fn stillness<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let bones: Vec<&str> = text(args, "bone").map_or(vec!["?upper_body2", "upper_body"], |b| vec![b]);
    need.bones(&arm, &bones);
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let mut bone = bones[bones.len() - 1];
        for b in bones.iter().rev() {
            if data.has(&arm, b)? {
                bone = b;
            }
        }
        let bone = bone.trim_start_matches('?');
        let b = data.bones(&arm, &[bone], run.rows)?;
        let r: Vec<DMat3> = (0..run.frames.len()).map(|k| turn(b.at(k, 0))).collect();
        let mut turns = Vec::new();
        for k in 1..r.len() {
            if run.frames[k] == run.frames[k - 1] + 1 {
                let trace: f64 = (0..3).map(|c| r[k - 1].col(c).dot(r[k].col(c))).sum();
                turns.push((run.frames[k], ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()));
            }
        }
        if turns.is_empty() {
            bail!("stillness: needs consecutive frames");
        }
        let under = number(args, "under", 0.05)?;
        let (mut now, mut best, mut start) = (0, 0, 0);
        for (i, t) in turns.iter().enumerate() {
            now = if t.1 < under { now + 1 } else { 0 };
            if now > best {
                (best, start) = (now, i + 1 - now);
            }
        }
        let still = turns.iter().filter(|t| t.1 < under).count();
        let mean = mk_base::np::mean(&turns.iter().map(|t| t.1).collect::<Vec<_>>());
        let mut d = Table::new();
        d.insert("bone".into(), json!(bone));
        d.insert("frames".into(), json!(turns.len()));
        d.insert("mean_deg".into(), round(mean, 3));
        d.insert("longest_frames".into(), json!(best));
        d.insert("at_frame".into(), if best > 0 { json!(turns[start].0) } else { Value::Null });
        Ok((100.0 * still as f64 / turns.len() as f64, d))
    }))
}
