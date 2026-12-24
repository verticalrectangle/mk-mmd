//! The camera's metrics: `framing` (every output's own camera), `occlusion` and `camera_inside` (rays).

use std::collections::HashSet;

use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::pyjson::Repr;
use mk_scene::ObjectId;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, argmax, count, counted, list, number, round};
use super::need::{Cameras, Need};
use super::rays::Row;
use super::space::{Space, numbers};
use super::{Compute, Run};

/// Whether a word is an expression, not a bone's name.
fn is_expr(s: &str) -> bool {
    s.contains(|c| "()[]+-*/".contains(c))
}

/// Where a point falls in the picture of `size` on frame `k`: 0..1 from the bottom left, and its depth; and how near the
/// edge of what the lens shows it is there, a share of the picture.
pub fn seen(cams: &Cameras, k: usize, p: DVec3, size: [f64; 2]) -> Result<(DVec3, f64)> {
    let Some((cam, row)) = cams.at(k) else { bail!("framing: the scene has no active camera") };
    if cam.kind == "ORTHO" {
        bail!("camera {} is neither a perspective camera nor a fisheye: no place in its picture for a point", cam.name.repr());
    }
    let at = cam.view(row, p, size, 1.0)?;
    let margin = match cam.lens_of(row, size)? {
        Some(l) => l.margin(at.truncate()),
        None => at.x.min(1.0 - at.x).min(at.y).min(1.0 - at.y),
    };
    Ok((at, margin))
}

pub fn framing<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    let mut points = list(args, "points");
    if points.is_empty() {
        points = vec!["head".into(), "neck".into()];
    }
    let (exprs, bones): (Vec<String>, Vec<String>) = points.into_iter().partition(|p| is_expr(p));
    let exprs: Vec<(String, usize)> = exprs.into_iter().map(|e| (e.clone(), need.expr(&e))).collect();
    if !bones.is_empty() {
        need.bones(&arm, &bones);
    }
    need.camera = true;
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let wanted = list(args, "outputs");
        let mut sizes: Vec<(String, [f64; 2])> = match ctx.project.filter(|p| !p.outputs.is_empty()) {
            Some(p) => {
                let own = p.outputs.iter().filter(|o| wanted.is_empty() || wanted.contains(&o.name));
                own.map(|o| (o.name.clone(), o.size.map(|v| v as f64))).collect()
            }
            None => vec![("scene".into(), data.picture())],
        };
        if sizes.is_empty() {
            bail!("framing: no outputs match {}", args.get("outputs").repr());
        }
        sizes.dedup_by(|a, b| a.0 == b.0);
        let safe = number(args, "safe", 0.05)?;
        let n = run.frames.len();
        let mut points: Vec<Vec<DVec3>> = vec![vec![]; n];
        let mut labels: Vec<String> = Vec::new();
        if !bones.is_empty() {
            let b = data.bones(&arm, &bones, run.rows)?;
            points.iter_mut().enumerate().for_each(|(k, p)| p.extend((0..b.len()).map(|j| b.head(k, j))));
            labels.extend((0..b.len()).map(|j| b.name(j).to_owned()));
        }
        for (text, i) in &exprs {
            let v = data.expr(*i)?;
            for (p, &r) in points.iter_mut().zip(run.rows) {
                p.extend(triples(&v[r], text)?);
            }
            let many = run.rows.first().map_or(0, |&r| v[r].len() / 3);
            labels.extend(std::iter::repeat_n(text.clone(), many));
        }
        let (mut worst, mut at) = (f64::INFINITY, Value::Null);
        let mut detail = Table::new();
        for (name, size) in sizes {
            let cams = data.cameras(Some(&name), run.rows);
            let margins: Vec<(f64, usize)> = (0..n).into_par_iter().map(|k| {
                let mut least = (f64::INFINITY, 0);
                for (j, &p) in points[k].iter().enumerate() {
                    let (at, m) = seen(&cams, k, p, size)?;
                    let m = if at.z > 0.0 { m - safe } else { -1.0 };
                    if m < least.0 {
                        least = (m, j);
                    }
                }
                Ok(least)
            }).collect::<Result<_>>()?;
            let k = argmax(margins.iter().map(|m| -m.0));
            let outside: Vec<i64> = margins.iter().zip(run.frames).filter(|(m, _)| m.0 < 0.0).map(|(_, &f)| f).collect();
            detail.insert(name, json!({
                "min_margin": round(margins[k].0, 4), "at_frame": run.frames[k], "point": labels[margins[k].1],
                "camera": cams.name(k), "frames_outside": outside.len(), "first_outside": &outside[..outside.len().min(10)],
            }));
            if margins[k].0 < worst {
                (worst, at) = (margins[k].0, json!(run.frames[k]));
            }
        }
        detail.insert("at_frame".into(), at);
        Ok((worst, detail))
    }))
}

/// Numbers as points.
pub fn triples<'v>(v: &'v [f64], what: &str) -> Result<impl Iterator<Item = DVec3> + 'v> {
    if v.len() % 3 != 0 {
        bail!("{what}: its value is no point or list of points");
    }
    Ok(v.chunks_exact(3).map(DVec3::from_slice))
}

/// The rays of a check, a row a frame.
fn rays(run: &mut Run, points: &[Vec<DVec3>], ignore: HashSet<String>) -> Result<Vec<Row>> {
    let Some(sc) = run.scene.as_deref_mut() else { bail!("no scene to cast rays in") };
    run.rays.rows(sc, run.frames, points, &ignore)
}

pub fn occlusion<'a>(args: &'a Table, ctx: &'a Context<'a>, _: &mut Need) -> Result<Compute<'a>> {
    let (arm, _) = ctx.cast(args)?;
    Ok(Box::new(move |run: &mut Run| {
        let mut exprs = list(args, "points");
        if exprs.is_empty() {
            exprs = if arm.is_empty() {
                vec!["bone(\"head\").head".into(), "bone(\"upper_body\").head".into()]
            } else {
                vec![format!("bone(\"head\", {}).head", arm.repr()), format!("bone(\"upper_body2\", {}).head", arm.repr())]
            };
        }
        let at: Vec<f64> = run.frames.iter().map(|&f| f as f64).collect();
        let mut points: Vec<Vec<DVec3>> = vec![vec![]; at.len()];
        let mut ignore: HashSet<String> = list(args, "ignore").into_iter().collect();
        {
            let sc = run.scene.as_deref_mut().ok_or_else(|| anyhow!("no scene to cast rays in"))?;
            let mut space = Space::new(sc, &at, Some(&arm), ctx.project)?;
            exprs.iter().for_each(|e| space.want(sc, e));
            for e in &exprs {
                let mut n = Vec::new();
                for (p, v) in points.iter_mut().zip(space.values(sc, e)?) {
                    n.clear();
                    numbers(&v, &mut n)?;
                    p.extend(triples(&n, e)?);
                }
            }
            let models = if args.contains_key("ignore_models") { list(args, "ignore_models") } else { vec![arm.clone()] };
            for m in models {
                let a: ObjectId = mk_ctx::colliders::find_armature(sc, &m)?;
                ignore.extend(mk_ctx::rig::model_meshes(sc, a).into_iter().map(|o| sc[o].name.clone()));
            }
        }
        let rows = rays(run, &points, ignore)?;
        let share: Vec<f64> = rows.iter().map(|r| r.blocked as f64 / r.points.max(1) as f64).collect();
        let k = argmax(share.iter().copied());
        let mut by = Vec::new();
        for (n, c) in rows.iter().flat_map(|r| &r.by) {
            count(&mut by, n, *c);
        }
        let mut detail = Table::new();
        detail.insert("at_frame".into(), json!(run.frames[k]));
        detail.insert("frames_blocked".into(), json!(share.iter().filter(|s| **s > 0.0).count()));
        detail.insert("blockers".into(), counted(by, 5));
        Ok((share[k], detail))
    }))
}

pub fn camera_inside<'a>(args: &'a Table, _: &'a Context<'a>, _: &mut Need) -> Result<Compute<'a>> {
    Ok(Box::new(move |run: &mut Run| {
        let points = vec![vec![]; run.frames.len()];
        let rows = rays(run, &points, list(args, "ignore").into_iter().collect())?;
        let bad: Vec<(i64, &String)> = run.frames.iter().zip(&rows).filter_map(|(&f, r)| Some((f, r.inside.as_ref()?))).collect();
        let mut inside: Vec<&String> = bad.iter().map(|b| b.1).collect();
        inside.sort_unstable();
        inside.dedup();
        let mut detail = Table::new();
        detail.insert("at_frame".into(), json!(bad.first().map(|b| b.0)));
        detail.insert("frames".into(), json!(bad.iter().take(20).map(|b| b.0).collect::<Vec<_>>()));
        detail.insert("inside".into(), json!(inside));
        Ok((bad.len() as f64, detail))
    }))
}
