//! `ribbon_clear`: do the scene's `[[ribbon]]`s keep clear of the cast's bodies (docs/design.md: Ribbons)?
//!
//! The ribbons stage keeps each ribbon's centre line on its root (`mk_ribbon`: x, y, z in the root's frame and the radius
//! that holds the surface at its fattest there, a point after the other) and keys the root's `grow`, `tail` and `thick`.
//! The part a ribbon shows on a frame, as fat as its pulse makes it, is measured against the characters' collision bodies
//! as the scene poses them: exact for a round ribbon, for a flat one as if it were as thick as it is wide.

use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::np::py_round;
use mk_base::pyjson::Repr;
use mk_build::ribbon::visible;
use mk_scene::Val;
use mkr_solve::geom::Shapes;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, list, round};
use super::need::{Need, posed_shapes};
use super::{Compute, Run};
use crate::common::matches;

pub fn ribbon_clear<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let p = ctx.need("ribbon_clear: needs the project (its [[ribbon]] entries)")?;
    let word = |t: &toml::Table| t.get("name").and_then(toml::Value::as_str).map(str::to_owned);
    let have: Vec<String> = match p.data.get("ribbon") {
        Some(toml::Value::Table(t)) => word(t).into_iter().collect(),
        _ => p.entries("ribbon").filter_map(word).collect(),
    };
    let mut patterns = list(args, "ribbons");
    if patterns.is_empty() {
        patterns = have.clone();
    }
    let names: Vec<String> = have.iter().filter(|n| patterns.iter().any(|p| matches(n, p))).cloned().collect();
    if names.is_empty() {
        let have = if have.is_empty() { "none".into() } else { have.repr() };
        bail!("ribbon_clear: no ribbon matches {} (the project's: {have})", patterns.repr());
    }
    let asked = list(args, "cast");
    let members = if asked.is_empty() { p.entries("cast").filter_map(word).collect() } else { asked.clone() };
    let mut shapes = Shapes::default();
    let mut owner: Vec<(String, String)> = Vec::new();
    for c in members {
        let own = Table::from_iter([("cast".to_owned(), json!(c))]);
        let (arm, rig) = ctx.cast(&own)?;
        let Some(rig) = rig.filter(|r| !r.rig.bodies.is_empty()) else {
            if !asked.is_empty() {
                bail!("ribbon_clear: cast member {} has no collision bodies (rig.json)", c.repr());
            }
            continue;
        };
        need.bones(&arm, rig.body_bones());
        shapes.add_model(&rig.rig.bodies, &arm, &Default::default());
        owner.push((arm, c));
    }
    if owner.is_empty() {
        bail!("ribbon_clear: no cast member with collision bodies (rig.json)");
    }
    shapes.finish();
    let reads: Vec<(usize, [usize; 3])> = names.iter().map(|n| {
        need.object(n);
        (need.custom(n, "mk_ribbon"), ["grow", "tail", "thick"].map(|k| need.custom(n, k)))
    }).collect();
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let riders = data.riders(&shapes.sources, run.rows)?;
        let world: Vec<_> = (0..run.frames.len()).into_par_iter().map(|k| posed_shapes(&shapes, &riders, k, run.rows[k])).collect();
        let label = |s: usize| {
            let (_, arm, bone) = &shapes.sources[shapes.items[s].src];
            format!("{}:{bone}", owner.iter().find(|o| o.0 == *arm).map_or(arm, |o| &o.1))
        };
        let (mut best, mut detail, mut per) = (f64::INFINITY, Table::new(), Table::new());
        for (name, (line, state)) in names.iter().zip(&reads) {
            let line: Vec<f64> = match data.custom(*line)?.first() {
                Some(Val::List(v)) => v.iter().filter_map(Val::as_f64).collect(),
                _ => bail!("ribbon_clear: {} keeps no centre line (build the scene again)", name.repr()),
            };
            let points: Vec<(DVec3, f64)> = line.chunks_exact(4).map(|c| (DVec3::from_slice(c), c[3])).collect();
            let mut arc = vec![0.0; points.len()];
            for i in 1..points.len() {
                arc[i] = arc[i - 1] + (points[i].0 - points[i - 1].0).length();
            }
            let length = arc.last().copied().unwrap_or(0.0);
            let state = [data.custom(state[0])?, data.custom(state[1])?, data.custom(state[2])?];
            let at = data.object(name)?;
            // Each frame's nearest: (gap, body, point).
            let near: Vec<Option<(f64, usize, usize)>> = run.rows.par_iter().enumerate().map(|(k, &row)| {
                let [grow, tail, thick] = state.map(|s| s[row].as_f64().unwrap_or(0.0));
                let m = &at[row];
                let scale = m.determinant().abs().cbrt();
                let mut best: Option<(f64, usize, usize)> = None;
                for i in (0..points.len()).filter(|&i| visible(arc[i], length, grow, tail)) {
                    let x = m.transform_point3(points[i].0).to_array();
                    for (s, shape) in world[k].iter().enumerate() {
                        let gap = -shape.depth(x, points[i].1 * thick * scale).0;
                        if best.is_none_or(|b| gap < b.0) {
                            best = Some((gap, s, i));
                        }
                    }
                }
                best
            }).collect();
            let mut least: Option<(f64, usize, usize, i64)> = None;
            for (n, &f) in near.iter().zip(run.frames) {
                if let Some((g, s, i)) = *n
                    && least.is_none_or(|l| g < l.0)
                {
                    least = Some((g, s, i, f));
                }
            }
            let Some((gap, s, i, f)) = least else { continue };
            let (body, along) = (label(s), round(arc[i], 3));
            per.insert(name.clone(), json!({"gap": round(gap, 4), "at_frame": f, "body": body, "at_m": along}));
            if gap < best {
                best = gap;
                detail = Table::from_iter([
                    ("ribbon".to_owned(), json!(name)),
                    ("at_frame".to_owned(), json!(f)),
                    ("body".to_owned(), json!(body)),
                    ("at_m".to_owned(), along),
                ]);
            }
        }
        if detail.is_empty() {
            bail!("ribbon_clear: none of {} shows on the frames checked", names.repr());
        }
        detail.insert("ribbons".into(), Value::Object(per));
        Ok((py_round(best, 4), detail))
    }))
}
