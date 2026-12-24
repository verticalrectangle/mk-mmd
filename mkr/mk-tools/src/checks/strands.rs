//! `strands_over`: hair where it must not be. Chain points of a cast member's families on the baked bones (what renders, as
//! `penetration` measures them), seen from the shot's camera: a point in front of a target, on the frames the member shows.

use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::project::Project;
use mk_base::pyjson::Repr;
use mk_build::maths::frame_of;
use mkr_solve::geom::{Kind, Shape, Shapes};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::camera::seen;
use super::context::{Context, Table, count, counted, list, number, runs, text};
use super::motion::{chain_points, chains_of};
use super::need::{Need, posed_shapes};
use super::{Compute, Run};

/// A face turned further from the camera than 80 degrees shows none (the cosine).
const FACING: f64 = 0.17;

/// The face's region in eye distances from between the eyes: across either way, up to the brow, down to the chin.
#[derive(Clone, Copy)]
struct Face {
    across: f64,
    up: f64,
    down: f64,
}

/// The cut's shot on each frame: of the shots that are not plates, the last that starts at or before it, the first before
/// the first; `None` without shots.
fn cut_shots(p: &Project, frames: &[i64]) -> Vec<Option<String>> {
    let shot = |s: &toml::Table| {
        let plate = s.get("plate").is_some_and(mk_base::table::truthy);
        let from = s.get("from").and_then(|v| v.as_float().or(v.as_integer().map(|i| i as f64))).unwrap_or(0.0);
        (!plate).then(|| Some((frame_of(from, p.fps, p.frame0 as f64), s.get("name")?.as_str()?.to_owned())))?
    };
    let mut starts: Vec<(i64, String)> = p.entries("shot").filter_map(shot).collect();
    starts.sort();
    frames.iter().map(|&f| Some(starts.get(starts.partition_point(|s| s.0 <= f).max(1) - 1)?.1.clone())).collect()
}

/// The frame spans a member renders on (`shows`); `None`: always.
fn shows(p: &Project, member: &toml::Table) -> Result<Option<Vec<[i64; 2]>>> {
    let who = || format!("strands_over: cast {}", member.get("name").repr());
    let Some(v) = member.get("shows") else { return Ok(None) };
    let number = |v: &toml::Value| v.as_float().or(v.as_integer().map(|i| i as f64));
    let spans = v.as_array().filter(|a| !a.is_empty()).ok_or_else(|| anyhow!("{}: shows = {}: a list of [from, to] clip seconds, e.g. shows = [[0.0, 9.5]]", who(), v.repr()))?;
    spans.iter().map(|s| match s.as_array().map(|s| s.iter().map(number).collect::<Vec<_>>()).as_deref() {
        Some(&[Some(a), Some(b)]) if a < b => Ok([a, b].map(|t| frame_of(t, p.fps, p.frame0 as f64))),
        _ => bail!("{}: shows: {} is not [from, to] in clip seconds with from before to", who(), s.repr()),
    }).collect::<Result<Vec<_>>>().map(Some)
}

/// How far (m) a point lies in front of the nearest box beyond it, along the ray from the camera through it.
fn before_boxes(eye: DVec3, x: DVec3, boxes: &[Shape]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for b in boxes {
        let r = DMat3::from_cols_array(&b.m); // the axes as rows: into the box's frame
        let (c, half) = (DVec3::from_array(b.c), DVec3::from_array(b.half));
        let (o, p) = (r * (eye - c), r * (x - c));
        let d = p - o;
        let (t1, t2) = ((-half - o) / d, (half - o) / d);
        let (lo, hi) = (t1.min(t2), t1.max(t2));
        let near = lo.x.max(lo.y).max(lo.z);
        let far = hi.x.min(hi.y).min(hi.z);
        if near.is_finite() && near <= far && near > 1.0 {
            let front = (near - 1.0) * d.length();
            best = Some(best.map_or(front, |b| b.min(front)));
        }
    }
    best
}

/// The face as the camera sees it: the plane through the eyes square to the way the face looks.
struct Plane {
    mid: DVec3,
    across: DVec3,
    up: DVec3,
    ahead: DVec3,
    width: f64,
    view: DVec3,
}

impl Plane {
    /// `None` when the face is turned away from the camera.
    fn new(eye: DVec3, left: DVec3, right: DVec3, head_up: DVec3) -> Option<Plane> {
        let mid = (left + right) / 2.0;
        let (across, width) = ((left - right).normalize(), (left - right).length());
        let up = (head_up - across * head_up.dot(across)).normalize();
        let ahead = across.cross(up);
        let view = (eye - mid).normalize();
        (view.dot(ahead) >= FACING).then_some(Plane { mid, across, up, ahead, width, view })
    }

    /// How far a point over the face's region lies in front of it along the view.
    fn before(&self, x: DVec3, region: Face) -> Option<f64> {
        let p = x - self.mid;
        let t = p.dot(self.ahead) / self.view.dot(self.ahead);
        let q = p - t * self.view;
        let (qx, qz) = (q.dot(self.across) / self.width, q.dot(self.up) / self.width);
        (qx.abs() < region.across && qz < region.up && qz > -region.down).then_some(t)
    }
}

enum Over {
    Face(Face),
    Prop(String, Vec<usize>),
}

/// What a shot's frames came to.
#[derive(Default)]
struct Shot {
    frames: Vec<i64>,
    chains: Vec<(String, usize)>,
    bones: Vec<(String, usize)>,
    max_mm: f64,
    at_frame: i64,
}

pub fn strands_over<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let p = ctx.need("strands_over: needs a project (its cast and shots)")?;
    let (arm, rig) = ctx.cast(args)?;
    let Some(rig) = rig else { bail!("strands_over: needs the model's rig.json (cast with rig/asset, or rig = path)") };
    let families = list(args, "families");
    if families.is_empty() {
        bail!("strands_over: give families");
    }
    let (cut, ch) = chains_of(&rig, &families)?;
    if ch.is_empty() {
        bail!("strands_over: no chains in families {}", families.repr());
    }
    let root: std::collections::HashMap<&str, &str> =
        cut.chains.iter().flat_map(|c| c.bones.iter().map(|b| (b.as_str(), c.bones[0].as_str()))).collect();
    let root: Vec<String> = ch.bones.iter().map(|b| root[b.as_str()].to_owned()).collect();
    need.bones(&arm, &ch.bones);
    need.camera = true;
    let member = ctx.member(args)?;
    let over = match args.get("over") {
        Some(Value::String(s)) if s == "face" => {
            need.bones(&arm, ["head", "eye.L", "eye.R"]);
            let own = args.get("region").and_then(Value::as_object).cloned().unwrap_or_default();
            Over::Face(Face { across: number(&own, "across", 0.75)?, up: number(&own, "up", 0.45)?, down: number(&own, "down", 1.5)? })
        }
        Some(Value::Object(o)) if text(o, "prop").is_some() => {
            let prop = text(o, "prop").unwrap_or_default();
            Over::Prop(prop.to_owned(), need.colliders(&[json!({"type": "prop", "prop": prop})], &arm))
        }
        v => bail!("strands_over: over = {}: \"face\" or {{prop = NAME}}", v.repr()),
    };
    let output = text(args, "output").map(str::to_owned).or(p.outputs.first().map(|o| o.name.clone()));
    let size = output.as_deref().map(|o| p.output(o)).transpose()?.map(|o| o.size.map(|v| v as f64));
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let shots = cut_shots(p, run.frames);
        let want = list(args, "shots");
        let spans = shows(p, member)?;
        let keep: Vec<usize> = (0..run.frames.len()).filter(|&k| {
            let f = run.frames[k];
            spans.as_ref().is_none_or(|s| s.iter().any(|[a, b]| (*a..*b).contains(&f)))
                && (want.is_empty() || shots[k].as_ref().is_some_and(|s| want.contains(s)))
        }).collect();
        if keep.is_empty() {
            let of = if want.is_empty() { String::new() } else { format!("in {}", mk_base::pyjson::sorted(&want)) };
            bail!("strands_over: cast {} shows on none of the frames asked {of}", member.get("name").repr());
        }
        let rows: Vec<usize> = keep.iter().map(|&k| run.rows[k]).collect();
        let margin = number(args, "margin_mm", 5.0)? / 1000.0;
        let points = chain_points(&ch);
        let b = data.bones(&arm, &ch.bones, &rows)?;
        let back: Vec<_> = (0..b.len()).map(|j| b.rest(j).inverse()).collect();
        let cams = data.cameras(output.as_deref(), &rows);
        let size = size.unwrap_or_else(|| data.picture());
        let face = match &over {
            Over::Face(f) => Some((*f, data.bones(&arm, &["head", "eye.L", "eye.R"], &rows)?)),
            Over::Prop(..) => None,
        };
        let mut shapes = Shapes::default();
        if let Over::Prop(prop, idx) = &over {
            data.colliders(idx)?.into_iter().for_each(|it| shapes.add_item(it));
            shapes.finish();
            if !shapes.items.iter().any(|s| s.kind == Kind::Box) {
                bail!("strands_over: prop {} has no collision boxes", prop.repr());
            }
        }
        let riders = data.riders(&shapes.sources, &rows)?;
        // Each frame: how far the furthest point is in front, and the bones of the points that are too far.
        let each: Vec<(f64, Vec<usize>)> = (0..rows.len()).into_par_iter().map(|k| {
            let Some((cam, row)) = cams.at(k) else { bail!("framing: the scene has no active camera") };
            let eye = DVec3::from_array(cam.world[row].translation().to_f64());
            let plane = face.as_ref().map(|(f, h)| {
                (*f, Plane::new(eye, h.head(k, 1), h.head(k, 2), h.at(k, 0).y_axis.truncate()))
            });
            let boxes: Vec<Shape> = posed_shapes(&shapes, &riders, k, rows[k]).into_iter().filter(|s| s.kind == Kind::Box).collect();
            let (mut far, mut own) = (0.0f64, Vec::new());
            for &(x, bone) in &points {
                let x = b.at(k, bone).transform_point3(back[bone].transform_point3(x));
                let front = match &plane {
                    Some((f, Some(p))) => p.before(x, *f),
                    Some((_, None)) => return Ok((0.0, own)),
                    None => before_boxes(eye, x, &boxes),
                };
                let Some(front) = front.filter(|f| *f > margin) else { continue };
                let at = seen(&cams, k, x, size)?.0;
                if at.z > 0.0 && (0.0..=1.0).contains(&at.x) && (0.0..=1.0).contains(&at.y) {
                    far = far.max(front);
                    own.push(bone);
                }
            }
            Ok((far * 1000.0, own))
        }).collect::<Result<_>>()?;
        let mut by_shot: Vec<(String, Shot)> = Vec::new();
        let (mut total, mut worst) = (0usize, (0.0, None));
        for (i, (mm, own)) in each.iter().enumerate().filter(|(_, e)| !e.1.is_empty()) {
            total += 1;
            let f = run.frames[keep[i]];
            let name = shots[keep[i]].clone().unwrap_or_else(|| "None".into());
            let j = by_shot.iter().position(|s| s.0 == name).unwrap_or_else(|| {
                by_shot.push((name, Shot { at_frame: f, ..Shot::default() }));
                by_shot.len() - 1
            });
            let s = &mut by_shot[j].1;
            s.frames.push(f);
            if *mm > s.max_mm {
                (s.max_mm, s.at_frame) = (*mm, f);
            }
            if *mm > worst.0 {
                worst = (*mm, Some(f));
            }
            for (names, counts) in [(&root, &mut s.chains), (&ch.bones, &mut s.bones)] {
                let mut met: Vec<&String> = own.iter().map(|&b| &names[b]).collect();
                met.sort_unstable();
                met.dedup();
                met.into_iter().for_each(|n| count(counts, n, 1));
            }
        }
        let mut lines = Vec::new();
        let mut rows = Table::new();
        for (name, s) in by_shot {
            let (n, frames, mm) = (s.frames.len(), runs(s.frames), py_round(s.max_mm, 1));
            let (chains, bones) = (counted(s.chains, usize::MAX), counted(s.bones, 8));
            let told = |v: &Value| v.as_object().into_iter().flatten().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ");
            lines.push(format!(
                "{name}: {n} frames ({frames}), up to {:.0} mm in front at {}: {} (bones {})", mk_base::np::rint(mm), s.at_frame, told(&chains), told(&bones)
            ));
            rows.insert(name, json!({"frames": frames, "chains": chains, "bones": bones, "max_mm": mm, "at_frame": s.at_frame, "n": n}));
        }
        let mut d = Table::new();
        d.insert("by_shot".into(), Value::Object(rows));
        d.insert("lines".into(), json!(lines));
        d.insert("frames_measured".into(), json!(keep.len()));
        if let Some(f) = worst.1 {
            d.insert("at_frame".into(), json!(f));
        }
        Ok((total as f64, d))
    }))
}
