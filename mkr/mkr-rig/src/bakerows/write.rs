//! The writer: a plan's rows computed from frames, into a new bake folder.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;
use std::time::Instant;

use super::ThreadClock;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;

use super::json::J;
use super::byframe::{self, FrameMesh, Make, Made, Row};
use super::clipwalk::{Clip, Searcher};
use super::plan::{unfed, LightKind, Plan, PointAt, ShowsList, Src};
use super::source::Frames;
use super::{affine, gl, gl3, held, ranges};
use crate::clip::walk;
use crate::frame::Frame;
use crate::math::{DMat4, DVec4};
use crate::scene::Scene;

#[cfg(target_endian = "big")]
compile_error!("bake.bin is little-endian float32: written by casting");

/// Frames a task computes at once (its joints are written with one call per armature).
const BLOCK: usize = 32;

/// What [`write`] did.
#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Per family (bakediff's key prefix): how many arrays, written per frame, held once, left out (a `shown` row of
    /// a mesh shown on every frame), copied from the source bake.
    pub families: Vec<Family>,
    /// Arrays copied from the source bake instead of computed, and why (a value the frames cannot feed, the by-frame
    /// geometry another piece makes).
    pub copied: Vec<(String, String)>,
    /// Where the walk's result differs in kind from the source bake's records (a mesh the source baked that never
    /// shows here, a light never shown...).
    pub notes: Vec<String>,
    /// `per_frame` marks written.
    pub marks: usize,
    /// bake.bin's size.
    pub bytes: u64,
    /// Computing every frame's rows (frames in parallel; the joints written as they come).
    pub compute_s: f64,
    /// Of which, summed over the threads: the frame source's time (the truth's copy, the property store; or the
    /// evaluator), the rows' formulas, writing the joints.
    pub frames_cpu_s: f64,
    pub rows_cpu_s: f64,
    pub joints_write_cpu_s: f64,
    /// Laying out and writing the rest of bake.bin, and bake.json.
    pub write_s: f64,
    /// Copying the static files (lit.bin, scene.glb, the LUTs, images).
    pub copy_s: f64,
    /// Making the by-frame meshes in the walk (summed over the threads), and storing them in frame order (the
    /// equal frames' sharing; summed over the threads that stored, waits included); writing lit.bin's by-frame parts.
    pub by_frame_s: f64,
    pub by_frame_store_s: f64,
    pub lit_s: f64,
    /// Frames evaluated (each once), of which live frames outside the bake's clip (for the clip's search alone).
    pub evals: usize,
    pub extra: usize,
    /// The frames' cuts by what each shows (`shown::ShownCuts`): how many were made, and the share of the
    /// evaluator's steps the frames ran.
    pub cuts: Option<(usize, f64)>,
    /// The clip's search riding the walk ([`write_with`]): gathering its keys and the `camera_clip` rows from them
    /// (seconds), and how many of the bake's cameras it keyed.
    pub clip_s: f64,
    pub clip_keyed: usize,
    /// Records left out because they never show (`members_in.json`'s candidates).
    pub dropped: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Family {
    pub name: &'static str,
    pub arrays: usize,
    pub per_frame: usize,
    pub held: usize,
    pub omitted: usize,
    pub copied: usize,
}

/// A segment of a path into bake.json.
#[derive(Debug, Clone)]
enum Seg {
    Key(String),
    /// The list element whose `name` is this.
    Named(String),
    Index(usize),
    /// The list element whose string members are these.
    Where(Vec<(&'static str, String)>),
}

fn key(s: &str) -> Seg {
    Seg::Key(s.to_string())
}

fn nav<'a>(doc: &'a mut J, path: &[Seg]) -> Result<&'a mut J> {
    let mut at = doc;
    for s in path {
        let here = format!("{s:?}");
        at = match s {
            Seg::Key(k) => at.get_mut(k),
            Seg::Named(n) => at.as_arr_mut().and_then(|a| a.iter_mut().find(|e| e.get("name").and_then(J::as_str) == Some(n))),
            Seg::Index(i) => at.as_arr_mut().and_then(|a| a.get_mut(*i)),
            Seg::Where(kv) => at
                .as_arr_mut()
                .and_then(|a| a.iter_mut().find(|e| kv.iter().all(|(k, v)| e.get(k).and_then(J::as_str) == Some(v)))),
        }
        .ok_or_else(|| anyhow!("bake.json: no {here} (path {path:?})"))?;
    }
    Ok(at)
}

/// Where an array's offset goes in bake.json.
#[derive(Debug, Clone)]
enum Patch {
    /// The record's `offset` (and `frames` when it has a count of rows).
    Rec { path: Vec<Seg>, frames: bool },
    /// A member of the record holding the offset alone (`clip_at`, `values`, a lit mesh's `shown`).
    Field { path: Vec<Seg>, field: &'static str },
    /// bake.json's `shown` list: one entry per node with a row.
    NodeShown { node: usize },
}

/// The held-once call a family makes (specs/bake.md "Held once").
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    /// Always a row a frame.
    Never,
    /// `np.allclose(m, m[:1], atol=1e-7)` on the float64 rows (matrices).
    Atol7,
    /// `np.allclose(v, v[:1])` on the float32 rows (lights, sockets, object attributes).
    Float32,
    /// Left out when 1 on every frame (a `shown` row).
    Ones,
}

#[derive(Debug, Clone)]
enum Fill {
    /// From the frames: its column in a frame's scratch row.
    Col(usize),
    /// From the source bake (why).
    Copy(String),
    /// The by-frame geometry of an object of bake.bin.
    Geometry(String),
}

#[derive(Debug, Clone)]
struct Item {
    key: String,
    family: &'static str,
    row: usize,
    order: u64,
    fill: Fill,
    held: Held,
    scope: Option<String>,
    patch: Patch,
    /// The frame whose row stands on frame k (a by-frame mesh's matrix on a hidden frame).
    remap: Option<Vec<usize>>,
}

/// Columns of every computed value in a frame's scratch row, per plan record.
#[derive(Default)]
struct Cols {
    nodes: Vec<(usize, usize, usize)>,
    cameras: Vec<usize>,
    tints: Vec<usize>,
    shows: Vec<usize>,
    lit: Vec<(Vec<usize>, usize, usize, usize)>,
    points: Vec<usize>,
    lights: Vec<usize>,
    lit_cameras: Vec<usize>,
    sockets: Vec<usize>,
    lit_objects: Vec<usize>,
    /// Per by-frame object: where its matrix (16, column-major), hide_render, lit shown and inputs start.
    by_frame: Vec<usize>,
}

struct Ctx<'a> {
    plan: &'a Plan,
    arm: Vec<usize>,
    cam: Vec<usize>,
    focus_arm: Vec<Option<usize>>,
    point_pos: Vec<usize>,
    /// Per node with world-space vertices: `gl(W_0)⁻¹`.
    w0inv: Vec<Option<DMat4>>,
    /// Per armature: its joints' float offset in bake.bin.
    joints_at: Vec<u64>,
    cols: Cols,
    /// Per by-frame curve: its place in `Frame::curves`.
    bf_curve: Vec<usize>,
}

fn pos(list: &[usize], object: usize, what: &str, scene: &Scene) -> Result<usize> {
    list.iter()
        .position(|&o| o == object)
        .ok_or_else(|| anyhow!("frames: '{}' is not among the {what} of the frames' layout", scene.objects[object].name))
}

fn val(s: &Src, fr: &Frame) -> f64 {
    match s {
        Src::Const(x) => *x,
        Src::Slot(i) => fr.slots[*i],
        Src::Unfed(_) => f64::NAN,
    }
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 0.0 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        v
    }
}

/// Every computed value of frame `k` into its scratch row `out`; the joints into `jb` (per armature, frame `kk` of
/// the block).
fn frame_rows(c: &Ctx, fr: &Frame, k: usize, out: &mut [f64], jb: &mut [Vec<f32>], kk: usize) {
    let p = c.plan;
    let w = &fr.matrix_world;
    let shown = |o: usize| if fr.hide_render[o] { 0.0 } else { 1.0 };
    let mut aff = [0.0; 12];
    for (i, a) in p.armatures.iter().enumerate() {
        let wm = w[a.object];
        let winv = wm.inverse();
        let bones = &fr.bones[c.arm[i]];
        let nb = a.bones.len();
        let dst = &mut jb[i][kk * nb * 12..(kk + 1) * nb * 12];
        for (j, (&b, r)) in a.bones.iter().zip(&a.rest_inv).enumerate() {
            let t = ((wm * bones[b]) * *r) * winv;
            affine(&gl(&t), &mut aff);
            for (o, &x) in dst[12 * j..12 * j + 12].iter_mut().zip(&aff) {
                *o = x as f32;
            }
        }
    }
    for (i, nd) in p.nodes.iter().enumerate() {
        let (m, s, mo) = c.cols.nodes[i];
        let mut g = gl(&w[nd.object]);
        if let Some(inv) = c.w0inv[i] {
            g = g * inv;
        }
        affine(&g, &mut out[m..m + 12]);
        out[s] = shown(nd.object);
        if let Some(mm) = &nd.morphs {
            for (o, &v) in out[mo..mo + mm.count].iter_mut().zip(&fr.shape_keys[mm.key][1..]) {
                *o = v;
            }
        }
    }
    for (i, cam) in p.cameras.iter().enumerate() {
        let col = c.cols.cameras[i];
        let f = &fr.cameras[c.cam[i]];
        affine(&gl(&w[cam.object]), &mut out[col..col + 12]);
        out[col + 12..col + 15].copy_from_slice(&f[0..3]);
        // the clip stage's search's keys where it keyed the camera's data (`clipwalk`), else the scene's own
        out[col + 15] = match &cam.clip {
            Some(v) => v[k] as f64,
            None => f[4],
        };
        out[col + 16] = f[5];
    }
    for (i, t) in p.tints.iter().enumerate() {
        out[c.cols.tints[i]] = val(&t.value, fr);
    }
    for (i, s) in p.shows.iter().enumerate() {
        out[c.cols.shows[i]] = if s.always { 1.0 } else { shown(s.object) };
    }
    for (i, m) in p.lit_meshes.iter().enumerate() {
        let (attrs, sh, mat, mo) = &c.cols.lit[i];
        for (a, &col) in m.attrs.iter().zip(attrs) {
            for (o, s) in out[col..col + 4].iter_mut().zip(&a.value) {
                *o = val(s, fr);
            }
        }
        // a by-frame mesh's: whether it has a geometry, once they are made
        if !m.by_frame {
            out[*sh] = if m.always { 1.0 } else { shown(m.object) };
        }
        affine(&gl(&w[m.object]), &mut out[*mat..*mat + 12]);
        if let Some(mm) = &m.morphs {
            let v = &fr.shape_keys[mm.key];
            for (j, (&b, &mute)) in mm.blocks.iter().zip(&mm.mute).enumerate() {
                out[mo + j] = if mute { 0.0 } else { v[b] };
            }
        }
    }
    for (i, pt) in p.points.iter().enumerate() {
        let col = c.cols.points[i];
        let v = if pt.runs.iter().any(|r| r[0] <= k && k < r[1]) {
            let at = match &pt.at {
                PointAt::Const(v) => gl3(*v),
                PointAt::Origin(o) => gl3(w[*o].w_axis.truncate().to_array()),
                PointAt::Bone { object, bone, tail } => {
                    let pb = fr.bones[c.point_pos[i]][*bone];
                    let local = match tail {
                        Some(len) => pb * DVec4::new(0.0, *len, 0.0, 1.0),
                        None => pb.w_axis,
                    };
                    gl3((w[*object] * local).truncate().to_array())
                }
                PointAt::CurvePoint { object, index } => {
                    let q = fr.curves[c.point_pos[i]][*index];
                    gl3((w[*object] * DVec4::new(q[0], q[1], q[2], 1.0)).truncate().to_array())
                }
                PointAt::Local { object, at: q } => gl3((w[*object] * DVec4::new(q[0], q[1], q[2], 1.0)).truncate().to_array()),
            };
            let add = gl3(pt.add);
            [at[0] + add[0], at[1] + add[1], at[2] + add[2]]
        } else {
            [f64::NAN; 3]
        };
        out[col..col + 3].copy_from_slice(&v);
    }
    for (i, l) in p.lights.iter().enumerate() {
        let col = c.cols.lights[i];
        let m = &w[l.object];
        let ax = |j: usize| gl3(m.col(j).truncate().to_array());
        let (x, y, z) = (ax(0), ax(1), ax(2));
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let (mut sx, mut sy) = (0.0, 0.0);
        if l.kind == LightKind::Area {
            sx = val(&l.size, fr) * norm(x);
            sy = if l.rect { val(&l.size_y, fr) } else { val(&l.size, fr) } * norm(y);
        }
        let (ss, sb) = if l.kind == LightKind::Spot { (val(&l.spot_size, fr), val(&l.spot_blend, fr)) } else { (0.0, 0.0) };
        let o = &mut out[col..col + 22];
        o[0..3].copy_from_slice(&gl3(m.w_axis.truncate().to_array()));
        o[3..6].copy_from_slice(&unit([-z[0], -z[1], -z[2]]));
        o[6..9].copy_from_slice(&unit(x));
        o[9..12].copy_from_slice(&unit(y));
        for (d, s) in o[12..15].iter_mut().zip(&l.color) {
            *d = val(s, fr);
        }
        o[15] = val(&l.energy, fr);
        o[16] = sx;
        o[17] = sy;
        o[18] = ss;
        o[19] = sb;
        o[20] = val(&l.radius, fr);
        o[21] = if l.always { 1.0 } else { shown(l.object) };
    }
    for (i, lc) in p.lit_cameras.iter().enumerate() {
        let col = c.cols.lit_cameras[i];
        let o = &mut out[col..col + 8];
        for (d, s) in o[0..7].iter_mut().zip(&lc.values) {
            *d = val(s, fr);
        }
        if let Some(f) = &lc.focus {
            let tw = w[f.object];
            let target = match (f.bone, c.focus_arm[i]) {
                (Some(b), Some(a)) => (tw * fr.bones[a][b]).w_axis.truncate(),
                _ => tw.w_axis.truncate(),
            };
            let cm = w[lc.object];
            let z = cm.z_axis.truncate().normalize();
            o[1] = z.dot(cm.w_axis.truncate() - target).abs();
        }
        o[7] = fr.cameras[c.cam[p.cameras.len() + i]][3];
    }
    for (i, s) in p.sockets.iter().enumerate() {
        let col = c.cols.sockets[i];
        for (d, v) in out[col..col + s.values.len()].iter_mut().zip(&s.values) {
            *d = val(v, fr);
        }
    }
    for (i, lo) in p.lit_objects.iter().enumerate() {
        let col = c.cols.lit_objects[i];
        affine(&gl(&w[lo.object]), &mut out[col..col + 12]);
    }
    for (i, b) in p.by_frame.iter().enumerate() {
        let col = c.cols.by_frame[i];
        let o = &mut out[col..col + 18 + b.inputs()];
        o[..16].copy_from_slice(&w[b.object].to_cols_array());
        let hide = fr.hide_render[b.object];
        o[16] = hide as u8 as f64;
        o[17] = (b.always || !hide) as u8 as f64;
        match &b.make {
            Make::Tube { depth, .. } => {
                o[18] = val(depth, fr);
                for (d, q) in o[19..].chunks_exact_mut(4).zip(&fr.curves[c.bf_curve[i]]) {
                    d.copy_from_slice(q);
                }
            }
            Make::Cache { values, .. } => {
                for (d, v) in o[18..24].iter_mut().zip(values) {
                    *d = val(v, fr);
                }
            }
            Make::Ribbon { inputs, .. } => {
                for (d, v) in o[18..21].iter_mut().zip(inputs) {
                    *d = val(v, fr);
                }
            }
            Make::Dump { .. } | Make::Copy { .. } => {}
        }
    }
}

/// The items of a plan: every array but the joints, in the plan's order, and the columns they take.
fn items(plan: &Plan) -> (Vec<Item>, Cols, usize) {
    let mut cols = Cols::default();
    let mut stride = 0;
    let mut col = |row: usize| {
        stride += row;
        stride - row
    };
    let mut items = Vec::new();
    let mesh = |name: &str| Some(format!("mesh:{name}"));
    for (i, nd) in plan.nodes.iter().enumerate() {
        let path = vec![key("nodes"), Seg::Named(nd.name.clone())];
        let (m, s) = (col(12), col(1));
        let mo = nd.morphs.as_ref().map_or(0, |mm| col(mm.count));
        cols.nodes.push((m, s, mo));
        items.push(Item {
            key: format!("nodes/{}", nd.name),
            family: "nodes",
            row: 12,
            order: nd.order,
            fill: Fill::Col(m),
            held: Held::Atol7,
            scope: mesh(&nd.name),
            patch: Patch::Rec { path, frames: true },
            remap: None,
        });
        items.push(Item {
            key: format!("shown/{}", nd.name),
            family: "shown",
            row: 1,
            order: nd.order,
            fill: Fill::Col(s),
            held: Held::Ones,
            scope: None,
            patch: Patch::NodeShown { node: i },
            remap: None,
        });
        if let Some(mm) = &nd.morphs {
            items.push(Item {
                key: format!("morphs/{}", nd.name),
                family: "morphs",
                row: mm.count,
                order: nd.order,
                fill: Fill::Col(mo),
                held: Held::Never,
                scope: mesh(&nd.name),
                patch: Patch::Rec { path: vec![key("morphs"), Seg::Named(nd.name.clone())], frames: false },
                remap: None,
            });
        }
    }
    for cam in &plan.cameras {
        let c = col(17);
        cols.cameras.push(c);
        let path = vec![key("cameras"), Seg::Named(cam.name.clone())];
        let scope = Some(format!("camera:{}", cam.name));
        items.push(Item {
            key: format!("cameras/{}", cam.name),
            family: "cameras",
            row: 15,
            order: cam.order,
            fill: Fill::Col(c),
            held: Held::Never,
            scope: scope.clone(),
            patch: Patch::Field { path: path.clone(), field: "offset" },
            remap: None,
        });
        items.push(Item {
            key: format!("camera_clip/{}", cam.name),
            family: "camera_clip",
            row: 2,
            order: cam.order,
            fill: Fill::Col(c + 15),
            held: Held::Never,
            scope,
            patch: Patch::Field { path, field: "clip_at" },
            remap: None,
        });
    }
    for b in plan.by_frame.iter().filter(|b| b.bake_bin) {
        items.push(Item {
            key: format!("by_frame/{}", b.name),
            family: "by_frame",
            row: 0,
            order: b.order,
            fill: Fill::Geometry(b.name.clone()),
            held: Held::Never,
            scope: None,
            patch: Patch::Rec { path: vec![key("by_frame"), Seg::Named(b.name.clone())], frames: false },
            remap: None,
        });
    }
    for (i, t) in plan.tints.iter().enumerate() {
        let c = col(1);
        cols.tints.push(c);
        items.push(Item {
            key: format!("tints/{}.{}", t.object, t.prop),
            family: "tints",
            row: 1,
            order: t.order,
            fill: match &t.value {
                Src::Unfed(why) => Fill::Copy(why.clone()),
                _ => Fill::Col(c),
            },
            held: Held::Never,
            scope: None,
            patch: Patch::Rec { path: vec![key("looks"), key("tints"), Seg::Index(i)], frames: false },
            remap: None,
        });
    }
    for _ in &plan.shows {
        cols.shows.push(col(1));
    }
    for b in &plan.by_frame {
        cols.by_frame.push(col(18 + b.inputs()));
    }
    for m in &plan.lit_meshes {
        let base = vec![key("lit"), key("meshes"), Seg::Named(m.name.clone())];
        let at = |s: &[Seg]| [base.as_slice(), s].concat();
        let mut acols = Vec::new();
        for a in &m.attrs {
            let c = col(4);
            acols.push(c);
            items.push(Item {
                key: format!("lit.meshes/{}/object_attrs/{}", m.name, a.key),
                family: "lit.meshes/*/object_attrs",
                row: 4,
                order: m.order,
                fill: match unfed(&a.value) {
                    Some(why) => Fill::Copy(why.into()),
                    None => Fill::Col(c),
                },
                held: Held::Float32,
                scope: mesh(&m.name),
                patch: Patch::Rec { path: at(&[key("object_attrs"), key(&a.key)]), frames: true },
                remap: None,
            });
        }
        let (sh, mat) = (col(1), col(12));
        let mo = m.morphs.as_ref().map_or(0, |mm| col(mm.blocks.len()));
        cols.lit.push((acols, sh, mat, mo));
        items.push(Item {
            key: format!("lit.meshes/{}/shown", m.name),
            family: "lit.meshes/*/shown",
            row: 1,
            order: m.order,
            fill: Fill::Col(sh),
            held: Held::Ones,
            scope: None,
            patch: Patch::Field { path: base.clone(), field: "shown" },
            remap: None,
        });
        // a by-frame mesh's remap (its hidden frames' rows) is set once its frames are made
        let remap = None;
        items.push(Item {
            key: format!("lit.meshes/{}/matrix", m.name),
            family: "lit.meshes/*/matrix",
            row: 12,
            order: m.order,
            fill: Fill::Col(mat),
            held: Held::Atol7,
            scope: mesh(&m.name),
            patch: Patch::Rec { path: at(&[key("matrix")]), frames: true },
            remap,
        });
        if let Some(mm) = &m.morphs {
            items.push(Item {
                key: format!("lit.meshes/{}/morph_values", m.name),
                family: "lit.meshes/*/morph_values",
                row: mm.blocks.len(),
                order: m.order,
                fill: Fill::Col(mo),
                held: Held::Never,
                scope: mesh(&m.name),
                patch: Patch::Field { path: at(&[key("morphs")]), field: "values" },
                remap: None,
            });
        }
    }
    for p in &plan.points {
        let c = col(3);
        cols.points.push(c);
        items.push(Item {
            key: format!("lit.points/{}", p.key),
            family: "lit.points",
            row: 3,
            order: p.order,
            fill: Fill::Col(c),
            held: Held::Never,
            scope: None,
            patch: Patch::Rec { path: vec![key("lit"), key("points"), key(&p.key)], frames: false },
            remap: None,
        });
    }
    for l in &plan.lights {
        let c = col(22);
        cols.lights.push(c);
        let srcs = l.color.iter().chain([&l.energy, &l.size, &l.size_y, &l.spot_size, &l.spot_blend, &l.radius]);
        items.push(Item {
            key: format!("lit.lights/{}", l.name),
            family: "lit.lights",
            row: 22,
            order: l.order,
            fill: match unfed(srcs) {
                Some(why) => Fill::Copy(why.into()),
                None => Fill::Col(c),
            },
            held: Held::Float32,
            scope: None,
            patch: Patch::Rec { path: vec![key("lit"), key("lights"), Seg::Named(l.name.clone())], frames: true },
            remap: None,
        });
    }
    for lc in &plan.lit_cameras {
        let c = col(8);
        cols.lit_cameras.push(c);
        items.push(Item {
            key: format!("lit.cameras/{}", lc.name),
            family: "lit.cameras",
            row: 8,
            order: lc.order,
            fill: match unfed(&lc.values) {
                Some(why) => Fill::Copy(why.into()),
                None => Fill::Col(c),
            },
            held: Held::Never,
            scope: Some(format!("camera:{}", lc.name)),
            patch: Patch::Rec { path: vec![key("lit"), key("cameras"), key(&lc.name)], frames: false },
            remap: None,
        });
    }
    for s in &plan.sockets {
        let c = col(s.values.len());
        cols.sockets.push(c);
        let mut path = match s.kind.as_str() {
            "world" => vec![key("lit"), key("world")],
            "group" => vec![key("lit"), key("groups"), key(&s.owner)],
            _ => vec![key("lit"), key("materials"), key(&s.owner)],
        };
        path.push(key("anim"));
        path.push(Seg::Where(vec![("node", s.node.clone()), ("socket", s.socket.clone()), ("io", s.io.clone())]));
        items.push(Item {
            key: format!("lit.anim/{}/{}/{}/{}/{}", s.kind, s.owner, s.node, s.io, s.socket),
            family: "lit.anim",
            row: s.values.len(),
            order: s.order,
            fill: match unfed(&s.values) {
                Some(why) => Fill::Copy(why.into()),
                None => Fill::Col(c),
            },
            held: Held::Float32,
            scope: None,
            patch: Patch::Rec { path, frames: true },
            remap: None,
        });
    }
    for o in &plan.lit_objects {
        let c = col(12);
        cols.lit_objects.push(c);
        items.push(Item {
            key: format!("lit.objects/{}", o.name),
            family: "lit.objects",
            row: 12,
            order: o.order,
            fill: Fill::Col(c),
            held: Held::Atol7,
            scope: None,
            patch: Patch::Rec { path: vec![key("lit"), key("objects"), key(&o.name)], frames: true },
            remap: None,
        });
    }
    (items, cols, stride)
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    bytemuck::cast_slice(v)
}

/// Items whose rows pass 2 gathers at once (on every thread) before writing them in order: bounds what is held.
const COLS_AT_ONCE: usize = 256;

/// A column item's rows as pass 2 writes them.
enum Col {
    /// A `shown` row that is 1 on every frame: left out.
    Ones,
    /// Float32 rows, one a frame or (`still`) the first only.
    Rows { f32s: Vec<f32>, still: bool },
}

/// Item `it`'s rows from the frames' scratch rows (`stride` floats a frame, its values from column `c`; `pick`: those
/// of its values alone), each frame's or the frame its `remap` names; held once by its `held` test.
fn col_rows(scratch: &[f64], stride: usize, n: usize, c: usize, it: &Item, pick: Option<&Vec<usize>>) -> Col {
    let mut rows = Vec::<f64>::with_capacity(n * it.row);
    for k in 0..n {
        let kk = it.remap.as_ref().map_or(k, |m| m[k]);
        let r = &scratch[kk * stride + c..];
        match pick {
            Some(p) => rows.extend(p.iter().map(|&j| r[j])),
            None => rows.extend_from_slice(&r[..it.row]),
        }
    }
    let still = match it.held {
        Held::Never => false,
        Held::Atol7 => held(&rows, it.row, 1e-5, 1e-7),
        Held::Float32 => {
            for v in rows.iter_mut() {
                *v = *v as f32 as f64;
            }
            held(&rows, it.row, 1e-5, 1e-8)
        }
        Held::Ones => {
            if rows.iter().all(|&v| v == 1.0) {
                return Col::Ones;
            }
            false
        }
    };
    let fr = if still { 1 } else { n };
    Col::Rows { f32s: rows[..fr * it.row].iter().map(|&v| v as f32).collect(), still }
}

/// bake.bin's by-frame geometry of a by-frame object neither piece makes (`by_frame[].geoms`: per geometry its
/// vertices `[v, 6]` and triangles `[t, 4]`, float offsets): copied from the source bake into `out` at float offset
/// `*at`, the record's offsets rewritten (its `frames` kept).
fn copy_geometry(rec: &mut J, src: &File, out: &mut impl Write, at: &mut u64) -> Result<()> {
    let name = rec.str_at("name", "a by-frame object")?.to_string();
    let geoms = rec.at_mut("geoms", &name)?.as_arr_mut().ok_or_else(|| anyhow!("bake.json: by_frame '{name}': geoms is not a list"))?;
    let mut pieces: Vec<(u64, u64)> = Vec::new();
    for g in geoms.iter() {
        let g = g.as_arr().filter(|g| g.len() == 4).ok_or_else(|| anyhow!("bake.json: by_frame '{name}': a geometry is not [v, nv, t, nt]"))?;
        let u = |i: usize| g[i].as_u64().ok_or_else(|| anyhow!("bake.json: by_frame '{name}': a geometry entry is not a whole number"));
        pieces.push((u(0)?, 6 * u(1)?));
        pieces.push((u(2)?, 4 * u(3)?));
    }
    pieces.sort_unstable();
    pieces.dedup();
    let mut moved: Vec<(u64, u64)> = Vec::with_capacity(pieces.len());
    let mut buf = Vec::new();
    for &(off, len) in &pieces {
        if moved.last().is_some_and(|&(o, _)| o == off) {
            bail!("bake.json: by_frame '{name}': two geometries of different sizes at one offset");
        }
        buf.resize(4 * len as usize, 0u8);
        src.read_exact_at(&mut buf, 4 * off).with_context(|| format!("bake.bin: by_frame '{name}'"))?;
        out.write_all(&buf)?;
        moved.push((off, *at));
        *at += len;
    }
    let new = |off: u64| moved.binary_search_by_key(&off, |m| m.0).map(|i| moved[i].1).expect("every piece moved");
    for g in geoms.iter_mut() {
        if let Some(g) = g.as_arr_mut() {
            let (v, t) = (g[0].as_u64().unwrap_or(0), g[2].as_u64().unwrap_or(0));
            g[0] = J::int(new(v));
            g[2] = J::int(new(t));
        }
    }
    Ok(())
}

/// Copies a folder's files but bake.bin and bake.json (the static files: lit.bin, scene.glb, LUTs, images).
fn copy_static(src: &Path, dst: &Path, skip_lit: bool) -> Result<()> {
    for e in std::fs::read_dir(src).with_context(|| format!("{}", src.display()))? {
        let e = e?;
        let name = e.file_name();
        if name == "bake.bin" || name == "bake.json" || (skip_lit && name == "lit.bin") {
            continue;
        }
        let to = dst.join(&name);
        if e.file_type()?.is_dir() {
            std::fs::create_dir_all(&to)?;
            copy_static(&e.path(), &to, false)?;
        } else {
            std::fs::copy(e.path(), &to).with_context(|| format!("copying {}", e.path().display()))?;
        }
    }
    Ok(())
}

/// The by-frame meshes of the walk's blocks, stored in frame order: a block waits in `pending` until the ones before
/// it are stored; whichever thread finds the next one there stores it (and those after it) while the others go on.
struct Sink {
    queue: Mutex<Queue>,
    stores: Mutex<Vec<byframe::Store>>,
}

struct Queue {
    next: usize,
    /// Block -> its first frame and per by-frame object its frames' meshes.
    pending: BTreeMap<usize, (usize, Vec<Vec<FrameMesh>>)>,
    draining: bool,
}

impl Sink {
    fn submit(&self, blk: usize, k0: usize, meshes: Vec<Vec<FrameMesh>>, objects: &[byframe::ByFrame]) -> Result<()> {
        let mut q = self.queue.lock().expect("a thread failed");
        q.pending.insert(blk, (k0, meshes));
        if q.draining {
            return Ok(());
        }
        q.draining = true;
        loop {
            let at = q.next;
            let Some((k0, mut meshes)) = q.pending.remove(&at) else {
                q.draining = false;
                return Ok(());
            };
            q.next += 1;
            drop(q);
            let stored = {
                let mut stores = self.stores.lock().expect("a thread failed");
                meshes.iter_mut().enumerate().try_for_each(|(i, list)| {
                    list.iter_mut().enumerate().try_for_each(|(j, fm)| stores[i].push(&objects[i], k0 + j, fm))
                })
            };
            q = self.queue.lock().expect("a thread failed");
            if let Err(e) = stored {
                q.draining = false;
                return Err(e).with_context(|| format!("by-frame mesh of frames from {k0}"));
            }
        }
    }
}

/// The assembler's candidates (`members_in.json` in the source bake's folder: `{"objects": [...], "shape_keys":
/// [...]}`): the walk tells which of them show and which shape key blocks live (`members.json` in the new bake), and
/// leaves out the records that never show.
struct Members {
    /// Scene object indices, and per one its column in a frame's scratch row (1 where shown).
    objects: Vec<usize>,
    col: usize,
    /// Scene shape-key datablock indices.
    keys: Vec<usize>,
}

fn members_in(src: &Path, scene: &Scene) -> Result<Option<Members>> {
    let path = src.join("members_in.json");
    if !path.is_file() {
        return Ok(None);
    }
    let doc = J::read(&path)?;
    let names = |k: &str| -> Result<Vec<&str>> {
        doc.arr_at(k, "members_in.json")?
            .iter()
            .map(|j| j.as_str().ok_or_else(|| anyhow!("members_in.json: {k}: a name is not a string")))
            .collect()
    };
    let objects = names("objects")?
        .into_iter()
        .map(|n| scene.objects.iter().position(|o| o.name == n).ok_or_else(|| anyhow!("members_in.json: no object '{n}' in the scene")))
        .collect::<Result<_>>()?;
    let keys = names("shape_keys")?
        .into_iter()
        .map(|n| scene.shape_keys.iter().position(|k| k.name == n).ok_or_else(|| anyhow!("members_in.json: no shape keys '{n}' in the scene")))
        .collect::<Result<_>>()?;
    Ok(Some(Members { objects, col: 0, keys }))
}

/// Writes `plan`'s rows from `frames` into a new bake folder `out` (replaced when there), beside the static files
/// of the source bake `src` (copied unchanged; its bake.json is the template of the new one: every record the walk
/// makes is rewritten, the rest kept as it is). Every row is computed in 64-bit as bake.py and bake_lit.py compute
/// it and stored as float32; frames are computed in parallel. Returns what was written.
pub fn write<F: Frames>(plan: &Plan, scene: &Scene, frames: &F, src: impl AsRef<Path>, out: impl AsRef<Path>) -> Result<Report> {
    Ok(write_with(plan, scene, frames, src, out, None)?.0)
}

/// [`write`], with the clip stage's search riding the same walk: every frame is evaluated once, and `clip` is fed
/// each one it is live on (and the live frames outside the bake's clip, evaluated for it alone); its keys then make
/// the `camera_clip` rows of the cameras whose data it keyed (`walk::clip_start_at`: the values before the first key
/// and after the last are the end keys', so they are written after the walk). With `members_in.json` in `src`, the
/// walk also writes `members.json` (which candidates show, which shape key blocks live) and leaves out the records
/// that never show (nodes with their `shown` and `morphs`, by-frame objects, lit meshes, lights, the armatures no
/// record left names) and the lit morph rows of blocks that never move.
pub fn write_with<F: Frames>(
    plan: &Plan,
    scene: &Scene,
    frames: &F,
    src: impl AsRef<Path>,
    out: impl AsRef<Path>,
    clip: Option<Searcher>,
) -> Result<(Report, Option<Clip>)> {
    let (src, out) = (src.as_ref(), out.as_ref());
    let mut doc = J::read(&src.join("bake.json"))?;
    let n = plan.frames;
    if doc.u64_at("frames", "the bake")? as usize != n || doc.at("frame0", "the bake")?.as_f64() != Some(plan.frame0) {
        bail!("the plan's clip ({n} frames from {}) is not the source bake's", plan.frame0);
    }
    if let Some(c) = plan.cameras.iter().find(|c| c.clip.as_ref().is_some_and(|v| v.len() != n)) {
        bail!("camera '{}': its clip_start rows are not the plan's {n} frames", c.name);
    }
    let layout = frames.layout();
    let mut report = Report::default();
    let arm = plan.armatures.iter().map(|a| pos(&layout.armatures, a.object, "armatures", scene)).collect::<Result<Vec<_>>>()?;
    let cam = plan
        .cameras
        .iter()
        .map(|c| c.object)
        .chain(plan.lit_cameras.iter().map(|c| c.object))
        .map(|o| pos(&layout.cameras, o, "cameras", scene))
        .collect::<Result<Vec<_>>>()?;
    let focus_arm = plan
        .lit_cameras
        .iter()
        .map(|c| match &c.focus {
            Some(f) if f.bone.is_some() => pos(&layout.armatures, f.object, "armatures", scene).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>>>()?;
    let point_pos = plan
        .points
        .iter()
        .map(|p| match &p.at {
            PointAt::Bone { object, .. } => pos(&layout.armatures, *object, "armatures", scene),
            PointAt::CurvePoint { object, .. } => pos(&layout.curves, *object, "curves", scene),
            _ => Ok(0),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut probe = frames.new_frame();
    let slots = probe.slots.len();
    let srcs = plan
        .tints
        .iter()
        .map(|t| &t.value)
        .chain(plan.lit_meshes.iter().flat_map(|m| m.attrs.iter().flat_map(|a| &a.value)))
        .chain(plan.lights.iter().flat_map(|l| l.color.iter().chain([&l.energy, &l.size, &l.size_y, &l.spot_size, &l.spot_blend, &l.radius])))
        .chain(plan.lit_cameras.iter().flat_map(|c| &c.values))
        .chain(plan.sockets.iter().flat_map(|s| &s.values));
    for s in srcs {
        if let Src::Slot(i) = s {
            if *i >= slots {
                bail!("the plan reads slot {i}; the frames have {slots}");
            }
        }
    }
    // a world-space mesh moves by its motion since frame0
    let mut st = frames.state();
    frames.frame(&mut st, plan.frame0, &mut probe)?;
    let w0inv = plan.nodes.iter().map(|nd| nd.world.then(|| gl(&probe.matrix_world[nd.object]).inverse())).collect();
    let key_blocks: Vec<usize> = probe.shape_keys.iter().map(Vec::len).collect();
    drop((probe, st));

    let (mut items, cols, stride) = items(plan);
    let mut members = members_in(src, scene)?;
    let mut stride = stride;
    if let Some(m) = &mut members {
        m.col = stride;
        stride += m.objects.len();
    }
    let stride = stride.max(1);
    let mut joints_at = Vec::new();
    let mut at = 0u64;
    for a in &plan.armatures {
        joints_at.push(at);
        at += (n * a.bones.len() * 12) as u64;
    }
    let mut bf_curve = Vec::new();
    for b in &plan.by_frame {
        bf_curve.push(match &b.make {
            Make::Tube { tube, .. } => {
                let p = pos(&layout.curves, b.object, "curves", scene)?;
                let have = frames.new_frame().curves[p].len();
                if have != tube.points() {
                    bail!("by-frame curve '{}': the frames give {have} control points, the curve has {}", b.name, tube.points());
                }
                p
            }
            _ => 0,
        });
    }
    let ctx = Ctx { plan, arm, cam, focus_arm, point_pos, w0inv, joints_at, cols, bf_curve };

    std::fs::remove_dir_all(out).ok();
    let part = out.with_extension("bake.part");
    std::fs::remove_dir_all(&part).ok();
    std::fs::create_dir_all(&part)?;
    let bin = File::create(part.join("bake.bin"))?;

    // pass 1, the walk: every frame evaluated once, its rows (the joints straight into bake.bin, the rest into a
    // scratch row a frame), its shown candidates and moving shape keys, the clip's search on it, the by-frame meshes
    // on it. Blocks of frames are handed out in frame order; their by-frame meshes are stored in that order as the
    // blocks finish (a block's wait for the ones before it, so few are held at once).
    let t0 = Instant::now();
    let fps = scene.scene.fps as f64 / scene.scene.fps_base;
    let makers: Vec<Option<byframe::Maker>> = plan
        .by_frame
        .iter()
        .map(|b| match b.make {
            Make::Copy { .. } => Ok(None),
            _ => byframe::Maker::new(b, fps).map(Some).with_context(|| format!("by-frame mesh '{}'", b.name)),
        })
        .collect::<Result<_>>()?;
    // zeroed pages of their own, asked for in huge pages: a large scratch otherwise costs a page fault per 4 KiB
    let mut scratch_map = memmap2::MmapMut::map_anon((n * stride * 8).max(8))?;
    scratch_map.advise(memmap2::Advice::HugePage)?;
    let scratch: &mut [f64] = &mut bytemuck::cast_slice_mut(&mut scratch_map[..])[..n * stride];
    let chunk = BLOCK * stride;
    let (t_frames, t_rows, t_joints) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let (t_meshes, t_store) = (AtomicU64::new(0), AtomicU64::new(0));
    let ns = |t: ThreadClock| t.ns();
    let moving = Mutex::new(key_blocks.iter().map(|&b| vec![false; b]).collect::<Vec<_>>());
    let (members, sref) = (&members, clip.as_ref());
    let sink = Sink {
        queue: Mutex::new(Queue { next: 0, pending: BTreeMap::new(), draining: false }),
        stores: Mutex::new(makers.iter().map(|_| byframe::Store::new(n)).collect()),
    };
    // each frame evaluated as far as it shows (`shown`): the evaluator's frames; a truth dump's are whole
    let mut cuts = frames.shown_cuts(plan)?;
    if plan.rows_only {                            // a plan of cameras alone: the rest of each frame as far as the search needs
        let full = sref.map(|s| s.live.keys().copied().collect()).unwrap_or_default();
        cuts = cuts.map(|c| c.lean(scene, plan, full));
    }
    let cuts = cuts.as_ref();
    {
        let blocks: Vec<Mutex<&mut [f64]>> = scratch.chunks_mut(chunk).map(Mutex::new).collect();
        let next = AtomicUsize::new(0);
        let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let worker = || -> Result<()> {
            let (mut fr, mut st) = (frames.new_frame(), frames.state());
            let mut prev = None;
            let mut jb: Vec<Vec<f32>> = plan.armatures.iter().map(|a| vec![0f32; BLOCK * a.bones.len() * 12]).collect();
            let mut cl = sref.map(Searcher::local);
            let mut mv: Vec<Vec<bool>> = key_blocks.iter().map(|&b| vec![false; b]).collect();
            let mut works: Vec<Option<byframe::Work>> = makers.iter().map(|_| None).collect();
            loop {
                if failed.lock().expect("a thread failed").is_some() {
                    return Ok(());
                }
                let blk = next.fetch_add(1, Relaxed);
                if blk >= blocks.len() {
                    return Ok(());
                }
                let mut rows = blocks[blk].lock().expect("a thread failed");
                let k0 = blk * BLOCK;
                let k1 = (k0 + BLOCK).min(n);
                let mut fms: Vec<Vec<FrameMesh>> = makers
                    .iter()
                    .map(|m| if m.is_some() { (k0..k1).map(|_| FrameMesh::default()).collect() } else { Vec::new() })
                    .collect();
                for k in k0..k1 {
                    let t = ThreadClock::now();
                    let f = plan.frame0 + k as f64;
                    match cuts {
                        Some(c) => frames.frame_shown(c, &mut st, &mut prev, f, &mut fr)?,
                        None => frames.frame(&mut st, f, &mut fr)?,
                    }
                    t_frames.fetch_add(ns(t), Relaxed);
                    let t = ThreadClock::now();
                    let r = &mut rows[(k - k0) * stride..(k - k0 + 1) * stride];
                    frame_rows(&ctx, &fr, k, r, &mut jb, k - k0);
                    if let Some(m) = members {
                        for (j, &o) in m.objects.iter().enumerate() {
                            r[m.col + j] = !fr.hide_render[o] as u8 as f64;
                        }
                        for (seen, v) in mv.iter_mut().zip(&fr.shape_keys) {
                            for (s, &x) in seen.iter_mut().zip(v) {
                                *s |= x != 0.0;
                            }
                        }
                    }
                    t_rows.fetch_add(ns(t), Relaxed);
                    if let (Some(c), Some(l)) = (sref, cl.as_mut()) {
                        c.frame(l, &fr, plan.frame0 + k as f64)?;
                    }
                    let t = ThreadClock::now();
                    for (i, m) in makers.iter().enumerate() {
                        let Some(m) = m else { continue };
                        let col = ctx.cols.by_frame[i];
                        let r = &r[col..col + 18 + plan.by_frame[i].inputs()];
                        let row = Row {
                            matrix: DMat4::from_cols_slice(&r[..16]),
                            hide: r[16] != 0.0,
                            watch: r[17] != 0.0,
                            frame: fr.frame,
                            inputs: &r[18..],
                        };
                        let w = works[i].get_or_insert_with(|| m.work());
                        m.frame(k, &row, w, &mut fms[i][k - k0]).with_context(|| format!("by-frame mesh '{}'", plan.by_frame[i].name))?;
                    }
                    t_meshes.fetch_add(ns(t), Relaxed);
                }
                drop(rows);
                let t = ThreadClock::now();
                for (i, a) in plan.armatures.iter().enumerate() {
                    let per = a.bones.len() * 12;
                    let off = (ctx.joints_at[i] + (k0 * per) as u64) * 4;
                    bin.write_all_at(f32_bytes(&jb[i][..(k1 - k0) * per]), off)?;
                }
                t_joints.fetch_add(ns(t), Relaxed);
                if members.is_some() {
                    let mut all = moving.lock().expect("a thread failed");
                    for (a, b) in all.iter_mut().zip(mv.iter()) {
                        for (x, &y) in a.iter_mut().zip(b) {
                            *x |= y;
                        }
                    }
                }
                let t = ThreadClock::now();
                sink.submit(blk, k0, fms, &plan.by_frame)?;
                t_store.fetch_add(ns(t), Relaxed);
            }
        };
        rayon::scope(|s| {
            for _ in 0..rayon::current_num_threads() {
                s.spawn(|_| {
                    if let Err(e) = worker() {
                        failed.lock().expect("a thread failed").get_or_insert(e);
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().expect("a thread failed") {
            return Err(e);
        }
    }
    let stores = sink.stores.into_inner().expect("a thread failed");
    let made: Vec<Option<Made>> = makers.iter().zip(stores).map(|(m, s)| m.as_ref().map(|_| s.finish())).collect();
    report.by_frame_s = t_meshes.into_inner() as f64 * 1e-9;
    report.by_frame_store_s = t_store.into_inner() as f64 * 1e-9;
        if let Some(c) = cuts {
            report.cuts = Some((c.made.load(Relaxed), c.steps.load(Relaxed) as f64 / (c.frames.load(Relaxed).max(1) * c.whole.max(1)) as f64));
        }
    report.evals = n;
    // the live frames outside the bake's clip: evaluated for the search alone
    if let Some(c) = sref {
        let extra: Vec<i64> = c
            .frames()
            .filter(|&f| {
                let k = f as f64 - plan.frame0;
                !(k >= 0.0 && k.fract() == 0.0 && (k as usize) < n)
            })
            .collect();
        report.extra = extra.len();
        report.evals += extra.len();
        extra.par_iter().try_for_each_init(
            || (frames.new_frame(), frames.state(), c.local()),
            |(fr, st, l), &f| -> Result<()> {
                let t = ThreadClock::now();
                frames.frame(st, f as f64, fr)?;
                t_frames.fetch_add(ns(t), Relaxed);
                c.frame(l, fr, f as f64)
            },
        )?;
    }
    report.compute_s = t0.elapsed().as_secs_f64();
    report.frames_cpu_s = t_frames.into_inner() as f64 * 1e-9;
    report.rows_cpu_s = t_rows.into_inner() as f64 * 1e-9;
    report.joints_write_cpu_s = t_joints.into_inner() as f64 * 1e-9;

    // the clip's keys: the camera_clip rows of the cameras whose data it keyed (each frame: the last key at or
    // before it, the first one's before it: known once every frame is searched)
    let t = Instant::now();
    let clip = clip.map(Searcher::finish).transpose()?;
    if let Some(c) = &clip {
        let keys = c.data_keys();
        for (i, cam) in plan.cameras.iter().enumerate() {
            let data = scene.objects[cam.object].data.as_deref().unwrap_or("");
            if let Some(k) = keys.get(data) {
                let col = ctx.cols.cameras[i] + 15;
                for kk in 0..n {
                    scratch[kk * stride + col] = walk::clip_start_at(k, plan.frame0 + kk as f64)? as f64;
                }
                report.clip_keyed += 1;
            }
        }
    }
    report.clip_s = t.elapsed().as_secs_f64();

    // membership: which candidates show, which shape key blocks move; the records that never show are left out
    let moving = moving.into_inner().expect("a thread failed");
    let shows = |o: usize| (0..n).any(|k| scratch[k * stride + o] != 0.0);
    let mut dropped: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut drop_rec: Vec<(Vec<Seg>, String)> = Vec::new();
    let mut kept_by_frame = vec![true; plan.by_frame.len()];
    let mut kept_lit = vec![true; plan.lit_meshes.len()];
    let mut live_blocks: Vec<Option<Vec<usize>>> = vec![None; plan.lit_meshes.len()];
    let mut kept_arm = vec![true; plan.armatures.len()];
    if let Some(m) = members {
        let mut members_doc = vec![("frame0".to_string(), doc.at("frame0", "the bake")?.clone()), ("frames".into(), J::int(n as u64))];
        let shows_doc = m
            .objects
            .iter()
            .enumerate()
            .map(|(j, &o)| {
                let r = ranges((0..n).map(|k| scratch[k * stride + m.col + j] != 0.0));
                (scene.objects[o].name.clone(), J::Arr(r.iter().map(|r| J::Arr(vec![J::int(r[0] as u64), J::int(r[1] as u64)])).collect()))
            })
            .collect();
        members_doc.push(("shows".into(), J::Obj(shows_doc)));
        let live_doc = m
            .keys
            .iter()
            .map(|&k| {
                let idx = moving[k].iter().enumerate().filter(|x| *x.1).map(|(b, _)| J::int(b as u64)).collect();
                (scene.shape_keys[k].name.clone(), J::Arr(idx))
            })
            .collect();
        members_doc.push(("live".into(), J::Obj(live_doc)));
        std::fs::write(part.join("members.json"), J::Obj(members_doc).text())?;

        let mut drop = |recs: &[Vec<Seg>], name: &str, keys: Vec<String>, what: &str| {
            dropped.extend(keys);
            for rec in recs {
                drop_rec.push((rec.clone(), name.to_string()));
            }
            report.dropped.push(format!("{what} {name}"));
        };
        let mut kept_nodes: Vec<&str> = Vec::new();
        for (i, nd) in plan.nodes.iter().enumerate() {
            if shows(ctx.cols.nodes[i].1) {
                kept_nodes.push(&nd.name);
                continue;
            }
            let keys = vec![format!("nodes/{}", nd.name), format!("shown/{}", nd.name), format!("morphs/{}", nd.name)];
            let mut recs = vec![vec![key("nodes")]];
            if nd.morphs.is_some() {
                recs.push(vec![key("morphs")]);
            }
            drop(&recs, &nd.name, keys, "node");
        }
        for (i, b) in plan.by_frame.iter().enumerate() {
            // hide_render off on some frame (its scratch columns: matrix, hide, watch)
            let c = ctx.cols.by_frame[i];
            if b.bake_bin && !(0..n).any(|k| scratch[k * stride + c + 16] == 0.0) {
                drop(&[vec![key("by_frame")]], &b.name, vec![format!("by_frame/{}", b.name)], "by-frame object");
                kept_by_frame[i] = false;
            }
        }
        let mut kept_skinned: Vec<String> = Vec::new();
        for (i, lm) in plan.lit_meshes.iter().enumerate() {
            let (_, sh, _, _) = &ctx.cols.lit[i];
            let on = match lm.by_frame {
                false => shows(*sh),
                true => {
                    let bi = plan.by_frame.iter().position(|b| b.name == lm.name && b.lit).expect("a by-frame lit mesh's object");
                    let c = ctx.cols.by_frame[bi] + 17;
                    // bake_lit leaves out a by-frame mesh with no geometry on any frame (`not fx.geoms`)
                    (0..n).any(|k| scratch[k * stride + c] != 0.0)
                        && lit_frames(&made[bi], &plan.by_frame[bi])?.iter().any(|&g| g >= 0)
                }
            };
            if !on {
                let mut keys: Vec<String> = ["shown", "matrix", "morph_values"].iter().map(|s| format!("lit.meshes/{}/{s}", lm.name)).collect();
                keys.extend(lm.attrs.iter().map(|a| format!("lit.meshes/{}/object_attrs/{}", lm.name, a.key)));
                drop(&[vec![key("lit"), key("meshes")]], &lm.name, keys, "lit mesh");
                kept_lit[i] = false;
                continue;
            }
            let rec = nav(&mut doc, &[key("lit"), key("meshes"), Seg::Named(lm.name.clone())])?;
            if rec.get("kind").and_then(J::as_str) == Some("skinned") {
                if let Some(a) = rec.get("armature").and_then(J::as_str) {
                    kept_skinned.push(a.to_string());
                }
            }
            if let Some(mm) = &lm.morphs {
                live_blocks[i] = Some((0..mm.blocks.len()).filter(|&j| moving[mm.key][mm.blocks[j]]).collect());
            }
        }
        for (i, l) in plan.lights.iter().enumerate() {
            if !shows(ctx.cols.lights[i] + 21) {
                drop(&[vec![key("lit"), key("lights")]], &l.name, vec![format!("lit.lights/{}", l.name)], "light");
            }
        }
        // an armature stays when a node or a skinned lit mesh that stays names it
        let named: Vec<String> = doc
            .arr_at("nodes", "the bake")?
            .iter()
            .filter(|e| e.get("name").and_then(J::as_str).is_some_and(|nm| kept_nodes.contains(&nm)))
            .filter_map(|e| e.get("armature").and_then(J::as_str).map(str::to_string))
            .chain(kept_skinned)
            .collect();
        for (i, a) in plan.armatures.iter().enumerate() {
            if !named.contains(&a.name) {
                kept_arm[i] = false;
                drop_rec.push((vec![key("armatures")], a.name.clone()));
                report.dropped.push(format!("armature {}", a.name));
            }
        }
    }

    for (b, m) in plan.by_frame.iter().zip(&made) {
        match (m, &b.make) {
            (Some(m), _) => {
                if m.ties > 0 {
                    report.notes.push(format!(
                        "by-frame curve '{}': {} cap(s) at a height tie on {} frame(s): Blender's triangulation of those flat caps may be another",
                        b.name, m.ties, m.tie_frames
                    ));
                }
                if members.is_none() && ((b.bake_bin && m.bb_geoms.is_empty()) || (b.lit && m.lit_geoms.is_empty())) {
                    report.notes.push(format!("by-frame mesh '{}' never shows: Blender's bake would leave it out", b.name));
                }
            }
            (None, Make::Copy { why, .. }) => report.copied.push((format!("by-frame mesh {}", b.name), why.clone())),
            _ => {}
        }
    }
    // a by-frame lit mesh: shown where it has a geometry; a hidden frame's matrix the last shown one's
    for (li, m) in plan.lit_meshes.iter().enumerate().filter(|(li, m)| m.by_frame && kept_lit[*li]) {
        let i = plan
            .by_frame
            .iter()
            .position(|b| b.name == m.name && b.lit)
            .ok_or_else(|| anyhow!("lit mesh '{}' is by frame, and the plan has no by-frame object of that name", m.name))?;
        let f = lit_frames(&made[i], &plan.by_frame[i])?;
        let sh = ctx.cols.lit[li].1;
        for k in 0..n {
            scratch[k * stride + sh] = (f[k] >= 0) as u8 as f64;
        }
        // bake_lit `_Flex.matrices`
        let first = f.iter().position(|&g| g >= 0).unwrap_or(0);
        let mut last = first;
        let remap = (0..n)
            .map(|k| {
                if f[k] >= 0 {
                    last = k;
                }
                last
            })
            .collect();
        let key = format!("lit.meshes/{}/matrix", m.name);
        items.iter_mut().find(|it| it.key == key).expect("its matrix item").remap = Some(remap);
    }
    let t1 = Instant::now();

    // the joints of the armatures that stay, one after another (moved down over a left-out one's)
    let mut joints_at = ctx.joints_at.clone();
    if kept_arm.iter().any(|k| !k) {
        let mut to = 0u64;
        let mut buf = Vec::new();
        for (i, a) in plan.armatures.iter().enumerate() {
            let len = (n * a.bones.len() * 12) as u64;
            if !kept_arm[i] {
                continue;
            }
            if to != ctx.joints_at[i] {
                let mut done = 0;
                while done < len {
                    let step = (len - done).min(1 << 22);
                    buf.resize(4 * step as usize, 0u8);
                    bin.read_exact_at(&mut buf, 4 * (ctx.joints_at[i] + done))?;
                    bin.write_all_at(&buf, 4 * (to + done))?;
                    done += step;
                }
            }
            joints_at[i] = to;
            to += len;
        }
        at = to;
    }

    // pass 2: the rest in the source's order after the joints, each held once or not by its own values
    let mut marks: Vec<J> = Vec::new();
    for (i, a) in plan.armatures.iter().enumerate().filter(|(i, _)| kept_arm[*i]) {
        nav(&mut doc, &[key("armatures"), Seg::Named(a.name.clone())])?.set("offset", J::int(joints_at[i]));
        marks.push(J::Arr(vec![J::int(joints_at[i]), J::int((a.bones.len() * 12) as u64), J::str(&format!("armature:{}", a.name))]));
    }
    fn fam(families: &mut Vec<Family>, name: &'static str) -> usize {
        match families.iter().position(|f| f.name == name) {
            Some(i) => i,
            None => {
                families.push(Family { name, ..Family::default() });
                families.len() - 1
            }
        }
    }
    let ji = fam(&mut report.families, "joints");
    let arms = kept_arm.iter().filter(|&&k| k).count();
    report.families[ji].arrays = arms;
    report.families[ji].per_frame = arms;
    // the lit morphs that stay: their live blocks' names, and value rows for those alone
    let mut picks: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
    for (i, lm) in plan.lit_meshes.iter().enumerate() {
        let (Some(live), Some(mm)) = (&live_blocks[i], &lm.morphs) else { continue };
        let key_name = format!("lit.meshes/{}/morph_values", lm.name);
        let sk = &scene.shape_keys[mm.key];
        let rec = nav(&mut doc, &[key("lit"), key("meshes"), Seg::Named(lm.name.clone())])?;
        if live.is_empty() {
            rec.set("morphs", J::Null);
            dropped.insert(key_name);
            continue;
        }
        let names = live.iter().map(|&j| J::str(&sk.blocks[mm.blocks[j]].name)).collect();
        rec.at_mut("morphs", &lm.name)?.set("names", J::Arr(names));
        if live.len() != mm.blocks.len() {
            picks.insert(key_name, live.clone());
        }
    }
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| !dropped.contains(&items[i].key)).collect();
    order.sort_by_key(|&i| items[i].order); // stable: equal orders keep the plan's
    let srcbin = File::open(src.join("bake.bin")).with_context(|| format!("{}", src.join("bake.bin").display()))?;
    (&bin).seek(SeekFrom::Start(at * 4))?; // after the joints, which pass 1 wrote at their offsets
    let mut w = BufWriter::with_capacity(1 << 22, &bin);
    let mut node_shown: Vec<(usize, u64)> = Vec::new();
    for &ii in &order {
        if let Some(p) = picks.get(&items[ii].key) {
            items[ii].row = p.len();
        }
    }
    // the columns' rows gathered from the scratch on every thread, a chunk of items at a time, taken in order
    let (scr, items) = (&*scratch, &items);
    let mut gathered = order.chunks(COLS_AT_ONCE).flat_map(|chunk| {
        chunk
            .par_iter()
            .map(|&ii| match items[ii].fill {
                Fill::Col(c) => Some(col_rows(scr, stride, n, c, &items[ii], picks.get(&items[ii].key))),
                _ => None,
            })
            .collect::<Vec<_>>()
    });
    for &ii in &order {
        let pre = gathered.next().expect("an item's gathered rows");
        let it = &items[ii];
        let fi = fam(&mut report.families, it.family);
        report.families[fi].arrays += 1;
        let (offset, frames_out, marked) = match &it.fill {
            Fill::Geometry(name) => {
                let rec = nav(&mut doc, &[key("by_frame"), Seg::Named(name.clone())])?;
                let i = plan.by_frame.iter().position(|b| &b.name == name).expect("a plan's own");
                match &made[i] {
                    Some(m) => {
                        let mut put = |arrays: &[Vec<f32>]| -> Result<Vec<u64>> {
                            let mut offs = Vec::with_capacity(arrays.len());
                            for a in arrays {
                                offs.push(at);
                                w.write_all(f32_bytes(a))?;
                                at += a.len() as u64;
                            }
                            Ok(offs)
                        };
                        let v_at = put(&m.bb_verts)?;
                        let t_at = put(&m.bb_tris)?;
                        let geoms = m
                            .bb_geoms
                            .iter()
                            .map(|g| J::Arr(vec![J::int(v_at[g[0]]), J::int(g[1] as u64), J::int(t_at[g[2]]), J::int(g[3] as u64)]))
                            .collect();
                        rec.set("geoms", J::Arr(geoms));
                        rec.set("frames", J::Arr(m.bb_frames.iter().map(|&f| J::i64(f)).collect()));
                        report.families[fi].per_frame += 1;
                    }
                    None => {
                        copy_geometry(rec, &srcbin, &mut w, &mut at)?;
                        report.families[fi].copied += 1;
                    }
                }
                continue;
            }
            Fill::Copy(why) => {
                let (off, fr) = match &it.patch {
                    Patch::Rec { path, frames } => {
                        let r = nav(&mut doc, path)?;
                        (r.u64_at("offset", &it.key)?, if *frames { r.u64_at("frames", &it.key)? as usize } else { n })
                    }
                    _ => unreachable!("only records are copied"),
                };
                let mut buf = vec![0u8; 4 * fr * it.row];
                srcbin.read_exact_at(&mut buf, 4 * off).with_context(|| format!("bake.bin: {}", it.key))?;
                w.write_all(&buf)?;
                report.families[fi].copied += 1;
                report.copied.push((it.key.clone(), why.clone()));
                (at, fr, fr == n)
            }
            Fill::Col(_) => match pre.expect("a column's rows") {
                Col::Ones => {
                    report.families[fi].omitted += 1;
                    if let Patch::Field { path, field } = &it.patch {
                        nav(&mut doc, path)?.set(field, J::Null);
                    }
                    continue;
                }
                Col::Rows { f32s: rows, still } => {
                    w.write_all(f32_bytes(&rows))?;
                    let fr = if still { 1 } else { n };
                    (at, fr, !still)
                }
            },
        };
        if marked {
            report.families[fi].per_frame += 1;
        } else {
            report.families[fi].held += 1;
        }
        if marked {
            let mut m = vec![J::int(offset), J::int(it.row as u64)];
            if let Some(s) = &it.scope {
                m.push(J::str(s));
            }
            marks.push(J::Arr(m));
        }
        match &it.patch {
            Patch::Rec { path, frames } => {
                let r = nav(&mut doc, path)?;
                r.set("offset", J::int(offset));
                if *frames {
                    r.set("frames", J::int(frames_out as u64));
                }
                if it.family == "lit.points" {
                    r.set("errors", J::Arr(Vec::new()));
                }
            }
            Patch::Field { path, field } => nav(&mut doc, path)?.set(field, J::int(offset)),
            Patch::NodeShown { node } => node_shown.push((*node, offset)),
        }
        at += (frames_out * it.row) as u64;
    }
    w.flush()?;
    drop(w);
    bin.set_len(at * 4)?;
    report.bytes = at * 4;
    node_shown.sort_unstable();
    let shown_list = node_shown
        .iter()
        .map(|&(i, off)| J::Obj(vec![("name".into(), J::str(&plan.nodes[i].name)), ("offset".into(), J::int(off))]))
        .collect();
    doc.set("shown", J::Arr(shown_list));
    for (i, s) in plan.shows.iter().enumerate() {
        let c = ctx.cols.shows[i];
        let r = ranges((0..n).map(|k| scratch[k * stride + c] != 0.0));
        let path = match s.list {
            ShowsList::Objects => vec![key("objects"), Seg::Named(s.name.clone())],
            ShowsList::Blocks => vec![key("blocks"), Seg::Named(s.name.clone())],
            ShowsList::LeftOut => vec![key("lit"), key("left_out"), Seg::Named(s.name.clone())],
        };
        nav(&mut doc, &path)?.set("shows", J::Arr(r.iter().map(|r| J::Arr(vec![J::int(r[0] as u64), J::int(r[1] as u64)])).collect()));
    }
    if members.is_none() {
        for (i, nd) in plan.nodes.iter().enumerate() {
            let s = ctx.cols.nodes[i].1;
            if (0..n).all(|k| scratch[k * stride + s] == 0.0) {
                report.notes.push(format!("node '{}' never shows: Blender's bake would leave it out", nd.name));
            }
        }
        for (i, l) in plan.lights.iter().enumerate() {
            let c = ctx.cols.lights[i] + 21;
            if (0..n).all(|k| scratch[k * stride + c] == 0.0) {
                report.notes.push(format!("light '{}' never shows: Blender's bake would leave it out", l.name));
            }
        }
    }
    // the records left out
    for (path, name) in &drop_rec {
        let list = nav(&mut doc, path)?.as_arr_mut().ok_or_else(|| anyhow!("bake.json: {path:?} is not a list"))?;
        list.retain(|e| e.get("name").and_then(J::as_str) != Some(name.as_str()));
    }
    let t4 = Instant::now();
    // a plan of cameras alone writes its rows and bake.json: the static files and lit.bin are the source's
    let lit_written = !plan.rows_only && write_lit(&mut doc, src, &part, &made_by_name(plan, &made))?;
    report.lit_s = t4.elapsed().as_secs_f64();
    report.marks = marks.len();
    doc.set("per_frame", J::Arr(marks));
    std::fs::write(part.join("bake.json"), doc.text())?;
    drop(bin);
    report.write_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    if !plan.rows_only {
        copy_static(src, &part, lit_written)?;
    }
    std::fs::rename(&part, out)?;
    report.copy_s = t2.elapsed().as_secs_f64();
    Ok((report, clip))
}


fn made_by_name<'a>(plan: &'a Plan, made: &'a [Option<Made>]) -> Vec<(&'a str, Option<&'a Made>)> {
    plan.by_frame.iter().zip(made).filter(|(b, _)| b.lit).map(|(b, m)| (b.name.as_str(), m.as_ref())).collect()
}

/// A by-frame lit mesh's geometry per frame (-1: none): made by the walk, or the source bake's when copied.
fn lit_frames<'a>(made: &'a Option<Made>, b: &'a byframe::ByFrame) -> Result<&'a [i64]> {
    match (made, &b.make) {
        (Some(md), _) => Ok(&md.lit_frames),
        (None, Make::Copy { lit_frames: Some(f), .. }) => Ok(f),
        _ => bail!("lit mesh '{}': its by-frame frames are not known", b.name),
    }
}

/// Every offset (`offset` members, under `attributes` and `triangles`) of a lit by-frame record's geometries, moved.
fn shift(geoms: &mut J, by: i64) {
    if let Some(a) = geoms.as_arr_mut() {
        for g in a {
            if let Some(J::Obj(attrs)) = g.get_mut("attributes") {
                for (_, spec) in attrs.iter_mut() {
                    if let Some(o) = spec.get("offset").and_then(J::as_u64) {
                        spec.set("offset", J::int((o as i64 + by) as u64));
                    }
                }
            }
            if let Some(t) = g.get_mut("triangles") {
                if let Some(o) = t.get("offset").and_then(J::as_u64) {
                    t.set("offset", J::int((o as i64 + by) as u64));
                }
            }
        }
    }
}

/// The smallest offset a lit by-frame record's geometries name: where its part of lit.bin starts.
fn part_start(geoms: &J) -> Option<u64> {
    let mut m: Option<u64> = None;
    for g in geoms.as_arr().into_iter().flatten() {
        let attrs = g.get("attributes").and_then(J::as_obj).into_iter().flatten().map(|(_, s)| s);
        for spec in attrs.chain(g.get("triangles")) {
            if let Some(o) = spec.get("offset").and_then(J::as_u64) {
                m = Some(m.map_or(o, |x| x.min(o)));
            }
        }
    }
    m
}

/// lit.bin anew when the lit section has by-frame meshes: the source's static part (everything before its first
/// by-frame part, as `bake_lit.finish` lays it out), then per by-frame record in order its part, 16-byte aligned
/// (`_Blob.append`): made here, or the source's copied; the records' geometries and frames rewritten. `false`
/// (nothing written: lit.bin is copied whole) when it has none.
fn write_lit(doc: &mut J, src: &Path, dst: &Path, made: &[(&str, Option<&Made>)]) -> Result<bool> {
    let meshes = nav(doc, &[key("lit"), key("meshes")])?;
    let records: Vec<String> = meshes
        .as_arr()
        .into_iter()
        .flatten()
        .filter(|m| m.get("kind").and_then(J::as_str) == Some("by_frame"))
        .filter_map(|m| m.get("name").and_then(J::as_str).map(str::to_string))
        .collect();
    if records.is_empty() {
        return Ok(false);
    }
    let lit_path = src.join("lit.bin");
    let srcfile = File::open(&lit_path).with_context(|| format!("{}", lit_path.display()))?;
    let len = srcfile.metadata()?.len();
    let mut starts = Vec::new();
    for name in &records {
        let r = nav(doc, &[key("lit"), key("meshes"), Seg::Named(name.clone()), key("by_frame"), key("geoms")])?;
        starts.push(part_start(r));
    }
    let known: Vec<u64> = starts.iter().flatten().copied().collect();
    if known.windows(2).any(|w| w[0] >= w[1]) {
        bail!("lit.bin: the source's by-frame parts are not in their records' order");
    }
    let prefix = known.first().copied().unwrap_or(len);
    let out_path = dst.join("lit.bin");
    let mut out = BufWriter::with_capacity(1 << 22, File::create(&out_path)?);
    std::io::copy(&mut (&srcfile).take(prefix), &mut out)?;
    let mut size = prefix;
    for (i, name) in records.iter().enumerate() {
        let pad = (16 - size % 16) % 16;
        out.write_all(&[0u8; 16][..pad as usize])?;
        size += pad;
        let base = size;
        let rec = nav(doc, &[key("lit"), key("meshes"), Seg::Named(name.clone()), key("by_frame")])?;
        match made.iter().find(|(n, _)| n == name).and_then(|(_, m)| *m) {
            Some(m) => {
                out.write_all(&m.lit_part)?;
                size += m.lit_part.len() as u64;
                let mut geoms = J::Arr(m.lit_geoms.clone());
                shift(&mut geoms, base as i64);
                rec.set("geoms", geoms);
                rec.set("frames", J::Arr(m.lit_frames.iter().map(|&f| J::i64(f)).collect()));
            }
            None => {
                let Some(start) = starts[i] else { continue };
                let end = starts[i + 1..].iter().flatten().next().copied().unwrap_or(len);
                let mut part = vec![0u8; (end - start) as usize];
                srcfile.read_exact_at(&mut part, start)?;
                out.write_all(&part)?;
                size += end - start;
                if let Some(g) = rec.get_mut("geoms") {
                    shift(g, base as i64 - start as i64);
                }
            }
        }
    }
    out.flush()?;
    Ok(true)
}
