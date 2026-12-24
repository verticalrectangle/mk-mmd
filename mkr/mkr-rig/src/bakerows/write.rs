//! The walk: a plan's rows computed from frames, each frame evaluated once, into memory.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::time::Instant;

use super::ThreadClock;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use serde_json::{Value, json};

use super::byframe::{self, FrameMesh, Made, Make, Row};
use super::clipwalk::{Clip, Searcher};
use super::json::Doc;
use super::plan::{LightKind, Plan, PointAt, ShowsList, Src};
use super::source::Frames;
use super::{affine, gl, gl3, held, ranges};
use crate::clip::walk;
use crate::frame::Frame;
use crate::math::{DMat4, DVec4};
use crate::scene::Scene;

#[cfg(target_endian = "big")]
compile_error!("bake.bin is little-endian float32: written by casting");

/// Frames a task computes at once.
const BLOCK: usize = 32;

/// The objects and shape keys a bake may turn out to hold: the walk tells which of them ever show and which key blocks
/// ever move, and leaves out the records of those that do not. Indices into the scene's lists.
#[derive(Debug, Clone, Default)]
pub struct Candidates {
    pub objects: Vec<usize>,
    pub shape_keys: Vec<usize>,
}

/// What the walk made.
#[derive(Default)]
pub struct Walked {
    /// bake.bin.
    pub bin: Vec<f32>,
    /// Per by-frame lit mesh made in the walk its part of lit.bin.
    pub lit: Vec<(String, LitPart)>,
    /// Per candidate object the frames `[k0, k1)` it is not `hide_render` on.
    pub shows: Vec<Vec<[usize; 2]>>,
    /// Per candidate shape-key datablock its blocks that move.
    pub live: Vec<Vec<usize>>,
    pub clip: Option<Clip>,
    /// The by-frame objects too big for bake.bin ([`BAKE_BIN_CAP`](super::BAKE_BIN_CAP)): in lit.bin alone.
    pub over: Vec<String>,
    pub times: Times,
    /// Where the walk's result may be another than Blender's.
    pub notes: Vec<String>,
}

/// A by-frame lit mesh's geometries (offsets in bytes from the part's start) and the one each frame shows.
pub struct LitPart {
    pub bytes: Vec<u8>,
    pub geoms: Vec<Value>,
    pub frames: Vec<i64>,
    /// The object's material slots the geometries' runs number.
    pub slots: Vec<u32>,
}

/// Where the time went, in seconds; `*_cpu` summed over the threads.
#[derive(Debug, Clone, Default)]
pub struct Times {
    pub walk: f64,
    pub frames_cpu: f64,
    pub rows_cpu: f64,
    pub meshes_cpu: f64,
    pub store_cpu: f64,
    pub clip: f64,
    pub layout: f64,
    /// Frames evaluated, of which outside the bake for the clip search alone; the share of the evaluator's steps run.
    pub frames: usize,
    pub extra: usize,
    pub share: f64,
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

fn nav<'a>(doc: &'a mut Value, path: &[Seg]) -> Result<&'a mut Value> {
    let mut at = doc;
    for s in path {
        let here = format!("{s:?}");
        at = match s {
            Seg::Key(k) => at.get_mut(k),
            Seg::Named(n) => at.as_array_mut().and_then(|a| a.iter_mut().find(|e| e.get("name").and_then(Value::as_str) == Some(n))),
            Seg::Index(i) => at.as_array_mut().and_then(|a| a.get_mut(*i)),
            Seg::Where(kv) => at
                .as_array_mut()
                .and_then(|a| a.iter_mut().find(|e| kv.iter().all(|(k, v)| e.get(k).and_then(Value::as_str) == Some(v)))),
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
    /// The by-frame geometry of an object of bake.bin.
    Geometry(String),
}

#[derive(Debug, Clone)]
struct Item {
    key: String,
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

/// An armature's joints on the frames of a block that show a mesh skinned to it.
#[derive(Default)]
struct Joints {
    frames: Vec<usize>,
    rows: Vec<f32>,
}

/// Every computed value of frame `k` into its scratch row `out`; the joints of the armatures it `skins` after those of the
/// frames before (per armature).
fn frame_rows(c: &Ctx, fr: &Frame, k: usize, out: &mut [f64], joints: &mut [Joints], skins: impl Fn(usize) -> bool) {
    let p = c.plan;
    let w = &fr.matrix_world;
    let shown = |o: usize| if fr.hide_render[o] { 0.0 } else { 1.0 };
    let mut aff = [0.0; 12];
    for (i, a) in p.armatures.iter().enumerate().filter(|(i, _)| skins(c.arm[*i])) {
        let wm = w[a.object];
        let winv = wm.inverse();
        let bones = &fr.bones[c.arm[i]];
        joints[i].frames.push(k);
        joints[i].rows.reserve(a.bones.len() * 12);
        for (&b, r) in a.bones.iter().zip(&a.rest_inv) {
            let t = ((wm * bones[b]) * *r) * winv;
            affine(&gl(&t), &mut aff);
            joints[i].rows.extend(aff.iter().map(|&x| x as f32));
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
                PointAt::Rows(v) => gl3(v[k]),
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
            Make::Tube { depth, end, .. } => {
                (o[18], o[19]) = (val(depth, fr), val(end, fr));
                for (d, q) in o[20..].chunks_exact_mut(4).zip(&fr.curves[c.bf_curve[i]]) {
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
            Make::Shaped { values, follows, .. } => {
                for (d, v) in o[18..].iter_mut().zip(values) {
                    *d = val(v, fr);
                }
                if let Some(of) = follows {
                    o[18 + values.len()..].copy_from_slice(&super::followed(fr, b.object, *of));
                }
            }
            Make::Dump { .. } | Make::Nothing(_) => {}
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
            row: 1,
            order: t.order,
            fill: Fill::Col(c),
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
                    row: 4,
                order: m.order,
                fill: Fill::Col(c),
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
        items.push(Item {
            key: format!("lit.lights/{}", l.name),
            row: 22,
            order: l.order,
            fill: Fill::Col(c),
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
            row: 8,
            order: lc.order,
            fill: Fill::Col(c),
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
            row: s.values.len(),
            order: s.order,
            fill: Fill::Col(c),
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

/// Items whose rows pass 2 gathers at once (on every thread) before writing them in order: bounds what is held.
const COLS_AT_ONCE: usize = 256;

/// A column item's rows as pass 2 writes them.
enum Col {
    /// A `shown` row that is 1 on every frame: left out.
    Ones,
    /// Float32 rows, one a frame or (`still`) the first only.
    Rows { f32s: Vec<f32>, still: bool },
}

/// Columns a tile of a [`Grid`] is wide.
const TILE: usize = 16;

/// The frames' scratch rows, `stride` numbers a frame, a block of frames at a time. What stands still over a block, as most
/// of a film does, is held as one row of it: tile by tile, by its bits.
struct Grid {
    n: usize,
    stride: usize,
    blocks: Vec<OnceLock<Tiles>>,
    /// Columns written again after the walk, whole.
    again: BTreeMap<usize, Vec<f64>>,
}

struct Tiles {
    /// Where each tile's numbers begin, and whether they are one row.
    at: Vec<(u32, bool)>,
    of: Vec<f64>,
}

impl Tiles {
    fn new(rows: &[f64], stride: usize) -> Tiles {
        let (mut at, mut of) = (Vec::with_capacity(stride.div_ceil(TILE)), Vec::new());
        for c in (0..stride).step_by(TILE) {
            let mut each = rows.chunks_exact(stride).map(|r| &r[c..(c + TILE).min(stride)]);
            let first = each.next().expect("a block has a frame");
            let one = each.all(|r| r.iter().zip(first).all(|(x, y)| x.to_bits() == y.to_bits()));
            at.push((of.len() as u32, one));
            match one {
                true => of.extend_from_slice(first),
                false => rows.chunks_exact(stride).for_each(|r| of.extend_from_slice(&r[c..(c + TILE).min(stride)])),
            }
        }
        of.shrink_to_fit();
        Tiles { at, of }
    }
}

impl Grid {
    fn new(n: usize, stride: usize) -> Grid {
        Grid { n, stride, blocks: (0..n.div_ceil(BLOCK)).map(|_| OnceLock::new()).collect(), again: BTreeMap::new() }
    }

    /// Tile `t`'s row of frame `k`.
    fn tile(&self, k: usize, t: usize) -> &[f64] {
        let b = self.blocks[k / BLOCK].get().expect("a walked block");
        let (at, one) = b.at[t];
        let w = TILE.min(self.stride - t * TILE);
        let from = at as usize + if one { 0 } else { (k % BLOCK) * w };
        &b.of[from..from + w]
    }

    /// Columns `c .. c + len` of frame `k`, put at `out`'s end.
    fn row(&self, k: usize, c: usize, len: usize, out: &mut Vec<f64>) {
        let start = out.len();
        let (mut at, end) = (c, c + len);
        while at < end {
            let t = at / TILE;
            let to = end.min((t + 1) * TILE);
            out.extend_from_slice(&self.tile(k, t)[at - t * TILE..to - t * TILE]);
            at = to;
        }
        for (i, v) in self.again.range(c..end) {
            out[start + i - c] = v[k];
        }
    }

    /// Column `c`, a number a frame.
    fn column(&self, c: usize) -> impl Iterator<Item = f64> {
        let again = self.again.get(&c);
        (0..self.n).map(move |k| again.map_or_else(|| self.tile(k, c / TILE)[c % TILE], |v| v[k]))
    }
}

/// Item `it`'s rows from the frames' (its values from column `c`; `pick`: those of its values alone), each frame's or the
/// frame its `remap` names; held once by its `held` test.
fn col_rows(grid: &Grid, c: usize, it: &Item, pick: Option<&Vec<usize>>) -> Col {
    let n = grid.n;
    let mut rows = Vec::<f64>::with_capacity(n * it.row);
    let mut whole = Vec::new();
    for k in 0..n {
        let kk = it.remap.as_ref().map_or(k, |m| m[k]);
        match pick {
            Some(p) => {
                whole.clear();
                grid.row(kk, c, p.iter().max().map_or(0, |j| j + 1), &mut whole);
                rows.extend(p.iter().map(|&j| whole[j]));
            }
            None => grid.row(kk, c, it.row, &mut rows),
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

/// Every value of a plan's rows that comes of a property.
pub fn sources(plan: &Plan) -> impl Iterator<Item = &Src> {
    let lights = plan.lights.iter().flat_map(|l| {
        l.color.iter().chain([&l.energy, &l.size, &l.size_y, &l.spot_size, &l.spot_blend, &l.radius])
    });
    plan.tints
        .iter()
        .map(|t| &t.value)
        .chain(plan.lit_meshes.iter().flat_map(|m| m.attrs.iter().flat_map(|a| &a.value)))
        .chain(lights)
        .chain(plan.lit_cameras.iter().flat_map(|c| &c.values))
        .chain(plan.sockets.iter().flat_map(|s| &s.values))
}

/// Asks for a large zeroed buffer's pages in huge ones: a page fault per 4 KiB otherwise.
pub fn huge<T>(v: &mut [T]) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    const PAGE: usize = 4096;
    let (a, len) = (v.as_mut_ptr() as usize, size_of_val(v));
    let (from, to) = (a.next_multiple_of(PAGE), (a + len) & !(PAGE - 1));
    if to > from {
        // SAFETY: whole pages within the buffer; the advice changes no byte of them, and its refusal is harmless.
        unsafe { madvise(from as *mut _, to - from, MADV_HUGEPAGE) };
    }
}

fn number(v: usize) -> Value {
    Value::from(v)
}

/// Computes `plan`'s rows from `frames` into memory and patches `doc` (the bake's document the plan was made of): every
/// record the walk makes is rewritten, the rest kept. Each frame is evaluated once, frames in parallel, every row in
/// 64 bits and stored in 32. `clip`: the clip stage's search fed each frame it is live on (its live frames outside the
/// bake evaluated for it alone); its keys make the `camera_clip` rows. `want`: the walk leaves out the records that never
/// show (nodes with their `shown` and `morphs`, by-frame objects, lit meshes, lights, the armatures no record left
/// names) and the lit morph rows of blocks that never move.
pub fn rows<F: Frames>(
    plan: &Plan,
    scene: &Scene,
    frames: &F,
    doc: &mut Value,
    want: Option<&Candidates>,
    clip: Option<Searcher>,
) -> Result<Walked> {
    let n = plan.frames;
    let mut out = Walked::default();
    let layout = frames.layout();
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
    for s in sources(plan) {
        match s {
            Src::Unfed(why) => bail!("{why}"),
            Src::Slot(i) => ensure!(*i < probe.slots.len(), "the plan reads slot {i}; the frames have {}", probe.slots.len()),
            Src::Const(_) => {}
        }
    }
    // a world-space mesh moves by its motion since frame0
    let mut st = frames.state();
    frames.frame(&mut st, plan.frame0, &mut probe)?;
    let w0inv = plan.nodes.iter().map(|nd| nd.world.then(|| gl(&probe.matrix_world[nd.object]).inverse())).collect();
    let key_blocks: Vec<usize> = probe.shape_keys.iter().map(Vec::len).collect();
    drop((probe, st));

    let (mut items, cols, mut stride) = items(plan);
    let shown_at = stride;
    stride = (stride + want.map_or(0, |w| w.objects.len())).max(1);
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
    let ctx = Ctx { plan, arm, cam, focus_arm, point_pos, w0inv, cols, bf_curve };

    // pass 1, the walk: every frame's rows (the joints of the armatures it needs, the rest in a scratch row a frame),
    // its shown candidates and moving shape keys, the clip's search on it, the by-frame meshes on it. Blocks of frames
    // are handed out in order; their by-frame meshes are stored in that order as the blocks finish.
    let t0 = Instant::now();
    let fps = scene.scene.fps as f64 / scene.scene.fps_base;
    let makers: Vec<Option<byframe::Maker>> = plan
        .by_frame
        .iter()
        .map(|b| match b.make {
            Make::Nothing(_) => Ok(None),
            _ => byframe::Maker::new(b, fps).map(Some).with_context(|| format!("by-frame mesh '{}'", b.name)),
        })
        .collect::<Result<_>>()?;
    let mut grid = Grid::new(n, stride);
    // per block, each armature's joints
    let posed: Vec<OnceLock<Vec<Joints>>> = grid.blocks.iter().map(|_| OnceLock::new()).collect();
    let (t_frames, t_rows) = (AtomicU64::new(0), AtomicU64::new(0));
    let (t_meshes, t_store) = (AtomicU64::new(0), AtomicU64::new(0));
    let moving = Mutex::new(key_blocks.iter().map(|&b| vec![false; b]).collect::<Vec<_>>());
    let sref = clip.as_ref();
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
    let beside = if plan.rows_only { vec![Vec::new(); n] } else { frames.beside(&(0..n).map(|k| plan.frame0 + k as f64).collect::<Vec<_>>())? };
    {
        let next = AtomicUsize::new(0);
        let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let worker = || -> Result<()> {
            let (mut fr, mut st) = (frames.new_frame(), frames.state());
            let mut prev = None;
            let mut cl = sref.map(Searcher::local);
            let mut mv: Vec<Vec<bool>> = key_blocks.iter().map(|&b| vec![false; b]).collect();
            let mut works: Vec<Option<byframe::Work>> = makers.iter().map(|_| None).collect();
            let mut rows = vec![0f64; BLOCK * stride];
            loop {
                if failed.lock().expect("a thread failed").is_some() {
                    return Ok(());
                }
                let blk = next.fetch_add(1, Relaxed);
                if blk >= posed.len() {
                    return Ok(());
                }
                let mut joints: Vec<Joints> = plan.armatures.iter().map(|_| Joints::default()).collect();
                let k0 = blk * BLOCK;
                let k1 = (k0 + BLOCK).min(n);
                let rows = &mut rows[..(k1 - k0) * stride];
                rows.fill(0.0);
                let mut fms: Vec<Vec<FrameMesh>> = makers
                    .iter()
                    .map(|m| if m.is_some() { (k0..k1).map(|_| FrameMesh::default()).collect() } else { Vec::new() })
                    .collect();
                for k in k0..k1 {
                    let t = ThreadClock::now();
                    let f = plan.frame0 + k as f64;
                    match cuts {
                        Some(c) => frames.frame_shown(c, &mut st, &mut prev, &beside[k], f, &mut fr)?,
                        None => frames.frame(&mut st, f, &mut fr)?,
                    }
                    if !beside[k].is_empty() {
                        frames.place(&mut st, &beside[k], f, &mut fr)?;
                    }
                    t_frames.fetch_add(t.ns(), Relaxed);
                    let t = ThreadClock::now();
                    let r = &mut rows[(k - k0) * stride..(k - k0 + 1) * stride];
                    // frame 0 always: an armature whose meshes never show has a row too
                    frame_rows(&ctx, &fr, k, r, &mut joints, |a| k == 0 || prev.as_ref().is_none_or(|e| e.skins(a)));
                    if let Some(m) = want {
                        for (j, &o) in m.objects.iter().enumerate() {
                            r[shown_at + j] = !fr.hide_render[o] as u8 as f64;
                        }
                        for (seen, v) in mv.iter_mut().zip(&fr.shape_keys) {
                            for (s, &x) in seen.iter_mut().zip(v) {
                                *s |= x != 0.0;
                            }
                        }
                    }
                    t_rows.fetch_add(t.ns(), Relaxed);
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
                    t_meshes.fetch_add(t.ns(), Relaxed);
                }
                assert!(grid.blocks[blk].set(Tiles::new(rows, stride)).is_ok(), "a block is walked once");
                assert!(posed[blk].set(joints).is_ok(), "a block is walked once");
                if want.is_some() {
                    let mut all = moving.lock().expect("a thread failed");
                    for (a, b) in all.iter_mut().zip(mv.iter()) {
                        for (x, &y) in a.iter_mut().zip(b) {
                            *x |= y;
                        }
                    }
                }
                let t = ThreadClock::now();
                sink.submit(blk, k0, fms, &plan.by_frame)?;
                t_store.fetch_add(t.ns(), Relaxed);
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
    if let Some(c) = cuts {
        out.times.share = c.steps.load(Relaxed) as f64 / (c.frames.load(Relaxed).max(1) * c.whole.max(1)) as f64;
    }
    out.times.frames = n;
    // the live frames outside the bake's clip: evaluated for the search alone
    if let Some(c) = sref {
        let extra: Vec<i64> = c
            .frames()
            .filter(|&f| {
                let k = f as f64 - plan.frame0;
                !(k >= 0.0 && k.fract() == 0.0 && (k as usize) < n)
            })
            .collect();
        out.times.extra = extra.len();
        out.times.frames += extra.len();
        extra.par_iter().try_for_each_init(
            || (frames.new_frame(), frames.state(), c.local()),
            |(fr, st, l), &f| -> Result<()> {
                let t = ThreadClock::now();
                frames.frame(st, f as f64, fr)?;
                t_frames.fetch_add(t.ns(), Relaxed);
                c.frame(l, fr, f as f64)
            },
        )?;
    }
    let seconds = |t: AtomicU64| t.into_inner() as f64 * 1e-9;
    (out.times.frames_cpu, out.times.rows_cpu) = (seconds(t_frames), seconds(t_rows));
    (out.times.meshes_cpu, out.times.store_cpu) = (seconds(t_meshes), seconds(t_store));
    out.times.walk = t0.elapsed().as_secs_f64();

    // the clip's keys: the camera_clip rows of the cameras whose data it keyed (each frame: the last key at or
    // before it, the first one's before it: known once every frame is searched)
    let t = Instant::now();
    out.clip = clip.map(Searcher::finish).transpose()?;
    if let Some(c) = &out.clip {
        let keys = c.data_keys();
        for (i, cam) in plan.cameras.iter().enumerate() {
            let data = scene.objects[cam.object].data.as_deref().unwrap_or("");
            if let Some(k) = keys.get(data) {
                let col = ctx.cols.cameras[i] + 15;
                let starts = (0..n).map(|kk| Ok(walk::clip_start_at(k, plan.frame0 + kk as f64)? as f64)).collect::<Result<_>>()?;
                grid.again.insert(col, starts);
            }
        }
    }
    out.times.clip = t.elapsed().as_secs_f64();

    // membership: which candidates show, which shape key blocks move; the records that never show are left out
    let t = Instant::now();
    let moving = moving.into_inner().expect("a thread failed");
    let shows = |o: usize| grid.column(o).any(|x| x != 0.0);
    let none = vec![-1i64; n];
    let mut dropped: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut drop_rec: Vec<(Vec<Seg>, String)> = Vec::new();
    let mut kept_by_frame = vec![true; plan.by_frame.len()];
    let mut kept_lit = vec![true; plan.lit_meshes.len()];
    let mut live_blocks: Vec<Option<Vec<usize>>> = vec![None; plan.lit_meshes.len()];
    let mut kept_arm = vec![true; plan.armatures.len()];
    if let Some(m) = want {
        out.shows = (0..m.objects.len()).into_par_iter().map(|j| ranges(grid.column(shown_at + j).map(|x| x != 0.0))).collect();
        out.live = m.shape_keys.iter().map(|&k| (0..moving[k].len()).filter(|&b| moving[k][b]).collect()).collect();

        let mut drop = |recs: &[Vec<Seg>], name: &str, keys: Vec<String>| {
            dropped.extend(keys);
            for rec in recs {
                drop_rec.push((rec.clone(), name.to_string()));
            }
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
            drop(&recs, &nd.name, keys);
        }
        for (i, b) in plan.by_frame.iter().enumerate() {
            // hide_render off on some frame (its scratch columns: matrix, hide, watch)
            let c = ctx.cols.by_frame[i];
            let over = made[i].as_ref().is_some_and(|m| m.over);
            if over {
                out.over.push(b.name.clone());
            }
            if b.bake_bin && (over || !grid.column(c + 16).any(|x| x == 0.0)) {
                drop(&[vec![key("by_frame")]], &b.name, vec![format!("by_frame/{}", b.name)]);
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
                    grid.column(c).any(|x| x != 0.0)
                        && lit_frames(&made[bi], &none).iter().any(|&g| g >= 0)
                }
            };
            if !on {
                let mut keys: Vec<String> = ["shown", "matrix", "morph_values"].iter().map(|s| format!("lit.meshes/{}/{s}", lm.name)).collect();
                keys.extend(lm.attrs.iter().map(|a| format!("lit.meshes/{}/object_attrs/{}", lm.name, a.key)));
                drop(&[vec![key("lit"), key("meshes")]], &lm.name, keys);
                kept_lit[i] = false;
                continue;
            }
            let rec = nav(doc, &[key("lit"), key("meshes"), Seg::Named(lm.name.clone())])?;
            if rec.get("kind").and_then(Value::as_str) == Some("skinned") {
                if let Some(a) = rec.get("armature").and_then(Value::as_str) {
                    kept_skinned.push(a.to_string());
                }
            }
            if let Some(mm) = &lm.morphs {
                live_blocks[i] = Some((0..mm.blocks.len()).filter(|&j| moving[mm.key][mm.blocks[j]]).collect());
            }
        }
        for (i, l) in plan.lights.iter().enumerate() {
            if !shows(ctx.cols.lights[i] + 21) {
                drop(&[vec![key("lit"), key("lights")]], &l.name, vec![format!("lit.lights/{}", l.name)]);
            }
        }
        // an armature stays when a node or a skinned lit mesh that stays names it
        let named: Vec<String> = doc
            .arr_at("nodes", "the bake")?
            .iter()
            .filter(|e| e.get("name").and_then(Value::as_str).is_some_and(|nm| kept_nodes.contains(&nm)))
            .filter_map(|e| e.get("armature").and_then(Value::as_str).map(str::to_string))
            .chain(kept_skinned)
            .collect();
        for (i, a) in plan.armatures.iter().enumerate() {
            if !named.contains(&a.name) {
                kept_arm[i] = false;
                drop_rec.push((vec![key("armatures")], a.name.clone()));
            }
        }
    }

    for (i, (b, m)) in plan.by_frame.iter().zip(&made).enumerate() {
        match (m, &b.make) {
            (Some(m), _) if m.ties > 0 => out.notes.push(format!(
                "by-frame curve '{}': {} cap(s) at a height tie on {} frame(s): Blender's triangulation of those flat caps may be another",
                b.name, m.ties, m.tie_frames
            )),
            (None, Make::Nothing(Some(why))) => {
                let c = ctx.cols.by_frame[i];
                let drawn = grid.column(c + 17).any(|x| x != 0.0);
                ensure!(!drawn, "the surface of '{}' cannot be made: {why}", b.name);
            }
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
        let f = lit_frames(&made[i], &none);
        let sh = ctx.cols.lit[li].1;
        grid.again.insert(sh, f.iter().map(|&g| (g >= 0) as u8 as f64).collect());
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
    // the joints of the armatures that stay, one after another
    let mut posed: Vec<Vec<Joints>> = posed.into_iter().map(|b| b.into_inner().expect("every block is walked")).collect();
    let kept = |i: &usize| kept_arm[*i];
    let mut bin: Vec<f32> = Vec::with_capacity(posed.iter().flat_map(|b| (0..b.len()).filter(kept).map(|i| b[i].rows.len())).sum());
    let mut joints_at = vec![(0, Vec::new()); plan.armatures.len()];
    for i in (0..plan.armatures.len()).filter(kept) {
        let at = bin.len();
        let mut runs: Vec<[usize; 2]> = Vec::new();
        for b in &mut posed {
            let j = std::mem::take(&mut b[i]);
            bin.extend_from_slice(&j.rows);
            for k in j.frames {
                match runs.last_mut() {
                    Some(r) if r[1] == k => r[1] += 1,
                    _ => runs.push([k, k + 1]),
                }
            }
        }
        joints_at[i] = (at, runs);
    }
    drop(posed);

    // pass 2: the rest in the document's order after the joints, each held once or not by its own values
    let mut marks: Vec<Value> = Vec::new();
    for (i, a) in plan.armatures.iter().enumerate().filter(|(i, _)| kept_arm[*i]) {
        let (at, runs) = &joints_at[i];
        let rec = nav(doc, &[key("armatures"), Seg::Named(a.name.clone())])?;
        rec["offset"] = number(plan.base + at);
        let mut mark = vec![json!(plan.base + at), json!(a.bones.len() * 12), json!(format!("armature:{}", a.name))];
        if *runs != [[0, n]] {
            rec["runs"] = json!(runs);
            mark.push(json!(runs));
        }
        marks.push(mark.into());
    }
    // the lit morphs that stay: their live blocks' names, and value rows for those alone
    let mut picks: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
    for (i, lm) in plan.lit_meshes.iter().enumerate() {
        let (Some(live), Some(mm)) = (&live_blocks[i], &lm.morphs) else { continue };
        let key_name = format!("lit.meshes/{}/morph_values", lm.name);
        let sk = &scene.shape_keys[mm.key];
        let rec = nav(doc, &[key("lit"), key("meshes"), Seg::Named(lm.name.clone())])?;
        if live.is_empty() {
            rec["morphs"] = Value::Null;
            dropped.insert(key_name);
            continue;
        }
        rec["morphs"]["names"] = live.iter().map(|&j| sk.blocks[mm.blocks[j]].name.as_str()).collect();
        if live.len() != mm.blocks.len() {
            picks.insert(key_name, live.clone());
        }
    }
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| !dropped.contains(&items[i].key)).collect();
    order.sort_by_key(|&i| items[i].order); // stable: equal orders keep the plan's
    let mut node_shown: Vec<(usize, usize)> = Vec::new();
    for &ii in &order {
        if let Some(p) = picks.get(&items[ii].key) {
            items[ii].row = p.len();
        }
    }
    let (grid, items) = (&grid, &items);
    for chunk in order.chunks(COLS_AT_ONCE) {
        let gathered: Vec<Option<Col>> = chunk
            .par_iter()
            .map(|&ii| match items[ii].fill {
                Fill::Col(c) => Some(col_rows(grid, c, &items[ii], picks.get(&items[ii].key))),
                Fill::Geometry(_) => None,
            })
            .collect();
        // by an eighth at most, not twofold: this is the largest thing a build holds
        let more: usize = gathered.iter().map(|c| if let Some(Col::Rows { f32s, .. }) = c { f32s.len() } else { 0 }).sum();
        if bin.capacity() - bin.len() < more {
            bin.reserve_exact(more.max(bin.len() / 8));
        }
        for (&ii, col) in chunk.iter().zip(gathered) {
            let it = &items[ii];
            let (rows, still) = match (&it.fill, col) {
                (Fill::Geometry(name), _) => {
                    let i = plan.by_frame.iter().position(|b| &b.name == name).expect("a plan's own");
                    let rec = nav(doc, &[key("by_frame"), Seg::Named(name.clone())])?;
                    let Some(m) = &made[i] else { continue };
                    let mut put = |arrays: &[Vec<f32>]| -> Vec<usize> {
                        arrays.iter().map(|a| {
                            let at = plan.base + bin.len();
                            bin.extend_from_slice(a);
                            at
                        }).collect()
                    };
                    let (v_at, t_at) = (put(&m.bb_verts), put(&m.bb_tris));
                    rec["geoms"] = m.bb_geoms.iter().map(|g| json!([v_at[g[0]], g[1], t_at[g[2]], g[3]])).collect();
                    rec["frames"] = m.bb_frames.clone().into();
                    continue;
                }
                (_, Some(Col::Ones)) => {
                    if let Patch::Field { path, field } = &it.patch {
                        nav(doc, path)?[*field] = Value::Null;
                    }
                    continue;
                }
                (_, Some(Col::Rows { f32s, still })) => (f32s, still),
                (_, None) => unreachable!("a column's rows are gathered"),
            };
            let offset = plan.base + bin.len();
            bin.extend_from_slice(&rows);
            if !still {
                marks.push(match &it.scope {
                    Some(s) => json!([offset, it.row, s]),
                    None => json!([offset, it.row]),
                });
            }
            match &it.patch {
                Patch::Rec { path, frames } => {
                    let r = nav(doc, path)?;
                    r["offset"] = number(offset);
                    if *frames {
                        r["frames"] = number(if still { 1 } else { n });
                    }
                }
                Patch::Field { path, field } => nav(doc, path)?[*field] = number(offset),
                Patch::NodeShown { node } => node_shown.push((*node, offset)),
            }
        }
    }
    node_shown.sort_unstable();
    doc["shown"] = node_shown.iter().map(|&(i, off)| json!({"name": plan.nodes[i].name, "offset": off})).collect();
    for (i, s) in plan.shows.iter().enumerate() {
        let c = ctx.cols.shows[i];
        let path = match s.list {
            ShowsList::Objects => vec![key("objects"), Seg::Named(s.name.clone())],
            ShowsList::Blocks => vec![key("blocks"), Seg::Named(s.name.clone())],
            ShowsList::LeftOut => vec![key("lit"), key("left_out"), Seg::Named(s.name.clone())],
        };
        nav(doc, &path)?["shows"] = json!(ranges(grid.column(c).map(|x| x != 0.0)));
    }
    for (path, name) in &drop_rec {
        let list = nav(doc, path)?.as_array_mut().ok_or_else(|| anyhow!("the bake: {path:?} is not a list"))?;
        list.retain(|e| e.get("name").and_then(Value::as_str) != Some(name.as_str()));
    }
    doc["per_frame"] = marks.into();
    out.lit = plan.by_frame.iter().zip(made).enumerate().filter(|(_, (b, _))| b.lit).filter_map(|(_, (b, m))| {
        m.map(|m| (b.name.clone(), LitPart { bytes: m.lit_part, geoms: m.lit_geoms, frames: m.lit_frames, slots: m.lit_slots }))
    }).collect();
    out.bin = bin;
    out.times.layout = t.elapsed().as_secs_f64();
    Ok(out)
}

/// A by-frame lit mesh's geometry per frame (-1: none).
fn lit_frames<'a>(made: &'a Option<Made>, none: &'a [i64]) -> &'a [i64] {
    made.as_ref().map_or(none, |m| &m.lit_frames)
}
