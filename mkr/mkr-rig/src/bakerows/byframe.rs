//! The by-frame meshes: an object baked whole on every frame it shows (specs/bake.md (c)), made here from the frame's
//! values by the pieces that make them (`curvemesh::Tube` for a bevelled curve, `meshcache` for a mesh played from a
//! point cache), stored as the bake stores them:
//!
//! - bake.bin (`bake.py` `Flex`, `_mesh_arrays`): per geometry its vertices `[v, 6]` (position, unit normal, in the
//!   world, glTF's axes: `(p W₃ᵀ + t) Aᵀ`, `n W₃⁻¹ Aᵀ` normalised) and triangles `[t, 4]` (three vertex indices and
//!   the material index, as floats). Vertex normals (`POINT` domain): a vertex each; corner normals (`CORNER`): a
//!   vertex per triangle corner. Nothing on a frame the object is `hide_render`; an empty geometry on a frame its
//!   matrix is scaled to nothing. A frame whose arrays both equal the last stored geometry's shows that one; else a
//!   triangle array equal to the last stored one is shared, the vertices stored anew.
//! - lit.bin (`bake_lit.py` `_Flex`, `_geom`): per geometry `position`, `normal` (object space, glTF's axes; the
//!   normal normalised), triangles (u32, grouped by material) and slot runs; Blender's corners of one vertex with the
//!   same normal one vertex (`CORNER`), vertices in Blender's order then their first corner's. Nothing on a frame
//!   the object is not shown (`hide_render`, or `always`) or is scaled to nothing. A frame whose arrays all equal the
//!   last stored geometry's shows that one; else each array equal to the last one's is shared. The geometries of
//!   one object are one part of lit.bin (arrays 16-byte aligned from the part's start).
//!
//! An object neither piece makes (text, another modifier, a mesh without its dump, materials that read more than
//! positions and normals) keeps the source bake's geometry and frames ([`Make::Copy`]).

use std::sync::Arc;

use anyhow::{bail, ensure, Result};

use super::json::J;
use super::plan::Src;
use crate::curvemesh::{self, Tube};
use crate::math::{DMat3, DMat4, DVec3};
use crate::meshcache::{Mesh, MeshCache, Normals, NormalsDomain, Settings, Values};

/// bake.py's cap: floats one object may add to bake.bin.
pub const BAKE_BIN_CAP: usize = 50_000_000;
/// bake_lit.py's cap: bytes one object may add to lit.bin.
pub const LIT_CAP: usize = 256_000_000;
/// The mesh cache's animated settings, in [`Make::Cache`]'s `values` order.
pub const CACHE_VALUES: [&str; 6] = ["frame_start", "frame_scale", "eval_frame", "eval_time", "eval_factor", "factor"];

/// How a by-frame object's mesh is made.
#[derive(Debug, Clone)]
pub enum Make {
    /// A bevelled curve: its control points from `Frame::curves`, its bevel depth.
    Tube { tube: Tube, depth: Src },
    /// A mesh played from a point cache: its dump, its modifier's settings (the file's path as found), the settings
    /// the frames animate ([`CACHE_VALUES`]).
    Cache { mesh: Arc<Mesh>, settings: Settings, values: [Src; 6] },
    /// Neither: the source bake's geometry and frames lists are kept (why). `lit_frames`: its lit `frames`.
    Copy { why: String, lit_frames: Option<Vec<i64>> },
}

/// A by-frame object.
#[derive(Debug, Clone)]
pub struct ByFrame {
    pub name: String,
    pub object: usize,
    /// bake.bin holds it (`by_frame[]`).
    pub bake_bin: bool,
    /// The lit section holds it (a by-frame `lit.meshes[]` record).
    pub lit: bool,
    /// Shown in the lit section whatever `hide_render` says.
    pub always: bool,
    pub make: Make,
    /// Where its bake.bin geometry goes (the source's offset).
    pub order: u64,
}

impl ByFrame {
    /// The values a frame gives it beyond its matrix and visibility (columns of a frame's scratch row).
    pub(crate) fn inputs(&self) -> usize {
        match &self.make {
            Make::Tube { tube, .. } => 1 + 4 * tube.points(),
            Make::Cache { .. } => 6,
            Make::Copy { .. } => 0,
        }
    }
}

/// What one object's frames made.
#[derive(Debug, Default)]
pub(crate) struct Made {
    pub bb_frames: Vec<i64>,
    /// `[vertex array, vertices, triangle array, triangles]`.
    pub bb_geoms: Vec<[usize; 4]>,
    pub bb_verts: Vec<Vec<f32>>,
    pub bb_tris: Vec<Vec<f32>>,
    pub lit_frames: Vec<i64>,
    /// Its lit.bin part, and its geometries' records (offsets from the part's start).
    pub lit_part: Vec<u8>,
    pub lit_geoms: Vec<J>,
    /// Caps whose triangulation may be another than Blender's (curvemesh's height ties), and frames with one.
    pub ties: usize,
    pub tie_frames: usize,
}

/// One frame's mesh, in both forms.
#[derive(Default)]
pub(crate) struct FrameMesh {
    bb: bool,
    bb_v: Vec<f32>,
    bb_t: Vec<f32>,
    lit: bool,
    pos: Vec<f32>,
    nor: Vec<f32>,
    tri: Vec<u32>,
    ties: usize,
}

/// A thread's scratch for one object ([`Maker::work`]).
pub(crate) struct Work {
    tube: Option<curvemesh::Work>,
    normals: Option<crate::meshcache::NormalsWork>,
    p: Vec<[f32; 3]>,
    n: Vec<[f32; 3]>,
    cn: Vec<DVec3>,
    t: Vec<[u32; 3]>,
    points: Vec<[f64; 4]>,
    /// Per corner (or vertex) its vertex in the stored mesh; per stored vertex its first corner (or vertex).
    rank: Vec<u32>,
    first: Vec<u32>,
}

/// What a frame gives one object, read off its scratch row: matrix, hide_render, lit shown, inputs.
pub(crate) struct Row<'a> {
    pub matrix: DMat4,
    pub hide: bool,
    pub watch: bool,
    /// The scene frame.
    pub frame: f64,
    pub inputs: &'a [f64],
}

/// The static per-mesh data of a cache: vertex → corners (ascending), corner → vertex.
struct CacheParts<'a> {
    player: MeshCache<'a>,
    normals: Normals,
    domain: NormalsDomain,
    corners_of: Vec<u32>,
    corners_at: Vec<u32>,
}

fn gl3(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

fn unit(n: [f64; 3]) -> [f64; 3] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
    [n[0] / l, n[1] / l, n[2] / l]
}

/// What makes one by-frame object's frames: the object, and a point cache's playback and normals.
pub(crate) struct Maker<'a> {
    bf: &'a ByFrame,
    cache: Option<CacheParts<'a>>,
}

impl<'a> Maker<'a> {
    /// `fps` the scene's. A copied object ([`Make::Copy`]) is an `Err`.
    pub(crate) fn new(bf: &'a ByFrame, fps: f64) -> Result<Maker<'a>> {
        let cache = match &bf.make {
            Make::Cache { mesh, settings, .. } => {
                let file = crate::meshcache::PointCache::open(&settings.file, settings.format)?;
                let player = MeshCache::new(mesh, settings.clone(), file, fps)?;
                let normals = Normals::new(mesh)?;
                let domain = normals.domain();
                if domain == NormalsDomain::Face {
                    bail!("by-frame mesh '{}': face normals (flat shading) are not implemented", bf.name);
                }
                let nv = mesh.vertex_count();
                let mut count = vec![0u32; nv + 1];
                for &v in &mesh.corner_verts {
                    count[v as usize + 1] += 1;
                }
                for v in 0..nv {
                    count[v + 1] += count[v];
                }
                let mut fill = count.clone();
                let mut corners_at = vec![0u32; mesh.corner_verts.len()];
                for (c, &v) in mesh.corner_verts.iter().enumerate() {
                    corners_at[fill[v as usize] as usize] = c as u32;
                    fill[v as usize] += 1;
                }
                Some(CacheParts { player, normals, domain, corners_of: count, corners_at })
            }
            Make::Tube { .. } => None,
            Make::Copy { .. } => bail!("'{}' is copied, not made", bf.name),
        };
        Ok(Maker { bf, cache })
    }

    /// A thread's scratch.
    pub(crate) fn work(&self) -> Work {
        let (bf, cache) = (self.bf, &self.cache);
        Work {
            tube: match &bf.make {
                Make::Tube { tube, .. } => Some(tube.work()),
                _ => None,
            },
            normals: cache.as_ref().map(|c| c.normals.work()),
            p: match (&bf.make, cache) {
                (Make::Tube { tube, .. }, _) => vec![[0.0; 3]; tube.max_vertices()],
                (_, Some(c)) => vec![[0.0; 3]; c.player.mesh().vertex_count()],
                _ => Vec::new(),
            },
            n: match &bf.make {
                Make::Tube { tube, .. } => vec![[0.0; 3]; tube.max_vertices()],
                _ => Vec::new(),
            },
            cn: cache.as_ref().map_or(Vec::new(), |c| vec![DVec3::ZERO; c.player.mesh().corner_count()]),
            t: match (&bf.make, cache) {
                (Make::Tube { tube, .. }, _) => vec![[0; 3]; tube.max_triangles()],
                (_, Some(c)) => vec![[0; 3]; c.normals.triangle_count()],
                _ => Vec::new(),
            },
            points: match &bf.make {
                Make::Tube { tube, .. } => vec![[0.0; 4]; tube.points()],
                _ => Vec::new(),
            },
            rank: Vec::new(),
            first: Vec::new(),
        }
    }

    /// The object's mesh on one frame (`r`), in both forms as far as each is wanted, into `fm`.
    pub(crate) fn frame(&self, r: &Row, w: &mut Work, fm: &mut FrameMesh) -> Result<()> {
        frame_mesh(self.bf, self.cache.as_ref(), r, w, fm)
    }
}

/// One object's frames stored in their order as the bake stores them ([`Store::push`] frame after frame, from 0).
pub(crate) struct Store {
    made: Made,
    /// The last stored lit geometry; per stored lit geometry its arrays' offsets in the part and their lengths
    /// (pos, nor floats; tri u32s).
    lit_last: Option<usize>,
    lit_at: Vec<[usize; 3]>,
    lit_counts: Vec<[usize; 3]>,
    bb_size: usize,
}

impl Store {
    pub(crate) fn new(n: usize) -> Store {
        Store {
            made: Made { bb_frames: vec![-1; n], lit_frames: vec![-1; n], ..Made::default() },
            lit_last: None,
            lit_at: Vec::new(),
            lit_counts: Vec::new(),
            bb_size: 0,
        }
    }

    /// Frame `k`'s mesh: shown by the last stored geometry when equal, else stored (its arrays taken from `fm`).
    pub(crate) fn push(&mut self, bf: &ByFrame, k: usize, fm: &mut FrameMesh) -> Result<()> {
        let made = &mut self.made;
        if fm.ties > 0 {
            made.ties += fm.ties;
            made.tie_frames += 1;
        }
        if fm.bb {
            let same = made.bb_geoms.last().is_some_and(|&[vi, _, ti, _]| made.bb_verts[vi] == fm.bb_v && made.bb_tris[ti] == fm.bb_t);
            if same {
                made.bb_frames[k] = made.bb_geoms.len() as i64 - 1;
            } else {
                let ti = match made.bb_tris.last() {
                    Some(t) if *t == fm.bb_t => made.bb_tris.len() - 1,
                    _ => {
                        self.bb_size += fm.bb_t.len();
                        made.bb_tris.push(std::mem::take(&mut fm.bb_t));
                        made.bb_tris.len() - 1
                    }
                };
                let nt = made.bb_tris[ti].len() / 4;
                self.bb_size += fm.bb_v.len();
                let nv = fm.bb_v.len() / 6;
                made.bb_verts.push(std::mem::take(&mut fm.bb_v));
                made.bb_geoms.push([made.bb_verts.len() - 1, nv, ti, nt]);
                made.bb_frames[k] = made.bb_geoms.len() as i64 - 1;
                if self.bb_size > BAKE_BIN_CAP {
                    bail!("by-frame mesh '{}': over bake.bin's cap ({} MB): left out by Blender's bake, not implemented",
                        bf.name, BAKE_BIN_CAP * 4 / 1_000_000);
                }
            }
        }
        continue_lit(bf, made, fm, k, &mut self.lit_last, &mut self.lit_at, &mut self.lit_counts)
    }

    pub(crate) fn finish(self) -> Made {
        self.made
    }
}

/// The lit section's part of frame k: shared with the last stored geometry when all its arrays are equal, else a
/// new geometry whose arrays equal to the last one's are shared.
fn continue_lit(
    bf: &ByFrame,
    made: &mut Made,
    fm: &FrameMesh,
    k: usize,
    last: &mut Option<usize>,
    at: &mut Vec<[usize; 3]>,
    counts: &mut Vec<[usize; 3]>,
) -> Result<()> {
    if !fm.lit {
        return Ok(());
    }
    let part = &mut made.lit_part;
    let read_f32 = |part: &[u8], off: usize, len: usize| -> Vec<f32> {
        bytemuck::cast_slice::<u8, f32>(&part[off..off + 4 * len]).to_vec()
    };
    let same = |part: &[u8], j: usize, a: usize| -> bool {
        match *last {
            None => false,
            Some(g) => {
                let (off, len) = (at[g][a], counts[g][a]);
                let want = match a {
                    0 => fm.pos.len(),
                    1 => fm.nor.len(),
                    _ => fm.tri.len(),
                };
                if len != want {
                    return false;
                }
                let _ = j;
                match a {
                    0 => read_f32(part, off, len) == fm.pos,
                    1 => read_f32(part, off, len) == fm.nor,
                    _ => bytemuck::cast_slice::<u8, u32>(&part[off..off + 4 * len]) == fm.tri.as_slice(),
                }
            }
        }
    };
    let eq = [same(part, 0, 0), same(part, 0, 1), same(part, 0, 2)];
    if eq == [true; 3] {
        made.lit_frames[k] = made.lit_geoms.len() as i64 - 1;
        return Ok(());
    }
    let mut offs = [0usize; 3];
    for (a, o) in offs.iter_mut().enumerate() {
        if eq[a] {
            *o = at[last.unwrap()][a];
            continue;
        }
        let pad = (16 - part.len() % 16) % 16;
        part.extend(std::iter::repeat_n(0u8, pad));
        *o = part.len();
        match a {
            0 => part.extend_from_slice(bytemuck::cast_slice(&fm.pos)),
            1 => part.extend_from_slice(bytemuck::cast_slice(&fm.nor)),
            _ => part.extend_from_slice(bytemuck::cast_slice(&fm.tri)),
        }
    }
    let nv = fm.pos.len() / 3;
    let nt = fm.tri.len() / 3;
    let spec = |off: usize| J::Obj(vec![("offset".into(), J::int(off as u64)), ("comp".into(), J::int(3)), ("type".into(), J::str("f32"))]);
    made.lit_geoms.push(J::Obj(vec![
        ("vertices".into(), J::int(nv as u64)),
        ("attributes".into(), J::Obj(vec![("position".into(), spec(offs[0])), ("normal".into(), spec(offs[1]))])),
        ("triangles".into(), J::Obj(vec![("offset".into(), J::int(offs[2] as u64)), ("count".into(), J::int(nt as u64))])),
        ("slots".into(), J::Arr(vec![J::Arr(vec![J::int(0), J::int(0), J::int(nt as u64)])])),
    ]));
    at.push(offs);
    counts.push([fm.pos.len(), fm.nor.len(), fm.tri.len()]);
    *last = Some(at.len() - 1);
    made.lit_frames[k] = made.lit_geoms.len() as i64 - 1;
    if part.len() > LIT_CAP {
        bail!("by-frame mesh '{}': over lit.bin's cap ({} MB): left out by Blender's bake, not implemented",
            bf.name, LIT_CAP / 1_000_000);
    }
    Ok(())
}

/// Frame k's mesh of one object, in both forms, as far as each is wanted.
fn frame_mesh(bf: &ByFrame, cache: Option<&CacheParts>, r: &Row, w: &mut Work, fm: &mut FrameMesh) -> Result<()> {
    fm.bb = false;
    fm.lit = false;
    fm.ties = 0;
    let want_bb = bf.bake_bin && !r.hide;
    let want_lit = bf.lit && r.watch;
    if !want_bb && !want_lit {
        return Ok(());
    }
    let m3 = DMat3::from_mat4(r.matrix);
    let flat = m3.determinant().abs() < 1e-12;
    if flat {
        // scaled to nothing: an empty geometry in bake.bin, nothing in the lit section
        if want_bb {
            fm.bb = true;
            fm.bb_v.clear();
            fm.bb_t.clear();
        }
        return Ok(());
    }
    // the mesh in object space: positions per vertex, normals per vertex (POINT) or corner (CORNER), triangles of
    // vertices (POINT) or corners (CORNER)
    let (nv, nt, point_domain) = match (&bf.make, cache) {
        (Make::Tube { tube, .. }, _) => {
            let depth = r.inputs[0];
            for (p, c) in w.points.iter_mut().zip(r.inputs[1..].chunks_exact(4)) {
                *p = [c[0], c[1], c[2], c[3]];
            }
            ensure!(tube.material() == 0, "by-frame curve '{}': a material index other than 0 is not implemented", bf.name);
            let s = tube.eval(&w.points, depth, w.tube.as_mut().expect("a tube's work"), &mut w.p, &mut w.n, &mut w.t)?;
            fm.ties = s.ties;
            (s.vertices, s.triangles, true)
        }
        (Make::Cache { values, settings, .. }, Some(c)) => {
            let mut v: Values = settings.values;
            for (i, (name, s)) in CACHE_VALUES.iter().zip(values).enumerate() {
                if !matches!(s, Src::Const(_)) {
                    v.set(name, r.inputs[i])?;
                }
            }
            c.player.positions(r.frame, &v, &mut w.p)?;
            c.normals.corner_normals(&w.p, w.normals.as_mut().expect("normals work"), &mut w.cn)?;
            c.normals.triangles(&w.p, &mut w.t)?;
            (w.p.len(), c.normals.triangle_count(), c.domain == NormalsDomain::Point)
        }
        _ => unreachable!("copied objects are not made"),
    };
    let cv: &[u32] = cache.map_or(&[], |c| &c.player.mesh().corner_verts);
    // corner normal as Blender holds it (float32)
    let cnorm = |w: &Work, c: usize| -> [f32; 3] {
        let n = w.cn[c];
        [n.x as f32, n.y as f32, n.z as f32]
    };
    if want_bb {
        fm.bb = true;
        fm.bb_v.clear();
        fm.bb_t.clear();
        let inv = m3.inverse();
        let t = r.matrix.w_axis.truncate();
        let push = |p: [f32; 3], n: [f32; 3], out: &mut Vec<f32>| {
            let p = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
            let q = m3 * p + t;
            let nn = DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
            // row vector n times W₃⁻¹: (W₃⁻¹)ᵀ n
            let m = inv.transpose() * nn;
            let q = gl3(q.to_array());
            let m = gl3(unit(m.to_array()));
            out.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32, m[0] as f32, m[1] as f32, m[2] as f32]);
        };
        if point_domain {
            for v in 0..nv {
                let n = match cache {
                    None => w.n[v],
                    Some(c) => cnorm(w, c.corners_at[c.corners_of[v] as usize] as usize),
                };
                push(w.p[v], n, &mut fm.bb_v);
            }
            for t in &w.t[..nt] {
                fm.bb_t.extend_from_slice(&[t[0] as f32, t[1] as f32, t[2] as f32, 0.0]);
            }
        } else {
            for (ti, t) in w.t[..nt].iter().enumerate() {
                for &c in t {
                    push(w.p[cv[c as usize] as usize], cnorm(w, c as usize), &mut fm.bb_v);
                }
                let b = (3 * ti) as f32;
                fm.bb_t.extend_from_slice(&[b, b + 1.0, b + 2.0, 0.0]);
            }
        }
    }
    if want_lit {
        fm.lit = true;
        fm.pos.clear();
        fm.nor.clear();
        fm.tri.clear();
        // _split: corners of one vertex with the same data are one vertex, vertices in Blender's order then their
        // first corner's
        w.first.clear();
        match cache {
            None => {
                // POINT: a vertex each (all the tube's vertices are in faces)
                for v in 0..nv {
                    w.first.push(v as u32);
                }
                for t in &w.t[..nt] {
                    fm.tri.extend_from_slice(t);
                }
            }
            Some(c) => {
                w.rank.resize(cv.len(), 0);
                for v in 0..nv {
                    let start = w.first.len();
                    for &corner in &c.corners_at[c.corners_of[v] as usize..c.corners_of[v + 1] as usize] {
                        let key = |cc: u32| cnorm(w, cc as usize).map(|x| (x + 0.0).to_bits());
                        let id = if point_domain {
                            (w.first.len() > start).then_some(start)
                        } else {
                            let kc = key(corner);
                            (start..w.first.len()).find(|&i| key(w.first[i]) == kc)
                        };
                        let id = match id {
                            Some(i) => i,
                            None => {
                                w.first.push(corner);
                                w.first.len() - 1
                            }
                        };
                        w.rank[corner as usize] = id as u32;
                    }
                }
                for t in &w.t[..nt] {
                    fm.tri.extend_from_slice(&[w.rank[t[0] as usize], w.rank[t[1] as usize], w.rank[t[2] as usize]]);
                }
            }
        }
        for &f in &w.first {
            let (p, nrm) = match cache {
                None => (w.p[f as usize], w.n[f as usize]),
                Some(_) => (w.p[cv[f as usize] as usize], cnorm(w, f as usize)),
            };
            let q = gl3([p[0] as f64, p[1] as f64, p[2] as f64]);
            let m = gl3(unit([nrm[0] as f64, nrm[1] as f64, nrm[2] as f64]));
            fm.pos.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32]);
            fm.nor.extend_from_slice(&[m[0] as f32, m[1] as f32, m[2] as f32]);
        }
    }
    Ok(())
}
