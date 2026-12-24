//! The by-frame meshes: an object baked whole on every frame it shows (specs/bake.md (c)), made here from the frame's
//! values by the pieces that make them (`curvemesh::Tube` for a bevelled curve, `meshcache` for a mesh played from a
//! point cache, `ribbonmesh::Ribbon` for a ribbon's surface, an evaluated mesh's dump for a mesh whose modifiers give
//! the same mesh on every frame), stored as the bake stores them:
//!
//! - bake.bin (`bake.py` `Flex`, `_mesh_arrays`): per geometry its vertices `[v, 6]` (position, unit normal, in the
//!   world, glTF's axes: `(p W₃ᵀ + t) Aᵀ`, `n W₃⁻¹ Aᵀ` normalised) and triangles `[t, 4]` (three vertex indices and
//!   the material slot, as floats, in Blender's triangle order). Vertex normals (`POINT` domain): a vertex each;
//!   corner normals (`CORNER`): a vertex per triangle corner. Nothing on a frame the object is `hide_render`; an
//!   empty geometry on a frame its matrix is scaled to nothing or its mesh is empty. A frame whose arrays both equal
//!   the last stored geometry's shows that one; else a triangle array equal to the last stored one is shared, the
//!   vertices stored anew.
//! - lit.bin (`bake_lit.py` `_Flex`, `_geom`): per geometry `position`, `normal` (object space, glTF's axes; the
//!   normal normalised), the attributes its materials read (a ribbon's `attr:mk_pv`, `attr:mk_s`: Blender's values,
//!   by source name), triangles (u32, grouped by material slot, stable) and slot runs `[slot, first, count]` (the
//!   slot as the object's merged list numbers it: slots in the order the frames first show them); Blender's corners
//!   of one vertex with the same normal one vertex (`CORNER`), with the same face (`FACE`), vertices in Blender's
//!   order then their first corner's. Nothing on a frame the object is not shown (`hide_render`, or `always`), is
//!   scaled to nothing or has an empty mesh (a ribbon before it grows). A frame whose arrays and slots all equal the
//!   last stored geometry's shows that one; else each array equal to the last one's is shared. The geometries of one
//!   object are one part of lit.bin (arrays 16-byte aligned from the part's start).
//!
//! A text is a function of its keyed numbers ([`Make::Shaped`]). An object no piece makes (another modifier, a mesh without
//! its data, materials that read more than the piece gives) is an `Err` when it shows ([`Make::Nothing`]).

use std::sync::Arc;

use anyhow::{bail, ensure, Result};

use serde_json::{Map, Value, json};
use super::plan::Src;
use crate::curvemesh::{self, Tube};
use crate::math::{DMat3, DMat4, DVec3};
use crate::meshcache::{Mesh, MeshCache, Normals, NormalsDomain, Settings, Values};
use crate::ribbonmesh::{self, Ribbon};

/// bake.py's cap: floats one object may add to bake.bin.
pub const BAKE_BIN_CAP: usize = 50_000_000;
/// bake_lit.py's cap: bytes one object may add to lit.bin.
pub const LIT_CAP: usize = 256_000_000;
/// The mesh cache's animated settings, in [`Make::Cache`]'s `values` order.
pub const CACHE_VALUES: [&str; 6] = ["frame_start", "frame_scale", "eval_frame", "eval_time", "eval_factor", "factor"];
/// A ribbon tree's inputs, in [`Make::Ribbon`]'s `inputs` order.
pub const RIBBON_INPUTS: [&str; 3] = ["Grow", "Tail", "Thick"];

/// How a by-frame object's mesh is made.
#[derive(Debug, Clone)]
pub enum Make {
    /// A bevelled curve: its control points from `Frame::curves`, its bevel depth, the share of its length that shows.
    Tube { tube: Tube, depth: Src, end: Src },
    /// A mesh played from a point cache: its dump, its modifier's settings (the file's path as found), the settings
    /// the frames animate ([`CACHE_VALUES`]).
    /// `columns`: what its materials read besides position and normal.
    Cache { mesh: Arc<Mesh>, settings: Settings, values: [Src; 6], columns: Arc<Vec<CornerColumn>> },
    /// A ribbon's surface (`ribbonmesh`) from its tree's inputs ([`RIBBON_INPUTS`]); `attrs`: the arrays its
    /// materials read besides position and normal, in bake_lit's order.
    Ribbon { ribbon: Arc<Ribbon>, inputs: [Src; 3], attrs: Vec<RibbonAttr> },
    /// A mesh whose modifiers make the same mesh on every frame: the dump of its evaluated mesh, and per triangle
    /// (`tri_corners`) its material slot.
    Dump { mesh: Arc<Mesh>, slots: Arc<Vec<u32>> },
    /// Made by a maker outside this crate from the numbers `values`, and, with `follows`, where that object is on the
    /// surface's own plane (x, y); `attrs`: the columns its materials read besides position and normal.
    Shaped { by: Arc<dyn Shaped>, values: Vec<Src>, follows: Option<usize>, attrs: Vec<(String, usize)> },
    /// No surface: a curve without a bevel (`None`), or what no piece makes (why).
    Nothing(Option<String>),
}

/// A surface that is a function of numbers a frame gives.
pub trait Shaped: std::fmt::Debug + Send + Sync {
    /// Moments with equal keys have one surface.
    fn key(&self, values: &[f64]) -> Vec<u64>;
    fn surface(&self, values: &[f64]) -> Shape;
}

/// A surface in its object's space (Blender's axes), a vertex for every distinct normal and column; no triangle: nothing.
#[derive(Debug, Default)]
pub struct Shape {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// Grouped by material slot.
    pub triangles: Vec<[u32; 3]>,
    /// Slot, first triangle, count.
    pub slots: Vec<[u32; 3]>,
    /// As [`Make::Shaped`]'s `attrs` name them, flat.
    pub columns: Vec<Vec<f32>>,
}

/// An array of a ribbon's lit geometry besides position and normal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RibbonAttr {
    /// `attr:mk_pv`: a vertex's profile point (`Ribbon::pv`), 3 floats.
    Pv,
    /// `attr:mk_s`: the centre line's `mk_s` carried to the vertex (`Ribbon::vertex_s`), 1 float.
    S,
}

impl RibbonAttr {
    /// The lit record's key and the floats a vertex.
    pub fn key(self) -> (&'static str, usize) {
        match self {
            RibbonAttr::Pv => ("attr:mk_pv", 3),
            RibbonAttr::S => ("attr:mk_s", 1),
        }
    }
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
            Make::Tube { tube, .. } => 2 + 4 * tube.points(),
            Make::Cache { .. } => 6,
            Make::Ribbon { .. } => 3,
            Make::Shaped { values, follows, .. } => values.len() + 2 * follows.is_some() as usize,
            Make::Dump { .. } | Make::Nothing(_) => 0,
        }
    }

    /// The lit arrays besides position and normal: key and floats a vertex.
    fn lit_attrs(&self) -> Vec<(&str, usize)> {
        match &self.make {
            Make::Ribbon { attrs, .. } => attrs.iter().map(|a| a.key()).collect(),
            Make::Shaped { attrs, .. } => attrs.iter().map(|a| (a.0.as_str(), a.1)).collect(),
            Make::Cache { columns, .. } => columns.iter().map(|c| (c.key.as_str(), c.comp)).collect(),
            _ => Vec::new(),
        }
    }
}

/// What a material reads of a mesh, `comp` numbers a corner.
#[derive(Debug, Clone)]
pub struct CornerColumn {
    pub key: String,
    pub comp: usize,
    pub values: Vec<f32>,
}

impl CornerColumn {
    fn at(&self, corner: u32) -> &[f32] {
        &self.values[corner as usize * self.comp..][..self.comp]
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
    pub lit_geoms: Vec<Value>,
    /// The object's material slots its geometries' runs number, in the order the frames first show them.
    pub lit_slots: Vec<u32>,
    /// Caps whose triangulation may be another than Blender's (curvemesh's height ties), and frames with one.
    pub ties: usize,
    pub tie_frames: usize,
    /// It passed [`BAKE_BIN_CAP`]: bake.bin does not hold it.
    pub over: bool,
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
    /// The lit arrays besides position and normal ([`ByFrame::lit_attrs`]'s order).
    attrs: Vec<Vec<f32>>,
    tri: Vec<u32>,
    /// `[slot, first triangle, count]` per slot with triangles (the object's own slot numbers).
    slots: Vec<[u32; 3]>,
    ties: usize,
    /// The bake.bin form, the lit form: the frame before's, which this `Work` made from the same inputs (and matrix).
    bb_again: bool,
    lit_again: bool,
}

/// A thread's scratch for one object ([`Maker::work`]).
pub(crate) struct Work {
    tube: Option<curvemesh::Work>,
    ribbon: Option<ribbonmesh::Work>,
    normals: Option<crate::meshcache::NormalsWork>,
    p: Vec<[f32; 3]>,
    n: Vec<[f32; 3]>,
    cn: Vec<DVec3>,
    t: Vec<[u32; 3]>,
    /// Per triangle its material slot (ribbons; a dump's are its own).
    mat: Vec<u32>,
    /// Per vertex its `mk_s` (a ribbon whose materials read it).
    s: Vec<f32>,
    points: Vec<[f64; 4]>,
    /// Per corner (or vertex) its vertex in the stored mesh; per stored vertex its first corner (or vertex).
    rank: Vec<u32>,
    first: Vec<u32>,
    /// Lit triangles' slot counts.
    count: Vec<u32>,
    /// A tube's or ribbon's last evaluation: its inputs (bits) and `(vertices, triangles, ties)`; `p`, `n`, `t`,
    /// `mat`, `s` hold its arrays still, so equal inputs need no evaluation.
    last_inputs: Vec<u64>,
    last: Option<(usize, usize, usize)>,
    /// The frame (index) this work made last, its matrix (bits), inputs (bits), and the forms it gave (`FrameMesh::bb`,
    /// `lit`).
    prev_k: Option<usize>,
    prev_matrix: [u64; 16],
    prev_inputs: Vec<u64>,
    prev_bb: bool,
    prev_lit: bool,
    /// A [`Make::Shaped`]'s last surface and its key.
    shape: Option<(Vec<u64>, Shape)>,
}

impl Work {
    /// The last evaluation's sizes when it had these inputs; else none, and `inputs` taken as the next one's.
    fn same_inputs(&mut self, inputs: &[f64]) -> Option<(usize, usize, usize)> {
        if self.last.is_some() && self.last_inputs.len() == inputs.len() && self.last_inputs.iter().zip(inputs).all(|(&a, b)| a == b.to_bits()) {
            return self.last;
        }
        self.last = None;
        self.last_inputs.clear();
        self.last_inputs.extend(inputs.iter().map(|x| x.to_bits()));
        None
    }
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

/// The static per-mesh data of a mesh with corners (a cache's base mesh, an evaluated dump): vertex → corners
/// (ascending), corner → face; a cache's playback and normals.
struct MeshParts<'a> {
    mesh: &'a Mesh,
    player: Option<MeshCache<'a>>,
    normals: Option<Normals>,
    domain: NormalsDomain,
    corners_of: Vec<u32>,
    corners_at: Vec<u32>,
    corner_face: Vec<u32>,
}

impl<'a> MeshParts<'a> {
    fn new(mesh: &'a Mesh) -> MeshParts<'a> {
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
        let mut corner_face = vec![0u32; mesh.corner_verts.len()];
        for (f, w) in mesh.face_offsets.windows(2).enumerate() {
            corner_face[w[0] as usize..w[1] as usize].fill(f as u32);
        }
        MeshParts {
            mesh,
            player: None,
            normals: None,
            domain: mesh.normals_domain,
            corners_of: count,
            corners_at,
            corner_face,
        }
    }
}

fn gl3(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

/// [`gl3`] as bake_lit computes it, `p @ AXES3.T`: a sum from +0, so a zero is never −0.
fn gl3_sum(p: [f64; 3]) -> [f64; 3] {
    gl3(p).map(|x| x + 0.0)
}

fn unit(n: [f64; 3]) -> [f64; 3] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
    [n[0] / l, n[1] / l, n[2] / l]
}

/// What makes one by-frame object's frames: the object, and a mesh's corners (a point cache's playback and normals).
pub(crate) struct Maker<'a> {
    bf: &'a ByFrame,
    parts: Option<MeshParts<'a>>,
}

impl<'a> Maker<'a> {
    /// `fps` the scene's. One not made in the walk is an `Err`.
    pub(crate) fn new(bf: &'a ByFrame, fps: f64) -> Result<Maker<'a>> {
        let parts = match &bf.make {
            Make::Cache { mesh, settings, .. } => {
                let file = crate::meshcache::PointCache::open(&settings.file, settings.format)?;
                let player = MeshCache::new(mesh, settings.clone(), file, fps)?;
                let normals = Normals::new(mesh)?;
                let domain = normals.domain();
                if domain == NormalsDomain::Face {
                    bail!("by-frame mesh '{}': face normals (flat shading) are not implemented", bf.name);
                }
                let mut p = MeshParts::new(mesh);
                p.player = Some(player);
                p.normals = Some(normals);
                p.domain = domain;
                Some(p)
            }
            Make::Dump { mesh, slots } => {
                ensure!(slots.len() == mesh.tri_corners.len(), "by-frame mesh '{}': {} triangle slots for {} triangles",
                    bf.name, slots.len(), mesh.tri_corners.len());
                ensure!(mesh.rest_corner_normals.len() == 3 * mesh.corner_count(),
                    "by-frame mesh '{}': its dump has no corner normals", bf.name);
                if bf.bake_bin && mesh.normals_domain == NormalsDomain::Face {
                    bail!("by-frame mesh '{}': face normals (flat shading) in bake.bin are not implemented", bf.name);
                }
                Some(MeshParts::new(mesh))
            }
            Make::Tube { .. } | Make::Ribbon { .. } | Make::Shaped { .. } => None,
            Make::Nothing(_) => bail!("'{}' is not made in the walk", bf.name),
        };
        Ok(Maker { bf, parts })
    }

    /// A thread's scratch.
    pub(crate) fn work(&self) -> Work {
        let (bf, parts) = (self.bf, &self.parts);
        let mut w = Work {
            tube: None,
            ribbon: None,
            normals: parts.as_ref().and_then(|c| c.normals.as_ref()).map(|n| n.work()),
            p: Vec::new(),
            n: Vec::new(),
            cn: Vec::new(),
            t: Vec::new(),
            mat: Vec::new(),
            s: Vec::new(),
            points: Vec::new(),
            rank: Vec::new(),
            first: Vec::new(),
            count: Vec::new(),
            last_inputs: Vec::new(),
            last: None,
            prev_k: None,
            prev_matrix: [0; 16],
            prev_inputs: Vec::new(),
            prev_bb: false,
            prev_lit: false,
            shape: None,
        };
        match (&bf.make, parts) {
            (Make::Tube { tube, .. }, _) => {
                w.tube = Some(tube.work());
                w.p = vec![[0.0; 3]; tube.max_vertices()];
                w.n = vec![[0.0; 3]; tube.max_vertices()];
                w.t = vec![[0; 3]; tube.max_triangles()];
                w.points = vec![[0.0; 4]; tube.points()];
            }
            (Make::Ribbon { ribbon, attrs, .. }, _) => {
                w.ribbon = Some(ribbon.work());
                w.p = vec![[0.0; 3]; ribbon.max_vertices()];
                w.n = vec![[0.0; 3]; ribbon.max_vertices()];
                w.t = vec![[0; 3]; ribbon.max_triangles()];
                w.mat = vec![0; ribbon.max_triangles()];
                if attrs.contains(&RibbonAttr::S) {
                    w.s = vec![0.0; ribbon.max_vertices()];
                }
            }
            (Make::Cache { .. }, Some(c)) => {
                let mesh = c.mesh;
                w.p = vec![[0.0; 3]; mesh.vertex_count()];
                w.cn = vec![DVec3::ZERO; mesh.corner_count()];
                w.t = vec![[0; 3]; c.normals.as_ref().expect("a cache's normals").triangle_count()];
            }
            (Make::Dump { mesh, slots }, Some(_)) => {
                // the same mesh on every frame: Blender's positions, corner normals and triangles
                w.p = mesh.positions.clone();
                w.cn = mesh.rest_corner_normals.chunks_exact(3).map(|n| DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64)).collect();
                w.t = mesh.tri_corners.clone();
                w.mat = slots.to_vec();
            }
            _ => {}
        }
        w
    }

    /// The object's mesh on one frame (`r`), in both forms as far as each is wanted, into `fm`.
    pub(crate) fn frame(&self, k: usize, r: &Row, w: &mut Work, fm: &mut FrameMesh) -> Result<()> {
        // the frame before made here from the same inputs (a point cache's are the frame too): its forms again
        let matrix = r.matrix.to_cols_array().map(f64::to_bits);
        let inputs_same = !matches!(self.bf.make, Make::Cache { .. })
            && w.prev_k == Some(k.wrapping_sub(1))
            && w.prev_inputs.len() == r.inputs.len()
            && w.prev_inputs.iter().zip(r.inputs).all(|(&a, b)| a == b.to_bits());
        let again = (inputs_same && w.prev_bb && matrix == w.prev_matrix, inputs_same && w.prev_lit);
        w.prev_k = None;
        frame_mesh(self.bf, self.parts.as_ref(), r, w, fm, again)?;
        w.prev_k = Some(k);
        w.prev_matrix = matrix;
        w.prev_inputs.clear();
        w.prev_inputs.extend(r.inputs.iter().map(|x| x.to_bits()));
        (w.prev_bb, w.prev_lit) = (fm.bb, fm.lit);
        Ok(())
    }
}

/// One object's frames stored in their order as the bake stores them ([`Store::push`] frame after frame, from 0).
pub(crate) struct Store {
    made: Made,
    /// The last stored lit geometry; per stored lit geometry its arrays' offsets in the part and their lengths
    /// (floats or u32s; position, normal, the attributes, triangles) and its slot runs.
    lit_last: Option<usize>,
    lit_at: Vec<Vec<usize>>,
    lit_counts: Vec<Vec<usize>>,
    lit_slots: Vec<Vec<[u32; 3]>>,
    bb_size: usize,
}

impl Store {
    pub(crate) fn new(n: usize) -> Store {
        Store {
            made: Made { bb_frames: vec![-1; n], lit_frames: vec![-1; n], ..Made::default() },
            lit_last: None,
            lit_at: Vec::new(),
            lit_counts: Vec::new(),
            lit_slots: Vec::new(),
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
        if made.over {
            // no more of it is kept
        } else if fm.bb && fm.bb_again {
            made.bb_frames[k] = made.bb_frames[k - 1];
        } else if fm.bb {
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
                    made.over = true;
                    (made.bb_verts, made.bb_tris, made.bb_geoms) = Default::default();
                    made.bb_frames.fill(-1);
                }
            }
        }
        if !fm.lit {
            return Ok(());
        }
        if fm.lit_again {
            made.lit_frames[k] = made.lit_frames[k - 1];
            return Ok(());
        }
        // the slots as the object's merged list numbers them
        for s in &mut fm.slots {
            s[0] = match made.lit_slots.iter().position(|&m| m == s[0]) {
                Some(i) => i as u32,
                None => {
                    made.lit_slots.push(s[0]);
                    made.lit_slots.len() as u32 - 1
                }
            };
        }
        self.continue_lit(bf, k, fm)
    }

    /// The lit section's part of frame k: shared with the last stored geometry when all its arrays and slots are
    /// equal, else a new geometry whose arrays equal to the last one's are shared.
    fn continue_lit(&mut self, bf: &ByFrame, k: usize, fm: &FrameMesh) -> Result<()> {
        let made = &mut self.made;
        let keys = bf.lit_attrs();
        let mut arrays: Vec<&[u8]> = vec![bytemuck::cast_slice(&fm.pos), bytemuck::cast_slice(&fm.nor)];
        arrays.extend(fm.attrs.iter().map(|a| bytemuck::cast_slice::<f32, u8>(a)));
        arrays.push(bytemuck::cast_slice(&fm.tri));
        let part = &mut made.lit_part;
        let eq: Vec<bool> = match self.lit_last {
            None => vec![false; arrays.len()],
            Some(g) => arrays
                .iter()
                .enumerate()
                .map(|(a, x)| {
                    let (off, len) = (self.lit_at[g][a], self.lit_counts[g][a]);
                    4 * len == x.len() && &part[off..off + x.len()] == *x
                })
                .collect(),
        };
        if eq.iter().all(|&e| e) && self.lit_slots[self.lit_last.unwrap()] == fm.slots {
            made.lit_frames[k] = made.lit_geoms.len() as i64 - 1;
            return Ok(());
        }
        let mut offs = vec![0usize; arrays.len()];
        for (a, o) in offs.iter_mut().enumerate() {
            if eq[a] {
                *o = self.lit_at[self.lit_last.unwrap()][a];
                continue;
            }
            let pad = (16 - part.len() % 16) % 16;
            part.extend(std::iter::repeat_n(0u8, pad));
            *o = part.len();
            part.extend_from_slice(arrays[a]);
        }
        let nv = fm.pos.len() / 3;
        let nt = fm.tri.len() / 3;
        let spec = |off: usize, comp: usize| {
            json!({"offset": off, "comp": comp, "type": "f32"})
        };
        let mut attributes = Map::new();
        attributes.insert("position".into(), spec(offs[0], 3));
        attributes.insert("normal".into(), spec(offs[1], 3));
        for (i, (key, comp)) in keys.iter().enumerate() {
            attributes.insert(key.to_string(), spec(offs[2 + i], *comp));
        }
        made.lit_geoms.push(json!({
            "vertices": nv,
            "attributes": attributes,
            "triangles": {"offset": offs[arrays.len() - 1], "count": nt},
            "slots": fm.slots,
        }));
        self.lit_counts.push(arrays.iter().map(|x| x.len() / 4).collect());
        self.lit_at.push(offs);
        self.lit_slots.push(fm.slots.clone());
        self.lit_last = Some(self.lit_at.len() - 1);
        made.lit_frames[k] = made.lit_geoms.len() as i64 - 1;
        if part.len() > LIT_CAP {
            bail!("by-frame mesh '{}': over lit.bin's cap ({} MB): left out by Blender's bake, not implemented",
                bf.name, LIT_CAP / 1_000_000);
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Made {
        self.made
    }
}

/// Frame k's mesh of one object, in both forms, as far as each is wanted.
///
/// `again`: the frame before's bake.bin form, lit form, are this one's where this frame wants them (`Maker::frame`).
fn frame_mesh(bf: &ByFrame, parts: Option<&MeshParts>, r: &Row, w: &mut Work, fm: &mut FrameMesh, again: (bool, bool)) -> Result<()> {
    fm.bb = false;
    fm.lit = false;
    fm.ties = 0;
    fm.bb_again = false;
    fm.lit_again = false;
    let want_bb = bf.bake_bin && !r.hide;
    let mut want_lit = bf.lit && r.watch;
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
    if let Make::Shaped { by, .. } = &bf.make {
        ensure!(!want_bb, "'{}': a surface of its own maker has no place in bake.bin", bf.name);
        let key = by.key(r.inputs);
        if w.shape.as_ref().is_none_or(|s| s.0 != key) {
            w.shape = Some((key, by.surface(r.inputs)));
        }
        let s = &w.shape.as_ref().expect("just made").1;
        fm.lit = !s.triangles.is_empty();
        fm.lit_again = fm.lit && again.1;
        if fm.lit && !fm.lit_again {
            fm.pos.clear();
            fm.nor.clear();
            fm.pos.extend(s.positions.iter().flat_map(|p| gl3_sum(p.map(f64::from))).map(|x| x as f32));
            fm.nor.extend(s.normals.iter().flat_map(|n| gl3_sum(unit(n.map(f64::from)))).map(|x| x as f32));
            fm.attrs.clone_from(&s.columns);
            fm.tri.clear();
            fm.tri.extend_from_slice(s.triangles.as_flattened());
            fm.slots.clone_from(&s.slots);
        }
        return Ok(());
    }
    // the mesh in object space: positions per vertex, normals per vertex (POINT) or corner (CORNER, FACE), triangles
    // of vertices (POINT) or corners (CORNER, FACE), each one's material slot (`w.mat`, none: slot 0)
    let (nv, nt, point_domain, slotted) = match (&bf.make, parts) {
        (Make::Tube { tube, .. }, _) => {
            let (nv, nt, ties) = match w.same_inputs(r.inputs) {
                Some(last) => last,
                None => {
                    let depth = r.inputs[0];
                    let work = w.tube.as_mut().expect("a tube's work");
                    work.set_end(r.inputs[1]);
                    for (p, c) in w.points.iter_mut().zip(r.inputs[2..].chunks_exact(4)) {
                        *p = [c[0], c[1], c[2], c[3]];
                    }
                    ensure!(tube.material() == 0, "by-frame curve '{}': a material index other than 0 is not implemented", bf.name);
                    let s = tube.eval(&w.points, depth, work, &mut w.p, &mut w.n, &mut w.t)?;
                    w.last = Some((s.vertices, s.triangles, s.ties));
                    (s.vertices, s.triangles, s.ties)
                }
            };
            fm.ties = ties;
            (nv, nt, true, false)
        }
        (Make::Ribbon { ribbon, attrs, .. }, _) => {
            let (nv, nt, _) = match w.same_inputs(r.inputs) {
                Some(last) => last,
                None => {
                    let [grow, tail, thick] = [0, 1, 2].map(|i| r.inputs[i] as f32);
                    let rw = w.ribbon.as_mut().expect("a ribbon's work");
                    let s = ribbon.eval(grow, tail, thick, rw, &mut w.p, &mut w.n, &mut w.t, &mut w.mat)?;
                    if attrs.contains(&RibbonAttr::S) {
                        ribbon.vertex_s(rw, &mut w.s[..s.vertices]);
                    }
                    w.last = Some((s.vertices, s.triangles, 0));
                    (s.vertices, s.triangles, 0)
                }
            };
            // an empty mesh: an empty geometry in bake.bin, nothing in the lit section
            want_lit &= nv > 0;
            (nv, nt, true, true)
        }
        (Make::Cache { values, settings, .. }, Some(c)) => {
            let mut v: Values = settings.values;
            for (i, (name, s)) in CACHE_VALUES.iter().zip(values).enumerate() {
                if !matches!(s, Src::Const(_)) {
                    v.set(name, r.inputs[i])?;
                }
            }
            let normals = c.normals.as_ref().expect("a cache's normals");
            c.player.as_ref().expect("a cache's player").positions(r.frame, &v, &mut w.p)?;
            normals.corner_normals(&w.p, w.normals.as_mut().expect("normals work"), &mut w.cn)?;
            normals.triangles(&w.p, &mut w.t)?;
            (w.p.len(), normals.triangle_count(), c.domain == NormalsDomain::Point, false)
        }
        (Make::Dump { .. }, Some(c)) => {
            want_lit &= !w.t.is_empty();
            (w.p.len(), w.t.len(), c.domain == NormalsDomain::Point, true)
        }
        _ => unreachable!("copied objects are not made"),
    };
    let slot = |w: &Work, ti: usize| if slotted { w.mat[ti] } else { 0 };
    let cv: &[u32] = parts.map_or(&[], |c| &c.mesh.corner_verts);
    // corner normal as Blender holds it (float32)
    let cnorm = |w: &Work, c: usize| -> [f32; 3] {
        let n = w.cn[c];
        [n.x as f32, n.y as f32, n.z as f32]
    };
    if want_bb && again.0 {
        fm.bb = true;
        fm.bb_again = true;
    } else if want_bb {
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
                let n = match parts {
                    None => w.n[v],
                    Some(c) => cnorm(w, c.corners_at[c.corners_of[v] as usize] as usize),
                };
                push(w.p[v], n, &mut fm.bb_v);
            }
            for (ti, t) in w.t[..nt].iter().enumerate() {
                fm.bb_t.extend_from_slice(&[t[0] as f32, t[1] as f32, t[2] as f32, slot(w, ti) as f32]);
            }
        } else {
            for (ti, t) in w.t[..nt].iter().enumerate() {
                for &c in t {
                    push(w.p[cv[c as usize] as usize], cnorm(w, c as usize), &mut fm.bb_v);
                }
                let b = (3 * ti) as f32;
                fm.bb_t.extend_from_slice(&[b, b + 1.0, b + 2.0, slot(w, ti) as f32]);
            }
        }
    }
    if want_lit && again.1 {
        fm.lit = true;
        fm.lit_again = true;
    } else if want_lit {
        fm.lit = true;
        fm.pos.clear();
        fm.nor.clear();
        fm.tri.clear();
        fm.slots.clear();
        let columns: &[CornerColumn] = if let Make::Cache { columns, .. } = &bf.make { columns } else { &[] };
        // _split: corners of one vertex with the same data are one vertex, vertices in Blender's order then their
        // first corner's
        w.first.clear();
        match parts {
            None => {
                // POINT: a vertex each (all the tube's and the ribbon's vertices are in faces)
                w.first.extend(0..nv as u32);
                w.rank.clear();
                w.rank.extend(0..nv as u32);
            }
            Some(c) => {
                let alike = |a: u32, b: u32| columns.iter().all(|c| c.at(a) == c.at(b));
                w.rank.resize(cv.len(), 0);
                for v in 0..nv {
                    let start = w.first.len();
                    for &corner in &c.corners_at[c.corners_of[v] as usize..c.corners_of[v + 1] as usize] {
                        let key = |cc: u32| cnorm(w, cc as usize).map(|x| (x + 0.0).to_bits());
                        let id = match c.domain {
                            NormalsDomain::Point => (start..w.first.len()).find(|&i| alike(w.first[i], corner)),
                            NormalsDomain::Face => {
                                let f = c.corner_face[corner as usize];
                                (start..w.first.len()).find(|&i| c.corner_face[w.first[i] as usize] == f && alike(w.first[i], corner))
                            }
                            NormalsDomain::Corner => {
                                let kc = key(corner);
                                (start..w.first.len()).find(|&i| key(w.first[i]) == kc && alike(w.first[i], corner))
                            }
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
            }
        }
        // the triangles grouped by slot (stable), and the slots' runs
        let tri = |w: &Work, ti: usize| w.t[ti].map(|x| w.rank[x as usize]);
        if slotted {
            let ns = w.mat[..nt].iter().max().map_or(0, |&m| m as usize + 1);
            w.count.clear();
            w.count.resize(ns, 0);
            for &m in &w.mat[..nt] {
                w.count[m as usize] += 1;
            }
            let mut start = 0;
            for (s, &n) in w.count.iter().enumerate() {
                if n > 0 {
                    fm.slots.push([s as u32, start, n]);
                    start += n;
                }
            }
            for &[s, _, _] in &fm.slots {
                for ti in (0..nt).filter(|&ti| w.mat[ti] == s) {
                    fm.tri.extend_from_slice(&tri(w, ti));
                }
            }
        } else {
            for ti in 0..nt {
                fm.tri.extend_from_slice(&tri(w, ti));
            }
            fm.slots.push([0, 0, nt as u32]);
        }
        for &f in &w.first {
            let (p, nrm) = match parts {
                None => (w.p[f as usize], w.n[f as usize]),
                Some(_) => (w.p[cv[f as usize] as usize], cnorm(w, f as usize)),
            };
            // bake_lit's sum leaves no −0; a tube's exact zeros are float noise in Blender's (±5e-7 on the bench's
            // cables), so their sign is moot there and kept
            let (q, m) = ([p[0] as f64, p[1] as f64, p[2] as f64], unit([nrm[0] as f64, nrm[1] as f64, nrm[2] as f64]));
            let (q, m) = if matches!(bf.make, Make::Tube { .. }) { (gl3(q), gl3(m)) } else { (gl3_sum(q), gl3_sum(m)) };
            fm.pos.extend_from_slice(&[q[0] as f32, q[1] as f32, q[2] as f32]);
            fm.nor.extend_from_slice(&[m[0] as f32, m[1] as f32, m[2] as f32]);
        }
        if !columns.is_empty() {
            fm.attrs.resize_with(columns.len(), Vec::new);
            for (column, out) in columns.iter().zip(&mut fm.attrs) {
                out.clear();
                out.extend(w.first.iter().flat_map(|&f| column.at(f)));
            }
        }
        if let Make::Ribbon { ribbon, attrs, .. } = &bf.make {
            fm.attrs.resize_with(attrs.len(), Vec::new);
            for (a, out) in attrs.iter().zip(&mut fm.attrs) {
                out.clear();
                match a {
                    RibbonAttr::Pv => out.extend(w.first.iter().flat_map(|&f| ribbon.pv(f as usize))),
                    RibbonAttr::S => out.extend(w.first.iter().map(|&f| w.s[f as usize])),
                }
            }
        }
    }
    Ok(())
}
