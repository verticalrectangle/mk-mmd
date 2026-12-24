//! A mesh played from a point cache: Blender 4.2's Mesh Cache modifier and the normals of what it plays.
//!
//! The bake stores such a mesh whole on every frame (specs/bake.md (c)): its vertex positions, its corner normals and
//! its triangles. Three parts:
//!
//! - [`Mesh`]: a mesh's static data, read from the folder `mesh_dump` writes (`mesh.json`,
//!   `mesh.bin`: docs/native_build.md, "Meshes").
//! - [`PointCache`], [`Settings`], [`MeshCache`]: the cache file (PC2 or MDD, memory-mapped) and the modifier's
//!   playback of it: the vertex positions on a scene frame ([`MeshCache::positions`]).
//! - [`Normals`]: Blender's corner normals of any shape of the mesh (custom normals included), and its triangles.
//!
//! # Playback (from Blender's numbers, tests/blender/meshcache_cases.py)
//!
//! A time `x`: with `play_mode` `SCENE`, `frame · frame_scale − frame_start` (`time_mode` `FRAME`) or
//! `frame / fps · frame_scale − frame_start` (`TIME`, `FACTOR`: seconds), fps the scene's `fps / fps_base`; with
//! `CUSTOM`, `eval_frame`, `eval_time` or `eval_factor` as they are (`frame_start` and `frame_scale` unused). Then a
//! sample index: `FRAME`, `x` (a PC2 file's start and sampling are not used); `TIME`, for PC2
//! `(x / fps − start) / sampling` (seconds divided by the fps: what Blender does), for MDD `x` placed among the
//! file's sample times; `FACTOR`, `x · samples`. The index is clamped to the samples; `NONE` takes the nearest
//! sample (`⌊i + ½⌋`), `LINEAR` blends the two around it. All of it in 32-bit floats as Blender (`eval_frame`
//! rounded to a float first): the positions are Blender's to the bit, which matters for the normals of sliver faces.
//! A sample is turned from the cache's axes (`forward_axis`, `up_axis`: the turn that takes +Y, +Z to them) and its
//! `flip_axis` components negated; then `OVERWRITE` (and `INTEGRATE`, which is the same on a mesh nothing deformed
//! before) blends from the mesh by `factor` times the vertex group's weight (`1 − weight` inverted; 0 off the group).
//!
//! # Normals (from Blender's numbers)
//!
//! A face's normal is Newell's sum `Σ (y₋ − y)(z₋ + z), …` over its corners from the last one, in 32-bit floats
//! as Blender (a sliver face of the bench's straps turns 3e-4 rad from the exact normal that way). A corner's angle is
//! `acos` of its two edges' directions, with the polynomial Blender uses for it ([`acos_approx`], within 4.5e-5 rad).
//! `normals_domain` `FACE`: the face normal; `POINT`: the vertex's normalised sum of face normal × corner angle;
//! `CORNER`: the same sum over the corner's fan (corners round a vertex joined across edges of exactly two faces,
//! both smooth, wound alike, not `sharp_edge`). Custom normals live in each fan's space: `lnor` (the fan's normal),
//! `ra` the mean angle between `lnor` and the fan's edges, `r` the reference edge flattened square to `lnor` (a
//! closed fan's: the edge to the next vertex from its first corner; an open fan's: one of its two boundary edges),
//! `o = lnor × r`, `span` the angle round `lnor` from `r` to the other boundary edge (a closed fan: a whole turn).
//! A corner keeps `α` (its angle from `lnor` in units of `ra`; past `ra`, negative: `2π + α(2π − ra)`) and `β` (its
//! angle round `lnor` from `r` in units of `span`; past `span`, negative: `2π + β(2π − span)`), each a multiple of
//! 1/32767. [`Normals::new`] reads them from Blender's corner normals of the rest shape, unrounded (the dump's probe
//! shapes are not used: their readings rebuild the deformed shapes no better and the rest worse). A span
//! whose two edges point one way (dot ≥ 1 − 1e-6: a seam of doubled vertices) is a whole turn. A corner Blender
//! gives a zero normal at rest stays zero (seen on fans closed but for one sharp edge).
//!
//! Where ours differs from Blender: the rest is in 64-bit floats, but for what Blender's 32-bit rounding shows
//! through, done in 32-bit as Blender: the playback; the face normals; the corner angles and the fans' sums (a fan
//! whose faces nearly cancel, a folded vertex, is 3e-4 rad off in 64-bit); the span (`acos` of the two flattened
//! edges' dot product: near half a turn, a straight run of boundary edges, Blender's span carries its float rounding,
//! up to 4e-4 rad, which our order of operations reproduces only in part). Measured on the cases: positions to the
//! bit; corner normals within 2e-6 but custom normals on fans with a span near half a turn (3e-5). On the bench's
//! skinned bodies (`bodies` test): 0.003–0.02 % of corners off by 1e-4 to 4e-4 (straight boundaries), and 8 corners
//! of one body flipped (a fan closed but for one sharp edge: not understood).
//!
//! `Err` (not implemented): a mesh with shape keys under a blend (`factor` below 1, a vertex group, `INTEGRATE`:
//! the modifier's input is then the shape-keyed mesh); a vertex group the mesh lacks; parallel forward and up axes;
//! a cache whose point count is not the mesh's; a PC2 version other than 1; triangles of a face of more than four
//! corners (Blender's polygon fill). A fan whose normal sum vanishes (faces folded flat or collapsed on a frame) has
//! the zero normal, and so has every custom normal of a fan without a space (that sum, or its reference edge flattened,
//! vanishing): no normal rather than none of the mesh's (`bend`'s `_unit` gives the same zero).
//!
//! This module reads files (the mesh dump, the cache) and memory-maps the cache: the one `unsafe` is
//! `memmap2::Mmap::map` of a file this process does not write.

use std::f64::consts::{PI, TAU};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;
use serde::Deserialize;

use crate::math::DVec3;
use crate::scene::{Generic, Modifier};

/// The version of the mesh dump this reader writes against (`format` in `mesh.json`); format 1 dumps (dense
/// weights, no shape key positions) are read too.
pub const MESH_FORMAT: u32 = 2;

// ===================================================================================================== the mesh dump

/// Which normals a mesh's corners get.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormalsDomain {
    Point,
    Face,
    #[default]
    Corner,
}

/// A shape of the mesh with Blender's corner normals on it (custom normals: the rest shape, then the probes).
#[derive(Debug, Clone)]
pub struct NormalShape {
    pub positions: Vec<[f32; 3]>,
    pub corner_normals: Vec<[f32; 3]>,
}

/// A mesh's static data (`mesh_dump.py`): the object's own mesh, before modifiers and shape keys.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub object: String,
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[u32; 2]>,
    pub corner_verts: Vec<u32>,
    pub corner_edges: Vec<u32>,
    /// Face f's corners are `face_offsets[f] .. face_offsets[f + 1]`.
    pub face_offsets: Vec<u32>,
    /// Per edge (all false when the mesh has no `sharp_edge` attribute).
    pub sharp_edges: Vec<bool>,
    /// Per face (all false without `sharp_face`).
    pub sharp_faces: Vec<bool>,
    pub normals_domain: NormalsDomain,
    /// With custom normals: the rest shape and the probe shapes with Blender's corner normals on them.
    pub custom_normals: Option<Vec<NormalShape>>,
    /// Blender's corner normals of the rest shape, `[L · 3]`.
    pub rest_corner_normals: Vec<f32>,
    pub vertex_groups: Vec<String>,
    /// The vertex groups' weights as stored: vertex v's entries are `deform_offsets[v] .. deform_offsets[v + 1]` of
    /// `deform_groups` (an index into `vertex_groups`) and `deform_weights`, in the mesh's own order.
    pub deform_offsets: Vec<u32>,
    pub deform_groups: Vec<u32>,
    pub deform_weights: Vec<f32>,
    /// The shape keys' block names, when it has shape keys.
    pub shape_keys: Option<Vec<String>>,
    /// The shape keys' vertex positions, block after block (`[K · V]`; empty without shape keys or in a format 1
    /// dump). Of meshes with the same ones, one copy.
    pub shape_key_positions: Arc<Vec<[f32; 3]>>,
    /// Blender's triangulation of the rest shape (`loop_triangles`): corners, and each triangle's face.
    pub tri_corners: Vec<[u32; 3]>,
    pub tri_faces: Vec<u32>,
    /// Its number attributes, UV maps left out.
    pub attributes: Vec<Attribute>,
    /// It has a UV map.
    pub uv: bool,
    /// It is the object's evaluated mesh (its modifiers applied), not its own.
    pub evaluated: bool,
}

/// A named attribute's values, flat.
#[derive(Debug, Clone)]
pub struct Attribute {
    pub name: String,
    /// `POINT`, `EDGE`, `FACE`, `CORNER`.
    pub domain: String,
    pub values: Numbers,
}
#[derive(Debug, Clone)]
pub enum Numbers {
    Floats(Vec<f32>),
    Ints(Vec<i32>),
    /// Four floats an element.
    Colors(Vec<f32>),
}

#[derive(Deserialize)]
struct ArraySpec {
    offset: usize,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct AttributeSpec {
    name: String,
    domain: String,
    data_type: String,
    array: String,
}

#[derive(Deserialize)]
struct MeshDoc {
    format: u32,
    object: String,
    mesh: String,
    vertices: usize,
    edges: usize,
    faces: usize,
    corners: usize,
    normals_domain: String,
    has_custom_normals: bool,
    shape_keys: Option<Vec<String>>,
    vertex_groups: Vec<String>,
    attributes: Vec<AttributeSpec>,
    #[serde(default)]
    uv_maps: Vec<String>,
    #[serde(default)]
    evaluated: bool,
    arrays: std::collections::HashMap<String, ArraySpec>,
}

struct Blob<'a> {
    bytes: &'a [u8],
    doc: &'a MeshDoc,
    dir: &'a Path,
}

impl Blob<'_> {
    fn spec(&self, name: &str) -> Result<&ArraySpec> {
        self.doc.arrays.get(name).ok_or_else(|| anyhow!("{}: no array '{name}'", self.dir.display()))
    }
    /// Array `name` as 4-byte little-endian items of `dtype`, `shape` checked; its raw items.
    fn words(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<impl Iterator<Item = [u8; 4]> + '_> {
        let s = self.spec(name)?;
        ensure!(s.dtype == dtype, "{}: array '{name}' is {}, not {dtype}", self.dir.display(), s.dtype);
        ensure!(s.shape == shape, "{}: array '{name}' has shape {:?}, not {shape:?}", self.dir.display(), s.shape);
        let n: usize = shape.iter().product();
        let bytes = self
            .bytes
            .get(s.offset..s.offset + 4 * n)
            .ok_or_else(|| anyhow!("{}: array '{name}' runs past mesh.bin", self.dir.display()))?;
        Ok(bytes.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]))
    }
    fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.words(name, "<f4", shape)?.map(f32::from_le_bytes).collect())
    }
    fn u32s(&self, name: &str, shape: &[usize]) -> Result<Vec<u32>> {
        Ok(self.words(name, "<u4", shape)?.map(u32::from_le_bytes).collect())
    }
    fn vec3s(&self, name: &str, n: usize) -> Result<Vec<[f32; 3]>> {
        Ok(self.f32s(name, &[n, 3])?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    }
    fn bools(&self, name: &str, n: usize) -> Result<Vec<bool>> {
        let s = self.spec(name)?;
        ensure!(s.dtype == "|u1" && s.shape == [n], "{}: array '{name}' is not |u1 [{n}]", self.dir.display());
        let bytes = self
            .bytes
            .get(s.offset..s.offset + n)
            .ok_or_else(|| anyhow!("{}: array '{name}' runs past mesh.bin", self.dir.display()))?;
        Ok(bytes.iter().map(|&b| b != 0).collect())
    }
}

/// A file's bytes as the disk has them: what is not looked at is not read.
fn mapped(path: &Path) -> Result<memmap2::Mmap> {
    let f = std::fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
    // SAFETY: a dump is written once and then only read
    unsafe { memmap2::Mmap::map(&f) }.with_context(|| format!("cannot read {}", path.display()))
}

impl Mesh {
    /// The points and triangles alone of the mesh dump in folder `dir`: all there is to a mesh that never changes.
    pub fn read_form(dir: impl AsRef<Path>) -> Result<Mesh> {
        let dir = dir.as_ref();
        let text = std::fs::read_to_string(dir.join("mesh.json"))
            .with_context(|| format!("cannot read {}", dir.join("mesh.json").display()))?;
        let doc: MeshDoc = serde_json::from_str(&text).with_context(|| format!("{}/mesh.json", dir.display()))?;
        let bytes = mapped(&dir.join("mesh.bin"))?;
        let b = Blob { bytes: &bytes, doc: &doc, dir };
        let nt = b.spec("tri_corners")?.shape.first().copied().unwrap_or(0);
        let positions = b.vec3s("position", doc.vertices)?;
        let corner_verts = b.u32s("corner_vert", &[doc.corners])?;
        let tri_corners: Vec<[u32; 3]> = b.u32s("tri_corners", &[nt, 3])?.as_chunks().0.to_vec();
        ensure!(corner_verts.iter().all(|&v| (v as usize) < positions.len()), "{}: a corner's vertex out of range", dir.display());
        ensure!(tri_corners.as_flattened().iter().all(|&c| (c as usize) < corner_verts.len()), "{}: a triangle's corner out of range", dir.display());
        Ok(Mesh { object: doc.object.clone(), name: doc.mesh.clone(), positions, corner_verts, tri_corners, evaluated: doc.evaluated, ..Mesh::default() })
    }

    /// The mesh dump in folder `dir`.
    pub fn read(dir: impl AsRef<Path>) -> Result<Mesh> {
        let dir = dir.as_ref();
        let text = std::fs::read_to_string(dir.join("mesh.json"))
            .with_context(|| format!("cannot read {}", dir.join("mesh.json").display()))?;
        let doc: MeshDoc = serde_json::from_str(&text).with_context(|| format!("{}: mesh.json", dir.display()))?;
        ensure!(
            doc.format == 1 || doc.format == MESH_FORMAT,
            "{}: mesh dump format {}, not 1 or {MESH_FORMAT}",
            dir.display(),
            doc.format
        );
        let bytes = mapped(&dir.join("mesh.bin"))?;
        let b = Blob { bytes: &bytes, doc: &doc, dir };
        let (nv, ne, nf, nl) = (doc.vertices, doc.edges, doc.faces, doc.corners);
        let normals_domain = match doc.normals_domain.as_str() {
            "POINT" => NormalsDomain::Point,
            "FACE" => NormalsDomain::Face,
            "CORNER" => NormalsDomain::Corner,
            d => bail!("{}: normals domain {d} not implemented", dir.display()),
        };
        let attribute = |name: &str, domain: &str, n: usize| -> Result<Vec<bool>> {
            match doc.attributes.iter().find(|a| a.name == name) {
                None => Ok(vec![false; n]),
                Some(a) => {
                    ensure!(
                        a.domain == domain && a.data_type == "BOOLEAN",
                        "{}: attribute '{name}' is {} on {}, not BOOLEAN on {domain}",
                        dir.display(),
                        a.data_type,
                        a.domain
                    );
                    b.bools(&a.array, n)
                }
            }
        };
        let custom_normals = if doc.has_custom_normals {
            let mut shapes = vec![NormalShape {
                positions: b.vec3s("position", nv)?,
                corner_normals: b.vec3s("corner_normal", nl)?,
            }];
            if let Ok(s) = b.spec("probe_position") {
                let k = s.shape.first().copied().unwrap_or(0);
                let p = b.f32s("probe_position", &[k, nv, 3])?;
                let c = b.f32s("probe_corner_normal", &[k, nl, 3])?;
                for i in 0..k {
                    shapes.push(NormalShape {
                        positions: p[i * nv * 3..(i + 1) * nv * 3].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
                        corner_normals: c[i * nl * 3..(i + 1) * nl * 3]
                            .chunks_exact(3)
                            .map(|c| [c[0], c[1], c[2]])
                            .collect(),
                    });
                }
            }
            Some(shapes)
        } else {
            None
        };
        let ng = doc.vertex_groups.len();
        let (deform_offsets, deform_groups, deform_weights) = if doc.format == 1 {
            // Dense [G, V]: the entries of a vertex in group order.
            let w = if ng > 0 { b.f32s("vertex_group_weight", &[ng, nv])? } else { Vec::new() };
            let (mut offsets, mut groups, mut weights) = (vec![0u32], Vec::new(), Vec::new());
            for v in 0..nv {
                for g in 0..ng {
                    if w[g * nv + v] != 0.0 {
                        groups.push(g as u32);
                        weights.push(w[g * nv + v]);
                    }
                }
                offsets.push(groups.len() as u32);
            }
            (offsets, groups, weights)
        } else {
            let n = b.spec("deform_group")?.shape.first().copied().unwrap_or(0);
            (b.u32s("deform_offsets", &[nv + 1])?, b.u32s("deform_group", &[n])?, b.f32s("deform_weight", &[n])?)
        };
        let shape_key_positions = match (&doc.shape_keys, doc.format) {
            (Some(k), 2..) => {
                let p = b.f32s("shape_key_position", &[k.len(), nv, 3])?;
                p.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
            }
            _ => Vec::new(),
        };
        let attributes = doc
            .attributes
            .iter()
            .filter(|a| !doc.uv_maps.contains(&a.name))
            .filter_map(|a| {
                let shape = || b.spec(&a.array).map(|s| s.shape.clone());
                let values = match a.data_type.as_str() {
                    "FLOAT" | "FLOAT_VECTOR" => shape().and_then(|s| b.f32s(&a.array, &s)).map(Numbers::Floats),
                    "FLOAT_COLOR" | "BYTE_COLOR" => shape().and_then(|s| b.f32s(&a.array, &s)).map(Numbers::Colors),
                    "INT" => shape().and_then(|s| Ok(b.words(&a.array, "<i4", &s)?.map(i32::from_le_bytes).collect())).map(Numbers::Ints),
                    _ => return None,
                };
                Some(values.map(|values| Attribute { name: a.name.clone(), domain: a.domain.clone(), values }))
            })
            .collect::<Result<_>>()?;
        let nt = b.spec("tri_face")?.shape.first().copied().unwrap_or(0);
        let mesh = Mesh {
            object: doc.object.clone(),
            name: doc.mesh.clone(),
            positions: b.vec3s("position", nv)?,
            edges: b.u32s("edge_verts", &[ne, 2])?.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
            corner_verts: b.u32s("corner_vert", &[nl])?,
            corner_edges: b.u32s("corner_edge", &[nl])?,
            face_offsets: b.u32s("face_offsets", &[nf + 1])?,
            sharp_edges: attribute("sharp_edge", "EDGE", ne)?,
            sharp_faces: attribute("sharp_face", "FACE", nf)?,
            normals_domain,
            custom_normals,
            rest_corner_normals: b.f32s("corner_normal", &[nl, 3])?,
            vertex_groups: doc.vertex_groups.clone(),
            deform_offsets,
            deform_groups,
            deform_weights,
            shape_keys: doc.shape_keys.clone(),
            shape_key_positions: Arc::new(shape_key_positions),
            tri_corners: b.u32s("tri_corners", &[nt, 3])?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            tri_faces: b.u32s("tri_face", &[nt])?,
            attributes,
            uv: !doc.uv_maps.is_empty(),
            evaluated: doc.evaluated,
        };
        mesh.check().with_context(|| format!("{}", dir.display()))?;
        Ok(mesh)
    }

    fn check(&self) -> Result<()> {
        let (nv, ne, nl) = (self.positions.len() as u32, self.edges.len() as u32, self.corner_verts.len() as u32);
        ensure!(self.face_offsets.first() == Some(&0) && self.face_offsets.last() == Some(&nl), "bad face offsets");
        ensure!(self.face_offsets.windows(2).all(|w| w[1] >= w[0] + 3), "a face of fewer than three corners");
        ensure!(self.corner_verts.iter().all(|&v| v < nv), "a corner's vertex out of range");
        ensure!(self.corner_edges.iter().all(|&e| e < ne), "a corner's edge out of range");
        ensure!(self.edges.iter().all(|e| e[0] < nv && e[1] < nv), "an edge's vertex out of range");
        let nd = self.deform_groups.len() as u32;
        ensure!(
            self.deform_offsets.len() == nv as usize + 1
                && self.deform_offsets[0] == 0
                && self.deform_offsets.last() == Some(&nd)
                && self.deform_offsets.windows(2).all(|w| w[1] >= w[0]),
            "bad deform weight offsets"
        );
        ensure!(self.deform_weights.len() == nd as usize, "deform weights and groups differ in count");
        let ng = self.vertex_groups.len() as u32;
        ensure!(self.deform_groups.iter().all(|&g| g < ng), "a deform weight's group out of range");
        Ok(())
    }

    /// A float attribute of `domain`, flat; `None` without it.
    pub fn floats(&self, name: &str, domain: &str) -> Option<&[f32]> {
        self.attributes.iter().find(|a| a.name == name && a.domain == domain).and_then(|a| match &a.values {
            Numbers::Floats(v) => Some(&v[..]),
            _ => None,
        })
    }

    /// Vertex group `g`'s weight per vertex (0 off the group).
    pub fn group_weight(&self, g: usize) -> Vec<f32> {
        let mut w = vec![0.0; self.vertex_count()];
        for (v, r) in self.deform_offsets.windows(2).enumerate() {
            for i in r[0] as usize..r[1] as usize {
                if self.deform_groups[i] as usize == g {
                    w[v] = self.deform_weights[i];
                }
            }
        }
        w
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    pub fn corner_count(&self) -> usize {
        self.corner_verts.len()
    }
    pub fn face_count(&self) -> usize {
        self.face_offsets.len() - 1
    }
}

// =================================================================================================== the point cache

/// A point cache's file format (`cache_format`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheFormat {
    /// Little-endian: `POINTCACHE2\0`, version, points, start, sampling, samples; then samples × points × xyz.
    Pc2,
    /// Big-endian: samples, points, a time per sample (seconds); then samples × points × xyz.
    Mdd,
}

/// A PC2 or MDD file, memory-mapped.
pub struct PointCache {
    map: Mmap,
    format: CacheFormat,
    points: usize,
    samples: usize,
    data: usize,
    /// PC2: the first sample's frame and the frames between samples.
    pub start: f32,
    pub sampling: f32,
    /// MDD: each sample's time (seconds).
    pub times: Vec<f32>,
}

impl PointCache {
    pub fn open(path: impl AsRef<Path>, format: CacheFormat) -> Result<PointCache> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        // SAFETY: the cache is a file this process only reads; nothing here writes or truncates it while mapped.
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("cannot map {}", path.display()))?;
        let at = |i: usize| -> Result<[u8; 4]> {
            map.get(i..i + 4)
                .map(|c| [c[0], c[1], c[2], c[3]])
                .ok_or_else(|| anyhow!("{}: too short for its header", path.display()))
        };
        let (points, samples, data, start, sampling, times) = match format {
            CacheFormat::Pc2 => {
                ensure!(map.get(..12) == Some(b"POINTCACHE2\0"), "{}: not a PC2 file", path.display());
                let version = i32::from_le_bytes(at(12)?);
                ensure!(version == 1, "{}: PC2 version {version} not implemented", path.display());
                let points = i32::from_le_bytes(at(16)?);
                let samples = i32::from_le_bytes(at(28)?);
                ensure!(points >= 0 && samples > 0, "{}: {points} points, {samples} samples", path.display());
                let start = f32::from_le_bytes(at(20)?);
                let sampling = f32::from_le_bytes(at(24)?);
                (points as usize, samples as usize, 32, start, sampling, Vec::new())
            }
            CacheFormat::Mdd => {
                let samples = i32::from_be_bytes(at(0)?);
                let points = i32::from_be_bytes(at(4)?);
                ensure!(points >= 0 && samples > 0, "{}: {points} points, {samples} samples", path.display());
                let times = (0..samples as usize).map(|i| at(8 + 4 * i).map(f32::from_be_bytes)).collect::<Result<_>>()?;
                (points as usize, samples as usize, 8 + 4 * samples as usize, 0.0, 1.0, times)
            }
        };
        let want = data + samples * points * 12;
        ensure!(
            map.len() >= want,
            "{}: {} bytes, its header needs {want} ({samples} samples of {points} points)",
            path.display(),
            map.len()
        );
        Ok(PointCache { map, format, points, samples, data, start, sampling, times })
    }

    pub fn format(&self) -> CacheFormat {
        self.format
    }
    pub fn points(&self) -> usize {
        self.points
    }
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Point `p` of sample `s`, as stored.
    #[inline]
    pub fn point(&self, s: usize, p: usize) -> [f32; 3] {
        let i = self.data + (s * self.points + p) * 12;
        let b = &self.map[i..i + 12];
        let w = |k: usize| [b[k], b[k + 1], b[k + 2], b[k + 3]];
        match self.format {
            CacheFormat::Pc2 => [f32::from_le_bytes(w(0)), f32::from_le_bytes(w(4)), f32::from_le_bytes(w(8))],
            CacheFormat::Mdd => [f32::from_be_bytes(w(0)), f32::from_be_bytes(w(4)), f32::from_be_bytes(w(8))],
        }
    }
}

// ======================================================================================================== the settings

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeMode {
    Frame,
    Time,
    Factor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayMode {
    Scene,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    None,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeformMode {
    Overwrite,
    Integrate,
}

/// The modifier's numbers an F-curve can animate: the walk sets them per frame from the evaluator ([`Values::set`]
/// by RNA name), as saved otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Values {
    pub frame_start: f64,
    pub frame_scale: f64,
    pub eval_frame: f64,
    pub eval_time: f64,
    pub eval_factor: f64,
    pub factor: f64,
}

impl Values {
    /// Set the value of the modifier's property `prop` (its RNA name: `eval_frame`...).
    pub fn set(&mut self, prop: &str, v: f64) -> Result<()> {
        let slot = match prop {
            "frame_start" => &mut self.frame_start,
            "frame_scale" => &mut self.frame_scale,
            "eval_frame" => &mut self.eval_frame,
            "eval_time" => &mut self.eval_time,
            "eval_factor" => &mut self.eval_factor,
            "factor" => &mut self.factor,
            p => bail!("mesh cache: animated property '{p}' not implemented"),
        };
        *slot = v;
        Ok(())
    }
}

/// A Mesh Cache modifier's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub format: CacheFormat,
    /// The cache's path as the scene holds it.
    pub file: String,
    pub time_mode: TimeMode,
    pub play_mode: PlayMode,
    pub interpolation: Interpolation,
    pub deform_mode: DeformMode,
    /// Rows of the turn from the cache's axes to the mesh's, `flip_axis` applied (entries 0 or ±1).
    pub axes: [[i8; 3]; 3],
    pub vertex_group: Option<String>,
    pub invert_vertex_group: bool,
    pub values: Values,
}

fn axis(name: &str, what: &str) -> Result<[i8; 3]> {
    Ok(match name {
        "POS_X" => [1, 0, 0],
        "POS_Y" => [0, 1, 0],
        "POS_Z" => [0, 0, 1],
        "NEG_X" => [-1, 0, 0],
        "NEG_Y" => [0, -1, 0],
        "NEG_Z" => [0, 0, -1],
        a => bail!("mesh cache: {what} {a} not implemented"),
    })
}

impl Settings {
    /// A `MESH_CACHE` modifier's settings, from the scene file.
    pub fn from_modifier(m: &Modifier) -> Result<Settings> {
        ensure!(m.kind == "MESH_CACHE", "{}: not a mesh cache", m.label());
        let enumv = |key: &str, table: &[&str]| -> Result<usize> {
            let v = m.str(key)?;
            table.iter().position(|t| *t == v).ok_or_else(|| anyhow!("{}: {key} {v} not implemented", m.label()))
        };
        let format = [CacheFormat::Pc2, CacheFormat::Mdd][enumv("cache_format", &["PC2", "MDD"])?];
        let time_mode = [TimeMode::Frame, TimeMode::Time, TimeMode::Factor][enumv("time_mode", &["FRAME", "TIME", "FACTOR"])?];
        let play_mode = [PlayMode::Scene, PlayMode::Custom][enumv("play_mode", &["SCENE", "CUSTOM"])?];
        let interpolation = [Interpolation::None, Interpolation::Linear][enumv("interpolation", &["NONE", "LINEAR"])?];
        let deform_mode = [DeformMode::Overwrite, DeformMode::Integrate][enumv("deform_mode", &["OVERWRITE", "INTEGRATE"])?];
        let forward = axis(m.str("forward_axis")?, "forward axis")?;
        let up = axis(m.str("up_axis")?, "up axis")?;
        ensure!(
            (0..3).all(|i| forward[i] * up[i] == 0),
            "{}: forward axis {} and up axis {} are parallel",
            m.label(),
            m.str("forward_axis")?,
            m.str("up_axis")?
        );
        // The turn taking +Y to `forward` and +Z to `up` (so +X to forward × up), as columns.
        let right = [
            forward[1] * up[2] - forward[2] * up[1],
            forward[2] * up[0] - forward[0] * up[2],
            forward[0] * up[1] - forward[1] * up[0],
        ];
        let cols = [right, forward, up];
        let mut axes = [[0i8; 3]; 3];
        for (r, row) in axes.iter_mut().enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                *x = cols[c][r];
            }
        }
        for f in m.flags("flip_axis")? {
            let r = match f {
                "X" => 0,
                "Y" => 1,
                "Z" => 2,
                a => bail!("{}: flip axis {a} not implemented", m.label()),
            };
            for x in &mut axes[r] {
                *x = -*x;
            }
        }
        let group = m.str("vertex_group")?;
        let file = m.file.clone().unwrap_or(m.str("filepath")?.to_string());
        ensure!(!file.is_empty(), "{}: no cache file", m.label());
        Ok(Settings {
            format,
            file,
            time_mode,
            play_mode,
            interpolation,
            deform_mode,
            axes,
            vertex_group: (!group.is_empty()).then(|| group.to_string()),
            invert_vertex_group: m.bool("invert_vertex_group")?,
            values: Values {
                frame_start: m.f64("frame_start")?,
                frame_scale: m.f64("frame_scale")?,
                eval_frame: m.f64("eval_frame")?,
                eval_time: m.f64("eval_time")?,
                eval_factor: m.f64("eval_factor")?,
                factor: m.f64("factor")?,
            },
        })
    }
}

// ========================================================================================================= playback

/// A mesh with its Mesh Cache modifier: the positions it plays on a frame.
pub struct MeshCache<'a> {
    mesh: &'a Mesh,
    pub settings: Settings,
    cache: PointCache,
    /// The scene's frames per second (`fps / fps_base`).
    fps: f64,
    /// Per vertex, the vertex group's weight (inverted when asked); `None` without a group.
    weights: Option<Vec<f32>>,
    identity_axes: bool,
}

impl<'a> MeshCache<'a> {
    /// `fps`: the scene's `fps / fps_base`.
    pub fn new(mesh: &'a Mesh, settings: Settings, cache: PointCache, fps: f64) -> Result<MeshCache<'a>> {
        ensure!(
            cache.format() == settings.format,
            "mesh cache of '{}': the settings say {:?}, the file is {:?}",
            mesh.object,
            settings.format,
            cache.format()
        );
        ensure!(
            cache.points() == mesh.vertex_count(),
            "mesh cache of '{}': {} points in {}, the mesh has {} vertices",
            mesh.object,
            cache.points(),
            settings.file,
            mesh.vertex_count()
        );
        ensure!(fps > 0.0, "mesh cache of '{}': fps {fps}", mesh.object);
        let weights = match &settings.vertex_group {
            None => None,
            Some(g) => {
                let i = mesh
                    .vertex_groups
                    .iter()
                    .position(|n| n == g)
                    .ok_or_else(|| anyhow!("mesh cache of '{}': vertex group '{g}' is not on the mesh", mesh.object))?;
                let w = mesh.group_weight(i);
                Some(if settings.invert_vertex_group { w.iter().map(|x| 1.0 - x).collect() } else { w })
            }
        };
        let identity_axes = settings.axes == [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        Ok(MeshCache { mesh, settings, cache, fps, weights, identity_axes })
    }

    pub fn mesh(&self) -> &Mesh {
        self.mesh
    }
    pub fn cache(&self) -> &PointCache {
        &self.cache
    }

    /// The (unclamped) sample index on scene frame `frame` with `values`, in Blender's 32-bit floats.
    pub fn sample_index(&self, frame: f64, values: &Values) -> Result<f32> {
        let s = &self.settings;
        let fps = self.fps as f32;
        let x: f32 = match s.play_mode {
            PlayMode::Scene => {
                let f = match s.time_mode {
                    TimeMode::Frame => frame as f32,
                    TimeMode::Time | TimeMode::Factor => frame as f32 / fps,
                };
                f * values.frame_scale as f32 - values.frame_start as f32
            }
            PlayMode::Custom => match s.time_mode {
                TimeMode::Frame => values.eval_frame as f32,
                TimeMode::Time => values.eval_time as f32,
                TimeMode::Factor => values.eval_factor as f32,
            },
        };
        ensure!(x.is_finite(), "mesh cache of '{}': time {x} on frame {frame}", self.mesh.object);
        let n = self.cache.samples();
        Ok(match (s.time_mode, self.cache.format()) {
            (TimeMode::Frame, _) => x,
            (TimeMode::Factor, _) => x * n as f32,
            (TimeMode::Time, CacheFormat::Pc2) => (x / fps - self.cache.start) / self.cache.sampling,
            (TimeMode::Time, CacheFormat::Mdd) => {
                let t = &self.cache.times;
                if x <= t[0] || n == 1 {
                    0.0
                } else if x >= t[n - 1] {
                    (n - 1) as f32
                } else {
                    let i = t.partition_point(|&ti| ti <= x) - 1;
                    i as f32 + (x - t[i]) / (t[i + 1] - t[i])
                }
            }
        })
    }

    /// The vertex positions on scene frame `frame` (fractional frames too) with the modifier's animated `values`
    /// (`self.settings.values` when nothing animates them), in the mesh's space.
    pub fn positions(&self, frame: f64, values: &Values, out: &mut [[f32; 3]]) -> Result<()> {
        let mesh = self.mesh;
        let nv = mesh.vertex_count();
        ensure!(out.len() == nv, "mesh cache of '{}': {} positions asked, {nv} vertices", mesh.object, out.len());
        let blend = self.weights.is_some() || values.factor != 1.0 || self.settings.deform_mode == DeformMode::Integrate;
        if blend && let Some(k) = &mesh.shape_keys {
            bail!(
                "mesh cache of '{}': a blend ({:?}, factor {}, vertex group {:?}) over shape keys {k:?} not implemented",
                mesh.object,
                self.settings.deform_mode,
                values.factor,
                self.settings.vertex_group
            );
        }
        let n = self.cache.samples();
        let idx = self.sample_index(frame, values)?.clamp(0.0, (n - 1) as f32);
        let (i0, i1, t) = match self.settings.interpolation {
            Interpolation::None => {
                let i = ((idx + 0.5).floor() as usize).min(n - 1);
                (i, i, 0.0f32)
            }
            Interpolation::Linear => {
                let i = (idx.floor() as usize).min(n - 1);
                let t = idx - i as f32;
                if t == 0.0 || i + 1 >= n { (i, i, 0.0) } else { (i, i + 1, t) }
            }
        };
        let s = 1.0 - t;
        let a = &self.settings.axes;
        let factor = values.factor as f32;
        for (v, o) in out.iter_mut().enumerate() {
            let p0 = self.cache.point(i0, v);
            let q = if i1 == i0 {
                p0
            } else {
                let p1 = self.cache.point(i1, v);
                [s * p0[0] + t * p1[0], s * p0[1] + t * p1[1], s * p0[2] + t * p1[2]]
            };
            let q = if self.identity_axes {
                q
            } else {
                let row = |r: [i8; 3]| r[0] as f32 * q[0] + r[1] as f32 * q[1] + r[2] as f32 * q[2];
                [row(a[0]), row(a[1]), row(a[2])]
            };
            let w = match &self.weights {
                Some(g) => factor * g[v],
                None => factor,
            };
            *o = if w == 1.0 {
                q
            } else {
                let p = mesh.positions[v];
                let u = 1.0 - w;
                [u * p[0] + w * q[0], u * p[1] + w * q[1], u * p[2] + w * q[2]]
            };
        }
        Ok(())
    }
}

// =========================================================================================================== normals

/// `acos` as Blender takes a corner's angle and a fan's edge angles: a cubic in `|x|` times `√(1 − |x|)`, within
/// 4.5e-5 rad of the exact one (its numbers, not the exact `acos`, are what the cases and the bench agree with).
#[inline]
pub fn acos_approx(x: f64) -> f64 {
    let f = x.abs().min(1.0);
    let a = (1.0 - f).sqrt() * (1.570_796_326_7 + f * (-0.213_300_989 + f * (0.077_980_478 + f * -0.021_640_95)));
    if x < 0.0 { PI - a } else { a }
}

/// [`acos_approx`] in 32-bit floats (a corner's angle as Blender sums it).
#[inline]
fn acos_approx32(x: f32) -> f32 {
    let f = x.abs().min(1.0);
    let a = (1.0 - f).sqrt() * (std::f32::consts::FRAC_PI_2 + f * (-0.213_300_99 + f * (0.077_980_48 + f * -0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

#[inline]
fn v3(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

/// A fan's space on one shape.
#[derive(Debug, Clone, Copy, Default)]
struct Space {
    lnor: DVec3,
    ra: f64,
    r: DVec3,
    o: DVec3,
    span: f64,
}

/// What [`Normals`] reuses from shape to shape (no allocation per frame).
#[derive(Debug, Clone, Default)]
pub struct NormalsWork {
    face: Vec<DVec3>,
    sum: Vec<DVec3>,
    sum32: Vec<[f32; 3]>,
    space: Vec<Space>,
    custom: Vec<DVec3>,
}

/// A mesh's corner normals and triangles on any shape of it (its topology, sharpness and custom normals fixed).
#[derive(Debug, Clone)]
pub struct Normals {
    domain: NormalsDomain,
    nv: usize,
    face_offsets: Vec<u32>,
    corner_verts: Vec<u32>,
    corner_face: Vec<u32>,
    corner_next: Vec<u32>,
    corner_prev: Vec<u32>,
    /// Each corner's fan (`CORNER`), or its vertex (`POINT`).
    corner_fan: Vec<u32>,
    fans: usize,
    fan_vertex: Vec<u32>,
    /// Per fan, its edges' far vertices: `fan_edges[fan_edge_offsets[f] .. fan_edge_offsets[f + 1]]`.
    fan_edge_offsets: Vec<u32>,
    fan_edges: Vec<u32>,
    /// Per fan, its reference and other edge's far vertex (equal for a closed fan).
    fan_ref: Vec<u32>,
    fan_other: Vec<u32>,
    /// The distinct custom normals: per entry its fan and `(α, β)`; empty without custom normals.
    custom: Vec<(u32, [f64; 2])>,
    /// Per corner, its entry in `custom`.
    corner_custom: Vec<u32>,
    has_ngons: bool,
    triangles: usize,
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[parent[x as usize] as usize];
        parent[x as usize] = p;
        x = p;
    }
    x
}

impl Normals {
    pub fn new(mesh: &Mesh) -> Result<Normals> {
        let nv = mesh.vertex_count();
        let nl = mesh.corner_count();
        let nf = mesh.face_count();
        let ne = mesh.edges.len();
        let cv = &mesh.corner_verts;
        let mut corner_face = vec![0u32; nl];
        let mut corner_next = vec![0u32; nl];
        let mut corner_prev = vec![0u32; nl];
        let mut triangles = 0;
        let mut has_ngons = false;
        for f in 0..nf {
            let (a, b) = (mesh.face_offsets[f] as usize, mesh.face_offsets[f + 1] as usize);
            triangles += b - a - 2;
            has_ngons |= b - a > 4;
            for c in a..b {
                corner_face[c] = f as u32;
                corner_next[c] = if c + 1 == b { a } else { c + 1 } as u32;
                corner_prev[c] = if c == a { b - 1 } else { c - 1 } as u32;
            }
        }
        // Smooth edges: two corners, both faces smooth, wound alike, not marked sharp.
        let mut users = vec![(0u32, u32::MAX, u32::MAX); ne];
        for (c, &e) in mesh.corner_edges.iter().enumerate() {
            let u = &mut users[e as usize];
            if u.0 == 0 {
                u.1 = c as u32;
            } else if u.0 == 1 {
                u.2 = c as u32;
            }
            u.0 += 1;
        }
        let smooth_face = |c: u32| !mesh.sharp_faces[corner_face[c as usize] as usize];
        let smooth_edge: Vec<bool> = (0..ne)
            .map(|e| {
                let (n, c1, c2) = users[e];
                n == 2
                    && !mesh.sharp_edges[e]
                    && smooth_face(c1)
                    && smooth_face(c2)
                    && cv[c1 as usize] == cv[corner_next[c2 as usize] as usize]
            })
            .collect();
        let domain = if mesh.custom_normals.is_some() { NormalsDomain::Corner } else { mesh.normals_domain };
        let (corner_fan, fans) = match domain {
            NormalsDomain::Face => (Vec::new(), 0),
            NormalsDomain::Point => (cv.clone(), nv),
            NormalsDomain::Corner => {
                let mut parent: Vec<u32> = (0..nl as u32).collect();
                let join = |a: u32, b: u32, parent: &mut Vec<u32>| {
                    let (ra, rb) = (find(parent, a), find(parent, b));
                    if ra != rb {
                        parent[ra.max(rb) as usize] = ra.min(rb);
                    }
                };
                for e in 0..ne {
                    if smooth_edge[e] {
                        let (_, c1, c2) = users[e];
                        join(c1, corner_next[c2 as usize], &mut parent);
                        join(corner_next[c1 as usize], c2, &mut parent);
                    }
                }
                let mut id = vec![u32::MAX; nl];
                let mut fan = vec![0u32; nl];
                let mut n = 0u32;
                for c in 0..nl {
                    let r = find(&mut parent, c as u32) as usize;
                    if id[r] == u32::MAX {
                        id[r] = n;
                        n += 1;
                    }
                    fan[c] = id[r];
                }
                (fan, n as usize)
            }
        };
        let mut normals = Normals {
            domain,
            nv,
            face_offsets: mesh.face_offsets.clone(),
            corner_verts: cv.clone(),
            corner_face,
            corner_next,
            corner_prev,
            corner_fan,
            fans,
            fan_vertex: Vec::new(),
            fan_edge_offsets: Vec::new(),
            fan_edges: Vec::new(),
            fan_ref: Vec::new(),
            fan_other: Vec::new(),
            custom: Vec::new(),
            corner_custom: Vec::new(),
            has_ngons,
            triangles,
        };
        if domain == NormalsDomain::Corner {
            normals.fan_spaces(mesh, &smooth_edge)?;
        }
        if let Some(shapes) = &mesh.custom_normals {
            let per_corner =
                normals.recover(&shapes[0]).with_context(|| format!("custom normals of '{}'", mesh.object))?;
            // The distinct (fan, α, β): a fan's corners mostly share theirs.
            let mut seen = std::collections::HashMap::new();
            let mut entries = Vec::new();
            normals.corner_custom = per_corner
                .iter()
                .enumerate()
                .map(|(c, ab)| {
                    let fan = normals.corner_fan[c];
                    *seen.entry((fan, ab[0].to_bits(), ab[1].to_bits())).or_insert_with(|| {
                        entries.push((fan, *ab));
                        entries.len() as u32 - 1
                    })
                })
                .collect();
            normals.custom = entries;
        }
        Ok(normals)
    }

    /// Per fan: its vertex, its edges, its reference and other edges.
    fn fan_spaces(&mut self, mesh: &Mesh, smooth_edge: &[bool]) -> Result<()> {
        let nl = self.corner_verts.len();
        let cv = &self.corner_verts;
        let mut first = vec![u32::MAX; self.fans];
        let mut prev_boundary = vec![u32::MAX; self.fans];
        let mut next_boundary = vec![u32::MAX; self.fans];
        let mut edges: Vec<Vec<u32>> = vec![Vec::new(); self.fans];
        for c in 0..nl {
            let f = self.corner_fan[c] as usize;
            let (next, prev) = (self.corner_next[c] as usize, self.corner_prev[c] as usize);
            first[f] = first[f].min(c as u32);
            if !smooth_edge[mesh.corner_edges[prev] as usize] && prev_boundary[f] == u32::MAX {
                prev_boundary[f] = c as u32;
            }
            if !smooth_edge[mesh.corner_edges[c] as usize] && next_boundary[f] == u32::MAX {
                next_boundary[f] = c as u32;
            }
            for far in [cv[next], cv[prev]] {
                if !edges[f].contains(&far) {
                    edges[f].push(far);
                }
            }
        }
        self.fan_vertex = first.iter().map(|&c| cv[c as usize]).collect();
        self.fan_ref = Vec::with_capacity(self.fans);
        self.fan_other = Vec::with_capacity(self.fans);
        for f in 0..self.fans {
            let (p, n) = (prev_boundary[f], next_boundary[f]);
            match (p == u32::MAX, n == u32::MAX) {
                (true, true) => {
                    let r = cv[self.corner_next[first[f] as usize] as usize];
                    self.fan_ref.push(r);
                    self.fan_other.push(r);
                }
                (false, false) => {
                    self.fan_ref.push(cv[self.corner_prev[p as usize] as usize]);
                    self.fan_other.push(cv[self.corner_next[n as usize] as usize]);
                }
                _ => bail!("the fan of vertex {} has one boundary edge", self.fan_vertex[f]),
            }
        }
        self.fan_edge_offsets = Vec::with_capacity(self.fans + 1);
        self.fan_edge_offsets.push(0);
        for e in &edges {
            self.fan_edges.extend_from_slice(e);
            self.fan_edge_offsets.push(self.fan_edges.len() as u32);
        }
        Ok(())
    }

    pub fn work(&self) -> NormalsWork {
        NormalsWork {
            face: vec![DVec3::ZERO; self.face_offsets.len() - 1],
            sum: vec![DVec3::ZERO; self.fans],
            sum32: vec![[0.0; 3]; self.fans],
            space: vec![Space::default(); if self.domain == NormalsDomain::Corner { self.fans } else { 0 }],
            custom: vec![DVec3::ZERO; self.custom.len()],
        }
    }

    pub fn domain(&self) -> NormalsDomain {
        self.domain
    }
    pub fn triangle_count(&self) -> usize {
        self.triangles
    }

    /// Face normals: Newell's sums in 32-bit floats from the last corner, normalised.
    fn face_normals(&self, p: &[[f32; 3]], out: &mut [DVec3]) {
        for (f, o) in out.iter_mut().enumerate() {
            let (a, b) = (self.face_offsets[f] as usize, self.face_offsets[f + 1] as usize);
            let mut n = [0.0f32; 3];
            let mut u = p[self.corner_verts[b - 1] as usize];
            for c in a..b {
                let v = p[self.corner_verts[c] as usize];
                n[0] += (u[1] - v[1]) * (u[2] + v[2]);
                n[1] += (u[2] - v[2]) * (u[0] + v[0]);
                n[2] += (u[0] - v[0]) * (u[1] + v[1]);
                u = v;
            }
            *o = v3(n).normalize_or_zero();
        }
    }

    /// The angle of corner `c`, in 32-bit floats as Blender (directions normalised, `acos_approx`).
    #[inline]
    fn corner_angle(&self, p: &[[f32; 3]], c: usize) -> f32 {
        let at = p[self.corner_verts[c] as usize];
        let dir = |w: u32| {
            let q = p[self.corner_verts[w as usize] as usize];
            let d = [q[0] - at[0], q[1] - at[1], q[2] - at[2]];
            let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            [d[0] / n, d[1] / n, d[2] / n]
        };
        let (a, b) = (dir(self.corner_prev[c]), dir(self.corner_next[c]));
        acos_approx32(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
    }

    /// Per fan (or vertex), its normalised sum of face normal × corner angle, into `work.sum`: summed in 32-bit
    /// floats in corner order as Blender (a fan whose faces nearly cancel, a folded vertex, shows its rounding: 64-bit
    /// sums differ from Blender's by up to 3e-4 there).
    fn fan_normals(&self, p: &[[f32; 3]], work: &mut NormalsWork) -> Result<()> {
        self.face_normals(p, &mut work.face);
        work.sum32.iter_mut().for_each(|s| *s = [0.0; 3]);
        for c in 0..self.corner_verts.len() {
            let w = self.corner_angle(p, c);
            let n = work.face[self.corner_face[c] as usize];
            let s = &mut work.sum32[self.corner_fan[c] as usize];
            s[0] += n.x as f32 * w;
            s[1] += n.y as f32 * w;
            s[2] += n.z as f32 * w;
        }
        for (s, s32) in work.sum.iter_mut().zip(&work.sum32) {
            *s = v3(*s32).normalize_or_zero();
        }
        Ok(())
    }

    /// Each fan's space (custom normals) on shape `p`, from `work.sum`.
    fn spaces(&self, p: &[[f32; 3]], work: &mut NormalsWork) -> Result<()> {
        for f in 0..self.fans {
            let lnor = work.sum[f];
            let v = self.fan_vertex[f] as usize;
            let at = v3(p[v]);
            let edges = &self.fan_edges[self.fan_edge_offsets[f] as usize..self.fan_edge_offsets[f + 1] as usize];
            let ra = edges.iter().map(|&e| acos_approx((v3(p[e as usize]) - at).normalize_or_zero().dot(lnor))).sum::<f64>()
                / edges.len() as f64;
            let (rv, ov) = (self.fan_ref[f] as usize, self.fan_other[f] as usize);
            let flat = |w: usize| {
                let d = v3(p[w]) - at;
                (d - lnor * d.dot(lnor)).normalize_or_zero()
            };
            let r = flat(rv);
            if lnor == DVec3::ZERO || r == DVec3::ZERO {
                // no space on this shape: its custom normals are zero (`decode`)
                work.space[f] = Space::default();
                continue;
            }
            let o = lnor.cross(r);
            let span = if rv == ov {
                TAU
            } else {
                let other = flat(ov);
                // The two boundary edges' far ends at one place (a seam of doubled vertices): a whole turn.
                let d = span_dot32(p, v, rv, ov, lnor);
                let a = d.acos() as f64;
                if d >= 1.0 - 1e-6 {
                    TAU
                } else if o.dot(other) < 0.0 {
                    TAU - a
                } else {
                    a
                }
            };
            work.space[f] = Space { lnor, ra, r, o, span };
        }
        Ok(())
    }

    /// `(α, β)` per corner from Blender's corner normals of the rest shape, as read (not rounded to Blender's whole
    /// steps: our rest space differs from Blender's by its rounding, and the unrounded reading rebuilds the rest exactly
    /// and the deformed shapes better). A corner Blender gives no normal at all at rest (seen on fans closed but for
    /// one sharp edge) has none on any shape: kept as NaN, rebuilt as zero.
    fn recover(&self, rest: &NormalShape) -> Result<Vec<[f64; 2]>> {
        let nl = self.corner_verts.len();
        ensure!(
            rest.positions.len() == self.nv && rest.corner_normals.len() == nl,
            "a shape of {} vertices and {} corner normals",
            rest.positions.len(),
            rest.corner_normals.len()
        );
        let mut work = self.work();
        self.fan_normals(&rest.positions, &mut work)?;
        self.spaces(&rest.positions, &mut work)?;
        Ok((0..nl)
            .map(|c| {
                if rest.corner_normals[c] == [0.0; 3] {
                    return [f64::NAN; 2];
                }
                let s = work.space[self.corner_fan[c] as usize];
                if s.lnor == DVec3::ZERO {
                    return [f64::NAN; 2];
                }
                let n = v3(rest.corner_normals[c]).normalize_or_zero();
                let a = n.cross(s.lnor).length().atan2(n.dot(s.lnor));
                let qa = if a <= s.ra { a / s.ra } else { -(TAU - a) / (TAU - s.ra) };
                let az = n.dot(s.o).atan2(n.dot(s.r)).rem_euclid(TAU);
                let qb = if az <= s.span { az / s.span } else { -(TAU - az) / (TAU - s.span) };
                [qa, qb]
            })
            .collect())
    }

    /// Blender's corner normals of shape `p` (the mesh's vertex positions) into `out` (a normal per corner).
    pub fn corner_normals(&self, p: &[[f32; 3]], work: &mut NormalsWork, out: &mut [DVec3]) -> Result<()> {
        ensure!(p.len() == self.nv, "{} positions for {} vertices", p.len(), self.nv);
        ensure!(out.len() == self.corner_verts.len(), "{} normals for {} corners", out.len(), self.corner_verts.len());
        if self.domain == NormalsDomain::Face {
            self.face_normals(p, &mut work.face);
            for (c, o) in out.iter_mut().enumerate() {
                *o = work.face[self.corner_face[c] as usize];
            }
            return Ok(());
        }
        self.fan_normals(p, work)?;
        if self.custom.is_empty() {
            for (c, o) in out.iter_mut().enumerate() {
                *o = work.sum[self.corner_fan[c] as usize];
            }
            return Ok(());
        }
        self.spaces(p, work)?;
        for (&(fan, ab), n) in self.custom.iter().zip(&mut work.custom) {
            *n = decode(&work.space[fan as usize], ab);
        }
        for (o, &i) in out.iter_mut().zip(&self.corner_custom) {
            *o = work.custom[i as usize];
        }
        Ok(())
    }

    /// Blender's triangles of shape `p` (`loop_triangles`: three corners each, face after face): a triangle as it
    /// is; a quad split along its first diagonal, or its second when the two halves face apart; `Err` for a face of
    /// more corners.
    pub fn triangles(&self, p: &[[f32; 3]], out: &mut [[u32; 3]]) -> Result<()> {
        ensure!(!self.has_ngons, "triangles of a face of more than four corners (Blender's polygon fill) not implemented");
        ensure!(out.len() == self.triangles, "{} triangles asked, the mesh has {}", out.len(), self.triangles);
        let mut t = 0;
        for f in 0..self.face_offsets.len() - 1 {
            let (a, b) = (self.face_offsets[f], self.face_offsets[f + 1]);
            if b - a == 3 {
                out[t] = [a, a + 1, a + 2];
                t += 1;
                continue;
            }
            let q = |i: u32| v3(p[self.corner_verts[(a + i) as usize] as usize]);
            let (p0, p1, p2, p3) = (q(0), q(1), q(2), q(3));
            let flip = (p1 - p0).cross(p2 - p0).dot((p2 - p0).cross(p3 - p0)) < 0.0;
            if flip {
                out[t] = [a, a + 1, a + 3];
                out[t + 1] = [a + 1, a + 2, a + 3];
            } else {
                out[t] = [a, a + 1, a + 2];
                out[t + 1] = [a, a + 2, a + 3];
            }
            t += 2;
        }
        Ok(())
    }
}

/// The dot product of the edges from `v` to `rv` and to `ov` flattened square to `lnor`, in 32-bit floats as
/// Blender's span (normalised, flattened, normalised again), clamped to [-1, 1].
fn span_dot32(p: &[[f32; 3]], v: usize, rv: usize, ov: usize, lnor: DVec3) -> f32 {
    let l = [lnor.x as f32, lnor.y as f32, lnor.z as f32];
    let flat = |w: usize| {
        let mut d = [p[w][0] - p[v][0], p[w][1] - p[v][1], p[w][2] - p[v][2]];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        d = [d[0] / n, d[1] / n, d[2] / n];
        let k = d[0] * l[0] + d[1] * l[1] + d[2] * l[2];
        d = [d[0] - l[0] * k, d[1] - l[1] * k, d[2] - l[2] * k];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        [d[0] / n, d[1] / n, d[2] / n]
    };
    let (a, b) = (flat(rv), flat(ov));
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0)
}

/// A custom normal `(α, β)` in fan space `s`.
#[inline]
fn decode(s: &Space, [alpha, beta]: [f64; 2]) -> DVec3 {
    if alpha.is_nan() || s.lnor == DVec3::ZERO {
        return DVec3::ZERO;
    }
    let a = if alpha >= 0.0 { alpha * s.ra } else { TAU + alpha * (TAU - s.ra) };
    let b = if beta >= 0.0 { beta * s.span } else { TAU + beta * (TAU - s.span) };
    let ((sa, ca), (sb, cb)) = (a.sin_cos(), b.sin_cos());
    s.lnor * ca + (s.r * cb + s.o * sb) * sa
}
