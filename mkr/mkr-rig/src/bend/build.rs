//! A build's bend fits without Blender (`specs/native_bake.md` (v)): for each bending mesh its fit frames' positions
//! from `skin::SceneSkin` and corner normals from `meshcache::Normals`, the fit ([`Topology::fit`]), and the native
//! self-check: the fit's rebuild against `Normals` on the check frames, `[max, p99, p99.9]` degrees as `Lit.check`
//! reported a mesh's `normal_deg` (here in object space on the evaluator's own positions: the encoding's error, not the
//! rows').
//!
//! Reuse: a fit is kept in a store (`<key>.fit`, with its corners' fans) under a key of its inputs (the code's
//! identity, the part's key or the mesh itself, the skin's settings, and per fit frame the rows the skin reads:
//! the object's matrix, its shape key values, its armatures' matrices and pose matrices), its self-check
//! (`<key>.check`) under the fit's key and the check frames' rows; a build whose member did not move on those frames
//! reads, skins and fits nothing of it.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, Result, anyhow};
use rayon::prelude::*;

use super::{Fit, Shape, Topology, degrees, stats};
use crate::frame::{Frame, Layout};
use crate::math::DVec3;
use crate::meshcache::{Mesh, Normals};
use crate::scene::Scene;
use crate::skin::{SceneSkin, Spec};

/// What a build asks: the fit frames and check frames (scene frames), the bending meshes, the store.
#[derive(Debug, Clone)]
pub struct Job {
    pub fit_frames: Vec<f64>,
    pub check_frames: Vec<f64>,
    pub meshes: Vec<MeshJob>,
    /// The folder fits are kept in between builds (none: no reuse).
    pub store: Option<PathBuf>,
}

/// A bending mesh object of the scene, its rest mesh and, when it comes from a part, the part's key (else the mesh
/// itself keys it).
#[derive(Debug, Clone)]
pub struct MeshJob {
    pub name: String,
    pub mesh: Arc<Mesh>,
    pub key: Option<String>,
}

/// One mesh's result.
#[derive(Debug, Clone)]
pub struct Done {
    pub fit: Fit,
    /// Each corner's fan.
    pub fan: Vec<u32>,
    pub reused: bool,
    pub key: String,
    /// The self-check: `[max, p99, p99.9]` degrees of the fit's rebuild against `Normals` on the check frames.
    pub check: [f64; 3],
}

// ========================================================================================================= the key

/// A stable 128-bit hash (not cryptographic): the store's keys.
struct Hasher {
    a: u64,
    b: u64,
    n: u64,
}

impl Hasher {
    fn new() -> Hasher {
        Hasher { a: 0x6a09_e667_f3bc_c908, b: 0xbb67_ae85_84ca_a73b, n: 0 }
    }
    fn word(&mut self, w: u64) {
        self.a = (self.a ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.a ^= self.a >> 32;
        self.b = (self.b ^ w.rotate_left(31)).wrapping_add(self.a).wrapping_mul(0xff51_afd7_ed55_8ccd);
        self.b ^= self.b >> 29;
        self.n += 1;
    }
    fn bytes(&mut self, x: &[u8]) {
        self.word(x.len() as u64);
        let mut it = x.chunks_exact(8);
        for c in &mut it {
            self.word(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let mut tail = [0u8; 8];
        tail[..it.remainder().len()].copy_from_slice(it.remainder());
        self.word(u64::from_le_bytes(tail));
    }
    fn f64s(&mut self, x: impl IntoIterator<Item = f64>) {
        for v in x {
            self.word(v.to_bits());
        }
        self.word(u64::MAX);
    }
    fn hex(&self) -> String {
        let mut a = self.a ^ self.n.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        let mut b = self.b ^ a;
        for _ in 0..2 {
            a = (a ^ (b >> 31)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            b = (b ^ (a >> 29)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        }
        format!("{a:016x}{b:016x}")
    }
}

/// The rows the skin of mesh object `name` reads on a frame: (object, shape keys, [(armature object, its slot in
/// `Frame::bones`)]).
fn rows_of(scene: &Scene, layout: &Layout, name: &str, spec: &Spec) -> Result<(usize, Option<usize>, Vec<(usize, usize)>)> {
    let index = |n: &str| scene.objects.iter().position(|o| o.name == n).ok_or_else(|| anyhow!("no object '{n}'"));
    let ob = scene.object(name)?;
    let keys = match scene.shape_keys_of(ob)? {
        Some(k) => Some(scene.shape_keys.iter().position(|s| s.name == k.name).ok_or_else(|| anyhow!("no key '{}'", k.name))?),
        None => None,
    };
    let arms = spec
        .armatures
        .iter()
        .map(|a| {
            let i = index(&a.object)?;
            let slot = layout.armatures.iter().position(|&j| j == i).ok_or_else(|| anyhow!("armature '{}' not evaluated", a.object))?;
            Ok((i, slot))
        })
        .collect::<Result<_>>()?;
    Ok((index(name)?, keys, arms))
}

/// The rows the skin reads on `frames` (module doc), into `h`.
fn hash_rows(h: &mut Hasher, frames: &[&Frame], (ob, keys, arms): &(usize, Option<usize>, Vec<(usize, usize)>)) {
    h.word(frames.len() as u64);
    for fr in frames {
        h.f64s(fr.matrix_world[*ob].to_cols_array());
        if let Some(k) = keys {
            h.f64s(fr.shape_keys[*k].iter().copied());
        }
        for &(a, slot) in arms {
            h.f64s(fr.matrix_world[a].to_cols_array());
            for b in &fr.bones[slot] {
                h.f64s(b.to_cols_array());
            }
        }
    }
}

/// Everything the skin, the normals and the fit read of a rest mesh.
fn hash_mesh(h: &mut Hasher, m: &Mesh) {
    use bytemuck::cast_slice;
    let custom = m.custom_normals.iter().flatten().flat_map(|s| [cast_slice(&s.positions), cast_slice(&s.corner_normals)]);
    let arrays: [&[u8]; 11] = [
        cast_slice(&m.positions), cast_slice(&m.edges), cast_slice(&m.corner_verts), cast_slice(&m.corner_edges),
        cast_slice(&m.face_offsets), cast_slice(&m.rest_corner_normals), cast_slice(&m.deform_offsets),
        cast_slice(&m.deform_groups), cast_slice(&m.deform_weights), cast_slice(&m.shape_key_positions),
        cast_slice(&m.tri_corners),
    ];
    arrays.into_iter().chain(custom).for_each(|a| h.bytes(a));
    for flags in [&m.sharp_edges, &m.sharp_faces] {
        h.bytes(&flags.iter().map(|&b| b as u8).collect::<Vec<_>>());
    }
    m.vertex_groups.iter().chain(m.shape_keys.iter().flatten()).for_each(|n| h.bytes(n.as_bytes()));
}

/// The store's keys of a mesh (module doc): its fit's, and its self-check's (the fit's key and the check frames'
/// rows).
fn keys_of(m: &MeshJob, scene: &Scene, layout: &Layout, fits: &[&Frame], checks: &[&Frame]) -> Result<(String, String)> {
    let mut h = Hasher::new();
    h.bytes(b"mkr-rig bend fit 2");
    h.bytes(FIT_CODE.as_bytes());
    match &m.key {
        Some(k) => h.bytes(k.as_bytes()),
        None => hash_mesh(&mut h, &m.mesh),
    }
    let spec = Spec::from_scene(scene, &m.name)?;
    h.bytes(format!("{spec:?}").as_bytes());
    let rows = rows_of(scene, layout, &m.name, &spec)?;
    hash_rows(&mut h, fits, &rows);
    let fit = h.hex();
    let mut h = Hasher::new();
    h.bytes(b"mkr-rig bend check 1");
    h.bytes(fit.as_bytes());
    hash_rows(&mut h, checks, &rows);
    Ok((fit, h.hex()))
}

// ======================================================================================================= the store

const MAGIC: &[u8; 8] = b"MKBEND02";

/// Write `bytes` at `path` whole (a temporary file renamed).
fn put(path: &Path, bytes: &[u8]) -> Result<()> {
    // two meshes of the same shape have one fit, and may be fitted at once
    static WRITTEN: AtomicU32 = AtomicU32::new(0);
    let tmp = path.with_extension(format!("tmp{}-{}", std::process::id(), WRITTEN.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&tmp, bytes).with_context(|| format!("{}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("{}", path.display()))?;
    Ok(())
}

/// A fit and its corners' fans as the store keeps them.
fn save(path: &Path, fit: &Fit, fan: &[u32]) -> Result<()> {
    let mut b = Vec::with_capacity(64 + 4 * (4 * fit.vertex.len() + fit.edge_far.len()) + 20 * fit.alpha.len());
    b.extend_from_slice(MAGIC);
    for n in [fit.vertex.len(), fit.edge_far.len(), fit.alpha.len()] {
        b.extend_from_slice(&(n as u64).to_le_bytes());
    }
    for a in [&fit.vertex, &fit.reference, &fit.other, &fit.edge_offsets, &fit.edge_far] {
        b.extend(a.iter().flat_map(|x| x.to_le_bytes()));
    }
    for a in [&fit.alpha, &fit.beta] {
        b.extend(a.iter().flat_map(|x| x.to_le_bytes()));
    }
    b.extend(fan.iter().flat_map(|x| x.to_le_bytes()));
    put(path, &b)
}

fn load(path: &Path) -> Option<(Fit, Vec<u32>)> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 32 || &b[..8] != MAGIC {
        return None;
    }
    let n = |i: usize| u64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap()) as usize;
    let (nfan, ne, nl) = (n(0), n(1), n(2));
    if b.len() != 32 + 4 * (4 * nfan + 1 + ne) + 20 * nl {
        return None;
    }
    let u32s = |at: usize, k: usize| -> Vec<u32> {
        b[at..at + 4 * k].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let f64s = |at: usize, k: usize| -> Vec<f64> {
        b[at..at + 8 * k].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let at = 32 + 4 * (4 * nfan + 1 + ne);
    let fit = Fit {
        vertex: u32s(32, nfan),
        reference: u32s(32 + 4 * nfan, nfan),
        other: u32s(32 + 8 * nfan, nfan),
        edge_offsets: u32s(32 + 12 * nfan, nfan + 1),
        edge_far: u32s(32 + 4 * (4 * nfan + 1), ne),
        alpha: f64s(at, nl),
        beta: f64s(at + 8 * nl, nl),
    };
    Some((fit, u32s(at + 16 * nl, nl)))
}

fn load_check(path: &Path) -> Option<[f64; 3]> {
    let b = std::fs::read(path).ok()?;
    (b.len() == 24).then(|| std::array::from_fn(|i| f64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap())))
}

// ========================================================================================================= the run

fn dvec(p: &[[f32; 3]]) -> Vec<DVec3> {
    p.iter().map(|v| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)).collect()
}

/// Every bending mesh of `job`: its fit (reused from the store when its inputs are the same) and its self-check.
/// `frames`: the evaluator's frames covering the job's frames.
pub fn run(scene: &Scene, layout: &Layout, job: &Job, frames: &[Frame]) -> Vec<Result<Done>> {
    let at = |f: f64| frames.iter().find(|x| x.frame == f).ok_or_else(|| anyhow!("frame {f} not evaluated"));
    if let Some(s) = &job.store {
        let _ = std::fs::create_dir_all(s);
    }
    job.meshes
        .par_iter()
        .map(|m| one(scene, layout, job, m, &at).with_context(|| format!("bend fit of '{}'", m.name)))
        .collect()
}

fn one<'f>(
    scene: &Scene,
    layout: &Layout,
    job: &Job,
    m: &MeshJob,
    at: &(dyn Fn(f64) -> Result<&'f Frame> + Sync),
) -> Result<Done> {
    let fits: Vec<&Frame> = job.fit_frames.iter().map(|&f| at(f)).collect::<Result<_>>()?;
    let checks: Vec<&Frame> = job.check_frames.iter().map(|&f| at(f)).collect::<Result<_>>()?;
    let store = job.store.as_deref();
    let (key, check_key) = keys_of(m, scene, layout, &fits, &checks)?;
    let fit_path = store.map(|s| s.join(format!("{key}.fit")));
    let check_path = store.map(|s| s.join(format!("{check_key}.check")));
    // the same inputs as a build before: its fit and its self-check, nothing read, skinned or fitted
    if let (Some((fit, fan)), Some(check)) =
        (fit_path.as_deref().and_then(load), check_path.as_deref().and_then(load_check))
    {
        return Ok(Done { fit, fan, reused: true, key, check });
    }
    let mesh = &*m.mesh;
    let skin = SceneSkin::new(scene, layout, &m.name, mesh)?;
    let normals = Normals::new(mesh)?;
    let topo = Topology::of_mesh(mesh);
    let nl = mesh.corner_verts.len();
    // a frame's native shape: positions, and Blender's corner normals as `Normals` computes them
    let shape = |fr: &Frame| -> Result<(Vec<[f32; 3]>, Vec<DVec3>)> {
        let (mut work, mut out) = (skin.skin.work(), skin.skin.evaluated_local());
        skin.deform_frame(fr, &mut work, &mut out)?;
        let mut cn = vec![DVec3::ZERO; nl];
        normals.corner_normals(&out.positions, &mut normals.work(), &mut cn)?;
        Ok((out.positions, cn))
    };
    let cached = fit_path.as_deref().and_then(load).filter(|(f, fan)| {
        f.vertex == topo.vertex && f.alpha.len() == nl && f.edge_far.len() == topo.edge_far.len() && *fan == topo.fans.fan
    });
    let reused = cached.is_some();
    let fit = match cached {
        Some((f, _)) => f,
        None => {
            let shapes: Vec<(Vec<DVec3>, Vec<DVec3>)> =
                fits.par_iter().map(|fr| shape(fr).map(|(p, n)| (dvec(&p), n))).collect::<Result<_>>()?;
            let rest = dvec(&mesh.positions);
            let rest_cn: Vec<DVec3> =
                mesh.rest_corner_normals.chunks_exact(3).map(|c| DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64)).collect();
            let sh: Vec<Shape> = shapes.iter().map(|(p, n)| Shape { positions: p, normals: n }).collect();
            let fit = topo.fit(&rest, &rest_cn, &sh);
            if let Some(p) = &fit_path {
                save(p, &fit, &topo.fans.fan)?;
            }
            fit
        }
    };
    // the self-check on the check frames
    let mut ang: Vec<f64> = checks
        .par_iter()
        .map(|fr| {
            let (p, cn) = shape(fr)?;
            Ok(degrees(&topo.corner_normals(&fit, &dvec(&p)), &cn))
        })
        .collect::<Result<Vec<_>>>()?
        .concat();
    let check = stats(&mut ang);
    if let Some(p) = &check_path {
        put(p, &check.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(Done { fit, fan: topo.fans.fan.clone(), reused, key, check })
}

/// The version of what a stored fit and self-check depend on besides their keyed inputs: the fit
/// ([`Topology::fit`], `fans`), the corner normals (`meshcache::Normals`), the skin (`skin::Skin::deform`) and the
/// evaluator's rows they read. Whoever changes what any of these computes BUMPS this (notes/bendfit_doc.md): the
/// store's keys hold it, not the executable, so a rebuild that changes nothing of them reuses every fit.
pub const FIT_CODE: &str = "bend code 3";
