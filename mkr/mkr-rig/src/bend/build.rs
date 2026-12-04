//! A build's bend fits without Blender (`specs/native_bake.md` (v)): for each bending mesh its fit frames' positions
//! from `skin::SceneSkin` and corner normals from `meshcache::Normals`, the fit ([`Topology::fit`]), and the native
//! self-check: the fit's rebuild against `Normals` on the check frames, `[max, p99, p99.9]` degrees as `Lit.check`
//! reports a mesh's `normal_deg` (here in object space on the evaluator's own positions: the encoding's error, not the
//! rows').
//!
//! Reuse: a fit is kept in a store (`<key>.fit`, with its corners' fans) under a key of its inputs (the code's
//! identity, the part's key or the mesh dump's bytes, the skin's settings, and per fit frame the rows the skin reads:
//! the object's matrix, its shape key values, its armatures' matrices and pose matrices), its self-check
//! (`<key>.check`) under the fit's key and the check frames' rows; a build whose member did not move on those frames
//! reads, skins and fits nothing of it. The store also keeps each mesh's last fit (`last/`), the prior of the next one
//! ([`super::KEEP`]: a fan keeps its edges while they are about as good), as `bake_lit` takes the bake it replaces.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;
use serde::Deserialize;

use super::{Fit, Shape, Topology, degrees, stats};
use crate::frame::{Frame, Layout};
use crate::math::DVec3;
use crate::meshcache::{Mesh, Normals};
use crate::scene::Scene;
use crate::skin::{SceneSkin, Spec};

/// What a build asks: the fit frames and check frames (scene frames), the bending meshes, the store.
#[derive(Debug, Clone, Deserialize)]
pub struct Job {
    pub fit_frames: Vec<f64>,
    pub check_frames: Vec<f64>,
    /// Frames whose native positions and corner normals are written out too (measures; usually none).
    #[serde(default)]
    pub dump_frames: Vec<f64>,
    pub meshes: Vec<MeshJob>,
    /// The folder fits are kept in between builds (none: no reuse, no prior).
    #[serde(default)]
    pub store: Option<PathBuf>,
}

/// A bending mesh object of the scene, its mesh dump and, when it comes from a part, the part's key (else the dump's
/// bytes key it).
#[derive(Debug, Clone, Deserialize)]
pub struct MeshJob {
    pub name: String,
    pub mesh: PathBuf,
    #[serde(default)]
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
    /// On `dump_frames`: positions `[K · V]` and corner normals `[K · L]`.
    pub dump: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>)>,
    /// Seconds: reading, skin and normals on the fit frames, fit, check.
    pub seconds: [f64; 4],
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

/// The store's keys of a mesh (module doc): its fit's, and its self-check's (the fit's key and the check frames'
/// rows).
fn keys_of(code: &str, m: &MeshJob, scene: &Scene, layout: &Layout, fits: &[&Frame], checks: &[&Frame]) -> Result<(String, String)> {
    let mut h = Hasher::new();
    h.bytes(b"mkr-rig bend fit 2");
    h.bytes(code.as_bytes());
    match &m.key {
        Some(k) => h.bytes(k.as_bytes()),
        None => {
            for f in ["mesh.json", "mesh.bin"] {
                let p = m.mesh.join(f);
                h.bytes(&std::fs::read(&p).with_context(|| format!("{}", p.display()))?);
            }
        }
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
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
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

/// The store's file naming a mesh's last fit (by a hash of the object's name).
fn last_path(store: &Path, name: &str) -> PathBuf {
    let mut h = Hasher::new();
    h.bytes(name.as_bytes());
    store.join("last").join(h.hex())
}

// ========================================================================================================= the run

/// Blender's shapes given instead of the native ones (measures): a folder of `blender_<object>.positions.f32`
/// `[K, V, 3]` and `.normals.f32` `[K, L, 3]` on the fit frames, with `frames.json` `{"frames": [...]}`.
pub struct Given<'a>(pub &'a Path);

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn dvec(p: &[[f32; 3]]) -> Vec<DVec3> {
    p.iter().map(|v| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)).collect()
}

/// Every bending mesh of `job`: its fit (reused from the store when its inputs are the same), its self-check, its
/// dumps. `frames`: the evaluator's frames covering the job's frames; `code`: the identity of the code that fits (in
/// the store's keys); `given`: Blender's shapes instead of the native ones on the fit frames (no store then).
pub fn run(scene: &Scene, layout: &Layout, job: &Job, frames: &[Frame], code: &str, given: Option<Given>) -> Vec<Result<Done>> {
    let at = |f: f64| frames.iter().find(|x| x.frame == f).ok_or_else(|| anyhow!("frame {f} not evaluated"));
    if let Some(s) = &job.store {
        if given.is_none() {
            let _ = std::fs::create_dir_all(s.join("last"));
        }
    }
    job.meshes
        .par_iter()
        .map(|m| one(scene, layout, job, m, &at, code, given.as_ref()).with_context(|| format!("bend fit of '{}'", m.name)))
        .collect()
}

fn one<'f>(
    scene: &Scene,
    layout: &Layout,
    job: &Job,
    m: &MeshJob,
    at: &(dyn Fn(f64) -> Result<&'f Frame> + Sync),
    code: &str,
    given: Option<&Given>,
) -> Result<Done> {
    let t = Instant::now();
    let fits: Vec<&Frame> = job.fit_frames.iter().map(|&f| at(f)).collect::<Result<_>>()?;
    let checks: Vec<&Frame> = job.check_frames.iter().map(|&f| at(f)).collect::<Result<_>>()?;
    let store = job.store.as_deref().filter(|_| given.is_none());
    let (key, check_key) = keys_of(code, m, scene, layout, &fits, &checks)?;
    let fit_path = store.map(|s| s.join(format!("{key}.fit")));
    let check_path = store.map(|s| s.join(format!("{check_key}.check")));
    let mark_last = || -> Result<()> {
        if let Some(s) = store {
            let p = last_path(s, &m.name);
            std::fs::write(&p, &key).with_context(|| format!("{}", p.display()))?;
        }
        Ok(())
    };
    // the same inputs as a build before: its fit and its self-check, nothing read, skinned or fitted
    if job.dump_frames.is_empty() {
        if let (Some((fit, fan)), Some(check)) =
            (fit_path.as_deref().and_then(load), check_path.as_deref().and_then(load_check))
        {
            mark_last()?;
            return Ok(Done { fit, fan, reused: true, key, check, dump: None, seconds: [t.elapsed().as_secs_f64(), 0.0, 0.0, 0.0] });
        }
    }
    let mesh = Mesh::read(&m.mesh)?;
    let skin = SceneSkin::new(scene, layout, &m.name, &mesh)?;
    let normals = Normals::new(&mesh)?;
    let topo = Topology::of_mesh(&mesh);
    let (nv, nl) = (mesh.positions.len(), mesh.corner_verts.len());
    let t_read = t.elapsed().as_secs_f64();
    // a frame's native shape: positions, and Blender's corner normals as `Normals` computes them
    let shape = |fr: &Frame| -> Result<(Vec<[f32; 3]>, Vec<DVec3>)> {
        let (mut work, mut out) = (skin.skin.work(), skin.skin.evaluated_local());
        skin.deform_frame(fr, &mut work, &mut out)?;
        let mut cn = vec![DVec3::ZERO; nl];
        normals.corner_normals(&out.positions, &mut normals.work(), &mut cn)?;
        Ok((out.positions, cn))
    };
    let mut seconds = [t_read, 0.0, 0.0, 0.0];
    let cached = fit_path.as_deref().and_then(load).filter(|(f, fan)| {
        f.vertex == topo.vertex && f.alpha.len() == nl && f.edge_far.len() == topo.edge_far.len() && *fan == topo.fans.fan
    });
    let reused = cached.is_some();
    let fit = match cached {
        Some((f, _)) => f,
        None => {
            let t = Instant::now();
            let shapes: Vec<(Vec<DVec3>, Vec<DVec3>)> = match given {
                Some(Given(dir)) => {
                    let doc: serde_json::Value = serde_json::from_reader(std::fs::File::open(dir.join("frames.json"))?)?;
                    let fr: Vec<f64> = serde_json::from_value(doc["frames"].clone())?;
                    ensure!(fr == job.fit_frames, "the given shapes are on frames {fr:?}, the fit's {:?}", job.fit_frames);
                    let p = read_f32(&dir.join(format!("blender_{}.positions.f32", m.name)))?;
                    let n = read_f32(&dir.join(format!("blender_{}.normals.f32", m.name)))?;
                    let k = fr.len();
                    ensure!(p.len() == k * nv * 3 && n.len() == k * nl * 3, "given shapes of the wrong size");
                    let v3 = |x: &[f32]| x.chunks_exact(3).map(|c| DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64)).collect();
                    (0..k).map(|i| (v3(&p[i * nv * 3..(i + 1) * nv * 3]), v3(&n[i * nl * 3..(i + 1) * nl * 3]))).collect()
                }
                None => fits.par_iter().map(|fr| shape(fr).map(|(p, n)| (dvec(&p), n))).collect::<Result<_>>()?,
            };
            seconds[1] = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let prior = store
                .and_then(|s| std::fs::read_to_string(last_path(s, &m.name)).ok().map(|k| s.join(format!("{}.fit", k.trim()))))
                .and_then(|p| load(&p))
                .filter(|(f, _)| f.vertex == topo.vertex);
            let rest = dvec(&mesh.positions);
            let rest_cn: Vec<DVec3> =
                mesh.rest_corner_normals.chunks_exact(3).map(|c| DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64)).collect();
            let sh: Vec<Shape> = shapes.iter().map(|(p, n)| Shape { positions: p, normals: n }).collect();
            let fit = topo.fit(&rest, &rest_cn, &sh, prior.as_ref().map(|(f, _)| (&f.reference[..], &f.other[..])));
            seconds[2] = t.elapsed().as_secs_f64();
            if let Some(p) = &fit_path {
                save(p, &fit, &topo.fans.fan)?;
            }
            fit
        }
    };
    mark_last()?;
    // the self-check on the check frames
    let t = Instant::now();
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
    seconds[3] = t.elapsed().as_secs_f64();
    let dump = if job.dump_frames.is_empty() {
        None
    } else {
        let all: Vec<(Vec<[f32; 3]>, Vec<DVec3>)> =
            job.dump_frames.par_iter().map(|&f| shape(at(f)?)).collect::<Result<_>>()?;
        let p = all.iter().flat_map(|x| x.0.iter().copied()).collect();
        let n = all.iter().flat_map(|x| x.1.iter().map(|v| [v.x as f32, v.y as f32, v.z as f32])).collect();
        Some((p, n))
    };
    Ok(Done { fit, fan: topo.fans.fan.clone(), reused, key, check, dump, seconds })
}

// ============================================================================================================ output

/// Raw little-endian arrays at 16-byte aligned offsets, described as `{offset, dtype, shape}` (numpy's dtypes).
struct Blob {
    bytes: Vec<u8>,
}

impl Blob {
    fn put(&mut self, data: &[u8], dtype: &str, shape: &[usize]) -> serde_json::Value {
        while self.bytes.len() % 16 != 0 {
            self.bytes.push(0);
        }
        let offset = self.bytes.len();
        self.bytes.extend_from_slice(data);
        serde_json::json!({"offset": offset, "dtype": dtype, "shape": shape})
    }
    fn u32s(&mut self, a: &[u32]) -> serde_json::Value {
        self.put(bytemuck::cast_slice(a), "<u4", &[a.len()])
    }
    fn f64s(&mut self, a: &[f64]) -> serde_json::Value {
        self.put(bytemuck::cast_slice(a), "<f8", &[a.len()])
    }
}

/// Write `bend.json` and `bend.bin` into `out`: per mesh (job order) its fit arrays in Blender's indexing (`vertex`,
/// `ref`, `other`, `edge_fan`, `edge_far` per fan and edge, `fan`, `alpha`, `beta` per corner; as `bend.fit` returns
/// them, with the fans), `reused`, `key`, the check and the seconds, or its `error`.
pub fn write(out: &Path, job: &Job, results: &[Result<Done>]) -> Result<serde_json::Value> {
    std::fs::create_dir_all(out).with_context(|| format!("{}", out.display()))?;
    let mut blob = Blob { bytes: Vec::new() };
    let mut meshes = Vec::new();
    for (m, r) in job.meshes.iter().zip(results) {
        meshes.push(match r {
            Err(e) => serde_json::json!({"name": m.name, "error": format!("{e:#}")}),
            Ok(d) => {
                let f = &d.fit;
                let mut rec = serde_json::json!({
                    "name": m.name, "fans": f.vertex.len(), "corners": f.alpha.len(), "edges": f.edge_far.len(),
                    "reused": d.reused, "key": d.key,
                    "check": {"frames": job.check_frames, "normal_deg": d.check},
                    "seconds": {"read": d.seconds[0], "shapes": d.seconds[1], "fit": d.seconds[2], "check": d.seconds[3]},
                    "arrays": {
                        "vertex": blob.u32s(&f.vertex), "ref": blob.u32s(&f.reference), "other": blob.u32s(&f.other),
                        "edge_fan": blob.u32s(&f.edge_fan()), "edge_far": blob.u32s(&f.edge_far),
                        "fan": blob.u32s(&d.fan), "alpha": blob.f64s(&f.alpha), "beta": blob.f64s(&f.beta),
                    },
                });
                if let Some((p, n)) = &d.dump {
                    let k = job.dump_frames.len();
                    rec["dump"] = serde_json::json!({
                        "frames": job.dump_frames,
                        "positions": blob.put(bytemuck::cast_slice(p), "<f4", &[k, p.len() / k.max(1), 3]),
                        "normals": blob.put(bytemuck::cast_slice(n), "<f4", &[k, n.len() / k.max(1), 3]),
                    });
                }
                rec
            }
        });
    }
    std::fs::write(out.join("bend.bin"), &blob.bytes).with_context(|| format!("{}", out.display()))?;
    let doc = serde_json::json!({"file": "bend.bin", "fit_frames": job.fit_frames, "meshes": meshes});
    std::fs::write(out.join("bend.json"), serde_json::to_vec_pretty(&doc)?).with_context(|| format!("{}", out.display()))?;
    Ok(doc)
}

// ============================================================================================================== cli

/// The version of what a stored fit and self-check depend on besides their keyed inputs: the fit
/// ([`Topology::fit`], `fans`), the corner normals (`meshcache::Normals`), the skin (`skin::Skin::deform`) and the
/// evaluator's rows they read. Whoever changes what any of these computes BUMPS this (notes/bendfit_doc.md): the
/// store's keys hold it, not the executable, so a rebuild that changes nothing of them reuses every fit.
pub const FIT_CODE: &str = "bend code 1";

/// The code's identity in the store's keys ([`FIT_CODE`]).
#[cfg(feature = "eval")]
fn code_identity() -> String {
    FIT_CODE.to_string()
}

pub const USAGE: &str = "usage: mkr-rig bend SCENE JOB.json OUT [--shapes DIR] [--threads N]
  JOB.json: {\"fit_frames\": [..], \"check_frames\": [..], \"dump_frames\": [..], \"store\": DIR | null,
             \"meshes\": [{\"name\": OBJECT, \"mesh\": MESH_DUMP_DIR, \"key\": PART_KEY | null}, ..]}
  --shapes DIR: Blender's positions and corner normals on the fit frames instead of the native ones (measures)";

/// `mkr-rig bend SCENE JOB.json OUT [--shapes DIR] [--threads N]`: the job's fits and self-checks with the evaluator's
/// frames, written by [`write`]; a summary printed. Exit 1 when a mesh failed.
#[cfg(feature = "eval")]
pub fn cli(args: &[String]) -> Result<bool> {
    use crate::eval::Evaluator;
    let t_all = Instant::now();
    let (mut pos, mut shapes, mut threads) = (Vec::new(), None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--shapes" => shapes = Some(PathBuf::from(it.next().ok_or_else(|| anyhow!("--shapes needs a folder"))?)),
            "--threads" => threads = Some(it.next().ok_or_else(|| anyhow!("--threads needs N"))?.parse::<usize>()?),
            s if s.starts_with("--") => anyhow::bail!("unknown option {s}\n{USAGE}"),
            s => pos.push(s.to_string()),
        }
    }
    let [scene_dir, job_file, out] = pos.as_slice() else { anyhow::bail!("{USAGE}") };
    let job: Job = serde_json::from_reader(std::io::BufReader::new(
        std::fs::File::open(job_file).with_context(|| job_file.clone())?,
    ))
    .with_context(|| job_file.clone())?;
    let work = || -> Result<bool> {
        let t = Instant::now();
        let scene = Scene::read(scene_dir)?;
        let t_scene = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let ev = Evaluator::new(&scene, false)?;
        let mut want: Vec<f64> = job.fit_frames.iter().chain(&job.check_frames).chain(&job.dump_frames).copied().collect();
        want.sort_by(f64::total_cmp);
        want.dedup();
        let frames: Vec<Frame> = want
            .par_iter()
            .map_init(
                || (ev.state(), ev.new_frame()),
                |(st, fr), &f| {
                    ev.eval_with(st, f, fr)?;
                    fr.frame = f;
                    Ok(fr.clone())
                },
            )
            .collect::<Result<_>>()?;
        let t_eval = t.elapsed().as_secs_f64();
        let (t, c) = (Instant::now(), cpu_seconds());
        let results = run(&scene, ev.layout(), &job, &frames, &code_identity(), shapes.as_deref().map(Given));
        let (t_run, c_run) = (t.elapsed().as_secs_f64(), cpu_seconds() - c);
        write(Path::new(out), &job, &results)?;
        let mut ok = true;
        for (m, r) in job.meshes.iter().zip(&results) {
            match r {
                Ok(d) => println!(
                    "{:24} {:7} fans {:7} corners {} check {:.3} / {:.3} / {:.3} deg; read {:.3} s, shapes {:.3} s, \
                     fit {:.3} s, check {:.3} s",
                    m.name,
                    d.fit.vertex.len(),
                    d.fit.alpha.len(),
                    if d.reused { "reused" } else { "fitted" },
                    d.check[0],
                    d.check[1],
                    d.check[2],
                    d.seconds[0],
                    d.seconds[1],
                    d.seconds[2],
                    d.seconds[3]
                ),
                Err(e) => {
                    ok = false;
                    println!("{:24} error: {e:#}", m.name);
                }
            }
        }
        let reused = results.iter().filter(|r| r.as_ref().is_ok_and(|d| d.reused)).count();
        println!(
            "{} meshes ({reused} reused); scene {t_scene:.2} s, evaluator and {} frames {t_eval:.2} s, fits and checks \
             {t_run:.2} s ({c_run:.2} CPU s); total {:.2} s ({:.2} CPU s)",
            job.meshes.len(),
            frames.len(),
            t_all.elapsed().as_secs_f64(),
            cpu_seconds()
        );
        Ok(ok)
    };
    match threads {
        Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).build()?.install(work),
        None => work(),
    }
}

/// This process's CPU seconds so far (user and system, all threads; `/proc/self/stat`, 100 ticks a second), 0 where
/// that cannot be read.
#[cfg(feature = "eval")]
fn cpu_seconds() -> f64 {
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let rest = &s[s.rfind(')')? + 2..];
            let f: Vec<&str> = rest.split_whitespace().collect();
            Some((f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?) / 100.0)
        })
        .unwrap_or(0.0)
}
