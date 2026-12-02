//! The strands solver (mkmmd/solvers/strands.py: chains of particles under length, shape, tie and collision
//! constraints, stepped with substeps against kinematic shapes) on the GPU, in 32-bit floats: `strands.wgsl` is the
//! numba engine's `_nb_advance` and its helpers, one workgroup per solve, every solve of a run in the same dispatches.
//!
//! mkmmd/solvers/strands_gpu.py builds the solver's model with strands.py's own setup (parameters, collision enables,
//! ties and their colours, the chain-major bone order of the numba engine, the first frame's state, the air's rows) and
//! writes it as a plan ([`Bundle`]); this crate reads plans, steps them all on the card and writes one result per plan:
//! every frame's particles, bone frames (quaternions), deepest penetration and its shape, in the plan's bone order.
//!
//! Exactness: the numba engine works in 64-bit floats; a GPU does not (WGSL has no 64-bit exp, log, sin, cos, atan2),
//! so results agree to rounding until a contact amplifies the difference. strands_gpu.py measures how far.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

pub mod cable;
pub mod strap;

/// The kernel.
pub const SHADER: &str = include_str!("strands.wgsl");
const WG: usize = 256;
const MAXB: usize = 256;
const MAXC: usize = 128;
const MAXK: usize = 512;
const MAXL: usize = 256;
const HW: usize = 64;
const MODES: usize = 16;

const F_WIND: u32 = 1;
const F_TURB: u32 = 2;
const F_FLOOR: u32 = 4;
const F_CARRIES: u32 = 8;
const F_BENDS: u32 = 16;
const R_STEP: u32 = 1;
const R_SETTLE: u32 = 2;
const R_REC: u32 = 4;
const R_START: u32 = 8;

// ---------------------------------------------------------------- the file format of plans and results
/// Named arrays and scalars: `MKSOLV01`, the header's length (u64 LE), a JSON header {"scalars": {..}, "arrays":
/// {name: {"dtype": "<f8" | "<f4" | "<i4" | "<u4", "shape": [..], "offset": bytes after the header}}}, padding to 16
/// bytes, the arrays' bytes (little endian, C order).
pub struct Bundle {
    pub scalars: serde_json::Map<String, serde_json::Value>,
    arrays: HashMap<String, (String, Vec<usize>, Vec<u8>)>,
}

const MAGIC: &[u8; 8] = b"MKSOLV01";

impl Bundle {
    pub fn new() -> Bundle {
        Bundle { scalars: serde_json::Map::new(), arrays: HashMap::new() }
    }

    pub fn read(path: &Path) -> Result<Bundle> {
        let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(data.len() >= 16 && &data[..8] == MAGIC, "{}: not a mkr-solve bundle", path.display());
        let hl = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        ensure!(data.len() >= 16 + hl, "{}: truncated header", path.display());
        let head: serde_json::Value = serde_json::from_slice(&data[16..16 + hl]).context("bundle header")?;
        let start = (16 + hl).div_ceil(16) * 16;
        let mut arrays = HashMap::new();
        let list = head["arrays"].as_object().context("bundle: no arrays")?;
        for (name, a) in list {
            let dtype = a["dtype"].as_str().context("dtype")?.to_string();
            let shape: Vec<usize> =
                a["shape"].as_array().context("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            let off = start + a["offset"].as_u64().context("offset")? as usize;
            let size = match dtype.as_str() {
                "<f8" => 8,
                "<f4" | "<i4" | "<u4" => 4,
                _ => bail!("{}: array {name}: dtype {dtype} not supported", path.display()),
            };
            let n = shape.iter().product::<usize>() * size;
            ensure!(off + n <= data.len(), "{}: array {name} past the end", path.display());
            arrays.insert(name.clone(), (dtype, shape, data[off..off + n].to_vec()));
        }
        let scalars = head["scalars"].as_object().cloned().unwrap_or_default();
        Ok(Bundle { scalars, arrays })
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut names: Vec<&String> = self.arrays.keys().collect();
        names.sort();
        let mut list = serde_json::Map::new();
        let mut off = 0usize;
        for n in &names {
            let (dtype, shape, bytes) = &self.arrays[*n];
            list.insert(
                (*n).clone(),
                serde_json::json!({"dtype": dtype, "shape": shape, "offset": off}),
            );
            off += bytes.len().div_ceil(16) * 16;
        }
        let head = serde_json::to_vec(&serde_json::json!({"scalars": self.scalars, "arrays": list}))?;
        let tmp = path.with_extension("part");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).with_context(|| format!("{}", tmp.display()))?);
        f.write_all(MAGIC)?;
        f.write_all(&(head.len() as u64).to_le_bytes())?;
        f.write_all(&head)?;
        let pad = (16 + head.len()).div_ceil(16) * 16 - (16 + head.len());
        f.write_all(&vec![0u8; pad])?;
        for n in &names {
            let bytes = &self.arrays[*n].2;
            f.write_all(bytes)?;
            f.write_all(&vec![0u8; bytes.len().div_ceil(16) * 16 - bytes.len()])?;
        }
        f.into_inner().map_err(|e| e.into_error())?.sync_all().ok();
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn put<T: bytemuck::Pod>(&mut self, name: &str, dtype: &str, shape: &[usize], data: &[T]) {
        self.arrays.insert(name.into(), (dtype.into(), shape.to_vec(), bytemuck::cast_slice(data).to_vec()));
    }

    fn get(&self, name: &str, dtype: &str, n: usize) -> Result<&[u8]> {
        let (d, shape, bytes) = self.arrays.get(name).with_context(|| format!("plan: no array {name}"))?;
        ensure!(d == dtype, "plan: {name} is {d}, expected {dtype}");
        ensure!(shape.iter().product::<usize>() == n, "plan: {name} has shape {shape:?}, expected {n} values");
        Ok(bytes)
    }

    pub fn f64s(&self, name: &str, n: usize) -> Result<Vec<f64>> {
        Ok(bytemuck::pod_collect_to_vec(self.get(name, "<f8", n)?))
    }

    pub fn i32s(&self, name: &str, n: usize) -> Result<Vec<i32>> {
        Ok(bytemuck::pod_collect_to_vec(self.get(name, "<i4", n)?))
    }

    pub fn u32s(&self, name: &str, n: usize) -> Result<Vec<u32>> {
        Ok(bytemuck::pod_collect_to_vec(self.get(name, "<u4", n)?))
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.arrays.get(name).map(|a| a.1.as_slice())
    }

    pub(crate) fn uint(&self, key: &str) -> Result<usize> {
        self.scalars.get(key).and_then(|v| v.as_u64()).map(|v| v as usize).with_context(|| format!("plan: no {key}"))
    }

    pub(crate) fn float(&self, key: &str) -> Result<f64> {
        self.scalars.get(key).and_then(|v| v.as_f64()).with_context(|| format!("plan: no {key}"))
    }
}

impl Default for Bundle {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------- one solve
/// A solve as strands_gpu.py plans it (every array in the numba engine's chain-major bone order).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub nb: usize,
    pub nc: usize,
    pub nk: usize,
    pub nl: usize,
    pub nsa: usize,
    pub nha: usize,
    pub f: usize,
    pub nsrc: usize,
    pub substeps: usize,
    pub settle: usize,
    pub loop_k: Option<usize>,
    pub osrc: usize,
    pub wind: bool,
    pub turb: bool,
    pub floor: Option<f64>,
    pub carries: bool,
    pub bends: bool,
    pub dt: f64,
    pub ftl: f64,
    pub sweeps: u32,
    pub samples: [f64; 3],
    pub tpush: f64,
    pub cut: f64,
    pub v0: [f64; 3],
    pub nwords: usize,
    /// per bone: d0 (3), L, alpha, rr, wgain, stick, sdec, decay, heavy, bcos
    pub bone_f: Vec<f64>,
    /// per bone: chain, place in the chain
    pub bone_i: Vec<i32>,
    /// per bone: the shapes it collides with, a bit each
    pub en: Vec<u32>,
    /// per chain: first bone, bones, anchor source
    pub chain_i: Vec<i32>,
    /// per chain: root in the anchor's rest frame (3), carry, the anchor's rest rotation transposed (3x3 row-major)
    pub chain_f: Vec<f64>,
    /// per shape: kind (0 sphere 1 capsule 2 box 3 cylinder), source
    pub shape_i: Vec<i32>,
    /// per shape: sk (5: the numba engine's), bounding radius, l0 l1 l2 l3 (centre / ends / placement's translation
    /// and rotation columns in the source's frame)
    pub shape_f: Vec<f64>,
    pub src_pos: Vec<f64>,
    pub src_quat: Vec<f64>,
    pub x0: Vec<f64>,
    pub tgt0: Vec<f64>,
    pub tgtp0: Vec<f64>,
    /// per bone: its frame (3x3 row-major)
    pub d0: Vec<f64>,
    pub h0p: Vec<f64>,
    pub dap: Vec<f64>,
    /// per air row (frame k substep i at k * substeps + i - 1, the settle's last): mean (3), drift (3), clock, carrier
    /// (3)
    pub air: Vec<f64>,
    pub gz: Vec<f64>,
    pub kv: Vec<f64>,
    pub ae: Vec<f64>,
    pub ph: Vec<f64>,
    pub om: Vec<f64>,
    pub link_i: Vec<i32>,
    /// per link: rest length, stiffness, radius, pushes the cloth (0 / 1)
    pub link_f: Vec<f64>,
    pub link_en: Vec<u32>,
    pub link_runs: Vec<i32>,
    pub sa_i: Vec<i32>,
    pub sa_f: Vec<f64>,
    pub sa_runs: Vec<i32>,
    pub ha_i: Vec<i32>,
    pub ha_f: Vec<f64>,
    pub ha_runs: Vec<i32>,
}

impl Plan {
    pub fn read(path: &Path) -> Result<Plan> {
        Plan::from_bundle(&Bundle::read(path)?)
    }

    /// The solve a plan's bundle holds (strands_gpu.py writes it).
    pub fn from_bundle(b: &Bundle) -> Result<Plan> {
        let nb = b.uint("nb")?;
        let nc = b.uint("nc")?;
        let nk = b.uint("nk")?;
        let nl = b.uint("nl")?;
        let nsa = b.uint("nsa")?;
        let nha = b.uint("nha")?;
        let f = b.uint("f")?;
        let nsrc = b.uint("nsrc")?;
        let nwords = b.uint("nwords")?;
        let nmodes = b.uint("nmodes")?;
        let substeps = b.uint("substeps")?;
        let rw = (f - 1) * substeps + 1;
        let runs = |name: &str| -> Result<Vec<i32>> {
            let n = b.shape(name).map(|s| s.iter().product()).unwrap_or(0);
            b.i32s(name, n)
        };
        let samples: Vec<f64> = b.scalars["samples"]
            .as_array()
            .context("plan: samples")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0))
            .collect();
        let v0: Vec<f64> =
            b.scalars["v0"].as_array().context("plan: v0")?.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
        ensure!(samples.len() == 3 && v0.len() == 3, "plan: samples and v0 need three values");
        let flag = |k: &str| b.scalars.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(Plan {
            nb,
            nc,
            nk,
            nl,
            nsa,
            nha,
            f,
            nsrc,
            substeps,
            settle: b.uint("settle")?,
            loop_k: b.scalars.get("loop").and_then(|v| v.as_u64()).map(|v| v as usize),
            osrc: b.uint("osrc")?,
            wind: flag("wind"),
            turb: flag("turb"),
            floor: b.scalars.get("floor").and_then(|v| v.as_f64()),
            carries: flag("carries"),
            bends: flag("bends"),
            dt: b.float("dt")?,
            ftl: b.float("ftl")?,
            sweeps: b.uint("sweeps")? as u32,
            samples: [samples[0], samples[1], samples[2]],
            tpush: b.float("tpush")?,
            cut: b.float("cut")?,
            v0: [v0[0], v0[1], v0[2]],
            nwords,
            bone_f: b.f64s("bone_f", nb * 12)?,
            bone_i: b.i32s("bone_i", nb * 2)?,
            en: b.u32s("en", nb * nwords)?,
            chain_i: b.i32s("chain_i", nc * 3)?,
            chain_f: b.f64s("chain_f", nc * 13)?,
            shape_i: b.i32s("shape_i", nk * 2)?,
            shape_f: b.f64s("shape_f", nk * 18)?,
            src_pos: b.f64s("src_pos", f * nsrc * 3)?,
            src_quat: b.f64s("src_quat", f * nsrc * 4)?,
            x0: b.f64s("x0", nb * 3)?,
            tgt0: b.f64s("tgt0", nb * 3)?,
            tgtp0: b.f64s("tgtp0", nb * 3)?,
            d0: b.f64s("d0", nb * 9)?,
            h0p: b.f64s("h0p", nc * 3)?,
            dap: b.f64s("dap", nc * 9)?,
            air: b.f64s("air", rw * 10)?,
            gz: b.f64s("gz", rw)?,
            kv: b.f64s("kv", nmodes * 3)?,
            ae: b.f64s("ae", nmodes * 3)?,
            ph: b.f64s("ph", nmodes)?,
            om: b.f64s("om", nmodes)?,
            link_i: b.i32s("link_i", nl * 2)?,
            link_f: b.f64s("link_f", nl * 4)?,
            link_en: b.u32s("link_en", nl * nwords)?,
            link_runs: runs("link_runs")?,
            sa_i: b.i32s("sa_i", nsa * 2)?,
            sa_f: b.f64s("sa_f", nsa * 2)?,
            sa_runs: runs("sa_runs")?,
            ha_i: b.i32s("ha_i", nha * 2)?,
            ha_f: b.f64s("ha_f", nha * 2)?,
            ha_runs: runs("ha_runs")?,
        })
    }

    /// Records the program writes: every frame, and every frame again for a loop's second run (from its frame on).
    pub fn slots(&self) -> usize {
        if self.loop_k.is_some() { 2 * self.f } else { self.f }
    }

    fn check(&self) -> Result<()> {
        ensure!(self.nb >= 1 && self.nb <= MAXB, "{} bones: the GPU solver takes 1 to {MAXB}", self.nb);
        ensure!(self.nc >= 1 && self.nc <= MAXC, "{} chains: the GPU solver takes 1 to {MAXC}", self.nc);
        ensure!(self.nl <= MAXL, "{} lateral links: the GPU solver takes at most {MAXL}", self.nl);
        ensure!(self.nk <= MAXK, "{} shapes: the GPU solver takes at most {MAXK}", self.nk);
        ensure!(self.f >= 1 && self.substeps >= 1, "no frames");
        ensure!(self.kv.len() / 3 <= MODES, "more than {MODES} wind modes");
        ensure!(self.nwords == self.nk.div_ceil(32).max(1), "enable masks of {} words for {} shapes", self.nwords, self.nk);
        for r in [&self.link_runs, &self.sa_runs, &self.ha_runs] {
            for w in r.chunks(2) {
                ensure!(w[1] >= w[0] && (w[1] - w[0]) as usize <= WG, "a colour class of more than {WG} ties");
            }
        }
        if let Some(k) = self.loop_k {
            ensure!(k + 1 < self.f, "loop frame {k} past the frames");
        }
        Ok(())
    }

    /// The program: settle, start and record frame 0, every substep of every frame (recording each frame's last),
    /// and a loop's second run (the state recorded on its frame, then its frames again). Rows are (frame, tau bits,
    /// air row, flags | record slot << 8).
    pub fn rows(&self) -> Vec<[u32; 4]> {
        let s = self.substeps;
        let settle_air = ((self.f - 1) * s) as u32;
        let mut out = Vec::with_capacity(self.settle + 2 + 2 * self.f * s);
        for _ in 0..self.settle {
            out.push([0, 0f32.to_bits(), settle_air, R_STEP | R_SETTLE]);
        }
        out.push([0, 0f32.to_bits(), settle_air, R_START | R_REC]);
        let run = |out: &mut Vec<[u32; 4]>, from: usize, slot0: usize| {
            for k in from..self.f - 1 {
                for i in 1..=s {
                    let tau = (i as f64 / s as f64) as f32;
                    let rec = if i == s { R_REC | (((slot0 + k + 1) as u32) << 8) } else { 0 };
                    out.push([k as u32, tau.to_bits(), (k * s + i - 1) as u32, R_STEP | rec]);
                }
            }
        };
        run(&mut out, 0, 0);
        if let Some(k) = self.loop_k {
            out.push([k as u32, 0f32.to_bits(), settle_air, R_REC | (((self.f + k) as u32) << 8)]);
            run(&mut out, k, self.f);
        }
        out
    }
}

// ---------------------------------------------------------------- every solve packed into the kernel's buffers
fn v4(x: f64, y: f64, z: f64, w: f64) -> [f32; 4] {
    [x as f32, y as f32, z as f32, w as f32]
}

fn split(x: f64) -> (f32, f32) {
    let hi = x as f32;
    (hi, (x - hi as f64) as f32)
}

/// The kernel's inputs for a set of solves (one workgroup each).
pub struct Packed {
    pub hdr: Vec<u32>,
    pub rows: Vec<[u32; 4]>,
    pub cf: Vec<[f32; 4]>,
    pub ci: Vec<u32>,
    pub srcb: Vec<[f32; 4]>,
    pub windb: Vec<[f32; 4]>,
    pub st: Vec<[f32; 4]>,
    pub stu: Vec<u32>,
    pub cand: usize,
    pub outv: usize,
    pub outu: usize,
    /// per solve: rows, and where its records are (outv vec4 index, outu who index, outu origin index)
    pub nrows: Vec<usize>,
    pub out_at: Vec<(usize, usize, usize)>,
}

pub fn pack(plans: &[Plan]) -> Result<Packed> {
    let mut p = Packed {
        hdr: vec![],
        rows: vec![],
        cf: vec![],
        ci: vec![],
        srcb: vec![],
        windb: vec![],
        st: vec![],
        stu: vec![],
        cand: 0,
        outv: 0,
        outu: 0,
        nrows: vec![],
        out_at: vec![],
    };
    for (n, pl) in plans.iter().enumerate() {
        pl.check().with_context(|| format!("solve {n}"))?;
        let mut h = [0u32; HW];
        let (nb, nc, nk, nl) = (pl.nb, pl.nc, pl.nk, pl.nl);
        let nmodes = pl.kv.len() / 3;
        let at = |v: usize| -> u32 { v as u32 };
        h[0] = at(nb);
        h[1] = at(nc);
        h[2] = at(nk);
        h[3] = at(nl);
        h[4] = at(pl.nsa);
        h[5] = at(pl.nha);
        h[7] = at(pl.nwords);
        h[8] = at(pl.f);
        h[9] = at(pl.nsrc);
        h[10] = at(pl.osrc);
        h[11] = (if pl.wind { F_WIND } else { 0 })
            | (if pl.turb { F_TURB } else { 0 })
            | (if pl.floor.is_some() { F_FLOOR } else { 0 })
            | (if pl.carries { F_CARRIES } else { 0 })
            | (if pl.bends { F_BENDS } else { 0 });
        h[12] = at(pl.link_runs.len() / 2);
        h[13] = at(pl.sa_runs.len() / 2);
        h[14] = at(pl.ha_runs.len() / 2);
        h[15] = at(nmodes);
        // float constants
        h[16] = at(p.cf.len());
        for j in 0..nb {
            let b = &pl.bone_f[12 * j..12 * j + 12];
            p.cf.push(v4(b[0], b[1], b[2], b[3]));
            p.cf.push(v4(b[4], b[5], b[6], b[7]));
            p.cf.push(v4(b[8], b[9], b[10], b[11]));
        }
        h[17] = at(p.cf.len());
        for c in 0..nc {
            let f = &pl.chain_f[13 * c..13 * c + 13];
            p.cf.push(v4(f[0], f[1], f[2], f[3]));
            for col in 0..3 {
                p.cf.push(v4(f[4 + col], f[7 + col], f[10 + col], 0.0));
            }
        }
        h[18] = at(p.cf.len());
        for k in 0..nk {
            let f = &pl.shape_f[18 * k..18 * k + 18];
            p.cf.push(v4(f[0], f[1], f[2], f[3]));
            p.cf.push(v4(f[4], f[5], 0.0, 0.0));
            for q in 0..4 {
                p.cf.push(v4(f[6 + 3 * q], f[7 + 3 * q], f[8 + 3 * q], 0.0));
            }
        }
        h[22] = at(p.cf.len());
        for l in 0..nl {
            let f = &pl.link_f[4 * l..4 * l + 4];
            p.cf.push(v4(f[0], f[1], f[2], f[3]));
        }
        h[23] = at(p.cf.len());
        for i in 0..pl.nsa {
            p.cf.push(v4(pl.sa_f[2 * i], pl.sa_f[2 * i + 1], 0.0, 0.0));
        }
        h[24] = at(p.cf.len());
        for i in 0..pl.nha {
            p.cf.push(v4(pl.ha_f[2 * i], pl.ha_f[2 * i + 1], 0.0, 0.0));
        }
        h[25] = at(p.cf.len());
        for m in 0..nmodes {
            p.cf.push(v4(pl.kv[3 * m], pl.kv[3 * m + 1], pl.kv[3 * m + 2], 0.0));
            p.cf.push(v4(pl.ae[3 * m], pl.ae[3 * m + 1], pl.ae[3 * m + 2], 0.0));
        }
        // integer constants
        h[26] = at(p.ci.len());
        p.ci.extend(pl.bone_i.iter().map(|&v| v as u32));
        h[27] = at(p.ci.len());
        p.ci.extend_from_slice(&pl.en);
        h[28] = at(p.ci.len());
        for c in 0..nc {
            p.ci.extend_from_slice(&[pl.chain_i[3 * c] as u32, pl.chain_i[3 * c + 1] as u32, pl.chain_i[3 * c + 2] as u32, 0]);
        }
        h[29] = at(p.ci.len());
        p.ci.extend(pl.shape_i.iter().map(|&v| v as u32));
        h[30] = at(p.ci.len());
        p.ci.extend(pl.link_i.iter().map(|&v| v as u32));
        h[31] = at(p.ci.len());
        p.ci.extend_from_slice(&pl.link_en);
        h[32] = at(p.ci.len());
        p.ci.extend(pl.sa_i.iter().map(|&v| v as u32));
        h[33] = at(p.ci.len());
        p.ci.extend(pl.ha_i.iter().map(|&v| v as u32));
        h[34] = at(p.ci.len());
        for r in [&pl.link_runs, &pl.sa_runs, &pl.ha_runs] {
            p.ci.extend(r.iter().map(|&v| v as u32));
        }
        h[35] = at(p.ci.len());
        let mut inc: Vec<Vec<u32>> = vec![vec![]; nb];        // each particle's links, in link order
        for l in 0..nl {
            inc[pl.link_i[2 * l] as usize].push(l as u32 | 0x8000_0000);
            inc[pl.link_i[2 * l + 1] as usize].push(l as u32);
        }
        let mut acc = 0u32;
        for j in 0..=nb {
            p.ci.push(acc);
            if j < nb {
                acc += inc[j].len() as u32;
            }
        }
        for v in &inc {
            p.ci.extend_from_slice(v);
        }
        // source frames: positions as hi + lo floats, rotations as quaternions
        h[19] = at(p.srcb.len());
        for k in 0..pl.f {
            for s in 0..pl.nsrc {
                let i = k * pl.nsrc + s;
                let (x, y, z) = (split(pl.src_pos[3 * i]), split(pl.src_pos[3 * i + 1]), split(pl.src_pos[3 * i + 2]));
                p.srcb.push([x.0, y.0, z.0, 0.0]);
                p.srcb.push([x.1, y.1, z.1, 0.0]);
                let q = &pl.src_quat[4 * i..4 * i + 4];
                p.srcb.push(v4(q[0], q[1], q[2], q[3]));
            }
        }
        let origin = |k: usize| -> [f64; 3] {
            let i = 3 * (k * pl.nsrc + pl.osrc);
            [pl.src_pos[i], pl.src_pos[i + 1], pl.src_pos[i + 2]]
        };
        // the air's rows: mean (and gravity's step), carrier, the turbulence's phases about the row's origin
        h[21] = at(p.windb.len());
        let rw = (pl.f - 1) * pl.substeps + 1;
        for w in 0..rw {
            let a = &pl.air[10 * w..10 * w + 10];
            let k = if w + 1 == rw { 0 } else { w / pl.substeps };
            let o = origin(k);
            p.windb.push(v4(a[0], a[1], a[2], pl.gz[w]));
            p.windb.push(v4(a[7], a[8], a[9], 0.0));
            let mut ph = [0f32; MODES];
            for m in 0..nmodes {
                let kv = &pl.kv[3 * m..3 * m + 3];
                let x = kv[0] * (o[0] - a[3]) + kv[1] * (o[1] - a[4]) + kv[2] * (o[2] - a[5]) + pl.ph[m] + pl.om[m] * a[6];
                ph[m] = x.rem_euclid(std::f64::consts::TAU) as f32;
            }
            for q in 0..4 {
                p.windb.push([ph[4 * q], ph[4 * q + 1], ph[4 * q + 2], ph[4 * q + 3]]);
            }
        }
        // the program
        let rows = pl.rows();
        h[6] = at(rows.len());
        h[20] = at(p.rows.len());
        p.nrows.push(rows.len());
        p.rows.extend_from_slice(&rows);
        // state on the first frame, about its origin
        let o0 = origin(0);
        let rel = |v: &[f64], i: usize| v4(v[3 * i] - o0[0], v[3 * i + 1] - o0[1], v[3 * i + 2] - o0[2], 0.0);
        h[36] = at(p.st.len());
        for j in 0..nb {
            let d = &pl.d0[9 * j..9 * j + 9];
            p.st.push(rel(&pl.x0, j));
            p.st.push([0.0; 4]);
            p.st.push(rel(&pl.tgtp0, j));
            p.st.push(rel(&pl.tgt0, j));
            for col in 0..3 {
                p.st.push(v4(d[col], d[3 + col], d[6 + col], 0.0));
            }
            p.st.extend_from_slice(&[[0.0; 4]; 3]);
        }
        h[37] = at(p.st.len());
        for c in 0..nc {
            let d = &pl.dap[9 * c..9 * c + 9];
            p.st.push(rel(&pl.h0p, c));
            for col in 0..3 {
                p.st.push(v4(d[col], d[3 + col], d[6 + col], 0.0));
            }
        }
        h[38] = at(p.stu.len());
        p.stu.push(0);
        // candidate lists (a wide and an exact one per bone and link) and records
        h[40] = at(p.cand);
        p.cand += 2 * (nb + nl) * nk.max(1);
        let slots = pl.slots();
        h[41] = at(p.outv);
        h[42] = at(p.outu);
        h[43] = at(p.outu + slots * nb);
        p.out_at.push((p.outv, p.outu, p.outu + slots * nb));
        p.outv += 2 * slots * nb;
        p.outu += slots * nb + slots;
        h[44] = at(slots);
        h[45] = pl.sweeps;
        let fl = |x: f64| (x as f32).to_bits();
        h[48] = fl(pl.dt);
        h[49] = fl(pl.ftl);
        h[50] = fl(pl.tpush);
        h[51] = fl(pl.cut);
        let (fz_hi, fz_lo) = split(pl.floor.unwrap_or(0.0));
        h[52] = fz_hi.to_bits();
        h[53] = fz_lo.to_bits();
        for s in 0..3 {
            h[54 + s] = fl(pl.samples[s]);
            h[57 + s] = fl(pl.v0[s]);
        }
        p.hdr.extend_from_slice(&h);
    }
    Ok(p)
}

// ---------------------------------------------------------------- the device
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: String,
    /// shaders may use 64-bit floats (the cords' and the straps' kernels do)
    pub f64: bool,
}

impl Gpu {
    /// The high-performance adapter with its own limits (buffers past WebGPU's defaults, workgroup memory), once this
    /// process holds the GPU lock (one job at a time: mkr_gpulock).
    pub fn new() -> Result<Gpu> {
        mkr_gpulock::hold().context("taking the GPU lock")?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no GPU adapter")?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            bail!("only a CPU adapter ({}): mkr-solve needs a GPU", info.name);
        }
        let have = adapter.limits();
        // the kernel's workgroup memory: particles, pushes, roots, link pushes, the row's shapes (strands.wgsl)
        let need = 16 * (4 * MAXB + MAXC + MAXL + 4 * MAXK) + 8 * MAXK + 4 * 80;
        if (have.max_compute_workgroup_storage_size as usize) < need {
            bail!("{} offers {} bytes of workgroup memory, mkr-solve needs {need}", info.name,
                  have.max_compute_workgroup_storage_size);
        }
        let f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: have.max_storage_buffer_binding_size,
            max_buffer_size: have.max_buffer_size,
            max_storage_buffers_per_shader_stage: have.max_storage_buffers_per_shader_stage.min(16),
            max_compute_workgroup_storage_size: have.max_compute_workgroup_storage_size,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mkr-solve"),
            required_features: if f64 { wgpu::Features::SHADER_F64 } else { wgpu::Features::empty() },
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .context("no GPU device")?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            eprintln!("mkr-solve: GPU error: {e}");
            std::process::exit(4);
        }));
        Ok(Gpu { device, queue, adapter: format!("{} ({:?}, {})", info.name, info.backend, info.driver_info), f64 })
    }
}

/// What a run gives back for every solve: records (slots x bones: particle relative to the slot's origin and depth,
/// then the bone frame as a quaternion w x y z), shape ids (u32::MAX: none) and the origin frame of each slot.
pub struct Solved {
    pub rec: Vec<[f32; 4]>,
    pub who: Vec<u32>,
    pub org: Vec<u32>,
}

pub struct Timing {
    pub upload: f64,
    pub gpu: f64,
    pub readback: f64,
    pub submissions: usize,
}

/// Step every plan on the card, all in the same dispatches (a workgroup each), and read the records back once.
/// Dispatches cover as many rows as keep one submission near `MKR_SOLVE_MS` (default 150) milliseconds.
pub fn run(gpu: &Gpu, plans: &[Plan], log: &mut dyn FnMut(&str)) -> Result<(Vec<Solved>, Timing)> {
    let t0 = Instant::now();
    let p = pack(plans)?;
    let dev = &gpu.device;
    use wgpu::util::DeviceExt;
    let init = |label: &str, bytes: &[u8], extra: wgpu::BufferUsages| {
        let pad;
        let contents = if bytes.len() < 16 {
            pad = vec![0u8; 16];
            &pad[..]
        } else {
            bytes
        };
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE | extra,
        })
    };
    let zero = |label: &str, bytes: usize| {
        dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (bytes.max(16)) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let none = wgpu::BufferUsages::empty();
    let b_hdr = init("hdr", bytemuck::cast_slice(&p.hdr), none);
    let b_rows = init("rows", bytemuck::cast_slice(&p.rows), none);
    let b_cf = init("cf", bytemuck::cast_slice(&p.cf), none);
    let b_ci = init("ci", bytemuck::cast_slice(&p.ci), none);
    let b_src = init("srcb", bytemuck::cast_slice(&p.srcb), none);
    let b_wind = init("windb", bytemuck::cast_slice(&p.windb), none);
    let b_st = init("st", bytemuck::cast_slice(&p.st), none);
    let b_stu = init("stu", bytemuck::cast_slice(&p.stu), none);
    let b_cand = zero("cand", 4 * p.cand);
    let b_outv = zero("outv", 16 * p.outv);
    let b_outu = zero("outu", 4 * p.outu);
    let b_span = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("span"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("strands"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("strands"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bufs = [&b_hdr, &b_rows, &b_cf, &b_ci, &b_src, &b_wind, &b_st, &b_stu, &b_cand, &b_outv, &b_outu, &b_span];
    let entries: Vec<wgpu::BindGroupEntry> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("strands"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    dev.poll(wgpu::PollType::wait_indefinitely()).context("GPU wait")?;
    let t1 = Instant::now();
    let total = p.nrows.iter().copied().max().unwrap_or(0);
    let target_ms: f64 = std::env::var("MKR_SOLVE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(150.0);
    // profiling only: phases the kernel leaves out (bits: 1 pushes, 2 cloth pushes, 4 relax, 8 ties, 16 records,
    // 64 air), the results then wrong
    let skip: u32 = std::env::var("MKR_SOLVE_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut chunk = 16usize;
    let mut at = 0usize;
    let mut submissions = 0usize;
    let mut last_log = Instant::now();
    while at < total {
        let end = (at + chunk).min(total);
        gpu.queue.write_buffer(&b_span, 0, bytemuck::cast_slice(&[at as u32, end as u32, skip, 0]));
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("strands") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("strands"), timestamp_writes: None });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(plans.len() as u32, 1, 1);
        }
        let ts = Instant::now();
        gpu.queue.submit([enc.finish()]);
        dev.poll(wgpu::PollType::wait_indefinitely()).context("GPU wait")?;
        let ms = ts.elapsed().as_secs_f64() * 1000.0;
        submissions += 1;
        let done = end - at;
        at = end;
        // the next submission near the target: never more than 4x the rows of this one, never fewer than 1
        let per_row = ms / done as f64;
        chunk = ((target_ms / per_row.max(1e-6)) as usize).clamp(1, 4 * done.max(1)).min(65536);
        if last_log.elapsed().as_secs_f64() > 2.0 {
            log(&format!("mkr-solve: row {at} of {total} ({per_row:.3} ms a row)"));
            last_log = Instant::now();
        }
    }
    let t2 = Instant::now();
    let outv: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&read_back(gpu, &b_outv, 16 * p.outv)?);
    let outu: Vec<u32> = bytemuck::pod_collect_to_vec(&read_back(gpu, &b_outu, 4 * p.outu)?);
    let mut solved = Vec::with_capacity(plans.len());
    for (i, pl) in plans.iter().enumerate() {
        let (ov, ow, oo) = p.out_at[i];
        let slots = pl.slots();
        solved.push(Solved {
            rec: outv[ov..ov + 2 * slots * pl.nb].to_vec(),
            who: outu[ow..ow + slots * pl.nb].to_vec(),
            org: outu[oo..oo + slots].to_vec(),
        });
    }
    let t3 = Instant::now();
    Ok((
        solved,
        Timing {
            upload: (t1 - t0).as_secs_f64(),
            gpu: (t2 - t1).as_secs_f64(),
            readback: (t3 - t2).as_secs_f64(),
            submissions,
        },
    ))
}

/// The first `bytes` of a storage buffer, copied back from the card.
pub(crate) fn read_back(gpu: &Gpu, src: &wgpu::Buffer, bytes: usize) -> Result<Vec<u8>> {
    let dev = &gpu.device;
    let dst = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read"),
        size: bytes.max(16) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read") });
    enc.copy_buffer_to_buffer(src, 0, &dst, 0, bytes.max(16) as u64);
    gpu.queue.submit([enc.finish()]);
    let slice = dst.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).ok();
    });
    dev.poll(wgpu::PollType::wait_indefinitely()).context("GPU wait")?;
    rx.recv().context("readback")?.context("readback")?;
    let v = slice.get_mapped_range().context("readback")?[..bytes].to_vec();
    dst.unmap();
    Ok(v)
}

/// The result file of a solve: rec (slots, bones, 8) f32, who (slots, bones) i32, org (slots) i32.
pub fn write_result(path: &Path, pl: &Plan, s: &Solved, scalars: serde_json::Map<String, serde_json::Value>) -> Result<()> {
    let mut b = Bundle::new();
    b.scalars = scalars;
    let slots = pl.slots();
    let rec: Vec<f32> = s.rec.iter().flatten().copied().collect();
    b.put("rec", "<f4", &[slots, pl.nb, 8], &rec);
    let who: Vec<i32> = s.who.iter().map(|&w| if w == u32::MAX { -1 } else { w as i32 }).collect();
    b.put("who", "<i4", &[slots, pl.nb], &who);
    let org: Vec<i32> = s.org.iter().map(|&o| o as i32).collect();
    b.put("org", "<i4", &[slots], &org);
    b.write(path)
}
