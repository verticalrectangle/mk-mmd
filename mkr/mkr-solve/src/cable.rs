//! The cord solver (mkmmd/solvers/cable.py: a position-based rope from a moving plug, its rounds of segment lengths,
//! bend, floor and bodies, the floor's friction and the taut pass) on the GPU in 64-bit floats: `cable.wgsl`, one
//! workgroup per cord, every cord of a run in the same dispatches, a dispatch covering many substeps.
//!
//! mkmmd/solvers/cable_gpu.py works out everything but the stepping with cable.py's own code (the particles, the plug's
//! path on every substep, the bodies' world geometry on every frame, the model's constants) and writes it as a plan
//! ([`Bundle`] with the scalar `solver = "cable"`); this module reads such plans, steps them on the card and gives back
//! every frame's particles and their body depth.

use std::time::Instant;

use anyhow::{Context, Result, ensure};

use crate::{Bundle, Gpu, Timing};

/// The kernel.
pub const SHADER: &str = include_str!("cable.wgsl");
/// Particles of a cord, and held points at its far end (cable.wgsl's MAXN, MAXPIN).
pub const MAXN: usize = 512;
pub const MAXPIN: usize = 8;
const HW: usize = 16;
const SH: usize = 16;
/// The constants the plan gives, in the kernel's order (cable.wgsl: C_*).
pub const CONSTANTS: [&str; 14] =
    ["L", "r", "rm", "floor", "decay", "gdt2", "lim", "slim", "hang", "drag", "lying", "bend", "free", "touch"];

/// A cord as cable_gpu.py plans it.
#[derive(Clone, Debug, Default)]
pub struct CablePlan {
    /// particles, of which the last `pin` are held at the far end
    pub n: usize,
    pub pin: usize,
    /// bodies, frames
    pub nk: usize,
    pub f: usize,
    /// substeps of the settle (on the first frame), substeps a frame, constraint rounds a substep, bodies every this
    /// many rounds
    pub settle: usize,
    pub substeps: usize,
    pub iters: u32,
    pub every: u32,
    pub floor: bool,
    /// CONSTANTS' values
    pub consts: Vec<f64>,
    /// per particle: its first position (n, 3)
    pub x0: Vec<f64>,
    /// per substep (the settle's, then every frame's): the plug and the cord's direction out of it (rows, 6)
    pub plug: Vec<f64>,
    /// per frame and body: centre or a (3), rotation row-major or b (9), sizes (4) (f, nk, 16)
    pub shapes: Vec<f64>,
    /// per body: 0 sphere 1 capsule 2 box
    pub kind: Vec<i32>,
    /// per body: its reach (no point further from its centre than this and the point's radius touches it)
    pub reach: Vec<f64>,
}

impl CablePlan {
    pub fn from_bundle(b: &Bundle) -> Result<CablePlan> {
        let n = b.uint("n")?;
        let nk = b.uint("nk")?;
        let f = b.uint("f")?;
        let settle = b.uint("settle")?;
        let substeps = b.uint("substeps")?;
        let mut consts = Vec::with_capacity(CONSTANTS.len());
        for c in CONSTANTS {
            consts.push(if c == "floor" || c == "lying" || c == "touch" {
                b.scalars.get(c).and_then(|v| v.as_f64()).unwrap_or(0.0)
            } else {
                b.float(c)?
            });
        }
        Ok(CablePlan {
            n,
            pin: b.uint("pin")?,
            nk,
            f,
            settle,
            substeps,
            iters: b.uint("iters")? as u32,
            every: b.uint("every")? as u32,
            floor: b.scalars.get("floor").is_some_and(|v| v.is_f64()),
            consts,
            x0: b.f64s("x0", n * 3)?,
            plug: b.f64s("plug", (settle + f * substeps) * 6)?,
            shapes: b.f64s("shapes", f * nk * SH)?,
            kind: b.i32s("kind", nk)?,
            reach: b.f64s("reach", nk)?,
        })
    }

    pub fn rows(&self) -> usize {
        self.settle + self.f * self.substeps
    }

    fn check(&self) -> Result<()> {
        ensure!(self.pin <= MAXPIN, "{} held points: the GPU solver takes at most {MAXPIN}", self.pin);
        ensure!(self.n >= self.pin + 3 && self.n <= MAXN, "{} particles: the GPU solver takes {} to {MAXN}", self.n,
                self.pin + 3);
        ensure!(self.f >= 1 && self.substeps >= 1 && self.iters >= 1 && self.every >= 1, "no frames or no rounds");
        ensure!(self.kind.iter().all(|&k| (0..3).contains(&k)), "a body of an unknown kind");
        Ok(())
    }
}

/// Every cord's records: frames x particles x (position, body depth).
pub struct CableSolved {
    pub rec: Vec<f64>,
}

/// Step every cord on the card, all in the same dispatches (a workgroup each), and read the records back once.
/// Dispatches cover as many rows as keep one submission near `MKR_SOLVE_MS` (default 150) milliseconds.
pub fn run(gpu: &Gpu, plans: &[CablePlan], log: &mut dyn FnMut(&str)) -> Result<(Vec<CableSolved>, Timing)> {
    let t0 = Instant::now();
    ensure!(gpu.f64, "{} has no 64-bit floats in shaders: the cords' kernel needs them", gpu.adapter);
    let (mut hdr, mut cf, mut rows, mut shapes, mut kinds, mut st) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut outv = 0usize;
    let mut out_at = vec![];
    for (i, pl) in plans.iter().enumerate() {
        pl.check().with_context(|| format!("cord {i}"))?;
        let mut h = [0u32; HW];
        h[0] = pl.n as u32;
        h[1] = pl.pin as u32;
        h[2] = pl.nk as u32;
        h[3] = pl.rows() as u32;
        h[4] = pl.settle as u32;
        h[5] = pl.substeps as u32;
        h[6] = pl.iters;
        h[7] = pl.every;
        h[8] = pl.floor as u32;
        h[9] = cf.len() as u32;
        cf.extend_from_slice(&pl.consts);
        cf.extend_from_slice(&pl.reach);
        h[10] = rows.len() as u32;
        rows.extend_from_slice(&pl.plug);
        h[11] = shapes.len() as u32;
        shapes.extend_from_slice(&pl.shapes);
        h[12] = kinds.len() as u32;
        kinds.extend(pl.kind.iter().map(|&k| k as u32));
        h[13] = st.len() as u32;
        st.extend_from_slice(&pl.x0);
        st.extend_from_slice(&pl.x0);
        st.extend_from_slice(&pl.x0[3 * (pl.n - pl.pin)..]);
        h[14] = outv as u32;
        out_at.push(outv);
        outv += 4 * pl.f * pl.n;
        hdr.extend_from_slice(&h);
    }
    for (what, len) in [("plug rows", rows.len()), ("bodies", shapes.len()), ("records", outv)] {
        ensure!(len < u32::MAX as usize, "{what}: {len} values, past the kernel's 32-bit indices");
    }
    let dev = &gpu.device;
    use wgpu::util::DeviceExt;
    let init = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
        let mut contents = bytes.to_vec();
        contents.resize(bytes.len().max(16), 0);
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &contents, usage })
    };
    let ro = wgpu::BufferUsages::STORAGE;
    let b_hdr = init("hdr", bytemuck::cast_slice(&hdr), ro);
    let b_cf = init("cf", bytemuck::cast_slice(&cf), ro);
    let b_rows = init("rows", bytemuck::cast_slice(&rows), ro);
    let b_shp = init("shp", bytemuck::cast_slice(&shapes), ro);
    let b_kind = init("kinds", bytemuck::cast_slice(&kinds), ro);
    let b_st = init("st", bytemuck::cast_slice(&st), ro);
    let b_out = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: (8 * outv).max(16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_span = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("span"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module =
        dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cable"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cable"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bufs = [&b_hdr, &b_cf, &b_rows, &b_shp, &b_kind, &b_st, &b_out, &b_span];
    let entries: Vec<wgpu::BindGroupEntry> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cable"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    dev.poll(wgpu::PollType::wait_indefinitely()).context("GPU wait")?;
    let t1 = Instant::now();
    let total = plans.iter().map(|p| p.rows()).max().unwrap_or(0);
    let target_ms: f64 = std::env::var("MKR_SOLVE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(150.0);
    // profiling only: phases the kernel leaves out (bits: 1 bodies, 2 the taut pass), the results then wrong
    let skip: u32 = std::env::var("MKR_SOLVE_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut chunk = 64usize;
    let mut at = 0usize;
    let mut submissions = 0usize;
    let mut last_log = Instant::now();
    while at < total {
        let end = (at + chunk).min(total);
        gpu.queue.write_buffer(&b_span, 0, bytemuck::cast_slice(&[at as u32, end as u32, skip, 0]));
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cable") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cable"), timestamp_writes: None });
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
        let per_row = ms / done as f64;
        chunk = ((target_ms / per_row.max(1e-6)) as usize).clamp(1, 4 * done.max(1)).min(65536);
        if last_log.elapsed().as_secs_f64() > 2.0 {
            log(&format!("mkr-solve: cords: row {at} of {total} ({per_row:.3} ms a row)"));
            last_log = Instant::now();
        }
    }
    let t2 = Instant::now();
    let out: Vec<f64> = bytemuck::pod_collect_to_vec(&crate::read_back(gpu, &b_out, 8 * outv)?);
    let solved = plans
        .iter()
        .zip(&out_at)
        .map(|(pl, &o)| CableSolved { rec: out[o..o + 4 * pl.f * pl.n].to_vec() })
        .collect();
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

/// The result file of a cord: rec (frames, particles, 4) f64: position, body depth.
pub fn write_result(
    path: &std::path::Path,
    pl: &CablePlan,
    s: &CableSolved,
    scalars: serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    let mut b = Bundle::new();
    b.scalars = scalars;
    b.put("rec", "<f8", &[pl.f, pl.n, 4], &s.rec);
    b.write(path)
}
