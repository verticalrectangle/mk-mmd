//! The strap solver (mkmmd/solvers/strap.py: a position-based band held by a prop and carried by its wearer, its runs
//! between the two hanging, with rounds of segment lengths, the band's length to either end of a run and her surface)
//! on the GPU in 64-bit floats: `strap.wgsl`, one workgroup per strap, every strap of a run in the same dispatches, a
//! dispatch covering many substeps.
//!
//! mkmmd/solvers/strap_gpu.py works out everything but the stepping with strap.py's own code (the band's lengths and
//! runs, where the prop and her skin put the points on every frame, her skin under them and the way out of her, the
//! model's constants) and writes it as a plan ([`Bundle`] with the scalar `solver = "strap"`); this module reads such
//! plans, steps them on the card and gives back every frame's points.

use std::time::Instant;

use anyhow::{Context, Result, ensure};

use crate::{Bundle, Gpu, Timing};

/// The kernel.
pub const SHADER: &str = include_str!("strap.wgsl");
/// Points of a strap (strap.wgsl's MAXN).
pub const MAXN: usize = 256;
const HW: usize = 16;
/// Floats a point a frame: target (3), her skin under it (3), the way out of her (3), 1 where she is under it.
const PF: usize = 10;
/// The constants the plan gives (the array `c`, exact where a scalar of the JSON header need not be), in the kernel's
/// order (strap.wgsl: C_*).
pub const CONSTANTS: [&str; 4] = ["decay", "gdt2", "bend", "standoff"];

/// A strap as strap_gpu.py plans it.
#[derive(Clone, Debug, Default)]
pub struct StrapPlan {
    /// points, frames
    pub n: usize,
    pub f: usize,
    /// substeps of the settle (on the first frame), substeps a frame, constraint rounds a substep
    pub settle: usize,
    pub substeps: usize,
    pub iters: u32,
    /// CONSTANTS' values
    pub consts: Vec<f64>,
    /// per substep of a frame: how far from the frame before to this one its targets are (s + 1) / substeps
    pub w: Vec<f64>,
    /// per segment: its length (n - 1); per point: how far along its run (u), the band's length to either end (sa, sb)
    pub len: Vec<f64>,
    pub u: Vec<f64>,
    pub sa: Vec<f64>,
    pub sb: Vec<f64>,
    /// per point: the ends of its run (itself if not free), whether it is free
    pub a: Vec<i32>,
    pub b: Vec<i32>,
    pub free: Vec<i32>,
    /// the segments (by their first point) whose length is kept, even then odd ones
    pub pairs: [Vec<i32>; 2],
    /// per frame and point: target, her skin under it, the way out of her, 1 where she is under it (f, n, 10)
    pub frames: Vec<f64>,
}

impl StrapPlan {
    pub fn from_bundle(b: &Bundle) -> Result<StrapPlan> {
        let n = b.uint("n")?;
        let f = b.uint("f")?;
        let substeps = b.uint("substeps")?;
        let count = |name: &str| b.shape(name).map(|s| s.iter().product::<usize>()).unwrap_or(0);
        Ok(StrapPlan {
            n,
            f,
            settle: b.uint("settle")?,
            substeps,
            iters: b.uint("iters")? as u32,
            consts: b.f64s("c", CONSTANTS.len())?,
            w: b.f64s("w", substeps)?,
            len: b.f64s("L", n.saturating_sub(1))?,
            u: b.f64s("u", n)?,
            sa: b.f64s("sa", n)?,
            sb: b.f64s("sb", n)?,
            a: b.i32s("a", n)?,
            b: b.i32s("b", n)?,
            free: b.i32s("free", n)?,
            pairs: [b.i32s("pairs0", count("pairs0"))?, b.i32s("pairs1", count("pairs1"))?],
            frames: b.f64s("frames", f * n * PF)?,
        })
    }

    pub fn rows(&self) -> usize {
        self.settle + self.f * self.substeps
    }

    fn check(&self) -> Result<()> {
        ensure!(self.n >= 3 && self.n <= MAXN, "{} points: the GPU solver takes 3 to {MAXN}", self.n);
        ensure!(self.f >= 1 && self.substeps >= 1, "no frames or no substeps");
        let n = self.n as i32;
        let free = |i: i32| self.free[i as usize] != 0;
        ensure!(!free(0) && !free(n - 1), "a strap's ends are held");
        for i in 0..n {
            let (a, b) = (self.a[i as usize], self.b[i as usize]);
            ensure!((0..n).contains(&a) && (0..n).contains(&b), "point {i}: its run's ends are past the strap");
            ensure!(!free(i) || (!free(a) && !free(b)), "point {i}: its run's ends are free");
        }
        for p in &self.pairs {
            ensure!(p.len() <= MAXN && p.iter().all(|&i| i >= 0 && i + 1 < n), "a segment past the strap");
        }
        Ok(())
    }
}

/// Every strap's records: frames x points x position.
pub struct StrapSolved {
    pub x: Vec<f64>,
}

/// Step every strap on the card, all in the same dispatches (a workgroup each), and read the records back once.
/// Dispatches cover as many rows as keep one submission near `MKR_SOLVE_MS` (default 150) milliseconds.
pub fn run(gpu: &Gpu, plans: &[StrapPlan], log: &mut dyn FnMut(&str)) -> Result<(Vec<StrapSolved>, Timing)> {
    let t0 = Instant::now();
    ensure!(gpu.f64, "{} has no 64-bit floats in shaders: the straps' kernel needs them", gpu.adapter);
    let (mut hdr, mut cf, mut ix, mut frm, mut st) = (vec![], vec![], vec![], vec![], vec![]);
    let mut outv = 0usize;
    let mut out_at = vec![];
    for (i, pl) in plans.iter().enumerate() {
        pl.check().with_context(|| format!("strap {i}"))?;
        let n = pl.n;
        let nfree = pl.free.iter().filter(|&&v| v != 0).count();
        let mut h = [0u32; HW];
        h[0] = n as u32;
        h[1] = pl.rows() as u32;
        h[2] = pl.settle as u32;
        h[3] = pl.substeps as u32;
        h[4] = pl.iters;
        h[5] = nfree as u32;
        h[6] = pl.pairs[0].len() as u32;
        h[7] = pl.pairs[1].len() as u32;
        h[8] = cf.len() as u32;
        cf.extend_from_slice(&pl.consts);
        cf.extend_from_slice(&pl.w);
        cf.extend_from_slice(&pl.len);
        cf.push(0.0);
        for v in [&pl.u, &pl.sa, &pl.sb] {
            cf.extend_from_slice(v);
        }
        h[9] = ix.len() as u32;
        for v in [&pl.a, &pl.b, &pl.free] {
            ix.extend(v.iter().map(|&k| k as u32));
        }
        ix.extend((0..n as u32).filter(|&i| pl.free[i as usize] != 0));
        for p in &pl.pairs {
            ix.extend(p.iter().map(|&k| k as u32));
        }
        h[10] = frm.len() as u32;
        frm.extend_from_slice(&pl.frames);
        h[11] = st.len() as u32;
        for _ in 0..2 {                                  // the points, and the free ones' previous positions: the targets
            for i in 0..n {
                st.extend_from_slice(&pl.frames[PF * i..PF * i + 3]);
            }
        }
        h[12] = outv as u32;
        out_at.push(outv);
        outv += 3 * pl.f * n;
        hdr.extend_from_slice(&h);
    }
    for (what, len) in [("frames", frm.len()), ("records", outv)] {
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
    let b_ix = init("ix", bytemuck::cast_slice(&ix), ro);
    let b_frm = init("frm", bytemuck::cast_slice(&frm), ro);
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
        dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("strap"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("strap"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bufs = [&b_hdr, &b_cf, &b_ix, &b_frm, &b_st, &b_out, &b_span];
    let entries: Vec<wgpu::BindGroupEntry> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("strap"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    dev.poll(wgpu::PollType::wait_indefinitely()).context("GPU wait")?;
    let t1 = Instant::now();
    let total = plans.iter().map(|p| p.rows()).max().unwrap_or(0);
    let target_ms: f64 = std::env::var("MKR_SOLVE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(150.0);
    let mut chunk = 64usize;
    let mut at = 0usize;
    let mut submissions = 0usize;
    let mut last_log = Instant::now();
    while at < total {
        let end = (at + chunk).min(total);
        gpu.queue.write_buffer(&b_span, 0, bytemuck::cast_slice(&[at as u32, end as u32, 0, 0]));
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("strap") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("strap"), timestamp_writes: None });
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
            log(&format!("mkr-solve: straps: row {at} of {total} ({per_row:.3} ms a row)"));
            last_log = Instant::now();
        }
    }
    let t2 = Instant::now();
    let out: Vec<f64> = bytemuck::pod_collect_to_vec(&crate::read_back(gpu, &b_out, 8 * outv)?);
    let solved = plans
        .iter()
        .zip(&out_at)
        .map(|(pl, &o)| StrapSolved { x: out[o..o + 3 * pl.f * pl.n].to_vec() })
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

/// The result file of a strap: x (frames, points, 3) f64.
pub fn write_result(
    path: &std::path::Path,
    pl: &StrapPlan,
    s: &StrapSolved,
    scalars: serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    let mut b = Bundle::new();
    b.scalars = scalars;
    b.put("x", "<f8", &[pl.f, pl.n, 3], &s.x);
    b.write(path)
}
