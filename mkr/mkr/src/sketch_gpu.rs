//! The pencil look finished on the GPU (sketch.rs says from what; shaders/sketch.wgsl draws it): a vector job's passes
//! handed over where they are drawn (`hand_ids`, `hand_pixels`, `hand_type`), then in one submission the masks
//! (`_vector_slots`' lines, `_lit`, the dense graphite's page), each stroke's grain, then the strokes laid on, boxed
//! down to the frame with the type over it; the frame's 8-bit RGBA read back. A sketch's random fields hold for as long
//! as its drawing does (its `step`: five frames of a 60 fps clip drawn on twelves): kept from job to job.

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};

use crate::cutout::{Palette, Passes, Round, unit};
use crate::cutout_gpu::{buffer, map_read_from, upload};
use crate::gpu::Gpu;
use crate::sketch::{self, CELL, Finish, Widths};

const WGSL: &str = include_str!("shaders/sketch.wgsl");
const BINDINGS: u32 = 19;
const UNIFORM: u32 = 0;
const READ_ONLY: [u32; 10] = [5, 7, 9, 10, 11, 13, 15, 16, 17, 18];

// sketch.wgsl's masks, a plane of bits each
const COVER: u32 = 0;
const EOUT: u32 = 1;
const EIN: u32 = 2;
const LIT0: u32 = 3;
const OPEN1: u32 = 6;
const OPEN2: u32 = 7;
const CLOSE1: u32 = 8;
const LIT: u32 = 9;
const DIN: u32 = 10;
const DCOV: u32 = 11;
const DOUT: u32 = 12;
const LINES: u32 = 13;
const DLINES: u32 = 14;
/// Its planes, and a sheet's after them (sheet_gpu.rs).
const PLANES: u64 = 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct FrameGpu {
    size: [u32; 4],
    misc: [u32; 4],
    px: [f32; 4],
    hatch: [f32; 4],
    dense: [f32; 4],
    paper: [f32; 4],
    pen: [f32; 4],
    mult: [u32; 4],
    depth: [f32; 4],
    fill: [u32; 4],
    bg: [f32; 4],
    line: [f32; 4],
    inner: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct Op {
    pub a: [u32; 4],
    pub b: [u32; 4],
    pub f: [f32; 4],
    pub c: [u32; 4],
}

/// A stroke as sketch.wgsl reads it (`Stroke`: laid out as an Op).
type StrokeGpu = Op;

/// A stroke drawn: its number, whether it is dense, its grids (dy, dx, pressure) in `Fields::grids`, its grain's first
/// run in `Fields::states` and how many, its generator's increment.
struct Stroke {
    number: u32,
    dense: bool,
    grids: [u32; 3],
    states: u32,
    runs: u32,
    inc: [u32; 4],
}

/// The random fields of a sketch's drawing (`sketch::fields`, stroke by stroke as _sketch draws them), and whether its
/// grain is in the kit's buffer.
struct Fields {
    /// Seed, step, strokes, dense strokes, whether there is grain, the passes' size.
    key: (u64, u64, u32, u32, bool, usize, usize),
    grids: wgpu::Buffer,
    states: wgpu::Buffer,
    strokes: Vec<Stroke>,
    grained: bool,
}

impl Fields {
    fn new(device: &wgpu::Device, key: (u64, u64, u32, u32, bool, usize, usize), sk: &sketch::Pencil) -> Fields {
        let (_, _, plain, dense, _, w, h) = key;
        let (mut grids, mut states, mut strokes) = (Vec::<f32>::new(), Vec::<[u32; 4]>::new(), Vec::new());
        for (number, dense) in (0..plain).map(|s| (s, false)).chain((0..dense).map(|s| (s, true))) {
            let f = sketch::fields(sk, number, dense, w, h);
            let (at, n) = (grids.len(), f.dy.len());
            strokes.push(Stroke { number, dense, grids: [at as u32, (at + n) as u32, (at + 2 * n) as u32],
                                  states: states.len() as u32, runs: f.grain.len() as u32, inc: f.inc });
            grids.extend_from_slice(&f.dy);
            grids.extend_from_slice(&f.dx);
            grids.extend_from_slice(&f.pressure);
            states.extend_from_slice(&f.grain);
        }
        Fields { key, grids: upload(device, "sketch grids", bytemuck::cast_slice(&grids)),
                 states: upload(device, "sketch states", bytemuck::cast_slice(&states)), strokes, grained: false }
    }
}

struct Pipes {
    take: wgpu::ComputePipeline,
    prep: wgpu::ComputePipeline,
    dilate: wgpu::ComputePipeline,
    marks: wgpu::ComputePipeline,
    dense_marks: wgpu::ComputePipeline,
    grain: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
}

/// The passes handed over and the work buffers, grown to the largest passes and frame seen.
struct Bufs {
    pixels: u64,
    frame_pixels: u64,
    idb: wgpu::Buffer,
    depthb: wgpu::Buffer,
    shadeb: wgpu::Buffer,
    typeb: wgpu::Buffer,
    texb: wgpu::Buffer,
    flags: wgpu::Buffer,
    out8: wgpu::Buffer,
    read: wgpu::Buffer,
}

/// _smooth_noise's tables for one size of passes: rows and columns at the wobble's cell, then at the pressure's.
struct Axes {
    size: (usize, usize),
    buf: wgpu::Buffer,
    at: [u32; 4],
}

pub struct SketchKit {
    bgl: wgpu::BindGroupLayout,
    tbgl: wgpu::BindGroupLayout,
    pipes: Pipes,
    frame: wgpu::Buffer,
    units: wgpu::Buffer,
    found: wgpu::Buffer,
    bufs: Option<Bufs>,
    axes: Option<Axes>,
    /// The sketch drawn last's random fields, and its strokes' grain (a float32 a pixel each, one after the other).
    fields: Option<Fields>,
    grain: wgpu::Buffer,
    /// GPU timestamps of its parts with MKR_LOOK_TIMES=1 (`sketch.masks`, `sketch.grain`, `sketch.frame`).
    pub(crate) times: Option<crate::looks_gpu::LookTimes>,
    /// A drawn tone's step tables, by its step's bits (cutout.rs Palette).
    step_tables: std::collections::BTreeMap<u64, Vec<u32>>,
    /// Whether this job's texture pass was handed over.
    has_tex: bool,
    /// This job's passes (`begin`): width, height, the frame's, whether type is laid over.
    w: usize,
    h: usize,
    fw: usize,
    fh: usize,
    has_type: bool,
}

fn layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    let ty = if binding == UNIFORM {
        wgpu::BufferBindingType::Uniform
    } else {
        wgpu::BufferBindingType::Storage { read_only: READ_ONLY.contains(&binding) }
    };
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }
}

fn colour(c: [f64; 3]) -> [f32; 3] {
    c.map(|v| v as f32)
}

pub(crate) fn dispatch(pass: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, op: &Op, x: u32, y: u32) {
    pass.set_pipeline(pipe);
    pass.set_immediates(0, bytemuck::bytes_of(op));
    pass.dispatch_workgroups(x, y, 1);
}

impl SketchKit {
    /// The GPU milliseconds of its parts so far, summed, with MKR_LOOK_TIMES=1.
    pub fn gpu_ms(&self) -> std::collections::BTreeMap<String, f64> {
        self.times.as_ref().map(|t| t.ms.clone()).unwrap_or_default()
    }

    pub fn new(gpu: &Gpu) -> Result<SketchKit> {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sketch"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..BINDINGS).map(layout_entry).collect();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("sketch"), entries: &entries });
        let tbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sketch passes"),
            entries: &[texture_entry(0, wgpu::TextureSampleType::Uint),
                       texture_entry(1, wgpu::TextureSampleType::Float { filterable: false })],
        });
        let size = std::mem::size_of::<Op>() as u32;
        let p = |entry: &str| crate::render::compute_pipe(device, &module, &bgl, entry, size, gpu.cache.as_ref());
        let take_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sketch take"),
            bind_group_layouts: &[Some(&bgl), Some(&tbgl)],
            immediate_size: size,
        });
        let take = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("take"),
            layout: Some(&take_layout),
            module: &module,
            entry_point: Some("take"),
            compilation_options: Default::default(),
            cache: gpu.cache.as_ref(),
        });
        let pipes = Pipes { take, prep: p("prep"), dilate: p("dilate"), marks: p("marks"), dense_marks: p("dense_marks"),
                            grain: p("grain_fill"), finish: p("finish") };
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sketch frame"),
            size: std::mem::size_of::<FrameGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let units: Vec<f32> = (0..256).map(unit).collect();
        let units = upload(device, "sketch units", bytemuck::cast_slice(&units));
        let found = buffer(device, "sketch found", 16, wgpu::BufferUsages::empty());
        let grain = buffer(device, "sketch grain", 16, wgpu::BufferUsages::empty());
        Ok(SketchKit { bgl, tbgl, pipes, frame, units, found, bufs: None, axes: None, fields: None, grain, times: crate::looks_gpu::LookTimes::new(gpu), step_tables: Default::default(), has_tex: false, w: 0, h: 0, fw: 0, fh: 0, has_type: false })
    }

    /// Take a job of passes `w` x `h` (twice the frame's size), with type laid over it or not: room for its passes.
    pub fn begin(&mut self, gpu: &Gpu, w: usize, h: usize, has_type: bool) {
        self.room(gpu, [w, h], [w / crate::cutout::SCALE, h / crate::cutout::SCALE], has_type);
    }

    /// Take a job of a `fw` x `fh` frame and no passes of a drawing.
    pub(crate) fn begin_bare(&mut self, gpu: &Gpu, fw: usize, fh: usize) {
        self.room(gpu, [2, 2], [fw, fh], false);
    }

    fn room(&mut self, gpu: &Gpu, [w, h]: [usize; 2], [fw, fh]: [usize; 2], has_type: bool) {
        let device = &gpu.device;
        let pixels = (w * h) as u64;
        let frame_pixels = (fw * fh) as u64;
        let words = PLANES * 4 * (w.div_ceil(32) * h) as u64;
        if self.bufs.as_ref().is_none_or(|b| b.pixels < pixels || b.frame_pixels < frame_pixels || b.flags.size() < words) {
            let none = wgpu::BufferUsages::empty();
            self.bufs = Some(Bufs {
                pixels,
                frame_pixels,
                idb: buffer(device, "sketch ids", 4 * pixels, none),
                depthb: buffer(device, "sketch depth", 4 * pixels, none),
                shadeb: buffer(device, "sketch shade", 4 * pixels, none),
                typeb: buffer(device, "sketch type", 4 * frame_pixels, none),
                texb: buffer(device, "sketch tex", 4 * pixels, none),
                flags: buffer(device, "sketch flags", PLANES * 4 * (w.div_ceil(32) * h) as u64, none),
                out8: buffer(device, "sketch out", 4 * frame_pixels, wgpu::BufferUsages::COPY_SRC),
                read: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sketch read"),
                    size: 4 * frame_pixels,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            });
        }
        if self.axes.as_ref().is_none_or(|a| a.size != (w, h)) {
            let px = sketch::px_of(w, h);
            let mut all = Vec::new();
            let mut at = [0u32; 4];
            for (k, (n, cell)) in [(h, CELL * px), (w, CELL * px), (h, 4.0 * CELL * px), (w, 4.0 * CELL * px)].into_iter().enumerate() {
                at[k] = all.len() as u32;
                all.extend(sketch::axis(n, cell.max(1.0)));
            }
            self.axes = Some(Axes { size: (w, h), buf: upload(device, "sketch axes", bytemuck::cast_slice(&all)), at });
        }
        (self.w, self.h, self.fw, self.fh, self.has_type, self.has_tex) = (w, h, fw, fh, has_type, false);
    }

    /// A job's passes read back (a pass file: `mkr finish`), handed over as `hand_ids`, `hand_pixels` and `hand_type`
    /// hand them on the GPU.
    pub fn load(&mut self, gpu: &Gpu, p: &Passes) {
        self.begin(gpu, p.w, p.h, p.typ.is_some());
        let b = self.bufs();
        let ids: Vec<u32> = p.id.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect();
        gpu.queue.write_buffer(&b.idb, 0, bytemuck::cast_slice(&ids));
        gpu.queue.write_buffer(&b.depthb, 0, p.depth);
        let shade: Vec<u32> = p.shade.iter().map(|&v| v as u32).collect();
        gpu.queue.write_buffer(&b.shadeb, 0, bytemuck::cast_slice(&shade));
        if let Some(t) = p.typ {
            gpu.queue.write_buffer(&b.typeb, 0, t);
        }
        if let Some(t) = p.tex {
            let tex: Vec<u32> = t.chunks_exact(3).map(|c| c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16).collect();
            gpu.queue.write_buffer(&b.texb, 0, bytemuck::cast_slice(&tex));
            self.has_tex = true;
        }
    }

    fn bufs(&self) -> &Bufs {
        self.bufs.as_ref().expect("sketch begun")
    }

    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.bgl
    }

    /// The size of the passes begun last.
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// The buffer a frame is read back from (`hand_out`).
    pub(crate) fn read(&self) -> &wgpu::Buffer {
        &self.bufs().read
    }

    pub(crate) fn step_tables(&mut self) -> &mut std::collections::BTreeMap<u64, Vec<u32>> {
        &mut self.step_tables
    }

    /// sketch.wgsl's bindings for a drawing without a pencil: its ids and tones.
    pub(crate) fn group_of(&self, device: &wgpu::Device, pal: &Palette) -> wgpu::BindGroup {
        let ids = upload(device, "sketch ids", bytemuck::cast_slice(&pal.ids));
        // the shader has no word for a list of none
        let none = [[0u32; 8]];
        let tones = upload(device, "sketch tones", bytemuck::cast_slice(if pal.tones.is_empty() { &none } else { &pal.tones }));
        let colors = upload(device, "sketch colors", bytemuck::cast_slice(&pal.colors));
        let steps = upload(device, "sketch steps", bytemuck::cast_slice(&pal.steps));
        let strokes = upload(device, "sketch strokes", bytemuck::bytes_of(&StrokeGpu::default()));
        self.main_group(device, &ids, &strokes, &self.units, &self.units, [&tones, &colors, &steps])
    }

    /// What every drawing's shaders read of the job begun last.
    fn frame_of(&self, shade_level: u32, ids: usize) -> FrameGpu {
        let (step, rel) = (sketch::split(sketch::BREAK_STEP), sketch::split(sketch::BREAK_REL));
        FrameGpu {
            size: [self.w as u32, self.h as u32, self.fw as u32, self.fh as u32],
            misc: [shade_level, ids as u32, self.has_type as u32, 0],
            mult: sketch::words(crate::nprng::PCG_MULT),
            depth: [step[0], step[1], rel[0], rel[1]],
            fill: [0, self.has_tex as u32, 0, 0],
            ..Default::default()
        }
    }

    pub(crate) fn write_frame(&self, gpu: &Gpu, shade_level: u32, ids: usize) {
        gpu.queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&self.frame_of(shade_level, ids)));
    }

    /// The frame drawn, recorded for who takes it on the GPU, else into the buffer it is read back from.
    pub(crate) fn hand_out(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, writer: Option<&crate::output::Writer>)
                           -> Option<crate::output::Handed> {
        let b = self.bufs();
        let handed = writer.and_then(|to| to.hand(device, enc, &b.out8, self.fw as u32, self.fh as u32, crate::output::Layout::Rgbx));
        if handed.is_none() {
            enc.copy_buffer_to_buffer(&b.out8, 0, &b.read, 0, 4 * (self.fw * self.fh) as u64);
        }
        handed
    }

    /// Plane `src` (inverted or not) dilated into plane `dst` (inverted or not): a thread a word, 8 x 8 of them a group.
    pub(crate) fn dilate(&self, pass: &mut wgpu::ComputePass, [src, dst]: [u32; 2], inv: [bool; 2], r: Round) {
        let op = Op { a: [src, dst, 0, 0], b: [inv[0] as u32, inv[1] as u32, r.square, r.steps], ..Default::default() };
        dispatch(pass, &self.pipes.dilate, &op, (self.w as u32).div_ceil(32 * 8), (self.h as u32).div_ceil(8));
    }

    /// The masks of a drawing's lines, and with `lit` of where its light reaches.
    pub(crate) fn masks(&self, pass: &mut wgpu::ComputePass, widths: &Widths, lit: bool) {
        let (x, y) = ((self.w as u32).div_ceil(32 * 8), (self.h as u32).div_ceil(8));
        dispatch(pass, &self.pipes.prep, &Op::default(), (self.w as u32).div_ceil(32), y);
        if lit {
            // _lit: opened (no lit slivers), then closed (no shadow pinholes)
            self.dilate(pass, [LIT0, OPEN1], [true, false], widths.lit);
            self.dilate(pass, [OPEN1, OPEN2], [true, false], widths.lit);
            self.dilate(pass, [OPEN2, CLOSE1], [false, false], widths.lit);
            self.dilate(pass, [CLOSE1, LIT], [true, true], widths.lit);
        }
        self.dilate(pass, [EIN, DIN], [false; 2], widths.inner);
        self.dilate(pass, [COVER, DCOV], [false; 2], widths.cover);
        self.dilate(pass, [EOUT, DOUT], [false; 2], widths.outline);
        dispatch(pass, &self.pipes.marks, &Op::default(), x, y);
    }

    /// The id pass's targets (an R32Uint id and an R32Float planar depth per pixel, `begin`'s size) taken as the pass
    /// file holds them, recorded into `enc`.
    pub fn hand_ids(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, ids: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let tg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sketch passes"),
            layout: &self.tbgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(ids) },
                       wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) }],
        });
        let u = &self.units;
        let bg = self.main_group(device, u, u, u, u, [u, u, u]);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sketch take"), timestamp_writes: None });
        pass.set_bind_group(0, &bg, &[]);
        pass.set_bind_group(1, &tg, &[]);
        let op = Op { a: [self.w as u32, self.h as u32, 0, 0], ..Default::default() };
        dispatch(&mut pass, &self.pipes.take, &op, (self.w as u32).div_ceil(16), (self.h as u32).div_ceil(16));
    }

    /// A resolve's pixels (one u32 a pixel, `begin`'s size): the shade pass (its first byte) or the texture pass (`tex`:
    /// its first three) taken, recorded into `enc`.
    pub fn hand_pixels(&mut self, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, tex: bool) {
        let b = self.bufs.as_ref().expect("sketch begun");
        enc.copy_buffer_to_buffer(pixels, 0, if tex { &b.texb } else { &b.shadeb }, 0, 4 * (self.w * self.h) as u64);
        self.has_tex |= tex;
    }

    /// The type pass's resolve (straight RGBA, one u32 a pixel of the frame), recorded into `enc`.
    pub fn hand_type(&self, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer) {
        enc.copy_buffer_to_buffer(pixels, 0, &self.bufs().typeb, 0, 4 * (self.fw * self.fh) as u64);
    }

    /// sketch.wgsl's bindings with this job's tables: its ids' groups and hatch, its strokes, the random grids, the
    /// grain's states.
    fn main_group(&self, device: &wgpu::Device, idinfo: &wgpu::Buffer, strokes: &wgpu::Buffer, grids: &wgpu::Buffer, states: &wgpu::Buffer,
                  fill: [&wgpu::Buffer; 3]) -> wgpu::BindGroup {
        let b = self.bufs();
        let axes = &self.axes.as_ref().expect("sketch begun").buf;
        let bufs: [&wgpu::Buffer; BINDINGS as usize] = [&self.frame, &b.idb, &b.depthb, &b.shadeb, &b.typeb, idinfo, &b.flags,
                                                         strokes, &self.grain, grids, axes, states, &b.out8, &self.units, &self.found,
                                                         &b.texb, fill[0], fill[1], fill[2]];
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry { binding: i as u32, resource: buf.as_entire_binding() }).collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sketch"), layout: &self.bgl, entries: &entries })
    }

    /// Draw the job begun last (`begin`, its passes handed over) as `fin` says, and read its frame back: (width,
    /// height, RGBA rows).
    pub fn finish(&mut self, gpu: &Gpu, fin: &Finish, counts: &mut crate::looks_gpu::LookCounts) -> Result<(u32, u32, Vec<u8>)> {
        let (index, _) = self.draw(gpu, fin, None, counts)?;
        let t = std::time::Instant::now();
        let out = map_read_from(gpu, &self.bufs().read, 4 * (self.fw * self.fh) as u64, Some(index))?;
        counts.time("sketch_out", t);
        Ok((self.fw as u32, self.fh as u32, out))
    }

    /// The job begun last drawn as `fin` says, submitted: its frame in the readback buffer, or handed to a `writer`
    /// whose pictures are taken on the GPU.
    pub fn draw(&mut self, gpu: &Gpu, fin: &Finish, writer: Option<&crate::output::Writer>,
                counts: &mut crate::looks_gpu::LookCounts) -> Result<(wgpu::SubmissionIndex, Option<crate::output::Handed>)> {
        let t = std::time::Instant::now();
        let device = &gpu.device;
        let (w, h) = (self.w, self.h);
        let px = sketch::px_of(w, h);
        let widths = Widths::of(&fin.lines, w, h);
        let (pencil, fill) = match (&fin.sketch, &fin.fill) {
            (Some(p), None) => (Some(p), None),
            (None, Some(f)) => (None, Some(f)),
            _ => bail!("the finish record holds a sketch or a fill, one of them"),
        };
        let hatch = pencil.is_some_and(|p| p.hatch > 0.0);
        let dense = pencil.is_some() && fin.ids.iter().any(|i| i[1] == 1);
        let ax = self.axes.as_ref().context("no sketch axes")?.at;
        let cols = |cell: f64| sketch::grid_shape(w, h, cell).1 as u32;
        let (gw, gwp) = (cols(CELL * px), cols(4.0 * CELL * px));
        let mut laid: Vec<StrokeGpu> = Vec::new();
        if let Some(sk) = pencil {
            let key = (sk.seed, sk.step, sk.strokes, if dense { sk.dense_strokes } else { 0 }, sk.grain > 0.0, w, h);
            if self.fields.as_ref().is_none_or(|f| f.key != key) {
                self.fields = Some(Fields::new(device, key, sk));
            }
            let fields = self.fields.as_mut().context("no sketch fields")?;
            let grain = 4 * (w * h * fields.strokes.len()) as u64;
            if sk.grain > 0.0 && self.grain.size() < grain {
                self.grain = buffer(device, "sketch grain", grain, wgpu::BufferUsages::empty());
                fields.grained = false;
            }
            for (slot, s) in fields.strokes.iter().enumerate() {
                let grain = if s.runs > 0 { 1 + slot as u32 } else { 0 };
                let [dy, dx, pressure] = s.grids;
                laid.push(if s.dense {
                    let t = sk.turns.get(s.number as usize)
                        .with_context(|| format!("sketch: no turn for dense stroke {}", s.number))?;
                    StrokeGpu { a: [s.number, dy, dx, 0], b: [0, grain, 1, 0], f: [t[0], t[1], 0.0, 0.0], c: [gw, ax[0], ax[1], 0] }
                } else {
                    StrokeGpu { a: [s.number, dy, dx, ax[2]], b: [pressure, grain, 0, ax[3]], f: [0.0; 4],
                                c: [gw, ax[0], ax[1], gwp] }
                });
            }
        }
        let count = laid.len() as u32;
        if laid.is_empty() {
            laid.push(StrokeGpu::default());
        }
        let strokeb = upload(device, "sketch strokes", bytemuck::cast_slice(&laid));
        let (ids, pal) = match fill {
            Some(f) => {
                let pal = Palette::of(&fin.ids, &f.tones, &mut self.step_tables)?;
                (pal.ids.clone(), Some(pal))
            }
            None => (fin.ids.iter().map(|&[g, c]| [g as u32, c as u32]).collect(), None),
        };
        let ids = if ids.is_empty() { vec![[0, 0]] } else { ids };
        let idinfo = upload(device, "sketch ids", bytemuck::cast_slice(&ids));
        let (toneb, colorb, stepb) = match &pal {
            Some(p) => (upload(device, "sketch tones", bytemuck::cast_slice(&p.tones)),
                        upload(device, "sketch colors", bytemuck::cast_slice(&p.colors)),
                        upload(device, "sketch steps", bytemuck::cast_slice(&p.steps))),
            None => (upload(device, "sketch tones", &[0; 32]), upload(device, "sketch colors", &[0; 16]),
                     upload(device, "sketch steps", &[0; 16])),
        };
        let (gridb, stateb) = match (&self.fields, pencil) {
            (Some(f), Some(_)) => (&f.grids, &f.states),
            _ => (&self.units, &self.units),
        };
        let bg = self.main_group(device, &idinfo, &strokeb, gridb, stateb, [&toneb, &colorb, &stepb]);
        let mut times = self.times.take();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sketch") });
        enc.clear_buffer(&self.found, 0, None);
        if let Some(t) = times.as_mut() {
            t.mark(&mut enc, "sketch.masks");
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sketch"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            self.masks(&mut pass, &widths, hatch || fill.is_some());
            if dense {
                self.dilate(&mut pass, [LINES, DLINES], [false; 2], widths.dense);
                dispatch(&mut pass, &self.pipes.dense_marks, &Op::default(), (w as u32).div_ceil(32 * 8), (h as u32).div_ceil(8));
            }
        }
        if let Some(t) = times.as_mut() {
            t.mark(&mut enc, "sketch.grain");
        }
        if let (Some(f), Some(_)) = (&self.fields, pencil) {
            if !f.grained {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sketch grain"), timestamp_writes: None });
                pass.set_bind_group(0, &bg, &[]);
                for (slot, s) in f.strokes.iter().enumerate().filter(|(_, s)| s.runs > 0) {
                    let op = Op { a: [s.states, slot as u32, 0, 0], c: s.inc, ..Default::default() };
                    dispatch(&mut pass, &self.pipes.grain, &op, s.runs.div_ceil(64), 1);
                }
            }
        }
        if let Some(t) = times.as_mut() {
            t.mark(&mut enc, "sketch.frame");
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sketch frame"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            let op = Op { a: [count, 0, 0, 0], ..Default::default() };
            dispatch(&mut pass, &self.pipes.finish, &op, (self.fw as u32).div_ceil(16), (self.fh as u32).div_ceil(16));
        }
        let rgba = |c: [f64; 3]| [c[0] as f32, c[1] as f32, c[2] as f32, 0.0];
        let mut fr = self.frame_of(fin.shade_level, ids.len());
        (fr.misc[3], fr.fill[0]) = (hatch as u32, fill.is_some() as u32);
        if let Some(sk) = pencil {
            let (paper, pen) = (colour(sk.paper), colour(sk.ink));
            let (per, dper) = (sk.hatch * px, sk.dense_hatch * px);
            fr.px = [(sk.boil * px) as f32, if sk.strokes == 1 { 1.0 } else { 0.72 }, 0.0, (0.5 * px) as f32];
            fr.hatch = [(per * std::f64::consts::SQRT_2) as f32, per as f32, sk.grain as f32, dper as f32];
            fr.dense = [(0.5 * px.max(0.35 * dper)) as f32, 0.0, 0.0, 0.0];
            fr.paper = [paper[0], paper[1], paper[2], 0.0];
            fr.pen = [pen[0] - paper[0], pen[1] - paper[1], pen[2] - paper[2], 0.0];
        }
        if let Some(f) = fill {
            (fr.bg, fr.line, fr.inner) = (rgba(f.background), rgba(f.line), rgba(f.inner));
        }
        gpu.queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&fr));
        let handed = self.hand_out(device, &mut enc, writer);
        if let Some(t) = times.as_mut() {
            t.resolve(&mut enc);
        }
        let index = gpu.queue.submit(Some(enc.finish()));
        if let Some(t) = times.as_mut() {
            t.collect(gpu)?;
        }
        self.times = times;
        if let (Some(f), Some(_)) = (self.fields.as_mut(), pencil) {
            f.grained = true;
        }
        counts.time("sketch", t);
        Ok((index, handed))
    }
}
