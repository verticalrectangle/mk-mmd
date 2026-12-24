//! A sheet drawn on the GPU (sheet.rs says what one is; shaders/sheet.wgsl draws it): a drawing's passes are handed to
//! the pencil's kit (sketch_gpu.rs), whose masks its coats are laid by, a look's other passes to this one, and one
//! submission makes the frame.

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};

use crate::cutout::{Palette, Passes, Round, pyround};
use crate::cutout_gpu::{buffer, map_read_from, upload};
use crate::gpu::Gpu;
use crate::looks::PassData;
use crate::looks_gpu::LookCounts;
use crate::nprng::{PCG_MULT, Rng};
use crate::sheet::{self, Coat, Drawing, Finish, Form, On, Paint, Pass, WANDER_CELL, Weights};
use crate::sketch::{self, Widths, words};
use crate::sketch_gpu::{Op, SketchKit, dispatch};

const WGSL: &str = concat!(include_str!("shaders/sketch.wgsl"), include_str!("shaders/sheet.wgsl"));
const BINDINGS: u32 = 17;
const WRITTEN: std::ops::Range<u32> = 10..17;
const NONE: u32 = u32::MAX;

// sheet.wgsl's planes past the pencil's
const WORN: u32 = 17;
const REACH: u32 = 18;
const OWN: u32 = 19;

/// Draws a thread of `roll` makes, and jumps of so many in the first table.
const STRIDE: u32 = 16;
const NEAR_JUMPS: u32 = 256;

/// Passes at the frame's size: `Pass` as numbered, then the screen's type knocked out of the figure.
const PASSES: usize = 5;
const SCREEN: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct SheetGpu {
    count: [u32; 4],
    page: [f32; 4],
    far: [u32; 4],
    reach: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct CoatGpu {
    what: [u32; 4],
    how: [u32; 4],
    line: [u32; 4],
    num: [f32; 4],
    rgb: [f32; 4],
    off: [f32; 4],
    from: [f32; 4],
    to: [f32; 4],
    wax: [f32; 4],
    drift: [f32; 4],
    edge: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct RollGpu {
    state: [u32; 4],
    inc: [u32; 4],
    cells: [u32; 4],
    at: [u32; 4],
    lean: [f32; 4],
}

struct Pipes {
    bound: wgpu::ComputePipeline,
    bound_parts: wgpu::ComputePipeline,
    settle_boxes: wgpu::ComputePipeline,
    settle_fields: wgpu::ComputePipeline,
    roll: wgpu::ComputePipeline,
    trace: wgpu::ComputePipeline,
    near: wgpu::ComputePipeline,
    lay: wgpu::ComputePipeline,
}

/// The tables of the cells its fields bend at, for one size of passes.
struct Cells {
    key: (usize, usize, Vec<u64>),
    spans: wgpu::Buffer,
    ramps: wgpu::Buffer,
}

pub struct SheetKit {
    bgl: wgpu::BindGroupLayout,
    pipes: Pipes,
    sheet: wgpu::Buffer,
    pics: wgpu::Buffer,
    marks: wgpu::Buffer,
    nearest: wgpu::Buffer,
    values: wgpu::Buffer,
    jumps: (u32, wgpu::Buffer),
    cells: Option<Cells>,
    tooth: Option<((usize, usize, u64), wgpu::Buffer)>,
    /// GPU timestamps of its parts with MKR_LOOK_TIMES=1.
    pub(crate) times: Option<crate::looks_gpu::LookTimes>,
    /// The job begun last: the frame's size, the passes handed over (a bit each).
    fw: usize,
    fh: usize,
    given: u32,
}

/// What a drawing's coats are laid from.
struct Laid {
    coats: Vec<CoatGpu>,
    rolls: Vec<RollGpu>,
    /// Per `roll` dispatch: its first roll, how many, the most values one of them makes.
    turns: Vec<(u32, u32, u32)>,
    values: u32,
    /// The kinds of cell, px of the passes: the wander's first.
    cells: Vec<f64>,
    /// Line coats, the farthest a wax spreads (px), whether one is hatched.
    lines: u32,
    blur: u32,
    hatch: f64,
}

fn rgb(c: [f64; 3], w: f64) -> [f32; 4] {
    [c[0] as f32, c[1] as f32, c[2] as f32, w as f32]
}

/// Grow `buf` to hold `size` bytes.
fn grow(device: &wgpu::Device, buf: &mut wgpu::Buffer, label: &str, size: u64) {
    if buf.size() < size {
        *buf = buffer(device, label, size, wgpu::BufferUsages::empty());
    }
}

/// The generator's (multiplier, sum) of n steps, for n = 0, `by`, 2 `by` ..: `count` of them.
fn steps(by: u32, count: u32) -> Vec<[u32; 4]> {
    let after = |(a, g): (u128, u128), (b, h): (u128, u128)| (a.wrapping_mul(b), g.wrapping_mul(b).wrapping_add(h));
    let one = (0..by).fold((1, 0), |s, _| after(s, (PCG_MULT, 1)));
    let mut at = (1u128, 0u128);
    (0..count)
        .flat_map(|_| {
            let v = at;
            at = after(at, one);
            [words(v.0), words(v.1)]
        })
        .collect()
}

impl Laid {
    /// The drawing's coats at `px` pixels a px at 1080, `parts` its parts' line groups.
    fn of(coats: &[Coat], d: &Drawing, parts: &[i64], w: usize, h: usize, px: f64) -> Result<Laid> {
        let width = d.lines.outline.max(d.lines.inner) * px;
        let mut out = Laid { coats: Vec::new(), rolls: Vec::new(), turns: Vec::new(), values: 0, cells: vec![WANDER_CELL * px],
                             lines: 0, blur: 0, hatch: 0.0 };
        for c in coats {
            let mut g = CoatGpu::default();
            g.num = [c.share as f32, 1.0, 0.0, (d.boil * px) as f32];
            (g.how[0], g.rgb) = match c.paint {
                Paint::Tones => (0, [0.0; 4]),
                Paint::Inks => (1, [0.0; 4]),
                Paint::Rgb(v) => (3, rgb(v, 0.0)),
                p => bail!("a drawing is not painted {p:?}"),
            };
            let mut kinds = [NONE; 4];
            if let Some(x) = &c.wax {
                g.wax = [x.pressure as f32, x.tooth as f32, x.soft as f32, 0.0];
                g.drift = [x.drift[0] as f32, x.drift[1] as f32, x.body[0] as f32, x.body[1] as f32];
                match x.form {
                    Form::Ridge { blur, gain, rough, cell, edge } => {
                        g.how[3] = 1;
                        g.line[1] = pyround((blur * width).max(1.0)) as u32;
                        g.edge = [edge[0] as f32, edge[1] as f32, gain as f32, rough as f32];
                        kinds = [0, 0, out.kind(cell * px), out.kind(x.drift_cell * px)];
                    }
                    Form::Strokes { pitch, edge, wander, cell, .. } => {
                        g.how[3] = 2;
                        g.wax[3] = (pitch * px).max(1.0) as f32;
                        g.edge = [edge[0] as f32, edge[1] as f32, wander as f32, 0.0];
                        kinds = [out.kind(cell * px), out.kind(x.drift_cell * px), NONE, NONE];
                    }
                }
            }
            g.what = [0, out.rolls.len() as u32, 0, NONE];
            match c.on {
                On::Surfaces => {
                    if let Some(Form::Strokes { lean, .. }) = c.wax.as_ref().map(|x| x.form) {
                        let first = out.rolls.len();
                        for (i, &group) in parts.iter().enumerate() {
                            let mut rng = Rng::new(&[d.seed, group as u64, d.step, 3]);
                            let turn = (lean[0] + lean[1] * rng.next_double()).to_radians();
                            out.roll(&rng, kinds, 1 + i as u32, [turn.cos() as f32, turn.sin() as f32, 0.0, 0.0], w, h);
                        }
                        out.turn(first, w, h);
                    }
                }
                On::Lines { stroke, hatch } => {
                    if c.wax.is_none() {
                        kinds = [0, 0, NONE, NONE];
                    }
                    g.what[0] = 1;
                    (g.line[0], g.line[2]) = (out.lines, (stroke % 2) as u32);
                    if hatch > 0.0 {
                        g.rgb[3] = (hatch * px * std::f64::consts::SQRT_2) as f32;
                    }
                    let first = out.rolls.len();
                    out.roll(&Rng::new(&[d.seed, stroke, d.step]), kinds, 0, [0.0; 4], w, h);
                    out.turn(first, w, h);
                    out.lines += 1;
                    out.blur = out.blur.max(2 * g.line[1]);
                    out.hatch = out.hatch.max(hatch);
                }
                on => bail!("{on:?} is not laid on a drawing"),
            }
            out.coats.push(g);
        }
        Ok(out)
    }

    fn kind(&mut self, cell: f64) -> u32 {
        // the wander's own cell is worked out in float64 (kind 0), a field of the same cell is not
        match self.cells.iter().skip(1).position(|c| *c == cell) {
            Some(i) => 1 + i as u32,
            None => {
                self.cells.push(cell);
                self.cells.len() as u32 - 1
            }
        }
    }

    /// The values a roll makes on a box as large as the passes.
    fn most(&self, kinds: [u32; 4], w: usize, h: usize) -> u32 {
        let along = |n: usize, cell: f64| (n as f64 / cell.max(1.0)) as u32 + 2;
        kinds.iter().filter(|k| **k != NONE).map(|&k| self.cells[k as usize]).map(|c| along(w, c) * along(h, c)).sum()
    }

    fn roll(&mut self, rng: &Rng, cells: [u32; 4], on: u32, lean: [f32; 4], w: usize, h: usize) {
        let (state, inc) = rng.pcg();
        self.rolls.push(RollGpu { state: words(state), inc: words(inc), cells, at: [self.values, on, 0, 0], lean });
        self.values += self.most(cells, w, h);
    }

    /// The rolls since `first`, alike, drawn by one dispatch.
    fn turn(&mut self, first: usize, w: usize, h: usize) {
        if let Some(r) = self.rolls.get(first) {
            self.turns.push((first as u32, (self.rolls.len() - first) as u32, self.most(r.cells, w, h)));
        }
    }
}

/// A coat laid on the frame, `w` pixels wide.
fn on_frame(c: &Coat, w: usize) -> Result<CoatGpu> {
    let mut g = CoatGpu { how: [0, u32::from(c.gap), u32::from(c.figure), 0], ..Default::default() };
    match c.paint {
        Paint::Own => g.how[0] = 2,
        Paint::Rgb(v) => (g.how[0], g.rgb) = (3, rgb(v, 0.0)),
        Paint::Reversed { on, off } => (g.how[0], g.rgb, g.off) = (4, rgb(on, 0.0), rgb(off, 0.0)),
        p => bail!("a frame is not painted {p:?}"),
    }
    match c.on {
        On::Pass { pass, channel, less, full } => {
            if channel.max(less.unwrap_or(0)) > 3 {
                bail!("a pass has four channels");
            }
            g.what = [2, pass as u32, channel, less.unwrap_or(NONE)];
            g.num = [c.share as f32, full as f32, 0.0, 0.0];
        }
        On::Key { pass, from, to, floor, grow, full } => {
            let (a, b) = (rgb(from, 0.0), rgb(to, 0.0));
            let square: f32 = (0..3).map(|k| (b[k] - a[k]) * (b[k] - a[k])).sum();
            if square <= 1e-6 {
                bail!("a key's two colours are one");
            }
            g.what = [3, pass as u32, 0, NONE];
            g.num = [c.share as f32, full as f32, floor as f32, 0.0];
            g.line[0] = pyround(grow * w as f64 / 1080.0) as u32;
            (g.from, g.to) = ([a[0], a[1], a[2], square], b);
        }
        on => bail!("{on:?} is not laid on a frame"),
    }
    Ok(g)
}

impl SheetKit {
    pub fn new(gpu: &Gpu, sk: &SketchKit) -> SheetKit {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sheet"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..BINDINGS)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 { wgpu::BufferBindingType::Uniform }
                        else { wgpu::BufferBindingType::Storage { read_only: !WRITTEN.contains(&binding) } },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("sheet"), entries: &entries });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sheet"),
            bind_group_layouts: &[Some(sk.layout()), Some(&bgl)],
            immediate_size: std::mem::size_of::<Op>() as u32,
        });
        let p = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: gpu.cache.as_ref(),
            })
        };
        let pipes = Pipes { bound: p("bound"), bound_parts: p("bound_parts"), settle_boxes: p("settle_boxes"),
                            settle_fields: p("settle_fields"), roll: p("roll"), trace: p("trace"), near: p("near"), lay: p("lay") };
        let sheet = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sheet"),
            size: std::mem::size_of::<SheetGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let small = |label| buffer(device, label, 16, wgpu::BufferUsages::empty());
        SheetKit { bgl, pipes, sheet, pics: small("sheet passes"), marks: small("sheet marks"), nearest: small("sheet nearest"),
                   values: small("sheet values"), jumps: (0, small("sheet jumps")), cells: None, tooth: None,
                   times: crate::looks_gpu::LookTimes::new(gpu), fw: 0, fh: 0, given: 0 }
    }

    /// The GPU milliseconds of its parts so far, summed, with MKR_LOOK_TIMES=1.
    pub fn gpu_ms(&self) -> std::collections::BTreeMap<String, f64> {
        self.times.as_ref().map(|t| t.ms.clone()).unwrap_or_default()
    }

    /// Take a job of a `fw` x `fh` frame, with a drawing's passes (`sk` takes them: `hand_ids`, `hand_pixels`) or not.
    pub fn begin(&mut self, gpu: &Gpu, sk: &mut SketchKit, fw: usize, fh: usize, drawing: bool) {
        match drawing {
            true => sk.begin(gpu, fw * crate::cutout::SCALE, fh * crate::cutout::SCALE, false),
            false => sk.begin_bare(gpu, fw, fh),
        }
        grow(&gpu.device, &mut self.pics, "sheet passes", (PASSES * fw * fh * 4) as u64);
        (self.fw, self.fh, self.given) = (fw, fh, 0);
    }

    /// The pixels of pass `slot` (a u32 each: its bytes, first channel lowest), recorded into `enc`.
    fn hand(&mut self, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, slot: usize) {
        let size = (self.fw * self.fh * 4) as u64;
        enc.copy_buffer_to_buffer(pixels, 0, &self.pics, slot as u64 * size, size);
        self.given |= 1 << slot;
    }

    pub fn hand_pass(&mut self, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, pass: Pass) {
        self.hand(enc, pixels, pass as usize);
    }

    /// The type on the screen that is knocked out of the figure: straight RGBA rows.
    pub fn load_screen(&mut self, gpu: &Gpu, rgba: &[u8]) {
        self.load_slot(gpu, rgba, SCREEN);
    }

    fn load_slot(&mut self, gpu: &Gpu, bytes: &[u8], slot: usize) {
        gpu.queue.write_buffer(&self.pics, (slot * self.fw * self.fh * 4) as u64, bytes);
        self.given |= 1 << slot;
    }

    /// A job's passes read back (a pass file: `mkr finish`).
    pub fn load(&mut self, gpu: &Gpu, sk: &mut SketchKit, passes: &[PassData]) -> Result<()> {
        let drawing = passes.iter().any(|p| p.name == "id");
        if drawing {
            let p = Passes::of(passes)?;
            self.begin(gpu, sk, p.w / crate::cutout::SCALE, p.h / crate::cutout::SCALE, true);
            sk.load(gpu, &Passes { typ: None, ..p });
        } else {
            let flat = passes.iter().find(|p| p.name == "flat").context("neither an id pass nor a flat one")?;
            self.begin(gpu, sk, flat.shape[1], flat.shape[0], false);
        }
        for p in passes {
            let slot = match p.name {
                "flat" => Pass::Flat as usize,
                "soft" => Pass::Soft as usize,
                "type" => Pass::Type as usize,
                "knock" => Pass::Knock as usize,
                "screen_knock" => SCREEN,
                _ => continue,
            };
            if p.shape[..2] != [self.fh, self.fw] {
                bail!("the {} pass is not the frame's size", p.name);
            }
            match p.shape[2] {
                4 => self.load_slot(gpu, &p.bytes, slot),
                _ => {
                    let wide: Vec<u8> = p.bytes.chunks_exact(2).flat_map(|c| [c[0], c[1], 0, 0]).collect();
                    self.load_slot(gpu, &wide, slot);
                }
            }
        }
        Ok(())
    }

    fn cells(&mut self, device: &wgpu::Device, cells: &[f64], w: usize, h: usize) {
        let key = (w, h, cells.iter().map(|c| c.to_bits()).collect::<Vec<_>>());
        if self.cells.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        let most = w.max(h);
        let spans: Vec<u32> = cells.iter().flat_map(|c| sheet::cells(most, *c)).collect();
        let weights = |k| if k == 0 { Weights::Double } else { Weights::Single };
        let ramps: Vec<[u32; 4]> = cells.iter().enumerate().flat_map(|(k, c)| sheet::ramp(most, *c, weights(k))).collect();
        self.cells = Some(Cells { key, spans: upload(device, "sheet spans", bytemuck::cast_slice(&spans)),
                                  ramps: upload(device, "sheet ramps", bytemuck::cast_slice(&ramps)) });
    }

    /// Draw the job begun last (`begin`, its passes handed over) as `fin` says, and read its frame back: (width,
    /// height, RGBA rows).
    pub fn finish(&mut self, gpu: &Gpu, sk: &mut SketchKit, fin: &Finish, counts: &mut LookCounts) -> Result<(u32, u32, Vec<u8>)> {
        let (index, _) = self.draw(gpu, sk, fin, None, counts)?;
        let t = std::time::Instant::now();
        let out = map_read_from(gpu, sk.read(), 4 * (self.fw * self.fh) as u64, Some(index))?;
        counts.time("sheet_out", t);
        Ok((self.fw as u32, self.fh as u32, out))
    }

    /// The job begun last drawn as `fin` says, submitted: its frame in the readback buffer, or handed to a `writer`
    /// whose pictures are taken on the GPU.
    pub fn draw(&mut self, gpu: &Gpu, sk: &mut SketchKit, fin: &Finish, writer: Option<&crate::output::Writer>,
                counts: &mut LookCounts) -> Result<(wgpu::SubmissionIndex, Option<crate::output::Handed>)> {
        let t = std::time::Instant::now();
        fin.check()?;
        let device = &gpu.device;
        let (w, h) = sk.size();
        let px = sketch::px_of(w, h);
        let of_drawing = fin.coats.iter().take_while(|c| c.on.drawn()).count();
        let drawing = fin.drawing.as_ref().filter(|_| of_drawing > 0);
        let mut parts: Vec<i64> = drawing.map_or(Vec::new(), |d| d.ids.iter().skip(1).map(|i| i[0]).collect());
        parts.sort_unstable();
        parts.dedup();
        let laid = drawing.map(|d| Laid::of(&fin.coats[..of_drawing], d, &parts, w, h, px)).transpose()?;
        let mut coats = laid.as_ref().map_or(Vec::new(), |l| l.coats.clone());
        for c in &fin.coats[of_drawing..] {
            coats.push(on_frame(c, self.fw)?);
        }
        let count = coats.len() as u32;
        if coats.is_empty() {
            coats.push(CoatGpu::default());
        }
        let mut glows: Vec<[f32; 8]> = fin.glows.iter()
            .map(|g| [g.color[0], g.color[1], g.color[2], g.share, g.at[0], g.at[1], g.size[0], g.size[1]].map(|v| v as f32)).collect();
        // the shader has no word for a list of none
        glows.resize(glows.len().max(1), [0.0; 8]);
        let part = |group: i64| parts.binary_search(&group).unwrap_or(0) as u32;
        let ids: Vec<[u32; 2]> = drawing.map_or(vec![[0, 0]], |d| {
            let ink = |i: usize| if i == 0 { 0 } else { d.ink_of.get(i).copied().unwrap_or(0) };
            d.ids.iter().enumerate().map(|(i, g)| [part(g[0]), ink(i)]).collect()
        });
        if let Some(d) = drawing {
            if d.inks.is_empty() || ids.iter().any(|i| i[1] as usize >= d.inks.len()) {
                bail!("the drawing has {} inks, and a surface names another", d.inks.len());
            }
        }
        let inks: Vec<[f32; 4]> = drawing.map_or(vec![[0.0; 4]], |d| d.inks.iter().map(|c| rgb(*c, 0.0)).collect());
        let owned = inks.len() > 1;
        let boxes = 1 + parts.len();
        let palette = match drawing {
            Some(d) => Palette::of(&d.ids, &d.tones, sk.step_tables())?,
            None => Palette::of(&[], &[], sk.step_tables())?,
        };
        let mut record = SheetGpu { count: [count, of_drawing as u32, w.max(h) as u32, self.given], page: rgb(fin.page, 0.0),
                                    far: [0, 2, 0, fin.glows.len() as u32], reach: [0; 4] };
        let bare = |label| upload(device, label, &[]);
        let (mut spread, mut asked) = (0, 0);
        if let (Some(d), Some(l)) = (drawing, &laid) {
            let width = d.lines.outline.max(d.lines.inner) * px;
            record.far[0] = (width + 3.0 * d.boil * px + 2.0 * l.hatch * px).ceil() as u32 + 4;
            record.far[2] = (0.6 * width + d.boil * px + 1.0).ceil() as u32;
            let boil = (d.boil * px).ceil() as u32 + 1;
            spread = boil + l.blur;
            asked = record.far[2] + boil;
            self.cells(device, &l.cells, w, h);
            grow(device, &mut self.values, "sheet values", 4 * u64::from(l.values));
            grow(device, &mut self.marks, "sheet marks", 4 * (l.lines as usize * w.div_ceil(32) * h) as u64);
            let turns = l.turns.iter().map(|t| t.2).max().unwrap_or(0).div_ceil(STRIDE * NEAR_JUMPS) + 1;
            if self.jumps.0 < turns {
                let mut table = steps(STRIDE, NEAR_JUMPS);
                table.extend(steps(STRIDE * NEAR_JUMPS, turns));
                self.jumps = (turns, upload(device, "sheet jumps", bytemuck::cast_slice(&table)));
            }
            if fin.coats.iter().any(|c| c.wax.is_some()) && self.tooth.as_ref().is_none_or(|t| t.0 != (w, h, d.seed)) {
                self.tooth = Some(((w, h, d.seed), upload(device, "sheet tooth", bytemuck::cast_slice(&sheet::tooth(w, h, px, d.seed)))));
            }
            if owned {
                grow(device, &mut self.nearest, "sheet nearest", 4 * (w * h) as u64);
            }
        }
        let rolls = laid.as_ref().map_or(&[][..], |l| &l.rolls);
        let no_roll = [RollGpu::default()];
        let none = bare("sheet none");
        let (coatb, glowb) = (upload(device, "sheet coats", bytemuck::cast_slice(&coats)), upload(device, "sheet glows", bytemuck::cast_slice(&glows)));
        let (partb, inkb) = (upload(device, "sheet parts", bytemuck::cast_slice(&ids)), upload(device, "sheet inks", bytemuck::cast_slice(&inks)));
        let rollb = upload(device, "sheet rolls", bytemuck::cast_slice(if rolls.is_empty() { &no_roll } else { rolls }));
        let found: Vec<[u32; 4]> = vec![[NONE, NONE, 0, 0]; boxes];
        let foundb = upload(device, "sheet boxes found", bytemuck::cast_slice(&found));
        let boxb = buffer(device, "sheet boxes", 16 * boxes as u64, wgpu::BufferUsages::empty());
        let fieldb = buffer(device, "sheet fields", 64 * rolls.len().max(1) as u64, wgpu::BufferUsages::empty());
        let (spans, ramps) = self.cells.as_ref().map_or((&none, &none), |c| (&c.spans, &c.ramps));
        let bufs: [&wgpu::Buffer; BINDINGS as usize] =
            [&self.sheet, &coatb, &glowb, &partb, &inkb, &rollb, &self.jumps.1, spans, ramps, self.tooth.as_ref().map_or(&none, |t| &t.1),
             &foundb, &boxb, &fieldb, &self.values, &self.marks, &self.nearest, &self.pics];
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry { binding: i as u32, resource: buf.as_entire_binding() }).collect();
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sheet"), layout: &self.bgl, entries: &entries });
        let main = sk.group_of(device, &palette);
        let mut times = self.times.take();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sheet") });
        if let (Some(d), Some(l)) = (drawing, &laid) {
            let lit = l.hatch > 0.0 || d.tones.iter().any(|t| t.kind == "lit");
            if let Some(t) = times.as_mut() {
                t.mark(&mut enc, "sheet.masks");
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sheet masks"), timestamp_writes: None });
                pass.set_bind_group(0, &main, &[]);
                sk.masks(&mut pass, &Widths::of(&d.lines, w, h), lit);
                pass.set_bind_group(1, &bg, &[]);
                let (x, y) = ((w as u32).div_ceil(32 * 8), (h as u32).div_ceil(8));
                dispatch(&mut pass, &self.pipes.bound, &Op { a: [u32::from(l.hatch > 0.0), 0, 0, 0], ..Default::default() }, x, y);
                let square = |square| Round { square, steps: 0 };
                sk.dilate(&mut pass, [WORN, REACH], [false; 2], square(spread));
                if owned {
                    sk.dilate(&mut pass, [REACH, OWN], [false; 2], square(asked));
                }
            }
            if let Some(t) = times.as_mut() {
                t.mark(&mut enc, "sheet.fields");
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sheet fields"), timestamp_writes: None });
                pass.set_bind_group(0, &main, &[]);
                pass.set_bind_group(1, &bg, &[]);
                let some = |n: usize| Op { a: [n as u32, 0, 0, 0], ..Default::default() };
                let (x, y) = ((w as u32).div_ceil(8), (h as u32).div_ceil(8));
                if rolls.iter().any(|r| r.at[1] > 0) {
                    dispatch(&mut pass, &self.pipes.bound_parts, &Op::default(), x, y);
                }
                dispatch(&mut pass, &self.pipes.settle_boxes, &some(boxes), (boxes as u32).div_ceil(64), 1);
                dispatch(&mut pass, &self.pipes.settle_fields, &some(rolls.len()), (rolls.len() as u32).div_ceil(64), 1);
                for &(first, count, most) in &l.turns {
                    dispatch(&mut pass, &self.pipes.roll, &some(first as usize), most.div_ceil(STRIDE * 64), count);
                }
            }
            if let Some(t) = times.as_mut() {
                t.mark(&mut enc, "sheet.lines");
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sheet lines"), timestamp_writes: None });
                pass.set_bind_group(0, &main, &[]);
                pass.set_bind_group(1, &bg, &[]);
                for k in (0..of_drawing).filter(|k| coats[*k].what[0] == 1) {
                    dispatch(&mut pass, &self.pipes.trace, &Op { a: [k as u32, 0, 0, 0], ..Default::default() },
                             (w as u32).div_ceil(32), (h as u32).div_ceil(8));
                }
                if owned {
                    dispatch(&mut pass, &self.pipes.near, &Op::default(), (w as u32).div_ceil(8), (h as u32).div_ceil(8));
                }
            }
        }
        if let Some(t) = times.as_mut() {
            t.mark(&mut enc, "sheet.frame");
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sheet frame"), timestamp_writes: None });
            pass.set_bind_group(0, &main, &[]);
            pass.set_bind_group(1, &bg, &[]);
            dispatch(&mut pass, &self.pipes.lay, &Op::default(), (self.fw as u32).div_ceil(16), (self.fh as u32).div_ceil(16));
        }
        gpu.queue.write_buffer(&self.sheet, 0, bytemuck::bytes_of(&record));
        sk.write_frame(gpu, drawing.map_or(256, |d| d.shade_level), palette.ids.len());
        let handed = sk.hand_out(device, &mut enc, writer);
        if let Some(t) = times.as_mut() {
            t.resolve(&mut enc);
        }
        let index = gpu.queue.submit(Some(enc.finish()));
        if let Some(t) = times.as_mut() {
            t.collect(gpu)?;
        }
        self.times = times;
        counts.time("sheet", t);
        Ok((index, handed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread's jump lands where so many single steps do.
    #[test]
    fn jumps_are_the_generators_steps() {
        let start = Rng::new(&[1, 2, 3]);
        let (mut s, inc) = start.pcg();
        for _ in 0..3 * 16 {
            s = s.wrapping_mul(PCG_MULT).wrapping_add(inc);
        }
        let table = steps(16, 4);
        let whole = |w: [u32; 4]| w.iter().rev().fold(0u128, |v, x| v << 32 | u128::from(*x));
        let (a, g) = (whole(table[6]), whole(table[7]));
        assert_eq!(start.pcg().0.wrapping_mul(a).wrapping_add(inc.wrapping_mul(g)), s);
    }
}
