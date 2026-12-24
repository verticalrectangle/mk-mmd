//! One output's frames on the GPU: the picture (the cut's frame or a worker's), the frame effects still to draw, the
//! screen type, the keep mask, the grade, the bytes the encoder takes and the darkest luma (postframes,
//! post, screentype as the Python side runs them).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::fx::page::Print;
use crate::fx::{self, Ctx, Decoded, Drawn, Effect, Input, Resources, STAMPS};
use crate::gpu::{Gpu, tiles};
use crate::job::{Grade, Job, Setup};
use crate::pngio::{self, Kind};

const UNPACK: &str = include_str!("shaders/unpack.wgsl");
const COMPOSITE: &str = include_str!("shaders/composite.wgsl");
const GRADE: &str = include_str!("shaders/grade.wgsl");
const QUANTIZE: &str = include_str!("shaders/quantize.wgsl");
const NV12: &str = include_str!("shaders/nv12.wgsl");

/// Where a frame's picture comes from, read on the CPU.
pub enum Picture {
    /// Packed RGBA8, one word per pixel (pngio::read), staged for the GPU by the thread that read it (`staged`).
    Packed(wgpu::Buffer),
    /// A worker's float RGB picture, w * h * 3 float32 little endian.
    Raw(Vec<u8>),
    /// A frame Python finished (Job::finished): the w * h * 3 bytes the encoder takes, handed on as they are (as NV12
    /// made on the GPU with Setup::yuv: Engine::submit_finished).
    Finished(Vec<u8>),
}

/// A job's files, read (on any thread) before the GPU works on it: the frame, its screen layer, its negative layer and
/// its keep mask staged for the GPU there (the frame's submit only copies them), what its ops read decoded, and those
/// of the ops' inputs already uploaded there (fx::stage; the submit only binds them).
pub struct Inputs {
    pub picture: Picture,
    pub layer: Option<wgpu::Buffer>,
    pub negative: Option<wgpu::Buffer>,
    pub keep: Option<wgpu::Buffer>,
    /// Each op's inputs (fx::Effect::inputs), in the ops' order.
    pub files: Vec<Vec<Arc<Decoded>>>,
    pub staged: HashMap<fx::Input, wgpu::Buffer>,
}

/// `words` in a buffer the GPU copies from, written by the calling thread (a reader's: not the thread that submits).
fn staged(device: &wgpu::Device, words: &[u32]) -> Result<wgpu::Buffer> {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staged"),
        size: (words.len() as u64 * 4).max(4),
        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    buf.slice(..).get_mapped_range_mut().context("staging a frame's file")?.copy_from_slice(bytemuck::cast_slice(words));
    buf.unmap();
    Ok(buf)
}

/// A finished frame: the encoder's bytes (rgb24, or NV12 with Setup::yuv) and the darkest luma of the graded picture.
pub struct Frame {
    pub k: u32,
    pub darkest: f32,
    pub rgb: Vec<u8>,
}

/// A frame handed to the GPU (Engine::submit), its bytes still to be taken back (Engine::finish).
pub struct Pending {
    k: u32,
    slot: usize,
    bytes: u64,
    index: wgpu::SubmissionIndex,
    done: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    /// MKR_POST_PROFILE: what each GPU timestamp of the frame closes (Stamps).
    marks: Vec<String>,
}

/// Frames in flight at most: submitted, or being taken back (one readback buffer each). Enough that the frames' writer
/// (the encoder's pipe) and the GPU's pace never hold the submitting thread up on their own.
pub const SLOTS: usize = 6;

/// MKR_POST_PROFILE's GPU timestamps: per readback slot a query set, its resolve and read buffers.
struct Stamps {
    sets: [wgpu::QuerySet; SLOTS],
    resolve: [wgpu::Buffer; SLOTS],
    read: [wgpu::Buffer; SLOTS],
    period_ms: f64,
}

impl Stamps {
    fn new(gpu: &Gpu) -> Option<Stamps> {
        if std::env::var_os("MKR_POST_PROFILE").is_none() || !gpu.timestamps {
            return None;
        }
        let buf = |usage| gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("profile stamps"), size: STAMPS as u64 * 8, usage, mapped_at_creation: false,
        });
        Some(Stamps {
            sets: [0; SLOTS].map(|_| gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("profile"), ty: wgpu::QueryType::Timestamp, count: STAMPS,
            })),
            resolve: [0; SLOTS].map(|_| buf(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC)),
            read: [0; SLOTS].map(|_| buf(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)),
            period_ms: gpu.queue.get_timestamp_period() as f64 / 1e6,
        })
    }
}

/// Where a frame's input layers come from: the picture its ops start from, its screen layer, its negative layer and its
/// keep mask (staged for the GPU), and what its ops read (fx::Effect::inputs: figure layers, plates, the cut's frames
/// before, clip frames). `Files` reads the files a job names (today's mk post: PNGs); mk-film's shelf hands over what
/// the renderer drew on the same device (Gpu::from_device), with no file between.
pub trait Layers: Send + Sync {
    /// Wait until what `job` reads is there (asked job after job, in their order, on a thread that does nothing else:
    /// the reading itself, shared out over a pool, must never wait for a picture still to be drawn).
    fn wait(&self, _job: &Job) -> Result<()> {
        Ok(())
    }

    /// The inputs of `job` for a `w` x `h` output, staged on `device` (called on a reader thread, ahead of the GPU).
    fn inputs(&self, job: &Job, w: u32, h: u32, device: &wgpu::Device) -> Result<Inputs> {
        read(job, w, h, device, self)
    }

    /// The `w` x `h` picture of file `path`, read as `kind`, when it is held on the GPU rather than on disk (waited for
    /// when it is still to be drawn): a Decoded::Held, or a Decoded::Sized for Kind::Own.
    fn held(&self, _path: &str, _kind: Kind, _w: u32, _h: u32) -> Result<Option<Decoded>> {
        Ok(None)
    }
}

/// The files a job names, read on the calling thread: the frame (or the worker's picture, then removed), its screen
/// layer and keep mask (staged for the GPU on `device`), and what its ops read (in parallel, through fx::read's cache);
/// or the bytes of a frame Python finished (then removed).
pub struct Files;

impl Layers for Files {}

/// The inputs of `job`: the pictures `layers` holds on the GPU, the rest from the files the job names.
pub fn read<L: Layers + ?Sized>(job: &Job, w: u32, h: u32, device: &wgpu::Device, layers: &L) -> Result<Inputs> {
    if let Some(f) = &job.finished {
        let bytes = std::fs::read(&f.path).with_context(|| format!("{}: cannot read", f.path))?;
        std::fs::remove_file(&f.path).ok();
        if bytes.len() != (w * h * 3) as usize {
            bail!("{}: {} bytes, not a {w}x{h} rgb24 frame", f.path, bytes.len());
        }
        return Ok(Inputs { picture: Picture::Finished(bytes), layer: None, negative: None, keep: None,
                           files: Vec::new(), staged: HashMap::new() });
    }
    let packed = |p: &String, kind: Kind| -> Result<wgpu::Buffer> {
        match layers.held(p, kind, w, h)? {
            Some(Decoded::Held(words, _)) => Ok(words),
            Some(_) => bail!("{p}: held otherwise than as a picture"),
            None => staged(device, &pngio::read(Path::new(p), w, h, kind)?),
        }
    };
    let picture = match (&job.png, &job.raw) {
        (Some(p), None) => Picture::Packed(packed(p, Kind::Picture)?),
        (None, Some(r)) => {
            let bytes = std::fs::read(r).with_context(|| format!("{r}: cannot read"))?;
            std::fs::remove_file(r).ok();
            if bytes.len() != (w * h * 12) as usize {
                bail!("{r}: {} bytes, not a {w}x{h} float RGB picture", bytes.len());
            }
            Picture::Raw(bytes)
        }
        _ => bail!("frame {}: one of png and raw", job.k),
    };
    let layer = job.layer.as_ref().map(|p| packed(p, Kind::Layer)).transpose()?;
    let negative = job.negative.as_ref().map(|p| packed(p, Kind::Layer)).transpose()?;
    let keep = job.keep.as_ref().map(|p| packed(p, Kind::Mask)).transpose()?;
    let one = |i: &fx::Input| -> Result<Arc<Decoded>> {
        if let fx::Input::Png(p, kind) = i
            && let Some(got) = layers.held(p, *kind, w, h)? {
                return Ok(Arc::new(got));
            }
        fx::read(i, w, h)
    };
    let files = job.ops.par_iter()
        .map(|op| op.effect().inputs().par_iter().map(one).collect::<Result<Vec<_>>>())
        .collect::<Result<Vec<_>>>()?;
    let staged = fx::stage(device, job.ops.iter().zip(&files)
        .flat_map(|(op, got)| op.effect().inputs().into_iter().zip(got.iter().cloned()))
        .collect());
    Ok(Inputs { picture, layer, negative, keep, files, staged })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    w: u32,
    h: u32,
    a: u32,
    b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GradeParams {
    w: u32,
    h: u32,
    keep: u32,
    split: u32,
    floor: u32,
    grain_offset: u32,
    pad0: u32,
    pad1: u32,
    sat: f32,
    keep_delta: f32,
    pivot: f32,
    contrast: f32,
    amount: f32,
    yf: f32,
    lim: f32,
    lim_yf: f32,
    grain_amount: f32,
    lo: f32,
    pad2: f32,
    pad3: f32,
    shadows: [f32; 4],
    highlights: [f32; 4],
    floor_rgb: [f32; 4],
}

struct Kernels {
    unpack_picture: wgpu::ComputePipeline,
    unpack_mask: wgpu::ComputePipeline,
    unpack_alpha: wgpu::ComputePipeline,
    expand: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    negate: wgpu::ComputePipeline,
    grade: wgpu::ComputePipeline,
    quantize: wgpu::ComputePipeline,
    nv12: wgpu::ComputePipeline,
}

pub struct Engine {
    pub gpu: Gpu,
    setup: Setup,
    w: u32,
    h: u32,
    k: Kernels,
    lut: wgpu::Buffer,
    /// The grade's vignette and grain, then each span's.
    looks: Vec<[wgpu::Buffer; 2]>,
    packed: [wgpu::Buffer; 4],
    raw: wgpu::Buffer,
    img: [wgpu::Buffer; 2],
    layer: wgpu::Buffer,
    mask: wgpu::Buffer,
    /// The negative layer's coverage, one float a pixel.
    neg: wgpu::Buffer,
    rgb: wgpu::Buffer,
    /// The encoder's NV12 bytes (Setup::yuv), made from `rgb`.
    yuv: Option<wgpu::Buffer>,
    darkest: wgpu::Buffer,
    /// Where frames' bytes are read back from, round in turn: the GPU works on the frames after one while its bytes are
    /// taken back and written out (serve's writer thread).
    readback: [wgpu::Buffer; SLOTS],
    slot: std::sync::atomic::AtomicUsize,
    res: Resources,
    stamps: Option<Stamps>,
}

fn floats(path: &str, count: usize) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).with_context(|| format!("{path}: cannot read"))?;
    if bytes.len() != count * 4 {
        bail!("{path}: {} bytes, not {count} floats", bytes.len());
    }
    Ok(bytes)
}

impl Engine {
    pub fn new(gpu: Gpu, setup: Setup) -> Result<Engine> {
        let [w, h] = setup.size;
        if w % 2 != 0 || h % 2 != 0 || w == 0 || h == 0 {
            bail!("size {w}x{h}: mk post encodes even sizes");
        }
        if setup.lut.len() != 256 {
            bail!("lut: {} entries, not 256", setup.lut.len());
        }
        if setup.lut.windows(2).any(|p| p[1] < p[0]) {
            bail!("lut: not rising (v / 255)");
        }
        if setup.screen != "graded" && setup.screen != "over" {
            bail!("screen {:?}: graded or over", setup.screen);
        }
        if setup.yuv && (w % 4 != 0 || setup.plain || setup.floats) {
            bail!("yuv: NV12 for an encoder, of a width that is a multiple of 4 ({w}x{h}), not with plain or floats");
        }
        let n = (w * h) as u64;
        let k = Kernels {
            unpack_picture: gpu.kernel("unpack", UNPACK, "unpack_picture"),
            unpack_mask: gpu.kernel("unpack", UNPACK, "unpack_mask"),
            unpack_alpha: gpu.kernel("unpack", UNPACK, "unpack_alpha"),
            expand: gpu.kernel("unpack", UNPACK, "expand"),
            composite: gpu.kernel("composite", COMPOSITE, "composite"),
            negate: gpu.kernel("composite", COMPOSITE, "negate"),
            grade: gpu.kernel("grade", GRADE, "grade"),
            quantize: gpu.kernel("quantize", QUANTIZE, "quantize"),
            nv12: gpu.kernel("nv12", NV12, "nv12"),
        };
        let lut = gpu.storage_init("lut", bytemuck::cast_slice(&setup.lut));
        let looks = std::iter::once((&setup.vignette, &setup.grain)).chain(setup.spans.iter().map(|l| (&l.vignette, &l.grain))).map(|(v, g)| {
            Ok([gpu.storage_init("vignette", &floats(v, n as usize)?), gpu.storage_init("grain", &floats(&g.file, n as usize * g.count as usize)?)])
        }).collect::<Result<_>>()?;
        let packed = [gpu.storage("frame", n * 4), gpu.storage("layer8", n * 4), gpu.storage("mask8", n * 4),
                      gpu.storage("negative8", n * 4)];
        let raw = gpu.storage("raw", n * 12);
        let img = [gpu.storage("img0", n * 16), gpu.storage("img1", n * 16)];
        let layer = gpu.storage("layer", n * 16);
        let mask = gpu.storage("mask", n * 4);
        let neg = gpu.storage("negative", n * 4);
        let rgb = gpu.storage("rgb", n * 3);
        let yuv = setup.yuv.then(|| gpu.storage("yuv", n * 3 / 2));
        let darkest = gpu.storage("darkest", 4);
        let out_bytes = if setup.floats { n * 16 } else if setup.yuv { n * 3 / 2 } else { n * 3 };
        let readback = [0; SLOTS].map(|_| gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_bytes + 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let stamps = Stamps::new(&gpu);
        Ok(Engine {
            gpu, setup, w, h, k, lut, looks, packed, raw, img, layer, mask, neg, rgb, yuv, darkest, readback,
            slot: std::sync::atomic::AtomicUsize::new(0), res: Resources::default(), stamps,
        })
    }

    /// Whether frames go out as NV12 (Setup::yuv), the frames Python finished too (submit_finished).
    pub fn yuv(&self) -> bool {
        self.yuv.is_some()
    }

    /// The encoder's bytes of a frame: rgb24 in `rgb`, made NV12 into `yuv` when frames go out so (one pass on the
    /// GPU); the buffer to read back and how many bytes of it.
    fn encoded<'a>(&'a self, enc: &mut mkr_card::Frame) -> (&'a wgpu::Buffer, u64) {
        let (w, h) = (self.w, self.h);
        match &self.yuv {
            Some(yuv) => {
                let blocks = w / 4 * (h / 2);
                let dims = self.gpu.uniform(bytemuck::bytes_of(&Dims { w, h, a: blocks, b: 0 }));
                self.gpu.pass(enc, &self.k.nv12, &[(0, &dims), (1, &self.rgb), (2, yuv)], (blocks.div_ceil(256), 1));
                (yuv, (w * h * 3 / 2) as u64)
            }
            None => (&self.rgb, (w * h * 3) as u64),
        }
    }

    /// A frame Python finished (`rgb`: its rgb24 bytes, `darkest` its graded picture's darkest luma) made NV12 on the
    /// GPU, to be taken back by `finish` in the order of the frames submitted (Setup::yuv only).
    pub fn submit_finished(&self, k: u32, darkest: f32, rgb: &[u8]) -> Result<Pending> {
        if self.yuv.is_none() {
            bail!("frame {k}: a finished frame goes out as it is without yuv");
        }
        if rgb.len() != (self.w * self.h * 3) as usize {
            bail!("frame {k}: {} bytes, not a {}x{} rgb24 frame", rgb.len(), self.w, self.h);
        }
        let gpu = &self.gpu;
        let slot = self.slot.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % SLOTS;
        gpu.queue.write_buffer(&self.rgb, 0, rgb);
        gpu.queue.write_buffer(&self.darkest, 0, bytemuck::bytes_of(&darkest.to_bits()));
        let mut enc = gpu.card.frame("finished");
        let (out, bytes) = self.encoded(&mut enc);
        let readback = &self.readback[slot];
        enc.copy_buffer_to_buffer(out, 0, readback, 0, bytes);
        enc.copy_buffer_to_buffer(&self.darkest, 0, readback, bytes, 4);
        let index = gpu.card.submit(enc);
        let (tx, done) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        Ok(Pending { k, slot, bytes, index, done, marks: Vec::new() })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }

    /// The frame of `job` finished from its `inputs`.
    pub fn run(&self, job: &Job, inputs: Inputs) -> Result<Frame> {
        let pending = self.submit(job, inputs)?;
        self.finish(pending)
    }

    /// The frame of `job` handed to the GPU, its bytes to be taken back by `finish` (frames finish in the order they
    /// were submitted; up to SLOTS - 1 may be pending while the next is submitted). A frame Python finished is not.
    pub fn submit(&self, job: &Job, inputs: Inputs) -> Result<Pending> {
        if matches!(inputs.picture, Picture::Finished(_)) {
            bail!("frame {}: finished by Python, nothing to draw", job.k);
        }
        let (w, h, gpu) = (self.w, self.h, &self.gpu);
        let groups = tiles(w, h);
        let dims = gpu.uniform(bytemuck::bytes_of(&Dims { w, h, a: 0, b: 0 }));
        let slot = self.slot.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % SLOTS;
        // MKR_POST_PROFILE: a GPU timestamp after each step, named by what it closes
        let mut marks: Vec<String> = Vec::new();
        let stamp = |enc: &mut mkr_card::Frame, marks: &mut Vec<String>, what: &str| {
            if let Some(s) = &self.stamps
                && (marks.len() as u32) < STAMPS {
                    enc.write_timestamp(&s.sets[slot], marks.len() as u32);
                    marks.push(what.to_string());
                }
        };
        mkr_card::drawing(format!("frame {}", job.k));
        let mut enc = gpu.card.frame("frame");
        stamp(&mut enc, &mut marks, "start");
        gpu.queue.write_buffer(&self.darkest, 0, bytemuck::bytes_of(&f32::MAX.to_bits()));
        match &inputs.picture {
            Picture::Packed(p) => {
                enc.copy_buffer_to_buffer(p, 0, &self.packed[0], 0, p.size());
                gpu.pass(&mut enc, &self.k.unpack_picture,
                         &[(0, &dims), (1, &self.packed[0]), (2, &self.lut), (3, &self.img[0])], groups);
            }
            Picture::Raw(r) => {
                gpu.queue.write_buffer(&self.raw, 0, r);
                gpu.pass(&mut enc, &self.k.expand, &[(0, &dims), (3, &self.img[0]), (5, &self.raw)], groups);
            }
            Picture::Finished(_) => unreachable!(),
        }
        stamp(&mut enc, &mut marks, "unpack");
        let mut cur = 0usize;
        for (op, files) in job.ops.iter().zip(&inputs.files) {
            let t0 = std::time::Instant::now();
            mkr_card::drawing(format!("{} on frame {}", op.effect().called(), job.k));
            let mut cx = Ctx {
                gpu, enc: &mut enc, w, h, src: &self.img[cur], dst: &self.img[1 - cur], lut: &self.lut,
                levels: &self.setup.lut, res: &self.res, stamps: self.stamps.as_ref().map(|s| (&s.sets[slot], &mut marks)),
                staged: &inputs.staged,
            };
            if op.effect().draw(&mut cx, files).with_context(|| format!("frame {}: {op:?}", job.k))? == Drawn::Dst {
                cur = 1 - cur;
            }
            if self.stamps.is_some() {      // its CPU time here (with any reading back it waited for), its GPU's below
                let name = format!("{op:?}");
                let name = name.split('(').next().unwrap_or_default().to_lowercase();
                eprintln!("profile frame {} op {name} cpu {:.2} ms", job.k, t0.elapsed().as_secs_f64() * 1e3);
                stamp(&mut enc, &mut marks, &name);
            }
        }
        mkr_card::drawing(format!("frame {}", job.k));
        let plain = self.setup.plain;
        let graded = self.setup.screen == "graded" && !plain;
        let mut keep = inputs.keep.is_some() && !plain;
        if let Some(m) = &inputs.keep {
            enc.copy_buffer_to_buffer(m, 0, &self.packed[2], 0, m.size());
            gpu.pass(&mut enc, &self.k.unpack_mask, &[(0, &dims), (1, &self.packed[2]), (2, &self.lut), (4, &self.mask)],
                     groups);
        }
        if let (Some(l), false) = (&inputs.layer, plain) {
            enc.copy_buffer_to_buffer(l, 0, &self.packed[1], 0, l.size());
            gpu.pass(&mut enc, &self.k.unpack_picture,
                     &[(0, &dims), (1, &self.packed[1]), (2, &self.lut), (3, &self.layer)], groups);
        }
        let mut negative = inputs.negative.is_some() && !plain;
        let mut layer = inputs.layer.is_some();
        if !job.craft.is_empty() && !plain {
            if !layer {
                enc.clear_buffer(&self.layer, 0, None);
            }
            let mut cx = Ctx { dst: &self.layer, staged: &inputs.staged, ..self.ctx(&mut enc, cur) };
            fx::craft::on_layer(&mut cx, &job.craft).with_context(|| format!("frame {}: craft type", job.k))?;
            stamp(&mut enc, &mut marks, "craft");
            layer = true;
        }
        if let (Some(n), false) = (&inputs.negative, plain) {
            enc.copy_buffer_to_buffer(n, 0, &self.packed[3], 0, n.size());
            gpu.pass(&mut enc, &self.k.unpack_alpha,
                     &[(0, &dims), (1, &self.packed[3]), (2, &self.lut), (4, &self.neg)], groups);
        }
        if graded {
            self.composite(&mut enc, cur, keep, layer, negative);
        }
        if job.kept.is_some() || job.turn.is_some() {
            let [src, dst] = [&self.img[cur], &self.img[1 - cur]];
            let mut cx = Ctx { gpu, enc: &mut enc, w, h, src, dst, lut: &self.lut, levels: &self.setup.lut, res: &self.res, stamps: None,
                               staged: &inputs.staged };
            // the type laid before the grade is on the picture; only what is still to come is turned beside it
            let mut beside = [layer && !graded && !plain, keep, negative && !graded];
            let turned = self.leaf(&mut cx, job, &mut beside).with_context(|| format!("frame {}: the page's turn", job.k))?;
            if turned {
                cur = 1 - cur;
            }
            keep = beside[1];
            if !graded {
                (layer, negative) = (beside[0], beside[2]);
            }
        }
        if !plain {
            let base = job.grade.as_ref().unwrap_or(&self.setup.grade);
            cur = match &job.span {
                None => self.looked(&mut enc, job.k, base, 0, keep, cur)?,
                Some(s) => {
                    let Some(l) = self.setup.spans.get(s.look) else { bail!("frame {}: span {} of {}", job.k, s.look, self.setup.spans.len()) };
                    let own = s.grade.as_ref().unwrap_or(&l.grade);
                    if s.weight >= 1.0 {
                        self.looked(&mut enc, job.k, own, s.look + 1, keep, cur)?
                    } else {
                        // the picture graded both ways, one over the other
                        let bytes = self.img[cur].size();
                        let [raw, one] = ["span.raw", "span.one"].map(|n| self.ctx(&mut enc, cur).scratch(n, bytes));
                        enc.copy_buffer_to_buffer(&self.img[cur], 0, &raw, 0, bytes);
                        let a = self.looked(&mut enc, job.k, base, 0, keep, cur)?;
                        enc.copy_buffer_to_buffer(&self.img[a], 0, &one, 0, bytes);
                        enc.copy_buffer_to_buffer(&raw, 0, &self.img[cur], 0, bytes);
                        let b = self.looked(&mut enc, job.k, own, s.look + 1, keep, cur)?;
                        fx::figure::mix(&mut self.ctx(&mut enc, b), &one, &self.img[b], w, self.h, s.weight as f64);
                        b
                    }
                }
            };
            if !graded {
                self.composite(&mut enc, cur, false, layer, negative);
            }
        }
        stamp(&mut enc, &mut marks, "grade");
        let readback = &self.readback[slot];
        let bytes = if self.setup.floats {
            let bytes = (w * h * 16) as u64;
            enc.copy_buffer_to_buffer(&self.img[cur], 0, readback, 0, bytes);
            bytes
        } else {
            let quads = w * h / 4;
            let qdims = gpu.uniform(bytemuck::bytes_of(&Dims { w, h, a: quads, b: 0 }));
            gpu.pass(&mut enc, &self.k.quantize, &[(0, &qdims), (1, &self.img[cur]), (2, &self.rgb), (3, &self.darkest)],
                     (quads.div_ceil(256), 1));
            let (out, bytes) = self.encoded(&mut enc);
            enc.copy_buffer_to_buffer(out, 0, readback, 0, bytes);
            bytes
        };
        enc.copy_buffer_to_buffer(&self.darkest, 0, readback, bytes, 4);
        stamp(&mut enc, &mut marks, "out");
        if let Some(s) = &self.stamps {
            let n = marks.len() as u32;
            enc.resolve_query_set(&s.sets[slot], 0..n, &s.resolve[slot], 0);
            enc.copy_buffer_to_buffer(&s.resolve[slot], 0, &s.read[slot], 0, n as u64 * 8);
        }
        let index = gpu.card.submit(enc);
        let (tx, done) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        Ok(Pending { k: job.k, slot, bytes, index, done, marks })
    }

    /// The bytes of a submitted frame, once the GPU has them.
    pub fn finish(&self, p: Pending) -> Result<Frame> {
        self.finish_with(p, |k, darkest, rgb| Ok(Frame { k, darkest, rgb: rgb.to_vec() }))
    }

    /// A submitted frame handed to `take` once the GPU has it: its clip index, darkest luma and bytes (read where the
    /// GPU left them, the buffer free again after).
    pub fn finish_with<R>(&self, p: Pending, take: impl FnOnce(u32, f32, &[u8]) -> Result<R>) -> Result<R> {
        let gpu = &self.gpu;
        gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(p.index.clone()), timeout: None }).context("GPU wait")?;
        p.done.recv().context("GPU readback")?.context("GPU readback")?;
        let readback = &self.readback[p.slot];
        let got = {
            let view = readback.slice(..).get_mapped_range().context("GPU readback")?;
            let darkest = f32::from_bits(u32::from_le_bytes(view[p.bytes as usize..].try_into().unwrap()));
            take(p.k, darkest, &view[..p.bytes as usize])
        };
        readback.unmap();
        if let Some(s) = &self.stamps {
            self.report_stamps(s, &p.index, p.k, p.slot, &p.marks)?;
        }
        got
    }

    /// MKR_POST_PROFILE: one line per frame on stderr, each step's GPU milliseconds ("profile gpu frame K step=ms ...").
    fn report_stamps(&self, s: &Stamps, index: &wgpu::SubmissionIndex, k: u32, slot: usize, marks: &[String]) -> Result<()> {
        let n = marks.len() as u64;
        if n < 2 {
            return Ok(());
        }
        let slice = s.read[slot].slice(..n * 8);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        self.gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(index.clone()), timeout: None })
            .context("GPU wait")?;
        rx.recv().context("timestamps")?.context("timestamps")?;
        let v: Vec<u64> = bytemuck::pod_collect_to_vec(&slice.get_mapped_range().context("timestamps")?);
        s.read[slot].unmap();
        let mut line = format!("profile gpu frame {k}");
        for i in 1..v.len() {
            line.push_str(&format!(" {}={:.3}", marks[i], v[i].wrapping_sub(v[i - 1]) as f64 * s.period_ms));
        }
        line.push_str(&format!(" longest_submission={:.3} all={:.3}", self.gpu.card.longest(), self.gpu.card.spent()));
        eprintln!("{line}");
        Ok(())
    }

    /// The picture `cx.src`, and what goes with it after the grade (`beside`: a layer, the keep mask, a negative), kept under
    /// `job.kept` or turned as `job.turn` says, into `cx.dst`: whether it was. A turn brings what the page under it has.
    fn leaf(&self, cx: &mut Ctx, job: &Job, beside: &mut [bool; 3]) -> Result<bool> {
        let (w, h) = (self.w, self.h);
        let (n, whole) = (fx::figure::plane_bytes(w, h), fx::plane::Area::whole(w, h));
        let own = [&self.layer, &self.mask, &self.neg];
        let name = |key: &str, i: usize| format!("{key}.{}", ["layer", "mask", "negative"][i]);
        if let Some(key) = &job.kept {
            let at = job.k as i64;
            let (pic, _) = cx.held(key, n);
            fx::figure::copy(cx, &cx.src.clone(), &pic, w, h);
            cx.hold(key, at);
            for i in (0..3).filter(|i| beside[*i]) {
                let (b, _) = cx.held(&name(key, i), n);
                if i == 0 { fx::figure::copy(cx, own[i], &b, w, h) } else { fx::plane::spread(cx, own[i], &b, &whole) }
                cx.hold(&name(key, i), at);
            }
        }
        let Some(page) = &job.turn else { return Ok(false) };
        let Some(key) = &page.plate.held else { bail!("a page turned over no kept frame") };
        if !page.lifted() {
            return Ok(false);
        }
        let (under, at) = cx.held(key, n);
        if at != Some(page.plate.held_frame) {
            bail!("frame {} is not kept under {key} (it holds {at:?}): the pass did not draw it first", page.plate.held_frame);
        }
        page.turn(cx, &under, Print::Picture)?;
        for i in 0..3 {
            let (below, there) = cx.held(&name(key, i), n);
            if there.is_none() && !beside[i] {
                continue;
            }
            let [from, to] = [0, 1].map(|k| cx.scratch_at("engine.leaf", k, n));
            let clear = |cx: &mut Ctx, b: &wgpu::Buffer| cx.enc.clear_buffer(b, 0, None);
            if there.is_none() {
                clear(cx, &below);
            }
            match (beside[i], i) {
                (false, _) => clear(cx, &from),
                (true, 0) => fx::figure::copy(cx, own[0], &from, w, h),
                (true, _) => fx::plane::spread(cx, own[i], &from, &whole),
            }
            let mut sub = Ctx { gpu: cx.gpu, enc: &mut *cx.enc, w, h, src: &from, dst: &to, lut: cx.lut, levels: cx.levels, res: cx.res,
                                stamps: None, staged: cx.staged };
            page.turn(&mut sub, &below, if i == 0 { Print::Layer } else { Print::Cover })?;
            if i == 0 { fx::figure::copy(cx, &to, own[0], w, h) } else { fx::plane::crop(cx, &to, own[i], &whole) }
            beside[i] = true;
        }
        Ok(true)
    }

    /// The screen type over the picture `img[cur]` (screentype.composite): the screen layer laid over it
    /// (`layer`), then the negative type inverting what is under it (`negative`: it goes last, as on the CPU).
    fn composite(&self, enc: &mut mkr_card::Frame, cur: usize, keep: bool, layer: bool, negative: bool) {
        if !layer && !negative {
            return;
        }
        let p = self.gpu.uniform(bytemuck::bytes_of(&Dims { w: self.w, h: self.h, a: keep as u32, b: 0 }));
        if layer {
            self.gpu.pass(enc, &self.k.composite, &[(0, &p), (1, &self.img[cur]), (2, &self.layer), (3, &self.mask)],
                          tiles(self.w, self.h));
        }
        if negative {
            self.gpu.pass(enc, &self.k.negate, &[(0, &p), (1, &self.img[cur]), (3, &self.mask), (4, &self.neg)],
                          tiles(self.w, self.h));
        }
    }

    /// What an effect draws with, from the picture `cur` into the other.
    fn ctx<'a>(&'a self, enc: &'a mut mkr_card::Frame, cur: usize) -> Ctx<'a> {
        static NONE: std::sync::LazyLock<HashMap<Input, wgpu::Buffer>> = std::sync::LazyLock::new(HashMap::new);
        Ctx { gpu: &self.gpu, enc, w: self.w, h: self.h, src: &self.img[cur], dst: &self.img[1 - cur], lut: &self.lut, levels: &self.setup.lut,
              res: &self.res, stamps: None, staged: &NONE }
    }

    /// The picture `cur` through the grade `g` with a look's vignette and grain; which picture holds it.
    fn looked(&self, enc: &mut mkr_card::Frame, k: u32, g: &Grade, look: usize, keep: bool, mut cur: usize) -> Result<usize> {
        if let Some(h) = &g.halation {
            h.draw(&mut self.ctx(enc, cur), &[])?;
            cur = 1 - cur;
        }
        self.grade(enc, k, g, look, keep, cur);
        Ok(1 - cur)
    }

    fn grade(&self, enc: &mut mkr_card::Frame, k: u32, g: &Grade, look: usize, keep: bool, cur: usize) {
        let grain = if look == 0 { &self.setup.grain } else { &self.setup.spans[look - 1].grain };
        let [vignette, grains] = &self.looks[look];
        let n = self.w * self.h;
        let mut p = GradeParams {
            w: self.w,
            h: self.h,
            keep: keep as u32,
            split: g.split.is_some() as u32,
            floor: g.floor.is_some() as u32,
            grain_offset: (k % grain.count) * n,
            sat: g.saturation,
            keep_delta: g.keep_delta,
            pivot: g.pivot,
            contrast: g.contrast,
            grain_amount: grain.amount,
            ..Zeroable::zeroed()
        };
        if let Some(s) = &g.split {
            p.amount = s.amount;
            p.shadows = [s.shadows[0], s.shadows[1], s.shadows[2], 0.0];
            p.highlights = [s.highlights[0], s.highlights[1], s.highlights[2], 0.0];
        }
        if let Some(f) = &g.floor {
            p.yf = f.yf;
            p.lim = f.lim;
            p.lim_yf = f.lim_yf;
            p.lo = f.lo;
            p.floor_rgb = [f.rgb[0], f.rgb[1], f.rgb[2], 0.0];
        }
        let u = self.gpu.uniform(bytemuck::bytes_of(&p));
        self.gpu.pass(enc, &self.k.grade,
                      &[(0, &u), (1, &self.img[cur]), (2, &self.img[1 - cur]), (3, vignette), (4, grains),
                        (5, &self.mask)],
                      tiles(self.w, self.h));
    }
}
