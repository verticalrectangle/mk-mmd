//! Frames and layers to disk: 8-bit PNGs (RGB as Blender saves frames; grey, RGBA for layers), encoded on a thread
//! pool while the GPU draws the next frame.

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};

use anyhow::{Context, Result};
use mk_base::fault::caught;

/// Encode `rgb` (w x h x 3, row 0 the top) as `path`, through a temporary file so a reader never sees half a frame.
pub fn write_png(path: &Path, w: u32, h: u32, rgb: &[u8]) -> Result<()> {
    write_image(path, w, h, 3, rgb)
}

/// Encode `data` (w x h x `channels`: 1 grey, 2 grey and alpha, 3 RGB, 4 RGBA (straight); row 0 the top) as an 8-bit
/// PNG `path`, through a temporary file; its folder is made.
pub fn write_image(path: &Path, w: u32, h: u32, channels: u32, data: &[u8]) -> Result<()> {
    let color = match channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => anyhow::bail!("{}: {n} channels", path.display()),
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot make {}", dir.display()))?;
    }
    let tmp = path.with_extension("png.part");
    {
        let file = File::create(&tmp).with_context(|| format!("cannot write {}", tmp.display()))?;
        let mut enc = png::Encoder::new(BufWriter::new(file), w, h);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        enc.set_filter(png::FilterType::Sub);
        let mut wr = enc.write_header()?;
        wr.write_image_data(data)?;
        wr.finish()?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(())
}

/// `to` as a copy of the file `from` (on a file system that shares blocks, such as btrfs, a clone of its blocks), through
/// a temporary file as write_image's; its folder is made.
pub fn copy_file(from: &Path, to: &Path) -> Result<()> {
    if let Some(dir) = to.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot make {}", dir.display()))?;
    }
    let mut tmp = to.as_os_str().to_owned();
    tmp.push(".part");
    std::fs::copy(from, &tmp).with_context(|| format!("cannot copy {} to {}", from.display(), to.display()))?;
    std::fs::rename(&tmp, to).with_context(|| format!("cannot write {}", to.display()))?;
    Ok(())
}

/// A float32 array of shape `shape` (C order) as a NumPy `.npy` file (format 1.0): the scene-linear film `MKR_LINEAR`
/// dumps beside each frame for parity work.
pub fn write_npy(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let dims = if shape.len() == 1 { format!("{},", dims[0]) } else { dims.join(", ") };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    // magic and version (8), header length (2), the header padded with spaces to a multiple of 64, then a newline
    header.push_str(&" ".repeat((64 - (10 + header.len() + 1) % 64) % 64));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(bytemuck::cast_slice(data));
    std::fs::write(path, out).with_context(|| format!("cannot write {}", path.display()))
}

/// A picture for the writers as the GPU hands it over; the writer's thread lays it out as the file's channels.
pub enum Pixels {
    /// Rows of w x `channels` bytes: the file's own layout.
    Packed { channels: u32, data: Vec<u8> },
    /// RGBA8 per pixel, written as RGB (a frame: its alpha dropped).
    Rgbx(Vec<u8>),
    /// A grey byte per pixel, rows `stride` bytes apart, written as `channels` channels: 3 the grey as RGB, 4 the grey
    /// as RGB under an alpha of 255.
    Grey { stride: usize, channels: u32, data: Vec<u8> },
}

impl Pixels {
    /// Channels of the file.
    pub fn channels(&self) -> u32 {
        match self {
            Pixels::Packed { channels, .. } | Pixels::Grey { channels, .. } => *channels,
            Pixels::Rgbx(_) => 3,
        }
    }

    /// The file's rows: w x h x channels bytes, row 0 the top.
    pub fn rows(self, w: u32, h: u32) -> Result<Vec<u8>> {
        let (w, h) = (w as usize, h as usize);
        let c = self.channels() as usize;
        match self {
            Pixels::Packed { data, .. } => {
                anyhow::ensure!(data.len() == w * h * c, "{} bytes for {w}x{h}x{c}", data.len());
                Ok(data)
            }
            Pixels::Rgbx(data) => {
                anyhow::ensure!(data.len() >= w * h * 4, "{} bytes for {w}x{h} RGBA", data.len());
                let mut out = vec![0u8; w * h * 3];
                for (dst, px) in out.chunks_exact_mut(3).zip(data.chunks_exact(4)) {
                    dst.copy_from_slice(&px[..3]);
                }
                Ok(out)
            }
            Pixels::Grey { stride, data, .. } => {
                anyhow::ensure!(stride >= w && data.len() >= stride * h, "{} bytes for {h} rows of {stride}", data.len());
                let mut out = vec![255u8; w * h * c];
                for (dst, src) in out.chunks_exact_mut(w * c).zip(data.chunks(stride)) {
                    for (px, &v) in dst.chunks_exact_mut(c).zip(&src[..w]) {
                        px[..3].fill(v);
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Who takes the pictures on the GPU instead of files (mk-film: the frames finished and encoded in the same process,
/// on the same device). A picture is known by the path its file would have.
pub trait Take: Send + Sync {
    /// The files of every picture this run draws, said before the first: any other a reader asks for is on disk.
    fn coming(&self, paths: Vec<PathBuf>);
    /// The picture of file `path`: its drawing is submitted, so work submitted after this call may read it.
    fn put(self: Arc<Self>, path: PathBuf, picture: Handed);
    /// The picture of file `from` is `to`'s too; false when `from`'s is no longer held (`to` is then drawn).
    fn again(self: Arc<Self>, from: &Path, to: &Path) -> bool;
    /// The pictures of the clip's frames from index `k` on come next: returns when there is room for them.
    fn room(&self, k: usize) -> Result<()>;
}

/// A picture handed over on the GPU.
#[derive(Clone)]
pub struct Handed {
    pub size: (u32, u32),
    /// w x h RGBA8 words, row 0 the top, as its PNG would be read (a storage buffer, copied from too).
    pub words: wgpu::Buffer,
    /// A figure's or a mask's grey bytes to read on the CPU (MAP_READ), rows `stride` bytes apart: none for the others.
    pub grey: Option<(wgpu::Buffer, usize)>,
    /// The submission that draws it.
    pub at: Option<wgpu::SubmissionIndex>,
}

/// How a picture lies in the buffer it was drawn to (shaders/hand.wgsl).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Layout {
    /// RGBA8 words whose alpha is not the picture's.
    Rgbx,
    Rgba,
    /// A grey byte a pixel, rows `stride` words apart.
    Grey { stride: u32 },
}

struct Taking {
    take: Arc<dyn Take>,
    device: wgpu::Device,
    pipe: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

/// A pool that writes frames in the background; `finish` waits for all of them and returns the first error. Or, with
/// `taken_by`, what hands them over on the GPU (`hand`, then `give` once submitted) and writes none.
pub struct Writer {
    pool: rayon::ThreadPool,
    tx: mpsc::Sender<Result<()>>,
    rx: mpsc::Receiver<Result<()>>,
    pending: usize,
    taking: Option<Taking>,
}

/// A picture queued for its file whose bytes other files take too (`Writer::push_shared`, `Writer::copy`).
#[derive(Clone)]
pub struct Shared(Arc<Mutex<Written>>);

enum Written {
    /// Being written: the files to copy it to once it is on disk.
    Pending(Vec<PathBuf>),
    /// On disk at this path.
    Done(PathBuf),
    /// Not written (the writers' first error says why).
    Failed,
    /// Handed over on the GPU under this path last.
    Taken(PathBuf),
}

impl Writer {
    pub fn new(threads: usize) -> Result<Writer> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("mkr-png-{i}"))
            .build()?;
        let (tx, rx) = mpsc::channel();
        Ok(Writer { pool, tx, rx, pending: 0, taking: None })
    }

    /// Hand every picture to `take` on `gpu` from now on.
    pub fn taken_by(&mut self, gpu: &crate::gpu::Gpu, take: Arc<dyn Take>) {
        let device = &gpu.device;
        let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false,
                                            min_binding_size: None },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hand"), entries: &[entry(0, true), entry(1, false)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hand"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hand.wgsl").into()),
        });
        let pipe = crate::render::compute_pipe(device, &module, &bgl, "take", 16, gpu.cache.as_ref());
        self.taking = Some(Taking { take, device: device.clone(), pipe, bgl });
    }

    /// Whether pictures are handed over on the GPU (none is read back for a file).
    pub fn taken(&self) -> bool {
        self.taking.is_some()
    }

    /// The w x h picture in `src` (a storage buffer) recorded into `enc` for whoever takes it, to be given (`give`)
    /// once `enc` is submitted; None when pictures go to files.
    pub fn hand(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, src: &wgpu::Buffer, w: u32, h: u32,
                layout: Layout) -> Option<Handed> {
        let t = self.taking.as_ref()?;
        let words = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("handed picture"),
            size: (w * h * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hand"),
            layout: &t.bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
                       wgpu::BindGroupEntry { binding: 1, resource: words.as_entire_binding() }],
        });
        let (stride, kind) = match layout {
            Layout::Rgbx => (w, 0u32),
            Layout::Rgba => (w, 1),
            Layout::Grey { stride } => (stride, 2),
        };
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hand"), timestamp_writes: None });
            pass.set_pipeline(&t.pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(&[w, h, stride, kind]));
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let grey = (kind == 2).then(|| {
            let bytes = (stride * 4 * h) as u64;
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("handed grey"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(src, 0, &read, 0, bytes);
            (read, stride as usize * 4)
        });
        Some(Handed { size: (w, h), words, grey, at: None })
    }

    /// The picture of file `path` (`hand`) given over, its encoder submitted at `at`; its handle for `copy`.
    pub fn give(&self, path: PathBuf, picture: Handed, at: wgpu::SubmissionIndex) -> Shared {
        if let Some(t) = &self.taking {
            t.take.clone().put(path.clone(), Handed { at: Some(at), ..picture });
        }
        Shared(Arc::new(Mutex::new(Written::Taken(path))))
    }

    /// The pictures worth queueing so that every writer has one and the next waits: twice the writers.
    pub fn depth(&self) -> usize {
        2 * self.pool.current_num_threads()
    }

    /// Wait while `limit` or more pictures are queued (bounding the memory they hold).
    fn room(&mut self, limit: usize) -> Result<()> {
        while self.pending >= limit {
            self.rx.recv().context("the PNG writers stopped")??;
            self.pending -= 1;
        }
        Ok(())
    }

    /// Queue a picture for `path` (laid out as its file's channels and encoded on the pool, write_image); blocks
    /// while more than `limit` pictures wait (bounding the memory they hold).
    pub fn push(&mut self, path: PathBuf, w: u32, h: u32, pixels: Pixels, limit: usize) -> Result<()> {
        self.push_after(None, path, w, h, pixels, limit)
    }

    /// `push`, after `first` (a picture of the same size for another file, if any): both written on one thread, `first`
    /// whole on disk before `path` is begun, and `path` not at all when `first` fails, so that `path`'s presence says
    /// `first` is there (a frame's negative layer and its screen layer, layers.rs).
    pub fn push_after(&mut self, first: Option<(PathBuf, Pixels)>, path: PathBuf, w: u32, h: u32, pixels: Pixels,
                      limit: usize) -> Result<()> {
        if let Some(t) = &self.taking {
            for (path, pixels) in first.into_iter().chain([(path, pixels)]) {
                t.take.clone().put(path, uploaded(&t.device, w, h, pixels)?);
            }
            return Ok(());
        }
        self.room(limit)?;
        let tx = self.tx.clone();
        self.pending += 1;
        self.pool.spawn(move || _ = tx.send(caught("a picture's writer", || {
            let write = |path: &Path, pixels: Pixels| {
                let channels = pixels.channels();
                pixels.rows(w, h).and_then(|rows| write_image(path, w, h, channels, &rows))
            };
            let first = first.map_or(Ok(()), |(p, px)| write(&p, px));
            first.and_then(|()| write(&path, pixels))
        })));
        Ok(())
    }

    /// `push`, returning the picture's handle: `copy` gives other files its bytes, once it is on disk (encoded once).
    pub fn push_shared(&mut self, path: PathBuf, w: u32, h: u32, pixels: Pixels, limit: usize) -> Result<Shared> {
        if let Some(t) = &self.taking {
            t.take.clone().put(path.clone(), uploaded(&t.device, w, h, pixels)?);
            return Ok(Shared(Arc::new(Mutex::new(Written::Taken(path)))));
        }
        self.room(limit)?;
        let shared = Shared(Arc::new(Mutex::new(Written::Pending(Vec::new()))));
        let state = shared.0.clone();
        let tx = self.tx.clone();
        self.pending += 1;
        self.pool.spawn(move || _ = tx.send(caught("a picture's writer", || {
            let channels = pixels.channels();
            let wrote = pixels.rows(w, h).and_then(|rows| write_image(&path, w, h, channels, &rows));
            let now = if wrote.is_ok() { Written::Done(path.clone()) } else { Written::Failed };
            let copies = match std::mem::replace(&mut *state.lock().unwrap_or_else(|e| e.into_inner()), now) {
                Written::Pending(v) => v,
                _ => Vec::new(),
            };
            wrote.and_then(|()| copies.iter().try_for_each(|to| copy_file(&path, to)))
        })));
        Ok(shared)
    }

    /// Give `to` the bytes of the picture `from` (`push_shared`): copied from its file once that is on disk. Nothing is
    /// written when `from` could not be (its error is the writers' already). False when `from` was handed over (`give`)
    /// and is no longer held: `to` is still to be drawn.
    pub fn copy(&mut self, from: &Shared, to: PathBuf, limit: usize) -> Result<bool> {
        let src = {
            let mut st = from.0.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *st {
                Written::Pending(v) => {
                    v.push(to);
                    return Ok(true);
                }
                Written::Done(src) => src.clone(),
                Written::Failed => return Ok(true),
                Written::Taken(src) => {
                    let held = self.taking.as_ref().is_some_and(|t| t.take.clone().again(src, &to));
                    if held {
                        *src = to;          // the later one is held longer
                    }
                    return Ok(held);
                }
            }
        };
        self.room(limit)?;
        let tx = self.tx.clone();
        self.pending += 1;
        self.pool.spawn(move || {
            let _ = tx.send(copy_file(&src, &to));
        });
        Ok(true)
    }

    pub fn finish(mut self) -> Result<()> {
        let mut first = Ok(());
        while self.pending > 0 {
            let r = self.rx.recv().context("the PNG writers stopped")?;
            self.pending -= 1;
            if first.is_ok() {
                first = r;
            }
        }
        first
    }
}

/// A picture that was read back, on the GPU as a drawn one is handed over.
fn uploaded(device: &wgpu::Device, w: u32, h: u32, pixels: Pixels) -> Result<Handed> {
    use wgpu::util::DeviceExt;
    let grey = matches!(pixels, Pixels::Grey { .. });
    let channels = pixels.channels() as usize;
    let rows = pixels.rows(w, h)?;
    let words: Vec<u32> = rows.chunks_exact(channels).map(|p| match *p {
        [r, g, b] => u32::from_le_bytes([r, g, b, 255]),
        [r, g, b, a] => u32::from_le_bytes([r, g, b, a]),
        [v, ..] => u32::from_le_bytes([v, v, v, 255]),
        [] => 0,
    }).collect();
    let buffer = |usage, contents: &[u8]| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("handed picture"), contents, usage,
    });
    let bytes: Vec<u8> = if grey { rows.chunks_exact(channels).map(|p| p[0]).collect() } else { Vec::new() };
    Ok(Handed {
        size: (w, h),
        words: buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, bytemuck::cast_slice(&words)),
        grey: grey.then(|| (buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, &bytes), w as usize)),
        at: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_rgb_pngs() {
        let dir = std::env::temp_dir().join(format!("mkr-png-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut w = Writer::new(2).unwrap();
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
        w.push(dir.join("00001.png"), 4, 3, Pixels::Packed { channels: 3, data: rgb.clone() }, 4).unwrap();
        // the same frame as the GPU reads it back: RGBA words, the alpha dropped
        let rgbx: Vec<u8> = rgb.chunks(3).flat_map(|p| [p[0], p[1], p[2], 99]).collect();
        w.push(dir.join("00002.png"), 4, 3, Pixels::Rgbx(rgbx), 4).unwrap();
        w.finish().unwrap();
        for f in ["00001.png", "00002.png"] {
            let img = image::open(dir.join(f)).unwrap().to_rgb8();
            assert_eq!(img.dimensions(), (4, 3));
            assert_eq!(img.as_raw(), &rgb);
            assert!(!dir.join(format!("{f}.part")).exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn grey_rows_widen_to_the_files_channels() {
        // 3 x 2 grey with rows padded to 4 bytes
        let data = vec![1, 2, 3, 0, 4, 5, 6, 0];
        let rgb = Pixels::Grey { stride: 4, channels: 3, data: data.clone() }.rows(3, 2).unwrap();
        assert_eq!(rgb, vec![1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6]);
        let rgba = Pixels::Grey { stride: 4, channels: 4, data }.rows(3, 2).unwrap();
        assert_eq!(&rgba[..8], &[1, 1, 1, 255, 2, 2, 2, 255]);
        assert_eq!(rgba.len(), 3 * 2 * 4);
        assert!(Pixels::Packed { channels: 4, data: vec![0; 5] }.rows(1, 1).is_err());
    }

    #[test]
    fn a_picture_pushed_after_another_is_written_after_it_or_not_at_all() {
        let dir = std::env::temp_dir().join(format!("mkr-png-after-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rgba = |v: u8| Pixels::Packed { channels: 4, data: vec![v; 2 * 2 * 4] };
        let mut w = Writer::new(4).unwrap();
        w.push_after(Some((dir.join("negative/00001.png"), rgba(1))), dir.join("screen/00001.png"), 2, 2, rgba(2), 4)
            .unwrap();
        w.finish().unwrap();
        for (f, v) in [("negative/00001.png", 1), ("screen/00001.png", 2)] {
            let img = image::open(dir.join(f)).unwrap().to_rgba8();
            assert!(img.as_raw().iter().all(|&x| x == v), "{f}");
        }
        // a first picture that cannot be written keeps the second off the disk
        let mut w = Writer::new(4).unwrap();
        let bad = Pixels::Packed { channels: 4, data: vec![0; 5] };
        let screen = dir.join("screen/00002.png");
        w.push_after(Some((dir.join("negative/00002.png"), bad)), screen.clone(), 2, 2, rgba(2), 4).unwrap();
        assert!(w.finish().is_err());
        assert!(!screen.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_shared_picture_is_copied_to_later_files_once_on_disk() {
        let dir = std::env::temp_dir().join(format!("mkr-png-shared-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rgb = |v: u8| Pixels::Packed { channels: 3, data: vec![v; 3 * 2 * 3] };
        let mut w = Writer::new(3).unwrap();
        let a = w.push_shared(dir.join("00001.png"), 3, 2, rgb(7), 4).unwrap();
        // copies asked for while it is queued, and after it is written
        w.copy(&a, dir.join("00002.png"), 4).unwrap();
        w.copy(&a, dir.join("plate/x/00003.png"), 4).unwrap();
        w.finish().unwrap();
        let mut w = Writer::new(3).unwrap();
        w.copy(&a, dir.join("00004.png"), 4).unwrap();
        w.finish().unwrap();
        let first = std::fs::read(dir.join("00001.png")).unwrap();
        for f in ["00002.png", "plate/x/00003.png", "00004.png"] {
            assert_eq!(std::fs::read(dir.join(f)).unwrap(), first, "{f}");
            assert!(!dir.join(format!("{f}.part")).exists());
        }
        // a picture that cannot be written gives its copies nothing
        let mut w = Writer::new(2).unwrap();
        let bad = w.push_shared(dir.join("00005.png"), 3, 2, Pixels::Packed { channels: 3, data: vec![0; 5] }, 4).unwrap();
        w.copy(&bad, dir.join("00006.png"), 4).unwrap();
        assert!(w.finish().is_err());
        assert!(!dir.join("00006.png").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
