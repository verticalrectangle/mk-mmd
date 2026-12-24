//! The frame effects mkr-post draws (docs/design.md: Post; gpufx works out their ops): one module and one kernel
//! file (shaders/fx_<kind>.wgsl) per kind. An op is a JSON object tagged "op" whose parameters Python worked out with
//! the same code the CPU path draws with. It names the files it reads besides the picture (`Effect::inputs`: decoded on
//! the reader threads, through a cache every job shares) and draws from the picture as it reaches it (`Ctx::src`) into
//! `Ctx::dst`, or over `Ctx::src` in place.
//!
//! A kind is four lines here: its `mod`, its name in `OPS`, its `Op` variant and its arm in `Op::effect`.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use bytemuck::Pod;
use serde::Deserialize;

use crate::gpu::{Dispatch, Gpu, tiles};
use crate::pngio::{self, Kind};

/// The unpack kernels (shaders/unpack.wgsl): `widen_luma` makes a figure layer's luma bytes the words kernels read.
const UNPACK: &str = include_str!("../shaders/unpack.wgsl");

pub mod warp;
pub mod figure;
pub mod plane;
pub mod echo;
pub mod slitscan;
pub mod lens;
pub mod shock;
pub mod push;
pub mod slab;
pub mod split;
pub mod melt;
pub mod footage;
pub mod fields;
pub mod flood;
pub mod spiral;
pub mod masked;
pub mod kaleido;
pub mod liquid;
pub mod tunnel;
pub mod mandala;
pub mod echoes;
pub mod trails;
pub mod scope;
pub mod grid;
pub mod stack;
pub mod pixelsort;
pub mod doodle;
pub mod mosh;
pub mod booth;
pub mod pieces;
pub mod craft;
pub mod film;
pub mod grown;
pub mod halation;
pub mod tint;
pub mod halftone;
pub mod invert;
pub mod inks;
pub mod camcorder;
pub mod silk;
pub mod shapes;
pub mod key;
pub mod rect;
pub mod star;
pub mod mist;
pub mod sheet;
pub mod lines;
pub mod fuse;
pub mod thread;
pub mod clip;
pub mod farneback;
pub mod sky;
pub mod paintapp;
pub mod pixels;
pub mod screens;
pub mod sleeve;
pub mod dust;
pub mod contours;
pub mod stitch;
pub mod turn;
pub mod ruled;
pub mod columns;
pub mod tube;
pub mod quad;
pub mod vsticker;
pub mod kit;
pub mod bokeh;
pub mod fog;
pub mod gradmap;
pub mod lasers;
pub mod cut;
pub mod iris;
pub mod page;
mod sheet3d;
pub mod shatter;
pub mod tear;
pub mod letters;
pub mod collage;
pub mod inset;
pub mod mitosis;
pub mod streaks;
pub mod testcard;
pub mod digicam;
pub mod cards;
pub mod recipe;
pub mod cv;
pub mod plan;
mod crayon;
pub mod activity;
pub mod mend;
pub mod looks;
pub mod chrome;
pub mod peel;
pub mod zap;
pub mod ring;
pub mod fling;

/// The ops mkr-post draws (`mkr-post info`).
pub const OPS: &[&str] = &["warp", "echo", "slitscan", "lens", "shock", "push", "slab", "split", "melt", "footage", "flood",
                           "spiral", "kaleido", "liquid", "tunnel", "mandala", "trails", "echoes", "scope", "grid", "stack",
                           "pixelsort", "doodle", "mosh", "film", "tint", "halftone", "invert", "inks", "camcorder",
                           "paintapp",
                           "pixels", "screens", "sleeve",
                           "dust", "contours", "stitch", "turn", "ruled", "columns", "hold", "tube",
                           "shapes", "key", "rect", "star", "mist", "sheet", "fuse", "thread", "sky", "quad",
                           "vsticker", "bokeh", "fog", "gradmap", "lasers",
                           "split_panels", "slash", "whip", "slice", "spin", "glitch", "thought", "iris", "page",
                           "shatter", "tear", "letters",
                           "orbit", "mirror", "panels", "mitosis", "inset", "within", "streaks", "testcard", "digicam", "fling", "cards", "recipe", "activity", "chrome", "peel", "ring", "grown", "booth", "halation", "pieces", "craft"];

/// One frame effect's picture work.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)] // a handful a frame
pub enum Op {
    Warp(warp::Warp),
    Echo(echo::Echo),
    Slitscan(slitscan::Slitscan),
    Lens(lens::Lens),
    Shock(shock::Shock),
    Push(push::Push),
    Slab(slab::Slab),
    Split(split::Split),
    Melt(melt::Melt),
    Footage(footage::Footage),
    Flood(flood::Flood),
    Spiral(spiral::Spiral),
    Kaleido(kaleido::Kaleido),
    Liquid(liquid::Liquid),
    Tunnel(tunnel::Tunnel),
    Mandala(mandala::Mandala),
    Trails(trails::Trails),
    Echoes(echoes::Echoes),
    Scope(scope::Scope),
    Grid(grid::Grid),
    Stack(stack::Stack),
    Pixelsort(pixelsort::Pixelsort),
    Doodle(doodle::Doodle),
    Mosh(mosh::Mosh),
    Film(film::Film),
    Tint(tint::Tint),
    Halftone(halftone::Halftone),
    Invert(invert::Invert),
    Inks(inks::Inks),
    Camcorder(camcorder::Camcorder),
    Shapes(shapes::Shapes),
    Key(key::Key),
    Rect(rect::Rect),
    Star(star::Star),
    Mist(mist::Mist),
    Sheet(sheet::Sheet),
    Fuse(fuse::Fuse),
    Thread(thread::Thread),
    Sky(sky::Sky),
    Quad(quad::Quad),
    Vsticker(vsticker::Vsticker),
    Paintapp(paintapp::Paintapp),
    Pixels(pixels::Pixels),
    Screens(screens::Screens),
    Sleeve(sleeve::Sleeve),
    Dust(dust::Dust),
    Contours(contours::Contours),
    Stitch(stitch::Stitch),
    Turn(turn::Turn),
    Ruled(ruled::Ruled),
    Columns(columns::Columns),
    Hold(columns::Hold),
    Tube(tube::Tube),
    Bokeh(bokeh::Bokeh),
    Fog(fog::Fog),
    Gradmap(gradmap::Gradmap),
    Lasers(lasers::Lasers),
    SplitPanels(cut::Split),
    Slash(cut::Slash),
    Whip(cut::Whip),
    Slice(cut::Slice),
    Spin(cut::Spin),
    Glitch(cut::Glitch),
    Thought(cut::Thought),
    Iris(iris::Iris),
    Page(page::Page),
    Shatter(shatter::Shatter),
    Tear(tear::Tear),
    Letters(letters::Letters),
    Orbit(collage::Orbit),
    Mirror(collage::Mirror),
    Panels(collage::Panels),
    Mitosis(mitosis::Mitosis),
    Inset(inset::Inset),
    Within(inset::Within),
    Streaks(streaks::Streaks),
    Testcard(testcard::Testcard),
    Digicam(digicam::Digicam),
    Fling(fling::Fling),
    Cards(cards::Cards),
    Recipe(recipe::Recipe),
    Activity(activity::Activity),
    Chrome(chrome::Chrome),
    Peel(peel::Peel),
    Ring(ring::Ring),
    Grown(grown::Grown),
    Booth(booth::Booth),
    Halation(halation::Halation),
    Pieces(pieces::Pieces),
    Craft(craft::Craft),
}

impl Op {
    pub fn effect(&self) -> &dyn Effect {
        match self {
            Op::Warp(o) => o,
            Op::Echo(o) => o,
            Op::Slitscan(o) => o,
            Op::Lens(o) => o,
            Op::Shock(o) => o,
            Op::Push(o) => o,
            Op::Slab(o) => o,
            Op::Split(o) => o,
            Op::Melt(o) => o,
            Op::Footage(o) => o,
            Op::Flood(o) => o,
            Op::Spiral(o) => o,
            Op::Kaleido(o) => o,
            Op::Liquid(o) => o,
            Op::Tunnel(o) => o,
            Op::Mandala(o) => o,
            Op::Trails(o) => o,
            Op::Echoes(o) => o,
            Op::Scope(o) => o,
            Op::Grid(o) => o,
            Op::Stack(o) => o,
            Op::Pixelsort(o) => o,
            Op::Doodle(o) => o,
            Op::Mosh(o) => o,
            Op::Film(o) => o,
            Op::Tint(o) => o,
            Op::Halftone(o) => o,
            Op::Invert(o) => o,
            Op::Inks(o) => o,
            Op::Camcorder(o) => o,
            Op::Shapes(o) => o,
            Op::Key(o) => o,
            Op::Rect(o) => o,
            Op::Star(o) => o,
            Op::Mist(o) => o,
            Op::Sheet(o) => o,
            Op::Fuse(o) => o,
            Op::Thread(o) => o,
            Op::Sky(o) => o,
            Op::Quad(o) => o,
            Op::Vsticker(o) => o,
            Op::Paintapp(o) => o,
            Op::Pixels(o) => o,
            Op::Screens(o) => o,
            Op::Sleeve(o) => o,
            Op::Dust(o) => o,
            Op::Contours(o) => o,
            Op::Stitch(o) => o,
            Op::Turn(o) => o,
            Op::Ruled(o) => o,
            Op::Columns(o) => o,
            Op::Hold(o) => o,
            Op::Tube(o) => o,
            Op::Bokeh(o) => o,
            Op::Fog(o) => o,
            Op::Gradmap(o) => o,
            Op::Lasers(o) => o,
            Op::SplitPanels(o) => o,
            Op::Slash(o) => o,
            Op::Whip(o) => o,
            Op::Slice(o) => o,
            Op::Spin(o) => o,
            Op::Glitch(o) => o,
            Op::Thought(o) => o,
            Op::Iris(o) => o,
            Op::Page(o) => o,
            Op::Shatter(o) => o,
            Op::Tear(o) => o,
            Op::Letters(o) => o,
            Op::Orbit(o) => o,
            Op::Mirror(o) => o,
            Op::Panels(o) => o,
            Op::Mitosis(o) => o,
            Op::Inset(o) => o,
            Op::Within(o) => o,
            Op::Streaks(o) => o,
            Op::Testcard(o) => o,
            Op::Digicam(o) => o,
            Op::Fling(o) => o,
            Op::Cards(o) => o,
            Op::Recipe(o) => o,
            Op::Activity(o) => o,
            Op::Chrome(o) => o,
            Op::Peel(o) => o,
            Op::Ring(o) => o,
            Op::Grown(o) => o,
            Op::Booth(o) => o,
            Op::Halation(o) => o,
            Op::Pieces(o) => o,
            Op::Craft(o) => o,
        }
    }
}

/// A frame effect on the GPU.
pub trait Effect {
    /// The files it reads besides the picture, decoded before the GPU takes the frame; `draw` gets them in this order.
    fn inputs(&self) -> Vec<Input> {
        Vec::new()
    }

    /// What it is called when something is wrong with it.
    fn called(&self) -> String {
        let name = std::any::type_name::<Self>();
        format!("the effect {}", name.rsplit("::").next().unwrap_or(name).to_lowercase())
    }

    /// Draw it: from `cx.src` into `cx.dst` (Drawn::Dst), or over `cx.src` (Drawn::Src: in place, or nothing to do).
    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn>;
}

/// Which picture buffer holds an op's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    Src,
    Dst,
}

/// A file an op reads besides the picture.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Input {
    /// An 8-bit PNG of the output's size, read as mk post reads it (pngio::Kind), or of any size (Kind::Own); cached
    /// by path.
    Png(String, Kind),
    /// `count` float32 (little endian) Python wrote for this frame, removed once read; never cached.
    F32 { path: String, count: usize },
    /// A picture Python wrote for this frame as rgb24 bytes, `size` (w, h) of them (a clip's frame decoded and fitted:
    /// footage), removed once read unless `keep` (one the run's outputs share); never cached. Read as packed
    /// RGBA8, alpha 255.
    Rgb { path: String, size: [u32; 2], keep: bool },
    /// Such a picture made as it is read.
    Made { by: footage::Made, size: [u32; 2] },
    /// `count` float32 Python wrote once for many frames (a sticker tile), kept on disk; cached as a PNG is.
    Kept { path: String, count: usize },
    /// A clip's frame as the true read decodes it (fx/clip.rs: one long-lived ffmpeg a clip, the frames it read last
    /// kept there); never cached here.
    Clip { source: clip::Source, index: u32 },
}

/// An input once read.
pub enum Decoded {
    /// One packed RGBA8 word per pixel (pngio::read).
    Packed(Vec<u32>),
    /// One packed RGBA8 word per pixel of a picture read at its own size (pngio::read_own), and that size (w, h).
    Sized(Vec<u32>, [u32; 2]),
    /// A figure layer (read as pngio::Kind::Luma): its luma, one byte a pixel (uploaded so, widened on the GPU to the
    /// words the kernels read: Ctx::upload), and where it covers anything.
    Figure(Vec<u8>, Cover),
    Floats(Vec<f32>),
    /// A clip frame's planes as ffmpeg gives them (fx/clip.rs).
    Planes(Arc<Vec<u8>>),
    /// A picture a renderer handed over on this device (engine::Layers::held): one packed RGBA8 word per pixel, and a figure
    /// layer's Cover.
    Held(wgpu::Buffer, Option<Arc<Cover>>),
}

impl Decoded {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Decoded::Packed(v) | Decoded::Sized(v, _) => bytemuck::cast_slice(v),
            Decoded::Figure(v, _) => v,
            Decoded::Floats(v) => bytemuck::cast_slice(v),
            Decoded::Planes(v) => v,
            Decoded::Held(..) => &[],
        }
    }

    /// A figure layer's Cover (None: another input).
    pub fn cover(&self) -> Option<&Cover> {
        match self {
            Decoded::Figure(_, c) => Some(c),
            Decoded::Held(_, c) => c.as_deref(),
            _ => None,
        }
    }
}

/// Where a figure layer covers anything, from its luma bytes (what the unpack kernels widen by the 1/255 table): each
/// row's and each column's largest byte, and a bit per pixel set where the byte is 1 or more. The boxes the masked
/// remaps and the collages cut by come from it, and the support of a figure carried by an affine map that keeps the
/// axes (figure::carried_support), with no reading back.
pub struct Cover {
    w: u32,
    h: u32,
    rows: Vec<u8>,
    cols: Vec<u8>,
    /// Row by row, `stride` words a row: bit x % 64 of word x / 64.
    bits: Vec<u64>,
    stride: usize,
}

impl Cover {
    /// Where the luma bytes `px`, rows `pitch` bytes apart, cover anything of a `w` x `h` layer.
    pub fn new(px: &[u8], pitch: usize, w: u32, h: u32) -> Cover {
        let (wu, hu) = (w as usize, h as usize);
        let stride = wu.div_ceil(64);
        let mut rows = vec![0u8; hu];
        let mut cols = vec![0u8; wu];
        let mut bits = vec![0u64; stride * hu];
        for (y, row) in px.chunks(pitch).map(|r| &r[..wu]).enumerate().take(hu) {
            let mut most = 0u8;
            for (word, run) in bits[y * stride..(y + 1) * stride].iter_mut().zip(row.chunks(64)) {
                let mut b = 0u64;
                for (i, &v) in run.iter().enumerate() {
                    b |= ((v != 0) as u64) << i;
                    most = most.max(v);
                }
                *word = b;
            }
            for (m, &v) in cols.iter_mut().zip(row) {
                *m = (*m).max(v);
            }
            rows[y] = most;
        }
        Cover { w, h, rows, cols, bits, stride }
    }

    /// The layer's size (w, h).
    pub fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }

    /// The box (x0, y0, x1, y1; x1, y1 past it) of the pixels whose byte is `t` or more; None when there are none.
    pub fn bbox(&self, t: u8) -> Option<[u32; 4]> {
        let x0 = self.cols.iter().position(|&v| v >= t)? as u32;
        let x1 = self.cols.iter().rposition(|&v| v >= t)? as u32 + 1;
        let y0 = self.rows.iter().position(|&v| v >= t)? as u32;
        let y1 = self.rows.iter().rposition(|&v| v >= t)? as u32 + 1;
        Some([x0, y0, x1, y1])
    }

    /// Row `y`'s bits (byte 1 or more).
    pub fn row_bits(&self, y: usize) -> &[u64] {
        &self.bits[y * self.stride..(y + 1) * self.stride]
    }
}

/// The smallest byte whose value in `levels` (the 1/255 table, rising) is over `cut`: a packed input's sample stands
/// for more than `cut` exactly when its byte is at least this. None when none is.
pub fn first_over(levels: &[f32], cut: f32) -> Option<u8> {
    levels.iter().position(|&v| v > cut).map(|b| b as u8)
}

// ---------------------------------------------------------------------------------------------------- caches
/// Least recently used values by key, at most `cap` bytes of them (each value's size given when it is put).
struct Lru<K, V> {
    cap: usize,
    used: usize,
    map: HashMap<K, (V, usize)>,
    order: VecDeque<K>,
}

impl<K: Eq + Hash + Clone, V: Clone> Lru<K, V> {
    fn new(cap: usize) -> Self {
        Lru { cap, used: 0, map: HashMap::new(), order: VecDeque::new() }
    }

    fn get(&mut self, k: &K) -> Option<V> {
        let v = self.map.get(k)?.0.clone();
        if let Some(i) = self.order.iter().position(|x| x == k) {
            let key = self.order.remove(i).unwrap();
            self.order.push_back(key);
        }
        Some(v)
    }

    fn clear(&mut self) {
        (self.used, self.map, self.order) = (0, HashMap::new(), VecDeque::new());
    }

    fn put(&mut self, k: K, v: V, bytes: usize) {
        if let Some((_, b)) = self.map.remove(&k) {
            self.used -= b;
            self.order.retain(|x| x != &k);
        }
        while self.used + bytes > self.cap {
            let Some(old) = self.order.pop_front() else { break };
            if let Some((_, b)) = self.map.remove(&old) {
                self.used -= b;
            }
        }
        self.used += bytes;
        self.map.insert(k.clone(), (v, bytes));
        self.order.push_back(k);
    }
}

/// Decoded PNGs kept for the jobs after (an echo's, a slitscan's earlier frames, a figure layer several ops read).
const DECODED_BYTES: usize = 512 << 20;
/// Uploaded inputs kept on the GPU: a few frames' worth (24 packed inputs of 1080p: a stack's layers and plates for
/// the frames after).
const UPLOADED_BYTES: usize = 192 << 20;

static DECODED: Mutex<Option<Lru<Input, Arc<Decoded>>>> = Mutex::new(None);

/// When a file was last written, and its size.
type Stamp = (Option<std::time::SystemTime>, u64);

/// The stamp each file was last read with, and how many times one read before has been found written anew since: what is kept of
/// it is another picture's then.
static WRITTEN: Mutex<Option<HashMap<String, Stamp>>> = Mutex::new(None);
static REWRITTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the file of `path` is another than the one last read there.
fn rewritten(path: &str) -> bool {
    let now = std::fs::metadata(path).map_or((None, 0), |m| (m.modified().ok(), m.len()));
    let mut stamps = WRITTEN.lock().unwrap();
    let old = match stamps.get_or_insert_default().get_mut(path) {
        Some(s) => std::mem::replace(s, now),
        None => {
            stamps.get_or_insert_default().insert(path.to_owned(), now);
            now
        }
    };
    let anew = old != now;
    if anew {
        REWRITTEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    anew
}

/// Read `input` (`w` x `h` the output's size), through the decode cache.
pub fn read(input: &Input, w: u32, h: u32) -> Result<Arc<Decoded>> {
    match input {
        Input::Png(file, _) | Input::Kept { path: file, .. } => {
            if rewritten(file) {
                // every reading of it goes: as a picture, as a layer
                if let Some(kept) = DECODED.lock().unwrap().as_mut() {
                    kept.clear();
                }
            }
            if let Some(got) = DECODED.lock().unwrap().get_or_insert_with(|| Lru::new(DECODED_BYTES)).get(input) {
                return Ok(got);
            }
            let t0 = std::time::Instant::now();
            let got = Arc::new(match input {
                Input::Png(path, Kind::Luma) => {
                    let px = pngio::read_luma(std::path::Path::new(path), w, h)?;
                    let cover = Cover::new(&px, w as usize, w, h);      // on the reader's thread, beside the bytes
                    Decoded::Figure(px, cover)
                }
                Input::Png(path, Kind::Own) => {
                    let (px, size) = pngio::read_own(std::path::Path::new(path))?;
                    Decoded::Sized(px, size)
                }
                Input::Png(path, kind) => Decoded::Packed(pngio::read(std::path::Path::new(path), w, h, *kind)?),
                Input::Kept { path, count } => Decoded::Floats(floats(path, *count)?),
                Input::F32 { .. } | Input::Rgb { .. } | Input::Made { .. } | Input::Clip { .. } => unreachable!(),
            });
            if std::env::var_os("MKR_POST_PROFILE").is_some() {
                let what = if matches!(input, Input::Png(..)) { "png" } else { "kept" };
                eprintln!("profile read {what} {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            let bytes = got.bytes().len();
            DECODED.lock().unwrap().get_or_insert_with(|| Lru::new(DECODED_BYTES)).put(input.clone(), got.clone(), bytes);
            Ok(got)
        }
        Input::Clip { source, index } => Ok(Arc::new(Decoded::Planes(clip::read(source, *index)?))),
        Input::F32 { path, count } => {
            let got = floats(path, *count)?;
            std::fs::remove_file(path).ok();
            Ok(Arc::new(Decoded::Floats(got)))
        }
        Input::Made { by, size } => Ok(Arc::new(Decoded::Packed(rgb24(&by.0.rgb()?, *size)?))),
        Input::Rgb { path, size, keep } => {
            let bytes = std::fs::read(path).with_context(|| format!("{path}: cannot read"))?;
            let got = rgb24(&bytes, *size).with_context(|| path.clone())?;
            if !keep {
                std::fs::remove_file(path).ok();
            }
            Ok(Arc::new(Decoded::Packed(got)))
        }
    }
}

/// An rgb24 picture (w x h) as packed RGBA8 words, alpha 255.
fn rgb24(bytes: &[u8], [w, h]: [u32; 2]) -> Result<Vec<u32>> {
    let (w, h) = (w as usize, h as usize);
    if bytes.len() != w * h * 3 {
        bail!("{} bytes, not a {w}x{h} rgb24 picture", bytes.len());
    }
    Ok(pngio::pack(bytes, w * 3, w, h, 3, Kind::Picture))
}

/// `count` float32 (little endian) from the file at `path`.
fn floats(path: &str, count: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("{path}: cannot read"))?;
    if bytes.len() != count * 4 {
        bail!("{path}: {} bytes, not {count} float32", bytes.len());
    }
    Ok(bytemuck::pod_collect_to_vec(&bytes))
}

/// What the ops share across frames: their kernels (compiled once, when first drawn, with their entry points' names),
/// scratch buffers (kept for the frames after, grown as needed), the inputs already on the GPU, and the pictures an
/// effect holds from frame to frame (a mosh's), each with the frame it is of.
pub struct Resources {
    kernels: Mutex<HashMap<(&'static str, &'static str), wgpu::ComputePipeline>>,
    names: Mutex<HashMap<wgpu::ComputePipeline, &'static str>>,
    scratch: Mutex<HashMap<(&'static str, usize), wgpu::Buffer>>,
    /// Uploads, each with the address of the reading it is of; and the count of files written anew they are good for.
    uploaded: Mutex<Lru<Input, (wgpu::Buffer, usize)>>,
    rewritten: std::sync::atomic::AtomicU64,
    held: Mutex<HashMap<String, (Option<i64>, wgpu::Buffer)>>,
    /// The box of what a kept picture covers (None: nothing), by the picture's key.
    boxes: Mutex<HashMap<String, Option<[u32; 4]>>>,
    /// MKR_POST_PROFILE=passes: a timestamp after every pass, named by its kernel's entry point.
    passes: bool,
}

impl Default for Resources {
    fn default() -> Self {
        Resources {
            kernels: Mutex::new(HashMap::new()),
            names: Mutex::new(HashMap::new()),
            scratch: Mutex::new(HashMap::new()),
            uploaded: Mutex::new(Lru::new(UPLOADED_BYTES)),
            rewritten: Default::default(),
            held: Mutex::new(HashMap::new()),
            boxes: Mutex::new(HashMap::new()),
            passes: std::env::var("MKR_POST_PROFILE").is_ok_and(|v| v == "passes"),
        }
    }
}

// ---------------------------------------------------------------------------------------------------- drawing
/// What an op draws with: the device, the frame's command encoder, the pictures (one vec4<f32> per pixel, rgb and a
/// fourth component the kernels leave alone) and the shared resources.
pub struct Ctx<'a> {
    pub gpu: &'a Gpu,
    pub enc: &'a mut mkr_card::Frame,
    pub w: u32,
    pub h: u32,
    /// The picture as it reaches the op.
    pub src: &'a wgpu::Buffer,
    /// A picture buffer of the same size to draw into.
    pub dst: &'a wgpu::Buffer,
    /// 256 floats, v / 255 as numpy makes it: what an 8-bit sample of a packed input stands for (`levels` on the
    /// CPU, rising).
    pub lut: &'a wgpu::Buffer,
    pub levels: &'a [f32],
    pub res: &'a Resources,
    /// MKR_POST_PROFILE: the frame's timestamp queries and what each one written so far closes (`mark`).
    pub stamps: Option<(&'a wgpu::QuerySet, &'a mut Vec<String>)>,
    /// The frame's inputs already on the GPU, uploaded by the thread that read them (engine::Inputs::staged).
    pub staged: &'a HashMap<Input, wgpu::Buffer>,
}

/// Timestamps a frame may write under MKR_POST_PROFILE (the rest of a frame with more steps goes untimed).
pub const STAMPS: u32 = 2048;

impl Ctx<'_> {
    /// The pipeline of entry point `entry` of the kernel source `src` (shaders/fx_<kind>.wgsl), compiled once.
    pub fn kernel(&self, name: &'static str, src: &str, entry: &'static str) -> wgpu::ComputePipeline {
        self.res.kernels.lock().unwrap().entry((name, entry)).or_insert_with(|| {
            let k = self.gpu.kernel(name, src, entry);
            self.res.names.lock().unwrap().insert(k.clone(), entry);
            k
        }).clone()
    }

    /// A storage buffer of at least `bytes` known by `label` (one label per buffer an op needs at once), kept for the
    /// frames after; its contents are whatever the last user left.
    pub fn scratch(&self, label: &'static str, bytes: u64) -> wgpu::Buffer {
        self.scratch_at(label, 0, bytes)
    }

    /// The `i`th of the scratch buffers known by `label` (an op that needs a varying number of them at once).
    pub fn scratch_at(&self, label: &'static str, i: usize, bytes: u64) -> wgpu::Buffer {
        let mut pool = self.res.scratch.lock().unwrap();
        if let Some(b) = pool.get(&(label, i))
            && b.size() >= bytes {
                return b.clone();
            }
        let b = self.gpu.storage(label, bytes);
        pool.insert((label, i), b.clone());
        b
    }

    /// The scratch buffers known by `label` given back once the GPU is done with them.
    pub fn let_go(&self, label: &'static str) {
        self.res.scratch.lock().unwrap().retain(|(l, _), _| *l != label);
    }

    /// The picture known by `key` an effect holds from frame to frame (`bytes` long) and the frame it is of (None:
    /// none yet, or a picture of another size).
    pub fn held(&self, key: &str, bytes: u64) -> (wgpu::Buffer, Option<i64>) {
        let mut pool = self.res.held.lock().unwrap();
        if let Some((frame, b)) = pool.get(key)
            && b.size() == bytes.max(16) {
                return (b.clone(), *frame);
            }
        let b = self.gpu.storage(key, bytes);
        pool.insert(key.to_owned(), (None, b.clone()));
        (b, None)
    }

    /// Let go of the kept pictures whose key begins with `with`, but for those `keep` says, once there are more than `most`.
    pub fn release(&self, with: &str, most: usize, keep: impl Fn(&str) -> bool) {
        let mut pool = self.res.held.lock().unwrap();
        if pool.keys().filter(|k| k.starts_with(with)).count() > most {
            pool.retain(|k, _| !k.starts_with(with) || keep(k));
        }
    }

    /// Say which frame the picture `key` holds is of now.
    pub fn hold(&self, key: &str, frame: i64) {
        if let Some(entry) = self.res.held.lock().unwrap().get_mut(key) {
            entry.0 = Some(frame);
        }
    }

    /// `input` on the GPU (as `decoded` holds it): uploaded once while it stays in the cache (a PNG), or for this frame
    /// (floats Python wrote for it); by the thread that read it where it did (`staged`). A figure layer goes over as
    /// its luma bytes and is widened here, in the frame's work, to the packed words the kernels read (the byte in r, g
    /// and b, alpha 255: pngio::Kind::Luma's).
    pub fn upload(&mut self, input: &Input, decoded: &Decoded) -> wgpu::Buffer {
        if let Decoded::Held(words, _) = decoded {
            return words.clone();
        }
        let cached = matches!(input, Input::Png(..) | Input::Kept { .. });
        let own = std::ptr::from_ref(decoded) as usize;
        if cached {
            // of this very reading: while it is held its address is nobody else's, and a file written anew lets go of them all
            let count = REWRITTEN.load(std::sync::atomic::Ordering::SeqCst);
            if self.res.rewritten.swap(count, std::sync::atomic::Ordering::SeqCst) != count {
                self.res.uploaded.lock().unwrap().clear();
            }
            if let Some((b, of)) = self.res.uploaded.lock().unwrap().get(input)
                && of == own {
                    return b;
                }
        }
        if let Some(b) = self.staged.get(input) {
            if cached {
                self.res.uploaded.lock().unwrap().put(input.clone(), (b.clone(), own), b.size() as usize);
            }
            return b.clone();
        }
        let b = match decoded {
            Decoded::Figure(luma, _) => {
                let n = luma.len() as u32;
                let bytes = self.gpu.storage_init("luma", luma);
                let wide = self.gpu.storage("input", n as u64 * 4);
                let k = self.kernel("unpack", UNPACK, "widen_luma");
                let u = self.gpu.uniform(bytemuck::bytes_of(&[n, 0u32, 0, 0]));
                self.pass(&k, &[(0, &u), (1, &bytes), (6, &wide)], (n.div_ceil(4).div_ceil(256), 1));
                wide
            }
            _ => self.gpu.storage_init("input", decoded.bytes()),
        };
        if cached {
            self.res.uploaded.lock().unwrap().put(input.clone(), (b.clone(), own), b.size() as usize);
        }
        b
    }

    /// A uniform buffer holding `v` (a pass's parameters).
    pub fn uniform<T: Pod>(&self, v: &T) -> wgpu::Buffer {
        self.gpu.uniform(bytemuck::bytes_of(v))
    }

    /// A storage buffer holding `data` for this frame (a table of parameters).
    pub fn table<T: Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        self.gpu.storage_init(label, bytemuck::cast_slice(data))
    }

    /// One dispatch of `pipeline` over `groups` with the buffers `bind` (binding number, buffer) in its group 0
    /// (MKR_POST_PROFILE=passes: a timestamp after it, `k_<entry point>`).
    pub fn pass(&mut self, pipeline: &wgpu::ComputePipeline, bind: &[(u32, &wgpu::Buffer)], groups: (u32, u32)) {
        self.dispatch(pipeline, bind, Dispatch::Groups(groups.0, groups.1));
    }

    /// One dispatch of `pipeline` as `how` says (a count, or one a kernel before it wrote), as `pass`.
    pub fn dispatch(&mut self, pipeline: &wgpu::ComputePipeline, bind: &[(u32, &wgpu::Buffer)], how: Dispatch) {
        self.gpu.dispatch(self.enc, pipeline, bind, how);
        if self.res.passes && self.stamps.is_some() {
            let name = self.res.names.lock().unwrap().get(pipeline).copied().unwrap_or("?");
            self.mark(&format!("k_{name}"));
        }
    }

    /// A buffer of `n` indirect dispatches known by `label` (Gpu::dispatches), kept for the frames after.
    pub fn dispatches(&self, label: &'static str, n: u64) -> wgpu::Buffer {
        let mut pool = self.res.scratch.lock().unwrap();
        if let Some(b) = pool.get(&(label, usize::MAX))
            && b.size() >= 12 * n {
                return b.clone();
            }
        let b = self.gpu.dispatches(label, n);
        pool.insert((label, usize::MAX), b.clone());
        b
    }

    /// Workgroups of 16 x 16 covering the picture.
    pub fn tiles(&self) -> (u32, u32) {
        tiles(self.w, self.h)
    }

    /// With MKR_POST_PROFILE: a GPU timestamp closing a stage of an op (`what`), reported with the frame's others;
    /// nothing otherwise.
    pub fn mark(&mut self, what: &str) {
        if let Some((set, marks)) = &mut self.stamps
            && (marks.len() as u32) < STAMPS {
                self.enc.write_timestamp(set, marks.len() as u32);
                marks.push(what.replace(' ', "_"));
            }
    }

    /// The first `bytes` of `buf` as the GPU has them once everything encoded so far has run: what was encoded is
    /// submitted and waited for (a frame's work that depends on what the GPU found, a figure's box), and the frame's
    /// encoding goes on in a new encoder.
    pub fn read_back(&mut self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read_back"),
            size: bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.gpu.card.flush(self.enc);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        self.gpu.device.poll(wgpu::PollType::wait_indefinitely()).context("GPU wait")?;
        rx.recv().context("GPU read back")?.context("GPU read back")?;
        let out = slice.get_mapped_range().context("GPU read back")?[..bytes as usize].to_vec();
        staging.unmap();
        Ok(out)
    }

    /// Copy the picture as it reaches the op into `dst` (an op that draws over part of it).
    pub fn copy_src_to_dst(&mut self) {
        let bytes = self.w as u64 * self.h as u64 * 16;
        self.enc.copy_buffer_to_buffer(self.src, 0, self.dst, 0, bytes);
    }
}

/// Clip frames staged last (their planes only read on the GPU), with the device they are on: the frames after that
/// show the same clip frame (a 30 fps clip in a 60 fps video shows each twice) bind the buffer again instead of
/// uploading 12 MB more of a 4K frame.
static STAGED_CLIPS: Mutex<std::collections::VecDeque<(wgpu::Device, Input, wgpu::Buffer)>> =
    Mutex::new(std::collections::VecDeque::new());
/// How many: a few frames' worth of the clips on the GPU at once.
const STAGED_CLIPS_KEPT: usize = 8;

/// The clip frames staged so far let go of: wgpu's devices of two instances compare equal, so those of a device before would be
/// taken for the new one's.
pub fn forget_staged() {
    STAGED_CLIPS.lock().unwrap().clear();
}

thread_local! {
    static APART: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `draw`, on a device of its own beside the one the film is drawn on: what this thread stages meanwhile neither comes from
/// STAGED_CLIPS nor stays there.
pub fn apart<R>(draw: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            APART.set(self.0);
        }
    }
    let _back = Back(APART.replace(true));
    draw()
}

/// What the reader of a frame's files uploads for its ops on `device` (engine::Files), so the thread that submits the
/// frame only binds it: every input but a figure layer (widened on the GPU by Ctx::upload) and a file kept for many
/// frames (a sticker tile, a lattice: on the GPU from frame to frame), each once; a clip frame staged for a frame
/// before is bound again (STAGED_CLIPS).
pub fn stage(device: &wgpu::Device, inputs: Vec<(Input, Arc<Decoded>)>) -> HashMap<Input, wgpu::Buffer> {
    use rayon::prelude::*;
    use wgpu::util::DeviceExt;
    let shared = !APART.get();
    let wanted: HashMap<Input, Arc<Decoded>> = inputs.into_iter()
        .filter(|(i, d)| !matches!(i, Input::Kept { .. }) && !matches!(**d, Decoded::Held(..)) && d.cover().is_none())
        .collect();
    wanted.into_par_iter()
        .map(|(i, d)| {
            let clip = shared && matches!(i, Input::Clip { .. });
            if clip {
                let kept = STAGED_CLIPS.lock().unwrap();
                if let Some((_, _, b)) = kept.iter().find(|(dev, k, _)| dev == device && *k == i) {
                    return (i, b.clone());
                }
            }
            let b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("input"),
                contents: d.bytes(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            });
            if clip {
                let mut kept = STAGED_CLIPS.lock().unwrap();
                kept.push_back((device.clone(), i.clone(), b.clone()));
                while kept.len() > STAGED_CLIPS_KEPT {
                    kept.pop_front();
                }
            }
            (i, b)
        })
        .collect()
}
