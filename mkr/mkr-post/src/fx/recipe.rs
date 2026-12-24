//! recipe: a picture made of general steps, and nothing about any particular effect: shapes drawn as OpenCV draws them,
//! a picture read through a map, a blur, a resize, small pictures placed and turned, a formula worked out at every pixel
//! (a blend, a look-up in a ramp, a grain, a warp are formulas), other ops on one of its planes. An effect whose op builds
//! a recipe has no shader of its own; a recipe can as well come from a file. Planes are named; "in" is the picture as it
//! reaches the op (never written), "out" what it leaves. Every plane is one vec4<f32> a pixel (a coverage in all four).

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::lines::{self, Shape};
use super::warp::warp_box;
use super::{Ctx, Decoded, Drawn, Effect, Input, Op};
use crate::pngio::Kind;

pub type Name = Cow<'static, str>;

/// A file a recipe reads, in the order its `Read` steps count them.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum File {
    /// A picture of the frame's size.
    Picture(String),
    /// A layer of the frame's size read as a coverage (its luma).
    Cover(String),
    /// Raw float32 RGBA of a size, kept for the run.
    Floats(String, [u32; 2]),
}

impl File {
    pub fn input(&self) -> Input {
        match self {
            File::Picture(p) => Input::Png(p.clone(), Kind::Picture),
            File::Cover(p) => Input::Png(p.clone(), Kind::Luma),
            File::Floats(p, [w, h]) => Input::Kept { path: p.clone(), count: (w * h * 4) as usize },
        }
    }
}

/// Something drawn on a coverage, in px, as OpenCV draws it antialiased (LINE_AA, 4 fractional bits); `v` 0..1.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Form {
    /// Lines through the points, whole px wide.
    Path { points: Vec<[f64; 2]>, closed: bool, width: f64, #[serde(default = "one")] v: f64 },
    /// A filled convex polygon.
    Fill { points: Vec<[f64; 2]>, #[serde(default = "one")] v: f64 },
    Disc { at: [f64; 2], radius: f64, #[serde(default = "one")] v: f64 },
    /// A circle's line, whole px wide.
    Ring { at: [f64; 2], radius: f64, width: f64, #[serde(default = "one")] v: f64 },
}

fn one() -> f64 {
    1.0
}

const SUB: u32 = 4;

impl Form {
    fn shapes(&self, off: [f64; 2], out: &mut Vec<Shape>) {
        let q = |v: f64| (v * (1 << SUB) as f64).round_ties_even() as i64;
        let p = |p: &[f64; 2]| [q(p[0] - off[0]), q(p[1] - off[1])];
        let b = |v: f64| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as i64;
        match self {
            Form::Path { points, closed, width, v } => {
                let t = (width.round_ties_even() as i64).max(1);
                let pts: Vec<[i64; 2]> = points.iter().map(p).collect();
                lines::path(&pts, *closed, t, b(*v), out);
            }
            Form::Fill { points, v } => out.push(Shape::Convex(points.iter().map(p).collect(), b(*v) as u8)),
            Form::Disc { at, radius, v } => out.push(Shape::Disc(p(at), q(*radius).max(1), b(*v) as u8)),
            Form::Ring { at, radius, width, v } => {
                let pts = lines::circle(p(at), q(*radius), SUB);
                lines::path(&pts, false, (width.round_ties_even() as i64).max(1), b(*v), out);
            }
        }
    }
}

/// How a picture is brought to another size.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum By {
    Area,
    Linear,
    Cubic,
}

/// What lies past a plane's edge.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Past {
    Nothing,
    Edge,
    Mirror,
    MirrorOnce,
}

impl Past {
    fn code(self) -> u32 {
        match self {
            Past::Nothing => 0,
            Past::Edge => 1,
            Past::Mirror => 2,
            Past::MirrorOnce => 4,
        }
    }
}

/// One small picture placed: which plane, the map from its px to the frame's ([a, b, x, c, d, y]) and its opacity.
#[derive(Debug, Clone, Deserialize)]
pub struct Placed {
    pub sprite: usize,
    pub m: [f64; 6],
    #[serde(default = "one")]
    pub alpha: f64,
}

/// One step. `size` is the written plane's (None: the frame's), `area` the box of it a step works on (x0, y0, x1, y1).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case")]
pub enum Step {
    /// The recipe's `file`th file as a plane.
    Read { file: usize, to: Name },
    /// Numbers as a plane (a ramp, a lattice of noise, a small picture).
    Put { to: Name, size: [u32; 2], data: Vec<[f32; 4]> },
    Fill { to: Name, #[serde(default)] size: Option<[u32; 2]>, color: [f32; 4] },
    Copy { from: Name, to: Name },
    /// `forms` drawn one after another on an empty coverage. `at` is the frame px of its first pixel.
    Draw { to: Name, #[serde(default)] size: Option<[u32; 2]>, #[serde(default)] at: [i32; 2], forms: Vec<Form> },
    Blur { plane: Name, sigma: [f64; 2], past: Past },
    Resize { from: Name, to: Name, size: [u32; 2], by: By },
    /// `from` carried by the map [a, b, x, c, d, y] from its px to `to`'s.
    Warp { from: Name, to: Name, #[serde(default)] size: Option<[u32; 2]>, m: [f64; 6], past: Past },
    /// Pictures (premultiplied, their coverage in the fourth) laid over `on` one after another.
    Sprites { on: Name, from: Vec<Name>, laid: Vec<Placed> },
    /// `code`, WGSL that returns the pixel: `p` its place, `old` what was there; NAME(ivec2) reads a plane of `reads` (its
    /// edge repeated), NAME_at(vec2) between its px, NAME_in(vec2) the same with nothing past its edge, NAME_cubic(vec2) a smooth curve through its px; `values` by name.
    Formula { to: Name, #[serde(default)] size: Option<[u32; 2]>, #[serde(default)] area: Option<[u32; 4]>, #[serde(default)] reads: Vec<Name>,
              #[serde(default)] values: Vec<(Name, f32)>, code: Name },
    /// The pixels of `on` where `hole` is over 0, all within `area`, filled from their rims `radius` px round as OpenCV's
    /// inpaint does it (Telea): one pixel after another, so the box is read back and filled on the CPU.
    Heal { on: Name, hole: Name, area: [u32; 4], radius: f64 },
    /// The picture a `hold` op kept under `key` on frame `frame` (fx/columns.rs).
    Kept { key: String, frame: i64, to: Name },
    /// A colour spreading over a plane from a point of it.
    Pour(Pour),
    /// Ops drawn on a plane as on a frame of its size; `first`, which of the inputs is their first (None: the one after those of
    /// the ops before).
    Ops { on: Name, ops: Vec<Op>, #[serde(default)] first: Option<usize> },
    /// The planes named are kept for the frames after under `key` (which says all they depend on), and `steps` that make
    /// them run only when they are not there.
    Once { key: String, planes: Vec<(Name, [u32; 2])>, steps: Vec<Step> },
    /// From here on a plane is the given one of that number (`run`).
    #[serde(skip)]
    Given(usize),
}

/// The region of plane `of` round `at` (px) whose colours are within `tolerance` (0..1 a channel) of the one there, specks in
/// it closed, as far as it has `spread` (0..1) from there: a coverage in plane `to`. Its front is `front` px wide and
/// wanders, by waves of `phase`. A flood goes one pixel after another, so the plane is read back and filled on the CPU.
#[derive(Debug, Clone, Deserialize)]
pub struct Pour {
    pub of: Name,
    pub to: Name,
    pub at: [f64; 2],
    pub tolerance: f64,
    pub spread: f64,
    pub front: f64,
    pub phase: [f64; 3],
}

impl Pour {
    fn cover(&self, pic: &[[u8; 3]], w: usize, h: usize) -> Vec<f32> {
        const WANDER: f32 = 0.14;
        let [x0, y0] = [0, 1].map(|i| self.at[i].round_ties_even() as usize);
        let tol = (self.tolerance * 255.0).floor() as i32;
        let own = pic[y0 * w + x0];
        let like = |i: usize| (0..3).all(|c| (i32::from(pic[i][c]) - i32::from(own[c])).abs() <= tol);
        let mut on = vec![false; w * h];
        let mut todo = vec![y0 * w + x0];
        on[y0 * w + x0] = true;
        while let Some(i) = todo.pop() {
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then_some(i + 1), (y > 0).then(|| i - w), (y + 1 < h).then_some(i + w)].into_iter().flatten() {
                if !on[j] && like(j) {
                    on[j] = true;
                    todo.push(j);
                }
            }
        }
        // specks closed by a round brush 5 px wide: grown, then shrunk
        let pass = |m: &[bool], v: bool| -> Vec<bool> {
            let near = |i: usize| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                (-2i64..=2).any(|dy| (-2i64..=2).filter(|dx| dy.abs() < 2 || *dx == 0).any(|dx| {
                    let (x, y) = (x + dx, y + dy);
                    x >= 0 && y >= 0 && x < w as i64 && y < h as i64 && m[y as usize * w + x as usize] == v
                }))
            };
            (0..m.len()).map(|i| if near(i) { v } else { !v }).collect()
        };
        let on = pass(&pass(&on, true), false);
        if self.spread >= 1.0 {
            return on.iter().map(|v| f32::from(u8::from(*v))).collect();
        }
        let from = [0, 1].map(|i| self.at[i] as f32);
        let off = |i: usize| ((i % w) as f32 - from[0], (i / w) as f32 - from[1]);
        let reach = f64::from((0..on.len()).filter(|i| on[*i]).map(|i| off(i).0.hypot(off(i).1)).fold(0.0, f32::max)) + self.front;
        on.iter().enumerate().map(|(i, v)| {
            if !v { return 0.0; }
            let (dx, dy) = off(i);
            let a = dy.atan2(dx);
            let wave = [3.0f32, 4.0, 5.0].iter().zip(self.phase).map(|(m, p)| (m * a + p as f32).sin() / m).sum::<f32>() / 1.2;
            let r = (self.spread * reach) as f32 * (1.0 + WANDER * (1.0 - self.spread as f32) * wave);
            ((r - dx.hypot(dy)) / self.front as f32 + 0.5).clamp(0.0, 1.0)
        }).collect()
    }
}

/// A recipe as an op.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Recipe {
    #[serde(default)]
    pub files: Vec<File>,
    pub steps: Vec<Step>,
    /// Whose formulas they are, when they are a project's own: any one of them may take any time at all.
    #[serde(default)]
    pub of: Option<String>,
}

impl Effect for Recipe {
    fn called(&self) -> String {
        self.of.clone().unwrap_or_else(|| "an effect".into())
    }

    fn inputs(&self) -> Vec<Input> {
        let mut v: Vec<Input> = self.files.iter().map(File::input).collect();
        ops_of(&self.steps, &mut |op| v.extend(op.effect().inputs()));
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let ours = THEIRS.replace(self.of.is_some());
        let done = run(cx, &self.files, &self.steps, inputs, &[]);
        THEIRS.set(ours);
        done.map(|()| Drawn::Dst)
    }
}

fn ops_of(steps: &[Step], see: &mut impl FnMut(&Op)) {
    for s in steps {
        match s {
            Step::Ops { ops, .. } => ops.iter().for_each(&mut *see),
            Step::Once { steps, .. } => ops_of(steps, see),
            _ => {}
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
}

thread_local! {
    /// How deep a recipe runs inside another's `Ops`: each has scratch planes of its own.
    static DEPTH: Cell<usize> = const { Cell::new(0) };
    /// Whether the formulas drawn now are a project's own (Recipe::of).
    static THEIRS: Cell<bool> = const { Cell::new(false) };
}
pub(super) const PLANES: [&str; 4] = ["recipe.0", "recipe.1", "recipe.2", "recipe.3"];

struct Run<'f> {
    files: &'f [File],
    inputs: &'f [Arc<Decoded>],
    /// How many of `inputs` the ops met so far have taken, past the files'.
    taken: usize,
    given: &'f [Given],
    planes: HashMap<Name, (wgpu::Buffer, [u32; 2])>,
    made: usize,
    depth: usize,
}

/// A plane's name, its buffer and its size.
pub type Given = (Name, wgpu::Buffer, [u32; 2]);

/// `steps` run on the GPU: from `cx.src` ("in") into `cx.dst` ("out"); `inputs` those of `files`, then of the ops; `given`
/// planes of the caller's (kept from frame to frame), each there from its `Step::Given` on.
pub fn run(cx: &mut Ctx, files: &[File], steps: &[Step], inputs: &[Arc<Decoded>], given: &[Given]) -> Result<()> {
    let depth = DEPTH.get();
    if depth >= PLANES.len() {
        bail!("recipe: ops inside ops more than {} deep", PLANES.len());
    }
    DEPTH.set(depth + 1);
    let size = [cx.w, cx.h];
    let mut r = Run { files, inputs, taken: files.len(), given, planes: HashMap::new(), made: 0, depth };
    r.planes.insert("in".into(), (cx.src.clone(), size));
    r.planes.insert("out".into(), (cx.dst.clone(), size));
    let done = r.steps(cx, steps);
    DEPTH.set(depth);
    done
}

impl Run<'_> {
    fn steps(&mut self, cx: &mut Ctx, steps: &[Step]) -> Result<()> {
        steps.iter().try_for_each(|s| self.step(cx, s))
    }

    fn get(&self, name: &Name) -> Result<(wgpu::Buffer, [u32; 2])> {
        self.planes.get(name).cloned().ok_or_else(|| anyhow!("recipe: no plane {name:?} yet"))
    }

    /// The plane to write: a new one, or the one there when it has that size.
    fn to(&mut self, cx: &Ctx, name: &Name, size: Option<[u32; 2]>) -> Result<(wgpu::Buffer, [u32; 2])> {
        let size = size.unwrap_or([cx.w, cx.h]);
        if name == "in" {
            bail!("recipe: \"in\" is the picture given: write another plane");
        }
        if let Some((b, s)) = self.planes.get(name) {
            if *s == size {
                return Ok((b.clone(), size));
            }
            if name == "out" {
                bail!("recipe: \"out\" is the frame's size, not {size:?}");
            }
        }
        let b = cx.scratch_at(PLANES[self.depth], self.made, plane_bytes(size[0], size[1]));
        self.made += 1;
        self.planes.insert(name.clone(), (b.clone(), size));
        Ok((b, size))
    }

    fn step(&mut self, cx: &mut Ctx, s: &Step) -> Result<()> {
        match s {
            Step::Read { file, to } => {
                let (f, d) = self.files.get(*file).zip(self.inputs.get(*file)).ok_or_else(|| anyhow!("recipe: no file {file}"))?;
                let up = cx.upload(&f.input(), d);
                match f {
                    File::Floats(_, size) => {
                        self.planes.insert(to.clone(), (up, *size));
                    }
                    _ => {
                        let (b, [w, h]) = self.to(cx, to, None)?;
                        figure::unpack(cx, &up, &b, w, h);
                    }
                }
            }
            Step::Put { to, size, data } => {
                if data.len() != (size[0] * size[1]) as usize {
                    bail!("recipe: {to:?} is {size:?}, with {} pixels", data.len());
                }
                self.planes.insert(to.clone(), (cx.table("recipe.put", data), *size));
            }
            Step::Fill { to, size, color } => {
                let c = *color;
                let values = [("r", c[0]), ("g", c[1]), ("b", c[2]), ("a", c[3])].map(|(n, v)| (Name::from(n), v));
                self.formula(cx, to, *size, None, &[], &values, "return vec4<f32>(r, g, b, a);")?;
            }
            Step::Copy { from, to } => {
                let (a, size) = self.get(from)?;
                let (b, _) = self.to(cx, to, Some(size))?;
                figure::copy(cx, &a, &b, size[0], size[1]);
            }
            Step::Draw { to, size, at, forms } => {
                let (b, [w, h]) = self.to(cx, to, *size)?;
                let mut shapes = Vec::new();
                forms.iter().for_each(|f| f.shapes(at.map(f64::from), &mut shapes));
                let mask = cx.scratch("recipe.mask", lines::mask_bytes(1, w, h));
                lines::shapes(cx, &[&shapes], SUB, (w, h), &mask);
                self.bytes(cx, &mask, &b, [w, h]);
            }
            Step::Blur { plane, sigma, past } => {
                let (b, [w, h]) = self.get(plane)?;
                let t = cx.scratch("kit.t", plane_bytes(w, h));
                match past {
                    Past::Edge if sigma[0] == sigma[1] => figure::blur_replicate(cx, &b, &b, &t, w, h, sigma[0]),
                    Past::MirrorOnce => figure::blur_xy(cx, &b, &b, &t, w, h, sigma[0], sigma[1]),
                    _ => bail!("recipe: a blur's edge is `edge` (one sigma) or `mirror_once`"),
                }
            }
            Step::Resize { from, to, size, by } => {
                let (a, s) = self.get(from)?;
                let (b, _) = self.to(cx, to, Some(*size))?;
                let (from, to) = ((s[0], s[1]), (size[0], size[1]));
                match by {
                    _ if from == to => figure::copy(cx, &a, &b, to.0, to.1),
                    By::Area => figure::resize_area(cx, &a, from, &b, to),
                    By::Linear => figure::resize_linear(cx, &a, from, &b, to),
                    By::Cubic => figure::resize_cubic(cx, &a, from, &b, to, (to.0 as f64 / from.0 as f64, to.1 as f64 / from.1 as f64)),
                }
            }
            Step::Warp { from, to, size, m, past } => {
                let (a, s) = self.get(from)?;
                let (b, d) = self.to(cx, to, *size)?;
                let m = figure::inverse(&m.map(|v| v as f32));
                warp_box(cx, &a, (s[0], s[1]), &b, [0, 0, d[0], d[1]], &m, past.code(), [0.0; 3]);
            }
            Step::Sprites { on, from, laid } => {
                for l in laid {
                    let name = from.get(l.sprite).ok_or_else(|| anyhow!("recipe: no sprite {}", l.sprite))?;
                    self.sprite(cx, on, name, l)?;
                }
            }
            Step::Formula { to, size, area, reads, values, code } => self.formula(cx, to, *size, *area, reads, values, code)?,
            Step::Heal { on, hole, area, radius } => self.heal(cx, on, hole, *area, *radius)?,
            Step::Kept { key, frame, to } => {
                let (b, at) = cx.held(key, plane_bytes(cx.w, cx.h));
                if at != Some(*frame) {
                    bail!("frame {frame} is not kept under {key} (it holds {at:?}): the pass did not draw it first");
                }
                if to == "out" {
                    let (out, _) = self.to(cx, to, None)?;
                    figure::copy(cx, &b, &out, cx.w, cx.h);
                } else {
                    self.planes.insert(to.clone(), (b, [cx.w, cx.h]));
                }
            }
            Step::Pour(p) => {
                let (b, [w, h]) = self.get(&p.of)?;
                let got = cx.read_back(&b, plane_bytes(w, h))?;
                let byte = |c: &[u8]| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let pic: Vec<[u8; 3]> = got.as_chunks::<16>().0.iter().map(|c| [byte(&c[..4]), byte(&c[4..8]), byte(&c[8..12])]).collect();
                let cover: Vec<[f32; 4]> = p.cover(&pic, w as usize, h as usize).into_iter().map(|v| [v; 4]).collect();
                self.planes.insert(p.to.clone(), (cx.table("recipe.put", &cover), [w, h]));
            }
            Step::Ops { on, ops, first } => {
                self.taken = first.unwrap_or(self.taken);
                let (b, size) = self.get(on)?;
                if on == "in" {
                    bail!("recipe: ops draw on a plane that may be written, not {on:?}");
                }
                let other = cx.scratch_at(PLANES[self.depth], self.made, plane_bytes(size[0], size[1]));
                self.made += 1;
                let pics = [b, other];
                let mut cur = 0;
                for op in ops {
                    let n = op.effect().inputs().len();
                    let mine = self.inputs.get(self.taken..self.taken + n).ok_or_else(|| anyhow!("recipe: an op's files are missing"))?;
                    self.taken += n;
                    let mut sub = Ctx { gpu: cx.gpu, enc: &mut *cx.enc, w: size[0], h: size[1], src: &pics[cur], dst: &pics[1 - cur],
                                        lut: cx.lut, levels: cx.levels, res: cx.res, stamps: None, staged: cx.staged };
                    if op.effect().draw(&mut sub, mine)? == Drawn::Dst {
                        cur = 1 - cur;
                    }
                }
                if cur == 1 {
                    figure::copy(cx, &pics[1], &pics[0], size[0], size[1]);
                }
            }
            Step::Given(i) => {
                let (n, b, s) = &self.given[*i];
                self.planes.insert(n.clone(), (b.clone(), *s));
            }
            Step::Once { key, planes, steps } => {
                let mut fresh = false;
                for (i, (name, size)) in planes.iter().enumerate() {
                    let (b, done) = cx.held(&format!("{key}/{i}"), plane_bytes(size[0], size[1]));
                    fresh |= done.is_none();
                    self.planes.insert(name.clone(), (b, *size));
                }
                if fresh {
                    self.steps(cx, steps)?;
                    (0..planes.len()).for_each(|i| cx.hold(&format!("{key}/{i}"), 0));
                }
            }
        }
        Ok(())
    }

    /// A byte mask as a plane, its value / 255 in all four.
    fn bytes(&self, cx: &mut Ctx, mask: &wgpu::Buffer, to: &wgpu::Buffer, [w, h]: [u32; 2]) {
        const SRC: &str = "struct D { w: u32, h: u32, x0: u32, y0: u32 }
            @group(0) @binding(0) var<uniform> P: D;
            @group(0) @binding(1) var<storage, read> m: array<u32>;
            @group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
            @compute @workgroup_size(16, 16)
            fn bytes(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x < P.w && id.y < P.h) {
                    let i = id.y * P.w + id.x;
                    dst[i] = vec4<f32>(f32(m[i]) / 255.0);
                }
            }";
        super::kit::pass(cx, ("recipe_bytes", SRC), "bytes", &Dims { w, h, x0: 0, y0: 0 }, &[(1, mask), (2, to)], (w, h));
    }

    fn heal(&mut self, cx: &mut Ctx, on: &Name, hole: &Name, [x0, y0, x1, y1]: [u32; 4], radius: f64) -> Result<()> {
        const SRC: &str = "struct D { w: u32, h: u32, x0: u32, y0: u32 }
            @group(0) @binding(0) var<uniform> P: D;
            @group(0) @binding(1) var<storage, read> hole: array<vec4<f32>>;
            @group(0) @binding(2) var<storage, read_write> pic: array<vec4<f32>>;
            @group(0) @binding(3) var<storage, read_write> box: array<u32>;
            @group(0) @binding(4) var<uniform> B: vec4<u32>;
            @compute @workgroup_size(16, 16)
            fn heal_out(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= B.x || id.y >= B.y) { return; }
                let i = (id.y + P.y0) * P.w + id.x + P.x0;
                let c = vec3<u32>(clamp(pic[i].xyz, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
                box[id.y * B.x + id.x] = c.x | (c.y << 8u) | (c.z << 16u) | (select(0u, 1u, hole[i].x > 0.0) << 24u);
            }
            @compute @workgroup_size(16, 16)
            fn heal_in(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= B.x || id.y >= B.y) { return; }
                let v = box[id.y * B.x + id.x];
                if ((v >> 24u) == 0u) { return; }
                let i = (id.y + P.y0) * P.w + id.x + P.x0;
                pic[i] = vec4<f32>(vec3<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u)) * (1.0 / 255.0), pic[i].w);
            }";
        let ((b, [w, h]), (m, s)) = (self.get(on)?, self.get(hole)?);
        if s != [w, h] || on == "in" {
            bail!("recipe: {on:?} healed in the holes of a plane of another size, or not a plane to write");
        }
        let (bw, bh) = (x1.min(w).saturating_sub(x0), y1.min(h).saturating_sub(y0));
        if bw == 0 || bh == 0 {
            return Ok(());
        }
        let bytes = bw as u64 * bh as u64 * 4;
        let words = cx.scratch("recipe.heal", bytes);
        let (d, u) = (Dims { w, h, x0, y0 }, cx.uniform(&[bw, bh, 0u32, 0]));
        super::kit::pass(cx, ("recipe_heal", SRC), "heal_out", &d, &[(1, &m), (2, &b), (3, &words), (4, &u)], (bw, bh));
        let got = cx.read_back(&words, bytes)?;
        let hole: Vec<bool> = got.as_chunks::<4>().0.iter().map(|c| c[3] > 0).collect();
        let mut pic: Vec<[u8; 3]> = got.as_chunks::<4>().0.iter().map(|c| [c[0], c[1], c[2]]).collect();
        super::cv::fill(&mut pic, &hole, bw as usize, bh as usize, radius);
        let back: Vec<[u8; 4]> = pic.iter().zip(&hole).map(|(c, h)| [c[0], c[1], c[2], *h as u8]).collect();
        let words = cx.table("recipe.healed", &back);
        super::kit::pass(cx, ("recipe_heal", SRC), "heal_in", &d, &[(2, &b), (3, &words), (4, &u)], (bw, bh));
        Ok(())
    }

    fn sprite(&mut self, cx: &mut Ctx, on: &Name, from: &Name, l: &Placed) -> Result<()> {
        let (mut name, mut s) = (from.clone(), self.get(from)?.1);
        let mut m = l.m;
        // shrunk by area first where it is laid much smaller (framefx.warp_spec)
        let k = (m[0] * m[4] - m[1] * m[3]).abs().sqrt();
        if k < 0.75 {
            let small = s.map(|n| (n as f64 * k).round_ties_even().max(1.0) as u32);
            let r = [small[0] as f64 / s[0] as f64, small[1] as f64 / s[1] as f64];
            let o = [0.5 / r[0] - 0.5, 0.5 / r[1] - 0.5];
            m = [m[0] / r[0], m[1] / r[1], m[2] + m[0] * o[0] + m[1] * o[1], m[3] / r[0], m[4] / r[1], m[5] + m[3] * o[0] + m[4] * o[1]];
            let to = Name::from(format!("{from}@{}x{}", small[0], small[1]));
            if !self.planes.contains_key(&to) {
                self.step(cx, &Step::Resize { from: from.clone(), to: to.clone(), size: small, by: By::Area })?;
            }
            (name, s) = (to, small);
        }
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for (x, y) in [(-1.0, -1.0), (s[0] as f64, -1.0), (-1.0, s[1] as f64), (s[0] as f64, s[1] as f64)] {
            let q = [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]];
            b = [b[0].min(q[0]), b[1].min(q[1]), b[2].max(q[0]), b[3].max(q[1])];
        }
        let size = self.get(on)?.1;
        let area = [b[0].floor().max(0.0) as u32, b[1].floor().max(0.0) as u32, (b[2].ceil() + 1.0).clamp(0.0, size[0] as f64) as u32,
                    (b[3].ceil() + 1.0).clamp(0.0, size[1] as f64) as u32];
        let i = figure::inverse(&m.map(|v| v as f32));
        let values: Vec<(Name, f32)> = ["a", "b", "c", "d", "e", "f"].iter().zip(i).map(|(n, v)| (Name::from(*n), v))
            .chain([("alpha".into(), l.alpha as f32)]).collect();
        // one text for every sprite: the plane goes by the name `sprite`
        let kept = self.planes.insert("sprite".into(), self.get(&name)?);
        self.formula(cx, on, Some(size), Some(area), &["sprite".into()], &values,
                     "let q = vec2<f32>(p);
                      let s = sprite_in(vec2<f32>(a * q.x + b * q.y + c, d * q.x + e * q.y + f)) * alpha;
                      return vec4<f32>(old.xyz * (1.0 - s.w) + s.xyz, max(old.w, s.w));")?;
        match kept {
            Some(k) => self.planes.insert("sprite".into(), k),
            None => self.planes.remove("sprite"),
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn formula(&mut self, cx: &mut Ctx, to: &Name, size: Option<[u32; 2]>, area: Option<[u32; 4]>, reads: &[Name], values: &[(Name, f32)],
               code: &str) -> Result<()> {
        let size = size.or_else(|| self.planes.get(to).map(|p| p.1));
        let from: Vec<_> = reads.iter().map(|n| self.get(n)).collect::<Result<_>>()?;
        let (dst, [w, h]) = self.to(cx, to, size)?;
        if reads.contains(to) {
            bail!("recipe: a formula reads {to:?} where it writes it: its own pixel is `old`, others need a copy");
        }
        let [x0, y0, x1, y1] = area.unwrap_or([0, 0, w, h]);
        let (x1, y1) = (x1.min(w), y1.min(h));
        if x0 >= x1 || y0 >= y1 {
            return Ok(());
        }
        let text = shader(reads, values, code);
        let k = cx.kernel(text, text, "formula");
        if THEIRS.get() {
            cx.gpu.card.theirs(&k);
        }
        let u = cx.uniform(&Dims { w, h, x0, y0 });
        let mut nums: Vec<f32> = vec![f32::from_bits(x1), f32::from_bits(y1)];
        for (_, s) in &from {
            nums.extend(s.map(f32::from_bits));
        }
        nums.extend(values.iter().map(|v| v.1));
        let nums = cx.table("recipe.values", &nums);
        let mut bind: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u), (1, &nums), (2, &dst)];
        bind.extend(from.iter().enumerate().map(|(i, (b, _))| (3 + i as u32, b)));
        cx.pass(&k, &bind, crate::gpu::tiles(x1 - x0, y1 - y0));
        Ok(())
    }
}

/// A plane's name as a formula writes it: "in" and "out", words of the language, are `in_` and `out_`.
fn ident(n: &str) -> String {
    match n {
        "in" | "out" => format!("{n}_"),
        _ => n.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
    }
}

/// The kernel of a formula: one text for each formula, whatever its numbers and sizes, kept for the run.
fn shader(reads: &[Name], values: &[(Name, f32)], code: &str) -> &'static str {
    static KNOWN: Mutex<Option<HashMap<String, &'static str>>> = Mutex::new(None);
    let mut s = String::with_capacity(2048);
    s.push_str("struct D { w: u32, h: u32, x0: u32, y0: u32 }\n@group(0) @binding(0) var<uniform> P: D;\n\
                @group(0) @binding(1) var<storage, read> N: array<f32>;\n\
                @group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;\n");
    s.push_str(include_str!("../shaders/formula.wgsl"));
    for (i, n) in reads.iter().enumerate() {
        let n = ident(n);
        let at = 2 + 2 * i;
        let _ = write!(s, "@group(0) @binding({b}) var<storage, read> S{i}: array<vec4<f32>>;
fn {n}_size() -> vec2<i32> {{ return vec2<i32>(bitcast<i32>(N[{at}]), bitcast<i32>(N[{at} + 1])); }}
fn {n}(q: vec2<i32>) -> vec4<f32> {{
    let s = {n}_size();
    let c = clamp(q, vec2<i32>(0), s - 1);
    return S{i}[c.y * s.x + c.x];
}}
fn {n}_or(q: vec2<i32>) -> vec4<f32> {{
    let s = {n}_size();
    if (q.x < 0 || q.y < 0 || q.x >= s.x || q.y >= s.y) {{ return vec4<f32>(0.0); }}
    return S{i}[q.y * s.x + q.x];
}}
fn {n}_at(q: vec2<f32>) -> vec4<f32> {{
    let f = floor(q);
    let t = q - f;
    let i = vec2<i32>(f);
    return mix(mix({n}(i), {n}(i + vec2<i32>(1, 0)), t.x), mix({n}(i + vec2<i32>(0, 1)), {n}(i + 1), t.x), t.y);
}}
fn {n}_in(q: vec2<f32>) -> vec4<f32> {{
    let f = floor(q);
    let t = q - f;
    let i = vec2<i32>(f);
    return mix(mix({n}_or(i), {n}_or(i + vec2<i32>(1, 0)), t.x), mix({n}_or(i + vec2<i32>(0, 1)), {n}_or(i + 1), t.x), t.y);
}}
fn {n}_cubic(q: vec2<f32>) -> vec4<f32> {{
    let i = vec2<i32>(floor(q));
    let x = cubic_weights(q.x - floor(q.x));
    let y = cubic_weights(q.y - floor(q.y));
    var s = vec4<f32>(0.0);
    for (var r = 0; r < 4; r += 1) {{
        for (var c = 0; c < 4; c += 1) {{ s += {n}(i + vec2<i32>(c - 1, r - 1)) * x[c] * y[r]; }}
    }}
    return s;
}}
", b = 3 + i);
    }
    s.push_str("fn body(p: vec2<i32>, old: vec4<f32>) -> vec4<f32> {\n");
    for (i, (n, _)) in values.iter().enumerate() {
        let _ = writeln!(s, "    let {n} = N[{}];", 2 + 2 * reads.len() + i);
    }
    s.push_str(code);
    s.push_str("\n}\n@compute @workgroup_size(16, 16)\nfn formula(@builtin(global_invocation_id) id: vec3<u32>) {\n    \
                let p = id.xy + vec2<u32>(P.x0, P.y0);\n    \
                if (p.x >= bitcast<u32>(N[0]) || p.y >= bitcast<u32>(N[1])) { return; }\n    \
                let i = p.y * P.w + p.x;\n    dst[i] = body(vec2<i32>(p), dst[i]);\n}\n");
    let mut known = KNOWN.lock().unwrap();
    let known = known.get_or_insert_with(HashMap::new);
    match known.get(&s) {
        Some(t) => t,
        None => {
            let t: &'static str = Box::leak(s.clone().into_boxed_str());
            known.insert(s, t);
            t
        }
    }
}

/// `color` laid on `on` by the coverage `cover`, `alpha` where it is whole; `at` the frame px of the coverage's first.
pub fn ink(on: impl Into<Name>, cover: impl Into<Name>, color: [f32; 3], alpha: f64, at: [i32; 2], size: Option<[u32; 2]>) -> Step {
    let v = |n: &'static str, x: f32| (Name::Borrowed(n), x);
    Step::Formula {
        to: on.into(), size: None,
        area: size.map(|s| [at[0].max(0) as u32, at[1].max(0) as u32, (at[0] + s[0] as i32).max(0) as u32, (at[1] + s[1] as i32).max(0) as u32]),
        reads: vec![cover.into()],
        values: vec![v("r", color[0]), v("g", color[1]), v("b", color[2]), v("alpha", alpha as f32), v("x", at[0] as f32), v("y", at[1] as f32)],
        code: "let a = COVER_or(p - vec2<i32>(i32(x), i32(y))).x * alpha;\nreturn vec4<f32>(old.xyz * (1.0 - a) + vec3<f32>(r, g, b) * a, old.w);".into(),
    }.named()
}

impl Step {
    /// A formula written for one plane, COVER in its text: that plane's own name put there.
    fn named(self) -> Step {
        match self {
            Step::Formula { to, size, area, reads, values, code } => {
                let n = ident(&reads[0]);
                let code = code.replace("COVER", &n).into();
                Step::Formula { to, size, area, reads, values, code }
            }
            s => s,
        }
    }
}

/// The frame's picture mixed with what the recipe made of it, by the strength.
pub fn strength(s: f64) -> Option<Step> {
    (s < 1.0).then(|| Step::Formula {
        to: "out".into(), size: None, area: None, reads: vec!["in".into()], values: vec![("s".into(), s as f32)],
        code: "return vec4<f32>(in_(p).xyz * (1.0 - s) + old.xyz * s, old.w);".into(),
    })
}
