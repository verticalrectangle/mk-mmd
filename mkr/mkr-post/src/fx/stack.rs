//! stack: a banded echo of the figure (stack; StackFx._stack), its copies laid farthest first and the figure over
//! them; with a mirror, all of them again reflected about a vertical line. Each layer is laid as stack.lay lays it,
//! within the box it covers, its warp's map worked out from that box as the CPU's is, so it samples where the CPU's
//! does (a coverage's half, where its edge is grown from, is sensitive to that). Each figure's support (what it covers
//! at all) comes from its layer's Cover (figure::support; found on the GPU and read back only for a warp that turns),
//! the figure is cut over that box alone (its coverage a single-float plane), then each layer is cut from it, warped
//! into its box, edged, shadowed (fx/plane.rs) and laid (shaders/fx_stack.wgsl). Python (stack) works out
//! the copies (stack.copies), their frames, fills, maps and opacities.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, BORDER_CONSTANT, Cutout, Shadow};
use super::mandala::Back;
use super::looks::{self, Look};
use super::plan::{Plan, values};
use super::plane::{self, Area};
use super::recipe::{By, Name, Past, Step};
use super::silk::{self, Silk};
use super::spiral;
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input, Op};

const SRC: &str = include_str!("../shaders/fx_stack.wgsl");

/// One layer: the figure on its frame (a copy's, delay frames back), its fill (None: its picture), the map that lays it
/// (float64, with a mirror's reflection in it), x2 of the mirror's line (x of the picture shows x2 - x of the figure),
/// its opacity, the map's scale (sqrt |det|: its shadow's offset and blur scale with it) and its edge's width (px).
#[derive(Debug, Clone, Deserialize)]
pub struct Layer {
    pub figure: Cutout,
    #[serde(default)]
    pub fill: Option<[f32; 3]>,
    pub map: [f64; 6],
    #[serde(default)]
    pub flip: Option<i32>,
    pub alpha: f64,
    pub s: f64,
    pub edge: f64,
    /// What the figure is cut from in place of its picture.
    #[serde(default)]
    pub wall: Option<Wall>,
    /// The look the copy is printed in.
    #[serde(default)]
    pub look: Option<Look>,
    /// It is printed in flat inks by its picture's light.
    #[serde(default)]
    pub silk: Option<Silk>,
}

/// A wallpaper of stickers: its tile (`size` px, `color`, the `stickers` drawn on it; kept under `key`, None where they move)
/// repeated over the frame and moved by `scroll` px, a line of its colour `line` px wide along the figure's edge.
#[derive(Debug, Clone, Deserialize)]
pub struct Wall {
    pub size: [u32; 2],
    pub color: [f32; 3],
    pub stickers: Vec<Op>,
    #[serde(default)]
    pub key: Option<String>,
    pub scroll: [f64; 2],
    pub line: f64,
}

impl Wall {
    fn inputs(&self) -> Vec<Input> {
        self.stickers.iter().flat_map(|o| o.effect().inputs()).collect()
    }

    /// The paper times the figure's coverage `cov` (single floats over `area`) into `out`, over the same box.
    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>], cov: &wgpu::Buffer, area: &Area, out: &wgpu::Buffer) -> Result<()> {
        let size = [area.w, area.h];
        let cover = cx.scratch("stack.cover", area.bytes4());
        plane::spread(cx, cov, &cover, area);
        let mut p = Plan::default();
        p.give("cover", cover, size);
        p.give("paper", out.clone(), size);
        let tile = |p: &mut Plan, to: Name| {
            let c = self.color;
            p.steps.push(Step::Fill { to: to.clone(), size: Some(self.size), color: [c[0], c[1], c[2], 1.0] });
            p.steps.push(Step::Ops { on: to, ops: self.stickers.clone(), first: Some(0) });
        };
        match &self.key {
            Some(k) => p.keep(cx, "tile", self.size, format!("stack.wall {k} {:?}", self.size), tile),
            None => tile(&mut p, "tile".into()),
        }
        let c = self.color.map(f64::from);
        let v = values([("sx", self.scroll[0] - area.x0 as f64), ("sy", self.scroll[1] - area.y0 as f64), ("line", self.line),
                        ("x0", area.x0 as f64), ("y0", area.y0 as f64), ("fw", area.fw as f64), ("fh", area.fh as f64),
                        ("r", c[0]), ("g", c[1]), ("b", c[2])]);
        p.formula("paper", None, &["tile", "cover"], v,
                  "let n = tile_size();
                   let q = vec2<f32>(p) - vec2<f32>(sx, sy);
                   let f = floor(q);
                   let i = ((vec2<i32>(f) % n) + n) % n;
                   let j = (i + 1) % n;
                   let t = q - f;
                   var c = mix(mix(tile(i), tile(vec2<i32>(j.x, i.y)), t.x), mix(tile(vec2<i32>(i.x, j.y)), tile(j), t.x), t.y).xyz;
                   let m = cover(p).x;
                   if (line > 0.0 && m > 0.0) {
                       let o = vec2<i32>(i32(x0), i32(y0));
                       let last = vec2<i32>(i32(fw), i32(fh)) - 1;
                       let k = i32(ceil(line + 0.5));
                       var d = 1e6;
                       for (var y = -k; y <= k; y += 1) {
                           for (var x = -k; x <= k; x += 1) {
                               let a = clamp(p + o + vec2<i32>(x, y), vec2<i32>(0), last) - o;
                               if (cover_or(a).x < 0.5) { d = min(d, length(vec2<f32>(f32(x), f32(y)))); }
                           }
                       }
                       c = mix(c, vec3<f32>(r, g, b), clamp(line + 0.5 - d, 0.0, 1.0));
                   }
                   return vec4<f32>(c * m, 0.0);");
        p.run_aside(cx, &[], files)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Stack {
    pub back: Back,
    pub layers: Vec<Layer>,
    #[serde(default)]
    pub edge: Option<[f32; 3]>,
    #[serde(default)]
    pub shadow: Option<Shadow>,
    pub strength: f64,
    /// The clip's second (the looks that move).
    #[serde(default)]
    pub t: f64,
    /// The layer whose figure is taken out of the picture under the stack first: it no longer covers where it stood.
    #[serde(default)]
    pub bare: Option<usize>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    cw: u32,
    ch: u32,
    flip: i32,
    slot: u32,
    fill: u32,
    edged: u32,
    shadow: u32,
    ax0: u32,
    ay0: u32,
    aw: u32,
    ah: u32,
    alpha: f32,
    colour: [f32; 4],
    edge: [f32; 4],
    shade: [f32; 4],
}

impl Params {
    /// The cut planes' box (`ax0`, ...).
    fn cut_over(self, a: &Area) -> Params {
        Params { ax0: a.x0, ay0: a.y0, aw: a.w, ah: a.h, ..self }
    }
}

/// Where a layer goes, as stack.lay works it out: the part of the figure it is cut from (x0, y0, x1, y1, as laid:
/// after the mirror), its box in the picture (X0, Y0, X1, Y1) and the float64 map from the part to the box.
struct Place {
    part: [i64; 4],
    area: [i64; 4],
    map: [f64; 6],
}

fn run(cx: &mut Ctx, entry: &'static str, p: Params, bind: &[(u32, &wgpu::Buffer)], (w, h): (u32, u32)) {
    let k = cx.kernel("fx_stack", SRC, entry);
    let u = cx.uniform(&p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
    all.extend_from_slice(bind);
    cx.pass(&k, &all, crate::gpu::tiles(w, h));
}

/// A layer laid under this share of its size is shrunk by area first.
const SHRINK_BY_AREA: f64 = 0.75;

/// A part of a picture brought to fewer pixels, each the mean of what it covers: `k` of the size each way, on cells counted from
/// `first`, the part's own first pixel at `from`.
struct Small {
    k: [f64; 2],
    first: [i64; 2],
    from: [i64; 2],
    size: [u32; 2],
}

impl Small {
    fn draw(&self, cx: &mut Ctx, from: &wgpu::Buffer, to: &wgpu::Buffer, size: [u32; 2]) -> Result<()> {
        let mut p = Plan::default();
        p.give("part", from.clone(), size);
        p.give("less", to.clone(), self.size);
        let at = [0, 1].map(|i| self.first[i] as f64 / self.k[i] - self.from[i] as f64);
        p.formula("less", None, &["part"], values([("sx", 1.0 / self.k[0]), ("sy", 1.0 / self.k[1]), ("x0", at[0]), ("y0", at[1])]),
                  "let n = vec2<f32>(part_size());
                   let a = clamp(vec2<f32>(p) * vec2<f32>(sx, sy) + vec2<f32>(x0, y0), vec2<f32>(0.0), n);
                   let b = clamp((vec2<f32>(p) + 1.0) * vec2<f32>(sx, sy) + vec2<f32>(x0, y0), vec2<f32>(0.0), n);
                   var s = vec4<f32>(0.0);
                   for (var y = i32(floor(a.y)); f32(y) < b.y; y += 1) {
                       let v = min(b.y, f32(y) + 1.0) - max(a.y, f32(y));
                       for (var x = i32(floor(a.x)); f32(x) < b.x; x += 1) {
                           s += part(vec2<i32>(x, y)) * (v * (min(b.x, f32(x) + 1.0) - max(a.x, f32(x))));
                       }
                   }
                   return s / (sx * sy);");
        p.run_aside(cx, &[], &[])
    }
}

/// How layer `l` at `at` of a frame of `size` is shrunk, and the map from what that leaves into its box (inverted).
fn shrunk(size: [u32; 2], l: &Layer, at: &Place) -> (Small, [f32; 6]) {
    let n = size.map(f64::from);
    let less = n.map(|v| (v * l.s).round_ties_even().max(1.0));
    let k = [less[0] / n[0], less[1] / n[1]];
    let [x0, y0, x1, y1] = at.part;
    let first = [(x0 as f64 * k[0]).floor() as i64, (y0 as f64 * k[1]).floor() as i64];
    let last = [((x1 as f64 * k[0]).ceil()).min(less[0]) as i64, ((y1 as f64 * k[1]).ceil()).min(less[1]) as i64];
    let a = l.map;
    let o = [0.5 / k[0] - 0.5, 0.5 / k[1] - 0.5];
    let m = [a[0] / k[0], a[1] / k[1], a[2] + a[0] * o[0] + a[1] * o[1], a[3] / k[0], a[4] / k[1], a[5] + a[3] * o[0] + a[4] * o[1]]
        .map(|v| v as f32 as f64);
    let f = first.map(|v| v as f64);
    let to = [at.area[0] as f64, at.area[1] as f64];
    let m = [m[0], m[1], m[2] + (m[0] * f[0] + m[1] * f[1] - to[0]), m[3], m[4], m[5] + (m[3] * f[0] + m[4] * f[1] - to[1])];
    let small = Small { k, first, from: [x0, y0], size: [(last[0] - first[0]).max(1) as u32, (last[1] - first[1]).max(1) as u32] };
    (small, figure::inverse64(&m))
}

impl Stack {
    /// stack.lay's box of layer `l` whose figure covers `support` (x0, y0, x1, y1) in a w x h picture; None when
    /// it covers nothing there.
    fn place(&self, l: &Layer, support: [i64; 4], w: i64, h: i64) -> Option<Place> {
        let [mut x0, y0, mut x1, y1] = support;
        if let Some(x2) = l.flip {                                // the reflection: its pixels flipped, cut at the frame
            let (a, b) = (x2 as i64 - (x1 - 1), x2 as i64 - x0 + 1);
            x0 = a.max(0);
            x1 = b.min(w);
            if x1 <= x0 {
                return None;
            }
        }
        let a = l.map;
        let reach = match self.shadow.as_ref().filter(|s| s.alpha > 0.0) {
            Some(s) => (s.offset[0].hypot(s.offset[1]) + 4.0 * s.blur) * l.s,
            None => 0.0,
        };
        let look = if l.look.is_some() { looks::REACH * w.min(h) as f64 / 1080.0 * l.s.max(looks::SHARE) } else { 0.0 };
        let pad = 2.0 * l.edge + reach + look + 3.0;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (cx, cy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
            let (px, py) = (cx as f64 - 0.5, cy as f64 - 0.5);
            let p = [px * a[0] + py * a[1] + a[2], px * a[3] + py * a[4] + a[5]];
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let (bx0, by0) = (((lo[0] - pad).floor() as i64).max(0), ((lo[1] - pad).floor() as i64).max(0));
        let (bx1, by1) = (((hi[0] + pad).ceil() as i64 + 1).min(w), ((hi[1] + pad).ceil() as i64 + 1).min(h));
        if bx1 <= bx0 || by1 <= by0 {
            return None;
        }
        // stack.warped: the map cast to float32, then moved to the part's and the box's corners in float64
        let m = a.map(|v| v as f32 as f64);
        let t0 = (m[0] * x0 as f64 + m[1] * y0 as f64) - bx0 as f64;
        let t1 = (m[3] * x0 as f64 + m[4] * y0 as f64) - by0 as f64;
        Some(Place {
            part: [x0, y0, x1, y1],
            area: [bx0, by0, bx1, by1],
            map: [m[0], m[1], m[2] + t0, m[3], m[4], m[5] + t1],
        })
    }

    /// One layer laid on `dst` at `at`, cut from its figure's planes: the coverage `cov` (single floats) and its picture
    /// times it `pic`, both over the box `area` of the picture.
    #[allow(clippy::too_many_arguments)]
    fn lay(&self, cx: &mut Ctx, dst: &wgpu::Buffer, l: &Layer, at: &Place, cov: &wgpu::Buffer, pic: &wgpu::Buffer,
           area: &Area) -> Result<()> {
        let (w, h) = (cx.w, cx.h);
        let [x0, y0, x1, y1] = at.part;
        let [bx0, by0, bx1, by1] = at.area;
        let (cw, ch) = ((x1 - x0) as u32, (y1 - y0) as u32);
        let (bw, bh) = ((bx1 - bx0) as u32, (by1 - by0) as u32);
        let (part, laid) = (Area::whole(cw, ch), Area::whole(bw, bh));
        let picture = l.fill.is_none();
        let flip = l.flip.unwrap_or(-1);
        let c0 = cx.scratch("stack.c0", part.bytes());
        let cut = Params { w, h, x0: x0 as u32, y0: y0 as u32, cw, ch, flip, ..Default::default() }.cut_over(area);
        run(cx, "cut1", cut, &[(3, cov), (8, &c0)], (cw, ch));
        let bc = cx.scratch("stack.cov", laid.bytes());
        let mut br = cx.scratch("stack.rgb", laid.bytes4());
        let r0 = cx.scratch("stack.r0", part.bytes4());
        if picture {
            run(cx, "cut", cut, &[(1, pic), (2, &r0)], (cw, ch));
        }
        if l.s < SHRINK_BY_AREA {
            // laid much smaller: shrunk by area first, on the whole picture's cells
            let (small, m) = shrunk([w, h], l, at);
            let to = Area::whole(small.size[0], small.size[1]);
            let (wide, less, cover) = (cx.scratch("stack.wide", part.bytes4()), cx.scratch("stack.less", to.bytes4()), cx.scratch("stack.lessc", to.bytes()));
            plane::spread(cx, &c0, &wide, &part);
            small.draw(cx, &wide, &less, [cw, ch])?;
            plane::crop(cx, &less, &cover, &to);
            plane::warp(cx, &cover, &to, &bc, &laid, &m, BORDER_CONSTANT);
            if picture {
                small.draw(cx, &r0, &less, [cw, ch])?;
                warp(cx, &less, (to.w, to.h), &br, (bw, bh), &m, BORDER_CONSTANT, [0.0; 3]);
            }
        } else {
            let m = figure::inverse64(&at.map);
            plane::warp(cx, &c0, &part, &bc, &laid, &m, BORDER_CONSTANT);
            if picture {
                warp(cx, &r0, (cw, ch), &br, (bw, bh), &m, BORDER_CONSTANT, [0.0; 3]);
            }
        }
        let mut picture = picture;
        if let Some(s) = &l.silk {
            let print = cx.scratch("stack.print", laid.bytes4());
            let cover = cx.scratch("stack.printed", laid.bytes4());
            plane::spread(cx, &bc, &cover, &laid);
            let mut p = Plan::default();
            p.give("plates", br.clone(), [bw, bh]);
            p.give("cover", cover, [bw, bh]);
            p.give("print", print.clone(), [bw, bh]);
            s.put(&mut p, "print", if l.flip.is_some() { -1.0 } else { 1.0 });
            p.run_aside(cx, &[], &[])?;
            br = print;
            if l.look.is_some() {
                // its key prints past the figure: the look is on all of it
                let mut p = Plan::default();
                let wide = cx.scratch("stack.printed", laid.bytes4());
                p.give("print", br.clone(), [bw, bh]);
                p.give("wide", wide.clone(), [bw, bh]);
                p.formula("wide", None, &["print"], Vec::new(), "return vec4<f32>(print(p).w);");
                p.run_aside(cx, &[], &[])?;
                plane::crop(cx, &wide, &bc, &laid);
            }
        }
        if let Some(look) = l.look {
            if let Some(c) = l.fill {
                plane::tinted(cx, &bc, &br, &laid, c);
                picture = true;
            }
            let k = l.s.max(looks::SHARE) * w.min(h) as f64 / 1080.0;
            looks::print(cx, look, &br, &bc, &laid, k, [l.map[2] - bx0 as f64, l.map[5] - by0 as f64], self.t)?;
        }
        let t1 = cx.scratch("stack.t1", laid.bytes());
        let t2 = cx.scratch("stack.t2", laid.bytes());
        let ring = cx.scratch("stack.ring", laid.bytes());
        let dark = cx.scratch("stack.dark", laid.bytes());
        if l.edge > 0.0 {
            plane::grow(cx, &bc, &ring, &t1, &t2, &laid, l.edge);
        }
        let mut p = Params { w, h, x0: bx0 as u32, y0: by0 as u32, cw: bw, ch: bh, ..Default::default() };
        if let Some(s) = self.shadow.as_ref().filter(|s| s.alpha > 0.0) {
            let dx = if l.flip.is_some() { -s.offset[0] } else { s.offset[0] };
            plane::shift(cx, if l.edge > 0.0 { &ring } else { &bc }, &dark, &laid, dx * l.s, s.offset[1] * l.s);
            if s.blur * l.s > 0.3 {
                plane::blur(cx, &dark, &dark, &t1, &laid, s.blur * l.s);
            }
            p.shadow = 1;
            p.shade = [s.color[0], s.color[1], s.color[2], (s.alpha * l.alpha) as f32];
        }
        let e = self.edge.unwrap_or([0.0; 3]);
        let f = l.fill.unwrap_or([0.0; 3]);
        p.fill = if l.silk.is_some() && l.look.is_none() { 2 } else { (!picture) as u32 };
        p.edged = (l.edge > 0.0) as u32;
        p.alpha = l.alpha as f32;
        p.colour = [f[0], f[1], f[2], 0.0];
        p.edge = [e[0], e[1], e[2], 0.0];
        run(cx, "layer_box", p, &[(2, dst), (3, &bc), (4, &ring), (5, &dark), (6, &br)], (bw, bh));
        Ok(())
    }
}

/// The key a cut-out is shared by (the same figure on the same frame, set in the same way).
fn key(c: &Cutout) -> String {
    format!("{}|{:?}|{:?}", c.layer, c.plate, c.warp.as_ref().map(|s| (s.m, s.shrink)))
}

/// A figure cut once for the layers that show it: its support (None: nothing covered), the box of the picture its
/// planes cover and the planes (its coverage, its picture times it).
struct Cut {
    support: Option<[u32; 4]>,
    area: Area,
    cov: wgpu::Buffer,
    pic: wgpu::Buffer,
}

/// The figure `c` as the plates of a print (over the whole picture, which its blurs need), in place of its picture.
fn printed(cx: &mut Ctx, c: &Cutout, files: &[Arc<Decoded>], b: &silk::Bands, slot: usize) -> Result<Cut> {
    let (w, h) = (cx.w, cx.h);
    let area = Area::whole(w, h);
    let (wide, rgb) = (cx.scratch("figure.cov", area.bytes4()), cx.scratch("figure.rgb", area.bytes4()));
    let Some(pic) = figure::cut(cx, c, files, &wide, Some(&rgb)) else { bail!("a silkscreen without the figure's picture") };
    let plates = cx.scratch_at("stack.cutpic", slot, area.bytes4());
    silk::bands(cx, &pic, &wide, &plates, b)?;
    let cov = cx.scratch_at("stack.cut", slot, area.bytes());
    plane::crop(cx, &wide, &cov, &area);
    Ok(Cut { support: figure::support(cx, c, &files[0]).flatten(), area, cov, pic: plates })
}

/// A share of its size a figure's place is filled at.
const CLEAN: u32 = 4;

/// The picture `on` with what `cov` (over `area` of it) covers, `support`, painted over from round it.
fn taken_out(cx: &mut Ctx, on: &wgpu::Buffer, cov: &wgpu::Buffer, area: &Area, support: [u32; 4]) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let room = ((0.04 * f64::from(w.min(h))).round_ties_even() as u32).max(4 * CLEAN);
    let [x0, y0, x1, y1] = support;
    let [x0, y0, x1, y1] = [x0.saturating_sub(room), y0.saturating_sub(room), (x1 + room).min(w), (y1 + room).min(h)];
    let size = [x1 - x0, y1 - y0];
    let small = size.map(|v| (v / CLEAN).max(2));
    let cover = cx.scratch("stack.cover", area.bytes4());
    plane::spread(cx, cov, &cover, area);
    let mut p = Plan::default();
    p.give("cover", cover, [area.w, area.h]);
    p.give("on", on.clone(), [w, h]);
    p.plane("part", size, &["on"], values([("x", x0.into()), ("y", y0.into())]), "return vec4<f32>(on(p + vec2<i32>(i32(x), i32(y))).rgb, 1.0);");
    p.plane("there", size, &["cover"], values([("x", f64::from(x0) - f64::from(area.x0)), ("y", f64::from(y0) - f64::from(area.y0))]),
            "return vec4<f32>(cover_or(p + vec2<i32>(i32(x), i32(y))).x);");
    p.steps.push(Step::Resize { from: "part".into(), to: "less".into(), size: small, by: By::Area });
    p.steps.push(Step::Resize { from: "there".into(), to: "few".into(), size: small, by: By::Area });
    p.plane("filled", small, &["less"], Vec::new(), "return vec4<f32>(floor(unit3(less(p).rgb) * 255.0 + 0.5) / 255.0, 1.0);");
    p.plane("hole", small, &["few"], Vec::new(),
            "var on = 0.0;
             for (var y = -1; y <= 1; y += 1) {
                 for (var x = -1; x <= 1; x += 1) { if (few_or(p + vec2<i32>(x, y)).x > 0.01) { on = 1.0; } }
             }
             return vec4<f32>(on);");
    p.steps.push(Step::Heal { on: "filled".into(), hole: "hole".into(), area: [0, 0, small[0], small[1]], radius: 3.0 });
    p.steps.push(Step::Resize { from: "filled".into(), to: "mended".into(), size, by: By::Linear });
    p.plane("soft", size, &["there"], Vec::new(),
            "var most = 0.0;
             for (var y = -2; y <= 2; y += 1) {
                 for (var x = -2; x <= 2; x += 1) { most = max(most, there_or(p + vec2<i32>(x, y)).x); }
             }
             return vec4<f32>(most);");
    p.steps.push(Step::Blur { plane: "soft".into(), sigma: [1.5; 2], past: Past::MirrorOnce });
    p.formula("on", Some([x0, y0, x1, y1].map(|v| v as i32)), &["mended", "soft"], values([("x", x0.into()), ("y", y0.into())]),
              "let q = p - vec2<i32>(i32(x), i32(y));
               return vec4<f32>(mix(old.rgb, mended(q).rgb, soft(q).x), old.w);");
    p.run_aside(cx, &[], &[])
}

impl Effect for Stack {
    fn inputs(&self) -> Vec<Input> {
        let walls = self.layers.iter().filter_map(|l| l.wall.as_ref()).flat_map(Wall::inputs);
        self.layers.iter().flat_map(|l| l.figure.inputs()).chain(walls).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        match &self.back {
            Back::Color(c) => figure::fill(cx, &dst, w, h, *c),
            Back::Picture => figure::copy(cx, &src, &dst, w, h),
            Back::Pattern(p) => spiral::paint(cx, p, &dst, w, h),
        }
        // each figure cut once over its support (its coverage and its picture times it): the support from its layer,
        // or (a warp that turns) cut over the whole picture and found there on the GPU, read back
        let mut cuts: HashMap<String, usize> = HashMap::new();
        let mut planes: Vec<Cut> = Vec::new();
        let mut unknown: Vec<usize> = Vec::new();
        let mut which = Vec::with_capacity(self.layers.len());
        let mut at = 0;
        for l in &self.layers {
            let k = l.figure.inputs().len();
            if let Some(s) = &l.silk {
                let name = format!("silk {} {}", s.bands.n, key(&l.figure));
                let i = match cuts.get(&name) {
                    Some(&i) => i,
                    None => {
                        planes.push(printed(cx, &l.figure, &files[at..at + k], &s.bands, planes.len())?);
                        if planes[planes.len() - 1].support.is_none() && figure::support(cx, &l.figure, &files[at]).is_none() {
                            unknown.push(planes.len() - 1);
                        }
                        cuts.insert(name, planes.len() - 1);
                        planes.len() - 1
                    }
                };
                which.push(i);
                at += k;
                continue;
            }
            let picture = self.layers.iter().any(|o| o.fill.is_none() && o.wall.is_none() && o.silk.is_none() && key(&o.figure) == key(&l.figure));
            let i = match cuts.get(&key(&l.figure)) {
                Some(&i) => i,
                None => {
                    let i = planes.len();
                    let support = figure::support(cx, &l.figure, &files[at]);
                    let area = match support {
                        Some(Some(b)) => Area::of((w, h), b),
                        Some(None) => Area::whole(0, 0),
                        None => Area::whole(w, h),
                    };
                    let cov = cx.scratch_at("stack.cut", i, area.bytes().max(16));
                    let pic = cx.scratch_at("stack.cutpic", i, area.bytes4().max(16));
                    if support.is_none() {
                        unknown.push(i);
                    }
                    if area.w > 0 && area.h > 0 {
                        figure::cut_box(cx, &l.figure, &files[at..at + k], &area, &cov, picture.then_some(&pic));
                    }
                    planes.push(Cut { support: support.flatten(), area, cov, pic });
                    cuts.insert(key(&l.figure), i);
                    i
                }
            };
            which.push(i);
            at += k;
        }
        if !unknown.is_empty() {
            let init: Vec<u32> = unknown.iter().flat_map(|_| [u32::MAX, u32::MAX, 0, 0]).collect();
            let boxes = cx.scratch("stack.boxes", 16 * unknown.len() as u64);
            cx.gpu.queue.write_buffer(&boxes, 0, bytemuck::cast_slice(&init));
            for (slot, &i) in unknown.iter().enumerate() {
                let p = Params { w, h, slot: slot as u32, ..Default::default() }.cut_over(&planes[i].area);
                run(cx, "support", p, &[(3, &planes[i].cov), (7, &boxes)], (w, h));
            }
            let got: Vec<u32> = bytemuck::pod_collect_to_vec(&cx.read_back(&boxes, 16 * unknown.len() as u64)?);
            for (b, &i) in got.chunks(4).zip(&unknown) {
                planes[i].support = (b[2] > b[0] && b[3] > b[1]).then(|| [b[0], b[1], b[2], b[3]]);
            }
        }
        if let Some(c) = self.bare.and_then(|i| which.get(i)).map(|i| &planes[*i])
            && let Some(b) = c.support {
                taken_out(cx, &dst, &c.cov, &c.area, b)?;
            }
        for (l, &i) in self.layers.iter().zip(&which) {
            let own = at;
            at += l.wall.as_ref().map_or(0, |w| w.inputs().len());
            let Some(b) = planes[i].support else {
                continue;                                        // nothing covered: nothing laid
            };
            if l.alpha <= 0.0 {
                continue;
            }
            // a print's plates go on a little past the figure
            let g = i64::from(l.silk.is_some()) * 4;
            let support = [(b[0] as i64 - g).max(0), (b[1] as i64 - g).max(0), (b[2] as i64 + g).min(w as i64), (b[3] as i64 + g).min(h as i64)];
            if let Some(p) = self.place(l, support, w as i64, h as i64) {
                let c = &planes[i];
                let (cov, pic, area) = (c.cov.clone(), c.pic.clone(), c.area);
                let pic = match &l.wall {
                    Some(wall) => {
                        let paper = cx.scratch("stack.paper", area.bytes4());
                        wall.draw(cx, &files[own..at], &cov, &area, &paper)?;
                        paper
                    }
                    None => pic,
                };
                self.lay(cx, &dst, l, &p, &cov, &pic, &area)?;
            }
        }
        if self.strength < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.strength);
        }
        Ok(Drawn::Dst)
    }
}
