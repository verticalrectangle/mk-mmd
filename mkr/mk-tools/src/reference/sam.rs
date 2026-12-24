//! A thing pointed at in one frame and followed through a clip: Segment Anything 2.1 (Meta; its published weights, from the
//! user's Hugging Face cache). Four networks: [`Nets::eye`] describes a frame; [`Nets::recall`] lets a frame look back at
//! what was remembered of the thing; [`Nets::draw`] draws the thing from points or from that memory; [`Nets::keep`] turns
//! what was drawn into something to remember.
//!
//! A frame is seen as a square of 1024 pixels and described in 64 x 64 places. The thing is remembered as it was in every
//! frame it was pointed at in and in the six frames before the one looked at, and by a short description ("pointer") from
//! sixteen.

use std::collections::HashMap;
use std::f32::consts::TAU;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::common::read;
use crate::nn::weights::{Weight, Weights, hugging_face};
use crate::nn::{Engine, Fun, Graph, Layers, Slide, View};

/// A frame's side as the network sees it, the side of its description, and of a drawn mask.
pub const SIDE: usize = 1024;
const PLACES: usize = 64;
pub const MASK: usize = 256;
const ALL: usize = PLACES * PLACES;
/// Values a place is described by, and those it is remembered by.
const WIDTH: usize = 256;
const KEPT: usize = 64;
/// Frames remembered as they were just before the one looked at, and pointers beside those of the frames pointed at.
const RECENT: usize = 6;
const POINTERS: usize = 15;
/// Parts a pointer is remembered in.
const PARTS: usize = WIDTH / KEPT;
/// A mask's value where the thing is not in the frame at all.
const NOWHERE: f32 = -1024.0;
/// Added where nothing is to be looked at.
const NOT: f32 = -3e4;

/// Which of the published networks: the larger, the surer and slower.
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Size {
    Tiny,
    Small,
    BasePlus,
    Large,
}

/// The shape of the part that describes a frame.
struct Shape {
    blocks: Vec<usize>,
    heads: Vec<usize>,
    windows: Vec<usize>,
    /// Blocks where every place looks at every other.
    open: Vec<usize>,
}

/// The networks' weights and shapes.
struct Nets {
    w: Weights,
    shape: Shape,
}

fn list(v: &Value) -> Result<Vec<usize>> {
    let all: Option<Vec<usize>> = v.as_array().map(|a| a.iter().filter_map(|v| Some(v.as_u64()? as usize)).collect());
    all.filter(|v| !v.is_empty()).context("the network's description lacks a list")
}

/// x with a layer's norm over its last axis.
fn norm(l: &mut Layers, name: &str, x: &View, eps: f32) -> Result<View> {
    let (w, b) = (l.weight(&format!("{name}.weight"))?, l.weight(&format!("{name}.bias"))?);
    Ok(l.g.norm(x, 1, eps, &w, &b))
}

/// A convolution of [b, h, w, c] with weights stored [out, c, h, w].
fn conv(l: &mut Layers, name: &str, x: &View, stride: usize, pad: usize, groups: usize) -> Result<View> {
    let w = l.weight(&format!("{name}.weight"))?.permute(&[0, 2, 3, 1]);
    let b = l.bias(name)?;
    let how = Slide { stride: [stride; 2], pad: [(pad, pad); 2], ..Slide::default() };
    Ok(l.g.conv(x, &w, b.as_ref(), how, groups))
}

/// Twice as high and wide: every value spreads its weights over a square of four of its own.
fn twice(l: &mut Layers, name: &str, x: &View) -> Result<View> {
    let w = l.weight(&format!("{name}.weight"))?; // [in, out, 2, 2]
    let b = l.weight(&format!("{name}.bias"))?;
    let [c, out] = [w.shape[0], w.shape[1]];
    let w = l.g.reshape(&w.permute(&[0, 2, 3, 1]), &[c, 4 * out]);
    let y = l.g.matmul(x, &w);
    let [_, h, wide, _] = y.shape[..] else { unreachable!("a picture has four axes") };
    let y = y.split(3, out).split(3, 2).permute(&[0, 1, 3, 2, 4, 5]);
    let y = l.g.reshape(&y, &[1, 2 * h, 2 * wide, out]);
    Ok(l.g.add(&y, &b))
}

/// Linear layers with a bend between them: `proj_in`, `layers.0` .., `proj_out`.
fn feed(l: &mut Layers, name: &str, x: &View, inner: usize, bend: Fun) -> Result<View> {
    let mut y = l.linear(&format!("{name}.proj_in"), x)?;
    for i in 0..inner {
        y = l.g.map(bend, &[&y]);
        y = l.linear(&format!("{name}.layers.{i}"), &y)?;
    }
    y = l.g.map(bend, &[&y]);
    l.linear(&format!("{name}.proj_out"), &y)
}

/// The largest of every four neighbours.
fn halved(g: &mut Graph, x: &View) -> View {
    let of = |down: usize, across: usize| {
        let v = x.cut(1, down, x.shape[1] - down).cut(2, across, x.shape[2] - across);
        v.every(1, 2).every(2, 2)
    };
    let top = g.map(Fun::Max, &[&of(0, 0), &of(0, 1)]);
    let low = g.map(Fun::Max, &[&of(1, 0), &of(1, 1)]);
    g.map(Fun::Max, &[&top, &low])
}

impl Nets {
    fn open(size: Size) -> Result<Nets> {
        let name = match size {
            Size::Tiny => "tiny",
            Size::Small => "small",
            Size::BasePlus => "base-plus",
            Size::Large => "large",
        };
        let repo = format!("facebook/sam2.1-hiera-{name}");
        let said: Value = serde_json::from_slice(&read(&hugging_face(&repo, "config.json")?)?)?;
        let v = &said["vision_config"]["backbone_config"];
        let shape = Shape {
            blocks: list(&v["blocks_per_stage"])?,
            heads: list(&v["num_attention_heads_per_stage"])?,
            windows: list(&v["window_size_per_stage"])?,
            open: list(&v["global_attention_blocks"])?,
        };
        Ok(Nets { w: Weights::safetensors(&hugging_face(&repo, "model.safetensors")?)?, shape })
    }

    fn layers(&self) -> Layers<'_> {
        Layers { g: Graph::default(), w: &self.w }
    }

    fn values(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.w.get(name)?.values())
    }

    // ------------------------------------------------------------------------------------------------ the eye
    /// A frame [1, side, side, 3] to its description: fine (256 x 256 x 32), finer (128 x 128 x 64) and whole (64 x 64 x
    /// 256).
    fn eye(&self) -> Result<Graph> {
        const AT: &str = "vision_encoder.backbone";
        let mut l = self.layers();
        let x = l.g.input(&[1, SIDE, SIDE, 3]);
        let x = conv(&mut l, &format!("{AT}.patch_embed.projection"), &x, 4, 3, 1)?;
        let place = l.g.constant(self.places(x.shape[1], x.shape[3])?);
        let mut x = l.g.add(&x, &place);
        let mut levels = Vec::new();
        let mut n = 0;
        for (stage, blocks) in self.shape.blocks.iter().enumerate() {
            for i in 0..*blocks {
                let first = stage > 0 && i == 0;
                let window = if self.shape.open.contains(&n) { None } else { Some(self.shape.windows[stage - first as usize]) };
                x = self.block(&mut l, &format!("{AT}.blocks.{n}"), &x, self.shape.heads[stage], window, first)?;
                n += 1;
            }
            levels.push(x.clone());
        }
        let side = |l: &mut Layers, i: usize| conv(l, &format!("vision_encoder.neck.convs.{}", 3 - i), &levels[i], 1, 0, 1);
        let low = side(&mut l, 3)?;
        let whole = side(&mut l, 2)?;
        // The coarsest level, every value four times, onto the next.
        let [_, h, w, c] = whole.shape[..] else { unreachable!("a picture has four axes") };
        let to = whole.split(1, 2).split(3, 2);
        debug_assert_eq!([to.shape[1], to.shape[3], c], [h / 2, w / 2, WIDTH]);
        l.g.map_into(Fun::Copy, true, &[&low.unsqueeze(2).unsqueeze(4)], &to);
        let finer = side(&mut l, 1)?;
        let fine = side(&mut l, 0)?;
        let fine = conv(&mut l, "mask_decoder.conv_s0", &fine, 1, 0, 1)?;
        let finer = conv(&mut l, "mask_decoder.conv_s1", &finer, 1, 0, 1)?;
        [&fine, &finer, &whole].into_iter().for_each(|v| l.g.output(v));
        Ok(l.g)
    }

    /// What says where a place is: a small picture stretched over the frame, and one repeated all over it.
    fn places(&self, n: usize, c: usize) -> Result<Weight> {
        let all = self.w.get("vision_encoder.backbone.pos_embed")?;
        let tile = self.w.get("vision_encoder.backbone.pos_embed_window")?;
        let (m, t) = (all.shape[2], tile.shape[2]);
        let (all, tile) = (all.values(), tile.values());
        // Cubic, a = -0.75, the edges held.
        let near: Vec<[(usize, f32); 4]> = (0..n)
            .map(|i| {
                let x = (i as f32 + 0.5) * m as f32 / n as f32 - 0.5;
                let (from, f) = (x.floor(), x - x.floor());
                let close = |d: f32| ((1.25 * d - 2.25) * d) * d + 1.0;
                let far = |d: f32| ((-0.75 * d + 3.75) * d - 6.0) * d + 3.0;
                let by = [far(1.0 + f), close(f), close(1.0 - f), far(2.0 - f)];
                std::array::from_fn(|k| ((from as isize + k as isize - 1).clamp(0, m as isize - 1) as usize, by[k]))
            })
            .collect();
        let mut out = Vec::with_capacity(n * n * c);
        for y in 0..n {
            for x in 0..n {
                for k in 0..c {
                    let sum: f32 =
                        near[y].iter().map(|(r, a)| a * near[x].iter().map(|(q, b)| b * all[(k * m + r) * m + q]).sum::<f32>()).sum();
                    out.push(sum + tile[(k * t + y % t) * t + x % t]);
                }
            }
        }
        Ok(Weight::own(vec![1, n, n, c], out))
    }

    /// Every place looks at the others of its window, then thinks. `first`: of a stage, where four places become one.
    fn block(&self, l: &mut Layers, at: &str, x: &View, heads: usize, window: Option<usize>, first: bool) -> Result<View> {
        const EPS: f32 = 1e-6;
        let [_, h, w, _] = x.shape[..] else { unreachable!("a picture has four axes") };
        let y = norm(l, &format!("{at}.layer_norm1"), x, EPS)?;
        let mut rest = x.clone();
        if first {
            let wide = l.linear(&format!("{at}.proj"), &y)?;
            rest = halved(&mut l.g, &wide);
        }
        let size = window.unwrap_or(h);
        let more = |n: usize| n.next_multiple_of(size) - n;
        let y = l.g.pad(&y, &[(0, 0), (0, more(h)), (0, more(w)), (0, 0)], 0.0);
        let [down, across] = [y.shape[1] / size, y.shape[2] / size];
        let y = y.split(1, size).split(3, size).permute(&[0, 1, 3, 2, 4, 5]);
        let c = y.shape[5];
        let y = l.g.reshape(&y, &[down * across, size * size, c]);
        let all = l.linear(&format!("{at}.attn.qkv"), &y)?;
        let d = all.shape[2] / 3;
        let [mut q, k, v] = [0, 1, 2].map(|i| all.cut(2, i * d, d));
        let mut out = size;
        if first {
            let four = l.g.reshape(&q, &[down * across, size, size, d]);
            out = size / 2;
            let one = halved(&mut l.g, &four);
            q = l.g.reshape(&one, &[down * across, out * out, d]);
        }
        let y = if down * across == 1 {
            let whole = |g: &mut Graph, v: &View| g.reshape(v, &[v.shape[1], d]);
            let (q, k, v) = (whole(&mut l.g, &q), whole(&mut l.g, &k), whole(&mut l.g, &v));
            l.g.attention(&q, &k, &v, heads, None)
        } else {
            let part = |v: &View| v.split(2, d / heads).permute(&[0, 2, 1, 3]);
            let scale = l.g.number(1.0 / ((d / heads) as f32).sqrt());
            let q = l.g.mul(&part(&q), &scale);
            let score = l.g.matmul(&q, &part(&k).t());
            let share = l.g.softmax(&score);
            l.g.matmul(&share, &part(&v)).permute(&[0, 2, 1, 3])
        };
        let y = l.g.reshape(&y, &[down * across, out * out, d]);
        let y = l.linear(&format!("{at}.attn.proj"), &y)?;
        let y = l.g.reshape(&y, &[1, down, across, out, out, d]).permute(&[0, 1, 3, 2, 4, 5]);
        let y = l.g.reshape(&y, &[1, down * out, across * out, d]).cut(1, 0, rest.shape[1]).cut(2, 0, rest.shape[2]);
        let x = l.g.add(&rest, &y);
        let y = norm(l, &format!("{at}.layer_norm2"), &x, EPS)?;
        let y = feed(l, &format!("{at}.mlp"), &y, 0, Fun::Gelu)?;
        Ok(l.g.add(&x, &y))
    }

    // --------------------------------------------------------------------------------------------- the memory
    /// A frame's description after a look at the memory: `asked` frames pointed at and six recent ones, each [4096, 64],
    /// and the pointers. Inputs: the description, the frames, the pointers' parts, those parts' places in time, and what of
    /// all these is not there ([`NOT`], else 0).
    fn recall(&self, asked: usize) -> Result<Graph> {
        const AT: &str = "memory_attention";
        let (frames, parts) = (asked + RECENT, (asked + POINTERS) * PARTS);
        let mut l = self.layers();
        let seen = l.g.input(&[ALL, WIDTH]);
        let kept = l.g.input(&[frames * ALL, KEPT]);
        let pointers = l.g.input(&[parts, KEPT]);
        let when = l.g.input(&[parts, KEPT]);
        let not = l.g.input(&[1, frames * ALL + parts]);
        // Where a place is, for the frame and for what is remembered of one; and how long ago that was.
        let here: Vec<f32> = waves(WIDTH).into_iter().map(|v| 0.1 * v).collect();
        let here = l.g.constant(Weight::own(vec![ALL, WIDTH], here));
        let ago = self.values("memory_temporal_positional_encoding")?;
        let there = waves(KEPT);
        let mut places = Vec::with_capacity(frames * ALL * KEPT);
        for f in 0..frames {
            let ago = &ago[(if f < asked { RECENT } else { f - asked }) * KEPT..][..KEPT];
            there.as_chunks::<KEPT>().0.iter().for_each(|p| places.extend(p.iter().zip(ago).map(|(a, b)| a + b)));
        }
        let places = l.g.constant(Weight::own(vec![frames * ALL, KEPT], places));
        let values = l.g.concat(&[&kept, &pointers], 0);
        let kept = l.g.add(&kept, &places);
        let pointers = l.g.add(&pointers, &when);
        let keys = l.g.concat(&[&kept, &pointers], 0);
        // Places are told apart by turning pairs of values, a quarter of them by column and a quarter by row.
        let turn = |f: fn(f32) -> f32| {
            let quick: Vec<f32> = (0..KEPT).map(|i| 1e4f32.powf(-((4 * i) as f32) / WIDTH as f32)).collect();
            let of = |p: usize| [p % PLACES, p / PLACES].into_iter().flat_map(|at| quick.iter().map(move |q| f(at as f32 * q))).collect::<Vec<_>>();
            Weight::own(vec![1, ALL, WIDTH / 2], (0..ALL).flat_map(of).collect())
        };
        let (cos, sin) = (l.g.constant(turn(f32::cos)), l.g.constant(turn(f32::sin)));
        let back = l.g.constant(turn(|v| -v.sin()));
        let turned = |g: &mut Graph, x: &View| {
            let n = x.shape[0] / ALL;
            let x = g.reshape(x, &[n, ALL, WIDTH]);
            let out = g.temp(&[n, ALL, WIDTH]);
            let halves = |v: &View| (v.every(2, 2), v.cut(2, 1, WIDTH - 1).every(2, 2));
            let ((a, b), (c, d)) = (halves(&x), halves(&out));
            let part = g.mul(&b, &back);
            g.map_into(Fun::MulAdd, false, &[&a, &cos, &part], &c);
            let part = g.mul(&a, &sin);
            g.map_into(Fun::MulAdd, false, &[&b, &cos, &part], &d);
            g.reshape(&out, &[n * ALL, WIDTH])
        };
        let mut x = l.g.add(&seen, &here);
        for i in 0..4 {
            let at = format!("{AT}.layers.{i}");
            let y = norm(&mut l, &format!("{at}.layer_norm1"), &x, 1e-5)?;
            let [q, k, v] = ["q", "k", "v"].map(|p| l.linear(&format!("{at}.self_attn.{p}_proj"), &y));
            let (q, k) = (turned(&mut l.g, &q?), turned(&mut l.g, &k?));
            let y = l.g.attention(&q, &k, &v?, 1, None);
            let y = l.linear(&format!("{at}.self_attn.o_proj"), &y)?;
            x = l.g.add(&x, &y);

            let y = norm(&mut l, &format!("{at}.layer_norm2"), &x, 1e-5)?;
            let q = l.linear(&format!("{at}.cross_attn_image.q_proj"), &y)?;
            let k = l.linear(&format!("{at}.cross_attn_image.k_proj"), &keys)?;
            let v = l.linear(&format!("{at}.cross_attn_image.v_proj"), &values)?;
            let q = turned(&mut l.g, &q);
            let placed = turned(&mut l.g, &k.cut(0, 0, frames * ALL));
            let k = l.g.concat(&[&placed, &k.cut(0, frames * ALL, parts)], 0);
            let y = l.g.attention(&q, &k, &v, 1, Some(&not));
            let y = l.linear(&format!("{at}.cross_attn_image.o_proj"), &y)?;
            x = l.g.add(&x, &y);

            let y = norm(&mut l, &format!("{at}.layer_norm3"), &x, 1e-5)?;
            let y = l.linear(&format!("{at}.linear1"), &y)?;
            let y = l.g.map(Fun::Relu, &[&y]);
            let y = l.linear(&format!("{at}.linear2"), &y)?;
            x = l.g.add(&x, &y);
        }
        let x = norm(&mut l, &format!("{AT}.layer_norm"), &x, 1e-5)?;
        l.g.output(&x);
        Ok(l.g)
    }

    /// A drawn mask (-10 where the thing is not to 10 where it is) and the frame's description to what is remembered.
    fn keep(&self) -> Result<Graph> {
        const AT: &str = "memory_encoder";
        const EPS: f32 = 1e-6;
        let mut l = self.layers();
        let seen = l.g.input(&[1, PLACES, PLACES, WIDTH]);
        let mut m = l.g.input(&[1, SIDE, SIDE, 1]);
        for i in 0..4 {
            let at = format!("{AT}.mask_downsampler.layers.{i}");
            m = conv(&mut l, &format!("{at}.conv"), &m, 2, 1, 1)?;
            m = norm(&mut l, &format!("{at}.layer_norm"), &m, EPS)?;
            m = l.g.map(Fun::Gelu, &[&m]);
        }
        let m = conv(&mut l, &format!("{AT}.mask_downsampler.final_conv"), &m, 1, 0, 1)?;
        let x = conv(&mut l, &format!("{AT}.feature_projection"), &seen, 1, 0, 1)?;
        let mut x = l.g.add(&x, &m);
        for i in 0..2 {
            let at = format!("{AT}.memory_fuser.layers.{i}");
            // Every value with its 7 x 7 neighbours of the same kind, a neighbour at a time.
            let w = l.weight(&format!("{at}.depthwise_conv.weight"))?.permute(&[2, 3, 1, 0]);
            let b = l.weight(&format!("{at}.depthwise_conv.bias"))?;
            let wide = l.g.pad(&x, &[(0, 0), (3, 3), (3, 3), (0, 0)], 0.0);
            let y = l.g.temp(&x.shape);
            l.g.map_into(Fun::Copy, false, &[&b], &y);
            for (down, across) in (0..49).map(|k| (k / 7, k % 7)) {
                let near = wide.cut(1, down, PLACES).cut(2, across, PLACES);
                l.g.map_into(Fun::Mul, true, &[&near, &w.cut(0, down, 1).cut(1, across, 1)], &y);
            }
            let y = norm(&mut l, &format!("{at}.layer_norm"), &y, EPS)?;
            let y = l.linear(&format!("{at}.pointwise_conv1"), &y)?;
            let y = l.g.map(Fun::Gelu, &[&y]);
            let y = l.linear(&format!("{at}.pointwise_conv2"), &y)?;
            let scale = l.weight(&format!("{at}.scale"))?;
            x = l.g.map(Fun::MulAdd, &[&y, &scale, &x]);
        }
        let x = conv(&mut l, &format!("{AT}.projection"), &x, 1, 0, 1)?;
        l.g.output(&x);
        Ok(l.g)
    }

    // ------------------------------------------------------------------------------------------------ the pen
    /// `points` descriptions of points and a frame's description to four masks (the first the one meant when the points
    /// leave no doubt, the others what else could be meant), how good each is, a pointer for each, and whether the thing
    /// is there (above 0).
    fn draw(&self, points: usize) -> Result<Graph> {
        const AT: &str = "mask_decoder";
        let mut l = self.layers();
        let seen = l.g.input(&[ALL, WIDTH]);
        let fine = l.g.input(&[1, MASK, MASK, WIDTH / 8]);
        let finer = l.g.input(&[1, MASK / 2, MASK / 2, WIDTH / 4]);
        let points = l.g.input(&[points, WIDTH]);
        let own = ["obj_score_token", "iou_token", "mask_tokens"].map(|n| l.weight(&format!("{AT}.{n}.weight")));
        let [there, good, masks] = own;
        let tokens = l.g.concat(&[&there?, &good?, &masks?, &points], 0);
        let blank = l.weight("prompt_encoder.no_mask_embed.weight")?;
        let waves = Waves(self.values("shared_image_embedding.positional_embedding")?);
        let middle = |i: usize| (i as f32 + 0.5) / PLACES as f32;
        let places = (0..ALL).flat_map(|p| waves.of(middle(p % PLACES), middle(p / PLACES))).collect();
        let places = l.g.constant(Weight::own(vec![ALL, WIDTH], places));
        let mut image = l.g.add(&seen, &blank);
        let mut x = tokens.clone();

        let look = |l: &mut Layers, at: &str, q: &View, k: &View, v: &View| -> Result<View> {
            let [q, k, v] = [("q", q), ("k", k), ("v", v)].map(|(p, x)| l.linear(&format!("{at}.{p}_proj"), x));
            let y = l.g.attention(&q?, &k?, &v?, 8, None);
            l.linear(&format!("{at}.o_proj"), &y)
        };
        for i in 0..2 {
            let at = format!("{AT}.transformer.layers.{i}");
            // The first layer's tokens are their own places already.
            let y = if i == 0 {
                look(&mut l, &format!("{at}.self_attn"), &x, &x, &x)?
            } else {
                let q = l.g.add(&x, &tokens);
                let y = look(&mut l, &format!("{at}.self_attn"), &q, &q, &x)?;
                l.g.add(&x, &y)
            };
            x = norm(&mut l, &format!("{at}.layer_norm1"), &y, 1e-5)?;
            let (q, k) = (l.g.add(&x, &tokens), l.g.add(&image, &places));
            let y = look(&mut l, &format!("{at}.cross_attn_token_to_image"), &q, &k, &image)?;
            let y = l.g.add(&x, &y);
            x = norm(&mut l, &format!("{at}.layer_norm2"), &y, 1e-5)?;
            let y = feed(&mut l, &format!("{at}.mlp"), &x, 0, Fun::Relu)?;
            let y = l.g.add(&x, &y);
            x = norm(&mut l, &format!("{at}.layer_norm3"), &y, 1e-5)?;
            let k = l.g.add(&x, &tokens);
            let q = l.g.add(&image, &places);
            let y = look(&mut l, &format!("{at}.cross_attn_image_to_token"), &q, &k, &x)?;
            let y = l.g.add(&image, &y);
            image = norm(&mut l, &format!("{at}.layer_norm4"), &y, 1e-5)?;
        }
        let (q, k) = (l.g.add(&x, &tokens), l.g.add(&image, &places));
        let y = look(&mut l, &format!("{AT}.transformer.final_attn_token_to_image"), &q, &k, &image)?;
        let y = l.g.add(&x, &y);
        let x = norm(&mut l, &format!("{AT}.transformer.layer_norm_final_attn"), &y, 1e-5)?;

        let image = l.g.reshape(&image, &[1, PLACES, PLACES, WIDTH]);
        let y = twice(&mut l, &format!("{AT}.upscale_conv1"), &image)?;
        let y = l.g.add(&y, &finer);
        let y = norm(&mut l, &format!("{AT}.upscale_layer_norm"), &y, 1e-6)?;
        let y = l.g.map(Fun::Gelu, &[&y]);
        let y = twice(&mut l, &format!("{AT}.upscale_conv2"), &y)?;
        let y = l.g.add(&y, &fine);
        let y = l.g.map(Fun::Gelu, &[&y]);
        let y = l.g.reshape(&y, &[MASK * MASK, WIDTH / 8]);
        let pens: Vec<View> = (0..4)
            .map(|i| feed(&mut l, &format!("{AT}.output_hypernetworks_mlps.{i}"), &x.cut(0, 2 + i, 1), 1, Fun::Relu))
            .collect::<Result<_>>()?;
        let pens = l.g.concat(&pens.iter().collect::<Vec<_>>(), 0);
        let masks = l.g.matmul(&pens, &y.t());
        let good = feed(&mut l, &format!("{AT}.iou_prediction_head"), &x.cut(0, 1, 1), 1, Fun::Relu)?;
        let pointers = feed(&mut l, "object_pointer_proj", &x.cut(0, 2, 4), 1, Fun::Relu)?;
        let there = feed(&mut l, &format!("{AT}.pred_obj_score_head"), &x.cut(0, 0, 1), 1, Fun::Relu)?;
        [&masks, &good, &pointers, &there].into_iter().for_each(|v| l.g.output(v));
        Ok(l.g)
    }
}

/// A square picture of `n` values a side in another size [across, down], straight between its values, the edges held.
pub fn stretched(v: &[f32], n: usize, [w, h]: [usize; 2]) -> Vec<f32> {
    let near = |m: usize| -> Vec<(usize, usize, f32)> {
        let place = |i: usize| ((i as f32 + 0.5) * n as f32 / m as f32 - 0.5).max(0.0);
        (0..m).map(|i| (place(i) as usize, (place(i) as usize + 1).min(n - 1), place(i).fract())).collect()
    };
    let (across, down) = (near(w), near(h));
    let mut out = vec![0.0; w * h];
    out.par_chunks_exact_mut(w).zip(&down).for_each(|(row, &(a, b, f))| {
        let (top, low) = (&v[a * n..][..n], &v[b * n..][..n]);
        let line: Vec<f32> = top.iter().zip(low).map(|(a, b)| a + (b - a) * f).collect();
        row.iter_mut().zip(&across).for_each(|(o, &(a, b, f))| *o = line[a] + (line[b] - line[a]) * f);
    });
    out
}

/// Where each of the 64 x 64 places is, in `n` values: sines and cosines of its row, then of its column.
fn waves(n: usize) -> Vec<f32> {
    let part = |at: usize| {
        let at = (at + 1) as f32 / (PLACES as f32 + 1e-6) * TAU;
        (0..n / 2).map(move |i| {
            let v = at / 1e4f32.powf((2 * (i / 2)) as f32 / (n / 2) as f32);
            if i % 2 == 0 { v.sin() } else { v.cos() }
        })
    };
    (0..ALL).flat_map(|p| part(p / PLACES).chain(part(p % PLACES))).collect()
}

/// Waves of many directions over the frame, whose heights at a point say where it is.
struct Waves(Vec<f32>);

impl Waves {
    /// Of a point in shares of the frame.
    fn of(&self, x: f32, y: f32) -> Vec<f32> {
        let (across, down) = self.0.split_at(WIDTH / 2);
        let at: Vec<f32> = across.iter().zip(down).map(|(a, b)| TAU * ((2.0 * x - 1.0) * a + (2.0 * y - 1.0) * b)).collect();
        at.iter().map(|v| v.sin()).chain(at.iter().map(|v| v.cos())).collect()
    }
}

// ---------------------------------------------------------------------------------------------------- following
/// What a point says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Says {
    Not = 0,
    Is = 1,
    /// The corners of a box around it.
    TopLeft = 2,
    LowRight = 3,
}

/// A point in shares of the frame.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub at: [f32; 2],
    pub says: Says,
}

/// A frame as the network describes it.
pub struct Seen {
    fine: Vec<f32>,
    finer: Vec<f32>,
    whole: Vec<f32>,
}

impl Seen {
    /// Fine, finer, whole, each row after row.
    pub fn parts(&self) -> [&[f32]; 3] {
        [&self.fine, &self.finer, &self.whole]
    }
}

/// The thing as it was in a frame.
struct Memory {
    /// Above 0 where it is, 256 x 256.
    mask: Vec<f32>,
    kept: Vec<f32>,
    pointer: Vec<f32>,
}

/// The networks on an engine.
pub struct Sam<'a> {
    engine: &'a mut dyn Engine,
    nets: Nets,
    eye: usize,
    keep: usize,
    /// By how many frames are pointed at, and how many points there are.
    recall: HashMap<usize, usize>,
    draw: HashMap<usize, usize>,
}

impl<'a> Sam<'a> {
    pub fn open(engine: &'a mut dyn Engine, size: Size) -> Result<Sam<'a>> {
        let nets = Nets::open(size)?;
        let (eye, keep) = (engine.load(nets.eye()?)?, engine.load(nets.keep()?)?);
        Ok(Sam { engine, nets, eye, keep, recall: HashMap::new(), draw: HashMap::new() })
    }

    /// A frame of [`SIDE`] x [`SIDE`] RGB pixels.
    pub fn look(&mut self, rgb: &[u8]) -> Result<Seen> {
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
        ensure!(rgb.len() == SIDE * SIDE * 3, "a frame of another size");
        let x: Vec<f32> =
            rgb.as_chunks::<3>().0.iter().flat_map(|p| std::array::from_fn::<_, 3, _>(|c| (p[c] as f32 / 255.0 - MEAN[c]) / SPREAD[c])).collect();
        let mut out = self.engine.run(self.eye, 0, &[&x])?.into_iter();
        let mut next = || out.next().context("the network says less than it should");
        Ok(Seen { fine: next()?, finer: next()?, whole: next()? })
    }

    /// The thing in a frame, from points or (none) from `whole`, the description with the memory in it. Its mask and its
    /// pointer; None where it is not in the frame.
    fn drawn(&mut self, seen: &Seen, whole: &[f32], points: &[Point]) -> Result<(Vec<f32>, Vec<f32>, bool)> {
        let waves = Waves(self.nets.values("prompt_encoder.shared_embedding.positional_embedding")?);
        let kinds = self.nets.values("prompt_encoder.point_embed.weight")?;
        let none = self.nets.values("prompt_encoder.not_a_point_embed.weight")?;
        let mut said: Vec<f32> = Vec::new();
        for p in points {
            // The middle of the pixel.
            let [x, y] = p.at.map(|v| v + 0.5 / SIDE as f32);
            said.extend(waves.of(x, y).iter().zip(&kinds[p.says as usize * WIDTH..]).map(|(a, b)| a + b));
        }
        // Points end with one that is none, and no points are one that is none.
        for _ in 0..1 + points.is_empty() as usize {
            said.extend(&none);
        }
        let n = said.len() / WIDTH;
        let id = match self.draw.get(&n) {
            Some(id) => *id,
            None => {
                let id = self.engine.load(self.nets.draw(n)?)?;
                self.draw.insert(n, id);
                id
            }
        };
        let out = self.engine.run(id, 0, &[whole, &seen.fine, &seen.finer, &said])?;
        let (masks, good, pointers, there) = (&out[0], &out[1], &out[2], out[3][0] > 0.0);
        if !there {
            return Ok((vec![NOWHERE; MASK * MASK], self.nets.values("no_object_pointer")?, false));
        }
        let mask = |i: usize| &masks[i * MASK * MASK..][..MASK * MASK];
        let best = (1..4).reduce(|a, b| if good[b] > good[a] { b } else { a }).unwrap_or(1);
        // One point can mean several things: the best of three. More mean one, unless its edge is in doubt.
        let sure = || {
            let over = |t: f32| mask(0).iter().filter(|v| **v > t).count() as f64;
            over(-0.05) == 0.0 || over(0.05) / over(-0.05) >= 0.98
        };
        let (shape, token) = if points.len() <= 1 { (best, best) } else { (if sure() { 0 } else { best }, 0) };
        Ok((mask(shape).to_vec(), pointers[token * WIDTH..][..WIDTH].to_vec(), true))
    }

    fn remember(&mut self, seen: &Seen, (mask, pointer, there): (Vec<f32>, Vec<f32>, bool), hard: bool) -> Result<Memory> {
        let mut large = stretched(&mask, MASK, [SIDE; 2]);
        large.par_iter_mut().for_each(|v| *v = if hard { if *v > 0.0 { 10.0 } else { -10.0 } } else { 20.0 / (1.0 + (-*v).exp()) - 10.0 });
        let mut kept = self.engine.run(self.keep, 0, &[&seen.whole, &large])?.remove(0);
        if !there {
            let gone = self.nets.values("occlusion_spatial_embedding_parameter")?;
            kept.as_chunks_mut::<KEPT>().0.iter_mut().for_each(|p| p.iter_mut().zip(&gone).for_each(|(a, b)| *a += b));
        }
        Ok(Memory { mask, kept, pointer })
    }
}

/// One thing followed through a clip.
pub struct Thing {
    /// By frame: those it was pointed at in, and those it was followed to.
    asked: Vec<(usize, Memory)>,
    recent: HashMap<usize, Memory>,
    /// Frames of the clip.
    frames: usize,
}

impl Thing {
    pub fn new(frames: usize) -> Thing {
        Thing { asked: Vec::new(), recent: HashMap::new(), frames }
    }

    /// The thing pointed at in frame `f`.
    pub fn point(&mut self, sam: &mut Sam, f: usize, seen: &Seen, points: &[Point]) -> Result<()> {
        let blank = sam.nets.values("no_memory_embedding")?;
        let whole: Vec<f32> = seen.whole.as_chunks::<WIDTH>().0.iter().flat_map(|p| p.iter().zip(&blank).map(|(a, b)| a + b)).collect();
        let drawn = sam.drawn(seen, &whole, points)?;
        self.asked.push((f, sam.remember(seen, drawn, true)?));
        Ok(())
    }

    /// The thing in frame `f`, the frames before it (`back`: after it) followed already: above 0 where it is, 256 x 256.
    pub fn follow(&mut self, sam: &mut Sam, f: usize, seen: &Seen, back: bool) -> Result<&[f32]> {
        if let Some(i) = self.asked.iter().position(|a| a.0 == f) {
            return Ok(&self.asked[i].1.mask);
        }
        let asked = self.asked.len();
        let (frames, parts) = (asked + RECENT, (asked + POINTERS) * PARTS);
        let before = |by: usize| if back { Some(f + by) } else { f.checked_sub(by) };
        let mut kept = vec![0.0; frames * ALL * KEPT];
        let mut pointers = vec![0.0; parts * KEPT];
        let mut ago = vec![None; asked + POINTERS];
        let mut not = vec![NOT; frames * ALL + parts];
        for (i, (at, m)) in self.asked.iter().enumerate() {
            kept[i * ALL * KEPT..][..ALL * KEPT].copy_from_slice(&m.kept);
            not[i * ALL..][..ALL].fill(0.0);
            // Pointers of the frames still to come are not looked at.
            if (*at < f) != back {
                pointers[i * WIDTH..][..WIDTH].copy_from_slice(&m.pointer);
                ago[i] = Some(at.abs_diff(f));
            }
        }
        for by in 1..=POINTERS {
            let Some(m) = before(by).and_then(|at| self.recent.get(&at)) else { continue };
            if by <= RECENT {
                let i = asked + by - 1;
                kept[i * ALL * KEPT..][..ALL * KEPT].copy_from_slice(&m.kept);
                not[i * ALL..][..ALL].fill(0.0);
            }
            let i = asked + by - 1;
            pointers[i * WIDTH..][..WIDTH].copy_from_slice(&m.pointer);
            ago[i] = Some(by);
        }
        // How long ago each pointer is from, as a network's waves put through a layer of its own.
        let (w, b) = (
            sam.nets.values("temporal_positional_encoding_projection_layer.weight")?,
            sam.nets.values("temporal_positional_encoding_projection_layer.bias")?,
        );
        let most = (self.frames.min(POINTERS + 1) as f32 - 1.0).max(1.0);
        let mut when = vec![0.0; parts * KEPT];
        for (i, by) in ago.iter().enumerate().filter_map(|(i, a)| Some((i, (*a)?))) {
            let half = WIDTH / 2;
            let at = |k: usize| by as f32 / most / 1e4f32.powf((2 * (k / 2)) as f32 / half as f32);
            let waves: Vec<f32> = (0..half).map(|k| at(k).sin()).chain((0..half).map(|k| at(k).cos())).collect();
            let place: Vec<f32> = w.as_chunks::<WIDTH>().0.iter().zip(&b).map(|(w, b)| b + w.iter().zip(&waves).map(|(a, b)| a * b).sum::<f32>()).collect();
            when[i * PARTS * KEPT..][..PARTS * KEPT].as_chunks_mut::<KEPT>().0.iter_mut().for_each(|p| p.copy_from_slice(&place));
            not[frames * ALL + i * PARTS..][..PARTS].fill(0.0);
        }
        let id = match sam.recall.get(&asked) {
            Some(id) => *id,
            None => {
                let id = sam.engine.load(sam.nets.recall(asked)?)?;
                sam.recall.insert(asked, id);
                id
            }
        };
        let whole = sam.engine.run(id, 0, &[&seen.whole, &kept, &pointers, &when, &not])?.remove(0);
        let drawn = sam.drawn(seen, &whole, &[])?;
        let m = sam.remember(seen, drawn, false)?;
        // Nothing looks further back than the pointers do; the first frames after the thing was pointed at are looked at again
        // on the way back.
        let first = self.asked.iter().map(|a| a.0).min().unwrap_or(f);
        self.recent.retain(|at, _| at.abs_diff(f) <= POINTERS || (first..=first + POINTERS).contains(at));
        Ok(&self.recent.entry(f).insert_entry(m).into_mut().mask)
    }
}
