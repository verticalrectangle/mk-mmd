//! Networks read from TensorFlow Lite files, and from the bundles (`.task`: a plain zip, nothing packed) MediaPipe
//! publishes them in. A file is tables of offsets (FlatBuffers); its operators become ours, its weights stay where they
//! lie.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use super::weights::{Dtype, Weight, open};
use super::{Fold, Fun, Graph, Op, Slide, View};

/// A bundle's files: where each lies in it.
pub struct Bundle {
    path: PathBuf,
    map: Arc<Mmap>,
    files: HashMap<String, (usize, usize)>,
}

fn u16_at(b: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?) as usize)
}

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
}

impl Bundle {
    pub fn open(path: &Path) -> Result<Bundle> {
        let map = open(path)?;
        let files = Self::list(&map).with_context(|| format!("{} is not a model bundle", path.display()))?;
        Ok(Bundle { path: path.into(), map, files })
    }

    /// The zip's own list, at its end.
    fn list(b: &[u8]) -> Option<HashMap<String, (usize, usize)>> {
        let end = (0..=b.len().checked_sub(22)?).rev().find(|&i| b[i..].starts_with(b"PK\x05\x06"))?;
        let mut at = u32_at(b, end + 16)?;
        let mut out = HashMap::new();
        for _ in 0..u16_at(b, end + 10)? {
            let packed = u16_at(b, at + 10)? != 0;
            let size = u32_at(b, at + 24)?;
            let (name, extra, note) = (u16_at(b, at + 28)?, u16_at(b, at + 30)?, u16_at(b, at + 32)?);
            let head = u32_at(b, at + 42)?;
            let text = String::from_utf8_lossy(b.get(at + 46..at + 46 + name)?).into_owned();
            let from = head + 30 + u16_at(b, head + 26)? + u16_at(b, head + 28)?;
            if !packed && from + size <= b.len() {
                out.insert(text, (from, size));
            }
            at += 46 + name + extra + note;
        }
        Some(out)
    }

    pub fn file(&self, name: &str) -> Result<&[u8]> {
        let (at, n) = self.files.get(name).with_context(|| format!("{}: no {name} in it", self.path.display()))?;
        Ok(&self.map[*at..at + n])
    }

    /// The network `name` as a graph: its outputs in the file's order.
    pub fn network(&self, name: &str) -> Result<Graph> {
        self.file(name)?;
        let (at, n) = self.files[name];
        Reader { map: &self.map, base: at, len: n }.graph().with_context(|| format!("{}: {name}", self.path.display()))
    }
}

/// A table of a FlatBuffers file: its fields by number, those left out at their defaults.
#[derive(Clone, Copy)]
struct Table<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Table<'a> {
    fn new(b: &'a [u8], at: usize) -> Table<'a> {
        Table { b, at }
    }

    /// Where field `i` lies.
    fn field(&self, i: usize) -> Option<usize> {
        let back = i32::from_le_bytes(self.b.get(self.at..self.at + 4)?.try_into().ok()?);
        let list = (self.at as isize - back as isize) as usize;
        let slot = 4 + 2 * i;
        if slot >= u16_at(self.b, list)? {
            return None;
        }
        u16_at(self.b, list + slot).filter(|o| *o != 0).map(|o| self.at + o)
    }

    fn byte(&self, i: usize) -> i8 {
        self.field(i).and_then(|p| self.b.get(p)).map_or(0, |b| *b as i8)
    }

    fn int(&self, i: usize, default: i32) -> i32 {
        self.field(i).and_then(|p| u32_at(self.b, p)).map_or(default, |v| v as u32 as i32)
    }

    /// What field `i` points at.
    fn far(&self, i: usize) -> Option<usize> {
        let p = self.field(i)?;
        Some(p + u32_at(self.b, p)?)
    }

    fn table(&self, i: usize) -> Option<Table<'a>> {
        self.far(i).map(|p| Table::new(self.b, p))
    }

    /// A list's place and length.
    fn list(&self, i: usize) -> (usize, usize) {
        self.far(i).and_then(|p| Some((p + 4, u32_at(self.b, p)?))).unwrap_or((0, 0))
    }

    fn ints(&self, i: usize) -> Vec<i32> {
        let (at, n) = self.list(i);
        (0..n).filter_map(|k| u32_at(self.b, at + 4 * k)).map(|v| v as u32 as i32).collect()
    }

    fn tables(&self, i: usize) -> Vec<Table<'a>> {
        let (at, n) = self.list(i);
        (0..n).filter_map(|k| Some(Table::new(self.b, at + 4 * k + u32_at(self.b, at + 4 * k)?))).collect()
    }
}

struct Reader<'a> {
    map: &'a Arc<Mmap>,
    base: usize,
    len: usize,
}

/// A convolution's window along one axis as "same" pads it: the result has a value every `stride`.
fn same(len: usize, window: usize, stride: usize, dilation: usize) -> (usize, usize) {
    let span = (window - 1) * dilation + 1;
    let all = ((len.div_ceil(stride) - 1) * stride + span).saturating_sub(len);
    (all / 2, all - all / 2)
}

/// A step's own activation.
fn activate(g: &mut Graph, y: View, kind: i8) -> Result<View> {
    let fun = match kind {
        0 => return Ok(y),
        1 => Fun::Relu,
        2 => Fun::Clamp(-1.0, 1.0),
        3 => Fun::Clamp(0.0, 6.0),
        4 => Fun::Tanh,
        k => bail!("activation {k} is not known"),
    };
    Ok(g.map(fun, &[&y]))
}

impl Reader<'_> {
    fn graph(&self) -> Result<Graph> {
        let b = &self.map[self.base..self.base + self.len];
        let model = Table::new(b, u32_at(b, 0).context("an empty file")?);
        let codes: Vec<i32> = model.tables(1).iter().map(|c| c.int(3, 0).max(c.byte(0) as i32)).collect();
        let buffers = model.tables(4);
        let main = *model.tables(2).first().context("it has no network")?;
        let tensors = main.tables(0);
        let shape = |i: usize| -> Vec<usize> { tensors[i].ints(0).iter().map(|n| *n as usize).collect() };
        // A tensor's weight, when the file holds its values.
        let weight = |i: usize| -> Result<Option<Weight>> {
            let t = tensors[i];
            let (at, n) = buffers.get(t.int(2, 0) as usize).map_or((0, 0), |b| b.list(0));
            if n == 0 {
                return Ok(None);
            }
            let dtype = match t.byte(1) {
                0 => Dtype::F32,
                1 => Dtype::F16,
                2 => Dtype::I32,
                9 => Dtype::I8,
                k => bail!("tensor {i} has the type {k}, which is not known"),
            };
            if let Some(sparse) = t.table(6) {
                let kept = Weight::map(self.map, self.base + at, dtype, vec![n / dtype.size()])?.values();
                return Ok(Some(Weight::own(shape(i), spread_out(sparse, &kept, &shape(i))?)));
            }
            Ok(Some(Weight::map(self.map, self.base + at, dtype, shape(i))?))
        };
        let numbers = |i: i32| -> Result<Vec<i64>> {
            let w = weight(i as usize)?.context("a shape that is computed is not supported")?;
            Ok(w.values().iter().map(|v| *v as i64).collect())
        };

        let mut g = Graph::default();
        let mut views: Vec<Option<View>> = vec![None; tensors.len()];
        for i in main.ints(1) {
            views[i as usize] = Some(g.input(&shape(i as usize)));
        }
        for step in main.tables(3) {
            let code = *codes.get(step.int(0, 0) as usize).context("a step of no known kind")?;
            let (inputs, outputs) = (step.ints(1), step.ints(2));
            let opt = step.table(4).unwrap_or(Table::new(&[], 0));
            for &i in inputs.iter().filter(|i| **i >= 0) {
                if views[i as usize].is_none()
                    && let Some(w) = weight(i as usize)?
                {
                    views[i as usize] = Some(g.constant(w));
                }
            }
            let given = |k: usize| -> Option<View> { inputs.get(k).filter(|i| **i >= 0).and_then(|i| views[*i as usize].clone()) };
            let x = given(0).context("a step without its input")?;
            let to = shape(outputs[0] as usize);
            let second = || given(1).context("a step without its second input");
            let slide = |h: usize, w: usize, dilation: [usize; 2]| {
                let stride = [opt.int(2, 1) as usize, opt.int(1, 1) as usize];
                let pad = if opt.byte(0) == 0 {
                    [same(x.shape[1], h, stride[0], dilation[0]), same(x.shape[2], w, stride[1], dilation[1])]
                } else {
                    [(0, 0); 2]
                };
                Slide { stride, dilation, pad }
            };
            let y = match code {
                // DEQUANTIZE, DENSIFY: weights are widened and filled out where they are read.
                6 | 124 => x.clone(),
                0 | 18 | 41 | 42 => {
                    let fun = match code {
                        0 => Fun::Add,
                        18 => Fun::Mul,
                        41 => Fun::Sub,
                        _ => Fun::Div,
                    };
                    let y = g.map(fun, &[&x, &second()?]);
                    activate(&mut g, y, opt.byte(0))?
                }
                99 => g.map(Fun::SquaredDifference, &[&x, &second()?]),
                54 => g.map(Fun::Prelu, &[&x, &second()?]),
                55 => g.map(Fun::Max, &[&x, &second()?]),
                57 => g.map(Fun::Min, &[&x, &second()?]),
                14 => g.map(Fun::Sigmoid, &[&x]),
                19 => g.map(Fun::Relu, &[&x]),
                21 => g.map(Fun::Clamp(0.0, 6.0), &[&x]),
                28 => g.map(Fun::Tanh, &[&x]),
                75 => g.map(Fun::Sqrt, &[&x]),
                76 => g.map(Fun::Rsqrt, &[&x]),
                92 => g.map(Fun::Square, &[&x]),
                117 => g.map(Fun::HardSwish, &[&x]),
                59 => {
                    let minus = g.number(-1.0);
                    g.mul(&x, &minus)
                }
                25 => g.softmax(&x),
                // CONV_2D, DEPTHWISE_CONV_2D
                3 | 4 => {
                    let (w, bias) = (second()?, given(2));
                    let (h, wd) = (w.shape[1], w.shape[2]);
                    let far = if code == 3 { 4 } else { 5 };
                    let how = slide(h, wd, [opt.int(far + 1, 1) as usize, opt.int(far, 1) as usize]);
                    let y = if code == 3 {
                        g.conv(&x, &w, bias.as_ref(), how, 1)
                    } else {
                        g.conv(&x, &w.permute(&[3, 1, 2, 0]), bias.as_ref(), how, x.shape[3])
                    };
                    activate(&mut g, y, opt.byte(if code == 3 { 3 } else { 4 }))?
                }
                // FULLY_CONNECTED
                9 => {
                    let w = second()?;
                    let k = w.shape[1];
                    let rows = g.reshape(&x, &[x.len() / k, k]);
                    let y = g.linear(&rows, &w, given(2).as_ref());
                    activate(&mut g, y, opt.byte(0))?
                }
                // AVERAGE_POOL_2D, MAX_POOL_2D
                1 | 17 => {
                    let (h, w) = (opt.int(4, 1) as usize, opt.int(3, 1) as usize);
                    let how = slide(h, w, [1, 1]);
                    ensure!(code == 17 || how.pad == [(0, 0); 2], "an average over a border is not supported");
                    let x = g.pad(&x, &[(0, 0), how.pad[0], how.pad[1], (0, 0)], f32::MIN);
                    let win = x.windows(1, h, how.stride[0], 1).windows(2, w, how.stride[1], 1);
                    // Every place of the window in turn, over all windows at once.
                    let one = |i: usize| win.permute(&[3, 4, 0, 1, 2, 5]).cut(0, i / w, 1).cut(1, i % w, 1);
                    let y = g.copy(&one(0));
                    for i in 1..h * w {
                        g.map_into(if code == 17 { Fun::Max } else { Fun::Add }, false, &[&y, &one(i)], &y);
                    }
                    if code == 1 {
                        let by = g.number(1.0 / (h * w) as f32);
                        g.map_into(Fun::Mul, false, &[&y, &by], &y);
                    }
                    let y = g.reshape(&y, &to);
                    activate(&mut g, y, opt.byte(5))?
                }
                // MEAN, SUM
                40 | 74 => {
                    let rank = x.rank() as i64;
                    let axes: Vec<usize> = numbers(inputs[1])?.iter().map(|a| a.rem_euclid(rank) as usize).collect();
                    let mut order: Vec<usize> = (0..x.rank()).filter(|a| !axes.contains(a)).collect();
                    let kept = order.len();
                    order.extend(&axes);
                    let turned = g.packed(&x.permute(&order), axes.len()).merge(x.rank() - kept);
                    g.reduce(if code == 40 { Fold::Mean } else { Fold::Sum }, &turned)
                }
                22 | 43 | 70 => x.clone(),
                // RESIZE_BILINEAR
                23 => {
                    let x = g.packed(&x, 1);
                    let y = g.temp(&to);
                    let op = Op::Resize { corners: opt.byte(2) != 0, half: opt.byte(3) != 0 };
                    g.nodes.push(super::Node { op, inputs: vec![x], out: y.clone() });
                    y
                }
                34 => {
                    let by: Vec<(usize, usize)> =
                        numbers(inputs[1])?.chunks_exact(2).map(|p| (p[0] as usize, p[1] as usize)).collect();
                    g.pad(&x, &by, 0.0)
                }
                2 => {
                    let parts: Vec<View> = (0..inputs.len()).filter_map(given).collect();
                    ensure!(parts.len() == inputs.len(), "a part is missing");
                    let axis = opt.int(0, 0).rem_euclid(to.len() as i32) as usize;
                    let y = g.concat(&parts.iter().collect::<Vec<_>>(), axis);
                    activate(&mut g, y, opt.byte(1))?
                }
                39 => {
                    let order: Vec<usize> = numbers(inputs[1])?.iter().map(|a| *a as usize).collect();
                    x.permute(&order)
                }
                // STRIDED_SLICE
                45 => {
                    ensure!(opt.int(2, 0) == 0 && opt.int(3, 0) == 0, "this cut is not supported");
                    let (from, till, by) = (numbers(inputs[1])?, numbers(inputs[2])?, numbers(inputs[3])?);
                    let mut y = x.clone();
                    for a in 0..from.len() {
                        let n = x.shape[a] as i64;
                        ensure!(by[a] > 0, "a cut backwards is not supported");
                        let place = |v: i64| (if v < 0 { v + n } else { v }).clamp(0, n);
                        let open = |mask: usize| opt.int(mask, 0) >> a & 1 == 1;
                        let start = if open(0) { 0 } else { place(from[a]) };
                        let end = if open(4) { start + 1 } else if open(1) { n } else { place(till[a]) };
                        y = y.cut(a, start as usize, (end - start).max(0) as usize).every(a, by[a] as usize);
                    }
                    y
                }
                // DEPTH_TO_SPACE
                5 => {
                    let n = opt.int(0, 1) as usize;
                    let c = to[3];
                    x.split(3, c).split(3, n).permute(&[0, 1, 3, 2, 4, 5])
                }
                k => bail!("operator {k} of TensorFlow Lite has no counterpart yet"),
            };
            let y = if y.shape == to { y } else { g.reshape(&y, &to) };
            views[outputs[0] as usize] = Some(y);
        }
        for i in main.ints(2) {
            let v = views[i as usize].clone().context("an output nothing computes")?;
            g.output(&v);
        }
        Ok(g)
    }
}

/// A sparse tensor's values put in their places: its axes (and, after them, the axes of its blocks) are walked in the
/// file's order, each either whole or by a list of the places that hold something.
fn spread_out(t: Table, kept: &[f32], shape: &[usize]) -> Result<Vec<f32>> {
    let order: Vec<usize> = t.ints(0).iter().map(|v| *v as usize).collect();
    let blocks: Vec<usize> = t.ints(1).iter().map(|v| *v as usize).collect();
    let list = |t: Table, kind: usize| -> Vec<usize> {
        let Some(v) = t.table(kind + 1) else { return Vec::new() };
        match t.byte(kind) {
            1 => v.ints(0).iter().map(|v| *v as usize).collect(),
            2 => {
                let (at, n) = v.list(0);
                (0..n).filter_map(|k| u16_at(v.b, at + 2 * k)).collect()
            }
            _ => {
                let (at, n) = v.list(0);
                v.b[at..at + n].iter().map(|v| *v as usize).collect()
            }
        }
    };
    enum Axis {
        Whole(usize),
        Listed(Vec<usize>, Vec<usize>),
    }
    let axes: Vec<Axis> = t
        .tables(2)
        .iter()
        .map(|d| if d.byte(0) == 0 { Axis::Whole(d.int(1, 0) as usize) } else { Axis::Listed(list(*d, 2), list(*d, 4)) })
        .collect();
    ensure!(axes.len() == order.len() && order.len() == shape.len() + blocks.len(), "a sparse weight of a kind not known");
    let strides = super::row_major(shape);
    // How far one step along each walked axis goes: a block's axis by one, the axis it is cut from by the block.
    let size = |axis: usize| -> Result<usize> {
        let at = order.iter().position(|o| *o == axis).context("a block without its axis")?;
        match axes[at] {
            Axis::Whole(n) => Ok(n),
            Axis::Listed(..) => bail!("a sparse block is not known"),
        }
    };
    let mut far = strides.clone();
    for (i, &of) in blocks.iter().enumerate() {
        far.push(strides[of]);
        far[of] *= size(shape.len() + i)?;
    }
    let far: Vec<usize> = order.iter().map(|o| far[*o]).collect();
    let mut out = vec![0f32; shape.iter().product()];
    // (axis, which place of the axis before, where in the result)
    let mut now = vec![(0usize, 0usize)];
    for (axis, far) in axes.iter().zip(&far) {
        let mut next = Vec::new();
        for (k, at) in now {
            match axis {
                Axis::Whole(n) => next.extend((0..*n).map(|i| (k * n + i, at + i * far))),
                Axis::Listed(from, places) => {
                    let (a, b) = (*from.get(k).context("a cut list")?, *from.get(k + 1).context("a cut list")?);
                    for i in a..b {
                        next.push((i, at + places.get(i).context("a cut list")? * far));
                    }
                }
            }
        }
        now = next;
    }
    for (k, at) in now {
        *out.get_mut(at).context("a value outside its weight")? = *kept.get(k).context("a value that is not there")?;
    }
    Ok(out)
}
