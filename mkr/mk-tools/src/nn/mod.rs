//! Neural networks, run by mk itself: a small set of operators ([`Op`]) and a graph over them. A network is a description:
//! read from a `.tflite` ([`tflite`]) or a short table in Rust over a file of published weights ([`weights`]). Two engines
//! run any graph: the processor ([`cpu`]) and the graphics card ([`gpu`]).
//!
//! Everything is channels last, so a linear layer, a 1x1 convolution and an attention's product are the one [`Op::MatMul`].
//! Tensors are read through [`View`]s (an offset and a stride per axis): cutting, transposing, sliding windows and
//! repeating cost nothing until an operator needs its values in a row. A convolution is the product of its windows and its
//! weights; for one along the last axis but one the windows already lie in a row, and nothing is copied at all.
//!
//! Shapes are fixed when a graph is built. What changes between two runs is the inputs' values, the values kept in
//! [`Kind::State`], and one number, the step ([`View::at_step`]), which moves the views that follow it.

pub mod cpu;
pub mod gpu;
mod kernel;
pub mod tflite;
pub mod weights;

use std::sync::Arc;

use anyhow::Result;

use weights::Weight;

pub type Id = usize;

/// How a tensor's values are read: `offset` and a stride per axis, in values. A stride of 0 repeats.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub id: Id,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    /// The offset grows by this much per step.
    pub step: usize,
}

fn row_major(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (1..shape.len()).rev() {
        s[i - 1] = s[i] * shape[i];
    }
    s
}

impl View {
    fn whole(id: Id, shape: &[usize]) -> View {
        View { id, offset: 0, shape: shape.to_vec(), strides: row_major(shape), step: 0 }
    }

    /// How many values are read.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Whether the last `n` axes lie in a row in memory.
    fn packed(&self, n: usize) -> bool {
        let mut want = 1;
        for i in (self.rank() - n..self.rank()).rev() {
            if self.shape[i] != 1 && self.strides[i] != want {
                return false;
            }
            want *= self.shape[i];
        }
        true
    }

    /// The axes in another order.
    pub fn permute(&self, order: &[usize]) -> View {
        assert_eq!(order.len(), self.rank());
        View {
            shape: order.iter().map(|&a| self.shape[a]).collect(),
            strides: order.iter().map(|&a| self.strides[a]).collect(),
            ..self.clone()
        }
    }

    /// The last two axes swapped.
    pub fn t(&self) -> View {
        let mut o: Vec<usize> = (0..self.rank()).collect();
        o.swap(self.rank() - 2, self.rank() - 1);
        self.permute(&o)
    }

    /// `len` values of an axis from `from` on.
    pub fn cut(&self, axis: usize, from: usize, len: usize) -> View {
        assert!(from + len <= self.shape[axis], "cut {from}+{len} of axis {axis} of {:?}", self.shape);
        let mut v = self.clone();
        v.offset += from * v.strides[axis];
        v.shape[axis] = len;
        v
    }

    /// Every `by`-th value of an axis.
    pub fn every(&self, axis: usize, by: usize) -> View {
        let mut v = self.clone();
        v.shape[axis] = v.shape[axis].div_ceil(by);
        v.strides[axis] *= by;
        v
    }

    /// An axis of one value put in before `axis`.
    pub fn unsqueeze(&self, axis: usize) -> View {
        let mut v = self.clone();
        let stride = if axis < v.rank() { v.strides[axis] * v.shape[axis] } else { 1 };
        v.shape.insert(axis, 1);
        v.strides.insert(axis, stride);
        v
    }

    /// An axis split in two, the second of `inner` values.
    pub fn split(&self, axis: usize, inner: usize) -> View {
        assert_eq!(self.shape[axis] % inner, 0, "axis {axis} of {:?} in parts of {inner}", self.shape);
        let mut v = self.clone();
        let s = v.strides[axis];
        v.shape[axis] /= inner;
        v.strides[axis] *= inner;
        v.shape.insert(axis + 1, inner);
        v.strides.insert(axis + 1, s);
        v
    }

    /// Windows of `size` values, `dilation` apart, sliding along `axis` by `stride`: the window's own axis comes just before
    /// the last one.
    pub fn windows(&self, axis: usize, size: usize, stride: usize, dilation: usize) -> View {
        let span = (size - 1) * dilation + 1;
        assert!(self.shape[axis] >= span, "a window of {span} on axis {axis} of {:?}", self.shape);
        let mut v = self.clone();
        let s = v.strides[axis];
        v.shape[axis] = (v.shape[axis] - span) / stride + 1;
        v.strides[axis] *= stride;
        let at = v.rank() - 1;
        v.shape.insert(at, size);
        v.strides.insert(at, s * dilation);
        v
    }

    /// The last `n` axes, which lie in a row, as one.
    fn merge(&self, n: usize) -> View {
        let cut = self.rank() - n;
        let mut v = self.clone();
        v.shape.truncate(cut);
        v.strides.truncate(cut);
        v.shape.push(self.shape[cut..].iter().product());
        v.strides.push(1);
        v
    }

    /// The axes before the last joined where they lie evenly: few batches of many rows.
    fn rows(&self) -> View {
        let k = self.rank() - 1;
        let lead = View { shape: self.shape[..k].to_vec(), strides: self.strides[..k].to_vec(), ..self.clone() };
        let mut v = View::join(&[&lead]).remove(0);
        v.shape.push(self.shape[k]);
        v.strides.push(self.strides[k]);
        v
    }

    /// The view moved by `by` places of `axis` at every step.
    pub fn at_step(&self, axis: usize, by: usize) -> View {
        View { step: self.step + by * self.strides[axis], ..self.clone() }
    }

    /// The view repeated to `shape` (numpy's rule).
    fn broadcast(&self, shape: &[usize]) -> View {
        let lead = shape.len() - self.rank();
        let mut v = View { shape: shape.to_vec(), strides: vec![0; shape.len()], ..self.clone() };
        for (i, (&n, &s)) in self.shape.iter().zip(&self.strides).enumerate() {
            assert!(n == shape[lead + i] || n == 1, "{:?} does not repeat to {shape:?}", self.shape);
            v.strides[lead + i] = if n == 1 { 0 } else { s };
        }
        v
    }

    /// The same values with neighbouring axes joined where every one of `views` allows it: fewer, longer loops.
    fn join(views: &[&View]) -> Vec<View> {
        let mut out: Vec<View> =
            views.iter().map(|v| View { shape: Vec::new(), strides: Vec::new(), ..(*v).clone() }).collect();
        for a in 0..views[0].rank() {
            let n = views[0].shape[a];
            if n == 1 {
                continue;
            }
            let fits = !out[0].shape.is_empty()
                && out.iter().zip(views).all(|(o, v)| *o.strides.last().unwrap() == v.strides[a] * n);
            for (o, v) in out.iter_mut().zip(views) {
                if fits {
                    *o.shape.last_mut().unwrap() *= n;
                    *o.strides.last_mut().unwrap() = v.strides[a];
                } else {
                    o.shape.push(n);
                    o.strides.push(v.strides[a]);
                }
            }
        }
        if out[0].shape.is_empty() {
            for o in &mut out {
                o.shape.push(1);
                o.strides.push(1);
            }
        }
        out
    }
}

/// A function of up to three values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fun {
    Fill(f32),
    Copy,
    Relu,
    /// a kept between two bounds.
    Clamp(f32, f32),
    /// x times the normal distribution's share below x.
    Gelu,
    Sigmoid,
    Tanh,
    Exp,
    Sqrt,
    Rsqrt,
    Square,
    HardSwish,
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    SquaredDifference,
    /// a, or a * b where a is negative.
    Prelu,
    /// a * sigmoid(b).
    Glu,
    /// a * b + c.
    MulAdd,
}

impl Fun {
    pub fn arity(self) -> usize {
        use Fun::*;
        match self {
            Fill(_) => 0,
            Copy | Relu | Clamp(..) | Gelu | Sigmoid | Tanh | Exp | Sqrt | Rsqrt | Square | HardSwish => 1,
            Add | Sub | Mul | Div | Max | Min | SquaredDifference | Prelu | Glu => 2,
            MulAdd => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    Sum,
    Mean,
    Max,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// out = fun(inputs), value by value; `add`: out += fun(inputs).
    Map { fun: Fun, add: bool },
    /// [.., n, k] times [.., k, m], plus [m] when there is a third input; the values of all last axes lie in a row.
    MatMul,
    /// The last axis folded to one value.
    Reduce(Fold),
    /// exp(x) over its sum, along the last axis.
    Softmax,
    /// (x - mean) / sqrt(variance + eps) over the last axis.
    Normalize { eps: f32 },
    /// [b, windows down, windows across, window, channels] times [window, channels], summed over the window: a convolution
    /// that keeps channels apart.
    Depthwise,
    /// [b, h, w, c] to another height and width, bilinear; `half`: a pixel's middle is its place (else its corner);
    /// `corners`: the corners stay.
    Resize { half: bool, corners: bool },
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<View>,
    /// Where the result goes.
    pub out: View,
}

/// Where a tensor's values come from.
#[derive(Clone, Debug)]
pub enum Kind {
    /// Given at every run.
    Input,
    /// Kept between runs and shared by every graph an engine loads, by name; zero at first.
    State(String),
    /// A weight, read through strides of its own.
    Const { weight: Arc<Weight>, strides: Vec<usize>, offset: usize, shape: Vec<usize> },
    Temp,
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub len: usize,
    pub kind: Kind,
}

/// A network ready to run: its steps in order.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub tensors: Vec<Tensor>,
    pub nodes: Vec<Node>,
    pub inputs: Vec<Id>,
    pub outputs: Vec<View>,
}

/// How a convolution slides: per axis (down, across).
#[derive(Clone, Copy, Debug)]
pub struct Slide {
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Zeros before and after, per axis.
    pub pad: [(usize, usize); 2],
}

impl Default for Slide {
    fn default() -> Self {
        Slide { stride: [1, 1], dilation: [1, 1], pad: [(0, 0), (0, 0)] }
    }
}

impl Graph {
    /// Only the outputs listed (in that order), and the steps they need.
    pub fn keep(&mut self, outputs: &[usize]) {
        self.outputs = outputs.iter().map(|&i| self.outputs[i].clone()).collect();
        let mut needed = vec![false; self.tensors.len()];
        self.outputs.iter().for_each(|v| needed[v.id] = true);
        let mut nodes: Vec<Node> = Vec::with_capacity(self.nodes.len());
        for n in self.nodes.drain(..).rev() {
            if needed[n.out.id] || matches!(self.tensors[n.out.id].kind, Kind::State(_)) {
                n.inputs.iter().for_each(|v| needed[v.id] = true);
                nodes.push(n);
            }
        }
        nodes.reverse();
        self.nodes = nodes;
    }

    fn tensor(&mut self, len: usize, kind: Kind) -> Id {
        self.tensors.push(Tensor { len, kind });
        self.tensors.len() - 1
    }

    pub fn input(&mut self, shape: &[usize]) -> View {
        let id = self.tensor(shape.iter().product(), Kind::Input);
        self.inputs.push(id);
        View::whole(id, shape)
    }

    pub fn state(&mut self, name: &str, shape: &[usize]) -> View {
        let id = self.tensor(shape.iter().product(), Kind::State(name.into()));
        View::whole(id, shape)
    }

    pub fn constant(&mut self, weight: Weight) -> View {
        let shape = weight.shape.clone();
        let strides = row_major(&shape);
        let kind = Kind::Const { weight: Arc::new(weight), strides, offset: 0, shape: shape.clone() };
        let id = self.tensor(shape.iter().product(), kind);
        View::whole(id, &shape)
    }

    pub fn number(&mut self, v: f32) -> View {
        self.constant(Weight::own(vec![1], vec![v]))
    }

    /// A new tensor for a result.
    pub fn temp(&mut self, shape: &[usize]) -> View {
        let id = self.tensor(shape.iter().product(), Kind::Temp);
        View::whole(id, shape)
    }

    /// Marks a result the caller reads.
    pub fn output(&mut self, v: &View) {
        let v = if matches!(self.tensors[v.id].kind, Kind::Temp) { self.packed(v, v.rank()) } else { self.copy(v) };
        self.outputs.push(v);
    }

    /// out = fun(inputs) into a part of a tensor.
    pub fn map_into(&mut self, fun: Fun, add: bool, inputs: &[&View], out: &View) {
        assert_eq!(fun.arity(), inputs.len(), "{fun:?}");
        let inputs = inputs.iter().map(|v| v.broadcast(&out.shape)).collect();
        self.nodes.push(Node { op: Op::Map { fun, add }, inputs, out: out.clone() });
    }

    pub fn map(&mut self, fun: Fun, inputs: &[&View]) -> View {
        let rank = inputs.iter().map(|v| v.rank()).max().unwrap_or(1);
        let mut shape = vec![1; rank];
        for v in inputs {
            for (s, &n) in shape[rank - v.rank()..].iter_mut().zip(&v.shape) {
                *s = if *s == 1 { n } else { *s };
            }
        }
        let out = self.temp(&shape);
        self.map_into(fun, false, inputs, &out);
        out
    }

    pub fn copy(&mut self, v: &View) -> View {
        self.map(Fun::Copy, &[v])
    }

    pub fn add(&mut self, a: &View, b: &View) -> View {
        self.map(Fun::Add, &[a, b])
    }

    pub fn mul(&mut self, a: &View, b: &View) -> View {
        self.map(Fun::Mul, &[a, b])
    }

    /// `v` with its last `n` axes in a row: itself when they are, else a copy. A weight is laid out anew instead.
    pub fn packed(&mut self, v: &View, n: usize) -> View {
        if v.packed(n) {
            return v.clone();
        }
        if let Kind::Const { weight, strides, offset, shape } = &self.tensors[v.id].kind
            && View::whole(v.id, shape).strides == *strides
            && v.strides.iter().zip(&v.shape).all(|(s, n)| *s > 0 || *n == 1)
        {
            let kind = Kind::Const {
                weight: weight.clone(),
                strides: v.strides.clone(),
                offset: offset + v.offset,
                shape: v.shape.clone(),
            };
            let id = self.tensor(v.len(), kind);
            return View::whole(id, &v.shape);
        }
        self.copy(v)
    }

    pub fn reshape(&mut self, v: &View, shape: &[usize]) -> View {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{:?} as {shape:?}", v.shape);
        let v = self.packed(v, v.rank());
        View { strides: row_major(shape), shape: shape.to_vec(), ..v }
    }

    /// `value` put around `v`: per axis, how much before and after.
    pub fn pad(&mut self, v: &View, by: &[(usize, usize)], value: f32) -> View {
        if by.iter().all(|p| *p == (0, 0)) {
            return v.clone();
        }
        let shape: Vec<usize> = v.shape.iter().zip(by).map(|(n, p)| n + p.0 + p.1).collect();
        let out = self.temp(&shape);
        self.map_into(Fun::Fill(value), false, &[], &out);
        let mut inner = out.clone();
        for (a, p) in by.iter().enumerate() {
            inner = inner.cut(a, p.0, v.shape[a]);
        }
        self.map_into(Fun::Copy, false, &[v], &inner);
        out
    }

    pub fn concat(&mut self, parts: &[&View], axis: usize) -> View {
        let mut shape = parts[0].shape.clone();
        shape[axis] = parts.iter().map(|p| p.shape[axis]).sum();
        let out = self.temp(&shape);
        let mut at = 0;
        for p in parts {
            self.map_into(Fun::Copy, false, &[p], &out.cut(axis, at, p.shape[axis]));
            at += p.shape[axis];
        }
        out
    }

    /// [.., n, k] times [.., k, m] (the leading axes repeat as numpy's do).
    pub fn matmul(&mut self, a: &View, b: &View) -> View {
        let (a, b) = (self.packed(a, 1), self.packed(b, 1));
        let rows = a.rows();
        if b.rank() == 2 && rows.rank() < a.rank() {
            let y = self.matmul(&rows, &b);
            let mut shape = a.shape.clone();
            *shape.last_mut().unwrap() = b.shape[1];
            return self.reshape(&y, &shape);
        }
        let rank = a.rank().max(b.rank());
        let dim = |v: &View, i: usize| if i + v.rank() < rank { 1 } else { v.shape[i + v.rank() - rank] };
        let mut shape: Vec<usize> = (0..rank - 2).map(|i| dim(&a, i).max(dim(&b, i))).collect();
        let (n, k, m) = (a.shape[a.rank() - 2], a.shape[a.rank() - 1], b.shape[b.rank() - 1]);
        assert_eq!(k, b.shape[b.rank() - 2], "{:?} times {:?}", a.shape, b.shape);
        let spread = |v: &View, last: [usize; 2]| v.broadcast(&[&shape[..], &last].concat());
        let inputs = vec![spread(&a, [n, k]), spread(&b, [k, m])];
        shape.extend([n, m]);
        let out = self.temp(&shape);
        self.nodes.push(Node { op: Op::MatMul, inputs, out: out.clone() });
        out
    }

    /// x times weights [out, in], plus a bias, along the last axis.
    pub fn linear(&mut self, x: &View, w: &View, b: Option<&View>) -> View {
        let y = self.matmul(x, &w.t());
        self.plus(y, b)
    }

    /// `b` added onto a result nobody else reads.
    fn plus(&mut self, y: View, b: Option<&View>) -> View {
        let Some(b) = b else { return y };
        let b = self.packed(b, 1);
        match self.nodes.last_mut() {
            // The product just made takes it along, when it is as wide: one of a few groups is narrower.
            Some(n) if n.op == Op::MatMul && n.inputs.len() == 2 && n.out.id == y.id && b.rank() == 1 && n.out.shape.last() == b.shape.last() => n.inputs.push(b),
            _ => self.map_into(Fun::Copy, true, &[&b], &y),
        }
        y
    }

    fn last(&mut self, op: Op, x: &View, keep: bool) -> View {
        let x = self.packed(x, 1);
        let mut shape = x.shape.clone();
        if !keep {
            *shape.last_mut().unwrap() = 1;
        }
        let out = self.temp(&shape);
        self.nodes.push(Node { op, inputs: vec![x], out: out.clone() });
        out
    }

    pub fn softmax(&mut self, x: &View) -> View {
        self.last(Op::Softmax, x, true)
    }

    /// The last axis folded; it stays, with one value.
    pub fn reduce(&mut self, how: Fold, x: &View) -> View {
        self.last(Op::Reduce(how), x, false)
    }

    /// Mean 0 and variance 1 over the last `n` axes, then times `w` plus `b` along the last one.
    pub fn norm(&mut self, x: &View, n: usize, eps: f32, w: &View, b: &View) -> View {
        let cut = x.rank() - n;
        let mut shape = x.shape[..cut].to_vec();
        shape.push(x.shape[cut..].iter().product());
        let flat = if n == 1 { x.clone() } else { self.reshape(x, &shape) };
        let y = self.last(Op::Normalize { eps }, &flat, true);
        let y = self.reshape(&y, &x.shape);
        self.map_into(Fun::MulAdd, false, &[&y, w, b], &y);
        y
    }

    /// Gated: the first half of the last axis times the sigmoid of the second.
    pub fn glu(&mut self, x: &View) -> View {
        let (a, n) = (x.rank() - 1, x.shape[x.rank() - 1] / 2);
        self.map(Fun::Glu, &[&x.cut(a, 0, n), &x.cut(a, n, n)])
    }

    /// Attention of [t, d] queries over [s, d] keys and values, in `heads` parts: every query takes the values' mean,
    /// weighted by how alike it is to their keys ([`Graph::shares`]).
    pub fn attention(&mut self, q: &View, k: &View, v: &View, heads: usize, mask: Option<&View>) -> View {
        let part = |x: &View| x.split(1, x.shape[1] / heads);
        let (k, v) = (part(k).permute(&[1, 2, 0]), part(v).permute(&[1, 0, 2]));
        self.attend(q, &k, &v, mask)
    }

    /// The weights [heads, t, s] of [t, d] queries over keys [heads, d / heads, s]: the softmax of their products over the
    /// root of d / heads, plus `mask`.
    pub fn shares(&mut self, q: &View, k: &View, mask: Option<&View>) -> View {
        let q = q.split(1, k.shape[1]).permute(&[1, 0, 2]);
        let scale = self.number(1.0 / (k.shape[1] as f32).sqrt());
        let q = self.mul(&q, &scale);
        let score = self.matmul(&q, k);
        if let Some(m) = mask {
            self.map_into(Fun::Copy, true, &[m], &score);
        }
        self.softmax(&score)
    }

    /// [`Graph::attention`] with keys [heads, d / heads, s] and values [heads, s, d / heads] already apart. Many queries go
    /// in turns: the weights of all of them at once would need gigabytes.
    pub fn attend(&mut self, q: &View, k: &View, v: &View, mask: Option<&View>) -> View {
        const MOST: usize = 1 << 25;
        let (heads, d, t, s) = (k.shape[0], k.shape[1], q.shape[0], k.shape[2]);
        let (k, v) = (self.packed(k, 1), self.packed(v, 1));
        let out = self.temp(&[t, heads, d]);
        let turn = (MOST / (heads * s)).max(1);
        for from in (0..t).step_by(turn) {
            let n = turn.min(t - from);
            let mask = mask.map(|m| if m.shape[m.rank() - 2] == t { m.cut(m.rank() - 2, from, n) } else { m.clone() });
            let share = self.shares(&q.cut(0, from, n), &k, mask.as_ref());
            let y = self.matmul(&share, &v);
            self.map_into(Fun::Copy, false, &[&y.permute(&[1, 0, 2])], &out.cut(0, from, n));
        }
        self.reshape(&out, &[t, heads * d])
    }

    /// A convolution of [b, h, w, c] with weights [out, h, w, c / groups].
    pub fn conv(&mut self, x: &View, w: &View, bias: Option<&View>, how: Slide, groups: usize) -> View {
        let x = self.pad(x, &[(0, 0), how.pad[0], how.pad[1], (0, 0)], 0.0);
        let [out, kh, kw, part] = w.shape[..] else { panic!("weights {:?}", w.shape) };
        let win = x
            .windows(1, kh, how.stride[0], how.dilation[0])
            .windows(2, kw, how.stride[1], how.dilation[1]);
        let [b, h, wd] = [0, 1, 2].map(|a| win.shape[a]);
        let c = x.shape[3];
        assert_eq!(c, part * groups, "{:?} with weights {:?} in {groups} groups", x.shape, w.shape);
        let k = kh * kw * part;
        let y = if groups == 1 {
            let rows = self.packed(&win, 3).merge(3);
            let w = self.reshape(w, &[out, k]);
            self.matmul(&rows, &w.t())
        } else if groups == c && out == c {
            let w = self.reshape(&w.permute(&[1, 2, 3, 0]), &[kh, kw, c]);
            let y = self.temp(&[b, h, wd, c]);
            self.nodes.push(Node { op: Op::Depthwise, inputs: vec![win, w], out: y.clone() });
            y
        } else {
            let apart = win.split(5, part).permute(&[5, 0, 1, 2, 3, 4, 6]);
            let rows = self.reshape(&apart, &[groups, b * h * wd, k]);
            let w = self.reshape(w, &[groups, out / groups, k]);
            let y = self.matmul(&rows, &w.t());
            self.reshape(&y.permute(&[1, 0, 2]), &[b, h, wd, out])
        };
        self.plus(y, bias)
    }

    /// The transpose of a convolution along the second axis of [b, h, w, c], with weights [c, window, out]: every value
    /// spreads its weights over a window, the windows `stride` apart, and what overlaps adds up.
    pub fn conv_transpose(&mut self, x: &View, w: &View, bias: Option<&View>, stride: usize) -> View {
        let [c, k, out] = w.shape[..] else { panic!("weights {:?}", w.shape) };
        let [b, h, wd] = [0, 1, 2].map(|a| x.shape[a]);
        let w = self.reshape(w, &[c, k * out]);
        let y = self.matmul(x, &w);
        let spread = y.split(3, out).permute(&[0, 1, 3, 2, 4]);
        let sum = self.temp(&[b, (h - 1) * stride + k, wd, out]);
        self.map_into(Fun::Fill(0.0), false, &[], &sum);
        // One stretch of every window at a time: within it nothing overlaps.
        for from in (0..k).step_by(stride) {
            let n = stride.min(k - from);
            let mut to = sum.clone();
            to.offset += from * to.strides[1];
            to.shape[1] = h * stride;
            self.map_into(Fun::Copy, true, &[&spread.cut(2, from, n)], &to.split(1, stride).cut(2, 0, n));
        }
        self.plus(sum, bias)
    }
}

/// Which tensors share memory: each temporary has a slot from the step that makes it to the last that reads it.
struct Plan {
    /// Per tensor, its slot (temporaries only).
    slot: Vec<usize>,
    /// Values each slot holds.
    sizes: Vec<usize>,
}

impl Plan {
    fn of(g: &Graph) -> Plan {
        let mut last = vec![0; g.tensors.len()];
        for (i, n) in g.nodes.iter().enumerate() {
            for v in n.inputs.iter().chain([&n.out]) {
                last[v.id] = i;
            }
        }
        for v in &g.outputs {
            last[v.id] = usize::MAX;
        }
        let mut plan = Plan { slot: vec![usize::MAX; g.tensors.len()], sizes: Vec::new() };
        let mut free: Vec<usize> = Vec::new();
        for (i, n) in g.nodes.iter().enumerate() {
            let id = n.out.id;
            if matches!(g.tensors[id].kind, Kind::Temp) && plan.slot[id] == usize::MAX {
                let need = g.tensors[id].len;
                // The smallest free slot that holds it, else the largest, made larger.
                let fits = |s: &usize| plan.sizes[*s] >= need;
                let pick = free.iter().copied().filter(fits).min_by_key(|s| plan.sizes[*s]);
                let pick = pick.or_else(|| free.iter().copied().max_by_key(|s| plan.sizes[*s]));
                plan.slot[id] = match pick {
                    Some(s) => {
                        free.retain(|f| *f != s);
                        plan.sizes[s] = plan.sizes[s].max(need);
                        s
                    }
                    None => {
                        plan.sizes.push(need);
                        plan.sizes.len() - 1
                    }
                };
            }
            let mut done: Vec<usize> = n.inputs.iter().chain([&n.out]).map(|v| v.id).filter(|v| last[*v] == i).collect();
            done.sort_unstable();
            done.dedup();
            free.extend(done.into_iter().map(|v| plan.slot[v]).filter(|s| *s != usize::MAX));
        }
        plan
    }
}

/// Named weights put into a graph as its layers ask for them.
pub struct Layers<'a> {
    pub g: Graph,
    pub w: &'a weights::Weights,
}

impl Layers<'_> {
    pub fn weight(&mut self, name: &str) -> Result<View> {
        Ok(self.g.constant(self.w.get(name)?))
    }

    /// The layer `name`: its `.weight` [out, in] and, when it has one, its `.bias`.
    pub fn linear(&mut self, name: &str, x: &View) -> Result<View> {
        let w = self.weight(&format!("{name}.weight"))?;
        let b = self.bias(name)?;
        Ok(self.g.linear(x, &w, b.as_ref()))
    }

    pub fn bias(&mut self, name: &str) -> Result<Option<View>> {
        let name = format!("{name}.bias");
        if self.w.has(&name) { self.weight(&name).map(Some) } else { Ok(None) }
    }

    /// The norm `name` over the last `n` axes.
    pub fn norm(&mut self, name: &str, x: &View, n: usize) -> Result<View> {
        let (w, b) = (self.weight(&format!("{name}.weight"))?, self.weight(&format!("{name}.bias"))?);
        Ok(self.g.norm(x, n, 1e-5, &w, &b))
    }
}

/// What runs graphs. Weights and states are shared between the graphs of one engine.
pub trait Engine {
    /// Makes a graph ready; the number it is run by.
    fn load(&mut self, graph: Graph) -> Result<usize>;
    /// The outputs' values for these inputs, at a step.
    fn run(&mut self, program: usize, step: usize, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>>;
    /// Every state back to zero.
    fn clear(&mut self);
}

/// `work` with the engine to use now: the graphics card when there is one and nobody computes on it, else the processor.
/// `MK_NN` picks one: `gpu` waits for its turn, `cpu` leaves the card alone. `half`: the network was trained in 16-bit
/// floats, and the card may run it so.
pub fn with_engine<R>(half: bool, work: impl FnOnce(&mut dyn Engine) -> Result<R>) -> Result<R> {
    let wish = std::env::var("MK_NN").unwrap_or_default();
    if wish != "cpu" {
        match gpu::Gpu::new(half, wish == "gpu") {
            Ok(Some(mut gpu)) => return work(&mut gpu),
            Ok(None) => eprintln!("  the graphics card is taken: on the processor (MK_NN=gpu waits for the card)"),
            Err(e) if wish == "gpu" => return Err(e),
            Err(e) => eprintln!("  on the processor ({e:#})"),
        }
    }
    work(&mut cpu::Cpu::new(true))
}
