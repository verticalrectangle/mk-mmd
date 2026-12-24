//! Graphs on the processor.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::kernel::{self as K, Panels, RUN, Shared};
use super::weights::Dtype;
use super::{Engine, Fold, Fun, Graph, Kind, Node, Op, Plan, View};

/// What tells a laid-out weight from another: which, and read how.
type Key = (usize, usize, Vec<usize>, Vec<usize>);

/// A matrix of weights, ready for the product, in the precision its file has.
#[derive(Clone)]
enum Ready {
    F32(Arc<Panels<f32>>),
    F16(Arc<Panels<u16>>),
}

/// A step as the processor takes it: some of a graph's steps in one.
struct Step {
    node: Node,
    /// A product whose left side is the windows [b, h, w, down, across, c] of a picture, read where they lie.
    windows: bool,
    /// What is done to every value as soon as it is made, and its second input.
    then: Option<(Fun, Option<View>)>,
}

/// The graph's steps, those joined that can share a pass over the values: a convolution and the laying out of its windows,
/// a product and its bias, and either and the bend after it.
fn joined(graph: &Graph) -> Vec<Step> {
    let mut reads = vec![0; graph.tensors.len()];
    let mut writes = reads.clone();
    graph.nodes.iter().for_each(|n| {
        n.inputs.iter().for_each(|v| reads[v.id] += 1);
        writes[n.out.id] += 1;
    });
    graph.outputs.iter().for_each(|v| reads[v.id] += 1);
    let whole = |v: &View| v.step == 0 && v.offset == 0 && v.packed(v.rank()) && v.len() == graph.tensors[v.id].len;
    // Made by one step, read by one step, all of it, in the order it lies.
    let passed = |out: &View, v: &View| {
        out.id == v.id && matches!(graph.tensors[v.id].kind, Kind::Temp) && reads[v.id] == 1 && whole(out) && whole(v)
    };
    let mut steps: Vec<Step> = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let Some(last) = steps.last_mut() else {
            steps.push(Step { node: node.clone(), windows: false, then: None });
            continue;
        };
        let made = &last.node.out;
        let product = matches!(last.node.op, Op::MatMul | Op::Depthwise);
        match node.op {
            Op::MatMul if last.node.op == (Op::Map { fun: Fun::Copy, add: false }) && writes[made.id] == 1 && passed(made, &node.inputs[0]) => {
                let v = &last.node.inputs[0];
                let weights = matches!(graph.tensors[node.inputs[1].id].kind, Kind::Const { .. }) && node.inputs[1].rank() == 2;
                // A row is a whole window: pictures cut into squares for an attention have six axes too.
                let row = |v: &View| v.shape[3..].iter().product::<usize>() == node.inputs[1].shape[0];
                if weights && v.rank() == 6 && row(v) && v.packed(1) && v.step == 0 && v.strides[4] == v.shape[5] {
                    let mut node = node.clone();
                    node.inputs[0] = v.clone();
                    *last = Step { node, windows: true, then: None };
                    continue;
                }
            }
            // A bias onto what was just made.
            Op::Map { fun: Fun::Copy, add: true }
                if last.node.op == Op::Depthwise && last.then.is_none() && last.node.inputs.len() == 2 && node.out == *made && node.inputs[0].strides[..node.out.rank() - 1].iter().all(|s| *s == 0) && node.inputs[0].packed(1) =>
            {
                let v = &node.inputs[0];
                last.node.inputs.push(View { shape: vec![v.len() / v.shape[..v.rank() - 1].iter().product::<usize>()], strides: vec![1], ..v.clone() });
                continue;
            }
            Op::Map { fun, add: false } if product && last.then.is_none() && (1..=2).contains(&fun.arity()) && whole(&node.out) && passed(made, &node.inputs[0]) => {
                // A second input that is the same for every row.
                let second = node.inputs.get(1).map(|v| {
                    let k = v.rank() - 1;
                    (v.shape[k] == made.shape[made.rank() - 1] && v.strides[..k].iter().all(|s| *s == 0) && v.packed(1) && v.step == 0)
                        .then(|| View { shape: vec![v.shape[k]], strides: vec![1], ..v.clone() })
                });
                if second.as_ref().is_none_or(Option::is_some) {
                    last.node.out = View { id: node.out.id, ..made.clone() };
                    last.then = Some((fun, second.flatten()));
                    continue;
                }
            }
            _ => {}
        }
        steps.push(Step { node: node.clone(), windows: false, then: None });
    }
    steps
}

struct Program {
    /// Without its steps: `steps` has them.
    graph: Graph,
    steps: Vec<Step>,
    plan: Plan,
    /// Per tensor: its values, for weights that are read as they are.
    consts: Vec<Option<Arc<Vec<f32>>>>,
    /// Per node: the right-hand matrices of a product with weights, one per batch.
    ready: Vec<Vec<Ready>>,
    slots: Vec<Vec<f32>>,
}

/// The processor's engine. Small networks run on one thread: several of them side by side use the cores better.
pub struct Cpu {
    programs: Vec<Program>,
    consts: HashMap<Key, Arc<Vec<f32>>>,
    ready: HashMap<(Key, usize), Ready>,
    states: HashMap<String, Vec<f32>>,
    parallel: bool,
    /// Say on stderr where a run's time goes (`MK_NN_PROFILE`).
    profile: bool,
}

impl Cpu {
    pub fn new(parallel: bool) -> Self {
        Cpu { programs: Vec::new(), consts: HashMap::new(), ready: HashMap::new(), states: HashMap::new(), parallel, profile: std::env::var_os("MK_NN_PROFILE").is_some() }
    }
}

/// Where each tensor's values are during a run.
struct Memory<'a> {
    program: &'a Program,
    inputs: &'a [&'a [f32]],
    states: &'a HashMap<String, Vec<f32>>,
    slots: &'a [Vec<f32>],
}

impl<'a> Memory<'a> {
    fn of(&self, id: usize) -> &'a [f32] {
        match &self.program.graph.tensors[id].kind {
            Kind::Input => {
                let at = self.program.graph.inputs.iter().position(|i| *i == id).expect("an input is listed");
                self.inputs[at]
            }
            Kind::State(name) => &self.states[name],
            Kind::Const { .. } => self.program.consts[id].as_ref().expect("a weight that is read is laid out"),
            Kind::Temp => &self.slots[self.program.plan.slot[id]],
        }
    }
}

impl Engine for Cpu {
    fn load(&mut self, mut graph: Graph) -> Result<usize> {
        let steps = joined(&graph);
        // What a bend reads lives as long as what the rest of its step reads.
        graph.nodes = steps.iter().map(|s| {
            let mut n = s.node.clone();
            n.inputs.extend(s.then.iter().filter_map(|t| t.1.clone()));
            n
        }).collect();
        let plan = Plan::of(&graph);
        let mut consts = vec![None; graph.tensors.len()];
        let mut ready = Vec::with_capacity(graph.nodes.len());
        for node in &graph.nodes {
            let mut mats = Vec::new();
            for (i, v) in node.inputs.iter().enumerate() {
                let Kind::Const { weight, strides, offset, shape } = &graph.tensors[v.id].kind else { continue };
                let key = (weight.key(), *offset, shape.clone(), strides.clone());
                if node.op == Op::MatMul && i == 1 {
                    let lead = v.rank() - 2;
                    let (k, m) = (v.shape[lead], v.shape[lead + 1]);
                    for b in 0..batches(v) {
                        let at = v.offset + batch_at(v, b);
                        // A layer's weights are often another way round than the product wants: read them so once.
                        let full = (key.clone(), at);
                        let mat = self.ready.entry(full).or_insert_with(|| {
                            let direct = shape.len() == 2 && lead == 0 && v.strides[lead] == m;
                            macro_rules! panels {
                                ($t:ty) => {{
                                    let all: Vec<$t> = weight.read(*offset, shape, strides);
                                    let from = if direct { 0 } else { at };
                                    Arc::new(Panels::new(&all[from..], v.strides[lead], k, m, true))
                                }};
                            }
                            if weight.dtype == Dtype::F16 { Ready::F16(panels!(u16)) } else { Ready::F32(panels!(f32)) }
                        });
                        mats.push(mat.clone());
                    }
                } else if consts[v.id].is_none() {
                    let values =
                        self.consts.entry(key).or_insert_with(|| Arc::new(weight.read(*offset, shape, strides)));
                    consts[v.id] = Some(values.clone());
                }
            }
            ready.push(mats);
        }
        for t in &graph.tensors {
            if let Kind::State(name) = &t.kind {
                let s = self.states.entry(name.clone()).or_default();
                if s.len() < t.len {
                    s.resize(t.len, 0.0);
                }
            }
        }
        let slots = plan.sizes.iter().map(|n| vec![0.0; *n]).collect();
        self.programs.push(Program { graph, steps, plan, consts, ready, slots });
        Ok(self.programs.len() - 1)
    }

    fn run(&mut self, program: usize, step: usize, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let mut slots = std::mem::take(&mut self.programs[program].slots);
        let p = &self.programs[program];
        ensure!(inputs.len() == p.graph.inputs.len(), "the network takes {} inputs", p.graph.inputs.len());
        for (v, id) in inputs.iter().zip(&p.graph.inputs) {
            ensure!(v.len() == p.graph.tensors[*id].len, "an input of {} values", p.graph.tensors[*id].len);
        }
        let mut spent: HashMap<String, (usize, f64)> = HashMap::new();
        for (one, ready) in p.steps.iter().zip(&p.ready) {
            let node = &one.node;
            let began = self.profile.then(std::time::Instant::now);
            // The result's values leave their place while they are written; what is read lies elsewhere, save for a step
            // onto its own values, which `map` is told of.
            let out_id = node.out.id;
            let state = match &p.graph.tensors[out_id].kind {
                Kind::State(name) => Some(name),
                _ => None,
            };
            let mut out = match state {
                Some(name) => std::mem::take(self.states.get_mut(name).expect("a state is made when loading")),
                None => std::mem::take(&mut slots[p.plan.slot[out_id]]),
            };
            let memory = Memory { program: p, inputs, states: &self.states, slots: &slots };
            run_step(one, ready, &memory, &mut out, step, self.parallel);
            if let Some(t) = began {
                let name = format!("{:?} {:?} {:?}", node.op, node.inputs.first().map(|v| &v.shape), node.out.shape);
                let e = spent.entry(name).or_default();
                *e = (e.0 + 1, e.1 + t.elapsed().as_secs_f64() * 1e3);
            }
            match state {
                Some(name) => *self.states.get_mut(name).expect("a state is made when loading") = out,
                None => slots[p.plan.slot[out_id]] = out,
            }
        }
        if self.profile {
            let mut spent: Vec<_> = spent.into_iter().collect();
            spent.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            eprintln!("{:.2} ms in {} steps", spent.iter().map(|s| s.1.1).sum::<f64>(), p.steps.len());
            for (name, (n, ms)) in spent.iter().take(25) {
                eprintln!("  {ms:8.3} ms {n:4} x {name}");
            }
        }
        let outputs = p.graph.outputs.iter().map(|v| slots[p.plan.slot[v.id]][v.offset..v.offset + v.len()].to_vec()).collect();
        self.programs[program].slots = slots;
        Ok(outputs)
    }

    fn clear(&mut self) {
        self.states.values_mut().for_each(|s| s.fill(0.0));
    }
}

fn batches(v: &View) -> usize {
    v.shape[..v.rank() - 2].iter().product()
}

/// Where row `row` of the axes before the last `keep` starts.
fn place(v: &View, keep: usize, mut row: usize) -> usize {
    let mut at = 0;
    for a in (0..v.rank() - keep).rev() {
        at += row % v.shape[a] * v.strides[a];
        row /= v.shape[a];
    }
    at
}

fn batch_at(v: &View, b: usize) -> usize {
    place(v, 2, b)
}

fn each(n: usize, parallel: bool, f: impl Fn(usize) + Sync + Send) {
    if parallel && n > 1 {
        (0..n).into_par_iter().for_each(f);
    } else {
        (0..n).for_each(f);
    }
}

/// Values made before what is done to them next is done.
const BLOCK: usize = 1 << 13;

fn run_step(one: &Step, ready: &[Ready], mem: &Memory, out: &mut [f32], step: usize, parallel: bool) {
    let node = &one.node;
    let at = |v: &View| v.offset + v.step * step;
    let read = |i: usize| &mem.of(node.inputs[i].id)[at(&node.inputs[i])..];
    let second: &[f32] = one.then.as_ref().and_then(|t| t.1.as_ref()).map_or(&[], |v| &mem.of(v.id)[at(v)..][..v.len()]);
    // A bias, and the bend after it, for rows of `m` values just made.
    let finish = |rows: &mut [f32], bias: Option<&[f32]>, m: usize| {
        if let Some(b) = bias {
            rows.chunks_exact_mut(m).for_each(|r| r.iter_mut().zip(b).for_each(|(o, b)| *o += b));
        }
        match &one.then {
            Some((fun, None)) => K::bend(*fun, &[], rows),
            Some((fun, Some(_))) => rows.chunks_exact_mut(m).for_each(|r| K::bend(*fun, second, r)),
            None => {}
        }
    };
    match &node.op {
        Op::MatMul if one.windows => {
            let v = &node.inputs[0];
            let [b, h, w, down, _, _] = v.shape[..] else { unreachable!("windows have six axes") };
            let m = node.out.len() / (b * h * w);
            let x = read(0);
            let bias = node.inputs.get(2).map(|v| &read(2)[..v.len()]);
            let to = Shared(out[at(&node.out)..].as_mut_ptr());
            each(b * h, parallel && v.len() * m > 1 << 17, |row| {
                // SAFETY: row `row`'s result is its own w * m values of `out`.
                let out = unsafe { std::slice::from_raw_parts_mut(to.at(row * w * m), w * m) };
                let x = &x[row / h * v.strides[0] + row % h * v.strides[1]..];
                match &ready[0] {
                    Ready::F32(p) => K::windows(x, v.strides[2], w, [down, v.strides[3]], p, out),
                    Ready::F16(p) => K::windows(x, v.strides[2], w, [down, v.strides[3]], p, out),
                }
                finish(out, bias, m);
            });
        }
        Op::Map { fun, add } => map(*fun, *add, node, mem, out, step, parallel),
        Op::MatMul => {
            let (av, bv) = (&node.inputs[0], &node.inputs[1]);
            let r = av.rank() - 2;
            let (n, k, m) = (av.shape[r], av.shape[r + 1], bv.shape[r + 1]);
            let a = read(0);
            let count = batches(av);
            // Many small products side by side, or one large one cut up.
            let side_by_side = count >= 8;
            let to = Shared(out[at(&node.out)..].as_mut_ptr());
            let same_b = bv.strides[..r].iter().zip(&bv.shape).all(|(s, n)| *s == 0 || *n == 1);
            let shared = (ready.is_empty() && same_b).then(|| Panels::new(read(1), bv.strides[r], k, m, parallel));
            let bias = node.inputs.get(2).map(|v| &read(2)[..v.len()]);
            each(count, parallel && side_by_side && count * n * m * k > 1 << 17, |b| {
                // SAFETY: batch b's result is its own n * m values of `out`, which holds count * n * m from here on.
                let out = unsafe { std::slice::from_raw_parts_mut(to.at(b * n * m), n * m) };
                let a = &a[batch_at(av, b)..];
                let inner = parallel && !side_by_side;
                // On one thread a few rows at a time, finished while they are near.
                let rows = if inner { n } else { (BLOCK / m.max(1)).next_multiple_of(6).min(n.max(1)) };
                let own = ready.is_empty() && shared.is_none();
                let own = own.then(|| Panels::new(&read(1)[batch_at(bv, b)..], bv.strides[r], k, m, inner));
                for (i, out) in out.chunks_mut((rows * m).max(1)).enumerate() {
                    let (a, n) = (&a[i * rows * av.strides[r]..], out.len() / m);
                    match (ready.get(b), shared.as_ref().or(own.as_ref())) {
                        (Some(Ready::F32(p)), _) => K::matmul(a, av.strides[r], n, p, out, inner),
                        (Some(Ready::F16(p)), _) => K::matmul(a, av.strides[r], n, p, out, inner),
                        (None, Some(p)) => K::matmul(a, av.strides[r], n, p, out, inner),
                        (None, None) => unreachable!("a side that is no weight is cut into panels"),
                    }
                    if inner && n * m > 1 << 16 {
                        out.par_chunks_mut((BLOCK / m + 1) * m).for_each(|rows| finish(rows, bias, m));
                    } else {
                        finish(out, bias, m);
                    }
                }
            });
        }
        Op::Softmax | Op::Normalize { .. } | Op::Reduce(_) => {
            let v = &node.inputs[0];
            let n = v.shape[v.rank() - 1];
            let x = read(0);
            let rows = v.len() / n.max(1);
            let width = node.out.len() / rows.max(1);
            let to = Shared(out[at(&node.out)..].as_mut_ptr());
            each(rows, parallel && v.len() > 1 << 14, |r| {
                let x = &x[place(v, 1, r)..][..n];
                // SAFETY: row r's result is its own `width` values of `out`.
                let out = unsafe { std::slice::from_raw_parts_mut(to.at(r * width), width) };
                match node.op {
                    Op::Softmax => K::softmax(x, out),
                    Op::Normalize { eps } => {
                        let mean = (K::sum(x) / n as f64) as f32;
                        let var = K::spread(x, mean) / n as f64;
                        K::shift_scale(x, mean, (1.0 / (var + eps as f64).sqrt()) as f32, out);
                    }
                    Op::Reduce(Fold::Max) => out[0] = K::largest(x),
                    Op::Reduce(Fold::Sum) => out[0] = K::sum(x) as f32,
                    _ => out[0] = (K::sum(x) / n as f64) as f32,
                }
            });
        }
        Op::Depthwise => {
            let v = &node.inputs[0];
            let [b, h, w, kh, kw, c] = v.shape[..] else { unreachable!("depthwise takes windows") };
            let (x, weights) = (read(0), read(1));
            let none = if node.inputs.len() > 2 { Vec::new() } else { vec![0.0; c] };
            let bias = if none.is_empty() { &read(2)[..c] } else { &none[..] };
            let places: Vec<usize> = (0..kh * kw).map(|i| i / kw * v.strides[3] + i % kw * v.strides[4]).collect();
            let to = Shared(out[at(&node.out)..].as_mut_ptr());
            each(b * h, parallel && v.len() > 1 << 16, |row| {
                // SAFETY: row `row`'s result is its own w * c values of `out`.
                let out = unsafe { std::slice::from_raw_parts_mut(to.at(row * w * c), w * c) };
                K::apart(&x[row / h * v.strides[0] + row % h * v.strides[1]..], &places, v.strides[2], weights, bias, out);
                finish(out, None, c);
            });
        }
        Op::Resize { half, corners } => {
            let (v, o) = (&node.inputs[0], &node.out);
            let (x, c) = (read(0), v.shape[3]);
            let line = |from: usize, to: usize, i: usize| -> (usize, usize, f32) {
                let scale = if *corners && to > 1 { (from - 1) as f32 / (to - 1) as f32 } else { from as f32 / to as f32 };
                let p = if *half { ((i as f32 + 0.5) * scale - 0.5).max(0.0) } else { i as f32 * scale };
                let a = (p as usize).min(from - 1);
                (a, (a + 1).min(from - 1), p - a as f32)
            };
            let (h, w) = (o.shape[1], o.shape[2]);
            let to = Shared(out[at(o)..].as_mut_ptr());
            each(o.shape[0] * h, parallel && o.len() > 1 << 14, |row| {
                // SAFETY: row `row`'s result is its own w * c values of `out`.
                let out = unsafe { std::slice::from_raw_parts_mut(to.at(row * w * c), w * c) };
                let (y0, y1, fy) = line(v.shape[1], h, row % h);
                for (col, out) in out.chunks_exact_mut(c).enumerate() {
                    let (x0, x1, fx) = line(v.shape[2], w, col);
                    let at = |y: usize, xx: usize| {
                        &x[row / h * v.strides[0] + y * v.strides[1] + xx * v.strides[2]..][..c]
                    };
                    let share = [(1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx];
                    K::blend([at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1)], share, out);
                }
            });
        }
    }
}

/// Values worked on by one task.
const PIECE: usize = 1 << 14;

fn map(fun: super::Fun, add: bool, node: &Node, mem: &Memory, out: &mut [f32], step: usize, parallel: bool) {
    let mut views: Vec<&View> = vec![&node.out];
    views.extend(&node.inputs);
    let views = View::join(&views);
    let (ov, iv) = (&views[0], &views[1..]);
    let n = ov.shape[ov.rank() - 1];
    let rows = ov.len() / n;
    let own = node.out.id;
    let to = Shared(out.as_mut_ptr());
    let limit = out.len();
    // Per input: its values; None for the result's own (a step onto itself, value onto value).
    let from: Vec<Option<&[f32]>> = iv.iter().map(|v| (v.id != own).then(|| mem.of(v.id))).collect();
    let pieces = n.div_ceil(PIECE);
    let work = |room: &mut Room, i: usize| {
        let (row, first) = (i / pieces, i % pieces * PIECE);
        let start = |v: &View| v.offset + v.step * step + place(v, 1, row);
        let o_at = start(ov);
        let o_by = ov.strides[ov.rank() - 1];
        let starts: [usize; 3] = std::array::from_fn(|k| iv.get(k).map_or(0, start));
        for at in (first..(first + PIECE).min(n)).step_by(RUN) {
            let len = RUN.min(n - at);
            let mut refs: [Option<&[f32]>; 3] = [None; 3];
            for (k, (v, values)) in iv.iter().zip(&from).enumerate() {
                let (s, by) = (starts[k], v.strides[v.rank() - 1]);
                let buf = &mut room.bufs[k][..len];
                match values {
                    Some(x) if by == 1 => refs[k] = Some(&x[s + at..s + at + len]),
                    Some(x) if by == 0 => buf.fill(x[s]),
                    Some(x) => {
                        let x = &x[s + at * by..=s + (at + len - 1) * by];
                        for (b, v) in buf.iter_mut().zip(x.iter().step_by(by)) {
                            *b = *v;
                        }
                    }
                    None => {
                        assert!(s + (at + len - 1) * by < limit);
                        for (j, b) in buf.iter_mut().enumerate() {
                            // SAFETY: inside `out`, checked above; these are the values this task alone writes.
                            *b = unsafe { *to.at(s + (at + j) * by) };
                        }
                    }
                }
            }
            let [a, b, c]: [&[f32]; 3] = std::array::from_fn(|k| refs[k].unwrap_or(&room.bufs[k]));
            assert!(o_at + (at + len - 1) * o_by < limit);
            if o_by == 1 {
                // SAFETY: inside `out`, checked above; a graph's results never overlap themselves, so no other task has
                // these values, and none of a, b, c points into them (the result's own values were copied).
                let out = unsafe { std::slice::from_raw_parts_mut(to.at(o_at + at), len) };
                K::apply(fun, add, a, b, c, out);
                continue;
            }
            // SAFETY: as above, value by value.
            unsafe {
                if add {
                    for (j, r) in room.res[..len].iter_mut().enumerate() {
                        *r = *to.at(o_at + (at + j) * o_by);
                    }
                }
                K::apply(fun, add, a, b, c, &mut room.res[..len]);
                for (j, r) in room.res[..len].iter().enumerate() {
                    *to.at(o_at + (at + j) * o_by) = *r;
                }
            }
        }
    };
    let tasks = rows * pieces;
    if parallel && ov.len() > PIECE {
        (0..tasks).into_par_iter().with_min_len((PIECE / n).max(1)).for_each_init(Room::new, work);
    } else {
        let mut room = Room::new();
        (0..tasks).for_each(|i| work(&mut room, i));
    }
}

/// Where values that do not lie in a row are gathered.
struct Room {
    bufs: [[f32; RUN]; 3],
    res: [f32; RUN],
}

impl Room {
    fn new() -> Self {
        Room { bufs: [[0.0; RUN]; 3], res: [0.0; RUN] }
    }
}
