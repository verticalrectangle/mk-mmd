//! A formula over many points on the processor: each operation runs over a block of points at once, so its loop is one
//! the compiler makes wide, and blocks go to all threads.
use rayon::prelude::*;

use super::ir::{Formula, One, Op, Two, power};
use super::noise::noise;

/// Points a block holds: small enough that every value of a formula stays in the first cache.
const BLOCK: usize = 128;
type Lane = [f64; BLOCK];

/// One input of a run.
#[derive(Clone, Copy, Debug)]
pub enum Feed<'a> {
    /// The same for every point.
    Same(f64),
    /// Every `step`th number from `from`: one coordinate of rows of points.
    Each { data: &'a [f64], from: usize, step: usize },
}

/// An operation with the lane each value lives in: lanes are used again once their value is spent.
#[derive(Clone, Debug)]
struct Plan {
    steps: Vec<(Op, u32)>,
    lanes: usize,
    outputs: Vec<u32>,
}

/// A formula ready to run.
#[derive(Clone, Debug)]
pub struct Loop {
    plan: Plan,
    inputs: usize,
}

impl Loop {
    pub fn new(f: &Formula) -> Loop {
        let mut last = vec![0usize; f.ops.len()];
        for (i, op) in f.ops.iter().enumerate() {
            op.each(|a| last[a as usize] = i);
        }
        for o in &f.outputs {
            last[*o as usize] = usize::MAX;
        }
        let (mut free, mut lanes) = (Vec::new(), 0u32);
        let mut lane = vec![0u32; f.ops.len()];
        let mut steps = Vec::with_capacity(f.ops.len());
        for (i, op) in f.ops.iter().enumerate() {
            // the result takes its lane before the arguments give theirs back: a step never writes what it reads
            lane[i] = free.pop().unwrap_or_else(|| {
                lanes += 1;
                lanes - 1
            });
            let at = |a: u32| lane[a as usize];
            let placed = match *op {
                Op::One(o, a) => Op::One(o, at(a)),
                Op::Two(o, a, b) => Op::Two(o, at(a), at(b)),
                Op::Choose(a, b, c) => Op::Choose(at(a), at(b), at(c)),
                Op::Noise(a, b, c) => Op::Noise(at(a), at(b), at(c)),
                o => o,
            };
            steps.push((placed, lane[i]));
            let mut spent: Vec<u32> = Vec::with_capacity(3);
            op.each(|a| {
                if last[a as usize] == i && !spent.contains(&a) {
                    spent.push(a);
                }
            });
            free.extend(spent.into_iter().map(|a| lane[a as usize]));
        }
        let outputs = f.outputs.iter().map(|o| lane[*o as usize]).collect();
        Loop { plan: Plan { steps, lanes: lanes as usize, outputs }, inputs: f.inputs.len() }
    }

    /// Run over `out.len() / results` points; `out` gets each point's results side by side. `feeds` are the inputs in the
    /// formula's order.
    pub fn run(&self, feeds: &[Feed], out: &mut [f64]) {
        assert_eq!(feeds.len(), self.inputs, "a formula of {} inputs was given {}", self.inputs, feeds.len());
        let width = self.plan.outputs.len();
        assert!(width > 0 && out.len() % width == 0, "the results do not fill whole points");
        out.par_chunks_mut(BLOCK * width).enumerate().for_each_init(
            || (0..self.plan.lanes).map(|_| Some(Box::new([0.0; BLOCK]))).collect::<Vec<_>>(),
            |lanes, (block, out)| {
                self.plan.block(feeds, block * BLOCK, out.len() / width, lanes);
                for (k, o) in self.plan.outputs.iter().enumerate() {
                    for (row, v) in out.chunks_exact_mut(width).zip(lane(lanes, *o)) {
                        row[k] = *v;
                    }
                }
            },
        );
    }

    /// One point.
    pub fn at(&self, inputs: &[f64]) -> Vec<f64> {
        let feeds: Vec<Feed> = inputs.iter().map(|v| Feed::Same(*v)).collect();
        let mut out = vec![0.0; self.plan.outputs.len()];
        self.run(&feeds, &mut out);
        out
    }
}

fn lane(lanes: &[Option<Box<Lane>>], i: u32) -> &Lane {
    lanes[i as usize].as_ref().expect("a step does not write a lane it reads")
}

impl Plan {
    fn block(&self, feeds: &[Feed], start: usize, n: usize, lanes: &mut [Option<Box<Lane>>]) {
        for &(op, to) in &self.steps {
            let to = to as usize;
            // taken out while it is written, so the arguments can be read beside it
            let mut taken = lanes[to].take().expect("a step does not write a lane it reads");
            let r = &mut *taken;
            match op {
                Op::Const(v) => *r = [v; BLOCK],
                Op::Input(i) => match feeds[i as usize] {
                    Feed::Same(v) => *r = [v; BLOCK],
                    Feed::Each { data, from, step } => {
                        for (r, v) in r[..n].iter_mut().zip(data[from + start * step..].iter().step_by(step)) {
                            *r = *v;
                        }
                    }
                },
                Op::One(o, a) => one(o, lane(lanes, a), r),
                Op::Two(o, a, b) => two(o, lane(lanes, a), lane(lanes, b), r),
                Op::Choose(c, a, b) => {
                    let (c, a, b) = (lane(lanes, c), lane(lanes, a), lane(lanes, b));
                    for i in 0..BLOCK {
                        r[i] = if c[i] != 0.0 { a[i] } else { b[i] };
                    }
                }
                Op::Noise(x, y, z) => {
                    let (x, y, z) = (lane(lanes, x), lane(lanes, y), lane(lanes, z));
                    for i in 0..n {
                        r[i] = noise([x[i], y[i], z[i]]);
                    }
                }
            }
            lanes[to] = Some(taken);
        }
    }
}

fn one(op: One, a: &Lane, r: &mut Lane) {
    macro_rules! each { ($x:ident => $e:expr) => { for (r, $x) in r.iter_mut().zip(a) { *r = $e; } } }
    match op {
        One::Neg => each!(x => -x),
        One::Abs => each!(x => x.abs()),
        One::Floor => each!(x => x.floor()),
        One::Ceil => each!(x => x.ceil()),
        One::Sqrt => each!(x => x.max(0.0).sqrt()),
        _ => each!(x => op.of(*x)),
    }
}

fn two(op: Two, a: &Lane, b: &Lane, r: &mut Lane) {
    macro_rules! each { ($x:ident, $y:ident => $e:expr) => {
        for ((r, $x), $y) in r.iter_mut().zip(a).zip(b) { *r = $e; }
    } }
    match op {
        Two::Add => each!(x, y => x + y),
        Two::Sub => each!(x, y => x - y),
        Two::Mul => each!(x, y => x * y),
        Two::Div => each!(x, y => if *y == 0.0 { 0.0 } else { x / y }),
        Two::Min => each!(x, y => if x < y { *x } else { *y }),
        Two::Max => each!(x, y => if x > y { *x } else { *y }),
        Two::Less => each!(x, y => if x < y { 1.0 } else { 0.0 }),
        Two::LessEq => each!(x, y => if x <= y { 1.0 } else { 0.0 }),
        Two::Equal => each!(x, y => if x == y { 1.0 } else { 0.0 }),
        Two::Pow => each!(x, y => power(*x, *y)),
        Two::Mod | Two::Whole | Two::Atan2 => each!(x, y => op.of(*x, *y)),
    }
}
