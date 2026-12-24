//! The operations of a formula and the builder that records them.
use std::cell::RefCell;
use std::collections::HashMap;

/// One operation on numbers. A truth value is 1 or 0. Arguments are the places of earlier operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// The formula's input of this place.
    Input(u32),
    Const(f64),
    One(One, u32),
    Two(Two, u32, u32),
    /// The second argument where the first is not 0, else the third.
    Choose(u32, u32, u32),
    /// Gradient noise at a point, about -1..1 ([`super::noise`]).
    Noise(u32, u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum One {
    Neg,
    Abs,
    Floor,
    Ceil,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Exp,
    Log,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Two {
    Add,
    Sub,
    Mul,
    Div,
    /// The remainder with the sign of the divisor, as Python's `%`.
    Mod,
    /// Python's `//`.
    Whole,
    Pow,
    Atan2,
    Min,
    Max,
    Less,
    LessEq,
    Equal,
}

impl One {
    pub fn of(self, x: f64) -> f64 {
        match self {
            One::Neg => -x,
            One::Abs => x.abs(),
            One::Floor => x.floor(),
            One::Ceil => x.ceil(),
            One::Sqrt => x.max(0.0).sqrt(),
            One::Sin => x.sin(),
            One::Cos => x.cos(),
            One::Tan => x.tan(),
            One::Asin => x.clamp(-1.0, 1.0).asin(),
            One::Acos => x.clamp(-1.0, 1.0).acos(),
            One::Atan => x.atan(),
            One::Exp => x.exp(),
            One::Log => x.max(f64::MIN_POSITIVE).ln(),
        }
    }
}

impl Two {
    pub fn of(self, a: f64, b: f64) -> f64 {
        let truth = |t: bool| f64::from(u8::from(t));
        match self {
            Two::Add => a + b,
            Two::Sub => a - b,
            Two::Mul => a * b,
            // a point where a formula divides by 0 must not poison a picture or a mesh
            Two::Div => if b == 0.0 { 0.0 } else { a / b },
            Two::Mod => modulo(a, b),
            Two::Whole => whole(a, b),
            Two::Pow => power(a, b),
            Two::Atan2 => a.atan2(b),
            Two::Min => a.min(b),
            Two::Max => a.max(b),
            Two::Less => truth(a < b),
            Two::LessEq => truth(a <= b),
            Two::Equal => truth(a == b),
        }
    }
}

/// `a % b` to the last digit, as Python works it out: `a - b * floor(a / b)` is a whole `b` off where `a / b` rounds up.
pub fn modulo(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return 0.0;
    }
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r }
}

/// `a // b`, the partner of [`modulo`].
pub fn whole(a: f64, b: f64) -> f64 {
    if b == 0.0 { 0.0 } else { ((a - modulo(a, b)) / b).round() }
}

/// `a ** b`: a negative base only takes whole powers (0 otherwise), as neither side has complex numbers.
pub fn power(a: f64, b: f64) -> f64 {
    if a >= 0.0 {
        return if a == 0.0 && b < 0.0 { 0.0 } else { a.powf(b) };
    }
    if b.fract() != 0.0 {
        return 0.0;
    }
    let r = (-a).powf(b);
    if b.rem_euclid(2.0) == 1.0 { -r } else { r }
}

/// A finished formula: its inputs' names, its operations in order and which of them are its results.
#[derive(Clone, Debug)]
pub struct Formula {
    pub inputs: Vec<String>,
    pub ops: Vec<Op>,
    pub outputs: Vec<u32>,
}

/// A number while a formula is recorded: known already, or an operation's place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Known(f64),
    At(u32),
}

impl From<f64> for Scalar {
    fn from(v: f64) -> Scalar {
        Scalar::Known(v)
    }
}

impl Scalar {
    /// Its value when it does not depend on the point.
    pub fn known(self) -> Option<f64> {
        match self {
            Scalar::Known(v) => Some(v),
            Scalar::At(_) => None,
        }
    }
}

#[derive(Default)]
struct Inner {
    inputs: Vec<String>,
    ops: Vec<Op>,
    seen: HashMap<[u64; 4], u32>,
}

/// Records a formula. Known numbers fold, and an operation asked for twice is made once.
#[derive(Default)]
pub struct Build(RefCell<Inner>);

/// More than this many operations is a loop that belongs in the engine, not on the card.
pub const MOST_OPS: usize = 20_000;

impl Build {
    pub fn new() -> Build {
        Build::default()
    }

    /// The input of a name: a coordinate, the time, or a number that may change without the formula changing.
    pub fn input(&self, name: &str) -> Scalar {
        let i = {
            let inputs = &mut self.0.borrow_mut().inputs;
            inputs.iter().position(|n| n == name).unwrap_or_else(|| {
                inputs.push(name.to_owned());
                inputs.len() - 1
            })
        };
        Scalar::At(self.push(Op::Input(i as u32)))
    }

    /// How many operations there are so far (see [`MOST_OPS`]).
    pub fn len(&self) -> usize {
        self.0.borrow().ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn push(&self, op: Op) -> u32 {
        let key = match op {
            Op::Input(i) => [0, i.into(), 0, 0],
            Op::Const(v) => [1, v.to_bits(), 0, 0],
            Op::One(o, a) => [2 | (o as u64) << 8, a.into(), 0, 0],
            Op::Two(o, a, b) => [3 | (o as u64) << 8, a.into(), b.into(), 0],
            Op::Choose(a, b, c) => [4, a.into(), b.into(), c.into()],
            Op::Noise(a, b, c) => [5, a.into(), b.into(), c.into()],
        };
        let mut t = self.0.borrow_mut();
        let next = t.ops.len() as u32;
        let at = *t.seen.entry(key).or_insert(next);
        if at == next {
            t.ops.push(op);
        }
        at
    }

    fn at(&self, s: Scalar) -> u32 {
        match s {
            Scalar::Known(v) => self.push(Op::Const(v)),
            Scalar::At(i) => i,
        }
    }

    pub fn one(&self, op: One, a: impl Into<Scalar>) -> Scalar {
        match a.into() {
            Scalar::Known(a) => op.of(a).into(),
            Scalar::At(a) => Scalar::At(self.push(Op::One(op, a))),
        }
    }

    pub fn two(&self, op: Two, a: impl Into<Scalar>, b: impl Into<Scalar>) -> Scalar {
        use Scalar::Known;
        let (a, b) = (a.into(), b.into());
        match (op, a, b) {
            (_, Known(a), Known(b)) => op.of(a, b).into(),
            (Two::Add, Known(0.0), x) | (Two::Add | Two::Sub, x, Known(0.0)) => x,
            (Two::Mul, Known(1.0), x) | (Two::Mul | Two::Div | Two::Pow, x, Known(1.0)) => x,
            (Two::Mul, Known(0.0), _) | (Two::Mul, _, Known(0.0)) => Known(0.0),
            (Two::Pow, x, Known(2.0)) => self.two(Two::Mul, x, x),
            (Two::Pow, x, Known(0.5)) => self.one(One::Sqrt, x),
            _ => Scalar::At(self.push(Op::Two(op, self.at(a), self.at(b)))),
        }
    }

    /// `a` where `c` is not 0, else `b`.
    pub fn choose(&self, c: impl Into<Scalar>, a: impl Into<Scalar>, b: impl Into<Scalar>) -> Scalar {
        let (c, a, b) = (c.into(), a.into(), b.into());
        match c {
            Scalar::Known(c) => if c != 0.0 { a } else { b },
            _ if a == b => a,
            Scalar::At(c) => Scalar::At(self.push(Op::Choose(c, self.at(a), self.at(b)))),
        }
    }

    pub fn noise(&self, p: [Scalar; 3]) -> Scalar {
        if let [Some(x), Some(y), Some(z)] = p.map(Scalar::known) {
            return super::noise::noise([x, y, z]).into();
        }
        let [x, y, z] = p.map(|s| self.at(s));
        Scalar::At(self.push(Op::Noise(x, y, z)))
    }

    pub fn add(&self, a: impl Into<Scalar>, b: impl Into<Scalar>) -> Scalar {
        self.two(Two::Add, a, b)
    }

    pub fn sub(&self, a: impl Into<Scalar>, b: impl Into<Scalar>) -> Scalar {
        self.two(Two::Sub, a, b)
    }

    pub fn mul(&self, a: impl Into<Scalar>, b: impl Into<Scalar>) -> Scalar {
        self.two(Two::Mul, a, b)
    }

    pub fn div(&self, a: impl Into<Scalar>, b: impl Into<Scalar>) -> Scalar {
        self.two(Two::Div, a, b)
    }

    /// `x` kept in lo..hi.
    pub fn clamp(&self, x: impl Into<Scalar>, lo: impl Into<Scalar>, hi: impl Into<Scalar>) -> Scalar {
        self.two(Two::Min, self.two(Two::Max, x, lo), hi)
    }

    /// `a` to `b` by `k`.
    pub fn mix(&self, a: impl Into<Scalar>, b: impl Into<Scalar>, k: impl Into<Scalar>) -> Scalar {
        let (a, k) = (a.into(), k.into());
        self.add(a, self.mul(self.sub(b, a), k))
    }

    /// 0 below `lo`, 1 above `hi`, an S between.
    pub fn smoothstep(&self, lo: impl Into<Scalar>, hi: impl Into<Scalar>, x: impl Into<Scalar>) -> Scalar {
        let lo = lo.into();
        let k = self.clamp(self.div(self.sub(x, lo), self.sub(hi, lo)), 0.0, 1.0);
        self.mul(self.mul(k, k), self.sub(3.0, self.mul(2.0, k)))
    }

    /// Close the formula on its results. Operations no result needs are left out.
    pub fn finish(self, outputs: &[Scalar]) -> Formula {
        let outputs: Vec<u32> = outputs.iter().map(|s| self.at(*s)).collect();
        let Inner { inputs, ops, .. } = self.0.into_inner();
        let mut used = vec![false; ops.len()];
        for o in &outputs {
            used[*o as usize] = true;
        }
        for i in (0..ops.len()).rev() {
            if used[i] {
                ops[i].each(|a| used[a as usize] = true);
            }
        }
        let mut place = vec![0u32; ops.len()];
        let mut kept = Vec::with_capacity(ops.len());
        for (i, op) in ops.into_iter().enumerate() {
            if used[i] {
                place[i] = kept.len() as u32;
                kept.push(op.moved(|a| place[a as usize]));
            }
        }
        // an input nothing reads asks nothing of a mesh or a clock
        let mut read = vec![false; inputs.len()];
        kept.iter().for_each(|op| if let Op::Input(i) = op { read[*i as usize] = true });
        let at: Vec<u32> = read.iter().scan(0, |n, r| { *n += u32::from(*r); Some(n.saturating_sub(1)) }).collect();
        kept.iter_mut().for_each(|op| if let Op::Input(i) = op { *i = at[*i as usize] });
        let inputs = inputs.into_iter().zip(&read).filter(|(_, r)| **r).map(|(n, _)| n).collect();
        Formula { inputs, ops: kept, outputs: outputs.iter().map(|o| place[*o as usize]).collect() }
    }
}

impl Op {
    /// Every argument.
    pub fn each(self, mut f: impl FnMut(u32)) {
        match self {
            Op::Input(_) | Op::Const(_) => {}
            Op::One(_, a) => f(a),
            Op::Two(_, a, b) => {
                f(a);
                f(b);
            }
            Op::Choose(a, b, c) | Op::Noise(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
        }
    }

    fn moved(self, f: impl Fn(u32) -> u32) -> Op {
        match self {
            Op::One(o, a) => Op::One(o, f(a)),
            Op::Two(o, a, b) => Op::Two(o, f(a), f(b)),
            Op::Choose(a, b, c) => Op::Choose(f(a), f(b), f(c)),
            Op::Noise(a, b, c) => Op::Noise(f(a), f(b), f(c)),
            op => op,
        }
    }
}
