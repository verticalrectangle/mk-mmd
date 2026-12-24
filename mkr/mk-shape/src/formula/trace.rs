//! A function of the language, run once on [`Scalar`]s: what comes out is its [`Formula`].
//!
//! A condition on the point runs both ways and chooses, name by name; `return`, `break` and `continue` under such a
//! condition hold for the points they hold for. How long a loop is, how many parts a value has and which function is
//! called cannot depend on the point: that is an error, which says so.
use std::cell::RefCell;
use std::rc::Rc;

use super::ir::{Build, Formula, MOST_OPS, One, Scalar, Two};
use crate::lang::ast::{Bin, Cmp, Comp, Def, Do, Expr, Kind, Loop, Name, Stmt, Takes, Target, Un, Var};
use crate::lang::{Error, Func, Res, Value, error, fail, type_error, value_error};

use Scalar::Known;

/// Statements and items one formula may go through while it is compiled: past this a loop has no end.
const MOST_STEPS: usize = 2_000_000;
const DEEPEST: usize = 100;

/// A value of the running function.
#[derive(Clone)]
enum V {
    Num(Scalar),
    /// Parts: an array (true: arithmetic goes part by part) or a tuple or list.
    Row(Rc<[V]>, bool),
    /// A function of the file.
    Code(Rc<Func>),
    /// A function made while this one runs.
    Made(Rc<Made>),
    /// A function known by name.
    Word(Name),
    /// Text, None, a dict: known, and the same for every point.
    Other(Value),
    /// Set to values of different makes on the two sides of a condition.
    Torn,
}

struct Made {
    def: Rc<Def>,
    defaults: Vec<V>,
    captured: Vec<V>,
    /// The file's function it is in: its captures' and globals' home.
    home: Rc<Func>,
}

/// Where a running function's outer names are.
enum Outer<'a> {
    File(&'a Rc<Func>),
    Made(&'a Made),
}

struct Frame<'a> {
    def: &'a Def,
    outer: Outer<'a>,
    /// The slots an inner function has taken a value from.
    taken: RefCell<Vec<bool>>,
}

/// What a point carries through a function. The last three are truth values by point.
#[derive(Clone)]
struct State {
    slots: Vec<Option<V>>,
    result: Option<V>,
    returned: Scalar,
    broke: Scalar,
    skipped: Scalar,
}

struct Trace<'a> {
    b: &'a Build,
    /// A colour's numbers by its name.
    colour: &'a dyn Fn(&str) -> Option<[f64; 3]>,
    steps: RefCell<usize>,
    depth: RefCell<usize>,
}

/// Compile `f`. Its parameters are filled by name from `given` (a name and how many parts it has: `("p", 3)`), others
/// must have defaults; the host's `t` is the input `t`. An input's name is `p.0`, `p.1`... or `t`. `widths` are the
/// numbers of results allowed.
pub fn formula(
    f: &Rc<Func>,
    given: &[(&str, usize)],
    widths: &[usize],
    colour: &dyn Fn(&str) -> Option<[f64; 3]>,
) -> Res<Formula> {
    let b = Build::new();
    let results = {
        let t = Trace { b: &b, colour, steps: RefCell::new(0), depth: RefCell::new(0) };
        let mut named = Vec::new();
        for p in &f.def.params {
            match given.iter().find(|g| *g.0 == *p.name) {
                Some((name, 1)) => named.push((p.name.clone(), V::Num(b.input(name)))),
                Some((name, n)) => {
                    let parts = (0..*n).map(|i| V::Num(b.input(&format!("{name}.{i}")))).collect();
                    named.push((p.name.clone(), V::Row(parts, true)));
                }
                None if p.default.is_some() || matches!(p.takes, Takes::Rest | Takes::RestNamed) => {}
                None => {
                    let names: Vec<&str> = given.iter().map(|g| g.0).collect();
                    let mut e = type_error(format!(
                        "a formula here is given {}: it has no {}",
                        names.join(", "),
                        p.name
                    ))
                    .nearest(&p.name, names.iter().copied());
                    e.place(&f.def.piece, f.def.at, &f.def.name);
                    return Err(e);
                }
            }
        }
        let place = |mut e: Box<Error>| {
            if e.at.is_empty() {
                e.place(&f.def.piece, f.def.at, &f.def.name);
            }
            e
        };
        let made = t.run(&V::Code(f.clone()), Vec::new(), named).map_err(place)?;
        let results = match t.array(made).map_err(place)? {
            V::Num(s) => vec![s],
            V::Row(parts, _) => {
                parts.iter().map(|p| t.number(p, "a part of the result")).collect::<Res<_>>().map_err(place)?
            }
            v => return Err(place(type_error(format!("the result is {}, not a number or a vector", v.said())))),
        };
        if !widths.contains(&results.len()) {
            let want: Vec<String> = widths.iter().map(usize::to_string).collect();
            let e = format!("the result has {} numbers; here it takes {}", results.len(), want.join(" or "));
            return Err(place(value_error(e)));
        }
        results
    };
    Ok(b.finish(&results))
}

impl V {
    fn said(&self) -> &str {
        match self {
            V::Num(_) => "a number",
            V::Row(_, true) => "an array",
            V::Row(_, false) => "a tuple or list",
            V::Code(_) | V::Made(_) | V::Word(_) => "a function",
            V::Other(v) => v.type_name(),
            V::Torn => "of a different make on the two sides of a condition",
        }
    }

    /// Whether it depends on the point.
    fn moves(&self) -> bool {
        match self {
            V::Num(s) => matches!(s, Scalar::At(_)),
            V::Row(r, _) => r.iter().any(V::moves),
            _ => false,
        }
    }
    fn depth(&self) -> usize {
        match self {
            V::Row(r, _) => 1 + r.first().map_or(0, V::depth),
            _ => 0,
        }
    }

    fn of(v: &Value) -> V {
        let row = |v: &[Value]| V::Row(v.iter().map(V::of).collect(), false);
        match v {
            Value::Bool(_) | Value::Int(_) | Value::Float(_) => V::Num(Known(v.number().unwrap_or(0.0))),
            Value::Tuple(t) => row(t),
            Value::List(l) => row(&l.get()),
            Value::Range(r) => {
                let [from, to, step] = **r;
                V::Row(steps(from, to, step).map(|i| V::Num(Known(i as f64))).collect(), false)
            }
            Value::Array(a) => nested(&a.to_floats(), a.shape()),
            Value::Func(f) => V::Code(f.clone()),
            // `np.sin`, `math.sin` and `sin` are one
            Value::Native(n) => V::Word(Name::from(n.short())),
            v => V::Other(v.clone()),
        }
    }
}

fn nested(numbers: &[f64], shape: &[usize]) -> V {
    match shape {
        [] => V::Num(Known(numbers[0])),
        [n, inner @ ..] => {
            let each = inner.iter().product::<usize>();
            V::Row((0..*n).map(|i| nested(&numbers[i * each..][..each], inner)).collect(), true)
        }
    }
}

fn steps(from: i64, to: i64, step: i64) -> impl Iterator<Item = i64> {
    let n = if step > 0 { (to - from + step - 1).div_euclid(step) } else { (from - to - step - 1).div_euclid(-step) };
    (0..n.max(0)).map(move |i| from + i * step)
}

/// The functions of a formula by name, with their parameters' names where those may be given by name.
fn takes(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "sin" | "cos" | "tan" | "asin" | "arcsin" | "acos" | "arccos" | "atan" | "arctan" | "exp" | "sqrt" | "abs"
        | "fabs" | "absolute" | "floor" | "ceil" | "trunc" | "fix" | "log2" | "log10" | "sign" | "fract" | "square"
        | "radians" | "deg2rad" | "degrees" | "rad2deg" | "float" | "int" | "bool" | "float64" | "rint" => &["x"],
        "log" => &["x", "base"],
        "round" => &["x", "digits"],
        "atan2" | "arctan2" => &["y", "x"],
        "pow" | "power" | "fmod" | "mod" | "minimum" | "maximum" | "dot" | "inner" | "cross" => &["a", "b"],
        "min" | "max" | "amin" | "amax" | "hypot" | "zip" => &[],
        "clip" | "clamp" => &["x", "lo", "hi"],
        "mix" | "lerp" => &["a", "b", "k"],
        "smoothstep" => &["lo", "hi", "x"],
        "step" => &["edge", "x"],
        "interp" => &["x", "xp", "fp"],
        "where" => &["c", "a", "b"],
        "length" | "norm" | "normalize" | "sum" | "prod" | "mean" | "any" | "all" | "len" | "list" | "tuple"
        | "array" | "asarray" | "column_stack" | "reversed" | "copy" | "tolist" => &["v"],
        "stack" | "concatenate" => &["v", "axis"],
        "enumerate" => &["v", "start"],
        "range" => &["from", "to", "by"],
        "noise" => &["x", "y", "z"],
        "fbm" => &["p", "octaves"],
        _ => return None,
    })
}

/// Names offered when one is not known.
const OFFERED: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log", "sqrt", "abs", "floor", "ceil", "round", "sign",
    "fract", "min", "max", "clamp", "clip", "mix", "smoothstep", "step", "interp", "where", "dot", "cross", "length", "normalize",
    "hypot", "sum", "mean", "any", "all", "len", "range", "enumerate", "zip", "noise", "fbm", "radians", "degrees",
];

impl Trace<'_> {
    // ---------------------------------------------------------------------------------------------- numbers
    fn number(&self, v: &V, what: &str) -> Res<Scalar> {
        match v {
            V::Num(s) => Ok(*s),
            v => Err(type_error(format!("{what} is {}, not a number", v.said()))),
        }
    }

    /// A whole number that is the same for every point.
    fn whole(&self, v: &V, what: &str) -> Res<i64> {
        match self.number(v, what)? {
            Known(x) if x.fract() == 0.0 && x.abs() < 9e15 => Ok(x as i64),
            Known(x) => Err(type_error(format!("{what} is a whole number, not {x}"))),
            Scalar::At(_) => Err(type_error(format!("{what} cannot depend on the point"))),
        }
    }

    fn not(&self, a: Scalar) -> Scalar {
        self.b.two(Two::Equal, a, 0.0)
    }

    /// Truth of either.
    fn or(&self, a: Scalar, b: Scalar) -> Scalar {
        match (a, b) {
            (Known(0.0), x) | (x, Known(0.0)) => x,
            _ => self.b.choose(a, 1.0, b),
        }
    }

    fn truth(&self, v: &V) -> Res<Scalar> {
        Ok(match v {
            V::Num(s) => *s,
            V::Row(r, true) if r.len() != 1 => {
                return Err(value_error("the truth of an array of several numbers: say any(...) or all(...)"));
            }
            V::Row(r, true) => self.truth(&r[0])?,
            V::Row(r, false) => Known(f64::from(u8::from(!r.is_empty()))),
            V::Other(Value::None) => Known(0.0),
            V::Other(Value::Str(s)) => Known(f64::from(u8::from(!s.is_empty()))),
            V::Torn => return Err(type_error("this value is of a different make on the two sides of a condition")),
            _ => Known(1.0),
        })
    }

    /// Lists and tuples as arrays, and a colour's name as its numbers.
    fn array(&self, v: V) -> Res<V> {
        Ok(match v {
            V::Row(r, true) => V::Row(r, true),
            V::Row(r, false) => {
                let parts: Vec<V> = r.iter().map(|p| self.array(p.clone())).collect::<Res<_>>()?;
                if parts.windows(2).any(|w| w[0].depth() != w[1].depth()) {
                    return Err(value_error("the parts of this vector are not all of one size"));
                }
                V::Row(parts.into(), true)
            }
            V::Other(Value::Str(s)) => match (self.colour)(&s) {
                Some(c) => V::Row(c.iter().map(|x| V::Num(Known(*x))).collect(), true),
                None => return Err(value_error(format!("no colour is called {s}"))),
            },
            v => v,
        })
    }

    fn each(&self, v: &V, f: &dyn Fn(Scalar) -> Scalar) -> Res<V> {
        match v {
            V::Num(s) => Ok(V::Num(f(*s))),
            V::Row(r, _) => Ok(V::Row(r.iter().map(|p| self.each(p, f)).collect::<Res<_>>()?, true)),
            v => Err(type_error(format!("a number or an array is needed here, not {}", v.said()))),
        }
    }

    /// Part by part, the smaller one again for each part of the larger, as numpy does.
    fn pair(&self, a: &V, b: &V, f: &dyn Fn(Scalar, Scalar) -> Scalar) -> Res<V> {
        let (da, db) = (a.depth(), b.depth());
        Ok(match (a, b) {
            (V::Num(a), V::Num(b)) => V::Num(f(*a, *b)),
            (V::Row(x, _), V::Row(y, _)) if da == db => {
                let n = if x.len() == 1 { y.len() } else { x.len() };
                if y.len() != n && y.len() != 1 {
                    return Err(value_error(format!("vectors of {} and {} numbers do not go together", x.len(), y.len())));
                }
                let of = |r: &Rc<[V]>, i: usize| r[if r.len() == 1 { 0 } else { i }].clone();
                V::Row((0..n).map(|i| self.pair(&of(x, i), &of(y, i), f)).collect::<Res<_>>()?, true)
            }
            (V::Row(x, _), _) if da > db => V::Row(x.iter().map(|x| self.pair(x, b, f)).collect::<Res<_>>()?, true),
            (_, V::Row(y, _)) => V::Row(y.iter().map(|y| self.pair(a, y, f)).collect::<Res<_>>()?, true),
            _ => {
                let bad = if matches!(a, V::Num(_) | V::Row(..)) { b } else { a };
                return Err(type_error(format!("a number or an array is needed here, not {}", bad.said())));
            }
        })
    }

    fn choose(&self, c: Scalar, a: &V, b: &V) -> V {
        match (a, b) {
            (V::Num(a), V::Num(b)) => V::Num(self.b.choose(c, *a, *b)),
            (V::Row(x, _), V::Row(y, _)) if Rc::ptr_eq(x, y) => a.clone(),
            (V::Row(x, i), V::Row(y, j)) if x.len() == y.len() => {
                V::Row(x.iter().zip(y.iter()).map(|(x, y)| self.choose(c, x, y)).collect(), *i || *j)
            }
            (V::Code(x), V::Code(y)) if Rc::ptr_eq(x, y) => a.clone(),
            (V::Made(x), V::Made(y)) if Rc::ptr_eq(x, y) => a.clone(),
            (V::Word(x), V::Word(y)) if x == y => a.clone(),
            (V::Other(Value::None), V::Other(Value::None)) => a.clone(),
            (V::Other(Value::Str(x)), V::Other(Value::Str(y))) if x == y => a.clone(),
            // two colours by name
            (V::Other(Value::Str(_)), _) | (_, V::Other(Value::Str(_))) => {
                match (self.array(a.clone()), self.array(b.clone())) {
                    (Ok(x @ V::Row(..)), Ok(y @ V::Row(..))) => self.choose(c, &x, &y),
                    _ => V::Torn,
                }
            }
            _ => V::Torn,
        }
    }

    fn merge(&self, c: Scalar, a: State, b: State) -> State {
        let one = |a: Option<V>, b: Option<V>| match (a, b) {
            (Some(a), Some(b)) => Some(self.choose(c, &a, &b)),
            (a, b) => a.or(b),
        };
        State {
            slots: a.slots.into_iter().zip(b.slots).map(|(a, b)| one(a, b)).collect(),
            result: one(a.result, b.result),
            returned: self.b.choose(c, a.returned, b.returned),
            broke: self.b.choose(c, a.broke, b.broke),
            skipped: self.b.choose(c, a.skipped, b.skipped),
        }
    }

    fn binary(&self, op: Bin, a: &V, b: &V) -> Res<V> {
        if let (V::Row(x, false), V::Row(y, false), Bin::Add) = (a, b, op) {
            return Ok(V::Row(x.iter().chain(y.iter()).cloned().collect(), false));
        }
        if let (V::Row(r, false), n @ V::Num(_), Bin::Mul) | (n @ V::Num(_), V::Row(r, false), Bin::Mul) = (a, b, op) {
            let n = self.whole(n, "how often a list is repeated").map_err(|e| {
                e.hint("a tuple is no vector: write np.array(...) around it, or start from p")
            })?;
            return Ok(V::Row((0..n.max(0)).flat_map(|_| r.iter().cloned()).collect(), false));
        }
        if matches!(op, Bin::Mat) {
            return self.dot(&self.array(a.clone())?, &self.array(b.clone())?);
        }
        let plain = |v: &V| matches!(v, V::Row(_, false));
        if (plain(a) || plain(b)) && !matches!((a, b), (V::Row(_, true), _) | (_, V::Row(_, true))) {
            return Err(type_error("a tuple or list has no arithmetic").hint("write np.array(...) around it"));
        }
        if matches!(op, Bin::Div | Bin::Floor | Bin::Mod)
            && matches!((a, b), (V::Num(Known(_)), V::Num(Known(d))) if *d == 0.0)
        {
            return fail("ZeroDivisionError", "division by zero");
        }
        let two = |o: Two| self.pair(a, b, &|a, b| self.b.two(o, a, b));
        let bits = |f: fn(i64, i64) -> Option<i64>| {
            let (x, y) = (self.whole(a, "an operand of a bit operation")?, self.whole(b, "an operand of a bit operation")?);
            let r = f(x, y).ok_or_else(|| value_error("a shift by a number below 0 or above 63"))?;
            Ok(V::Num(Known(r as f64)))
        };
        let known = matches!((a, b), (V::Num(Known(_)), V::Num(Known(_))));
        match op {
            Bin::Add => two(Two::Add),
            Bin::Sub => two(Two::Sub),
            Bin::Mul => two(Two::Mul),
            Bin::Div => two(Two::Div),
            Bin::Mod => two(Two::Mod),
            Bin::Pow => two(Two::Pow),
            Bin::Floor => two(Two::Whole),
            Bin::And if known => bits(|a, b| Some(a & b)),
            Bin::Or if known => bits(|a, b| Some(a | b)),
            Bin::Xor if known => bits(|a, b| Some(a ^ b)),
            // of truths by point
            Bin::And => self.pair(a, b, &|a, b| self.b.choose(a, b, 0.0)),
            Bin::Or => self.pair(a, b, &|a, b| self.or(a, b)),
            Bin::Xor => self.pair(a, b, &|a, b| self.not(self.b.two(Two::Equal, a, b))),
            Bin::Shl => bits(|a, b| u32::try_from(b).ok().and_then(|b| a.checked_shl(b))),
            Bin::Shr => bits(|a, b| u32::try_from(b).ok().and_then(|b| a.checked_shr(b))),
            Bin::Mat => unreachable!("handled above"),
        }
    }

    fn equal(&self, a: &V, b: &V) -> Scalar {
        match (a, b) {
            (V::Num(a), V::Num(b)) => self.b.two(Two::Equal, *a, *b),
            (V::Row(x, _), V::Row(y, _)) if x.len() == y.len() => {
                x.iter().zip(y.iter()).fold(Known(1.0), |all, (x, y)| self.b.choose(all, self.equal(x, y), 0.0))
            }
            (V::Other(Value::Str(x)), V::Other(Value::Str(y))) => Known(f64::from(u8::from(x == y))),
            (V::Other(Value::None), V::Other(Value::None)) => Known(1.0),
            _ => Known(0.0),
        }
    }

    fn compare(&self, op: Cmp, a: &V, b: &V) -> Res<V> {
        let arrays = matches!(a, V::Row(_, true)) || matches!(b, V::Row(_, true));
        let not = |s: Scalar| self.not(s);
        Ok(match op {
            Cmp::Lt => self.pair(a, b, &|a, b| self.b.two(Two::Less, a, b))?,
            Cmp::Le => self.pair(a, b, &|a, b| self.b.two(Two::LessEq, a, b))?,
            Cmp::Gt => self.pair(a, b, &|a, b| self.b.two(Two::Less, b, a))?,
            Cmp::Ge => self.pair(a, b, &|a, b| self.b.two(Two::LessEq, b, a))?,
            Cmp::Eq if arrays => self.pair(a, b, &|a, b| self.b.two(Two::Equal, a, b))?,
            Cmp::Ne if arrays => self.pair(a, b, &|a, b| not(self.b.two(Two::Equal, a, b)))?,
            Cmp::Eq => V::Num(self.equal(a, b)),
            Cmp::Ne => V::Num(not(self.equal(a, b))),
            Cmp::In | Cmp::NotIn => {
                let V::Row(r, _) = b else {
                    return Err(type_error(format!("in looks through a list, not through {}", b.said())));
                };
                let any = r.iter().fold(Known(0.0), |any, x| self.or(any, self.equal(a, x)));
                V::Num(if op == Cmp::In { any } else { not(any) })
            }
            Cmp::Is | Cmp::IsNot => {
                let same = match (a, b) {
                    (V::Other(Value::None), V::Other(Value::None)) => true,
                    (V::Other(Value::None), _) | (_, V::Other(Value::None)) => false,
                    _ => return Err(type_error("is compares with None only: write ==")),
                };
                V::Num(Known(f64::from(u8::from(same == (op == Cmp::Is)))))
            }
        })
    }

    // -------------------------------------------------------------------------------------------- functions
    fn row<'v>(&self, v: &'v V, what: &str) -> Res<&'v Rc<[V]>> {
        match v {
            V::Row(r, _) => Ok(r),
            v => Err(type_error(format!("{what} takes a vector or a list, not {}", v.said()))),
        }
    }

    fn sum(&self, r: &[V]) -> Res<V> {
        let mut parts = r.iter();
        let Some(first) = parts.next() else { return Ok(V::Num(Known(0.0))) };
        parts.try_fold(first.clone(), |s, p| self.pair(&s, p, &|a, b| self.b.add(a, b)))
    }

    fn dot(&self, a: &V, b: &V) -> Res<V> {
        match (a.depth(), b.depth()) {
            (2.., _) => {
                let rows: Vec<V> = self.row(a, "dot")?.iter().map(|r| self.dot(r, b)).collect::<Res<_>>()?;
                Ok(V::Row(rows.into(), true))
            }
            (1, 2..) => {
                let (x, rows) = (self.row(a, "dot")?, self.row(b, "dot")?);
                if x.len() != rows.len() {
                    return Err(value_error(format!("{} numbers against a matrix of {} rows", x.len(), rows.len())));
                }
                let parts: Vec<V> =
                    x.iter().zip(rows.iter()).map(|(x, r)| self.pair(x, r, &|a, b| self.b.mul(a, b))).collect::<Res<_>>()?;
                self.sum(&parts)
            }
            (1, 1) => {
                let (x, y) = (self.row(a, "dot")?.len(), self.row(b, "dot")?.len());
                if x != y {
                    return Err(value_error(format!("dot of vectors of {x} and {y} numbers")));
                }
                let parts = self.pair(a, b, &|a, b| self.b.mul(a, b))?;
                self.sum(self.row(&parts, "dot")?)
            }
            _ => Err(type_error("dot takes two vectors")),
        }
    }

    fn length(&self, v: &V) -> Res<Scalar> {
        let s = self.dot(v, v)?;
        Ok(self.b.one(One::Sqrt, self.number(&s, "a length")?))
    }

    fn round(&self, x: Scalar) -> Scalar {
        // half goes to the even side, as Python and numpy do
        let r = self.b.one(One::Floor, self.b.add(x, 0.5));
        let half = self.b.two(Two::Equal, self.b.sub(r, x), 0.5);
        let odd = self.b.two(Two::Mod, r, 2.0);
        self.b.sub(r, self.b.mul(half, odd))
    }

    /// Call a function known by name.
    fn word(&self, name: &str, args: Vec<V>, named: Vec<(Name, V)>) -> Res<V> {
        let Some(params) = takes(name) else {
            return Err(error("NameError", format!("a formula has no {name}")).nearest(name, OFFERED.iter().copied()));
        };
        let mut given: Vec<Option<V>> = args.into_iter().map(Some).collect();
        for (n, v) in named {
            let Some(i) = params.iter().position(|p| **p == *n) else {
                return Err(type_error(format!("{name} takes no {n} here; it takes {}", params.join(", ")))
                    .nearest(&n, params.iter().copied()));
            };
            given.resize(given.len().max(i + 1), None);
            if given[i].replace(v).is_some() {
                return Err(type_error(format!("{n} is given twice")));
            }
        }
        if !params.is_empty() && given.len() > params.len() {
            return Err(type_error(format!("{name} takes {}; {} given", params.join(", "), given.len())));
        }
        let mut a = Vec::with_capacity(given.len());
        for (i, v) in given.into_iter().enumerate() {
            a.push(v.ok_or_else(|| type_error(format!("{name}: {} is missing", params[i])))?);
        }
        let need = |n: usize| match params.get(a.len()..n) {
            Some([]) | None => Ok(()),
            Some(missing) => Err(type_error(format!("{name}: {} is missing", missing.join(", ")))),
        };
        let b = self.b;
        let one = |o: One| {
            need(1)?;
            self.each(&self.array(a[0].clone())?, &|x| b.one(o, x))
        };
        let by = |f: &dyn Fn(Scalar) -> Scalar| {
            need(1)?;
            self.each(&self.array(a[0].clone())?, f)
        };
        let two = |f: &dyn Fn(Scalar, Scalar) -> Scalar| {
            need(2)?;
            self.pair(&self.array(a[0].clone())?, &self.array(a[1].clone())?, f)
        };
        let scale = |k: f64| by(&|x| b.mul(x, k));
        match name {
            "sin" => one(One::Sin),
            "cos" => one(One::Cos),
            "tan" => one(One::Tan),
            "asin" | "arcsin" => one(One::Asin),
            "acos" | "arccos" => one(One::Acos),
            "atan" | "arctan" => one(One::Atan),
            "exp" => one(One::Exp),
            "sqrt" => one(One::Sqrt),
            "abs" | "fabs" | "absolute" => one(One::Abs),
            "floor" => one(One::Floor),
            "ceil" => one(One::Ceil),
            "int" | "trunc" | "fix" => by(&|x| {
                b.choose(b.two(Two::Less, x, 0.0), b.one(One::Ceil, x), b.one(One::Floor, x))
            }),
            "log" if a.len() == 2 => two(&|x, y| b.div(b.one(One::Log, x), b.one(One::Log, y))),
            "log" => one(One::Log),
            "log2" => by(&|x| b.mul(b.one(One::Log, x), std::f64::consts::LOG2_E)),
            "log10" => by(&|x| b.mul(b.one(One::Log, x), std::f64::consts::LOG10_E)),
            "sign" => by(&|x| b.sub(b.two(Two::Less, 0.0, x), b.two(Two::Less, x, 0.0))),
            "fract" => by(&|x| b.sub(x, b.one(One::Floor, x))),
            "square" => by(&|x| b.mul(x, x)),
            "radians" | "deg2rad" => scale(std::f64::consts::PI / 180.0),
            "degrees" | "rad2deg" => scale(180.0 / std::f64::consts::PI),
            "float" | "float64" => by(&|x| x),
            "bool" => {
                need(1)?;
                Ok(V::Num(self.not(self.not(self.truth(&a[0])?))))
            }
            "rint" => by(&|x| self.round(x)),
            "round" => {
                let k = 10f64.powi(a.get(1).map_or(Ok(0), |d| self.whole(d, "digits"))? as i32);
                by(&|x| if k == 1.0 { self.round(x) } else { b.div(self.round(b.mul(x, k)), k) })
            }
            "atan2" | "arctan2" => two(&|x, y| b.two(Two::Atan2, x, y)),
            "pow" | "power" => two(&|x, y| b.two(Two::Pow, x, y)),
            "mod" => two(&|x, y| b.two(Two::Mod, x, y)),
            // the remainder with the sign of the number divided
            "fmod" => two(&|x, y| {
                let r = b.two(Two::Mod, b.one(One::Abs, x), b.one(One::Abs, y));
                b.choose(b.two(Two::Less, x, 0.0), b.one(One::Neg, r), r)
            }),
            "minimum" => two(&|x, y| b.two(Two::Min, x, y)),
            "maximum" => two(&|x, y| b.two(Two::Max, x, y)),
            "min" | "max" | "amin" | "amax" => {
                let o = if name.ends_with("in") { Two::Min } else { Two::Max };
                let of: Vec<V> = if let [V::Row(r, _)] = &a[..] { r.to_vec() } else { a.clone() };
                let mut of = of.into_iter();
                let Some(first) = of.next() else { return Err(value_error(format!("{name} of nothing"))) };
                of.try_fold(first, |m, x| self.pair(&m, &x, &|m, x| b.two(o, m, x)))
            }
            "hypot" => {
                let v = V::Row(a.clone().into(), true);
                need(1)?;
                Ok(V::Num(self.length(&v)?))
            }
            "clip" | "clamp" => {
                if a.len() == 1 {
                    return by(&|x| b.clamp(x, 0.0, 1.0));
                }
                need(3)?;
                let low = two(&|x, lo| b.two(Two::Max, x, lo))?;
                self.pair(&low, &self.array(a[2].clone())?, &|x, hi| b.two(Two::Min, x, hi))
            }
            "mix" | "lerp" => {
                need(3)?;
                let way = two(&|x, y| b.sub(y, x))?;
                let part = self.pair(&way, &self.array(a[2].clone())?, &|w, k| b.mul(w, k))?;
                self.pair(&self.array(a[0].clone())?, &part, &|x, p| b.add(x, p))
            }
            "smoothstep" => {
                need(3)?;
                let (lo, hi) = (self.number(&a[0], "lo")?, self.number(&a[1], "hi")?);
                self.each(&self.array(a[2].clone())?, &|x| b.smoothstep(lo, hi, x))
            }
            "step" => two(&|edge, x| b.two(Two::LessEq, edge, x)),
            "interp" => {
                need(3)?;
                self.interp(&self.array(a[0].clone())?, &a[1], &a[2])
            }
            "where" => {
                need(3)?;
                let c = self.array(a[0].clone())?;
                let (x, y) = (self.array(a[1].clone())?, self.array(a[2].clone())?);
                // c ? x : 0 beside c ? 0 : y would lose infinities: go through the pairs of (x, y) instead
                self.choose_each(&c, &x, &y)
            }
            "dot" | "inner" => {
                need(2)?;
                self.dot(&self.array(a[0].clone())?, &self.array(a[1].clone())?)
            }
            "cross" => {
                need(2)?;
                let of = |v: &V| -> Res<[Scalar; 3]> {
                    match &self.row(v, "cross")?[..] {
                        [x, y, z] => Ok([self.number(x, "x")?, self.number(y, "y")?, self.number(z, "z")?]),
                        r => Err(value_error(format!("cross takes vectors of 3 numbers, not {}", r.len()))),
                    }
                };
                let (u, v) = (of(&a[0])?, of(&a[1])?);
                let part = |i: usize, j: usize| V::Num(b.sub(b.mul(u[i], v[j]), b.mul(u[j], v[i])));
                Ok(V::Row([part(1, 2), part(2, 0), part(0, 1)].into(), true))
            }
            "length" | "norm" => {
                need(1)?;
                Ok(V::Num(self.length(&self.array(a[0].clone())?)?))
            }
            "normalize" => {
                need(1)?;
                let v = self.array(a[0].clone())?;
                let l = self.length(&v)?;
                self.each(&v, &|x| b.div(x, l))
            }
            "sum" | "prod" | "mean" | "any" | "all" => {
                need(1)?;
                let r = self.row(&a[0], name)?;
                if name == "sum" || name == "mean" {
                    let s = self.sum(r)?;
                    return if name == "sum" { Ok(s) } else { self.each(&s, &|s| b.div(s, r.len() as f64)) };
                }
                if name == "prod" {
                    return r.iter().try_fold(V::Num(Known(1.0)), |s, p| self.pair(&s, p, &|a, b_| b.mul(a, b_)));
                }
                let any = name == "any";
                let mut s = Known(if any { 0.0 } else { 1.0 });
                for p in r.iter() {
                    let t = self.truth(p)?;
                    s = if any { self.or(s, t) } else { b.choose(s, t, 0.0) };
                }
                Ok(V::Num(self.not(self.not(s))))
            }
            "len" => {
                need(1)?;
                Ok(V::Num(Known(self.row(&a[0], name)?.len() as f64)))
            }
            "list" | "tuple" | "tolist" => match &a[..] {
                [] => Ok(V::Row([].into(), false)),
                [v, ..] => Ok(V::Row(self.row(v, name)?.clone(), false)),
            },
            "copy" => {
                need(1)?;
                Ok(a[0].clone())
            }
            "array" | "asarray" => {
                need(1)?;
                self.array(a[0].clone())
            }
            "column_stack" => {
                need(1)?;
                self.side_by_side(self.row(&a[0], name)?)
            }
            "stack" => {
                need(1)?;
                let v = self.array(a[0].clone())?;
                let axis = a.get(1).map_or(Ok(0), |v| self.whole(v, "axis"))?;
                match (v.depth(), axis) {
                    // numbers of one point: along whichever axis it was meant for many, they are its parts
                    (_, 0) | (1, -1 | 1) => Ok(v),
                    (2, -1) => self.turned(&v),
                    _ => Err(value_error(format!("stack along axis {axis}: a formula is given one point, not an array of them; axis 0 or -1"))),
                }
            }
            "concatenate" => {
                need(1)?;
                let axis = a.get(1).map_or(Ok(0), |v| self.whole(v, "axis"))?;
                let deep = self.row(&a[0], name)?.first().map_or(0, V::depth);
                if axis != 0 && !(deep == 1 && matches!(axis, -1 | 1)) {
                    return Err(value_error(format!("concatenate along axis {axis}: a formula is given one point, not an array of them; axis 0")));
                }
                let mut all = Vec::new();
                for r in self.row(&a[0], name)?.iter() {
                    all.extend(self.row(r, name)?.iter().cloned());
                }
                self.array(V::Row(all.into(), false))
            }
            "reversed" => {
                need(1)?;
                Ok(V::Row(self.row(&a[0], name)?.iter().rev().cloned().collect(), false))
            }
            "enumerate" => {
                need(1)?;
                let from = a.get(1).map_or(Ok(0), |v| self.whole(v, "start"))?;
                let r = self.row(&a[0], name)?.iter().enumerate();
                let pair = |(i, v): (usize, &V)| V::Row([V::Num(Known((from + i as i64) as f64)), v.clone()].into(), false);
                Ok(V::Row(r.map(pair).collect(), false))
            }
            "zip" => {
                let rows: Vec<&Rc<[V]>> = a.iter().map(|v| self.row(v, name)).collect::<Res<_>>()?;
                let n = rows.iter().map(|r| r.len()).min().unwrap_or(0);
                Ok(V::Row((0..n).map(|i| V::Row(rows.iter().map(|r| r[i].clone()).collect(), false)).collect(), false))
            }
            "range" => {
                let n: Vec<i64> = a.iter().map(|v| self.whole(v, "the length of a loop")).collect::<Res<_>>()?;
                let (from, to, by) = match n[..] {
                    [to] => (0, to, 1),
                    [from, to] => (from, to, 1),
                    [from, to, by] if by != 0 => (from, to, by),
                    _ => return Err(value_error("range takes 1 to 3 whole numbers, the third not 0")),
                };
                if (to.saturating_sub(from) / by).unsigned_abs() as usize > MOST_STEPS {
                    return Err(value_error("this loop is too long for a formula"));
                }
                Ok(V::Row(steps(from, to, by).map(|i| V::Num(Known(i as f64))).collect(), false))
            }
            "noise" => {
                need(1)?;
                let p = if a.len() == 1 && matches!(a[0], V::Row(..)) { a[0].clone() } else { V::Row(a.into(), true) };
                Ok(V::Num(b.noise(self.point(&p)?)))
            }
            "fbm" => {
                need(1)?;
                let p = if matches!(a[0], V::Num(_)) { V::Row([a[0].clone()].into(), true) } else { a[0].clone() };
                let p = self.point(&p)?;
                let octaves = a.get(1).map_or(Ok(4), |n| self.whole(n, "octaves"))?.clamp(1, 12);
                let mut sum = Known(0.0);
                for i in 0..octaves {
                    // each octave from elsewhere, so that their zeros do not meet
                    let (k, off) = (2f64.powi(i as i32), 17.31 * i as f64);
                    let n = b.noise(p.map(|x| b.add(b.mul(x, k), off)));
                    sum = b.add(sum, b.mul(n, 1.0 / k));
                }
                Ok(V::Num(sum))
            }
            _ => unreachable!("{name} is in the table without a rule"),
        }
    }

    fn choose_each(&self, c: &V, x: &V, y: &V) -> Res<V> {
        if let V::Num(c) = c {
            // both to one size first
            let (l, r) = (self.pair(x, y, &|x, _| x)?, self.pair(x, y, &|_, y| y)?);
            return Ok(self.choose(*c, &l, &r));
        }
        let c = self.row(c, "where")?;
        let part = |v: &V, i: usize| -> Res<V> {
            match v {
                V::Row(r, _) if r.len() == c.len() => Ok(r[i].clone()),
                V::Row(r, _) => Err(value_error(format!("where: {} conditions for {} numbers", c.len(), r.len()))),
                v => Ok(v.clone()),
            }
        };
        let parts: Vec<V> =
            (0..c.len()).map(|i| self.choose_each(&c[i], &part(x, i)?, &part(y, i)?)).collect::<Res<_>>()?;
        Ok(V::Row(parts.into(), true))
    }

    /// A point of noise: 1 to 3 numbers, the rest 0.
    fn point(&self, v: &V) -> Res<[Scalar; 3]> {
        let r = self.row(v, "noise")?;
        if r.is_empty() || r.len() > 3 {
            return Err(value_error(format!("noise takes 1 to 3 numbers, not {}", r.len())));
        }
        let mut p = [Known(0.0); 3];
        for (p, v) in p.iter_mut().zip(r.iter()) {
            *p = self.number(v, "a coordinate of noise")?;
        }
        Ok(p)
    }

    /// Call any function.
    fn run(&self, f: &V, args: Vec<V>, named: Vec<(Name, V)>) -> Res<V> {
        let (def, defaults, outer): (&Def, Vec<V>, Outer) = match f {
            V::Word(name) => return self.word(name, args, named),
            V::Code(f) => (&f.def, f.defaults.iter().map(V::of).collect(), Outer::File(f)),
            V::Made(m) => (&m.def, m.defaults.clone(), Outer::Made(m)),
            v => return Err(type_error(format!("{} cannot be called", v.said()))),
        };
        if *self.depth.borrow() >= DEEPEST {
            return fail("RecursionError", format!("{} calls itself without an end the point cannot decide", def.name));
        }
        let mut slots: Vec<Option<V>> = vec![None; def.locals.len()];
        let mut args = args.into_iter();
        let mut named: Vec<Option<(Name, V)>> = named.into_iter().map(Some).collect();
        let mut defaults = defaults.into_iter();
        for (i, p) in def.params.iter().enumerate() {
            let default = p.default.is_some().then(|| defaults.next()).flatten();
            let by_name = |named: &mut Vec<Option<(Name, V)>>| {
                named.iter_mut().find(|n| n.as_ref().is_some_and(|n| n.0 == p.name)).and_then(Option::take).map(|n| n.1)
            };
            let v = match p.takes {
                Takes::Rest => Some(V::Row(args.by_ref().collect(), false)),
                Takes::RestNamed => return Err(type_error("**names have no place in a formula")),
                Takes::One => match args.next() {
                    Some(_) if by_name(&mut named).is_some() => {
                        return Err(type_error(format!("{}: {} is given twice", def.name, p.name)));
                    }
                    Some(v) => Some(v),
                    None => by_name(&mut named).or(default),
                },
                Takes::Named => by_name(&mut named).or(default),
            };
            slots[i] = Some(v.ok_or_else(|| type_error(format!("{}: {} is missing", def.name, p.name)))?);
        }
        if args.next().is_some() {
            return Err(type_error(format!("{} takes {} arguments; more are given", def.name, def.params.len())));
        }
        if let Some((n, _)) = named.into_iter().flatten().next() {
            return Err(type_error(format!("{} takes no {n}", def.name)).nearest(&n, def.params.iter().map(|p| &*p.name)));
        }
        let fr = Frame { def, outer, taken: RefCell::new(vec![false; def.locals.len()]) };
        let zero = Known(0.0);
        let mut st = State { slots, result: None, returned: zero, broke: zero, skipped: zero };
        *self.depth.borrow_mut() += 1;
        self.block(&fr, &mut st, &def.body)?;
        *self.depth.borrow_mut() -= 1;
        match (st.returned, st.result) {
            (Known(r), Some(v)) if r != 0.0 => match v {
                V::Torn => Err(type_error(format!("{} returns values of different makes for different points", def.name))),
                v => Ok(v),
            },
            (Known(_), _) => Ok(V::Other(Value::None)),
            _ => Err(value_error(format!("{} returns nothing for some points", def.name)).hint("end it with a plain return")),
        }
    }

    // ------------------------------------------------------------------------------------------- statements
    fn placed<T>(&self, fr: &Frame, at: crate::lang::ast::Span, r: Res<T>) -> Res<T> {
        r.map_err(|mut e| {
            if e.at.is_empty() {
                e.place(&fr.def.piece, at, &fr.def.name);
            }
            e
        })
    }

    fn step(&self) -> Res<()> {
        *self.steps.borrow_mut() += 1;
        if *self.steps.borrow() > MOST_STEPS || self.b.len() > MOST_OPS {
            return Err(value_error(format!(
                "this is more than a formula carries ({} operations a point)",
                self.b.len()
            ))
            .hint("work the parts that do not depend on the point out beforehand, or make its loops shorter"));
        }
        Ok(())
    }

    fn block(&self, fr: &Frame, st: &mut State, block: &[Stmt]) -> Res<()> {
        for s in block {
            let ended = |s: Scalar| matches!(s, Known(x) if x != 0.0);
            if ended(st.returned) || ended(st.broke) || ended(st.skipped) {
                break;
            }
            self.placed(fr, s.at, self.step())?;
            self.masked(st, |st| self.placed(fr, s.at, self.statement(fr, st, s)))?;
        }
        Ok(())
    }

    /// Do something to the points that have not left the loop's body.
    fn masked(&self, st: &mut State, f: impl FnOnce(&mut State) -> Res<()>) -> Res<()> {
        let off = self.or(st.broke, st.skipped);
        if off == Known(0.0) {
            return f(st);
        }
        let before = st.clone();
        f(st)?;
        *st = self.merge(off, before, st.clone());
        Ok(())
    }

    fn branch(&self, fr: &Frame, st: &mut State, c: Scalar, then: &[Stmt], other: &[Stmt]) -> Res<()> {
        if let Known(c) = c {
            return self.block(fr, st, if c != 0.0 { then } else { other });
        }
        let mut a = st.clone();
        self.block(fr, &mut a, then)?;
        self.block(fr, st, other)?;
        *st = self.merge(c, a, st.clone());
        Ok(())
    }

    fn statement(&self, fr: &Frame, st: &mut State, s: &Stmt) -> Res<()> {
        match &s.kind {
            Do::Expr(e) => self.eval(fr, st, e).map(drop),
            Do::Assign(targets, e) => {
                let v = self.eval(fr, st, e)?;
                targets.iter().try_for_each(|t| self.assign(fr, st, t, v.clone()))
            }
            Do::Update(t, op, e) => {
                let Target::Name(var, name, _) = t else { return Err(no_change()) };
                let a = self.read(fr, st, *var, name)?;
                let b = self.eval(fr, st, e)?;
                let v = self.binary(*op, &a, &b)?;
                self.assign(fr, st, t, v)
            }
            Do::If(c, then, other) => {
                let c = self.eval(fr, st, c)?;
                self.branch(fr, st, self.truth(&c)?, then, other)
            }
            Do::For(l, body, other) => {
                let over = self.eval(fr, st, &l.over)?;
                let items = self.row(&over, "for")?.clone();
                self.looped(fr, st, other, |st, i| {
                    let Some(v) = items.get(i) else { return Ok(false) };
                    self.masked(st, |st| self.assign(fr, st, &l.target, v.clone()))?;
                    self.block(fr, st, body)?;
                    Ok(true)
                })
            }
            Do::While(c, body, other) => self.looped(fr, st, other, |st, _| {
                let v = self.eval(fr, st, c)?;
                match self.truth(&v)? {
                    Known(c) if c == 0.0 => Ok(false),
                    Known(_) => {
                        self.block(fr, st, body)?;
                        Ok(true)
                    }
                    Scalar::At(_) => Err(value_error("how often a loop runs cannot depend on the point")
                        .hint("write for i in range(20): and break where the point is done")),
                }
            }),
            Do::Def(var, name, def) => {
                let v = self.made(fr, st, def)?;
                self.set(fr, st, *var, name, v)
            }
            Do::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(fr, st, e)?,
                    None => V::Other(Value::None),
                };
                st.result = Some(match st.result.take() {
                    Some(before) if st.returned != Known(0.0) => self.choose(st.returned, &before, &v),
                    _ => v,
                });
                st.returned = Known(1.0);
                Ok(())
            }
            Do::Break => {
                st.broke = Known(1.0);
                Ok(())
            }
            Do::Continue => {
                st.skipped = Known(1.0);
                Ok(())
            }
            Do::Pass => Ok(()),
            Do::Outer(_) => Err(no_change()),
            Do::Del(targets) => targets.iter().try_for_each(|t| match t {
                Target::Name(Var::Local(i), ..) => {
                    st.slots[*i as usize] = None;
                    Ok(())
                }
                _ => Err(no_change()),
            }),
            Do::Raise(what) => {
                let said = match what {
                    Some((_, Some(e))) => match self.eval(fr, st, e)? {
                        V::Other(Value::Str(s)) => format!(": {s}"),
                        _ => String::new(),
                    },
                    _ => String::new(),
                };
                Err(value_error(format!("a formula cannot raise, and some point may come here{said}")))
            }
            Do::Assert(c, _) => {
                let c = self.eval(fr, st, c)?;
                match self.truth(&c)? {
                    Known(c) if c != 0.0 => Ok(()),
                    Known(_) => fail("AssertionError", "this does not hold"),
                    Scalar::At(_) => Err(value_error("an assert on the point cannot be told to anyone: take it out")),
                }
            }
            Do::Try(..) | Do::Finally(..) => Err(value_error("a formula has no try: no point can fail")),
            Do::Import(..) | Do::ImportNames(..) => Err(value_error("import at the top of the file, not in a formula")),
        }
    }

    /// Run a loop: `turn` does one turn and says whether there was one.
    fn looped(
        &self,
        fr: &Frame,
        st: &mut State,
        other: &[Stmt],
        turn: impl Fn(&mut State, usize) -> Res<bool>,
    ) -> Res<()> {
        // the loop around this one has its own
        let (broke, skipped) = (st.broke, st.skipped);
        (st.broke, st.skipped) = (Known(0.0), Known(0.0));
        let ended = |s: Scalar| matches!(s, Known(x) if x != 0.0);
        let mut i = 0;
        while !ended(st.returned) && !ended(st.broke) && turn(st, i)? {
            self.step()?;
            st.skipped = Known(0.0);
            i += 1;
        }
        let left = st.broke;
        (st.broke, st.skipped) = (broke, skipped);
        if other.is_empty() || ended(st.returned) { Ok(()) } else { self.branch(fr, st, left, &[], other) }
    }

    fn made(&self, fr: &Frame, st: &mut State, def: &Rc<Def>) -> Res<V> {
        let mut defaults = Vec::new();
        for p in &def.params {
            if let Some(e) = &p.default {
                defaults.push(self.eval(fr, st, e)?);
            }
        }
        let mut captured = Vec::with_capacity(def.captures.len());
        for (name, var) in &def.captures {
            captured.push(self.read(fr, st, *var, name).map_err(|e| {
                e.hint("in a formula an inner function takes its outer names as they are where it is written")
            })?);
            if let Var::Local(i) = var {
                fr.taken.borrow_mut()[*i as usize] = true;
            }
        }
        let home = match fr.outer {
            Outer::File(f) => f.clone(),
            Outer::Made(m) => m.home.clone(),
        };
        Ok(V::Made(Rc::new(Made { def: def.clone(), defaults, captured, home })))
    }

    // ------------------------------------------------------------------------------------------------ names
    fn read(&self, fr: &Frame, st: &State, var: Var, name: &Name) -> Res<V> {
        let v = match (var, &fr.outer) {
            (Var::Local(i), _) => st.slots[i as usize].clone(),
            (Var::Captured(i), Outer::File(f)) => Some(V::of(&f.captured[i as usize].borrow())),
            (Var::Captured(i), Outer::Made(m)) => Some(m.captured[i as usize].clone()),
            (Var::Global(i), Outer::File(f)) => f.global(i).map(|v| V::of(&v)),
            (Var::Global(i), Outer::Made(m)) => m.home.global(i).map(|v| V::of(&v)),
        };
        match v {
            Some(V::Torn) => {
                Err(type_error(format!("{name} is of a different make on the two sides of a condition on the point")))
            }
            Some(v) => Ok(v),
            // a name the file never gives is the host's: the time, and the functions of formulas
            None if matches!(var, Var::Global(_)) => match &**name {
                "t" => Ok(V::Num(self.b.input("t"))),
                n if takes(n).is_some() => Ok(V::Word(name.clone())),
                n => Err(error("NameError", format!("a formula has no {n}"))
                    .nearest(n, OFFERED.iter().copied().chain(fr.def.locals.iter().map(|n| &**n)))),
            },
            None => fail("NameError", format!("{name} has no value yet")),
        }
    }

    fn set(&self, fr: &Frame, st: &mut State, var: Var, name: &Name, v: V) -> Res<()> {
        let Var::Local(i) = var else {
            return Err(value_error(format!("a formula cannot change {name}, which is not its own")));
        };
        if fr.taken.borrow()[i as usize] {
            return Err(value_error(format!("{name} changes after an inner function took it"))
                .hint("give it to the inner function as an argument"));
        }
        st.slots[i as usize] = Some(v);
        Ok(())
    }

    fn assign(&self, fr: &Frame, st: &mut State, t: &Target, v: V) -> Res<()> {
        match t {
            Target::Name(var, name, at) => self.placed(fr, *at, self.set(fr, st, *var, name, v)),
            Target::Tuple(parts, rest, at) => {
                let r = self.placed(fr, *at, self.row(&v, "taking apart").cloned())?;
                let n = parts.len();
                if rest.map_or(r.len() != n, |_| r.len() + 1 < n) {
                    let e = value_error(format!("{} values for {n} names", r.len()));
                    return self.placed(fr, *at, Err(e));
                }
                let mut from = 0;
                for (i, p) in parts.iter().enumerate() {
                    if *rest == Some(i) {
                        let to = from + r.len() + 1 - n;
                        self.assign(fr, st, p, V::Row(r[from..to].into(), false))?;
                        from = to;
                    } else {
                        self.assign(fr, st, p, r[from].clone())?;
                        from += 1;
                    }
                }
                Ok(())
            }
            Target::Item(_, at) | Target::Attr(_, _, at) => self.placed(fr, *at, Err(no_change())),
        }
    }

    // ------------------------------------------------------------------------------------------ expressions
    fn eval(&self, fr: &Frame, st: &mut State, e: &Expr) -> Res<V> {
        let v = self.value(fr, st, e);
        self.placed(fr, e.at, v)
    }

    fn eval_all(&self, fr: &Frame, st: &mut State, all: &[Expr]) -> Res<Vec<V>> {
        let mut out = Vec::with_capacity(all.len());
        for e in all {
            if let Kind::Star(e) = &e.kind {
                let v = self.eval(fr, st, e)?;
                out.extend(self.row(&v, "*")?.iter().cloned());
            } else {
                out.push(self.eval(fr, st, e)?);
            }
        }
        Ok(out)
    }

    fn value(&self, fr: &Frame, st: &mut State, e: &Expr) -> Res<V> {
        match &e.kind {
            Kind::Plain(e, _) => self.value(fr, st, e),
            Kind::Const(v) => Ok(V::of(v)),
            Kind::Name(var, name) => self.read(fr, st, *var, name),
            Kind::Unary(op, x) => {
                let x = self.eval(fr, st, x)?;
                match op {
                    Un::Not => Ok(V::Num(self.not(self.truth(&x)?))),
                    _ if matches!(x, V::Row(_, false)) => {
                        Err(type_error("a tuple or list has no arithmetic").hint("write np.array(...) around it"))
                    }
                    Un::Neg => self.each(&x, &|x| self.b.one(One::Neg, x)),
                    Un::Pos => Ok(x),
                    // of truths by point
                    Un::Invert => self.each(&x, &|x| self.not(x)),
                }
            }
            Kind::Binary(op, ab) => {
                let (a, b) = (self.eval(fr, st, &ab[0])?, self.eval(fr, st, &ab[1])?);
                self.binary(*op, &a, &b)
            }
            Kind::Bool(and, parts) => {
                let mut v = self.eval(fr, st, &parts[0])?;
                for p in &parts[1..] {
                    match self.truth(&v)? {
                        Known(t) if (t != 0.0) == *and => v = self.eval(fr, st, p)?,
                        Known(_) => break,
                        t => {
                            let w = self.eval(fr, st, p)?;
                            v = if *and { self.choose(t, &w, &v) } else { self.choose(t, &v, &w) };
                        }
                    }
                }
                Ok(v)
            }
            Kind::Compare(first, rest) => {
                let mut a = self.eval(fr, st, first)?;
                let mut all: Option<V> = None;
                for (op, b) in rest {
                    let b = self.eval(fr, st, b)?;
                    let c = self.compare(*op, &a, &b)?;
                    all = Some(match all {
                        None => c,
                        Some(all) => V::Num(self.b.choose(self.truth(&all)?, self.truth(&c)?, 0.0)),
                    });
                    a = b;
                }
                Ok(all.expect("a comparison compares"))
            }
            Kind::If(parts) => {
                let c = self.eval(fr, st, &parts[1])?;
                match self.truth(&c)? {
                    Known(c) => self.eval(fr, st, &parts[if c != 0.0 { 0 } else { 2 }]),
                    c => {
                        let (a, b) = (self.eval(fr, st, &parts[0])?, self.eval(fr, st, &parts[2])?);
                        match self.choose(c, &a, &b) {
                            V::Torn => Err(type_error(format!("one side is {}, the other {}", a.said(), b.said()))),
                            v => Ok(v),
                        }
                    }
                }
            }
            Kind::Call(c) => {
                // a method: the value is the first argument
                let (f, mut args) = match &c.func.kind {
                    Kind::Attr(of, _, name) => match self.eval(fr, st, of)? {
                        v @ V::Row(..) if takes(name).is_some() => (V::Word(name.clone()), vec![v]),
                        V::Row(..) if matches!(&**name, "append" | "extend" | "insert" | "pop") => return Err(no_change()),
                        v => {
                            let e = type_error(format!("a formula knows no {name} of {}", v.said()));
                            return Err(if name.starts_with("query") {
                                e.hint("a formula asks no tree. The distance to a few points (256 at most) is min(length(p - q) for q in points)")
                            } else {
                                e
                            });
                        }
                    },
                    _ => (self.eval(fr, st, &c.func)?, Vec::new()),
                };
                args.extend(self.eval_all(fr, st, &c.args)?);
                let mut named = Vec::with_capacity(c.named.len());
                for (n, e) in &c.named {
                    let Some(n) = n else { return Err(type_error("**names have no place in a formula")) };
                    named.push((n.clone(), self.eval(fr, st, e)?));
                }
                let known = matches!(f, V::Word(_));
                self.run(&f, args, named).map_err(|mut e| {
                    if !known && !e.at.is_empty() {
                        e.place(&fr.def.piece, c.func.at, &fr.def.name);
                    }
                    e
                })
            }
            Kind::Attr(of, _, name) => match self.eval(fr, st, of)? {
                // a vector lying or standing is the same
                V::Row(r, true) if &**name == "T" => {
                    self.turned(&V::Row(r, true))
                }
                V::Row(r, _) => {
                    let i = match &**name {
                        "x" | "r" | "u" => 0,
                        "y" | "g" | "v" => 1,
                        "z" | "b" => 2,
                        "w" | "a" => 3,
                        _ => return Err(type_error(format!("a vector has x, y and z, not {name}"))),
                    };
                    r.get(i).cloned().ok_or_else(|| value_error(format!("a vector of {} numbers has no {name}", r.len())))
                }
                v => Err(type_error(format!("a formula cannot ask {} for its {name}", v.said()))
                    .hint("give it a name before the formula, and use that name in it")),
            },
            Kind::Item(ab) => {
                if matches!(&ab[0].kind, Kind::Const(Value::Native(n)) if matches!(n.name, "np.c_" | "np.r_")) {
                    let parts = if let Kind::Tuple(v) = &ab[1].kind { self.eval_all(fr, st, v)? } else { vec![self.eval(fr, st, &ab[1])?] };
                    return self.side_by_side(&parts);
                }
                let of = self.eval(fr, st, &ab[0])?;
                if let Kind::Slice(s) = &ab[1].kind {
                    return self.slice(fr, st, &of, s);
                }
                let parts = if let Kind::Tuple(v) = &ab[1].kind { &v[..] } else { std::slice::from_ref(&ab[1]) };
                if parts.iter().any(|e| is_rest(e) || matches!(e.kind, Kind::Slice(_))) {
                    // `p[:, 0]`, as one writes it for an array of points: here it is one of them
                    let points = matches!(&parts[0].kind, Kind::Slice(s) if s.iter().all(Option::is_none));
                    let one = points && !parts.iter().any(is_rest) && of.depth() + 1 == parts.len() && of.moves();
                    return self.reach(fr, st, &of, &parts[one as usize..]);
                }
                if let (V::Other(Value::Dict(d)), key) = (&of, self.eval(fr, st, &ab[1])?) {
                    let key = match key {
                        V::Other(k) => k,
                        k => Value::Int(self.whole(&k, "a key")?),
                    };
                    return match d.get().get(&key).cloned() {
                        Some(v) => Ok(V::of(&v)),
                        None => fail("KeyError", format!("{key:?}")),
                    };
                }
                let r = self.row(&of, "[ ]")?;
                let i = self.eval(fr, st, &ab[1])?;
                // `m[i, j]`
                let path: Vec<V> = if let V::Row(p, _) = &i { p.to_vec() } else { vec![i] };
                let mut at = V::Row(r.clone(), matches!(of, V::Row(_, true)));
                for i in &path {
                    at = self.place(&at, i)?;
                }
                Ok(at)
            }
            Kind::Slice(_) => Err(type_error("a slice stands in [ ]")),
            Kind::Tuple(all) | Kind::List(all) => Ok(V::Row(self.eval_all(fr, st, all)?.into(), false)),
            Kind::Set(_) | Kind::Dict(_) => {
                Err(type_error("a formula makes no sets or dicts: make it before, and read it in the formula"))
            }
            Kind::Star(_) => Err(type_error("* stands in a call or a list")),
            Kind::Lambda(def) => self.made(fr, st, def),
            Kind::Comp(c) => {
                let mut out = Vec::new();
                self.comp(fr, st, c, &c.loops, &mut out)?;
                Ok(V::Row(out.into(), false))
            }
            Kind::Join(_) => Err(type_error("a formula makes no text")),
            Kind::Walrus(var, name, e) => {
                let v = self.eval(fr, st, e)?;
                self.set(fr, st, *var, name, v.clone())?;
                Ok(v)
            }
        }
    }

    /// `of[i]`.
    fn place(&self, of: &V, i: &V) -> Res<V> {
        let r = self.row(of, "[ ]")?;
        if let V::Num(s @ Scalar::At(_)) = i {
            return self.pick(r, *s);
        }
        let k = self.whole(i, "a place in a list")?;
        let n = r.len() as i64;
        let k = if k < 0 { k + n } else { k };
        if k < 0 || k >= n {
            return fail("IndexError", format!("place {k} of {n}"));
        }
        Ok(r[k as usize].clone())
    }
    /// `.T`
    fn turned(&self, v: &V) -> Res<V> {
        let r = self.row(v, "T")?;
        let Some(V::Row(first, _)) = r.first() else { return Ok(v.clone()) };
        (0..first.len() as i64).map(|k| {
            let column = r.iter().map(|row| self.place(row, &V::Num(Known(k as f64)))).collect::<Res<_>>()?;
            Ok(V::Row(column, true))
        }).collect::<Res<_>>().map(|r| V::Row(r, true))
    }
    /// `np.c_[x, y]`, `np.column_stack`: numbers and vectors of the point in one vector.
    fn side_by_side(&self, parts: &[V]) -> Res<V> {
        let mut out = Vec::new();
        for p in parts {
            match p {
                V::Row(r, _) => out.extend(r.iter().cloned()),
                v => out.push(v.clone()),
            }
        }
        self.array(V::Row(out.into(), false))
    }
    /// `of[a, b, ...]` with slices and `...` among them.
    fn reach(&self, fr: &Frame, st: &mut State, of: &V, parts: &[Expr]) -> Res<V> {
        let Some((e, more)) = parts.split_first() else { return Ok(of.clone()) };
        let all;
        let (over, more) = match &e.kind {
            Kind::Slice(s) => {
                all = self.slice(fr, st, of, s)?;
                (&all, more)
            }
            _ if is_rest(e) => {
                if more.iter().any(is_rest) {
                    return fail("IndexError", "an index has one ... only");
                }
                if of.depth() <= more.len() {
                    return self.reach(fr, st, of, more);
                }
                (of, parts)
            }
            _ => {
                let i = self.eval(fr, st, e)?;
                return self.reach(fr, st, &self.place(of, &i)?, more);
            }
        };
        let r = self.row(over, "[ ]")?;
        Ok(V::Row(r.iter().map(|v| self.reach(fr, st, v, more)).collect::<Res<_>>()?, true))
    }
    /// `np.interp`: between which two places `x` lies chooses the line.
    fn interp(&self, x: &V, xp: &V, fp: &V) -> Res<V> {
        let known = |v: &V, what: &str| -> Res<Vec<f64>> {
            self.row(v, what)?.iter().map(|v| match self.number(v, what)? {
                Known(v) => Ok(v),
                Scalar::At(_) => Err(type_error(format!("{what} of interp cannot depend on the point"))),
            }).collect()
        };
        let (xp, fp) = (known(xp, "xp")?, known(fp, "fp")?);
        if xp.is_empty() || xp.len() != fp.len() {
            return Err(value_error(format!("interp needs as many values as places: {} and {}", fp.len(), xp.len())));
        }
        if xp.len() > 256 {
            return Err(value_error("interp in a formula takes at most 256 places"));
        }
        if xp.windows(2).any(|w| !(w[0] <= w[1])) {
            return Err(value_error("the places of interp have to rise"));
        }
        let b = &self.b;
        self.each(x, &|x| {
            let mut v = Known(fp[fp.len() - 1]);
            for i in (1..xp.len()).rev() {
                if xp[i - 1] == xp[i] {
                    continue;
                }
                let slope = (fp[i] - fp[i - 1]) / (xp[i] - xp[i - 1]);
                let line = b.add(b.mul(slope, b.sub(x, xp[i - 1])), fp[i - 1]);
                v = b.choose(b.two(Two::Less, x, xp[i]), line, v);
            }
            b.choose(b.two(Two::Less, x, xp[0]), fp[0], v)
        })
    }

    /// The part of a list at a place that depends on the point (cut down to a whole number, kept inside the list).
    fn pick(&self, r: &[V], i: Scalar) -> Res<V> {
        let Some((last, before)) = r.split_last() else { return fail("IndexError", "a place in an empty list") };
        if r.len() > 256 {
            return Err(value_error("a list of more than 256 parts read by a place that depends on the point"));
        }
        let n = r.len() as f64;
        let i = self.b.choose(self.b.two(Two::Less, i, 0.0), self.b.add(i, n), i);
        let mut v = last.clone();
        for (k, part) in before.iter().enumerate().rev() {
            v = self.choose(self.b.two(Two::Less, i, k as f64 + 1.0), part, &v);
        }
        if matches!(v, V::Torn) { Err(type_error("the parts of this list are of different makes")) } else { Ok(v) }
    }

    fn slice(&self, fr: &Frame, st: &mut State, of: &V, s: &[Option<Expr>; 3]) -> Res<V> {
        let r = self.row(of, "[ : ]")?;
        let mut at = [None; 3];
        for (at, e) in at.iter_mut().zip(s) {
            if let Some(e) = e {
                let v = self.eval(fr, st, e)?;
                *at = if matches!(v, V::Other(Value::None)) { None } else { Some(self.whole(&v, "a place in a list")?) };
            }
        }
        let (n, by) = (r.len() as i64, at[2].unwrap_or(1));
        if by == 0 {
            return Err(value_error("a slice by 0"));
        }
        // a step back runs from the last to before the first
        let (lo, hi) = if by > 0 { (0, n) } else { (-1, n - 1) };
        let end = |v: Option<i64>, none: i64| v.map_or(none, |v| (if v < 0 { v + n } else { v }).clamp(lo, hi));
        let (from, to) = (end(at[0], if by > 0 { 0 } else { n - 1 }), end(at[1], if by > 0 { n } else { -1 }));
        Ok(V::Row(steps(from, to, by).map(|i| r[i as usize].clone()).collect(), matches!(of, V::Row(_, true))))
    }

    fn comp(&self, fr: &Frame, st: &mut State, c: &Comp, loops: &[Loop], out: &mut Vec<V>) -> Res<()> {
        let Some((l, inner)) = loops.split_first() else {
            if c.key.is_some() {
                return Err(type_error("a formula makes no sets or dicts"));
            }
            out.push(self.eval(fr, st, &c.value)?);
            return self.step();
        };
        let over = self.eval(fr, st, &l.over)?;
        'items: for v in self.row(&over, "for")?.clone().iter() {
            self.assign(fr, st, &l.target, v.clone())?;
            for test in &l.tests {
                let t = self.eval(fr, st, test)?;
                match self.truth(&t)? {
                    Known(t) if t == 0.0 => continue 'items,
                    Known(_) => {}
                    Scalar::At(_) => {
                        let e = value_error("how many parts a list has cannot depend on the point")
                            .hint("give the parts that do not count the value 0 instead: x if test else 0");
                        return self.placed(fr, test.at, Err(e));
                    }
                }
            }
            self.comp(fr, st, c, inner, out)?;
        }
        Ok(())
    }
}

/// `...` in an index: all the axes not named.
fn is_rest(e: &Expr) -> bool {
    matches!(&e.kind, Kind::Const(Value::Native(n)) if n.name == "...")
}
fn no_change() -> Box<Error> {
    value_error("a formula does not change a list in place").hint("make a new one: [... for i in ...], or a + [b]")
}
