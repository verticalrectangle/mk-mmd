//! The functions of the language itself: Python's own, `math`'s, and the list of all of them with numpy's ([`super::np`]).

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;

use super::ast::Bin;
use super::dict::Dict;
use super::error::{Res, fail, type_error, value_error};
use super::host::{Call, Host};
use super::ops;
use super::value::Value;
use super::vm::Vm;

/// A function of the language.
pub struct Native {
    /// Its full name: `np.sin`, `math.sin`, `abs`.
    pub name: &'static str,
    pub(super) run: fn(&mut Vm, &mut dyn Host, &Call) -> Res<Value>,
    /// What it does to one float, for those that do nothing else.
    pub(super) one: Option<fn(f64) -> f64>,
}
impl Native {
    /// Its name without `np.` or `math.`: the same function is the same word from everywhere.
    pub fn short(&self) -> &'static str {
        self.name.rsplit('.').next().unwrap_or(self.name)
    }
    pub(super) const fn new(name: &'static str, run: fn(&mut Vm, &mut dyn Host, &Call) -> Res<Value>) -> Native {
        Native { name, run, one: None }
    }
}
impl std::fmt::Debug for Native {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

/// `...` in an index.
pub static REST: Native = Native::new("...", |_, _, _| fail("TypeError", "... stands in an index only"));

macro_rules! natives { ($($name:literal => $f:expr),* $(,)?) => { &[$(Native::new($name, $f)),*] } }
pub(super) use natives;

static CORE: &[Native] = natives! {
    "len" => |vm, host, c| { c.only(&["of"])?; vm.length(host, c.need(0, "of")?).map(Value::from) },
    "range" => |_, _, c| range(c),
    "float" => |_, _, c| float(c),
    "int" => |_, _, c| int(c),
    "bool" => |vm, host, c| c.get(0, "x").map_or(Ok(false), |v| vm.truthy(host, v)).map(Value::Bool),
    "str" => |vm, host, c| c.get(0, "x").map_or_else(|| Ok("".into()), |v| vm.text(host, v, false)),
    "repr" => |vm, host, c| vm.text(host, c.need(0, "x")?, true),
    "list" => |vm, host, c| Ok(c.get(0, "x").map_or(Ok(Vec::new()), |v| vm.items(host, v))?.into()),
    "tuple" => |vm, host, c| match c.get(0, "x") { Some(v @ Value::Tuple(_)) => Ok(v.clone()), Some(v) => vm.items(host, v).map(Value::tuple), None => Ok(Value::tuple(vec![])) },
    "set" => |vm, host, c| ops::set_of(c.get(0, "x").map_or(Ok(Vec::new()), |v| vm.items(host, v))?),
    "frozenset" => |vm, host, c| ops::set_of(c.get(0, "x").map_or(Ok(Vec::new()), |v| vm.items(host, v))?),
    "dict" => |vm, host, c| dict(vm, host, c),
    "dict.fromkeys" => |vm, host, c| {
        let v = c.get(1, "value").cloned().unwrap_or(Value::None);
        let mut d = Dict::default();
        vm.items(host, c.need(0, "iterable")?)?.into_iter().try_for_each(|k| d.set(k, v.clone()))?;
        Ok(d.into())
    },
    "abs" => |vm, host, c| match c.need(0, "x")? {
        Value::Int(v) => v.checked_abs().map(Value::Int).ok_or_else(|| value_error("too large")),
        Value::Array(_) => super::np::call("np.abs", vm, host, c),
        Value::Record(r) if let Some(f) = r.get().named("__abs__").cloned() => vm.call(host, &f, &[]),
        v => v.need_number("x").map(|v| Value::Float(v.abs())),
    },
    "min" => |vm, host, c| extreme(vm, host, c, false),
    "max" => |vm, host, c| extreme(vm, host, c, true),
    "sum" => |vm, host, c| {
        let mut out = c.get(1, "start").cloned().unwrap_or(Value::Int(0));
        // Python adds floats with what each sum lost carried beside it
        let mut lost = 0.0;
        for v in vm.items(host, c.need(0, "of")?)? {
            out = match (&out, &v) {
                (Value::Float(a), Value::Float(x)) => {
                    let t = a + x;
                    lost += if a.abs() >= x.abs() { (a - t) + x } else { (x - t) + a };
                    t.into()
                }
                (Value::Float(_), Value::Int(_) | Value::Bool(_)) => vm.binary(host, Bin::Add, &out, &v)?,
                (Value::Float(a), _) if lost != 0.0 => vm.binary(host, Bin::Add, &(a + std::mem::take(&mut lost)).into(), &v)?,
                (Value::Int(_), Value::Float(x)) => (out.number().expect("a number") + x).into(),
                _ => vm.binary(host, Bin::Add, &out, &v)?,
            };
        }
        Ok(match out {
            Value::Float(a) if lost != 0.0 && lost.is_finite() => (a + lost).into(),
            out => out,
        })
    },
    "round" => |_, _, c| ops::round(c.need(0, "x")?, c.get(1, "ndigits").filter(|v| !v.is_none()).map(|v| v.need_whole("ndigits")).transpose()?),
    "any" => |vm, host, c| { for v in vm.items(host, c.need(0, "of")?)? { if vm.truthy(host, &v)? { return Ok(true.into()); } } Ok(false.into()) },
    "all" => |vm, host, c| { for v in vm.items(host, c.need(0, "of")?)? { if !vm.truthy(host, &v)? { return Ok(false.into()); } } Ok(true.into()) },
    "sorted" => |vm, host, c| { let mut v = vm.items(host, c.need(0, "of")?)?; sort(vm, host, &mut v, c)?; Ok(v.into()) },
    "reversed" => |vm, host, c| { let mut v = vm.items(host, c.need(0, "of")?)?; v.reverse(); Ok(Value::iter_of(v)) },
    "enumerate" => |vm, host, c| {
        let from = c.get(1, "start").map_or(Ok(0), |v| v.need_whole("start"))?;
        Ok(Value::iter_of(vm.items(host, c.need(0, "of")?)?.into_iter().enumerate().map(|(i, v)| Value::tuple(vec![Value::Int(from + i as i64), v])).collect()))
    },
    "zip" => |vm, host, c| {
        let strict = c.named.iter().find(|n| &*n.0 == "strict").map_or(Ok(false), |n| n.1.truthy())?;
        let all = c.args.iter().map(|v| vm.items(host, v)).collect::<Res<Vec<_>>>()?;
        let n = all.iter().map(Vec::len).min().unwrap_or(0);
        if strict && all.iter().any(|v| v.len() != n) {
            return Err(value_error(format!("zip of unequal lengths: {}", all.iter().map(|v| v.len().to_string()).collect::<Vec<_>>().join(", "))));
        }
        let mut all: Vec<_> = all.into_iter().map(Vec::into_iter).collect();
        Ok(Value::iter_of((0..n).map(|_| Value::tuple(all.iter_mut().map(|v| v.next().expect("long enough")).collect())).collect()))
    },
    "map" => |vm, host, c| {
        let f = c.need(0, "function")?;
        let all = c.args[1..].iter().map(|v| vm.items(host, v)).collect::<Res<Vec<_>>>()?;
        let n = all.iter().map(Vec::len).min().unwrap_or(0);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let args: Vec<Value> = all.iter().map(|v| v[i].clone()).collect();
            out.push(vm.call(host, f, &args)?);
        }
        Ok(Value::iter_of(out))
    },
    "filter" => |vm, host, c| {
        let f = c.need(0, "function")?;
        let mut out = Vec::new();
        for v in vm.items(host, c.need(1, "of")?)? {
            if (if f.is_none() { v.clone() } else { vm.call(host, f, std::slice::from_ref(&v))? }).truthy()? {
                out.push(v);
            }
        }
        Ok(Value::iter_of(out))
    },
    "iter" => |vm, host, c| match c.need(0, "of")? { v @ Value::Iter(_) => Ok(v.clone()), v => vm.items(host, v).map(Value::iter_of) },
    "next" => |_, _, c| match c.need(0, "of")? {
        Value::Iter(i) => i.borrow_mut().next().or_else(|| c.get(1, "default").cloned()).ok_or_else(|| super::error::error("StopIteration", "nothing is left")),
        v => Err(type_error(format!("next() reads what iter() gives, not a {}", v.type_name()))),
    },
    "isinstance" => |_, _, c| { let (v, t) = (c.need(0, "value")?, c.need(1, "type")?); is_a(v, t).map(Value::Bool) },
    "callable" => |_, _, c| Ok(matches!(c.need(0, "x")?, Value::Func(_) | Value::Native(_) | Value::Bound(_) | Value::Class(_) | Value::Method(_)).into()),
    "divmod" => |_, _, c| { let (a, b) = (c.need(0, "a")?, c.need(1, "b")?); Ok(Value::tuple(vec![ops::binary(Bin::Floor, a, b)?, ops::binary(Bin::Mod, a, b)?])) },
    "np.divmod" => |_, _, c| { let (a, b) = (c.need(0, "a")?, c.need(1, "b")?); Ok(Value::tuple(vec![ops::binary(Bin::Floor, a, b)?, ops::binary(Bin::Mod, a, b)?])) },
    "pow" => |_, _, c| ops::binary(Bin::Pow, c.need(0, "a")?, c.need(1, "b")?),
    "ord" => |_, _, c| { let s = c.need(0, "c")?.need_str("c")?; s.chars().next().filter(|_| s.chars().count() == 1).map(|c| Value::Int(c as i64)).ok_or_else(|| type_error("one letter is wanted")) },
    "chr" => |_, _, c| u32::try_from(c.need(0, "i")?.need_whole("i")?).ok().and_then(char::from_u32).map(|c| c.to_string().into()).ok_or_else(|| value_error("no letter has this number")),
    "slice" => |_, _, c| { let (a, b, s) = match c.args { [b] => (Value::None, b.clone(), Value::None), [a, b] => (a.clone(), b.clone(), Value::None), [a, b, s] => (a.clone(), b.clone(), s.clone()), _ => return Err(type_error("slice(stop) or slice(start, stop, step)")) }; Ok(Value::Slice(Rc::new([a, b, s]))) },
    "print" => |vm, _, c| { vm.print(c.args.iter().map(Value::text).collect::<Vec<_>>().join(" ")); Ok(Value::None) },
    "hasattr" => |vm, host, c| { let (v, n) = (c.need(0, "of")?, c.need(1, "name")?.need_str("name")?); if n == "dtype" && matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_)) { return Ok(false.into()); } if let ("__len__" | "__iter__" | "__getitem__", false) = (n, matches!(v, Value::Record(_) | Value::Class(_))) { return Ok(match v { Value::Array(a) => a.rank() > 0, Value::Iter(_) => n == "__iter__", Value::Host(_) => vm.items(host, v).is_ok(), v => v.length().is_ok() }.into()); } Ok(vm.attribute(host, v, n).is_ok().into()) },
    "setattr" => |vm, host, c| { c.only(&["of", "name", "value"])?; vm.set_attribute(host, c.need(0, "of")?, c.need(1, "name")?.need_str("name")?, c.need(2, "value")?.clone()).map(|()| Value::None) },
    "getattr" => |vm, host, c| { let (v, n) = (c.need(0, "of")?, c.need(1, "name")?.need_str("name")?); let r = vm.attribute(host, v, n); match (r, c.args.get(2)) { (Err(_), Some(d)) => Ok(d.clone()), (r, _) => r } },
    "param" => |vm, _, c| vm.param(c),
    "math.floor" => |_, _, c| match c.need(0, "x")? { v @ Value::Int(_) => Ok(v.clone()), v => ops::int_of(v.need_number("x")?.floor()) },
    "math.ceil" => |_, _, c| match c.need(0, "x")? { v @ Value::Int(_) => Ok(v.clone()), v => ops::int_of(v.need_number("x")?.ceil()) },
    "math.trunc" => |_, _, c| ops::int_of(c.need(0, "x")?.need_number("x")?.trunc()),
    "math.sqrt" => |_, _, c| { let x = c.need(0, "x")?.need_number("x")?; if x < 0.0 { fail("ValueError", format!("{x} has no square root")) } else { Ok(x.sqrt().into()) } },
    "math.log" => |_, _, c| {
        let x = c.need(0, "x")?.need_number("x")?;
        if x <= 0.0 { return fail("ValueError", format!("{x} has no logarithm")); }
        Ok(match c.get(1, "base") { None => x.ln(), Some(b) => x.ln() / b.need_number("base")?.ln() }.into())
    },
    "math.asin" => |_, _, c| { let x = c.need(0, "x")?.need_number("x")?; if x.abs() > 1.0 { fail("ValueError", format!("no angle has the sine {x}")) } else { Ok(x.asin().into()) } },
    "math.acos" => |_, _, c| { let x = c.need(0, "x")?.need_number("x")?; if x.abs() > 1.0 { fail("ValueError", format!("no angle has the cosine {x}")) } else { Ok(x.acos().into()) } },
    "math.atan2" => |_, _, c| two(c, f64::atan2),
    "math.copysign" => |_, _, c| two(c, f64::copysign),
    "math.fmod" => |_, _, c| two(c, |a, b| a % b),
    "math.pow" => |_, _, c| two(c, f64::powf),
    "math.hypot" => |_, _, c| Ok(match c.args { [a, b] => a.need_number("x")?.hypot(b.need_number("y")?), v => v.iter().map(|v| v.need_number("x")).collect::<Res<Vec<_>>>()?.iter().map(|v| v * v).sum::<f64>().sqrt() }.into()),
    "math.dist" => |_, _, c| {
        let (a, b) = (c.need(0, "p")?.numbers("p")?, c.need(1, "q")?.numbers("q")?);
        if a.len() != b.len() { return Err(value_error("two points of one kind are wanted")); }
        if let ([a, b], [x, y]) = (&a[..], &b[..]) { return Ok((a - x).hypot(b - y).into()); }
        Ok(a.iter().zip(&b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt().into())
    },
    "math.isfinite" => |_, _, c| Ok(c.need(0, "x")?.need_number("x")?.is_finite().into()),
    "math.isinf" => |_, _, c| Ok(c.need(0, "x")?.need_number("x")?.is_infinite().into()),
    "math.isnan" => |_, _, c| Ok(c.need(0, "x")?.need_number("x")?.is_nan().into()),
    "math.isclose" => |_, _, c| {
        let (a, b) = (c.need(0, "a")?.need_number("a")?, c.need(1, "b")?.need_number("b")?);
        Ok((a == b || (a - b).abs() <= (c.number(9, "rel_tol", 1e-9)? * a.abs().max(b.abs())).max(c.number(9, "abs_tol", 0.0)?)).into())
    },
    "math.gcd" => |_, _, c| c.args.iter().try_fold(0i64, |a, b| Ok(gcd(a, b.need_whole("x")?))).map(Value::Int),
    "math.prod" => |vm, host, c| vm.items(host, c.need(0, "of")?)?.iter().try_fold(Value::Int(1), |a, b| ops::binary(Bin::Mul, &a, b)),
    "math.factorial" => |_, _, c| (1..=c.need(0, "n")?.need_whole("n")?).try_fold(Value::Int(1), |a, b| ops::binary(Bin::Mul, &a, &Value::Int(b))),
};

macro_rules! ones { ($($name:literal => $f:expr),* $(,)?) => { &[$(Native {
    name: $name, run: |_, _, c| { c.only(&["x"])?; let f: fn(f64) -> f64 = $f; Ok(f(c.need(0, "x")?.need_number("x")?).into()) }, one: Some($f),
}),*] } }
static ONES: &[Native] = ones! {
    "math.sin" => f64::sin, "math.cos" => f64::cos, "math.tan" => f64::tan, "math.atan" => f64::atan, "math.sinh" => f64::sinh, "math.cosh" => f64::cosh,
    "math.tanh" => f64::tanh, "math.exp" => f64::exp, "math.radians" => |x| x * (std::f64::consts::PI / 180.0), "math.degrees" => |x| x * (180.0 / std::f64::consts::PI),
    "math.fabs" => f64::abs, "math.log2" => f64::log2, "math.log10" => f64::log10, "math.expm1" => f64::exp_m1, "math.log1p" => f64::ln_1p,
};

static CONSTANTS: [(&str, f64); 12] = [
    ("math.pi", std::f64::consts::PI), ("math.tau", std::f64::consts::TAU), ("math.e", std::f64::consts::E), ("math.inf", f64::INFINITY),
    ("math.nan", f64::NAN), ("np.pi", std::f64::consts::PI), ("np.e", std::f64::consts::E), ("np.inf", f64::INFINITY), ("np.nan", f64::NAN),
    ("np.Inf", f64::INFINITY), ("np.NaN", f64::NAN), ("np.euler_gamma", 0.577_215_664_901_532_9),
];

static ALL: LazyLock<HashMap<&str, &Native>> = LazyLock::new(|| CORE.iter().chain(ONES).chain(super::np::ALL.iter().copied()).chain(super::np::ONES).chain(super::more::ALL).chain(super::classes::ALL).chain(super::lanes::ALL).map(|n| (n.name, n)).collect());

/// A name of the language: a function or a number.
pub fn named(name: &str) -> Option<Value> {
    if name == "np.newaxis" {
        return Some(Value::None);
    }
    if let Some(n) = ALL.get(name) {
        return Some(Value::Native(n));
    }
    CONSTANTS.iter().find(|c| c.0 == name).map(|c| Value::Float(c.1))
}
pub fn names() -> impl Iterator<Item = &'static str> {
    ALL.keys().copied().chain(CONSTANTS.iter().map(|c| c.0))
}
/// `np.linalg`, `np.random`: functions are under it.
/// What an `import` of the language's own gives: its name here.
pub fn root(module: &str) -> Option<&'static str> {
    const ROOTS: [&str; 11] = ["functools", "np", "math", "random", "itertools", "colorsys", "zlib", "copy", "dataclasses", "collections", "types"];
    let module = if module == "numpy" { "np" } else { module };
    ROOTS.into_iter().find(|r| *r == module)
}
pub fn is_group(name: &str) -> bool {
    names().any(|n| n.strip_prefix(name).is_some_and(|r| r.starts_with('.')))
}

pub fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}
fn two(c: &Call, f: fn(f64, f64) -> f64) -> Res<Value> {
    Ok(f(c.need(0, "a")?.need_number("a")?, c.need(1, "b")?.need_number("b")?).into())
}

fn range(c: &Call) -> Res<Value> {
    let w = |i: usize| c.args[i].need_whole("a part of a range");
    let r = match c.args.len() {
        1 => [0, w(0)?, 1],
        2 => [w(0)?, w(1)?, 1],
        3 => [w(0)?, w(1)?, w(2)?],
        n => return Err(type_error(format!("range takes 1 to 3 whole numbers, not {n}"))),
    };
    if r[2] == 0 { fail("ValueError", "a range's step is not 0") } else { Ok(Value::Range(Rc::new(r))) }
}
fn float(c: &Call) -> Res<Value> {
    match c.get(0, "x") {
        None => Ok(0.0.into()),
        Some(Value::Str(s)) => match s.trim().replace('_', "").to_lowercase().trim_start_matches('+') {
            "inf" | "infinity" => Ok(f64::INFINITY.into()),
            "-inf" | "-infinity" => Ok(f64::NEG_INFINITY.into()),
            "nan" => Ok(f64::NAN.into()),
            t => t.parse().map(Value::Float).map_err(|_| value_error(format!("{} is no number", c.args[0].repr()))),
        },
        Some(v) => v.need_number("what float() takes").map(Value::Float),
    }
}
fn int(c: &Call) -> Res<Value> {
    match c.get(0, "x") {
        None => Ok(Value::Int(0)),
        Some(Value::Str(s)) => {
            let base = c.get(1, "base").map_or(Ok(10), |v| v.need_whole("base"))? as u32;
            let t = s.trim().replace('_', "");
            let t = if base == 16 { t.trim_start_matches("0x") } else { &t };
            i64::from_str_radix(t, base.clamp(2, 36)).map(Value::Int).map_err(|_| value_error(format!("{} is no whole number", c.args[0].repr())))
        }
        Some(Value::Float(v)) => ops::int_of(v.trunc()),
        Some(v) => match v.whole() {
            Some(i) => Ok(Value::Int(i)),
            None => ops::int_of(v.need_number("what int() takes")?.trunc()),
        },
    }
}
fn dict(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let mut d = match c.args.first() {
        None => Dict::default(),
        Some(v) => as_pairs(vm, host, v)?,
    };
    c.named.iter().try_for_each(|(k, v)| d.set((&**k).into(), v.clone()))?;
    Ok(d.into())
}
/// A dict of a dict or of pairs.
pub fn as_pairs(vm: &mut Vm, host: &mut dyn Host, v: &Value) -> Res<Dict> {
    if let Value::Dict(d) = v {
        return Ok(d.get().copy());
    }
    let mut d = Dict::default();
    for p in vm.items(host, v)? {
        let p = p.items()?;
        let [k, v] = &p[..] else { return Err(type_error("a dict is made of pairs")) };
        d.set(k.clone(), v.clone())?;
    }
    Ok(d)
}

fn extreme(vm: &mut Vm, host: &mut dyn Host, c: &Call, most: bool) -> Res<Value> {
    // the common case: a few plain numbers
    if c.named.is_empty() && c.args.len() > 1 {
        let mut best = &c.args[0];
        for v in &c.args[1..] {
            let o = ops::order(v, best)?;
            if if most { o.is_some_and(|o| o.is_gt()) } else { o.is_some_and(|o| o.is_lt()) } {
                best = v;
            }
        }
        return Ok(best.clone());
    }
    let named = |n: &str| c.named.iter().find(|x| &*x.0 == n).map(|x| &x.1);
    let items = if c.args.len() == 1 { vm.items(host, &c.args[0])? } else { c.args.to_vec() };
    let key = named("key").filter(|k| !k.is_none());
    let mut best: Option<(Value, Value)> = None;
    for v in items {
        let k = key.map_or(Ok(v.clone()), |f| vm.call(host, f, std::slice::from_ref(&v)))?;
        let better = match &best {
            None => true,
            Some(b) => ops::order(&k, &b.0)?.is_some_and(|o| if most { o.is_gt() } else { o.is_lt() }),
        };
        if better {
            best = Some((k, v));
        }
    }
    best.map(|b| b.1).or_else(|| named("default").cloned()).ok_or_else(|| value_error("the least or greatest of nothing: give default="))
}

/// Sorts by `key` and `reverse`; equal ones keep their order.
pub fn sort(vm: &mut Vm, host: &mut dyn Host, v: &mut Vec<Value>, c: &Call) -> Res<()> {
    let named = |n: &str| c.named.iter().find(|x| &*x.0 == n).map(|x| &x.1);
    let reverse = named("reverse").map_or(Ok(false), Value::truthy)?;
    let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(v.len());
    for x in v.drain(..) {
        let k = match named("key").filter(|k| !k.is_none()) {
            Some(f) => vm.call(host, f, std::slice::from_ref(&x))?,
            None => x.clone(),
        };
        keyed.push((k, x));
    }
    let mut bad = None;
    keyed.sort_by(|a, b| {
        let (a, b) = if reverse { (b, a) } else { (a, b) };
        ops::order(&a.0, &b.0).unwrap_or_else(|e| {
            bad.get_or_insert(e);
            None
        }).unwrap_or(std::cmp::Ordering::Equal)
    });
    v.extend(keyed.into_iter().map(|x| x.1));
    bad.map_or(Ok(()), Err)
}

/// `isinstance(v, t)`; `t` is `float`, `np.ndarray`... or a tuple of them.
fn is_a(v: &Value, t: &Value) -> Res<bool> {
    Ok(match t {
        Value::Tuple(t) => {
            for t in t.iter() {
                if is_a(v, t)? {
                    return Ok(true);
                }
            }
            false
        }
        Value::Class(c) => super::classes::class_of(v).is_some_and(|k| k.stands_on(c)),
        Value::Native(n) => match (n.name, v) {
            ("bool" | "np.bool_", Value::Bool(_)) => true,
            ("int", Value::Int(_) | Value::Bool(_)) | ("np.integer" | "np.int64", Value::Int(_)) => true,
            ("float" | "np.floating" | "np.float64", Value::Float(_)) => true,
            ("str", Value::Str(_)) | ("list", Value::List(_)) | ("tuple", Value::Tuple(_)) | ("dict", Value::Dict(_)) => true,
            ("set" | "frozenset", Value::Set(_)) | ("range", Value::Range(_)) | ("slice", Value::Slice(_)) | ("np.ndarray", Value::Array(_)) => true,
            ("bool" | "int" | "float" | "str" | "list" | "tuple" | "dict" | "set" | "frozenset" | "range" | "slice", _) => false,
            (n, _) if n.starts_with("np.") => false,
            (n, _) => return Err(type_error(format!("{n} is not a type"))),
        },
        t => return Err(type_error(format!("{} is not a type", t.said()))),
    })
}
