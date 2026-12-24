//! `value.name` and `value.name(...)` for the language's own values.

use std::rc::Rc;

use mk_base::rng::Rng;

use super::classes;
use super::array::{Array, FEW, Kind, room};
use super::ast::Bin;
use super::dict::Dict;
use super::error::{Res, error, fail, type_error, value_error};
use super::host::{Call, Host};
use super::native::{as_pairs, named, sort};
use super::np;
use super::ops;
use super::value::{Shared, Value};
use super::vm::Vm;
use super::words::Word;

/// Python's `float.hex`.
fn hex(x: f64) -> String {
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if !x.is_finite() {
        return if x.is_nan() { "nan".into() } else { format!("{sign}inf") };
    }
    let bits = x.to_bits();
    let (e, m) = ((bits >> 52 & 0x7ff) as i64, bits & ((1 << 52) - 1));
    match (e, m) {
        (0, 0) => format!("{sign}0x0.0p+0"),
        (0, _) => format!("{sign}0x0.{m:013x}p-1022"),
        _ => format!("{sign}0x1.{m:013x}p{:+}", e - 1023),
    }
}
/// Two, three or four numbers: a point or a direction, with `.x`, `.length`, `.cross(b)`.
pub fn is_vector(a: &Array) -> bool {
    a.rank() == 1 && (2..=4).contains(&a.size())
}
/// Which of a vector's numbers `.z` is.
pub fn axis(a: &Array, w: Word) -> Option<usize> {
    let i = [Word::at_x, Word::at_y, Word::at_z, Word::at_w].iter().position(|k| *k == w)?;
    (is_vector(a) && i < a.size()).then_some(i)
}
/// Its numbers as floats, and how many: only of a vector ([`is_vector`]).
fn numbers(a: &Array) -> ([f64; FEW], usize) {
    a.point().unwrap_or_else(|| {
        let v = a.to_floats();
        (std::array::from_fn(|i| v.get(i).copied().unwrap_or(0.0)), v.len())
    })
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn length(a: &Array) -> f64 {
    let (v, n) = numbers(a);
    dot(&v[..n], &v[..n]).sqrt()
}
fn vector(a: &Array, w: Word, c: &Call) -> Res<Value> {
    let (v, n) = numbers(a);
    let v = &v[..n];
    let new = |f: &dyn Fn(usize) -> f64| -> Value {
        let r: [f64; FEW] = std::array::from_fn(|i| if i < n { f(i) } else { 0.0 });
        Array::few(&r[..n], &[n]).into()
    };
    if w == Word::normalized {
        let l = dot(v, v).sqrt();
        return Ok(new(&|i| if l > 0.0 { v[i] / l } else { 0.0 }));
    }
    let b = Array::of(c.need(0, "b")?)?;
    if b.shape() != a.shape() {
        return Err(value_error(format!("{} numbers and {}", a.size(), b.size())));
    }
    let (b, _) = numbers(&b);
    let b = &b[..n];
    Ok(match w {
        Word::cross => match (v, b) {
            ([a, b, c], [x, y, z]) => Array::few(&[b * z - c * y, c * x - a * z, a * y - b * x], &[3]).into(),
            ([a, b], [x, y]) => (a * y - b * x).into(),
            _ => return Err(value_error("a cross product is of 3 numbers")),
        },
        Word::lerp => {
            let t = c.need(1, "t")?.need_number("t")?;
            new(&|i| v[i] * (1.0 - t) + b[i] * t)
        }
        _ => {
            let l = (dot(v, v) * dot(b, b)).sqrt();
            if l == 0.0 {
                return Err(value_error("a vector of no length has no angle"));
            }
            (dot(v, b) / l).clamp(-1.0, 1.0).acos().into()
        }
    })
}
/// An attribute that is no method.
pub fn attr(of: &Value, w: Word) -> Option<Value> {
    Some(match (of, w) {
        (Value::Array(a), Word::shape) => Value::tuple(a.shape().iter().map(|n| (*n).into()).collect()),
        (Value::Array(a), Word::ndim) => a.rank().into(),
        (Value::Array(a), Word::size) => a.size().into(),
        (Value::Array(a), Word::T) => np::transpose(a, None).ok()?,
        (Value::Array(a), Word::dtype) => named(match a.kind() { Kind::Float => "np.float64", Kind::Int => "np.int64", Kind::Bool => "np.bool_" })?,
        (Value::Array(a), Word::flat) => Value::iter_of(Value::from(a.reshaped(&[-1]).ok()?).items().ok()?),
        (Value::Array(a), Word::at_x | Word::at_y | Word::at_z | Word::at_w) => a.row(axis(a, w)?),
        (Value::Array(a), Word::length) if is_vector(a) => length(a).into(),
        (Value::Array(_), Word::real) => of.clone(),
        (Value::Int(_) | Value::Float(_), Word::real) => of.clone(),
        // numpy's numbers and its arrays without dimensions are plain numbers here
        (Value::Int(_) | Value::Float(_) | Value::Bool(_), Word::shape) => Value::tuple(vec![]),
        (Value::Int(_) | Value::Float(_) | Value::Bool(_), Word::ndim) => Value::Int(0),
        (Value::Int(_) | Value::Float(_) | Value::Bool(_), Word::size) => Value::Int(1),
        (Value::Float(_), Word::dtype) => named("np.float64")?,
        (Value::Int(_), Word::dtype) => named("np.int64")?,
        (Value::Bool(_), Word::dtype) => named("np.bool_")?,
        (Value::Slice(s), Word::start) => s[0].clone(),
        (Value::Slice(s), Word::stop) => s[1].clone(),
        (Value::Slice(s), Word::step) => s[2].clone(),
        (Value::Range(r), Word::start) => r[0].into(),
        (Value::Range(r), Word::stop) => r[1].into(),
        (Value::Range(r), Word::step) => r[2].into(),
        (Value::Native(n), Word::name) => n.short().into(),
        _ => return None,
    })
}

/// The methods a value has, for the nearest right name.
pub fn known(of: &Value) -> &'static [&'static str] {
    match of {
        Value::List(_) => &["append", "extend", "insert", "pop", "remove", "index", "count", "sort", "reverse", "clear", "copy"],
        Value::Tuple(_) => &["index", "count"],
        Value::Dict(_) => &["get", "keys", "values", "items", "update", "setdefault", "pop", "popitem", "clear", "copy"],
        Value::Set(_) => &[
            "add", "discard", "remove", "union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset", "isdisjoint", "update",
            "pop", "clear", "copy",
        ],
        Value::Str(_) => &[
            "join", "split", "rsplit", "splitlines", "strip", "lstrip", "rstrip", "lower", "upper", "title", "capitalize", "startswith", "endswith",
            "replace", "find", "rfind", "index", "count", "partition", "rpartition", "isdigit", "isalpha", "isalnum", "isidentifier", "isspace", "isupper",
            "islower", "ljust", "rjust", "center", "zfill", "removeprefix", "removesuffix",
        ],
        Value::Array(_) => &[
            "shape", "ndim", "size", "dtype", "T", "reshape", "ravel", "flatten", "astype", "tolist", "item", "copy", "sum", "mean", "std", "var", "min",
            "max", "argmin", "argmax", "argsort", "sort", "any", "all", "cumsum", "cumprod", "prod", "ptp", "dot", "transpose", "swapaxes", "squeeze",
            "clip", "round", "repeat", "take", "x", "y", "z", "w", "length", "normalized", "cross", "lerp", "angle", "fill", "nonzero", "searchsorted", "diagonal", "trace",
        ],
        Value::Rng(_) => &[
            "random", "uniform", "normal", "standard_normal", "integers", "choice", "permutation", "shuffle", "exponential", "standard_exponential",
            "lognormal", "poisson", "power",
        ],
        Value::Old(_) => super::more::OLD,
        Value::Float(_) => &["is_integer", "hex"],
        _ => &[],
    }
}

pub fn missing(of: &Value, name: &str) -> Box<super::error::Error> {
    error("AttributeError", format!("a {} has no {name}", of.type_name())).nearest(name, known(of).iter().copied())
}

pub fn call(vm: &mut Vm, host: &mut dyn Host, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    match of {
        Value::List(v) => list(vm, host, v, of, w, name, c),
        Value::Dict(d) => dict(vm, host, d, of, w, name, c),
        Value::Str(s) => text(vm, host, s, of, w, name, c),
        Value::Array(a) => array(a, of, w, name, c),
        Value::Rng(r) => random(r, of, w, name, c),
        Value::Old(r) => super::more::draw(r, of, name, c),
        Value::Set(s) => set(vm, host, s, of, w, name, c),
        Value::Tuple(v) => match w {
            Word::index => place(v, c.need(0, "value")?),
            Word::count => Ok(v.iter().filter(|x| c.args.first().is_some_and(|y| x.equals(y))).count().into()),
            _ => Err(missing(of, name)),
        },
        Value::Float(x) if name == "hex" => Ok(hex(*x).into()),
        Value::Float(x) if w == Word::is_integer => Ok((x.fract() == 0.0).into()),
        Value::Int(v) if name == "bit_length" => Ok(Value::Int((64 - v.unsigned_abs().leading_zeros()) as i64)),
        Value::Int(_) | Value::Float(_) => {
            // numpy's numbers are plain ones here: what their methods give is theirs
            match w {
                Word::item | Word::copy | Word::tolist | Word::sum | Word::max | Word::min | Word::mean | Word::conj => Ok(of.clone()),
                Word::is_integer => Ok(true.into()),
                Word::astype | Word::round | Word::clip | Word::any | Word::all | Word::reshape | Word::ravel => array(&*Array::of(of)?, of, w, name, c),
                _ => Err(missing(of, name)),
            }
        }
        Value::Bool(b) if matches!(w, Word::any | Word::all | Word::item | Word::sum | Word::astype) => {
            if w == Word::sum { Ok(Value::Int(*b as i64)) } else if w == Word::astype { array(&*Array::of(of)?, of, w, name, c) } else { Ok(of.clone()) }
        }
        _ => Err(missing(of, name)),
    }
}

fn place(v: &[Value], x: &Value) -> Res<Value> {
    v.iter().position(|y| y.equals(x)).map(Value::from).ok_or_else(|| value_error(format!("{} is not in it", x.repr())))
}

fn list(vm: &mut Vm, host: &mut dyn Host, v: &Rc<Shared<Vec<Value>>>, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    match w {
        Word::append => {
            let x = c.need(0, "value")?.clone();
            v.change().push(x);
        }
        Word::extend => {
            let more = vm.items(host, c.need(0, "values")?)?;
            v.change().extend(more);
        }
        Word::insert => {
            let i = c.need(0, "index")?.need_whole("index")?;
            let x = c.need(1, "value")?.clone();
            let mut v = v.change();
            let n = v.len() as i64;
            v.insert((if i < 0 { i + n } else { i }).clamp(0, n) as usize, x);
        }
        Word::pop => {
            let i = c.get(0, "index").map_or(Ok(-1), |i| i.need_whole("index"))?;
            let mut v = v.change();
            let n = v.len() as i64;
            let k = if i < 0 { i + n } else { i };
            if !(0..n).contains(&k) {
                return fail("IndexError", format!("pop({i}) from a list of {n}"));
            }
            return Ok(v.remove(k as usize));
        }
        Word::remove => {
            let i = place(&v.get(), c.need(0, "value")?)?.whole().expect("a place") as usize;
            v.change().remove(i);
        }
        Word::index => return place(&v.get(), c.need(0, "value")?),
        Word::count => {
            let x = c.need(0, "value")?;
            return Ok(v.get().iter().filter(|y| y.equals(x)).count().into());
        }
        Word::sort => {
            let mut all = std::mem::take(&mut *v.change());
            let done = sort(vm, host, &mut all, c);
            *v.change() = all;
            done?;
        }
        Word::reverse => v.change().reverse(),
        Word::clear => v.change().clear(),
        Word::copy => return Ok(v.get().clone().into()),
        _ => return Err(missing(of, name)),
    }
    Ok(Value::None)
}

fn dict(vm: &mut Vm, host: &mut dyn Host, d: &Rc<Shared<Dict>>, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    let default = |i: usize| c.get(i, "default").cloned();
    Ok(match w {
        Word::get => d.get().get(c.need(0, "key")?).cloned().or_else(|| default(1)).unwrap_or(Value::None),
        Word::keys => ops::sets(Bin::Or, d.get().read_all(), &Dict::default()),
        Word::values => d.get().read_all().values().cloned().collect::<Vec<_>>().into(),
        Word::items => d.get().read_all().iter().map(|(k, v)| Value::tuple(vec![k.clone(), v.clone()])).collect::<Vec<_>>().into(),
        Word::update if classes::counts(&d.get()) => {
            classes::count(vm, host, d, c, 1)?;
            Value::None
        }
        Word::update => {
            let more = c.args.first().map(|v| as_pairs(vm, host, v)).transpose()?;
            let mut d = d.change();
            if let Some(m) = more {
                m.iter().try_for_each(|(k, v)| d.set(k.clone(), v.clone()))?;
            }
            c.named.iter().try_for_each(|(k, v)| d.set((&**k).into(), v.clone()))?;
            Value::None
        }
        Word::most_common | Word::elements | Word::subtract if !classes::counts(&d.get()) => return Err(missing(of, name)),
        // the most first; of the same number in the order they came
        Word::most_common => {
            let mut all: Vec<(Value, Value)> = d.get().read_all().iter().cloned().collect();
            let of = |v: &Value| v.number().unwrap_or(0.0);
            all.sort_by(|a, b| of(&b.1).total_cmp(&of(&a.1)));
            if let Some(n) = c.get(0, "n").filter(|n| !n.is_none()) {
                all.truncate(n.need_whole("n")?.max(0) as usize);
            }
            all.into_iter().map(|(k, v)| Value::tuple(vec![k, v])).collect::<Vec<_>>().into()
        }
        Word::elements => Value::iter_of(d.get().read_all().iter().flat_map(|(k, v)| std::iter::repeat_n(k.clone(), v.whole().unwrap_or(0).max(0) as usize)).collect()),
        Word::subtract => {
            classes::count(vm, host, d, c, -1)?;
            Value::None
        }
        Word::setdefault => {
            let k = c.need(0, "key")?;
            if let Some(v) = d.get().get(k) {
                return Ok(v.clone());
            }
            let v = default(1).unwrap_or(Value::None);
            d.change().set(k.clone(), v.clone())?;
            v
        }
        Word::pop => {
            let k = c.need(0, "key")?;
            let got = d.change().take(k);
            got.or_else(|| default(1)).ok_or_else(|| error("KeyError", format!("{} is not among the keys", k.repr())))?
        }
        Word::popitem => {
            let (k, v) = d.change().take_last().ok_or_else(|| error("KeyError", "the dict is empty"))?;
            Value::tuple(vec![k, v])
        }
        Word::clear => {
            d.change().clear();
            Value::None
        }
        Word::copy => d.get().copy().into(),
        _ => return Err(missing(of, name)),
    })
}

fn set(vm: &mut Vm, host: &mut dyn Host, s: &Rc<Shared<Dict>>, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    let mut other = || -> Res<Value> { ops::set_of(vm.items(host, c.need(0, "other")?)?) };
    let with = |o: &Value| if let Value::Set(o) = o { o.clone() } else { unreachable!("set_of makes sets") };
    Ok(match w {
        Word::add => {
            let v = c.need(0, "value")?.clone();
            s.change().set(v, Value::None)?;
            Value::None
        }
        Word::discard | Word::remove => {
            let v = c.need(0, "value")?;
            if s.change().take(v).is_none() && w == Word::remove {
                return fail("KeyError", format!("{} is not in the set", v.repr()));
            }
            Value::None
        }
        Word::union => ops::sets(Bin::Or, &s.get(), &with(&other()?).get()),
        Word::intersection => ops::sets(Bin::And, &s.get(), &with(&other()?).get()),
        Word::difference => ops::sets(Bin::Sub, &s.get(), &with(&other()?).get()),
        Word::symmetric_difference => ops::sets(Bin::Xor, &s.get(), &with(&other()?).get()),
        Word::issubset => with(&other()?).get().keys().filter(|k| s.get().has(k)).count().eq(&s.get().len()).into(),
        Word::issuperset => with(&other()?).get().keys().all(|k| s.get().has(k)).into(),
        Word::isdisjoint => (!with(&other()?).get().keys().any(|k| s.get().has(k))).into(),
        Word::update => {
            let o = with(&other()?);
            let all: Vec<Value> = o.get().keys().cloned().collect();
            let mut s = s.change();
            all.into_iter().try_for_each(|k| s.set(k, Value::None))?;
            Value::None
        }
        Word::pop => s.change().take_last().map(|e| e.0).ok_or_else(|| error("KeyError", "the set is empty"))?,
        Word::clear => {
            s.change().clear();
            Value::None
        }
        Word::copy => ops::sets(Bin::Or, &s.get(), &Dict::default()),
        _ => return Err(missing(of, name)),
    })
}

fn text(vm: &mut Vm, host: &mut dyn Host, s: &str, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    let word = |i: usize, name: &str| c.need(i, name)?.need_str(name);
    let list = |v: Vec<&str>| -> Value { v.into_iter().map(Value::from).collect::<Vec<_>>().into() };
    let all = |f: fn(char) -> bool| !s.is_empty() && s.chars().all(f);
    let place = |i: Option<usize>| i.map_or(-1, |i| s[..i].chars().count() as i64);
    Ok(match w {
        Word::join => {
            let parts = vm.items(host, c.need(0, "parts")?)?;
            let mut out = String::new();
            for (i, p) in parts.iter().enumerate() {
                if i > 0 {
                    out.push_str(s);
                }
                out.push_str(p.need_str(&format!("part {i}"))?);
            }
            out.into()
        }
        Word::split | Word::rsplit => {
            let most = c.get(1, "maxsplit").map_or(Ok(-1), |v| v.need_whole("maxsplit"))?;
            let most = if most < 0 { usize::MAX - 1 } else { most as usize };
            match c.get(0, "sep").filter(|v| !v.is_none()) {
                None if most > 1 << 40 => list(s.split_whitespace().collect()),
                None => {
                    let (mut out, mut rest) = (Vec::new(), s.trim_start());
                    while out.len() < most && !rest.is_empty() {
                        let n = rest.find(char::is_whitespace).unwrap_or(rest.len());
                        out.push(&rest[..n]);
                        rest = rest[n..].trim_start();
                    }
                    if !rest.is_empty() {
                        out.push(rest.trim_end());
                    }
                    list(out)
                }
                Some(v) => {
                    let sep = v.need_str("sep")?;
                    if sep.is_empty() {
                        return Err(value_error("a text is not split at nothing"));
                    }
                    if w == Word::split { list(s.splitn(most + 1, sep).collect()) } else {
                        let mut v: Vec<&str> = s.rsplitn(most + 1, sep).collect();
                        v.reverse();
                        list(v)
                    }
                }
            }
        }
        Word::splitlines => list(s.lines().collect()),
        Word::strip | Word::lstrip | Word::rstrip => {
            let cut = c.get(0, "chars").filter(|v| !v.is_none()).map(|v| v.need_str("chars")).transpose()?;
            let gone = |ch: char| cut.map_or(ch.is_whitespace(), |c| c.contains(ch));
            match w {
                Word::strip => s.trim_matches(gone),
                Word::lstrip => s.trim_start_matches(gone),
                _ => s.trim_end_matches(gone),
            }.into()
        }
        Word::lower => s.to_lowercase().into(),
        Word::upper => s.to_uppercase().into(),
        Word::capitalize | Word::title => {
            let mut fresh = true;
            s.chars().flat_map(|ch| {
                let up = fresh;
                fresh = w == Word::title && !ch.is_alphabetic();
                if up { ch.to_uppercase().collect::<Vec<_>>() } else { ch.to_lowercase().collect() }
            }).collect::<String>().into()
        }
        Word::startswith | Word::endswith => {
            let hit = |p: &str| if w == Word::startswith { s.starts_with(p) } else { s.ends_with(p) };
            match c.need(0, "prefix")? {
                Value::Tuple(t) => t.iter().filter_map(Value::str).any(hit),
                v => hit(v.need_str("prefix")?),
            }.into()
        }
        Word::replace => {
            let (a, b) = (word(0, "old")?, word(1, "new")?);
            match c.get(2, "count") { None => s.replace(a, b), Some(n) => s.replacen(a, b, n.need_whole("count")?.max(0) as usize) }.into()
        }
        Word::find => Value::Int(place(s.find(word(0, "sub")?))),
        Word::rfind => Value::Int(place(s.rfind(word(0, "sub")?))),
        Word::index => match place(s.find(word(0, "sub")?)) { -1 => return Err(value_error(format!("{} is not in the text", c.args[0].repr()))), i => Value::Int(i) },
        Word::count => s.matches(word(0, "sub")?).count().into(),
        Word::partition | Word::rpartition => {
            let sep = word(0, "sep")?;
            let cut = if w == Word::partition { s.split_once(sep) } else { s.rsplit_once(sep) };
            Value::tuple(match cut {
                Some((a, b)) => vec![a.into(), sep.into(), b.into()],
                None if w == Word::partition => vec![s.into(), "".into(), "".into()],
                None => vec!["".into(), "".into(), s.into()],
            })
        }
        Word::isdigit => all(|c| c.is_ascii_digit()).into(),
        Word::isalpha => all(char::is_alphabetic).into(),
        Word::isalnum => all(char::is_alphanumeric).into(),
        Word::isspace => all(char::is_whitespace).into(),
        Word::isupper => (s.chars().any(char::is_uppercase) && !s.chars().any(char::is_lowercase)).into(),
        Word::islower => (s.chars().any(char::is_lowercase) && !s.chars().any(char::is_uppercase)).into(),
        Word::isidentifier => (all(|c| c == '_' || c.is_alphanumeric()) && !s.starts_with(|c: char| c.is_ascii_digit())).into(),
        Word::removeprefix => s.strip_prefix(word(0, "prefix")?).unwrap_or(s).into(),
        Word::removesuffix => s.strip_suffix(word(0, "suffix")?).unwrap_or(s).into(),
        Word::ljust | Word::rjust | Word::center | Word::zfill => {
            let n = c.need(0, "width")?.need_whole("width")?.clamp(0, 1 << 20) as usize;
            let lack = n.saturating_sub(s.chars().count());
            let fill = if w == Word::zfill { "0" } else { c.get(1, "fillchar").map_or(Ok(" "), |v| v.need_str("fillchar"))? };
            match w {
                Word::ljust => format!("{s}{}", fill.repeat(lack)),
                Word::center => format!("{}{s}{}", fill.repeat(lack / 2), fill.repeat(lack - lack / 2)),
                Word::zfill if s.starts_with(['-', '+']) => format!("{}{}{}", &s[..1], fill.repeat(lack), &s[1..]),
                _ => format!("{}{s}", fill.repeat(lack)),
            }.into()
        }
        Word::format => return Err(missing(of, name).hint("write an f-string: f\"{value:.3f}\"")),
        _ => return Err(missing(of, name)),
    })
}

fn array(a: &Array, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    if matches!(w, Word::normalized | Word::cross | Word::lerp | Word::angle) && is_vector(a) {
        return vector(a, w, c);
    }
    if name == "setflags" {
        return Ok(Value::None);
    }
    let own = || Array::of(of);
    // a shape: reshape(2, 3) or reshape((2, 3))
    let sizes = || -> Res<Vec<i64>> {
        match c.args {
            [v @ (Value::Tuple(_) | Value::List(_) | Value::Array(_))] => v.items()?.iter().map(|v| v.need_whole("a size")).collect(),
            v => v.iter().map(|v| v.need_whole("a size")).collect(),
        }
    };
    Ok(match w {
        Word::sum | Word::mean | Word::std | Word::var | Word::min | Word::max | Word::argmin | Word::argmax | Word::any | Word::all | Word::prod | Word::ptp => {
            return np::reduction(name, a, c, 0);
        }
        Word::copy | Word::flatten => {
            let b = a.copy();
            if w == Word::copy { b.into() } else { b.reshaped(&[-1])?.into() }
        }
        Word::astype => np::cast(a, np::dtype(c.need(0, "dtype")?)?).value(),
        Word::reshape => a.reshaped(&sizes()?)?.into(),
        Word::ravel => a.raveled().into(),
        Word::tolist => {
            fn lists(a: &Array) -> Value {
                if a.rank() == 0 {
                    return a.first();
                }
                (0..a.shape()[0]).map(|i| match a.row(i) { Value::Array(r) => lists(&r), v => v }).collect::<Vec<_>>().into()
            }
            lists(a)
        }
        Word::item => match c.args {
            [] if a.size() == 1 => a.first(),
            [] => return Err(value_error(format!("item() of {} numbers: say which", a.size()))),
            [Value::Int(i)] => super::index::get(&a.reshaped(&[-1])?.into(), &Value::Int(*i))?,
            v => super::index::get(of, &Value::tuple(v.to_vec()))?,
        },
        Word::cumsum | Word::cumprod | Word::argsort => np::sweep(name, &own()?, c, 0)?.into(),
        Word::sort => {
            let r = np::sweep("sort", &own()?, c, 0)?;
            super::index::put(a, &r, None)?;
            Value::None
        }
        Word::dot => super::linalg::dot(a, &*Array::of(c.need(0, "b")?)?)?.value(),
        Word::transpose => match c.args {
            [] => np::transpose(a, None)?,
            [v @ (Value::Tuple(_) | Value::List(_))] => np::transpose(a, Some(v))?,
            v => np::transpose(a, Some(&Value::tuple(v.to_vec())))?,
        },
        Word::swapaxes => {
            let mut o: Vec<usize> = (0..a.rank()).collect();
            o.swap(a.axis(c.need(0, "axis1")?.need_whole("axis1")?)?, a.axis(c.need(1, "axis2")?.need_whole("axis2")?)?);
            a.turned(&o).into()
        }
        Word::squeeze => np::squeeze(a, c.get(0, "axis"))?,
        Word::clip => np::clip(a, c, 0)?,
        Word::round => np::rounded(a, c.get(0, "decimals").map_or(Ok(0), |v| v.need_whole("decimals"))? as i32).value(),
        Word::repeat => np::repeat(&own()?, c, 0)?,
        Word::take => {
            let axis = c.get(1, "axis").filter(|v| !v.is_none()).map(|v| v.need_whole("axis")).transpose()?;
            let (b, axis) = match axis { None => (a.reshaped(&[-1])?, 0), Some(k) => (a.clone(), a.axis(k)?) };
            let mut k = vec![Value::Slice(Rc::new([Value::None, Value::None, Value::None])); axis];
            k.push(c.need(0, "indices")?.clone());
            super::index::array(&Rc::new(b), &Value::tuple(k))?
        }
        Word::fill => {
            super::index::put(a, &*Array::of(c.need(0, "value")?)?, None)?;
            Value::None
        }
        Word::nonzero => Value::tuple(super::index::nonzero(a).into_iter().map(Value::from).collect()),
        Word::searchsorted => np::searchsorted(a, c, 0)?,
        Word::diagonal => np::diagonal(a, c.get(0, "offset").map_or(Ok(0), |v| v.need_whole("offset"))?)?.into(),
        Word::trace => np::reduction("sum", &np::diagonal(a, 0)?, &Call { args: &[], named: &[], at: c.at }, 0)?,
        _ => return Err(missing(of, name)),
    })
}

fn random(r: &Rc<Shared<Rng>>, of: &Value, w: Word, name: &str, c: &Call) -> Res<Value> {
    // how many are drawn, and in which shape: None is one number
    let shape = |i: usize| -> Res<Option<Vec<usize>>> {
        let Some(v) = c.get(i, "size").filter(|v| !v.is_none()) else { return Ok(None) };
        let v = match v { Value::Int(n) => vec![*n], v => v.items()?.iter().map(|v| v.need_whole("size")).collect::<Res<_>>()? };
        let v = v.into_iter().map(|n| usize::try_from(n).map_err(|_| value_error("a size is 0 or more"))).collect::<Res<Vec<_>>>()?;
        room(&v)?;
        Ok(Some(v))
    };
    let make = |s: Option<Vec<usize>>, f: &mut dyn FnMut(&mut Rng) -> f64| -> Value {
        let mut r = r.change();
        match s {
            None => f(&mut r).into(),
            Some(s) => Array::floats((0..s.iter().product()).map(|_| f(&mut r)).collect(), &s).into(),
        }
    };
    // parameters that are arrays: a draw for each place, spread over the shape
    let spread = |s: Option<Vec<usize>>, a: &Value, b: &Value, f: fn(&mut Rng, f64, f64) -> f64| -> Res<Value> {
        if let (Some(a), Some(b)) = (a.number(), b.number()) {
            return Ok(make(s, &mut |r| f(r, a, b)));
        }
        let (a, b) = (Array::of(a)?, Array::of(b)?);
        let s = match s { Some(s) => s, None => super::array::meet(a.shape(), b.shape())?.to_vec() };
        let (a, b) = (a.spread(&s)?.to_floats(), b.spread(&s)?.to_floats());
        let mut r = r.change();
        Ok(Array::floats(a.iter().zip(&b).map(|(a, b)| f(&mut r, *a, *b)).collect(), &s).into())
    };
    let single = |i: usize| -> Res<bool> { Ok(match c.get(i, "dtype") { Some(d) => np::dtype(d)? == np::dtype(&"f4".into())?, None => false }) };
    let value = |i: usize, name: &str, default: f64| c.get(i, name).cloned().unwrap_or(Value::Float(default));
    Ok(match w {
        Word::random if single(1)? => make(shape(0)?, &mut |r| r.randoms_f32(1)[0] as f64),
        Word::standard_normal if single(1)? => make(shape(0)?, &mut |r| r.standard_normals_f32(1)[0] as f64),
        Word::random => make(shape(0)?, &mut |r| r.random()),
        Word::uniform => spread(shape(2)?, &value(0, "low", 0.0), &value(1, "high", 1.0), |r, a, b| r.uniform(a, b))?,
        Word::normal => spread(shape(2)?, &value(0, "loc", 0.0), &value(1, "scale", 1.0), |r, a, b| r.normal(a, b))?,
        Word::lognormal => spread(shape(2)?, &value(0, "mean", 0.0), &value(1, "sigma", 1.0), |r, a, b| r.lognormal(a, b))?,
        Word::standard_normal => make(shape(0)?, &mut |r| r.standard_normal()),
        Word::standard_exponential => make(shape(0)?, &mut |r| r.standard_exponential()),
        Word::exponential => {
            let k = c.number(0, "scale", 1.0)?;
            make(shape(1)?, &mut |r| k * r.standard_exponential())
        }
        Word::power => {
            let a = c.need(0, "a")?.need_number("a")?;
            make(shape(1)?, &mut |r| r.power(a))
        }
        Word::poisson => {
            let l = c.number(0, "lam", 1.0)?;
            let v = make(shape(1)?, &mut |r| r.poisson(l) as f64);
            if let Value::Array(a) = &v { a.cast(Kind::Int).into() } else { ops::int_of(v.number().expect("one number"))? }
        }
        Word::integers => {
            let (lo, hi) = match (c.need(0, "low")?, c.get(1, "high").filter(|v| !v.is_none())) {
                (n, None) => (0, n.need_whole("high")?),
                (a, Some(b)) => (a.need_whole("low")?, b.need_whole("high")?),
            };
            let hi = if c.get(4, "endpoint").map_or(Ok(false), Value::truthy)? { hi + 1 } else { hi };
            if hi <= lo {
                return Err(value_error(format!("integers from {lo} to {hi}: there are none")));
            }
            let mut r = r.change();
            match shape(2)? {
                None => Value::Int(r.integers(lo, hi)),
                Some(s) => Array::ints(r.integers_n(lo, hi, s.iter().product()), &s).into(),
            }
        }
        Word::choice => {
            let from = c.need(0, "a")?;
            let n = if let Value::Int(n) = from { (*n).max(0) as usize } else { from.length()? };
            if n == 0 {
                return Err(value_error("a choice out of nothing"));
            }
            let again = c.get(2, "replace").map_or(Ok(true), Value::truthy)?;
            let p = c.get(3, "p").filter(|v| !v.is_none()).map(|v| v.numbers("p")).transpose()?;
            if let Some(p) = &p {
                if p.len() != n || (p.iter().sum::<f64>() - 1.0).abs() > 1e-6 {
                    return Err(value_error("p holds one share for each, together 1"));
                }
            }
            let s = shape(1)?;
            let k = s.as_ref().map_or(1, |s| s.iter().product());
            if !again && k > n {
                return Err(value_error(format!("{k} out of {n} without putting any back")));
            }
            let at: Vec<usize> = {
                let mut r = r.change();
                match (&p, again) {
                    (None, true) if s.is_none() => vec![r.index(n)],
                    (Some(p), true) if s.is_none() => vec![r.index_p(p)],
                    (None, true) => r.indices(n, k),
                    (Some(p), true) => r.indices_p(p, k),
                    (None, false) => r.sample(n, k),
                    (Some(p), false) => r.sample_p(p, k),
                }
            };
            let at = |i: usize| at[i] as i64;
            // numpy makes an array of a list of numbers; a list of anything else gives its things
            let from = match from { Value::List(_) | Value::Tuple(_) => Array::of(from).map_or_else(|_| from.clone(), Value::Array), v => v.clone() };
            match (&from, s) {
                (Value::Int(_), None) => Value::Int(at(0)),
                (Value::Int(_), Some(s)) => Array::ints((0..k).map(at).collect(), &s).into(),
                (v, None) => super::index::get(v, &Value::Int(at(0)))?,
                (v @ Value::Array(_), Some(s)) => super::index::get(v, &Array::ints((0..k).map(at).collect(), &s).into())?,
                (v, Some(_)) => (0..k).map(|i| super::index::get(v, &Value::Int(at(i)))).collect::<Res<Vec<_>>>()?.into(),
            }
        }
        Word::permutation => match c.need(0, "x")? {
            Value::Int(n) => {
                let n = (*n).max(0) as usize;
                room(&[n])?;
                Array::ints(r.change().permutation(n).into_iter().map(|i| i as i64).collect(), &[n]).into()
            }
            v => {
                let a = Array::of(v)?;
                let n = v.length()?;
                let at = r.change().permutation(n).into_iter().map(|i| i as i64).collect();
                super::index::array(&a, &Array::ints(at, &[n]).into())?
            }
        },
        Word::shuffle => match c.need(0, "x")? {
            Value::List(v) => {
                r.change().shuffle(&mut v.change());
                Value::None
            }
            Value::Array(a) if a.rank() == 1 => {
                let mut v = Value::Array(a.clone()).items()?;
                r.change().shuffle(&mut v);
                super::index::put(a, &*Array::of(&v.into())?, None)?;
                Value::None
            }
            v => return Err(type_error(format!("a list is shuffled, not a {}", v.type_name()))),
        },
        _ => return Err(missing(of, name)),
    })
}
