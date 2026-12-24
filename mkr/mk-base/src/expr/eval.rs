//! Working an expression out: names, operators, comprehensions, Python's functions, `math` and the numeric part of `np`.

use super::methods::{self, sized};
use super::parse::{Bin, Cmp, Gen, Kind, Node, Piece, Un};
use super::value::{Args, Array, Func, Matrix, PyError, Value, Vector};
use super::{Result, Scope};
use crate::pyjson::{self, Repr};
use crate::tween::pow;
use std::cmp::Ordering;
use std::sync::Arc;

const FUNCTIONS: [&str; 31] = [
    "Vector", "dist", "angle", "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "getattr",
    "hasattr", "int", "len", "list", "map", "max", "min", "pow", "range", "repr", "reversed", "round", "set", "sorted",
    "str", "sum", "tuple", "zip",
];
const MATH: [&str; 32] = [
    "acos", "asin", "atan", "atan2", "ceil", "copysign", "cos", "cosh", "degrees", "dist", "exp", "fabs", "floor", "fmod",
    "fsum", "hypot", "isclose", "isfinite", "isinf", "isnan", "log", "log10", "log2", "pow", "prod", "radians", "sin",
    "sinh", "sqrt", "tan", "tanh", "trunc",
];
const NP: [&str; 42] = [
    "abs", "all", "any", "arccos", "arcsin", "arctan", "arctan2", "argmax", "argmin", "array", "asarray", "ceil", "clip",
    "cos", "cross", "deg2rad", "degrees", "dot", "exp", "float32", "float64", "floor", "hypot", "interp", "linspace",
    "log", "max", "maximum", "mean", "median", "min", "minimum", "mod", "power", "rad2deg", "radians", "round", "sign",
    "sin", "sqrt", "sum", "tan",
];
const LINALG: [&str; 2] = ["inv", "norm"];

/// One evaluation: the scope and the names bound so far (loops, lambdas), the nearest last.
pub(super) struct Eval<'a> {
    scope: &'a dyn Scope,
    names: Vec<(String, Value)>,
}

fn attribute<T>(msg: String) -> Result<T> {
    Err(PyError::new("AttributeError", msg))
}

impl<'a> Eval<'a> {
    pub(super) fn new(scope: &'a dyn Scope) -> Self {
        Eval { scope, names: Vec::new() }
    }

    pub(super) fn eval(&mut self, n: &Node) -> Result<Value> {
        Ok(match n {
            Node::Const(v) => v.clone(),
            Node::Name(s) => self.name(s)?,
            Node::Attr(o, name) => {
                let o = self.eval(o)?;
                self.attr(&o, name)?
            }
            Node::Index(o, i) => {
                let o = self.eval(o)?;
                match &**i {
                    Node::Slice(s) => {
                        let mut at = [None; 3];
                        for (o, p) in at.iter_mut().zip(s.iter()) {
                            *o = match p.as_ref().map(|p| self.eval(p)).transpose()? {
                                None | Some(Value::None) => None,
                                Some(Value::Int(i)) => Some(i),
                                Some(_) => {
                                    return PyError::typ(
                                        "slice indices must be integers or None or have an __index__ method",
                                    );
                                }
                            };
                        }
                        slice(&o, at)?
                    }
                    i => {
                        let i = self.eval(i)?;
                        index(&o, &i)?
                    }
                }
            }
            Node::Slice(_) => return Err(PyError::new("SyntaxError", "invalid syntax")),
            Node::Call(f, args) => self.call_node(f, args)?,
            Node::Unary(Un::Not, x) => Value::Bool(!self.eval(x)?.truthy()),
            Node::Unary(op, x) => {
                let x = self.eval(x)?;
                unary(*op, x)?
            }
            Node::Binary(op, a, b) => {
                let a = self.eval(a)?;
                let b = self.eval(b)?;
                binary(*op, &a, &b)?
            }
            Node::Compare(first, rest) => {
                let mut left = self.eval(first)?;
                for (op, right) in rest {
                    let right = self.eval(right)?;
                    if !compare(*op, &left, &right)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Value::Bool(true)
            }
            Node::And(all) | Node::Or(all) => {
                let stop = matches!(n, Node::Or(_));
                let mut v = Value::None;
                for x in all {
                    v = self.eval(x)?;
                    if v.truthy() == stop {
                        break;
                    }
                }
                v
            }
            Node::If(p) => {
                let [cond, yes, no] = &**p;
                if self.eval(cond)?.truthy() { self.eval(yes)? } else { self.eval(no)? }
            }
            Node::List(v) => Value::list(self.many(v)?),
            Node::Tuple(v) => Value::tuple(self.many(v)?),
            Node::Set(v) => set(self.many(v)?),
            Node::Dict(v) => {
                let mut out = Vec::with_capacity(v.len());
                for (k, v) in v {
                    let k = self.eval(k)?;
                    put(&mut out, k, self.eval(v)?);
                }
                Value::Dict(Arc::new(out))
            }
            Node::Comp(kind, elt, value, gens) => {
                let depth = self.names.len();
                let mut out = Vec::new();
                let mut pairs = Vec::new();
                let done = self.loops(gens, &mut |me| {
                    let e = me.eval(elt)?;
                    match value {
                        Some(v) => put(&mut pairs, e, me.eval(v)?),
                        None => out.push(e),
                    }
                    Ok(())
                });
                self.names.truncate(depth);
                done?;
                match kind {
                    Kind::Dict => Value::Dict(Arc::new(pairs)),
                    Kind::Set => set(out),
                    _ => Value::list(out),
                }
            }
            Node::Lambda(l) => Value::Func(Func::Lambda(l.clone(), Arc::new(self.names.clone()))),
            Node::Star(_) => return Err(PyError::new("SyntaxError", "can't use starred expression here")),
            Node::Join(pieces) => {
                let mut out = String::new();
                for p in pieces {
                    match p {
                        Piece::Text(t) => out.push_str(t),
                        Piece::Value(n, conv, format) => {
                            let v = self.eval(n)?;
                            let v = match conv {
                                Some('r' | 'a') => v.repr().into(),
                                Some(_) => v.text().into(),
                                None => v,
                            };
                            out.push_str(&formatted(&v, format)?);
                        }
                    }
                }
                out.into()
            }
        })
    }

    fn many(&mut self, nodes: &[Node]) -> Result<Vec<Value>> {
        let mut out = Vec::with_capacity(nodes.len());
        for n in nodes {
            match n {
                Node::Star(n) => out.extend(self.eval(n)?.items()?),
                n => out.push(self.eval(n)?),
            }
        }
        Ok(out)
    }

    fn name(&self, s: &str) -> Result<Value> {
        if let Some((_, v)) = self.names.iter().rev().find(|(n, _)| n == s) {
            return Ok(v.clone());
        }
        if let Some(v) = self.scope.get(s) {
            return Ok(v);
        }
        Ok(match s {
            "math" => Value::Module("math"),
            "np" => Value::Module("np"),
            _ if FUNCTIONS.contains(&s) => Value::Func(Func::Named("", s.to_owned())),
            _ => return Err(PyError::new("NameError", format!("name '{s}' is not defined"))),
        })
    }

    fn attr(&self, o: &Value, name: &str) -> Result<Value> {
        if let Value::Module(m) = o {
            return module(m, name);
        }
        if let Some(v) = methods::attr(o, name)? {
            return Ok(v);
        }
        if methods::has(o, name) || matches!(o, Value::Object(o) if o.has_method(name)) {
            return Ok(Value::Func(Func::Method(Box::new(o.clone()), name.to_owned())));
        }
        attribute(format!("'{}' object has no attribute '{name}'", o.type_name()))
    }

    fn call_node(&mut self, f: &Node, args: &[super::parse::Arg]) -> Result<Value> {
        // a method is called where it is, a function by its name: neither is made a value first
        let on = match f {
            Node::Attr(o, name) => Some((self.eval(o)?, name)),
            _ => None,
        };
        let func = match (&on, f) {
            (Some((o, name)), _) if methods::has(o, name) || matches!(o, Value::Object(_)) => None,
            (Some((o, name)), _) => Some(self.attr(o, name)?),
            (None, f) => Some(self.eval(f)?),
        };
        let mut a = Args { pos: Vec::with_capacity(args.len()), named: Vec::new() };
        for arg in args {
            let v = self.eval(&arg.value)?;
            match &arg.name {
                Some(n) => a.named.push((n.clone(), v)),
                None if arg.star => a.pos.extend(v.items()?),
                None => a.pos.push(v),
            }
        }
        match (func, on) {
            (Some(f), _) => self.call(&f, &a),
            (None, Some((Value::Object(o), name))) => match o.method(name, &a) {
                Some(v) => v,
                None => {
                    let f = self.attr(&Value::Object(o), name)?;
                    self.call(&f, &a)
                }
            },
            (None, Some((o, name))) => methods::call(&o, name, &a),
            (None, None) => PyError::typ("not callable"),
        }
    }

    pub(super) fn call(&mut self, f: &Value, args: &Args) -> Result<Value> {
        let Value::Func(f) = f else { return PyError::typ(format!("'{}' object is not callable", f.type_name())) };
        match f {
            Func::Scoped(name) => self.scope.call(name, args),
            Func::Named("", name) => self.function(name, args),
            Func::Named("math", name) => math(name, args),
            Func::Named(_, name) => numpy(name, args),
            Func::Method(o, name) => match &**o {
                Value::Object(o) => o.method(name, args).unwrap_or_else(|| {
                    attribute(format!("'{}' object has no attribute '{name}'", o.type_name()))
                }),
                o => methods::call(o, name, args),
            },
            Func::Lambda(l, env) => {
                let (names, body) = &**l;
                if names.len() != args.pos.len() {
                    let (n, got) = (names.len(), args.pos.len());
                    if got < n {
                        let lack: Vec<String> = names[got..].iter().map(|n| n.repr()).collect();
                        return PyError::typ(format!(
                            "<lambda>() missing {} required positional argument{}: {}",
                            n - got,
                            if n - got > 1 { "s" } else { "" },
                            lack.join(" and ")
                        ));
                    }
                    return PyError::typ(format!(
                        "<lambda>() takes {n} positional argument{} but {got} {} given",
                        if n == 1 { "" } else { "s" },
                        if got == 1 { "was" } else { "were" }
                    ));
                }
                let mut inner = Eval { scope: self.scope, names: env.to_vec() };
                inner.names.extend(names.iter().cloned().zip(args.pos.iter().cloned()));
                inner.eval(body)
            }
        }
    }

    fn loops(&mut self, gens: &[Gen], each: &mut dyn FnMut(&mut Self) -> Result<()>) -> Result<()> {
        let Some((g, rest)) = gens.split_first() else { return each(self) };
        let depth = self.names.len();
        'items: for v in self.eval(&g.iter)?.items()? {
            self.names.truncate(depth);
            self.bind(&g.target, v)?;
            for t in &g.tests {
                if !self.eval(t)?.truthy() {
                    continue 'items;
                }
            }
            self.loops(rest, each)?;
        }
        Ok(())
    }

    fn bind(&mut self, target: &Node, v: Value) -> Result<()> {
        match target {
            Node::Name(n) => self.names.push((n.clone(), v)),
            Node::Tuple(names) => {
                let Ok(items) = v.items() else {
                    return PyError::typ(format!("cannot unpack non-iterable {} object", v.type_name()));
                };
                if items.len() > names.len() {
                    return PyError::value(format!("too many values to unpack (expected {})", names.len()));
                }
                if items.len() < names.len() {
                    let (n, got) = (names.len(), items.len());
                    return PyError::value(format!("not enough values to unpack (expected {n}, got {got})"));
                }
                for (n, v) in names.iter().zip(items) {
                    self.bind(n, v)?;
                }
            }
            _ => return Err(PyError::new("SyntaxError", "cannot assign to expression")),
        }
        Ok(())
    }

    /// The key function's values beside the items, for `min`, `max` and `sorted`.
    fn keyed(&mut self, items: Vec<Value>, args: &Args) -> Result<Vec<(Value, Value)>> {
        let key = args.named.iter().find(|(n, _)| n == "key").map(|(_, v)| v).filter(|v| !matches!(v, Value::None));
        let mut out = Vec::with_capacity(items.len());
        for v in items {
            let k = match key {
                Some(f) => self.call(f, &Args { pos: vec![v.clone()], named: Vec::new() })?,
                None => v.clone(),
            };
            out.push((k, v));
        }
        Ok(out)
    }

    fn function(&mut self, name: &str, args: &Args) -> Result<Value> {
        let one = |what: &str| args.need(0, what, name);
        let whole = |v: &Value| match v {
            Value::Int(i) => Ok(*i),
            Value::Bool(b) => Ok(*b as i64),
            v => PyError::typ(format!("'{}' object cannot be interpreted as an integer", v.type_name())),
        };
        Ok(match name {
            "Vector" => match args.pos.first() {
                None => Value::Vector(Vector::from_f64(&[0.0; 3])),
                Some(v) => Value::Vector(v.vector()?),
            },
            "dist" => {
                let d = binary(Bin::Sub, &vector_of(one("a")?)?, &vector_of(args.need(1, "b", name)?)?)?;
                self.attr(&d, "length")?
            }
            "angle" => {
                let (a, b) = (vector_of(one("a")?)?, args.need(1, "b", name)?);
                let a = methods::call(&a, "angle", &Args { pos: vec![vector_of(b)?], named: Vec::new() })?;
                Value::Float(a.number().unwrap_or(f64::NAN).to_degrees())
            }
            "abs" => match one("x")? {
                Value::Int(i) => Value::Int(i.checked_abs().ok_or_else(large)?),
                Value::Bool(b) => Value::Int(*b as i64),
                Value::Float(v) => Value::Float(v.abs()),
                Value::Array(_) => return numpy("abs", args),
                v => return PyError::typ(format!("bad operand type for abs(): '{}'", v.type_name())),
            },
            "all" => one("iterable")?.items()?.iter().all(Value::truthy).into(),
            "any" => one("iterable")?.items()?.iter().any(Value::truthy).into(),
            "bool" => args.pos.first().is_some_and(Value::truthy).into(),
            "dict" => {
                let mut out = Vec::new();
                if let Some(v) = args.pos.first() {
                    let pairs = if let Value::Dict(d) = v {
                        d.iter().map(|(k, v)| Value::tuple(vec![k.clone(), v.clone()])).collect()
                    } else {
                        v.items()?
                    };
                    for p in pairs {
                        match &p.items()?[..] {
                            [k, v] => put(&mut out, k.clone(), v.clone()),
                            p => {
                                return PyError::value(format!(
                                    "dictionary update sequence element #{} has length {}; 2 is required",
                                    out.len(),
                                    p.len()
                                ));
                            }
                        }
                    }
                }
                args.named.iter().for_each(|(k, v)| put(&mut out, k.as_str().into(), v.clone()));
                Value::Dict(Arc::new(out))
            }
            "divmod" => {
                let (a, b) = (one("x")?, args.need(1, "y", name)?);
                Value::tuple(vec![binary(Bin::Floor, a, b)?, binary(Bin::Mod, a, b)?])
            }
            "enumerate" => {
                let from = args.get(1, "start").map_or(Ok(0), whole)?;
                let items = one("iterable")?.items()?;
                Value::list(items.into_iter().zip(from..).map(|(v, i)| Value::tuple(vec![Value::Int(i), v])).collect())
            }
            "filter" => {
                let f = one("function")?.clone();
                let mut out = Vec::new();
                for v in args.need(1, "iterable", name)?.items()? {
                    let yes = match &f {
                        Value::None => v.truthy(),
                        f => self.call(f, &Args { pos: vec![v.clone()], named: Vec::new() })?.truthy(),
                    };
                    if yes {
                        out.push(v);
                    }
                }
                Value::list(out)
            }
            "float" => match args.pos.first() {
                None => Value::Float(0.0),
                Some(Value::Str(s)) => match s.trim().replace('_', "").parse() {
                    Ok(v) => Value::Float(v),
                    Err(_) => return PyError::value(format!("could not convert string to float: {}", s.repr())),
                },
                Some(v) => match v.number() {
                    Some(v) => Value::Float(v),
                    None => {
                        return PyError::typ(format!(
                            "float() argument must be a string or a real number, not '{}'",
                            v.type_name()
                        ));
                    }
                },
            },
            "getattr" | "hasattr" => {
                let (o, n) = (one("object")?, args.need(1, "name", name)?);
                let Some(n) = n.str() else {
                    return PyError::typ(format!("attribute name must be string, not '{}'", n.type_name()));
                };
                match self.attr(o, n) {
                    got if name == "hasattr" => got.is_ok().into(),
                    Err(e) if e.kind == "AttributeError" && args.pos.len() > 2 => args.pos[2].clone(),
                    got => got?,
                }
            }
            "int" => match args.pos.first() {
                None => Value::Int(0),
                Some(Value::Str(s)) => match s.trim().replace('_', "").parse() {
                    Ok(v) => Value::Int(v),
                    Err(_) => return PyError::value(format!("invalid literal for int() with base 10: {}", s.repr())),
                },
                Some(Value::Float(v)) => int_of(v.trunc())?,
                Some(v) => match v.number() {
                    Some(n) => Value::Int(n as i64),
                    None => {
                        return PyError::typ(format!(
                            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
                            v.type_name()
                        ));
                    }
                },
            },
            "len" => Value::Int(match one("obj")? {
                Value::Str(s) => s.chars().count(),
                v @ (Value::None | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Func(_) | Value::Module(_)) => {
                    return PyError::typ(format!("object of type '{}' has no len()", v.type_name()));
                }
                v => v.items()?.len(),
            } as i64),
            "list" => Value::list(args.pos.first().map_or(Ok(Vec::new()), Value::items)?),
            "tuple" => Value::tuple(args.pos.first().map_or(Ok(Vec::new()), Value::items)?),
            "set" => set(args.pos.first().map_or(Ok(Vec::new()), Value::items)?),
            "map" => {
                let f = one("func")?.clone();
                let lists = args.pos[1..].iter().map(Value::items).collect::<Result<Vec<_>>>()?;
                let n = lists.iter().map(Vec::len).min().unwrap_or(0);
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    out.push(self.call(&f, &Args { pos: lists.iter().map(|l| l[i].clone()).collect(), named: Vec::new() })?);
                }
                Value::list(out)
            }
            "zip" => {
                let lists = args.pos.iter().map(Value::items).collect::<Result<Vec<_>>>()?;
                let n = lists.iter().map(Vec::len).min().unwrap_or(0);
                Value::list((0..n).map(|i| Value::tuple(lists.iter().map(|l| l[i].clone()).collect())).collect())
            }
            "max" | "min" => {
                let items = if args.pos.len() == 1 { args.pos[0].items()? } else { args.pos.clone() };
                let want = if name == "max" { Cmp::Gt } else { Cmp::Lt };
                let mut best: Option<(Value, Value)> = None;
                for (k, v) in self.keyed(items, args)? {
                    if best.as_ref().map_or(Ok(true), |(b, _)| compare(want, &k, b))? {
                        best = Some((k, v));
                    }
                }
                match (best, args.named.iter().find(|(n, _)| n == "default")) {
                    (Some((_, v)), _) => v,
                    (None, Some((_, v))) => v.clone(),
                    (None, None) if args.pos.is_empty() => {
                        return PyError::typ(format!("{name} expected at least 1 argument, got 0"));
                    }
                    (None, None) => return PyError::value(format!("{name}() iterable argument is empty")),
                }
            }
            "pow" => binary(Bin::Pow, one("base")?, args.need(1, "exp", name)?)?,
            "range" => {
                let at = args.pos.iter().map(whole).collect::<Result<Vec<_>>>()?;
                let (from, to, step) = match at[..] {
                    [to] => (0, to, 1),
                    [from, to] => (from, to, 1),
                    [_, _, 0] => return PyError::value("range() arg 3 must not be zero"),
                    [from, to, step] => (from, to, step),
                    _ => return PyError::typ(format!("range expected at least 1 argument, got {}", at.len())),
                };
                let n = if step > 0 { (to - from + step - 1).div_euclid(step) } else { (from - to - step - 1).div_euclid(-step) };
                Value::list((0..n.max(0)).map(|i| Value::Int(from + i * step)).collect())
            }
            "repr" => one("obj")?.repr().into(),
            "reversed" => Value::list(one("sequence")?.items()?.into_iter().rev().collect()),
            "round" => round(one("number")?, args.get(1, "ndigits"))?,
            "sorted" => {
                let mut all = self.keyed(one("iterable")?.items()?, args)?;
                let back = args.named.iter().any(|(n, v)| n == "reverse" && v.truthy());
                let mut failed = None;
                all.sort_by(|(a, _), (b, _)| {
                    let got = compare(Cmp::Lt, a, b).and_then(|less| {
                        Ok(if less {
                            Ordering::Less
                        } else if compare(Cmp::Lt, b, a)? {
                            Ordering::Greater
                        } else {
                            Ordering::Equal
                        })
                    });
                    let o = got.unwrap_or_else(|e| {
                        failed.get_or_insert(e);
                        Ordering::Equal
                    });
                    if back { o.reverse() } else { o }
                });
                if let Some(e) = failed {
                    return Err(e);
                }
                Value::list(all.into_iter().map(|(_, v)| v).collect())
            }
            "str" => args.pos.first().map(Value::text).unwrap_or_default().into(),
            _ => sum(one("iterable")?.items()?, args.get(1, "start"))?,
        })
    }
}

/// Python's `sum`: floats with the error of each addition carried along.
fn sum(items: Vec<Value>, start: Option<&Value>) -> Result<Value> {
    let mut acc = start.cloned().unwrap_or(Value::Int(0));
    let mut items = items.into_iter();
    while let Some(x) = items.next() {
        acc = binary(Bin::Add, &acc, &x)?;
        let Value::Float(mut total) = acc else { continue };
        let mut carry = 0.0;
        for x in items.by_ref() {
            match x {
                Value::Float(x) => {
                    let t = total + x;
                    carry += if total.abs() >= x.abs() { (total - t) + x } else { (x - t) + total };
                    total = t;
                }
                Value::Int(x) => total += x as f64,
                x => {
                    acc = binary(Bin::Add, &Value::Float(total + carry), &x)?;
                    carry = f64::NAN;
                    break;
                }
            }
        }
        if !carry.is_nan() {
            acc = Value::Float(if carry != 0.0 && carry.is_finite() { total + carry } else { total });
        }
    }
    Ok(acc)
}

fn vector_of(v: &Value) -> Result<Value> {
    Ok(Value::Vector(v.vector()?))
}

fn large() -> PyError {
    PyError::new("OverflowError", "a whole number past 64 bits")
}

fn int_of(v: f64) -> Result<Value> {
    if v.is_nan() {
        return PyError::value("cannot convert float NaN to integer");
    }
    if v.is_infinite() {
        return Err(PyError::new("OverflowError", "cannot convert float infinity to integer"));
    }
    if v.abs() >= 9.2e18 { Err(large()) } else { Ok(Value::Int(v as i64)) }
}

/// Python's `round`: halves to the even neighbour; to `digits` places by the number's exact decimal value.
pub(super) fn round(x: &Value, digits: Option<&Value>) -> Result<Value> {
    let digits = match digits {
        None | Some(Value::None) => None,
        Some(Value::Int(n)) => Some(*n),
        Some(v) => return PyError::typ(format!("'{}' object cannot be interpreted as an integer", v.type_name())),
    };
    match (x, digits) {
        (Value::Int(_) | Value::Bool(_), None | Some(0..)) => Ok(Value::Int(x.number().unwrap_or(0.0) as i64)),
        (Value::Float(v), None) => int_of(v.round_ties_even()),
        (Value::Float(v), Some(n)) if !v.is_finite() || n > 22 => Ok(Value::Float(*v)),
        (Value::Float(v), Some(n @ 0..)) => {
            Ok(Value::Float(format!("{v:.*}", n as usize).parse().unwrap_or(*v)))
        }
        (Value::Float(_) | Value::Int(_), Some(n)) => {
            let ten = 10f64.powi((-n).min(300) as i32);
            let v = (x.number().unwrap_or(0.0) / ten).round_ties_even() * ten;
            Ok(if matches!(x, Value::Int(_)) { Value::Int(v as i64) } else { Value::Float(v) })
        }
        _ => PyError::typ(format!("type {} doesn't define __round__ method", x.type_name())),
    }
}

fn set(items: Vec<Value>) -> Value {
    let mut out: Vec<Value> = Vec::new();
    for v in items {
        if !out.iter().any(|o| o.equals(&v)) {
            out.push(v);
        }
    }
    Value::Set(Arc::new(out))
}

fn put(out: &mut Vec<(Value, Value)>, k: Value, v: Value) {
    match out.iter_mut().find(|(o, _)| o.equals(&k)) {
        Some(o) => o.1 = v,
        None => out.push((k, v)),
    }
}

// ---------------------------------------------------------------------------------------------------- indexing
fn index(o: &Value, i: &Value) -> Result<Value> {
    if let Value::Dict(d) = o {
        let hit = d.iter().find(|(k, _)| k.equals(i)).map(|(_, v)| v.clone());
        return hit.ok_or_else(|| PyError::new("KeyError", i.repr()));
    }
    if let Value::Object(o) = o {
        return o.item(i);
    }
    let (n, name) = match o {
        Value::List(v) => (v.len(), "list"),
        Value::Tuple(v) => (v.len(), "tuple"),
        Value::Str(s) => (s.chars().count(), "string"),
        Value::Vector(v) => (v.parts().len(), "Vector"),
        Value::Quaternion(_) => (4, "Quaternion"),
        Value::Euler(_) => (3, "Euler"),
        Value::Matrix(m) => (m.n, "Matrix"),
        Value::Array(a) if !a.shape.is_empty() => (a.shape[0], "array"),
        v => return PyError::typ(format!("'{}' object is not subscriptable", v.type_name())),
    };
    if let (Value::Array(_), Value::Tuple(at)) = (o, i) {
        return at.iter().try_fold(o.clone(), |o, i| index(&o, i));
    }
    let i = match i {
        Value::Int(i) => *i,
        Value::Bool(b) => *b as i64,
        i => {
            let got = i.type_name();
            return PyError::typ(match name {
                "string" => format!("string indices must be integers, not '{got}'"),
                "list" | "tuple" => format!("{name} indices must be integers or slices, not {got}"),
                _ => format!("'{got}' object cannot be interpreted as an integer"),
            });
        }
    };
    let k = if i < 0 { i + n as i64 } else { i };
    if k < 0 || k >= n as i64 {
        return Err(PyError::new(
            "IndexError",
            match name {
                "Matrix" => "matrix[attribute]: array index out of range".to_owned(),
                "Vector" | "Quaternion" | "Euler" => format!("{name}[index]: out of range"),
                "array" => format!("index {i} is out of bounds for axis 0 with size {n}"),
                _ => format!("{name} index out of range"),
            },
        ));
    }
    let k = k as usize;
    Ok(match o {
        Value::List(v) | Value::Tuple(v) => v[k].clone(),
        Value::Str(s) => s.chars().nth(k).map(|c| c.to_string()).unwrap_or_default().into(),
        Value::Vector(v) => Value::Float(v.a[k] as f64),
        Value::Quaternion(q) => Value::Float(q.0[k] as f64),
        Value::Euler(e) => Value::Float(e.angles[k] as f64),
        Value::Matrix(m) => Value::Vector(m.row(k)),
        Value::Array(a) => a.at(k),
        _ => Value::None,
    })
}

fn slice(o: &Value, [from, to, step]: [Option<i64>; 3]) -> Result<Value> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return PyError::value("slice step cannot be zero");
    }
    if let Value::Vector(_) | Value::Quaternion(_) | Value::Euler(_) = o
        && step != 1
    {
        let name = o.type_name();
        return Err(PyError::new("IndexError", format!("{name}[begin:end]: only step 1 slices are supported")));
    }
    if matches!(o, Value::Object(_) | Value::Dict(_) | Value::Set(_)) || o.items().is_err() {
        return PyError::typ(format!("'{}' object is not subscriptable", o.type_name()));
    }
    let items = o.items()?;
    let n = items.len() as i64;
    let place = |v: i64, lo: i64, hi: i64| (if v < 0 { v + n } else { v }).clamp(lo, hi);
    let mut out = Vec::new();
    if step > 0 {
        let (mut i, end) = (from.map_or(0, |v| place(v, 0, n)), to.map_or(n, |v| place(v, 0, n)));
        while i < end {
            out.push(items[i as usize].clone());
            i += step;
        }
    } else {
        let (mut i, end) = (from.map_or(n - 1, |v| place(v, -1, n - 1)), to.map_or(-1, |v| place(v, -1, n - 1)));
        while i > end {
            out.push(items[i as usize].clone());
            i += step;
        }
    }
    Ok(match o {
        Value::List(_) => Value::list(out),
        Value::Str(_) => out.iter().filter_map(Value::str).collect::<String>().into(),
        Value::Array(_) => Array::of(&Value::list(out))?.value(),
        _ => Value::tuple(out),
    })
}

// ---------------------------------------------------------------------------------------------------- operators
fn unary(op: Un, x: Value) -> Result<Value> {
    let minus = op == Un::Neg;
    Ok(match (op, &x) {
        (Un::Invert, Value::Int(i)) => Value::Int(!i),
        (Un::Invert, Value::Bool(b)) => Value::Int(!(*b as i64)),
        (Un::Neg, Value::Int(i)) => Value::Int(i.checked_neg().ok_or_else(large)?),
        (Un::Neg | Un::Pos, Value::Bool(b)) => Value::Int(if minus { -(*b as i64) } else { *b as i64 }),
        (Un::Neg, Value::Float(v)) => Value::Float(-v),
        (Un::Neg, Value::Vector(v)) => Value::Vector(Vector { n: v.n, a: v.a.map(|x| -x) }),
        (Un::Neg, Value::Quaternion(q)) => (-*q).into(),
        (Un::Neg, Value::Array(a)) => Array { shape: a.shape.clone(), data: a.data.iter().map(|v| -v).collect() }.value(),
        (Un::Pos, Value::Int(_) | Value::Float(_) | Value::Vector(_) | Value::Array(_)) => x,
        _ => {
            let sign = match op {
                Un::Neg => "-",
                Un::Pos => "+",
                _ => "~",
            };
            return PyError::typ(format!("bad operand type for unary {sign}: '{}'", x.type_name()));
        }
    })
}

fn sign(op: Bin) -> &'static str {
    match op {
        Bin::Add => "+",
        Bin::Sub => "-",
        Bin::Mul => "*",
        Bin::Div => "/",
        Bin::Floor => "//",
        Bin::Mod => "%",
        Bin::Pow => "** or pow()",
        Bin::Mat => "@",
        Bin::And => "&",
        Bin::Or => "|",
        Bin::Xor => "^",
        Bin::Shl => "<<",
        Bin::Shr => ">>",
    }
}

fn unsupported(op: Bin, a: &Value, b: &Value) -> Result<Value> {
    let (s, a, b) = (sign(op), a.type_name(), b.type_name());
    PyError::typ(format!("unsupported operand type(s) for {s}: '{a}' and '{b}'"))
}

pub(super) fn binary(op: Bin, a: &Value, b: &Value) -> Result<Value> {
    let int = |v: &Value| match v {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    };
    if let (Some(x), Some(y)) = (int(a), int(b)) {
        return ints(op, x, y);
    }
    if let (Some(x), Some(y)) = (a.number(), b.number()) {
        return reals(op, x, y, a, b).map(Value::Float);
    }
    if matches!(a, Value::Array(_)) || matches!(b, Value::Array(_)) && !matches!(a, Value::Vector(_) | Value::Matrix(_)) {
        return arrays(op, a, b);
    }
    if let Some(v) = transforms(op, a, b) {
        return v;
    }
    match (op, a, b) {
        (Bin::Add, Value::List(x), Value::List(y)) => Ok(Value::list(x.iter().chain(y.iter()).cloned().collect())),
        (Bin::Add, Value::Tuple(x), Value::Tuple(y)) => Ok(Value::tuple(x.iter().chain(y.iter()).cloned().collect())),
        (Bin::Add, Value::Str(x), Value::Str(y)) => Ok(format!("{x}{y}").into()),
        (Bin::Add, Value::List(_) | Value::Tuple(_) | Value::Str(_), _) => {
            let (a, b) = (a.type_name(), b.type_name());
            PyError::typ(format!("can only concatenate {a} (not \"{b}\") to {a}"))
        }
        (Bin::Mul, Value::List(_) | Value::Tuple(_) | Value::Str(_), n) if int(n).is_some() => repeat(a, int(n).unwrap_or(0)),
        (Bin::Mul, n, Value::List(_) | Value::Tuple(_) | Value::Str(_)) if int(n).is_some() => repeat(b, int(n).unwrap_or(0)),
        (Bin::Mul, s @ (Value::List(_) | Value::Tuple(_) | Value::Str(_)), n)
        | (Bin::Mul, n, s @ (Value::List(_) | Value::Tuple(_) | Value::Str(_))) => {
            let _ = s;
            PyError::typ(format!("can't multiply sequence by non-int of type '{}'", n.type_name()))
        }
        _ => unsupported(op, a, b),
    }
}

fn repeat(v: &Value, n: i64) -> Result<Value> {
    let n = n.max(0) as usize;
    let many = |v: &[Value]| v.iter().cycle().take(v.len() * n).cloned().collect();
    Ok(match v {
        Value::List(v) => Value::list(many(v)),
        Value::Tuple(v) => Value::tuple(many(v)),
        v => v.str().unwrap_or("").repeat(n).into(),
    })
}

fn zero<T>(msg: &str) -> Result<T> {
    Err(PyError::new("ZeroDivisionError", msg))
}

fn ints(op: Bin, a: i64, b: i64) -> Result<Value> {
    let some = |v: Option<i64>| v.map(Value::Int).ok_or_else(large);
    match op {
        Bin::Add => some(a.checked_add(b)),
        Bin::Sub => some(a.checked_sub(b)),
        Bin::Mul => some(a.checked_mul(b)),
        Bin::Div if b == 0 => zero("division by zero"),
        Bin::Div => Ok(Value::Float(a as f64 / b as f64)),
        Bin::Floor if b == 0 => zero("integer division or modulo by zero"),
        Bin::Mod if b == 0 => zero("integer modulo by zero"),
        Bin::Floor => some(a.checked_div_euclid(b).map(|q| q - (b < 0 && a.rem_euclid(b) != 0) as i64)),
        Bin::Mod => {
            let r = a.wrapping_rem(b);
            Ok(Value::Int(if r != 0 && (r < 0) != (b < 0) { r + b } else { r }))
        }
        Bin::Pow if b < 0 => reals(op, a as f64, b as f64, &Value::Int(a), &Value::Int(b)).map(Value::Float),
        Bin::Pow => some(u32::try_from(b).ok().and_then(|b| a.checked_pow(b))),
        Bin::And => Ok(Value::Int(a & b)),
        Bin::Or => Ok(Value::Int(a | b)),
        Bin::Xor => Ok(Value::Int(a ^ b)),
        Bin::Shl | Bin::Shr if b < 0 => PyError::value("negative shift count"),
        Bin::Shl => some(if b < 63 { a.checked_mul(1 << b) } else { None }),
        Bin::Shr => Ok(Value::Int(a >> b.min(63))),
        Bin::Mat => unsupported(op, &Value::Int(a), &Value::Int(b)),
    }
}

/// Python's `%` of two floats: the sign of the divisor.
fn modulo(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m == 0.0 {
        0f64.copysign(b)
    } else if (b < 0.0) != (m < 0.0) {
        m + b
    } else {
        m
    }
}

fn floor_div(a: f64, b: f64) -> f64 {
    let m = a % b;
    let mut d = (a - m) / b;
    if m != 0.0 && (b < 0.0) != (m < 0.0) {
        d -= 1.0;
    }
    if d == 0.0 {
        return 0f64.copysign(a / b);
    }
    let f = d.floor();
    if d - f > 0.5 { f + 1.0 } else { f }
}

fn reals(op: Bin, a: f64, b: f64, x: &Value, y: &Value) -> Result<f64> {
    Ok(match op {
        Bin::Add => a + b,
        Bin::Sub => a - b,
        Bin::Mul => a * b,
        Bin::Div if b == 0.0 => return zero("float division by zero"),
        Bin::Div => a / b,
        Bin::Floor if b == 0.0 => return zero("float floor division by zero"),
        Bin::Floor => floor_div(a, b),
        Bin::Mod if b == 0.0 => return zero("float modulo"),
        Bin::Mod => modulo(a, b),
        Bin::Pow if a == 0.0 && b < 0.0 => return zero("0.0 cannot be raised to a negative power"),
        Bin::Pow if a < 0.0 && a.is_finite() && b.is_finite() && b.fract() != 0.0 => {
            return PyError::value("a negative number to a fractional power is a complex number");
        }
        Bin::Pow => {
            let v = pow(a, b);
            if v.is_infinite() && a.is_finite() && b.is_finite() {
                return Err(PyError::new("OverflowError", "(34, 'Numerical result out of range')"));
            }
            v
        }
        _ => return unsupported(op, x, y).map(|_| 0.0),
    })
}

/// What `mathutils` does with an operator, its refusals in its words; `None` when neither side is one of its values.
fn transforms(op: Bin, a: &Value, b: &Value) -> Option<Result<Value>> {
    let scalar = |v: &Value| match v {
        Value::Int(i) => Some(*i as f64),
        Value::Float(v) => Some(*v),
        _ => None,
    };
    let (an, bn) = (a.type_name(), b.type_name());
    let sizes = "vectors must have the same dimensions for this operation";
    let elementwise = || PyError::typ(format!("Element-wise multiplication: not supported between '{an}' and '{bn}' types"));
    let by = |v: &Value, k: f64| -> Value {
        match v {
            Value::Vector(v) => sized!(v.n, N => (v.sized::<N>() * k).into()),
            Value::Matrix(m) => sized!(m.n, N => (m.sized::<N>() * k).into()),
            Value::Quaternion(q) => (*q * k).into(),
            v => v.clone(),
        }
    };
    Some(match (op, a, b) {
        (Bin::Add | Bin::Sub, Value::Vector(x), Value::Vector(y)) if x.n == y.n => Ok(sized!(x.n, N => {
            let (x, y) = (x.sized::<N>(), y.sized::<N>());
            (if op == Bin::Add { x + y } else { x - y }).into()
        })),
        (Bin::Add | Bin::Sub, Value::Vector(_), _) | (Bin::Add | Bin::Sub, _, Value::Vector(_)) => {
            let what = if op == Bin::Add { "addition" } else { "subtraction" };
            if an == bn {
                attribute(format!("Vector {what}: {sizes}"))
            } else {
                attribute(format!("Vector {what}: ({an} {} {bn}) invalid type for this operation", sign(op)))
            }
        }
        (Bin::Mul, Value::Vector(x), Value::Vector(y)) if x.n == y.n => {
            Ok(sized!(x.n, N => (x.sized::<N>() * y.sized::<N>()).into()))
        }
        (Bin::Mul | Bin::Mat, Value::Vector(x), Value::Vector(y)) if x.n != y.n => {
            PyError::value(format!("Vector multiplication: {sizes}"))
        }
        (Bin::Mul, Value::Matrix(x), Value::Matrix(y)) => {
            if x.n != y.n {
                return Some(PyError::value(
                    "matrix1 * matrix2: matrices must have the same dimensions for this operation",
                ));
            }
            let m = std::array::from_fn(|i| std::array::from_fn(|j| x.m[i][j] * y.m[i][j]));
            Ok(Value::Matrix(Matrix { n: x.n, m }))
        }
        (Bin::Mul, Value::Quaternion(x), Value::Quaternion(y)) => {
            Ok(crate::xf::Quaternion(std::array::from_fn(|i| x.0[i] * y.0[i])).into())
        }
        (Bin::Mul, Value::Vector(_) | Value::Matrix(_) | Value::Quaternion(_), k) => match scalar(k) {
            Some(k) => Ok(by(a, k)),
            None => elementwise(),
        },
        (Bin::Mul, k, Value::Vector(_) | Value::Matrix(_) | Value::Quaternion(_)) => match scalar(k) {
            Some(k) => Ok(by(b, k)),
            None => elementwise(),
        },
        (Bin::Div, Value::Vector(_) | Value::Quaternion(_), k) => match scalar(k) {
            None => PyError::typ(format!("{an} division: {an} must be divided by a float")),
            Some(0.0) => zero(&format!("{an} division: divide by zero error")),
            Some(k) => Ok(match a {
                Value::Vector(v) => sized!(v.n, N => (v.sized::<N>() / k).into()),
                _ => by(a, 1.0 / k),
            }),
        },
        (Bin::Mat, Value::Vector(x), Value::Vector(y)) => {
            Ok(Value::Float(sized!(x.n, N => x.sized::<N>().dot(y.sized::<N>()))))
        }
        (Bin::Mat, Value::Vector(v), Value::Matrix(m)) => {
            if m.n == v.n {
                Ok(sized!(m.n, N => (v.sized::<N>() * m.sized::<N>()).into()))
            } else if (m.n, v.n) == (4, 3) {
                Ok((v.sized::<3>() * m.sized::<4>()).into())
            } else {
                PyError::value("vector * matrix: matrix column size and the vector size must be the same")
            }
        }
        (Bin::Mat, Value::Matrix(x), Value::Matrix(y)) => {
            if x.n == y.n {
                Ok(sized!(x.n, N => (x.sized::<N>() * y.sized::<N>()).into()))
            } else {
                PyError::value(
                    "matrix1 * matrix2: matrix1 number of columns and the matrix2 number of rows must be the same",
                )
            }
        }
        (Bin::Mat, Value::Matrix(m), Value::Vector(v)) => {
            if m.n == v.n {
                Ok(sized!(m.n, N => (m.sized::<N>() * v.sized::<N>()).into()))
            } else if (m.n, v.n) == (4, 3) {
                Ok((m.sized::<4>() * v.sized::<3>()).into())
            } else {
                PyError::value(
                    "matrix * vector: len(matrix.col) and len(vector) must be the same, except for 4x4 matrix * 3D vector.",
                )
            }
        }
        (Bin::Mat, Value::Matrix(_), _) => {
            PyError::typ(format!("Matrix multiplication: not supported between 'Matrix' and '{bn}' types"))
        }
        (Bin::Mat, Value::Quaternion(x), Value::Quaternion(y)) => Ok((*x * *y).into()),
        (Bin::Mat, Value::Quaternion(q), Value::Vector(v)) => {
            if v.n != 3 {
                return Some(PyError::value(
                    "Vector multiplication: only 3D vector rotations (with quats) currently supported",
                ));
            }
            Ok((*q * v.sized::<3>()).into())
        }
        (Bin::Mat, Value::Quaternion(_), _) => {
            PyError::typ(format!("Quaternion multiplication: not supported between 'Quaternion' and '{bn}' types"))
        }
        (Bin::Add | Bin::Sub, Value::Matrix(x), Value::Matrix(y)) if x.n == y.n => Ok(sized!(x.n, N => {
            let (x, y) = (x.sized::<N>(), y.sized::<N>());
            (if op == Bin::Add { x + y } else { x - y }).into()
        })),
        (Bin::Add | Bin::Sub, Value::Quaternion(x), Value::Quaternion(y)) => {
            Ok((if op == Bin::Add { *x + *y } else { *x - *y }).into())
        }
        (Bin::Add | Bin::Sub, Value::Matrix(_), _) => {
            let what = if op == Bin::Add { "addition" } else { "subtraction" };
            PyError::typ(format!("Matrix {what}: (Matrix and {bn}) invalid type for this operation"))
        }
        (Bin::Add | Bin::Sub, Value::Quaternion(_), _) => {
            let what = if op == Bin::Add { "addition" } else { "subtraction" };
            PyError::typ(format!("Quaternion {what}: (Quaternion {} {bn}) invalid type for this operation", sign(op)))
        }
        _ => return None,
    })
}

fn compare(op: Cmp, a: &Value, b: &Value) -> Result<bool> {
    let same = |a: &Value, b: &Value| match (a, b) {
        (Value::None, Value::None) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Str(a), Value::Str(b)) => a == b,
        (Value::List(a), Value::List(b)) => Arc::ptr_eq(a, b),
        (Value::Object(a), Value::Object(b)) => Arc::ptr_eq(a, b) || a.same(&**b),
        _ => false,
    };
    let order = |a: f64, b: f64| match op {
        Cmp::Lt => a < b,
        Cmp::Le => a <= b,
        Cmp::Gt => a > b,
        _ => a >= b,
    };
    match op {
        Cmp::Eq => Ok(a.equals(b)),
        Cmp::Ne => Ok(!a.equals(b)),
        Cmp::Is => Ok(same(a, b)),
        Cmp::IsNot => Ok(!same(a, b)),
        Cmp::In => within(a, b),
        Cmp::NotIn => within(a, b).map(|v| !v),
        _ => {
            if let (Value::Int(a), Value::Int(b)) = (a, b) {
                return Ok(match op {
                    Cmp::Lt => a < b,
                    Cmp::Le => a <= b,
                    Cmp::Gt => a > b,
                    _ => a >= b,
                });
            }
            if let (Some(a), Some(b)) = (a.number(), b.number()) {
                return Ok(order(a, b));
            }
            match (a, b) {
                (Value::Str(a), Value::Str(b)) => Ok(match op {
                    Cmp::Lt => a < b,
                    Cmp::Le => a <= b,
                    Cmp::Gt => a > b,
                    _ => a >= b,
                }),
                (Value::List(x), Value::List(y)) | (Value::Tuple(x), Value::Tuple(y)) => {
                    match x.iter().zip(y.iter()).find(|(a, b)| !a.equals(b)) {
                        Some((a, b)) => compare(op, a, b),
                        None => Ok(order(x.len() as f64, y.len() as f64)),
                    }
                }
                // mathutils orders vectors by their length
                (Value::Vector(x), Value::Vector(y)) => {
                    if x.n != y.n {
                        return PyError::typ("Vector comparison: vectors must have the same dimensions");
                    }
                    let square = |v: &Vector| v.parts().iter().map(|x| *x as f64 * *x as f64).sum::<f64>();
                    Ok(order(square(x), square(y)))
                }
                _ => {
                    let s = match op {
                        Cmp::Lt => "<",
                        Cmp::Le => "<=",
                        Cmp::Gt => ">",
                        _ => ">=",
                    };
                    PyError::typ(format!(
                        "'{s}' not supported between instances of '{}' and '{}'",
                        a.type_name(),
                        b.type_name()
                    ))
                }
            }
        }
    }
}

fn within(a: &Value, b: &Value) -> Result<bool> {
    match b {
        Value::Str(s) => match a.str() {
            Some(a) => Ok(s.contains(a)),
            None => PyError::typ(format!("'in <string>' requires string as left operand, not {}", a.type_name())),
        },
        Value::Object(o) => o.contains(a),
        b => match b.items() {
            Ok(items) => Ok(items.iter().any(|x| x.equals(a))),
            Err(_) => PyError::typ(format!("argument of type '{}' is not iterable", b.type_name())),
        },
    }
}

/// Python's `f"{value:format}"`.
pub fn formatted(v: &Value, format: &str) -> Result<String> {
    if format.is_empty() {
        return Ok(v.text());
    }
    let bad = || PyError::value(format!("Invalid format specifier '{format}' for object of type '{}'", v.type_name()));
    let mut rest = format;
    let mut chars = rest.chars();
    let (first, second) = (chars.next(), chars.next());
    let (mut fill, mut align) = (' ', None);
    if let (Some(f), Some(a @ ('<' | '>' | '^' | '='))) = (first, second) {
        (fill, align) = (f, Some(a));
        rest = &rest[f.len_utf8() + 1..];
    } else if let Some(a @ ('<' | '>' | '^' | '=')) = first {
        align = Some(a);
        rest = &rest[1..];
    }
    let plus = rest.starts_with('+');
    rest = rest.trim_start_matches(['+', '-']);
    if rest.starts_with('0') {
        (fill, align) = ('0', align.or(Some('=')));
        rest = &rest[1..];
    }
    let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    let n = digits(rest);
    let width: usize = rest[..n].parse().unwrap_or(0);
    rest = &rest[n..];
    let commas = rest.starts_with(',');
    rest = rest.trim_start_matches(',');
    let mut places = None;
    if let Some(r) = rest.strip_prefix('.') {
        let n = digits(r);
        let Ok(p) = r[..n].parse::<usize>() else { return bad() };
        places = Some(p);
        rest = &r[n..];
    }
    let mut body = match (rest, v.number()) {
        ("s" | "", None) => {
            let s = v.text();
            places.map_or(s.clone(), |p| s.chars().take(p).collect())
        }
        ("d" | "", Some(_)) if matches!(v, Value::Int(_) | Value::Bool(_)) => v.number().unwrap_or(0.0).to_string(),
        ("f" | "F", Some(x)) => format!("{x:.*}", places.unwrap_or(6)),
        ("%", Some(x)) => format!("{:.*}%", places.unwrap_or(6), x * 100.0),
        ("e", Some(x)) => {
            let s = format!("{x:.*e}", places.unwrap_or(6));
            let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
            let e: i32 = e.parse().unwrap_or(0);
            format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
        }
        ("g", Some(x)) if places.is_none_or(|p| p == 6) => pyjson::g(x),
        ("", Some(x)) if places.is_none() => pyjson::float(x),
        _ => return bad(),
    };
    if commas {
        let from = body.starts_with('-') as usize;
        let end = body.find('.').unwrap_or(body.len());
        let mut i = end;
        while i > from + 3 {
            i -= 3;
            body.insert(i, ',');
        }
    }
    if plus && !body.starts_with('-') {
        body.insert(0, '+');
    }
    let lack = width.saturating_sub(body.chars().count());
    let pad = |n: usize| std::iter::repeat_n(fill, n).collect::<String>();
    Ok(match align.unwrap_or(if v.number().is_some() { '>' } else { '<' }) {
        '<' => body + &pad(lack),
        '^' => pad(lack / 2) + &body + &pad(lack - lack / 2),
        '=' => {
            let from = body.starts_with(['-', '+']) as usize;
            format!("{}{}{}", &body[..from], pad(lack), &body[from..])
        }
        _ => pad(lack) + &body,
    })
}

// ---------------------------------------------------------------------------------------------------- modules
fn module(m: &'static str, name: &str) -> Result<Value> {
    use std::f64::consts::{E, PI, TAU};
    let list: &[&str] = match m {
        "math" => &MATH,
        "np" => &NP,
        _ => &LINALG,
    };
    Ok(match (m, name) {
        ("math" | "np", "pi") => Value::Float(PI),
        ("math" | "np", "e") => Value::Float(E),
        ("math", "tau") => Value::Float(TAU),
        ("math" | "np", "inf") => Value::Float(f64::INFINITY),
        ("math" | "np", "nan") => Value::Float(f64::NAN),
        ("np", "linalg") => Value::Module("np.linalg"),
        _ if list.contains(&name) => Value::Func(Func::Named(m, name.to_owned())),
        ("math", _) => return attribute(format!("module 'math' has no attribute '{name}'")),
        _ => {
            return attribute(format!(
                "{m}.{name} is not one of numpy's functions an expression can use (have {})",
                list.join(", ")
            ));
        }
    })
}

fn math(name: &str, args: &Args) -> Result<Value> {
    let at = |i: usize| -> Result<f64> {
        let Some(v) = args.pos.get(i) else {
            return PyError::typ(format!("math.{name}() takes exactly one argument ({} given)", args.pos.len()));
        };
        v.number().ok_or_else(|| PyError::new("TypeError", format!("must be real number, not {}", v.type_name())))
    };
    let domain = || PyError::value("math domain error");
    let range = || Err(PyError::new("OverflowError", "math range error"));
    let float = |v: f64| Ok(Value::Float(v));
    // a result that is no number from numbers that are is outside the function's domain
    let checked = |x: f64, v: f64| if v.is_nan() && !x.is_nan() { domain() } else { Ok(Value::Float(v)) };
    match name {
        "pow" => return reals(Bin::Pow, at(0)?, at(1)?, &args.pos[0], &args.pos[1]).map(Value::Float),
        "atan2" => return float(at(0)?.atan2(at(1)?)),
        "copysign" => return float(at(0)?.copysign(at(1)?)),
        "fmod" => {
            let (a, b) = (at(0)?, at(1)?);
            return if b == 0.0 || a.is_infinite() { domain() } else { float(a % b) };
        }
        "hypot" => {
            let v = (0..args.pos.len()).map(at).collect::<Result<Vec<_>>>()?;
            return float(match v[..] {
                [a, b] => a.hypot(b),
                _ => v.iter().map(|x| x * x).sum::<f64>().sqrt(),
            });
        }
        "dist" => {
            let part = |i: usize| args.need(i, "p", name)?.sequence("math.dist()");
            let (p, q) = (part(0)?, part(1)?);
            if p.len() != q.len() {
                return PyError::value("both points must have the same number of dimensions");
            }
            return float(p.iter().zip(&q).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt());
        }
        "fsum" | "prod" => {
            let items = args.need(0, "seq", name)?.items()?;
            if name == "fsum" {
                return sum(items, Some(&Value::Float(0.0)));
            }
            return items.iter().try_fold(Value::Int(1), |a, b| binary(Bin::Mul, &a, b));
        }
        "isclose" => {
            let (a, b) = (at(0)?, at(1)?);
            let tol = |n: &str, d: f64| args.named.iter().find(|(k, _)| k == n).and_then(|(_, v)| v.number()).unwrap_or(d);
            let near = (a - b).abs() <= (tol("rel_tol", 1e-9) * a.abs().max(b.abs())).max(tol("abs_tol", 0.0));
            return Ok((a == b || near).into());
        }
        "log" if args.pos.len() == 2 => {
            let (x, base) = (at(0)?, at(1)?);
            if x <= 0.0 || base <= 0.0 {
                return domain();
            }
            return reals(Bin::Div, x.ln(), base.ln(), &Value::None, &Value::None).map(Value::Float);
        }
        _ => {}
    }
    let x = at(0)?;
    match name {
        "acos" => checked(x, x.acos()),
        "asin" => checked(x, x.asin()),
        "atan" => float(x.atan()),
        "ceil" => int_of(x.ceil()),
        "cos" => checked(x, x.cos()),
        "cosh" if x.is_finite() && x.cosh().is_infinite() => range(),
        "cosh" => float(x.cosh()),
        "degrees" => float(x.to_degrees()),
        "exp" if x.is_finite() && x.exp().is_infinite() => range(),
        "exp" => float(x.exp()),
        "fabs" => float(x.abs()),
        "floor" => int_of(x.floor()),
        "isfinite" => Ok(x.is_finite().into()),
        "isinf" => Ok(x.is_infinite().into()),
        "isnan" => Ok(x.is_nan().into()),
        "log" | "log10" | "log2" if x <= 0.0 => domain(),
        "log" => float(x.ln()),
        "log10" => float(x.log10()),
        "log2" => float(x.log2()),
        "radians" => float(x.to_radians()),
        "sin" => checked(x, x.sin()),
        "sinh" if x.is_finite() && x.sinh().is_infinite() => range(),
        "sinh" => float(x.sinh()),
        "sqrt" => checked(x, x.sqrt()),
        "tan" => checked(x, x.tan()),
        "tanh" => float(x.tanh()),
        _ => int_of(x.trunc()),
    }
}

/// Two arrays part by part; one may lack the other's first axes or have an axis of 1.
fn broadcast(a: &Array, b: &Array, f: impl Fn(f64, f64) -> f64) -> Result<Value> {
    let n = a.shape.len().max(b.shape.len());
    let dim = |s: &[usize], i: usize| if i + s.len() < n { 1 } else { s[i + s.len() - n] };
    let mut shape = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y) = (dim(&a.shape, i), dim(&b.shape, i));
        if x != y && x != 1 && y != 1 {
            let show = |s: &[usize]| s.iter().map(|n| format!("{n},")).collect::<String>();
            let trim = |s: String| if s.matches(',').count() > 1 { s.trim_end_matches(',').to_owned() } else { s };
            return PyError::value(format!(
                "operands could not be broadcast together with shapes ({}) ({}) ",
                trim(show(&a.shape)),
                trim(show(&b.shape))
            ));
        }
        shape.push(x.max(y));
    }
    let total: usize = shape.iter().product();
    let place = |s: &[usize], mut k: usize| {
        let (mut at, mut step) = (0, 1);
        for i in (0..n).rev() {
            let (d, c) = (dim(s, i), k % shape[i]);
            k /= shape[i];
            at += if d == 1 { 0 } else { c * step };
            step *= d;
        }
        at
    };
    let data = (0..total).map(|k| f(a.data[place(&a.shape, k)], b.data[place(&b.shape, k)])).collect();
    Ok(Array { shape, data }.value())
}

fn arrays(op: Bin, a: &Value, b: &Value) -> Result<Value> {
    let (Ok(x), Ok(y)) = (Array::of(a), Array::of(b)) else { return unsupported(op, a, b) };
    match op {
        Bin::Add => broadcast(&x, &y, |a, b| a + b),
        Bin::Sub => broadcast(&x, &y, |a, b| a - b),
        Bin::Mul => broadcast(&x, &y, |a, b| a * b),
        Bin::Div => broadcast(&x, &y, |a, b| a / b),
        Bin::Floor => broadcast(&x, &y, floor_div),
        Bin::Mod => broadcast(&x, &y, modulo),
        Bin::Pow => broadcast(&x, &y, pow),
        Bin::Mat => dot(&x, &y),
        _ => unsupported(op, a, b),
    }
}

fn dot(a: &Array, b: &Array) -> Result<Value> {
    let sum = |n: usize, f: &dyn Fn(usize) -> f64| (0..n).map(f).sum::<f64>();
    match (&a.shape[..], &b.shape[..]) {
        ([n], [m]) if n == m => Ok(Value::Float(sum(*n, &|i| a.data[i] * b.data[i]))),
        ([r, n], [m]) if n == m => {
            let data = (0..*r).map(|i| sum(*n, &|k| a.data[i * n + k] * b.data[k])).collect();
            Ok(Array { shape: vec![*r], data }.value())
        }
        ([n], [m, c]) if n == m => {
            let data = (0..*c).map(|j| sum(*n, &|k| a.data[k] * b.data[k * c + j])).collect();
            Ok(Array { shape: vec![*c], data }.value())
        }
        ([r, n], [m, c]) if n == m => {
            let at = |i: usize, j: usize| sum(*n, &|k| a.data[i * n + k] * b.data[k * c + j]);
            let data = (0..*r).flat_map(|i| (0..*c).map(move |j| (i, j))).map(|(i, j)| at(i, j)).collect();
            Ok(Array { shape: vec![*r, *c], data }.value())
        }
        _ => PyError::value("matmul: Input operand 1 has a mismatch in its core dimension 0"),
    }
}

fn numpy(name: &str, args: &Args) -> Result<Value> {
    let a = Array::of(args.need(0, "a", name)?)?;
    let second = |what: &str| Array::of(args.need(1, what, name)?);
    let each = |f: &dyn Fn(f64) -> f64| Ok(Array { shape: a.shape.clone(), data: a.data.iter().map(|v| f(*v)).collect() }.value());
    if args.get(1, "axis").is_some() && matches!(name, "sum" | "mean" | "min" | "max" | "norm" | "median" | "any" | "all") {
        return PyError::value(format!("np.{name} with an axis is not something an expression can use"));
    }
    // over an array of its own axes: the first of the wanted ones
    let best = |want: fn(&f64, &f64) -> bool| {
        let mut at = 0;
        for (i, v) in a.data.iter().enumerate() {
            if want(v, &a.data[at]) {
                at = i;
            }
        }
        at
    };
    if a.data.is_empty() && matches!(name, "min" | "max" | "argmin" | "argmax") {
        return PyError::value("zero-size array to reduction operation which has no identity");
    }
    match name {
        "array" | "asarray" | "float64" => Ok(a.value()),
        "float32" => each(&|v| v as f32 as f64),
        "abs" => each(&f64::abs),
        "arccos" => each(&f64::acos),
        "arcsin" => each(&f64::asin),
        "arctan" => each(&f64::atan),
        "ceil" => each(&f64::ceil),
        "cos" => each(&f64::cos),
        "deg2rad" | "radians" => each(&f64::to_radians),
        "rad2deg" | "degrees" => each(&f64::to_degrees),
        "exp" => each(&f64::exp),
        "floor" => each(&f64::floor),
        "log" => each(&f64::ln),
        "sign" => each(&|v| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { v }),
        "sin" => each(&f64::sin),
        "sqrt" => each(&f64::sqrt),
        "tan" => each(&f64::tan),
        "round" => {
            let ten = 10f64.powi(args.get(1, "decimals").and_then(Value::number).unwrap_or(0.0) as i32);
            each(&|v| (v * ten).round_ties_even() / ten)
        }
        "all" => Ok(a.data.iter().all(|v| *v != 0.0).into()),
        "any" => Ok(a.data.iter().any(|v| *v != 0.0).into()),
        "argmax" => Ok(Value::Int(best(|a, b| a > b) as i64)),
        "argmin" => Ok(Value::Int(best(|a, b| a < b) as i64)),
        "max" => Ok(Value::Float(a.data[best(|a, b| a > b)])),
        "min" => Ok(Value::Float(a.data[best(|a, b| a < b)])),
        "sum" => Ok(Value::Float(crate::np::sum(&a.data))),
        "mean" => Ok(Value::Float(crate::np::sum(&a.data) / a.data.len() as f64)),
        "median" => {
            let mut v = a.data.clone();
            v.sort_by(f64::total_cmp);
            let n = v.len();
            Ok(Value::Float(if n == 0 { f64::NAN } else { (v[(n - 1) / 2] + v[n / 2]) / 2.0 }))
        }
        "norm" => Ok(Value::Float(a.data.iter().map(|v| v * v).sum::<f64>().sqrt())),
        "arctan2" => broadcast(&a, &second("x2")?, f64::atan2),
        "hypot" => broadcast(&a, &second("x2")?, f64::hypot),
        "maximum" => broadcast(&a, &second("x2")?, f64::max),
        "minimum" => broadcast(&a, &second("x2")?, f64::min),
        "mod" => broadcast(&a, &second("x2")?, modulo),
        "power" => broadcast(&a, &second("x2")?, pow),
        "dot" => dot(&a, &second("b")?),
        "clip" => {
            let hi = Array::of(args.need(2, "a_max", name)?)?;
            let low = Array::of(&broadcast(&a, &second("a_min")?, f64::max)?)?;
            broadcast(&low, &hi, f64::min)
        }
        "cross" => {
            let b = second("b")?;
            let ([x, y, z], [u, v, w]) = (&a.data[..], &b.data[..]) else {
                return PyError::value("incompatible dimensions for cross product\n(dimension must be 2 or 3)");
            };
            Ok(Array { shape: vec![3], data: vec![y * w - z * v, z * u - x * w, x * v - y * u] }.value())
        }
        "linspace" => {
            let stop = second("stop")?.data[0];
            let n = args.get(2, "num").and_then(Value::number).unwrap_or(50.0) as usize;
            let start = a.data[0];
            let step = (stop - start) / (n.max(2) - 1) as f64;
            let at = |i: usize| if i + 1 == n && n > 1 { stop } else { i as f64 * step + start };
            Ok(Array { shape: vec![n], data: (0..n).map(at).collect() }.value())
        }
        "interp" => {
            let (xp, fp) = (second("xp")?.data, Array::of(args.need(2, "fp", name)?)?.data);
            if xp.is_empty() || xp.len() != fp.len() {
                return PyError::value("fp and xp are not of the same length.");
            }
            each(&|x| {
                let i = xp.partition_point(|p| *p <= x);
                match i {
                    0 => fp[0],
                    i if i == xp.len() => fp[i - 1],
                    i => (fp[i] - fp[i - 1]) / (xp[i] - xp[i - 1]) * (x - xp[i - 1]) + fp[i - 1],
                }
            })
        }
        _ => inverse(&a),
    }
}

/// `np.linalg.inv`: elimination with the largest pivot of each column.
fn inverse(a: &Array) -> Result<Value> {
    let [n, m] = a.shape[..] else {
        return Err(PyError::new("LinAlgError", "a matrix is needed"));
    };
    if n != m {
        return Err(PyError::new("LinAlgError", "Last 2 dimensions of the array must be square"));
    }
    let mut w = a.data.clone();
    let mut v = vec![0.0; n * n];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    for c in 0..n {
        let p = (c..n).max_by(|i, j| w[i * n + c].abs().total_cmp(&w[j * n + c].abs())).unwrap_or(c);
        if w[p * n + c] == 0.0 {
            return Err(PyError::new("LinAlgError", "Singular matrix"));
        }
        for k in 0..n {
            w.swap(c * n + k, p * n + k);
            v.swap(c * n + k, p * n + k);
        }
        let d = w[c * n + c];
        for k in 0..n {
            w[c * n + k] /= d;
            v[c * n + k] /= d;
        }
        for r in (0..n).filter(|r| *r != c) {
            let f = w[r * n + c];
            for k in 0..n {
                w[r * n + k] -= f * w[c * n + k];
                v[r * n + k] -= f * v[c * n + k];
            }
        }
    }
    Ok(Array { shape: vec![n, n], data: v }.value())
}
