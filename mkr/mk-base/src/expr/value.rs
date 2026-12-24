//! The values an expression works on.

use super::Result;
use super::parse::Node;
use crate::pyjson::{self, Repr};
use crate::xf;
use std::sync::Arc;

/// A Python error: its type's name and its text.
#[derive(Clone, Debug, PartialEq)]
pub struct PyError {
    pub kind: &'static str,
    pub msg: String,
}

impl PyError {
    pub fn new(kind: &'static str, msg: impl Into<String>) -> PyError {
        PyError { kind, msg: msg.into() }
    }

    pub(super) fn typ<T>(msg: impl Into<String>) -> Result<T> {
        Err(PyError::new("TypeError", msg))
    }

    pub(super) fn value<T>(msg: impl Into<String>) -> Result<T> {
        Err(PyError::new("ValueError", msg))
    }
}

/// The text alone, as Python's `str(e)`.
impl std::fmt::Display for PyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for PyError {}

/// A thing of the scene (a bone, an object, a node of the scene's data), seen through its attributes.
pub trait Object: Send + Sync {
    /// The name of its type, for messages.
    fn type_name(&self) -> &str;

    /// An attribute; `None` when it has none of that name.
    fn attr(&self, name: &str) -> Result<Option<Value>>;

    /// Calls a method; `None` when it has none of that name.
    fn method(&self, _name: &str, _args: &Args) -> Option<Result<Value>> {
        None
    }

    /// Whether it has the method, for one named without being called.
    fn has_method(&self, _name: &str) -> bool {
        false
    }

    /// `self[key]`
    fn item(&self, _key: &Value) -> Result<Value> {
        PyError::typ(format!("'{}' object is not subscriptable", self.type_name()))
    }

    fn items(&self) -> Result<Vec<Value>> {
        PyError::typ(format!("'{}' object is not iterable", self.type_name()))
    }

    fn contains(&self, _key: &Value) -> Result<bool> {
        PyError::typ(format!("argument of type '{}' is not iterable", self.type_name()))
    }

    fn repr(&self) -> String {
        format!("<{} object>", self.type_name())
    }

    /// Whether both are one thing.
    fn same(&self, _other: &dyn Object) -> bool {
        false
    }
}

/// A vector of 2 to 4 parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector {
    pub(super) n: usize,
    pub(super) a: [f32; 4],
}

/// A square matrix of 2 to 4 rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub(super) n: usize,
    pub(super) m: [[f32; 4]; 4],
}

impl Vector {
    pub(super) fn from_f64(v: &[f64]) -> Vector {
        let mut a = [0.0; 4];
        for (o, x) in a.iter_mut().zip(v) {
            *o = *x as f32;
        }
        Vector { n: v.len().min(4), a }
    }

    pub fn parts(&self) -> &[f32] {
        &self.a[..self.n]
    }

    pub(super) fn sized<const N: usize>(&self) -> xf::Vector<N> {
        xf::Vector(std::array::from_fn(|i| self.a[i]))
    }
}

impl<const N: usize> From<xf::Vector<N>> for Vector {
    fn from(v: xf::Vector<N>) -> Vector {
        Vector { n: N, a: std::array::from_fn(|i| if i < N { v.0[i] } else { 0.0 }) }
    }
}

impl Matrix {
    pub(super) fn sized<const N: usize>(&self) -> xf::Matrix<N> {
        xf::Matrix(std::array::from_fn(|i| std::array::from_fn(|j| self.m[i][j])))
    }

    pub fn row(&self, i: usize) -> Vector {
        Vector { n: self.n, a: self.m[i] }
    }
}

impl<const N: usize> From<xf::Matrix<N>> for Matrix {
    fn from(m: xf::Matrix<N>) -> Matrix {
        let at = |i: usize, j: usize| if i < N && j < N { m.0[i][j] } else { 0.0 };
        Matrix { n: N, m: std::array::from_fn(|i| std::array::from_fn(|j| at(i, j))) }
    }
}

/// A numpy array of floats, row after row.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// Something to call.
#[derive(Clone, Debug)]
pub enum Func {
    /// Of the scope.
    Scoped(String),
    /// Of the language, or of a module of it (`math`, `np`, `np.linalg`).
    Named(&'static str, String),
    /// `lambda` with the names it was made among.
    Lambda(Arc<(Vec<String>, Node)>, Arc<Vec<(String, Value)>>),
    /// A method not called yet.
    Method(Box<Value>, String),
}

#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
    List(Arc<Vec<Value>>),
    Tuple(Arc<Vec<Value>>),
    Set(Arc<Vec<Value>>),
    Dict(Arc<Vec<(Value, Value)>>),
    Vector(Vector),
    Matrix(Matrix),
    Quaternion(xf::Quaternion),
    Euler(xf::Euler),
    Array(Arc<Array>),
    Module(&'static str),
    Func(Func),
    Object(Arc<dyn Object>),
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.repr())
    }
}

impl From<String> for Value {
    fn from(s: String) -> Value {
        Value::Str(s.into())
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Value {
        Value::Str(s.into())
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Value {
        Value::Float(v)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Value {
        Value::Int(v)
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Value {
        Value::Bool(v)
    }
}

impl<const N: usize> From<xf::Vector<N>> for Value {
    fn from(v: xf::Vector<N>) -> Value {
        Value::Vector(v.into())
    }
}

impl<const N: usize> From<xf::Matrix<N>> for Value {
    fn from(m: xf::Matrix<N>) -> Value {
        Value::Matrix(m.into())
    }
}

impl From<xf::Quaternion> for Value {
    fn from(q: xf::Quaternion) -> Value {
        Value::Quaternion(q)
    }
}

impl From<xf::Euler> for Value {
    fn from(e: xf::Euler) -> Value {
        Value::Euler(e)
    }
}

fn floats(v: &[f32]) -> Vec<Value> {
    v.iter().map(|x| Value::Float(*x as f64)).collect()
}

impl Value {
    pub fn list(v: Vec<Value>) -> Value {
        Value::List(Arc::new(v))
    }

    pub fn tuple(v: Vec<Value>) -> Value {
        Value::Tuple(Arc::new(v))
    }

    pub fn object(o: impl Object + 'static) -> Value {
        Value::Object(Arc::new(o))
    }

    /// A function of the scope, for [`super::Scope::get`].
    pub fn scoped(name: &str) -> Value {
        Value::Func(Func::Scoped(name.to_owned()))
    }

    pub fn type_name(&self) -> &str {
        match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Set(_) => "set",
            Value::Dict(_) => "dict",
            Value::Vector(_) => "Vector",
            Value::Matrix(_) => "Matrix",
            Value::Quaternion(_) => "Quaternion",
            Value::Euler(_) => "Euler",
            Value::Array(_) => "ndarray",
            Value::Module(_) => "module",
            Value::Func(Func::Lambda(..) | Func::Scoped(_)) => "function",
            Value::Func(_) => "builtin_function_or_method",
            Value::Object(o) => o.type_name(),
        }
    }

    /// A number, `True` and `False` among them.
    pub fn number(&self) -> Option<f64> {
        match self {
            Value::Bool(b) => Some(*b as i64 as f64),
            Value::Int(i) => Some(*i as f64),
            Value::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }

    /// As Python's `if` takes it.
    pub fn truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(v) => *v != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(v) | Value::Tuple(v) | Value::Set(v) => !v.is_empty(),
            Value::Dict(v) => !v.is_empty(),
            Value::Array(a) => a.data.iter().any(|v| *v != 0.0),
            _ => true,
        }
    }

    /// Its elements, as a loop takes them.
    pub fn items(&self) -> Result<Vec<Value>> {
        Ok(match self {
            Value::List(v) | Value::Tuple(v) | Value::Set(v) => v.to_vec(),
            Value::Dict(v) => v.iter().map(|(k, _)| k.clone()).collect(),
            Value::Str(s) => s.chars().map(|c| Value::from(c.to_string())).collect(),
            Value::Vector(v) => floats(v.parts()),
            Value::Quaternion(q) => floats(&q.0),
            Value::Euler(e) => floats(&e.angles),
            Value::Matrix(m) => (0..m.n).map(|i| Value::Vector(m.row(i))).collect(),
            Value::Array(a) if !a.shape.is_empty() => (0..a.shape[0]).map(|i| a.at(i)).collect(),
            Value::Array(_) => return PyError::typ("iteration over a 0-d array"),
            Value::Object(o) => return o.items(),
            v => return PyError::typ(format!("'{}' object is not iterable", v.type_name())),
        })
    }

    /// A flat list of numbers, as a `Vector` takes them; `what` names it in a message.
    pub fn sequence(&self, what: &str) -> Result<Vec<f64>> {
        let bad = || PyError::typ(format!("{what}: expected a sequence of numbers"));
        let Ok(items) = self.items() else { return bad() };
        let out: Option<Vec<f64>> = items.iter().map(Value::number).collect();
        match out {
            Some(v) => Ok(v),
            None if items.iter().all(|x| matches!(x, Value::List(_) | Value::Tuple(_))) => {
                PyError::value(format!("{what}: expected a flat sequence of numbers"))
            }
            None => bad(),
        }
    }

    /// As `Vector(value)`.
    pub fn vector(&self) -> Result<Vector> {
        if let Value::Vector(v) = self {
            return Ok(*v);
        }
        let v = self.sequence("mathutils.Vector()")?;
        match v.len() {
            0 | 1 => PyError::value(format!("mathutils.Vector(): sequence size is {}, expected >= 2", v.len())),
            2..=4 => Ok(Vector::from_f64(&v)),
            n => PyError::value(format!("mathutils.Vector(): a sequence of {n} numbers, a vector here has up to 4")),
        }
    }

    /// A point of the scene: `Vector(value)` of three parts.
    pub fn point(&self) -> Result<xf::Vector3> {
        let v = self.vector()?;
        if v.n != 3 {
            return PyError::value(format!("expected a point [x, y, z], got {} numbers", v.n));
        }
        Ok(v.sized())
    }

    /// The value as JSON data: vectors and tuples as lists, a thing of the scene as its text.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Value::None => J::Null,
            Value::Bool(b) => (*b).into(),
            Value::Int(i) => (*i).into(),
            Value::Float(v) => (*v).into(),
            Value::Str(s) => (**s).into(),
            Value::Dict(d) => {
                let key = |k: &Value| k.str().map_or_else(|| k.repr(), str::to_owned);
                J::Object(d.iter().map(|(k, v)| (key(k), v.to_json())).collect())
            }
            Value::Array(a) if a.shape.is_empty() => a.data[0].into(),
            Value::Module(_) | Value::Func(_) | Value::Object(_) => self.repr().into(),
            v => v.items().unwrap_or_default().iter().map(Value::to_json).collect(),
        }
    }

    /// Python's `==`.
    pub fn equals(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::None, Value::None) => true,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::List(a), Value::List(b)) | (Value::Tuple(a), Value::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| a.equals(b))
            }
            (Value::Set(a), Value::Set(b)) => a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| x.equals(y))),
            (Value::Dict(a), Value::Dict(b)) => {
                a.len() == b.len() && a.iter().all(|(k, v)| b.iter().any(|(l, w)| k.equals(l) && v.equals(w)))
            }
            (Value::Vector(a), Value::Vector(b)) => a.parts() == b.parts(),
            (Value::Matrix(a), Value::Matrix(b)) => a == b,
            (Value::Quaternion(a), Value::Quaternion(b)) => a == b,
            (Value::Euler(a), Value::Euler(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => a == b,
            (Value::Object(a), Value::Object(b)) => Arc::ptr_eq(a, b) || a.same(&**b),
            (a, b) => a.number().is_some() && a.number() == b.number(),
        }
    }

    /// Python's `str(value)`.
    pub fn text(&self) -> String {
        let fixed = |v: &[f32]| v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", ");
        match self {
            Value::Str(s) => s.to_string(),
            Value::Vector(v) => format!("<Vector ({})>", fixed(v.parts())),
            Value::Quaternion(xf::Quaternion([w, x, y, z])) => {
                format!("<Quaternion (w={w:.4}, x={x:.4}, y={y:.4}, z={z:.4})>")
            }
            Value::Euler(e) => {
                let [x, y, z] = e.angles;
                format!("<Euler (x={x:.4}, y={y:.4}, z={z:.4}), order='{}'>", order_name(e.order))
            }
            Value::Matrix(m) => {
                let head = format!("<Matrix {0}x{0} ", m.n);
                let rows: Vec<String> = (0..m.n).map(|i| format!("({})", fixed(m.row(i).parts()))).collect();
                format!("{head}{}>", rows.join(&format!("\n{}", " ".repeat(head.len()))))
            }
            v => v.repr(),
        }
    }
}

pub(super) fn order_name(o: xf::EulerOrder) -> String {
    format!("{o:?}").to_uppercase()
}

impl Repr for Value {
    fn put(&self, out: &mut String) {
        fn all<'a>(out: &mut String, items: impl IntoIterator<Item = &'a Value>) {
            for (i, v) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                v.put(out);
            }
        }
        match self {
            Value::None => out.push_str("None"),
            Value::Bool(b) => b.put(out),
            Value::Int(i) => i.put(out),
            Value::Float(v) => v.put(out),
            Value::Str(s) => s.put(out),
            Value::List(v) => {
                out.push('[');
                all(out, v.iter());
                out.push(']');
            }
            Value::Tuple(v) => {
                out.push('(');
                all(out, v.iter());
                out.push_str(if v.len() == 1 { ",)" } else { ")" });
            }
            Value::Set(v) if v.is_empty() => out.push_str("set()"),
            Value::Set(v) => {
                out.push('{');
                all(out, v.iter());
                out.push('}');
            }
            Value::Dict(v) => {
                out.push('{');
                for (i, (k, v)) in v.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    k.put(out);
                    out.push_str(": ");
                    v.put(out);
                }
                out.push('}');
            }
            Value::Vector(v) => {
                out.push_str("Vector((");
                all(out, &floats(v.parts()));
                out.push_str("))");
            }
            Value::Quaternion(q) => {
                out.push_str("Quaternion((");
                all(out, &floats(&q.0));
                out.push_str("))");
            }
            Value::Euler(e) => {
                out.push_str("Euler((");
                all(out, &floats(&e.angles));
                out.push_str(&format!("), '{}')", order_name(e.order)));
            }
            Value::Matrix(m) => {
                out.push_str("Matrix((");
                for i in 0..m.n {
                    out.push_str(if i > 0 { ",\n        (" } else { "(" });
                    all(out, &floats(m.row(i).parts()));
                    out.push(')');
                }
                out.push_str("))");
            }
            Value::Array(_) => {
                out.push_str("array(");
                Value::list(self.items().unwrap_or_default()).put(out);
                out.push(')');
            }
            Value::Module(m) => out.push_str(&format!("<module '{m}'>")),
            Value::Func(Func::Lambda(..)) => out.push_str("<function <lambda>>"),
            Value::Func(Func::Scoped(n) | Func::Named(_, n) | Func::Method(_, n)) => {
                out.push_str(&format!("<function {n}>"))
            }
            Value::Object(o) => out.push_str(&o.repr()),
        }
    }
}

impl Array {
    /// The part at `i` of the first axis: a number, or an array of one axis less.
    pub(super) fn at(&self, i: usize) -> Value {
        let n: usize = self.shape[1..].iter().product();
        let data = &self.data[i * n..(i + 1) * n];
        if self.shape.len() == 1 {
            Value::Float(data[0])
        } else {
            Value::Array(Arc::new(Array { shape: self.shape[1..].to_vec(), data: data.to_vec() }))
        }
    }

    /// `np.array(value)`
    pub(super) fn of(v: &Value) -> Result<Array> {
        if let Value::Array(a) = v {
            return Ok((**a).clone());
        }
        if let Some(x) = v.number() {
            return Ok(Array { shape: Vec::new(), data: vec![x] });
        }
        let parts = v.items()?.iter().map(Array::of).collect::<Result<Vec<_>>>()?;
        let inner = parts.first().map_or(&[][..], |p| &p.shape[..]);
        if parts.iter().any(|p| p.shape != inner) {
            return PyError::value(
                "setting an array element with a sequence. The requested array has an inhomogeneous shape",
            );
        }
        let shape = std::iter::once(parts.len()).chain(inner.iter().copied()).collect();
        Ok(Array { shape, data: parts.into_iter().flat_map(|p| p.data).collect() })
    }

    pub(super) fn value(self) -> Value {
        if self.shape.is_empty() { Value::Float(self.data[0]) } else { Value::Array(Arc::new(self)) }
    }
}

/// The arguments of a call.
#[derive(Clone, Debug, Default)]
pub struct Args {
    pub pos: Vec<Value>,
    pub named: Vec<(String, Value)>,
}

impl Args {
    /// The argument at `i`, or by its name.
    pub fn get(&self, i: usize, name: &str) -> Option<&Value> {
        self.pos.get(i).or_else(|| self.named.iter().find(|(n, _)| n == name).map(|(_, v)| v))
    }

    /// The argument at `i` of the function `f`, or an error as Python's.
    pub fn need(&self, i: usize, name: &str, f: &str) -> Result<&Value> {
        self.get(i, name).ok_or_else(|| {
            PyError::new("TypeError", format!("{f}() missing 1 required positional argument: {}", pyjson::string(name)))
        })
    }

    /// A string argument, or `None` when it is not given (or is `None`).
    pub fn text(&self, i: usize, name: &str, f: &str) -> Result<Option<&str>> {
        match self.get(i, name) {
            None | Some(Value::None) => Ok(None),
            Some(Value::Str(s)) => Ok(Some(s)),
            Some(v) => PyError::typ(format!("{f}(): {name} must be a string, not {}", v.type_name())),
        }
    }

    pub fn len(&self) -> usize {
        self.pos.len() + self.named.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
