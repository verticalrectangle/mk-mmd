//! The expression language of checks, targets and anchors: a Python expression over the scene's names.
//!
//! `bone("head").head + Vector((0, 0, 0.1))` is read once ([`Expr::parse`]) and evaluated on any number of frames
//! ([`Expr::eval`]) over a [`Scope`], which gives what belongs to a scene: `bone`, `obj`, `morph`, `cam`, `screen`,
//! `arm`, `frame`, `t`, `fps`, `frame0`. The language itself has `Vector`, `dist`, `angle`, `math`, the numeric part of
//! `np` and Python's own functions for numbers and lists. Values follow Python (whole numbers stay whole, `//` and `%`
//! round down, comparisons chain), vectors and matrices are [`crate::xf`]'s, and an error has Python's type and text.

mod eval;
mod methods;
mod parse;
mod value;

/// Python's words and numbers, for a language that grows from expressions (`mk-shape`).
pub mod python {
    pub use super::eval::formatted;
    pub use super::parse::{Bad, Bin, Cmp, Num, Read, Un, number, string};
}

pub use value::{Args, Func, Object, PyError, Value};

use parse::Node;

type Result<T> = std::result::Result<T, PyError>;

/// What a scene gives an expression.
pub trait Scope {
    /// The value of a name (`frame`, `t`, `fps`), or [`Value::scoped`] for a function [`Scope::call`] answers.
    /// `None`: no such name.
    fn get(&self, name: &str) -> Option<Value>;

    /// Calls a function of the scope.
    fn call(&self, name: &str, args: &Args) -> Result<Value>;
}

/// A scope without names: what an expression of numbers needs.
pub struct NoScope;

impl Scope for NoScope {
    fn get(&self, _: &str) -> Option<Value> {
        None
    }

    fn call(&self, name: &str, _: &Args) -> Result<Value> {
        Err(PyError::new("NameError", format!("name '{name}' is not defined")))
    }
}

/// An expression, read.
#[derive(Clone, Debug)]
pub struct Expr {
    text: String,
    root: Node,
}

impl Expr {
    /// Reads an expression; `file` stands for it in a mistake's message (`<mk q>`).
    pub fn parse(text: &str, file: &str) -> Result<Expr> {
        let root = parse::parse(text)
            .map_err(|(msg, line)| PyError::new("SyntaxError", format!("{msg} ({file}, line {line})")))?;
        Ok(Expr { text: text.to_owned(), root })
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn eval(&self, scope: &dyn Scope) -> Result<Value> {
        eval::Eval::new(scope).eval(&self.root)
    }

    /// The value of an expression that is only numbers, strings and lists of them; `None` for any other.
    pub fn literal(&self) -> Option<Value> {
        literal(&self.root)
    }

    /// Whether the expression says the name anywhere.
    pub fn names(&self, name: &str) -> bool {
        let mut found = false;
        self.root.walk(&mut |n| found |= matches!(n, Node::Name(s) if s == name));
        found
    }

    /// The calls of plain names, each with its arguments that are constants (`None` for one that is worked out, keyword
    /// arguments left out): what to sample before the first frame.
    pub fn calls(&self) -> Vec<(&str, Vec<Option<&Value>>)> {
        let mut out = Vec::new();
        self.root.walk(&mut |n| {
            if let Node::Call(f, args) = n
                && let Node::Name(name) = &**f
            {
                let args = args.iter().filter(|a| a.name.is_none());
                out.push((name.as_str(), args.map(|a| if let Node::Const(v) = &a.value { Some(v) } else { None }).collect()));
            }
        });
        out
    }

    /// Whether the expression surely reads no camera: it names none of `cameras`, calls neither `screen` nor `cam` nor
    /// reads `scene` (which holds the camera), reaches an object only as `....objects["name"]` or `obj("name")` by a
    /// name that is no camera, and goes from nothing to another object (a parent, a target, a collection).
    pub fn camera_free(&self, cameras: &[&str]) -> bool {
        free(&self.root, cameras)
    }

    /// The names of the objects the expression reads, when it reads nothing else of the scene; else `None`.
    pub fn named_objects(&self) -> Option<Vec<&str>> {
        if !self.camera_free(&[]) {
            return None;
        }
        let mut out: Vec<&str> = Vec::new();
        self.root.walk(&mut |n| {
            if let Some(name) = object_named(n)
                && !out.contains(&name)
            {
                out.push(name);
            }
        });
        Some(out)
    }
}

fn literal(n: &Node) -> Option<Value> {
    match n {
        Node::Const(v) => Some(v.clone()),
        Node::Unary(parse::Un::Neg, x) => match literal(x)? {
            Value::Int(i) => i.checked_neg().map(Value::Int),
            Value::Float(v) => Some(Value::Float(-v)),
            _ => None,
        },
        Node::Unary(parse::Un::Pos, x) => literal(x).filter(|v| matches!(v, Value::Int(_) | Value::Float(_))),
        Node::List(a) => a.iter().map(literal).collect::<Option<Vec<_>>>().map(Value::list),
        Node::Tuple(a) => a.iter().map(literal).collect::<Option<Vec<_>>>().map(Value::tuple),
        _ => None,
    }
}

/// The constant name an object is reached by here: `....objects["name"]` or `obj("name")`.
fn object_named(n: &Node) -> Option<&str> {
    fn text(n: &Node) -> Option<&str> {
        if let Node::Const(Value::Str(s)) = n { Some(s) } else { None }
    }
    match n {
        Node::Index(o, i) if matches!(&**o, Node::Attr(_, a) if a == "objects") => text(i),
        Node::Call(f, args) if matches!(&**f, Node::Name(f) if f == "obj") => match &args[..] {
            [a] if a.name.is_none() && !a.star => text(&a.value),
            _ => None,
        },
        _ => None,
    }
}

const SCENE_CALLS: [&str; 13] = [
    "screen", "cam", "scene", "obj", "getattr", "setattr", "eval", "exec", "globals", "locals", "vars", "compile",
    "__import__",
];
const LEADS: [&str; 28] = [
    "camera", "cameras", "scene", "scenes", "view_layer", "view_layers", "object_instances", "all_objects", "collection",
    "collections", "users_collection", "children", "children_recursive", "parent", "target", "targets", "object",
    "focus_object", "instance_object", "users_scene", "window", "screen", "area", "region", "space_data",
    "active_object", "selected_objects", "objects",
];

fn free(n: &Node, cameras: &[&str]) -> bool {
    let named = object_named(n).is_some_and(|s| !cameras.contains(&s));
    let here = match n {
        Node::Const(Value::Str(s)) => !cameras.contains(&&**s),
        Node::Name(s) => !SCENE_CALLS.contains(&s.as_str()),
        Node::Attr(_, a) => !a.starts_with('_') && !LEADS.contains(&a.as_str()),
        _ => true,
    };
    let mut ok = here;
    n.children(&mut |c| {
        ok = ok
            && match c {
                // the way to an object by its name is no lead to another
                Node::Attr(o, a) if named && a == "objects" => free(o, cameras),
                Node::Name(f) if named && f == "obj" => true,
                c => free(c, cameras),
            }
    });
    ok
}
