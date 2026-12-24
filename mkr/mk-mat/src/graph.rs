//! Node trees as the bake records them. A [`Tree`] is built the way Blender's Python API builds one (new nodes with
//! Blender's own defaults, sockets set by name or place, links) and written in the record's form, key for key and in its
//! order (grade A: the renderer compiles its shaders from these values).
//!
//! The builder's methods take `&self`, so calls nest the way the formulas read:
//! `t.math("ADD", t.math("MULTIPLY", a, 2.0), b)`. An input takes a number, a colour, a text, another node's output, a
//! node (its first output) or `()` for "leave the default". An unknown node, socket or setting is a mistake in the
//! program, so it panics and names the thing.
use std::borrow::Cow::{self, Borrowed};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::defaults::NODES;

/// A value of a socket or a setting, at the precision Blender keeps it.
#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    N,
    B(bool),
    I(i64),
    F(f32),
    V2([f32; 2]),
    V3([f32; 3]),
    V4([f32; 4]),
    S(Cow<'static, str>),
    L(&'static [Val]),
    M(&'static [(&'static str, Val)]),
}

impl Val {
    pub fn json(&self) -> Value {
        let list = |v: &[f32]| Value::from(v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        match self {
            Val::N => Value::Null,
            Val::B(b) => (*b).into(),
            Val::I(i) => (*i).into(),
            Val::F(f) => f64::from(*f).into(),
            Val::V2(v) => list(v),
            Val::V3(v) => list(v),
            Val::V4(v) => list(v),
            Val::S(s) => s.as_ref().into(),
            Val::L(v) => v.iter().map(Val::json).collect(),
            Val::M(m) => m.iter().map(|(k, v)| (k.to_string(), v.json())).collect::<Map<_, _>>().into(),
        }
    }

    fn text(&self) -> &str {
        match self {
            Val::S(s) => s,
            Val::B(true) => "true",
            Val::B(false) => "false",
            _ => "",
        }
    }
}

macro_rules! val_from { ($($t:ty => |$v:ident| $e:expr),* $(,)?) => { $(
    impl From<$t> for Val { fn from($v: $t) -> Val { $e } }
)* } }
val_from! {
    () => |_v| Val::N,
    bool => |v| Val::B(v),
    i32 => |v| Val::I(v.into()),
    i64 => |v| Val::I(v),
    usize => |v| Val::I(v as i64),
    f32 => |v| Val::F(v),
    f64 => |v| Val::F(v as f32),
    [f64; 2] => |v| Val::V2(v.map(|x| x as f32)),
    [f64; 3] => |v| Val::V3(v.map(|x| x as f32)),
    [f64; 4] => |v| Val::V4(v.map(|x| x as f32)),
    [f32; 3] => |v| Val::V3(v),
    [f32; 4] => |v| Val::V4(v),
    &'static str => |v| Val::S(Borrowed(v)),
    String => |v| Val::S(v.into()),
    &String => |v| Val::S(v.clone().into()),
}

/// One socket of a node: identifier, name, type and default value.
#[derive(Clone, Debug)]
pub struct Socket {
    pub id: Cow<'static, str>,
    pub name: Cow<'static, str>,
    pub kind: &'static str,
    pub value: Val,
}

pub const fn k(id: &'static str, name: &'static str, kind: &'static str, value: Val) -> Socket {
    Socket { id: Borrowed(id), name: Borrowed(name), kind, value }
}

/// A node type: what `defaults` holds of each.
pub struct Def {
    pub idname: &'static str,
    pub kind: &'static str,
    pub name: &'static str,
    pub props: &'static [(&'static str, Val)],
    pub inputs: &'static [Socket],
    pub outputs: &'static [Socket],
    /// Bit masks of the inputs and outputs a fresh node shows.
    pub shown: (u64, u64),
    /// The settings that change which sockets show, and the masks of each choice of them that differs from `shown`.
    pub by: &'static [&'static str],
    pub variants: &'static [(&'static [&'static str], u64, u64)],
    /// Inputs a muted node never passes through.
    pub no_pass: u64,
}

pub fn def(idname: &str) -> &'static Def {
    // the glossy shader's older name
    let idname = if idname == "ShaderNodeBsdfGlossy" { "ShaderNodeBsdfAnisotropic" } else { idname };
    let i = NODES.binary_search_by(|d| d.idname.cmp(idname));
    &NODES[i.unwrap_or_else(|_| panic!("no defaults for the node type {idname:?}"))]
}

/// An output socket of a node of the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Out {
    node: u32,
    socket: u16,
}

/// What an input is given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum In {
    /// Nothing: the default stays.
    Keep,
    Link(Out),
    Bool(bool),
    Int(i64),
    Num(f64),
    V3([f64; 3]),
    V4([f64; 4]),
    Text(&'static str),
}

impl In {
    pub fn is_keep(self) -> bool {
        self == In::Keep
    }
}

macro_rules! in_from { ($($t:ty => |$v:pat_param| $e:expr),* $(,)?) => { $(
    impl From<$t> for In { fn from($v: $t) -> In { $e } }
)* } }
in_from! {
    () => |()| In::Keep,
    Out => |v| In::Link(v),
    Node<'_> => |v| In::Link(v.out(0)),
    bool => |v| In::Bool(v),
    i64 => |v| In::Int(v),
    f64 => |v| In::Num(v),
    [f64; 3] => |v| In::V3(v),
    [f64; 4] => |v| In::V4(v),
    &'static str => |v| In::Text(v),
}
macro_rules! in_from_option { ($($t:ty)*) => { $(
    impl From<Option<$t>> for In {
        fn from(o: Option<$t>) -> In {
            o.map_or(In::Keep, In::from)
        }
    }
)* } }
in_from_option! { Out f64 [f64; 3] [f64; 4] }

/// The inputs of a node given with it: `ins!["Strength" => 0.2, "Height" => h]`, by name or place.
#[macro_export]
macro_rules! ins {
    ($($k:expr => $v:expr),* $(,)?) => { &[$(($crate::graph::At::from($k), $crate::graph::In::from($v))),*] };
}

/// A socket's place or name, where the two are mixed.
#[derive(Clone, Copy, Debug)]
pub enum At {
    Place(usize),
    Name(&'static str),
}
impl From<usize> for At {
    fn from(i: usize) -> At {
        At::Place(i)
    }
}
impl From<&'static str> for At {
    fn from(n: &'static str) -> At {
        At::Name(n)
    }
}

/// A socket by place or by name (the first of that name the node shows, as Blender finds it: a Mix node has an `A` for
/// each of its data types).
pub trait Key: Copy {
    /// Its place among `sockets`, those of `shown` first.
    fn find(self, sockets: &[Socket], shown: u64) -> Option<usize>;
    fn show(self) -> String;
}
impl Key for usize {
    fn find(self, sockets: &[Socket], _: u64) -> Option<usize> {
        (self < sockets.len()).then_some(self)
    }
    fn show(self) -> String {
        self.to_string()
    }
}
impl Key for &str {
    fn find(self, sockets: &[Socket], shown: u64) -> Option<usize> {
        let named = |i: &usize| sockets[*i].name == self;
        (0..sockets.len()).filter(|i| shown >> i & 1 == 1).find(named).or_else(|| (0..sockets.len()).find(named))
    }
    fn show(self) -> String {
        format!("{self:?}")
    }
}

impl Key for At {
    fn find(self, sockets: &[Socket], shown: u64) -> Option<usize> {
        match self {
            At::Place(i) => Key::find(i, sockets, shown),
            At::Name(n) => Key::find(n, sockets, shown),
        }
    }
    fn show(self) -> String {
        match self {
            At::Place(i) => i.show(),
            At::Name(n) => n.show(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ramp {
    pub interpolation: &'static str,
    pub color_mode: &'static str,
    pub hue_interpolation: &'static str,
    pub stops: Vec<(f32, [f32; 4])>,
}

impl Default for Ramp {
    fn default() -> Ramp {
        let stops = vec![(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0; 4])];
        Ramp { interpolation: "LINEAR", color_mode: "RGB", hue_interpolation: "NEAR", stops }
    }
}

impl Ramp {
    /// A ramp through opaque `stops`, sorted by place.
    pub fn of(stops: &[(f64, [f64; 3])], interpolation: &'static str) -> Ramp {
        let stop = |&(p, [r, g, b]): &(f64, [f64; 3])| (p as f32, [r as f32, g as f32, b as f32, 1.0]);
        Ramp { interpolation, stops: stops.iter().map(stop).collect(), ..Ramp::default() }
    }

    /// The colour at `x`, in Blender's order of single-precision steps.
    pub fn at(&self, x: f32) -> [f32; 4] {
        let s = &self.stops;
        let (first, last) = (s[0], s[s.len() - 1]);
        if self.interpolation == "CONSTANT" {
            return s.iter().rev().find(|e| x >= e.0).map_or(first.1, |e| e.1);
        }
        if x <= first.0 {
            return first.1;
        }
        let Some(i) = s.iter().position(|e| x < e.0) else {
            return last.1;
        };
        let (a, b) = (s[i - 1], s[i]);
        let mut f = (x - b.0) / (a.0 - b.0);
        if self.interpolation == "EASE" {
            f = 3.0 * (f * f) - 2.0 * (f * f) * f;
        }
        std::array::from_fn(|c| f * a.1[c] + (1.0 - f) * b.1[c])
    }

    fn json(&self) -> Value {
        assert!(
            self.color_mode == "RGB" && matches!(self.interpolation, "LINEAR" | "CONSTANT" | "EASE"),
            "a colour ramp's {} {} interpolation is not ported yet",
            self.color_mode,
            self.interpolation
        );
        json!({
            "interpolation": self.interpolation, "color_mode": self.color_mode,
            "hue_interpolation": self.hue_interpolation,
            "stops": self.stops.iter().map(|(p, c)| json!([p, c])).collect::<Vec<_>>(),
            "table": (0..257).map(|i| Val::V4(self.at(i as f32 / 256.0)).json()).collect::<Vec<_>>(),
        })
    }
}

#[derive(Clone)]
struct NodeRec {
    def: &'static Def,
    name: String,
    label: String,
    mute: bool,
    parent: Option<String>,
    group: Option<String>,
    image: Option<String>,
    props: Vec<Val>,
    ramp: Option<Ramp>,
    curves: Option<crate::curves::Curves>,
    inputs: Vec<Socket>,
    outputs: Vec<Socket>,
}

impl NodeRec {
    fn shown(&self) -> (u64, u64) {
        if self.inputs.len() != self.def.inputs.len() || self.outputs.len() != self.def.outputs.len() {
            return (u64::MAX, u64::MAX); // a group's sockets, or a group's own ends
        }
        let get = |k: &str| self.def.props.iter().position(|p| p.0 == k).map_or("", |i| self.props[i].text());
        let fits = |v: &&(&[&str], u64, u64)| self.def.by.iter().zip(v.0).all(|(k, w)| get(k) == *w);
        self.def.variants.iter().find(fits).map_or(self.def.shown, |v| (v.1, v.2))
    }
}

/// A driver on a node's socket, a setting or a custom property: the expression and what it reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Driver {
    pub path: String,
    pub index: i32,
    pub expression: String,
    /// (variable, the object it reads or None for the scene, data path)
    pub vars: Vec<(String, Option<String>, String)>,
}

impl Driver {
    /// The same, its expression reading the property `name` of `object` under that name.
    pub fn reading(mut self, name: &str, object: &str) -> Driver {
        self.vars.push((name.to_owned(), Some(object.to_owned()), format!("[\"{name}\"]")));
        self
    }
}

/// One socket of a node group's interface.
#[derive(Clone, Debug)]
pub struct Item {
    pub output: bool,
    pub socket_type: &'static str,
    pub socket: Socket,
}

#[derive(Default)]
struct Inner {
    nodes: Vec<NodeRec>,
    links: Vec<[u32; 4]>,
    taken: HashMap<String, u32>,
    items: Vec<Item>,
    drivers: Vec<Driver>,
}

/// A node tree being built.
#[derive(Default)]
pub struct Tree {
    inner: RefCell<Inner>,
    /// A single number given to a colour input means an opaque grey (else all four channels take it).
    pub opaque_grey: Cell<bool>,
}

/// A finished node group: its record, and what a group node needs to show its sockets.
#[derive(Clone, Debug)]
pub struct Group {
    pub name: String,
    pub items: Vec<Item>,
    pub tree: Value,
    pub drivers: Vec<Driver>,
}

impl Group {
    /// The record of `groups` in the bake.
    pub fn json(&self) -> Value {
        let side = |o: bool| if o { "OUTPUT" } else { "INPUT" };
        // outputs first, as Blender lists an interface
        let sides = [true, false].into_iter().flat_map(|o| self.items.iter().filter(move |i| i.output == o));
        let rows =
            sides.map(|i| json!([side(i.output), i.socket.name, i.socket.id, i.socket_type, i.socket.value.json()]));
        json!({"interface": rows.collect::<Vec<_>>(), "tree": self.tree, "keyed": []})
    }
}

/// A node of a [`Tree`].
#[derive(Clone, Copy)]
pub struct Node<'t> {
    tree: &'t Tree,
    id: u32,
}

impl<'t> Node<'t> {
    fn rec<R>(self, f: impl FnOnce(&mut NodeRec) -> R) -> R {
        f(&mut self.tree.inner.borrow_mut().nodes[self.id as usize])
    }

    /// An output by place or name.
    pub fn out(self, key: impl Key) -> Out {
        let i = self.rec(|n| {
            key.find(&n.outputs, n.shown().1).unwrap_or_else(|| panic!("{} has no output {}", n.def.idname, key.show()))
        });
        Out { node: self.id, socket: i as u16 }
    }

    /// Give an input a value or a link.
    pub fn set(self, key: impl Key, v: impl Into<In>) -> Node<'t> {
        let i = self.rec(|n| {
            key.find(&n.inputs, n.shown().0).unwrap_or_else(|| panic!("{} has no input {}", n.def.idname, key.show()))
        });
        let v: Val = match v.into() {
            In::Keep => return self,
            In::Link(o) => {
                self.tree.link(o, self.id, i as u32);
                return self;
            }
            In::Bool(v) => v.into(),
            In::Int(v) => v.into(),
            In::Num(v) => v.into(),
            In::V3(v) => v.into(),
            In::V4(v) => v.into(),
            In::Text(v) => v.into(),
        };
        let opaque = self.tree.opaque_grey.get();
        self.rec(|n| {
            let s = &mut n.inputs[i];
            s.value = fit(v, s.kind, opaque).unwrap_or_else(|v| {
                panic!("{} input {}: {v:?} does not fit a {} socket", n.def.idname, key.show(), s.kind)
            });
        });
        self
    }

    /// Set a Value or RGB node's own output.
    pub fn set_out(self, key: impl Key, v: impl Into<Val>) -> Node<'t> {
        let o = self.out(key);
        self.rec(|n| {
            let s = &mut n.outputs[o.socket as usize];
            s.value = fit(v.into(), s.kind, true).unwrap_or_else(|v| panic!("{v:?} does not fit a {} output", s.kind));
        });
        self
    }

    /// The object an Object Info node reads, by name.
    pub fn object(self, name: &str) -> Node<'t> {
        self.rec(|n| n.inputs[0].value = name.to_owned().into());
        self
    }

    /// The fields a Capture Attribute node keeps, by name, each with the kind of its sockets (`VALUE`, `VECTOR`, ...).
    pub fn captures(self, items: &[(&'static str, &'static str)]) -> Node<'t> {
        self.rec(|n| {
            for (i, &(name, kind)) in items.iter().enumerate() {
                let id = |of: &'static str| if i == 0 { of.into() } else { format!("{of}_{i}").into() };
                let zero = if kind == "VALUE" { Val::F(0.0) } else { Val::V3([0.0; 3]) };
                n.inputs.insert(i + 1, Socket { id: id("Value"), name: name.into(), kind, value: zero });
                n.outputs.insert(i + 1, Socket { id: id("Attribute"), name: name.into(), kind, value: Val::N });
            }
            n.props[0] = Val::I(items.len() as i64 - 1);
        });
        self
    }

    /// Set one of the node's settings.
    pub fn prop(self, name: &str, v: impl Into<Val>) -> Node<'t> {
        self.rec(|n| {
            let Some(i) = n.def.props.iter().position(|p| p.0 == name) else {
                panic!("{} has no setting {name:?}", n.def.idname)
            };
            n.props[i] = match (v.into(), &n.def.props[i].1) {
                (Val::I(i), Val::F(_)) => Val::F(i as f32),
                (Val::F(f), Val::I(_)) => Val::I(f as i64),
                (v, _) => v,
            };
        });
        self
    }

    /// Give the node a name of its own (made unique in the tree).
    pub fn named(self, name: &str) -> Node<'t> {
        let mut t = self.tree.inner.borrow_mut();
        let old = std::mem::take(&mut t.nodes[self.id as usize].name);
        t.taken.remove(&old);
        let new = t.unique(name);
        t.nodes[self.id as usize].name = new;
        drop(t);
        self
    }

    pub fn label(self, label: &str) -> Node<'t> {
        self.rec(|n| n.label = label.to_owned());
        self
    }

    pub fn image(self, name: &str) -> Node<'t> {
        self.rec(|n| n.image = Some(name.to_owned()));
        self.prop("image", name.to_owned())
    }

    pub fn ramp(self, ramp: Ramp) -> Node<'t> {
        self.rec(|n| n.ramp = Some(ramp));
        self
    }

    pub fn curves(self, curves: crate::curves::Curves) -> Node<'t> {
        self.rec(|n| n.curves = Some(curves));
        self
    }

    /// Blender's name for the node's type.
    pub fn idname(self) -> &'static str {
        self.rec(|n| n.def.idname)
    }

    /// What an input holds: its link, else its value (a number or a colour).
    pub fn input(self, key: impl Key) -> In {
        let (i, v) = self.rec(|n| {
            let i = key.find(&n.inputs, n.shown().0);
            let i = i.unwrap_or_else(|| panic!("{} has no input {}", n.def.idname, key.show()));
            (i, n.inputs[i].value.clone())
        });
        let links = &self.tree.inner.borrow().links;
        if let Some(l) = links.iter().find(|l| l[2] == self.id && l[3] as usize == i) {
            return In::Link(Out { node: l[0], socket: l[1] as u16 });
        }
        match v {
            Val::F(x) => In::Num(x.into()),
            Val::V3(x) => In::V3(x.map(f64::from)),
            Val::V4(x) => In::V4(x.map(f64::from)),
            Val::B(x) => In::Bool(x),
            Val::I(x) => In::Int(x),
            _ => In::Keep,
        }
    }

    pub fn name(self) -> String {
        self.rec(|n| n.name.clone())
    }
}

fn fit(v: Val, kind: &str, opaque: bool) -> Result<Val, Val> {
    use Val::*;
    Ok(match (kind, v) {
        ("VALUE", F(x)) => F(x),
        ("VALUE", I(x)) => F(x as f32),
        ("VALUE", B(x)) => F(f32::from(u8::from(x))),
        ("INT", I(x)) => I(x),
        ("INT", F(x)) if x.fract() == 0.0 => I(x as i64),
        ("BOOLEAN", B(x)) => B(x),
        ("VECTOR" | "ROTATION", F(x)) => V3([x; 3]),
        ("VECTOR" | "ROTATION", I(x)) => V3([x as f32; 3]),
        ("VECTOR" | "ROTATION", V3(x)) => V3(x),
        ("VECTOR", V4([x, y, z, _])) => V3([x, y, z]),
        ("RGBA", F(x)) => V4([x, x, x, if opaque { 1.0 } else { x }]),
        ("RGBA", I(x)) => V4([x as f32, x as f32, x as f32, if opaque { 1.0 } else { x as f32 }]),
        ("RGBA", V3([r, g, b])) => V4([r, g, b, 1.0]),
        ("RGBA", V4(x)) => V4(x),
        ("STRING" | "OBJECT" | "COLLECTION" | "MATERIAL" | "IMAGE", S(x)) => S(x),
        (_, v) => return Err(v),
    })
}

impl Inner {
    /// `name`, or `name.001`, `name.002`... when it is taken.
    fn unique(&mut self, name: &str) -> String {
        if !self.taken.contains_key(name) {
            self.taken.insert(name.to_owned(), 0);
            return name.to_owned();
        }
        let mut n = self.taken[name];
        loop {
            n += 1;
            let new = format!("{name}.{n:03}");
            if !self.taken.contains_key(&new) {
                self.taken.insert(name.to_owned(), n);
                self.taken.insert(new.clone(), 0);
                return new;
            }
        }
    }
}

impl Tree {
    pub fn new() -> Tree {
        Tree::default()
    }

    /// A new node of a type, by Blender's name for it.
    pub fn node(&self, idname: &str) -> Node<'_> {
        self.make(def(idname))
    }

    fn make(&self, def: &'static Def) -> Node<'_> {
        let idname = def.idname;
        let mut t = self.inner.borrow_mut();
        let name = t.unique(def.name);
        let (mut inputs, mut outputs) = (def.inputs.to_vec(), def.outputs.to_vec());
        let items = |out: bool| t.items.iter().filter(move |i| i.output == out).map(|i| i.socket.clone());
        match idname {
            "NodeGroupOutput" => inputs = items(true).chain(inputs).collect(),
            "NodeGroupInput" => outputs = items(false).chain(outputs).collect(),
            _ => {}
        }
        let rec = NodeRec {
            def,
            name,
            label: String::new(),
            mute: false,
            parent: None,
            group: None,
            image: None,
            props: def.props.iter().map(|p| p.1.clone()).collect(),
            ramp: (idname == "ShaderNodeValToRGB").then(Ramp::default),
            curves: (idname == "ShaderNodeFloatCurve").then(crate::curves::Curves::default),
            inputs,
            outputs,
        };
        t.nodes.push(rec);
        Node { tree: self, id: t.nodes.len() as u32 - 1 }
    }

    /// A named attribute of the geometry a geometry tree works on: `FLOAT`, `INT` or `FLOAT_VECTOR`.
    pub fn attribute(&self, name: &'static str, data_type: &'static str) -> Out {
        let n = self.node("GeometryNodeInputNamedAttribute").prop("data_type", data_type).set("Name", name);
        n.rec(|n| n.outputs[0].kind = match data_type {
            "FLOAT_VECTOR" => "VECTOR",
            "INT" => "INT",
            _ => "VALUE",
        });
        n.out(0)
    }

    /// A new node whose inputs are worked out before it is made (nodes are named and listed in the order they are made).
    pub fn with(&self, idname: &str, inputs: &[(At, In)]) -> Node<'_> {
        let n = self.node(idname);
        for &(k, v) in inputs {
            n.set(k, v);
        }
        n
    }

    /// The nodes there are now, in the order they were made.
    pub fn nodes(&self) -> impl Iterator<Item = Node<'_>> {
        let n = self.inner.borrow().nodes.len() as u32;
        (0..n).map(|id| Node { tree: self, id })
    }

    /// The node of a name.
    pub fn get(&self, name: &str) -> Node<'_> {
        self.find(name).unwrap_or_else(|| panic!("no node {name:?} in the tree"))
    }

    pub fn find(&self, name: &str) -> Option<Node<'_>> {
        let i = self.inner.borrow().nodes.iter().position(|n| n.name == name)?;
        Some(Node { tree: self, id: i as u32 })
    }

    /// A formula's node: `wgsl` holds `fn NAME(i0: f32, ...) -> vec4f` of the inputs in order, NAME standing for the name
    /// the shader gives it. Its outputs are Color and Value (the first number). mkr draws it; Blender has no such node.
    pub fn formula(&self, wgsl: String, inputs: impl IntoIterator<Item = (String, In)>) -> Node<'_> {
        static DEF: Def = Def {
            idname: "MkFormula",
            kind: "MK_FORMULA",
            name: "Formula",
            props: &[("wgsl", Val::N)],
            inputs: &[],
            outputs: &[
                Socket { id: Cow::Borrowed("Color"), name: Cow::Borrowed("Color"), kind: "RGBA", value: Val::N },
                Socket { id: Cow::Borrowed("Value"), name: Cow::Borrowed("Value"), kind: "VALUE", value: Val::N },
            ],
            shown: (u64::MAX, u64::MAX),
            by: &[],
            variants: &[],
            no_pass: 0,
        };
        let n = self.make(&DEF);
        let (names, values): (Vec<String>, Vec<In>) = inputs.into_iter().unzip();
        n.rec(|r| {
            r.props[0] = Val::from(wgsl);
            let socket = |name: String| Socket { id: name.clone().into(), name: name.into(), kind: "VALUE", value: Val::F(0.0) };
            r.inputs = names.into_iter().map(socket).collect();
        });
        for (i, v) in values.into_iter().enumerate() {
            n.set(i, v);
        }
        n
    }

    /// A node that shows `group`.
    pub fn group(&self, group: &Group) -> Node<'_> {
        let n = self.node("ShaderNodeGroup").prop("node_tree", group.name.clone());
        let side = |out: bool| group.items.iter().filter(|i| i.output == out).map(|i| i.socket.clone()).collect();
        n.rec(|r| {
            r.group = Some(group.name.clone());
            r.inputs = side(false);
            r.outputs = side(true);
        });
        n
    }

    /// Add a socket to this tree's own interface (a node group). Returns its place among the sockets of its side.
    pub fn socket(&self, name: &str, output: bool, socket_type: &'static str, default: impl Into<Val>) {
        let (kind, zero) = match socket_type {
            "NodeSocketFloat" => ("VALUE", Val::F(0.0)),
            "NodeSocketVector" => ("VECTOR", Val::V3([0.0; 3])),
            "NodeSocketColor" => ("RGBA", Val::V4([0.0, 0.0, 0.0, 1.0])),
            "NodeSocketInt" => ("INT", Val::I(0)),
            "NodeSocketBool" => ("BOOLEAN", Val::B(false)),
            "NodeSocketShader" => ("SHADER", Val::N),
            "NodeSocketGeometry" => ("GEOMETRY", Val::N),
            other => panic!("a group socket of type {other} is not ported yet"),
        };
        let value = match default.into() {
            Val::N => zero,
            v => fit(v, kind, true).unwrap_or_else(|v| panic!("{v:?} does not fit a {kind} socket")),
        };
        let mut t = self.inner.borrow_mut();
        let socket =
            Socket { id: format!("Socket_{}", t.items.len()).into(), name: name.to_owned().into(), kind, value };
        for n in &mut t.nodes {
            let side = match (n.def.idname, output) {
                ("NodeGroupOutput", true) => &mut n.inputs,
                ("NodeGroupInput", false) => &mut n.outputs,
                _ => continue,
            };
            side.insert(side.len() - 1, socket.clone());
        }
        t.items.push(Item { output, socket_type, socket });
    }

    fn link(&self, from: Out, node: u32, socket: u32) {
        let mut t = self.inner.borrow_mut();
        if !MULTI.contains(&t.nodes[node as usize].def.idname) {
            t.links.retain(|l| l[2] != node || l[3] != socket);
        }
        t.links.push([from.node, from.socket.into(), node, socket]);
    }

    pub fn drive(&self, driver: Driver) {
        self.inner.borrow_mut().drivers.push(driver);
    }

    pub fn drivers(&self) -> Vec<Driver> {
        self.inner.borrow().drivers.clone()
    }

    /// Close a node group under `name`.
    pub fn into_group(self, name: &str) -> Group {
        let tree = self.json();
        let t = self.inner.into_inner();
        Group { name: name.to_owned(), items: t.items, tree, drivers: t.drivers }
    }

    /// The images the tree names.
    pub fn images(&self) -> Vec<String> {
        self.inner.borrow().nodes.iter().filter_map(|n| n.image.clone()).collect()
    }

    /// The tree's record.
    pub fn json(&self) -> Value {
        let t = self.inner.borrow();
        let shown: Vec<(u64, u64)> = t.nodes.iter().map(NodeRec::shown).collect();
        let mut linked = vec![(0u64, 0u64); t.nodes.len()];
        let mut links = Vec::with_capacity(t.links.len());
        for &[a, o, b, i] in &t.links {
            let (a, b) = (a as usize, b as usize);
            if shown[a].1 >> o & 1 == 1 && shown[b].0 >> i & 1 == 1 {
                linked[a].1 |= 1 << o;
                linked[b].0 |= 1 << i;
                let (from, to) = (&t.nodes[a], &t.nodes[b]);
                links.push(json!([from.name, from.outputs[o as usize].id, to.name, to.inputs[i as usize].id]));
            }
        }
        let nodes = t.nodes.iter().zip(shown.iter().zip(&linked)).map(|(n, (&s, &l))| node_json(n, s, l));
        json!({"nodes": nodes.collect::<Vec<_>>(), "links": links})
    }
}

const MULTI: [&str; 1] = ["GeometryNodeJoinGeometry"];

fn node_json(n: &NodeRec, shown: (u64, u64), linked: (u64, u64)) -> Value {
    let keeps = matches!(n.def.kind, "VALUE" | "RGB" | "NORMAL");
    let socket = |s: &Socket, i: usize, shown: u64, linked: u64, value: bool| {
        json!({
            "identifier": s.id, "name": s.name, "type": s.kind, "enabled": shown >> i & 1 == 1,
            "linked": linked >> i & 1 == 1, "value": if value { s.value.json() } else { Value::Null },
        })
    };
    let props: Map<String, Value> =
        n.def.props.iter().zip(&n.props).map(|((k, _), v)| (k.to_string(), v.json())).collect();
    let inputs = n.inputs.iter().enumerate().map(|(i, s)| socket(s, i, shown.0, linked.0, true));
    let outputs = n.outputs.iter().enumerate().map(|(i, s)| socket(s, i, shown.1, linked.1, keeps));
    json!({
        "name": n.name, "type": n.def.kind, "bl_idname": n.def.idname, "label": n.label, "mute": n.mute,
        "parent": n.parent, "group": n.group, "image": n.image, "props": props,
        "ramp": n.ramp.as_ref().map(Ramp::json), "curves": n.curves.as_ref().map(|c| c.json()),
        "inputs": inputs.collect::<Vec<_>>(), "outputs": outputs.collect::<Vec<_>>(),
        "internal_links": passes(n, shown, linked),
    })
}

/// Which input a muted node hands to each used output: one of the kinds the output takes, a linked one before one that
/// is not, then the nearest kind, then the first.
fn passes(n: &NodeRec, shown: (u64, u64), linked: (u64, u64)) -> Vec<Value> {
    let mut out = Vec::new();
    for (_, s) in n.outputs.iter().enumerate().filter(|(o, _)| linked.1 >> o & 1 == 1) {
        let takes: &[&str] = match s.kind {
            "VALUE" => &["VALUE", "INT", "BOOLEAN", "RGBA", "VECTOR"],
            "VECTOR" => &["VECTOR", "VALUE", "INT", "BOOLEAN"],
            "RGBA" => &["RGBA", "VALUE", "INT", "BOOLEAN"],
            "SHADER" => &["SHADER"],
            "GEOMETRY" => &["GEOMETRY"],
            "MATRIX" => &["MATRIX"],
            "ROTATION" => &["ROTATION", "VECTOR"],
            _ => &[],
        };
        let best = (0..n.inputs.len())
            .filter(|i| (shown.0 & !n.def.no_pass) >> i & 1 == 1)
            .filter_map(|i| {
                let rank = takes.iter().position(|t| *t == n.inputs[i].kind)?;
                Some((linked.0 >> i & 1 == 0, rank, i))
            })
            .min();
        if let Some((_, _, i)) = best {
            out.push(json!([n.inputs[i].id, s.id]));
        }
    }
    out
}
