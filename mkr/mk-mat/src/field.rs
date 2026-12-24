//! Printed surfaces as formulas: scalar fields and colours over the point (x, y) of a flat design, written once as an
//! expression and compiled to shader nodes (`props/bedroom_decor_field.py`, `props/bedroom_decor_nodes.py`).
//!
//! A [`Field`] keeps every expression once (the same formula is the same node, so shared parts become shared shader
//! nodes); an [`Ex`] is a number of it, an [`Ink`] a colour. Numbers mix freely with expressions and constants fold.
//! Colours are recipes of palette slots; `paper` and `ink` name the brightest and the darkest neutral slot, so a design
//! keeps its contrast on a light palette. Grade A: the graph is the Python's, node for node.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ops::{Add, Div, Mul, Neg, Sub};

use mk_base::np::py_round;
use mk_base::palette::{self, PALETTES};
use mk_base::table::Table;
use crate::cafe_colors::{TILT, Tilt};
use crate::graph::{In, Out, Ramp, Tree};
use crate::ins;
use crate::kit::{Kit as Mats, principled, ramp as colour_ramp};
use crate::material::Mat;

/// A number by its bits, so an expression can be looked up.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Num(u64);

impl From<f64> for Num {
    fn from(v: f64) -> Num {
        Num((v + 0.0).to_bits()) // -0 is 0
    }
}
impl Num {
    fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}
/// A setting as an expression keeps it: nine decimals.
fn nine(v: f64) -> Num {
    py_round(v, 9).into()
}

/// A colour: palette slots by weight, then scaled and turned.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Recipe {
    weights: Vec<(&'static str, Num)>,
    k: Num,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Op {
    Const(Num),
    X,
    Y,
    /// A Math node by its operation; its last setting (`PINGPONG`'s scale).
    Math(&'static str, Option<Num>),
    /// From, to, smooth.
    Remap([Num; 4], bool),
    Ramp(Vec<(Num, Num)>, &'static str),
    /// Place, turn, scale; the output.
    Frame([Num; 5], u8),
    Length,
    Dot([Num; 2]),
    Recipe(Recipe),
    Blend(&'static str),
    ColourRamp(Vec<(Num, Recipe)>, &'static str),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Term {
    op: Op,
    args: Vec<u32>,
}

/// Every expression of one design.
#[derive(Default)]
pub struct Field {
    all: RefCell<(Vec<Term>, HashMap<Term, u32>)>,
    /// The colourway in force: slots that stand in for slots.
    pub swaps: Cell<&'static [(&'static str, &'static str)]>,
}

/// A number at every point.
#[derive(Clone, Copy)]
pub struct Ex<'f> {
    f: &'f Field,
    id: u32,
}
/// A colour at every point.
#[derive(Clone, Copy)]
pub struct Ink<'f> {
    f: &'f Field,
    id: u32,
}
/// A point of a design, or of a frame placed on it.
pub type P<'f> = [Ex<'f>; 2];

/// A number or an expression.
pub trait Term1<'f>: Copy {
    fn ex(self, f: &'f Field) -> Ex<'f>;
}
impl<'f> Term1<'f> for Ex<'f> {
    fn ex(self, _: &'f Field) -> Ex<'f> {
        self
    }
}
impl<'f> Term1<'f> for f64 {
    fn ex(self, f: &'f Field) -> Ex<'f> {
        f.scalar(Op::Const(nine(self)), &[])
    }
}

impl Field {
    fn put(&self, op: Op, args: &[u32]) -> u32 {
        let (terms, known) = &mut *self.all.borrow_mut();
        let t = Term { op, args: args.to_vec() };
        *known.entry(t).or_insert_with_key(|t| {
            terms.push(t.clone());
            terms.len() as u32 - 1
        })
    }
    /// A term by the names and settings of the Python's expressions (`attrs`: a list): its number.
    pub fn term(&self, colour: bool, op: &str, args: &[u32], attrs: &serde_json::Value, out: u8) -> anyhow::Result<u32> {
        use serde_json::Value as J;
        let bad = || anyhow::anyhow!("the settings of {op} are not what it has: {attrs}");
        let at = |i: usize| attrs.get(i).ok_or_else(bad);
        let num = |i: usize| -> anyhow::Result<Num> { Ok(at(i)?.as_f64().ok_or_else(bad)?.into()) };
        let recipe = |v: &J| -> anyhow::Result<Recipe> {
            let [w, k, hue, chroma] = &v.as_array().ok_or_else(bad)?[..] else { return Err(bad()) };
            anyhow::ensure!(hue.as_f64() == Some(0.0) && chroma.as_f64() == Some(1.0), "a recipe of this pattern is not turned in hue or chroma");
            let weights = w.as_array().ok_or_else(bad)?.iter().map(|w| {
                let (s, v) = (w[0].as_str().ok_or_else(bad)?, w[1].as_f64().ok_or_else(bad)?);
                let dawn = PALETTES[0].1.iter().map(|s| s.0).chain(["paper", "ink"]);
                Ok((dawn.into_iter().find(|n| *n == s).ok_or_else(|| anyhow::anyhow!("no palette slot is called {s}"))?, v.into()))
            }).collect::<anyhow::Result<_>>()?;
            Ok(Recipe { weights, k: k.as_f64().ok_or_else(bad)?.into() })
        };
        let interp = |v: &J| ["LINEAR", "CONSTANT", "EASE"].into_iter().find(|n| Some(*n) == v.as_str()).ok_or_else(bad);
        let stops = |v: &J| v.as_array().cloned().ok_or_else(bad);
        let of = match (colour, op) {
            (true, "const") => Op::Recipe(recipe(attrs)?),
            (true, "ramp") => Op::ColourRamp(stops(at(0)?)?.iter().map(|s| Ok((s[0].as_f64().ok_or_else(bad)?.into(), recipe(&s[1])?))).collect::<anyhow::Result<_>>()?, interp(at(1)?)?),
            (true, op) => Op::Blend(match op {
                "mix" => "MIX",
                "add" => "ADD",
                "screen" => "SCREEN",
                "mul" => "MULTIPLY",
                _ => anyhow::bail!("no colour is made by {op}"),
            }),
            (_, "const") => Op::Const(num(0)?),
            (_, "x") => Op::X,
            (_, "y") => Op::Y,
            (_, "pingpong") => Op::Math("PINGPONG", Some(num(0)?)),
            (_, "remap") => Op::Remap([num(0)?, num(1)?, num(2)?, num(3)?], at(4)?.as_bool().ok_or_else(bad)?),
            (_, "ramp") => Op::Ramp(stops(at(0)?)?.iter().map(|s| Ok((s[0].as_f64().ok_or_else(bad)?.into(), s[1].as_f64().ok_or_else(bad)?.into()))).collect::<anyhow::Result<_>>()?, interp(at(1)?)?),
            (_, "xf") => Op::Frame([num(0)?, num(1)?, num(2)?, num(3)?, num(4)?], out),
            (_, "len2") => Op::Length,
            (_, "dot2") => Op::Dot([num(0)?, num(1)?]),
            (_, op) => Op::Math(match op {
                "add" => "ADD",
                "sub" => "SUBTRACT",
                "mul" => "MULTIPLY",
                "div" => "DIVIDE",
                "min" => "MINIMUM",
                "max" => "MAXIMUM",
                "mod" => "FLOORED_MODULO",
                "pow" => "POWER",
                "abs" => "ABSOLUTE",
                "sqrt" => "SQRT",
                "sin" => "SINE",
                "cos" => "COSINE",
                "fract" => "FRACT",
                "floor" => "FLOOR",
                "atan2" => "ARCTAN2",
                _ => anyhow::bail!("no number is made by {op}"),
            }, None),
        };
        Ok(self.put(of, args))
    }
    /// The colour a term's number stands for.
    pub fn ink(&self, id: u32) -> Ink<'_> {
        Ink { f: self, id }
    }
    /// The number that a term is.
    pub fn number(&self, id: u32) -> Ex<'_> {
        Ex { f: self, id }
    }
    fn scalar(&self, op: Op, args: &[u32]) -> Ex<'_> {
        Ex { f: self, id: self.put(op, args) }
    }
    /// The point itself.
    pub fn point(&self) -> P<'_> {
        [self.scalar(Op::X, &[]), self.scalar(Op::Y, &[])]
    }
    pub fn c(&self, v: f64) -> Ex<'_> {
        v.ex(self)
    }
    /// A colour in the colourway in force.
    pub fn col(&self, w: &[(&'static str, f64)]) -> Ink<'_> {
        self.col_k(1.0, w)
    }
    /// The same, its light scaled by `k`.
    pub fn col_k(&self, k: f64, w: &[(&'static str, f64)]) -> Ink<'_> {
        let swaps = self.swaps.get();
        let w: Vec<_> = w.iter().map(|&(s, v)| (swaps.iter().find(|x| x.0 == s).map_or(s, |x| x.1), v)).collect();
        self.recipe(k, &w)
    }
    /// A colour of these very slots, whatever the colourway.
    pub fn fixed(&self, w: &[(&'static str, f64)]) -> Ink<'_> {
        self.recipe(1.0, w)
    }
    fn recipe(&self, k: f64, w: &[(&'static str, f64)]) -> Ink<'_> {
        let mut weights: Vec<(&'static str, f64)> = Vec::with_capacity(w.len());
        for &(s, v) in w {
            match weights.iter_mut().find(|x| x.0 == s) {
                Some(x) => x.1 += v,
                None => weights.push((s, v)),
            }
        }
        weights.sort_unstable_by_key(|x| x.0);
        let weights = weights.into_iter().map(|(s, v)| (s, v.into())).collect();
        Ink { f: self, id: self.put(Op::Recipe(Recipe { weights, k: k.into() }), &[]) }
    }
    /// The largest of several masks, reduced as a balanced tree.
    pub fn union<'f>(&'f self, masks: impl IntoIterator<Item = Ex<'f>>) -> Ex<'f> {
        let mut m: Vec<Ex> = masks.into_iter().collect();
        while m.len() > 1 {
            m = m.chunks(2).map(|c| if let [a, b] = c { a.max(*b) } else { c[0] }).collect();
        }
        m[0]
    }
}

impl<'f> Ex<'f> {
    fn value(self) -> Option<f64> {
        match self.f.all.borrow().0[self.id as usize].op {
            Op::Const(v) => Some(v.get()),
            _ => None,
        }
    }
    fn two(self, op: &'static str, b: Ex<'f>, fold: fn(f64, f64) -> f64) -> Ex<'f> {
        let mut a = self;
        let mut b = b;
        match (a.value(), b.value()) {
            (Some(x), Some(y)) => return self.f.c(fold(x, y)),
            // a constant goes second where the order does not matter
            (Some(_), None) if matches!(op, "ADD" | "MULTIPLY" | "MINIMUM" | "MAXIMUM") => std::mem::swap(&mut a, &mut b),
            _ => {}
        }
        self.f.scalar(Op::Math(op, None), &[a.id, b.id])
    }
    fn one(self, op: &'static str, fold: fn(f64) -> f64) -> Ex<'f> {
        match self.value() {
            Some(v) => self.f.c(fold(v)),
            None => self.f.scalar(Op::Math(op, None), &[self.id]),
        }
    }
    pub fn min(self, b: impl Term1<'f>) -> Ex<'f> {
        self.two("MINIMUM", b.ex(self.f), f64::min)
    }
    pub fn max(self, b: impl Term1<'f>) -> Ex<'f> {
        self.two("MAXIMUM", b.ex(self.f), f64::max)
    }
    pub fn abs(self) -> Ex<'f> {
        self.one("ABSOLUTE", f64::abs)
    }
    pub fn sqrt(self) -> Ex<'f> {
        self.one("SQRT", |v| v.max(0.0).sqrt())
    }
    pub fn sin(self) -> Ex<'f> {
        self.one("SINE", f64::sin)
    }
    pub fn fract(self) -> Ex<'f> {
        self.one("FRACT", |v| v - v.floor())
    }
    pub fn floor(self) -> Ex<'f> {
        self.one("FLOOR", f64::floor)
    }
    pub fn atan2(self, x: Ex<'f>) -> Ex<'f> {
        self.two("ARCTAN2", x, f64::atan2)
    }
    /// A triangle wave in 0..scale, its period twice that.
    pub fn pingpong(self, scale: f64) -> Ex<'f> {
        self.f.scalar(Op::Math("PINGPONG", Some(nine(scale))), &[self.id])
    }
    fn mapped(self, m: [f64; 4], smooth: bool) -> Ex<'f> {
        self.f.scalar(Op::Remap(m.map(nine), smooth), &[self.id])
    }
    /// 0 where it is `a`, 1 where it is `b` (which may be the smaller), held outside.
    pub fn from_to(self, a: f64, b: f64) -> Ex<'f> {
        self.mapped([a, b, 0.0, 1.0], false)
    }
    /// [`Ex::from_to`] with soft ends.
    pub fn eased(self, a: f64, b: f64) -> Ex<'f> {
        self.mapped([a, b, 0.0, 1.0], true)
    }
    /// `from` where it is `a`, `to` where it is `b`, held outside.
    pub fn remap(self, a: f64, b: f64, from: f64, to: f64) -> Ex<'f> {
        self.mapped([a, b, from, to], false)
    }
    pub fn remap_eased(self, a: f64, b: f64, from: f64, to: f64) -> Ex<'f> {
        self.mapped([a, b, from, to], true)
    }
    /// A lookup table over 0..1: a colour ramp's 257 points, so no sharp structure in it. `interp`: `LINEAR`, `CONSTANT`.
    pub fn table(self, stops: &[(f64, f64)], interp: &'static str) -> Ex<'f> {
        self.f.scalar(Op::Ramp(stops.iter().map(|(p, v)| (nine(*p), nine(*v))).collect(), interp), &[self.id])
    }
    /// A colour ramp over 0..1; its stops are recipes.
    pub fn inks(self, stops: &[(f64, Ink<'f>)], interp: &'static str) -> Ink<'f> {
        let recipe = |i: &Ink| match &self.f.all.borrow().0[i.id as usize].op {
            Op::Recipe(r) => r.clone(),
            _ => panic!("a colour ramp's stop is a mixed colour"),
        };
        let stops = stops.iter().map(|(p, c)| (nine(*p), recipe(c))).collect();
        Ink { f: self.f, id: self.f.put(Op::ColourRamp(stops, interp), &[self.id]) }
    }
}

/// A point in the frame placed at (x, y), turned by degrees anticlockwise and scaled.
pub fn framed<'f>(p: P<'f>, x: f64, y: f64, deg: f64, scale: [f64; 2]) -> P<'f> {
    let at = [x, y, deg.to_radians(), scale[0], scale[1]].map(nine);
    [0, 1].map(|o| p[0].f.scalar(Op::Frame(at, o), &[p[0].id, p[1].id]))
}
pub fn at<'f>(p: P<'f>, x: f64, y: f64, deg: f64) -> P<'f> {
    framed(p, x, y, deg, [1.0; 2])
}
/// How far a point is from its frame's origin.
pub fn len<'f>([x, y]: P<'f>) -> Ex<'f> {
    x.f.scalar(Op::Length, &[x.id, y.id])
}
pub fn dot<'f>([x, y]: P<'f>, a: f64, b: f64) -> Ex<'f> {
    x.f.scalar(Op::Dot([nine(a), nine(b)]), &[x.id, y.id])
}

fn plus<'f>(a: Ex<'f>, b: Ex<'f>) -> Ex<'f> {
    match (a.value(), b.value()) {
        (_, Some(0.0)) => a,
        (Some(0.0), _) => b,
        _ => a.two("ADD", b, |p, q| p + q),
    }
}
fn minus<'f>(a: Ex<'f>, b: Ex<'f>) -> Ex<'f> {
    if b.value() == Some(0.0) { a } else { a.two("SUBTRACT", b, |p, q| p - q) }
}
fn times<'f>(a: Ex<'f>, b: Ex<'f>) -> Ex<'f> {
    match (a.value(), b.value()) {
        (Some(1.0), _) => b,
        (Some(0.0), _) | (_, Some(0.0)) => a.f.c(0.0),
        (_, Some(1.0)) => a,
        _ => a.two("MULTIPLY", b, |p, q| p * q),
    }
}
fn over<'f>(a: Ex<'f>, b: Ex<'f>) -> Ex<'f> {
    if b.value() == Some(1.0) { a } else { a.two("DIVIDE", b, |p, q| if q == 0.0 { 0.0 } else { p / q }) }
}
macro_rules! operators { ($($trait:ident $name:ident $f:ident),*) => { $(
    impl<'f> $trait<Ex<'f>> for Ex<'f> {
        type Output = Ex<'f>;
        fn $name(self, b: Ex<'f>) -> Ex<'f> { $f(self, b) }
    }
    impl<'f> $trait<f64> for Ex<'f> {
        type Output = Ex<'f>;
        fn $name(self, b: f64) -> Ex<'f> { $f(self, self.f.c(b)) }
    }
    impl<'f> $trait<Ex<'f>> for f64 {
        type Output = Ex<'f>;
        fn $name(self, b: Ex<'f>) -> Ex<'f> { $f(b.f.c(self), b) }
    }
)* } }
operators!(Add add plus, Sub sub minus, Mul mul times, Div div over);
impl<'f> Neg for Ex<'f> {
    type Output = Ex<'f>;
    fn neg(self) -> Ex<'f> {
        self * -1.0
    }
}

impl<'f> Ink<'f> {
    fn blend(self, op: &'static str, b: Ink<'f>, t: Ex<'f>) -> Ink<'f> {
        Ink { f: self.f, id: self.f.put(Op::Blend(op), &[self.id, b.id, t.id]) }
    }
    /// This colour with `fill` painted over it through the mask `t`.
    pub fn over(self, fill: Ink<'f>, t: impl Term1<'f>) -> Ink<'f> {
        let t = t.ex(self.f);
        match t.value() {
            Some(v) if v <= 0.0 => self,
            Some(v) if v >= 1.0 => fill,
            _ => self.blend("MIX", fill, t),
        }
    }
    /// Light of this colour added through the mask `t`.
    pub fn lit(self, light: Ink<'f>, t: Ex<'f>) -> Ink<'f> {
        self.blend("ADD", light, t)
    }
}

// ------------------------------------------------------------------------------------------------ colours
/// The palette with its two roles: `paper` the brightest and `ink` the darkest of the neutral slots.
pub struct Roles<'m> {
    mats: &'m Mats,
    paper: &'static str,
    ink: &'static str,
}

impl<'m> Roles<'m> {
    pub fn new(mats: &'m Mats, slots: &Table) -> anyhow::Result<Roles<'m>> {
        let dawn = PALETTES.iter().find(|p| p.0 == "rose-pine-dawn").expect("a palette of ours").1;
        let mut light = Vec::with_capacity(4);
        for s in ["text", "base", "surface", "overlay"] {
            let own = dawn.iter().find(|x| x.0 == s).expect("a slot of ours").1;
            let [r, g, b] = palette::linear(slots.get(s).and_then(|v| v.as_str()).unwrap_or(own))?;
            light.push((s, 0.2126 * r + 0.7152 * g + 0.0722 * b));
        }
        // the first of equals, `paper` asking text first and `ink` base
        let paper = light.iter().fold(light[0], |a, b| if b.1 > a.1 { *b } else { a }).0;
        light.rotate_left(1);
        let ink = light.iter().fold(light[0], |a, b| if b.1 < a.1 { *b } else { a }).0;
        Ok(Roles { mats, paper, ink })
    }
    /// A blend of slots and roles, scaled by `k`: linear RGBA.
    fn scaled(&self, w: &[(&str, f64)], k: f64) -> [f64; 4] {
        let w: Vec<(&str, f64)> = w.iter().map(|&(s, v)| (match s { "paper" => self.paper, "ink" => self.ink, _ => s }, v)).collect();
        let [r, g, b, _] = self.mats.blend_with(&w, Tilt { k, ..TILT });
        [r, g, b, 1.0]
    }
    pub fn blend(&self, w: &[(&str, f64)]) -> [f64; 4] {
        self.scaled(w, 1.0)
    }
    fn of(&self, r: &Recipe) -> [f64; 4] {
        let w: Vec<(&str, f64)> = r.weights.iter().map(|(s, v)| (*s, v.get())).collect();
        self.scaled(&w, r.k.get())
    }
}

// ------------------------------------------------------------------------------------------------ shader nodes
/// Writes expressions of one design as nodes of one material.
struct Compiler<'a> {
    nb: &'a Tree,
    roles: &'a Roles<'a>,
    field: &'a Field,
    /// The design's coordinates.
    point: [Out; 2],
    done: HashMap<u32, In>,
    /// (x, y) packed as a vector, and the frames' two nodes.
    packs: HashMap<[u32; 2], Out>,
    frames: HashMap<(Vec<u32>, [Num; 5]), (Out, [Out; 2])>,
}

impl Compiler<'_> {
    /// The output of an expression, with every node it needs (dependencies first).
    fn socket(&mut self, root: u32) -> Out {
        let terms = &self.field.all.borrow().0;
        let (mut seen, mut stack) = (HashSet::new(), vec![(root, false)]);
        while let Some((id, ready)) = stack.pop() {
            if ready {
                if !self.done.contains_key(&id) {
                    let v = self.write(&terms[id as usize], terms);
                    self.done.insert(id, v);
                }
            } else if seen.insert(id) {
                stack.push((id, true));
                stack.extend(terms[id as usize].args.iter().rev().filter(|a| !seen.contains(a)).map(|a| (*a, false)));
            }
        }
        match self.done[&root] {
            In::Num(v) => self.nb.node("ShaderNodeValue").set_out(0, v).out(0),
            In::V4(c) => self.nb.node("ShaderNodeRGB").set_out(0, c).out(0),
            In::Link(o) => o,
            v => unreachable!("an expression is a number, a colour or a link, not {v:?}"),
        }
    }
    /// The vector (x, y, 0): a frame's own output when the two are its outputs.
    fn pack(&mut self, args: &[u32], terms: &[Term]) -> Out {
        let [a, b] = [args[0], args[1]];
        if let (Op::Frame(p, 0), Op::Frame(q, 1)) = (&terms[a as usize].op, &terms[b as usize].op) {
            if p == q && terms[a as usize].args == terms[b as usize].args {
                return self.frames[&(terms[a as usize].args.clone(), *p)].0;
            }
        }
        *self.packs.entry([a, b]).or_insert_with(|| self.nb.node("ShaderNodeCombineXYZ").set(0, self.done[&a]).set(1, self.done[&b]).out(0))
    }
    fn write(&mut self, t: &Term, terms: &[Term]) -> In {
        let nb = self.nb;
        let arg = |c: &Self, i: usize| c.done[&t.args[i]];
        let out: Out = match &t.op {
            Op::Const(v) => return v.get().into(),
            Op::Recipe(r) => return self.roles.of(r).into(),
            Op::X => self.point[0],
            Op::Y => self.point[1],
            Op::Math(op, last) => {
                let mut n = nb.node("ShaderNodeMath").prop("operation", *op);
                for i in 0..t.args.len() {
                    n = n.set(i, arg(self, i));
                }
                if let Some(v) = last { n.set(1, v.get()) } else { n }.out(0)
            }
            Op::Remap(m, smooth) => {
                let mut n = nb.node("ShaderNodeMapRange").prop("clamp", true).prop("interpolation_type", if *smooth { "SMOOTHSTEP" } else { "LINEAR" });
                n = n.set(0, arg(self, 0));
                for (i, v) in m.iter().enumerate() {
                    n = n.set(i + 1, v.get());
                }
                n.out(0)
            }
            Op::Ramp(stops, interp) => {
                let v = |s: &(Num, Num)| s.1.get();
                let (lo, hi) = stops.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), s| (a.min(v(s)), b.max(v(s))));
                if hi - lo <= 1e-12 {
                    return lo.into();
                }
                let fac = arg(self, 0);
                let n = nb.node("ShaderNodeValToRGB").ramp(ramp(stops.iter().map(|s| (s.0.get(), [(v(s) - lo) / (hi - lo); 4])), interp)).set(0, fac);
                let o = n.out("Alpha");
                if lo == 0.0 && hi == 1.0 {
                    o
                } else {
                    nb.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(0, o).set(1, hi - lo).set(2, lo).out(0)
                }
            }
            Op::Frame(p, o) => {
                let key = (t.args.clone(), *p);
                if !self.frames.contains_key(&key) {
                    // each node stands before the one that feeds it, as in the original's graphs
                    let m = nb.node("ShaderNodeMapping").prop("vector_type", "TEXTURE");
                    let v = self.pack(&t.args, terms);
                    let [x, y, turn, sx, sy] = p.map(Num::get);
                    let m = m.set(0, v).set("Location", [x, y, 0.0])
                        .set("Rotation", [0.0, 0.0, turn]).set("Scale", [sx, sy, 1.0]).out(0);
                    let s = nb.node("ShaderNodeSeparateXYZ").set(0, m);
                    self.frames.insert(key.clone(), (m, [s.out(0), s.out(1)]));
                }
                self.frames[&key].1[*o as usize]
            }
            Op::Length => {
                let n = nb.node("ShaderNodeVectorMath").prop("operation", "LENGTH");
                n.set(0, self.pack(&t.args, terms)).out("Value")
            }
            Op::Dot(n) => {
                let d = nb.node("ShaderNodeVectorMath").prop("operation", "DOT_PRODUCT");
                d.set(0, self.pack(&t.args, terms)).set(1, [n[0].get(), n[1].get(), 0.0]).out("Value")
            }
            Op::Blend(op) => {
                let n = nb.node("ShaderNodeMixRGB").prop("blend_type", *op).prop("use_clamp", false);
                n.set(0, arg(self, 2)).set(1, arg(self, 0)).set(2, arg(self, 1)).out(0)
            }
            Op::ColourRamp(stops, interp) => {
                let n = nb.node("ShaderNodeValToRGB").ramp(ramp(stops.iter().map(|(p, r)| (p.get(), self.roles.of(r))), interp));
                n.set(0, arg(self, 0)).out("Color")
            }
        };
        out.into()
    }
}

/// A colour ramp; each stop at least a hair after the one before.
fn ramp(stops: impl Iterator<Item = (f64, [f64; 4])>, interpolation: &'static str) -> Ramp {
    let mut out: Vec<(f32, [f32; 4])> = Vec::new();
    for (p, c) in stops {
        let p = out.last().map_or(p, |l| p.max(l.0 as f64 + 1e-6));
        out.push((p as f32, c.map(|v| v as f32)));
    }
    assert!(out.len() <= 32, "colour ramp with {} stops (Blender allows 32)", out.len());
    Ramp { interpolation, stops: out, ..Ramp::default() }
}

fn compiler<'a>(nb: &'a Tree, roles: &'a Roles<'a>, field: &'a Field, point: [Out; 2]) -> Compiler<'a> {
    Compiler { nb, roles, field, point, done: HashMap::new(), packs: HashMap::new(), frames: HashMap::new() }
}

/// A finished sheet: the print on its paper.
pub struct Sheet<'f> {
    pub albedo: Ink<'f>,
    pub rough: Ex<'f>,
    pub spec: Ex<'f>,
    /// -1 in a crease's groove, 0 elsewhere.
    pub height: Ex<'f>,
    pub alpha: Ex<'f>,
}

/// The printed sheet's material: the design's coordinates come from the sheet's UV, the printed area (the sheet less
/// `margin` all round) one high; over the print a warm cast, the paper's fibres (colour and bump), the creases' relief.
pub fn poster_material(roles: &Roles, name: &str, field: &Field, sheet: &Sheet, [w, h]: [f64; 2], margin: f64) -> Mat {
    let m = roles.mats.new_mat(name);
    let nb: &Tree = &m;
    let out = m.get("Material Output");
    let uv = nb.node("ShaderNodeTexCoord").out("UV");
    let s = h - 2.0 * margin;
    let place = nb.node("ShaderNodeMapping").prop("vector_type", "TEXTURE").set("Location", [0.5, 0.5, 0.0]).set("Scale", [s / w, s / h, 1.0]).set("Vector", uv);
    let xy = nb.node("ShaderNodeSeparateXYZ").set(0, place.out(0));
    let mut c = compiler(nb, roles, field, [xy.out("X"), xy.out("Y")]);
    let albedo = c.socket(sheet.albedo.id);
    let [rough, spec, height, alpha] = [sheet.rough, sheet.spec, sheet.height, sheet.alpha].map(|e| c.socket(e.id));
    let mm = nb.node("ShaderNodeMapping").set("Scale", [w * 1000.0, h * 1000.0, 1.0]).set("Vector", uv);
    let fibre = nb.with("ShaderNodeTexNoise", ins!["Scale" => 1.3, "Detail" => 7.0, "Roughness" => 0.65]).set("Vector", mm.out(0)).out("Fac");
    // neutral shading, not palette colours: a faint warm cast of the paper and the lightness of its fibres
    let grain = colour_ramp(nb, &[(0.30, [0.955, 0.95, 0.94, 1.0]), (0.70, [1.0; 4])], "LINEAR").set("Fac", fibre).out("Color");
    let warm = nb.node("ShaderNodeMixRGB").prop("blend_type", "MULTIPLY").set("Fac", 1.0).set("Color2", [1.0, 0.985, 0.955, 1.0]).set("Color1", albedo);
    let print = nb.node("ShaderNodeMixRGB").prop("blend_type", "MULTIPLY").set("Fac", 1.0).set("Color1", warm.out("Color")).set("Color2", grain);
    let relief = nb.node("ShaderNodeMath").prop("operation", "MULTIPLY_ADD").set(1, 1.5).set(0, height).set(2, fibre).out(0);
    let bump = nb.with("ShaderNodeBump", ins!["Strength" => 0.3, "Distance" => 0.0005]).set("Height", relief).out("Normal");
    let b = principled(nb, out, ins!["Sheen Weight" => 0.05, "Sheen Roughness" => 0.6]);
    b.set("Base Color", print.out("Color")).set("Roughness", rough).set("Specular IOR Level", spec).set("Alpha", alpha).set("Normal", bump);
    m
}

/// How a patterned plastic shines.
#[derive(Clone, Copy)]
pub struct Shine {
    pub rough: f64,
    pub coat: f64,
    pub bump: f64,
}

/// A material whose colour is a pattern over the object's own coordinates in metres: (x, y), or (x, z) when `upright`.
pub fn pattern_material(roles: &Roles, name: &str, field: &Field, colour: Ink, upright: bool, shine: Shine) -> Mat {
    let m = roles.mats.new_mat(name);
    let nb: &Tree = &m;
    let object = nb.node("ShaderNodeTexCoord").out("Object");
    let xyz = nb.node("ShaderNodeSeparateXYZ").set(0, object);
    let mut c = compiler(nb, roles, field, [xyz.out("X"), xyz.out(if upright { "Z" } else { "Y" })]);
    let b = principled(nb, m.get("Material Output"), ins![
        "Roughness" => shine.rough, "Coat Weight" => shine.coat, "Coat Roughness" => 0.2, "Specular IOR Level" => 0.5,
    ]);
    b.set("Base Color", c.socket(colour.id));
    if shine.bump != 0.0 {
        let n = nb.with("ShaderNodeTexNoise", ins!["Scale" => 700.0, "Detail" => 3.0, "Roughness" => 0.6]).set("Vector", object).out("Fac");
        b.set("Normal", nb.with("ShaderNodeBump", ins!["Strength" => shine.bump, "Distance" => 0.0004]).set("Height", n).out("Normal"));
    }
    m
}
