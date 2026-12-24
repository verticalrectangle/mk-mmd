//! Node formulas written with operators: an [`Ex`] is a number or a node's output, and `(u / 3.0 - x) * 0.5` makes the
//! Math nodes. Two numbers fold into one, so a formula makes no node it does not need.
use std::ops::{Add, Deref, Div, Mul, Neg, Sub};

use crate::graph::{In, Node, Out, Ramp, Tree};
use crate::ins;

/// What an expression holds: a number, or an output.
#[derive(Clone, Copy, Debug)]
pub enum Exv {
    Num(f64),
    Out(Out),
}

#[derive(Clone, Copy)]
pub struct Ex<'t> {
    t: &'t Tree,
    v: Exv,
}

impl From<f64> for Exv {
    fn from(v: f64) -> Exv {
        Exv::Num(v)
    }
}
impl From<Out> for Exv {
    fn from(v: Out) -> Exv {
        Exv::Out(v)
    }
}
impl From<Ex<'_>> for Exv {
    fn from(v: Ex) -> Exv {
        v.v
    }
}
impl From<Exv> for In {
    fn from(v: Exv) -> In {
        match v {
            Exv::Num(v) => In::Num(v),
            Exv::Out(v) => In::Link(v),
        }
    }
}
impl From<Ex<'_>> for In {
    fn from(v: Ex) -> In {
        v.v.into()
    }
}

macro_rules! operator { ($($trait:ident $fn:ident $op:literal),*) => { $(
    impl<'t, R: Into<Exv>> $trait<R> for Ex<'t> {
        type Output = Ex<'t>;
        fn $fn(self, o: R) -> Ex<'t> { op(self.t, $op, &[self.v, o.into()], false) }
    }
    impl<'t> $trait<Ex<'t>> for f64 {
        type Output = Ex<'t>;
        fn $fn(self, o: Ex<'t>) -> Ex<'t> { op(o.t, $op, &[self.into(), o.v], false) }
    }
)* } }
operator! { Sub sub "SUBTRACT", Div div "DIVIDE" }

// a sum or product with the number first is made the other way round, as Python's reflected operators do
macro_rules! commuting { ($($trait:ident $fn:ident $op:literal),*) => { $(
    impl<'t, R: Into<Exv>> $trait<R> for Ex<'t> {
        type Output = Ex<'t>;
        fn $fn(self, o: R) -> Ex<'t> { op(self.t, $op, &[self.v, o.into()], false) }
    }
    impl<'t> $trait<Ex<'t>> for f64 {
        type Output = Ex<'t>;
        fn $fn(self, o: Ex<'t>) -> Ex<'t> { op(o.t, $op, &[o.v, self.into()], false) }
    }
)* } }
commuting! { Add add "ADD", Mul mul "MULTIPLY" }

impl<'t> Neg for Ex<'t> {
    type Output = Ex<'t>;
    fn neg(self) -> Ex<'t> {
        self * -1.0
    }
}

fn fold(name: &str, v: &[Exv]) -> Option<f64> {
    let mut n = [0.0; 3];
    for (n, v) in n.iter_mut().zip(v) {
        let Exv::Num(v) = v else { return None };
        *n = *v;
    }
    let [a, b, c] = n;
    Some(match name {
        "ADD" => a + b,
        "SUBTRACT" => a - b,
        "MULTIPLY" => a * b,
        "DIVIDE" => {
            if b == 0.0 {
                0.0
            } else {
                a / b
            }
        }
        "MINIMUM" => a.min(b),
        "MAXIMUM" => a.max(b),
        "ABSOLUTE" => a.abs(),
        "FRACT" => a - a.floor(),
        "FLOOR" => a.floor(),
        "MULTIPLY_ADD" => a * b + c,
        _ => return None,
    })
}

fn op<'t>(t: &'t Tree, name: &'static str, args: &[Exv], clamp: bool) -> Ex<'t> {
    if !clamp && let Some(v) = fold(name, args) {
        return Ex { t, v: v.into() };
    }
    let n = t.node("ShaderNodeMath").prop("operation", name).prop("use_clamp", clamp);
    for (i, a) in args.iter().enumerate() {
        n.set(i, *a);
    }
    Ex { t, v: n.out(0).into() }
}

/// The builder of expressions on a tree.
#[derive(Clone, Copy)]
pub struct Exs<'t> {
    pub t: &'t Tree,
}

impl Deref for Exs<'_> {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        self.t
    }
}

macro_rules! call { ($($fn:ident $op:literal ($($a:ident),*)),* $(,)?) => { $(
    pub fn $fn(self, $($a: impl Into<Exv>),*) -> Ex<'t> { op(self.t, $op, &[$($a.into()),*], false) }
)* } }

impl<'t> Exs<'t> {
    /// A number as an expression.
    pub fn c(self, v: f64) -> Ex<'t> {
        Ex { t: self.t, v: v.into() }
    }

    pub fn wrap(self, v: Out) -> Ex<'t> {
        Ex { t: self.t, v: v.into() }
    }

    call! {
        min "MINIMUM" (a, b), max "MAXIMUM" (a, b), abs "ABSOLUTE" (a), sqrt "SQRT" (a), sin "SINE" (a),
        cos "COSINE" (a), fract "FRACT" (a), floor "FLOOR" (a), madd "MULTIPLY_ADD" (a, b, c),
        gt "GREATER_THAN" (a, b), lt "LESS_THAN" (a, b),
    }

    /// Kept in 0..1.
    pub fn sat(self, a: impl Into<Exv>) -> Ex<'t> {
        match a.into() {
            Exv::Num(v) => self.c(v.clamp(0.0, 1.0)),
            v => op(self.t, "ADD", &[v, 0.0.into()], true),
        }
    }

    pub fn clamp(self, a: Ex<'t>, lo: f64, hi: f64) -> Ex<'t> {
        self.min(self.max(a, lo), hi)
    }

    pub fn hypot(self, a: Ex<'t>, b: Ex<'t>) -> Ex<'t> {
        self.sqrt(self.madd(a, a, b * b))
    }

    /// 1 where `a` is the whole number `k`.
    pub fn eq(self, a: Ex<'t>, k: f64) -> Ex<'t> {
        op(self.t, "COMPARE", &[a.v, k.into(), 0.1.into()], false)
    }

    pub fn mix(self, a: Ex<'t>, b: Ex<'t>, t: Ex<'t>) -> Ex<'t> {
        self.madd(b - a, t, a)
    }

    pub fn smooth(self, x: Ex<'t>) -> Ex<'t> {
        let x = self.sat(x);
        x * x * (3.0 - 2.0 * x)
    }

    /// 1 inside a signed distance, softened over `aa`.
    pub fn edge(self, d: Ex<'t>, aa: f64) -> Ex<'t> {
        self.sat(0.5 - d / (2.0 * aa))
    }

    pub fn uv(self, name: &'static str) -> (Ex<'t>, Ex<'t>) {
        let (x, y, _) = self.t.sep(self.t.uvmap(name));
        (self.wrap(x), self.wrap(y))
    }

    pub fn obj(self) -> (Ex<'t>, Ex<'t>, Ex<'t>) {
        let (x, y, z) = self.t.sep(self.t.texcoord("Object"));
        (self.wrap(x), self.wrap(y), self.wrap(z))
    }

    pub fn vec(self, x: impl Into<Exv>, y: impl Into<Exv>, z: impl Into<Exv>) -> Out {
        self.t.comb(x.into(), y.into(), z.into())
    }

    fn blend(self, blend: &'static str, fac: Exv, a: In, b: In) -> Out {
        let n = self.t.node("ShaderNodeMixRGB").prop("blend_type", blend);
        n.set("Fac", fac).set("Color1", a).set("Color2", b).out("Color")
    }

    pub fn cmix(self, fac: impl Into<Exv>, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.blend("MIX", fac.into(), a.into(), b.into())
    }

    pub fn cmul(self, a: impl Into<In>, b: impl Into<In>, fac: impl Into<Exv>) -> Out {
        self.blend("MULTIPLY", fac.into(), a.into(), b.into())
    }

    pub fn csplit(self, socket: Out) -> (Ex<'t>, Ex<'t>, Ex<'t>) {
        let n = self.t.with("ShaderNodeSeparateColor", ins!["Color" => socket]);
        (self.wrap(n.out("Red")), self.wrap(n.out("Green")), self.wrap(n.out("Blue")))
    }

    /// A lookup table: a ramp of steps.
    pub fn table(self, stops: &[(f64, [f64; 4])], fac: impl Into<Exv>) -> Node<'t> {
        self.table_with(stops, fac, "CONSTANT")
    }

    pub fn table_with(self, stops: &[(f64, [f64; 4])], fac: impl Into<Exv>, interpolation: &'static str) -> Node<'t> {
        let stops = stops.iter().map(|(p, c)| (*p as f32, c.map(|v| v as f32))).collect();
        self.t.node("ShaderNodeValToRGB").ramp(Ramp { interpolation, stops, ..Ramp::default() }).set("Fac", fac.into())
    }
}
