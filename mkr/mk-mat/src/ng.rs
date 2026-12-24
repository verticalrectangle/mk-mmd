//! The café and bedroom sets' builder (`sets/cafe_nodes.py`): terser names, `a` and `b` before the factor of a mix, and
//! the set's animated parameters read through one node group.
use std::cell::Cell;
use std::ops::Deref;

use crate::graph::{At, Driver, Group, In, Node, Out, Tree};
use crate::material::Mat;

/// A single number given to a colour input means an opaque grey here.
pub struct Ng<'t> {
    t: &'t Tree,
    params: Option<&'t Group>,
    group: Cell<Option<Node<'t>>>,
}

impl Deref for Ng<'_> {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        self.t
    }
}

macro_rules! binary { ($($name:ident $op:literal),* $(,)?) => { $(
    pub fn $name(&self, a: impl Into<In>, b: impl Into<In>) -> Out { self.t.math($op, a, b) }
)* } }
macro_rules! unary { ($($name:ident $op:literal),* $(,)?) => { $(
    pub fn $name(&self, a: impl Into<In>) -> Out { self.t.math1($op, a) }
)* } }

impl<'t> Ng<'t> {
    pub fn new(t: &'t Tree, params: Option<&'t Group>) -> Ng<'t> {
        t.opaque_grey.set(true);
        Ng { t, params, group: Cell::new(None) }
    }

    /// The tree itself, for nodes that outlive this builder.
    pub fn tree(&self) -> &'t Tree {
        self.t
    }

    binary! {
        add "ADD", sub "SUBTRACT", mul "MULTIPLY", div "DIVIDE", mn "MINIMUM", mx "MAXIMUM", lt "LESS_THAN",
        gt "GREATER_THAN", pw "POWER",
    }
    unary! { fl "FLOOR", fr "FRACT", sq "SQRT", ab "ABSOLUTE" }

    pub fn m1(&self, op: &'static str, a: impl Into<In>) -> Out {
        self.t.math1(op, a)
    }

    pub fn m(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.t.math(op, a, b)
    }

    pub fn m3(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        self.t.math3(op, a, b, c)
    }

    pub fn m_clamp(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        self.t.math_clamp(op, a, b, c)
    }

    pub fn mad(&self, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        self.t.math3("MULTIPLY_ADD", a, b, c)
    }

    /// Kept in 0..1.
    pub fn sat(&self, a: impl Into<In>) -> Out {
        self.t.math_clamp("ADD", a, 0.0, ())
    }

    pub fn inv(&self, a: impl Into<In>) -> Out {
        self.t.math("SUBTRACT", 1.0, a)
    }

    pub fn vm1(&self, op: &'static str, a: impl Into<In>) -> Out {
        self.vm3(op, a, (), ())
    }

    pub fn vm(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.vm3(op, a, b, ())
    }

    pub fn vm3(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        let n = self.t.node("ShaderNodeVectorMath").prop("operation", op).set(0, a).set(1, b).set(2, c);
        n.out(usize::from(matches!(op, "DOT_PRODUCT" | "DISTANCE" | "LENGTH")))
    }

    pub fn xyz(&self, x: impl Into<In>, y: impl Into<In>, z: impl Into<In>) -> Out {
        self.t.comb(x, y, z)
    }

    pub fn rgb(&self, r: impl Into<In>, g: impl Into<In>, b: impl Into<In>) -> Out {
        self.t.node("ShaderNodeCombineColor").set(0, r).set(1, g).set(2, b).out(0)
    }

    pub fn mixf(&self, a: impl Into<In>, b: impl Into<In>, fac: impl Into<In>) -> Out {
        let n = self.t.node("ShaderNodeMix").prop("data_type", "FLOAT");
        n.set(0, fac).set(2, a).set(3, b).out(0)
    }

    pub fn mixv(&self, a: impl Into<In>, b: impl Into<In>, fac: impl Into<In>) -> Out {
        let n = self.t.node("ShaderNodeMix").prop("data_type", "VECTOR");
        n.set(0, fac).set(4, a).set(5, b).out(1)
    }

    pub fn mixc(&self, a: impl Into<In>, b: impl Into<In>, fac: impl Into<In>) -> Out {
        self.mixc_with(a, b, fac, "MIX")
    }

    pub fn mixc_with(&self, a: impl Into<In>, b: impl Into<In>, fac: impl Into<In>, blend: &'static str) -> Out {
        let n = self.t.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", blend);
        n.set(0, fac).set(6, a).set(7, b).out(2)
    }

    pub fn maprange(
        &self,
        v: impl Into<In>,
        a0: impl Into<In>,
        a1: impl Into<In>,
        b0: impl Into<In>,
        b1: impl Into<In>,
    ) -> Out {
        self.maprange_with(v, a0, a1, b0, b1, "LINEAR", true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maprange_with(
        &self,
        v: impl Into<In>,
        a0: impl Into<In>,
        a1: impl Into<In>,
        b0: impl Into<In>,
        b1: impl Into<In>,
        interp: &'static str,
        clamp: bool,
    ) -> Out {
        let n = self.t.node("ShaderNodeMapRange").prop("interpolation_type", interp).prop("clamp", clamp);
        n.set(0, v).set(1, a0).set(2, a1).set(3, b0).set(4, b1).out(0)
    }

    /// 0 at `lo`, 1 at `hi`, an S between.
    pub fn ss(&self, v: impl Into<In>, lo: impl Into<In>, hi: impl Into<In>) -> Out {
        self.maprange_with(v, lo, hi, 0.0, 1.0, "SMOOTHSTEP", true)
    }

    pub fn texco(&self, which: &str) -> Out {
        self.t.texcoord(which)
    }

    /// One of the set's animated parameters.
    pub fn param(&self, name: &str) -> Out {
        let g = self.group.get().unwrap_or_else(|| self.t.group(self.params.expect("a builder with parameters")));
        self.group.set(Some(g));
        g.out(name)
    }

    pub fn noise(&self, vec: impl Into<In>, scale: impl Into<In>, detail: impl Into<In>, rough: impl Into<In>) -> Out {
        self.noise_with(vec, scale, detail, rough, 0.0, "3D", ())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn noise_with(
        &self,
        vec: impl Into<In>,
        scale: impl Into<In>,
        detail: impl Into<In>,
        rough: impl Into<In>,
        distortion: impl Into<In>,
        dims: &'static str,
        w: impl Into<In>,
    ) -> Out {
        let n = self.t.node("ShaderNodeTexNoise").prop("noise_dimensions", dims);
        n.set("Vector", vec).set("Scale", scale).set("Detail", detail).set("Roughness", rough);
        n.set("Distortion", distortion).set("W", w).out("Fac")
    }

    pub fn voronoi(
        &self,
        vec: impl Into<In>,
        scale: impl Into<In>,
        dims: &'static str,
        feature: &'static str,
        randomness: impl Into<In>,
    ) -> Node<'t> {
        let n = self.t.node("ShaderNodeTexVoronoi").prop("voronoi_dimensions", dims).prop("feature", feature);
        n.set("Vector", vec).set("Scale", scale).set("Randomness", randomness)
    }

    /// White noise: its number and its colour.
    pub fn white(&self, dims: &'static str, w: impl Into<In>, vec: impl Into<In>) -> (Out, Out) {
        let n = self.t.node("ShaderNodeTexWhiteNoise").prop("noise_dimensions", dims).set("W", w).set("Vector", vec);
        (n.out("Value"), n.out("Color"))
    }

    pub fn mapping(&self, vec: impl Into<In>, loc: [f64; 3], rot: [f64; 3], scale: [f64; 3]) -> Out {
        self.t.node("ShaderNodeMapping").set(0, vec).set(1, loc).set(2, rot).set(3, scale).out(0)
    }

    pub fn hsv(
        &self,
        col: impl Into<In>,
        hue: impl Into<In>,
        sat: impl Into<In>,
        val: impl Into<In>,
        fac: impl Into<In>,
    ) -> Out {
        let n = self.t.node("ShaderNodeHueSaturation").set("Hue", hue).set("Saturation", sat).set("Value", val);
        n.set("Fac", fac).set("Color", col).out(0)
    }

    pub fn bump(&self, height: impl Into<In>, strength: impl Into<In>, dist: impl Into<In>) -> Out {
        let n = self.t.node("ShaderNodeBump").set("Strength", strength).set("Distance", dist);
        n.set("Height", height).out(0)
    }

    /// A Principled BSDF whose further inputs are given by name (the vehicles' builder).
    pub fn pbr(&self, base: impl Into<In>, rough: impl Into<In>, metal: impl Into<In>, extra: &[(At, In)]) -> Node<'t> {
        let n = self.t.node("ShaderNodeBsdfPrincipled").set("Base Color", base).set("Roughness", rough);
        n.set("Metallic", metal);
        for &(k, v) in extra {
            n.set(k, v);
        }
        n
    }

    /// A Principled BSDF; `extra` are inputs by name.
    pub fn shader(
        &self,
        base: impl Into<In>,
        rough: impl Into<In>,
        metal: impl Into<In>,
        spec: impl Into<In>,
        normal: impl Into<In>,
        extra: &[(At, In)],
    ) -> Node<'t> {
        let n = self.t.node("ShaderNodeBsdfPrincipled").set("Base Color", base).set("Roughness", rough);
        n.set("Metallic", metal).set("Specular IOR Level", spec).set("Normal", normal);
        for &(k, v) in extra {
            n.set(k, v);
        }
        n
    }
}

/// The node group a set's shaders read its root's animated properties through: one Value node per parameter, driven by
/// the property of the same name on the object `root`. `params`: each name with what it holds now.
pub fn params_group(name: &str, params: &[(&str, f64)], root: &str) -> Group {
    let g = Tree::new();
    let out = g.node("NodeGroupOutput");
    for (p, now) in params {
        g.socket(p, true, "NodeSocketFloat", 0.0);
        let v = g.node("ShaderNodeValue").named(p).label(p).set_out(0, *now);
        out.set(*p, v.out(0));
        g.drive(Driver {
            path: format!("nodes[\"{p}\"].outputs[0].default_value"),
            index: 0,
            expression: "p".into(),
            vars: vec![("p".into(), Some(root.into()), format!("[\"{p}\"]"))],
        });
    }
    g.into_group(&format!("{name}_params"))
}

/// What a room's makers share: its name (materials are `NAME_part`) and its parameters' node group.
#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub name: &'a str,
    pub params: &'a Group,
}

impl<'a> Ctx<'a> {
    pub fn oname(&self, base: &str) -> String {
        format!("{}_{base}", self.name)
    }

    /// A material `NAME_base` with an empty tree.
    pub fn mat(&self, base: &str, blend: &'static str) -> Mat {
        let m = Mat::new(&self.oname(base));
        m.setting("surface_render_method", blend);
        m
    }

    /// The builder on a tree of the room.
    pub fn ng<'t>(&self, t: &'t Tree) -> Ng<'t>
    where
        'a: 't,
    {
        Ng::new(t, Some(self.params))
    }
}
