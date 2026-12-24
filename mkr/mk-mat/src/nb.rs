//! The formulas' vocabulary: short names for the nodes library materials are written with (`nightkit`'s builder in the
//! Python), as methods of [`Tree`].
use crate::graph::{In, Node, Out, Ramp, Tree};
use crate::ins;

/// What [`Tree::principled`] takes; write `Pbr { base: c.into(), rough: 0.4.into(), ..PBR }`.
#[derive(Clone, Copy, Debug)]
pub struct Pbr {
    pub base: In,
    pub rough: In,
    pub metal: In,
    pub emission: In,
    pub strength: In,
    pub coat: In,
    pub coat_rough: In,
    pub spec: In,
    pub normal: In,
    pub alpha: In,
    pub coat_ior: In,
}

pub const PBR: Pbr = Pbr {
    base: In::Keep,
    rough: In::Num(0.5),
    metal: In::Num(0.0),
    emission: In::Keep,
    strength: In::Num(0.0),
    coat: In::Num(0.0),
    coat_rough: In::Num(0.03),
    spec: In::Num(0.5),
    normal: In::Keep,
    alpha: In::Keep,
    coat_ior: In::Keep,
};

impl Tree {
    fn math_node(&self, op: &'static str, clamp: bool, args: [In; 3]) -> Out {
        let n = self.node("ShaderNodeMath").prop("operation", op).prop("use_clamp", clamp);
        for (i, a) in args.into_iter().enumerate() {
            n.set(i, a);
        }
        n.out(0)
    }

    /// A Math node of one number.
    pub fn math1(&self, op: &'static str, a: impl Into<In>) -> Out {
        self.math_node(op, false, [a.into(), In::Keep, In::Keep])
    }

    pub fn math(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.math_node(op, false, [a.into(), b.into(), In::Keep])
    }

    pub fn math3(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        self.math_node(op, false, [a.into(), b.into(), c.into()])
    }

    /// The same with its result kept in 0..1.
    pub fn math_clamp(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        self.math_node(op, true, [a.into(), b.into(), c.into()])
    }

    pub fn vmath1(&self, op: &'static str, a: impl Into<In>) -> Out {
        self.vmath3(op, a, (), ())
    }

    pub fn vmath(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.vmath3(op, a, b, ())
    }

    pub fn vmath3(&self, op: &'static str, a: impl Into<In>, b: impl Into<In>, c: impl Into<In>) -> Out {
        self.node("ShaderNodeVectorMath").prop("operation", op).set(0, a).set(1, b).set(2, c).out(0)
    }

    /// A vector times a number.
    pub fn vscale(&self, a: impl Into<In>, k: impl Into<In>) -> Out {
        self.node("ShaderNodeVectorMath").prop("operation", "SCALE").set(0, a).set(3, k).out(0)
    }

    pub fn vdot(&self, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.node("ShaderNodeVectorMath").prop("operation", "DOT_PRODUCT").set(0, a).set(1, b).out(1)
    }

    pub fn vlen(&self, a: impl Into<In>) -> Out {
        self.node("ShaderNodeVectorMath").prop("operation", "LENGTH").set(0, a).out(1)
    }

    pub fn sep(&self, v: impl Into<In>) -> (Out, Out, Out) {
        let n = self.node("ShaderNodeSeparateXYZ").set(0, v);
        (n.out(0), n.out(1), n.out(2))
    }

    pub fn comb(&self, x: impl Into<In>, y: impl Into<In>, z: impl Into<In>) -> Out {
        self.node("ShaderNodeCombineXYZ").set(0, x).set(1, y).set(2, z).out(0)
    }

    /// `a` to `b` by `t`: numbers.
    pub fn mixf(&self, t: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.node("ShaderNodeMix").prop("data_type", "FLOAT").set(0, t).set(2, a).set(3, b).out(0)
    }

    /// `a` to `b` by `t`: colours.
    pub fn mixc(&self, t: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.mixc_with(t, a, b, "MIX", true)
    }

    pub fn mixc_with(
        &self,
        t: impl Into<In>,
        a: impl Into<In>,
        b: impl Into<In>,
        blend: &'static str,
        clamp: bool,
    ) -> Out {
        let n =
            self.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", blend).prop("clamp_factor", clamp);
        n.set(0, t).set(6, a).set(7, b).out(2)
    }

    /// `a` to `b` by `t`: vectors.
    pub fn mixv(&self, t: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Out {
        self.node("ShaderNodeMix").prop("data_type", "VECTOR").set(0, t).set(4, a).set(5, b).out(1)
    }

    /// `v` from `a0..a1` to `b0..b1`, kept inside.
    pub fn remap(
        &self,
        v: impl Into<In>,
        a0: impl Into<In>,
        a1: impl Into<In>,
        b0: impl Into<In>,
        b1: impl Into<In>,
        clamp: bool,
    ) -> Out {
        let n = self.node("ShaderNodeMapRange").prop("clamp", clamp);
        n.set(0, v).set(1, a0).set(2, a1).set(3, b0).set(4, b1).out(0)
    }

    /// 0 below `a`, 1 above `b`, an S between.
    pub fn smooth(&self, a: impl Into<In>, b: impl Into<In>, x: impl Into<In>) -> Out {
        let t = self.remap(x, a, b, 0.0, 1.0, true);
        self.math("MULTIPLY", self.math("MULTIPLY", t, t), self.math("SUBTRACT", 3.0, self.math("MULTIPLY", t, 2.0)))
    }

    /// A colour ramp through `stops` (sorted by place).
    pub fn ramp(&self, fac: impl Into<In>, stops: &[(f64, [f64; 3])], interp: &'static str) -> Out {
        self.node("ShaderNodeValToRGB").set(0, fac).ramp(Ramp::of(stops, interp)).out(0)
    }

    /// A ramp of numbers.
    pub fn fcurve(&self, fac: impl Into<In>, stops: &[[f64; 2]], interp: &'static str) -> Out {
        let stops: Vec<_> = stops.iter().map(|&[p, v]| (p, [v; 3])).collect();
        let c = self.ramp(fac, &stops, interp);
        self.sep(c).0
    }

    pub fn texcoord(&self, which: &str) -> Out {
        self.node("ShaderNodeTexCoord").out(which)
    }

    /// A UV map by name.
    pub fn uvmap(&self, name: &'static str) -> Out {
        self.node("ShaderNodeUVMap").prop("uv_map", name).out(0)
    }

    /// A mesh attribute's colour.
    pub fn attr(&self, name: &str) -> Out {
        self.attr_of(name, "Color", "GEOMETRY")
    }

    pub fn attr_of(&self, name: &str, which: &str, kind: &'static str) -> Out {
        let n = self.node("ShaderNodeAttribute").prop("attribute_name", name.to_owned()).prop("attribute_type", kind);
        n.out(which)
    }

    pub fn geometry(&self, which: &str) -> Out {
        self.node("ShaderNodeNewGeometry").out(which)
    }

    pub fn cam_distance(&self) -> Out {
        self.node("ShaderNodeCameraData").out("View Distance")
    }

    pub fn noise(&self, vec: impl Into<In>, scale: impl Into<In>, detail: impl Into<In>, rough: impl Into<In>) -> Out {
        self.noise_with(vec, scale, detail, rough, 0.0, "3D", "Fac")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn noise_with(
        &self,
        vec: impl Into<In>,
        scale: impl Into<In>,
        detail: impl Into<In>,
        rough: impl Into<In>,
        dist: impl Into<In>,
        dims: &'static str,
        which: &str,
    ) -> Out {
        let n = self.node("ShaderNodeTexNoise").prop("noise_dimensions", dims);
        n.set(0, vec).set(2, scale).set(3, detail).set(4, rough).set(8, dist).out(which)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn voronoi(
        &self,
        vec: impl Into<In>,
        scale: impl Into<In>,
        rand: impl Into<In>,
        feature: &'static str,
        metric: &'static str,
        which: &str,
        dims: &'static str,
    ) -> Out {
        let n = self.node("ShaderNodeTexVoronoi").prop("feature", feature).prop("distance", metric);
        n.prop("voronoi_dimensions", dims).set(0, vec).set(2, scale).set(8, rand).out(which)
    }

    pub fn white(&self, vec: impl Into<In>, dims: &'static str) -> Out {
        self.node("ShaderNodeTexWhiteNoise").prop("noise_dimensions", dims).set(0, vec).out("Value")
    }

    /// A Principled BSDF. An emission left out leaves both of its inputs alone.
    pub fn principled(&self, p: Pbr) -> Node<'_> {
        let n = self.with(
            "ShaderNodeBsdfPrincipled",
            ins!["Base Color" => p.base, "Roughness" => p.rough, "Metallic" => p.metal, "Coat Weight" => p.coat,
                "Coat Roughness" => p.coat_rough, "Specular IOR Level" => p.spec, "Normal" => p.normal,
                "Alpha" => p.alpha, "Coat IOR" => p.coat_ior],
        );
        if !p.emission.is_keep() {
            n.set("Emission Color", p.emission).set("Emission Strength", p.strength);
        }
        n
    }

    pub fn emission(&self, colour: impl Into<In>, strength: impl Into<In>) -> Node<'_> {
        self.node("ShaderNodeEmission").set("Color", colour).set("Strength", strength)
    }

    pub fn add_shader(&self, a: impl Into<In>, b: impl Into<In>) -> Node<'_> {
        self.node("ShaderNodeAddShader").set(0, a).set(1, b)
    }

    pub fn mix_shader(&self, fac: impl Into<In>, a: impl Into<In>, b: impl Into<In>) -> Node<'_> {
        self.node("ShaderNodeMixShader").set(0, fac).set(1, a).set(2, b)
    }

    pub fn transparent(&self) -> Node<'_> {
        self.node("ShaderNodeBsdfTransparent")
    }

    pub fn output(&self, shader: impl Into<In>) -> Node<'_> {
        self.node("ShaderNodeOutputMaterial").set("Surface", shader)
    }
}
