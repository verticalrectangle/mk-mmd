//! The blur of a plucked string (`scn_ext_perform.py`): a string's own material mixed with nothing by how long the
//! swinging string covers each point.
use std::cell::Cell;
use std::f64::consts::PI;

use crate::graph::{In, Out};
use crate::material::Mat;

/// Mix the coverage into a string's material: opaque while the string stands still or on an object without `mk_amp`, else
/// denser in the middle of the band and at its edges, where the swing turns. `prefix` names the nodes, `rim` is the span
/// of 1 - |N.I| the edges take and `gain` how dense they are. False when it is in already or the material has no surface.
pub fn ring_material(mat: &Mat, prefix: &str, rim: [f64; 2], gain: f64) -> bool {
    if mat.find(&format!("{prefix}_mix")).is_some() {
        return false;
    }
    let Some(out) = mat.nodes().find(|n| n.idname() == "ShaderNodeOutputMaterial") else {
        return false;
    };
    let In::Link(surface) = out.input("Surface") else {
        return false;
    };
    let made = Cell::new(0);
    let node = |kind: &str, name: &str| {
        let name = format!("{prefix}_{name}");
        made.set(made.get() + 1);
        mat.node(kind).named(&name).label(&name)
    };
    let attr = |name: &str, kind: &'static str| {
        let n = node("ShaderNodeAttribute", name).prop("attribute_type", kind);
        n.prop("attribute_name", name.to_owned()).out("Fac")
    };
    let maths = |op: &'static str, args: &[In], clamp: bool| -> Out {
        let n = node("ShaderNodeMath", &format!("{}_{}", op.to_lowercase(), made.get()));
        n.prop("operation", op).prop("use_clamp", clamp);
        for (i, a) in args.iter().enumerate() {
            n.set(i, *a);
        }
        n.out(0)
    };
    let math = |op: &'static str, a: In, b: In| maths(op, &[a, b], false);

    let (u, u0) = (attr("mk_u", "GEOMETRY"), attr("mk_u0", "OBJECT"));
    let (amp, r0, phase) = (attr("mk_amp", "OBJECT"), attr("mk_r", "OBJECT"), attr("mk_phase", "OBJECT"));
    // s: 0..1 along the part that swings
    let along = math("SUBTRACT", u.into(), u0.into());
    let whole = math("SUBTRACT", 1.0.into(), u0.into());
    let s: In = math("DIVIDE", along.into(), math("MAXIMUM", whole.into(), 1e-4.into()).into()).into();
    let above = math("GREATER_THAN", s, (-1e-6).into());
    let inside = math("MULTIPLY", above.into(), math("LESS_THAN", s, 1.000001.into()).into());
    let kept = math("MINIMUM", math("MAXIMUM", s, 0.0.into()).into(), 1.0.into());
    let bow = math("SINE", math("MULTIPLY", kept.into(), PI.into()).into(), In::Keep);
    let p = math("MULTIPLY", bow.into(), inside.into());
    let a = math("MULTIPLY", amp.into(), p.into());
    let geo = node("ShaderNodeNewGeometry", "geometry");
    let dot = node("ShaderNodeVectorMath", "facing").prop("operation", "DOT_PRODUCT");
    dot.set(0, geo.out("Normal")).set(1, geo.out("Incoming"));
    let edge = math("SUBTRACT", 1.0.into(), math("ABSOLUTE", dot.out("Value").into(), In::Keep).into());
    let ends = node("ShaderNodeMapRange", "rim").prop("interpolation_type", "SMOOTHSTEP");
    ends.set("Value", edge).set("From Min", rim[0]).set("From Max", rim[1]);
    // the band's middle: 2 r / (pi a)
    let across = math("MULTIPLY", r0.into(), (2.0 / PI).into());
    let centre = maths("DIVIDE", &[across.into(), math("ADD", a.into(), 1e-7.into()).into()], true);
    let open = math("SUBTRACT", 1.0.into(), centre.into());
    let turned = math("MULTIPLY", open.into(), ends.out("Result").into());
    let cover = maths("MULTIPLY_ADD", &[turned.into(), gain.into(), centre.into()], false);
    let noise =
        node("ShaderNodeTexNoise", "shimmer").prop("noise_dimensions", "4D").set("Scale", 1.0).set("Detail", 1.0);
    let at = node("ShaderNodeCombineXYZ", "shimmer_at");
    at.set("X", math("MULTIPLY", u.into(), 40.0.into()));
    noise.set("Vector", at).set("W", phase);
    let shimmer = maths("MULTIPLY_ADD", &[noise.out("Fac").into(), 0.5.into(), 0.75.into()], false);
    let still = math("LESS_THAN", amp.into(), 1e-6.into());
    let lit = maths("MULTIPLY", &[cover.into(), shimmer.into()], true);
    let front = math("SUBTRACT", 1.0.into(), geo.out("Backfacing").into());
    let seen = math("MULTIPLY", lit.into(), front.into());
    let alpha = math("MAXIMUM", still.into(), seen.into());
    let clear = node("ShaderNodeBsdfTransparent", "clear");
    let mix = node("ShaderNodeMixShader", "mix").set("Fac", alpha).set(1, clear).set(2, surface);
    out.set("Surface", mix);
    mat.setting("surface_render_method", "BLENDED").setting("use_transparent_shadow", true);
    true
}
