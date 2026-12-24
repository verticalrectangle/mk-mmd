//! A ribbon's materials and its geometry node group: what the bake reads the surface's numbers from
//! (`mkr_rig::ribbonmesh` makes the surface).
//!
//! The object's own mesh is the centre line; the group trims it to Tail .. Grow of its length, spaces its points `Spacing`
//! apart with more near both ends, turns its normal onto `mk_f`, sets its radius (rounded off over the ends: a dome) and
//! sweeps the profile along it. Grade A: the group is the one the Python made, node by node.

use super::STYLE_HALO;
use mk_build::ribbon::Style;
use mk_mat::graph::{At, In, Out, Tree};
use mk_mat::material::Material;
use mk_mat::nb::{PBR, Pbr};
use mk_mat::nightkit::new_material;
use mk_mat::rgba;
use serde_json::Value;
use std::f64::consts::PI;

/// The group's inputs, driven from the ribbon root's properties of the same names in lower case, and their identifiers.
pub(super) const INPUTS: [(&str, &str, f64); 3] = [("Grow", "Socket_2", 1.0), ("Tail", "Socket_3", 0.0), ("Thick", "Socket_4", 1.0)];
/// Points added to each segment near an end.
const CAP_CUTS: f64 = 5.0;

/// Points round the profile; a toothpaste's: four a stripe. `None`: a neon's glow.
fn resolution(style: Option<Style>) -> f64 {
    match style {
        Some(Style::Crayon) => 12.0,
        Some(Style::Toothpaste) => 20.0,
        Some(Style::Neon) | None => 10.0,
    }
}

fn math(g: &Tree, op: &'static str, a: impl Into<In>, b: impl Into<In>) -> Out {
    g.node("ShaderNodeMath").prop("operation", op).set(0, a).set(1, b).out(0)
}

fn math1(g: &Tree, op: &'static str, a: impl Into<In>) -> Out {
    g.node("ShaderNodeMath").prop("operation", op).set(0, a).out(0)
}

fn vector(g: &Tree, op: &'static str, a: Out, b: Out) -> Out {
    let n = g.node("ShaderNodeVectorMath").prop("operation", op).set(0, a).set(1, b);
    n.out(if op == "DOT_PRODUCT" { "Value" } else { "Vector" })
}

fn attribute(g: &Tree, name: &'static str, kind: &'static str) -> Out {
    g.node("GeometryNodeInputNamedAttribute").prop("data_type", kind).set("Name", name).out("Attribute")
}

/// The numbers of a ribbon's surface: `half` its half width (m), `aspect` its thickness over its width, `spacing` between its
/// rings (m).
pub(super) struct Surface {
    pub style: Option<Style>,
    pub half: f64,
    pub aspect: f64,
    pub spacing: f64,
}

pub(super) fn tree(name: &str, s: &Surface, materials: &[&str]) -> Value {
    let g = Tree::new();
    g.socket("Geometry", false, "NodeSocketGeometry", ());
    g.socket("Geometry", true, "NodeSocketGeometry", ());
    for (k, _, rest) in INPUTS {
        g.socket(k, false, "NodeSocketFloat", rest);
    }
    let (gi, go) = (g.node("NodeGroupInput"), g.node("NodeGroupOutput"));
    let curve = g.node("GeometryNodeMeshToCurve").set("Mesh", gi.out("Geometry")).out("Curve");
    let trim = g.node("GeometryNodeTrimCurve").prop("mode", "FACTOR");
    // the factors' sockets; the lengths' come after them
    trim.set("Curve", curve).set(2, gi.out("Tail")).set(3, gi.out("Grow"));
    let long = g.node("GeometryNodeSplineLength").out("Length");
    let count = math(&g, "ADD", math1(&g, "CEIL", math(&g, "DIVIDE", long, s.spacing)), 1.0);
    let spaced = g.node("GeometryNodeResampleCurve").prop("mode", "COUNT").set("Curve", trim.out("Curve")).set("Count", count);
    let along = g.node("GeometryNodeSplineParameter").out("Length");
    let length = g.node("GeometryNodeSplineLength").out("Length");
    // to the nearer end
    let d = math(&g, "MINIMUM", along, math(&g, "SUBTRACT", length, along));
    let wide = attribute(&g, "mk_w", "FLOAT");
    let radius = math(&g, "MULTIPLY", math(&g, "MULTIPLY", wide, gi.out("Thick")), s.half);
    let near = math(&g, "LESS_THAN", math(&g, "SUBTRACT", d, math(&g, "MULTIPLY", radius, 1.0)), 1.5 * s.spacing);
    let cuts = math(&g, "MULTIPLY", near, CAP_CUTS);
    let fine = g.node("GeometryNodeSubdivideCurve").set("Curve", spaced.out("Curve")).set("Cuts", cuts);
    let want = attribute(&g, "mk_f", "FLOAT_VECTOR");
    let normal = g.node("GeometryNodeInputNormal").out("Normal");
    let tangent = g.node("GeometryNodeInputTangent").out("Tangent");
    let sine = vector(&g, "DOT_PRODUCT", vector(&g, "CROSS_PRODUCT", normal, want), tangent);
    let tilt = math(&g, "ARCTAN2", sine, vector(&g, "DOT_PRODUCT", normal, want));
    let tilted = g.node("GeometryNodeSetCurveTilt").set("Curve", fine.out("Curve")).set("Tilt", tilt).out("Curve");
    let cap = math(&g, "MAXIMUM", math(&g, "MULTIPLY", radius, 1.0), 1e-6);
    let one = math(&g, "SUBTRACT", 1.0, math(&g, "MINIMUM", math(&g, "DIVIDE", d, cap), 1.0));
    let square = math(&g, "SUBTRACT", 1.0, math(&g, "MULTIPLY", one, one));
    let dome = math1(&g, "SQRT", math(&g, "MAXIMUM", square, 0.0));
    let size = math(&g, "MULTIPLY", radius, dome);
    let sized = g.node("GeometryNodeSetCurveRadius").set("Curve", tilted).set("Radius", size);
    let circle = g.node("GeometryNodeCurvePrimitiveCircle").prop("mode", "RADIUS").set("Resolution", resolution(s.style)).set("Radius", 1.0);
    let at = g.node("GeometryNodeInputPosition").out("Position");
    let unit = g.node("GeometryNodeStoreNamedAttribute").prop("data_type", "FLOAT_VECTOR").prop("domain", "POINT")
        .set("Geometry", circle.out("Curve")).set("Name", "mk_pv").set("Value", at);
    let profile = g.node("GeometryNodeTransform").set("Geometry", unit.out("Geometry")).set("Scale", [s.aspect, 1.0, 1.0]);
    let mut geo = g.node("GeometryNodeCurveToMesh").set("Curve", sized.out("Curve")).set("Profile Curve", profile.out("Geometry")).out("Mesh");
    // their materials are named in the record
    let coloured = |geo: Out| g.node("GeometryNodeSetMaterial").set("Geometry", geo);
    geo = coloured(geo).out("Geometry");
    if materials.len() > 1 {
        let n = materials.len() as f64;
        let pv = g.node("ShaderNodeSeparateXYZ").set(0, attribute(&g, "mk_pv", "FLOAT_VECTOR"));
        let turn = math(&g, "DIVIDE", math(&g, "ARCTAN2", pv.out(1), pv.out(0)), 2.0 * PI);
        let band = math1(&g, "FLOOR", math(&g, "MULTIPLY", math1(&g, "FRACT", math(&g, "ADD", turn, 0.5 / n)), n));
        for i in 1..materials.len() {
            let mine = g.node("FunctionNodeCompare").prop("data_type", "FLOAT").prop("operation", "EQUAL")
                .set(0, band).set(1, i as f64).set("Epsilon", 0.25).out(0);
            geo = coloured(geo).set("Selection", mine).out("Geometry");
        }
    }
    let geo = g.node("GeometryNodeSetShadeSmooth").set("Geometry", geo).out("Geometry");
    let some = math(&g, "SUBTRACT", gi.out("Grow"), gi.out("Tail"));
    let shown = g.node("FunctionNodeCompare").prop("data_type", "FLOAT").prop("operation", "GREATER_THAN").set(0, some).set(1, 1e-6).out(0);
    let switch = g.node("GeometryNodeSwitch").prop("input_type", "GEOMETRY").set("Switch", shown).set("True", geo);
    go.set("Geometry", switch.out(0));
    let mut record = g.into_group(name).json();
    let nodes = record["tree"]["nodes"].as_array_mut().into_iter().flatten();
    for (n, m) in nodes.filter(|n| n["bl_idname"] == "GeometryNodeSetMaterial").zip(materials) {
        let sockets = n["inputs"].as_array_mut().into_iter().flatten();
        sockets.filter(|s| s["identifier"] == "Material").for_each(|s| s["value"] = (*m).into());
    }
    record
}

/// Metres along the ribbon, and the share round its profile.
fn uv(m: &Tree) -> (Out, Out) {
    let (x, y, _) = m.sep(m.attr_of("mk_pv", "Vector", "GEOMETRY"));
    let v = m.math("ADD", m.math("DIVIDE", m.math("ARCTAN2", y, x), 2.0 * PI), 0.5);
    (m.attr_of("mk_s", "Fac", "GEOMETRY"), v)
}

/// Wax crayon: matte with a soft sheen, streaked along the stroke and pitted where the paper's tooth took no wax.
pub(super) fn crayon(name: &str, rgb: [f64; 3], width: f64) -> Material {
    let m = new_material(name, false);
    let (u, v) = uv(&m);
    let k = 0.05 / width.max(1e-3);
    let at = |u_by: f64, v_by: f64, z: f64| m.comb(m.math("MULTIPLY", u, u_by), m.math("MULTIPLY", v, v_by), z);
    let streak = m.noise(at(2.2 * k, 26.0, 0.0), 1.0, 3.0, 0.55);
    let tooth = m.noise(at(55.0 * k, 60.0, 3.1), 1.0, 1.0, 0.5);
    let pits = m.smooth(0.62, 0.74, tooth);
    let shade = m.math("ADD", m.math("MULTIPLY", m.math("SUBTRACT", streak, 0.5), 0.45), 1.0);
    let base = m.vmath("MULTIPLY", rgb, m.comb(shade, shade, shade));
    let base = m.mixc(m.math("MULTIPLY", pits, 0.55), base, rgba(rgb.map(|c| (0.6 * c + 0.4).min(1.0)), 1.0));
    let height = m.math("ADD", streak, m.math("MULTIPLY", pits, -0.6));
    let bump = m.with("ShaderNodeBump", &[(At::Name("Strength"), 0.35.into()), (At::Name("Distance"), 0.002.into()), (At::Name("Height"), height.into())]);
    let sh = m.principled(Pbr { base: base.into(), rough: 0.78.into(), spec: 0.32.into(), normal: bump.out("Normal").into(), ..PBR });
    sh.set("Sheen Weight", 0.35).set("Sheen Roughness", 0.4);
    m.output(sh);
    m.viewport(rgb);
    m.done()
}

/// One stripe of toothpaste: a clear coat over a smooth gel, a little translucent.
pub(super) fn paste(name: &str, rgb: [f64; 3]) -> Material {
    let m = new_material(name, false);
    let sh = m.principled(Pbr { base: rgba(rgb, 1.0).into(), rough: 0.22.into(), spec: 0.55.into(), coat: 0.8.into(), coat_rough: 0.06.into(), ..PBR });
    sh.set("Subsurface Weight", 0.12).set("Subsurface Radius", [0.02, 0.012, 0.008]);
    m.output(sh);
    m.viewport(rgb);
    m.done()
}

/// A neon marker's ink: its own light, hotter across the middle.
pub(super) fn neon(name: &str, rgb: [f64; 3], glow: f64) -> Material {
    let m = new_material(name, false);
    let (_, y, _) = m.sep(m.attr_of("mk_pv", "Vector", "GEOMETRY"));
    let core = m.math("POWER", m.math("SUBTRACT", 1.0, m.math1("ABSOLUTE", y)), 2.0);
    let hot = rgba(rgb.map(|c| (0.55 * c + 0.45).min(1.0)), 1.0);
    m.output(m.emission(m.mixc(m.math("MULTIPLY", core, 0.6), rgba(rgb, 1.0), hot), glow));
    m.viewport(rgb);
    m.done()
}

/// The glow round a neon: light on a round shell, fading with the distance from its axis as the camera sees it. The looks
/// leave it out (its viewport alpha is 0).
pub(super) fn halo(name: &str, rgb: [f64; 3], strength: f64) -> Material {
    let m = new_material(name, true);
    let mu = m.math1("ABSOLUTE", m.vdot(m.geometry("Normal"), m.geometry("Incoming")));
    let off = m.math("SUBTRACT", 1.0, m.math("MULTIPLY", mu, mu));
    let fade = m.math1("EXPONENT", m.math("MULTIPLY", off, -1.0 / (STYLE_HALO * STYLE_HALO)));
    m.output(m.add_shader(m.transparent(), m.emission(rgba(rgb, 1.0), m.math("MULTIPLY", fade, strength))));
    m.setting("use_backface_culling", true);
    m.setting("diffuse_color", rgba(rgb, 0.0));
    m.done()
}
