//! Materials of the turntable (Blender side): one material per mesh role of `turntable_layout.MATS`, coloured from the palette (`LAY.Pal`), node trees built with the night kit's node builder (`sets/nightkit.NB`). Every surface glows a FLOOR of its colour (the guitar's rule: nothing renders black) and bright metal gets the guitar's facing-angle glow, so the deck keeps its form in a flat world that it has nothing to reflect.
use crate::kit::Cols;
use crate::material::Mat;
use crate::nightkit::new_material;
use std::f64::consts::PI;

use super::electric_guitar_mats::{FLOOR, Finish, GLOW_HI, GLOW_LO, finish, metal_glow, principled};
use crate::graph::{Driver, In, Node, Out, Tree};
use crate::ins;
use crate::rgba;

const LABEL_R: f64 = 0.0445;
const HOLE_R: f64 = 0.0191;
const DOT_ROWS: [[f64; 2]; 4] = [[0.008, 183.0], [0.0105, 180.0], [0.013, 176.0], [0.0155, 172.0]];
const DOT_R: f64 = 0.0011;

/// (r from the object's z axis, x, y, z) of the shading point in the object's frame.
pub fn radius<'t>(nb: &'t Tree) -> (Out, Out, Out, Out) {
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    (nb.vlen(nb.comb(x, y, 0.0)), x, y, z)
}

/// Emission = FLOOR x col (a socket), as `_principled` sets for a plain colour.
pub fn floor_glow<'t>(nb: &'t Tree, b: Node<'t>, col: Out) {
    b.set("Emission Color", nb.mixc_with(1.0, col, [FLOOR, FLOOR, FLOOR, 1.0], "MULTIPLY", true));
    b.set("Emission Strength", 1.0);
}

/// The paper label: its colour with two thin printed rings, one inside the edge and one round the hole.
pub fn label<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3], ink: [f64; 3]) {
    let (r, _, _, _) = radius(nb);
    let e = 0.00012;
    let ring = |r0, r1| {
        nb.math("MULTIPLY", nb.smooth(r0 - e, r0 + e, r), nb.math("SUBTRACT", 1.0, nb.smooth(r1 - e, r1 + e, r)))
    };
    let rings = nb.math("MAXIMUM", ring(LABEL_R - 0.004, LABEL_R - 0.0033), ring(HOLE_R + 0.003, HOLE_R + 0.0036));
    let col = nb.mixc(rings, rgba(colour, 1.0), rgba(ink, 1.0));
    b.set("Base Color", col);
    floor_glow(nb, b, col);
}

/// Felt: a fine fibre noise in the colour and the bump it makes.
pub fn felt<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3]) {
    let fibre = nb.noise(nb.texcoord("Object"), 2200.0, 6.0, 0.7);
    b.set(
        "Base Color",
        nb.mixc(fibre, rgba(colour.map(|c| 0.86 * c), 1.0), rgba(colour.map(|c| f64::min(1.0, 1.12 * c)), 1.0)),
    );
    b.set(
        "Normal",
        nb.node("ShaderNodeBump").set("Strength", 0.25).set("Distance", 0.0002).set("Height", fibre).out("Normal"),
    );
}

/// Four rows of strobe dots on the platter's bevel (platter frame: z over the plate, the bevel about 45 degrees).
pub fn dots<'t>(nb: &'t Tree, b: Node<'t>, dark: [f64; 3], bright: [f64; 3]) {
    let (x, y, z) = nb.sep(nb.texcoord("Object"));
    let a = nb.math("ARCTAN2", y, x);
    let mut rows: Option<Out> = None;
    for [zk, nk] in DOT_ROWS {
        let pitch = 2.0 * PI * 0.16 / nk;
        let u = nb.math("SUBTRACT", nb.math1("FRACT", nb.math3("MULTIPLY_ADD", a, nk / (2.0 * PI), 0.5)), 0.5);
        let dv = nb.math("MULTIPLY", nb.math("SUBTRACT", z, zk), 2f64.sqrt());
        let d = nb.vlen(nb.comb(nb.math("MULTIPLY", u, pitch), dv, 0.0));
        let dot = nb.math("SUBTRACT", 1.0, nb.smooth(DOT_R - 0.00018, DOT_R + 0.00018, d));
        rows = Some(rows.map_or(dot, |r| nb.math("MAXIMUM", r, dot)));
    }
    let col = nb.mixc(rows, rgba(dark, 1.0), rgba(bright, 1.0));
    b.set("Base Color", col);
    b.set("Metallic", nb.math("MULTIPLY", rows, 0.9));
    b.set("Roughness", nb.math3("MULTIPLY_ADD", rows, -0.2, 0.45));
    floor_glow(nb, b, col);
    b.set(
        "Normal",
        nb.node("ShaderNodeBump").set("Strength", 0.6).set("Distance", 0.0004).set("Height", rows).out("Normal"),
    );
}

/// Brushed aluminium: the roughness streaked along X.
pub fn brushed<'t>(nb: &'t Tree, b: Node<'t>, rough: f64) {
    let p =
        nb.with("ShaderNodeMapping", ins!["Vector" => nb.texcoord("Object"), "Scale" => [6.0, 900.0, 900.0]]).out(0);
    b.set("Roughness", nb.math3("MULTIPLY_ADD", nb.noise(p, 1.0, 4.0, 0.6), 0.14, rough - 0.07));
}

const LAMP_GLOW: f64 = 6.0;
const LED_GLOW: f64 = 5.0;
const EXPR_LED: [(&str, &str); 2] =
    [("led33", "0.0 if abs(rpm) > 39 else 1.0"), ("led45", "1.0 if abs(rpm) > 39 else 0.0")];

const KEY_LIGHT: [f64; 3] = [-0.35, -0.55, 0.76];
const SHEEN: f64 = 0.55;
const GLOSS: f64 = 0.22;

/// The light a record's grooves throw back: a bright bar and a soft fan toward a key light, stronger where `grooved`, over
/// the FLOOR of its colour.
pub fn groove_sheen(nb: &Tree, b: Node, colour: [f64; 3], paper: [f64; 3], grooved: Out, x: Out, y: Out) {
    let n = KEY_LIGHT.iter().map(|c| c * c).sum::<f64>().sqrt();
    let to_object = |v: In| {
        nb.node("ShaderNodeVectorTransform")
            .prop("vector_type", "VECTOR")
            .prop("convert_from", "WORLD")
            .prop("convert_to", "OBJECT")
            .set(0, v)
            .out(0)
    };
    let h = nb.vmath(
        "ADD",
        nb.vmath1("NORMALIZE", to_object(nb.geometry("Incoming").into())),
        nb.vmath1("NORMALIZE", to_object(KEY_LIGHT.map(|c| c / n).into())),
    );
    let (hx, hy, _) = nb.sep(h);
    let hxy = nb.comb(hx, hy, 0.0);
    let (hnx, hny, _) = nb.sep(nb.vmath1("NORMALIZE", hxy));
    let (rnx, rny, _) = nb.sep(nb.vmath1("NORMALIZE", nb.comb(x, y, 0.0)));
    let c = nb.math("SUBTRACT", nb.math("MULTIPLY", rnx, hny), nb.math("MULTIPLY", rny, hnx));
    let c2 = nb.math("MULTIPLY", c, c);
    let bar = nb.math1("EXPONENT", nb.math("MULTIPLY", c2, -1.0 / (2.0 * 0.06f64.powi(2))));
    let soft = nb.math1("EXPONENT", nb.math("MULTIPLY", c2, -1.0 / (2.0 * 0.35f64.powi(2))));
    let lit = nb.math("MINIMUM", nb.math("MULTIPLY", nb.vlen(hxy), 2.5), 1.0);
    let mut s = nb.math(
        "MULTIPLY",
        nb.math("MULTIPLY", nb.math3("MULTIPLY_ADD", bar, SHEEN, nb.math("MULTIPLY", soft, 0.1)), lit),
        nb.math3("MULTIPLY_ADD", grooved, 0.85, 0.15),
    );
    let fresnel = nb.node("ShaderNodeLayerWeight").set("Blend", 0.3).out("Fresnel");
    s = nb.math3("MULTIPLY_ADD", fresnel, GLOSS, s);
    let sheen = nb.mixc_with(1.0, rgba(paper, 1.0), nb.comb(s, s, s), "MULTIPLY", true);
    b.set("Emission Color", nb.mixc_with(1.0, rgba(colour.map(|v| FLOOR * v), 1.0), sheen, "ADD", false));
    b.set("Emission Strength", 1.0);
}

const GROOVE_IN: f64 = 0.054;
const GROOVE_OUT: f64 = 0.08415;

/// Grooves and the groove sheen on the record (see the module docstring).
pub fn vinyl<'t>(nb: &'t Tree, b: Node<'t>, colour: [f64; 3], paper: [f64; 3]) {
    let (r, x, y, _) = radius(nb);
    let grooved = nb.math(
        "MULTIPLY",
        nb.smooth(GROOVE_IN - 0.0004, GROOVE_IN, r),
        nb.math("SUBTRACT", 1.0, nb.smooth(GROOVE_OUT, GROOVE_OUT + 0.0004, r)),
    );
    let bands = nb
        .with(
            "ShaderNodeTexNoise",
            ins!["W" => nb.math("MULTIPLY", r, 520.0), "Scale" => 1.0, "Detail" => 3.0, "Roughness" => 0.55],
        )
        .prop("noise_dimensions", "1D")
        .out("Fac");
    let tone = nb.math3("MULTIPLY_ADD", bands, 0.55, 0.72);
    let shade = nb.math("ADD", 1.0, nb.math("MULTIPLY", grooved, nb.math("SUBTRACT", tone, 1.0)));
    b.set("Base Color", nb.mixc_with(1.0, rgba(colour, 1.0), nb.comb(shade, shade, shade), "MULTIPLY", true));
    b.set("Roughness", nb.math3("MULTIPLY_ADD", grooved, 0.16, 0.1));
    groove_sheen(nb, b, colour, paper, grooved, x, y);
}

/// Role: roughness, metallic, further Principled inputs.
const FINISH: &[Finish] = &[
    ("plate", 0.34, 1.0, &[]),
    ("metal", 0.16, 1.0, &[]),
    ("body", 0.55, 0.0, &[("Specular IOR Level", 0.35)]),
    ("rubber", 0.8, 0.0, &[("Specular IOR Level", 0.25)]),
    ("dark", 0.85, 0.0, &[("Specular IOR Level", 0.2)]),
    ("cartridge", 0.32, 0.0, &[("Coat Weight", 0.4), ("Coat Roughness", 0.12)]),
    ("mat", 1.0, 0.0, &[("Sheen Weight", 1.0), ("Sheen Roughness", 0.45), ("Specular IOR Level", 0.15)]),
    ("label", 0.62, 0.0, &[("Specular IOR Level", 0.3)]),
    ("vinyl", 0.12, 0.0, &[("Specular IOR Level", 0.6), ("Coat Weight", 0.25), ("Coat Roughness", 0.06)]),
    ("rim", 0.45, 0.0, &[]),
    ("lamp", 0.4, 0.0, &[]),
    ("led33", 0.4, 0.0, &[]),
    ("led45", 0.4, 0.0, &[]),
];

/// Whose colour a role takes.
fn colour_role(role: &str) -> &str {
    match role {
        "rim" | "rubber" | "dark" => "body",
        "led33" | "led45" => "lamp",
        r => r,
    }
}

/// A speed lamp: FLOOR when off, LED_GLOW when its speed is the one set (a driver on the root's `rpm`).
fn led(nb: &Tree, b: Node, role: &str, root: &str) {
    let name = format!("mk_{role}");
    let v = nb.node("ShaderNodeValue").named(&name).label(&name);
    b.set("Emission Strength", nb.math3("MULTIPLY_ADD", v.out(0), LED_GLOW - FLOOR, FLOOR));
    let expression = EXPR_LED.iter().find(|e| e.0 == role).map_or("", |e| e.1);
    let vars = vec![("rpm".into(), Some(root.into()), "[\"rpm\"]".into())];
    nb.drive(Driver {
        path: format!("nodes[\"{name}\"].outputs[0].default_value"),
        index: 0,
        expression: expression.into(),
        vars,
    });
}

/// `<name>_<role>`; `col` holds the colour of each role, `root` is the object whose `rpm` the speed lamps read.
pub fn role(name: &str, role: &str, col: &Cols<3>, root: &str) -> Mat {
    let &(_, rough, metal, extra) = finish(FINISH, role);
    let m = new_material(&format!("{name}_{role}"), false);
    let nb: &Tree = &m;
    let colour = col[colour_role(role)];
    let b = principled(nb, colour, rough, metal, extra);
    nb.output(b);
    match role {
        "plate" | "metal" => {
            metal_glow(nb, b, GLOW_LO, GLOW_HI);
            if role == "plate" {
                brushed(nb, b, rough);
            }
        }
        "vinyl" => vinyl(nb, b, colour, col["paper"]),
        "label" => label(nb, b, colour, col["print"]),
        "mat" => felt(nb, b, colour),
        "rim" => dots(nb, b, colour, col["plate"]),
        "lamp" => {
            b.set("Emission Strength", LAMP_GLOW);
        }
        "led33" | "led45" => led(nb, b, role, root),
        _ => {}
    }
    m
}
