//! pillow_cloud: a plump pillow that puffs into a cartoon cloud (`card = "library:pillow_cloud"`).
use crate::graph::{In, Out, Tree};
use crate::kit::{Cols, value_driver};
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::{ins, rgba};

const DOTS: [f64; 3] = [10.0, 7.0, 0.27];
const CLOUD_BASE: f64 = -0.17;
const FLOOR: f64 = 0.12;
const GLOW: f64 = 0.25;

/// 1 inside the polka dots of a staggered grid over the panel's uv (DOTS: cells about 56 x 54 mm on the pillow), 0 between them.
pub fn dots<'t>(nb: &'t Tree, uv: Out) -> Out {
    let (u, v, _) = nb.sep(uv);
    let mut x = nb.math("MULTIPLY", u, DOTS[0]);
    let y = nb.math("MULTIPLY", v, DOTS[1]);
    let row = nb.math1("FLOOR", y);
    x = nb.math("ADD", x, nb.math("MULTIPLY", nb.math("FLOORED_MODULO", row, 2.0), 0.5));
    let fx = nb.math("SUBTRACT", nb.math1("FRACT", x), 0.5);
    let fy = nb.math("SUBTRACT", nb.math1("FRACT", y), 0.5);
    let d = nb.vlen(nb.comb(fx, fy, 0.0));
    nb.math("SUBTRACT", 1.0, nb.smooth(DOTS[2] - 0.025, DOTS[2] + 0.025, d))
}

/// The material of the pillowcase (`part` "case": the print) or of the cord in its seam ("piping"), mixed into the cloud's fluff by the root's `puff` (a driven Value node).
pub fn material(name: &str, col: &Cols<3>, root: &str, puff: f64, part: &str) -> Mat {
    let m = nk::new_material(&format!("{name}_{part}"), false);
    let nb: &Tree = &m;
    let n = nb.node("ShaderNodeValue");
    n.named("mk_puff");
    n.label("mk_puff");
    n.set_out(0, puff);
    nb.drive(value_driver(n, "puff".into(), None).reading("puff", root));
    let k = nb.smooth(0.12, 0.8, n.out(0));
    let obj = nb.texcoord("Object");
    let fabric: In;
    if part == "case" {
        let uv = nb.node("ShaderNodeUVMap").prop("uv_map", "UVMap").out(0);
        fabric = In::from(nb.mixc(dots(nb, uv), rgba(col["case"], 1.0), rgba(col["dots"], 1.0)));
    } else {
        fabric = In::from(rgba(col["piping"], 1.0));
    }
    let weave = nb.noise(
        nb.node("ShaderNodeMapping").set("Vector", obj).set("Scale", [900.0, 900.0, 900.0]).out(0),
        1.0,
        1.0,
        0.5,
    );
    let (_, _, z) = nb.sep(obj);
    let up = nb.smooth(CLOUD_BASE + 0.02, CLOUD_BASE + 0.32, z);
    let cloud = nb.mixc(up, rgba(col["shade"], 1.0), rgba(col["cloud"], 1.0));
    let fluff = nb.noise(obj, 9.0, 3.0, 0.55);
    let height = nb.mixf(k, nb.math("MULTIPLY", weave, 0.4), fluff);
    let bump =
        nb.with("ShaderNodeBump", ins!["Strength" => nb.mixf(k, 0.12, 0.35), "Distance" => 0.004, "Height" => height]);
    let base = nb.mixc(k, fabric, cloud);
    let glow = nb.mixf(k, FLOOR, GLOW);
    let b = nb.principled(Pbr {
        base: base.into(),
        rough: nb.mixf(k, 0.78, 0.95).into(),
        emission: base.into(),
        strength: glow.into(),
        spec: 0.3.into(),
        normal: bump.out("Normal").into(),
        ..PBR
    });
    b.set("Sheen Weight", nb.mixf(k, 0.35, 0.8));
    b.set("Sheen Roughness", 0.4);
    nb.output(b);
    m
}
