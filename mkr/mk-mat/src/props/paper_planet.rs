//! paper_planet: a paper planet on a wooden skewer with a toothpick flag, 0.8 m across (the maths is paper_planet): a ball of paper gores, its top flattened under a calotte (the landing spot), cut-paper craters, a striped cocktail flag. Its motion is keyed at build from its options, every frame or held on a step grid.
use crate::graph::Tree;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

/// A bamboo stick's wood: its colour streaked along its length.
pub fn wood(name: &str, c: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    let p = nb.vmath("MULTIPLY", nb.texcoord("Object"), [90.0, 90.0, 3.0]);
    let k = nb.math("ADD", 0.9, nb.math("MULTIPLY", nb.noise(p, 1.0, 3.0, 0.6), 0.2));
    let b =
        nb.principled(Pbr { base: nb.vscale(rgba(c, 1.0), k).into(), rough: 0.55.into(), spec: 0.35.into(), ..PBR });
    b.set("Coat Weight", 0.15);
    nb.output(b);
    m.setting("diffuse_color", rgba(c, 1.0));
    m
}
