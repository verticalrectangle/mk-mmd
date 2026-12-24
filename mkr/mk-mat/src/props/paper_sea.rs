//! paper_sea: a sea of cut paper worked as a toy theatre's wave machine (the layout, the motion and the card are paper_sea, the meshes paper_sea_parts.py beside it).
use crate::graph::Tree;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

pub fn plain(name: &str, c: [f64; 3]) -> Mat {
    let m = nk::new_material(name, false);
    let nb: &Tree = &m;
    nb.output(nb.principled(Pbr { base: rgba(c, 1.0).into(), rough: 0.9.into(), spec: 0.1.into(), ..PBR }));
    m.setting("diffuse_color", rgba(c, 1.0));
    m
}
