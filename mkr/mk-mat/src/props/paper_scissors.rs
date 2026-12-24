//! paper_scissors: a child's craft scissors of card on a brass split pin, 0.13 m long (the drawing, the turn and the card are paper_scissors, the meshes paper_scissors_parts.py beside it). Drivers on the root's `open` turn the two pieces: nothing runs at render time.
use super::parent_cutout_mats::{brass, paper};
use crate::kit::Cols;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit as nk;
use crate::rgba;

const ROLE_OF: &[(&str, &str)] = &[
    ("blade_a", "blade_a"),
    ("blade_b", "blade_b"),
    ("loop_a", "loop_a"),
    ("loop_b", "loop_b"),
    ("pencil_a", "pencil"),
    ("pencil_b", "pencil"),
    ("brad", "brad"),
];

/// {material: material} (paper_scissors.MATS): card for the blades and handles (its cut edge a little lighter), a pencil line for each blade, brass.
pub fn materials(name: &str, col: &Cols<3>) -> Vec<(&'static str, Mat)> {
    let make = |&(key, role): &(&'static str, &str)| {
        let c = col[role];
        let name = format!("{name}_{key}");
        let m: Mat = match role {
            "brad" => brass(&name, c),
            "pencil" => {
                let m = nk::new_material(&name, false);
                m.output(m.principled(Pbr { base: rgba(c, 1.0).into(), rough: 0.45.into(), spec: 0.45.into(), ..PBR }));
                m.viewport(c);
                m
            }
            _ => paper(&name, c, c.map(|v| f64::min(1.0, 1.12 * v + 0.02)), None, 0.88, 0.09, 0.10, 0.18),
        };
        (key, m)
    };
    ROLE_OF.iter().map(make).collect()
}
