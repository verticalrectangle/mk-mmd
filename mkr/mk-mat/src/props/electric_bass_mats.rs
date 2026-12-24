//! Materials of the electric bass: the guitar's makers with a finish table of its own.
use super::electric_guitar_mats::{Finish, from_table};
use crate::material::Mat;

/// Role: roughness, metallic, further Principled inputs.
const FINISH: &[Finish] = &[
    ("body", 0.3, 0.0, &[("Coat Weight", 1.0), ("Coat Roughness", 0.035)]),
    ("pickguard", 0.38, 0.0, &[("Coat Weight", 0.25), ("Coat Roughness", 0.2)]),
    ("guard_core", 0.5, 0.0, &[]),
    ("neck", 0.42, 0.0, &[("Coat Weight", 0.35), ("Coat Roughness", 0.3)]),
    ("fretboard", 0.5, 0.0, &[("Coat Weight", 0.15), ("Coat Roughness", 0.35)]),
    ("hardware", 0.2, 1.0, &[]),
    ("frets", 0.26, 1.0, &[]),
    ("strings", 0.3, 0.9, &[]),
    ("knobs", 0.36, 0.0, &[("Coat Weight", 0.3), ("Coat Roughness", 0.2)]),
    ("cable", 0.45, 0.0, &[]),
    ("pick", 0.3, 0.0, &[("Coat Weight", 0.5), ("Coat Roughness", 0.1)]),
    ("inlay", 0.34, 0.0, &[]),
    ("dark", 0.6, 0.0, &[]),
    ("stripe", 0.3, 0.0, &[("Coat Weight", 1.0), ("Coat Roughness", 0.035)]),
];

/// `<name>_<role>` in the colour the role takes.
pub fn role(name: &str, role: &str, colour: [f64; 3]) -> Mat {
    from_table(FINISH, name, role, colour)
}
