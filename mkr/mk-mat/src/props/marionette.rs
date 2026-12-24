//! Materials of the marionette's control bars, eyes and threads (`marionette.py`).
use crate::ins;
use crate::kit::Kit;
use crate::material::Mat;

/// `<name>_<role>`: "wood", "eye" or "thread".
pub fn role(k: &Kit, role: &str, colour: [f64; 4]) -> Mat {
    let m = match role {
        "wood" => k.simple_mat(role, colour, ins!["Roughness" => 0.75, "Specular IOR Level" => 0.3]),
        "eye" => k.simple_mat(role, colour, ins!["Roughness" => 0.35, "Metallic" => 0.8]),
        "thread" => k.simple_mat(role, colour, ins!["Roughness" => 0.9, "Specular IOR Level" => 0.2]),
        r => panic!("a marionette has no role {r:?}"),
    };
    m.setting("diffuse_color", colour);
    m
}
