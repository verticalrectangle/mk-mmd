//! Materials of the paper theatre (`sets/paper_theatre.py`), and the printed picture the paper office shares with it.
use crate::ins;
use crate::material::Mat;
use crate::nb::{PBR, Pbr};
use crate::nightkit::new_material;
use crate::props::parent_cutout_mats::{brass, paper};
use crate::rgba;

/// `<name>_<role>` in the role's colour: brass brads, thread and pencil lines, tape, and card for everything else.
pub fn role(name: &str, role: &str, c: [f64; 3]) -> Mat {
    let name = format!("{name}_{role}");
    match role {
        "brad" => brass(&name, c),
        "thread" | "pencil" => {
            let (rough, spec) = if role == "thread" { (0.75, 0.3) } else { (0.45, 0.45) };
            let m = new_material(&name, false);
            m.output(m.principled(Pbr { base: rgba(c, 1.0).into(), rough: rough.into(), spec: spec.into(), ..PBR }));
            m.viewport(c);
            m
        }
        "tape" => paper(&name, c, c.map(|v| f64::min(1.0, 1.05 * v)), None, 0.6, 0.03, 0.02, 0.05),
        _ => paper(&name, c, c.map(|v| f64::min(1.0, 1.12 * v + 0.02)), None, 0.88, 0.09, 0.10, 0.18),
    }
}

/// A picture printed on card, over the mesh's UV. `image` is the picture's name, `mean` its mean colour (linear).
pub fn print(name: &str, image: &str, mean: [f64; 3]) -> Mat {
    let m = new_material(name, false);
    let uv = m.uvmap("UVMap");
    let tex = m.with("ShaderNodeTexImage", ins!["Vector" => uv]).image(image);
    tex.prop("interpolation", "Linear").prop("extension", "EXTEND");
    m.output(m.principled(Pbr { base: tex.out("Color").into(), rough: 0.8.into(), spec: 0.25.into(), ..PBR }));
    m.viewport(mean);
    m
}
