//! Formulas: a function of a point (`lambda p, n, uv, t: ...`) turned once into a flat list of number operations, which
//! then runs as a loop over many points ([`cpu`]) or as WGSL on the graphics card ([`wgsl`]).
//!
//! The list comes from running the function on [`ir::Scalar`]s instead of numbers: small loops unroll, calls go inline,
//! a condition on the point becomes a choice between both its results, and what does not depend on the point is worked
//! out on the spot. So whatever the language can say about numbers and vectors is a formula, and both sides compute the
//! same thing from the same list.
pub mod cpu;
pub mod ir;
pub mod noise;
pub mod trace;
pub mod wgsl;

pub use ir::{Build, Formula, Scalar};

use mk_mat::graph::{In, Node, Tree};

use crate::lang::{Res, Value, type_error};

/// Compile a function of the file. `inputs` are the parameters it may have, out of `p` (the point), `n` (the normal),
/// `uv` and `t` (seconds); `widths` the numbers of results it may give; `colour` a colour's linear numbers by name.
pub fn of(
    func: &Value,
    inputs: &[&str],
    widths: &[usize],
    colour: &dyn Fn(&str) -> Option<[f64; 3]>,
) -> Res<Formula> {
    let Value::Func(f) = func else {
        return Err(type_error(format!("a formula is a function of the file, not {}", func.type_name())));
    };
    let given: Vec<(&str, usize)> = inputs.iter().map(|n| (*n, size(n))).collect();
    trace::formula(f, &given, widths, colour)
}

fn size(input: &str) -> usize {
    match input {
        "p" | "n" => 3,
        "uv" => 2,
        "t" => 1,
        other => panic!("no formula is given {other}"),
    }
}

/// The formula as one node of a material, wired: `Color` and `Value` are its results. `p` and `n` are the object's own
/// coordinates and normal; a scene runs at `fps`. Only what the formula reads is asked of the mesh. The looks that do
/// not read a material's graph (pencil, cut-out, flat fills) do not show it.
pub fn node<'t>(f: &Formula, tree: &'t Tree, fps: f64) -> Node<'t> {
    let mut made: Vec<(&str, Node)> = Vec::new();
    let mut inputs = Vec::with_capacity(f.inputs.len());
    for name in &f.inputs {
        let (whole, part) = name.split_once('.').unwrap_or((name, "0"));
        let at = made.iter().position(|m| m.0 == whole).unwrap_or_else(|| {
            let n = if whole == "t" {
                let n = tree.node("ShaderNodeValue");
                tree.drive(mk_mat::kit::value_driver(n, format!("frame / {}", mk_base::pyjson::g(fps)), None));
                n
            } else {
                let socket = match whole {
                    "p" => "Object",
                    "n" => "Normal",
                    "uv" => "UV",
                    other => panic!("a material has no {other}"),
                };
                let from = tree.node("ShaderNodeTexCoord").out(socket);
                tree.node("ShaderNodeSeparateXYZ").set(0, from)
            };
            made.push((whole, n));
            made.len() - 1
        });
        let part: usize = part.parse().expect("an input is NAME.PLACE");
        inputs.push((name.clone(), In::from(made[at].1.out(part))));
    }
    tree.formula(wgsl::function(f, "NAME"), inputs)
}
