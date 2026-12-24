//! The café kit's material half (`props/cafe_kit.py`): materials named after the prop, its palette, and nodes driven by
//! the prop's animated properties.
use std::sync::{Arc, RwLock};

use anyhow::Result;

use crate::cafe_colors::{Colors, TILT, Tilt};
use crate::graph::{At, Driver, In, Node, Out, Ramp, Tree};
use crate::material::Mat;

/// What a prop's makers share: its name (objects and materials are `NAME_part`), its root object, colours and clock.
#[derive(Clone, Debug)]
pub struct Kit {
    pub name: String,
    pub root: String,
    pub colors: Colors,
    /// The prop's `slots` as given: palette slots and the prop's own colour roles.
    pub slots: Vec<(String, String)>,
    pub fps: f64,
    /// The frame the prop is made on, and what its root's animated properties hold there.
    pub frame: f64,
    /// They are read when a material is made: what a prop adds on the way counts too.
    pub props: Arc<RwLock<Vec<(String, f64)>>>,
}

/// Named colours handed to a maker.
#[derive(Clone, Debug)]
pub struct Cols<const N: usize>(pub Vec<(&'static str, [f64; N])>);

impl<const N: usize> std::ops::Index<&str> for Cols<N> {
    type Output = [f64; N];
    fn index(&self, name: &str) -> &[f64; N] {
        let hit = self.0.iter().find(|c| c.0 == name);
        &hit.unwrap_or_else(|| panic!("no colour {name:?} was given")).1
    }
}

impl Kit {
    pub fn new(name: &str, root: &str, slots: Vec<(String, String)>, fps: f64) -> Result<Kit> {
        let colors = Colors::new(slots.iter().map(|(k, v)| (k.as_str(), v.as_str())))?;
        Ok(Kit { name: name.to_owned(), root: root.to_owned(), colors, slots, fps, frame: 1.0, props: Arc::default() })
    }

    pub fn slot(&self, name: &str) -> [f64; 4] {
        self.colors.slot(name)
    }

    pub fn blend(&self, w: &[(&str, f64)]) -> [f64; 4] {
        self.colors.blend(w)
    }

    pub fn blend_with(&self, w: &[(&str, f64)], t: Tilt) -> [f64; 4] {
        self.colors.blend_with(w, t)
    }

    /// A colour of a maker's table, by name.
    pub fn blend_of(&self, table: &[(&str, &[(&str, f64)])], name: &str) -> [f64; 4] {
        let row = table.iter().find(|r| r.0 == name);
        self.blend_row(row.unwrap_or_else(|| panic!("no colour {name:?} in the table")).1)
    }

    /// A row of slot weights, with `k`, `hue`, `chroma` and `a` among them as in [`Tilt`].
    pub fn blend_row(&self, row: &[(&str, f64)]) -> [f64; 4] {
        let mut tilt = TILT;
        let mut weights = Vec::with_capacity(row.len());
        for &(k, v) in row {
            match k {
                "k" => tilt.k = v,
                "hue" => tilt.hue = v,
                "chroma" => tilt.chroma = v,
                "a" => tilt.a = v,
                _ => weights.push((k, v)),
            }
        }
        self.colors.blend_with(&weights, tilt)
    }

    pub fn light(&self, w: &[(&str, f64)], k: f64) -> [f64; 4] {
        self.colors.light(w, k)
    }

    /// The colour of a role: the prop's own `slots` entry for it, else its default.
    pub fn role(&self, role: &str, default: &str) -> Result<[f64; 4]> {
        let spec = self.slots.iter().find(|s| s.0 == role).map_or(default, |s| &s.1);
        let [r, g, b] = mk_base::palette::linear(&self.colors.hex(spec)?)?;
        Ok([r, g, b, 1.0])
    }

    pub fn oname(&self, base: &str) -> String {
        format!("{}_{base}", self.name)
    }

    /// A material `NAME_base` with only its output node (`get("Material Output")`).
    pub fn new_mat(&self, base: &str) -> Mat {
        let m = Mat::new(&self.oname(base));
        m.node("ShaderNodeOutputMaterial");
        m
    }

    /// One plain Principled material (rough 0.6 unless `inputs` say so).
    pub fn simple_mat(&self, base: &str, color: [f64; 4], inputs: &[(At, In)]) -> Mat {
        let m = self.new_mat(base);
        let b = principled(&m, m.get("Material Output"), crate::ins!["Base Color" => color, "Roughness" => 0.6]);
        for &(k, v) in inputs {
            b.set(k, v);
        }
        m
    }

    /// A Value node that follows the root's property `prop`.
    pub fn param(&self, nt: &Tree, prop: &str) -> Out {
        let now = self.props.read().expect("no maker panics").iter().find(|p| p.0 == prop).map_or(0.0, |p| p.1);
        let name = format!("mk_{prop}");
        let n = nt.node("ShaderNodeValue").named(&name).label(&name).set_out(0, now);
        nt.drive(value_driver(n, "p".into(), Some((self.root.clone(), format!("[\"{prop}\"]")))));
        n.out(0)
    }

    /// A Value node that counts the scene's seconds.
    pub fn clock(&self, nt: &Tree) -> Out {
        let n = nt.node("ShaderNodeValue").named("mk_clock").label("mk_clock").set_out(0, self.frame / self.fps);
        nt.drive(value_driver(n, format!("frame / {}", mk_base::pyjson::g(self.fps)), None));
        n.out(0)
    }
}

/// A driver on a Value node's output: `expression`, with the variable `p` reading an object's property.
pub fn value_driver(n: Node, expression: String, reads: Option<(String, String)>) -> Driver {
    let vars = reads.into_iter().map(|(object, path)| ("p".to_owned(), Some(object), path)).collect();
    Driver { path: format!("nodes[\"{}\"].outputs[0].default_value", n.name()), index: 0, expression, vars }
}

/// A Principled BSDF on the output node `out`, its inputs given by name.
pub fn principled<'t>(nt: &'t Tree, out: Node, inputs: &[(At, In)]) -> Node<'t> {
    let b = nt.with("ShaderNodeBsdfPrincipled", inputs);
    out.set("Surface", b);
    b
}

/// A colour ramp node.
pub fn ramp<'t>(nt: &'t Tree, stops: &[(f64, [f64; 4])], interp: &'static str) -> Node<'t> {
    let stops = stops.iter().map(|(p, c)| (*p as f32, c.map(|v| v as f32))).collect();
    nt.node("ShaderNodeValToRGB").ramp(Ramp { interpolation: interp, stops, ..Ramp::default() })
}
