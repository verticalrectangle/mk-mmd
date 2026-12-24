//! What a material's node graph reads of the mesh it is drawn on and of its object, from the graph's record.

use std::collections::{BTreeSet, HashSet};

use serde_json::Value;

/// Texture nodes whose unlinked Vector is the Generated coordinate.
const PROCEDURAL: [&str; 10] = [
    "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_GRADIENT", "TEX_MAGIC", "TEX_BRICK", "TEX_CHECKER", "TEX_WHITE_NOISE",
    "TEX_MUSGRAVE", "TEX_GABOR",
];

/// The nodes of a graph's record.
pub fn nodes(tree: &Value) -> &[Value] {
    tree["nodes"].as_array().map_or(&[], |v| v)
}

fn text<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}

/// What the materials' trees of one mesh read of it.
#[derive(Debug, Clone, Default)]
pub struct Reads {
    /// `generated`, `uv:<map>`, `color:<name>`, `attr:<name>`, `tangent:<map>`; an empty name: the one drawn.
    pub keys: BTreeSet<String>,
    /// `OBJECT:<name>`...: what Attribute nodes read of the object.
    pub object: BTreeSet<String>,
}

impl Reads {
    /// What the graphs `todo` and the node groups in them read (`group`: a group's record by name).
    pub fn of<'a>(mut todo: Vec<&'a Value>, group: impl Fn(&str) -> Option<&'a Value>) -> Reads {
        let mut r = Reads::default();
        let mut seen = HashSet::new();
        while let Some(tree) = todo.pop() {
            if !seen.insert(std::ptr::from_ref(tree)) {
                continue;
            }
            for n in nodes(tree) {
                r.node(n);
                if let Some(g) = n["group"].as_str().and_then(&group) {
                    todo.push(&g["tree"]);
                }
            }
        }
        r
    }

    fn node(&mut self, n: &Value) {
        let kind = text(n, "type");
        let p = &n["props"];
        let unlinked = |name: &str| {
            let s = n["inputs"].as_array().and_then(|v| v.iter().find(|s| s["name"] == name));
            s.is_some_and(|s| s["linked"] == false)
        };
        let gives = |name: &str| {
            n["outputs"].as_array().is_some_and(|v| v.iter().any(|s| s["name"] == name && s["linked"] == true))
        };
        let mut add = |k: String| {
            self.keys.insert(k);
        };
        match kind {
            "TEX_IMAGE" if unlinked("Vector") => add("uv:".into()),
            k if PROCEDURAL.contains(&k) && unlinked("Vector") => add("generated".into()),
            "TEX_COORD" => {
                if gives("UV") {
                    add("uv:".into());
                }
                if gives("Generated") {
                    add("generated".into());
                }
            }
            "UVMAP" => add(format!("uv:{}", text(p, "uv_map"))),
            "ATTRIBUTE" => {
                let (of, name) = (text(p, "attribute_type"), text(p, "attribute_name"));
                if of == "GEOMETRY" {
                    add(format!("attr:{name}"));
                } else {
                    self.object.insert(format!("{of}:{name}"));
                }
            }
            "VERTEX_COLOR" => add(format!("color:{}", text(p, "layer_name"))),
            "NORMAL_MAP" if text(p, "space") == "TANGENT" => add(format!("tangent:{}", text(p, "uv_map"))),
            "TANGENT" if text(p, "direction_type") == "UV_MAP" => add(format!("tangent:{}", text(p, "uv_map"))),
            "TANGENT" => add("generated".into()),
            "NEW_GEOMETRY" if gives("Tangent") => add("generated".into()),
            _ => {}
        }
    }
}
