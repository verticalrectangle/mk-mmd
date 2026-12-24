//! What the bake reads off the materials' and node groups' graph records: what they reach, their keyed sockets,
//! Workbench's reading of them. Grade A.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use mk_base::np::py_round;
use mk_mat::reads::nodes;
use serde_json::{Map, Value, json};

use crate::read::{Owner, Read};

/// The node groups, images and objects graphs reach.
#[derive(Default, Clone)]
pub struct Reach<'a> {
    pub groups: BTreeSet<&'a str>,
    pub images: BTreeSet<&'a str>,
    pub objects: BTreeSet<&'a str>,
}

impl<'a> Reach<'a> {
    fn join(&mut self, o: &Reach<'a>) {
        self.groups.extend(&o.groups);
        self.images.extend(&o.images);
        self.objects.extend(&o.objects);
    }
}

/// The node groups by name, each one's reach found once.
pub struct Groups<'a> {
    pub of: HashMap<&'a str, &'a Value>,
    known: RefCell<HashMap<&'a str, Reach<'a>>>,
}

impl<'a> Groups<'a> {
    pub fn new(of: HashMap<&'a str, &'a Value>) -> Groups<'a> {
        Groups { of, known: RefCell::default() }
    }

    fn tree(&self, tree: &'a Value) -> Reach<'a> {
        let mut out = Reach::default();
        for n in nodes(tree) {
            out.images.extend(n["image"].as_str().filter(|i| !i.is_empty()));
            out.objects.extend(n["props"]["object"]["name"].as_str().filter(|o| !o.is_empty()));
            let Some(g) = n["group"].as_str().filter(|g| !g.is_empty()) else { continue };
            if !out.groups.insert(g) {
                continue;
            }
            let Some(rec) = self.of.get(g) else { continue };
            if !self.known.borrow().contains_key(g) {
                self.known.borrow_mut().insert(g, Reach::default()); // a group within itself: reached once
                let r = self.tree(&rec["tree"]);
                self.known.borrow_mut().insert(g, r);
            }
            out.join(&self.known.borrow()[g]);
        }
        out
    }

    /// What the graphs of `docs` reach, groups followed.
    pub fn reach(&self, docs: impl IntoIterator<Item = &'a Value>) -> Reach<'a> {
        let mut out = Reach::default();
        for d in docs {
            out.join(&self.tree(&d["tree"]));
        }
        out
    }

    /// The first texture node of a graph (bake._texture_node), else one in a group.
    fn texture(&self, tree: &'a Value, seen: &mut BTreeSet<&'a str>) -> Option<&'a Value> {
        let kind = |n: &Value| n["type"].as_str().is_some_and(|t| t.starts_with("TEX_") && t != "TEX_COORD");
        if let Some(n) = nodes(tree).iter().find(|n| kind(n)) {
            return Some(n);
        }
        nodes(tree).iter().filter(|n| n["type"] == "GROUP").find_map(|n| {
            let g = n["group"].as_str()?;
            let rec = self.of.get(g).filter(|_| seen.insert(g))?;
            self.texture(&rec["tree"], seen)
        })
    }

    /// Workbench's record of a material.
    pub fn workbench(&self, doc: &'a Value, image: &dyn Fn(&str) -> Option<&'a Value>) -> Value {
        let s = &doc["settings"];
        let c: Vec<f64> = s["diffuse_color"].as_array().into_iter().flatten().filter_map(Value::as_f64).map(|x| py_round(x, 6)).collect();
        let mut out = json!({"alpha": c.get(3), "color": c.get(..3), "texture": "none"});
        if !on(&s["use_nodes"]) || doc["tree"].is_null() {
            return out;
        }
        let Some(node) = self.texture(&doc["tree"], &mut BTreeSet::new()) else { return out };
        let name = node["image"].as_str().filter(|_| matches!(node["type"].as_str(), Some("TEX_IMAGE" | "TEX_ENVIRONMENT")));
        let (Some(name), Some(im)) = (name, name.and_then(image)) else { return out };
        let prop = |k: &str, or: &str| node["props"][k].as_str().unwrap_or(or).to_owned();
        let more = json!({
            "texture": if base_image(doc) == Some(name) { "glb" } else { "other" }, "image": name,
            "cutoff": !matches!(im["alpha_mode"].as_str(), Some("NONE" | "CHANNEL_PACKED")),
            "premul": im["alpha_mode"] == "PREMUL", "srgb": im["colorspace"] == "sRGB",
            "closest": prop("interpolation", "Linear") == "Closest", "extension": prop("extension", "REPEAT"),
        });
        let Value::Object(more) = more else { unreachable!() };
        out.as_object_mut().expect("made above").extend(more);
        out
    }
}

/// Python's truth of a value.
pub fn on(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The image a glTF export takes as a material's base colour (bake._glb_image): an MMD material's `mmd_base_tex`, else
/// the one linked to the Base Color of the Principled BSDF its output shows.
fn base_image(doc: &Value) -> Option<&str> {
    let tree = &doc["tree"];
    if tree.is_null() || doc["settings"]["use_nodes"] == false {
        return None;
    }
    let node = |name: &str| nodes(tree).iter().find(|n| n["name"] == name);
    let into = |name: &str, socket: &str| {
        // the last link into a socket is the one Blender's list kept
        tree["links"].as_array()?.iter().rev().find(|l| l[2] == name && l[3] == socket).and_then(|l| node(l[0].as_str()?))
    };
    let out = nodes(tree).iter().find(|n| n["type"] == "OUTPUT_MATERIAL" && on(&n["props"]["is_active_output"]))?;
    let shown = into(out["name"].as_str()?, "Surface")?;
    let image = |n: &'_ Value| -> Option<usize> { nodes(tree).iter().position(|x| std::ptr::eq(x, n)) };
    let at = match shown["type"].as_str()? {
        "GROUP" => image(node("mmd_base_tex")?)?,
        "BSDF_PRINCIPLED" => image(into(shown["name"].as_str()?, "Base Color").filter(|n| n["type"] == "TEX_IMAGE")?)?,
        _ => return None,
    };
    nodes(tree)[at]["image"].as_str().filter(|i| !i.is_empty())
}

/// A graph that lets light through (a Transparent BSDF).
pub fn soft(doc: &Value) -> bool {
    nodes(&doc["tree"]).iter().any(|n| n["type"] == "BSDF_TRANSPARENT")
}

/// A graph's socket whose value is keyed or driven: where it is in the record, and per component the evaluator's slot.
pub struct Keyed {
    pub node: String,
    pub socket: String,
    /// `input` or `output`.
    pub io: &'static str,
    /// The node's place in the tree's list, the socket's among its inputs or outputs.
    at: (usize, usize),
    slots: Vec<(usize, usize)>,
}

/// The keyed sockets of the graph `doc`, animated under any of `owners`, by data path.
pub fn keyed(r: &Read, owners: &[Owner], doc: &Value) -> Vec<Keyed> {
    let mut paths: std::collections::BTreeMap<&str, Vec<(usize, usize)>> = Default::default();
    for &o in owners {
        for (path, index) in r.animated(o) {
            let slot = r.slot(o, path, index);
            let e = paths.entry(path).or_default();
            e.extend(slot.map(|s| (index, s)));
        }
    }
    let tree = &doc["tree"];
    paths.into_iter().filter_map(|(path, mut slots)| {
        let (node, io, key) = socket_path(path)?;
        let n = nodes(tree).iter().position(|x| x["name"] == *node)?;
        let list = nodes(tree)[n][if io == "input" { "inputs" } else { "outputs" }].as_array()?;
        let s = match key.parse::<usize>() {
            Ok(i) => i,
            Err(_) => list.iter().position(|s| s["name"] == unquoted(key))?,
        };
        let sock = list.get(s).filter(|s| !s["value"].is_null())?;
        slots.sort_unstable();
        slots.dedup();
        Some(Keyed { node, socket: sock["identifier"].as_str()?.into(), io, at: (n, s), slots })
    }).collect()
}

/// Backslash escapes taken off.
fn plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        out.extend(if c == '\\' { it.next() } else { Some(c) });
    }
    out
}

fn unquoted(s: &str) -> String {
    plain(s.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(s))
}

/// `nodes["NODE"].inputs[KEY].default_value`: the node, `input` or `output`, the key as written.
fn socket_path(p: &str) -> Option<(String, &'static str, &str)> {
    let p = p.strip_prefix("node_tree.").unwrap_or(p).strip_prefix("nodes[\"")?.strip_suffix("].default_value")?;
    let mut end = None;
    let mut escaped = false;
    for (i, c) in p.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => {
                end = Some(i);
                break;
            }
            _ => {}
        }
    }
    let (node, rest) = p.split_at(end?);
    let rest = rest.strip_prefix("\"].")?;
    let (io, key) = match rest.strip_prefix("inputs[") {
        Some(k) => ("input", k),
        None => ("output", rest.strip_prefix("outputs[")?),
    };
    Some((plain(node), io, key))
}

impl Keyed {
    /// Puts the socket's value on the export frame (`slots`: the evaluator's there) into its record, and its rows'
    /// record into the graph's `anim`.
    pub fn apply(&self, doc: &mut Map<String, Value>, slots: &[f64], frames: usize) {
        let list = if self.io == "input" { "inputs" } else { "outputs" };
        let v = &mut doc["tree"]["nodes"][self.at.0][list][self.at.1]["value"];
        let size = match v {
            Value::Array(a) => {
                a.iter_mut().for_each(|x| *x = x.as_f64().into());
                for &(i, s) in &self.slots {
                    if let Some(x) = a.get_mut(i) {
                        *x = slots[s].into();
                    }
                }
                a.len()
            }
            v => {
                *v = self.slots.first().map_or(v.as_f64(), |s| Some(slots[s.1])).into();
                1
            }
        };
        let rec = json!({"node": self.node, "socket": self.socket, "io": self.io, "size": size, "offset": 0, "frames": frames});
        doc["anim"].as_array_mut().expect("a graph's record has its list of keyed sockets").push(rec);
    }
}
