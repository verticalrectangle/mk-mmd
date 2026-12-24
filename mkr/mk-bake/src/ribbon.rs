//! A ribbon's numbers, read off its node group's graph: the walk makes the surface from them (`mkr_rig::ribbonmesh`).

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use mkr_rig::bakerows::RibbonTree;
use mkr_rig::ribbonmesh::Settings;
use mkr_rig::scene::Object;
use serde_json::Value;

use crate::read::{list, node_group};

/// The names of a ribbon's inputs, in [`RibbonTree`]'s order.
const INPUTS: [&str; 3] = ["Grow", "Tail", "Thick"];

struct Graph<'a> {
    nodes: HashMap<&'a str, &'a Value>,
    /// The node a socket (node, identifier) is linked to.
    into: HashMap<(&'a str, &'a str), &'a str>,
}

impl<'a> Graph<'a> {
    fn of(tree: &'a Value) -> Graph<'a> {
        let text = |v: &'a Value| v.as_str().unwrap_or("");
        Graph {
            nodes: list(&tree["nodes"]).iter().map(|n| (text(&n["name"]), n)).collect(),
            into: list(&tree["links"]).iter().map(|l| ((text(&l[2]), text(&l[3])), text(&l[0]))).collect(),
        }
    }

    fn kind(&self, kind: &str) -> impl Iterator<Item = &'a Value> {
        self.nodes.values().copied().filter(move |n| n["bl_idname"] == kind)
    }

    fn one(&self, kind: &str) -> Result<&'a Value> {
        let mut of = self.kind(kind);
        match (of.next(), of.next()) {
            (Some(n), None) => Ok(n),
            _ => bail!("not one {kind}"),
        }
    }

    fn before(&self, node: &Value, socket: &str) -> Result<&'a Value> {
        let name = node["name"].as_str().unwrap_or("");
        self.into.get(&(name, socket)).and_then(|n| self.nodes.get(n)).copied().ok_or_else(|| anyhow!("nothing into {socket} of '{name}'"))
    }

    /// A math node with one operand linked: the node linked into it, the other operand.
    fn math(&self, node: &Value, op: &str) -> Result<(&'a Value, f64)> {
        let operands = &list(&node["inputs"])[..2.min(list(&node["inputs"]).len())];
        let linked = |s: &&Value| s["linked"] == true;
        let free = operands.iter().find(|s| !linked(s));
        match (operands.iter().find(linked), free.and_then(|s| s["value"].as_f64())) {
            (Some(l), Some(v)) if node["bl_idname"] == "ShaderNodeMath" && node["props"]["operation"] == op => {
                Ok((self.before(node, l["identifier"].as_str().unwrap_or(""))?, v))
            }
            _ => bail!("'{}' is no {op} by a number", node["name"]),
        }
    }
}

fn input<'a>(node: &'a Value, id: &str) -> Result<&'a Value> {
    list(&node["inputs"]).iter().find(|s| s["identifier"] == id).map(|s| &s["value"]).ok_or_else(|| anyhow!("no {id} on '{}'", node["name"]))
}

fn settings(tree: &Value) -> Result<Settings> {
    let g = Graph::of(tree);
    let (circle, sub, shape) = (g.one("GeometryNodeCurvePrimitiveCircle")?, g.one("GeometryNodeSubdivideCurve")?, g.one("GeometryNodeTransform")?);
    let (cut, cuts) = g.math(g.before(sub, "Cuts")?, "MULTIPLY")?;
    let (_, near) = g.math(cut, "LESS_THAN")?;
    let (ceil, _) = g.math(g.before(g.before(sub, "Curve")?, "Count")?, "ADD")?;
    let whole = g.before(ceil, list(&ceil["inputs"]).first().and_then(|s| s["identifier"].as_str()).unwrap_or(""))?;
    if ceil["props"]["operation"] != "CEIL" {
        bail!("the count is not rounded up");
    }
    let (_, spacing) = g.math(whole, "DIVIDE")?;
    let floor = g.kind("ShaderNodeMath")
        .find(|n| n["props"]["operation"] == "MAXIMUM" && list(&n["inputs"]).iter().take(2).any(|s| s["linked"] != true && s["value"].as_f64().is_some_and(|v| (v - 1e-6).abs() < 1e-9)))
        .ok_or_else(|| anyhow!("no least radius"))?;
    let (radius, cap) = g.math(g.before(floor, "Value")?, "MULTIPLY")?;
    let (_, half) = g.math(radius, "MULTIPLY")?;
    let number = |v: &Value| v.as_f64().ok_or_else(|| anyhow!("{v} is no number"));
    Ok(Settings {
        resolution: number(input(circle, "Resolution")?)? as usize,
        half,
        aspect: number(&input(shape, "Scale")?[0])?,
        spacing,
        near,
        cap,
        cap_cuts: cuts as u32,
        materials: g.kind("GeometryNodeSetMaterial").count(),
    })
}

/// The ribbon an object is, if it is one; `group`: a node group's record.
pub fn tree<'a>(o: &Object, group: impl Fn(&str) -> Option<&'a Value>) -> Result<Option<RibbonTree>> {
    let Some(m) = o.modifiers.iter().find(|m| m.kind == "NODES" && node_group(m).starts_with("mk_ribbon_")) else { return Ok(None) };
    let name = node_group(m);
    let of = || -> Result<RibbonTree> {
        let rec = group(name).ok_or_else(|| anyhow!("no part and no stage made it"))?;
        let id = |want: &str| list(&rec["interface"]).iter().find(|i| i[0] == "INPUT" && i[1] == want)
            .and_then(|i| i[2].as_str()).map(str::to_owned).ok_or_else(|| anyhow!("no input {want}"));
        Ok(RibbonTree { settings: settings(&rec["tree"])?, modifier: m.name.clone(), inputs: [id(INPUTS[0])?, id(INPUTS[1])?, id(INPUTS[2])?] })
    };
    of().map(Some).with_context(|| format!("ribbon '{}': node group '{name}'", o.name))
}
