//! breathe: `[look] breathe` in the build (docs/design.md: Lights and the look): every colour the build took from the
//! palette keyed between its value with the project's palette and with the other one, by the mix over clip time.
//!
//! No second build: only what a palette colours is made twice. Each part of the scene is asked for once more with the
//! other palette (its twin) and laid beside the one that was merged; a `[[light]]`'s colour is resolved with both. The
//! makers are deterministic, so a value that differs is one the palette made. Every difference is driven from one scene
//! property, [`PROP`]: the mix, keyed on every frame.
//!
//! - Socket values, RGB and Value nodes of materials and the world, the world's and the materials' viewport colours, the
//!   lights': a driver per channel that differs, colours mixed close to sRGB, other numbers linearly.
//! - A colour ramp, an image or a mesh attribute that differs: the twin's beside this build's and the two outputs mixed by
//!   the breath (colours through a gamma of 1/2.2, a mix, a gamma of 2.2).
//! - Lights: their strength too, mixed and times the `lights` factor.
//!
//! The cast's own materials are left alone. What cannot breathe (a value animated already, a node or a link only one of
//! the two has, a setting that is no number, a node group) keeps this build's value and is listed in the report's `fixed`.
//! Grade B.

use anyhow::{Result, anyhow, bail};
use mk_base::palette::{Palette, linear, resolve};
use mk_base::pyjson::Repr;
use mk_build::breathe::{self as maths, Spec, colour_expr, light_driven, light_expr, light_factor, light_keys, number_expr};
use mk_ctx::rig::children_recursive;
use mk_ctx::{Ctx, Report};
use mk_scene::part::{Lit, Merged, Part, PartMeta};
use mk_scene::{Attribute, AttributeData, Data, FCurveId, Interp, KeyOptions, Light, LightId, Material, MaterialId, Mesh, Object, ObjectId, Scene, WorldId};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, LazyLock};

/// The scene property every breathing value is driven by: the mix on the frame.
pub const PROP: &str = "mk_breathe";
/// The twin's ramp, image or attribute beside this build's.
const SUFFIX: &str = "~breathe";
/// The drivers' variable: the scene's [`PROP`].
const VAR: &str = "m";
/// How many of the values that cannot breathe the log names.
const FIXED_LOG: usize = 12;
/// Two values closer than this are one.
const SAME: f64 = 1e-7;

/// The records of the nodes a crossfade adds.
static NODES: LazyLock<Value> =
    LazyLock::new(|| serde_json::from_str(include_str!("../data/breathe_nodes.json")).expect("the nodes' own file"));

/// Makes a merged part again with the other palette; `None` for one no palette colours (a cast member's model).
pub type Twin<'a> = &'a (dyn Fn(&Merged, &Palette) -> Result<Option<Part>> + Sync);

/// The project's `[look] breathe` and the other palette, when it breathes. The driver asks before it makes twins.
pub fn spec(ctx: &Ctx) -> Result<Option<(Spec, Palette)>> {
    let look = ctx.project.data.get("look").and_then(toml::Value::as_table);
    let Some(sp) = maths::spec(look, "[look] breathe")? else { return Ok(None) };
    let other = maths::palettes(look, "[look] breathe")?.1.ok_or_else(|| anyhow!("[look] breathe: no other palette"))?;
    Ok(Some((sp, other)))
}

pub fn run(ctx: &mut Ctx, twin: Twin) -> Result<Report> {
    let mut report = Report::new();
    let Some((sp, other)) = spec(ctx)? else {
        report.insert("breathes".into(), false.into());
        return Ok(report);
    };
    let frames = ctx.frames();
    let mixes: Vec<f64> = frames.iter().map(|f| maths::frame_mix(&sp, ctx.fps, ctx.frame0 as f64, *f)).collect();
    let path = format!("[\"{PROP}\"]");
    ctx.sc.set_setting(&path, maths::frame_mix(&sp, ctx.fps, ctx.frame0 as f64, ctx.frame0 as f64))?;
    ctx.sc.key(Data::Scene, &path, 0, &frames, &mixes, KeyOptions::interp(Interp::Linear))?;

    let parts: Vec<Merged> = ctx.sc.parts().to_vec();
    let twins = parts.par_iter().map(|p| twin(p, &other)).collect::<Result<Vec<_>>>()?;
    let mut b = Breath { cast: cast_objects(ctx), worn: worn(&ctx.sc), n: Counts::default(), fixed: Vec::new(), done: HashSet::new(), frames, mixes };
    b.cast_materials(&ctx.sc);
    b.unpaired(&ctx.sc, &parts, &twins);
    let mut patches = BTreeMap::new();
    for (part, twin) in parts.iter().zip(&twins).filter_map(|(p, t)| Some((p, t.as_ref()?))) {
        b.part(&mut ctx.sc, part, twin, &sp, &mut patches)?;
    }
    b.attributes(&mut ctx.sc, patches)?;
    for l in ctx.entries("light").cloned().collect::<Vec<_>>() {
        let Some(name) = l.get("name").and_then(Value::as_str) else { continue };
        let Some(Data::Light(la)) = ctx.sc.find::<Object>(name).and_then(|o| ctx.sc.data(o)) else { continue };
        let colour = l.get("color").and_then(Value::as_str).unwrap_or("text");
        let colour = linear(resolve(colour, &other)?)?.map(|c| f64::from(c as f32));
        b.light(&mut ctx.sc, la, colour, None, &sp)?;
    }

    let (n, fixed) = (b.n, b.fixed);
    ctx.log(format_args!(
        "breathe: {} drivers ({} socket values, {} RGB / Value nodes, {} ramps, {} images, {} attributes, {} lights)",
        n.drivers, n.sockets, n.values, n.ramps, n.images, n.attributes, n.lights
    ));
    if !fixed.is_empty() {
        let more = if fixed.len() > FIXED_LOG { " ..." } else { "" };
        let named = fixed.iter().take(FIXED_LOG).map(String::as_str).collect::<Vec<_>>().join("; ");
        ctx.warn(format_args!("breathe: {} values keep this build's colour: {named}{more}", fixed.len()));
    }
    let said = json!({
        "breathes": true, "palette": sp.palette, "keys": sp.keys.len(), "drivers": n.drivers, "sockets": n.sockets,
        "values": n.values, "ramps": n.ramps, "images": n.images, "attributes": n.attributes, "lights": n.lights,
        "world": n.world, "viewport": n.viewport, "fixed": fixed,
    });
    Ok(said.as_object().cloned().unwrap_or_default())
}

/// Every object of the cast: a member's root and what is under it.
fn cast_objects(ctx: &mut Ctx) -> HashSet<ObjectId> {
    let roots: Vec<ObjectId> = ctx.cast.values().map(|m| m.root).filter(|r| ctx.sc.has(*r)).collect();
    let mut out: HashSet<ObjectId> = roots.iter().copied().collect();
    for r in roots {
        out.extend(children_recursive(&mut ctx.sc, r));
    }
    out
}

/// The materials in an object's slots, and every name in the geometry node groups objects have: one of those sets a
/// material no slot holds.
fn worn(sc: &Scene) -> HashSet<String> {
    fn texts(v: &Value, out: &mut HashSet<String>) {
        match v {
            Value::String(s) => _ = out.insert(s.clone()),
            Value::Array(l) => l.iter().for_each(|v| texts(v, out)),
            Value::Object(m) => m.values().for_each(|v| texts(v, out)),
            _ => {}
        }
    }
    let mut out = HashSet::new();
    let mut groups = BTreeSet::new();
    for o in sc.made::<Object>() {
        out.extend(sc[o].material_slots.iter().filter_map(|s| s.material.clone()));
        let nodes = sc[o].modifiers.iter().filter(|m| m.kind == "NODES");
        groups.extend(nodes.filter_map(|m| m.props.0.get("node_group").and_then(mk_scene::Val::as_id).map(|r| r.name.clone())));
    }
    groups.iter().filter_map(|g| sc.node_group(g)).for_each(|r| texts(&r["tree"], &mut out));
    out
}

#[derive(Clone, Copy, Default)]
struct Counts {
    drivers: usize,
    sockets: usize,
    values: usize,
    ramps: usize,
    images: usize,
    attributes: usize,
    lights: usize,
    world: usize,
    viewport: usize,
}

// ------------------------------------------------------------------------------------------------ two graphs compared
/// What holds a node graph: its tree's record, and where its drivers go.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Holder {
    Material(MaterialId),
    World(WorldId),
}

impl Holder {
    fn owner(self) -> Data {
        match self {
            Holder::Material(m) => m.into(),
            Holder::World(w) => w.into(),
        }
    }

    fn nodes(self) -> Data {
        match self {
            Holder::Material(m) => Data::NodeTree(m),
            Holder::World(w) => Data::WorldTree(w),
        }
    }

    fn tree(self, sc: &Scene) -> Option<&Value> {
        match self {
            Holder::Material(m) => sc.lit(m).map(|r| &r["tree"]),
            Holder::World(w) => sc[w].tree.as_ref(),
        }
        .filter(|t| t.is_object())
    }

    fn set_tree(self, sc: &mut Scene, tree: Value) {
        match self {
            Holder::Material(m) => {
                let mut record = sc.lit(m).map(|r| (**r).clone()).unwrap_or_default();
                record["tree"] = tree;
                sc.set_lit(m, record);
            }
            Holder::World(w) => sc.edit(w).tree = Some(tree),
        }
    }
}

/// A driver to make: the path, the item, the expression.
type Drive = (String, i32, String);

/// What two builds of one graph differ in.
#[derive(Default)]
struct Diff {
    drives: Vec<Drive>,
    sockets: usize,
    values: usize,
    ramps: Vec<String>,
    images: Vec<String>,
    fixed: Vec<String>,
}

fn quoted(name: &str) -> String {
    name.replace('\\', "\\\\").replace('"', "\\\"")
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn name_of(n: &Value) -> &str {
    n["name"].as_str().unwrap_or_default()
}

/// A value as numbers, and whether it is one alone; `None` when it is no number (a flag, a text, a datablock).
fn numbers(v: &Value) -> Option<(Vec<f64>, bool)> {
    match v {
        Value::Number(n) => Some((vec![n.as_f64()?], true)),
        Value::Array(l) => Some((l.iter().map(Value::as_f64).collect::<Option<_>>()?, false)),
        _ => None,
    }
}

fn differ(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).any(|(a, b)| (a - b).abs() > SAME)
}

/// Drivers on the channels of `path` that differ: the first three of a colour as a colour's.
fn drive_values(path: &str, colour: bool, a: &[f64], b: &[f64], out: &mut Vec<Drive>) {
    for (k, (a, b)) in a.iter().zip(b).enumerate() {
        if (a - b).abs() > SAME {
            let expr = if colour && k < 3 { colour_expr(*a, *b, VAR) } else { number_expr(*a, *b, VAR) };
            out.push((path.to_owned(), k as i32, expr));
        }
    }
}

fn links(tree: &Value) -> BTreeSet<[&str; 4]> {
    fn of<'a>(l: &'a Value) -> [&'a str; 4] {
        std::array::from_fn(|i| l[i].as_str().unwrap_or_default())
    }
    list(&tree["links"]).iter().map(of).collect()
}

/// A ramp's settings, and its stops to seven decimals.
fn ramp(r: &Value) -> (Vec<&Value>, Vec<i64>) {
    fn flat(v: &Value, out: &mut Vec<i64>) {
        match v {
            Value::Array(l) => l.iter().for_each(|v| flat(v, out)),
            v => out.push((v.as_f64().unwrap_or(0.0) * 1e7).round_ties_even() as i64),
        }
    }
    let mut stops = Vec::new();
    flat(&r["stops"], &mut stops);
    (["interpolation", "color_mode", "hue_interpolation"].iter().map(|k| &r[*k]).collect(), stops)
}

/// What of `a` (this build's graph) differs from `b` (its twin's). `same_image`: whether two image names, one of each,
/// hold one picture. `animated`: the paths that have keys or drivers already.
fn compare(a: &Value, b: &Value, place: &str, animated: &HashSet<String>, same_image: &dyn Fn(&Value, &Value) -> bool) -> Diff {
    let mut d = Diff::default();
    let theirs: HashMap<&str, &Value> = list(&b["nodes"]).iter().map(|n| (name_of(n), n)).collect();
    let ours: HashSet<&str> = list(&a["nodes"]).iter().map(name_of).collect();
    // a stage may have added nodes of its own to this build's since it was made: then the twin's are all among them
    let added = ours.len() > theirs.len() && theirs.keys().all(|n| ours.contains(n));
    if !added {
        if ours.len() != theirs.len() || theirs.keys().any(|n| !ours.contains(n)) {
            let mut odd: Vec<&str> = ours.iter().copied().filter(|n| !theirs.contains_key(n)).collect();
            odd.extend(theirs.keys().filter(|n| !ours.contains(*n)));
            odd.sort_unstable();
            odd.truncate(4);
            d.fixed.push(format!("{place}: nodes only in one build ({})", odd.join(", ")));
            return d;
        }
        if links(a) != links(b) {
            d.fixed.push(format!("{place}: its links differ between the builds"));
            return d;
        }
    }
    for x in list(&a["nodes"]) {
        let name = name_of(x);
        let Some(y) = theirs.get(name) else { continue };
        let at = format!("{place}: node {name}");
        let mut fix = |why: String| d.fixed.push(format!("{at}: {why}"));
        if x["bl_idname"] != y["bl_idname"] {
            fix(format!("{} here, {} in the other", x["bl_idname"].as_str().unwrap_or(""), y["bl_idname"].as_str().unwrap_or("")));
            continue;
        }
        let node = format!("nodes[\"{}\"]", quoted(name));
        if (!x["ramp"].is_null() || !y["ramp"].is_null()) && ramp(&x["ramp"]) != ramp(&y["ramp"]) {
            if animated.iter().any(|p| p.starts_with(&format!("{node}.color_ramp"))) {
                fix("its colour ramp is animated".into());
            } else {
                d.ramps.push(name.to_owned());
            }
        }
        if matches!(x["type"].as_str(), Some("TEX_IMAGE" | "TEX_ENVIRONMENT")) && !same_image(&x["image"], &y["image"]) {
            d.images.push(name.to_owned());
        }
        for (k, v) in x["props"].as_object().into_iter().flatten().filter(|(k, _)| *k != "image") {
            if let Some(w) = y["props"].get(k).filter(|w| *w != v) {
                fix(format!("{k}: {} / {}", v.repr(), w.repr()));
            }
        }
        for io in ["inputs", "outputs"] {
            let (p, q) = (list(&x[io]), list(&y[io]));
            if p.len() != q.len() {
                fix(format!("its {io} differ"));
                continue;
            }
            if io == "outputs" && !matches!(x["type"].as_str(), Some("RGB" | "VALUE")) {
                continue;
            }
            for (i, (s, t)) in p.iter().zip(q).enumerate() {
                if s["value"].is_null() || s["identifier"] != t["identifier"] || (io == "inputs" && s["linked"] == true) || s["value"] == t["value"] {
                    continue;
                }
                let said = s["name"].as_str().unwrap_or_default();
                let (Some((va, _)), Some((vb, _))) = (numbers(&s["value"]), numbers(&t["value"])) else {
                    fix(format!("{io} {said}: {} / {}", s["value"].repr(), t["value"].repr()));
                    continue;
                };
                if va.len() != vb.len() || !differ(&va, &vb) {
                    continue;
                }
                let path = format!("{node}.{io}[{i}].default_value");
                let kind = s["type"].as_str().unwrap_or_default();
                if animated.contains(&path) {
                    fix(format!("{io} {said} is animated"));
                } else if matches!(kind, "INT" | "BOOLEAN") {
                    fix(format!("{io} {said}: whole numbers {} / {}", va.repr(), vb.repr()));
                } else {
                    drive_values(&path, kind == "RGBA", &va, &vb, &mut d.drives);
                    *(if io == "outputs" { &mut d.values } else { &mut d.sockets }) += 1;
                }
            }
        }
    }
    d
}

/// Whether two node groups' graphs differ in anything a palette makes.
fn group_differs(a: &Value, b: &Value) -> bool {
    let d = compare(a, b, "", &HashSet::new(), &|_, _| true);
    !(d.drives.is_empty() && d.ramps.is_empty() && d.fixed.is_empty())
}

// ------------------------------------------------------------------------------------------------ a graph crossfaded
/// Routes every link from node `a`'s outputs through a mix, by the breath, with the same output of `twin`, a node that
/// stands in for it at mix 1 and is put beside it; the twin reads what `a` reads. Answers the factors' drivers.
fn crossfade(tree: &mut Value, a: &str, mut twin: Value, place: &str) -> Result<Vec<Drive>> {
    fn add(nodes: &mut Vec<Value>, kind: &str, name: &str) -> usize {
        let mut n = NODES[kind].clone();
        (n["name"], n["label"]) = (name.into(), name.into());
        nodes.push(n);
        nodes.len() - 1
    }
    let node = list(&tree["nodes"]).iter().find(|n| name_of(n) == a).ok_or_else(|| anyhow!("{place}: no node {}", a.repr()))?.clone();
    let mut all: Vec<Value> = list(&tree["links"]).to_vec();
    let name = name_of(&twin).to_owned();
    for s in list(&node["inputs"]) {
        let id = &s["identifier"];
        if s["linked"] == true {
            if let Some(l) = all.iter().find(|l| l[2] == a && l[3] == *id) {
                let l = json!([l[0], l[1], name, id]);
                all.push(l);
            }
        } else if !s["value"].is_null()
            && let Some(t) = twin["inputs"].as_array_mut().and_then(|l| l.iter_mut().find(|t| t["identifier"] == *id))
        {
            t["value"] = s["value"].clone();
        }
    }
    let mut nodes = Vec::new();
    let mut drives = Vec::new();
    for s in list(&node["outputs"]) {
        let id = s["identifier"].as_str().unwrap_or_default();
        let outs: Vec<Value> = all.iter().filter(|l| l[0] == a && l[1] == id).cloned().collect();
        if outs.is_empty() {
            continue;
        }
        let tag = format!("{a}{SUFFIX}.{id}");
        let (kind, data) = match s["type"].as_str() {
            Some("RGBA") => ("Color", "RGBA"),
            Some("VECTOR") => ("Vector", "VECTOR"),
            _ => ("Float", "FLOAT"),
        };
        let mixer = format!("{tag}.mix");
        let m = add(&mut nodes, "mix_RGBA", &mixer);
        let (one, two, result) = (format!("A_{kind}"), format!("B_{kind}"), format!("Result_{kind}"));
        if kind != "Color" {
            let n = &mut nodes[m];
            n["props"]["data_type"] = data.into();
            n["internal_links"] = json!([[one, result]]);
            for io in ["inputs", "outputs"] {
                for s in n[io].as_array_mut().into_iter().flatten() {
                    let id = s["identifier"].as_str().unwrap_or_default();
                    s["enabled"] = (id == "Factor_Float" || id == one || id == two || id == result).into();
                }
            }
        }
        let factor = list(&nodes[m]["inputs"]).iter().position(|s| s["identifier"] == "Factor_Float").unwrap_or(0);
        drives.push((format!("nodes[\"{}\"].inputs[{factor}].default_value", quoted(&mixer)), 0, VAR.to_owned()));
        for (j, (from, to)) in [(a, &one), (name.as_str(), &two)].into_iter().enumerate() {
            if kind == "Color" {
                let g = format!("{tag}.in{j}");
                add(&mut nodes, "gamma_in", &g);
                all.push(json!([from, id, g, "Color"]));
                all.push(json!([g, "Color", mixer, to]));
            } else {
                all.push(json!([from, id, mixer, to]));
            }
        }
        let (last, socket) = if kind == "Color" {
            let g = format!("{tag}.out");
            add(&mut nodes, "gamma_out", &g);
            all.push(json!([mixer, result, g, "Color"]));
            (g, "Color".to_owned())
        } else {
            (mixer, result)
        };
        for l in outs {
            all.retain(|x| *x != l);
            all.push(json!([last, socket, l[2], l[3]]));
        }
    }
    let to = tree["nodes"].as_array_mut().ok_or_else(|| anyhow!("{place}: no nodes"))?;
    to.push(twin);
    to.append(&mut nodes);
    let end = |l: &Value, i: usize| (l[i].as_str().unwrap_or_default().to_owned(), l[i + 1].as_str().unwrap_or_default().to_owned());
    let (from, into): (HashSet<_>, HashSet<_>) = all.iter().map(|l| (end(l, 0), end(l, 2))).unzip();
    for n in to {
        let name = name_of(n).to_owned();
        for (io, ends) in [("inputs", &into), ("outputs", &from)] {
            for s in n[io].as_array_mut().into_iter().flatten() {
                let key = (name.clone(), s["identifier"].as_str().unwrap_or_default().to_owned());
                s["linked"] = ends.contains(&key).into();
            }
        }
    }
    tree["links"] = all.into();
    Ok(drives)
}

/// A node of `kind` beside node `a`, what the twin has there laid in by `with`.
fn stand_in(kind: &str, a: &str, with: impl FnOnce(&mut Value)) -> Value {
    let mut n = NODES[kind].clone();
    let name = format!("{a}{SUFFIX}");
    (n["name"], n["label"]) = (name.as_str().into(), name.as_str().into());
    with(&mut n);
    n
}

// ------------------------------------------------------------------------------------------------ the breath
/// An attribute some material reads: by mesh, what reads it and what its twin holds.
#[derive(Default)]
struct Patch {
    /// Every mesh whose materials read it, with an object of it.
    meshes: BTreeMap<String, ObjectId>,
    /// The twin's values, on the meshes where they differ.
    theirs: BTreeMap<String, AttributeData>,
    /// The nodes that read it.
    nodes: BTreeSet<(MaterialSlot, String)>,
}

/// A material by its name, for an order that stays.
type MaterialSlot = String;

struct Breath {
    cast: HashSet<ObjectId>,
    n: Counts,
    fixed: Vec<String>,
    /// The materials something shows: a maker may leave one that nothing wears, which nobody sees breathe.
    worn: HashSet<String>,
    /// The graphs done (two parts of a library share a material), and the materials left alone.
    done: HashSet<Holder>,
    frames: Vec<f64>,
    mixes: Vec<f64>,
}

/// A merged part's name for something, as the scene has it.
fn named<'a>(part: &'a Merged, kind: &str, name: &'a str) -> &'a str {
    part.names.get(kind).and_then(|m| m.get(name)).map_or(name, String::as_str)
}

impl Breath {
    fn cast_materials(&mut self, sc: &Scene) {
        for m in self.cast.iter().flat_map(|&o| &sc[o].material_slots).filter_map(|s| s.material.as_deref()) {
            self.done.extend(sc.find::<Material>(m).map(Holder::Material));
        }
    }

    /// The materials objects show that no twin speaks for: a part that could not be made again keeps its colours.
    fn unpaired(&mut self, sc: &Scene, parts: &[Merged], twins: &[Option<Part>]) {
        let of = |(p, t): (&Merged, &Option<Part>)| t.is_none().then(|| (p.kind.clone(), p.name.clone()));
        let alone: HashSet<(String, String)> = parts.iter().zip(twins).filter_map(of).collect();
        let mut said = BTreeSet::new();
        for o in sc.made::<Object>().into_iter().filter(|o| !self.cast.contains(o)) {
            if sc.part_of(o).is_some_and(|(p, _)| alone.contains(p)) {
                said.extend(sc[o].material_slots.iter().filter_map(|s| s.material.clone()));
            }
        }
        self.fixed.extend(said.into_iter().map(|m| format!("material {m}: its maker makes one palette's alone")));
    }

    fn drive(&mut self, sc: &mut Scene, owner: Data, drives: &[Drive]) -> Result<()> {
        let var = format!("[\"{PROP}\"]");
        for (path, index, expr) in drives {
            sc.drive(owner, path, *index, "SCRIPTED", expr, &[(VAR, Data::Scene, &var)])?;
        }
        self.n.drivers += drives.len();
        Ok(())
    }

    /// A colour of a datablock itself (not of its nodes) driven where it differs; whether it is.
    fn colour(&mut self, sc: &mut Scene, owner: Data, path: &str, a: &[f64], b: &[f64], place: &str, what: &str) -> Result<bool> {
        if !differ(a, b) {
            return Ok(false);
        }
        if animated(sc, owner).contains(path) {
            self.fixed.push(format!("{place}: its {what} is animated"));
            return Ok(false);
        }
        let mut drives = Vec::new();
        drive_values(path, true, a, b, &mut drives);
        self.drive(sc, owner, &drives)?;
        Ok(true)
    }

    /// Everything of one part against its twin.
    fn part(&mut self, sc: &mut Scene, part: &Merged, twin: &Part, sp: &Spec, patches: &mut BTreeMap<String, Patch>) -> Result<()> {
        let none = Arc::new(Lit::default());
        let (ours, theirs) = (part.lit.as_ref().unwrap_or(&none), twin.lit.as_ref().unwrap_or(&none));
        let images = Images { part, twin, ours, theirs };
        // which of the twin's materials stands for each of ours: by its name, else (a material named after its colour) by
        // the object's slot that holds it in both
        let mut pairs: BTreeMap<String, &str> = BTreeMap::new();
        for o in &twin.scene.objects {
            let Some(ob) = sc.find::<Object>(named(part, "objects", &o.name)).filter(|o| !self.cast.contains(o)) else { continue };
            for (s, t) in sc[ob].material_slots.iter().zip(&o.material_slots) {
                let (Some(s), Some(t)) = (&s.material, &t.material) else { continue };
                let was = pairs.entry(s.clone()).or_insert(t);
                if *was != t {
                    self.fixed.push(format!("material {s}: the other palette has {} and {} where it is", was.repr(), t.repr()));
                }
            }
        }
        for name in theirs.materials.keys() {
            let here = named(part, "materials", name);
            if self.worn.contains(here) {
                pairs.entry(here.to_owned()).or_insert(name);
            }
        }
        for (name, other) in &pairs {
            let Some(m) = sc.find::<Material>(name) else { continue };
            let Some(record) = theirs.materials.get(*other) else { continue };
            self.material(sc, m, record, &images)?;
        }
        for (name, g) in &theirs.groups {
            if sc.node_group(name).is_some_and(|ours| group_differs(&ours["tree"], &g["tree"])) {
                self.fixed.push(format!("node group {name}: a node group that differs does not breathe"));
            }
        }
        if let Some(w) = &twin.world {
            let name = named(part, "worlds", &w.name).to_owned();
            if sc.info().world.as_deref() == Some(&name)
                && let Some(id) = sc.find::<mk_scene::World>(&name)
            {
                let (place, colour) = (format!("world {name}"), sc[id].color);
                if self.colour(sc, id.into(), "color", &colour, &w.color, &place, "colour")? {
                    self.n.world += 1;
                }
                if let Some(tree) = w.tree.as_ref().filter(|_| sc[id].use_nodes) {
                    self.graph(sc, Holder::World(id), tree, &place, &images)?;
                }
            }
        }
        for l in &twin.scene.lights {
            let Some(la) = sc.find::<Light>(named(part, "lights", &l.name)) else { continue };
            let colour = l.props.0.get("color").and_then(|c| {
                let c = c.as_array()?;
                Some([c.first()?.as_f64()?, c.get(1)?.as_f64()?, c.get(2)?.as_f64()?])
            });
            let Some(colour) = colour else { continue };
            self.light(sc, la, colour, l.props.0.get("energy").and_then(mk_scene::Val::as_f64), sp)?;
        }
        self.reads(sc, part, twin, patches)
    }

    fn material(&mut self, sc: &mut Scene, m: MaterialId, theirs: &Value, images: &Images) -> Result<()> {
        if self.done.contains(&Holder::Material(m)) {
            return Ok(());
        }
        let place = format!("material {}", sc.name(m));
        let Some(ours) = sc.lit(m).cloned() else {
            self.done.insert(Holder::Material(m));
            self.fixed.push(format!("{place}: nothing captured its nodes"));
            return Ok(());
        };
        let colour = |r: &Value| numbers(&r["settings"]["diffuse_color"]).map(|c| c.0);
        if let (Some(a), Some(b)) = (colour(&ours), colour(theirs))
            && self.colour(sc, m.into(), "diffuse_color", &a, &b, &place, "viewport colour")?
        {
            self.n.viewport += 1;
        }
        if sc[m].use_nodes && theirs["tree"].is_object() {
            self.graph(sc, Holder::Material(m), &theirs["tree"], &place, images)?;
        }
        self.done.insert(Holder::Material(m));
        Ok(())
    }

    fn graph(&mut self, sc: &mut Scene, on: Holder, theirs: &Value, place: &str, images: &Images) -> Result<()> {
        if !self.done.insert(on) {
            return Ok(());
        }
        let mut moving = animated(sc, on.nodes());
        moving.extend(animated(sc, on.owner()).iter().filter_map(|p| p.strip_prefix("node_tree.").map(str::to_owned)));
        let Some(ours) = on.tree(sc) else { return Ok(()) };
        let d = compare(ours, theirs, place, &moving, &|a, b| images.same(a.as_str(), b.as_str()));
        self.fixed.extend(d.fixed);
        self.n.sockets += d.sockets;
        self.n.values += d.values;
        let mut drives = d.drives;
        if !(d.ramps.is_empty() && d.images.is_empty()) {
            let mut tree = ours.clone();
            let node = |t: &Value, n: &str| list(&t["nodes"]).iter().find(|x| name_of(x) == n).cloned().unwrap_or_default();
            for n in &d.ramps {
                let ramp = node(theirs, n)["ramp"].take();
                drives.extend(crossfade(&mut tree, n, stand_in("ShaderNodeValToRGB", n, |x| x["ramp"] = ramp), place)?);
                self.n.ramps += 1;
            }
            for n in &d.images {
                let (a, b) = (node(&tree, n), node(theirs, n));
                let (Some(here), Some(there)) = (a["image"].as_str(), b["image"].as_str()) else {
                    self.fixed.push(format!("{place}: node {n}: an image in one build only"));
                    continue;
                };
                if a["type"] != "TEX_IMAGE" {
                    self.fixed.push(format!("{place}: node {n}: a surrounding picture that differs does not breathe"));
                    continue;
                }
                let image = images.bring(sc, there, &format!("{here}{SUFFIX}"))?;
                let twin = stand_in("ShaderNodeTexImage", n, |x| {
                    for k in ["interpolation", "projection", "projection_blend", "extension"] {
                        x["props"][k] = a["props"][k].clone();
                    }
                    (x["props"]["image"], x["image"]) = (image.as_str().into(), image.as_str().into());
                });
                drives.extend(crossfade(&mut tree, n, twin, place)?);
                self.n.images += 1;
            }
            on.set_tree(sc, tree);
        }
        self.drive(sc, on.nodes(), &drives)
    }

    // -------------------------------------------------------------------------------------------- mesh attributes
    /// The mesh attributes the part's materials read, and which of them the twin has other values of.
    fn reads(&mut self, sc: &mut Scene, part: &Merged, twin: &Part, patches: &mut BTreeMap<String, Patch>) -> Result<()> {
        let theirs: HashMap<&str, &str> = twin.scene.objects.iter().filter_map(|o| Some((o.name.as_str(), o.data.as_deref()?))).collect();
        let mut seen = HashSet::new();
        for o in twin.scene.objects.iter().filter(|o| o.kind == "MESH") {
            let Some(ob) = sc.find::<Object>(named(part, "objects", &o.name)).filter(|o| !self.cast.contains(o)) else { continue };
            let mut reads: BTreeMap<String, BTreeSet<(MaterialSlot, String)>> = BTreeMap::new();
            for name in sc[ob].material_slots.iter().filter_map(|s| s.material.as_ref()) {
                let Some(m) = sc.find::<Material>(name).filter(|m| sc[*m].use_nodes) else { continue };
                if let Some(r) = sc.lit(m) {
                    reading(sc, &r["tree"], Some(name), &mut HashSet::new(), &mut |att, node| {
                        reads.entry(att.to_owned()).or_default().insert((node.0.unwrap_or_default().to_owned(), node.1.to_owned()));
                    });
                }
            }
            let Ok(mesh) = sc.mesh_of(ob) else { continue };
            let mesh = sc.name::<Mesh>(mesh).to_owned();
            if reads.is_empty() || !seen.insert(mesh.clone()) && theirs.contains_key(o.name.as_str()) {
                continue;
            }
            let (Ok(a), Some(b)) = (sc.geometry(ob), twin.meshes.iter().find(|m| m.0 == o.name)) else { continue };
            for (att, nodes) in reads {
                let (Some(x), y) = (a.attribute(&att), b.1.attribute(&att)) else { continue };
                let p = patches.entry(att.clone()).or_default();
                p.meshes.insert(mesh.clone(), ob);
                let Some(y) = y else { continue };
                match differs(x, y) {
                    Ok(false) => {}
                    Ok(true) => {
                        p.theirs.insert(mesh.clone(), y.data.clone());
                        p.nodes.extend(nodes);
                    }
                    Err(why) => self.fixed.push(format!("mesh {mesh}: attribute {att}: {why}")),
                }
            }
        }
        Ok(())
    }

    /// Each attribute that differs on some mesh: the twin's values beside it on that mesh and on every other mesh its
    /// readers draw (their own values there), the readers reading both.
    fn attributes(&mut self, sc: &mut Scene, patches: BTreeMap<String, Patch>) -> Result<()> {
        for (att, p) in patches.into_iter().filter(|p| !p.1.theirs.is_empty()) {
            let twin = format!("{att}{SUFFIX}");
            for (mesh, ob) in &p.meshes {
                let own = sc.geometry(*ob)?;
                let Some(own) = own.attribute(&att) else { continue };
                let values = p.theirs.get(mesh).unwrap_or(&own.data).clone();
                sc.attribute(*ob, &twin, own.domain, values)?;
            }
            self.n.attributes += p.theirs.len();
            for (material, node) in p.nodes {
                let Some(m) = sc.find::<Material>(&material) else {
                    self.fixed.push(format!("attribute {att}: read inside a node group"));
                    continue;
                };
                let on = Holder::Material(m);
                let Some(mut tree) = on.tree(sc).cloned() else { continue };
                let place = format!("material {material}");
                let a = list(&tree["nodes"]).iter().find(|n| name_of(n) == node).cloned().unwrap_or_default();
                let mut read = a.clone();
                let name = format!("{node}{SUFFIX}");
                (read["name"], read["label"]) = (name.as_str().into(), name.into());
                read["props"][if a["type"] == "ATTRIBUTE" { "attribute_name" } else { "layer_name" }] = twin.as_str().into();
                let drives = crossfade(&mut tree, &node, read, &place)?;
                on.set_tree(sc, tree);
                self.drive(sc, on.nodes(), &drives)?;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------------------------- lights
    /// A light's colour and strength (`power`: the twin's, when it can differ).
    fn light(&mut self, sc: &mut Scene, la: LightId, colour: [f64; 3], power: Option<f64>, sp: &Spec) -> Result<()> {
        let users: Vec<ObjectId> = sc.scene_objects().into_iter().filter(|&o| sc.data(o) == Some(Data::Light(la))).collect();
        let data = sc.name(la).to_owned();
        let place = format!("light {}", users.first().map_or(data.as_str(), |o| sc.name(*o)));
        let bag = &sc.stored(la).props.0;
        let number = |v: Option<&mk_scene::Val>| v.and_then(mk_scene::Val::as_f64);
        let own: Vec<f64> = bag.get("color").and_then(|c| c.as_array()).into_iter().flatten().filter_map(mk_scene::Val::as_f64).collect();
        let ea = number(bag.get("energy")).unwrap_or(0.0);
        let eb = power.unwrap_or(ea);
        let mut changed = differ(&own, &colour);
        self.colour(sc, la.into(), "color", &own, &colour, &place, "colour")?;
        let factor = users.iter().map(|o| sc.name(*o)).chain([data.as_str()]).map(|n| light_factor(sp, n)).find(|f| *f != 1.0);
        let k = factor.unwrap_or(1.0);
        let driver = sc.anim(la).and_then(|a| {
            a.drivers.iter().find(|d| sc[sc.curve_id(d.fcurve)].data_path == "energy").map(|d| (d.kind.clone(), d.expression.clone()))
        });
        if let Some((kind, expression)) = driver {
            if k != 1.0 && kind != "SCRIPTED" {
                self.fixed.push(format!("{place}: its strength is driven (not by an expression): no `lights` factor"));
            } else if k != 1.0 {
                let expr = light_driven(&expression, k, "mk_m");
                sc.drive(la, "energy", 0, "SCRIPTED", &expr, &[("mk_m", Data::Scene, &format!("[\"{PROP}\"]"))])?;
                changed = true;
            }
        } else if let Some(c) = keyed(sc, la.into(), "energy") {
            let a = sc.curve_values(c, &self.frames)?;
            let b: Vec<f64> = if power.is_some_and(|b| (b - ea).abs() > SAME) { vec![eb; a.len()] } else { a.clone() };
            if let Some(v) = light_keys(&a, &b, k, &self.mixes) {
                sc.key(la, "energy", 0, &self.frames, &v, KeyOptions::interp(Interp::Linear))?;
                changed = true;
            }
        } else if animated(sc, la.into()).contains("energy") {
            self.fixed.push(format!("{place}: its strength is animated by NLA strips"));
        } else if let Some(expr) = light_expr(ea, eb, k, VAR) {
            self.drive(sc, la.into(), &[("energy".into(), 0, expr)])?;
            changed = true;
        }
        self.n.lights += usize::from(changed);
        Ok(())
    }
}

fn keyed(sc: &mut Scene, owner: Data, path: &str) -> Option<FCurveId> {
    sc.fcurve(owner, path, 0).filter(|c| !sc.key_slices(*c).is_empty())
}

/// The data paths keyed (its action, its strips) or driven on a datablock.
fn animated(sc: &Scene, owner: Data) -> HashSet<String> {
    let Some(a) = sc.anim(owner) else { return HashSet::new() };
    fn strips(list: &[mk_scene::NlaStrip], out: &mut Vec<String>) {
        for s in list {
            out.extend(s.action.clone());
            strips(&s.strips, out);
        }
    }
    let mut actions: Vec<String> = a.action.iter().cloned().collect();
    a.nla_tracks.iter().for_each(|t| strips(&t.strips, &mut actions));
    let curves = actions.iter().filter_map(|n| sc.find::<mk_scene::Action>(n)).flat_map(|a| sc[a].fcurves.iter().copied());
    curves.chain(a.drivers.iter().map(|d| d.fcurve)).map(|c| sc[sc.curve_id(c)].data_path.clone()).collect()
}

/// Tells `found` each attribute a graph and its groups read, with the reader: its material (none inside a group) and node.
fn reading<'a>(sc: &'a Scene, tree: &'a Value, material: Option<&'a str>, seen: &mut HashSet<&'a str>, found: &mut dyn FnMut(&str, (Option<&str>, &str))) {
    for n in list(&tree["nodes"]) {
        let att = match n["type"].as_str() {
            Some("ATTRIBUTE") if n["props"]["attribute_type"] == "GEOMETRY" => n["props"]["attribute_name"].as_str(),
            Some("VERTEX_COLOR") => n["props"]["layer_name"].as_str(),
            Some("GROUP") => {
                if let Some(g) = n["group"].as_str().filter(|g| seen.insert(g))
                    && let Some(r) = sc.node_group(g)
                {
                    reading(sc, &r["tree"], None, seen, found);
                }
                None
            }
            _ => None,
        };
        if let Some(att) = att.filter(|a| !a.is_empty()) {
            found(att, (material, name_of(n)));
        }
    }
}

/// Whether two builds' values of an attribute differ; why that cannot be mixed.
fn differs(a: &Attribute, b: &Attribute) -> Result<bool, &'static str> {
    if a.data == b.data && a.domain == b.domain {
        return Ok(false);
    }
    use AttributeData::{Bool, Color, Float, Int, Pair, Vector};
    let alike = match (&a.data, &b.data) {
        (Float(x), Float(y)) => x.len() == y.len(),
        (Vector(x), Vector(y)) => x.len() == y.len(),
        (Color(x), Color(y)) => x.len() == y.len(),
        (Pair(x), Pair(y)) => x.len() == y.len(),
        (Int(_), Int(_)) | (Bool(_), Bool(_)) => return Err("whole numbers that differ"),
        _ => false,
    };
    if alike && a.domain == b.domain { Ok(true) } else { Err("its kind or size differs between the builds") }
}

/// The pictures of a part and of its twin.
struct Images<'a> {
    part: &'a Merged,
    twin: &'a Part,
    ours: &'a Lit,
    theirs: &'a Lit,
}

impl Images<'_> {
    fn same(&self, a: Option<&str>, b: Option<&str>) -> bool {
        let (Some(a), Some(b)) = (a, b) else { return a.is_none() == b.is_none() };
        // the graph names it as the scene does, the part's capture as the part does
        let own = self.part.names.get("images").and_then(|m| m.iter().find(|(_, new)| *new == a)).map_or(a, |(old, _)| old);
        let picture = |l: &'_ Lit, n: &str| l.pictures.iter().find(|p| p.0 == n).map(|p| p.1.clone());
        match (picture(self.ours, own), picture(self.theirs, b)) {
            (Some(a), Some(b)) => return Arc::ptr_eq(&a, &b) || a == b,
            (None, None) => {}
            _ => return false,
        }
        let (Some(x), Some(y)) = (self.ours.images.get(own), self.theirs.images.get(b)) else { return own == b };
        let file = |folder: &Option<std::path::PathBuf>, r: &Value| Some(folder.as_ref()?.join(r["file"].as_str()?));
        if let (Some(p), Some(q)) = (file(&self.part.folder, x), file(&self.twin.folder, y)) {
            return p == q || matches!((std::fs::read(p), std::fs::read(q)), (Ok(p), Ok(q)) if p == q);
        }
        let plain = |r: &Value| {
            let mut r = r.as_object().cloned().unwrap_or_default();
            r.remove("file");
            r
        };
        plain(x) == plain(y)
    }

    /// The twin's picture `image` put in the scene as `name`: a part of that image alone. Its name there.
    fn bring(&self, sc: &mut Scene, image: &str, name: &str) -> Result<String> {
        let Some(record) = self.theirs.images.get(image) else { bail!("breathe: image {}: no capture of it", image.repr()) };
        let mut lit = Lit::default();
        lit.images.insert(name.to_owned(), record.clone());
        lit.pictures.extend(self.theirs.pictures.iter().find(|p| p.0 == image).map(|p| (name.to_owned(), p.1.clone())));
        let file = self.twin.meta.images.iter().find(|i| i.0 == image).and_then(|i| i.1.clone());
        let meta = PartMeta {
            kind: "breathe".into(),
            name: name.to_owned(),
            materials_by_name: true,
            images: vec![(name.to_owned(), file)],
            ..PartMeta::default()
        };
        let merged = sc.merge(Part { meta, lit: Some(Arc::new(lit)), folder: self.twin.folder.clone(), ..Part::default() }, None)?;
        Ok(named(&merged, "images", name).to_owned())
    }
}
