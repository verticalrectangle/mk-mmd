//! The finished scene as the bake reads it: what draws, what is keyed, how each surface moves. Grade A.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow, bail};
use mkr_rig::eval::Evaluator;
use mkr_rig::scene::{AnimData, Bag, Generic, IdRef, Modifier, Object, Scene as Doc, ShapeKeys, Val};
use serde_json::{Map, Value, json};

/// Whose animation: the collection of `bpy.data`, the name, whether its node tree's.
pub type Owner<'a> = (&'static str, &'a str, bool);

pub struct Read<'a> {
    pub doc: &'a Doc,
    ev: &'a Evaluator<'static>,
    /// Every object of the scene once: a collection's own, then its children's.
    pub order: Vec<usize>,
    /// Collection -> those it is in (the scene's own is no datablock).
    parents: HashMap<&'a str, Vec<&'a str>>,
}

/// How an object's surface moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Moves<'a> {
    /// Its matrix and shape keys alone.
    Still,
    /// By an armature's bones too.
    Skinned(&'a str),
    /// Any other way: its vertices by frame.
    ByFrame,
}

/// Python's truth of a property.
pub fn on(v: &Val) -> bool {
    match v {
        Val::Null => false,
        Val::Bool(b) => *b,
        Val::Int(i) => *i != 0,
        Val::Num(x) => *x != 0.0,
        Val::Str(s) => !s.is_empty(),
        Val::List(l) => !l.is_empty(),
        Val::Id(_) => true,
        Val::Map(m) => !m.is_empty(),
    }
}

pub fn prop<'a>(o: &'a Object, k: &str) -> Option<&'a Val> {
    o.props.0.get(k)
}
fn flag(b: &Bag, k: &str) -> bool {
    b.get(k).is_some_and(on)
}

/// Whether a modifier counts in a render.
fn rendered(m: &Modifier) -> bool {
    flag(&m.props.0, "show_render")
}

pub fn node_group(m: &Modifier) -> &str {
    m.props.0.get("node_group").and_then(Val::as_id).map_or("", |g: &IdRef| &g.name)
}

/// A text: its letters are made by a Geometry Nodes tree of the text stage.
pub fn is_text(o: &Object) -> bool {
    o.modifiers.iter().any(|m| m.kind == "NODES" && node_group(m).starts_with("mk_text_"))
}

/// Curves, surfaces, letters, metaballs: Blender draws the mesh it makes of them.
pub fn made_of_curves(o: &Object) -> bool {
    matches!(o.kind.as_str(), "CURVE" | "SURFACE" | "FONT" | "META")
}

impl<'a> Read<'a> {
    pub fn new(doc: &'a Doc, ev: &'a Evaluator<'static>) -> Result<Read<'a>> {
        let master = doc.collections.first().ok_or_else(|| anyhow!("the scene has no collection"))?;
        let mut order = Vec::new();
        let (mut seen, mut entered) = (HashSet::new(), HashSet::new());
        fn walk<'a>(doc: &'a Doc, c: &str, order: &mut Vec<usize>, seen: &mut HashSet<usize>, entered: &mut HashSet<&'a str>) {
            let Some(i) = doc.index_of::<mkr_rig::scene::Collection>(c) else { return };
            let c = &doc.collections[i];
            if !entered.insert(&c.name) {
                return;
            }
            order.extend(c.objects.iter().filter_map(|o| doc.index_of::<Object>(o)).filter(|&o| seen.insert(o)));
            c.children.iter().for_each(|x| walk(doc, x, order, seen, entered));
        }
        walk(doc, &master.name, &mut order, &mut seen, &mut entered);
        let mut parents: HashMap<&str, Vec<&str>> = HashMap::new();
        for c in &doc.collections[1..] {
            c.children.iter().for_each(|x| parents.entry(x).or_default().push(&c.name));
        }
        Ok(Read { doc, ev, order, parents })
    }

    pub fn object(&self, name: &str) -> Option<&'a Object> {
        self.doc.index_of::<Object>(name).map(|i| &*self.doc.objects[i])
    }

    /// A JSON table the stages left on the scene.
    pub fn table(&self, key: &str) -> Value {
        let text = self.doc.scene.custom.0.get(key).and_then(Val::as_str);
        text.and_then(|t| serde_json::from_str(t).ok()).unwrap_or(Value::Null)
    }

    fn anim(&self, (collection, name, tree): Owner) -> Option<&'a AnimData> {
        self.doc.anim_of(collection, name, tree.then_some("node_tree"))
    }

    /// The channels keyed (by its action and its strips') or driven on an owner.
    pub fn animated(&self, o: Owner) -> Vec<(&'a str, usize)> {
        let Some(a) = self.anim(o) else { return Vec::new() };
        let actions = a.action.iter().chain(a.nla_tracks.iter().flat_map(|t| &t.strips).filter_map(|s| s.action.as_ref()));
        let keyed = actions.filter_map(|n| self.doc.action(n).ok()).flat_map(|a| a.fcurves.iter().copied());
        keyed.chain(a.drivers.iter().map(|d| d.fcurve)).map(|c| {
            let c = &self.doc.fcurves[c];
            (c.data_path.as_str(), c.array_index as usize)
        }).collect()
    }

    /// Where a frame's values hold an owner's channel.
    pub fn slot(&self, (collection, name, tree): Owner, path: &str, index: usize) -> Option<usize> {
        let o = mkr_rig::scene::Owner { collection: collection.into(), name: name.into(), embedded: tree.then(|| "node_tree".into()) };
        self.ev.anim().slot(&o, path, index)
    }

    /// Its visibility in renders is keyed.
    pub fn hide_keyed(&self, o: &Object) -> bool {
        let action = self.anim(("objects", &o.name, false)).and_then(|a| self.doc.action(a.action.as_deref()?).ok());
        action.is_some_and(|a| a.fcurves.iter().any(|&c| self.doc.fcurves[c].data_path == "hide_render"))
    }
    /// It may show in a render.
    pub fn renders(&self, o: &Object) -> bool {
        !o.hide_render || self.hide_keyed(o)
    }
    /// It shows in the outputs of one aspect whatever its visibility says.
    pub fn always(&self, o: &Object) -> bool {
        o.custom.0.contains_key("mk_aspect") && !self.hide_keyed(o)
    }

    /// An object's collections and theirs, in the order a look's rules meet them.
    fn collections(&self, o: &'a Object) -> Vec<&'a str> {
        let master = &self.doc.collections[0].name;
        let mut out: Vec<&str> = Vec::new();
        let mut todo: Vec<&str> = o.collections.iter().filter(|c| *c != master).map(String::as_str).collect();
        while let Some(c) = todo.pop() {
            if !out.contains(&c) {
                out.push(c);
                todo.extend(self.parents.get(c).into_iter().flatten());
            }
        }
        out
    }

    /// What a look's rules read of an object: its collections, the names of its custom properties that hold something.
    pub fn sorted_by(&self, o: &'a Object) -> (Value, Value) {
        let mut props: Vec<&str> = o.custom.0.iter()
            .filter(|(k, v)| !k.as_str().starts_with('_') && !matches!(v, Val::Map(_)) && on(v))
            .map(|(k, _)| k.as_str()).collect();
        props.sort_unstable();
        (json!(self.collections(o)), json!(props))
    }

    /// The objects in collections a render of the first view layer includes.
    pub fn enabled(&self) -> HashSet<&'a str> {
        let layers = self.doc.view_layers.first().map(|v| &v.layer_collections);
        let mut out = HashSet::new();
        let mut todo = vec![0];
        while let Some(c) = todo.pop() {
            let c = &self.doc.collections[c];
            if c.hide_render || layers.and_then(|l| l.get(&c.name)).is_some_and(|l| l.exclude) {
                continue;
            }
            out.extend(c.objects.iter().map(String::as_str));
            todo.extend(c.children.iter().filter_map(|x| self.doc.index_of::<mkr_rig::scene::Collection>(x)));
        }
        out
    }

    pub fn shape_keys(&self, o: &Object) -> Option<&'a ShapeKeys> {
        self.doc.shape_keys_of(o).ok().flatten().filter(|_| o.kind == "MESH")
    }

    fn armature(&self, name: &str) -> Option<&'a str> {
        self.object(name).filter(|a| a.kind == "ARMATURE").map(|a| a.name.as_str())
    }
    /// The armature that deforms an object: its first Armature modifier's, else its parent.
    pub fn armature_of(&self, o: &Object) -> Option<&'a str> {
        let of = |m: &Modifier| m.props.0.get("object").and_then(Val::as_id).and_then(|a| self.armature(&a.name));
        o.modifiers.iter().filter(|m| m.kind == "ARMATURE").find_map(of)
            .or_else(|| self.armature(o.parent.as_deref().filter(|_| o.parent_type == "ARMATURE")?))
    }

    /// How the surface of an object moves, and, where it is by frame, why.
    pub fn moves(&self, o: &Object) -> (Moves<'a>, Option<String>) {
        let by_frame = |why: &str| (Moves::ByFrame, Some(why.to_owned()));
        if o.kind != "MESH" {
            return by_frame(&format!("a {} object", o.kind.to_lowercase()));
        }
        if let Some(sk) = self.shape_keys(o) {
            if !sk.use_relative {
                return by_frame("absolute shape keys");
            }
            if sk.blocks.iter().any(|b| b.name == "mmd_sdef_skinning" && !b.mute) {
                return by_frame("mmd_tools SDEF skinning");
            }
            if prop(o, "show_only_shape_key").is_some_and(on) {
                return by_frame("it shows only its active shape key");
            }
        }
        let shown: Vec<&Modifier> = o.modifiers.iter().filter(|m| rendered(m) && m.kind != "PARTICLE_SYSTEM").collect();
        let mut other: Vec<String> = shown.iter().filter(|m| m.kind != "ARMATURE").map(|m| m.kind.to_lowercase()).collect();
        if !other.is_empty() {
            other.sort();
            other.dedup();
            return by_frame(&format!("modifiers: {}", other.join(", ")));
        }
        let arms: Vec<(&Modifier, &str)> = shown.iter()
            .filter_map(|m| Some((*m, self.armature(&m.props.0.get("object")?.as_id()?.name)?))).collect();
        let Some(&(m, arm)) = arms.first() else {
            return if o.parent_type == "ARMATURE" { by_frame("deformed by its parent armature") } else { (Moves::Still, None) };
        };
        let p = &m.props.0;
        let why = if arms.len() > 1 {
            "two armature modifiers"
        } else if flag(p, "use_deform_preserve_volume") {
            "preserve volume (dual quaternion skinning)"
        } else if flag(p, "use_bone_envelopes") || p.get("use_vertex_groups").is_some_and(|v| !on(v)) {
            "bone envelopes"
        } else if flag(p, "vertex_group") {
            "a masked armature modifier"
        } else if flag(p, "use_multi_modifier") {
            "a multi-modifier armature"
        } else {
            return (Moves::Skinned(arm), None);
        };
        by_frame(why)
    }

    /// How a look draws an object: `glb` (its rest mesh), `by_frame`, or why the looks do not.
    pub fn looked(&self, o: &Object) -> Result<Result<&'static str, String>> {
        if is_text(o) {
            return Ok(Err("type (the text stage's): drawn by Blender".into()));
        }
        if o.kind == "MESH" {
            if o.modifiers.iter().any(|m| m.kind == "PARTICLE_SYSTEM") {
                bail!("object '{}': a particle system", o.name);
            }
            let made = o.modifiers.iter().any(|m| rendered(m) && m.kind != "ARMATURE");
            return Ok(Ok(if made { "by_frame" } else { "glb" }));
        }
        Ok(if made_of_curves(o) { Ok("by_frame") } else { Err(format!("a {} object", o.kind.to_lowercase())) })
    }
}

/// Which rays see an object.
pub fn visible(o: &Object) -> Value {
    let v = |k: &str, or: bool| prop(o, k).map_or(or, on);
    json!({
        "camera": v("visible_camera", true), "shadow": v("visible_shadow", true), "diffuse": v("visible_diffuse", true),
        "glossy": v("visible_glossy", true), "transmission": v("visible_transmission", true),
        "volume_scatter": v("visible_volume_scatter", true), "holdout": v("is_holdout", false),
        "shadow_catcher": v("is_shadow_catcher", false),
    })
}

/// What materials read of any object.
pub fn object_record(o: &Object) -> Value {
    json!({"color": prop(o, "color").map(Val::to_json), "pass_index": prop(o, "pass_index").map(Val::to_json)})
}

/// Where the rendered mesh differs from the one a viewport shows.
pub fn render_settings(doc: &Doc, o: &Object) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for m in &o.modifiers {
        let p = &m.props.0;
        if p.get("show_viewport") != p.get("show_render") {
            out.push(format!("{}: shown as in renders", m.name));
        }
        if matches!(m.kind.as_str(), "SUBSURF" | "MULTIRES") && p.get("levels") != p.get("render_levels") {
            let n = p.get("render_levels").and_then(Val::as_i64).unwrap_or(0);
            out.push(format!("{}: level {n}", m.name));
        }
    }
    if let (true, Some(d)) = (matches!(o.kind.as_str(), "CURVE" | "FONT" | "SURFACE"), o.data.as_deref()) {
        let c = doc.curve(d)?;
        for k in ["resolution_u", "resolution_v"] {
            let n = c.f64(&format!("render_{k}")).unwrap_or(0.0);
            if n != 0.0 && c.f64(k).ok() != Some(n) {
                out.push(format!("{k} {n}"));
            }
        }
    }
    Ok(out)
}

/// A shot camera's lens: `(projection, f in mm, field in radians)` of a fisheye.
pub fn fisheye(c: &mkr_rig::scene::Camera) -> Result<Option<Value>> {
    if c.str("type")? != "PANO" {
        return Ok(None);
    }
    let field = c.f64("fisheye_fov")?;
    Ok(Some(match c.str("panorama_type")? {
        "FISHEYE_EQUISOLID" => json!({"projection": "equisolid", "lens": c.f64("fisheye_lens")?, "field": field}),
        "FISHEYE_LENS_POLYNOMIAL" => {
            let k = (0..5).map(|i| c.f64(&format!("fisheye_polynomial_k{i}"))).collect::<Result<Vec<_>>>()?;
            if k[1] >= 0.0 || [0, 2, 3, 4].iter().any(|&i| k[i].abs() > 1e-9) {
                bail!("camera '{}': a lens polynomial of k0..k4 = {k:?}: only k1 alone is projected (k1 = -1 / f)", c.name);
            }
            json!({"projection": "equidistant", "lens": -1.0 / k[1], "field": field})
        }
        kind => bail!("camera '{}': a panorama of type {kind} is not projected", c.name),
    }))
}

/// A map's member as a list.
pub fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], |v| v)
}
pub fn entries(v: &Value) -> impl Iterator<Item = (&String, &Value)> {
    v.as_object().into_iter().flat_map(Map::iter)
}
