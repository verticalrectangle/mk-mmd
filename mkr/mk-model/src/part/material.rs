//! The materials a PMX's become: their settings and node trees as the bake captures them (`lit.json`), and their images.
//!
//! A material is a group node (`mmd_shader`) fed by its colours and up to three textures, each read through the UVs of
//! a second group; a material morph is a further group between them, and its slider drives that group's first input.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use mk_base::palette::{self, Palette};
use mk_scene::part::{Picture, Shades};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::armature::unique;
use super::{template, toons};
use crate::pmx::{MaterialOffset, Model, Offsets};

/// What `[[cast]] materials` does to one material.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Paint {
    /// A flat colour (a palette slot or `#rrggbb`).
    pub color: Option<String>,
    /// A colour its own are multiplied by.
    pub tint: Option<String>,
    pub hide: bool,
}

/// A morph's slider that drives one of a material's groups.
#[derive(Debug, Clone, PartialEq)]
pub struct Bind {
    /// The material and its morph group's number.
    pub material: usize,
    pub node: usize,
    pub morph: String,
}

pub struct Materials {
    pub names: Vec<String>,
    /// `lit.materials`.
    pub docs: Shades,
    /// `lit.images`, by name.
    pub images: Map<String, Value>,
    /// The pixels of those no file holds.
    pub pictures: Vec<(String, Arc<Picture>)>,
    pub binds: Vec<Bind>,
    /// Numbers given to the materials that morphs name.
    pub ids: Vec<(String, i64)>,
    pub relinked: Vec<String>,
    pub missing: Vec<String>,
    /// Those there that no reader takes, each with why.
    pub unread: Vec<String>,
    pub painted: Map<String, Value>,
    /// The groups the trees reach.
    pub groups: Vec<&'static str>,
}

/// The images by the file they are read from, named as Blender names them.
struct Images {
    names: std::collections::HashSet<String>,
    by_path: HashMap<PathBuf, usize>,
    all: Vec<Image>,
}

struct Image {
    name: String,
    path: PathBuf,
    linear: bool,
    /// Not a file: one of the shared toon ramps.
    drawn: Option<Arc<Picture>>,
}

impl Images {
    fn get(&mut self, path: &Path) -> usize {
        if let Some(&i) = self.by_path.get(path) {
            return i;
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let name = unique(&name, &mut self.names);
        self.all.push(Image { name, path: path.to_path_buf(), linear: false, drawn: None });
        self.by_path.insert(path.to_path_buf(), self.all.len() - 1);
        self.all.len() - 1
    }
}

/// `..` and `.` followed, as a text (no file is asked).
pub fn normal(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            c => out.push(c),
        }
    }
    out
}

/// `path` as seen from `folder`.
fn relative(path: &Path, folder: &Path) -> String {
    let (a, b): (Vec<_>, Vec<_>) = (path.components().collect(), folder.components().collect());
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = vec!["..".into(); b.len() - same];
    parts.extend(a[same..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()));
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

/// The names a list of materials gets: the file's with `.001` for one taken, and 50 bytes of that for the datablock.
fn names(model: &Model) -> Vec<(String, String)> {
    let (mut full, mut taken) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    let mut out = Vec::with_capacity(model.materials.len());
    for m in &model.materials {
        let mut name = m.name.clone();
        let mut i = 1;
        while !full.insert(name.clone()) {
            name = format!("{}.{i:03}", m.name);
            i += 1;
        }
        let b = name.as_bytes();
        let cut = String::from_utf8_lossy(&b[..b.len().min(50)]).into_owned();
        out.push((unique(if cut.is_empty() { "Material" } else { &cut }, &mut taken), name));
    }
    out
}

/// The material a paint names, and what it did.
type Painted = (usize, Paint);

#[allow(clippy::too_many_arguments)]
pub fn build(
    member: &str,
    model: &Model,
    file: &Path,
    project: Option<&Path>,
    over: &[bool],
    morph_names: &[String],
    bind: bool,
    paints: &[(String, Paint)],
    colours: &Palette,
) -> Result<Materials> {
    let folder = file.parent().map(normal).unwrap_or_default();
    let (names, full): (Vec<String>, Vec<String>) = names(model).into_iter().unzip();
    let (paints, painted) = paints_of(member, model, paints)?;
    let mut images = Images { names: Default::default(), by_path: HashMap::new(), all: Vec::new() };
    let path_of = |i: i32| -> Option<PathBuf> {
        let t = model.textures.get(usize::try_from(i).ok()?)?;
        Some(normal(&folder.join(t.replace('\\', "/"))))
    };
    let mut docs = Vec::with_capacity(names.len());
    let mut binds = Vec::new();
    let morphs = if bind { by_material(model) } else { vec![Vec::new(); names.len()] };
    let mut ids: Vec<(usize, i64)> = Vec::new();
    if bind {
        for o in model.morphs.iter().filter_map(|m| if let Offsets::Material(o) = &m.offsets { Some(o) } else { None }) {
            for m in o.iter().filter_map(|o| usize::try_from(o.index).ok()) {
                if m < names.len() && !ids.iter().any(|i| i.0 == m) {
                    ids.push((m, ids.len() as i64));
                }
            }
        }
    }
    for (i, m) in model.materials.iter().enumerate() {
        let mut diffuse = [m.diffuse[0], m.diffuse[1], m.diffuse[2]];
        let mut ambient = m.ambient;
        let mut alpha = m.diffuse[3];
        let mut base = 1.0;
        for (_, p) in paints.iter().filter(|p| p.0 == i) {
            if let Some(c) = &p.color {
                let c = linear(c, colours).map_err(|e| anyhow!("cast '{member}': materials.{}: {e}", m.name))?;
                diffuse = c.map(|x| x as f32);
                ambient = c.map(|x| (0.4 * x) as f32);
                base = 0.0;
            }
            if let Some(c) = &p.tint {
                let c = linear(c, colours).map_err(|e| anyhow!("cast '{member}': materials.{}: {e}", m.name))?;
                diffuse = [0, 1, 2].map(|k| (diffuse[k] as f64 * c[k]) as f32);
                ambient = [0, 1, 2].map(|k| (ambient[k] as f64 * c[k]) as f32);
            }
            if p.hide {
                alpha = 0.0;
            }
        }
        let clamp = |v: [f32; 3]| v.map(|x| x.clamp(0.0, 1.0));
        let (diffuse, ambient, specular) = (clamp(diffuse), clamp(ambient), clamp(m.specular));
        let alpha = alpha.clamp(0.0, 1.0);
        let shine = m.shininess.max(1.0);

        // the textures, in the order their nodes are made
        let texture = path_of(m.texture);
        let toon = if m.toon_shared { Some(PathBuf::from(format!("toon{:02}.bmp", m.toon + 1))) } else { path_of(m.toon) };
        let sphere = path_of(m.sphere_texture);
        let used = [("mmd_base_tex", &texture), ("mmd_toon_tex", &toon), ("mmd_sphere_tex", &sphere)];
        let mut tex: Vec<(usize, String)> = Vec::new();
        for (k, (_, p)) in used.iter().enumerate() {
            if let Some(p) = p {
                let at = images.get(p);
                if k == 1 && m.toon_shared && images.all[at].drawn.is_none() {
                    images.all[at].drawn = usize::try_from(m.toon).ok().and_then(toons::draw).map(Arc::new);
                }
                if k == 2 {
                    images.all[at].linear = m.sphere_mode == 2;
                }
                tex.push((k, images.all[at].name.clone()));
            }
        }

        let settings = settings(&Look {
            diffuse,
            ambient,
            specular,
            alpha,
            shine,
            blended: over[i],
            id: ids.iter().find(|x| x.0 == i).map_or(-1, |x| x.1),
            texture: texture.as_deref().map(|p| relative(p, &folder)),
            sphere: sphere.as_deref().map(|p| relative(p, &folder)),
            toon: if m.toon_shared { None } else { toon.as_deref().map(|p| (p, relative(p, &folder))) },
            name: &full[i],
            m,
        });
        let colour = |c: [f32; 3]| json!([c[0] as f64, c[1] as f64, c[2] as f64, 1.0]);
        let inputs: [Value; 16] = [
            colour(ambient),
            colour(diffuse),
            colour(specular),
            json!(shine as f64),
            json!(base),
            json!([1.0, 1.0, 1.0, 1.0]),
            json!(1.0),
            json!([1.0, 1.0, 1.0, 1.0]),
            json!(if m.sphere_mode != 0 { 1.0 } else { 0.0 }),
            if m.sphere_mode == 2 { json!([0.0, 0.0, 0.0, 1.0]) } else { json!([1.0, 1.0, 1.0, 1.0]) },
            json!(if m.sphere_mode == 2 { 1.0 } else { 0.0 }),
            json!(m.double_sided as u8 as f64),
            json!(alpha as f64),
            json!(1.0),
            json!(1.0),
            json!(1.0),
        ];
        let tree = tree(inputs, &tex, &morphs[i], m.sphere_mode, morph_names);
        for (n, (k, _)) in morphs[i].iter().enumerate() {
            binds.push(Bind { material: i, node: n, morph: morph_names[*k].clone() });
        }
        docs.push(json!({"settings": settings, "tree": tree, "anim": [], "keyed": [], "receives_shadow": m.self_shadow}));
    }
    let pictures = images.all.iter().filter_map(|i| Some((i.name.clone(), i.drawn.clone()?))).collect();
    let (images, relinked, missing, unread) = relink(images.all, &folder, project);
    let mut groups = vec!["MMDShaderDev", "MMDTexUV"];
    for (_, o) in morphs.iter().flatten() {
        let g = group(o);
        if !groups.contains(&g) {
            groups.push(g);
        }
    }
    let ids = ids.into_iter().map(|(m, i)| (names[m].clone(), i)).collect();
    let docs = names.iter().cloned().zip(docs).collect::<Map<_, _>>().into();
    Ok(Materials { names, docs, images, pictures, binds, ids, relinked, missing, unread, painted, groups })
}

fn linear(word: &str, colours: &Palette) -> Result<[f64; 3]> {
    palette::linear(&palette::resolve(word, colours)?)
}

/// The paints by material, and what each does as the cast's report tells it.
fn paints_of(member: &str, model: &Model, paints: &[(String, Paint)]) -> Result<(Vec<Painted>, Map<String, Value>)> {
    let mut out = Vec::with_capacity(paints.len());
    let mut told = Map::new();
    for (name, p) in paints {
        let Some(i) = model.materials.iter().position(|m| m.name == *name) else {
            let mut have: Vec<&str> = model.materials.iter().map(|m| &*m.name).collect();
            have.sort_unstable();
            have.dedup();
            let have = have.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ");
            bail!("cast '{member}': materials: no material '{name}' (the model has [{have}])");
        };
        if p.color.is_some() && p.tint.is_some() {
            bail!("cast '{member}': materials.{name}: color or tint, not both");
        }
        let done: Vec<String> = [
            p.color.as_ref().map(|c| format!("color {c}")),
            p.tint.as_ref().map(|c| format!("tint {c}")),
            p.hide.then(|| "hidden".into()),
        ]
        .into_iter()
        .flatten()
        .collect();
        told.insert(name.clone(), json!(if done.is_empty() { "unchanged".into() } else { done.join(", ") }));
        out.push((i, p.clone()));
    }
    Ok((out, told))
}

/// Each material's morph entries (the morph's number and the entry) in the order their groups are chained: those that
/// multiply before those that add, each kind's entries for every material before those for this one.
fn by_material(model: &Model) -> Vec<Vec<(usize, MaterialOffset)>> {
    let mut out = vec![Vec::new(); model.materials.len()];
    for add in [false, true] {
        for every in [true, false] {
            for (k, m) in model.morphs.iter().enumerate() {
                let Offsets::Material(entries) = &m.offsets else { continue };
                for o in entries.iter().filter(|o| o.add == add && (o.index < 0) == every) {
                    match usize::try_from(o.index) {
                        Err(_) => out.iter_mut().for_each(|x| x.push((k, *o))),
                        Ok(i) if i < out.len() => out[i].push((k, *o)),
                        Ok(_) => {}
                    }
                }
            }
        }
    }
    out
}

fn group(o: &MaterialOffset) -> &'static str {
    if o.add { "MMDMorphAdd" } else { "MMDMorphMul" }
}

/// What a material's settings are made of.
struct Look<'a> {
    diffuse: [f32; 3],
    ambient: [f32; 3],
    specular: [f32; 3],
    alpha: f32,
    shine: f32,
    blended: bool,
    id: i64,
    texture: Option<String>,
    sphere: Option<String>,
    toon: Option<(&'a Path, String)>,
    /// The file's name, `.001` for one it gives twice.
    name: &'a str,
    m: &'a crate::pmx::Material,
}

fn settings(l: &Look) -> Value {
    let m = l.m;
    let wide = |v: &[f32]| Value::Array(v.iter().map(|&x| json!(x as f64)).collect());
    let mut s = template::get().material.clone();
    let mut set = |k: &str, v: Value| s[k] = v;
    let shown = [0, 1, 2].map(|k| (0.5 * l.diffuse[k] as f64 + l.ambient[k] as f64).min(1.0) as f32);
    set("diffuse_color", wide(&[shown[0], shown[1], shown[2], l.alpha]));
    set("specular_color", wide(&l.specular));
    set("roughness", json!((l.shine as f64).powf(-0.37) as f32 as f64));
    set("use_backface_culling", json!(!m.double_sided));
    if !m.self_shadow_map || l.alpha <= 0.0 {
        set("shadow_method", json!("NONE"));
    }
    if l.blended {
        set("surface_render_method", json!("BLENDED"));
        set("blend_method", json!("BLEND"));
        set("use_transparency_overlap", json!(false));
        set("show_transparent_back", json!(false));
    }
    let edge = m.edge_color.map(|x| x.clamp(0.0, 1.0));
    set("line_color", wide(&[edge[0], edge[1], edge[2], if m.edge { edge[3] } else { 0.0 }]));
    let own = &mut s["mmd_material"];
    let mut set = |k: &str, v: Value| own[k] = v;
    set("name_j", json!(l.name));
    set("name_e", json!(m.name_en));
    set("material_id", json!(l.id));
    set("ambient_color", wide(&l.ambient));
    set("diffuse_color", wide(&l.diffuse));
    set("alpha", json!(l.alpha as f64));
    set("specular_color", wide(&l.specular));
    set("shininess", json!(m.shininess as f64));
    set("is_double_sided", json!(m.double_sided));
    set("enabled_drop_shadow", json!(m.ground_shadow));
    set("enabled_self_shadow_map", json!(m.self_shadow_map));
    set("enabled_self_shadow", json!(m.self_shadow));
    set("enabled_toon_edge", json!(m.edge));
    set("edge_color", wide(&edge));
    set("edge_weight", json!(m.edge_size as f64));
    set("sphere_texture_type", json!(m.sphere_mode.to_string()));
    set("is_shared_toon_texture", json!(m.toon_shared));
    set("shared_toon_texture", json!(if m.toon_shared { m.toon } else { 0 }));
    if let Some((path, rel)) = &l.toon {
        set("toon_texture", json!(path.to_string_lossy()));
        set("toon_texture_rel_path", json!(rel));
    }
    if let Some(t) = &l.texture {
        set("texture_rel_path", json!(t));
    }
    if let Some(t) = &l.sphere {
        set("sphere_texture_rel_path", json!(t));
    }
    set("comment", json!(m.memo));
    s
}

/// The sockets a chain of morph groups hands on: an output of one and the input of the next.
const CHAIN: [(u32, u32); 13] = [
    (3, 1),
    (6, 4),
    (9, 7),
    (12, 10),
    (15, 13),
    (18, 16),
    (21, 19),
    (24, 22),
    (27, 25),
    (31, 29),
    (34, 32),
    (38, 36),
    (41, 39),
];
/// The inputs of a morph group the shader's own values fill, by the shader's input.
const FROM_SHADER: [(u32, usize); 5] = [(1, 0), (4, 1), (7, 2), (10, 3), (13, 12)];
/// A texture's colour input in a morph group and its alpha there, and its colour and alpha inputs in the shader.
const TEXTURE: [(&str, u32, u32, u32, u32); 3] =
    [("mmd_base_tex", 22, 25, 5, 13), ("mmd_toon_tex", 29, 32, 7, 14), ("mmd_sphere_tex", 36, 39, 9, 15)];

fn socket(i: u32) -> String {
    format!("Socket_{i}")
}

fn tree(shader: [Value; 16], tex: &[(usize, String)], morphs: &[(usize, MaterialOffset)], sphere_mode: u8, morph_names: &[String]) -> Value {
    let t = template::get();
    let mut nodes = Vec::with_capacity(3 + tex.len() + morphs.len());
    let mut links: Vec<Value> = Vec::new();
    links.push(json!(["mmd_shader", "Socket_16", "Material Output", "Surface"]));
    for (k, _) in tex {
        let (name, _, _, colour, alpha) = TEXTURE[*k];
        if morphs.is_empty() {
            links.push(json!([name, "Color", "mmd_shader", socket(colour)]));
        }
        links.push(json!([name, "Alpha", "mmd_shader", socket(alpha)]));
        // a sub-texture is read by the second UV map
        let uv = if *k == 2 && sphere_mode == 3 { 3 } else { *k as u32 };
        links.push(json!(["mmd_tex_uv", socket(uv), name, "Vector"]));
    }
    let node = |i: usize| format!("mmd_bind.{i:03}");
    if let Some(last) = morphs.len().checked_sub(1) {
        for (k, _) in tex {
            links.push(json!([TEXTURE[*k].0, "Color", node(0), socket(TEXTURE[*k].1)]));
        }
        for i in 0..last {
            for (from, to) in CHAIN {
                links.push(json!([node(i), socket(from), node(i + 1), socket(to)]));
            }
        }
        // the shader reads a sphere that adds from another output than one that multiplies
        let sphere = if sphere_mode == 2 { 43 } else { 42 };
        for (from, to) in [(3, 0), (6, 1), (9, 2), (12, 3), (15, 12), (28, 5), (35, 7), (sphere, 9)] {
            links.push(json!([node(last), socket(from), "mmd_shader", socket(to)]));
        }
    }
    let linked = |node: &str, input: &str| links.iter().any(|l| l[2] == node && l[3] == input);
    let from = |node: &str, output: &str| links.iter().any(|l| l[0] == node && l[1] == output);

    let mut wire = |mut n: Value| {
        let name = n["name"].as_str().unwrap_or_default().to_string();
        for s in n["inputs"].as_array_mut().into_iter().flatten() {
            let l = s["identifier"].as_str().is_some_and(|i| linked(&name, i));
            s["linked"] = json!(l);
        }
        for s in n["outputs"].as_array_mut().into_iter().flatten() {
            let l = s["identifier"].as_str().is_some_and(|i| from(&name, i));
            s["linked"] = json!(l);
        }
        nodes.push(n);
    };
    let mut n = t.nodes["mmd_shader"].clone();
    for (s, v) in n["inputs"].as_array_mut().into_iter().flatten().zip(shader.iter()) {
        s["value"] = v.clone();
    }
    wire(n);
    wire(t.nodes["mmd_tex_uv"].clone());
    wire(t.nodes["Material Output"].clone());
    for (k, image) in tex {
        let mut n = t.nodes[TEXTURE[*k].0].clone();
        n["image"] = json!(image);
        n["props"]["image"] = json!(image);
        wire(n);
    }
    for (i, (morph, o)) in morphs.iter().enumerate() {
        let mut n = t.nodes[group(o)].clone();
        n["name"] = json!(node(i));
        n["label"] = json!(morph_names[*morph]);
        let mut set = |socket: u32, v: Value| {
            for s in n["inputs"].as_array_mut().into_iter().flatten() {
                if s["identifier"].as_str().and_then(|x| x.strip_prefix("Socket_")).is_some_and(|x| x == socket.to_string()) {
                    s["value"] = v;
                    return;
                }
            }
        };
        let rgb = |c: &[f32]| json!([c[0] as f64, c[1] as f64, c[2] as f64]);
        let one = |x: f32| json!(x as f64);
        if i == 0 {
            for (to, from) in FROM_SHADER {
                set(to, shader[from].clone());
            }
            for (_, colour, alpha, from, _) in TEXTURE {
                set(colour, shader[from as usize].clone());
                set(alpha, json!(1.0));
            }
            set(16, json!([0.0, 0.0, 0.0, 1.0]));
            set(19, json!(if o.add { 0.0 } else { 1.0 }));
        }
        set(2, rgb(&o.ambient));
        set(5, rgb(&o.diffuse));
        set(8, rgb(&o.specular));
        set(11, one(o.shininess));
        set(14, one(o.diffuse[3]));
        set(17, rgb(&o.edge_color));
        set(20, one(o.edge_color[3]));
        set(23, rgb(&o.texture));
        set(26, one(o.texture[3]));
        set(30, rgb(&o.toon));
        set(33, one(o.toon[3]));
        set(37, rgb(&o.sphere));
        set(40, one(o.sphere[3]));
        n["internal_links"] = through(tex, i == 0, &|s| from(&node(i), &socket(s)));
        wire(n);
    }
    json!({"nodes": nodes, "links": links})
}

/// What a muted morph group would hand through: each used output and the input Blender takes for it (a linked one of
/// its kind before the others).
fn through(tex: &[(usize, String)], first: bool, used: &dyn Fn(u32) -> bool) -> Value {
    let (colour, value) = match (first, tex) {
        (false, _) => (1, 10),
        (true, []) => (1, 0),
        (true, t) => (TEXTURE[t[0].0].1, TEXTURE[t[t.len() - 1].0].2),
    };
    let mut out = Vec::new();
    for (o, colours) in [
        (3, true),
        (6, true),
        (9, true),
        (12, false),
        (15, false),
        (18, true),
        (21, false),
        (24, true),
        (27, false),
        (28, true),
        (31, true),
        (34, false),
        (35, true),
        (38, true),
        (41, false),
        (42, true),
        (43, true),
    ] {
        if used(o) {
            out.push(json!([socket(if colours { colour } else { value }), socket(o)]));
        }
    }
    Value::Array(out)
}

/// The images' records, those whose file is not there pointed at a file of the same name (any case) under the model's
/// folder; the names relinked, still missing and there but not to be read, in the order the materials reach them.
fn relink(images: Vec<Image>, folder: &Path, project: Option<&Path>) -> (Map<String, Value>, Vec<String>, Vec<String>, Vec<String>) {
    let there: Vec<bool> = images.par_iter().map(|i| i.drawn.is_some() || mk_base::reads::is_file(&i.path)).collect();
    let (mut relinked, mut missing) = (Vec::new(), Vec::new());
    let mut paths: Vec<PathBuf> = images.iter().map(|i| i.path.clone()).collect();
    if there.iter().any(|t| !t) {
        let mut index = HashMap::new();
        walk(folder, &mut index);
        for (i, _) in there.iter().enumerate().filter(|(_, t)| !**t) {
            let name = images[i].path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            match index.get(&name) {
                Some(hit) => {
                    mk_base::reads::note(hit);
                    paths[i] = hit.clone();
                    relinked.push(images[i].name.clone());
                }
                None => missing.push(images[i].name.clone()),
            }
        }
    }
    let made: Vec<(String, Value, Option<String>)> = images
        .par_iter()
        .zip(&paths)
        .map(|(i, path)| {
            let (r, why) = match &i.drawn {
                Some(p) => (json!({
                    "file": format!("images/{}.png", i.name), "colorspace": "sRGB", "alpha_mode": "NONE", "float": false,
                    "size": p.size, "source": "FILE", "format": "PNG", "missing": false,
                }), None),
                None => record(path, i.linear, project),
            };
            (i.name.clone(), r, why)
        })
        .collect();
    let unread = made.iter().filter(|m| !missing.contains(&m.0)).filter_map(|m| m.2.clone()).collect();
    let mut records: Vec<(String, Value)> = made.into_iter().map(|m| (m.0, m.1)).collect();
    records.sort_by(|a, b| a.0.cmp(&b.0));
    (records.into_iter().collect(), relinked, missing, unread)
}

/// Every file under `folder` by its name in lower case, the first found of a name (Python's `os.walk`: a folder's own
/// files before its folders').
fn walk(folder: &Path, index: &mut HashMap<String, PathBuf>) {
    mk_base::reads::note(folder);
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    let mut folders = Vec::new();
    for e in entries.flatten() {
        let path = e.path();
        if path.is_dir() {
            if !e.file_type().is_ok_and(|t| t.is_symlink()) {
                folders.push(path);
            }
        } else {
            index.entry(e.file_name().to_string_lossy().to_lowercase()).or_insert(path);
        }
    }
    for f in folders {
        walk(&f, index);
    }
}

/// An image file as the bake records it, from its header alone; why, when it cannot be read.
fn record(path: &Path, linear: bool, project: Option<&Path>) -> (Value, Option<String>) {
    let head = mk_base::picture::head(path);
    let why = head.as_ref().err().map(|e| format!("{e:#}"));
    let (format, size, alpha, float) = match head {
        Ok(h) => {
            let name = match h.format {
                image::ImageFormat::Png => "PNG",
                image::ImageFormat::Jpeg => "JPEG",
                image::ImageFormat::Bmp => "BMP",
                image::ImageFormat::WebP => "WEBP",
                image::ImageFormat::Dds => "DDS",
                image::ImageFormat::Tiff => "TIFF",
                image::ImageFormat::OpenExr => "OPEN_EXR",
                image::ImageFormat::Hdr => "HDR",
                _ => "TARGA",
            };
            (name, h.size, h.alpha, h.float)
        }
        Err(_) => ("TARGA", [0, 0], false, false),
    };
    let space = if path.is_dir() {
        ""
    } else if linear || float {
        "Linear Rec.709"
    } else {
        "sRGB"
    };
    let mut r = json!({
        "file": path.to_string_lossy(), "colorspace": space, "alpha_mode": if alpha { "STRAIGHT" } else { "NONE" },
        "float": float, "size": size, "source": "FILE", "format": format, "missing": why.is_some(),
    });
    // a file of the project's, by its place there: another copy of the project has its own
    if let Some(inside) = project.and_then(|p| path.strip_prefix(p).ok()) {
        r["project_file"] = json!(inside.to_string_lossy());
    }
    (r, why)
}
