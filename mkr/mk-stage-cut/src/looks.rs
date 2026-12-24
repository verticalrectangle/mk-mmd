//! What the build reads of the render-time looks (docs/design.md: Shots): which objects a look sorts and what its object
//! patterns and material rules match, and the looks as the scene keeps them. Grade A.

use anyhow::{Result, anyhow};
use mk_base::palette::Palette;
use mk_base::project::Output;
use mk_base::pyjson::{Repr, Style, dumps};
use mk_build::shotspec;
use mk_ctx::LookCheck;
use mk_film::cut::look::{self, Look, Obj, Vector};
use mk_film::cut::medium::{self, Medium};
use mk_scene::{Collection, Interp, ObjectId, Scene, Val};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// The kinds of object a look draws.
pub const FLAT_TYPES: [&str; 7] = ["MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD"];
/// The node groups of the text stage: their objects are type.
pub const TEXT_GROUP: &str = "mk_text_";

/// What the object patterns match of one object.
#[derive(Clone, Debug)]
pub struct Record {
    pub id: ObjectId,
    pub name: String,
    /// The collections it is in, and every one those lie in.
    pub collections: Vec<String>,
    /// Its custom properties that are set.
    pub props: Vec<String>,
}

impl Record {
    pub fn obj(&self) -> Obj<'_> {
        Obj { name: &self.name, collections: &self.collections, props: &self.props }
    }
}

fn truthy(v: &Val) -> bool {
    match v {
        Val::Map(_) | Val::Null => false,
        Val::Str(s) => !s.is_empty(),
        Val::List(l) => !l.is_empty(),
        Val::Id(_) => true,
        v => v.as_f64().map_or_else(|| v.as_bool() == Some(true), |x| x != 0.0),
    }
}

/// What the object patterns match, for every object of a kind a look draws, in the scene's order.
pub fn object_records(sc: &Scene) -> Vec<Record> {
    let mut parents: HashMap<&str, Vec<&str>> = HashMap::new();
    for c in sc.made::<Collection>() {
        for child in &sc[c].children {
            parents.entry(child).or_default().push(&sc[c].name);
        }
    }
    // objects share their collections: each set of them is followed up once
    let mut above: HashMap<&[String], Vec<String>> = HashMap::new();
    sc.scene_objects()
        .into_iter()
        .filter(|&o| FLAT_TYPES.contains(&sc[o].kind.as_str()))
        .map(|id| {
            let o = &sc[id];
            let collections = above.entry(&o.collections).or_insert_with(|| {
                let (mut seen, mut out) = (HashSet::new(), Vec::new());
                let mut todo: Vec<&str> = o.collections.iter().map(String::as_str).collect();
                while let Some(c) = todo.pop() {
                    if seen.insert(c) {
                        out.push(c.to_owned());
                        todo.extend(parents.get(c).into_iter().flatten());
                    }
                }
                out
            });
            let set = o.custom.0.iter().filter(|(k, v)| !k.starts_with('_') && truthy(v));
            Record { id, name: o.name.clone(), collections: collections.clone(), props: set.map(|(k, _)| k.to_string()).collect() }
        })
        .collect()
}

/// Whether the object may render in a shot: shown now, or hidden now by keys that show it on another frame (a look sorts
/// its objects once, when the shot starts, and must know those too).
pub fn renders(sc: &mut Scene, ob: ObjectId) -> bool {
    !sc.object(ob).hide_render || sc.fcurve(ob, "hide_render", 0).is_some()
}

/// The objects a look sorts, in the scene's order.
pub fn look_objects(sc: &mut Scene) -> Vec<ObjectId> {
    let mut all = sc.scene_objects();
    all.retain(|&o| FLAT_TYPES.contains(&sc[o].kind.as_str()) && renders(sc, o));
    all
}

/// The node groups of an object's geometry-nodes modifiers.
fn node_groups(sc: &Scene, ob: ObjectId) -> impl Iterator<Item = &str> {
    let nodes = sc[ob].modifiers.iter().filter(|m| m.kind == "NODES");
    nodes.filter_map(|m| match m.props.0.get("node_group")? {
        Val::Id(r) => Some(r.name.as_str()),
        v => v.as_str(),
    })
}

/// The names of the materials a vector look numbers for the object: its slots', then every one of its slots and of its
/// node graphs' Set Material nodes that has nodes of its own; repeats of the first kind are left in.
pub fn look_materials(sc: &Scene, ob: ObjectId) -> Vec<String> {
    let mut out: Vec<String> = sc[ob].material_slots.iter().filter_map(|s| s.material.clone()).collect();
    let more = materials(sc, ob);
    out.extend(more);
    out
}

fn materials(sc: &Scene, ob: ObjectId) -> Vec<String> {
    let mut all: Vec<String> = sc[ob].material_slots.iter().filter_map(|s| s.material.clone()).collect();
    for group in node_groups(sc, ob) {
        let (mut todo, mut seen) = (vec![group.to_owned()], HashSet::new());
        while let Some(g) = todo.pop() {
            let Some(record) = sc.node_group(&g) else { continue };
            for n in record["tree"]["nodes"].as_array().into_iter().flatten() {
                if n["bl_idname"] == "GeometryNodeSetMaterial" {
                    let at = n["inputs"].as_array().into_iter().flatten().find(|s| s["identifier"] == "Material");
                    let m = at.map(|s| &s["value"]);
                    all.extend(m.and_then(|m| m.as_str().or_else(|| m["name"].as_str())).map(str::to_owned));
                }
                if let Some(inner) = n["group"].as_str().filter(|i| !seen.contains(*i)) {
                    todo.push(inner.to_owned());
                }
            }
            seen.insert(g);
        }
    }
    let mut seen = HashSet::new();
    all.retain(|m| seen.insert(m.clone()) && sc.find::<mk_scene::Material>(m).is_some_and(|id| sc[id].use_nodes));
    all
}

/// An object whose material lets the scene through (a Transparent shader in it): a lightning bolt, a glow shell.
pub fn is_soft(sc: &Scene, ob: ObjectId) -> bool {
    materials(sc, ob).iter().filter_map(|m| sc.lit(sc.find(m)?)).any(|r| {
        r["tree"]["nodes"].as_array().is_some_and(|n| n.iter().any(|n| n["bl_idname"] == "ShaderNodeBsdfTransparent"))
    })
}

pub fn is_type(sc: &Scene, ob: ObjectId) -> bool {
    node_groups(sc, ob).any(|g| g.starts_with(TEXT_GROUP))
}

/// A shot of the scene's shot table (`mk_shots`), all but its looks: they are megabytes, and written apart ([`Looks`]).
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub from: i64,
    pub to: i64,
    /// Output -> its camera.
    pub cameras: Vec<(String, String)>,
    /// The first and last frame the cameras are keyed on.
    pub keyed: [i64; 2],
    /// Not in the cut: drawn only where a transition, an insert or an effect takes frames from it.
    pub plate: bool,
}

impl Entry {
    pub fn camera(&self, output: &str) -> Option<&str> {
        self.cameras.iter().find(|c| c.0 == output).map(|c| c.1.as_str())
    }

    /// The entry as the table has it, with its looks (`styles`: an object's text, or none).
    pub fn text(&self, styles: &str) -> Result<String> {
        let cameras: serde_json::Map<String, Value> = self.cameras.iter().map(|(k, v)| (k.clone(), v.as_str().into())).collect();
        let mut head = json!({"name": self.name, "from": self.from, "to": self.to, "cameras": cameras, "keyed": self.keyed});
        if self.plate {
            head["plate"] = true.into();
        }
        let mut out = dumps(&head, Style::PLAIN)?;
        if !styles.is_empty() {
            out.pop();
            out.reserve(STYLES.len() + styles.len() + 1);
            out.extend([STYLES, styles, "}"]);
        }
        Ok(out)
    }
}

/// What stands before a shot's looks in its entry: the last of its keys.
const STYLES: &str = ", \"styles\": ";

/// The scene's shot table: its shots, and each one's looks as they are written there (empty: it has none).
pub fn shot_table(sc: &Scene) -> Result<Vec<(Entry, String)>> {
    #[derive(Deserialize)]
    struct Head {
        name: String,
        from: i64,
        to: i64,
        cameras: serde_json::Map<String, Value>,
        keyed: [i64; 2],
        #[serde(default)]
        plate: bool,
    }
    let bad = || anyhow!("the scene's shot table is not one of mk's (run mk build)");
    let Some(table) = sc.info().custom.0.get("mk_shots").and_then(Val::as_str) else { return Ok(Vec::new()) };
    let mut rest = table.trim().strip_prefix('[').ok_or_else(bad)?.trim_start();
    let mut out = Vec::new();
    while !rest.starts_with(']') {
        let mut one = serde_json::Deserializer::from_str(rest).into_iter::<Head>();
        let h = one.next().ok_or_else(bad)?.map_err(|_| bad())?;
        let (item, more) = rest.split_at(one.byte_offset());
        let styles = item.find(STYLES).map_or("", |i| &item[i + STYLES.len()..item.len() - 1]);
        let cameras = h.cameras.into_iter().filter_map(|(k, c)| Some((k, c.as_str()?.to_owned()))).collect();
        out.push((Entry { name: h.name, from: h.from, to: h.to, cameras, keyed: h.keyed, plate: h.plate }, styles.to_owned()));
        rest = more.trim_start();
        rest = rest.strip_prefix(',').unwrap_or(rest).trim_start();
    }
    Ok(out)
}

/// The shot in force at `frame`: the last of the cut that starts at or before it (a cut belongs to the incoming shot),
/// the first one before the first cut.
pub fn shot_at(table: &[Entry], frame: i64) -> Option<&Entry> {
    let cut = || table.iter().filter(|e| !e.plate);
    cut().filter(|e| e.from <= frame).max_by_key(|e| e.from).or_else(|| cut().min_by_key(|e| e.from))
}

/// The rules by which vector looks take materials, each different list written once: most shots of a film share one, and a
/// list is most of a look.
struct Lists {
    texts: Vec<String>,
}

/// A look's empty list of rules, where the text of its own goes.
const EMPTY: &str = "\"materials\": []";

impl Lists {
    /// Takes the rules out of `looks`, those for one model given that model's materials (`owned`), and tells which list
    /// each look had. Two models built on one body share their material names; a member's are the ones on the meshes
    /// her armature deforms.
    fn take(mut looks: Vec<&mut Vector>, owned: &HashMap<String, Vec<String>>) -> Result<(Lists, Vec<usize>)> {
        let mut holders: Vec<usize> = Vec::new();
        let mut of = Vec::with_capacity(looks.len());
        for i in 0..looks.len() {
            let known = holders.iter().position(|&h| looks[h].materials == looks[i].materials);
            of.push(known.unwrap_or(holders.len()));
            match known {
                Some(_) => looks[i].materials = Vec::new(),
                None => holders.push(i),
            }
        }
        let texts = looks
            .par_iter_mut()
            .map(|v| {
                v.scope(owned);
                dumps(&std::mem::take(&mut v.materials), Style::PLAIN)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut texts: Vec<Option<String>> = texts.into_iter().map(Some).collect();
        Ok((Lists { texts: holders.iter().filter_map(|&h| texts[h].take()).collect() }, of))
    }

    /// `text` of looks without their rules, each with its own (`of`: in the looks' order).
    fn put(&self, text: &str, of: &[usize]) -> String {
        let mut out = String::with_capacity(text.len() + of.iter().map(|&i| self.texts[i].len()).sum::<usize>());
        let mut parts = text.split(EMPTY);
        out.extend(parts.next());
        for (part, &i) in parts.zip(of) {
            out.extend([&EMPTY[..EMPTY.len() - 2], &self.texts[i], part]);
        }
        out
    }
}

/// A shot's looks, by output, the vector looks' rules apart.
pub struct ShotLooks {
    pub looks: Vec<(String, Look)>,
    /// As the shot table has them; empty when it has none.
    pub text: String,
}

/// Every look of a film: the shots' and the `[[medium]]` windows'.
pub struct Looks {
    /// By `[[shot]]`.
    pub shots: Vec<Result<ShotLooks>>,
    pub media: Result<Media>,
    /// What the looks name, for [`crate::shots::check_looks`]: by `[[shot]]`, then by window.
    pub checks: Vec<Vec<LookCheck>>,
}

pub struct Media {
    pub windows: Vec<Medium>,
    pub text: String,
}

/// What a film's looks are made of.
pub struct Film<'a> {
    pub data: &'a toml::Table,
    pub outputs: &'a [Output],
    pub palette: &'a Palette,
    pub owned: &'a HashMap<String, Vec<String>>,
    pub fps: f64,
    pub frame0: i64,
    pub end: i64,
}

impl Looks {
    pub fn read(film: &Film) -> Result<Looks> {
        let tables: Vec<&toml::Table> =
            film.data.get("shot").and_then(toml::Value::as_array).into_iter().flatten().filter_map(toml::Value::as_table).collect();
        let names: Vec<String> = film.outputs.iter().map(|o| o.name.clone()).collect();
        let (mut shots, mut media) = rayon::join(
            || tables.par_iter().map(|t| styles(film, t)).collect::<Vec<_>>(),
            || medium::normalize(film.data, &names, film.palette, film.fps, film.frame0, Some(film.end)),
        );
        let mut told = false;
        let mut checks: Vec<Vec<LookCheck>> = shots
            .iter()
            .zip(&tables)
            .map(|(s, t)| {
                let who = format!("shot {}", name_of(t).repr());
                s.iter().flatten().flat_map(|l| named(&who, &l.1, &mut told)).collect()
            })
            .collect();
        checks.extend(media.iter().flatten().map(|w| {
            let who = format!("medium {}", w.index);
            w.styles.iter().filter_map(|s| s.1.as_ref()).flat_map(|l| named(&who, l, &mut told)).collect()
        }));

        fn vector(l: &mut Look) -> Option<&mut Vector> {
            if let Look::Vector(v) = l { Some(v) } else { None }
        }
        let of_shots = shots.iter_mut().flatten().flatten().filter_map(|l| vector(&mut l.1));
        let of_media = media.iter_mut().flatten().flat_map(|w| &mut w.styles).filter_map(|s| vector(s.1.as_mut()?));
        let (lists, of) = Lists::take(of_shots.chain(of_media).collect(), film.owned)?;
        let mut of = of.as_slice();
        let mine: Vec<&[usize]> = shots
            .iter()
            .map(|s| {
                let n = s.iter().flatten().filter(|l| matches!(l.1, Look::Vector(_))).count();
                of.split_off(..n).expect("one for every vector look")
            })
            .collect();
        let text = |looks: &[(String, Look)], of: &[usize]| -> Result<String> {
            if looks.is_empty() {
                return Ok(String::new());
            }
            let looks: Vec<String> =
                looks.iter().map(|(o, l)| Ok(format!("{}: {}", dumps(o, Style::PLAIN)?, dumps(l, Style::PLAIN)?))).collect::<Result<_>>()?;
            Ok(lists.put(&format!("{{{}}}", looks.join(", ")), of))
        };
        let shots = shots.into_par_iter().zip(mine).map(|(s, of)| s.and_then(|looks| Ok(ShotLooks { text: text(&looks, of)?, looks }))).collect();
        let media = media.and_then(|windows| Ok(Media { text: lists.put(&dumps(&windows, Style::PLAIN)?, of), windows }));
        Ok(Looks { shots, media, checks })
    }
}

fn name_of(shot: &toml::Table) -> &str {
    shot.get("name").and_then(toml::Value::as_str).unwrap_or_default()
}

/// The table's part for one output.
pub fn aspect<'t>(table: &'t toml::Table, output: &str) -> Option<&'t toml::Table> {
    table.get("aspect")?.get(output)?.as_table()
}

/// The shot's look in each output that has one, colours resolved, a vector look with the project's `[vector]`.
fn styles(film: &Film, shot: &toml::Table) -> Result<Vec<(String, Look)>> {
    let mut out = Vec::new();
    for o in film.outputs {
        let table = shotspec::merged(shot, aspect(shot, &o.name));
        let look = look::normalize(&table, film.palette, film.data.get("vector"))
            .map_err(|e| anyhow!("shot {} ({}): {e}", name_of(shot).repr(), o.name))?;
        out.extend(look.map(|l| (o.name.clone(), l)));
    }
    Ok(out)
}

/// A look's object patterns and material rules (`who`: the shot or window a warning names). The rules of the project's
/// `[vector]` are in every vector look and named once, `told` says whether they were.
fn named(who: &str, look: &Look, told: &mut bool) -> Vec<LookCheck> {
    let mut out = Vec::new();
    let lists: &[(&str, &[String])] = match look {
        Look::Silhouette(s) => &[("hide", &s.hide), ("keep", &s.keep), ("accent", &s.accent)],
        Look::Vector(v) => &[("hide", &v.hide), ("keep", &v.keep)],
        Look::Reflection(r) => &[("hide", &r.hide), ("only", &r.only)],
    };
    for (key, patterns) in lists {
        let check = |p: &String| LookCheck::Objects { who: who.into(), kind: look.kind().into(), key: (*key).into(), pattern: p.clone() };
        out.extend(patterns.iter().map(check));
    }
    if let Look::Vector(v) = look {
        for r in &v.materials {
            let film = r.said.starts_with("[vector]");
            if film && *told {
                continue;
            }
            let place = if film { r.said.clone() } else { format!("{who} {}", r.said) };
            out.push(LookCheck::Materials { place, tone: r.tone.clone(), patterns: r.patterns.clone() });
        }
        *told = true;
    }
    out
}

/// A key's interpolation by its name.
pub(crate) fn interp(name: &str) -> Option<Interp> {
    Some(match name {
        "CONSTANT" => Interp::Constant,
        "LINEAR" => Interp::Linear,
        "BEZIER" => Interp::Bezier,
        "SINE" => Interp::Sine,
        "QUAD" => Interp::Quad,
        "CUBIC" => Interp::Cubic,
        "QUART" => Interp::Quart,
        "QUINT" => Interp::Quint,
        "EXPO" => Interp::Expo,
        "CIRC" => Interp::Circ,
        "BACK" => Interp::Back,
        "BOUNCE" => Interp::Bounce,
        "ELASTIC" => Interp::Elastic,
        _ => return None,
    })
}
