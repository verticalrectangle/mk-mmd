//! The bake's scene-level records from the scene: `lit.view` (without its table), `lit.film`, `lit.render`,
//! `lit.eevee`, `lit.world` and `workbench`. The scene keeps every value generically (arrays flat, datablocks as
//! references); the bake's records have arrays in their shape, datablocks by name, and leave out what has a record of
//! its own (`data/settings.json`: each property's kind, from Blender's RNA). `view` lacks the look's table and spans,
//! `world` its keyed sockets: those are the bake's. Grade A.

use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

use anyhow::{Result, anyhow, ensure};
use mkr_rig::scene::{AnimData, Bag, Generic, Val};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::scene::Scene;

#[derive(Deserialize)]
struct Property {
    /// `FLOAT`, `INT`, `BOOLEAN`, `ENUM`, `STRING`, or `ID` (a datablock), `STRUCT`, `SKIP`.
    t: String,
    /// The struct a `STRUCT` is.
    #[serde(default)]
    of: String,
    /// An array's shape, when it has more than one dimension.
    #[serde(default)]
    dims: Vec<usize>,
    /// A `SKIP` that is written when empty.
    #[serde(default)]
    null: bool,
}
#[derive(Deserialize)]
struct Rna {
    structs: HashMap<String, HashMap<String, Property>>,
    /// The properties every datablock has.
    id: Vec<String>,
}
static RNA: LazyLock<Rna> = LazyLock::new(|| serde_json::from_str(include_str!("../data/settings.json")).expect("data/settings.json"));

/// The scene's records for the bake.
#[derive(Debug, Clone)]
pub struct Records {
    pub view: Value,
    pub film: Value,
    pub render: Value,
    pub eevee: Value,
    /// `None` without a world.
    pub world: Option<Value>,
    /// What the world's graph uses: its node groups' records, images and objects by name.
    pub world_groups: Map<String, Value>,
    pub world_images: Vec<String>,
    pub world_objects: Vec<String>,
    pub workbench: Value,
}

fn shaped(v: &[Val], dims: &[usize]) -> Value {
    if dims.len() <= 1 {
        return v.iter().map(Val::to_json).collect();
    }
    v.chunks(v.len() / dims[0].max(1)).map(|c| shaped(c, &dims[1..])).collect()
}

pub(crate) fn props(gen_: &Bag, of: &str, skip: &[&str], depth: u32) -> Result<Value> {
    let known = RNA.structs.get(of).ok_or_else(|| anyhow!("RNA struct '{of}' is not in data/settings.json"))?;
    let mut out = Map::new();
    for (k, v) in gen_.iter() {
        if skip.contains(&k.as_str()) || matches!(k.as_str(), "rna_type" | "_unreadable") {
            continue;
        }
        let p = known.get(k.as_str()).ok_or_else(|| anyhow!("{of}.{} is not in data/settings.json", k.as_str()))?;
        let v = match p.t.as_str() {
            "SKIP" if !(p.null && v.is_null()) => continue,
            "SKIP" => Value::Null,
            "ID" => v.as_id().map_or(Value::Null, |i| i.name.as_str().into()),
            "STRUCT" => match v {
                Val::Null => Value::Null,
                Val::Map(m) if depth > 0 => props(m, &p.of, &[], depth - 1)?,
                _ => continue,
            },
            "FLOAT" => match v {
                Val::List(a) => {
                    let a: Vec<Val> = a.iter().map(|x| x.as_f64().map_or(x.clone(), Val::Num)).collect();
                    shaped(&a, &p.dims)
                }
                v => v.as_f64().map_or(v.clone(), Val::Num).to_json(),
            },
            _ => match v {
                Val::List(a) if !p.dims.is_empty() => shaped(a, &p.dims),
                v => v.to_json(),
            },
        };
        out.insert(k.as_str().into(), v);
    }
    Ok(Value::Object(out))
}

/// A light's settings but what every datablock has and its node tree.
pub(crate) fn light(l: &Bag, of: &str) -> Result<Value> {
    let skip: Vec<&str> = RNA.id.iter().map(String::as_str).chain(["node_tree"]).collect();
    props(l, of, &skip, 1)
}

/// To six decimals, as the bake writes a light.
fn six(v: f64) -> f64 {
    format!("{v:.6}").parse().unwrap_or(v)
}

/// Whether a path is a node socket's value (`nodes["N"].inputs[0].default_value`): the evaluator plays those.
fn socket(p: &str) -> bool {
    let Some(p) = p.strip_prefix("node_tree.").unwrap_or(p).strip_prefix("nodes[\"") else { return false };
    let Some((_, rest)) = p.split_once("\"].") else { return false };
    let at = rest.strip_prefix("inputs[").or_else(|| rest.strip_prefix("outputs["));
    at.and_then(|r| r.strip_suffix("].default_value")).is_some_and(|i| {
        i.bytes().all(|b| b.is_ascii_digit()) && !i.is_empty() || (i.len() > 1 && i.starts_with('"') && i.ends_with('"'))
    })
}

impl Scene {
    /// The scene-level records of the bake.
    pub fn records(&self) -> Result<Records> {
        let s = &self.doc.scene;
        let missing: Vec<&str> = [
            ("render", &s.render), ("view_settings", &s.view_settings), ("display_settings", &s.display_settings),
            ("eevee", &s.eevee), ("display", &s.display),
        ].into_iter().filter(|x| x.1.0.is_empty()).map(|x| x.0).collect();
        ensure!(missing.is_empty(), "the scene file has no scene settings {missing:?} (dumped before they were)");
        let r = &s.render;
        let (world, world_groups, world_images, world_objects) = self.world_record()?;
        Ok(Records {
            view: self.view_record()?,
            film: json!({"filter_size": r.f64("filter_size")?, "transparent": r.bool("film_transparent")?}),
            render: props(&r.0, "RenderSettings", &["filepath"], 1)?,
            eevee: props(&s.eevee.0, "SceneEEVEE", &[], 1)?,
            world,
            world_groups,
            world_images,
            world_objects,
            workbench: self.workbench()?,
        })
    }

    fn view_record(&self) -> Result<Value> {
        let s = &self.doc.scene;
        let image = s.render.nested("image_settings")?;
        let over = image.str("color_management").unwrap_or("FOLLOW_SCENE") == "OVERRIDE";
        let (v, d) = if over {
            (image.nested("view_settings")?, image.nested("display_settings")?)
        } else {
            (s.view_settings.clone(), s.display_settings.clone())
        };
        let (mut look, mut exposure, mut gamma) = (v.str("look")?.to_string(), v.f64("exposure")?, v.f64("gamma")?);
        if !over && let Some(t) = s.custom.0.get("mk_look_spans").and_then(Val::as_str) {
            let spans: Value = serde_json::from_str(t)?;
            let base = &spans["base"];
            if let (Some(l), Some(e), Some(g)) = (base["look"].as_str(), base["exposure"].as_f64(), base["gamma"].as_f64()) {
                (look, exposure, gamma) = (l.into(), e as f32 as f64, g as f32 as f64);
            }
        }
        Ok(json!({
            "transform": v.str("view_transform")?, "look": look, "exposure": exposure, "gamma": gamma,
            "curve": v.bool("use_curve_mapping")?, "display": d.str("display_device")?,
            "dither": s.render.f64("dither_intensity")?, "override": over,
        }))
    }

    /// The paths a datablock's action, its strips' actions and its drivers write.
    fn animated_paths(&self, a: &AnimData) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let actions = a.action.iter().chain(a.nla_tracks.iter().flat_map(|t| &t.strips).filter_map(|s| s.action.as_ref()));
        for a in actions {
            if let Ok(a) = self.doc.action(a) {
                out.extend(a.fcurves.iter().map(|&c| self.doc.fcurves[c].data_path.clone()));
            }
        }
        out.extend(a.drivers.iter().map(|d| self.doc.fcurves[d.fcurve].data_path.clone()));
        out
    }

    #[allow(clippy::type_complexity)]
    fn world_record(&self) -> Result<(Option<Value>, Map<String, Value>, Vec<String>, Vec<String>)> {
        const VISIBILITY: [&str; 6] = ["camera", "diffuse", "glossy", "transmission", "shadow", "scatter"];
        let Some(name) = &self.doc.scene.world else { return Ok(Default::default()) };
        let w = self.doc.worlds.iter().find(|w| w.name == *name)
            .ok_or_else(|| anyhow!("the scene's world '{name}' is not in the scene file (dumped before worlds were)"))?;
        let mut keyed = BTreeSet::new();
        for a in self.doc.anim.iter().filter(|a| a.owner.collection == "worlds" && a.owner.name == *name) {
            for p in self.animated_paths(a).into_iter().filter(|p| !p.starts_with('[')) {
                let tree = a.owner.embedded.is_some() || p.starts_with("node_tree.");
                // A world's own colour is only the viewport's while it draws with nodes.
                let read = if tree { w.use_nodes && !socket(&p) } else { !w.use_nodes || p.split('[').next() != Some("color") };
                if read {
                    keyed.insert(p);
                }
            }
        }
        let mut skip: Vec<&str> = RNA.id.iter().map(String::as_str).collect();
        skip.extend(["animation_data", "node_tree", "preview", "cycles", "cycles_visibility", "light_settings", "mist_settings"]);
        let seen = w.nested("cycles_visibility")?;
        let visibility: Map<String, Value> =
            VISIBILITY.iter().map(|k| Ok((k.to_string(), seen.get(k)?.to_json()))).collect::<Result<_>>()?;
        let rec = json!({
            "name": name, "use_nodes": w.use_nodes, "color": w.color, "props": props(&w.props.0, "World", &skip, 1)?,
            "visibility": visibility, "tree": if w.use_nodes { w.tree.clone() } else { None }, "anim": [], "keyed": keyed,
        });
        Ok((Some(rec), w.groups.clone(), w.images.clone(), w.objects.clone()))
    }

    /// The studio light the viewport's shading names, its ambient and rotation, back-face culling.
    fn workbench(&self) -> Result<Value> {
        let shading = self.doc.scene.display.nested("shading")?;
        let light = self.doc.scene.studio_light.as_ref();
        let numbers = |v: Vec<f64>| v.into_iter().map(six).collect::<Vec<f64>>();
        let mut lights = Vec::new();
        for l in light.and_then(|l| l.0.get("solid_lights")).and_then(Val::as_array).unwrap_or_default() {
            let l = mkr_rig::scene::Props(l.as_map().cloned().unwrap_or_default());
            lights.push(json!({"use": l.bool("use")?, "direction": numbers(l.f64s("direction")?),
                               "diffuse": numbers(l.f64s("diffuse_color")?), "wrap": six(l.f64("smooth")?)}));
        }
        let ambient = light.map(|l| l.f64s("light_ambient")).transpose()?.map_or(vec![1.0; 3], numbers);
        Ok(json!({
            "studio": shading.str("studio_light")?, "lights": lights, "ambient": ambient,
            "rotate_z": six(shading.f64("studiolight_rotate_z")?), "cull": shading.bool("show_backface_culling")?,
        }))
    }
}
