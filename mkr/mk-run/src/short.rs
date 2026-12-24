//! A change of some shots' cameras alone, of looks alone, or of the keys of props nothing else follows, made on the scene the
//! last build saved: no stage before the shots runs. What may be made so is `mk_build::buildstamp`'s rule; the scene and the bake are those of a whole build.

use crate::save;
use anyhow::Result;
use mk_bake::read::node_group;
use mk_bake::moved::Keyed;
use mk_bake::short::Changed;
use mk_bake::stage::refresh;
use mk_base::aside::Aside;
use mk_base::palette::Palette;
use mk_base::project::Project;
use mk_base::pyjson::from_toml;
use mk_base::xf::{Matrix4, Vector3};
use mk_build::buildstamp::{Camera, CameraChange, Derived, LookChange, Reads, Record, camera_change, look_change, of_json, tables};
use mk_build::typed::Word;
use mk_ctx::{CameraReads, Ctx, Report};
use mk_film::cut::{CutPlan, Item};
use mk_scene::Scene;
use mk_stage_cut::{keys, shots};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// What a build keeps for the next one to start from.
#[derive(Serialize, Deserialize)]
pub struct Kept {
    /// Every table but [`CUT`], by its hash: a change of one beside a camera's or a look's is no change of cameras or looks.
    others: BTreeMap<String, String>,
    /// `[[key]]` as it was, and the props whose cards make nothing of their keys ([`rekeyed`]).
    keys: Value,
    free: BTreeSet<String>,
    record: Record,
    points: BTreeMap<String, BTreeMap<i64, [f32; 3]>>,
    mounts: BTreeMap<String, BTreeMap<i64, [[f32; 4]; 4]>>,
    refs: BTreeMap<String, Value>,
    /// The texts whose letters the bake draws, by name.
    typed: Vec<(String, Word)>,
    /// The node trees objects are made by (ribbons, letters): the saved scene names them only.
    trees: BTreeMap<String, Value>,
}

/// The tables a part made again may differ in.
const CUT: [&str; 3] = ["shot", "vector", "medium"];

/// The frame effects: the build takes of them only what [`cut`] says.
pub const EFFECTS: &str = "fx";

fn others(data: &toml::Table) -> BTreeMap<String, String> {
    tables(data, data.keys().map(String::as_str).filter(|k| !CUT.contains(k) && *k != EFFECTS))
}

/// The tables a stage after the keys reads where a prop is from.
const LATER: [&str; 12] = ["sim", "folds", "cloth", "stepped", "flight", "yarn", "freeze", "ring", "glitch", "colliders", "text", "light"];

/// The properties (target, `prop`) whose `[[key]]` entries are not what they were, when nothing but the keys on the built
/// scene hangs on that; `Err(why)` when more does. `free`: the props whose cards make nothing of their keys.
fn rekeyed(old: &Value, data: &toml::Table, free: &BTreeSet<String>) -> std::result::Result<BTreeSet<(String, String)>, String> {
    let new = data.get("key").map(from_toml).unwrap_or_default();
    let (old, new) = (old.as_array().map(Vec::as_slice).unwrap_or_default(), new.as_array().map(Vec::as_slice).unwrap_or_default());
    let place = |e: &Value| (e["target"].as_str().unwrap_or_default().to_owned(), e["prop"].as_str().unwrap_or_default().to_owned());
    let of = |l: &[Value], p: &(String, String)| l.iter().filter(|e| place(e) == *p).cloned().collect::<Vec<_>>();
    let mut out: BTreeSet<_> = old.iter().chain(new).map(place).collect();
    out.retain(|p| of(old, p) != of(new, p));
    if data.get("look").and_then(|l| l.get("breathe")).is_some() {
        return Err("the project breathes".into());
    }
    for p in &out {
        let (was, now) = (of(old, p), of(new, p));
        let whole = |e: &Value| e["keys"].is_array() && ["relative", "lane", "step", "start", "pulse"].iter().all(|k| e.get(k).is_none());
        if was.is_empty() || now.is_empty() || !whole(&now[0]) || !whole(&was[0]) {
            return Err(format!("{}'s {} is keyed or left alone, or goes from what it was", p.0, p.1));
        }
        if !free.contains(&p.0) {
            return Err(format!("{} is no prop, or its card makes something of its keys", p.0));
        }
        let named = |v: &toml::Value| names(v, &p.0);
        if let Some(t) = LATER.iter().find(|t| data.get(**t).is_some_and(named)) {
            return Err(format!("[{t}] reads {}", p.0));
        }
    }
    Ok(out)
}

/// Whether a text of the table names `name` (a pattern that may match it counts).
fn names(v: &toml::Value, name: &str) -> bool {
    match v {
        toml::Value::String(s) => s.contains(name) || s.split(['*', '?', '[']).next().is_some_and(|p| p.len() < s.len() && name.starts_with(p)),
        toml::Value::Array(l) => l.iter().any(|v| names(v, name)),
        toml::Value::Table(t) => t.iter().any(|(k, v)| k == name || names(v, name)),
        _ => false,
    }
}

/// How long each step took.
struct Lap(Instant, Vec<String>);

impl Lap {
    fn done(&mut self, what: &str) {
        self.1.push(format!("{what} {:.3} s", self.0.elapsed().as_secs_f64()));
        self.0 = Instant::now();
    }
}

/// A part of the build to make again.
pub enum Again {
    Cameras(CameraChange),
    Looks(LookChange),
    /// The keys of these properties of props: (target, `prop`).
    Keys(BTreeSet<(String, String)>),
}

/// The keys of a prop's card a stage makes something of after its keys.
const MADE: [&str; 7] = ["rates", "deals", "cables", "straps", "wire", "dragonfly", "marionette"];

/// What the stages take of `[[shot]]` through the cut, and what the texts take of its times.
fn derive(ctx: &Ctx, name: &str, data: &toml::Table) -> Result<Derived> {
    if name == "times" {
        // the texts' lines are cut at the shots
        let of = |s: &toml::Value| ["name", "from", "to"].map(|k| s.get(k).map(from_toml));
        let times = data.get("shot").and_then(toml::Value::as_array).into_iter().flatten().map(of).collect::<Vec<_>>();
        let value = if data.contains_key("text") { json!(times) } else { Value::Null };
        return Ok(Derived { value, effects: None });
    }
    Ok(Derived { value: cut(&ctx.project, &ctx.palette, data)?, effects: None })
}

/// The hash of [`cut`]; of the reason where there is no plan: the stage that asks for it tells it.
pub fn cut_hash(project: &Project, colours: &Palette) -> String {
    of_json(&cut(project, colours, &project.data).unwrap_or_else(|e| format!("{e:#}").into()))
}

/// What the build takes of `[[shot]]`, `[[transition]]`, `[[insert]]` and `[[fx]]` through the cut's plan: the frames each
/// shot lends outside its own, the points the layers follow, a dive's places.
pub fn cut(project: &Project, colours: &Palette, data: &toml::Table) -> Result<Value> {
    let plan = CutPlan::of(data, project.fps, project.frame0, colours)?;
    let layers = plan.demands(None)?;
    let mut points = Vec::new();
    for f in layers.frames() {
        for i in layers.of(f) {
            if let Item::Point { key, expr, shot } = i {
                points.push(json!([f, key, expr, shot]));
            }
        }
    }
    let mut value = json!({"needs": layers.needs(), "points": points});
    if !plan.inserts.is_empty() {
        value["dives"] = serde_json::to_value(&plan.inserts)?;
    }
    Ok(value)
}

impl Kept {
    /// What this build leaves; `file` is where it will be kept. None when its shots stage did not run.
    pub fn of(ctx: &Ctx, file: &Path) -> Option<Kept> {
        let (reads, facts) = (ctx.camera_reads.as_ref()?, ctx.camera_facts.as_ref()?);
        let all = (ctx.end - ctx.start + 1) as usize;
        let whole = |n: usize| n == all;
        let mut camera = Camera::default();
        camera.samples = Some(file.to_string_lossy().into_owned());
        camera.points = reads.points.iter().filter(|p| whole(p.1.len())).map(|p| p.0.clone()).collect();
        camera.mounts = reads.mounts.iter().filter(|p| whole(p.1.len())).map(|p| p.0.clone()).collect();
        camera.touched = facts.touched.iter().cloned().collect();
        camera.refused = facts.refused.clone();
        let shots = BTreeSet::from(["shots".to_owned()]);
        let took = Reads {
            by: CUT.map(|t| (t.to_owned(), shots.clone())).into(),
            derived: ["cut", "times"].map(str::to_owned).into(),
            camera: Some(camera),
            look: ctx.look_owned.as_ref().map(|o| json!({"owned": o})),
            ..Reads::default()
        };
        let objects = ctx.sc.scene_objects();
        let named = objects.iter().flat_map(|&o| ctx.sc[o].modifiers.iter().map(node_group)).filter(|n| !n.is_empty());
        let trees = named.filter_map(|n| Some((n.to_owned(), (**ctx.sc.node_group(n)?).clone()))).collect();
        Some(Kept {
            trees,
            others: others(&ctx.project.data),
            keys: ctx.project.data.get("key").map(from_toml).unwrap_or_default(),
            free: ctx.props.iter().filter(|(_, p)| !p.card.keys().any(|k| MADE.contains(&k.as_str()))).map(|p| p.0.to_owned()).collect(),
            record: Record::new(&ctx.project.data, &took, &|n, d| derive(ctx, n, d)),
            points: reads.points.iter().map(|(k, v)| (k.clone(), v.iter().map(|(f, p)| (*f, p.0)).collect())).collect(),
            mounts: reads.mounts.iter().map(|(k, v)| (k.clone(), v.iter().map(|(f, m)| (*f, m.0)).collect())).collect(),
            refs: reads.refs.clone(),
            typed: ctx.typed.iter().map(|(n, w)| (n.to_owned(), Word::clone(w))).collect(),
        })
    }

    /// What of the last build this project makes again; None when it is more than cameras or looks (`why`). The caller has
    /// seen that everything else the build read, and what it left, is as it was.
    pub fn change(&self, ctx: &Ctx, why: &mut Vec<String>) -> Result<Option<Again>> {
        let (data, derive) = (&ctx.project.data, |n: &str, d: &toml::Table| derive(ctx, n, d));
        let now = others(data);
        if now != self.others {
            let names: BTreeSet<&str> = now.keys().chain(self.others.keys()).filter(|k| now.get(*k) != self.others.get(*k)).map(String::as_str).collect();
            if names.iter().eq(["key"].iter()) && self.record.changed(data).is_some_and(|c| c.is_empty()) {
                match rekeyed(&self.keys, data, &self.free) {
                    Ok(p) => return Ok(Some(Again::Keys(p))),
                    Err(e) => {
                        why.push(format!("[[key]] changed: {e}"));
                        return Ok(None);
                    }
                }
            }
            why.push(format!("other tables than the cameras' and the looks' changed: {}", names.into_iter().collect::<Vec<_>>().join(", ")));
            return Ok(None);
        }
        let outputs: Vec<&str> = ctx.project.outputs.iter().map(|o| o.name.as_str()).collect();
        if let Some(c) = camera_change(&self.record, data, &outputs, &derive, |_| true, why)? {
            return Ok(Some(Again::Cameras(c)));
        }
        let mut look = Vec::new();
        let change = look_change(&self.record, data, &derive, |_| true, &mut look);
        // why it is no change of cameras says more than why it is none of looks
        if why.is_empty() {
            *why = look;
        }
        Ok(change.map(Again::Looks))
    }

    fn reads(&self) -> CameraReads {
        CameraReads {
            points: self.points.iter().map(|(k, v)| (k.clone(), v.iter().map(|(f, p)| (*f, Vector3::from(*p))).collect())).collect(),
            mounts: self.mounts.iter().map(|(k, v)| (k.clone(), v.iter().map(|(f, m)| (*f, Matrix4::from(*m))).collect())).collect(),
            refs: self.refs.clone(),
        }
    }

    /// Makes it on the saved scene and the bake `bake`, what is new of them `aside`: the report's part, and what this build
    /// keeps in turn.
    pub fn make(mut self, ctx: &mut Ctx, change: &Again, bake: &Path, aside: &mut Aside) -> Result<(Map<String, Value>, Kept)> {
        let mut lap = Lap(Instant::now(), Vec::new());
        // the scene's place is asked for first: a bake is never put beside an older scene
        let scene = aside.of(&save::place(ctx)?)?;
        ctx.sc = Scene::read(save::place(ctx)?)?;
        for (n, tree) in &self.trees {
            ctx.sc.set_node_group(n, tree.clone());
        }
        for (n, w) in &self.typed {
            ctx.typed.insert(n, Arc::new(w.clone()));
        }
        lap.done("scene read");
        let mut out = Report::new();
        let baked = match change {
            Again::Cameras(c) => {
                let made = shots::replay(ctx, &c.shots, &self.reads())?;
                lap.done("cameras");
                let names: Vec<String> = c.shots.iter().flat_map(|s| ctx.project.outputs.iter().map(move |o| format!("{s}@{}", o.name))).collect();
                out.insert("cameras".into(), json!({"shots": c.shots, "report": made}));
                refresh(ctx, bake, &Changed::Cameras(&names), aside)?
            }
            Again::Looks(l) => {
                // the cast's own materials as the shots stage found them, before any look
                ctx.look_owned = serde_json::from_value(l.owned.clone())?;
                let made = shots::relook(ctx)?;
                lap.done("looks");
                out.insert("looks".into(), json!({"tables": l.tables, "report": made}));
                refresh(ctx, bake, &Changed::Looks, aside)?
            }
            Again::Keys(places) => {
                let was: Vec<toml::Table> = Deserialize::deserialize(&self.keys)?;
                let (made, keyed) = keys::again(ctx, places, &was)?;
                lap.done("keys");
                out.insert("keys".into(), json!({"properties": places, "report": made}));
                let keyed: Vec<Keyed> = keyed.into_iter().map(|(o, path)| Keyed { collection: o.collection, name: o.name, path }).collect();
                self.keys = ctx.project.data.get("key").map(from_toml).unwrap_or_default();
                self.others = others(&ctx.project.data);
                refresh(ctx, bake, &Changed::Keys(&keyed), aside)?
            }
        };
        out.insert("bake".into(), baked.into());
        lap.done("bake");
        ctx.sc.amend(&scene, Some(ctx.frame0 as i32))?;
        lap.done("scene saved");
        ctx.log(format_args!("made on the last build: {}", lap.1.join(", ")));
        self.record = self.renewed(ctx, change);
        Ok((out, self))
    }

    /// The record of the project as it is now: its cameras read what they read, and what a later stage touched stays so.
    fn renewed(&self, ctx: &Ctx, change: &Again) -> Record {
        let taken = match change {
            Again::Cameras(c) => Some((&c.derived, &c.hashes)),
            // the cut's plan gives the same
            Again::Looks(_) | Again::Keys(_) => None,
        };
        self.record.renewed(&ctx.project.data, taken)
    }

    /// The hash of what the build took of the cut's plan ([`cut_hash`]).
    pub fn cut(&self) -> Option<&str> {
        self.record.derived.get("cut")?.as_deref()
    }
}
