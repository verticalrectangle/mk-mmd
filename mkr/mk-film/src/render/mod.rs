//! What a render draws: the job mkr gets for one output, from the project's cut and the scene's bake. Every frame and
//! layer is drawn by mkr; what it cannot draw is an error that names the shot, before anything is drawn. Grade A.

mod coats;
pub mod looks;
pub mod onplate;
pub mod order;
pub mod post;
pub mod reuse;

use crate::cut::look::{Obj, select};
use crate::cut::{Item, Layers, Look, medium};
use anyhow::{Context, Result, bail};
use looks::Looks;
use mk_base::project::Project;
use mk_base::pyjson::Repr;
use mk_base::table::{self, Table};
use mkr::bake::Bake;
use mkr::layers::{Item as Layer, KeepRequest, Request};
use mkr::looks::LookRequest;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// How a picture is drawn: its share of the output's size, its samples, the shutter's share of a frame, mkr's own
/// parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub percent: u32,
    pub samples: u32,
    pub shutter: Option<f64>,
    pub params: Option<Map<String, Value>>,
}

impl Settings {
    /// A preset (`draft`, `preview`, `final`) under the project's `[render]` and what the command asks.
    pub fn of(data: &toml::Table, preset: &str, percent: Option<u32>, samples: Option<u32>) -> Result<Settings> {
        let (full, least, blur) = match preset {
            "draft" => (50, 16, false),
            "preview" => (50, 32, true),
            "final" => (100, 64, true),
            p => bail!("preset {}: one of draft, final, preview", p.repr()),
        };
        let none = toml::Table::new();
        let own = Table::new(data.get("render").and_then(toml::Value::as_table).unwrap_or(&none), "[render]");
        if let Some(e) = own.get("engine").filter(|e| e.as_str() != Some("mkr")) {
            bail!("[render] engine = {}: mk draws every frame with its own renderer: take the key out", e.repr());
        }
        let given = own.get("samples").map(|v| table::whole_in(v, "[render] samples", 1, 1 << 20)).transpose()?;
        // the final preset's own pattern of rays: fewer samples, each of them better placed
        let fine = preset == "final" && samples.is_none_or(|s| s == 0) && given.is_none();
        let mut params = Map::new();
        if fine {
            params.insert("shadow_rays".into(), 2.into());
            params.insert("shadow_sequence".into(), "sobol".into());
            params.insert("mb_taps".into(), 8.into());
        }
        let fast = match own.get("fast_look") {
            None => true,
            Some(v) => v.as_bool().with_context(|| format!("[render] fast_look = {}: true or false", v.repr()))?,
        };
        if fast {
            params.insert("look_fast".into(), true.into());
        }
        let samples = samples.filter(|s| *s > 0).or(given.map(|s| s as u32));
        Ok(Settings {
            percent: percent.filter(|p| *p > 0).unwrap_or(full),
            samples: if fine { 36 } else { samples.unwrap_or(least) },
            shutter: if blur { Some(own.f64("shutter", 0.35)?) } else { None },
            params: Some(params).filter(|p| !p.is_empty()),
        })
    }

    /// The pixels of a picture of an output of `size`.
    pub fn picture(&self, size: [i64; 2]) -> [u32; 2] {
        size.map(|s| (s * i64::from(self.percent) / 100) as u32)
    }
}

/// An object of the scene, as the bake lists it.
#[derive(Deserialize)]
pub(crate) struct Thing {
    pub name: String,
    #[serde(default)]
    pub collections: Vec<String>,
    #[serde(default)]
    pub props: Vec<String>,
    #[serde(default)]
    pub materials: Vec<String>,
    #[serde(default)]
    pub text: bool,
    /// Its materials let light through: a silhouette's soft accents.
    #[serde(default)]
    pub soft: bool,
}

impl Thing {
    pub(crate) fn seen(&self) -> Obj<'_> {
        Obj { name: &self.name, collections: &self.collections, props: &self.props }
    }
}

/// A shot as the bake keeps it.
#[derive(Deserialize)]
pub(crate) struct Shot {
    pub name: String,
    pub from: i64,
    #[serde(default)]
    pub plate: bool,
    #[serde(default)]
    pub cameras: BTreeMap<String, String>,
    #[serde(default, with = "crate::cut::look::per_output")]
    pub styles: crate::cut::spec::Named<Option<Look>>,
}

#[derive(Deserialize)]
struct Holder {
    object: String,
    prop: String,
    offset: usize,
}

/// What of the bake decides who is drawn how.
pub(crate) struct Scene {
    pub objects: Vec<Thing>,
    /// Lit objects with no record of their own among them (instances, particles), by name.
    extra: Vec<Thing>,
    pub shots: Vec<Shot>,
    pub media: Vec<medium::Medium>,
    /// `[at, until)` of every ring, clip seconds of the scene's own clock.
    rings: Vec<[f64; 2]>,
    clock: (i64, f64),
    /// Where the bake keeps each custom property a silhouette's page follows: of an object, by name, a value a frame.
    tints: Vec<Holder>,
}

fn part<T: for<'a> Deserialize<'a>>(raw: &Value, key: &str) -> Result<Vec<T>> {
    match raw.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(v) => Vec::deserialize(v).with_context(|| format!("the bake's `{key}`")),
    }
}

impl Scene {
    fn of(bake: &Bake) -> Result<Scene> {
        let raw = &bake.raw;
        let mut extra = Vec::new();
        for (name, r) in raw.pointer("/lit/records").and_then(Value::as_object).into_iter().flatten() {
            let list = |k: &str| r.get(k).map(Vec::<String>::deserialize).transpose().map(Option::unwrap_or_default);
            extra.push(Thing {
                name: name.clone(),
                collections: list("collections")?,
                props: list("props")?,
                materials: Vec::new(),
                text: false,
                soft: false,
            });
        }
        extra.sort_by(|a, b| a.name.cmp(&b.name));
        let table = raw.pointer("/rings/table");
        let rings = table.and_then(|t| t.get("rings")).and_then(Value::as_array).into_iter().flatten();
        let num = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64);
        Ok(Scene {
            objects: part(raw, "objects")?,
            extra,
            shots: part(raw, "shots")?,
            media: part(raw, "medium")?,
            rings: rings.filter_map(|r| Some([num(r, "at")?, num(r, "until").unwrap_or(f64::INFINITY)])).collect(),
            clock: (
                table.and_then(|t| t.get("frame0")).and_then(Value::as_i64).unwrap_or(bake.doc.frame0),
                table.and_then(|t| num(t, "fps")).unwrap_or(bake.doc.fps),
            ),
            tints: raw.get("looks").map_or(Ok(Vec::new()), |l| part(l, "tints"))?,
        })
    }

    /// The value a custom property of an object has on the bake's `k`th frame.
    fn tint(&self, bake: &Bake, object: &str, prop: &str, k: i64) -> Result<f64> {
        let holder = self.tints.iter().find(|h| h.object == object && h.prop == prop);
        let at = holder.and_then(|h| h.offset.checked_add_signed(k as isize));
        let value = at.and_then(|i| bake.floats().get(i).copied());
        value.map(f64::from).with_context(|| format!("the bake has no {prop} of {object}: mk build --bake"))
    }

    /// The names of the objects some patterns take.
    fn named(&self, patterns: &[String]) -> Vec<String> {
        let all = || self.objects.iter().chain(&self.extra);
        let at = select(all().map(Thing::seen), patterns);
        let mut things = all().enumerate();
        at.into_iter().filter_map(|i| things.find(|(j, _)| *j == i)).map(|(_, t)| t.name.clone()).collect()
    }

    pub(crate) fn shot(&self, name: &str) -> Option<&Shot> {
        self.shots.iter().find(|s| s.name == name)
    }

    /// The shot of the cut on a frame.
    pub(crate) fn cut(&self, frame: i64) -> Option<&Shot> {
        let cut = || self.shots.iter().filter(|s| !s.plate);
        let last = cut().filter(|s| s.from <= frame).reduce(|a, b| if b.from >= a.from { b } else { a });
        last.or_else(|| cut().reduce(|a, b| if b.from < a.from { b } else { a }))
    }

    /// The look `shot` is drawn in on a frame of `output`, and what names it: the window's, or the shot's own.
    pub(crate) fn look<'a>(&'a self, output: &str, frame: i64, shot: &'a Shot, own: bool) -> Option<(LookOf<'a>, &'a Look)> {
        let find = |v: &'a [(String, Option<Look>)]| v.iter().find(|(o, _)| o == output).and_then(|(_, l)| l.as_ref());
        let window = medium::at(&self.media, frame).filter(|_| !own);
        window
            .and_then(|w| Some((LookOf::Medium(w.index), find(&w.styles)?)))
            .or_else(|| Some((LookOf::Shot(&shot.name), find(&shot.styles)?)))
    }

    fn ringed(&self, frame: i64) -> bool {
        let t = (frame - self.clock.0) as f64 / self.clock.1;
        self.rings.iter().any(|r| r[0] <= t && t < r[1])
    }
}

/// What names a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LookOf<'a> {
    Medium(usize),
    Shot(&'a str),
}

impl std::fmt::Display for LookOf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            LookOf::Medium(i) => write!(f, "medium {i}"),
            LookOf::Shot(s) => f.write_str(s),
        }
    }
}

/// What mkr cannot draw: the frames, by the shot and the reason.
#[derive(Default)]
pub(crate) struct Undrawn(BTreeMap<(String, String), Vec<i64>>);

impl Undrawn {
    pub(crate) fn add(&mut self, shot: &str, what: &str, why: &str, frame: i64) {
        let why = if what.is_empty() { why.to_owned() } else { format!("{what}: {why}") };
        self.0.entry((shot.to_owned(), why)).or_default().push(frame);
    }

    fn check(mut self, output: &str) -> Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        let mut lines = String::new();
        for ((shot, why), frames) in &mut self.0 {
            frames.sort_unstable();
            frames.dedup();
            lines += &format!("\n  shot {shot}, frames {}: {why}", runs(frames));
        }
        bail!("output {output}: mkr cannot draw all of it, so nothing was drawn:{lines}")
    }
}

/// `10:20,25`: the runs of a sorted list of frames.
pub fn runs(frames: &[i64]) -> String {
    let mut out = String::new();
    for run in frames.chunk_by(|a, b| a + 1 == *b) {
        let (a, b) = (run[0], run[run.len() - 1]);
        out += if out.is_empty() { "" } else { "," };
        out += &if a == b { a.to_string() } else { format!("{a}:{b}") };
    }
    out
}

/// One output's render.
pub struct RenderPlan {
    pub output: String,
    pub size: [u32; 2],
    /// The frames of the cut to draw.
    pub frames: Vec<i64>,
    /// The layers beside them, their keep masks, their screen type and their looks, as mkr takes them.
    pub request: Request,
    /// The frames whose screen type inverts the picture under it (their negative layer comes too).
    pub negative: Vec<i64>,
    /// What the layers of `request` were asked as, frame by frame in the same order.
    pub asked: Layers,
    pub(crate) looks: Looks,
}

/// `[post] keep`: materials of one of the cast that keep their colour under the grade.
#[derive(Clone, Debug, PartialEq)]
pub struct Keep {
    /// The object of the member's skeleton.
    pub armature: String,
    pub materials: Vec<String>,
    pub saturation: f64,
}

impl Keep {
    pub fn of(proj: &Project) -> Result<Option<Keep>> {
        let Some(k) = proj.data.get("post").and_then(|p| p.get("keep")) else { return Ok(None) };
        let what = "[post] keep";
        let Some(k) = k.as_table() else {
            bail!("{what} is a table: {{cast = \"<name>\", materials = [\"<PMX material>\", ...], saturation = 1.0}}");
        };
        let mut bad: Vec<&str> =
            k.keys().map(String::as_str).filter(|k| !["cast", "materials", "saturation"].contains(k)).collect();
        if !bad.is_empty() {
            bad.sort_unstable();
            let s = if bad.len() > 1 { "s" } else { "" };
            bail!("{what}: unknown key{s} {} (have cast, materials, saturation)", bad.join(", "));
        }
        let names: Vec<&str> = proj.entries("cast").filter_map(|c| c.get("name")?.as_str()).collect();
        let Some(cast) = k.get("cast").and_then(|c| c.as_str()).filter(|c| names.contains(c)) else {
            let have = if names.is_empty() { "none".to_owned() } else { names.join(", ") };
            bail!("{what}: cast = {} is not a [[cast]] member (have {have})", k.get("cast").repr());
        };
        let materials = Table::new(k, what).strs("materials").unwrap_or_default();
        if materials.is_empty() || materials.iter().any(|m| m.is_empty()) {
            bail!("{what}: materials = [...] the PMX names of the materials that keep their colour (the eyes: \"瞳\")");
        }
        let saturation = match k.get("saturation") {
            None => 1.0,
            Some(v) => table::number(v, "").ok().filter(|s| *s >= 0.0).with_context(|| {
                format!("{what}: saturation = {}: a number >= 0 (1 keeps the frame's colour)", v.repr())
            })?,
        };
        let member = proj.cast_member(Some(cast))?;
        let armature = match member.get("armature").and_then(|a| a.as_str()).filter(|a| !a.is_empty()) {
            Some(a) => a.to_owned(),
            None => {
                let mut name = cast.chars();
                name.next().into_iter().flat_map(char::to_uppercase).chain(name).chain("_arm".chars()).collect()
            }
        };
        Ok(Some(Keep { armature, materials: materials.into_iter().map(str::to_owned).collect(), saturation }))
    }

    /// The bake's materials it means: those of the member's own meshes, by the names its model gives them.
    fn found(&self, bake: &Bake) -> Result<Vec<String>> {
        let armature = &self.armature;
        let mats = bake.raw.pointer("/lit/materials").and_then(Value::as_object);
        let mut have: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for m in bake.raw.pointer("/lit/meshes").and_then(Value::as_array).into_iter().flatten() {
            if m.get("armature").and_then(Value::as_str) != Some(armature) {
                continue;
            }
            for name in m.get("materials").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
                let Some(rec) = mats.and_then(|m| m.get(name)) else { continue };
                let own = rec.pointer("/settings/mmd_material/name_j").and_then(Value::as_str).filter(|n| !n.is_empty());
                have.entry(own.unwrap_or(name)).or_default().push(name);
            }
        }
        if have.is_empty() {
            bail!("[post] keep: the bake has no mesh of {armature}");
        }
        let lacking: Vec<&str> =
            self.materials.iter().map(String::as_str).filter(|m| !have.contains_key(m)).collect();
        if !lacking.is_empty() {
            let names: Vec<&str> = have.keys().copied().collect();
            bail!("[post] keep: {armature} has no material {} (it has {})", lacking.join(", "), names.join(", "));
        }
        let mut out: Vec<String> =
            self.materials.iter().flat_map(|m| &have[m.as_str()]).map(|n| (*n).to_owned()).collect();
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }
}

impl RenderPlan {
    /// The render of `frames` (sorted) of an output: `demands` are the cut's layers on them, `root` the folder the
    /// pictures are named in.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bake: &Bake,
        output: &str,
        size: [i64; 2],
        settings: &Settings,
        frames: &[i64],
        demands: Layers,
        keep: Option<&Keep>,
        root: &Path,
    ) -> Result<RenderPlan> {
        let scene = Scene::of(bake)?;
        let mut undrawn = Undrawn::default();
        let mut looks = Looks::maker(&scene, bake, output, root);
        let mut at = BTreeMap::new();
        for &f in frames {
            if let Some(shot) = scene.cut(f)
                && let Some(j) = looks.frame(f, shot, &mut undrawn)?
            {
                at.insert(f, j);
            }
        }
        // an item's names are the same on every frame it is on
        let names: Vec<Vec<String>> = demands
            .items
            .iter()
            .map(|i| match i {
                Item::Figure { objects, .. } => scene.named(objects),
                Item::Bare { hide, .. } => scene.named(hide),
                _ => Vec::new(),
            })
            .collect();
        let mut items = BTreeMap::new();
        for f in demands.frames() {
            let mut out = Vec::with_capacity(demands.ids(f).len());
            for (&n, item) in demands.ids(f).iter().zip(demands.of(f)) {
                out.push(looks.layer(f, item, &names[n as usize], &mut undrawn)?);
            }
            items.insert(f, out);
        }
        let screen = bake.doc.screen > 0
            || bake.raw.pointer("/lit/screen").is_some_and(|s| !s.is_null() && s.as_object().is_none_or(|o| !o.is_empty()));
        let (jobs, looks) = looks.take(at);
        let mut request = Request {
            items,
            keep: keep.map(|k| Ok::<_, anyhow::Error>(KeepRequest { materials: k.found(bake)?, frames: frames.to_vec() })).transpose()?,
            screen: if screen { frames.to_vec() } else { Vec::new() },
            looks: Some(LookRequest { spool: None, limit: 0, outputs: BTreeMap::from([(output.to_owned(), jobs)]) }),
        };
        let support = mkr::materials::Support::of(bake)?;
        let who = |f: &i64| mkr::info::blocker(bake, &support, output, *f, request.looks_of(output)).map(|w| (*f, w.err()));
        let blocked: Vec<(i64, Option<String>)> = frames.par_iter().map(who).collect::<Result<_>>()?;
        let mine = blocked.iter().filter(|b| b.1.is_none()).map(|b| b.0).collect();
        let who = mkr::layers::sort(bake, &support, output, &request, &mine)?;
        let cut = |f: i64| scene.cut(f).map_or("-", |s| s.name.as_str());
        for (f, why) in blocked {
            if let Some(why) = why {
                undrawn.add(cut(f), "", &why, f);
            }
        }
        for (&f, whys) in &who.items {
            for (item, why) in demands.of(f).zip(whys) {
                if let Some(why) = why {
                    undrawn.add(item.shot(), kind(item), why, f);
                }
            }
        }
        for (what, blender) in [("screen type", &who.screen.blender), ("the keep mask", &who.keep.blender)] {
            for (f, why) in blender {
                let f = f.parse()?;
                undrawn.add(cut(f), what, why, f);
            }
        }
        request.screen = who.screen.draw;
        let negative = who.screen.negative;
        if let Some(k) = &mut request.keep {
            k.frames = who.keep.draw;
        }
        undrawn.check(output)?;
        let frames = frames.to_vec();
        Ok(RenderPlan { output: output.to_owned(), size: settings.picture(size), frames, request, negative, asked: demands, looks })
    }
}

fn kind(item: &Item) -> &'static str {
    match item {
        Item::Plate { .. } => "its plate",
        Item::Matte { .. } => "its matte",
        Item::Bare { .. } => "it without the objects an effect hides",
        Item::Point { .. } => "a point seen through its camera",
        Item::Figure { .. } => "a figure seen through its camera",
    }
}

/// The names of what is hidden, sorted, as a look's key.
pub(crate) fn sorted(names: &[String]) -> Vec<String> {
    let mut out = names.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

pub(crate) fn as_layer(item: &Item, names: &[String], look: BTreeMap<String, usize>, shown: BTreeMap<String, Vec<String>>) -> Layer {
    match item {
        Item::Plate { shot } => Layer::Plate { shot: shot.clone(), look },
        Item::Matte { shot } => Layer::Matte { shot: shot.clone(), look },
        Item::Bare { shot, key, .. } => Layer::Bare { shot: shot.clone(), key: key.clone(), names: names.to_vec(), look },
        Item::Point { shot, key, .. } => Layer::Point { shot: shot.clone(), key: key.clone() },
        Item::Figure { shot, key, .. } => {
            Layer::Figure { shot: shot.clone(), key: key.clone(), names: names.to_vec(), look_names: shown }
        }
    }
}
