//! The parts the sets, props and cast stages merge, made in memory on every core while the stages before them run.

use crate::gltf::{self, is_gltf};
use crate::pmx::{self, is_model};
use anyhow::{Context, Result, anyhow, bail};
use mk_base::fault::said;
use mk_base::palette::Palette;
use mk_base::pyjson::Repr;
use mk_base::reads;
use mk_base::rng::Rng;
use mk_ctx::{Ctx, Table};
use mk_kit::Request;
use mk_kit::kit::Clock;
use mk_model::part::{Importer, Member};
use mk_scene::part::{Merged, Part};
use serde_json::Value;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

/// A table's text; `what` names the table in an error.
pub(crate) fn text<'a>(t: &'a Table, key: &str, what: &str) -> Result<&'a str> {
    t.get(key).and_then(Value::as_str).ok_or_else(|| {
        let name = t.get("name").and_then(Value::as_str);
        anyhow!("[[{what}]]{}: `{key}` is missing or no text", name.map_or(String::new(), |n| format!(" {}", n.repr())))
    })
}

/// The registered assets (`<assets>/registry.json`) by slug.
fn registry(ctx: &Ctx) -> Result<Vec<Value>> {
    match reads::read(ctx.assets.join("registry.json")) {
        Ok(t) => Ok(serde_json::from_slice(&t)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

fn entry<'a>(reg: &'a [Value], slug: &str) -> Option<&'a Value> {
    reg.iter().find(|e| e["slug"] == slug)
}

/// What a `[[prop]]`'s card names.
#[derive(Clone, Debug, PartialEq)]
pub enum Card {
    /// A library maker, or a shape file of the project's (`shapes/NAME.shape`).
    Library(String),
    /// An MMD model.
    Pmx(PathBuf),
    /// A glTF file, and the card file that names it.
    Gltf(PathBuf, Table),
    /// A part made elsewhere, packed in one file, and the card file that names it.
    Packed(PathBuf, Table),
    /// A card file: the library maker it names, and its own card.
    File(String, Table),
}

impl Card {
    pub fn read(ctx: &Ctx, name: &str, card: &str) -> Result<Card> {
        if let Some(of) = card.strip_prefix("library:") {
            return Ok(Card::Library(of.into()));
        }
        if let Some(path) = card.strip_prefix("pmx:") {
            return pmx_file(&ctx.path(path), path).map(Card::Pmx);
        }
        let path = ctx.path(card);
        if reads::is_file(&path) {
            return Ok(match path.extension() {
                Some(e) if e == "shape" => Card::Library(card.into()),
                _ if is_model(&path) => Card::Pmx(path),
                _ => Card::file(ctx, name, card, path)?,
            });
        }
        let reg = registry(ctx)?;
        let Some(e) = entry(&reg, card) else {
            let mut have: Vec<&str> = reg.iter().filter(|e| e["kind"] == "prop").filter_map(|e| e["slug"].as_str()).collect();
            have.sort_unstable();
            bail!(
                "prop {}: card {} is not \"library:<name>\", \"pmx:PATH\", a card file or an asset slug of kind prop \
                 (props in the registry: {})",
                name.repr(),
                card.repr(),
                have.repr()
            );
        };
        if e["kind"] != "prop" {
            bail!("prop {}: asset {} is a {}, not a prop", name.repr(), card.repr(), e["kind"].as_str().unwrap_or("?"));
        }
        let target = PathBuf::from(e["path"].as_str().unwrap_or_default());
        let own = target.join("card.json");
        Ok(if reads::is_file(&own) {
            Card::file(ctx, name, card, own)?
        } else if target.is_dir() || is_model(&target) {
            Card::Pmx(pmx_file(&target, &target.to_string_lossy())?)
        } else {
            Card::file(ctx, name, card, target)?
        })
    }

    /// A file that is a prop itself, or a card file and what it names.
    fn file(ctx: &Ctx, name: &str, card: &str, path: PathBuf) -> Result<Card> {
        if let Some(c) = Card::made(name, card, &path, &Table::new())? {
            return Ok(c);
        }
        let own: Value = serde_json::from_slice(&reads::read(&path)?).with_context(|| format!("prop {}: card {card}", name.repr()))?;
        let Value::Object(own) = own else { bail!("prop {}: card {card} is no table", name.repr()) };
        let word = |k: &str| own.get(k).and_then(Value::as_str);
        if let Some(of) = word("builder").and_then(|b| b.strip_prefix("library:")) {
            return Ok(Card::File(of.into(), own.clone()));
        }
        let Some(source) = word("source").filter(|s| !s.is_empty()) else {
            bail!("prop {}: card {card} has neither a library builder nor a source", name.repr());
        };
        Card::made(name, source, &ctx.path(source), &own)?
            .ok_or_else(|| anyhow!("prop {}: the source {} of card {card} is neither a glTF file (.glb, .gltf) nor a packed part (.part)", name.repr(), source.repr()))
    }

    /// The prop a file holds, by its name's ending; `named`: the file as the project names it.
    fn made(name: &str, named: &str, path: &Path, own: &Table) -> Result<Option<Card>> {
        let ending = path.extension().map(|e| e.to_ascii_lowercase()).unwrap_or_default();
        Ok(match ending.to_str() {
            _ if is_gltf(path) => Some(Card::Gltf(path.into(), own.clone())),
            Some("part") => Some(Card::Packed(path.into(), own.clone())),
            Some("blend") => bail!(
                "prop {}: {named} is a Blender file, which mk does not open: export it from Blender as glTF (File, Export, glTF 2.0) \
                 and name the .glb instead",
                name.repr()
            ),
            _ => None,
        })
    }

    /// It is a model of another program: `scale` resizes it when it is read, and it keeps its own colours.
    pub fn is_model(&self) -> bool {
        matches!(self, Card::Pmx(_) | Card::Gltf(..))
    }
}

/// The model file `named` in a card: a file, or a folder that holds one.
fn pmx_file(path: &Path, named: &str) -> Result<PathBuf> {
    let mut path = path.to_path_buf();
    reads::note(&path);
    if path.is_dir() {
        let mut found: Vec<PathBuf> = std::fs::read_dir(&path)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| is_model(p)).collect();
        found.sort();
        if found.len() != 1 {
            let names: Vec<_> = found.iter().filter_map(|p| p.file_name()?.to_str()).collect();
            let have = if names.is_empty() { "none".to_owned() } else { names.repr() };
            bail!("pmx prop {}: a folder needs exactly one .pmx/.pmd file, found {have}", named.repr());
        }
        path = found.remove(0);
    }
    if !path.is_file() || !is_model(&path) {
        bail!("pmx prop {}: {} is not a .pmx/.pmd file", named.repr(), path.display());
    }
    Ok(path)
}

/// Where a cast member's rig record is.
pub(crate) fn rig_of(ctx: &Ctx, spec: &Table) -> Option<PathBuf> {
    let get = |k: &str| spec.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
    if let Some(r) = get("rig") {
        return Some(ctx.path(r));
    }
    let reg = registry(ctx).ok()?;
    let rig = entry(&reg, get("asset")?)?["rig"].as_str().filter(|r| !r.is_empty())?;
    Some(ctx.assets.join(rig))
}

/// A cast member's model file and her rig record.
pub fn model_of(ctx: &Ctx, spec: &Table) -> Result<(PathBuf, Option<Arc<Value>>)> {
    let get = |k: &str| spec.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned);
    let who = || spec.get("name").and_then(Value::as_str).unwrap_or("?").repr();
    let mut pmx = get("pmx");
    if let Some(slug) = get("asset") {
        let reg = registry(ctx)?;
        let e = entry(&reg, &slug).ok_or_else(|| anyhow!("cast {}: asset {} is not in the registry", who(), slug.repr()))?;
        pmx = pmx.or_else(|| e["path"].as_str().map(str::to_owned));
    }
    let pmx = pmx.ok_or_else(|| anyhow!("cast {}: give asset or pmx", who()))?;
    let rig = match rig_of(ctx, spec) {
        None => None,
        Some(p) => {
            let text = reads::read(&p).map_err(|e| anyhow!("cast {}: {}: {e}", who(), p.display()))?;
            Some(Arc::new(serde_json::from_slice(&text)?))
        }
    };
    Ok((ctx.path(pmx), rig))
}

/// The cards of a `[[scatter]]`, drawn apart from the stream that places them: (prop's name, card).
pub fn picks(spec: &Table) -> Result<Vec<(String, String)>> {
    let name = spec.get("name").and_then(Value::as_str).filter(|n| !n.is_empty());
    let name = name.ok_or_else(|| anyhow!("scatter: every [[scatter]] needs a name"))?;
    let who = format!("scatter {}", name.repr());
    let cards = spec.get("props").and_then(Value::as_array).filter(|l| !l.is_empty());
    let cards = cards.ok_or_else(|| anyhow!("{who}: props must be a list of card references"))?;
    let whole = |k: &str| spec.get(k).and_then(Value::as_f64).unwrap_or(0.0) as i64;
    let count = whole("count");
    if count < 1 {
        bail!("{who}: count must be at least 1");
    }
    let mut rng = Rng::new((whole("seed") + 1_000_003) as u64);
    (0..count)
        .map(|i| {
            let card = cards[rng.integers(0, cards.len() as i64) as usize].as_str();
            Ok((format!("{name}_{i}"), card.ok_or_else(|| anyhow!("{who}: props must be a list of card references"))?.to_owned()))
        })
        .collect()
}

/// The palette with a prop's own slots over it, and the same as the table its maker reads (a slot may be more than a
/// colour: a size, a word).
fn coloured(palette: &Palette, own: &toml::Table) -> (Palette, toml::Table) {
    let mut p = palette.clone();
    own.iter().filter_map(|(k, v)| Some((k, v.as_str()?))).for_each(|(k, v)| p.set(k, v));
    let mut slots: toml::Table = palette.slots().map(|(k, v)| (k.to_owned(), v.into())).collect();
    slots.extend(own.iter().map(|(k, v)| (k.clone(), v.clone())));
    (p, slots)
}

/// How a set or a prop is made.
enum Asked {
    /// With the slots of the prop's own table.
    Library(Request, toml::Table),
    Pmx(pmx::Asked),
    Gltf(gltf::Asked),
    Packed(Packed),
}

/// A packed part asked for.
#[derive(Clone, Debug)]
struct Packed {
    name: String,
    file: PathBuf,
    own: Table,
    extra: Value,
    clock: Clock,
}

impl Packed {
    fn make(&self) -> Result<Part> {
        let bytes = reads::read(&self.file).map_err(|e| anyhow!("prop {}: {}: {e}", self.name.repr(), self.file.display()))?;
        mk_kit::pack::read(&bytes, &self.name, self.clock, self.own.clone(), &self.extra)
            .map_err(|e| anyhow!("prop {}: {}: {e:#}", self.name.repr(), self.file.display()))
    }
}

/// The clock its parts are made on.
fn clock_of(ctx: &Ctx) -> Clock {
    Clock {
        start: ctx.start as i32,
        end: ctx.end as i32,
        fps: ctx.fps.round_ties_even() as i32,
        fps_base: 1.0,
        frame0: Some(ctx.frame0 as f64),
        frame: ctx.sc.frame_current(),
    }
}

/// The frames a prop on a member with `shows` can be seen on: hers, as she and what rides on her are hidden on every other
/// (`cast_shown`), and one more each side, which the blur reads. None for a prop that rides on nobody, or on one who always
/// shows, and in a project without `[scene] lead`: fewer frames are other keys, a hair's breadth off.
fn seen_with(ctx: &Ctx, spec: &Table) -> Vec<[i32; 2]> {
    if ctx.lead.is_none() {
        return Vec::new();
    }
    let word = |t: &Table, k: &str| t.get(k).and_then(Value::as_str).filter(|w| !w.is_empty()).map(str::to_owned);
    let mut at = spec;
    // a chain of parents longer than the props goes in a circle: the stage refuses it
    for _ in 0..=ctx.entries("prop").count() {
        let on = word(at, "attach").map(|a| a.split(':').next().unwrap_or_default().to_owned());
        let on = on.or_else(|| at.get("wear").and_then(Value::as_object).and_then(|w| word(w, "cast"))).or_else(|| word(at, "parent"));
        let Some(on) = on else { return Vec::new() };
        if let Some(seen) = ctx.seen(&on) {
            return seen.into_iter().map(|s| s.map(|f| f as i32)).collect();
        }
        let Some(up) = ctx.entries("prop").find(|s| s.get("name").and_then(Value::as_str) == Some(on.as_str())) else { return Vec::new() };
        at = up;
    }
    Vec::new()
}

fn of_library(ctx: &Ctx, set: bool, name: &str, of: &str, slots: toml::Table, palette: Palette) -> Request {
    Request {
        set,
        name: name.into(),
        of: of.into(),
        slots,
        palette,
        clock: clock_of(ctx),
        seen: Vec::new(),
        at: [0.0; 3],
        yaw: 0.0,
        base: None,
        extra: Value::Object(Table::new()),
        project: Some(ctx.project.root.clone()),
        assets: Some(ctx.assets.clone()),
    }
}

/// What is asked for a `[[prop]]` (or a prop of a `[[scatter]]`) called `name`; `own`: its table as mk.toml has it.
fn asked_prop(ctx: &Ctx, name: &str, card: &str, spec: &Table, own: &toml::Table) -> Result<Asked> {
    let clock = clock_of(ctx);
    let own = own.get("slots").and_then(toml::Value::as_table).cloned().unwrap_or_default();
    let (palette, slots) = coloured(&ctx.palette, &own);
    let extra = spec.get("card_extra").cloned().unwrap_or_else(|| Value::Object(Table::new()));
    let origin = spec.get("origin").and_then(Value::as_str);
    let of = Card::read(ctx, name, card)?;
    if spec.contains_key("origin") && !of.is_model() {
        bail!("prop {}: ['origin'] only apply to pmx and gltf props", name.repr());
    }
    let scale = || {
        spec.get("scale").map_or(Ok(1.0), |s| {
            s.as_f64().filter(|k| *k > 0.0).ok_or_else(|| anyhow!("prop {}: scale = {}: a positive number", name.repr(), s.repr()))
        })
    };
    let mut r = match of {
        Card::Pmx(file) => {
            let origin = origin.unwrap_or("floor_center").into();
            return Ok(Asked::Pmx(pmx::Asked { name: name.into(), file, scale: scale()?, origin, extra, clock }));
        }
        Card::Gltf(file, own) => {
            let origin = origin.map(str::to_owned);
            return Ok(Asked::Gltf(gltf::Asked { name: name.into(), file, own, scale: scale()?, origin, extra, clock }));
        }
        Card::Packed(file, own) => return Ok(Asked::Packed(Packed { name: name.into(), file, own, extra, clock })),
        Card::Library(of) => of_library(ctx, false, name, &of, slots, palette),
        Card::File(of, own) => {
            let mut r = of_library(ctx, false, name, &of, slots, palette);
            r.base = Some(own);
            r
        }
    };
    r.extra = extra;
    r.seen = seen_with(ctx, spec);
    Ok(Asked::Library(r, own))
}

impl Asked {
    fn make(self, importer: &Importer) -> Result<Part> {
        match self {
            Asked::Library(r, _) => mk_props::make(&r),
            Asked::Pmx(p) => pmx::make(&p, importer),
            Asked::Gltf(p) => gltf::make(&p),
            Asked::Packed(p) => p.make(),
        }
    }
}

/// The project's `[[prop]]` `name` alone, as the bytes of a packed part, its card in it.
pub fn packed(ctx: &Ctx, name: &str) -> Result<Vec<u8>> {
    let mut all = ctx.entries("prop").zip(ctx.project.entries("prop"));
    let Some((spec, own)) = all.find(|(s, _)| s.get("name").is_some_and(|n| n == name)) else {
        let have: Vec<&str> = ctx.entries("prop").filter_map(|s| s.get("name")?.as_str()).collect();
        bail!("there is no [[prop]] {} (have {})", name.repr(), have.repr());
    };
    let importer = Importer::new(Some(ctx.project.root.clone()), false);
    let part = asked_prop(ctx, name, text(spec, "card", "prop")?, spec, own)?.make(&importer)?;
    mk_kit::pack::write(&part, clock_of(ctx), Some(&ctx.project.root)).map_err(|e| anyhow!("prop {}: {e:#}", name.repr()))
}

/// A part, or what its maker panicked with.
type Slot = Receiver<std::thread::Result<Result<Part>>>;
type Job = Box<dyn FnOnce() + Send>;

fn in_pool(job: Job) {
    rayon::spawn(job);
}

/// For what waits on another part of the same file (a model read once): a thread of the pool that waits inside its own
/// parallel work could take up the one that waits for it.
fn own_thread(job: Job) {
    std::thread::spawn(job);
}

/// The project's parts, by stage and name, as they get ready.
#[derive(Default)]
pub struct Parts {
    wait: Mutex<HashMap<(&'static str, String), Slot>>,
    /// What each part of the library was asked with: the other palette's is made from it.
    asked: HashMap<(&'static str, String), (Request, toml::Table)>,
}

impl Parts {
    /// Starts every part of the project: what is wrong with one is told when its stage asks for it.
    pub fn start(ctx: &Ctx) -> Parts {
        let mut parts = Parts::default();
        // the models first: the heaviest
        let importer = Arc::new(Importer::new(Some(ctx.project.root.clone()), false));
        for spec in ctx.entries("cast") {
            let asked = (|| anyhow::Ok((Member::from_table(&Value::Object(spec.clone()))?, model_of(ctx, spec)?.0)))();
            let (importer, colours) = (importer.clone(), ctx.palette.clone());
            let name = spec.get("name").and_then(Value::as_str).unwrap_or_default();
            parts.begin("cast", name, own_thread, move || {
                let (member, file) = asked?;
                importer.member(&member, &file, &colours)
            });
        }
        for (spec, own) in ctx.entries("set").zip(ctx.project.entries("set")) {
            let asked = (|| {
                let mut r = of_library(ctx, true, text(spec, "name", "set")?, text(spec, "kind", "set")?, own.clone(), ctx.palette.clone());
                if let Some(at) = spec.get("at") {
                    r.at = mk_ctx::prop::vec3(at)?.into();
                }
                r.yaw = spec.get("yaw").and_then(Value::as_f64).unwrap_or(0.0);
                anyhow::Ok(Asked::Library(r, toml::Table::new()))
            })();
            parts.thing("set", spec.get("name").and_then(Value::as_str).unwrap_or_default(), asked, &importer);
        }
        for (spec, own) in ctx.entries("prop").zip(ctx.project.entries("prop")) {
            let asked = (|| {
                let name = text(spec, "name", "prop")?;
                asked_prop(ctx, name, text(spec, "card", "prop")?, spec, own)
            })();
            parts.thing("prop", spec.get("name").and_then(Value::as_str).unwrap_or_default(), asked, &importer);
        }
        for (spec, own) in ctx.entries("scatter").zip(ctx.project.entries("scatter")) {
            for (name, card) in picks(spec).into_iter().flatten() {
                let asked = asked_prop(ctx, &name, &card, spec, own);
                parts.thing("prop", &name, asked, &importer);
            }
        }
        parts
    }

    fn thing(&mut self, stage: &'static str, name: &str, asked: Result<Asked>, importer: &Arc<Importer>) {
        if let Ok(Asked::Library(r, own)) = &asked {
            self.asked.entry((stage, name.into())).or_insert_with(|| (r.clone(), own.clone()));
        }
        let importer = importer.clone();
        let on = if matches!(asked, Ok(Asked::Pmx(_))) { own_thread } else { in_pool };
        self.begin(stage, name, on, move || asked?.make(&importer));
    }

    /// A name used twice keeps its first part: the stage refuses the second.
    fn begin(&self, stage: &'static str, name: &str, on: fn(Job), with: impl FnOnce() -> Result<Part> + Send + 'static) {
        self.wait.lock().expect("no maker panics here").entry((stage, name.into())).or_insert_with(|| {
            let (done, slot) = channel();
            on(Box::new(move || {
                // nobody listens when the build failed before
                let _ = done.send(catch_unwind(AssertUnwindSafe(with)));
            }));
            slot
        });
    }

    /// A merged part made again with another palette (a prop's own `slots` stay); None for a model or a part made
    /// elsewhere: no palette colours it.
    pub fn twin(&self, made: &Merged, other: &Palette) -> Result<Option<Part>> {
        let stage = if made.kind == "set" { "set" } else { "prop" };
        let Some((r, own)) = self.asked.get(&(stage, made.name.clone())) else { return Ok(None) };
        let mut r = r.clone();
        if r.set {
            r.palette = other.clone();
        } else {
            (r.palette, r.slots) = coloured(other, own);
        }
        mk_props::make(&r).map(Some)
    }

    /// A part made elsewhere, in the place of the one asked for (a recorded build's, to prove a stage without its makers).
    pub fn give(&self, stage: &'static str, name: &str, part: Part) {
        let (done, slot) = channel();
        done.send(Ok(Ok(part))).expect("the slot is here");
        self.wait.lock().expect("no maker panics here").insert((stage, name.into()), slot);
    }

    /// A part, waited for.
    pub fn take(&self, stage: &'static str, name: &str) -> Result<Part> {
        let slot = self.wait.lock().expect("no maker panics here").remove(&(stage, name.to_owned()));
        let slot = slot.ok_or_else(|| anyhow!("{stage} {}: no part of it was asked for", name.repr()))?;
        let made = slot.recv().map_err(|_| anyhow!("{stage} {}: its maker stopped", name.repr()))?;
        // a fault of the program, not of the project: it goes on as one
        made.unwrap_or_else(|p| resume_unwind(Box::new(format!("{stage} {}: {}", name.repr(), said(&*p)))))
    }
}
