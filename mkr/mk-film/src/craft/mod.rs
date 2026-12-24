//! Craft type (docs/design.md: Text, Craft type): the lines of lyrics made by hand and laid on the picture, planned for
//! mkr-post (its `fx/craft`), as crafttype's `Crafts` and crafttype plan them. A `[[text]]` with `craft`
//! is one; nothing of it is in the scene.

pub mod plan;
pub mod spec;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use mk_base::palette::Palette;
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr, sorted};
use mk_base::text::screen;
use mkr_post::fx::craft::Laid;
use mkr_post::fx::craft::unit::{Setting, Unit as Art};
use mkr_post::fx::figure::Shadow;
use serde_json::Value as Json;
use toml::{Table, Value};

use plan::{CAP, Plan, Under};

/// The names of the `[[fx]]`, each with its place in the chain.
pub type Names<'a> = [(&'a str, usize)];

/// What an entry's units are drawn as, and where in the chain of the frame effects they are laid.
struct Entry {
    plan: Plan,
    slot: Slot,
    arts: Vec<Arc<Art>>,
}

/// Where type is laid: with the screen type over the effects, before all of them, or just before the one at a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    First,
    Before(usize),
    Over,
}

/// The craft type of one output.
pub struct Crafts {
    entries: Vec<Entry>,
    size: [f64; 2],
    px: f64,
    fps: f64,
    frame0: i64,
}

/// The craft entries (`extends` resolved, the `abstract` ones left out), as each output sees them.
#[allow(clippy::type_complexity)]
fn entries(proj: &Project) -> Result<Vec<(String, Vec<(Option<String>, Table)>)>> {
    let mut outputs: Vec<String> = proj.outputs.iter().map(|o| o.name.clone()).collect();
    outputs.dedup();
    let texts: Vec<&Table> = proj.entries("text").collect();
    if !texts.iter().any(|t| t.contains_key("craft")) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for e in screen::resolve_entries(&texts)?.into_iter().filter(|e| e.contains_key("craft")) {
        let name = e.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).context("a craft [[text]] needs a `name`")?.to_owned();
        if matches!(e.get("screen"), None | Some(Value::Boolean(false))) {
            bail!("text {}: craft type is laid on the picture: give it `screen` (true or a band)", name.repr());
        }
        let each = screen::per_output(&e, &outputs).map_err(|err| anyhow!("text {}: {err}", name.repr()))?;
        out.push((name, each));
    }
    Ok(out)
}

impl Entry {
    fn planned(name: &str, spec: &Table, proj: &Project, pal: &Palette, size: [u32; 2], read: &mut HashMap<String, Json>, names: &Names) -> Result<(Plan, Slot, String)> {
        let what = format!("text {}", name.repr());
        let timeline = spec.get("lyrics").and_then(|l| l.get("timeline")).and_then(Value::as_str).filter(|t| !t.is_empty());
        let Some(timeline) = timeline else { bail!("{what}: lyrics.timeline is required") };
        if !read.contains_key(timeline) {
            read.insert(timeline.to_owned(), pyjson::read(&proj.path(timeline))?);
        }
        let plan = Plan::new(spec, &read[timeline], pal, proj.fps, size)?;
        let Some(font) = plan.font.clone() else {
            bail!("{what}: craft type needs a `font` (a font slug of the asset registry or a file)");
        };
        let slot = match &plan.under {
            Under::No => Slot::Over,
            Under::All => Slot::First,
            Under::Fx(name) => match names.iter().find(|n| n.0 == name) {
                Some((_, at)) => Slot::Before(*at),
                None => bail!("{what}: under = {}: no [[fx]] has that name (named: {})", name.repr(), sorted(names.iter().map(|n| n.0))),
            },
        };
        Ok((plan, slot, font))
    }
}

/// Every craft entry of the project checked as each of its outputs shows it: what is wrong is said before anything is
/// drawn.
pub fn check(proj: &Project, pal: &Palette, names: &Names) -> Result<()> {
    let mut read = HashMap::new();
    for (name, each) in entries(proj)? {
        for (output, spec) in each {
            let size = output.and_then(|o| proj.outputs.iter().find(|p| p.name == o)).map_or([1, 1], |o| o.size);
            Entry::planned(&name, &spec, proj, pal, size, &mut read, names)?;
        }
    }
    Ok(())
}

/// How unit `k` is set in the font `file`; a colour a unit, taken in turn.
fn setting<'a>(plan: &'a Plan, k: usize, file: &'a str) -> Setting<'a> {
    let u = &plan.units[k];
    Setting {
        craft: plan.craft.crafts[k % plan.craft.crafts.len()].clone(),
        font: file,
        words: u.words.iter().map(|w| w.text.as_str()).collect(),
        rows: u.rows,
        tracking: plan.craft.tracking,
        seed: u.seed as u64,
    }
}

/// The names of the project's `[[fx]]`, by their places in the chain.
pub fn names(proj: &Project) -> Result<Vec<(&str, usize)>> {
    let mut out: Vec<(&str, usize)> = Vec::new();
    for (at, fx) in proj.entries("fx").enumerate() {
        let Some(name) = fx.get("name").and_then(Value::as_str) else { continue };
        if out.iter().any(|n| n.0 == name) {
            bail!("[[fx]] name {} is given twice", name.repr());
        }
        out.push((name, at));
    }
    Ok(out)
}

impl Crafts {
    /// The craft type of `output` at `size` px: its units measured and laid out. `font` finds the file of a font's name.
    pub fn new(proj: &Project, pal: &Palette, output: &str, size: [u32; 2], names: &Names, font: impl Fn(&str) -> Result<PathBuf>) -> Result<Crafts> {
        let px = f64::from(size[0].min(size[1])) / 1080.0;
        let tall = f64::from(size[1]);
        let mut read = HashMap::new();
        let mut out = Vec::new();
        for (name, each) in entries(proj)? {
            let Some((_, spec)) = each.iter().find(|(o, _)| o.as_deref().is_none_or(|o| o == output)) else { continue };
            let (mut plan, slot, slug) = Entry::planned(&name, spec, proj, pal, size, &mut read, names)?;
            let file = font(&slug)?.to_string_lossy().into_owned();
            let near = plan.size.unwrap_or(CAP) * tall;
            let n = plan.units.len();
            let sizes: Vec<[f64; 2]> = (0..n).map(|k| Art::small(&setting(&plan, k, &file), near, px)?.measured()).collect::<Result<_>>()?;
            plan.layout(&sizes);
            let art = |k: usize| Art::new(&setting(&plan, k, &file), plan.cap * plan.units[k].scale * tall, px).map(Arc::new);
            let arts = (0..n).map(art).collect::<Result<_>>()?;
            out.push(Entry { plan, slot, arts });
        }
        Ok(Crafts { entries: out, size: size.map(f64::from), px, fps: proj.fps, frame0: proj.frame0 })
    }

    /// Each entry's plan, laid out, and where its type is laid.
    pub fn plans(&self) -> impl Iterator<Item = (Slot, &Plan)> {
        self.entries.iter().map(|e| (e.slot, &e.plan))
    }

    /// The units on `frame` by where they are laid, in the order of the chain; of the entries and their units in each.
    pub fn groups(&self, frame: i64) -> Vec<(Slot, Vec<Laid>)> {
        let mut out: Vec<(Slot, Vec<Laid>)> = Vec::new();
        for e in &self.entries {
            for (u, art) in e.plan.units.iter().zip(&e.arts) {
                let Some(s) = u.state(&e.plan.craft, frame - self.frame0, self.fps).filter(|s| s.alpha > 0.0) else { continue };
                // off the paper its shadow is farther out and softer
                let shadow = e.plan.craft.shadow.map(|d| Shadow {
                    color: d.color,
                    offset: d.offset.map(|v| v * self.size[1] * (1.0 + 2.5 * s.lift)),
                    blur: d.blur * self.px * (1.0 + 1.5 * s.lift),
                    alpha: d.alpha * (1.0 - 0.35 * s.lift),
                });
                let laid = Laid { unit: art.clone(), m: s.matrix(self.size), alpha: s.alpha, shadow, reveal: s.reveal, peel: s.peel, wipe: s.wipe };
                match out.iter_mut().find(|g| g.0 == e.slot) {
                    Some(g) => g.1.push(laid),
                    None => out.push((e.slot, vec![laid])),
                }
            }
        }
        out.sort_by_key(|g| g.0);
        out
    }

    /// Whether any is laid on `frame`.
    pub fn active(&self, frame: i64) -> bool {
        let f = frame - self.frame0;
        self.entries.iter().any(|e| e.plan.units.iter().any(|u| u.on_screen(f)))
    }
}
