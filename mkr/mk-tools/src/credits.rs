//! What a project has to credit, and the text that does (`mk assets credits`, `mk export web`).

use std::path::Path;

use anyhow::Result;
use mk_base::config;
use mk_base::project::Project;
use serde_json::Value as Json;
use toml::{Table, Value};

use crate::assets::{Entry, KINDS, Registry, unreviewed, word};
use crate::common::{ending, glob, tables, text};

const VIDEO: [&str; 11] = ["mp4", "mov", "m4v", "mkv", "webm", "avi", "mpg", "mpeg", "mts", "m2ts", "ogv"];
const PHOTO: [&str; 6] = ["jpg", "jpeg", "png", "webp", "exr", "hdr"];
const SPRITE: [&str; 6] = ["png", "webp", "tif", "tiff", "jpg", "jpeg"];
/// The kinds of frame effect that show a video, their `clip`.
const CLIPS: [&str; 6] = ["footage", "clip", "cutout", "key", "inset", "sheet"];
const SKY: &str = "sky";

/// Whether a reference names a file (a folder in it, `~`, or one of these endings) rather than a slug of the registry.
fn is_file(said: &str, endings: &[&str]) -> bool {
    said.contains(['/', '\\', '~']) || endings.contains(&ending(Path::new(said)).as_str())
}

fn once<T: PartialEq>(out: &mut Vec<T>, x: T) {
    if !out.contains(&x) {
        out.push(x);
    }
}

fn said(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str).filter(|s| !s.trim().is_empty())
}

/// An entry's own tables for each output.
fn aspects(e: &Table) -> impl Iterator<Item = &Table> {
    e.get("aspect").and_then(Value::as_table).into_iter().flat_map(Table::values).filter_map(Value::as_table)
}

fn list<'a>(e: &'a Table, key: &str) -> impl Iterator<Item = &'a Table> {
    e.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_table)
}

/// The videos a project's frames show, each once: the clips of its `[[fx]]` entries that show one (their `aspect` tables'
/// too; a sky's every clip), then those of its `[[insert]]` splits.
pub fn footage_clips(data: &Table) -> Vec<&str> {
    let mut out = Vec::new();
    for spec in tables(data, "fx") {
        let kind = spec.get("kind").and_then(Value::as_str).unwrap_or_default();
        if kind == SKY {
            for s in std::iter::once(spec).chain(aspects(spec)).flat_map(|e| list(e, "clips")) {
                let clips = std::iter::once(s).chain(list(s, "layers")).filter_map(|x| said(x.get("clip")));
                clips.for_each(|c| once(&mut out, c));
            }
        }
        if CLIPS.contains(&kind) {
            let clips = std::iter::once(spec).chain(aspects(spec)).filter_map(|e| said(e.get("clip")));
            clips.for_each(|c| once(&mut out, c));
        }
    }
    for spec in tables(data, "insert") {
        let clip = spec.get("clip");
        if let Some(c) = said(clip.and_then(Value::as_table).map_or(clip, |t| t.get("src"))) {
            once(&mut out, c);
        }
    }
    out
}

/// The photos a project's `[[set]] photo_world` entries are made of, each once.
pub fn world_images(data: &Table) -> Vec<&str> {
    let mut out = Vec::new();
    let worlds = tables(data, "set").filter(|s| s.get("kind").and_then(Value::as_str) == Some("photo_world"));
    worlds.filter_map(|s| said(s.get("image"))).for_each(|i| once(&mut out, i));
    out
}

/// A picture as an entry names it: a file, a glob or a slug, or every picture with these tags.
#[derive(PartialEq)]
enum Ref {
    Named(String),
    Tagged(Vec<String>),
}

fn add_refs(out: &mut Vec<Ref>, v: Option<&Value>) {
    let one = match v {
        Some(Value::Array(a)) => a.as_slice(),
        Some(v) => std::slice::from_ref(v),
        None => &[],
    };
    for r in one {
        match r {
            Value::String(s) if !s.trim().is_empty() => once(out, Ref::Named(s.trim().to_owned())),
            Value::Table(t) => match t.get("tag") {
                Some(Value::String(s)) => once(out, Ref::Tagged(vec![s.clone()])),
                Some(Value::Array(a)) => {
                    once(out, Ref::Tagged(a.iter().filter_map(Value::as_str).map(str::to_owned).collect()));
                }
                _ => {}
            },
            _ => {}
        }
    }
}

/// The sprites of a project: every `sprites` value at any depth of its `[[fx]]` and `[[insert]]` entries.
fn sprite_refs(data: &Table) -> Vec<Ref> {
    fn walk(v: &Value, out: &mut Vec<Ref>) {
        match v {
            Value::Table(t) => {
                for (k, x) in t {
                    if k == "sprites" { add_refs(out, Some(x)) } else { walk(x, out) }
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    ["fx", "insert"].iter().filter_map(|k| data.get(*k)).for_each(|v| walk(v, &mut out));
    out
}

/// The photographs of a project's prints: every `photos` and `base` photo of its `[[fx]] kind = "prints"` entries.
fn photo_refs(data: &Table) -> Vec<Ref> {
    let mut out = Vec::new();
    for e in tables(data, "fx").filter(|e| e.get("kind").and_then(Value::as_str) == Some("prints")) {
        for e in std::iter::once(e).chain(aspects(e)) {
            add_refs(&mut out, e.get("photos"));
            add_refs(&mut out, e.get("base").and_then(Value::as_table).and_then(|b| b.get("photo")));
        }
    }
    out
}

/// The registry's entries behind those pictures; what finds nothing is left to `mk post` and `mk look` to report.
fn slugs_of(refs: &[Ref], root: &Path, reg: &Registry) -> Vec<String> {
    let picture = |p: &str| SPRITE.contains(&ending(Path::new(p)).as_str());
    let there = |e: &&Entry| word(e, "path").is_some_and(|p| picture(p) && reg.root.join(config::expand(p)).is_file());
    // a picture two references find belongs to the first of them
    let mut found: Vec<(String, Option<String>)> = Vec::new();
    let mut add = |p: &Path, e: Option<&Entry>| {
        let p = text(&config::resolve(p));
        if !found.iter().any(|f| f.0 == p) {
            found.push((p, e.and_then(|e| word(e, "slug")).map(str::to_owned)));
        }
    };
    let entry_path = |e: &Entry| reg.root.join(config::expand(word(e, "path").unwrap_or_default()));
    for r in refs {
        match r {
            Ref::Tagged(tags) => {
                let tagged = |e: &&Entry| {
                    let has = e.get("tags").and_then(Json::as_array);
                    tags.iter().all(|t| has.is_some_and(|h| h.iter().any(|x| x == t)))
                };
                let mut hits: Vec<&Entry> = reg.entries.iter().filter(tagged).filter(there).collect();
                hits.sort_by_key(|e| word(e, "slug"));
                hits.into_iter().for_each(|e| add(&entry_path(e), Some(e)));
            }
            Ref::Named(s) if s.contains(['*', '?', '[']) => {
                let files = glob(&config::under(root, s)).into_iter().filter(|f| picture(&text(f)) && f.is_file());
                files.for_each(|f| add(&f, reg.find_path(&f)));
            }
            Ref::Named(s) if is_file(s, &SPRITE) => {
                let p = config::under(root, s);
                if p.is_file() {
                    add(&p, reg.find_path(&p));
                }
            }
            Ref::Named(s) => {
                if let Some(e) = reg.entries.iter().find(|e| word(e, "slug") == Some(s)).filter(there) {
                    add(&entry_path(e), Some(e));
                }
            }
        }
    }
    let mut out = Vec::new();
    found.into_iter().filter_map(|f| f.1).for_each(|s| once(&mut out, s));
    out
}

/// The assets a project credits (its cast's, the videos its frame effects and split inserts show, the photos its photo
/// worlds are made of, the sprites its mandalas show, the photographs its prints show, then its `[credits]` assets, each
/// once) and its own `[credits]` lines. A clip, a photo, a sprite or a photograph given as a file (or a glob) counts when the
/// registry has an entry with its path; credit any other in `[credits]` lines.
pub fn project_credits(proj: &Project, reg: &Registry) -> (Vec<String>, Vec<String>) {
    let mut slugs: Vec<String> = Vec::new();
    proj.entries("cast").filter_map(|c| said(c.get("asset"))).for_each(|s| once(&mut slugs, s.to_owned()));
    let clips = footage_clips(&proj.data).into_iter().map(|c| (c, is_file(c, &VIDEO)));
    for (r, file) in clips.chain(world_images(&proj.data).into_iter().map(|i| (i, is_file(i, &PHOTO)))) {
        let slug = if file { reg.find_path(&proj.path(r)).and_then(|e| word(e, "slug")) } else { Some(r) };
        if let Some(s) = slug {
            once(&mut slugs, s.to_owned());
        }
    }
    for refs in [sprite_refs(&proj.data), photo_refs(&proj.data)] {
        slugs_of(&refs, &proj.root, reg).into_iter().for_each(|s| once(&mut slugs, s));
    }
    let own = |key: &str| {
        let v = proj.data.get("credits").and_then(|c| c.get(key)).and_then(Value::as_array);
        v.into_iter().flatten().map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
    };
    own("assets").for_each(|s| once(&mut slugs, s));
    (slugs, own("lines").collect())
}

/// Markdown credits for the given assets, grouped by kind, a line two assets share (a font family's weights) once; and what
/// is still unreviewed.
fn grouped(reg: &Registry, slugs: &[String]) -> Result<(String, Vec<String>)> {
    const TITLES: [&str; 9] =
        ["Models", "Motions", "Props", "Vehicles", "Music", "References", "Textures", "Fonts", "Other"];
    let mut groups: [Vec<String>; 9] = Default::default();
    let mut problems = Vec::new();
    for s in slugs {
        let e = reg.get(s)?;
        let named = || ["name", "author"].iter().filter_map(|k| word(e, k)).collect::<Vec<_>>().join(" / ");
        let mut line = word(e, "credit").map_or_else(named, str::to_owned);
        if let Some(url) = word(e, "source_url") {
            line += &format!(" <{url}>");
        }
        if let Some(k) = KINDS.iter().position(|k| word(e, "kind") == Some(k)) {
            once(&mut groups[k], line);
        }
        if unreviewed(e) {
            problems.push(format!("{s}: license not reviewed"));
        }
        if word(e, "credit").is_none() && word(e, "author").is_none() {
            problems.push(format!("{s}: no author or credit line"));
        }
    }
    let mut out = String::from("# Credits\n");
    for (title, lines) in TITLES.iter().zip(&groups).filter(|(_, l)| !l.is_empty()) {
        out += &format!("\n## {title}\n\n");
        lines.iter().for_each(|l| out += &format!("- {l}\n"));
    }
    Ok((out, problems))
}

/// `CREDITS.md` for those assets and lines, and the registry's problems with them.
pub fn credits_text(reg: &Registry, slugs: &[String], lines: &[String]) -> Result<(String, Vec<String>)> {
    let (said, problems) = grouped(reg, slugs)?;
    Ok((format!("{}\n{}", said.trim_end_matches('\n'), extra_credits(lines)), problems))
}

/// Markdown for the project's own credit lines (the song, a print made for the project, the palette, tools). A line starting
/// with `#` is a heading and passes through; the rest are bullets, under `## Also` until a heading says otherwise.
fn extra_credits(lines: &[String]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let (mut out, mut heading) = (Vec::new(), false);
    for l in lines.iter().map(|l| l.trim()).filter(|l| !l.is_empty()) {
        if l.starts_with('#') {
            out.extend([String::new(), format!("## {}", l.trim_start_matches('#').trim()), String::new()]);
            heading = true;
            continue;
        }
        if !heading {
            out.extend([String::new(), "## Also".to_owned(), String::new()]);
            heading = true;
        }
        out.push(format!("- {l}"));
    }
    out.join("\n") + "\n"
}
