//! text: type in the scene and on the picture (docs/design.md: Text). Every `[[text]]` becomes one object, or one a word for
//! `lyrics` and `calls`, one a letter for `blocks`, one ribbon for `ink`. A text object's own mesh is empty: what changes
//! over time is keyed on the values of its group's nodes, and its letters at any of those values are its
//! [`mk_build::typed::Word`], which the bake draws.

mod ink;
mod make;
pub(crate) mod mats;
pub(crate) mod place;
pub(crate) mod words;

pub(crate) use make::{add_material, add_record};

use anyhow::{Result, anyhow, bail};
use make::Text;
use mk_base::palette::Palette;
use mk_base::pyjson::{Repr, sorted};
use mk_base::text::outline::{at_axes, spelled};
use mk_base::text::screen;
use mk_build::blocktype::is_blocks;
use mk_build::typed::face::Face;
use mk_ctx::keys::{How, key_vec};
use mk_ctx::{Ctx, Report};
use mk_mat::type_mats::{self, Haze};
use mk_scene::{MaterialId, Object, Val};
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use toml::{Table, Value};

const FONT_FILES: [&str; 5] = ["ttf", "otf", "ttc", "pfb", "pfm"];

/// What the texts of a build share.
#[derive(Default)]
pub(crate) struct Desk {
    faces: HashMap<String, Arc<Face>>,
    /// The materials of moving words by look.
    looks: HashMap<String, MaterialId>,
    pub timelines: HashMap<PathBuf, Arc<Json>>,
    pub blocks: crate::blocktype::Shared,
}

/// The project's registered fonts: (slug, file).
fn registered(assets: &Path) -> Vec<(String, PathBuf)> {
    let list = mk_base::reads::read(assets.join("registry.json")).ok().and_then(|b| serde_json::from_slice::<Json>(&b).ok());
    let fonts = list.as_ref().and_then(Json::as_array).into_iter().flatten().filter(|e| e["kind"] == "font");
    fonts.filter_map(|e| Some((e["slug"].as_str()?.to_owned(), assets.join(e["path"].as_str()?)))).collect()
}

/// The file of a registered font or of a path, a variable font's axes behind it.
fn font_path(ctx: &Ctx, font: &str) -> Result<PathBuf> {
    let (font, axes) = spelled(font);
    let ends = Path::new(font).extension().and_then(|e| e.to_str()).map(str::to_lowercase);
    let path = if font.contains(['/', '\\', '~']) || ends.is_some_and(|e| FONT_FILES.contains(&e.as_str())) {
        ctx.path(font)
    } else {
        let fonts = registered(&ctx.assets);
        let found = fonts.iter().find(|f| f.0 == font).map(|f| f.1.clone());
        found.ok_or_else(|| {
            let have = sorted(fonts.iter().map(|f| f.0.as_str()));
            anyhow!("font {}: not a font file and not a font in the asset registry (have {have})", font.repr())
        })?
    };
    if !mk_base::reads::is_file(&path) {
        bail!("font {}: {} does not exist", font.repr(), path.display());
    }
    Ok(at_axes(path, axes))
}

impl Desk {
    /// The face an entry's `font` names.
    pub fn face(&mut self, ctx: &Ctx, font: Option<&Value>) -> Result<Arc<Face>> {
        let name = font.map_or_else(String::new, |f| f.as_str().map_or_else(|| f.repr(), String::from));
        if name.is_empty() {
            bail!("give `font`: a font of the asset registry or a font file (Blender's built-in font went with Blender)");
        }
        if let Some(f) = self.faces.get(&name) {
            return Ok(f.clone());
        }
        let (face, unknown) = Face::open(&font_path(ctx, &name)?, &name).map_err(|e| anyhow!("font {}: {e:#}", name.repr()))?;
        if let Some(e) = unknown {
            println!("WARNING font {name}: {e}; the characters it lacks are not checked");
        }
        Ok(self.faces.entry(name).or_insert(face).clone())
    }

    /// The material of moving words of one look: every word of it shares one.
    #[allow(clippy::too_many_arguments)]
    fn shared(&mut self, ctx: &mut Ctx, rgb: [f64; 3], glow: f64, lit: f64, alpha: f64, to: Option<[f64; 3]>, fog: Option<Haze>) -> Result<MaterialId> {
        let key = make::look(rgb, glow, lit, alpha, to, fog);
        if let Some(m) = self.looks.get(&key) {
            return Ok(*m);
        }
        let m = add_material(ctx, &type_mats::kinetic_material(self.looks.len(), rgb, glow, to, fog, lit, alpha).done())?;
        self.looks.insert(key, m);
        Ok(m)
    }
}

/// The hex of a slot, a hex, or a mix `slot:slot:share`.
pub(crate) fn hexof(palette: &Palette, colour: &str) -> Result<String> {
    mk_mat::nightkit::hexof(palette, colour)
}

/// A colour as linear light.
pub(crate) fn linear(palette: &Palette, colour: &str) -> Result<[f64; 3]> {
    mk_base::palette::linear(&hexof(palette, colour)?)
}

/// A key that is there and not `false`.
pub(crate) fn optional<'a>(t: &'a Table, key: &str) -> Option<&'a Value> {
    t.get(key).filter(|v| v.as_bool() != Some(false))
}

/// The range and the default Blender shows of a property made by giving it a value.
pub(crate) fn shown(v: &Val) -> (Option<[f64; 2]>, Val) {
    let float = [-f64::from(f32::MAX), f64::from(f32::MAX)];
    let whole = [f64::from(i32::MIN), f64::from(i32::MAX)];
    match v {
        Val::Int(_) => (Some(whole), 0i64.into()),
        Val::Num(_) => (Some(float), 0.0.into()),
        Val::List(l) if l.iter().all(|x| matches!(x, Val::Int(_))) => (Some(whole), 0i64.into()),
        Val::List(_) => (Some(float), 0.0.into()),
        Val::Bool(_) => (None, false.into()),
        _ => (None, "".into()),
    }
}

/// Gives an object a property of its own.
pub(crate) fn named(o: &mut Object, key: &str, v: impl Into<Val>) {
    let v = v.into();
    let (range, rest) = shown(&v);
    if let Some(r) = range {
        o.custom_ranges.insert(key.into(), r);
    }
    o.custom_defaults.0.set(key, rest);
    o.custom.0.set(key, v);
}

/// An error that names the text it is of.
pub(crate) fn of_text(name: &str, e: anyhow::Error) -> anyhow::Error {
    let said = e.to_string();
    if said.starts_with("text ") { e } else { anyhow!("text {}: {said}", name.repr()) }
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let project = ctx.project.clone();
    let mut specs = screen::resolve_entries(&project.entries("text").collect::<Vec<_>>())?;
    // type drawn by mk post is not built here
    specs.retain(|s| s.get("craft").is_none());
    let name_of = |s: &Table| s.get("name").map_or_else(|| "?".into(), |n| n.as_str().map_or_else(|| n.repr(), String::from));
    if let Some(s) = specs.iter().find(|s| s.contains_key("under")) {
        bail!(
            "text {}: under = true is for craft type (`craft = {{kind = ...}}`), which mk post draws; type built here is laid \
             over the frame effects",
            name_of(s).repr()
        );
    }
    let mut out = Report::new();
    if specs.is_empty() {
        return Ok(out);
    }
    let coll = ctx.sc.make_collection("Text", None)?;
    let mut desk = Desk::default();
    let outputs: Vec<String> = project.outputs.iter().map(|o| o.name.clone()).collect();
    let multi = outputs.len() > 1;
    for spec in &specs {
        if spec.contains_key("ink") {
            let report = ink::build(ctx, coll, spec)?;
            ctx.log(format_args!("ink {} {}", name_of(spec), report["strokes"]));
            out.insert(name_of(spec), report);
            continue;
        }
        let name = name_of(spec);
        if name.is_empty() || !spec.contains_key("name") {
            bail!("[[text]] needs a name");
        }
        for (output, spec) in screen::per_output(spec, &outputs).map_err(|e| of_text(&name, e))? {
            let suffix = output.as_ref().filter(|_| multi).map_or(String::new(), |o| format!("@{o}"));
            let output = output.as_deref();
            let whole = format!("{name}{suffix}");
            if is_blocks(&spec) {
                let report = crate::blocktype::build(ctx, &mut desk, coll, &name, &spec, output, multi)?;
                out.insert(whole, report);
                continue;
            }
            let words = ["lyrics", "calls"].into_iter().find(|k| spec.contains_key(*k));
            let Some(kind) = words else {
                let text = Text { name: whole.clone(), entry: &spec, word: None, sung: false, output, multi };
                let report = make::make(ctx, &mut desk, coll, &text)?;
                ctx.log(format_args!("text {whole} {}", report["on"].as_str().unwrap_or("")));
                out.insert(whole, report);
                continue;
            };
            let (words, report) = words::expand(ctx, &mut desk, &name, &spec, output, multi).map_err(|e| of_text(&name, e))?;
            out.insert(whole.clone(), json!({kind: report}));
            for w in &words {
                let text = Text { name: format!("{}{suffix}", w.name), entry: &w.entry, word: Some(w), sung: kind == "lyrics", output, multi };
                let report = make::make(ctx, &mut desk, coll, &text)?;
                if let Some(path) = &w.path {
                    // a bullet: the panel flies past its mark
                    let ob = *ctx.texts.get(&text.name).expect("the text just made");
                    if ctx.sc.parent(ob).is_some() {
                        bail!("text {}: a flying word has no mount", text.name.repr());
                    }
                    let frames = path.map(|k| ctx.frame(k.0));
                    key_vec(&mut ctx.sc, ob, "location", &frames, &path.map(|k| k.1), How::LINEAR)?;
                }
                out.insert(text.name, report);
            }
            ctx.log(format_args!("text {whole} {} object(s)", words.len()));
        }
    }
    ctx.sc.update()?;
    Ok(out)
}
