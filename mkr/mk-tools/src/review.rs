//! Review files: decisions put to a person with pictures, choices and 3D models, answered on the review page mk serves
//! (beside the agent in Tern, in any browser elsewhere) or anywhere that edits the answers file. And `mk review`.
//!
//! An agent writes NAME.review.toml beside its pictures and opens it (`mk review open`, with `--wait` to get the answers back
//! when they are sent): the page shows each question with its pictures, a choice, a notes field and models to turn in its 3D
//! viewer, and the person draws on the pictures. Send writes the answers and the message the agent reads; `mk review answers`
//! reads them back, with what was drawn over the pictures (in millimetres on the model when the picture is a lab sheet).
//!
//! NAME.review.toml
//!
//! - `[review]`: title (required), text (Markdown), preselect (true: a question nobody has answered yet starts on its
//!   recommended option, so Send alone takes the agent's picks).
//! - `[[question]]`: id (required: letters, digits, _ and -), ask (required), text, images, models, music, recommended (an
//!   option id), tag (a short label shown by the question, e.g. "my idea").
//! - `[[question.option]]`: id (required, unique in its question), label (required), text, images, models.
//! - images: paths relative to the review file (PNG, JPEG, WebP, GIF; others are shown as PNG previews). A lab sheet
//!   (`mk model lab`: its .json beside it) is measured: lines drawn over it come back in mm.
//! - models: `{label, file}`: a binary glTF (.glb or .vrm) as it is or a .pmx, posed by `mk model glb`; or `{label, spec, parts, set}`: a spec (model.toml, base:NAME). pose (default
//!   tpose), morph (a list of NAME or NAME=WEIGHT) and region (default body; head, hand, foot, arm, leg with side L or R:
//!   only that part, framed up close) apply to .pmx and spec models.
//! - music: a project folder (or its mk.toml), or `{project, from, to}`: the project's music timeline under the question
//!   (`from` and `to` in clip seconds show that span).
//!
//! NAME.answers.json is the page's record: answers `{question: {choice, notes}}`, sent (when Send was pressed), message (what
//! the agent reads). NAME.marks.json is what was drawn over the pictures, in each picture's own pixels: lines and arrows
//! `{from, to}`, boxes and ellipses `{box: x, y, w, h}`, strokes `{points}`, notes `{box, text}`, each with its colour.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use clap::Subcommand;
use glam::DVec2;
use mk_base::config::{expand, resolve};
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr};
use mk_base::text::draw::Type;
use serde_json::{Map, Value, json};

use crate::common::{
    CHECK_FAILED, Failed, KEPT, emit, ending, items, make_dir, name, now, number, read_json, round, text, truthy, usage, write,
};
use crate::draw::{self, Picture};
use crate::lab;
use crate::site::show;

pub const SUFFIX: &str = ".review.toml";
/// Characters in a question's tag.
const TAG_MAX: usize = 24;
/// What a browser draws ...
const SHOWN: [&str; 5] = ["png", "jpg", "jpeg", "webp", "gif"];
/// ... at most this many pixels a side.
const MAX_SIDE: u32 = 4096;
const PREVIEW_SIDE: u32 = 2048;
/// Binary glTF (a VRM is one): the page shows it as it is.
pub const MODEL_FILES: [&str; 2] = [".glb", ".vrm"];

/// The review's name: its file's without `.review.toml`.
fn stem(path: &Path) -> String {
    let n = name(path);
    n.strip_suffix(SUFFIX).map_or_else(|| crate::common::stem(path), str::to_owned)
}

fn answers_path(path: &Path) -> PathBuf {
    path.with_file_name(stem(path) + ".answers.json")
}

fn marks_path(path: &Path) -> PathBuf {
    path.with_file_name(stem(path) + ".marks.json")
}

/// A folder of the review's own beside it: `.<name>.<what>`.
fn beside(path: &Path, what: &str) -> PathBuf {
    path.with_file_name(format!(".{}.{what}", stem(path)))
}

/// Letters, digits, _ and -, at most 32, starting with a letter or digit.
fn is_id(s: &str) -> bool {
    let ok = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    (1..=32).contains(&s.len()) && s.bytes().all(ok) && s.as_bytes()[0].is_ascii_alphanumeric()
}

/// A value of the file as text, a missing one empty.
fn said(v: Option<&toml::Value>) -> String {
    v.map_or_else(String::new, |v| v.as_str().map_or_else(|| v.repr(), str::to_owned))
}

fn list<'a>(t: &'a toml::Table, key: &str) -> &'a [toml::Value] {
    t.get(key).and_then(toml::Value::as_array).map_or(&[], Vec::as_slice)
}

/// Whether two sizes fit a browser; a picture that does not is shown as a smaller PNG.
fn preview(p: &Path, [w, h]: [u32; 2], previews: &Path) -> Result<PathBuf> {
    if SHOWN.contains(&ending(p).as_str()) && w.max(h) <= MAX_SIDE {
        return Ok(p.to_owned());
    }
    let out = previews.join(crate::common::stem(p) + ".png");
    let changed = |p: &Path| p.metadata().and_then(|m| m.modified()).ok();
    if changed(&out) > changed(p) {
        return Ok(out);
    }
    make_dir(previews)?;
    let mut im = draw::open(p)?;
    if w.max(h) > PREVIEW_SIDE {
        let [w, h] = draw::scaled([w, h], PREVIEW_SIDE as f64 / w.max(h) as f64);
        im = im.resize_exact(w, h, image::imageops::FilterType::CatmullRom);
    }
    im.save(&out)?;
    Ok(out)
}

fn size_of(p: &Path) -> Result<[u32; 2]> {
    let [w, h] = mk_base::picture::head(p)?.size;
    Ok([w, h])
}

/// The folder a review's files are named from, where its previews go, and what is wrong with it so far.
struct Reader<'a> {
    base: &'a Path,
    previews: PathBuf,
    problems: Vec<String>,
}

impl Reader<'_> {
    fn image(&mut self, rel: &toml::Value, at: &str) -> Option<Value> {
        let rel = said(Some(rel));
        let p = resolve(mk_base::config::under(self.base, &rel));
        if !p.is_file() {
            self.problems.push(format!("{at}: no image {rel}"));
            return None;
        }
        match size_of(&p).and_then(|s| Ok((s, preview(&p, s, &self.previews)?))) {
            Ok(([w, h], shown)) => Some(json!({"path": p, "name": name(&p), "w": w, "h": h, "show": shown,
                                                "sheet": p.with_extension("json").is_file()})),
            Err(e) => {
                self.problems.push(format!("{at}: {rel} is not an image ({e:#})"));
                None
            }
        }
    }

    fn model(&mut self, m: &toml::Value, at: &str) -> Option<Value> {
        let table = m.as_table().filter(|m| m.get("label").is_some_and(mk_base::table::truthy));
        let Some(m) = table.filter(|m| m.contains_key("file") != m.contains_key("spec")) else {
            self.problems.push(format!("{at}: a model is {{label, file}} or {{label, spec, ...}}"));
            return None;
        };
        let word = |k: &str, default: &str| m.get(k).map_or_else(|| default.to_owned(), |v| said(Some(v)));
        let (pose, region, side) = (word("pose", "tpose"), word("region", "body"), word("side", "L"));
        let (poses, regions) = (lab::POSES, lab::REGIONS);
        if !poses.contains(&pose.as_str()) || !regions.contains(&region.as_str()) || !["L", "R"].contains(&side.as_str()) {
            self.problems.push(format!(
                "{at}: pose {}, region {}, side {}: poses {}; regions {}; sides L, R",
                pose.repr(),
                region.repr(),
                side.repr(),
                poses.join(", "),
                regions.join(", ")
            ));
            return None;
        }
        let label = word("label", "");
        let (src, mut extra) = if let Some(f) = m.get("file") {
            let p = resolve(mk_base::config::under(self.base, said(Some(f))));
            if !p.is_file() {
                self.problems.push(format!("{at}: no model file {}", said(Some(f))));
                return None;
            }
            let end = format!(".{}", ending(&p));
            if MODEL_FILES.contains(&end.as_str()) {
                return Some(json!({"label": label, "open": p}));
            }
            if end != ".pmx" {
                self.problems.push(format!("{at}: {}: a review shows .pmx, .glb and .vrm: export this one as .glb", name(&p)));
                return None;
            }
            (text(&p), Vec::new())
        } else {
            let spec = word("spec", "");
            let src = if spec.starts_with("base:") {
                spec.clone()
            } else {
                text(&resolve(mk_base::config::under(self.base, &spec)))
            };
            if !spec.starts_with("base:") && !Path::new(&src).is_file() {
                self.problems.push(format!("{at}: no spec {spec}"));
                return None;
            }
            let mut extra = Vec::new();
            if let Some(p) = m.get("parts").filter(|p| mk_base::table::truthy(p)) {
                let all = p.as_array().map(|a| a.iter().map(|x| said(Some(x))).collect::<Vec<_>>().join(","));
                extra.extend(["--parts".to_owned(), all.unwrap_or_else(|| said(Some(p)))]);
            }
            list(m, "set").iter().for_each(|kv| extra.extend(["--set".to_owned(), said(Some(kv))]));
            (src, extra)
        };
        let mut argv: Vec<String> =
            ["model", "glb", &src, "--pose", &pose, "--region", &region, "--side", &side].map(str::to_owned).into();
        argv.append(&mut extra);
        list(m, "morph").iter().for_each(|mo| argv.extend(["--morph".to_owned(), said(Some(mo))]));
        Some(json!({"label": label, "glb": argv}))
    }

    /// A question's music, checked: the project's folder, and the span shown when one is given.
    fn music(&mut self, m: &toml::Value, at: &str) -> Option<Value> {
        let none = toml::Table::new();
        let spec = m.as_table().unwrap_or(&none);
        let project = m.as_str().or_else(|| spec.get("project").and_then(toml::Value::as_str));
        let known = spec.keys().all(|k| ["project", "from", "to"].contains(&k.as_str()));
        let Some(project) = project.filter(|_| known) else {
            self.problems.push(format!("{at}: music is a project folder or {{project, from, to}}"));
            return None;
        };
        let mut root = resolve(mk_base::config::under(self.base, project));
        if name(&root) == "mk.toml" {
            root.pop();
        }
        if !root.join("mk.toml").is_file() {
            self.problems.push(format!("{at}: music: no mk.toml in {project}"));
            return None;
        }
        let mut out = json!({"project": root});
        let mut span = [None; 2];
        for (k, to) in ["from", "to"].into_iter().zip(&mut span) {
            if spec.contains_key(k) {
                *to = number(spec.get(k));
                let Some(v) = *to else {
                    self.problems.push(format!("{at}: music `{k}` is clip seconds"));
                    return None;
                };
                out[k] = json!(v);
            }
        }
        if span[0].is_some_and(|a| a < 0.0 || span[1].is_some_and(|b| b <= a)) {
            self.problems.push(format!("{at}: music `from` and `to` must be a span of the clip (0 <= from < to)"));
            return None;
        }
        Some(out)
    }

    fn shown(&mut self, t: &toml::Table, at: &str) -> [Value; 2] {
        let images: Vec<Value> = list(t, "images").iter().filter_map(|i| self.image(i, at)).collect();
        let models: Vec<Value> = list(t, "models").iter().filter_map(|m| self.model(m, at)).collect();
        [images.into(), models.into()]
    }
}

/// The review at `path`, checked and with every path absolute: what the page shows. An error names every problem, one a line.
pub fn load(path: &Path) -> Result<Value> {
    let path = resolve(path);
    if !path.is_file() {
        bail!("{} does not exist", path.display());
    }
    let file = std::fs::read(&path)?;
    let doc = String::from_utf8(file).map_err(|e| anyhow!("{}: {e}", name(&path)))?;
    let doc = mk_base::tomllib::loads(&doc).map_err(|e| anyhow!("{}: {e}", name(&path)))?;
    let base = path.parent().unwrap_or(&path);
    let mut r = Reader { base, previews: beside(&path, "previews"), problems: Vec::new() };
    let none = toml::Table::new();
    let head = doc.get("review").and_then(toml::Value::as_table).unwrap_or(&none);
    if !head.get("title").is_some_and(mk_base::table::truthy) {
        r.problems.push("[review] needs a title".to_owned());
    }
    if head.get("preselect").is_some_and(|p| !p.is_bool()) {
        r.problems.push("[review] preselect is true or false".to_owned());
    }
    let mut unknown: Vec<&str> = doc.keys().map(String::as_str).filter(|k| !["review", "question"].contains(k)).collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        r.problems.push(format!("unknown tables: {} (a review has [review] and [[question]])", unknown.join(", ")));
    }
    let (mut questions, mut seen): (Vec<Value>, Vec<String>) = (Vec::new(), Vec::new());
    for (qi, q) in list(&doc, "question").iter().filter_map(toml::Value::as_table).enumerate() {
        let at = format!("question {}", qi + 1);
        let id = said(q.get("id"));
        if !is_id(&id) {
            r.problems
                .push(format!("{at}: id {}: letters, digits, _ and -, starting with a letter or digit", id.repr()));
        } else if seen.contains(&id) {
            r.problems.push(format!("{at}: id {} is used twice", id.repr()));
        }
        seen.push(id.clone());
        if !q.get("ask").is_some_and(mk_base::table::truthy) {
            r.problems.push(format!("{at}: needs `ask`, the question itself"));
        }
        let (mut options, mut known): (Vec<Value>, Vec<String>) = (Vec::new(), Vec::new());
        for (oi, o) in list(q, "option").iter().filter_map(toml::Value::as_table).enumerate() {
            let at = format!("{at} ({id}), option {}", oi + 1);
            let oid = said(o.get("id"));
            if !is_id(&oid) || known.contains(&oid) {
                r.problems.push(format!("{at}: id {}: letters, digits, _ and -, unique in its question", oid.repr()));
            }
            if !o.get("label").is_some_and(mk_base::table::truthy) {
                r.problems.push(format!("{at}: needs a label"));
            }
            let [images, models] = r.shown(o, &at);
            options.push(json!({"id": oid, "label": said(o.get("label")), "text": said(o.get("text")), "images": images,
                                "models": models}));
            known.push(oid);
        }
        let best = q.get("recommended").map(|v| said(Some(v)));
        if best.as_ref().is_some_and(|b| !known.contains(b)) {
            let said = q.get("recommended").repr();
            r.problems.push(format!("{at} ({id}): recommended {said} is not one of its options"));
        }
        let tag = q.get("tag").and_then(toml::Value::as_str);
        let tag = tag.filter(|t| !t.trim().is_empty() && t.chars().count() <= TAG_MAX).map(str::trim);
        if q.contains_key("tag") && tag.is_none() {
            r.problems.push(format!("{at} ({id}): tag is a short label (at most {TAG_MAX} characters)"));
        }
        let [images, models] = r.shown(q, &at);
        let music = q.get("music").and_then(|m| r.music(m, &at));
        questions.push(json!({"id": id, "ask": said(q.get("ask")), "text": said(q.get("text")), "recommended": best,
                              "tag": tag, "options": options, "images": images, "models": models, "music": music}));
    }
    if questions.is_empty() {
        r.problems.push("no [[question]]".to_owned());
    }
    if !r.problems.is_empty() {
        bail!("{}", r.problems.join("\n"));
    }
    Ok(json!({"path": path, "title": said(head.get("title")), "text": said(head.get("text")),
              "preselect": head.get("preselect").and_then(toml::Value::as_bool).unwrap_or(false), "questions": questions,
              "answers_file": answers_path(&path), "marks_file": marks_path(&path)}))
}

pub fn str_of<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or_default()
}

pub fn path_of(v: &Value, key: &str) -> PathBuf {
    PathBuf::from(str_of(v, key))
}

/// [`load`] plus the answers given so far: what the page starts from. In a review with `preselect`, a question the answers
/// file has nothing for has its recommended option chosen (an answer kept there, even one without a choice, stays as it is).
pub fn show(path: &Path) -> Result<Value> {
    let mut r = load(path)?;
    let rec = read_json(&path_of(&r, "answers_file")).unwrap_or_default();
    let mut answers = rec["answers"].as_object().cloned().unwrap_or_default();
    if r["preselect"] == true {
        for q in items(&r["questions"]).iter().filter(|q| truthy(&q["recommended"])) {
            let id = str_of(q, "id");
            if !answers.contains_key(id) {
                answers.insert(id.to_owned(), json!({"choice": q["recommended"], "notes": ""}));
            }
        }
    }
    r["answers"] = answers.into();
    r["sent"] = rec["sent"].clone();
    Ok(r)
}

/// The page's record of a review, as it is on the disk or as it begins.
fn record(r: &Value) -> Value {
    let kept = read_json(&path_of(r, "answers_file")).filter(truthy);
    kept.unwrap_or_else(|| json!({"review": r["path"], "answers": {}, "sent": null, "message": null}))
}

fn keep(r: &Value, rec: &Value) -> Result<()> {
    write(&path_of(r, "answers_file"), pyjson::dumps(rec, KEPT)?)
}

/// Checks the review and starts (or keeps) its answers file. Gives the answers file's path.
pub fn prepare(path: &Path) -> Result<PathBuf> {
    let r = load(path)?;
    let p = path_of(&r, "answers_file");
    if read_json(&p).is_none() {
        keep(&r, &record(&r))?;
    }
    Ok(p)
}

/// Keeps the answers the page gives (`{question: {choice, notes}}`): a choice is one of the question's options or none.
pub fn write_answers(path: &Path, given: &Value) -> Result<Value> {
    let r = load(path)?;
    let Some(given) = given.as_object() else { bail!("answers are {{question id: {{choice, notes}}}}") };
    let (mut out, mut problems) = (Map::new(), Vec::new());
    for (id, a) in given {
        let at = id.repr();
        let Some(q) = items(&r["questions"]).iter().find(|q| q["id"] == id.as_str()) else {
            problems.push(format!("{at}: not a question of this review"));
            continue;
        };
        if !a.is_object() {
            problems.push(format!("{at}: an answer is {{choice, notes}}"));
            continue;
        }
        let choice = &a["choice"];
        if !choice.is_null() && !items(&q["options"]).iter().any(|o| &o["id"] == choice) {
            problems.push(format!("{at}: {} is not one of its options", choice.repr()));
            continue;
        }
        let notes = a.get("notes").map_or(Some(""), Value::as_str);
        let Some(notes) = notes else {
            problems.push(format!("{at}: notes are text"));
            continue;
        };
        out.insert(id.clone(), json!({"choice": choice, "notes": notes}));
    }
    if !problems.is_empty() {
        bail!("{}", problems.join("\n"));
    }
    let mut rec = record(&r);
    rec["answers"] = out.clone().into();
    keep(&r, &rec)?;
    Ok(out.into())
}

/// The label of the option an answer chose.
fn label<'a>(q: &'a Value, choice: &Value) -> Option<&'a str> {
    items(&q["options"]).iter().find(|o| &o["id"] == choice).map(|o| str_of(o, "label"))
}

/// What the agent reads when the review is sent: each question with the choice made and the notes.
fn message(path: &Path) -> Result<String> {
    let r = show(path)?;
    let at = str_of(&r, "path");
    let mut lines = vec![format!("Review answered: {} ({at})", str_of(&r, "title"))];
    for (i, q) in items(&r["questions"]).iter().enumerate() {
        let a = &r["answers"][str_of(q, "id")];
        let pick = match a["choice"].as_str().filter(|c| !c.is_empty()) {
            Some(c) => format!("{c}: {}", label(q, &a["choice"]).unwrap_or("?")),
            None => "no choice".to_owned(),
        };
        let tag = q["tag"].as_str().map(|t| format!("[{t}] ")).unwrap_or_default();
        lines.push(format!("{}. {tag}{} → {pick}", i + 1, str_of(q, "ask")));
        let notes = str_of(a, "notes");
        if !notes.is_empty() {
            lines.push(format!("   notes: {}", notes.replace('\n', "\n   ")));
        }
    }
    let marks = read_json(&marks_path(&resolve(path))).unwrap_or_default();
    let n: usize = items(&marks["images"]).iter().map(|i| items(&i["marks"]).len()).sum();
    lines.push(if n > 0 {
        format!("Marks drawn on the pictures: {n}. `mk review answers {at}` reads them (in mm on lab sheets).")
    } else {
        format!("`mk review answers {at}` reads them back.")
    });
    Ok(lines.join("\n"))
}

/// Sends the review: its record gets the time and the message. Gives the message.
pub fn send(path: &Path) -> Result<String> {
    let r = load(path)?;
    let said = message(path)?;
    let mut rec = record(&r);
    rec["sent"] = json!(now());
    rec["message"] = json!(said);
    keep(&r, &rec)?;
    Ok(said)
}

// ------------------------------------------------------------------------------------------------------- marks
const MARK_KINDS: [&str; 6] = ["line", "arrow", "box", "ellipse", "ink", "text"];

fn floats(v: &Value) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(Value::as_f64).collect()
}

/// A mark as the page draws it, checked: its kind, colour, places in the picture's pixels, and words.
fn check_mark(m: &Value, at: &str) -> Result<Value> {
    let kind = m["kind"].as_str().filter(|k| MARK_KINDS.contains(k));
    let Some(kind) = kind else { bail!("{at}: a mark's kind is one of {}", MARK_KINDS.join(", ")) };
    let red = json!("#e5383b");
    let colour = if truthy(&m["color"]) { &m["color"] } else { &red };
    let hex = colour.as_str().filter(|c| {
        c.len() == 7 && c.starts_with('#') && c.bytes().skip(1).all(|b| b.is_ascii_hexdigit())
    });
    let Some(hex) = hex else { bail!("{at}: colour {} is not #rrggbb", colour.repr()) };
    let mut out = json!({"kind": kind, "color": hex.to_lowercase()});
    let point = |v: &Value| floats(v).filter(|v| v.len() >= 2).map(|v| [round(v[0], 1), round(v[1], 1)]);
    let placed: Option<()> = match kind {
        "line" | "arrow" => point(&m["from"]).zip(point(&m["to"])).map(|(a, b)| {
            out["from"] = json!(a);
            out["to"] = json!(b);
        }),
        "ink" => m["points"].as_array().and_then(|p| p.iter().map(point).collect::<Option<Vec<_>>>()).map(|p| {
            out["points"] = json!(p);
        }),
        _ => floats(&m["box"]).and_then(|b| <[f64; 4]>::try_from(b).ok()).map(|[x, y, w, h]| {
            out["box"] = json!([x.min(x + w), y.min(y + h), w.abs(), h.abs()].map(|v| round(v, 1)));
        }),
    };
    if placed.is_none() {
        match kind {
            "ink" => bail!("{at}: a stroke needs points"),
            "line" => bail!("{at}: a line needs from and to"),
            "arrow" => bail!("{at}: an arrow needs from and to"),
            k => bail!("{at}: a {k} needs a box [x, y, w, h]"),
        }
    }
    if kind == "ink" && items(&out["points"]).len() < 2 {
        bail!("{at}: a stroke has at least two points");
    }
    if truthy(&m["text"]) || kind == "text" {
        out["text"] = json!(m["text"].as_str().unwrap_or_default());
    }
    Ok(out)
}

fn place(v: &Value) -> DVec2 {
    let at = |i: usize| v[i].as_f64().unwrap_or(0.0);
    DVec2::new(at(0), at(1))
}

/// The places of a stroke, or the two ends of a line.
fn along(m: &Value) -> Vec<DVec2> {
    if m["kind"] == "ink" { items(&m["points"]).iter().map(place).collect() } else { vec![place(&m["from"]), place(&m["to"])] }
}

/// The picture `src` with checked marks drawn over it, written to `out`: what the agent looks at.
fn render_marks(src: &Path, marks: &[Value], out: &Path) -> Result<()> {
    let mut pic = Picture::open(src)?;
    let w = (pic.w.max(pic.h) as f64 / 380.0).round_ties_even().max(2.0);
    let kind = Type::plain((pic.h as f64 / 38.0).round_ties_even().max(14.0));
    for m in marks {
        let c = draw::colour(str_of(m, "color")).unwrap_or([0, 0, 0, 255]);
        let corner = place(&m["box"]);
        let far = corner + DVec2::new(m["box"][2].as_f64().unwrap_or(0.0), m["box"][3].as_f64().unwrap_or(0.0));
        match str_of(m, "kind") {
            "box" => pic.frame(corner, far, c, w),
            "ellipse" => pic.ellipse(corner, far, c, w),
            "text" => {}
            k => {
                let p = along(m);
                pic.path(&p, c, w);
                if k == "arrow" {
                    pic.barbs(p[0], p[1], c, w);
                }
            }
        }
        let words = str_of(m, "text");
        if !words.is_empty() {
            let at = if m["box"].is_null() { along(m).last().copied().unwrap_or(corner) } else { corner };
            pic.outlined(at, words, &kind, c, [255; 4], (w / 2.0).floor().max(2.0));
        }
    }
    pic.save(out)
}

/// The number of a kept view: `view-3.png`.
fn view_number(p: &Path) -> Option<u64> {
    name(p).strip_prefix("view-")?.strip_suffix(".png")?.parse().ok()
}

fn view_files(path: &Path) -> Vec<(u64, PathBuf)> {
    let all = std::fs::read_dir(beside(&resolve(path), "views")).into_iter().flatten().flatten().map(|e| e.path());
    let mut out: Vec<(u64, PathBuf)> = all.filter_map(|p| Some((view_number(&p)?, p))).collect();
    out.sort_unstable();
    out
}

/// The views marked in the 3D viewer: each a picture of what was on screen, with the model and the camera that drew it.
pub fn views(path: &Path) -> Result<Vec<Value>> {
    let one = |(_, p): (u64, PathBuf)| {
        let [w, h] = size_of(&p)?;
        let mut v = json!({"path": p, "name": name(&p), "w": w, "h": h, "show": p, "sheet": false});
        for (k, x) in read_json(&p.with_extension("json")).iter().filter_map(Value::as_object).flatten() {
            v[k] = x.clone();
        }
        Ok(v)
    };
    view_files(path).into_iter().map(one).collect()
}

/// Keeps a picture of the 3D viewer (`meta`: model, label, question, camera) as the next view; gives it.
pub fn add_view(path: &Path, png: &[u8], meta: &Value) -> Result<Value> {
    image::load_from_memory(png)?;
    let d = beside(&resolve(path), "views");
    make_dir(&d)?;
    let n = view_files(path).last().map_or(1, |v| v.0 + 1);
    let to = d.join(format!("view-{n}.png"));
    write(&to, png)?;
    write(&to.with_extension("json"), pyjson::dumps(meta, KEPT)?)?;
    let at = text(&to);
    views(path)?.into_iter().find(|v| str_of(v, "path") == at).ok_or_else(|| anyhow!("{at} was not kept"))
}

/// Every picture of a review: its questions' and their options'.
pub fn images(r: &Value) -> impl Iterator<Item = &Value> {
    items(&r["questions"]).iter().flat_map(|q| {
        items(&q["images"]).iter().chain(items(&q["options"]).iter().flat_map(|o| items(&o["images"])))
    })
}

/// Keeps what was drawn over the review's pictures (`[{path, marks}]`, a picture or a 3D view of the review each) and draws
/// each marked picture for the agent. Gives the marks file's contents.
pub fn write_marks(path: &Path, given: &Value) -> Result<Value> {
    let r = load(path)?;
    let views = views(path)?;
    let Some(given) = given.as_array() else { bail!("marks are [{{path, marks}}]") };
    let to = beside(&path_of(&r, "path"), "marks");
    let mut kept: Vec<Value> = Vec::new();
    for (k, item) in given.iter().enumerate() {
        let at = text(&resolve(str_of(item, "path")));
        let Some(img) = images(&r).chain(&views).find(|i| str_of(i, "path") == at) else {
            bail!("image {}: {} is not a picture of this review", k + 1, item["path"].repr());
        };
        let of = str_of(img, "name");
        let marks = items(&item["marks"]).iter().enumerate().map(|(j, m)| check_mark(m, &format!("{of}, mark {}", j + 1)));
        let marks: Vec<Value> = marks.collect::<Result<_>>()?;
        if marks.is_empty() {
            continue;
        }
        let src = path_of(img, "path");
        let marked = to.join(format!("{}-{}.png", kept.len() + 1, crate::common::stem(&src)));
        render_marks(&src, &marks, &marked)?;
        kept.push(json!({"path": src, "w": img["w"], "h": img["h"], "marks": marks, "marked": marked}));
    }
    let doc = json!({"saved": now(), "images": kept});
    write(&path_of(&r, "marks_file"), pyjson::dumps(&doc, KEPT)?)?;
    Ok(doc)
}

/// A point per pixel along a line of points.
fn per_pixel(p: &[DVec2]) -> Vec<DVec2> {
    let mut out: Vec<DVec2> = p.first().copied().into_iter().collect();
    for w in p.windows(2) {
        let n = w[0].distance(w[1]).ceil().max(1.0);
        out.extend((1..=n as usize).map(|i| w[0] + i as f64 / n * (w[1] - w[0])));
    }
    out
}

/// A mark drawn over a lab sheet, in model space: a line, arrow or stroke traced (inside or outside the outline, mm), a box's
/// or an ellipse's cell and size in mm, a note's cell and point.
fn on_model(m: &Value, sheet: &Path, layout: &Value) -> Value {
    let kind = str_of(m, "kind");
    let mut out = json!({"kind": kind, "text": m.get("text").cloned().unwrap_or(json!(""))});
    if ["line", "arrow", "ink"].contains(&kind) {
        match lab::trace_points(&per_pixel(&along(m)), sheet, layout) {
            Ok(Value::Object(t)) => t.into_iter().for_each(|(k, v)| out[k] = v),
            Ok(_) => {}
            Err(e) => out["problem"] = json!(format!("{e:#}")),
        }
        return out;
    }
    let size = DVec2::new(m["box"][2].as_f64().unwrap_or(0.0), m["box"][3].as_f64().unwrap_or(0.0));
    let middle = place(&m["box"]) + size / 2.0;
    let Some((cell, _)) = lab::sheet_cell(layout, &[middle]).filter(|c| !c.1.is_empty()) else {
        out["problem"] = json!("not on a cell of the sheet");
        return out;
    };
    let centre = cell.world(middle);
    for k in ["cell", "model", "view"] {
        out[k] = cell.about[if k == "cell" { "label" } else { k }].clone();
    }
    out["centre"] = json!(centre.to_array().map(|v| round(v, 5)));
    if kind != "text" {
        let ppm = layout["px_per_m"].as_f64().unwrap_or(1.0);
        out["width_mm"] = json!(round(size.x / ppm * 1000.0, 1));
        out["height_mm"] = json!(round(size.y / ppm * 1000.0, 1));
        out["region_mm"] = json!(round((centre - cell.origin).dot(cell.axis) * 1000.0, 1));
    }
    out
}

/// The marks drawn over the review's pictures: in each picture's pixels, and in model space (mm) on lab sheets; each names
/// its marked-up picture.
fn marks(path: &Path) -> Vec<Value> {
    let doc = read_json(&marks_path(&resolve(path))).unwrap_or_default();
    let mut out = Vec::new();
    for img in items(&doc["images"]) {
        let sheet = path_of(img, "path");
        let layout = read_json(&sheet.with_extension("json")).filter(|l| l.get("cells").is_some());
        for m in items(&img["marks"]) {
            let mut item = json!({"image": name(&sheet)});
            m.as_object().into_iter().flatten().for_each(|(k, v)| item[k] = v.clone());
            item["marked"] = img["marked"].clone();
            if let Some(l) = &layout {
                item["model_space"] = on_model(m, &sheet, l);
            }
            out.push(item);
        }
    }
    out
}

/// The answers so far, each with its option's label, the marks and the views kept from the 3D viewer: what the agent reads
/// back.
pub fn answers(path: &Path) -> Result<Value> {
    let r = show(path)?;
    let (mut got, mut missing) = (Vec::new(), Vec::new());
    for q in items(&r["questions"]) {
        let a = &r["answers"][str_of(q, "id")];
        if !items(&q["options"]).is_empty() && !truthy(&a["choice"]) {
            missing.push(&q["id"]);
        }
        got.push(json!({"id": q["id"], "ask": q["ask"], "choice": a["choice"], "label": label(q, &a["choice"]),
                        "recommended": q["recommended"], "tag": q["tag"],
                        "notes": a.get("notes").cloned().unwrap_or(json!(""))}));
    }
    let view = |v: Value| -> Map<String, Value> {
        let keys = ["path", "model", "label", "question", "camera"];
        keys.iter().filter_map(|k| Some(((*k).to_owned(), v.get(*k)?.clone()))).collect()
    };
    let views: Vec<_> = views(path)?.into_iter().map(view).collect();
    Ok(json!({"review": r["path"], "title": r["title"], "sent": r["sent"], "complete": missing.is_empty(),
              "unanswered": missing, "answers": got, "marks": marks(path), "views": views}))
}

/// The review files of a project, those of its builds and hidden folders left out.
pub fn of_project(proj: &Project) -> Vec<PathBuf> {
    const SKIP: [&str; 5] = ["build", "renders", "out", "node_modules", "__pycache__"];
    let enter = |d: &Path| !name(d).starts_with('.') && !SKIP.contains(&name(d).as_str());
    crate::common::walk(&proj.root, &enter).into_iter().filter(|p| name(p).ends_with(SUFFIX)).collect()
}

// ----------------------------------------------------------------------------------------------------- the command
const HELP: &str = "\
Put decisions to a person: a review file lists questions, each with pictures, options to choose from and
models to turn in 3D. It opens as a page mk serves on this machine: in Tern beside the agent's pane, elsewhere in the
browser. The person picks, writes notes, draws on the pictures and turns the models, and presses Send, which writes the
answers and the message for the agent and gets them to it: `--wait` holds `open` until then and prints them (run it as
a background job); without it, in Tern, they are typed into the pane of the agent that opened the page, as a message.
The file format is in docs/design.md (Reviews).

Examples:
  mk review check looks.review.toml           # every problem, one per line
  mk review open looks.review.toml --wait     # beside this pane; returns the answers when they are sent
  mk review answers looks.review.toml         # the answers, and the marks in mm on lab sheets
";

/// put decisions to a person: pictures, choices, notes and 3D models on a page
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(Subcommand, Debug)]
pub enum Action {
    /// check a review file
    Check {
        #[arg(value_name = "NAME.review.toml")]
        review: PathBuf,
    },
    /// the review as the page reads it: checked, paths absolute, answers so far (JSON)
    Show {
        #[arg(value_name = "NAME.review.toml")]
        review: PathBuf,
    },
    /// open the review page (Tern: beside this pane; else the browser)
    Open(Open),
    /// the answers so far, and what was drawn on the pictures (mm on lab sheets)
    Answers {
        #[arg(value_name = "NAME.review.toml")]
        review: PathBuf,
    },
}

#[derive(clap::Args, Debug)]
pub struct Open {
    #[arg(value_name = "NAME.review.toml")]
    pub review: PathBuf,
    /// where it opens in Tern (default: right of this pane)
    #[arg(long = "where", default_value = "right", value_parser = show::PLACES)]
    pub place: String,
    /// return when the review is sent, with the answers
    #[arg(long)]
    pub wait: bool,
    /// with --wait: give up after S seconds (exit 1)
    #[arg(long, value_name = "S")]
    pub timeout: Option<f64>,
    /// the plugin's launcher pane, which the page takes the place of
    #[arg(long, value_name = "PANE", hide = true)]
    pub replace: Option<u64>,
}

pub fn run(args: Args) -> Result<()> {
    fn of<T>(path: &Path, r: Result<T>) -> Result<T> {
        r.map_err(|e| usage(format_args!("{}:\n{e:#}", path.display())))
    }
    match args.action {
        Action::Check { review } => {
            let r = of(&review, load(&review))?;
            let count = |k: &str| -> usize {
                let of = |v: &Value| items(&v[k]).len();
                items(&r["questions"]).iter().map(|q| of(q) + items(&q["options"]).iter().map(of).sum::<usize>()).sum()
            };
            emit(&json!({"ok": true, "review": r["path"], "questions": items(&r["questions"]).len(),
                         "images": count("images"), "models": count("models")}))
        }
        Action::Show { review } => emit(&of(&review, show(&review))?),
        Action::Answers { review } => emit(&of(&review, answers(&review))?),
        Action::Open(o) => {
            let path = std::path::absolute(expand(&o.review))?;
            let file = of(&path, prepare(&path))?;
            let before = of(&path, show(&path))?["sent"].clone();
            let open = || -> Result<Value> {
                let opened = show::page("review", &text(&path)).and_then(|url| {
                    show::show(&url, &o.place, o.replace).map(|how| (url, how))
                });
                let (url, (how, at)) = opened.map_err(|e| usage(format_args!("cannot open the review page: {e:#}")))?;
                let mut out = json!({"review": path, "answers_file": file, "url": url});
                out[how] = at;
                Ok(out)
            };
            if !o.wait {
                return emit(&open()?);
            }
            // a Send returns here instead of being typed into this pane
            let _waiting = show::Waiting::new(&path)?;
            let mut out = open()?;
            let t0 = Instant::now();
            loop {
                let sent = of(&path, show(&path))?["sent"].take();
                if truthy(&sent) && sent != before {
                    break;
                }
                if let Some(s) = o.timeout.filter(|s| t0.elapsed().as_secs_f64() > *s) {
                    out["error"] = json!(format!("not sent within {} s", pyjson::g(s)));
                    emit(&out)?;
                    return Err(Failed(CHECK_FAILED).into());
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            out["message"] = read_json(&file).unwrap_or_default()["message"].take();
            if let Value::Object(a) = of(&path, answers(&path))? {
                a.into_iter().for_each(|(k, v)| out[k] = v);
            }
            emit(&out)
        }
    }
}
