//! What the site's pages ask its server for (docs/design.md: The site). A route takes the query and the body and gives what the
//! page reads, or an [`HttpError`] with what the page should show. Paths in queries and bodies are absolute; files go back as
//! `file?path=...` URLs the server serves only from the folders a page was opened for.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result};
use glam::DVec3;
use mk_base::config::resolve;
use mk_base::np;
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr, Style};
use serde_json::{Value, json};

use super::server::{Answer, HttpError, Query, Site, lock, refuse};
use super::{draft, meshes, music, show};
use crate::brief;
use crate::checks;
use crate::common::{
    VERSION, code, head, items, make_room, mk, output, quote, read_json, round, sha1, splitlines, stamp, tail, text, truthy,
    unbase64,
};
use crate::lab;
use crate::review::{self, path_of, str_of};

/// The longest line a sent review types into the agent's pane.
const TELL_MAX: usize = 1500;

/// A mesh read for cutting, with its welded vertices.
struct Mesh {
    from: (PathBuf, u128),
    v: Vec<DVec3>,
    t: Vec<[u32; 3]>,
    weld: Vec<u32>,
}

/// A run timing a project's words.
struct Words {
    run: Child,
    began: Instant,
    ended: Option<f64>,
    out: PathBuf,
    log: PathBuf,
}

/// What the API keeps between requests.
#[derive(Default)]
pub struct State {
    /// A page asked the server to stop.
    pub stop: AtomicBool,
    /// Who opened the page of a review or of a project's folder.
    agents: Mutex<HashMap<PathBuf, show::Agent>>,
    checks: Mutex<HashMap<PathBuf, Child>>,
    words: Mutex<HashMap<PathBuf, Words>>,
    /// One lock a model being made, so two requests make it once.
    models: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    /// The one mesh being cut.
    mesh: Mutex<Option<Arc<Mesh>>>,
}

pub fn file_url(p: &Path) -> String {
    format!("file?path={}", quote(&text(p)))
}

/// An error of a person's file, as the page shows it.
fn wrong(e: anyhow::Error) -> HttpError {
    HttpError(422, format!("{e:#}"))
}

/// Answers `method` of the route `name`; `None`: there is no such route.
pub fn route(site: &Site, method: &str, name: &str, q: &Query, b: &Value) -> Answer<Option<Value>> {
    let got = match (method, name) {
        ("GET", "ping") => json!({"ok": true, "version": VERSION, "pid": std::process::id()}),
        ("POST", "stop") => {
            site.state.stop.store(true, Ordering::Release);
            json!({"ok": true})
        }
        ("POST", "open") => open(site, b)?,
        ("GET", "project") => project(site, q)?,
        ("GET", "review") => show_review(site, q)?,
        ("PUT", "answers") => {
            json!({"answers": review::write_answers(&review_path(site, q)?, &b["answers"]).map_err(wrong)?})
        }
        ("POST", "send") => send(site, q)?,
        ("PUT", "marks") => review::write_marks(&review_path(site, q)?, &b["images"]).map_err(wrong)?,
        ("GET", "model") => {
            let m = Model::asked(site, q)?;
            json!({"url": file_url(&m.glb(site)?), "label": m.label, "posable": m.made.is_some()})
        }
        ("POST", "section") => section(site, q, b)?,
        ("GET", "measures") => measures(site, q)?,
        ("POST", "snapshot") => snapshot(site, q, b)?,
        ("GET", "music") => show_music(site, q)?,
        ("GET", "scene") => scene(site, q)?,
        ("GET", "draft") => show_draft(site, q)?,
        ("GET", "checks") => show_checks(site, q)?,
        ("POST", "checks") => run_checks(site, q)?,
        ("GET", "brief") => show_brief(site, q)?,
        ("PUT", "brief") => json!({"brief": brief::save(&asked(site, q)?.root, &b["brief"]).map_err(wrong)?}),
        ("PUT", "clip") => set_clip(site, q, b)?,
        ("PUT", "lyrics") => json!({"lines": brief::set_lyrics(&asked(site, q)?.root, &b["text"]).map_err(wrong)?}),
        ("POST", "picture") => picture(site, q, b)?,
        ("GET", "words") => words_state(site, &asked(site, q)?.root),
        ("POST", "words") => time_words(site, q)?,
        ("POST", "send_brief") => send_brief(site, q)?,
        _ => return Ok(None),
    };
    Ok(Some(got))
}

// ----------------------------------------------------------------------------------------------- opening a page
fn review_path(site: &Site, q: &Query) -> Answer<PathBuf> {
    if q.get("path").is_empty() {
        return refuse(400, "no review path");
    }
    site.allowed(q.get("path"))
}

/// The project at `?path=`, which a page must have been opened for.
fn asked(site: &Site, q: &Query) -> Answer<Project> {
    let root = resolve(q.get("path"));
    let toml = root.join("mk.toml");
    if q.get("path").is_empty() || !toml.is_file() {
        return refuse(422, format_args!("{} has no mk.toml", root.display()));
    }
    site.allowed(&text(&toml))?;
    Project::load(&root).map_err(wrong)
}

/// Every list `key` (images or models) of a review: a question's, then its options'.
fn each(r: &mut Value, key: &str, mut f: impl FnMut(&mut Value)) {
    for q in r["questions"].as_array_mut().into_iter().flatten() {
        q[key].as_array_mut().into_iter().flatten().for_each(&mut f);
        for o in q["options"].as_array_mut().into_iter().flatten() {
            o[key].as_array_mut().into_iter().flatten().for_each(&mut f);
        }
    }
}

/// A review's page may show its pictures, models and music wherever they are: their folders are served.
fn allow_review(site: &Site, r: &mut Value) {
    let folder = |v: &Value, k: &str| {
        if let Some(d) = path_of(v, k).parent() {
            site.allow(d);
        }
    };
    folder(r, "path");
    each(r, "images", |i| folder(i, "path"));
    each(r, "models", |m| {
        if !m["open"].is_null() {
            folder(m, "open");
        }
    });
    for q in items(&r["questions"]).iter().filter(|q| !q["music"].is_null()) {
        site.allow(&path_of(&q["music"], "project"));
    }
}

/// The agent that opened a page, kept for the review or project folder it shows: a review sent there is typed into its pane.
/// The last agent to open a page wins; a person opening it changes none.
fn remember(site: &Site, b: &Value, paths: &[&Path]) {
    if let Some(a) = show::Agent::of(&b["agent"]) {
        lock(&site.state.agents).extend(paths.iter().map(|p| (p.to_path_buf(), a.clone())));
    }
}

/// Serves a review (its folder and the folders of the files it names) or a project (its root); answers the page's query
/// string. A review inside a project (an mk.toml above it that loads) opens on the project's page, in its Reviews tab.
fn open(site: &Site, b: &Value) -> Answer {
    let url = |p: &Path| quote(&text(p));
    if truthy(&b["review"]) {
        let mut r = review::load(&path_of(b, "review")).map_err(wrong)?;
        allow_review(site, &mut r);
        let at = path_of(&r, "path");
        // a review in a project whose mk.toml does not load still opens, alone
        let page = match Project::find(at.parent()).ok().flatten() {
            None => {
                remember(site, b, &[&at]);
                format!("?review={}", url(&at))
            }
            Some(p) => {
                site.allow(&p.root);
                remember(site, b, &[&at, &p.root]);
                format!("?project={}&review={}", url(&p.root), url(&at))
            }
        };
        return Ok(json!({"page": page}));
    }
    if truthy(&b["project"]) {
        let mut root = resolve(path_of(b, "project"));
        if root.is_file() {
            root.pop();
        }
        if !root.join("mk.toml").is_file() {
            return refuse(422, format_args!("{} has no mk.toml", root.display()));
        }
        site.allow(&root);
        remember(site, b, &[&root]);
        return Ok(json!({"page": format!("?project={}", url(&root))}));
    }
    refuse(400, "open a review or a project")
}

// --------------------------------------------------------------------------------------------------- the project
/// A project's page: its name, root, its brief (whether it is written and when it was sent), review files (each with its
/// title, answers and whether it was sent) and whether it has music, a baked scene and checks.
fn project(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let mut reviews = Vec::new();
    for p in review::of_project(&proj) {
        let mut item = json!({"path": p, "name": crate::common::name(&p)});
        match review::show(&p) {
            Err(e) => item["error"] = json!(format!("{e:#}")),
            Ok(r) => {
                let open = || items(&r["questions"]).iter().filter(|q| !items(&q["options"]).is_empty());
                item["title"] = r["title"].clone();
                item["sent"] = r["sent"].clone();
                item["total"] = json!(open().count());
                item["answered"] = json!(open().filter(|q| truthy(&r["answers"][str_of(q, "id")]["choice"])).count());
            }
        }
        reviews.push(item);
    }
    let audio = proj.data.get("audio").and_then(|a| a.get("file")).is_some_and(mk_base::table::truthy);
    let written = proj.root.join(brief::BRIEF).is_file();
    let sent = brief::read(&proj.root).map(|b| b["sent"].clone()).unwrap_or_default();
    Ok(json!({"name": proj.name, "root": proj.root, "brief": {"written": written, "sent": sent}, "reviews": reviews,
              "music": audio || proj.root.join(brief::TIMELINE).is_file(),
              "scene": bake_dir(&proj).is_some_and(|d| d.join("bake.json").is_file()),
              "checks": proj.entries("check").next().is_some()}))
}

/// Where `mk build` bakes the project's scene: beside `[project] blend`, as <name>.bake.
pub fn bake_dir(proj: &Project) -> Option<PathBuf> {
    proj.blend.as_ref().map(|b| b.with_extension("bake"))
}

fn changed(p: &Path) -> Option<SystemTime> {
    p.metadata().and_then(|m| m.modified()).ok()
}

/// A project's baked scene as file URLs, whether the scene file is newer than it, and the outputs `mk post` has a draft of.
fn scene(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let (Some(d), Some(blend)) = (bake_dir(&proj), &proj.blend) else {
        return refuse(422, "the project has no [project] blend, so `mk build` bakes no scene");
    };
    let bake = d.join("bake.json");
    if !bake.is_file() {
        let d = d.display();
        return refuse(404, format_args!("no baked scene in {d}: `mk build` bakes it (`mk build --bake` a saved scene)"));
    }
    site.allow(&d);
    let glb = crate::scene_glb::scene_glb(&d)?;
    let drafts = proj.outputs.iter().map(|o| &o.name).filter(|o| draft::path(&proj, o).is_file());
    Ok(json!({"json": file_url(&bake), "bin": file_url(&d.join("bake.bin")), "glb": file_url(&glb),
              "stale": blend.is_file() && changed(blend) > changed(&bake), "drafts": drafts.collect::<Vec<_>>()}))
}

/// `mk post`'s draft of `?output=` as the scene viewer decodes it: its URL and sample table.
fn show_draft(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let f = draft::path(&proj, q.get("output"));
    if !f.is_file() {
        return refuse(404, format_args!("no draft {}: `mk post --preset draft` makes it", crate::common::name(&f)));
    }
    let doc = draft::index(&f, site.cache()).map_err(wrong)?;
    site.allow(&proj.root.join("out"));
    let mut out = json!({"url": file_url(&f)});
    doc.as_object().into_iter().flatten().for_each(|(k, v)| out[k] = v.clone());
    Ok(out)
}

/// A project's music timeline with its audio as a file URL: the page must have been opened for the project, or for a review
/// whose question names it.
fn show_music(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let mut out = music::music(&proj.root, site.cache()).map_err(wrong)?;
    out["checks"] = check_marks(&proj);
    let at = path_of(&out["audio"], "path");
    // the [audio] file itself when ffmpeg cannot cut the clip
    if let Some(d) = at.parent() {
        site.allow(d);
        out["audio"]["url"] = json!(file_url(&at));
    }
    Ok(out)
}

// ----------------------------------------------------------------------------------------------------- the checks
/// The project's checks with their last results, each with its metric's words (`doc`) and its worst moment in clip seconds
/// (`t`).
fn checks_of(proj: &Project) -> Value {
    let last = checks::last_results(proj);
    let told = last.results.into_iter().map(|mut r| {
        let at = r.get("detail").and_then(|d| d["at_frame"].as_f64());
        let doc = checks::doc(r.get("metric").and_then(Value::as_str).unwrap_or_default());
        r.insert("doc".into(), json!(doc));
        r.insert("t".into(), json!(at.map(|f| round(proj.time(f), 4))));
        Value::Object(r)
    });
    let results: Vec<Value> = told.collect();
    json!({"scene": last.scene, "results": results})
}

/// The checks the music timeline marks: each whose last result has a worst moment.
pub fn check_marks(proj: &Project) -> Value {
    let all = checks_of(proj);
    let marked = items(&all["results"]).iter().filter(|r| !r["t"].is_null() && r.get("ok").is_some());
    marked.map(|r| json!({"name": r["name"], "ok": r["ok"], "t": r["t"]})).collect()
}

/// The project's checks with their last results, and whether a run is going.
fn show_checks(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let mut out = checks_of(&proj);
    let mut runs = lock(&site.state.checks);
    let ended = runs.get_mut(&proj.root).map(Child::try_wait).transpose().map_err(anyhow::Error::from)?;
    out["running"] = json!(matches!(ended, Some(None)));
    out["exit"] = json!(ended.flatten().map(code));
    Ok(out)
}

/// Runs the project's checks (`mk check`, in the background: it keeps the results in .mk/checks.json).
fn run_checks(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let mut runs = lock(&site.state.checks);
    let going = match runs.get_mut(&proj.root) {
        Some(run) => run.try_wait().context("mk check")?.is_none(),
        None => false,
    };
    if !going {
        let log = File::create(site.cache().join("check-run.log")).context("check-run.log")?;
        let mut c = mk()?;
        c.args(["check", "--project"]).arg(&proj.root).current_dir(&proj.root).stdin(Stdio::null());
        c.stdout(log.try_clone().context("check-run.log")?).stderr(log);
        runs.insert(proj.root.clone(), c.spawn().context("mk check")?);
    }
    Ok(json!({"running": true}))
}

// ----------------------------------------------------------------------------------------------------- a review
/// The review as the page draws it: each picture with its URL, each model with its id and kind (glb: a binary glTF as it is;
/// build: posed by `mk model glb`), the marks.
fn show_review(site: &Site, q: &Query) -> Answer {
    let mut r = review::show(&review_path(site, q)?).map_err(wrong)?;
    allow_review(site, &mut r);
    each(&mut r, "images", |i| i["url"] = json!(file_url(&path_of(i, "show"))));
    let mut n = 0;
    each(&mut r, "models", |m| {
        n += 1;
        let kind = match m["open"].as_str() {
            Some(_) => "glb",
            None => "build",
        };
        m["id"] = json!(format!("m{n}"));
        m["kind"] = json!(kind);
        m.as_object_mut().map(|m| m.shift_remove("glb"));
    });
    r["marks"] = read_json(&path_of(&r, "marks_file")).filter(truthy).unwrap_or_else(|| json!({"images": []}));
    let mut views = review::views(&path_of(&r, "path"))?;
    for v in &mut views {
        let at = path_of(v, "path");
        site.allow(at.parent().unwrap_or(&at));
        v["url"] = json!(file_url(&at));
    }
    r["views"] = views.into();
    Ok(r)
}

/// Types a text as one line into the Tern pane of the agent that opened the page of `path` (or of a folder above it):
/// `delivered` "pane", else null (no agent; `why` when telling it failed). A long line ends with where the rest is.
fn tell(site: &Site, path: &Path, said: &str, more: &str, out: &mut Value) {
    out["delivered"] = Value::Null;
    let agent = {
        let agents = lock(&site.state.agents);
        path.ancestors().find_map(|p| agents.get(p).cloned())
    };
    let Some(agent) = agent else { return };
    let mut line = splitlines(said).into_iter().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" | ");
    if line.chars().count() > TELL_MAX {
        let room = TELL_MAX.saturating_sub(60 + more.chars().count());
        line = format!("{} ... (all of it: {more})", head(&line, room).trim_end());
    }
    match show::tell(&agent, &line) {
        Ok(()) => out["delivered"] = json!("pane"),
        Err(e) => out["why"] = json!(format!("{e:#}")),
    }
}

/// Sends the review and gets it to the agent: a waiting `mk review open --wait` has it; else the answers are typed into the
/// pane of the agent that opened the page.
fn send(site: &Site, q: &Query) -> Answer {
    let path = review_path(site, q)?;
    let said = review::send(&path).map_err(wrong)?;
    let mut out = json!({"sent": review::show(&path).map_err(wrong)?["sent"], "message": said});
    if show::is_waiting(&path) {
        out["delivered"] = json!("waiting");
    } else {
        tell(site, &path, &said, &format!("mk review answers {}", path.display()), &mut out);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------ the brief
/// The Brief tab: the brief with each picture's URL, the song (a WAV of the whole of it in the site cache) and its length, the
/// clip, how many lines the lyrics have (never their text), the timeline in song seconds (numbers only), the run timing the
/// words, how many shots the clip carries, the sizes a video can have.
fn show_brief(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let doc = brief::read(&proj.root).map_err(wrong)?;
    let song = match brief::song(&proj).map_err(wrong)? {
        None => Value::Null,
        Some((file, seconds)) => {
            let a = music::wav(&file, 0.0, None, site.cache())?;
            let at = path_of(&a, "path");
            site.allow(at.parent().unwrap_or(&at));
            json!({"file": file, "seconds": round(seconds, 3), "url": file_url(&at), "offset": a["offset"],
                   "problem": a["problem"]})
        }
    };
    let [c0, c1] = brief::clip(&proj);
    let own = items(&doc["parts"]).iter().flat_map(|p| items(&p["pictures"]));
    let pictures = items(&doc["video"]["pictures"]).iter().chain(own).filter_map(Value::as_str);
    let pictures: serde_json::Map<String, Value> =
        pictures.map(|x| (x.to_owned(), json!(file_url(&proj.root.join(x))))).collect();
    Ok(json!({"brief": doc, "pictures": pictures, "song": song, "clip": {"start": round(c0, 3), "end": round(c1, 3)},
              "lyrics": brief::lyrics_lines(&proj.root), "timeline": brief::timeline(&proj),
              "words": words_state(site, &proj.root), "shots": brief::shots(&proj), "sizes": brief::SIZES}))
}

/// Makes a stretch of the song the project's clip (`force` when shots are on the clip, which would then move against the
/// music). Not while the words are being timed.
fn set_clip(site: &Site, q: &Query, b: &Value) -> Answer {
    let proj = asked(site, q)?;
    if words_state(site, &proj.root)["running"] == true {
        return refuse(409, "the words are being timed: the part can change when they are");
    }
    let n = brief::shots(&proj);
    if n > 0 && !truthy(&b["force"]) {
        let s = if n > 1 { "s" } else { "" };
        return refuse(409, format_args!("the project has {n} shot{s} on its clip: moving the part moves the music under them"));
    }
    let [start, end] = brief::set_clip(&proj.root, &b["start"], &b["end"]).map_err(wrong)?;
    Ok(json!({"clip": {"start": start, "end": end}}))
}

/// The bytes of a data URL.
fn data_url(said: &str) -> Option<(&str, Option<Vec<u8>>)> {
    let (head, data) = said.split_once(',')?;
    let kind = head.strip_prefix("data:")?.strip_suffix(";base64")?;
    (!data.is_empty()).then(|| (kind, unbase64(data)))
}

/// Keeps a picture for the brief: its path in the project and its URL.
fn picture(site: &Site, q: &Query, b: &Value) -> Answer {
    let proj = asked(site, q)?;
    let Some((_, data)) = data_url(str_of(b, "data")) else {
        return refuse(400, "a picture is a data URL (data:image/...;base64,...)");
    };
    let Some(data) = data else { return refuse(400, "the picture's data is not base64") };
    let rel = brief::add_picture(&proj.root, &data).map_err(wrong)?;
    Ok(json!({"path": rel, "url": file_url(&proj.root.join(&rel))}))
}

/// The run timing the words of a project: `{running, stage (the analysis's last `timeline: NAME` line), seconds, exit,
/// error}`.
fn words_state(site: &Site, root: &Path) -> Value {
    let mut runs = lock(&site.state.words);
    let Some(w) = runs.get_mut(root) else {
        return json!({"running": false, "stage": null, "seconds": null, "exit": null, "error": null});
    };
    let exit = w.run.try_wait().ok().flatten().map(code);
    let taken = w.began.elapsed().as_secs_f64();
    let seconds = if exit.is_some() { *w.ended.get_or_insert(taken) } else { taken };
    let log = String::from_utf8_lossy(&std::fs::read(&w.log).unwrap_or_default()).into_owned();
    let stage = splitlines(&log).into_iter().rev().find_map(|l| l.strip_prefix("timeline:")).map(str::trim);
    let error = exit.filter(|c| *c != 0).map(|c| {
        let said = read_json(&w.out).unwrap_or_default()["error"].as_str().map(str::to_owned);
        let last = || Some(tail(log.trim(), 600).to_owned()).filter(|l| !l.is_empty());
        said.or_else(last).unwrap_or_else(|| format!("exit {c}"))
    });
    json!({"running": exit.is_none(), "stage": stage, "seconds": round(seconds, 1), "exit": exit, "error": error})
}

/// Times the words of the clip: `mk timeline analyze` in the background, with the lyrics when the brief's language is English
/// and it has them, the beats only for another language.
fn time_words(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    if brief::song(&proj).map_err(wrong)?.is_none() {
        return refuse(422, "the project has no [audio] file: there is no song to time");
    }
    let doc = brief::read(&proj.root).map_err(wrong)?;
    let mut c = mk()?;
    c.args(["timeline", "analyze", "--project"]).arg(&proj.root);
    if doc["language"] != "en" {
        c.arg("--no-words");
    } else if brief::lyrics_lines(&proj.root).is_some_and(|n| n > 0) {
        c.arg("--lyrics").arg(proj.root.join(brief::LYRICS));
    }
    {
        let mut runs = lock(&site.state.words);
        if let Some(w) = runs.get_mut(&proj.root) {
            if w.run.try_wait().context("mk timeline")?.is_none() {
                return refuse(409, "the words are being timed already");
            }
        }
        let d = proj.mk_dir()?;
        let (out, log) = (d.join("words.json"), d.join("words.log"));
        let made = |p: &Path| File::create(p).with_context(|| p.display().to_string());
        c.stdout(made(&out)?).stderr(made(&log)?).stdin(Stdio::null()).current_dir(&proj.root);
        let run = c.spawn().context("mk timeline")?;
        runs.insert(proj.root.clone(), Words { run, began: Instant::now(), ended: None, out, log });
    }
    Ok(words_state(site, &proj.root))
}

/// Sends the brief and types it into the pane of the agent that opened the project's page.
fn send_brief(site: &Site, q: &Query) -> Answer {
    let proj = asked(site, q)?;
    let said = brief::send(&proj.root).map_err(wrong)?;
    let mut out = json!({"sent": brief::read(&proj.root).map_err(wrong)?["sent"], "message": said});
    tell(site, &proj.root, &said, &format!("mk brief show --project {}", proj.root.display()), &mut out);
    Ok(out)
}

// ----------------------------------------------------------------------------------------------------- the models
/// A model of a review: a file, or the `mk model glb` command that makes one.
struct Model {
    label: String,
    open: PathBuf,
    made: Option<Vec<String>>,
}

impl Model {
    /// The model `?id=` of the review at `?path=`, in `?pose=` when one is given.
    fn asked(site: &Site, q: &Query) -> Answer<Model> {
        let path = review_path(site, q)?;
        let mut r = review::load(&path).map_err(wrong)?;
        let (mut n, mut found) = (0, None);
        each(&mut r, "models", |m| {
            n += 1;
            if q.get("id") == format!("m{n}") {
                found = Some(m.take());
            }
        });
        let Some(m) = found else {
            return refuse(404, format_args!("no model {} in {}", q.get("id").repr(), crate::common::name(&path)));
        };
        let argv = m["glb"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect::<Vec<_>>());
        let mut m = Model { label: str_of(&m, "label").to_owned(), open: path_of(&m, "open"), made: argv };
        let pose = q.get("pose");
        if !pose.is_empty() {
            let Some(argv) = &mut m.made else {
                return refuse(422, format_args!("{}: only a .pmx or a spec can be posed", m.label));
            };
            if !lab::POSES.contains(&pose) {
                return refuse(422, format_args!("pose {}: one of {}", pose.repr(), lab::POSES.join(", ")));
            }
            if let Some(i) = argv.iter().position(|a| a == "--pose") {
                argv[i + 1] = pose.to_owned();
            }
        }
        Ok(m)
    }

    /// What a made model depends on besides its command: its source file's size and time, and for a spec the .toml files of
    /// its folder and this program, which holds the bases.
    fn stamp(&self) -> Result<Value> {
        let src = self.made.as_ref().map_or_else(|| self.open.clone(), |a| PathBuf::from(&a[2]));
        let toml = src.extension().is_some_and(|e| e == "toml");
        let mut files = Vec::new();
        if toml || text(&src).starts_with("base:") {
            files.push(std::env::current_exe()?);
            if toml {
                let beside = crate::common::walk(src.parent().unwrap_or(&src), &|_| false);
                files.extend(beside.into_iter().filter(|p| p.extension().is_some_and(|e| e == "toml")));
            }
        } else {
            files.push(src);
        }
        let one = |p: &PathBuf| stamp(p).map(|(size, time)| json!([p, size, time as u64]));
        files.iter().filter(|p| p.is_file()).map(one).collect::<Result<Vec<_>>>().map(Value::from)
    }

    /// The model's .glb: a binary glTF as it is, a .pmx or a spec posed by `mk model glb`, kept by command and source.
    fn glb(&self, site: &Site) -> Answer<PathBuf> {
        let Some(argv) = &self.made else {
            return Ok(self.open.clone());
        };
        let key = sha1(pyjson::dumps(&json!([argv, self.stamp()?]), Style::PLAIN)?.as_bytes());
        let out = site.cache().join("models").join(format!("{}.glb", &key[..20]));
        let making = lock(&site.state.models).entry(key).or_default().clone();
        let _one = lock(&making);
        if !out.is_file() {
            make_room(&out)?;
            let part = out.with_extension(format!("{}.tmp.glb", std::process::id()));
            made(argv, &["--out".as_ref(), part.as_os_str()])?;
            std::fs::rename(&part, &out).context("the made model")?;
        }
        Ok(out)
    }
}

fn mesh(site: &Site, glb: &Path) -> Answer<Arc<Mesh>> {
    let from = (glb.to_owned(), stamp(glb)?.1);
    if let Some(m) = lock(&site.state.mesh).as_ref().filter(|m| m.from == from) {
        return Ok(m.clone());
    }
    let (v, t) = meshes::read_glb(glb)?;
    let weld = lab::welded(&v);
    let m = Arc::new(Mesh { from, v, t, weld });
    *lock(&site.state.mesh) = Some(m.clone());
    Ok(m)
}

/// Where a plane (`p`, its normal `d`, and `target`, the point to measure around; glTF axes) cuts the model: each loop's
/// segments, perimeter (mm) and whether it closes, and which loop a girth there takes (as `mk model lab` measures).
fn section(site: &Site, q: &Query, b: &Value) -> Answer {
    let m = Model::asked(site, q)?;
    let v3 = |v: &Value| {
        let v: Option<Vec<f64>> = v.as_array()?.iter().map(Value::as_f64).collect();
        <[f64; 3]>::try_from(v?).ok().map(DVec3::from)
    };
    let (Some(p), Some(d)) = (v3(&b["p"]), v3(&b["d"])) else {
        return refuse(400, "a section needs p and d (three numbers each)");
    };
    let mesh = mesh(site, &m.glb(site)?)?;
    let loops = lab::sections(&mesh.v, &mesh.t, p, d, &mesh.weld);
    let girth = lab::nearest(&loops, v3(&b["target"]).unwrap_or(p), d);
    let of = |v: DVec3| v.to_array().map(|x| np::round(x, 5));
    let told = loops.iter().map(|l| {
        let ends: Vec<f64> = l.segments.iter().flatten().flat_map(|p| of(*p)).collect();
        json!({"segments": ends, "perimeter_mm": round(l.perimeter * 1000.0, 1), "closed": l.closed,
               "centroid": of(l.centroid)})
    });
    Ok(json!({"loops": told.collect::<Vec<_>>(), "girth": girth}))
}

/// A .pmx's or a spec's measures as `mk model lab` takes them, each girth with its plane so the page can cut there.
fn measures(site: &Site, q: &Query) -> Answer {
    match Model::asked(site, q)?.made {
        Some(argv) => Ok(pyjson::loads(&made(&argv, &["--measures".as_ref()])?)?),
        None => Ok(json!({"measures": []})),
    }
}

/// What `mk model glb ...` says, or why it failed.
fn made(argv: &[String], more: &[&OsStr]) -> Answer<Vec<u8>> {
    let r = output(mk()?.args(argv).args(more))?;
    if r.status.success() {
        return Ok(r.stdout);
    }
    let (said, err) = (String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    let told = pyjson::loads(&r.stdout).ok().and_then(|v| v["error"].as_str().map(str::to_owned));
    let why = told.unwrap_or_else(|| tail(if err.is_empty() { &said } else { &err }, 800).to_owned());
    refuse(500, format_args!("mk model glb failed: {why}"))
}

/// Keeps a picture of the 3D viewer as a view of the review, so it can be drawn on; answers the picture as the page draws
/// pictures.
fn snapshot(site: &Site, q: &Query, b: &Value) -> Answer {
    let path = review_path(site, q)?;
    let Some(("image/png", Some(png))) = data_url(str_of(b, "png")) else {
        return refuse(400, "a view is a PNG data URL");
    };
    let mut meta = serde_json::Map::new();
    for k in ["model", "label", "question", "camera"] {
        if let Some(v) = b.get(k) {
            meta.insert(k.to_owned(), v.clone());
        }
    }
    let mut v = review::add_view(&path, &png, &meta.into()).map_err(wrong)?;
    let at = path_of(&v, "path");
    site.allow(at.parent().unwrap_or(&at));
    v["url"] = json!(file_url(&at));
    Ok(v)
}
