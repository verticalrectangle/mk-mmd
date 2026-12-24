//! What `mk render`, `mk post` and `mk look` share: the scene's bake, what a film asks of the program round it, a folder of
//! the run's own.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use mk_base::project::{Output, Project};
use mk_base::pyjson::Repr;
use mk_base::table::truthy;
use mk_build::breathe;
use mk_film::cut::look::fnmatch;
use mk_film::cut::portal::Sprite;
use mk_film::finish::folder::DISK;
use mk_film::finish::{Breath, Eye, Outside, Song, Wanted, clips};
use mk_tools::assets::{Entry, Registry, word};
use mk_tools::common::{OrUsage, usage};
use mk_tools::memory;
use mk_tools::timeline::hits::cached_stems;
use mk_tools::timeline::signal::{SR, mono};
use mkr::bake::Bake;
use serde_json::Value;

/// The asset registry and the stems kept of a project's song, for the effects that show or read them.
#[derive(Default)]
pub struct Around {
    registry: OnceLock<Registry>,
}

impl Around {
    fn registry(&self) -> Result<&Registry> {
        if let Some(r) = self.registry.get() {
            return Ok(r);
        }
        let r = Registry::load()?;
        Ok(self.registry.get_or_init(|| r))
    }
}

/// The file of an entry of the registry.
fn file(reg: &Registry, e: &Entry, what: &str) -> Result<PathBuf> {
    let p = mk_base::config::expand(word(e, "path").unwrap_or_default());
    let p = if p.is_absolute() { p } else { reg.root.join(p) };
    if !p.is_file() {
        bail!("{what}: the asset's file {} does not exist", p.display());
    }
    Ok(p)
}

fn is_picture(p: &Path) -> bool {
    p.extension().is_some_and(|e| ["png", "webp", "tif", "tiff", "jpg", "jpeg"].contains(&e.to_string_lossy().to_lowercase().as_str()))
}

/// The files a path with wildcards names, sorted; a wildcard does not cross a folder, nor match a leading dot unless told.
fn glob(p: &Path) -> Vec<PathBuf> {
    let mut found = vec![PathBuf::new()];
    for part in p.components() {
        let name = part.as_os_str().to_string_lossy();
        if !name.contains(['*', '?', '[']) {
            found.iter_mut().for_each(|f| f.push(part));
            continue;
        }
        let within = |dir: PathBuf| {
            let all = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned());
            let hits = all.filter(|n| fnmatch(n, &name) && (!n.starts_with('.') || name.starts_with('.')));
            hits.map(|n| dir.join(n)).collect::<Vec<_>>()
        };
        found = found.into_iter().flat_map(within).collect();
    }
    found.sort();
    found
}

fn slugs<'a>(entries: impl Iterator<Item = &'a Entry>) -> String {
    let mut out: Vec<&str> = entries.filter_map(|e| word(e, "slug")).collect();
    out.sort_unstable();
    if out.is_empty() { "none".to_owned() } else { out.join(", ") }
}

impl Outside for Around {
    fn asset(&self, what: Wanted, name: Option<&str>) -> Result<PathBuf> {
        let reg = self.registry()?;
        let font = |e: &&Entry| word(e, "kind") == Some("font");
        let video = |e: &&Entry| word(e, "path").is_some_and(|p| clips::is_video(Path::new(p)));
        let named = |n: &str| reg.entries.iter().find(|e| word(e, "slug") == Some(n));
        match (what, name) {
            (Wanted::Font, None) => {
                let mono = |e: &&Entry| {
                    let tags = e.get("tags").and_then(|t| t.as_array()).into_iter().flatten();
                    tags.filter_map(|t| t.as_str()).any(|t| ["mono", "monospace"].contains(&t))
                };
                let e = reg.entries.iter().find(|e| font(e) && mono(e)).with_context(|| {
                    format!("no font tagged `mono` in the asset registry ({}): register a monospace font (mk assets add \
                             FILE --kind font --tags mono) or give the effect a `font`", reg.path.display())
                })?;
                file(reg, e, "the registry's first font tagged mono")
            }
            (Wanted::Font, Some(n)) => {
                let e = named(n).filter(font).with_context(|| {
                    let fonts = slugs(reg.entries.iter().filter(font));
                    format!("font {}: not a font file and not a font in the asset registry (have {fonts})", n.repr())
                })?;
                file(reg, e, &format!("font {}", n.repr()))
            }
            (Wanted::Video, n) => {
                let n = n.unwrap_or_default();
                let e = named(n).with_context(|| {
                    let videos = slugs(reg.entries.iter().filter(video));
                    format!("clip {}: not a video file and not an asset in {} (the videos there: {videos}; `mk ref footage \
                             ID` downloads and registers a Pexels clip)", n.repr(), reg.path.display())
                })?;
                if !video(&e) {
                    bail!("clip {}: the asset's path {} is not a video", n.repr(), word(e, "path").unwrap_or_default());
                }
                file(reg, e, &format!("clip {}", n.repr()))
            }
        }
    }

    fn other_eye(&self, half: &Path) -> Result<Option<(Eye, PathBuf)>> {
        let reg = self.registry()?;
        let Some(said) = reg.find_path(half).and_then(|e| e.get("extra")).and_then(|x| x.get("stereo")) else { return Ok(None) };
        for (key, eye) in [("right", Eye::Right), ("left", Eye::Left)] {
            let Some(name) = said.get(key).and_then(Value::as_str).filter(|n| !n.trim().is_empty()) else { continue };
            let p = reg.root.join(mk_base::config::expand(name));
            if !p.is_file() {
                bail!("photo {}: the other half of its stereograph, {}, does not exist", half.display(), p.display());
            }
            return Ok(Some((eye, p)));
        }
        Ok(None)
    }

    fn sprites(&self, proj: &Project, refs: &[Sprite]) -> Result<Vec<(PathBuf, Option<Value>)>> {
        let eyes = |e: &Entry| e.get("extra").and_then(|x| x.get("eyes")).cloned();
        let picture = |e: &&Entry| word(e, "path").is_some_and(|p| is_picture(Path::new(p)));
        let mut out: Vec<(PathBuf, Option<Value>)> = Vec::new();
        let mut take = |p: PathBuf, eyes: Option<Value>| {
            let p = p.canonicalize().unwrap_or(p);
            if !out.iter().any(|(q, _)| *q == p) {
                out.push((p, eyes));
            }
        };
        for r in refs {
            match r {
                Sprite::Tag { tag } => {
                    let reg = self.registry()?;
                    let has = |e: &&Entry| {
                        let own = e.get("tags").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str);
                        let own: Vec<&str> = own.collect();
                        tag.iter().all(|t| own.contains(&t.as_str()))
                    };
                    let mut hits: Vec<&Entry> = reg.entries.iter().filter(picture).filter(has).collect();
                    hits.sort_by_key(|e| word(e, "slug").unwrap_or_default());
                    if hits.is_empty() {
                        bail!("sprites: no picture in the asset registry ({}) has the tags {}", reg.path.display(), tag.join(", "));
                    }
                    for e in hits {
                        take(file(reg, e, &format!("sprite {}", word(e, "slug").unwrap_or_default().repr()))?, eyes(e));
                    }
                }
                Sprite::Name(n) if n.contains(['/', '\\', '~', '*', '?', '[']) || is_picture(Path::new(n)) => {
                    let p = proj.path(n);
                    let files = if n.contains(['*', '?', '[']) { glob(&p).into_iter().filter(|f| is_picture(f)).collect() } else { vec![p.clone()] };
                    let files: Vec<PathBuf> = files.into_iter().filter(|f| f.is_file()).collect();
                    if files.is_empty() {
                        bail!("sprites: {}: no picture at {}", n.repr(), p.display());
                    }
                    for f in files {
                        let e = self.registry()?.find_path(&f).and_then(eyes);
                        take(f, e);
                    }
                }
                Sprite::Name(n) => {
                    let reg = self.registry()?;
                    let Some(e) = reg.entries.iter().find(|e| word(e, "slug") == Some(n)).filter(picture) else {
                        bail!("sprites: {}: not a picture in the asset registry ({}) and not a file (a sprite is a slug, a file, \
                               a glob or {{tag = ...}})", n.repr(), reg.path.display());
                    };
                    take(file(reg, e, &format!("sprite {}", n.repr()))?, eyes(e));
                }
            }
        }
        Ok(out)
    }

    fn stem(&self, proj: &Project, timeline: &str, stem: &str) -> Result<Song> {
        let path = proj.path(timeline);
        let read = || -> Result<Song> {
            let mut tl = mk_base::pyjson::read(&path)?;
            // like every path of a project, the song's is the project's
            if let Some(song) = tl["audio"]["file"].as_str() {
                tl["audio"]["file"] = proj.path(song).to_string_lossy().into();
            }
            let (stems, _, before) = cached_stems(&tl, &proj.mk_dir()?.join("cache/timeline"))?;
            let stem = stems.get(stem).with_context(|| format!("no stem {}", stem.repr()))?;
            Ok(Song { samples: mono(stem), rate: SR, before })
        };
        read().with_context(|| path.display().to_string())
    }
}

/// `[look] breathe` of a project.
pub fn breath(proj: &Project) -> Result<Option<Breath>> {
    const WHAT: &str = "[look] breathe";
    let look = proj.data.get("look").and_then(toml::Value::as_table);
    let (_, Some(other)) = breathe::palettes(look, WHAT)? else { return Ok(None) };
    let Some(spec) = breathe::spec(look, WHAT)? else { return Ok(None) };
    let (fps, frame0) = (proj.fps, proj.frame0 as f64);
    Ok(Some(Breath { other, mix: Box::new(move |f| breathe::frame_mix(&spec, fps, frame0, f as f64)) }))
}

/// When a project's scene was built, and where it is.
pub fn built(proj: &Project) -> Result<(PathBuf, SystemTime)> {
    let blend = proj.blend.as_ref().ok_or_else(|| usage("no scene: set [project] blend in mk.toml"))?;
    let scene = blend.with_extension("scene");
    // a scene the Python built was finished after its bake, and says in build.json when it was saved
    let saved = |file| scene.join(file).metadata().and_then(|m| m.modified());
    let at = saved("build.json").or_else(|_| saved("scene.json"));
    Ok((scene, at.map_err(|_| usage("no built scene: run `mk build` first"))?))
}

/// The scene's bake, which must be as new as the scene.
pub fn bake(proj: &Project) -> Result<Bake> {
    let (scene, built) = built(proj)?;
    let dir = scene.with_extension("bake");
    let made = dir.join("bake.json").metadata().and_then(|m| m.modified());
    if made.is_ok_and(|t| t < built) {
        return Err(usage(format_args!("the bake {} is older than the scene: run `mk build --bake` (the pictures are drawn \
                                       from it)", dir.display())));
    }
    Bake::open(&dir).or_usage()
}

/// The outputs of a project a command names, all without a name.
pub fn outputs<'a>(proj: &'a Project, names: &[String]) -> Result<Vec<&'a Output>> {
    if names.is_empty() {
        if proj.outputs.is_empty() {
            return Err(usage("no [[output]] in mk.toml"));
        }
        return Ok(proj.outputs.iter().collect());
    }
    names.iter().map(|n| proj.output(n).or_usage()).collect()
}

/// What finishing may keep in memory at once: a quarter of what is free now, four gigabytes at most. Half of it is for the
/// films' videos (mkr_post's clips); the other half is given back, for the numbers handed to mkr-post, which go on to the disk
/// past it, and as much for the frames of videos made ahead of their turn.
pub fn room() -> u64 {
    let all = memory::available().map_or(1 << 30, |free| (free / 4).clamp(512 << 20, 4 << 30));
    mkr_post::fx::clip::keep_within(all as usize / 2);
    all / 2
}

/// A folder for this run's own files, in memory where the system has it, and one on the disk behind its `disk` for what is
/// too much for the memory; gone with the value. Those of runs that were ended half way go first.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Result<Scratch> {
        let memory = Path::new("/dev/shm");
        let at = if memory.is_dir() { memory.to_owned() } else { std::env::temp_dir() };
        let disk = mk_base::config::cache_dir()?.join("scratch");
        memory::sweep(name, [&at, &disk]);
        let nth = {
            static MADE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
        let own = format!("{}{nth}", memory::scratch_prefix(name));
        let (dir, disk) = (at.join(&own), disk.join(&own));
        for d in [&dir, &disk] {
            std::fs::create_dir_all(d).with_context(|| d.display().to_string())?;
        }
        std::os::unix::fs::symlink(&disk, dir.join(DISK)).with_context(|| dir.display().to_string())?;
        Ok(Scratch(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Ok(disk) = std::fs::read_link(self.0.join(DISK)) {
            std::fs::remove_dir_all(disk).ok();
        }
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Said once a run: what of the project's tables the renderer does not look at any more.
pub fn retired(proj: &Project) {
    for (table, key, why) in [("post", "gpu", "every frame is finished on the graphics card"), ("post", "jobs", "one process finishes them")] {
        if proj.data.get(table).and_then(|t| t.get(key)).is_some_and(truthy) {
            eprintln!("mk: [{table}] {key} does nothing any more: {why}");
        }
    }
}
