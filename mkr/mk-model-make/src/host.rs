//! What the parts' shape files ask of the driver.

use crate::reads::{Noted, merged, watched};
use crate::{keep, plan, value, words};
use image::RgbaImage;
use mk_model_core::part::{Part, Texture};
use mk_model_core::reads::Reads;
use mk_model_core::spec::Spec;
use mk_model_out::partcache::PartCache;
use mk_shape::host::maker;
use mk_shape::lang::array::{Array, Kind};
use mk_shape::lang::classes::Class;
use mk_shape::lang::{Call, Handle, Host, Res, Value, Vm, error, value_error};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

include!(concat!(env!("OUT_DIR"), "/parts.rs"));

static WORDS: LazyLock<Vec<&str>> =
    LazyLock::new(|| ["begun", "classes", "made", "made_before", "merged", "tell", "texture", "texture_of", "under"].into_iter().chain(maker::FUNCTIONS.iter().copied()).chain(words::names()).collect());

pub struct Maker<'a> {
    /// As it was loaded, and with `[proportions]` made.
    spec: &'a Spec,
    set: Spec,
    tables: Value,
    seed: u64,
    /// What is read of `tables`: by the part being made, and by all.
    reads: Noted,
    pub read: Reads,
    /// The spec's own files, and those that were read.
    folder: Option<PathBuf>,
    files: Vec<PathBuf>,
    /// What the infos' objects are of.
    classes: Vec<Rc<Class>>,
    cache: Option<&'a PartCache>,
    /// The parts' keys so far; each hangs on those before it.
    keys: Vec<String>,
    now: Option<Now>,
    /// What stopped the build, where it was no mistake in a file.
    pub stopped: Option<anyhow::Error>,
    pub parts: Vec<Part>,
    pub took: Vec<Duration>,
    pub cached: Vec<bool>,
}

/// The part being made.
struct Now {
    name: String,
    since: Instant,
    textures: Vec<Texture>,
    notes: Vec<String>,
}

fn build_error(e: impl std::fmt::Display) -> Box<mk_shape::lang::Error> {
    error("BuildError", format!("{e:#}"))
}

/// Pixels as a texture holds them: whole numbers 0..255 or real ones 0..1, one, three or four of them each.
pub fn picture(a: &Array) -> Option<RgbaImage> {
    let (h, w, n) = match a.shape() {
        [h, w] => (*h, *w, 1),
        [h, w, n @ (1 | 3 | 4)] => (*h, *w, *n),
        _ => return None,
    };
    let v: Vec<u8> = match a.kind() {
        Kind::Int => a.to_ints().into_iter().map(|v| v as u8).collect(),
        _ => a.to_floats().into_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8).collect(),
    };
    let v = match n {
        4 => v,
        3 => v.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, 255]).collect(),
        _ => v.into_iter().flat_map(|v| [v, v, v, 255]).collect(),
    };
    RgbaImage::from_raw(w as u32, h as u32, v)
}

impl<'a> Maker<'a> {
    pub fn new(spec: &'a Spec, set: Spec, seed: u64, cache: Option<&'a PartCache>) -> Maker<'a> {
        let reads = Noted::default();
        let mut read = Reads::default();
        read.look(spec, "proportions.leg_extra");
        Maker {
            tables: watched(&set.tab, &reads),
            spec, set, seed, reads, read, cache,
            folder: plan::folder(spec),
            files: Vec::new(), classes: Vec::new(), keys: Vec::new(), now: None, stopped: None, parts: Vec::new(), took: Vec::new(), cached: Vec::new(),
        }
    }

    /// The part being made; empty between two.
    pub fn at(&self) -> &str {
        self.now.as_ref().map_or("", |n| &n.name)
    }

    fn now(&mut self) -> Res<&mut Now> {
        self.now.as_mut().ok_or_else(|| build_error("no part is being made"))
    }

    /// Where the part being made is kept: hangs on all but what it reads.
    fn chain(&self, cache: &PartCache, name: &str) -> PathBuf {
        let mut own: Vec<_> = self.folder.iter().flat_map(std::fs::read_dir).flatten().flatten().map(|f| f.file_name()).collect();
        own.sort();
        let own: Vec<_> = own.iter().map(|f| f.to_string_lossy()).collect();
        cache.chain(name, self.seed, &self.keys, &own.join("/"))
    }

    fn keep(&mut self, part: Part, reads: Reads, key: String, cached: bool) -> Res<()> {
        let now = self.now.take().ok_or_else(|| build_error("no part is being made"))?;
        self.took.push(now.since.elapsed());
        self.cached.push(cached);
        self.keys.push(key);
        self.read.seen.extend(reads.seen);
        self.read.missed.extend(reads.missed);
        self.read.listed.extend(reads.listed);
        let right = part.check();
        self.parts.push(part);
        right.and_then(|()| plan::check(&self.parts)).map(|_| ()).map_err(|e| self.stop(e))
    }

    fn stop(&mut self, e: anyhow::Error) -> Box<mk_shape::lang::Error> {
        let said = build_error(&e);
        self.stopped = Some(e);
        said
    }

    /// Takes what a part's file gave.
    fn made(&mut self, v: &Value) -> Res<()> {
        let mut part = value::part(v).map_err(|e| self.stop(e))?;
        let now = self.now()?;
        part.textures = std::mem::take(&mut now.textures);
        part.notes = std::mem::take(&mut now.notes);
        let reads = std::mem::take(&mut *self.reads.borrow_mut());
        let kept = self.cache.and_then(|c| Some((c, keep::write(&value::field(v, "info")?)?)));
        let key = match kept {
            Some((c, info)) => c.store(&self.set, &self.chain(c, &part.name), &reads, &self.files, &part, &info),
            None => format!("{:?}", Instant::now()), // no other build has it
        };
        self.keep(part, reads, key, false)
    }

    /// The part being made, where it was kept from a build before.
    fn made_before(&mut self) -> Res<Value> {
        let name = self.now()?.name.clone();
        let Some(cache) = self.cache else { return Ok(Value::None) };
        let Some((key, e)) = cache.find(&self.set, &self.chain(cache, &name)) else { return Ok(Value::None) };
        let Some(info) = keep::read(&e.info, &self.classes) else { return Ok(Value::None) };
        let v = value::made(&e.part, info);
        self.keep(e.part, e.reads, key, true)?;
        Ok(v)
    }

    fn texture(&mut self, stem: &str, pixels: &Value) -> Res<()> {
        if !stem.is_ascii() || stem.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|', ' ']) {
            return Err(build_error(format!("texture name '{stem}': use plain ASCII without spaces or slashes")));
        }
        let a = Array::of(pixels)?;
        let image = picture(&a).ok_or_else(|| value_error(format!("texture {stem}: expected (h, w, 3|4) pixels, got shape {:?}", a.shape())))?;
        let made = &mut self.now()?.textures;
        let file = format!("{stem}.png");
        match made.iter_mut().find(|t| t.file == file) {
            Some(t) => t.image = image,
            None => made.push(Texture { file, image }),
        }
        Ok(())
    }
}

impl Host for Maker<'_> {
    fn functions(&self) -> &[&str] {
        &WORDS
    }

    fn constant(&mut self, name: &str) -> Option<Value> {
        match name {
            "spec" => Some(self.tables.clone()),
            "seed" => Some(Value::Int(self.seed as i64)),
            _ => None,
        }
    }

    fn call(&mut self, _: &mut Vm, name: &str, call: &Call) -> Res<Value> {
        match name {
            "begun" => {
                let name = call.need(0, "name")?.need_str("name")?.to_owned();
                *self.reads.borrow_mut() = Reads::default();
                self.now = Some(Now { name, since: Instant::now(), textures: Vec::new(), notes: Vec::new() });
            }
            "made_before" => return self.made_before(),
            "made" => self.made(call.need(0, "part")?)?,
            "classes" => {
                self.classes = call.args.iter().filter_map(|v| if let Value::Class(c) = v { Some(c.clone()) } else { None }).collect();
            }
            "merged" => return merged(call),
            "tell" => {
                let line = call.need(0, "line")?.text();
                self.now()?.notes.push(line);
            }
            "texture" => {
                let stem = call.need(0, "name")?.need_str("name")?;
                self.texture(stem, call.need(1, "pixels")?)?;
            }
            "texture_of" => {
                let file = call.need(0, "file")?.need_str("file")?;
                let now = self.now.iter().flat_map(|n| &n.textures);
                let made = self.parts.iter().flat_map(|p| &p.textures).chain(now).find(|t| t.file == file);
                let t = made.ok_or_else(|| build_error(format!("no texture {file} was made")))?;
                return Ok(words::pixels(&t.image));
            }
            "under" => {
                let at = self.spec.source(call.need(0, "path")?.need_str("path")?).map_err(build_error)?;
                return Ok(at.to_string().as_str().into());
            }
            _ if let Some(v) = words::call(name, call) => return v,
            _ => return maker::call(name, call)?.ok_or_else(|| error("NameError", format!("{name} is not defined"))),
        }
        Ok(Value::None)
    }

    fn attr(&mut self, of: &Handle, name: &str) -> Res<Option<Value>> {
        Ok(maker::attr(of, name).or_else(|| words::attr(of, name)))
    }

    fn members(&self, of: &Handle) -> Vec<&str> {
        [maker::members(of), words::members(of)].concat()
    }

    fn method(&mut self, _: &mut Vm, of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        match maker::method(of, name, call)? {
            None => words::method(of, name, call),
            v => Ok(v),
        }
    }

    fn source(&mut self, name: &str) -> Option<(String, String)> {
        let own = self.folder.as_ref().map(|f| f.join(name).with_extension("shape"));
        if let Some((p, text)) = own.and_then(|p| std::fs::read_to_string(&p).ok().map(|t| (p, t))) {
            let said = p.display().to_string();
            self.files.push(p);
            return Some((text, said));
        }
        let (_, text) = PARTS.iter().find(|p| p.0 == name)?;
        Some((text.to_string(), format!("parts/{name}.shape")))
    }
}
