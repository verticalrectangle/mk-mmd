//! The asset registry (docs/design.md: Asset registry), `<assets>/registry.json`: one entry per model, motion, prop, audio
//! file, vehicle or reference clip. Entries record where an asset lives and what its license asks for; mk never guesses a
//! license: scanned entries keep the author's readme paths and are marked `unreviewed` until a person (or an agent that read
//! the readme) fills in license, restrictions and credit. And `mk assets`, which keeps it.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::Subcommand;
use mk_base::config;
use mk_base::pyjson::{self, Repr};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::common::{
    CHECK_FAILED, KEPT, OrUsage, ProjectArg, emit, ended, ending, head, name, read, splitlines, stem, text, truthy, usage,
    walk, words, write,
};
use crate::{credits, describe};

pub const KINDS: [&str; 9] = ["model", "motion", "prop", "vehicle", "audio", "reference", "texture", "font", "other"];
pub const FIELDS: [&str; 14] = [
    "slug", "kind", "path", "name", "author", "author_url", "source_url", "license", "restrictions", "credit", "rig", "tags",
    "readmes", "extra",
];
const README_EXT: [&str; 5] = ["txt", "md", "html", "htm", "rtf"];
const LICENSE_WORDS: [&str; 17] = [
    "規約", "禁止", "クレジット", "著作", "配布", "改変", "license", "licence", "credit", "terms", "prohibit", "commercial",
    "redistribut", "r-18", "r18", "政治", "宗教",
];
/// The folders under an asset its readmes are looked for in: packs often keep them in one of their own.
const README_DEPTH: usize = 2;

pub fn slugify(said: &str) -> String {
    let s = words(said).to_lowercase();
    let s = head(&s, 80);
    if s.is_empty() { "asset".to_owned() } else { s.to_owned() }
}

/// A readme's text: authors write UTF-8, UTF-16, Shift JIS and EUC.
pub fn read_text(p: &Path) -> Result<String> {
    let raw = read(p)?;
    if raw.starts_with(b"\xff\xfe") {
        return Ok(encoding_rs::UTF_16LE.decode(&raw).0.into_owned());
    }
    if raw.starts_with(b"\xfe\xff") {
        return Ok(encoding_rs::UTF_16BE.decode(&raw).0.into_owned());
    }
    let plain = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&raw);
    if let Ok(s) = std::str::from_utf8(plain) {
        return Ok(s.to_owned());
    }
    let strict = |e: &'static encoding_rs::Encoding| e.decode_without_bom_handling_and_without_replacement(&raw);
    let known = strict(encoding_rs::SHIFT_JIS).or_else(|| strict(encoding_rs::EUC_JP));
    Ok(known.unwrap_or_else(|| String::from_utf8_lossy(&raw)).into_owned())
}

/// Readme-like text files next to an asset, in its subfolders and in its parent folders up to `stop`.
pub fn find_readmes(path: &Path, stop: Option<&Path>) -> Vec<PathBuf> {
    let p = config::resolve(path);
    let here = if p.is_file() { p.parent().unwrap_or(&p) } else { &p };
    let stop = stop.map_or_else(|| here.to_owned(), config::resolve);
    let readme = |f: &PathBuf| README_EXT.contains(&ending(f).as_str());
    let depth = |d: &Path| d.strip_prefix(here).map_or(0, |r| r.components().count());
    let mut out: Vec<PathBuf> = walk(here, &|d| depth(d) <= README_DEPTH).into_iter().filter(readme).collect();
    for d in here.ancestors().skip(1) {
        if here == stop {
            break;
        }
        out.extend(walk(d, &|_| false).into_iter().filter(readme));
        if d == stop {
            break;
        }
    }
    out
}

/// Lines of a readme that talk about terms of use (for review; never interpreted).
pub fn license_lines(path: &Path) -> Result<Vec<String>> {
    let said = read_text(path)?;
    let about = |l: &&str| {
        let low = l.to_lowercase();
        LICENSE_WORDS.iter().any(|w| low.contains(w))
    };
    Ok(splitlines(&said).into_iter().map(str::trim).filter(about).take(12).map(|l| head(l, 200).to_owned()).collect())
}

pub type Entry = Map<String, Value>;

/// A field of an entry that is text and not empty.
pub fn word<'a>(e: &'a Entry, key: &str) -> Option<&'a str> {
    e.get(key).and_then(Value::as_str).filter(|s| !s.is_empty())
}

pub struct Registry {
    pub root: PathBuf,
    pub path: PathBuf,
    pub entries: Vec<Entry>,
}

impl Registry {
    pub fn open(root: &Path) -> Result<Registry> {
        let root = config::expand(root);
        let path = root.join("registry.json");
        let entries = if path.exists() { serde_json::from_value(pyjson::read(&path)?)? } else { Vec::new() };
        Ok(Registry { root, path, entries })
    }

    /// The configured one.
    pub fn load() -> Result<Registry> {
        Registry::open(&config::load()?.assets)
    }

    pub fn save(&self) -> Result<()> {
        crate::common::make_dir(&self.root)?;
        let tmp = self.path.with_extension("tmp");
        write(&tmp, pyjson::dumps(&self.entries, KEPT)?)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    fn at(&self, slug: &str) -> Result<usize> {
        match self.entries.iter().position(|e| word(e, "slug") == Some(slug)) {
            Some(i) => Ok(i),
            None => bail!("no asset {} in {}", slug.repr(), self.path.display()),
        }
    }

    pub fn get(&self, slug: &str) -> Result<&Entry> {
        self.at(slug).map(|i| &self.entries[i])
    }

    pub fn find_path(&self, path: &Path) -> Option<&Entry> {
        let p = text(&config::resolve(path));
        self.entries.iter().find(|e| word(e, "path") == Some(&p))
    }

    /// Adds an entry, its empty fields left out, or puts it in the place of the one with its slug.
    pub fn add(&mut self, entry: Entry, replace: bool) -> Result<&Entry> {
        let empty = |v: &Value| v.is_null() || v.as_str() == Some("") || v.as_array().is_some_and(Vec::is_empty);
        let mut entry: Entry =
            entry.into_iter().filter(|(k, v)| FIELDS.contains(&k.as_str()) && !empty(v)).collect();
        if !word(&entry, "kind").is_some_and(|k| KINDS.contains(&k)) {
            bail!("kind must be one of ({})", KINDS.map(|k| k.repr()).join(", "));
        }
        if let Some(p) = word(&entry, "path").map(config::resolve) {
            entry["path"] = json!(p);
        }
        if !entry.contains_key("slug") {
            let named = word(&entry, "name").map(str::to_owned);
            let slug = slugify(&named.unwrap_or_else(|| stem(Path::new(word(&entry, "path").unwrap_or("asset")))));
            entry.insert("slug".into(), json!(slug));
        }
        let slug = word(&entry, "slug").unwrap_or_default().to_owned();
        let i = match self.at(&slug) {
            Ok(_) if !replace => bail!("asset {} exists (use --replace or `mk assets set`)", slug.repr()),
            Ok(i) => {
                self.entries[i] = entry;
                i
            }
            Err(_) => {
                self.entries.push(entry);
                self.entries.len() - 1
            }
        };
        Ok(&self.entries[i])
    }

    /// Sets fields of an entry; one set to nothing is removed.
    pub fn update(&mut self, slug: &str, fields: Entry) -> Result<&Entry> {
        let i = self.at(slug)?;
        for (k, v) in fields {
            if !FIELDS.contains(&k.as_str()) {
                bail!("unknown field {} (fields: {})", k.repr(), FIELDS.join(", "));
            }
            if v.is_null() {
                self.entries[i].shift_remove(&k);
            } else {
                self.entries[i].insert(k, v);
            }
        }
        Ok(&self.entries[i])
    }

    pub fn remove(&mut self, slug: &str) -> Result<Entry> {
        self.at(slug).map(|i| self.entries.remove(i))
    }

    pub fn rig_path(&self, slug: &str) -> Result<PathBuf> {
        let e = self.get(slug)?;
        match word(e, "rig") {
            Some(r) => Ok(self.root.join(r)),
            None => bail!(
                "asset {} has no rig.json (run `mk inspect {}` or `mk assets add`)",
                slug.repr(),
                word(e, "path").unwrap_or("None")
            ),
        }
    }
}

// ----------------------------------------------------------------------------------------------------- the command
const HELP: &str = "\
Keep track of every asset a project uses: where it lives, who made it and what its license asks for.

The registry is <assets>/registry.json (MK_ASSETS, default ~/mk-assets). Adding a model also inspects it and stores
its rig.json under <assets>/rigs/. mk never guesses a license: new entries are `unreviewed` and keep the paths of
the author's readme files; read them (`mk assets show SLUG --terms` prints the lines about terms of use) and fill in
license, restrictions and credit with `mk assets set`. `mk assets credits` fails (exit 1) while anything used is
unreviewed or has neither an author nor a credit line. Kinds: model, motion, prop, vehicle, audio, reference,
texture, font, other. Registry slugs are what mk.toml refers to: [[cast]] asset, [[motion.<cast>]] vmd, [[prop]] card,
[[text]] font, [[fx]] clip (footage and video stickers; `mk ref footage` registers Pexels videos), [[set]] image (a
photo_world's photo), [credits] assets.

Examples:
  mk assets add ~/models/my_model/my_model.pmx --kind model --slug my_model --author NAME
  mk assets scan ~/models --kind model --jobs 6
  mk assets show my_model --terms
  mk assets set my_model license=\"NAME terms of use (readme)\" credit=\"Model: NAME\" restrictions=\"no commercial use\"
  mk assets credits --out CREDITS.md               # in a project: its cast, footage clips, photo worlds, [credits] assets
";

/// asset registry and credits
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(Subcommand, Debug)]
pub enum Action {
    /// register one file
    Add(Add),
    /// register every model (.pmx/.pmd) or motion (.vmd) under a folder
    Scan {
        /// searched recursively; files already in the registry are skipped
        folder: PathBuf,
        /// which files to register
        #[arg(long, value_parser = ["model", "motion"])]
        kind: String,
        /// comma list added to every new entry
        #[arg(long)]
        tags: Option<String>,
        /// models or motions read at once (default 4)
        #[arg(long, default_value_t = 4)]
        jobs: usize,
    },
    /// list entries
    List {
        /// only this kind
        #[arg(long, value_parser = KINDS)]
        kind: Option<String>,
        /// only entries with this tag
        #[arg(long)]
        tag: Option<String>,
    },
    /// one entry
    Show {
        /// registry key
        slug: String,
        /// print readme lines about terms of use
        #[arg(long)]
        terms: bool,
    },
    /// update fields: field=value ... (tags as a,b; empty value removes)
    Set {
        /// registry key
        slug: String,
        /// field=value, one or more: name author author_url source_url license restrictions credit tags (a,b) rig path extra
        /// (a JSON object merged over the entry's extra, a null removing its key: a sprite's googly-eye anchors,
        /// extra={"eyes": {...}}); an empty value removes the field
        #[arg(required = true)]
        fields: Vec<String>,
    },
    /// remove an entry (files are not touched)
    Rm {
        /// registry key
        slug: String,
    },
    /// credits for a project's assets (cast + [credits] assets) or given slugs
    Credits {
        /// registry keys (default: the project's cast and [credits] assets)
        slugs: Vec<String>,
        /// write the markdown here
        #[arg(long)]
        out: Option<PathBuf>,
        #[command(flatten)]
        project: ProjectArg,
    },
}

#[derive(clap::Args, Debug)]
pub struct Add {
    /// the asset: a .pmx/.pmd model, a .vmd motion, an audio, font or texture file, or for a prop a model, a card .json or a
    /// folder holding a card.json
    pub path: PathBuf,
    /// what the asset is
    #[arg(long, value_parser = KINDS)]
    pub kind: String,
    /// registry key (default: the model's English name, else <folder>_<file stem>)
    #[arg(long)]
    pub slug: Option<String>,
    /// display name (default: the model's own name)
    #[arg(long)]
    pub name: Option<String>,
    /// who made it
    #[arg(long)]
    pub author: Option<String>,
    /// where it was published (stored as source_url)
    #[arg(long)]
    pub url: Option<String>,
    /// license summary (default: unreviewed)
    #[arg(long)]
    pub license: Option<String>,
    /// what the terms forbid or require
    #[arg(long)]
    pub restrictions: Option<String>,
    /// the line the credits print (default: name / author)
    #[arg(long)]
    pub credit: Option<String>,
    /// comma list
    #[arg(long)]
    pub tags: Option<String>,
    /// look for readme files up to this folder (default: two levels up)
    #[arg(long)]
    pub readme_root: Option<PathBuf>,
    /// replace an entry with the same slug
    #[arg(long)]
    pub replace: bool,
    /// models: do not build rig.json now
    #[arg(long)]
    pub no_inspect: bool,
}

fn tags(said: Option<&str>) -> Option<Vec<&str>> {
    said.filter(|s| !s.is_empty()).map(|s| s.split(',').map(str::trim).filter(|t| !t.is_empty()).collect())
}

/// The entry of the file an `add` names; a model's description goes to `root`/rigs.
fn entry(a: &Add, root: &Path) -> Result<Entry> {
    let path = config::resolve(&a.path);
    if !path.exists() {
        bail!("{} does not exist", path.display());
    }
    let two_up = path.ancestors().skip(1).take(2).last().map(Path::to_owned);
    let readmes = find_readmes(&path, a.readme_root.as_deref().or(two_up.as_deref()));
    let folder = path.parent().map(name).unwrap_or_default();
    let by_place = || format!("{folder}_{}", stem(&path));
    let mut said_slug = a.slug.clone().filter(|s| !s.is_empty());
    let mut title = a.name.clone().filter(|s| !s.is_empty());
    let mut kept = None;
    let extra = match a.kind.as_str() {
        "model" if !a.no_inspect => {
            let rig = describe::describe(&path, describe::SCALE)?;
            let english = rig["source"]["name_e"].as_str().filter(|s| !s.is_empty()).map(str::to_owned);
            let slug = said_slug.take().unwrap_or_else(|| slugify(&english.unwrap_or_else(by_place)));
            let file = format!("rigs/{slug}.rig.json");
            describe::keep(&rig, &root.join(&file))?;
            let chains = rig["chains"].as_array().into_iter().flatten();
            let families: BTreeSet<&str> = chains.filter_map(|c| c["family"].as_str()).collect();
            let extra = json!({"height_m": rig["measure"].get("top"), "families": families,
                               "quirks": rig["quirks"].as_array().map_or(0, Vec::len)});
            title = title.or_else(|| describe::title(&rig).as_str().map(str::to_owned));
            (said_slug, kept) = (Some(slug), Some(file));
            Some(extra)
        }
        "motion" if ending(&path) == "vmd" => {
            let got = mk_build::vmd::read(&path)?.analyse();
            let v = serde_json::to_value(&got)?;
            Some(json!({"frames": v["frames"], "bpm": v["tempo"]["bpm"], "in_place": v["travel"]["in_place"],
                        "camera_keys": v["camera_keys"]}))
        }
        _ => None,
    };
    let slug = said_slug.unwrap_or_else(|| slugify(&by_place()));
    let license = a.license.as_deref().filter(|s| !s.is_empty()).unwrap_or("unreviewed");
    let mut v = json!({"kind": a.kind, "path": path, "slug": slug, "name": title, "author": a.author, "source_url": a.url,
                   "license": license, "restrictions": a.restrictions, "credit": a.credit,
                   "tags": tags(a.tags.as_deref()), "readmes": readmes});
    if let Some(file) = kept {
        v["rig"] = json!(file);
    }
    v["extra"] = json!(extra);
    Ok(v.as_object().cloned().unwrap_or_default())
}

/// `extra=JSON`: the object's keys merged over an entry's `extra` (a null removes its key); nothing when none are left.
fn extra(old: Option<&Value>, said: &str) -> Result<Value> {
    let new = match pyjson::loads(said.as_bytes()) {
        Ok(Value::Object(o)) => o,
        Ok(_) => bail!("extra={}: a JSON object, its keys merged over the entry's extra", said.repr()),
        Err(e) => bail!("extra={}: not JSON ({e})", said.repr()),
    };
    let mut out = old.and_then(Value::as_object).cloned().unwrap_or_default();
    for (k, v) in new {
        if v.is_null() {
            out.shift_remove(&k);
        } else {
            out.insert(k, v);
        }
    }
    Ok(if out.is_empty() { Value::Null } else { Value::Object(out) })
}

pub fn run(args: Args) -> Result<()> {
    let mut reg = Registry::load().or_usage()?;
    match args.action {
        Action::Add(a) => {
            let e = entry(&a, &reg.root).and_then(|e| reg.add(e, a.replace).cloned()).or_usage()?;
            reg.save()?;
            emit(&e)
        }
        Action::Scan { folder, kind, tags, jobs } => scan(reg, &folder, &kind, tags, jobs),
        Action::List { kind, tag } => {
            let tagged = |e: &Entry, t: &str| e.get("tags").and_then(Value::as_array).is_some_and(|a| a.iter().any(|x| x == t));
            let rows: Vec<Value> = reg
                .entries
                .iter()
                .filter(|e| kind.as_deref().is_none_or(|k| word(e, "kind") == Some(k)))
                .filter(|e| tag.as_deref().is_none_or(|t| tagged(e, t)))
                .map(|e| ["slug", "kind", "name", "author", "license"].iter().map(|k| (*k, e.get(*k))).collect::<Vec<_>>())
                .map(|row| Value::Object(row.into_iter().map(|(k, v)| (k.to_owned(), v.cloned().unwrap_or_default())).collect()))
                .collect();
            emit(&rows)
        }
        Action::Show { slug, terms } => {
            let mut e = reg.get(&slug).or_usage()?.clone();
            if terms {
                let mut said = Map::new();
                for r in e.get("readmes").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
                    if Path::new(r).exists() {
                        said.insert(r.to_owned(), json!(license_lines(Path::new(r))?));
                    }
                }
                e.insert("terms".into(), said.into());
            }
            emit(&e)
        }
        Action::Set { slug, fields } => {
            let mut new = Map::new();
            for kv in &fields {
                let (k, v) = kv.split_once('=').ok_or_else(|| usage(format_args!("{}: use field=value", kv.repr())))?;
                let v = match k {
                    _ if v.is_empty() => Value::Null,
                    "extra" => extra(reg.get(&slug).or_usage()?.get("extra"), v).or_usage()?,
                    "tags" => json!(tags(Some(v))),
                    _ => json!(v),
                };
                new.insert(k.to_owned(), v);
            }
            let e = reg.update(&slug, new).or_usage()?.clone();
            reg.save()?;
            emit(&e)
        }
        Action::Rm { slug } => {
            let e = reg.remove(&slug).or_usage()?;
            reg.save()?;
            emit(&e)
        }
        Action::Credits { slugs, out, project } => {
            let (slugs, lines) = if slugs.is_empty() {
                credits::project_credits(&project.need()?, &reg)
            } else {
                (slugs, Vec::new())
            };
            if slugs.is_empty() && lines.is_empty() {
                return Err(usage(
                    "no assets: give slugs, or list them in the project's cast / [credits] assets / lines",
                ));
            }
            let (said, problems) = credits::credits_text(&reg, &slugs, &lines).or_usage()?;
            if let Some(out) = &out {
                write(out, format!("{said}\n"))?;
            }
            emit(&json!({"assets": slugs, "lines": lines.len(), "out": out, "problems": problems,
                         "text": if out.is_some() { None } else { Some(&said) }}))?;
            ended(if problems.is_empty() { 0 } else { CHECK_FAILED })
        }
    }
}

fn scan(mut reg: Registry, folder: &Path, kind: &str, tags: Option<String>, jobs: usize) -> Result<()> {
    let wanted: &[&str] = if kind == "model" { &["pmx", "pmd"] } else { &["vmd"] };
    let mut files = walk(&config::expand(folder), &|_| true);
    files.retain(|f| wanted.contains(&ending(f).as_str()));
    let known: HashSet<&str> = reg.entries.iter().filter_map(|e| word(e, "path")).collect();
    let new: Vec<&PathBuf> = files.iter().filter(|f| !known.contains(text(&config::resolve(f)).as_str())).collect();
    let one = |path: &&PathBuf| {
        let a = Add {
            path: path.to_path_buf(),
            kind: kind.to_owned(),
            tags: tags.clone(),
            slug: None,
            name: None,
            author: None,
            url: None,
            license: None,
            restrictions: None,
            credit: None,
            readme_root: None,
            replace: false,
            no_inspect: false,
        };
        entry(&a, &reg.root)
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(jobs.max(1)).build()?;
    let made: Vec<Result<Entry>> = pool.install(|| new.par_iter().map(one).collect());
    let mut slugs: HashSet<String> = reg.entries.iter().filter_map(|e| word(e, "slug")).map(str::to_owned).collect();
    let (mut failed, already, mut added) = (Vec::new(), files.len() - new.len(), 0);
    for (path, e) in new.iter().zip(made) {
        let mut e = match e {
            Ok(e) => e,
            Err(e) => {
                let said = format!("{e:#}");
                failed.push(json!({"path": path, "error": said.lines().next()}));
                continue;
            }
        };
        let base = word(&e, "slug").unwrap_or_default().to_owned();
        let numbered = std::iter::once(base.clone()).chain((2..).map(|n| format!("{base}_{n}")));
        let slug = numbered.into_iter().find(|s| !slugs.contains(s)).unwrap_or(base);
        e.insert("slug".into(), json!(slug));
        reg.add(e, false).or_usage()?;
        slugs.insert(slug);
        added += 1;
    }
    reg.save()?;
    emit(&json!({"found": files.len(), "already": already, "added": added, "failed": failed}))?;
    ended(if failed.is_empty() { 0 } else { CHECK_FAILED })
}

/// Whether an entry's readmes are all there is to review: `license` still says so.
pub fn unreviewed(e: &Entry) -> bool {
    !e.get("license").is_some_and(truthy) || word(e, "license") == Some("unreviewed")
}
