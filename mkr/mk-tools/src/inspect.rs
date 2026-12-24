//! `mk inspect`: describe models (rig.json) and motions (tempo, energy, travel).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use mk_base::config::{expand, resolve};
use mk_base::pyjson::Repr;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::common::{CHECK_FAILED, emit, ended, ending, head, name, round, stem, text, usage, words};
use crate::describe;

const HELP: &str = "\
Describe MMD models and motions.

A model (.pmx/.pmd) is imported into an empty scene and described as rig.json (docs/design.md: Model description):
standard bones mapped to semantic names, fingers, physics chains with their families, collision bodies, expressions,
measurements and known quirks. A motion (.vmd) gets frames, tracks, tempo (bpm, beat phase), energy and travel.
`mk assets add --kind model` does the same and registers the model, which is what a project's [[cast]] asset uses.

Examples:
  mk inspect model.pmx                         # print a summary, write <assets>/rigs/<folder>__<file>.rig.json
  mk inspect model.pmx --full                  # print the whole rig.json
  mk inspect models/**/*.pmx --jobs 6          # many models in parallel
  mk inspect dance.vmd
";

/// describe models (rig.json) and motions
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// models (.pmx/.pmd) and motions (.vmd)
    #[arg(value_name = "FILE", required = true)]
    pub paths: Vec<PathBuf>,
    /// rig.json path (one model) or folder (several)
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,
    /// models described at once
    #[arg(long, default_value_t = 1)]
    pub jobs: usize,
    /// import scale (default 0.08: 1 MMD unit = 8 cm)
    #[arg(long, default_value_t = 0.08)]
    pub scale: f64,
    /// print the full description, not a summary
    #[arg(long)]
    pub full: bool,
    /// do not write rig.json files
    #[arg(long)]
    pub no_write: bool,
}

/// A motion's description, its path first.
fn motion(p: &PathBuf) -> Result<Value> {
    let mut out = serde_json::Map::new();
    out.insert("path".into(), json!(p));
    if let Value::Object(o) = serde_json::to_value(mk_build::vmd::read(p)?.analyse())? {
        out.extend(o);
    }
    Ok(Value::Object(out))
}

/// A model's `rig.json`: where `--out` says, or in the assets' `rigs`.
fn place(p: &Path, args: &Args, many: bool) -> Result<PathBuf> {
    let folder = p.parent().map(name).unwrap_or_default();
    let said = words(&format!("{folder}__{}", stem(p)));
    let slug = head(&said, 120);
    let file = format!("{}.rig.json", if slug.is_empty() { "model" } else { slug });
    Ok(match &args.out {
        Some(o) => {
            let o = expand(o);
            if many || o.is_dir() { o.join(file) } else { o }
        }
        None => mk_base::config::load()?.assets.join("rigs").join(file),
    })
}

/// A model described: its summary (or the whole) after its path, its file and how long it took.
fn model(p: &Path, args: &Args, many: bool) -> Result<Value> {
    let start = Instant::now();
    let rig = describe::describe(p, args.scale)?;
    let out = if args.no_write { None } else { Some(describe::keep(&rig, &place(p, args, many)?)?) };
    let seconds = round(start.elapsed().as_secs_f64(), 2);
    let mut said = json!({"path": p, "rig_json": out, "seconds": seconds});
    let rest = if args.full { rig } else { describe::summary(&rig) };
    if let (Value::Object(o), Value::Object(rest)) = (&mut said, rest) {
        o.extend(rest);
    }
    Ok(said)
}

pub fn run(args: Args) -> Result<()> {
    let mut files = Vec::with_capacity(args.paths.len());
    for p in &args.paths {
        let p = expand(p);
        if !p.exists() {
            return Err(usage(format_args!("{} does not exist", p.display())));
        }
        files.push(resolve(p));
    }
    let is = |p: &PathBuf, kinds: &[&str]| kinds.contains(&ending(p).as_str());
    let other: Vec<String> = files.iter().filter(|p| !is(p, &["pmx", "pmd", "vmd"])).map(|p| text(p)).collect();
    if !other.is_empty() {
        return Err(usage(format_args!("unsupported files: {}", other.repr())));
    }
    let (motions, models): (Vec<&PathBuf>, Vec<&PathBuf>) = files.iter().partition(|p| is(p, &["vmd"]));
    let (mut results, mut failed) = (Vec::new(), Vec::new());
    let mut said: Vec<Result<Value>> = motions.par_iter().map(|p| motion(p)).collect();
    for some in models.chunks(args.jobs.max(1)) {
        said.par_extend(some.par_iter().map(|p| model(p, &args, models.len() > 1)));
    }
    for (p, r) in motions.iter().chain(&models).zip(said) {
        match r {
            Ok(v) => results.push(v),
            Err(e) => failed.push(json!({"path": p, "error": format!("{e:#}")})),
        }
    }
    match results.as_slice() {
        [one] if failed.is_empty() => emit(one)?,
        _ => emit(&json!({"inspected": results.len(), "failed": failed, "results": results}))?,
    }
    ended(if failed.is_empty() { 0 } else { CHECK_FAILED })
}
