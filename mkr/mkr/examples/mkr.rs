//! mkr: the scene bake `mk build` writes, drawn on the GPU as Blender's EEVEE Next draws it.
//!
//!   mkr render --bake DIR --output NAME [--frames SPEC] --out DIR [--layers FILE.json] [--samples 64] [--percent 100]
//!              [--motion-blur] [--shutter 0.35] [--params FILE.json] [--threads N]
//!   mkr info --bake DIR [--output NAME]... [--frames SPEC] [--layers FILE.json]
//!   mkr finish --look FILE.look --finish FILE.json
//!   mkr diff --a DIR --b DIR --list FILE --json OUT [--sheets DIR --max-sheets 4]
//!   mkr params
//!
//! `--layers` is a request for the layers mk render writes beside the frames (mkr/mkr/src/layers.rs). Each command
//! prints one JSON report on stdout; progress and diagnostics go to stderr.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::json;

use mkr::bake::Bake;
use mkr::frames::parse_spec;
use mkr::gpu::Gpu;
use mkr::info::info;
use mkr::layers::Request;
use mkr::looks_gpu::LookCounts;
use mkr::params::Params;
use mkr::run::{Draw, Host};

#[derive(Parser)]
#[command(name = "mkr", about = "mk-mmd's renderer: the scene bake drawn on the GPU at EEVEE parity")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Draw frames of one output as 8-bit RGB PNGs, OUT/<frame:05>.png, and the layers a request asks for beside them.
    Render {
        #[arg(long)]
        bake: PathBuf,
        #[arg(long)]
        output: String,
        /// Blender frames: a, a:b (inclusive), a:b:step, joined by commas (none: only the request's layers).
        #[arg(long)]
        frames: Option<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        samples: u32,
        #[arg(long, default_value_t = 100)]
        percent: u32,
        #[arg(long)]
        motion_blur: bool,
        /// Motion blur shutter in frames, centred on the frame.
        #[arg(long, default_value_t = 0.35)]
        shutter: f32,
        /// Tunables for hill climbing (`mkr params` lists them).
        #[arg(long)]
        params: Option<PathBuf>,
        /// PNG writer threads.
        #[arg(long)]
        threads: Option<usize>,
        /// The layers to draw (mk render writes the request: layers.rs).
        #[arg(long)]
        layers: Option<PathBuf>,
    },
    /// Which frames of each output mkr draws, why Blender must draw the others, and what mkr cannot draw; with
    /// `--layers`, the same for every layer the request lists.
    Info {
        #[arg(long)]
        bake: PathBuf,
        #[arg(long)]
        output: Vec<String>,
        #[arg(long)]
        frames: Option<String>,
        #[arg(long)]
        layers: Option<PathBuf>,
    },
    /// Finish a vector look's pass file (looks.rs) in its cut-out paper or its pencil on the GPU, as `mkr render`
    /// finishes the look jobs its request's looks list under `finish` (cutout.rs, sketch.rs): the job's PNG written where
    /// the record says.
    Finish {
        /// The pass file.
        #[arg(long)]
        look: PathBuf,
        /// The job's finish record (JSON).
        #[arg(long)]
        finish: PathBuf,
    },
    /// Compare the files a list names in two folders of frames and layers (diff.rs): the pixels changed, the largest
    /// difference, the box; with `--sheets`, a before|after sheet of each tag's most changed files. The report is
    /// written to `--json` and printed.
    Diff {
        /// The folder before (the baseline).
        #[arg(long)]
        a: PathBuf,
        /// The folder after.
        #[arg(long)]
        b: PathBuf,
        /// Paths relative to both folders, one a line; a tab and a tag after one puts it on that tag's sheet.
        #[arg(long)]
        list: PathBuf,
        #[arg(long)]
        json: PathBuf,
        /// Where the sheets go, `<tag>.png`.
        #[arg(long)]
        sheets: Option<PathBuf>,
        /// The most changed files a sheet shows.
        #[arg(long, default_value_t = 4)]
        max_sheets: usize,
    },
    /// The tunables `--params` takes, with their defaults.
    Params,
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.cmd {
        Cmd::Render { bake, output, frames, out, samples, percent, motion_blur, shutter, params, threads, layers } => {
            Params::load(params.as_deref()).and_then(|params| {
                let layers = layers.map(|p| Request::load(&p)).transpose()?;
                let shutter = motion_blur.then_some(shutter);
                mkr::run::draw(Draw { bake: Bake::open(&bake)?, output, frames, out, samples, percent, shutter, params, threads, layers },
                               Host::default())
            })
        }
        Cmd::Info { bake, output, frames, layers } => run_info(bake, output, frames, layers),
        Cmd::Finish { look, finish } => run_finish(look, finish),
        Cmd::Diff { a, b, list, json, sheets, max_sheets } => run_diff(a, b, list, json, sheets, max_sheets),
        Cmd::Params => serde_json::to_value(Params::default()).map_err(Into::into),
    };
    match result {
        Ok(v) => println!("{v}"),
        Err(e) => {
            eprintln!("mkr: {e:#}");
            std::process::exit(1);
        }
    }
}

/// `mkr finish`: one pass file finished on the GPU (cutout_gpu.rs, sketch_gpu.rs), its frame written where its record
/// says.
fn run_finish(look: PathBuf, finish: PathBuf) -> Result<serde_json::Value> {
    let t0 = Instant::now();
    let text = std::fs::read(&finish).with_context(|| format!("cannot read {}", finish.display()))?;
    let fin: mkr::looks::Finish = serde_json::from_slice(&text).with_context(|| format!("{}", finish.display()))?;
    let read = mkr::looks::read_passes(&look)?;
    let gpu = Gpu::new()?;
    let t1 = Instant::now();
    let mut counts = LookCounts::default();
    let (w, h, rgba) = match &fin {
        mkr::looks::Finish::Cutout(f) => {
            mkr::cutout_gpu::CutoutKit::new(&gpu)?.finish(&gpu, &mkr::cutout::Passes::of(&read)?, f, &mut counts)?
        }
        mkr::looks::Finish::Sketch(f) => {
            let mut kit = mkr::sketch_gpu::SketchKit::new(&gpu)?;
            kit.load(&gpu, &mkr::cutout::Passes::of(&read)?);
            kit.finish(&gpu, f, &mut counts)?
        }
        mkr::looks::Finish::Sheet(f) => {
            let mut masks = mkr::sketch_gpu::SketchKit::new(&gpu)?;
            let mut kit = mkr::sheet_gpu::SheetKit::new(&gpu, &masks);
            kit.load(&gpu, &mut masks, &read)?;
            kit.finish(&gpu, &mut masks, f, &mut counts)?
        }
    };
    let seconds = t1.elapsed().as_secs_f64();
    let path = fin.files().first().context("the finish record names no file")?;
    mkr::output::write_image(path, w, h, 3, &mkr::output::Pixels::Rgbx(rgba).rows(w, h)?)?;
    Ok(json!({"files": fin.files(), "finish_seconds": (seconds * 1000.0).round() / 1000.0,
              "seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0}))
}

/// `mkr diff`: the report diff.rs makes, written to `json`; printed without its lists of files (their counts instead).
fn run_diff(a: PathBuf, b: PathBuf, list: PathBuf, json: PathBuf, sheets: Option<PathBuf>, max_sheets: usize)
            -> Result<serde_json::Value> {
    let mut report = mkr::diff::run(&a, &b, &list, sheets.as_deref(), max_sheets)?;
    std::fs::write(&json, serde_json::to_vec(&report)?).with_context(|| format!("cannot write {}", json.display()))?;
    for k in ["changed", "missing"] {
        let n = report[k].as_array().map_or(0, |v| v.len());
        report[k] = json!(n);
    }
    report["json"] = json!(json.to_string_lossy());
    Ok(report)
}

fn run_info(bake: PathBuf, outputs: Vec<String>, frames: Option<String>, layers: Option<PathBuf>)
            -> Result<serde_json::Value> {
    let bake = Bake::open(&bake)?;
    let outputs = if outputs.is_empty() { bake.doc.outputs.iter().map(|o| o.name.clone()).collect() } else { outputs };
    let frames = match frames {
        Some(s) => parse_spec(&s)?,
        None => (0..bake.doc.frames as i64).map(|k| bake.doc.frame0 + k).collect(),
    };
    let req = layers.map(|p| Request::load(&p)).transpose()?;
    Ok(serde_json::to_value(info(&bake, &outputs, &frames, req.as_ref())?)?)
}
