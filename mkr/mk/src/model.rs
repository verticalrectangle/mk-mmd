//! `mk model`: characters. A spec's parts are made (`mk-model-make`), put together into one PMX, described, and looked at
//! (`mk-model-out`).

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Subcommand;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use mk_base::config::{expand, resolve};
use mk_base::npz::write_npz;
use mk_base::pyjson::{self, Style};
use mk_model::pmx;
use mk_model_core::part::Part;
use mk_model_core::spec::{Model as Settings, Source, Spec, bases};
use mk_model_make::{Built, PartCache, report};
use mk_model_out::assemble::{Assembled, Options, TEX_DIR, assemble};
use mk_model_out::lab::{self, POSES, REGIONS, SIDED, SheetOptions};
use mk_model_out::shoot::{self, SETS, VIEWS};
use mk_model_out::{glb, vrm};
use mk_tools::common::{CHECK_FAILED, KEPT, OrUsage, emit, ended, make_dir, round, sha1, usage, write};
use mk_tools::describe;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::film::Scratch;

const HELP: &str = "\
Build a character from a spec: a TOML file whose tables the character's parts (body, head, hair, outfit, ...) are made from.
The parts are put together into a PMX with its textures beside it, read back and compared, and described like `mk inspect`
does (rig.json). A part is a shape file (docs/design.md: Shape files): one named PART.shape in a folder `parts` beside the
spec is a part of the spec's own, or replaces mk's of that name. The spec's [model] table and the conventions are in
docs/design.md: Characters (mk model). Exit 1 when a part, the assembly or the verification fails.

Examples:
  mk model new mika                                      # ./mika/model.toml: the girl base, ready to change
  mk model build ~/projects/mika/model.toml
  mk model build model.toml --only head                  # head + the parts it needs, into <out>/only_head/
  mk model build model.toml --no-export                  # make and check the parts only, into <out>/no_export/
  mk model build model.toml --set hair.back.end_above_chin=-0.05 --out /tmp/try
  mk model info model.toml                               # what would be built, in which order

Output files in <out>: <name>.pmx, tex/*.png, <name>.vrm (mk's own model file, VRM 1.0: see mk model vrm; [vrm]
enabled = false leaves it out; not for --only builds), <name>.rig.json, build.json (the printed report), and
<name>.cloth.npz when a part makes a cloth copy (the arrays of rig.json's `cloth`).
";

const NEW_HELP: &str = "\
Start a character from a model base shipped with mk: writes DIR/model.toml, whose [model] includes the base, so the
character is the base plus the tables written under it. Change it one table at a time and build; docs/model_base.md lists the
tables, what they change, and how to check the result.

Examples:
  mk model new mika                                      # ./mika/model.toml on the girl base
  mk model new mika --from rin --dir ~/chars/mika        # start from the worked example instead
  mk model build mika/model.toml
";

const VRM_HELP: &str = "\
Write a model as VRM 1.0, mk's own model file (docs/design.md: VRM): the PMX's mesh, bones, weights, morphs and textures in
VRM's T-pose rest, with its humanoid bones, expressions, look-at, spring bones (its physics chains and colliders), rotation
constraints (its helper bones) and MToon materials (its toon look), and mk's extension MK_rig for what VRM cannot hold (IK,
the rigid bodies, the chains' ties, the fold shapes, the cloth copy, the PMX names and the turns back to its rest pose).
mk model build writes <name>.vrm beside the PMX; this writes one for any .pmx (with the rig.json and .cloth.npz beside it
when there are) or for a spec, built here. The spec's [vrm] table: meta (licence, permissions, authors), springs, look,
outline, expressions. Prints a report as JSON.

Examples:
  mk model vrm ~/mk-assets/models/mika/mika.pmx           # mika.vrm beside it
  mk model vrm base:girl --out /tmp/girl.vrm
";

const LAB_HELP: &str = "\
Views and pose sheets of models, posed with each model's own weights, several side by side at one scale, and their numbers
(lengths, widths and girths in mm, cut across the skin under any clothes). A MODEL is a spec (model.toml or base:NAME: its
parts are built, as mk model build does) or a .pmx. Writes SHEET.png, SHEET.json (each cell's camera, the numbers) and
SHEET.mask.png (what mk model trace measures against). A pose may also be any of the model's morph names (one row each).

Examples:
  mk model lab base:girl --region hand --poses rest,relaxed,fist,spread
  mk model lab model.toml ~/mk-assets/models/mika/mika.pmx --parts all --views front,outer,3q
  mk model lab model.toml --region head --poses rest,ω,口角上げ --out /tmp/mouth.png
";

const TRACE_HELP: &str = "\
Read a red line drawn on a lab sheet back in millimetres. Open the sheet, take a screenshot of the part you mean (zoomed or
not; window borders are fine), draw on it in pure red, save it. Prints the cell, the line's points in model space, and how far
inside (+: trim this much) or outside (-: add) the outline it runs, every 2 mm along it, with its place along the region (from
the wrist for a hand, from the floor for a body).

Example:
  mk model trace ~/Pictures/marked.png --sheet ~/mk-assets/models/girl/lab/hand_L.png
";

const GLB_HELP: &str = "\
Write a model, posed, as one .glb with its textures inside: what Tern's 3D block (and any glTF viewer) turns, pans and zooms.
A .pmx is read and posed with its own weights; a spec is built first, as mk model build does. --morph puts morphs on top (NAME
or NAME=WEIGHT, repeatable). Prints the model's numbers as JSON (names, height, counts, its morphs by panel, the poses its
bones allow); --info prints them and writes nothing.

Examples:
  mk model glb ~/mk-assets/models/mika/mika.pmx --out /tmp/mika.glb          # T-pose
  mk model glb base:girl --parts body --pose arms_down --out /tmp/girl.glb
  mk model glb mika.pmx --pose rest --morph まばたき --morph 笑い=0.5 --out /tmp/smile.glb
  mk model glb base:girl --parts head --pose rest --region head --out /tmp/face.glb   # the face alone, up close
  mk model glb mika.pmx --info
";

const SHOOT_HELP: &str = "\
Pictures of a built model in the renderer its videos are drawn with: a small studio project is written round the model (a grey
paper sweep, key, fill and rim light), built, and one frame drawn per view; she turns on a turntable between the views, so
each is lit alike. The studio shows her colours as they are painted (the Standard view transform); --view AgX shows them as a
video does that keeps mk's default. A MODEL is a .pmx (its rig.json beside it frames the views by her own measures) or a spec
whose [model] out holds its build (--build builds it first). Writes OUT/<view>.jpg and the sheets OUT/sheet.jpg,
sheet_turn.jpg, sheet_head.jpg and, with --morphs, sheet_expressions.jpg (her face once per morph).

Examples:
  mk model shoot ~/mk-assets/models/mika/mika.pmx                    # every view, into the model's folder /shoot
  mk model shoot model.toml --build --views turn,face,face_3q
  mk model shoot mika.pmx --views face --morphs まばたき,笑い,あ,にこり --out /work/mika_faces
";

/// build an original character (parts -> PMX, rig.json)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand, Debug)]
enum Action {
    #[command(long_about = NEW_HELP)]
    New(New),
    #[command(long_about = HELP)]
    Build(Build),
    Info(Info),
    #[command(long_about = LAB_HELP)]
    Lab(Lab),
    #[command(long_about = TRACE_HELP)]
    Trace(Trace),
    #[command(long_about = GLB_HELP)]
    Glb(Glb),
    #[command(long_about = VRM_HELP)]
    Vrm(Vrm),
    #[command(long_about = SHOOT_HELP)]
    Shoot(Shoot),
}

/// start a character on a model base (a folder with a model.toml that includes it)
#[derive(clap::Args, Debug)]
struct New {
    /// the character's name: the PMX model name and the output file stem
    name: String,
    /// the base to start from
    #[arg(long = "from", value_name = "BASE", default_value = "girl")]
    base: String,
    /// the folder to create (default: ./NAME)
    #[arg(long, value_name = "DIR")]
    dir: Option<PathBuf>,
    /// the character's [model] out (default: ~/mk-assets/models/NAME)
    #[arg(long, value_name = "DIR")]
    out: Option<String>,
}

/// make the parts, write the PMX, read it back and compare
#[derive(clap::Args, Debug)]
struct Build {
    /// the model spec (model.toml): [model] plus the part tables
    #[arg(value_name = "SPEC.toml")]
    spec: String,
    /// comma list of parts to build, plus the parts they need
    #[arg(long, value_name = "PARTS")]
    only: Option<String>,
    /// output folder (default: [model] out; with --only: <out>/only_<parts>; with --no-export: .../no_export)
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// only make and check the parts (no PMX), into their own folder so an exported model's files stay as they are
    #[arg(long)]
    no_export: bool,
    /// do not read the written PMX back and compare
    #[arg(long)]
    no_verify: bool,
    /// override a spec value (TOML syntax, repeatable): hair.bangs.count=9
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// print every line the parts had to say
    #[arg(long)]
    full: bool,
    /// build every part again (a part whose inputs did not change since a build is otherwise reused)
    #[arg(long)]
    no_cache: bool,
}

/// print what a build would do (parts in order, output folder, what each needs)
#[derive(clap::Args, Debug)]
struct Info {
    /// the model spec (model.toml)
    #[arg(value_name = "SPEC.toml")]
    spec: String,
    /// comma list of parts: show the plan for these and what they need
    #[arg(long, value_name = "PARTS")]
    only: Option<String>,
    /// override a spec value (TOML syntax, repeatable): hair.length=0.3
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
}

/// views, pose sheets and side-by-side numbers of models
#[derive(clap::Args, Debug)]
struct Lab {
    /// a spec (model.toml, base:NAME) or a .pmx; several are shown side by side at one scale
    #[arg(value_name = "MODEL", required = true)]
    models: Vec<String>,
    /// what to frame
    #[arg(long, default_value = "body", value_parser = REGIONS)]
    region: String,
    /// her side for hand, foot, arm, leg
    #[arg(long, default_value = "L", value_parser = ["L", "R"])]
    side: String,
    /// comma list (default per region; body: front,outer,back,3q; hand: back,palm,thumb,3q; also inner, top, sole, little, tip)
    #[arg(long, value_name = "V,..")]
    views: Option<String>,
    /// comma list of poses or morph names, one row each
    #[arg(long, value_name = "P,..", default_value = "rest", long_help = format!("comma list of poses ({}) or morph names, one row each", POSES.join(", ")))]
    poses: String,
    /// parts to build for a spec: a comma list, or all (default: body; head for the head region)
    #[arg(long, value_name = "PARTS")]
    parts: Option<String>,
    /// override a value of every spec (TOML syntax, repeatable): body.hand.length=0.15
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// a model's label on the sheet (repeatable, in order)
    #[arg(long)]
    label: Vec<String>,
    /// build every part of a spec again (see mk model build)
    #[arg(long)]
    no_cache: bool,
    /// cell size in pixels
    #[arg(long, default_value_t = 360)]
    size: u32,
    /// metres per PMX unit of .pmx models
    #[arg(long, default_value_t = 0.08)]
    unit: f64,
    /// the sheet (default: <first model's folder or [model] out>/lab/<region>[_<side>].png)
    #[arg(long, value_name = "SHEET.png")]
    out: Option<PathBuf>,
}

/// a red line drawn on a lab sheet (or a screenshot of part of one) in millimetres
#[derive(clap::Args, Debug)]
struct Trace {
    /// the sheet, or a screenshot of part of it, with a pure red line
    #[arg(value_name = "MARKED.png")]
    marked: PathBuf,
    /// the lab sheet (its .json and .mask.png beside it)
    #[arg(long, value_name = "SHEET.png")]
    sheet: PathBuf,
}

/// a model posed (T-pose by default) as one .glb with its textures
#[derive(clap::Args, Debug)]
struct Glb {
    /// a spec (model.toml, base:NAME) or a .pmx
    #[arg(value_name = "MODEL")]
    model: String,
    /// the pose
    #[arg(long, default_value = "tpose", value_parser = POSES)]
    pose: String,
    /// a morph on top (repeatable)
    #[arg(long, value_name = "NAME[=WEIGHT]")]
    morph: Vec<String>,
    /// parts to build for a spec: a comma list, or all (default: all)
    #[arg(long, value_name = "PARTS")]
    parts: Option<String>,
    /// override a spec value (TOML syntax, repeatable)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// build every part of a spec again (see mk model build)
    #[arg(long)]
    no_cache: bool,
    /// what to write: body (all), or what hangs on a bone: head (the face up close), hand, foot, arm, leg
    #[arg(long, default_value = "body", value_parser = REGIONS)]
    region: String,
    /// her side for hand, foot, arm, leg
    #[arg(long, default_value = "L", value_parser = ["L", "R"])]
    side: String,
    /// metres per PMX unit of a .pmx
    #[arg(long, default_value_t = 0.08)]
    unit: f64,
    /// where to write it (default: ./<model>-<pose>.glb)
    #[arg(long, value_name = "FILE.glb")]
    out: Option<PathBuf>,
    /// print the model's numbers only
    #[arg(long)]
    info: bool,
    /// print the region's measures only, each girth with the plane it was taken in (glTF's axes)
    #[arg(long, conflicts_with = "info")]
    measures: bool,
}

/// a model as VRM 1.0, mk's own model file (mk model build writes one beside the PMX)
#[derive(clap::Args, Debug)]
struct Vrm {
    /// a .pmx (its rig.json beside it adds folds and cloth) or a spec
    #[arg(value_name = "MODEL")]
    model: String,
    /// where to write it (default: beside the .pmx; a spec's [model] out)
    #[arg(long, value_name = "FILE.vrm")]
    out: Option<PathBuf>,
    /// override a spec value (TOML syntax, repeatable): vrm.meta.authors=['me']
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// build every part of a spec again (see mk model build)
    #[arg(long)]
    no_cache: bool,
    /// metres per PMX unit of a .pmx
    #[arg(long, default_value_t = 0.08)]
    unit: f64,
}

/// pictures of a built model through mk's renderer: turnaround, bust, face, expressions
#[derive(clap::Args, Debug)]
struct Shoot {
    /// a .pmx, or a spec (model.toml, base:NAME) whose build is in its [model] out
    #[arg(value_name = "MODEL")]
    model: String,
    /// comma list of views and sets (default: all)
    #[arg(long, value_name = "V,..", long_help = format!("comma list of views ({}) and sets of them ({}); default: all", VIEWS.map(|v| v.0).join(", "), SETS.map(|s| s.0).join(", ")))]
    views: Option<String>,
    /// comma list of the model's morph names: her face once with each
    #[arg(long, value_name = "M,..")]
    morphs: Option<String>,
    /// a spec: build it first (mk model build)
    #[arg(long)]
    build: bool,
    /// with --build: override a spec value (TOML syntax, repeatable)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// the pictures' side in pixels
    #[arg(long, default_value_t = 1080)]
    size: usize,
    /// the paper's colour
    #[arg(long, default_value = "#cfd2da")]
    color: String,
    /// the view transform (Standard: her colours as painted)
    #[arg(long, default_value = "Standard", value_parser = ["Standard", "AgX", "Filmic"])]
    view: String,
    /// metres per PMX unit of a .pmx
    #[arg(long, default_value_t = 0.08)]
    unit: f64,
    /// where the pictures go (default: <the model's folder>/shoot)
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
}

pub fn run(args: Args) -> Result<()> {
    match args.action {
        Action::New(a) => new(a),
        Action::Build(a) => build(a),
        Action::Info(a) => info(a),
        Action::Lab(a) => sheet(a),
        Action::Trace(a) => trace(a),
        Action::Glb(a) => posed(a),
        Action::Vrm(a) => own_file(a),
        Action::Shoot(a) => pictures(a),
    }
}

// ------------------------------------------------------------------------------------------------ what they share
fn since(start: Instant, places: usize) -> f64 {
    round(start.elapsed().as_secs_f64(), places)
}

fn comma(list: &str) -> Vec<String> {
    list.split(',').map(str::trim).filter(|s| !s.is_empty()).map(Into::into).collect()
}

/// The parts a list asks for; none of its own for all of them.
fn parts_of(list: Option<&str>) -> Vec<String> {
    list.filter(|l| l.trim() != "all").map(comma).unwrap_or_default()
}

fn is_pmx(model: &str) -> bool {
    model.to_lowercase().ends_with(".pmx")
}

fn load(spec: &str, set: &[String]) -> Result<(Spec, Settings)> {
    let spec = Spec::load(spec, set).or_usage()?;
    let model = spec.model().or_usage()?;
    Ok((spec, model))
}

fn main_file(spec: &Spec) -> String {
    spec.files.last().map(Source::to_string).unwrap_or_default()
}

fn cache(off: bool) -> Result<Option<PartCache>> {
    if off { Ok(None) } else { PartCache::new(None).map(Some) }
}

/// The parts' textures into `dir`, each whole or not at all.
fn textures(parts: &[Part], dir: &Path) -> Result<()> {
    make_dir(dir)?;
    let all: Vec<_> = parts.iter().flat_map(|p| &p.textures).collect();
    all.par_iter().try_for_each(|t| {
        let mut png = Vec::new();
        let to = PngEncoder::new_with_quality(&mut png, CompressionType::Default, FilterType::Adaptive);
        to.write_image(&t.image, t.image.width(), t.image.height(), ExtendedColorType::Rgba8)?;
        put(&dir.join(&t.file), &png)
    })
}

/// A file that others may be reading: its new version takes its place when it is whole.
fn put(path: &Path, data: &[u8]) -> Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let part = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    write(&part, data)?;
    std::fs::rename(&part, path).with_context(|| path.display().to_string())
}

fn assembled(spec: &Spec, model: &Settings, parts: &[Part]) -> Result<Assembled> {
    let made = || -> Result<String> {
        let names: Vec<_> = parts.iter().map(|p| p.name.as_str()).collect();
        let digest = sha1(pyjson::dumps(&sorted(&pyjson::from_toml(&spec.tab.clone().into())), Style::PLAIN)?.as_bytes());
        let name = &model.name;
        Ok(format!("{name}: original model built in code with mk model (mk-mmd). parts: {}; spec {}", names.join(", "), &digest[..10]))
    };
    let comment = if model.comment.is_empty() { made()? } else { model.comment.clone() };
    assemble(parts, &Options { name: &model.name, comment: &comment, scale: model.scale, ..Default::default() })
}

/// The tables of a value in the order of their keys.
fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(o) => {
            let mut keys: Vec<_> = o.iter().collect();
            keys.sort_unstable_by_key(|e| e.0);
            Value::Object(keys.into_iter().map(|(k, v)| (k.clone(), sorted(v))).collect())
        }
        Value::Array(a) => a.iter().map(sorted).collect(),
        v => v.clone(),
    }
}

/// A model to look at: a .pmx as it is, or a spec built into `scratch`.
struct Looked {
    model: lab::Model,
    _files: Option<Scratch>,
}

fn looked(src: &str, label: Option<&str>, only: &[String], set: &[String], unit: f64, fresh: bool) -> Result<Looked> {
    if is_pmx(src) {
        return Ok(Looked { model: lab::load(Path::new(src), label, unit).or_usage()?, _files: None });
    }
    let (spec, settings) = load(src, set)?;
    let made = || -> Result<Looked> {
        let built = mk_model_make::build(&spec, only, cache(fresh)?.as_ref())?;
        let files = Scratch::new("model")?;
        textures(&built.parts, &files.0.join(TEX_DIR))?;
        let asm = assembled(&spec, &settings, &built.parts)?;
        let model = lab::from_pmx(&asm.pmx, &files.0, settings.scale, label.unwrap_or(&settings.name), src)?;
        Ok(Looked { model, _files: Some(files) })
    };
    made().map_err(|e| usage(format_args!("{src}: {e:#}")))
}

// ------------------------------------------------------------------------------------------------ new, info
fn new(a: New) -> Result<()> {
    if !bases().any(|b| b == a.base) {
        return Err(usage(format_args!("no model base '{}'; bases: {}", a.base, bases().collect::<Vec<_>>().join(", "))));
    }
    if a.name.is_empty() || !a.name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
        return Err(usage(format_args!("name '{}': letters, digits, '_' and '-' only (it is the output file stem)", a.name)));
    }
    let folder = expand(a.dir.as_deref().unwrap_or(Path::new(&a.name)));
    let file = folder.join("model.toml");
    if file.exists() {
        return Err(usage(format_args!("{} exists: pick another name or --dir", file.display())));
    }
    let out = a.out.unwrap_or_else(|| format!("~/mk-assets/models/{}", a.name));
    make_dir(&folder)?;
    write(&file, include_str!("model_new.toml").replace("{name}", &a.name).replace("{base}", &a.base).replace("{out}", &out))?;
    let (spec, _) = load(&file.to_string_lossy(), &[])?;
    let files: Vec<_> = spec.files.iter().map(Source::to_string).collect();
    emit(&json!({"created": resolve(&file), "base": a.base, "files": files, "build": format!("mk model build {}", file.display())}))
}

fn info(a: Info) -> Result<()> {
    let (spec, model) = load(&a.spec, &a.set)?;
    let plan = mk_model_make::plan(&spec, &model.parts, &parts_of(a.only.as_deref())).or_usage()?;
    let needs = plan.iter().map(|p| Ok((p.clone(), json!(mk_model_make::needs(p, &spec)?)))).collect::<Result<Map<_, _>>>().or_usage()?;
    let files: Vec<_> = spec.files.iter().map(Source::to_string).collect();
    emit(&json!({
        "spec": main_file(&spec), "files": files, "name": model.name, "parts": plan, "out": model.out, "seed": model.seed, "needs": needs,
    }))
}

// ------------------------------------------------------------------------------------------------ build
/// The report of a build, kept as build.json beside what it made: it tells whether the files there are current.
struct Report {
    said: Value,
    out: PathBuf,
}

impl Report {
    fn end(mut self, failed: Option<(&str, String)>) -> Result<()> {
        if let Some((stage, error)) = &failed {
            self.said["ok"] = json!(false);
            self.said["stage"] = json!(stage);
            self.said["error"] = json!(error);
        }
        write(&self.out.join("build.json"), pyjson::dumps(&self.said, KEPT)?)?;
        emit(&self.said)?;
        ended(if self.said["ok"] == true { 0 } else { CHECK_FAILED })
    }

    fn warn(&mut self, more: impl IntoIterator<Item = String>) {
        let all = self.said["warnings"].as_array_mut().expect("it is there from the parts on");
        all.extend(more.into_iter().map(Value::String));
    }
}

fn build(a: Build) -> Result<()> {
    let start = Instant::now();
    let (spec, model) = load(&a.spec, &a.set)?;
    let own = spec.table("vrm");
    let own = vrm::config(spec.get("vrm").is_some().then_some(&*own)).or_usage()?;
    let only = parts_of(a.only.as_deref());
    let mut out = a.out.as_ref().map_or_else(|| Cow::Borrowed(&model.out), |o| Cow::Owned(expand(o))).into_owned();
    if a.out.is_none() && !only.is_empty() {
        out.push(format!("only_{}", only.join("_")));
    }
    if a.out.is_none() && a.no_export {
        out.push("no_export"); // textures and build.json of a check never mix with an export's
    }
    make_dir(&out.join(".mk"))?;
    let out = resolve(&out);
    // a second build into this folder waits for the first
    let lock = std::fs::File::create(out.join(".mk/build.lock"))?;
    lock.lock()?;
    // nothing is deleted up front: other projects may be casting the last good PMX right now
    write(&out.join("build.json"), pyjson::dumps(&json!({"ok": false, "stage": "running", "pid": std::process::id()}), Style::PLAIN)?)?;
    let files: Vec<_> = spec.files.iter().map(Source::to_string).collect();
    let said = json!({
        "spec": main_file(&spec), "files": files, "name": model.name, "out": out, "only": a.only.is_some().then_some(&only), "seconds": {},
    });
    let mut r = Report { said, out: out.clone() };

    // ---- the parts
    let built = match mk_model_make::build(&spec, &only, cache(a.no_cache)?.as_ref()) {
        Ok(b) => b,
        Err(e) => return r.end(Some(("parts", format!("{e:#}")))),
    };
    r.said["seconds"]["parts"] = json!(since(start, 2));
    let Built { parts, took, cached, notes } = built;
    let rows = parts.iter().zip(&took).zip(&cached).map(|((p, t), c)| {
        let mut row = json!({"name": p.name, "seconds": round(t.as_secs_f64(), 3)});
        row.as_object_mut().zip(report::stats(p).as_object_mut()).into_iter().for_each(|(row, s)| row.append(s));
        row["cached"] = json!(c);
        row
    });
    r.said["parts"] = rows.collect();
    let log: Vec<String> = parts.iter().flat_map(|p| p.notes.iter().map(|n| format!("[{}] {n}", p.name))).chain(notes).collect();
    r.said["warnings"] = log.iter().filter(|l| l.contains("WARNING")).map(|l| json!(l)).collect();
    r.warn(mk_model_make::check(&parts)?.into_iter().chain(report::doubts(&parts)));
    r.said["log"] = json!(if a.full { &log[..] } else { &log[log.len().saturating_sub(12)..] });
    r.said["textures"] = json!(parts.iter().map(|p| p.textures.len()).sum::<usize>());
    textures(&parts, &out.join(TEX_DIR))?;
    let missing = report::missing(&parts);
    if !missing.is_empty() {
        return r.end(Some(("parts", format!("textures referenced but not written: {}", missing[..missing.len().min(8)].join(", ")))));
    }
    if a.no_export {
        r.said["ok"] = json!(true);
        r.said["seconds"]["total"] = json!(since(start, 2));
        return r.end(None);
    }

    // ---- the PMX
    let step = Instant::now();
    let asm = match assembled(&spec, &model, &parts).and_then(|asm| asm.pmx.validate(true).map(|()| asm)) {
        Ok(asm) => asm,
        Err(e) => return r.end(Some(("assemble", format!("{e:#}")))),
    };
    let file = |end: &str| out.join(format!("{}.{end}", model.name));
    let bytes = pmx::to_bytes(&asm.pmx)?;
    put(&file("pmx"), &bytes)?;
    // textures of an earlier build that nothing writes any more
    let made: std::collections::HashSet<&str> = parts.iter().flat_map(|p| &p.textures).map(|t| t.file.as_str()).collect();
    for f in std::fs::read_dir(out.join(TEX_DIR))?.flatten().filter(|f| !made.contains(&*f.file_name().to_string_lossy())) {
        std::fs::remove_file(f.path()).ok();
    }
    r.said["seconds"]["assemble"] = json!(since(step, 2));
    r.said["model"] = json!(asm.stats);
    r.said["pmx"] = json!(file("pmx"));
    r.said["pmx_mb"] = json!(round(bytes.len() as f64 / 1e6, 2));
    r.warn(asm.warnings.iter().cloned());
    let mut ok = true;
    if !a.no_verify {
        let problems = differences(&pmx::read(file("pmx"))?, &asm.pmx);
        ok = problems.is_empty();
        r.said["verify"] = json!({"ok": ok, "problems": problems});
    }

    // ---- the VRM beside it, mk's own model file
    if only.is_empty() {
        if own.enabled {
            let step = Instant::now();
            match vrm::write(&file("vrm"), &asm.pmx, &out, model.scale, &asm.layers, &own, Some(&model.name)) {
                Ok(v) => {
                    r.warn(v.warnings.iter().map(|w| format!("[vrm] {w}")));
                    r.said["vrm"] = json!(v);
                    r.said["vrm"].as_object_mut().map(|v| v.shift_remove("warnings"));
                }
                Err(e) => r.warn([format!("[vrm] not written: {e:#}")]),
            }
            r.said["seconds"]["vrm"] = json!(since(step, 2));
        } else {
            std::fs::remove_file(file("vrm")).ok();
        }
    }

    // ---- its description
    let step = Instant::now();
    let rig = match described(&file("pmx"), &file("cloth.npz"), &asm, model.scale) {
        Ok(rig) => rig,
        Err(e) => return r.end(Some(("rig", format!("{e:#}")))),
    };
    if !asm.layers.cloth.is_empty() {
        r.said["cloth_npz"] = json!(file("cloth.npz"));
    }
    put(&file("rig.json"), pyjson::dumps(&rig, KEPT)?.as_bytes())?;
    r.said["rig_json"] = json!(file("rig.json"));
    r.said["rig"] = rig_report(&rig);
    ok &= rig["missing_required"].as_array().is_none_or(Vec::is_empty);
    r.said["seconds"]["describe"] = json!(since(step, 2));
    r.said["ok"] = json!(ok);
    r.said["seconds"]["total"] = json!(since(start, 2));
    r.end(None)
}

/// What a PMX that was read back has otherwise than the model it was written from.
fn differences(read: &pmx::Model, made: &pmx::Model) -> Vec<String> {
    let mut out = Vec::new();
    macro_rules! same {
        ($($part:ident)*) => {$(
            if read.$part != made.$part {
                out.push(format!("{}: not what was assembled ({} read, {} made)", stringify!($part), read.$part.len(), made.$part.len()));
            }
        )*};
    }
    same!(name name_en comment vertices faces textures materials bones morphs frames bodies joints);
    out
}

/// rig.json of a built model: what `mk inspect` finds in the PMX, and what the parts know that a PMX cannot hold; the arrays
/// of its cloths go into `arrays`, which rig.json names with its sha1.
fn described(pmx: &Path, arrays: &Path, asm: &Assembled, scale: f64) -> Result<Value> {
    let rig = describe::describe(pmx, scale)?;
    let rig = rig.as_object().context("a description is a table")?;
    let (layers, own) = vrm::rig_entries(&asm.layers);
    let rig = mk_build::rig::merge(rig, &layers)?;
    let name = arrays.file_name().unwrap_or_default().to_string_lossy();
    let (mut rig, all) = mk_build::rig::cloth_split(&rig, own, &name);
    if all.is_empty() {
        std::fs::remove_file(arrays).ok(); // an earlier build's copy that nothing makes any more
        return Ok(rig.into());
    }
    let part = arrays.with_file_name(format!(".{name}.{}.tmp.npz", std::process::id()));
    write_npz(&part, all.iter().map(|(k, a)| (k.as_str(), a)), true)?;
    let hash = sha1(&std::fs::read(&part)?);
    std::fs::rename(&part, arrays)?;
    for c in rig.get_mut("cloth").and_then(Value::as_array_mut).into_iter().flatten() {
        c["sha1"] = json!(hash);
    }
    Ok(rig.into())
}

/// What a modeller wants of a rig.json after a build.
fn rig_report(rig: &Value) -> Value {
    let list = |k: &str| rig[k].as_array().map(Vec::as_slice).unwrap_or_default();
    let mut families = Map::new();
    for c in list("chains") {
        let f = families.entry(c["family"].as_str().unwrap_or_default()).or_insert_with(|| json!({"chains": 0, "bones": 0}));
        f["chains"] = json!(f["chains"].as_u64().unwrap_or(0) + 1);
        f["bones"] = json!(f["bones"].as_u64().unwrap_or(0) as usize + c["bones"].as_array().map_or(0, Vec::len));
    }
    let mapped: Vec<&Value> = rig["morphs"].as_object().map(|m| m.values().collect()).unwrap_or_default();
    let mut out = json!({
        "semantic_bones": rig["map"].as_object().map_or(0, Map::len), "missing_required": rig["missing_required"],
        "missing_optional": list("missing").iter().filter(|s| !list("missing_required").contains(s)).collect::<Vec<_>>(),
        "morph_map": rig["morphs"],
        "morphs_unmapped": list("morph_list").iter().map(|m| &m["name"]).filter(|n| !mapped.contains(n)).collect::<Vec<_>>(),
        "chain_families": families, "bodies": rig["stats"]["bodies"], "dynamic_bodies": rig["stats"]["dynamic_bodies"],
        "joints": rig["stats"]["joints"], "measure": rig["measure"],
    });
    if !list("quirks").is_empty() {
        out["quirks"] = rig["quirks"].clone();
    }
    out["kind"] = rig["kind"].clone();
    out["folds"] = json!(list("folds").len());
    out["cloth"] = list("cloth").iter().map(|c| c["name"].clone()).collect();
    out
}

// ------------------------------------------------------------------------------------------------ lab, trace
fn sheet(a: Lab) -> Result<()> {
    let start = Instant::now();
    let only = match a.parts.as_deref() {
        None if a.region == "head" => vec!["head".into()],
        None => vec!["body".into()],
        list => parts_of(list),
    };
    let (mut models, mut said) = (Vec::<Looked>::new(), Vec::new());
    for (i, src) in a.models.iter().enumerate() {
        let step = Instant::now();
        let mut m = looked(src, a.label.get(i).map(String::as_str), &only, &a.set, a.unit, a.no_cache)?;
        // two models of one name: the later ones are numbered
        while models.iter().any(|x| x.model.label == m.model.label) {
            m.model.label += &format!(" {}", models.len() + 1);
        }
        said.push(json!({
            "label": m.model.label, "source": src, "vertices": m.model.verts.len(), "triangles": m.model.tris.len(), "seconds": since(step, 1),
        }));
        models.push(m);
    }
    let (views, poses) = (a.views.as_deref().map(comma).unwrap_or_default(), comma(&a.poses));
    let (views, poses): (Vec<&str>, Vec<&str>) = (views.iter().map(String::as_str).collect(), poses.iter().map(String::as_str).collect());
    let o = SheetOptions { region: &a.region, side: side(&a.side), views: &views, poses: &poses, size: a.size, ..Default::default() };
    let (models, _files): (Vec<_>, Vec<_>) = models.into_iter().map(|m| (m.model, m._files)).unzip();
    let made = lab::sheet(&models, &o).or_usage()?;
    let out = match &a.out {
        Some(o) => expand(o),
        None => {
            let first = &a.models[0];
            let folder = if is_pmx(first) { expand(first).parent().unwrap_or(Path::new("")).to_owned() } else { load(first, &a.set)?.1.out };
            let name = if SIDED.contains(&a.region.as_str()) { format!("{}_{}.png", a.region, a.side) } else { format!("{}.png", a.region) };
            folder.join("lab").join(name)
        }
    };
    if let Some(folder) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        make_dir(folder)?;
    }
    let layout = out.with_extension("json");
    made.picture.save(&out).with_context(|| out.display().to_string())?;
    made.cover.save(out.with_extension("mask.png"))?;
    write(&layout, pyjson::dumps(&made.layout, KEPT)?)?;
    emit(&json!({
        "sheet": out, "layout": layout, "cells": made.layout["cells"].as_array().map_or(0, Vec::len), "models": said,
        "numbers": made.layout["numbers"], "seconds": since(start, 1),
    }))
}

fn side(s: &str) -> char {
    s.chars().next().unwrap_or('L')
}

fn trace(a: Trace) -> Result<()> {
    let (sheet, marked) = (expand(&a.sheet), expand(&a.marked));
    for p in [&sheet, &marked] {
        if !p.is_file() {
            return Err(usage(format_args!("{} does not exist", p.display())));
        }
    }
    let layout = sheet.with_extension("json");
    if !layout.is_file() {
        return Err(usage(format_args!("{} does not exist: trace reads sheets made by mk model lab", layout.display())));
    }
    emit(&lab::trace(&marked, &sheet, &pyjson::read(&layout)?, None, 2.0).or_usage()?)
}

// ------------------------------------------------------------------------------------------------ glb, vrm, shoot
/// What a viewer shows of a model: its names, height, counts, morphs by panel and the poses its bones allow.
fn numbers(m: &lab::Model) -> Result<Value> {
    let seen = m.visible();
    let any = seen.iter().any(|s| *s);
    let heights = m.verts.iter().zip(&seen).filter(|(_, s)| **s || !any).map(|(v, _)| v.z);
    let (lo, hi) = heights.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), z| (lo.min(z), hi.max(z)));
    let panel = |p: u8| ["system", "eyebrow", "eye", "mouth", "other"].get(p as usize).copied().unwrap_or("other");
    let mut poses = vec!["rest"];
    for p in POSES.iter().filter(|p| **p != "rest") {
        if m.rig.pose(p).is_ok_and(|t| !t.is_empty()) {
            poses.push(p);
        }
    }
    let name = if m.names[0].is_empty() { &m.label } else { &m.names[0] };
    Ok(json!({
        "name": name, "name_en": m.names[1], "label": m.label, "source": m.source, "height_m": if hi > lo { round(hi - lo, 3) } else { 0.0 },
        "vertices": m.verts.len(), "triangles": m.tris.len(), "materials": m.mat_names.len(),
        "drawn_materials": m.hidden.iter().filter(|h| !**h).count(), "bones": m.bones.len(),
        "morphs": m.morphs.iter().map(|s| json!({"name": s.name, "panel": panel(s.panel)})).collect::<Vec<_>>(), "poses": poses,
    }))
}

fn posed(a: Glb) -> Result<()> {
    let start = Instant::now();
    let mut morphs: Vec<(&str, f64)> = Vec::new();
    for item in &a.morph {
        let (name, w) = item.split_once('=').map_or((item.as_str(), Ok(1.0)), |(n, w)| (n, w.trim().parse()));
        let w = w.map_err(|_| usage(format_args!("--morph '{item}': NAME or NAME=WEIGHT")))?;
        let name = name.trim();
        match morphs.iter_mut().find(|m| m.0 == name) {
            Some(m) => m.1 = w,
            None => morphs.push((name, w)),
        }
    }
    let m = looked(&a.model, None, &parts_of(a.parts.as_deref()), &a.set, a.unit, a.no_cache)?;
    let m = &m.model;
    if a.measures {
        let take = || lab::measure(m, &a.region, side(&a.side), Some(&m.deform(Some(&a.pose), &morphs)?.0));
        let (values, cuts) = take().map_err(|e| usage(format_args!("{}: {e:#}", a.model)))?;
        let of = |v: glam::DVec3| [v.x, v.z, -v.y].map(|x| round(x, 5));
        let told = values.iter().map(|(name, mm)| match cuts.iter().find(|c| c.0 == *name) {
            Some((_, c)) => json!({"name": name, "mm": mm, "p": of(c.p), "d": of(c.d), "target": of(c.target)}),
            None => json!({"name": name, "mm": mm}),
        });
        return emit(&json!({"measures": told.collect::<Vec<_>>()}));
    }
    let mut said = numbers(m)?;
    if a.info {
        said["seconds"] = json!(since(start, 1));
        return emit(&said);
    }
    let shape = || -> Result<_> {
        let (verts, normals) = m.deform(Some(&a.pose), &morphs)?;
        let keep = if a.region == "body" {
            None
        } else {
            let inside = lab::region_mask(m, &a.region, side(&a.side))?;
            let keep: Vec<bool> = m.tris.iter().map(|t| t.iter().all(|v| inside[*v as usize])).collect();
            ensure!(keep.contains(&true), "nothing of the {} region is drawn", a.region);
            Some(keep)
        };
        Ok((verts, normals, keep))
    };
    let (verts, normals, keep) = shape().map_err(|e| usage(format_args!("{}: {e:#}", a.model)))?;
    let out = a.out.as_ref().map_or_else(|| PathBuf::from(format!("{}-{}.glb", m.label, a.pose)), expand);
    let morphs: Map<String, Value> = morphs.iter().map(|(n, w)| ((*n).to_owned(), json!(w))).collect();
    let extras = json!({"source": m.source, "pose": a.pose, "morphs": morphs, "region": a.region});
    let made = glb::write(&out, m, &verts, &normals, None, Some(extras), keep.as_deref())?;
    let applied = said["poses"].as_array().is_some_and(|p| p.iter().any(|p| *p == a.pose));
    for (k, v) in [
        ("out", json!(resolve(&out))), ("pose", json!(a.pose)), ("pose_applied", json!(applied)), ("morphs_applied", morphs.into()),
        ("glb", json!(made)), ("seconds", json!(since(start, 1))),
    ] {
        said[k] = v;
    }
    emit(&said)
}

fn own_file(a: Vrm) -> Result<()> {
    let start = Instant::now();
    let made = if is_pmx(&a.model) {
        let src = expand(&a.model);
        let of = || -> Result<_> {
            ensure!(src.is_file(), "{} does not exist", src.display());
            let rig = src.with_extension("rig.json");
            let layers = if rig.is_file() { vrm::rig_layers(&rig)? } else { Default::default() };
            let out = a.out.as_ref().map_or_else(|| src.with_extension("vrm"), expand);
            let name = src.file_stem().unwrap_or_default().to_string_lossy();
            vrm::write(&out, &mk_model::read(&src)?, src.parent().unwrap_or(Path::new("")), a.unit, &layers, &vrm::config(None)?, Some(&name))
        };
        of()
    } else {
        let (spec, model) = load(&a.model, &a.set)?;
        let of = || -> Result<_> {
            let own = spec.table("vrm");
            let own = vrm::config(spec.get("vrm").is_some().then_some(&*own))?;
            let out = a.out.as_ref().map_or_else(|| model.out.join(format!("{}.vrm", model.name)), expand);
            let built = mk_model_make::build(&spec, &[], cache(a.no_cache)?.as_ref())?;
            let files = Scratch::new("model")?;
            textures(&built.parts, &files.0.join(TEX_DIR))?;
            let asm = assembled(&spec, &model, &built.parts)?;
            if let Some(folder) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                make_dir(folder)?;
            }
            vrm::write(&out, &asm.pmx, &files.0, model.scale, &asm.layers, &own, Some(&model.name))
        };
        of()
    };
    let mut said = json!(made.map_err(|e| usage(format_args!("{}: {e:#}", a.model)))?);
    said["seconds"] = json!(since(start, 1));
    emit(&said)
}

fn pictures(a: Shoot) -> Result<()> {
    let start = Instant::now();
    let pmx = if is_pmx(&a.model) {
        if a.build {
            return Err(usage("--build builds a spec; a .pmx is shot as it is"));
        }
        expand(&a.model)
    } else {
        let (_, model) = load(&a.model, &a.set)?;
        let out = resolve(&model.out);
        if a.build {
            make_dir(&out)?;
            let set = a.set.iter().flat_map(|s| ["--set", s]);
            let args: Vec<&str> = ["model", "build", &a.model].into_iter().chain(set).collect();
            shoot::run_mk(&args, &std::env::current_dir()?, &out.join("shoot_build.log")).or_usage()?;
        }
        out.join(format!("{}.pmx", model.name))
    };
    let out = a.out.as_ref().map_or_else(|| pmx.with_file_name("shoot"), expand);
    let morphs = a.morphs.as_deref().map(comma).unwrap_or_default();
    let o = shoot::Options { views: a.views.as_deref(), expressions: &morphs, size: a.size, rig: None, unit: a.unit, color: &a.color, view: &a.view };
    let mut said = json!(shoot::shoot(&pmx, &out, &o).or_usage()?);
    said["model"] = json!(pmx);
    said["seconds"] = json!(since(start, 1));
    emit(&said)
}
