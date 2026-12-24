//! `mk build`: the project's scene from its mk.toml (mk-run builds it).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use mk_ctx::Stage;
use mk_run::Asked;
use mk_tools::common::{CHECK_FAILED, OrUsage, ProjectArg, emit, ended, usage};

const HELP: &str = "\
Build the project's scene from mk.toml and save it beside [project] blend: the scene file <blend minus .blend>.scene/ and
its bake, which mk check, mk q, mk grip, mk render and mk look read.

Stages, in order: scene sets props vehicles cast pose motion flight perform ribbons shots lights text keys breathe sim folds cloth stepped marionette wire yarn clip save bake. Each reads its own sections of mk.toml:
  scene     [scene], [[output]]       fps, frame range with the pre-roll before frame0, render size
  sets      [[set]]                   library sets: sky, roads, rooms
  props     [[prop]], [[scatter]]     library, card-file and PMX props, placement rules, use points, colliders
  vehicles  [[vehicle]]               props driving along a set's path
  cast      [[cast]]                  models read, named, placed; group/material morphs bound
  pose      [pose.<cast>], [[move.<cast>]]   sitting or standing, feet, arm IK, grips, worn props, named moves
  motion    [[motion.<cast>]]         VMD motions on strips
  flight    [[flight]]                props flown relative to a target (a bone, a point): hung on it, its moves keyed
                                      as offsets, so perform's gaze finds them
  perform   [perform.<cast>]          gaze, blinks, breathing, sway, lip sync, strumming
  ribbons   [[ribbon]]                3D paint strokes (crayon, toothpaste, neon) drawn on in the scene, kept clear of
                                      the cast's bodies
  shots     [[shot]], [[transition]], [[insert]], [[glitch]], [vector], [[ring]], [[freeze]], [[medium]]   cameras, cut,
                                      looks, medium shifts
  lights    [[light]], [look]         lights in palette colours, colour management
  text      [[text]]                  type on surfaces, lyric type, handwriting, screen type
  keys      [[key]]                   keys on set, prop and object properties
  breathe   [look] breathe            every colour the build took from the palette driven between it and the other
                                      palette over clip time
  sim       [sim.<cast>]              hair, ears, tails, skirts solved and baked to keys
  folds     [folds.<cast>]            fold shapes a joint angle drives (rig.json folds), keyed from the final pose
  cloth     [cloth.<cast>]            garments' cloth copies (rig.json cloth) simulated, cached
  stepped   [[stepped]]               the cast on twos: poses held 1 / fps s at a time, the cameras on every frame
  wire      [[flight]]                the flown props baked where their targets ended up (lag, heading, bank, perches)
                                      and their wires drawn from the hand, kept out of the target
  yarn      [[yarn]]                  a thread of yarn between two figures: tied in a bow, wound on a ball it pays out
                                      from, sagging, snapping taut and jerking on its times, on the set's steps
  clip                                every shot camera starts at half the depth of the nearest geometry it sees, on
                                      every frame (fine depth: what a model hides behind the skin stays hidden)
  save                                the scene file
  bake                                <blend>.bake/: the clip for the site's scene viewer and the renderer
                                      (docs/design.md: The bake), every frame's bones, morphs, objects, visibility and
                                      shot cameras, the meshes, and the lit scene mkr draws (lights, materials, view LUT)
Solvers (secondary motion, grips) are cached in <project>/.mk/cache by a hash of their
inputs, so a rebuild after a small change is quick. A build whose job, files read and code are all as they were, and
whose scene file and bake are untouched, is not run again: it answers the last build's report with \"unchanged\" (--force
builds anyway). A change to some shots' cameras alone (a lens, a move, a cut's time) is made on the saved scene: those
cameras, their clip ranges and their rows of the bake, the report's \"cameras\" says which. So is a change to a look
alone ([vector], [[medium]], a shot's look keys: style, cutout, ...): the looks and bake.json's records of them, the
report's \"looks\" says which tables. Prints the per-stage report
and the build log as JSON; WARNING lines in the log are worth reading (a hand short of its goal, a prop over its form
limit, a pattern matching nothing).

Examples:
  mk build                         # everything
  mk build --until pose --out build/pose_test.blend
  mk build --skip sim              # no secondary motion (fast look at poses and performance)
  mk build --bake                  # bake the saved scene again (after an mk upgrade), without building it
";

/// The stages a build may stop after or leave out: those before the scene is saved.
const BUILDING: usize = Stage::ALL.len() - 3;

fn stage(name: &str) -> Result<Stage, String> {
    let known = &Stage::ALL[..BUILDING];
    let found = known.iter().copied().find(|s| s.name() == name);
    found.ok_or_else(|| format!("one of {}", known.iter().map(|s| s.name()).collect::<Vec<_>>().join(", ")))
}

fn part(name: &str) -> Result<Stage, String> {
    match name {
        "clip" => Ok(Stage::Clip),
        "bake" => Ok(Stage::Bake),
        n => stage(n).map_err(|e| format!("{e}, clip, bake")),
    }
}

/// build the scene from mk.toml
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// stop after this stage (then clip, save and bake)
    #[arg(long, value_name = "STAGE", value_parser = stage)]
    until: Option<Stage>,
    /// skip a stage (repeatable); later stages need what sets, props and cast make
    #[arg(long, value_name = "STAGE", value_parser = part)]
    skip: Vec<Stage>,
    /// only bake the saved scene ([project] blend or --out) again
    #[arg(long)]
    bake: bool,
    /// where to save (default: [project] blend)
    #[arg(long)]
    out: Option<PathBuf>,
    /// build even when nothing it reads changed since the last build
    #[arg(long)]
    force: bool,
    #[command(flatten)]
    project: ProjectArg,
}

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.need()?;
    if args.out.is_none() && proj.blend.is_none() {
        return Err(usage("set [project] blend in mk.toml or pass --out"));
    }
    let asked = Asked {
        until: args.until,
        skip: args.skip,
        bake: args.bake,
        force: args.force,
        out: args.out,
        assets: mk_base::config::load()?.assets,
        ..Asked::default()
    };
    let report = mk_run::build(Arc::new(proj), &asked).or_usage()?;
    emit(&report)?;
    let Some(failed) = report.get("failed") else { return Ok(()) };
    let word = |k: &str| failed[k].as_str().unwrap_or_default();
    eprintln!("mk build: stage {} failed: {}", word("stage"), word("error"));
    ended(CHECK_FAILED)
}
