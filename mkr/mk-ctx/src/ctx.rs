//! The build's context: the project, the scene, and everything a stage leaves for the ones after it.

use crate::{Flown, Member, Named, Prop, Set, Table, Vehicle};
use anyhow::{Context, Result, anyhow};
use mk_base::cache::Cache;
use mk_base::palette::{self, Palette};
use mk_base::project::Project;
use mk_base::pyjson::{Repr, from_toml};
use mk_base::xf::{Matrix4, Vector3};
use mk_scene::{ObjectId, Scene};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Where a table's `timeline` defaults to (`mk timeline analyze` writes it).
pub const TIMELINE: &str = "audio/timeline.json";

/// The build's stages, in the order they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Scene,
    Sets,
    Props,
    Vehicles,
    Cast,
    Pose,
    Motion,
    Flight,
    Perform,
    Ribbons,
    Shots,
    Lights,
    Text,
    Keys,
    Breathe,
    Sim,
    Folds,
    Cloth,
    Stepped,
    Marionette,
    Wire,
    Yarn,
    Clip,
    Save,
    Bake,
}

impl Stage {
    pub const ALL: [Stage; 25] = [
        Stage::Scene,
        Stage::Sets,
        Stage::Props,
        Stage::Vehicles,
        Stage::Cast,
        Stage::Pose,
        Stage::Motion,
        Stage::Flight,
        Stage::Perform,
        Stage::Ribbons,
        Stage::Shots,
        Stage::Lights,
        Stage::Text,
        Stage::Keys,
        Stage::Breathe,
        Stage::Sim,
        Stage::Folds,
        Stage::Cloth,
        Stage::Stepped,
        Stage::Marionette,
        Stage::Wire,
        Stage::Yarn,
        Stage::Clip,
        Stage::Save,
        Stage::Bake,
    ];

    /// As `--stages`, the report and the log write it.
    pub fn name(self) -> &'static str {
        [
            "scene", "sets", "props", "vehicles", "cast", "pose", "motion", "flight", "perform", "ribbons", "shots", "lights",
            "text", "keys", "breathe", "sim", "folds", "cloth", "stepped", "marionette", "wire", "yarn", "clip", "save", "bake",
        ][self as usize]
    }

    pub fn read(name: &str) -> Option<Stage> {
        Stage::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// What a stage reports: its part of `mk build`'s JSON.
pub type Report = Table;

/// How a build is asked for, beside the project.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Where results are kept; the project's `.mk/cache` by default.
    pub cache: Option<PathBuf>,
    /// Where the save stage writes the scene.
    pub out: Option<PathBuf>,
    /// The stages to run; all by default.
    pub stages: Option<Vec<Stage>>,
    /// The folder of registered assets; `~/mk-assets` when empty.
    pub assets: PathBuf,
    /// The member whose tables alone changed: its bake alone.
    pub member: Option<String>,
    /// This build is the breathe stage's other palette ([`Ctx::probe`]).
    pub probe: bool,
}

pub struct Ctx {
    // -------------------------------------------------------------------------------- the project and the run
    pub project: Arc<Project>,
    /// The project's tables. The moves write the pose and perform tables they compile to into it, so a stage reads its own
    /// from here, never from `project.data`.
    pub data: Table,
    pub fps: f64,
    /// The scene's frame of clip second 0.
    pub frame0: i64,
    /// Clip seconds.
    pub duration: f64,
    /// The scene's first and last frame: the first lies before clip second 0, for the settle and the simulations.
    pub start: i64,
    pub end: i64,
    /// Frames from rest to the base pose, from `start` on.
    pub settle: i64,
    /// `[scene] lead`: a member with `shows` is performed and simulated from so many seconds before she is first seen to
    /// the last frame she is seen on, and held outside; None: on every frame, whatever she shows.
    pub lead: Option<f64>,
    pub palette: Palette,
    pub cache: Cache,
    pub out: Option<PathBuf>,
    pub stages: Vec<Stage>,
    pub assets: PathBuf,
    pub member: Option<String>,
    /// This is the light build of the other palette the breathe stage compares with.
    pub probe: bool,
    pub log_lines: Vec<String>,
    begun: Instant,

    // -------------------------------------------------------------------------------- what the stages build
    /// The scene.
    pub sc: Scene,
    /// By the sets, props, cast stages.
    pub sets: Named<Set>,
    pub props: Named<Prop>,
    pub cast: Named<Member>,
    /// By vehicles: each drive.
    pub vehicles: Named<Vehicle>,
    /// By flight, for wire: the props hung on their targets.
    pub flights: Named<Flown>,
    /// By text (type, ribbons of letters, ink): each entry's object.
    pub texts: Named<ObjectId>,
    /// By text: what draws each text object's letters at any values of its keyed channels; the bake reads it.
    pub typed: Named<Arc<mk_build::typed::Word>>,

    // -------------------------------------------------------------------------------- what the shots stage leaves
    /// Asset -> the materials on its members' meshes as the shots stage found them; None before it ran.
    pub look_owned: Option<BTreeMap<String, BTreeSet<String>>>,
    /// What the cameras read of the scene, for a camera made again on the built one.
    pub camera_reads: Option<CameraReads>,
    /// Camera -> a hash of it as the shots stage left it: which ones a later stage changed.
    pub camera_states: BTreeMap<String, String>,
    pub camera_facts: Option<CameraFacts>,
    /// A target named the active camera (a light aimed at it).
    pub camera_aimed: bool,
    /// Letters were laid on the picture where the cut's cameras see a point of the scene.
    pub camera_placed: bool,
    /// The looks' patterns and material rules, checked on the finished scene: what a later stage makes counts.
    pub look_checks: Vec<LookCheck>,

    // -------------------------------------------------------------------------------- what the bake takes
    /// The clip search was left to the bake's own walk.
    pub clip_in_bake: bool,
    /// Where the objects the clip search saw were.
    pub clip_reach: Option<Reach>,

    // -------------------------------------------------------------------------------- read once
    timelines: HashMap<PathBuf, Arc<Value>>,
    /// The places of a ring of letters' targets, by the target's JSON and its frames.
    pub ring_points: HashMap<(String, i64, i64), Arc<RingPoints>>,
}

/// What the cameras read of the scene, by frame.
#[derive(Clone, Debug, Default)]
pub struct CameraReads {
    /// Target (its key) -> frame -> its world point.
    pub points: BTreeMap<String, BTreeMap<i64, Vector3>>,
    /// Object a camera rides -> frame -> its world matrix.
    pub mounts: BTreeMap<String, BTreeMap<i64, Matrix4>>,
    /// Target (its key) -> the reference as the table has it.
    pub refs: BTreeMap<String, Value>,
}

/// Whether a camera can be made again on the built scene.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraFacts {
    /// Why not, for all of them.
    pub refused: Vec<String>,
    /// The cameras a stage after shots changed.
    pub touched: Vec<String>,
}

/// A look's pattern or rule that must match something in the finished scene.
#[derive(Clone, Debug, PartialEq)]
pub enum LookCheck {
    /// `who`'s look `kind` names objects by `pattern` in its `key`.
    Objects { who: String, kind: String, key: String, pattern: String },
    /// A vector look's rule for materials.
    Materials { place: String, tone: String, patterns: Vec<String> },
}

/// Where each object the clip search saw was: the box round it over each block of frames.
#[derive(Clone, Debug, Default)]
pub struct Reach {
    pub objects: Vec<String>,
    /// (object's place in `objects`, block, lowest corner, highest corner), world.
    pub boxes: Vec<(u32, i32, [f32; 3], [f32; 3])>,
}

/// A target's places over some frames.
#[derive(Clone, Debug, Default)]
pub struct RingPoints {
    pub world: Vec<Vector3>,
    /// Output -> its place in the picture (frame heights from the centre, x right, y up).
    pub screen: BTreeMap<String, Vec<[f64; 2]>>,
}

impl Ctx {
    pub fn new(project: Arc<Project>, options: Options) -> Result<Ctx> {
        let data: Table = project.data.iter().map(|(k, v)| (k.clone(), from_toml(v))).collect();
        let (fps, frame0, duration) = (project.fps, project.frame0, project.duration);
        let scene = data.get("scene");
        let frame = |key: &str, default: i64| match scene.and_then(|s| s.get(key)) {
            None => Ok(default),
            Some(v) => v.as_f64().map(|x| x as i64).ok_or_else(|| anyhow!("[scene] {key} = {}: expected a frame", v.repr())),
        };
        let end = frame("end", frame0 + (duration * fps).round_ties_even() as i64 - 1)?;
        let start = frame("start", (frame0 - (3.0 * fps) as i64).max(1))?;
        let settle = frame("settle_frames", 24)?;
        let lead = match scene.and_then(|s| s.get("lead")) {
            None => None,
            Some(v) => Some(v.as_f64().filter(|x| *x >= 0.0).ok_or_else(|| anyhow!("[scene] lead = {}: seconds, 0 or more", v.repr()))?),
        };
        let palette = if options.probe {
            let look = project.data.get("look").and_then(toml::Value::as_table);
            mk_build::breathe::palettes(look, "[look] breathe")?.1.context("a breathe probe of a project whose palette does not breathe")?
        } else {
            palette::of(&project.data)?
        };
        let assets = if options.assets.as_os_str().is_empty() { project.path("~/mk-assets") } else { options.assets };
        Ok(Ctx {
            cache: Cache::new(options.cache.unwrap_or_else(|| project.root.join(".mk/cache"))),
            project,
            data,
            fps,
            frame0,
            duration,
            start,
            end,
            settle,
            lead,
            palette,
            out: options.out,
            stages: options.stages.unwrap_or_else(|| Stage::ALL.to_vec()),
            assets,
            member: options.member,
            probe: options.probe,
            log_lines: Vec::new(),
            begun: Instant::now(),
            sc: Scene::start(),
            sets: Named::default(),
            props: Named::default(),
            cast: Named::default(),
            vehicles: Named::default(),
            flights: Named::default(),
            texts: Named::default(),
            typed: Named::default(),
            look_owned: None,
            camera_reads: None,
            camera_states: BTreeMap::new(),
            camera_facts: None,
            camera_aimed: false,
            camera_placed: false,
            look_checks: Vec::new(),
            clip_in_bake: false,
            clip_reach: None,
            timelines: HashMap::new(),
            ring_points: HashMap::new(),
        })
    }

    // -------------------------------------------------------------------------------- time
    /// The (fractional) frame of clip second `t`.
    pub fn frame(&self, t: f64) -> f64 {
        self.frame0 as f64 + t * self.fps
    }

    /// The clip second of a frame.
    pub fn time(&self, f: f64) -> f64 {
        (f - self.frame0 as f64) / self.fps
    }

    /// Every frame of the scene, `start ..= end`.
    pub fn frames(&self) -> Vec<f64> {
        (self.start..=self.end).map(|f| f as f64).collect()
    }

    /// The runs of frames member `name` can be seen on, first and last of each, by her `shows`: the blur reads one frame each
    /// side of what a frame shows. None for a member who always shows (or whose `shows` the cast stage refuses).
    pub fn seen(&self, name: &str) -> Option<Vec<[i64; 2]>> {
        let spec = self.entries("cast").find(|s| s.get("name").and_then(Value::as_str) == Some(name))?;
        let reach = mkr_rig::bakerows::shown::REACH as i64;
        let frame = |t: &Value| Some(mk_build::maths::frame_of(t.as_f64()?, self.fps, self.frame0 as f64));
        let mut out = Vec::new();
        for s in spec.get("shows")?.as_array()? {
            let [a, b] = s.as_array()?.as_slice() else { return None };
            out.push([(frame(a)? - reach).max(self.start), (frame(b)? - 1 + reach).min(self.end)]);
        }
        out.retain(|s| s[0] <= s[1]);
        out.sort_unstable();
        (!out.is_empty()).then_some(out)
    }

    /// The first and the last frame member `name` is performed and simulated on ([`Ctx::lead`]).
    pub fn window(&self, name: &str) -> [i64; 2] {
        let whole = [self.start, self.end];
        let Some((lead, seen)) = self.lead.zip(self.seen(name)) else { return whole };
        let last = seen.iter().map(|s| s[1]).max().unwrap_or(self.end);
        [(seen[0][0] - (lead * self.fps).ceil() as i64).max(self.start), last]
    }

    /// The frame the settled base pose stands on.
    pub fn settled(&self) -> i64 {
        self.start + self.settle
    }

    // -------------------------------------------------------------------------------- tables and files
    /// The entries of a list of tables, `[[key]]`.
    pub fn entries<'a>(&'a self, key: &str) -> impl DoubleEndedIterator<Item = &'a Table> + use<'a> {
        self.data.get(key).and_then(Value::as_array).map_or(&[][..], Vec::as_slice).iter().filter_map(Value::as_object)
    }

    /// The table `[section.<name>]`; None when there is none.
    pub fn section(&self, section: &str, name: &str) -> Option<&Table> {
        self.data.get(section)?.get(name)?.as_object()
    }

    /// A path a table names, from the project's folder (`~` is the home folder).
    pub fn path(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.project.path(rel)
    }

    /// Refuses the project's `[<section>.<name>]` tables that name no cast member (the project's `[[cast]]`, so a build
    /// that leaves out the cast stage checks the same) or hold a key the stage does not read.
    pub fn check_tables(&self, section: &str) -> Result<()> {
        let cast: Vec<&str> = self.project.entries("cast").filter_map(|c| c.get("name")?.as_str()).collect();
        match mk_build::tables::schema(section) {
            Some(schema) => mk_build::tables::check_section(section, self.project.data.get(section), &cast, schema),
            None => Ok(()),
        }
    }

    /// The timeline a table names with `timeline = "path"`; without the key the project's own [`TIMELINE`]. `place` names
    /// the table in an error. Each file is read once.
    pub fn timeline(&mut self, table: &Table, place: &str) -> Result<Arc<Value>> {
        let named = table.get("timeline");
        let rel = named.map_or(Some(TIMELINE), Value::as_str);
        let rel = rel.ok_or_else(|| anyhow!("{place}: timeline = {}: expected a path", named.repr_or_none()))?;
        let path = self.path(rel);
        if let Some(t) = self.timelines.get(&path) {
            return Ok(t.clone());
        }
        let text = mk_base::reads::read(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                let hint = if named.is_some() {
                    ""
                } else {
                    " (no `timeline` key: the default; run `mk timeline analyze` or set `timeline = \"path\"`)"
                };
                anyhow!("{place}: no timeline file {}{hint}", rel.repr())
            } else {
                anyhow!("{place}: cannot read the timeline {}: {e}", rel.repr())
            }
        })?;
        let t: Value = serde_json::from_slice(&text).map_err(|e| anyhow!("{place}: cannot read the timeline {}: {e}", rel.repr()))?;
        Ok(self.timelines.entry(path).or_insert(Arc::new(t)).clone())
    }

    // -------------------------------------------------------------------------------- the log
    /// A line of the build's log: `ctx.log(format_args!(..))`.
    pub fn log(&mut self, line: impl Display) {
        let line = format!("[{:6.1}s] {line}", self.begun.elapsed().as_secs_f64());
        eprintln!("BUILD {line}");
        self.log_lines.push(line);
    }

    /// A warning in the log.
    pub fn warn(&mut self, line: impl Display) {
        self.log(format_args!("WARNING {line}"));
    }
}

trait ReprOrNone {
    fn repr_or_none(&self) -> String;
}

impl ReprOrNone for Option<&Value> {
    fn repr_or_none(&self) -> String {
        self.map_or("None".to_owned(), |v| v.repr())
    }
}
