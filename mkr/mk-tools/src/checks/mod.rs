//! `mk check` (docs/design.md: Checks): named metrics on the built scene, each against its limits.
//!
//! A metric first says what it needs of the scene ([`need::Need`]); the needs of every check of a run are read in one
//! sample over the union of their frames ([`need::Data`]), then each works its numbers out of it. The two ray metrics cast
//! theirs ([`rays`]); the picture metrics read files. Values are within 1e-5 of the Python's.

pub mod camera;
pub mod clearance;
pub mod context;
pub mod form;
pub mod hands;
pub mod image;
pub mod joints;
pub mod motion;
pub mod need;
pub mod order;
pub mod play;
pub mod props;
pub mod rays;
pub mod ribbons;
pub mod scene;
pub mod skin;
pub mod space;
pub mod strands;
pub mod words;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, anyhow};
use mk_base::np::py_round;
use mk_base::project::{Project, parse_frames};
use mk_base::pyjson::{self, Repr, from_toml};
use mk_scene::Scene;
use serde_json::{Map, Value, json};

use crate::common::{CHECK_FAILED, KEPT, OrUsage, ProjectArg, emit, ended, local_time, usage};
use context::{Context, Table};
use need::{Data, Need};
use rays::Rays;

/// A metric's default limit.
#[derive(Clone, Copy, Debug)]
pub enum Limit {
    Whole(i64),
    Number(f64),
}

impl Limit {
    fn value(self) -> Value {
        match self {
            Limit::Whole(i) => json!(i),
            Limit::Number(v) => json!(v),
        }
    }
}

/// What a check is worked out from, once everything is read.
pub struct Run<'r> {
    pub data: Option<&'r Data>,
    pub frames: &'r [i64],
    /// The frames' rows in `data`.
    pub rows: &'r [usize],
    pub scene: Option<&'r mut Scene>,
    pub rays: &'r mut Rays,
}

impl<'r> Run<'r> {
    pub fn data(&self) -> &'r Data {
        self.data.expect("a metric that asked for something is given it")
    }
}

/// A metric's number and its detail.
pub type Answer = (f64, Table);
/// The work of a check after its needs are known.
pub type Compute<'a> = Box<dyn FnOnce(&mut Run) -> Result<Answer> + 'a>;

pub struct Metric {
    pub name: &'static str,
    /// Measured on frames of the scene (the picture metrics read files instead).
    pub on_frames: bool,
    /// Reads the shared sample (the ray metrics read the scene themselves).
    pub sampled: bool,
    pub min: Option<Limit>,
    pub max: Option<Limit>,
    pub plan: for<'a> fn(&'a Table, &'a Context<'a>, &mut Need) -> Result<Compute<'a>>,
}

const fn metric(name: &'static str, plan: for<'a> fn(&'a Table, &'a Context<'a>, &mut Need) -> Result<Compute<'a>>) -> Metric {
    Metric { name, on_frames: true, sampled: true, min: None, max: None, plan }
}

const fn at_most(max: f64, m: Metric) -> Metric {
    Metric { max: Some(Limit::Number(max)), ..m }
}

const fn at_least(min: f64, m: Metric) -> Metric {
    Metric { min: Some(Limit::Number(min)), ..m }
}

const fn alone(m: Metric) -> Metric {
    Metric { sampled: false, ..m }
}

const fn no_frames(m: Metric) -> Metric {
    Metric { on_frames: false, ..m }
}

pub const METRICS: &[Metric] = &[
    metric("framing", camera::framing),
    alone(metric("occlusion", camera::occlusion)),
    alone(metric("camera_inside", camera::camera_inside)),
    at_most(0.25, no_frames(metric("form", form::form))),
    at_most(10.0, metric("strum", props::strum)),
    at_most(8.0, metric("prop_body", props::prop_body)),
    at_most(60.0, metric("wrist_bend", hands::wrist_bend)),
    at_most(5.0, metric("hand_mirror", hands::hand_mirror)),
    at_least(0.3, metric("mic_palm", hands::mic_palm)),
    at_least(0.0, metric("hand_room", hands::hand_room)),
    alone(no_frames(metric("flicker", image::flicker))),
    alone(no_frames(metric("palette", image::palette))),
    metric("jitter", motion::jitter),
    metric("contact", motion::contact),
    metric("penetration", motion::penetration),
    at_least(0.0, metric("clearance", clearance::clearance)),
    metric("foot_slide", motion::foot_slide),
    at_most(10.0, metric("ground", motion::ground)),
    metric("joint_limits", joints::joint_limits),
    at_most(40.0, metric("stillness", motion::stillness)),
    at_most(20.0, metric("arm_sweep", joints::arm_sweep)),
    Metric { max: Some(Limit::Whole(0)), ..alone(metric("order_flips", order::order_flips)) },
    at_most(0.0, metric("string_play", play::string_play)),
    at_least(0.0, metric("ribbon_clear", ribbons::ribbon_clear)),
    at_most(0.15, metric("skin_collapse", skin::skin_collapse)),
    Metric { max: Some(Limit::Whole(0)), ..metric("strands_over", strands::strands_over) },
];

fn find(name: &str) -> Option<&'static Metric> {
    METRICS.iter().find(|m| m.name == name)
}

fn names() -> String {
    let mut n: Vec<&str> = METRICS.iter().map(|m| m.name).collect();
    n.sort_unstable();
    n.join(", ")
}

/// The words of a metric, empty for one there is not.
pub fn doc(metric: &str) -> &'static str {
    words::WORDS.iter().find(|w| w.0 == metric).map_or("", |w| w.1)
}

// ------------------------------------------------------------------------------------------------ running
/// A check to run: a project's `[[check]]`, or one asked for.
#[derive(Clone, Debug)]
pub struct Check {
    pub name: Option<String>,
    pub metric: String,
    pub args: Table,
    pub frames: Option<String>,
    pub min: Value,
    pub max: Value,
}

impl Check {
    fn of(c: &toml::Table) -> Check {
        let word = |k: &str| c.get(k).and_then(toml::Value::as_str).map(str::to_owned);
        let own = |k: &str| c.get(k).map_or(Value::Null, from_toml);
        Check {
            name: word("name"),
            metric: word("metric").unwrap_or_default(),
            args: own("args").as_object().cloned().unwrap_or_default(),
            frames: c.get("frames").map(|f| f.as_str().map_or_else(|| f.to_string(), str::to_owned)),
            min: own("min"),
            max: own("max"),
        }
    }

    fn frames(&self, ctx: &Context, given: Option<&str>) -> Result<Vec<i64>> {
        match (given.or(self.frames.as_deref()), ctx.project) {
            (None, None) => Err(anyhow!("check {}: give frames (no project to default to)", self.name.repr())),
            (None, Some(p)) => Ok((p.frame0..=p.last_frame()).collect()),
            (Some(s), p) => Ok(parse_frames(s, p)?.into_iter().map(|f| f as i64).collect()),
        }
    }
}

/// Whether a value lies within its limits (either may be missing).
fn within(v: f64, min: &Value, max: &Value) -> bool {
    !v.is_nan() && min.as_f64().is_none_or(|m| v >= m) && max.as_f64().is_none_or(|m| v <= m)
}

/// Runs checks on a scene: each one's result (name, metric, args, value, min, max, ok, detail; an error in their place).
/// The scene is opened once for all of them. The checks of the same frames share one reading of it: reading what all of
/// them need on the frames of all of them would grow with the square of their number.
pub fn run_checks(checks: &[Check], ctx: &Context, scene: &mut Option<Scene>, given: Option<&str>) -> Result<Vec<Table>> {
    /// Checks of the same frames: what they need, and each one's place, its own frames and what is left to work out.
    struct Group<'a> {
        frames: Vec<i64>,
        need: Need,
        todo: Vec<(usize, &'static Metric, Vec<i64>, Compute<'a>)>,
    }
    let object = |v: Value| if let Value::Object(o) = v { o } else { Map::new() };
    let mut results: Vec<Table> = vec![Map::new(); checks.len()];
    let mut groups: Vec<Group> = Vec::new();
    for (i, c) in checks.iter().enumerate() {
        let Some(m) = find(&c.metric) else {
            results[i] = object(json!({
                "name": c.name, "metric": c.metric, "ok": false, "error": format!("unknown metric (have {})", names()),
            }));
            continue;
        };
        let planned = (|| {
            let own = if m.on_frames { c.frames(ctx, given)? } else { vec![] };
            let mut read = if m.sampled { own.clone() } else { vec![] };
            read.sort_unstable();
            read.dedup();
            let at = groups.iter().position(|g| g.frames == read).unwrap_or_else(|| {
                groups.push(Group { frames: read, need: Need::default(), todo: Vec::new() });
                groups.len() - 1
            });
            let compute = (m.plan)(&c.args, ctx, &mut groups[at].need)?;
            groups[at].todo.push((i, m, own, compute));
            Ok::<_, anyhow::Error>(())
        })();
        if let Err(e) = planned {
            results[i] = object(json!({"name": c.name, "metric": m.name, "ok": false, "error": format!("{e:#}")}));
        }
    }
    let mut rays = Rays::new();
    for Group { frames: read, need, todo } in groups.into_iter().filter(|g| !g.todo.is_empty()) {
        let data = match scene {
            Some(sc) if (!read.is_empty() || need.has_meshes()) && !need.is_empty() => Some(Data::read(sc, &need, &read, ctx.project)?),
            _ => None,
        };
        for (i, m, frames, compute) in todo {
            let c = &checks[i];
            let mut out = object(json!({"name": c.name.as_deref().unwrap_or(m.name), "metric": m.name, "args": c.args}));
            let rows = data.as_ref().filter(|_| m.sampled).map_or(vec![], |d| d.rows(&frames));
            let mut run = Run { data: data.as_ref(), frames: &frames, rows: &rows, scene: scene.as_mut(), rays: &mut rays };
            match compute(&mut run) {
                Err(e) => {
                    out.insert("ok".into(), json!(false));
                    out.insert("error".into(), json!(format!("{e:#}")));
                }
                Ok((value, detail)) => {
                    let (mut min, mut max) = (c.min.clone(), c.max.clone());
                    if min.is_null() && max.is_null() {
                        let own = |l: Option<Limit>| l.map_or(Value::Null, Limit::value);
                        (min, max) = (own(m.min), own(m.max));
                    }
                    out.insert("value".into(), json!(py_round(value, 4)));
                    let ok = within(value, &min, &max);
                    for (k, v) in [("min", min), ("max", max)] {
                        if !v.is_null() {
                            out.insert(k.into(), v);
                        }
                    }
                    out.insert("ok".into(), json!(ok));
                    out.insert("detail".into(), Value::Object(detail));
                }
            }
            results[i] = out;
        }
    }
    Ok(results)
}

// ------------------------------------------------------------------------------------------------ the last results
/// What the last run of a project's checks said.
pub struct Results {
    /// The scene they ran on.
    pub scene: Value,
    /// Each `[[check]]` of the project with its last result; one never run holds its name and metric.
    pub results: Vec<Map<String, Value>>,
}

fn kept_results(proj: &Project) -> Value {
    crate::common::read_json(&proj.root.join(".mk").join("checks.json")).unwrap_or_default()
}

/// The project's `[[check]]` entries, each with its last result.
pub fn last_results(proj: &Project) -> Results {
    let doc = kept_results(proj);
    let kept = doc["results"].as_array().map_or(&[][..], Vec::as_slice);
    let results = proj.entries("check").map(|c| {
        let own = |k: &str| c.get(k).map_or(Value::Null, from_toml);
        let name = own("name");
        let last = kept.iter().rev().filter_map(Value::as_object).find(|r| r.get("name").unwrap_or(&Value::Null) == &name);
        last.cloned().unwrap_or_else(|| match json!({"name": name, "metric": own("metric")}) {
            Value::Object(o) => o,
            _ => Map::new(),
        })
    });
    Results { scene: doc["scene"].clone(), results: results.collect() }
}

/// Keeps a run in .mk/checks.json: these checks' results over their last, the others' as they were, in mk.toml's order.
fn keep_results(proj: &Project, results: &[Table], scene: &Value) -> Result<()> {
    let doc = kept_results(proj);
    let mut kept: Vec<Table> = doc["results"].as_array().into_iter().flatten().filter_map(Value::as_object).cloned().collect();
    let now = json!(local_time("%Y-%m-%dT%H:%M:%S")?);
    for r in results {
        let mut r = r.clone();
        r.insert("ran".into(), now.clone());
        match kept.iter_mut().find(|k| k.get("name") == r.get("name")) {
            Some(k) => *k = r,
            None => kept.push(r),
        }
    }
    let order: Vec<Value> = proj.entries("check").map(|c| c.get("name").map_or(Value::Null, from_toml)).collect();
    kept.sort_by_key(|k| order.iter().position(|n| Some(n) == k.get("name")).unwrap_or(order.len()));
    let path = proj.mk_dir()?.join("checks.json");
    crate::common::write(&path, pyjson::dumps(&json!({"scene": scene, "results": kept}), KEPT)?)
}

// ------------------------------------------------------------------------------------------------ the command
const HELP: &str = "\
Measure a scene and compare against thresholds.

With no METRIC, runs every [[check]] in mk.toml (or the ones named by --only). With a METRIC, runs that one metric
ad hoc. All sampled metrics share one pass over the union of their frames. The scene: the given scene file, else the
project's last build.

A [[check]] entry is  name, metric, args = {...} (the metric's arguments, below), frames (a frame spec, default the
whole clip), min and max. It passes when min <= value <= max; a metric with a default limit (form 0.25, prop_body 8,
strum 10, wrist_bend 60, hand_mirror 5, mic_palm at least 0.3, hand_room at least 0, skin_collapse 0.15) uses it when the
entry gives neither. A check that cannot be computed fails with an `error`. Exit 1 when any check fails, 0 when all pass. The
project's checks keep their last results in .mk/checks.json (the site's Checks tab reads them; not with --frames).
In a project, the report's `warnings` (also printed) name in one line each every shot whose own look keys (`sketch`,
`materials`, `light`, `hide`...) a [[medium]] window replaces where it holds the frames.

Metrics (mk check --list for their arguments):
  jitter         shake of hair / ears / tails relative to the head (ratio; calm < 0.5)
  contact        distance between two tracked points (nib on paper, hand on a wheel)
  penetration    chains sinking into the body and scene colliders (mm)
  foot_slide     planted feet sliding (mm per frame)
  joint_limits   elbows, knees, wrists, neck, spine, arm twists in human ranges (degrees over)
  skin_collapse  a limb's skin pulled in or out against its rest, a twisted sleeve's candy wrapper (share of its size)
  framing        subject inside every output's safe area (margin)
  occlusion      subject hidden behind objects (share of points)
  camera_inside  camera inside a closed mesh (frames)
  flicker        temporal noise in rendered frames
  palette        near-black share / distance to a palette in rendered frames
  form           how blocky a prop's modelled shapes are (0 smooth .. 1 boxes; hero props stay under 0.25)
  strum          the pick against the strings at every stroke of a strum spec: distance at the strike (mm), timing in detail
  prop_body      a prop's geometry inside the character's collision bodies (mm; a guitar resting on the body)
  wrist_bend     a hand's bend from its forearm while its moves hold it (degrees; the moves library keeps it under 60)
  hand_mirror    a two-hand move's hands, each against the other's mirror image across the body (mm)
  mic_palm       a fist round a mic or a hammer, its palm's share toward the body (the library keeps it over 0.3)
  hand_room      a hand at a place that does not touch the body, its room to the collision bodies (mm)

Examples:
  mk check                                         # the project's checks
  mk check --only \"back hair is calm\" --frames 181:400
  mk check jitter --args '{\"family\": \"back_hair\"}' --max 0.5 --frames 181:918
  mk check contact --args '{\"a\": \"obj(\\\"Pen\\\").loc\", \"b\": \"track:nib.target\", \"when\": \"track:nib.writing\"}' --max 0.1
  mk check build/film.scene form --args '{\"prop\": \"car\"}'      # a prop's boxiness, worst parts in detail
";

/// measure and compare against thresholds
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// an ad-hoc check: an optional scene file (default: the project's last build), and the metric to run
    #[arg(value_name = "[SCENE] [METRIC]")]
    pub args_pos: Vec<String>,
    /// metric arguments as JSON (ad-hoc metric)
    #[arg(long = "args", value_name = "METRIC_ARGS", default_value = "{}")]
    pub metric_args: String,
    /// fail above this value (ad-hoc metric)
    #[arg(long, allow_negative_numbers = true)]
    pub max: Option<f64>,
    /// fail below this value (ad-hoc metric)
    #[arg(long, allow_negative_numbers = true)]
    pub min: Option<f64>,
    /// name for the ad-hoc check
    #[arg(long)]
    pub name: Option<String>,
    /// run only these project checks (repeatable)
    #[arg(long, value_name = "NAME")]
    pub only: Vec<String>,
    /// override every check's frames (frame spec: 181:280, 181:280:5, 100,140,200, t=1.5:3.0 in clip seconds, all)
    #[arg(long)]
    pub frames: Option<String>,
    /// list metrics with their arguments
    #[arg(long)]
    pub list: bool,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// The scene named first among a command's words, taken from them.
pub(crate) fn scene_word(words: &mut Vec<String>) -> Option<PathBuf> {
    let first = words.first()?;
    let is = first.ends_with(".blend") || scene::is_scene(&mk_base::config::expand(first));
    is.then(|| words.remove(0).into())
}

fn listed() -> Value {
    let mut all: Vec<&Metric> = METRICS.iter().collect();
    all.sort_by_key(|m| m.name);
    Value::Object(all.into_iter().map(|m| {
        let words = words::WORDS.iter().find(|w| w.0 == m.name).expect("every metric has its words");
        let args: Table = words.2.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
        let mut row = json!({"doc": words.1, "args": args});
        for (k, l) in [("default_max", m.max), ("default_min", m.min)] {
            if let Some(l) = l {
                row[k] = l.value();
            }
        }
        (m.name.to_owned(), row)
    }).collect())
}

pub fn run(args: Args) -> Result<()> {
    if args.list {
        return emit(&listed());
    }
    let proj = args.project.find()?;
    let mut pos = args.args_pos.clone();
    let named = scene_word(&mut pos);
    let checks: Vec<Check> = match &pos[..] {
        [metric] => {
            let own: Value = serde_json::from_str(&args.metric_args).map_err(|e| usage(format_args!("--args is not valid JSON: {e}")))?;
            if find(metric).is_none() {
                return Err(usage(format_args!("unknown metric {} (have {})", metric.repr(), names())));
            }
            vec![Check {
                name: Some(args.name.clone().unwrap_or_else(|| metric.clone())),
                metric: metric.clone(),
                args: own.as_object().cloned().unwrap_or_default(),
                frames: None,
                min: args.min.map_or(Value::Null, |v| json!(v)),
                max: args.max.map_or(Value::Null, |v| json!(v)),
            }]
        }
        [] => {
            let Some(p) = &proj else { return Err(usage("no mk.toml here: pass a METRIC (and a scene), or run inside a project")) };
            let all: Vec<Check> = p.entries("check").map(Check::of).collect();
            let have = all.iter().map(|c| c.name.clone()).collect::<Vec<_>>();
            let missing: BTreeSet<&String> = args.only.iter().filter(|n| !have.iter().flatten().any(|h| h == *n)).collect();
            if !missing.is_empty() {
                return Err(usage(format_args!("no checks named {} (have {})", pyjson::sorted(missing), have.repr())));
            }
            all.into_iter().filter(|c| args.only.is_empty() || c.name.as_ref().is_some_and(|n| args.only.contains(n))).collect()
        }
        _ => return Err(usage("pass at most one METRIC")),
    };
    if checks.is_empty() {
        return Err(usage("the project has no [[check]] entries"));
    }
    let needs = checks.iter().filter_map(|c| find(&c.metric)).any(|m| m.on_frames || m.sampled);
    let path = if needs || named.is_some() { scene::scene_for(named.as_deref(), proj.as_ref()).or_usage()? } else { None };
    if needs && path.is_none() {
        return Err(usage("no scene: pass a scene file, or run inside a project whose mk.toml sets [project] blend"));
    }
    let start = Instant::now();
    let mut sc = path.as_deref().map(scene::open).transpose()?;
    let ctx = Context::new(proj.as_ref());
    let results = run_checks(&checks, &ctx, &mut sc, args.frames.as_deref())?;
    let passed = results.iter().filter(|r| r["ok"] == json!(true)).count();
    let failed = results.len() - passed;
    let scene = json!(path);
    if let Some(p) = proj.as_ref().filter(|_| pos.is_empty() && args.frames.is_none()) {
        keep_results(p, &results, &scene)?;
    }
    let mut out = json!({
        "ok": failed == 0, "passed": passed, "failed": failed, "seconds": py_round(start.elapsed().as_secs_f64(), 2),
        "scene": scene, "results": results,
    });
    let warnings = proj.as_ref().map_or(vec![], |p| mk_film::cut::medium::replaced(&p.data, p.fps, p.frame0));
    for w in &warnings {
        eprintln!("mk check: {w}");
    }
    if !warnings.is_empty() {
        out["warnings"] = json!(warnings);
    }
    emit(&out)?;
    ended(if failed == 0 { 0 } else { CHECK_FAILED })
}
