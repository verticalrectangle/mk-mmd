//! shots: the cut. One camera per shot and output, keyed per frame (no constraints), cut with timeline markers
//! (docs/design.md: Shots).
//!
//! The scene keeps the shot table in `mk_shots` ([`Entry`]: per output the shot's normalised look, colours resolved; the
//! frames the cameras are keyed over), the `[[medium]]` windows in `mk_medium`, the rings in `mk_rings` with the clip's fps
//! and frame0, the freezes in `mk_freeze`: what a render and the bake read. A `plate` is a shot that only a transition,
//! an insert or an effect takes frames from; a shot of the cut that lends frames is keyed over those too. Grade A up to the
//! cameras' paths ([`crate::camera`]).

use crate::camera::{Moves, Reads, Shoot, Span, Spec, Wanted};
use crate::looks::{self, Entry, Looks, aspect, object_records, shot_at, shot_table};
use anyhow::{Result, anyhow, bail, ensure};
use mk_base::project::{Output, Project};
use mk_base::pyjson::{Repr, Style, dumps};
use mk_base::table::{number, truthy};
use mk_build::{fisheye, shotspec};
use mk_ctx::{Ctx, CameraReads, LookCheck, Report, Table};
use mk_film::cut::look::{self, Look};
use mk_film::cut::medium::{self, Medium};
use mk_film::cut::{CutPlan, frame_of, rings, spans};
use mk_scene::{Interp, KeyOptions, KeyWrite, Object, ObjectId, Scene, Val};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;

/// A shot as the project's tables have it, with its place in time.
struct Planned {
    /// Its number among the `[[shot]]`s.
    index: usize,
    name: String,
    from: i64,
    to: i64,
    plate: bool,
    /// Its own frames and those it lends.
    span: Span,
    /// An output's camera each.
    cameras: Vec<Spec>,
}

/// Everything the stage works from but the scene.
struct Film<'a> {
    data: &'a toml::Table,
    outputs: &'a [Output],
    plan: CutPlan,
    shots: Vec<Planned>,
}

/// A built scene's shots, each with its looks' text.
type Built = Vec<(Entry, String)>;

/// What is made: a whole cut, some shots' cameras again (every look as built), or every look again (the cameras as built).
enum Make<'a> {
    All(Looks),
    Cameras { shots: &'a [String], built: Built },
    Looks { looks: Looks, built: Built },
}

impl Make<'_> {
    fn cameras_of(&self, shot: &str) -> bool {
        match self {
            Make::All(_) => true,
            Make::Cameras { shots, .. } => shots.iter().any(|s| s == shot),
            Make::Looks { .. } => false,
        }
    }

    fn built(&self, shot: &str) -> Result<&(Entry, String)> {
        let built = match self {
            Make::All(_) => &[][..],
            Make::Cameras { built, .. } | Make::Looks { built, .. } => built,
        };
        built.iter().find(|e| e.0.name == shot).ok_or_else(|| anyhow!("the built scene has no shot {}", shot.repr()))
    }
}

fn outputs(ctx: &Ctx) -> Vec<Output> {
    if !ctx.project.outputs.is_empty() {
        return ctx.project.outputs.clone();
    }
    let render = &ctx.sc.info().render.0;
    let side = |k: &str| render.get(k).and_then(Val::as_i64).unwrap_or(0) as u32;
    vec![Output { name: "main".into(), size: [side("resolution_x"), side("resolution_y")] }]
}

impl<'a> Film<'a> {
    /// The project's shots checked and placed; a plate nothing takes frames from is left out with a warning.
    fn read(ctx: &Ctx, project: &'a Project, outputs: &'a [Output], wanted: &mut Wanted) -> Result<(Film<'a>, Vec<String>)> {
        let data = &project.data;
        let mut warnings = Vec::new();
        let plan = CutPlan::of(data, ctx.fps, ctx.frame0, &ctx.palette)?;
        let names: Vec<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
        let tables: Vec<&toml::Table> = project.entries("shot").collect();
        for t in &tables {
            shotspec::check(t, &names)?;
        }
        let layers = plan.demands(None)?;
        let needs = layers.needs();
        let mut shots: Vec<Planned> = Vec::with_capacity(tables.len());
        for (index, table) in tables.into_iter().enumerate() {
            let name = table.get("name").and_then(toml::Value::as_str).ok_or_else(|| anyhow!("a [[shot]] without a `name`"))?;
            let who = format!("shot {}", name.repr());
            let (need, plate) = (needs.get(name), table.get("plate").is_some_and(truthy));
            if plate && need.is_none() {
                warnings.push(format!(
                    "{who}: plate = true but no [[transition]], [[insert]] or [[fx]] collage takes frames from it; skipped"
                ));
                continue;
            }
            let at = |k: &str| -> Result<i64> {
                let v = table.get(k).ok_or_else(|| anyhow!("{who} needs from and to (or plate = true)"))?;
                Ok(frame_of(number(v, format_args!("{who} {k}"))?, ctx.fps, ctx.frame0))
            };
            let (from, to) = match need {
                Some(n) if !table.contains_key("from") => (n[0], n[1]), // a plate lives where it is wanted
                _ => (at("from")?, at("to")?),
            };
            let (lo, hi) = need.map_or((from, to), |n| (from.min(n[0]), to.max(n[1])));
            if lo < ctx.start {
                bail!(
                    "{who}: a transition or insert takes frames from it as early as {lo}, before the scene's first frame {} \
                     (lower [scene] start)",
                    ctx.start
                );
            }
            let (first, last) = (ctx.start.max(lo - 2), ctx.end.min(hi + 2));
            ensure!(first <= last, "{who}: its frames {from}..{to} are not in the scene ({}..{})", ctx.start, ctx.end);
            let own = (first.max(from - 2), last.min(to + 2));
            let span = Span { first, last, own: (own.0 <= own.1).then_some(own), from };
            let cameras = outputs
                .iter()
                .map(|o| Spec::read(&shotspec::merged(table, aspect(table, &o.name)), name, &o.name, o.size, wanted))
                .collect::<Result<_>>()?;
            shots.push(Planned { index, name: name.to_owned(), from, to, plate, span, cameras });
        }
        Ok((Film { data, outputs, plan, shots }, warnings))
    }
}

/// [`Film::read`] with its warnings told and, beside it, every look (when `looks`).
fn read<'a>(ctx: &mut Ctx, project: &'a Project, outputs: &'a [Output], wanted: &mut Wanted, looks: bool) -> Result<(Film<'a>, Option<Looks>)> {
    let none = Default::default();
    let owned: HashMap<String, Vec<String>> =
        ctx.look_owned.as_ref().unwrap_or(&none).iter().map(|(k, v)| (k.clone(), v.iter().cloned().collect())).collect();
    let (film, looks) = rayon::join(
        || Film::read(ctx, project, outputs, wanted),
        || {
            looks.then(|| {
                Looks::read(&looks::Film {
                    data: &project.data,
                    outputs,
                    palette: &ctx.palette,
                    owned: &owned,
                    fps: ctx.fps,
                    frame0: ctx.frame0,
                    end: ctx.end,
                })
            })
        },
    );
    let (film, warnings) = film?;
    warnings.iter().for_each(|w| ctx.warn(w));
    Ok((film, looks.transpose()?))
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let project = ctx.project.clone();
    if project.entries("shot").next().is_none() {
        return Ok(Report::new());
    }
    owned(ctx);
    let mut wanted = Wanted::default();
    let outputs = outputs(ctx);
    let (film, looks) = read(ctx, &project, &outputs, &mut wanted, true)?;
    let frame = |t: f64| frame_of(t, film.plan.fps, film.plan.frame0);
    // the frame the cameras read last: the scene is left there
    let last = film.shots.last().and_then(|s| Some(s.cameras.last()?.last_read(&s.span, frame)));
    let outside: Vec<_> = film.shots.iter().flat_map(|s| s.cameras.iter().filter_map(|c| c.outside(&s.span, frame))).collect();
    let (reads, mut walk) = Reads::walk(ctx, wanted, last, &outside)?;
    let read_nothing = walk.is_empty();
    let report = make(ctx, &film, &Make::All(looks.expect("asked for")), Some(&reads))?;
    let (kept, more) = reads.keep(ctx.end);
    if let Some(last) = last.filter(|_| more || read_nothing) {
        // the cameras evaluated beside what they read, on the frame they read last
        let camera = ctx.sc.camera();
        for c in film.shots.iter().flat_map(|s| &s.cameras).filter_map(|c| ctx.sc.find::<Object>(&c.name)) {
            walk.world(c);
        }
        ctx.sc.stand_after(&walk, last as f64)?;
        if !more {
            set_camera(&mut ctx.sc, camera);
        }
    }
    ctx.camera_reads = Some(kept);
    Ok(report)
}

/// A look made again ([`relook`]) that the built scene cannot answer as a build would.
#[derive(Debug)]
pub struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// On the built scene, every shot's and window's look made again from today's tables, every camera kept as it is.
/// `ctx.look_owned` holds what the build's stage found of the cast's materials (a stage after it may add some). An error
/// that is a [`Refused`]: a reflection on an object no look of the built scene had (whether it was a mesh when the stage
/// ran cannot be told here).
pub fn relook(ctx: &mut Ctx) -> Result<Report> {
    let project = ctx.project.clone();
    let outputs = outputs(ctx);
    let (film, looks) = read(ctx, &project, &outputs, &mut Wanted::default(), true)?;
    let looks = looks.expect("asked for");
    let built = shot_table(&ctx.sc)?;
    let glass = |text: &str| -> Result<Vec<String>> {
        if !text.contains("{\"reflection\": ") {
            return Ok(Vec::new());
        }
        let looks: HashMap<String, Look> = serde_json::from_str(text)?;
        Ok(looks.into_values().filter_map(|l| if let Look::Reflection(r) = l { Some(r.object) } else { None }).collect())
    };
    let had = built.iter().map(|b| glass(&b.1)).collect::<Result<Vec<_>>>()?.concat();
    for shot in &film.shots {
        let looks = looks.shots[shot.index].iter().flat_map(|l| &l.looks);
        let new = looks.filter_map(|l| if let Look::Reflection(r) = &l.1 { Some(&r.object) } else { None }).find(|o| !had.contains(o));
        if let Some(object) = new {
            return Err(Refused(format!("shot {}: a reflection on {}, which no look of the built scene had", shot.name.repr(), object.repr())).into());
        }
    }
    make(ctx, &film, &Make::Looks { looks, built }, None)
}

/// On the built scene, the cameras of `shots` made again from what the build's shots stage read (`kept`), every other
/// camera and every look kept as it is. An error that is a [`crate::camera::Missing`]: a camera reads what was not kept.
/// Answers the stage's report of the shots made again.
pub fn replay(ctx: &mut Ctx, shots: &[String], kept: &CameraReads) -> Result<Report> {
    let project = ctx.project.clone();
    let mut wanted = Wanted::default();
    let outputs = outputs(ctx);
    let (film, _) = read(ctx, &project, &outputs, &mut wanted, false)?;
    let reads = Reads::kept(wanted, kept);
    let built = shot_table(&ctx.sc)?;
    let cameras = ctx.sc.make_collection("Cameras", None)?;
    let order = ctx.sc[cameras].objects.clone();
    for (_, cam) in built.iter().filter(|e| shots.contains(&e.0.name)).flat_map(|e| &e.0.cameras) {
        remove_camera(&mut ctx.sc, cam)?;
    }
    let mut report = make(ctx, &film, &Make::Cameras { shots, built }, Some(&reads))?;
    // the collection's order as the stage made it
    for ob in order.iter().filter_map(|n| ctx.sc.find::<Object>(n)).collect::<Vec<_>>() {
        ctx.sc.unlink(ob, cameras)?;
        ctx.sc.link(ob, Some(cameras))?;
    }
    ctx.sc.update()?;
    report.retain(|k, _| shots.contains(k));
    Ok(report)
}

/// A shot's camera gone with its data and their actions, so one made again takes its names.
fn remove_camera(sc: &mut Scene, name: &str) -> Result<()> {
    let Some(ob) = sc.find::<Object>(name) else { return Ok(()) };
    let actions: Vec<_> = sc.action_of(ob).into_iter().chain(sc.data(ob).and_then(|d| sc.action_of(d))).collect();
    sc.remove_object(ob)?;
    actions.into_iter().try_for_each(|a| sc.remove(a))
}

/// `ctx.look_owned`: by asset, the materials on the meshes its cast members' armatures deform. Taken when the stage runs,
/// and kept for a look made again on the built scene.
fn owned(ctx: &mut Ctx) {
    let mut out = std::collections::BTreeMap::new();
    for spec in ctx.project.entries("cast") {
        let of = |k: &str| spec.get(k).and_then(toml::Value::as_str).filter(|s| !s.is_empty());
        let (Some(asset), Some(m)) = (of("asset"), of("name").and_then(|n| ctx.cast.get(n))) else { continue };
        let names: &mut std::collections::BTreeSet<String> = out.entry(asset.to_owned()).or_default();
        for ob in mk_ctx::rig::model_meshes(&mut ctx.sc, m.arm) {
            names.extend(ctx.sc[ob].material_slots.iter().filter_map(|s| s.material.clone()));
        }
    }
    ctx.look_owned = Some(out);
}

fn set_camera(sc: &mut Scene, camera: Option<ObjectId>) {
    let name = camera.map(|c| sc.name(c).to_owned());
    sc.edit_info().camera = name;
}

/// The stage on a film read: cameras, looks, markers, the shot table, and what goes beside it.
fn make(ctx: &mut Ctx, film: &Film, how: &Make, reads: Option<&Reads>) -> Result<Report> {
    let collection = ctx.sc.make_collection("Cameras", None)?;
    let looks = match how {
        Make::All(looks) | Make::Looks { looks, .. } => Some(looks),
        Make::Cameras { .. } => None,
    };
    ctx.sc.edit_info().markers.clear();
    // every camera's path at once; the first shot's error is the one told
    let jobs: Vec<(usize, usize)> = (0..film.shots.len())
        .filter(|&s| how.cameras_of(&film.shots[s].name))
        .flat_map(|s| (0..film.outputs.len()).map(move |o| (s, o)))
        .collect();
    let paths: Vec<Result<Shoot>> = match reads {
        Some(reads) => jobs
            .par_iter()
            .map(|&(s, o)| {
                let shot = &film.shots[s];
                shot.cameras[o].shoot(reads, &shot.span, &film.plan, &shot.name)
            })
            .collect(),
        None => Vec::new(),
    };
    let paths = paths.into_iter().collect::<Result<Vec<Shoot>>>()?;

    let mut table: Vec<Entry> = Vec::with_capacity(film.shots.len());
    let mut texts = Vec::with_capacity(film.shots.len());
    let mut report = Report::new();
    let mut lenses: HashMap<(String, String), Value> = HashMap::new();
    let mut keyed = Vec::with_capacity(paths.len());
    let mut done = paths.iter();
    for shot in &film.shots {
        let who = format!("shot {}", shot.name.repr());
        let (mut cameras, mut moves) = (Vec::new(), Table::new());
        for (o, spec) in film.outputs.iter().zip(&shot.cameras) {
            let (name, lens) = if how.cameras_of(&shot.name) {
                let (cam, data, lens) = spec.make(&mut ctx.sc, collection)?;
                let path = done.next().expect("a path for every camera made");
                keyed.push((cam, data, spec, path, shot.span));
                if let Some(m) = moved(&path.moves) {
                    moves.insert(o.name.clone(), m);
                }
                (spec.name.clone(), lens)
            } else {
                let name = how.built(&shot.name)?.0.camera(&o.name).unwrap_or(&spec.name).to_owned();
                let lens = match (&spec.fisheye, ctx.sc.find::<Object>(&name).and_then(|c| ctx.sc.data(c))) {
                    (Some(_), Some(mk_scene::Data::Camera(c))) => ctx.sc[c].props.0.get("fisheye_lens").and_then(Val::as_f64),
                    _ => None,
                };
                (name, lens.map(|l| mk_base::np::py_round(l, 4)))
            };
            if let (Some(fe), Some(lens)) = (&spec.fisheye, lens) {
                lenses.insert((shot.name.clone(), o.name.clone()), fisheye_report(fe, lens));
            }
            cameras.push((o.name.clone(), name));
        }
        let (styles, kinds): (&str, Vec<(String, String)>) = match looks.map(|l| &l.shots[shot.index]) {
            Some(Err(e)) => bail!("{e:#}"),
            Some(Ok(l)) => {
                for (o, look) in &l.looks {
                    if let Look::Reflection(r) = look
                        && ctx.sc.find::<Object>(&r.object).is_none_or(|g| ctx.sc[g].kind != "MESH")
                    {
                        bail!(
                            "{who} ({o}): reflection object {} is not a mesh in the scene (list them with `mk q BLEND --list objects`)",
                            r.object.repr()
                        );
                    }
                }
                (&l.text, l.looks.iter().map(|(o, l)| (o.clone(), l.kind().to_owned())).collect())
            }
            None => {
                let text = &how.built(&shot.name)?.1;
                let looks: Table = if text.is_empty() || !how.cameras_of(&shot.name) { Table::new() } else { serde_json::from_str(text)? };
                (text, looks.into_iter().filter_map(|(o, l)| Some((o, l.as_object()?.keys().next()?.clone()))).collect())
            }
        };
        let entry = Entry {
            name: shot.name.clone(),
            from: shot.from,
            to: shot.to,
            cameras,
            keyed: [shot.span.first, shot.span.last],
            plate: shot.plate,
        };
        if !shot.plate {
            let cam = ctx.sc.get::<Object>(&entry.cameras[0].1)?;
            ctx.sc.make_marker(&shot.name, shot.from as i32, Some(cam));
        }
        let mut said = json!({"frames": [entry.from, entry.to], "keyed": entry.keyed});
        said["cameras"] = Value::Object(entry.cameras.iter().map(|(k, v)| (k.clone(), v.clone().into())).collect());
        if !moves.is_empty() {
            said["moves"] = moves.into();
        }
        if shot.plate {
            said["plate"] = true.into();
        }
        if !kinds.is_empty() {
            said["styles"] = Value::Object(kinds.into_iter().map(|(o, k)| (o, json!([k]))).collect());
        }
        let fish = film.outputs.iter().filter_map(|o| Some((o.name.clone(), lenses.get(&(shot.name.clone(), o.name.clone()))?.clone())));
        let fish: Table = fish.collect();
        if !fish.is_empty() {
            said["fisheye"] = fish.into();
        }
        report.insert(shot.name.clone(), said);
        ctx.log(format_args!("shot {} {} {} {}", shot.name, shot.from, shot.to, if shot.plate { "(plate)" } else { "" }));
        texts.push(entry.text(styles)?);
        table.push(entry);
    }
    write_keys(&mut ctx.sc, &keyed)?;

    ctx.sc.set_setting("[\"mk_shots\"]", format!("[{}]", texts.join(", ")).as_str())?;
    if table.is_empty() {
        bail!("no [[shot]] is in the cut");
    }
    let first = table.iter().filter(|e| !e.plate).min_by_key(|e| e.from).or_else(|| table.iter().min_by_key(|e| e.from));
    let first = first.and_then(|e| ctx.sc.find::<Object>(&e.cameras[0].1));
    set_camera(&mut ctx.sc, first);
    if film.plan.has_effects() {
        report.insert("_cut_effects".into(), summary(&film.plan));
    }

    let Some(looks) = looks else {
        // the windows' looks, the rings and the freezes are as built
        if !lenses.is_empty() {
            let names: Vec<String> = film.outputs.iter().map(|o| o.name.clone()).collect();
            let media = medium::normalize(film.data, &names, &ctx.palette, ctx.fps, ctx.frame0, Some(ctx.end))?;
            fisheye_media(&table, &media, &lenses)?;
        }
        return Ok(report);
    };
    let looks::Media { windows: media, text } = looks.media.as_ref().map_err(|e| anyhow!("{e:#}"))?;
    fisheye_media(&table, media, &lenses)?;
    check_later(&mut ctx.look_checks, film, looks);
    ctx.sc.set_setting("[\"mk_medium\"]", text.as_str())?;
    if !media.is_empty() {
        let row = |w: &Medium| {
            let looks: Table = medium::kinds(w).map(|(o, k)| (o.to_owned(), k.into())).collect();
            json!({"index": w.index, "frames": [w.from, w.to - 1], "looks": looks})
        };
        report.insert("_medium".into(), media.iter().map(row).collect());
    }
    if let Some(n) = make_rings(ctx, film, &table, looks, media)? {
        report.insert("_rings".into(), json!({"rings": n}));
    }
    let freezes = spans::freezes(film.data, ctx.fps, ctx.frame0)?;
    ctx.sc.set_setting("[\"mk_freeze\"]", dumps(&freezes, Style::PLAIN)?.as_str())?;
    if !freezes.is_empty() {
        report.insert("_freezes".into(), json!(freezes));
    }
    Ok(report)
}

type Keyed<'a> = (ObjectId, mk_scene::CameraId, &'a Spec, &'a Shoot, Span);

/// Every camera's curves in one go.
fn write_keys(sc: &mut Scene, keyed: &[Keyed]) -> Result<()> {
    let frames: Vec<Vec<f64>> = keyed.iter().map(|k| (k.4.first..=k.4.last).map(|f| f as f64).collect()).collect();
    let writes: Vec<KeyWrite> = keyed
        .iter()
        .zip(&frames)
        .flat_map(|(&(cam, data, spec, path, _), frames)| {
            spec.curves(path).map(move |(on_data, path, index, values)| KeyWrite {
                owner: if on_data { data.into() } else { cam.into() },
                path,
                index,
                frames,
                values,
                options: KeyOptions::interp(Interp::Linear),
            })
        })
        .collect();
    sc.key_many(&writes).map(drop)
}

/// Metres: the follow's farthest, the dolly's range.
fn moved(m: &Moves) -> Option<Value> {
    let mut out = Table::new();
    if let Some(f) = m.follow {
        out.insert("follow_m".into(), f.into());
    }
    if let Some(d) = m.dolly {
        out.insert("dolly_m".into(), json!(d));
    }
    (!out.is_empty()).then(|| out.into())
}

fn fisheye_report(fe: &fisheye::Spec, lens: f64) -> Value {
    let projection = match fe.projection {
        fisheye::Projection::Equisolid => "equisolid",
        fisheye::Projection::Equidistant => "equidistant",
    };
    let fill = if fe.fill == fisheye::Fill::Circle { "circle" } else { "frame" };
    json!({"fov": fe.fov, "projection": projection, "fill": fill, "lens_mm": lens})
}

/// Queues what the looks name for [`check_looks`], each once. A plate left out of the cut names nothing but the rules of
/// the project's `[vector]`, which belong to every vector look.
fn check_later(later: &mut Vec<LookCheck>, film: &Film, looks: &Looks) {
    later.clear();
    for (i, checks) in looks.checks.iter().enumerate() {
        let used = i >= looks.shots.len() || film.shots.iter().any(|s| s.index == i);
        for c in checks {
            let films = matches!(c, LookCheck::Materials { place, .. } if place.starts_with("[vector]"));
            if films || used && !later.contains(c) {
                later.push(c.clone());
            }
        }
    }
}

/// On the finished scene, so that what a stage after shots makes counts: a look's pattern that matches no object, or a
/// material rule that names no material, is a typo until proven otherwise. The save stage calls it.
pub fn check_looks(ctx: &mut Ctx) {
    let checks = std::mem::take(&mut ctx.look_checks);
    if checks.is_empty() {
        return;
    }
    let records = object_records(&ctx.sc);
    let mut names: Vec<&str> = ctx.sc.made::<mk_scene::Material>().into_iter().map(|m| look::vector_name(ctx.sc.name(m))).collect();
    names.sort_unstable();
    names.dedup();
    let lines: Vec<String> = checks
        .par_iter()
        .filter_map(|c| match c {
            LookCheck::Objects { who, kind, key, pattern } => (!records.iter().any(|r| look::matches(pattern, r.obj())))
                .then(|| format!("{who}: {kind} {key} pattern {} matches no object", pattern.repr())),
            LookCheck::Materials { place, tone, patterns } => (!patterns.iter().any(|p| names.iter().any(|n| look::fnmatch(n, p))))
                .then(|| format!("{place} (tone {}): match {} names no material in the scene", tone.repr(), patterns.repr())),
        })
        .collect();
    lines.iter().for_each(|l| ctx.warn(l));
    ctx.look_checks = checks;
}

/// The plan's effects in a few numbers.
fn summary(plan: &CutPlan) -> Value {
    let transition = |t: &mk_film::cut::Transition| {
        json!({"index": t.index, "kind": t.motion.name(), "at": t.at, "frames": [t.first, t.last], "out": t.out, "in": t.into})
    };
    let insert = |i: &mk_film::cut::Insert| {
        use mk_film::cut::Shape;
        let (shape, out): (&str, Value) = match &i.shape {
            Shape::Thought(s) => ("thought", s.out.into()),
            Shape::Split(s) => ("split", s.slide_out.into()),
            Shape::Iris(s) => ("iris", s.out.into()),
            Shape::Quad(s) => ("quad", s.leave.into()),
        };
        let mut v = json!({"index": i.index, "shape": shape, "frames": [i.f0, i.f1 - 1], "host": i.host});
        match (i.shot(), i.clip()) {
            (Some(s), _) => v["shot"] = s.into(),
            (None, c) => v["clip"] = c.map(|c| c.src.as_str()).into(),
        }
        v["out"] = out;
        v
    };
    json!({
        "transitions": plan.transitions.iter().map(transition).collect::<Vec<_>>(),
        "inserts": plan.inserts.iter().map(insert).collect::<Vec<_>>(),
        "glitches": plan.glitches.iter()
            .map(|g| json!({"index": g.index, "frames": [g.f0, g.f1 - 1], "host": g.host, "objects": g.objects})).collect::<Vec<_>>(),
        "fx": plan.fx.iter().map(|f| json!({"index": f.index, "kind": f.kind.name(), "frames": [f.f0, f.f1 - 1]})).collect::<Vec<_>>(),
    })
}

/// A window draws its look over whatever shot is in the cut, and over the plates lent meanwhile: one with a look for an
/// output over a fisheye shot's frames in that output is an error.
fn fisheye_media(table: &[Entry], media: &[Medium], fisheyes: &HashMap<(String, String), Value>) -> Result<()> {
    if fisheyes.is_empty() {
        return Ok(());
    }
    for w in media {
        for (output, _) in w.styles.iter().filter(|s| s.1.is_some()) {
            let fish = |e: &Entry| fisheyes.contains_key(&(e.name.clone(), output.clone()));
            let in_cut = (w.from..w.to).find_map(|f| shot_at(table, f).filter(|e| fish(e)).map(|e| (e, f)));
            let lent = table.iter().find(|e| e.plate && fish(e) && e.from < w.to && e.to >= w.from).map(|e| (e, e.from.max(w.from)));
            if let Some((e, frame)) = in_cut.or(lent) {
                bail!(
                    "medium {}: its {output} look covers frame {frame} of shot {}, a fisheye in {output}: a look is drawn with \
                     Workbench and EEVEE, which draw no fisheye (Cycles alone does); move the window off the shot",
                    w.index,
                    e.name.repr()
                );
            }
        }
    }
    Ok(())
}

/// The `[[ring]]`s checked against the cut and the windows and kept in the scene: how many. A ring is drawn in vector looks
/// only, and flips them to their `opposite` palette inside (a sketch does not flip).
fn make_rings(ctx: &mut Ctx, film: &Film, table: &[Entry], looks: &Looks, media: &[Medium]) -> Result<Option<usize>> {
    let all = rings::normalize(film.data, &ctx.palette)?;
    #[derive(serde::Serialize)]
    struct Kept<'a> {
        fps: f64,
        frame0: i64,
        rings: &'a [rings::Sweep],
    }
    let kept = dumps(&Kept { fps: ctx.fps, frame0: ctx.frame0, rings: &all }, Style::PLAIN)?;
    ctx.sc.set_setting("[\"mk_rings\"]", kept.as_str())?;
    for r in &all {
        let at = |t: f64| ctx.frame0 as f64 + t * ctx.fps;
        let (f0, f1) = (at(r.at), at(r.until));
        let live = |from: i64, to: i64| to as f64 > f0 && (from as f64) < f1;
        let shots = table.iter().zip(&film.shots).filter(|(e, _)| !e.plate && live(e.from, e.to));
        let mut under: Vec<(String, &str, Option<&Look>)> = Vec::new();
        for (e, shot) in shots {
            let style = |o: &str| looks.shots[shot.index].iter().flat_map(|l| &l.looks).find(|l| l.0 == o).map(|l| &l.1);
            under.extend(film.outputs.iter().map(|o| (format!("shot {}", e.name.repr()), o.name.as_str(), style(&o.name))));
        }
        for w in media.iter().filter(|w| live(w.from, w.to)) {
            // where the window has no look the shot's own is drawn, checked above
            let looks = w.styles.iter().filter_map(|(o, l)| Some((format!("medium {}", w.index), o.as_str(), Some(l.as_ref()?))));
            under.extend(looks);
        }
        for (who, output, look) in under {
            match look {
                Some(Look::Vector(v)) if v.opposite.is_none() && v.sketch.is_none() => bail!(
                    "ring {} at {} s: {who} ({output}) needs a [vector] opposite palette for the inside of the ring",
                    r.index,
                    r.at.repr()
                ),
                Some(Look::Vector(_)) => {}
                _ => ctx.warn(format_args!(
                    "ring {} at {} s: {who} ({output}) has no vector look, so the ring is not drawn there",
                    r.index,
                    r.at.repr()
                )),
            }
        }
    }
    Ok((!all.is_empty()).then_some(all.len()))
}
