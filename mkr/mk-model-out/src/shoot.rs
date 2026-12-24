//! Pictures of a built model in the renderer its videos are drawn with (`model/shoot.py`).
//!
//! [`project`] writes a small mk project round a model's PMX: a grey paper sweep, a key, a fill and a rim light, a shot a
//! view, and the model turned on its root between the shots, as on a turntable: every view is lit alike. [`shoot`] writes
//! it, runs `mk build` and `mk look`, and lays the pictures out in sheets. A view frames a region of the model from an
//! angle; the regions are placed by the model's own measures, so a small model fills its pictures as a tall one does.

use crate::picture::{self, Filter, label};
use anyhow::{Context, Result, bail, ensure};
use image::{Rgb, RgbImage, imageops};
use mk_base::np::py_round;
use mk_base::pyjson::{self, float};
use mk_base::text::draw::Type;
use mk_model::pmx;
use rayon::prelude::*;
use serde::Serialize;
use std::fmt::Write;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const FPS: usize = 30;
/// Frames a view lasts; its picture is the one in the middle.
const HOLD: usize = 6;
/// `mk look`'s samples: the lights' soft shadows without grain.
const SAMPLES: usize = 64;
/// mm across a square frame.
const SENSOR: f64 = 36.0;

/// What a view frames, the model's turn (degrees, positive towards her left) and the camera's height over the region's
/// middle (degrees).
pub type View = (&'static str, f64, f64);

pub const VIEWS: [(&str, View); 18] = [
    ("front", ("full", 0.0, 0.0)), ("3q", ("full", -35.0, 3.0)), ("side", ("full", -90.0, 0.0)), ("back", ("full", 180.0, 0.0)),
    ("back_3q", ("full", 145.0, 4.0)), ("right_3q", ("full", 35.0, 3.0)), ("bust", ("bust", 0.0, 0.0)),
    ("bust_3q", ("bust", -35.0, 3.0)), ("bust_back", ("bust", 150.0, 3.0)), ("face", ("face", 0.0, 0.0)),
    ("face_3q", ("face", -35.0, 0.0)), ("face_side", ("face", -90.0, 0.0)), ("face_right", ("face", 35.0, 0.0)),
    ("face_low", ("face", -25.0, -18.0)), ("face_high", ("face", -30.0, 28.0)), ("face_back", ("face", 160.0, 6.0)),
    ("legs", ("legs", -30.0, 4.0)), ("feet", ("feet", -30.0, 22.0)),
];
pub const SETS: [(&str, &[&str]); 3] = [
    ("turn", &["front", "3q", "side", "back", "back_3q"]),
    ("head", &["face", "face_3q", "face_side", "face_low", "face_high", "face_back"]),
    ("all", &[
        "front", "3q", "side", "back", "back_3q", "bust", "bust_3q", "bust_back", "face", "face_3q", "face_side", "face_low",
        "face_high", "face_back", "legs", "feet",
    ]),
];

/// Name, colour, watts, where, size, and whether it casts shadows. The last two stand in for the light all round a scene:
/// without them what faces away from the three lamps would be black.
type Light = (&'static str, &'static str, u32, [f64; 3], f64, bool);
const LIGHTS: [Light; 5] = [
    ("key", "#fff6ee", 120, [1.5, -2.8, 2.6], 1.8, true),
    ("fill", "#eceeff", 46, [-2.2, -2.4, 1.5], 2.2, true),
    ("rim", "#ffffff", 64, [-1.2, 2.6, 2.4], 1.2, true),
    ("ambient_front", "#f4f2f6", 32, [0.6, -3.0, 0.3], 4.0, false),
    ("ambient_back", "#f4f2f6", 27, [1.6, 3.0, 1.4], 4.0, false),
];

/// The views a comma list asks for: names of [`VIEWS`] and of [`SETS`], in order, once each; all of them for none.
pub fn views_of(spec: Option<&str>) -> Result<Vec<&'static str>> {
    let mut out = Vec::new();
    for word in spec.filter(|s| !s.is_empty()).unwrap_or("all").split(',').map(str::trim).filter(|w| !w.is_empty()) {
        let one = [word];
        for n in SETS.iter().find(|s| s.0 == word).map_or(&one[..], |s| s.1) {
            let Some((name, _)) = VIEWS.iter().find(|v| v.0 == *n) else {
                let (views, sets) = (VIEWS.map(|v| v.0).join(", "), SETS.map(|s| s.0).join(", "));
                bail!("view '{n}': one of {views}, or a set: {sets}");
            };
            if !out.contains(name) {
                out.push(*name);
            }
        }
    }
    Ok(out)
}

/// A model's measures in metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Measure {
    /// The top of everything it has, ears and horns included.
    pub top: f64,
    pub width: f64,
    pub eye_height: f64,
    /// The head bone.
    pub head_z: f64,
    pub hip_height: f64,
}

/// The measures of a PMX without a rig.json: what its vertices reach, its eye bones (without them a fifth of the head above
/// the head's bone), its head and hip bones.
pub fn measure_pmx(m: &pmx::Model, path: &Path, unit: f64) -> Result<Measure> {
    let reach = |axis: usize| {
        let s = m.vertices.pos.iter().map(|p| f64::from(p[axis]) * unit);
        s.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)))
    };
    let z = |n: &str| m.bones.iter().rfind(|b| b.name == n).map(|b| f64::from(b.pos[1]) * unit);
    let top = reach(1).1;
    let head = z("頭").with_context(|| format!("{}: no 頭 bone to frame the face by", path.display()))?;
    let eye = z("両目").filter(|e| head < *e && *e < top).unwrap_or(head + 0.2 * (top - head));
    let (left, right) = reach(0);
    Ok(Measure { top, width: right - left, eye_height: eye, head_z: head, hip_height: z("下半身").unwrap_or(0.5 * top) })
}

/// The measures a rig.json gives; None when it lacks the eyes' or the head's height.
fn measured(rig: &Path) -> Result<Option<Measure>> {
    let v = pyjson::read(rig)?;
    let of = |k: &str| v["measure"][k].as_f64();
    let (Some(top), Some(eye_height), Some(head_z)) = (of("top"), of("eye_height"), of("head_z")) else { return Ok(None) };
    let hip_height = of("hip_height").unwrap_or(0.5 * top);
    Ok(Some(Measure { top, width: of("width").unwrap_or(0.0), eye_height, head_z, hip_height }))
}

/// A region: the height its middle is at, and the height of the field it fills (m). The head's size is taken from the eyes'
/// height over the head's bone: hair, ears and horns do not count.
pub fn region(m: &Measure, name: &str) -> (f64, f64) {
    let head = 4.4 * (m.eye_height - m.head_z); // about chin to crown
    match name {
        "bust" => (m.eye_height - 0.55 * head, 3.4 * head),
        "face" => (m.eye_height + 0.10 * head, 1.9 * head),
        "legs" => (0.5 * m.hip_height + 0.02, 1.2 * m.hip_height),
        "feet" => (0.07, 0.42),
        _ => (0.5 * m.top, (1.08 * m.top).max(1.04 * m.width)),
    }
}

/// A camera in front of the model, and how the model is turned.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    pub name: String,
    pub at: [f64; 3],
    pub look: [f64; 3],
    pub lens: f64,
    pub yaw: f64,
    /// The morph the face shows.
    pub morph: Option<String>,
}

/// A shot a view, then the face from the front once per morph.
pub fn shots(m: &Measure, views: &[&str], expressions: &[String]) -> Vec<Shot> {
    let shot = |name: String, (what, yaw, elevation): View, morph: Option<String>| {
        let (mid, field) = region(m, what);
        let lens = if what == "face" { 100.0 } else { 85.0 };
        let far = field * lens / SENSOR;
        let e = elevation.to_radians();
        let at = [0.0, py_round(-far * e.cos(), 4), py_round(mid + far * e.sin(), 4)];
        Shot { name, at, look: [0.0, 0.0, py_round(mid, 4)], lens, yaw, morph }
    };
    let of = |n: &str| VIEWS.iter().find(|v| v.0 == n).map(|v| v.1);
    let views = views.iter().filter_map(|n| Some(shot(n.to_string(), of(n)?, None)));
    views.chain(expressions.iter().map(|e| shot(format!("morph:{e}"), ("face", 0.0, 0.0), Some(e.clone())))).collect()
}

/// The frame view `i`'s picture is taken on.
pub fn frame_of(i: usize) -> usize {
    1 + i * HOLD + HOLD / 2
}

fn text(s: &str) -> String {
    serde_json::Value::from(s).to_string()
}

fn list(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|v| float(*v)).collect::<Vec<_>>().join(", "))
}

/// The look-dev project's mk.toml: square pictures of `size` pixels, a sweep of `color`, the view transform `view`.
pub fn project(pmx: &str, rig: Option<&str>, plan: &[Shot], size: usize, color: &str, view: &str) -> String {
    let dt = HOLD as f64 / FPS as f64;
    let at = |i: usize| i as f64 * dt;
    let mut o = String::new();
    let mut put = |s: std::fmt::Arguments| {
        let _ = o.write_fmt(s); // a String takes everything
        o.push('\n');
    };
    macro_rules! line {
        ($($t:tt)*) => { put(format_args!($($t)*)) };
    }
    line!("# Written by mk model shoot: a model on a turntable, a shot per view.\n[project]\nname = \"shoot\"\nfps = {FPS}\nframe0 = 1");
    line!("duration = {:.4}\nblend = \"build/shoot.blend\"\n", at(plan.len()));
    line!("[[output]]\nname = \"sq\"\nsize = [{size}, {size}]\n");
    line!("[look]\npalette = \"rose-pine-dawn\"\nview = {}\n\n[scene]\nstart = 1\n", text(view));
    line!("[[set]]\nname = \"paper\"\nkind = \"sweep\"\nwidth = 14\ndepth = 9\nheight = 6\nradius = 2.0\ncolor = {}\n", text(color));
    line!("[[cast]]\nname = \"her\"\npmx = {}", text(pmx));
    if let Some(rig) = rig {
        line!("rig = {}", text(rig));
    }
    line!("");
    for (name, colour, power, place, size, shadow) in LIGHTS {
        line!("[[light]]\nname = \"{name}\"\nkind = \"area\"\ncolor = \"{colour}\"\npower = {power}");
        line!("at = {}\nlook = [0.0, 0.0, 1.1]\nsize = {}\nshadow = {shadow}\n", list(&place), float(size));
    }
    for (i, s) in plan.iter().enumerate() {
        line!("[[shot]]\nname = \"v{i:02}\"\nfrom = {:.4}\nto = {:.4}", at(i), at(i + 1));
        line!("at = {}\nlook = {}\nlens = {}\n", list(&s.at), list(&s.look), float(s.lens));
    }
    let keys: Vec<_> = plan.iter().enumerate().map(|(i, s)| format!("[{:.4}, {:.5}]", at(i), s.yaw.to_radians())).collect();
    line!("[[key]]\ntarget = \"Her\"\nprop = \"rotation_euler\"\nindex = 2\ninterp = \"CONSTANT\"\nkeys = [{}]\n", keys.join(", "));
    let faces: Vec<_> = plan
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let (a, b) = (at(i), at(i + 1));
            let key = |t: f64, v: f64| list(&[py_round(t, 4), v]);
            let mut keys: Vec<String> = (i > 0).then(|| key(a - 0.001, 0.0)).into_iter().collect();
            keys.extend([key(a, 1.0), key(b - 0.002, 1.0), key(b - 0.001, 0.0)]);
            Some(format!("{{ morph = {}, keys = [{}] }}", text(s.morph.as_ref()?), keys.join(", ")))
        })
        .collect();
    if !faces.is_empty() {
        line!("[perform.her]\nblink = {{ per_min = 0.01 }}           # none while the pictures are taken");
        line!("expressions = [{}]\n", faces.join(", "));
    }
    o.pop();
    o
}

/// A contact sheet of named pictures, `cols` across, each made `cell` pixels wide.
pub fn sheet(cells: &[(&str, &Path)], out: &Path, cols: usize, cell: u32) -> Result<()> {
    let rows = cells.len().div_ceil(cols) as u32;
    let mut im = RgbImage::from_pixel(cols as u32 * cell, rows * cell, Rgb([32, 32, 36]));
    let font = Type::label(f64::from((cell / 30).max(12)));
    let small = |(_, p): &(&str, &Path)| Ok(picture::resize_rgb(&picture::open(p)?.into_rgb8(), [cell; 2], Filter::Lanczos));
    let pictures = cells.par_iter().map(small).collect::<Result<Vec<_>>>()?;
    for (i, ((name, _), pic)) in cells.iter().zip(&pictures).enumerate() {
        let (x, y) = ((i % cols) as u32 * cell, (i / cols) as u32 * cell);
        imageops::replace(&mut im, pic, x.into(), y.into());
        label(&mut im, &font, [x + 8, y + 6], name, [40, 40, 48]);
    }
    let to = || out.display().to_string();
    let file = std::io::BufWriter::new(File::create(out).with_context(to)?);
    image::codecs::jpeg::JpegEncoder::new_with_quality(file, 92).encode_image(&im).with_context(to)
}

/// Runs this program with `args` in `cwd`, what it says into the file `log`; an error with the log's end when it fails.
pub fn run_mk(args: &[&str], cwd: &Path, log: &Path) -> Result<()> {
    let to = File::create(log).with_context(|| log.display().to_string())?;
    let mk = std::env::current_exe()?;
    let run = Command::new(mk).args(args).current_dir(cwd).stdin(Stdio::null()).stdout(to.try_clone()?).stderr(to).status()?;
    if run.success() {
        return Ok(());
    }
    let said = String::from_utf8_lossy(&std::fs::read(log)?).into_owned();
    let from = said.char_indices().rev().nth(1499).map_or(0, |c| c.0);
    let code = run.code().map_or_else(|| run.to_string(), |c| c.to_string());
    bail!("mk {} failed (exit {code}; {}):\n{}", args[0], log.display(), &said[from..])
}

/// What to take pictures of, and how.
#[derive(Clone, Debug)]
pub struct Options<'a> {
    /// A comma list for [`views_of`].
    pub views: Option<&'a str>,
    /// Morphs the face shows, a picture each.
    pub expressions: &'a [String],
    pub size: usize,
    /// None: the rig.json beside the PMX, if there is one.
    pub rig: Option<&'a Path>,
    pub unit: f64,
    pub color: &'a str,
    pub view: &'a str,
}

impl Default for Options<'_> {
    fn default() -> Self {
        // the plain view transform shows a texture's colours as they are painted
        Options { views: None, expressions: &[], size: 1080, rig: None, unit: 0.08, color: "#cfd2da", view: "Standard" }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub views: serde_json::Map<String, serde_json::Value>,
    pub sheets: serde_json::Map<String, serde_json::Value>,
    pub measure: Measure,
    pub project: PathBuf,
}

/// The pictures of the model at `pmx` in `out`: `<view>.jpg`, `morph_<name>.jpg`, a sheet of all of them, and one of the turn
/// and one of the head when there are enough.
pub fn shoot(pmx: &Path, out: &Path, o: &Options) -> Result<Report> {
    let (pmx, out) = (mk_base::config::resolve(pmx), mk_base::config::resolve(out));
    ensure!(pmx.is_file(), "{}: no such model (build it first: mk model build)", pmx.display());
    let beside = pmx.with_extension("rig.json");
    let rig = o.rig.or(Some(&*beside).filter(|b| b.is_file()));
    let measure = match rig.map(measured).transpose()?.flatten() {
        Some(m) => m,
        None => measure_pmx(&mk_model::read(&pmx)?, &pmx, o.unit)?,
    };
    let plan = shots(&measure, &views_of(o.views)?, o.expressions);
    let proj = out.join("project");
    std::fs::create_dir_all(&proj).with_context(|| proj.display().to_string())?;
    let rig = rig.map(|r| r.display().to_string());
    std::fs::write(proj.join("mk.toml"), project(&pmx.display().to_string(), rig.as_deref(), &plan, o.size, o.color, o.view))?;
    run_mk(&["build"], &proj, &proj.join("build.log"))?;
    let pics = proj.join("pictures");
    let frames = (0..plan.len()).map(|i| frame_of(i).to_string()).collect::<Vec<_>>().join(",");
    let look = proj.join("look.log");
    let (size, samples, to) = (o.size.to_string(), SAMPLES.to_string(), pics.display().to_string());
    run_mk(&["look", "--frames", &frames, "--size", &size, "--samples", &samples, "--out", &to], &proj, &look)?;
    let mut got: Vec<(&str, PathBuf)> = Vec::with_capacity(plan.len());
    for (i, s) in plan.iter().enumerate() {
        let name = format!("cut_sq_{:05}.jpg", frame_of(i));
        let from = pics.join(&name);
        ensure!(from.is_file(), "view {}: mk look drew no {name} (see {})", s.name, look.display());
        let to = out.join(format!("{}.jpg", s.name.replace("morph:", "morph_")));
        std::fs::copy(&from, &to).with_context(|| to.display().to_string())?;
        got.push((&s.name, to));
    }
    let mut sheets = serde_json::Map::new();
    let mut lay = |key: &str, file: &str, cells: Vec<(&str, &Path)>, cols: usize, cell: u32| -> Result<()> {
        let to = out.join(file);
        sheet(&cells, &to, cols, cell)?;
        sheets.insert(key.into(), to.display().to_string().into());
        Ok(())
    };
    let all: Vec<(&str, &Path)> = got.iter().map(|(n, p)| (*n, p.as_path())).collect();
    let n = all.len();
    lay("all", "sheet.jpg", all.clone(), n.min(if n > 8 { 5 } else { 4 }).max(1), 480)?;
    for key in ["turn", "head"] {
        let set = SETS.iter().find(|s| s.0 == key).map_or(&[][..], |s| s.1);
        let cells: Vec<_> = set.iter().filter_map(|n| all.iter().find(|a| a.0 == *n).copied()).collect();
        if cells.len() >= 3 && cells.len() < n {
            let cols = cells.len();
            lay(key, &format!("sheet_{key}.jpg"), cells, cols, 640)?;
        }
    }
    let faces: Vec<_> = all.iter().filter_map(|(n, p)| Some((n.strip_prefix("morph:")?, *p))).collect();
    if !faces.is_empty() {
        let cols = faces.len().min(6);
        lay("expressions", "sheet_expressions.jpg", faces, cols, 400)?;
    }
    let r4 = |v: f64| py_round(v, 4);
    Ok(Report {
        views: got.iter().map(|(n, p)| (n.to_string(), p.display().to_string().into())).collect(),
        sheets,
        measure: Measure {
            top: r4(measure.top),
            width: r4(measure.width),
            eye_height: r4(measure.eye_height),
            head_z: r4(measure.head_z),
            hip_height: r4(measure.hip_height),
        },
        project: proj,
    })
}
