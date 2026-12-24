//! `mk look`: stills of a scene to look at, drawn by the renderer from the scene's bake: the cut as `mk post` finishes it
//! (without its grade), a shot's or any camera's view, and orbits round a target; strips, sheets, two scenes side by side,
//! a photograph beside a view, guides, and pixel maps to measure in.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use glam::{DMat4, DVec2, DVec3, DVec4};
use mk_base::pyjson::Repr;
use mk_base::text::draw::Type;
use mk_base::project::{Project, parse_frames};
use mk_base::{config, np};
use mk_film::cut::{CutPlan, Item, Layers};
use mk_film::finish::{self, Ask, Film, Folder, Of, project_hits};
use mk_film::render::{Keep, RenderPlan, Settings, runs};
use mk_scene::{Object, Request, Scene};
use mk_tools::checks::{scene, space};
use mk_tools::common::{OrUsage, ProjectArg, emit, local_time, make_dir, name, round, usage};
use mk_tools::draw::{Picture, Rgba};
use mk_tools::pixmap::{Camera, Geometry, Map, map_path};
use mkr::bake::{Bake, CameraRec, LitCamera, OutputRec, Shot};
use mkr::params::Params;
use mkr::run::{Draw, Host};
use serde_json::{Value, json};

use crate::film::{self, Around, Scratch};

/// Directions round a target: degrees round it (0: in front, 90: the model's left) and up.
const PRESETS: [(&str, [f64; 2]); 9] = [
    ("front", [0.0, 8.0]),
    ("3q", [35.0, 12.0]),
    ("left", [90.0, 8.0]),
    ("back", [180.0, 10.0]),
    ("right", [-90.0, 8.0]),
    ("3q_right", [-35.0, 12.0]),
    ("3q_back", [145.0, 15.0]),
    ("top", [0.0, 80.0]),
    ("low", [0.0, -20.0]),
];
const PAPER: Rgba = [35, 33, 54, 255];
const INK: Rgba = [224, 222, 244, 255];
const FAINT: Rgba = [144, 140, 170, 255];
const FOAM: Rgba = [156, 207, 216, 255];
const GOLD: Rgba = [246, 193, 119, 255];
/// The nearest a camera of the command's own sees (m).
const NEAR: f64 = 0.005;

const HELP: &str = "\
Render quick views of a scene to look at. Nothing is saved to the scene.

Views:
  (default)          the cut: the scene camera with its timeline markers, once per output of mk.toml
  --cam NAME         through a named camera (a shot's is <shot>@<output>)
  --view LIST        preset directions around --target, relative to the cast member's facing:
                     front 3q left back right 3q_right 3q_back top low
                     or yaw:elev pairs such as 20:15 (degrees; yaw 0 = in front, 90 = the model's left)
  The images are drawn from the scene's bake (`mk build` writes it); a bake older than the scene, and anything the
  renderer cannot draw, is refused before anything is drawn. SCENE is another built scene (a .scene folder, its bake
  beside it).
  Shots of the cut with a render-time look (`style = \"silhouette\"` or `\"vector\"`, `reflection = {...}` in [[shot]]) are
  drawn in it, as `mk render` draws them; --no-styles draws every shot as it is lit. Frames inside a [[transition]] /
  [[insert]] / [[glitch]] or an [[fx]], and frames with screen type are previewed composited, as `mk post` makes them (the
  frames an echo, a slitscan or a push reads are rendered beside them); a frame of the loop's wrap (a page turn at the
  clip's end) turns over frame 0 as finished, which the cut draws beside it.

Layout: one image per frame, view and output, written to --out as <view>_<output>_<frame>.jpg (the cut is view `cut`,
orbit views are named after their preset or yaw_elev, orbits without --output are the square output `sq`); --sheet adds
a contact sheet (rows = view x output, columns = frames), --strip one row per view, --ab OTHER renders the same
views of another built scene and pairs them side by side, --guides draws thirds and the 5 % safe area. --ref
PHOTO[,PHOTO...] writes ref.jpg: each reference photo beside a rendered view at the render's height, to compare a model
with the real thing at the same angle (photo i goes with view i; one photo is repeated beside every view and one view
beside every photo; a view is its first frame and size).

Measuring: --map writes <image>.map.npz beside every image, what is at each of its pixels (material, object, the point
in the world and on the model at rest, its depth) from the scene's own geometry seen through the image's camera; `mk
measure` reads edges, extents, gaps, points and distances off it in pixels and centimetres, and `mk mark` draws a grid
to read positions and a plan (lines, curves, fills, circles, labels, in pixels or world points) on the image.

Examples:
  mk look --frames 200,400,600 --sheet                       # the cut, every aspect
  mk look --view front,left,back --target 'bone(\"head\").head' --dist 0.6 --frames 300 --sheet
  mk look --frames t=0:1.3:0.3 --sheet --no-styles           # the lightning shot as it is lit, not as the flat look
  mk look --view 3q --target 'bone(\"elbow.L\").head' --dist 0.35 --lens 60 --frames 189:189
  mk look --cam closeup@9x16 --frames t=2:4:0.5 --strip
  mk look --frames 1 --view 35:12,90:8 --target '(0, 0, 0.7)' --dist 7 --ref refs/car/front_left.jpg,refs/car/side.jpg
  mk look --frames 61 --view front --target '(0, 0, 1.07)' --dist 1.1 --lens 60 --size 1100 --map
";

/// render quick views (cut, cameras, orbits); sheets and A/B
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// another built scene (default: the project's)
    #[arg(value_name = "SCENE")]
    scene: Option<PathBuf>,
    /// frame spec: 181:280 (inclusive), 181:280:5 (step), 100,140,200, t=1.5:3.0 (clip seconds, needs a project), all
    #[arg(long)]
    frames: String,
    /// named camera (repeatable)
    #[arg(long, value_name = "NAME")]
    cam: Vec<String>,
    /// comma list of presets or yaw:elev pairs (orbit views around --target)
    #[arg(long, allow_hyphen_values = true)]
    view: Option<String>,
    /// expression for the orbit target (default: the cast's head)
    #[arg(long)]
    target: Option<String>,
    /// orbit distance (m)
    #[arg(long, default_value_t = 1.0)]
    dist: f64,
    /// orbit lens (mm)
    #[arg(long, default_value_t = 50.0)]
    lens: f64,
    /// cast member: whose facing the presets follow and whose head is the default target
    #[arg(long)]
    cast: Option<String>,
    /// output(s) from mk.toml (default: all for the cut and cameras, square for orbits)
    #[arg(long, value_name = "NAME")]
    output: Vec<String>,
    /// longest image side in pixels
    #[arg(long, default_value_t = 640)]
    size: u32,
    /// render samples
    #[arg(long, default_value_t = 16)]
    samples: u32,
    /// hide an object (repeatable)
    #[arg(long, value_name = "OBJECT")]
    hide: Vec<String>,
    /// draw every shot as it is lit, ignoring its silhouette / vector / reflection look (the cut shows them by default)
    #[arg(long)]
    no_styles: bool,
    /// show the cut's frames without the [[transition]] / [[insert]] / [[glitch]] / [[fx]] effects (by default a frame
    /// inside one is previewed composited, as `mk post` makes it)
    #[arg(long)]
    no_transitions: bool,
    /// also write a contact sheet
    #[arg(long)]
    sheet: bool,
    /// also write one strip per view
    #[arg(long)]
    strip: bool,
    /// render the same views of another built scene and pair them
    #[arg(long, value_name = "OTHER")]
    ab: Option<PathBuf>,
    /// reference photos to show beside the rendered views in ref.jpg (same height; mk ref photos fetches licensed ones)
    #[arg(long, value_name = "PHOTO[,PHOTO...]", value_delimiter = ',')]
    r#ref: Vec<String>,
    /// draw thirds and the safe area
    #[arg(long)]
    guides: bool,
    /// also write <image>.map.npz beside each image: what is at each pixel, for mk measure and mk mark
    #[arg(long)]
    map: bool,
    /// folder (default: <project>/.mk/look/<time> or ~/.cache/mk/look/<time>)
    #[arg(long)]
    out: Option<PathBuf>,
    #[command(flatten)]
    project: ProjectArg,
}

/// Where a picture is taken from.
enum View {
    Cut,
    Camera(String),
    Orbit { name: String, yaw: f64, elev: f64 },
}

/// A picture made.
struct Made {
    view: String,
    output: String,
    frame: i64,
    path: PathBuf,
    /// The camera it was taken through.
    camera: String,
}

fn views(args: &Args) -> Result<Vec<View>> {
    let mut out: Vec<View> = args.cam.iter().cloned().map(View::Camera).collect();
    for spec in args.view.iter().flat_map(|v| v.split(',')).map(str::trim) {
        let pair = || -> Option<[f64; 2]> {
            let (a, b) = spec.split_once(':')?;
            Some([a.trim().parse().ok()?, b.trim().parse().ok()?])
        };
        let Some([yaw, elev]) = PRESETS.iter().find(|p| p.0 == spec).map(|p| p.1).or_else(pair) else {
            let known: Vec<_> = PRESETS.iter().map(|p| p.0).collect();
            return Err(usage(format_args!("unknown view {} (presets: {}, or yaw:elev)", spec.repr(), known.join(", "))));
        };
        out.push(View::Orbit { name: spec.replace(':', "_"), yaw, elev });
    }
    if out.is_empty() {
        out.push(View::Cut);
    }
    Ok(out)
}

/// `size` made to have its longer side `longest`, both even.
fn fitted(size: [u32; 2], longest: u32) -> [u32; 2] {
    let s = f64::from(longest) / f64::from(size[0].max(size[1]));
    size.map(|v| ((np::rint(f64::from(v) * s / 2.0) as u32) * 2).max(2))
}

/// The armature a cast member gets.
fn armature(member: &toml::Table) -> Option<String> {
    let word = |k: &str| member.get(k).and_then(toml::Value::as_str).filter(|s| !s.is_empty());
    if let Some(a) = word("armature") {
        return Some(a.to_owned());
    }
    let mut n = word("name")?.chars();
    Some(n.next().into_iter().flat_map(char::to_uppercase).chain(n).chain("_arm".chars()).collect())
}

/// Every mesh that renders on a frame, as it renders and at rest.
fn geometry(sc: &mut Scene, frame: i64, hide: &[String]) -> Result<Geometry> {
    let at = [frame as f64];
    let mut ask = Request::new();
    let mut seen = Vec::new();
    for o in sc.scene_objects() {
        let ob = sc.object(o);
        // a mesh without a face shows nothing, and one without a vertex has nothing to be posed
        if ob.kind == "MESH" && !hide.contains(&ob.name) && !sc.geometry(o)?.triangles.is_empty() {
            ask.hidden(o);
            seen.push(o);
        }
    }
    let hidden = sc.read_at(&ask, &at)?;
    let mut req = Request::new();
    for o in std::mem::take(&mut seen) {
        if !hidden.hide_render(o)?[0] {
            req.world(o).mesh(o);
            seen.push(o);
        }
    }
    let got = sc.read_at(&req, &at)?;
    let mut g = Geometry {
        posed: Vec::new(), rest: Vec::new(), tris: Vec::new(), object: Vec::new(), material: Vec::new(), face: Vec::new(),
        objects: Vec::new(), materials: Vec::new(),
    };
    let mut ids: HashMap<String, i32> = HashMap::new();
    for o in seen {
        let (m, world) = (sc.geometry(o)?, got.matrix_world(o)?[0]);
        let [x, y, z] = [0, 1, 2].map(|r| world[r].map(f64::from));
        let put = |p: &[f32; 3]| {
            let p = DVec4::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), 1.0);
            DVec3::new(DVec4::from(x).dot(p), DVec4::from(y).dot(p), DVec4::from(z).dot(p))
        };
        let points: Vec<DVec3> = got.mesh(o)?[0].iter().map(put).collect();
        let from = g.posed.len() as u32;
        let deep = |p: &[f32; 3]| DVec3::from(p.map(f64::from));
        g.posed.extend(&points);
        // a modifier that changed the count leaves no place at rest to name
        let same = m.positions.len() == points.len();
        g.rest.extend((0..points.len()).map(|i| if same { deep(&m.positions[i]) } else { DVec3::NAN }));
        let slots: Vec<i32> = m.materials.iter().map(|n| {
            let n = n.clone().unwrap_or_default();
            *ids.entry(n.clone()).or_insert_with(|| {
                g.materials.push(n);
                g.materials.len() as i32 - 1
            })
        }).collect();
        let none = if slots.is_empty() {
            Some(*ids.entry(String::new()).or_insert_with(|| {
                g.materials.push(String::new());
                g.materials.len() as i32 - 1
            }))
        } else {
            None
        };
        for (t, f) in m.triangles.iter().zip(&m.triangle_faces) {
            g.tris.push(t.map(|c| from + m.corner_verts[c as usize]));
            g.object.push(g.objects.len() as i32);
            let slot = m.material_index.get(*f as usize).copied().unwrap_or(0).max(0) as usize;
            g.material.push(none.unwrap_or_else(|| slots[slot.min(slots.len() - 1)]));
            g.face.push(*f as i32);
        }
        g.objects.push(sc.name(o).to_owned());
    }
    Ok(g)
}

/// Blender's axes to the bake's (y up).
const TURN: DMat4 = DMat4::from_cols(
    DVec4::new(1.0, 0.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, -1.0, 0.0),
    DVec4::new(0.0, 1.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 0.0, 1.0),
);

/// A camera of the command's own on one frame.
struct Eye {
    world: DMat4,
    lens: f64,
    shift: [f64; 2],
    clip: [f64; 2],
}

/// What all of an [`Eye`]'s frames share.
struct Body {
    sensor: [f64; 2],
    fit: String,
    /// The orthographic scale.
    ortho: Option<f64>,
}

/// A scene, its bake, and what is added to it to look at it.
struct Looked<'a> {
    path: PathBuf,
    bake: Bake,
    /// Opened when something is asked of it.
    scene: Option<Scene>,
    proj: Option<&'a Project>,
}

impl<'a> Looked<'a> {
    fn open(path: PathBuf, own: bool, proj: Option<&'a Project>) -> Result<Looked<'a>> {
        let bake = match proj.filter(|_| own) {
            Some(p) => film::bake(p)?,
            None => Bake::open(&path.with_extension("bake")).or_usage()?,
        };
        Ok(Looked { path, bake, scene: None, proj })
    }

    fn scene(&mut self) -> Result<&mut Scene> {
        if self.scene.is_none() {
            self.scene = Some(scene::open(&self.path)?);
        }
        self.scene.as_mut().context("just opened")
    }

    /// Every shot as it is lit.
    fn plain(&mut self) {
        self.bake.doc.shots.iter_mut().for_each(|s| s.styles = None);
        self.bake.doc.medium.clear();
        for s in self.bake.raw["shots"].as_array_mut().into_iter().flatten() {
            s["styles"] = json!({});
        }
        self.bake.raw["medium"] = json!([]);
    }

    /// The output `name` drawn at `size`.
    fn sized(&mut self, name: &str, size: [u32; 2]) {
        match self.bake.doc.outputs.iter_mut().find(|o| o.name == name) {
            Some(o) => o.size = size,
            None => self.bake.doc.outputs.push(OutputRec { name: name.to_owned(), size }),
        }
    }

    /// A shot beside the cut's that is seen through a camera of the caller's: `eyes` by frame.
    fn add(&mut self, shot: &str, outputs: &[String], body: &Body, eyes: &BTreeMap<i64, Eye>) -> Result<()> {
        let doc = &self.bake.doc;
        let (mut rows, mut clips, mut lits) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..doc.frames as i64 {
            // a frame nobody looks at: as the one before
            let f = doc.frame0 + k;
            let e = eyes.range(..=f).next_back().or_else(|| eyes.iter().next()).context("no frames to look at")?.1;
            let m = TURN * e.world * TURN.inverse();
            for c in [m.x_axis, m.y_axis, m.z_axis, m.w_axis] {
                rows.extend([c.x as f32, c.y as f32, c.z as f32]);
            }
            rows.extend([e.lens as f32, e.shift[0] as f32, e.shift[1] as f32]);
            clips.extend(e.clip.map(|v| v as f32));
            lits.extend([0.0, 1.0, 2.8, 0.0, 0.0, 1.0, body.ortho.unwrap_or(0.0) as f32, body.sensor[0] as f32]);
        }
        let (offset, clip_at, lit_at) = (self.bake.add(&rows), self.bake.add(&clips), self.bake.add(&lits));
        self.bake.doc.cameras.push(CameraRec {
            name: shot.to_owned(),
            sensor: body.sensor[0],
            sensor_height: body.sensor[1],
            fit: body.fit.clone(),
            offset,
            clip_at,
            fisheye: None,
        });
        if let Some(lit) = &mut self.bake.doc.lit {
            let kind = if body.ortho.is_some() { "ORTHO" } else { "PERSP" };
            lit.cameras.insert(shot.to_owned(), LitCamera { kind: kind.to_owned(), offset: lit_at });
        }
        let cameras: BTreeMap<String, String> = outputs.iter().map(|o| (o.clone(), shot.to_owned())).collect();
        let from = self.bake.doc.frame0;
        let entry = json!({"name": shot, "from": from, "plate": true, "cameras": cameras});
        self.bake.raw["shots"].as_array_mut().context("the bake has no shots")?.push(entry);
        self.bake.doc.shots.push(Shot { name: shot.to_owned(), from, to: from, cameras, styles: None, plate: true, keyed: None });
        Ok(())
    }

    /// The camera a picture was taken through, as a pixel map takes it.
    fn camera(&self, name: &str, frame: i64, size: [u32; 2]) -> Result<Camera> {
        let rec = self.bake.camera(name).with_context(|| format!("the bake has no camera {name}"))?;
        if rec.fisheye.is_some() {
            return Err(usage(format_args!("--map: camera {} is a fisheye; maps take perspective or orthographic cameras", name.repr())));
        }
        let k = self.bake.k(frame).with_context(|| format!("frame {frame} is not in the bake"))?;
        let c: Vec<f64> = self.bake.f(rec.offset + 15 * k, 15)?.iter().map(|v| f64::from(*v)).collect();
        let near = self.bake.f(rec.clip_at + 2 * k, 2)?[0];
        let column = |i: usize, w: f64| DVec4::new(c[3 * i], c[3 * i + 1], c[3 * i + 2], w);
        let m = DMat4::from_cols(column(0, 0.0), column(1, 0.0), column(2, 0.0), column(3, 1.0));
        let m = TURN.inverse() * m * TURN;
        let lit = self.bake.doc.lit.as_ref().and_then(|l| l.cameras.get(name)).filter(|l| l.kind == "ORTHO");
        let scale = lit.map(|l| self.bake.f(l.offset + 8 * k, 8).map(|d| d[6])).transpose()?;
        let rows: Vec<[f64; 4]> = (0..4).map(|r| m.row(r).to_array()).collect();
        let high = if rec.sensor_height > 0.0 { rec.sensor_height } else { rec.sensor };
        Camera::new(json!({"name": name, "matrix": rows, "type": if scale.is_some() { "ORTHO" } else { "PERSP" }, "lens": c[12],
                           "sensor": [rec.sensor, high], "fit": rec.fit, "shift": [c[13], c[14]],
                           "ortho_scale": scale.unwrap_or(6.0), "clip_start": near, "size": size}))
    }
}

/// Half as far as the nearest thing a camera sees (m): what a model hides behind its skin stays hidden.
fn near(points: &[DVec3], eye: &DMat4, lens: f64, dist: f64) -> f64 {
    let into = eye.inverse();
    let reach = 18.0 / lens * 1.1;
    let depth = |p: &DVec3| {
        let q = into.transform_point3(*p);
        let d = -q.z;
        (d > NEAR && q.x.abs() < reach * d && q.y.abs() < reach * d).then_some(d)
    };
    let least = points.iter().filter_map(depth).fold(f64::INFINITY, f64::min);
    (least / 2.0).min(dist / 2.0).max(NEAR)
}

/// The cameras round the target, by frame.
fn orbit(on: &mut Looked, args: &Args, arm: Option<&str>, frames: &[i64], yaw: f64, elev: f64) -> Result<BTreeMap<i64, Eye>> {
    let target = args.target.clone().unwrap_or_else(|| match arm {
        Some(a) => format!("bone(\"head\", {}).head", a.repr()),
        None => "bone(\"head\").head".to_owned(),
    });
    let proj = on.proj;
    let sc = on.scene()?;
    let at: Vec<f64> = frames.iter().map(|f| *f as f64).collect();
    let mut facing = DVec3::NEG_Y;
    if let Some(a) = arm {
        let ob = mk_ctx::colliders::find_armature(sc, a).or_usage()?;
        let mut req = Request::new();
        req.world(ob);
        let m = sc.read_at(&req, &at[..1])?.matrix_world(ob)?[0];
        let v = DVec3::new(-f64::from(m[0][1]), -f64::from(m[1][1]), 0.0);
        facing = v.try_normalize().unwrap_or(facing);
    }
    let mut asked = space::Space::new(sc, &at, arm, proj).or_usage()?;
    let targets = asked.values(sc, &target).map_err(|e| usage(format_args!("--target {target}: {e:#}")))?;
    let (sin, cos) = yaw.to_radians().sin_cos();
    let out = DVec3::new(facing.x * cos - facing.y * sin, facing.x * sin + facing.y * cos, 0.0);
    let (up, flat) = elev.to_radians().sin_cos();
    let mut eyes = BTreeMap::new();
    for (f, t) in frames.iter().zip(&targets) {
        let mut v = Vec::new();
        space::numbers(t, &mut v).map_err(|e| usage(format_args!("--target {target}: {e:#}")))?;
        let &[x, y, z] = v.as_slice() else {
            return Err(usage(format_args!("--target {target}: {} numbers, not a point's three", v.len())));
        };
        let t = DVec3::new(x, y, z);
        let back = out * flat + DVec3::Z * up;
        let right = DVec3::Z.cross(back).try_normalize().unwrap_or(DVec3::X);
        let turn = |c: DVec3| c.extend(0.0);
        let world = DMat4::from_cols(turn(right), turn(back.cross(right)), turn(back), (t + back * args.dist).extend(1.0));
        let points = geometry(sc, *f, &args.hide)?.posed;
        let clip = [near(&points, &world, args.lens, args.dist), 1000.0];
        eyes.insert(*f, Eye { world, lens: args.lens, shift: [0.0; 2], clip });
    }
    Ok(eyes)
}

/// A camera object of the scene, by frame.
fn through(on: &mut Looked, name: &str, frames: &[i64]) -> Result<(Body, BTreeMap<i64, Eye>)> {
    let shots: Vec<&String> = on.bake.doc.shots.iter().flat_map(|s| s.cameras.values()).collect();
    let known = shots.iter().take(6).map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
    let sc = on.scene()?;
    let cam = sc.find::<Object>(name).ok_or_else(|| {
        usage(format_args!("--cam {name}: no camera of that name in the scene (the shots': {known}{})", if known.is_empty() { "none" } else { " ..." }))
    })?;
    if sc.object(cam).kind != "CAMERA" {
        return Err(usage(format_args!("--cam {name}: not a camera")));
    }
    let at: Vec<f64> = frames.iter().map(|f| *f as f64).collect();
    let mut req = Request::new();
    req.world(cam);
    let world = sc.read_at(&req, &at)?.matrix_world(cam)?.to_vec();
    let rows = space::camera_rows(sc, cam, world, &at)?;
    if rows.kind == "PANO" {
        return Err(usage(format_args!("--cam {name}: a fisheye is only drawn as a shot's camera")));
    }
    let eyes = frames.iter().enumerate().map(|(i, f)| {
        let m = &rows.world[i];
        let world = DMat4::from_cols_array_2d(&std::array::from_fn(|c| std::array::from_fn(|r| f64::from(m[r][c]))));
        (*f, Eye { world, lens: rows.lens[i], shift: rows.shift[i], clip: rows.clip[i] })
    });
    let body = Body { sensor: rows.sensor[0], fit: rows.fit.clone(), ortho: (rows.kind == "ORTHO").then(|| rows.ortho[0]) };
    Ok((body, eyes.collect()))
}

/// What is drawn of an output: the cut's frames, and shots seen through their cameras (a view's name, the shot, its camera).
#[derive(Default)]
struct Wanted {
    cut: bool,
    shots: Vec<(String, String, String)>,
}

/// What the cut's frames need beside them and are finished by.
struct Finishing<'a> {
    film: &'a Film<'a>,
    layers: Layers,
    /// The clip's first frame, for under the page at its end, when it is not asked for.
    held: Vec<i64>,
}

fn jpeg(path: &Path, rgb: &[u8], [w, h]: [u32; 2]) -> Result<()> {
    let file = std::fs::File::create(path).with_context(|| path.display().to_string())?;
    let to = std::io::BufWriter::new(file);
    image::codecs::jpeg::JpegEncoder::new_with_quality(to, 90).encode(rgb, w, h, image::ExtendedColorType::Rgb8)?;
    Ok(())
}

/// The pictures of a scene: drawn, finished, written into `out`. With them the frames that show an effect, by output, and
/// how many show screen type.
type Pictures = (Vec<Made>, Vec<(i64, String)>, usize);

#[allow(clippy::too_many_lines)]
fn pictures(on: &mut Looked, args: &Args, frames: &[i64], views: &[View], arm: Option<&str>, fin: Option<&Finishing>, out: &Path) -> Result<Pictures> {
    if args.no_styles {
        on.plain();
    }
    let outputs: Vec<(String, [u32; 2])> = on.bake.doc.outputs.iter().map(|o| (o.name.clone(), o.size)).collect();
    let mut named = Vec::new();
    for n in &args.output {
        let o = outputs.iter().find(|o| o.0 == *n);
        let have = || outputs.iter().map(|o| o.0.as_str()).collect::<Vec<_>>().join(", ");
        named.push(o.cloned().ok_or_else(|| usage(format_args!("no [[output]] {} (have {})", n.repr(), have())))?);
    }
    let all = if named.is_empty() { outputs.clone() } else { named.clone() };
    let round_about = if named.is_empty() { vec![("sq".to_owned(), [args.size; 2])] } else { named };
    let mut want: BTreeMap<usize, (String, Wanted)> = BTreeMap::new();
    let mut place = Vec::<String>::new();
    let mut of = |want: &mut BTreeMap<usize, (String, Wanted)>, n: &str| -> usize {
        let i = place.iter().position(|p| p == n).unwrap_or_else(|| {
            place.push(n.to_owned());
            place.len() - 1
        });
        want.entry(i).or_insert_with(|| (n.to_owned(), Wanted::default()));
        i
    };
    for (i, v) in views.iter().enumerate() {
        let shot = format!("mk_look_{i}");
        match v {
            View::Cut => {
                for (n, _) in &all {
                    let i = of(&mut want, n);
                    want.get_mut(&i).context("just added")?.1.cut = true;
                }
            }
            View::Camera(cam) => {
                let own = on.bake.doc.shots.iter().find_map(|s| {
                    s.cameras.iter().find(|(_, c)| *c == cam).map(|(o, _)| (s.name.clone(), o.clone()))
                });
                if let Some((shot, n)) = own {
                    let i = of(&mut want, &n);
                    want.get_mut(&i).context("just added")?.1.shots.push((cam.clone(), shot, cam.clone()));
                    continue;
                }
                let (body, eyes) = through(on, cam, frames)?;
                let names: Vec<String> = all.iter().map(|o| o.0.clone()).collect();
                on.add(&shot, &names, &body, &eyes)?;
                for n in &names {
                    let i = of(&mut want, n);
                    want.get_mut(&i).context("just added")?.1.shots.push((cam.clone(), shot.clone(), shot.clone()));
                }
            }
            View::Orbit { name, yaw, elev } => {
                let eyes = orbit(on, args, arm, frames, *yaw, *elev)?;
                let names: Vec<String> = round_about.iter().map(|o| o.0.clone()).collect();
                on.add(&shot, &names, &Body { sensor: [36.0, 24.0], fit: "AUTO".to_owned(), ortho: None }, &eyes)?;
                for n in &names {
                    let i = of(&mut want, n);
                    want.get_mut(&i).context("just added")?.1.shots.push((name.clone(), shot.clone(), shot.clone()));
                }
            }
        }
    }
    let none = toml::Table::new();
    let data = on.proj.map_or(&none, |p| &p.data);
    let mut settings = Settings::of(data, "draft", Some(100), Some(args.samples)).or_usage()?;
    settings.shutter = None;
    let keep: Option<&Keep> = None;
    // everything planned before anything is drawn
    let scratch = Scratch::new("mklook")?;
    let mut jobs = Vec::new();
    for (_, (n, w)) in want {
        let full = outputs.iter().find(|o| o.0 == n).map_or([args.size; 2], |o| o.1);
        let size = fitted(full, args.size);
        on.sized(&n, size);
        let held = fin.map_or(&[][..], |f| &f.held);
        let cut: Vec<i64> = if w.cut { frames.iter().chain(held).copied().collect::<BTreeSet<_>>().into_iter().collect() } else { Vec::new() };
        let mut layers = fin.filter(|_| w.cut).map_or_else(Layers::default, |f| f.layers.clone());
        let bare = |shot: &str| Item::Bare { shot: shot.to_owned(), key: format!("hide-{shot}"), hide: args.hide.clone(), own: false };
        for (_, shot, _) in &w.shots {
            let item = if args.hide.is_empty() { Item::Plate { shot: shot.clone() } } else { bare(shot) };
            frames.iter().for_each(|f| layers.put(*f, item.clone()));
        }
        let shown = |f: i64| mkr::frames::shot_at(&on.bake.doc.shots, f).map(|s| s.name.clone()).unwrap_or_default();
        if !args.hide.is_empty() {
            cut.iter().for_each(|f| layers.put(*f, bare(&shown(*f))));
        }
        let dir = scratch.0.join(&n);
        let plan = RenderPlan::new(&on.bake, &n, size.map(i64::from), &settings, &cut, layers, keep, &dir).or_usage()?;
        jobs.push((n, w, size, cut, dir, plan));
    }
    mkr_gpulock::hold()?;
    let params = settings.params.clone().map(|p| Params::parse(&Value::Object(p))).transpose()?.unwrap_or_default();
    let (mut made, mut effects, mut typed) = (Vec::new(), Vec::new(), 0);
    for (n, w, size, cut, dir, plan) in jobs {
        make_dir(&dir)?;
        let draw = Draw {
            bake: on.bake.again()?,
            output: n.clone(),
            frames: Some(runs(&cut)).filter(|r| !r.is_empty()),
            out: dir.clone(),
            samples: settings.samples,
            percent: 100,
            shutter: None,
            params: params.clone(),
            threads: None,
            layers: Some(plan.request),
        };
        mkr::run::draw(draw, Host::default()).with_context(|| format!("output {n}"))?;
        let shot_of = |f: i64| mkr::frames::shot_at(&on.bake.doc.shots, f);
        let file = |shot: &str, f: i64| {
            if args.hide.is_empty() { format!("plate/{shot}/{f:05}.png") } else { format!("bare/hide-{shot}/{f:05}.png") }
        };
        if !args.hide.is_empty() {
            for f in &cut {
                let from = dir.join(file(shot_of(*f).map_or("", |s| &s.name), *f));
                std::fs::rename(&from, dir.join(format!("{f:05}.png"))).with_context(|| from.display().to_string())?;
            }
        }
        if w.cut {
            let mut done = Vec::new();
            finished(on, args, frames, fin, &n, size, &cut, &dir, &scratch, |f, rgb, drew, type_on| {
                let path = out.join(format!("cut_{n}_{f:05}.jpg"));
                jpeg(&path, rgb, size)?;
                if drew {
                    effects.push((f, n.clone()));
                }
                typed += usize::from(type_on);
                let camera = shot_of(f).and_then(|s| s.cameras.get(&n)).cloned().unwrap_or_default();
                done.push(Made { view: "cut".to_owned(), output: n.clone(), frame: f, path, camera });
                Ok(())
            })?;
            // in the order they were asked for
            done.sort_by_key(|m| frames.iter().position(|f| *f == m.frame));
            made.extend(done);
        }
        for (view, shot, camera) in &w.shots {
            for &f in frames {
                let path = out.join(format!("{view}_{n}_{f:05}.jpg"));
                let png = dir.join(file(shot, f));
                let im = image::open(&png).with_context(|| png.display().to_string())?.into_rgb8();
                jpeg(&path, &im, [im.width(), im.height()])?;
                made.push(Made { view: view.clone(), output: n.clone(), frame: f, path, camera: camera.clone() });
            }
        }
    }
    Ok((made, effects, typed))
}

/// The cut's frames in `dir` as `mk post` finishes them before its grade: `put` gets each asked for, its picture, whether an
/// effect is on it and whether screen type is.
#[allow(clippy::too_many_arguments)]
fn finished(on: &Looked, args: &Args, frames: &[i64], fin: Option<&Finishing>, output: &str, size: [u32; 2], cut: &[i64], dir: &Path,
            scratch: &Scratch, mut put: impl FnMut(i64, &[u8], bool, bool) -> Result<()>) -> Result<()> {
    let plain = |f: i64| -> Result<Vec<u8>> {
        let png = dir.join(format!("{f:05}.png"));
        Ok(image::open(&png).with_context(|| png.display().to_string())?.into_rgb8().into_raw())
    };
    let (Some(proj), Some(fin)) = (on.proj, fin) else {
        return frames.iter().try_for_each(|f| put(*f, &plain(*f)?, false, false));
    };
    let none = CutPlan::of(&toml::Table::new(), proj.fps, proj.frame0, &mk_base::palette::of(&proj.data)?)?;
    let around = Around::default();
    let mut folder = Folder::new(Of {
        proj,
        cut: fin.film.cut.as_ref().unwrap_or(&none),
        output,
        size,
        dir: dir.to_owned(),
        frames: cut.iter().copied().collect(),
        coming: None,
        outside: &around,
        scratch: scratch.0.clone(),
        room: film::room(),
    })
    .or_usage()?;
    // each frame by itself, but the one the page at the clip's end turns onto comes first
    let still = fin.film.cut.as_ref().and_then(|c| c.wrap_of()).and_then(|t| t.still());
    let mut order: Vec<i64> = cut.to_vec();
    order.sort_by_key(|f| (Some(*f) != still, *f));
    let mut jobs = Vec::new();
    let mut about = HashMap::new();
    for f in order {
        folder.first = f;
        let (job, drew, counts) = fin.film.with(&folder, |p| p.job(f, Ask::default()).map(|(j, c)| (j, p.drawn(f), c))).or_usage()?;
        if job.ops.is_empty() && job.layer.is_none() && job.craft.is_empty() && job.turn.is_none() && job.kept.is_none() {
            if frames.contains(&f) {
                put(f, &plain(f)?, false, false)?;
            }
            continue;
        }
        about.insert(job.k, (f, drew, counts.typed > 0));
        jobs.push(Ok(finish::ungraded(job)));
    }
    if jobs.is_empty() {
        return Ok(());
    }
    finish::draw(mkr_post::gpu::Gpu::new()?, finish::plain(size, &scratch.0, false)?, jobs, |k, _, rgb| {
        let (f, drew, type_on) = about[&k];
        if frames.contains(&f) { put(f, rgb, drew, type_on) } else { Ok(()) }
    })
    .with_context(|| format!("finishing {output}{}", if args.no_transitions { "" } else { " with the cut's effects" }))
}

// ------------------------------------------------------------------------------------------------------- sheets
fn at(x: usize, y: usize) -> DVec2 {
    DVec2::new(x as f64, y as f64)
}

fn write(p: &Picture, path: &Path) -> Result<()> {
    jpeg(path, &p.image(), [p.w as u32, p.h as u32])
}

/// The thirds and the safe area over a picture.
fn guides(path: &Path) -> Result<()> {
    const SAFE: f64 = 0.05;
    let mut p = Picture::open(path)?;
    let (w, h) = (p.w as f64, p.h as f64);
    for k in [1.0, 2.0] {
        p.line(DVec2::new(w * k / 3.0, 0.0), DVec2::new(w * k / 3.0, h), FOAM, 1.0);
        p.line(DVec2::new(0.0, h * k / 3.0), DVec2::new(w, h * k / 3.0), FOAM, 1.0);
    }
    p.frame(DVec2::new(w, h) * SAFE, DVec2::new(w, h) * (1.0 - SAFE), GOLD, 2.0);
    write(&p, path)
}

/// Rows of labelled pictures on one sheet.
fn grid(rows: &[(String, Vec<(String, PathBuf)>)], out: &Path) -> Result<PathBuf> {
    const LABEL: usize = 16;
    const PAD: usize = 6;
    let kind = Type::plain(LABEL as f64);
    let cells = rows.iter().map(|(_, r)| r.iter().map(|(_, p)| Picture::open(p)).collect()).collect::<Result<Vec<Vec<_>>>>()?;
    let most = |of: &dyn Fn(&Picture) -> usize| cells.iter().flatten().map(of).max().unwrap_or(0);
    let (cw, ch, top) = (most(&|p| p.w), most(&|p| p.h), LABEL + 8);
    let left = rows.iter().map(|(l, _)| kind.length(l) as usize).max().unwrap_or(0) + 16;
    let columns = cells.iter().map(Vec::len).max().unwrap_or(0);
    let mut sheet = Picture::new(left + columns * (cw + PAD), rows.len() * (ch + top + PAD), PAPER);
    for (i, ((label, items), pictures)) in rows.iter().zip(&cells).enumerate() {
        let y = i * (ch + top + PAD);
        sheet.text(at(6, y + top + ch / 2 - LABEL / 2), label, &kind, INK);
        for (j, ((said, _), p)) in items.iter().zip(pictures).enumerate() {
            let x = left + j * (cw + PAD);
            sheet.text(at(x, y + 2), said, &kind, FAINT);
            sheet.paste(p, [x, y + top]);
        }
    }
    write(&sheet, out)?;
    Ok(out.to_owned())
}

/// The photographs `--ref` names: relative to the working folder, then to the project's.
fn photos(args: &Args, proj: Option<&Project>) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for item in args.r#ref.iter().map(|r| r.trim()).filter(|r| !r.is_empty()) {
        let mut p = config::expand(item);
        if let Some(proj) = proj.filter(|_| !p.is_absolute() && !p.exists()) {
            p = proj.root.join(p);
        }
        if !p.is_file() {
            return Err(usage(format_args!("--ref: no such image {}", item.repr())));
        }
        out.push(p);
    }
    if !args.r#ref.is_empty() && out.is_empty() {
        return Err(usage("--ref needs at least one image"));
    }
    Ok(out)
}

/// Photograph i beside view i, a view shown by its first picture; the shorter list comes round again.
fn pairs<'a>(photos: &'a [PathBuf], made: &'a [Made]) -> Vec<(&'a PathBuf, &'a Made)> {
    let mut firsts: Vec<&Made> = Vec::new();
    for m in made {
        if !firsts.iter().any(|f| f.view == m.view) {
            firsts.push(m);
        }
    }
    let n = photos.len().max(firsts.len());
    (0..n).map(|i| (&photos[i % photos.len()], firsts[i % firsts.len()])).collect()
}

/// A row for each photograph and the picture beside it, the photograph as high as the picture.
fn side_by_side(pairs: &[(&PathBuf, &Made)], out: &Path) -> Result<PathBuf> {
    const PAD: usize = 8;
    const LABEL: usize = 14;
    let (kind, top) = (Type::plain(LABEL as f64), LABEL + 8);
    let plain = |s: &str| s.replace(['\u{2013}', '\u{2014}'], "-").chars().filter(char::is_ascii).collect::<String>();
    let mut rows = Vec::new();
    for (photo, made) in pairs {
        let render = Picture::open(&made.path)?;
        let p = Picture::open(photo)?;
        let w = np::rint(p.w as f64 * render.h as f64 / p.h as f64).max(1.0) as u32;
        rows.push((photo, made, p.resized([w, render.h as u32]), render));
    }
    let wide = rows.iter().map(|(_, _, p, r)| p.w + r.w + 3 * PAD).max().unwrap_or(0);
    let mut sheet = Picture::new(wide, rows.iter().map(|(_, _, _, r)| r.h + top + PAD).sum::<usize>() + PAD, PAPER);
    let mut y = PAD;
    for (photo, m, p, render) in &rows {
        let said: String = plain(&name(photo)).chars().take(60).collect();
        sheet.text(at(PAD, y), &format!("reference: {said}"), &kind, GOLD);
        sheet.text(at(2 * PAD + p.w, y), &plain(&format!("{} {} frame {}", m.view, m.output, m.frame)), &kind, INK);
        sheet.paste(p, [PAD, y + top]);
        sheet.paste(render, [2 * PAD + p.w, y + top]);
        y += render.h + top + PAD;
    }
    write(&sheet, out)?;
    Ok(out.to_owned())
}

/// The pixel map beside each picture.
fn maps(on: &mut Looked, made: &[Made], hide: &[String]) -> Result<Vec<PathBuf>> {
    let mut by: BTreeMap<i64, Vec<&Made>> = BTreeMap::new();
    made.iter().for_each(|m| by.entry(m.frame).or_default().push(m));
    let mut out = HashMap::new();
    for (f, of) in by {
        for m in of {
            let [w, h] = mk_base::picture::head(&m.path)?.size;
            let camera = on.camera(&m.camera, f, [w, h])?;
            let geo = geometry(on.scene()?, f, hide)?;
            let path = map_path(&m.path);
            Map::make(geo, camera).save(&path)?;
            out.insert(&m.path, path);
        }
    }
    Ok(made.iter().filter_map(|m| out.get(&m.path).cloned()).collect())
}

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.find()?;
    let proj = proj.as_ref();
    let path = scene::scene_for(args.scene.as_deref(), proj).or_usage()?;
    let path = path.ok_or_else(|| usage("no scene: pass a built scene or run inside a project whose mk.toml sets [project] blend"))?;
    let frames: Vec<i64> = parse_frames(&args.frames, proj).or_usage()?.into_iter().map(|f| f as i64).collect();
    let photos = photos(&args, proj)?;
    let arm = match proj {
        Some(p) if args.cast.is_some() || p.entries("cast").count() == 1 => armature(p.cast_member(args.cast.as_deref()).or_usage()?),
        _ => None,
    };
    let views = views(&args)?;
    let out = match (&args.out, proj) {
        (Some(o), _) => config::expand(o),
        (None, Some(p)) => p.mk_dir()?.join("look").join(local_time("%Y%m%d-%H%M%S")?),
        (None, None) => config::cache_dir()?.join("look").join(local_time("%Y%m%d-%H%M%S")?),
    };
    let cut = views.iter().any(|v| matches!(v, View::Cut));
    let effects = cut && !args.no_styles && !args.no_transitions;
    let film = match proj.filter(|_| cut) {
        Some(p) => Some(Film::new(p, effects, if effects { film::breath(p).or_usage()? } else { None }).or_usage()?),
        None => None,
    };
    let mut fin = film.as_ref().map(|film| Finishing { film, layers: Layers::default(), held: Vec::new() });
    if let (Some(fin), Some(p)) = (&mut fin, proj)
        && let Some(c) = fin.film.cut.as_ref()
    {
        let wrap = c.wrap_of().and_then(|t| Some((t, t.still()?)));
        fin.held.extend(wrap.filter(|(t, still)| !frames.contains(still) && frames.iter().any(|f| t.holds(*f))).map(|w| w.1));
        let all: Vec<i64> = frames.iter().chain(&fin.held).copied().collect::<BTreeSet<_>>().into_iter().collect();
        if c.has_effects() {
            // one that opens a figure also reads the frame on which it fills the picture
            let opens = c.transitions.iter().filter(|t| ["expand", "collapse"].contains(&t.motion.name()) && all.iter().any(|f| t.holds(*f)));
            let asked: BTreeSet<i64> = opens.map(|t| t.covering_frame()).chain(all.iter().copied()).collect();
            fin.layers = c.demands(Some(&asked.into_iter().collect::<Vec<_>>())).or_usage()?;
            let hits = if c.fx.is_empty() { None } else { project_hits(p).or_usage()? };
            let read = c.looked_at(&all, hits.as_ref()).or_usage()?;
            for f in read.frames() {
                read.of(f).for_each(|i| fin.layers.put(f, i.clone()));
            }
        }
    }
    let t0 = Instant::now();
    let own = args.scene.is_none();
    let mut a = Looked::open(path, own, proj)?;
    let mut b = args.ab.as_ref().map(|p| -> Result<_> {
        let path = scene::scene_for(Some(p), None).or_usage()?.context("no scene")?;
        Looked::open(path, false, proj)
    }).transpose()?;
    let (into, beside) = if b.is_some() { (out.join("a"), out.join("b")) } else { (out.clone(), PathBuf::new()) };
    make_dir(&into)?;
    let (made, drew, typed) = pictures(&mut a, &args, &frames, &views, arm.as_deref(), fin.as_ref(), &into)?;
    let other = match &mut b {
        Some(b) => {
            make_dir(&beside)?;
            // the other scene's cut as it is drawn: the effects are this project's
            Some(pictures(b, &args, &frames, &views, arm.as_deref(), None, &beside)?.0)
        }
        None => None,
    };
    if args.guides {
        made.iter().chain(other.iter().flatten()).try_for_each(|m| guides(&m.path))?;
    }
    let paths = |m: &[Made]| m.iter().map(|m| m.path.clone()).collect::<Vec<_>>();
    let mut res = json!({"scene": a.path, "out": out, "seconds": 0.0, "images": paths(&made)});
    if !drew.is_empty() {
        res["effects"] = drew.iter().map(|(f, n)| json!({"frame": f, "size": n})).collect();
    }
    if typed > 0 {
        res["screen_type_frames"] = typed.into();
    }
    if args.map {
        res["maps"] = json!(maps(&mut a, &made, &args.hide)?);
        if let (Some(b), Some(m)) = (&mut b, &other) {
            res["maps_b"] = json!(maps(b, m, &args.hide)?);
        }
    }
    if let Some(m) = &other {
        res["images_b"] = json!(paths(m));
        let row = |(a, b): (&Made, &Made)| {
            (format!("{} {} {}", a.view, a.output, a.frame), vec![("A".to_owned(), a.path.clone()), ("B".to_owned(), b.path.clone())])
        };
        res["ab"] = json!(grid(&made.iter().zip(m).map(row).collect::<Vec<_>>(), &out.join("ab.jpg"))?);
    }
    if !photos.is_empty() {
        let pairs = pairs(&photos, &made);
        res["ref"] = json!(side_by_side(&pairs, &out.join("ref.jpg"))?);
        res["ref_pairs"] = pairs.iter().map(|(p, m)| json!({"photo": p, "view": m.view, "frame": m.frame})).collect();
    }
    if args.sheet || args.strip {
        let mut rows: Vec<(String, Vec<(String, PathBuf)>)> = Vec::new();
        for m in &made {
            let label = format!("{} {}", m.view, m.output);
            let cell = (m.frame.to_string(), m.path.clone());
            match rows.iter_mut().find(|r| r.0 == label) {
                Some(r) => r.1.push(cell),
                None => rows.push((label, vec![cell])),
            }
        }
        if args.sheet {
            res["sheet"] = json!(grid(&rows, &out.join("sheet.jpg"))?);
        }
        if args.strip {
            let strip = |r: &(String, Vec<_>)| grid(std::slice::from_ref(r), &out.join(format!("strip_{}.jpg", r.0.replace(' ', "_"))));
            res["strips"] = json!(rows.iter().map(strip).collect::<Result<Vec<_>>>()?);
        }
    }
    res["seconds"] = round(t0.elapsed().as_secs_f64(), 1).into();
    emit(&res)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: Args,
    }

    fn folder(name: &str) -> PathBuf {
        let at = std::env::temp_dir().join(format!("mk-look-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&at).ok();
        std::fs::create_dir_all(&at).expect("a folder");
        at
    }

    fn solid(path: PathBuf, colour: Rgba, [w, h]: [usize; 2]) -> PathBuf {
        write(&Picture::new(w, h, colour), &path).expect("written");
        path
    }

    fn made(view: &str, frame: i64, path: PathBuf) -> Made {
        Made { view: view.into(), output: "sq".into(), frame, path, camera: String::new() }
    }

    #[test]
    fn photographs_are_found_from_here_and_from_the_project() {
        let at = folder("photos");
        let a = solid(at.join("a.jpg"), INK, [8, 8]);
        let b = solid(at.join("b.jpg"), INK, [8, 8]);
        std::fs::write(at.join("mk.toml"), "[project]\nname = \"p\"\nfps = 30\nframe0 = 1\nduration = 1\n").expect("written");
        let proj = Project::load(&at).expect("a project");
        let named = |said: &str| {
            let line = Line::try_parse_from(["look", "--frames", "1", "--ref", said]).expect("a command");
            photos(&line.args, Some(&proj)).map_err(|e| e.to_string())
        };
        assert_eq!(named(&format!("a.jpg, {}", b.display())), Ok(vec![a, b]));
        assert_eq!(named("missing.jpg"), Err("--ref: no such image 'missing.jpg'".into()));
        assert_eq!(named(" , "), Err("--ref needs at least one image".into()));
        std::fs::remove_dir_all(at).ok();
    }

    #[test]
    fn the_shorter_of_photographs_and_views_comes_round_again() {
        let shots: Vec<Made> = ["3q", "left", "front"].iter().flat_map(|v| [1, 2].map(|f| made(v, f, PathBuf::new()))).collect();
        let photos: Vec<PathBuf> = ["1", "2", "3"].map(PathBuf::from).into();
        let said = |n: usize, shots: &[Made]| -> Vec<String> {
            pairs(&photos[..n], shots).iter().map(|(p, m)| format!("{} {} {}", p.display(), m.view, m.frame)).collect()
        };
        assert_eq!(said(3, &shots), ["1 3q 1", "2 left 1", "3 front 1"]);
        assert_eq!(said(2, &shots), ["1 3q 1", "2 left 1", "1 front 1"]);
        assert_eq!(said(3, &shots[..2]), ["1 3q 1", "2 3q 1", "3 3q 1"]);
    }

    #[test]
    fn a_photograph_stands_as_high_as_the_picture_beside_it() {
        let at = folder("beside");
        let (red, yellow, green, blue) = ([255, 0, 0, 255], [255, 255, 0, 255], [0, 200, 0, 255], [0, 0, 200, 255]);
        let photos = [solid(at.join("wide.jpg"), red, [400, 200]), solid(at.join("tall.jpg"), yellow, [150, 300])];
        let shots = [
            made("3q", 1, solid(at.join("3q.jpg"), green, [200, 300])),
            made("left", 1, solid(at.join("left.jpg"), blue, [200, 300])),
        ];
        let sheet = Picture::open(&side_by_side(&pairs(&photos, &shots), &at.join("ref.jpg")).expect("a sheet")).expect("a picture");
        let (row, gap) = (300 + 22 + 8, 8);
        // The wide photograph is 600 across at the picture's height.
        assert_eq!((sheet.w, sheet.h), (600 + 200 + 3 * gap, 2 * row + gap));
        for (x, y, want) in [(300, 0, red), (gap + 700, 0, green), (75, 1, yellow), (gap + 250, 1, blue)] {
            let got = sheet.px[(gap + 22 + y * row + 150) * sheet.w + gap + x];
            assert!(got.iter().zip(want).all(|(a, b)| a.abs_diff(b) < 12), "{x} {y}: {got:?}");
        }
        std::fs::remove_dir_all(at).ok();
    }
}
