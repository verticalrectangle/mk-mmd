//! The names an expression of `mk q`, a check or a target reads off a built scene (docs/design.md: Expressions), over
//! frames.
//!
//! What an expression asks for (a bone, an object, a morph, a camera's lens) is read once for all the frames, in one
//! `Scene::sample`: what its text names before it runs, and what it works out itself after the frame that asked. The
//! frames are then evaluated in parallel over those rows, so no evaluation touches the scene. Vectors and matrices are
//! Blender's 32-bit ones, to the bit.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::expr::{Args, Expr, Object as Thing, PyError, Scope, Value};
use mk_base::project::Project;
use mk_base::pyjson::Repr;
use mk_base::xf::{Euler, EulerOrder, Matrix4, Quaternion, Vector3};
use mk_build::fisheye::{Lens, Sensor, Settings};
use mk_ctx::colliders::find_armature;
use mk_ctx::keys::shape_keys;
use mk_ctx::rig::{BoneMap, morph_holders, resolve_bone};
use mk_scene::{Bag, Data, Object, ObjectId, Request, Sample, Scene, Then, Val};
use rayon::prelude::*;

type Said<T> = std::result::Result<T, PyError>;

/// The error of a read that has to be sampled first.
const MISS: &str = "not sampled yet";

/// Frames whose evaluated meshes are held at once.
const CHUNK: usize = 128;

fn key_error(e: impl std::fmt::Display) -> PyError {
    PyError::new("KeyError", format!("{e:#}"))
}

// ------------------------------------------------------------------------------------------------ what is sampled
/// A thing an expression reads over the frames.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Want {
    /// A posed bone: its armature ("" the default), its name.
    Bone(String, String),
    /// An object's place and whether renders hide it.
    Object(String),
    /// The camera of the cut.
    Cut,
    /// A camera object's lens.
    Lens(String),
    Morph(String, String),
    Bounds(String),
    /// An object's custom properties.
    Custom(String),
    /// An object's channel (location, a bone's rotation ...) of some parts.
    Channel(String, String, usize),
    Armature(String),
}

struct BoneRows {
    name: String,
    armature: Arc<ObjectRows>,
    matrix: Vec<Matrix4>,
    head: Vec<Vector3>,
    tail: Vec<Vector3>,
}

struct ObjectRows {
    name: String,
    world: Vec<Matrix4>,
    hidden: Vec<bool>,
}

struct ArmatureRows {
    name: String,
    /// Each bone's name, rest head, tail, length and matrix in the armature's space.
    bones: Vec<(String, Vector3, Vector3, f64, Matrix4)>,
}

enum Got {
    Bone(BoneRows),
    Object(Arc<ObjectRows>),
    Cut(Vec<Option<String>>),
    Lens(CameraRows),
    Morph(Vec<f64>),
    Bounds(Vec<[[f32; 3]; 2]>),
    Custom(Vec<(String, Column)>),
    Channel(Vec<Vec<f64>>),
    Armature(ArmatureRows),
}

/// A custom property over the frames: numbers that may be keyed, or the one value stored.
enum Column {
    Int(Vec<f64>),
    Num(Vec<f64>),
    Stored(Value),
}

/// A camera object's settings on every frame.
pub struct CameraRows {
    pub name: String,
    pub world: Vec<Matrix4>,
    /// Lens, sensor width and height (mm), shifts, near and far limits, the orthographic scale: a value a frame.
    pub lens: Vec<f64>,
    pub sensor: Vec<[f64; 2]>,
    pub shift: Vec<[f64; 2]>,
    pub clip: Vec<[f64; 2]>,
    pub ortho: Vec<f64>,
    /// PERSP, ORTHO or PANO.
    pub kind: String,
    pub fit: String,
    /// A panoramic camera's fisheye, or why mk does not project it.
    pub fisheye: Option<std::result::Result<Settings, String>>,
    /// The picture it is made for.
    pub size: [f64; 2],
}

impl CameraRows {
    fn read(sc: &mut Scene, ob: ObjectId, world: Vec<Matrix4>, frames: &[f64], size: [f64; 2]) -> Result<CameraRows> {
        use mk_scene::Generic;
        let name = sc[ob].name.clone();
        let Some(Data::Camera(c)) = sc.data(ob) else { bail!("{} is not a camera", name.repr()) };
        let mut col = |key: &str| -> Result<Vec<f64>> {
            Ok(match sc.curve(Data::Camera(c), key, 0, frames)? {
                Some(v) => v,
                None => vec![sc[c].f64(key)?; frames.len()],
            }.into_iter().map(|v| v as f32 as f64).collect())
        };
        let mut pair = |a: &str, b: &str| -> Result<Vec<[f64; 2]>> {
            Ok(col(a)?.into_iter().zip(col(b)?).map(|(a, b)| [a, b]).collect())
        };
        let (sensor, shift, clip) = (pair("sensor_width", "sensor_height")?, pair("shift_x", "shift_y")?, pair("clip_start", "clip_end")?);
        let (lens, ortho) = (col("lens")?, col("ortho_scale")?);
        let cam = &sc[c];
        let kind = cam.str("type")?.to_owned();
        let fisheye = if kind == "PANO" {
            let mut k = [0.0; 5];
            for (i, k) in k.iter_mut().enumerate() {
                *k = cam.f64(&format!("fisheye_polynomial_k{i}")).unwrap_or(0.0);
            }
            let s = Settings::of(cam.str("panorama_type")?, cam.f64("fisheye_lens")?, cam.f64("fisheye_fov")?, k);
            Some(s.map_err(|e| format!("{e:#}")))
        } else {
            None
        };
        let fit = cam.str("sensor_fit")?.to_owned();
        Ok(CameraRows { name, world, lens, sensor, shift, clip, ortho, kind, fit, fisheye, size })
    }

    /// The fisheye lens a picture of `size` sees on row `i`; `None` for a camera that is not panoramic.
    pub fn lens_of(&self, i: usize, size: [f64; 2]) -> Result<Option<Lens>> {
        let s = match &self.fisheye {
            None => return Ok(None),
            Some(Err(e)) => bail!("camera {}: {e}", self.name.repr()),
            Some(Ok(s)) => s,
        };
        let [w, h] = self.sensor[i];
        let sensor = match self.fit.as_str() {
            "VERTICAL" => Sensor::Vertical(h),
            "HORIZONTAL" => Sensor::Horizontal(w),
            _ => Sensor::Auto(w),
        };
        Ok(Some(Lens::new(s, size, sensor, self.shift[i])))
    }

    /// A world point in the camera's axes on row `i`: x right, y up, looking down -z.
    pub fn local(&self, i: usize, p: DVec3) -> DVec3 {
        let m = &self.world[i].0;
        let col = |k: usize| DVec3::new(m[0][k] as f64, m[1][k] as f64, m[2][k] as f64);
        let d = p - col(3);
        DVec3::new(col(0).normalize().dot(d), col(1).normalize().dot(d), col(2).normalize().dot(d))
    }

    /// Where a world point falls in a picture of `size` on row `i`: x, y in 0..1 from its bottom left, and the depth along
    /// the axis (through a fisheye the distance, negative past its field). `aspect`: a pixel's height over its width.
    pub fn view(&self, i: usize, p: DVec3, size: [f64; 2], aspect: f64) -> Result<DVec3> {
        let q = self.local(i, p);
        if let Some(l) = self.lens_of(i, size)? {
            let (uv, d) = l.project(q);
            return Ok(DVec3::new(uv.x, uv.y, d));
        }
        let [w, h] = size;
        let across = self.fit == "HORIZONTAL" || (self.fit == "AUTO" && w * aspect >= h);
        let depth = -q.z;
        let (x, y, span) = if self.kind == "ORTHO" {
            (q.x, q.y, self.ortho[i])
        } else {
            let sensor = self.sensor[i][(self.fit == "VERTICAL") as usize];
            (q.x / depth, q.y / depth, sensor / self.lens[i])
        };
        let (sw, sh) = if across { (span, span * (h / (w * aspect))) } else { (span * (w * aspect / h), span) };
        let unit = if self.fit == "AUTO" { sw.max(sh) } else { span };
        let [sx, sy] = self.shift[i].map(|s| s * unit);
        Ok(DVec3::new((x - sx) / sw + 0.5, (y - sy) / sh + 0.5, depth))
    }
}

/// The camera of the cut on each frame: the last timeline marker's with one at or before it, the first's before that;
/// without such markers the scene's.
pub fn active_cameras(sc: &Scene, frames: &[f64]) -> Vec<Option<ObjectId>> {
    let mut marks: Vec<(i32, ObjectId)> =
        sc.info().markers.iter().filter_map(|m| Some((m.frame, sc.find::<Object>(m.camera.as_deref()?)?))).collect();
    marks.sort_by_key(|m| m.0);
    if marks.is_empty() {
        return vec![sc.camera(); frames.len()];
    }
    frames.iter().map(|&f| Some(marks[marks.partition_point(|m| m.0 as f64 <= f).max(1) - 1].1)).collect()
}

/// The box of each object's evaluated geometry on every frame, least corner and greatest, in its own space (as Blender's
/// `bound_box`).
pub fn boxes(sc: &mut Scene, obs: &[ObjectId], frames: &[f64]) -> Result<Vec<Vec<[[f32; 3]; 2]>>> {
    let curves: Vec<ObjectId> = obs.iter().copied().filter(|&o| sc[o].kind == "CURVE").collect();
    let mut made = sc.curves(&curves, frames)?.into_iter();
    let mut out = Vec::with_capacity(obs.len());
    for &o in obs {
        if sc[o].kind == "CURVE" {
            let name = &sc[o].name;
            let c = made.next().expect("one a curve").map_err(|e| anyhow!("the bounds of {}: {e}", name.repr()))?;
            out.push(c.bounds()?);
        } else if sc[o].kind == "MESH" && deforms(sc, o) && sc.geometry(o).is_ok() {
            out.push(mesh_boxes(sc, o, frames)?);
        } else {
            let b = sc.bounds(o)?;
            out.push(vec![extent(&b); frames.len()]);
        }
    }
    Ok(out)
}

/// Whether anything changes a mesh object's rest mesh.
pub fn deforms(sc: &Scene, o: ObjectId) -> bool {
    !sc[o].modifiers.is_empty() || shape_keys(sc, o).is_some()
}

/// The least and greatest corner of points; zero without one.
pub fn extent(p: &[[f32; 3]]) -> [[f32; 3]; 2] {
    if p.is_empty() {
        return [[0.0; 3]; 2];
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for q in p {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    [lo, hi]
}

/// A mesh object's evaluated box on every frame.
pub fn mesh_boxes(sc: &mut Scene, o: ObjectId, frames: &[f64]) -> Result<Vec<[[f32; 3]; 2]>> {
    let mut req = Request::new();
    req.mesh(o);
    let mut out = Vec::with_capacity(frames.len());
    for fs in frames.chunks(CHUNK) {
        let got = sc.read_at(&req, fs)?;
        out.par_extend(got.mesh(o)?.par_iter().map(|p| extent(p)));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ the space
struct Shared {
    frames: Vec<f64>,
    got: HashMap<Want, Said<Arc<Got>>>,
    misses: Mutex<Vec<Want>>,
    fps: Option<f64>,
    frame0: Option<i64>,
    /// A pixel's height over its width.
    aspect: f64,
    objects: Arc<Vec<(String, String)>>,
    scene: Arc<SceneFacts>,
}

/// What an expression reads of the scene itself.
struct SceneFacts {
    name: String,
    range: [i64; 2],
    fps: f64,
    size: [i64; 2],
    camera: Option<String>,
    markers: Vec<(String, i64, Option<String>)>,
    custom: Bag,
}

/// The reads of one request, to be taken from its sample.
struct Asked {
    want: Want,
    ob: ObjectId,
    /// A bone's or a morph's name in the scene.
    name: String,
    /// The object's name.
    owner: String,
}

/// An expression's names over frames of a scene.
pub struct Space {
    shared: Arc<Shared>,
    armature: String,
    outputs: Vec<(String, [f64; 2])>,
    asked: Vec<Asked>,
    maps: HashMap<ObjectId, BoneMap>,
}

fn numeric(v: &Val) -> bool {
    matches!(v, Val::Int(_) | Val::Num(_))
}

fn of_val(v: &Val) -> Value {
    match v {
        Val::Null => Value::None,
        Val::Bool(b) => Value::Bool(*b),
        Val::Int(i) => Value::Int(*i),
        Val::Num(v) => Value::Float(*v),
        Val::Str(s) => Value::Str(s.clone()),
        Val::List(a) => Value::list(a.iter().map(of_val).collect()),
        Val::Id(i) => Value::from(i.name.as_str()),
        Val::Map(m) => Value::Dict(Arc::new(m.iter().map(|(k, v)| (Value::from(&**k), of_val(v))).collect())),
    }
}

impl Space {
    /// The names over `frames`. `armature`: the one `bone()` and `morph()` mean without one ("" the scene's only one).
    pub fn new(sc: &mut Scene, frames: &[f64], armature: Option<&str>, proj: Option<&Project>) -> Result<Space> {
        let info = sc.info();
        let r = |k: &str| info.render.0.get(k).and_then(Val::as_f64);
        let size = [r("resolution_x").unwrap_or(1920.0), r("resolution_y").unwrap_or(1080.0)];
        let facts = SceneFacts {
            name: info.name.clone(),
            range: [info.frame_start as i64, info.frame_end as i64],
            fps: sc.fps(),
            size: size.map(|v| v as i64),
            camera: info.camera.clone(),
            markers: info.markers.iter().map(|m| (m.name.clone(), m.frame as i64, m.camera.clone())).collect(),
            custom: info.custom.0.clone(),
        };
        let mut objects: Vec<(String, String)> = sc.ids::<Object>().into_iter().map(|o| (sc[o].name.clone(), sc[o].kind.clone())).collect();
        objects.sort();
        Ok(Space {
            shared: Arc::new(Shared {
                frames: frames.to_vec(),
                got: HashMap::new(),
                misses: Mutex::default(),
                fps: proj.map(|p| p.fps),
                frame0: proj.map(|p| p.frame0),
                aspect: r("pixel_aspect_y").unwrap_or(1.0) / r("pixel_aspect_x").unwrap_or(1.0),
                objects: Arc::new(objects),
                scene: Arc::new(facts),
            }),
            armature: armature.unwrap_or("").to_owned(),
            outputs: outputs(sc, proj),
            asked: Vec::new(),
            maps: HashMap::new(),
        })
    }

    fn know(&self, w: &Want) -> bool {
        self.shared.got.contains_key(w) || self.asked.iter().any(|a| a.want == *w)
    }

    /// Asks for what the expression names with constant arguments, so that one sample reads all of it.
    pub fn want(&mut self, sc: &mut Scene, expr: &str) {
        let Ok(e) = Expr::parse(expr, "<mk q>") else { return };
        let text = |v: &Option<&Value>| v.and_then(Value::str).map(str::to_owned);
        let mut wants = Vec::new();
        for (name, args) in e.calls() {
            let two = || Some((text(args.get(1)?)?, text(args.first()?)?));
            match (name, args.len()) {
                ("bone", 1) => wants.extend(text(&args[0]).map(|b| Want::Bone(self.armature.clone(), b))),
                ("bone", 2) => wants.extend(two().map(|(a, b)| Want::Bone(a, b))),
                ("obj", 1) => wants.extend(text(&args[0]).map(Want::Object)),
                ("morph", 1) => wants.extend(text(&args[0]).map(|m| Want::Morph(self.armature.clone(), m))),
                ("morph", 2) => wants.extend(two().map(|(a, m)| Want::Morph(a, m))),
                _ => {}
            }
        }
        if e.names("cam") || e.names("screen") {
            wants.push(Want::Cut);
        }
        self.plan(sc, wants);
    }

    /// Finds each thing in the scene: what a sample reads waits for it (`ask`), the rest is read at once.
    fn plan(&mut self, sc: &mut Scene, wants: Vec<Want>) {
        let mut todo = wants;
        let mut new = Vec::new();
        while let Some(w) = todo.pop() {
            if self.know(&w) || new.iter().any(|(k, _): &(Want, _)| *k == w) {
                continue;
            }
            match self.find(sc, &w, &mut todo) {
                Ok(None) => {}
                Ok(Some(g)) => new.push((w, Ok(Arc::new(g)))),
                Err(e) => new.push((w, Err(key_error(e)))),
            }
        }
        self.keep(new);
    }

    fn keep(&mut self, new: Vec<(Want, Said<Arc<Got>>)>) {
        if new.is_empty() {
            return;
        }
        let s = &self.shared;
        let mut got = s.got.clone();
        got.extend(new);
        self.shared = Arc::new(Shared {
            frames: s.frames.clone(),
            got,
            misses: Mutex::default(),
            fps: s.fps,
            frame0: s.frame0,
            aspect: s.aspect,
            objects: s.objects.clone(),
            scene: s.scene.clone(),
        });
    }

    fn find(&mut self, sc: &mut Scene, w: &Want, more: &mut Vec<Want>) -> Result<Option<Got>> {
        let shared = self.shared.clone();
        let frames = &shared.frames;
        let object = |sc: &Scene, n: &str| {
            sc.find::<Object>(n).ok_or_else(|| anyhow!("bpy_prop_collection[key]: key {} not found", n.repr()))
        };
        Ok(match w {
            Want::Bone(a, b) => {
                let arm = find_armature(sc, a)?;
                let map = self.maps.entry(arm).or_insert_with(|| BoneMap::read(sc, arm));
                let name = resolve_bone(sc, arm, map, b)?;
                let owner = sc[arm].name.clone();
                more.push(Want::Object(owner.clone()));
                self.asked.push(Asked { want: w.clone(), ob: arm, name, owner });
                None
            }
            Want::Object(n) => {
                let ob = object(sc, n)?;
                self.asked.push(Asked { want: w.clone(), ob, name: n.clone(), owner: n.clone() });
                None
            }
            Want::Morph(a, m) => {
                let arm = find_armature(sc, a)?;
                let holders = morph_holders(sc, arm);
                let holds = |o: &ObjectId| shape_keys(sc, *o).is_some_and(|k| sc[k].blocks.iter().any(|b| b.name == *m));
                let ob = holders.into_iter().find(holds).ok_or_else(|| anyhow!("morph {} not found on {}", m.repr(), sc[arm].name))?;
                self.asked.push(Asked { want: w.clone(), ob, name: m.clone(), owner: sc[ob].name.clone() });
                None
            }
            Want::Cut => {
                let cams = active_cameras(sc, frames);
                let names: Vec<Option<String>> = cams.iter().map(|c| c.map(|c| sc[c].name.clone())).collect();
                let mut each: Vec<&String> = names.iter().flatten().collect();
                each.dedup();
                for n in each {
                    more.extend([Want::Object(n.clone()), Want::Lens(n.clone())]);
                }
                Some(Got::Cut(names))
            }
            Want::Lens(n) => {
                let ob = object(sc, n)?;
                let mut req = Request::new();
                req.world(ob);
                let world = sc.read_at(&req, frames)?.matrix_world(ob)?.to_vec();
                let size = self.outputs.iter().find(|o| o.0 == *n).map_or(self.shared.scene.size.map(|v| v as f64), |o| o.1);
                Some(Got::Lens(CameraRows::read(sc, ob, world, frames, size)?))
            }
            Want::Bounds(n) => {
                let ob = object(sc, n)?;
                Some(Got::Bounds(boxes(sc, &[ob], frames)?.remove(0)))
            }
            Want::Custom(n) => {
                let ob = object(sc, n)?;
                let bag = sc[ob].custom.0.clone();
                let mut req = Request::new();
                for (k, _) in bag.iter().filter(|(_, v)| numeric(v)) {
                    req.prop(ob, k);
                }
                let got = if req.is_empty() { None } else { Some(sc.read_at(&req, frames)?) };
                let cols = bag.iter().map(|(k, v)| {
                    let column = match (v, &got) {
                        (Val::Int(_), Some(g)) => Column::Int(g.prop(ob, k)?.to_vec()),
                        (Val::Num(_), Some(g)) => Column::Num(g.prop(ob, k)?.to_vec()),
                        _ => Column::Stored(of_val(v)),
                    };
                    Ok((k.to_string(), column))
                });
                Some(Got::Custom(cols.collect::<Result<_>>()?))
            }
            Want::Channel(n, path, parts) => {
                let ob = object(sc, n)?;
                let mut cols = Vec::with_capacity(*parts);
                for i in 0..*parts {
                    cols.push(match sc.curve(ob, path, i as i32, frames)? {
                        Some(v) => v,
                        None => vec![stored(sc, ob, path, i)?; frames.len()],
                    });
                }
                Some(Got::Channel(cols))
            }
            Want::Armature(n) => {
                let arm = find_armature(sc, n)?;
                let v = |p: [f64; 3]| Vector3::from(p);
                let bones = sc[sc.armature_of(arm)?].bones.iter().map(|b| {
                    let m = Matrix4::from(std::array::from_fn::<_, 4, _>(|i| std::array::from_fn::<_, 4, _>(|j| b.matrix_local[4 * i + j])));
                    (b.name.clone(), v(b.head_local), v(b.tail_local), b.length, m)
                });
                Some(Got::Armature(ArmatureRows { name: sc[arm].name.clone(), bones: bones.collect() }))
            }
        })
    }

    /// Adds what the expressions wait for to a request on the space's frames, whose sample [`Space::take`] then reads.
    pub fn ask(&self, req: &mut Request) {
        for a in &self.asked {
            match &a.want {
                Want::Bone(..) => req.bones(a.ob, &[&a.name], true, true, true),
                Want::Morph(..) => req.shapes(a.ob, Some(&[&a.name])),
                _ => req.world(a.ob).hidden(a.ob),
            };
        }
    }

    pub fn take(&mut self, got: &Sample) -> Result<()> {
        let asked = std::mem::take(&mut self.asked);
        let mut new: Vec<(Want, Said<Arc<Got>>)> = Vec::with_capacity(asked.len());
        for a in asked.iter().filter(|a| matches!(a.want, Want::Object(_))) {
            let rows = Arc::new(ObjectRows {
                name: a.name.clone(),
                world: got.matrix_world(a.ob)?.to_vec(),
                hidden: got.hide_render(a.ob)?.to_vec(),
            });
            new.push((a.want.clone(), Ok(Arc::new(Got::Object(rows)))));
        }
        self.keep(new);
        let mut new = Vec::new();
        for a in &asked {
            let rows = match &a.want {
                Want::Bone(..) => {
                    let b = got.bones(a.ob)?;
                    let (j, n) = (b.index(&a.name)?, b.names.len());
                    let armature = self.shared.object(&a.owner).map_err(said)?;
                    let part = |v: &[[f32; 3]]| v.iter().skip(j).step_by(n).map(|&p| mk_base::xf::Vector(p)).collect();
                    Got::Bone(BoneRows {
                        name: a.name.clone(),
                        armature,
                        matrix: b.matrix.iter().skip(j).step_by(n).copied().collect(),
                        head: part(&b.head),
                        tail: part(&b.tail),
                    })
                }
                Want::Morph(..) => {
                    let s = got.shapes(a.ob)?;
                    let (j, n) = (s.index(&a.name)?, s.names.len());
                    Got::Morph(s.value.iter().skip(j).step_by(n).map(|&v| v as f64).collect())
                }
                _ => continue,
            };
            new.push((a.want.clone(), Ok(Arc::new(rows))));
        }
        self.keep(new);
        Ok(())
    }

    fn fetch(&mut self, sc: &mut Scene) -> Result<()> {
        if self.asked.is_empty() {
            return Ok(());
        }
        let mut req = Request::new();
        self.ask(&mut req);
        let got = sc.sample(&req, &self.shared.frames, Then::Back)?;
        self.take(&got)
    }

    /// The expression's value on every frame.
    pub fn values(&mut self, sc: &mut Scene, expr: &str) -> Result<Vec<Value>> {
        let e = Expr::parse(expr, "<mk q>").map_err(said)?;
        self.want(sc, expr);
        loop {
            self.fetch(sc)?;
            let n = self.shared.frames.len();
            let at = |i: usize| e.eval(&At { shared: self.shared.clone(), armature: self.armature.clone(), i });
            // One frame first: it tells what the text did not name.
            let out: Vec<Said<Value>> = match (0..n).next().map(at) {
                Some(Err(e)) if e.kind == MISS => vec![Err(e)],
                Some(first) => std::iter::once(first).chain((1..n).into_par_iter().map(at).collect::<Vec<_>>()).collect(),
                None => vec![],
            };
            let mut misses = std::mem::take(&mut *self.shared.misses.lock().expect("no evaluation panicked"));
            if misses.is_empty() {
                return out.into_iter().map(|v| v.map_err(said)).collect();
            }
            misses.dedup();
            drop(out);
            self.plan(sc, misses);
        }
    }

}

fn said(e: PyError) -> anyhow::Error {
    anyhow!("{}: {}", e.kind, e.msg)
}

/// Each shot camera's picture: its output's size in the shot table.
fn outputs(sc: &Scene, proj: Option<&Project>) -> Vec<(String, [f64; 2])> {
    let Some(p) = proj else { return vec![] };
    let mut out = Vec::new();
    for e in mk_ctx::camera::shot_table(sc) {
        for (output, cam) in e["cameras"].as_object().into_iter().flatten() {
            if let (Some(cam), Ok(o)) = (cam.as_str(), p.output(output)) {
                out.push((cam.to_owned(), o.size.map(|v| v as f64)));
            }
        }
    }
    out
}

/// A camera's rows on `frames`, for a picture of the scene's own size.
pub fn camera_rows(sc: &mut Scene, ob: ObjectId, world: Vec<Matrix4>, frames: &[f64]) -> Result<CameraRows> {
    CameraRows::read(sc, ob, world, frames, [0.0; 2])
}

/// A channel nothing animates, as it is stored.
fn stored(sc: &Scene, ob: ObjectId, path: &str, i: usize) -> Result<f64> {
    let o = &sc[ob];
    if let Some((bone, rest)) = path.strip_prefix("pose.bones[\"").and_then(|r| r.split_once("\"].")) {
        let b = o.pose.as_ref().and_then(|p| p.bone(bone)).ok_or_else(|| anyhow!("{}", bone.repr()))?;
        return Ok(match rest {
            "location" => b.location[i],
            "rotation_quaternion" => b.rotation_quaternion[i],
            "rotation_euler" => b.rotation_euler[i],
            _ => b.scale[i],
        });
    }
    Ok(match path {
        "location" => o.location[i],
        "rotation_euler" => o.rotation_euler[i],
        "rotation_quaternion" => o.rotation_quaternion[i],
        _ => o.scale[i],
    })
}

// ------------------------------------------------------------------------------------------------ on one frame
/// The names on one frame.
struct At {
    shared: Arc<Shared>,
    armature: String,
    i: usize,
}

impl Shared {
    fn get(&self, w: Want) -> Said<Arc<Got>> {
        match self.got.get(&w) {
            Some(g) => g.clone(),
            None => {
                self.misses.lock().expect("no evaluation panicked").push(w);
                Err(PyError::new(MISS, ""))
            }
        }
    }

    fn object(&self, name: &str) -> Said<Arc<ObjectRows>> {
        match &*self.get(Want::Object(name.to_owned()))? {
            Got::Object(o) => Ok(o.clone()),
            _ => unreachable!("an object's rows"),
        }
    }

    fn channel(&self, object: &str, path: &str, i: usize, n: usize) -> Said<Vec<f32>> {
        match &*self.get(Want::Channel(object.to_owned(), path.to_owned(), n))? {
            Got::Channel(c) => Ok(c.iter().map(|c| c[i] as f32).collect()),
            _ => unreachable!("a channel's columns"),
        }
    }

    fn cut(&self, i: usize) -> Said<String> {
        match &*self.get(Want::Cut)? {
            Got::Cut(c) => c[i].clone().ok_or_else(|| PyError::new("AttributeError", "the scene has no camera")),
            _ => unreachable!("the cut's cameras"),
        }
    }
}

fn frame_number(f: f64) -> Value {
    if f.fract() == 0.0 { Value::Int(f as i64) } else { Value::Float(f) }
}

impl Scope for At {
    fn get(&self, name: &str) -> Option<Value> {
        let s = &self.shared;
        let f = s.frames[self.i];
        Some(match name {
            "bone" | "obj" | "morph" | "cam" | "screen" | "arm" => Value::scoped(name),
            "frame" => frame_number(f),
            "t" => match (s.fps, s.frame0) {
                (Some(fps), Some(f0)) if fps != 0.0 => Value::Float((f - f0 as f64) / fps),
                _ => Value::None,
            },
            "fps" => s.fps.map_or(Value::None, Value::Float),
            "frame0" => s.frame0.map_or(Value::None, Value::Int),
            "scene" => Value::object(SceneView { shared: s.clone(), i: self.i }),
            "bpy" => Value::object(Blend { shared: s.clone(), i: self.i, what: "bpy" }),
            _ => return None,
        })
    }

    fn call(&self, name: &str, args: &Args) -> Said<Value> {
        let (s, i) = (&self.shared, self.i);
        let arm = |k: usize| Ok::<_, PyError>(args.text(k, "armature", name)?.unwrap_or(&self.armature).to_owned());
        let named = |what: &str| -> Said<String> {
            let v = args.need(0, what, name)?;
            match v {
                Value::Str(s) => Ok(s.to_string()),
                Value::Object(o) => match o.attr("name")? {
                    Some(Value::Str(s)) => Ok(s.to_string()),
                    _ => Err(PyError::new("TypeError", format!("{name}() takes a name"))),
                },
                v => Err(PyError::new("TypeError", format!("{name}() takes a name, not {}", v.type_name()))),
            }
        };
        match name {
            "bone" => {
                let b = s.get(Want::Bone(arm(1)?, named("name")?))?;
                Ok(Value::object(BoneView { shared: s.clone(), rows: b, i }))
            }
            "obj" => Ok(Value::object(ObjectView { shared: s.clone(), rows: s.object(&named("name")?)?, i })),
            "cam" => Ok(Value::object(ObjectView { shared: s.clone(), rows: s.object(&s.cut(i)?)?, i })),
            "morph" => match &*s.get(Want::Morph(arm(1)?, named("name")?))? {
                Got::Morph(v) => Ok(Value::Float(v[i])),
                _ => unreachable!("a morph's values"),
            },
            "arm" => {
                let key = args.text(0, "name", name)?.unwrap_or(&self.armature).to_owned();
                match &*s.get(Want::Armature(key))? {
                    Got::Armature(a) => Ok(Value::object(Blend::object(s, i, &a.name))),
                    _ => unreachable!("an armature"),
                }
            }
            "screen" => {
                let p = args.need(0, "p", name)?.vector()?;
                let &[x, y, z] = p.parts() else {
                    return Err(PyError::new("ValueError", "screen(): a point of three numbers"));
                };
                let cam = match args.text(1, "camera", name)?.filter(|c| !c.is_empty()) {
                    Some(c) => c.to_owned(),
                    None => s.cut(i)?,
                };
                match &*s.get(Want::Lens(cam))? {
                    Got::Lens(c) => {
                        let at = c.view(i, DVec3::new(x as f64, y as f64, z as f64), c.size, s.aspect)
                            .map_err(|e| PyError::new("ValueError", format!("{e:#}")))?;
                        Ok(Vector3::from(at.to_array()).into())
                    }
                    _ => unreachable!("a camera's rows"),
                }
            }
            _ => Err(PyError::new("NameError", format!("name '{name}' is not defined"))),
        }
    }
}

/// `bone(NAME)`: a posed bone in the world.
struct BoneView {
    shared: Arc<Shared>,
    rows: Arc<Got>,
    i: usize,
}

impl BoneView {
    fn rows(&self) -> &BoneRows {
        match &*self.rows {
            Got::Bone(b) => b,
            _ => unreachable!("a bone's rows"),
        }
    }
}

impl Thing for BoneView {
    fn type_name(&self) -> &str {
        "bone"
    }

    fn attr(&self, name: &str) -> Said<Option<Value>> {
        let (b, i) = (self.rows(), self.i);
        let a = b.armature.world[i];
        let (head, tail): (Vector3, Vector3) = (a * b.head[i], a * b.tail[i]);
        Ok(Some(match name {
            "head" => head.into(),
            "tail" => tail.into(),
            "center" => Vector3::into((head + tail) / 2.0f32),
            "dir" => (tail - head).normalized().into(),
            "length" => (tail - head).length().into(),
            "matrix" => (a * b.matrix[i]).into(),
            "quat" => (a * b.matrix[i]).to_quaternion().into(),
            "local_quat" => {
                let arm = &b.armature.name;
                let q = self.shared.channel(arm, &format!("pose.bones[\"{}\"].rotation_quaternion", b.name), i, 4)?;
                Quaternion::new(q[0], q[1], q[2], q[3]).into()
            }
            "name" => b.name.as_str().into(),
            _ => return Ok(None),
        }))
    }

    fn repr(&self) -> String {
        format!("<bone {}>", self.rows().name)
    }
}

/// `obj(NAME)`: an object in the world.
struct ObjectView {
    shared: Arc<Shared>,
    rows: Arc<ObjectRows>,
    i: usize,
}

fn corners([a, b]: [[f32; 3]; 2]) -> [Vector3; 8] {
    std::array::from_fn(|k| Vector3::new(if k & 4 == 0 { a[0] } else { b[0] }, if k & 2 == 0 { a[1] } else { b[1] }, if k & 1 == 0 { a[2] } else { b[2] }))
}

impl ObjectView {
    fn bounds(&self) -> Said<[[f32; 3]; 2]> {
        match &*self.shared.get(Want::Bounds(self.rows.name.clone()))? {
            Got::Bounds(b) => Ok(b[self.i]),
            _ => unreachable!("an object's boxes"),
        }
    }
}

impl Thing for ObjectView {
    fn type_name(&self) -> &str {
        "object"
    }

    fn attr(&self, name: &str) -> Said<Option<Value>> {
        let m = self.rows.world[self.i];
        Ok(Some(match name {
            "loc" => m.translation().into(),
            "matrix" => m.into(),
            "quat" => m.to_quaternion().into(),
            "euler" => {
                let e = m.to_euler(EulerOrder::Xyz, None).angles;
                Vector3::from(e.map(|a| (a as f64).to_degrees())).into()
            }
            "dims" => {
                let ([lo, hi], s) = (self.bounds()?, m.to_scale());
                Vector3::new((hi[0] - lo[0]) * s.0[0], (hi[1] - lo[1]) * s.0[1], (hi[2] - lo[2]) * s.0[2]).into()
            }
            "bbox" => {
                let [lo, hi] = extent(&corners(self.bounds()?).map(|c| (m * c).0));
                Value::list(vec![mk_base::xf::Vector(lo).into(), mk_base::xf::Vector(hi).into()])
            }
            "visible" => (!self.rows.hidden[self.i]).into(),
            "name" => self.rows.name.as_str().into(),
            _ => return Ok(None),
        }))
    }

    fn repr(&self) -> String {
        format!("<object {}>", self.rows.name)
    }
}

/// `scene`: the scene's own settings and custom properties.
struct SceneView {
    shared: Arc<Shared>,
    i: usize,
}

impl Thing for SceneView {
    fn type_name(&self) -> &str {
        "Scene"
    }

    fn attr(&self, name: &str) -> Said<Option<Value>> {
        let f = &self.shared.scene;
        Ok(Some(match name {
            "name" => f.name.as_str().into(),
            "frame_current" => frame_number(self.shared.frames[self.i]),
            "frame_start" => f.range[0].into(),
            "frame_end" => f.range[1].into(),
            "camera" => match &f.camera {
                None => Value::None,
                Some(_) => Value::object(Blend::object(&self.shared, self.i, &self.shared.cut(self.i)?)),
            },
            "objects" => Value::object(Blend { shared: self.shared.clone(), i: self.i, what: "objects" }),
            "render" => Value::object(Blend { shared: self.shared.clone(), i: self.i, what: "render" }),
            "timeline_markers" => Value::list(f.markers.iter().map(|m| {
                Value::object(Marker { name: m.0.clone(), frame: m.1, camera: m.2.as_deref().map(|c| Blend::object(&self.shared, self.i, c)).map(Arc::new) })
            }).collect()),
            _ => return Ok(None),
        }))
    }

    fn method(&self, name: &str, args: &Args) -> Option<Said<Value>> {
        (name == "get").then(|| {
            let key = args.text(0, "key", "get")?.unwrap_or("");
            Ok(self.shared.scene.custom.get(key).map_or_else(|| args.get(1, "default").cloned().unwrap_or(Value::None), of_val))
        })
    }

    fn has_method(&self, name: &str) -> bool {
        name == "get"
    }

    fn item(&self, key: &Value) -> Said<Value> {
        let k = key.str().unwrap_or("");
        self.shared.scene.custom.get(k).map(of_val).ok_or_else(|| PyError::new("KeyError", key.repr()))
    }
}

struct Marker {
    name: String,
    frame: i64,
    camera: Option<Arc<Blended>>,
}

impl Thing for Marker {
    fn type_name(&self) -> &str {
        "TimelineMarker"
    }

    fn attr(&self, name: &str) -> Said<Option<Value>> {
        Ok(Some(match name {
            "name" => self.name.as_str().into(),
            "frame" => self.frame.into(),
            "camera" => self.camera.clone().map_or(Value::None, |c| Value::Object(c)),
            _ => return Ok(None),
        }))
    }
}

/// Blender's own names for the scene's things, as far as the scene file answers them: `bpy.data.objects[NAME]` with its
/// place, channels and custom properties, an armature's `pose.bones` and `data.bones`.
#[derive(Clone)]
struct Blend {
    shared: Arc<Shared>,
    i: usize,
    what: &'static str,
}

/// One of them that has a name: an object, its pose, its bones.
struct Named {
    of: Blend,
    object: String,
    bone: String,
}

impl Blend {
    fn object(shared: &Arc<Shared>, i: usize, name: &str) -> Blended {
        Blended(Named { of: Blend { shared: shared.clone(), i, what: "object" }, object: name.to_owned(), bone: String::new() })
    }

    fn has(&self, name: &str) -> bool {
        self.shared.objects.binary_search_by(|o| o.0.as_str().cmp(name)).is_ok()
    }
}

/// An object, a pose or a bone of Blender's names.
struct Blended(Named);

fn nameless(what: &str, name: &str) -> PyError {
    PyError::new("AttributeError", format!("{what}.{name} is not among the names an expression reads off a scene file"))
}

impl Thing for Blend {
    fn type_name(&self) -> &str {
        self.what
    }

    fn attr(&self, name: &str) -> Said<Option<Value>> {
        let go = |what| Ok(Some(Value::object(Blend { what, ..self.clone() })));
        let f = &self.shared.scene;
        match (self.what, name) {
            ("bpy", "data") => go("data"),
            ("bpy", "context") => go("context"),
            ("context", "scene") => Ok(Some(Value::object(SceneView { shared: self.shared.clone(), i: self.i }))),
            ("data", "objects") => go("objects"),
            ("render", "resolution_x") => Ok(Some(f.size[0].into())),
            ("render", "resolution_y") => Ok(Some(f.size[1].into())),
            ("render", "fps") => Ok(Some((f.fps.round() as i64).into())),
            ("bpy" | "data" | "render", _) => Err(nameless(self.what, name)),
            _ => Ok(None),
        }
    }

    fn method(&self, name: &str, args: &Args) -> Option<Said<Value>> {
        (self.what == "objects" && name == "get").then(|| {
            let key = args.text(0, "key", "get")?.unwrap_or("");
            Ok(if self.has(key) {
                Value::object(Blend::object(&self.shared, self.i, key))
            } else {
                args.get(1, "default").cloned().unwrap_or(Value::None)
            })
        })
    }

    fn has_method(&self, name: &str) -> bool {
        self.what == "objects" && name == "get"
    }

    fn item(&self, key: &Value) -> Said<Value> {
        match (self.what, key) {
            ("objects", Value::Str(k)) if self.has(k) => Ok(Value::object(Blend::object(&self.shared, self.i, k))),
            ("objects", _) => Err(PyError::new("KeyError", format!("bpy_prop_collection[key]: key {} not found", key.repr()))),
            _ => Err(PyError::new("TypeError", format!("'{}' object is not subscriptable", self.what))),
        }
    }

    fn items(&self) -> Said<Vec<Value>> {
        match self.what {
            "objects" => Ok(self.shared.objects.iter().map(|o| Value::object(Blend::object(&self.shared, self.i, &o.0))).collect()),
            _ => Err(PyError::new("TypeError", format!("'{}' object is not iterable", self.what))),
        }
    }

    fn contains(&self, key: &Value) -> Said<bool> {
        Ok(self.what == "objects" && key.str().is_some_and(|k| self.has(k)))
    }
}

impl Blended {
    fn part(&self, what: &'static str, bone: &str) -> Value {
        let n = &self.0;
        Value::object(Blended(Named { of: Blend { what, ..n.of.clone() }, object: n.object.clone(), bone: bone.to_owned() }))
    }

    fn custom(&self, key: &str) -> Said<Option<Value>> {
        let n = &self.0;
        match &*n.of.shared.get(Want::Custom(n.object.clone()))? {
            Got::Custom(c) => Ok(c.iter().find(|c| c.0 == key).map(|c| match &c.1 {
                Column::Int(v) => Value::Int(v[n.of.i] as i64),
                Column::Num(v) => Value::Float(v[n.of.i]),
                Column::Stored(v) => v.clone(),
            })),
            _ => unreachable!("custom properties"),
        }
    }

    fn channel(&self, path: &str, n: usize) -> Said<Value> {
        let o = &self.0;
        let path = if o.bone.is_empty() { path.to_owned() } else { format!("pose.bones[\"{}\"].{path}", o.bone) };
        let v = o.of.shared.channel(&o.object, &path, o.of.i, n)?;
        Ok(match n {
            4 => Quaternion::new(v[0], v[1], v[2], v[3]).into(),
            _ if path.ends_with("rotation_euler") => Euler::new([v[0], v[1], v[2]], EulerOrder::Xyz).into(),
            _ => Vector3::new(v[0], v[1], v[2]).into(),
        })
    }

    /// The posed bone in the armature's space.
    fn posed(&self) -> Said<Arc<Got>> {
        self.0.of.shared.get(Want::Bone(self.0.object.clone(), self.0.bone.clone()))
    }
}

impl Thing for Blended {
    fn type_name(&self) -> &str {
        self.0.of.what
    }

    fn attr(&self, name: &str) -> Said<Option<Value>> {
        let n = &self.0;
        let (s, i) = (&n.of.shared, n.of.i);
        let view = |rows| ObjectView { shared: s.clone(), rows, i };
        Ok(Some(match (n.of.what, name) {
            ("object", "name") => n.object.as_str().into(),
            ("object", "type") => {
                let k = s.objects.binary_search_by(|o| o.0.cmp(&n.object)).map(|k| s.objects[k].1.as_str()).unwrap_or("");
                k.into()
            }
            ("object", "matrix_world") => s.object(&n.object)?.world[i].into(),
            ("object", "hide_render") => s.object(&n.object)?.hidden[i].into(),
            ("object", "dimensions") => return view(s.object(&n.object)?).attr("dims"),
            ("object", "bound_box") => Value::list(corners(view(s.object(&n.object)?).bounds()?).into_iter().map(Value::from).collect()),
            ("object" | "pose bone", "location" | "scale" | "rotation_euler") => self.channel(name, 3)?,
            ("object" | "pose bone", "rotation_quaternion") => self.channel(name, 4)?,
            ("object", "pose") => self.part("pose", ""),
            ("object", "data") => self.part("data", ""),
            ("pose", "bones") => self.part("pose bones", ""),
            ("data", "bones") => self.part("rest bones", ""),
            ("pose bone" | "rest bone", "name") => n.bone.as_str().into(),
            ("pose bone", "matrix" | "head" | "tail") => match &*self.posed()? {
                Got::Bone(b) => match name {
                    "matrix" => b.matrix[i].into(),
                    "head" => b.head[i].into(),
                    _ => b.tail[i].into(),
                },
                _ => unreachable!("a bone's rows"),
            },
            ("rest bone", "head_local" | "tail_local" | "length" | "matrix_local") => match &*s.get(Want::Armature(n.object.clone()))? {
                Got::Armature(a) => {
                    let b = a.bones.iter().find(|b| b.0 == n.bone).expect("found when it was named");
                    match name {
                        "head_local" => b.1.into(),
                        "tail_local" => b.2.into(),
                        "length" => b.3.into(),
                        _ => b.4.into(),
                    }
                }
                _ => unreachable!("an armature"),
            },
            (what, _) => return Err(nameless(what, name)),
        }))
    }

    fn method(&self, name: &str, args: &Args) -> Option<Said<Value>> {
        if self.0.of.what != "object" {
            return None;
        }
        match name {
            "get" => Some((|| {
                let key = args.text(0, "key", "get")?.unwrap_or("");
                Ok(self.custom(key)?.unwrap_or_else(|| args.get(1, "default").cloned().unwrap_or(Value::None)))
            })()),
            "keys" => Some(self.items().map(Value::list)),
            _ => None,
        }
    }

    fn has_method(&self, name: &str) -> bool {
        self.0.of.what == "object" && matches!(name, "get" | "keys")
    }

    fn item(&self, key: &Value) -> Said<Value> {
        let k = key.str().unwrap_or("");
        let missing = || PyError::new("KeyError", key.repr());
        match self.0.of.what {
            "object" => self.custom(k)?.ok_or_else(missing),
            "pose bones" | "rest bones" => match &*self.0.of.shared.get(Want::Armature(self.0.object.clone()))? {
                Got::Armature(a) if a.bones.iter().any(|b| b.0 == k) => {
                    Ok(self.part(if self.0.of.what == "pose bones" { "pose bone" } else { "rest bone" }, k))
                }
                _ => Err(missing()),
            },
            w => Err(PyError::new("TypeError", format!("'{w}' object is not subscriptable"))),
        }
    }

    fn items(&self) -> Said<Vec<Value>> {
        match &*self.0.of.shared.get(if self.0.of.what == "object" { Want::Custom(self.0.object.clone()) } else { Want::Armature(self.0.object.clone()) })? {
            Got::Custom(c) => Ok(c.iter().map(|c| Value::from(c.0.as_str())).collect()),
            Got::Armature(a) => {
                let one = if self.0.of.what == "pose bones" { "pose bone" } else { "rest bone" };
                Ok(a.bones.iter().map(|b| self.part(one, &b.0)).collect())
            }
            _ => unreachable!("what was asked for"),
        }
    }

    fn contains(&self, key: &Value) -> Said<bool> {
        match self.item(key) {
            Ok(_) => Ok(true),
            Err(e) if e.kind == MISS => Err(e),
            Err(_) => Ok(false),
        }
    }

    fn repr(&self) -> String {
        format!("<{} {}>", self.0.of.what, if self.0.bone.is_empty() { &self.0.object } else { &self.0.bone })
    }
}

// ------------------------------------------------------------------------------------------------ values out
/// A value as the JSON `mk q` prints: vectors and matrices as lists, a thing of the scene as its text.
pub fn json(v: &Value) -> serde_json::Value {
    use serde_json::Value as J;
    let list = |v: &[Value]| J::Array(v.iter().map(json).collect());
    match v {
        Value::None => J::Null,
        Value::Bool(b) => J::Bool(*b),
        Value::Int(i) => J::from(*i),
        Value::Float(x) => serde_json::Number::from_f64(*x).map_or(J::Null, J::Number),
        Value::Str(s) => J::String(s.to_string()),
        Value::List(a) | Value::Tuple(a) | Value::Set(a) => list(a),
        Value::Dict(d) => J::Object(d.iter().map(|(k, v)| (k.text(), json(v))).collect()),
        Value::Vector(_) | Value::Matrix(_) | Value::Quaternion(_) | Value::Euler(_) | Value::Array(_) => match v.items() {
            Ok(a) => list(&a),
            Err(_) => J::Null,
        },
        v => J::String(v.repr()),
    }
}

/// A value as numbers, one after the other.
pub fn numbers(v: &Value, out: &mut Vec<f64>) -> Result<()> {
    if let Some(x) = v.number() {
        out.push(x);
        return Ok(());
    }
    match v {
        Value::Array(a) => out.extend_from_slice(&a.data),
        Value::None | Value::Str(_) | Value::Dict(_) | Value::Module(_) | Value::Func(_) | Value::Object(_) => {
            bail!("the expression's value is no number, point or list of them: {}", v.repr())
        }
        v => {
            for x in v.items().map_err(said)? {
                numbers(&x, out)?;
            }
        }
    }
    Ok(())
}
