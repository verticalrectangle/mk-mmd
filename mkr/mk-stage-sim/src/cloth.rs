//! cloth: the cloth copies a cast member's rig declares (rig.json `cloth`), or that her table makes from the model's own
//! garments (`[[cloth.<cast>.make]]`), simulated over the build's frames ([`solve`]), the garment's faces following the cloth
//! ([`garment`]; docs/design.md: Cloth).
//!
//! `[cloth.<cast>]` switches it on for that member (every key optional): `enabled`, `pieces` (the copies to simulate), the
//! cloth's numbers ([`Settings`]) over the garment's own, `cache = false` to solve anew.
//!
//! Per copy: the model's faces of its materials move to a mesh of their own (one a material), `<root>_<name>`, which plays the garment's points
//! on every frame from `<out>.cloth/<cast>.<name>.pc2`; a made copy's trims (a button, a badge) move to `<root>_<name>_trims`,
//! each loose piece riding whole on the cloth's triangle nearest to it. The scene holds no physics and no cloth object.

pub mod garment;
pub mod solve;

use crate::sim::straps;
use anyhow::{Context, Result, anyhow, bail, ensure};
use garment::Rest;
use glam::{DMat4, DVec3};
use mk_base::cache::Key;
use mk_base::npz::{Array, Data as Column, parse_npz};
use mk_base::pyjson::Repr;
use mk_base::xf::{KDTree, Matrix4, Vector3};
use mk_build::garment::{Making, Open, Pin, Skin, Sleeves, Weights, make, open_front};
use mk_ctx::solve::{Job, Solved};
use mk_ctx::{Ctx, Member, Report, Side, Table};
use mk_scene::{MeshData, ObjectId, Request, Scene, Then};
use rayon::prelude::*;
use serde_json::{Map, Value, json};
use solve::{Cloth, Faces, Frames, Settings, checks, simulate};
use std::collections::{BTreeSet, HashMap};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The numbers a table or a garment may set.
const NUMBERS: [&str; 9] = ["quality", "mass", "tension", "shear", "bending", "air", "distance", "hold", "grip"];
/// Frames of the garment held at a time.
const CHUNK: usize = 240;

/// A garment's cloth copy: points and weights in the armature's space at rest.
pub struct Copy {
    pub name: String,
    materials: BTreeSet<String>,
    bones: Vec<String>,
    pub settings: Settings,
    pub points: Vec<DVec3>,
    pub faces: Faces,
    pub pins: Vec<f32>,
    pub holds: Vec<f32>,
    pub collides: Vec<u8>,
    /// The vertices of different panels held to each other.
    pub seams: Vec<[u32; 2]>,
    weights: Vec<f64>,
    body: Vec<DVec3>,
    pub skin: Vec<[u32; 3]>,
    body_weights: Vec<f64>,
    /// Where its front hangs unbuttoned, eased in over the settle.
    opened: Option<Vec<DVec3>>,
    /// The table that made it.
    made: Option<Table>,
}

/// A copy carried by the armature over the build's frames, in the world.
pub struct Carried {
    pub goal: Frames,
    pub body: Frames,
}

fn wide(p: [f32; 3]) -> DVec3 {
    DVec3::from(p.map(f64::from))
}

fn of(m: &Matrix4) -> DMat4 {
    let rows = m.to_f64();
    DMat4::from_cols_array_2d(&rows).transpose()
}

fn texts(v: Option<&Value>) -> BTreeSet<String> {
    v.and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect()
}

/// A model material's own name: Blender's without the number it adds to a second of the name.
fn plain(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, n)) if n.len() == 3 && n.bytes().all(|b| b.is_ascii_digit()) => stem,
        _ => name,
    }
}

fn set(s: &mut Settings, from: &Map<String, Value>) {
    for key in NUMBERS {
        let Some(x) = from.get(key).and_then(Value::as_f64) else { continue };
        *match key {
            "quality" => &mut s.quality,
            "mass" => &mut s.mass,
            "tension" => &mut s.tension,
            "shear" => &mut s.shear,
            "bending" => &mut s.bending,
            "air" => &mut s.air,
            "distance" => &mut s.distance,
            "hold" => &mut s.hold,
            _ => &mut s.grip,
        } = x;
    }
}

/// SHA-1, as rig.json signs a copy's file with.
fn sha1(data: &[u8]) -> String {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let mut all = data.to_vec();
    all.push(0x80);
    all.resize((all.len() + 8).next_multiple_of(64), 0); // room for the length at the end
    let at = all.len() - 8;
    all[at..].copy_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in all.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (w, b) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *w = u32::from_be_bytes(*b);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, w) in w.iter().enumerate() {
            let (f, k) = match i {
                0..20 => ((b & c) | (!b & d), 0x5a827999),
                20..40 => (b ^ c ^ d, 0x6ed9eba1),
                40..60 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        h.iter_mut().zip([a, b, c, d, e]).for_each(|(h, x)| *h = h.wrapping_add(x));
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// The copy a rig declares, from its file beside the model.
fn load(m: &Member, entry: &Value) -> Result<Copy> {
    let (who, name) = (&m.name, entry["name"].as_str().unwrap_or(""));
    let file = entry["file"].as_str().ok_or_else(|| anyhow!("cloth.{who}: the cloth copy {} names no file", name.repr()))?;
    let path = m.pmx.as_deref().and_then(Path::parent).unwrap_or(Path::new("")).join(file);
    let data = mk_base::reads::read(&path)
        .map_err(|_| anyhow!("cloth.{who}: the cloth copy {} needs {} (mk model build writes it)", name.repr(), path.display()))?;
    if entry["sha1"].as_str().is_some_and(|s| !s.is_empty() && s != sha1(&data)) {
        bail!("cloth.{who}: {} is not the cloth copy its rig.json describes (rebuild the model)", path.display());
    }
    let arrays = parse_npz(&data).with_context(|| path.display().to_string())?;
    let array = |key: &str| arrays.get(&format!("{name}.{key}")).ok_or_else(|| anyhow!("{}: no {name}.{key}", path.display()));
    let points = |key: &str| -> Result<Vec<DVec3>> { Ok(array(key)?.f64()?.as_chunks::<3>().0.iter().map(|p| DVec3::from(*p)).collect()) };
    let corners = |key: &str| -> Result<(usize, Vec<u32>)> {
        let a = array(key)?;
        Ok((a.shape.last().copied().unwrap_or(3), a.i64()?.iter().map(|i| *i as u32).collect()))
    };
    let shares = |key: &str| -> Result<Vec<f32>> { Ok(array(key)?.f64()?.iter().map(|x| *x as f32).collect()) };
    let (k, faces) = corners("sim_faces")?;
    ensure!(k == 3 || k == 4, "{}: {name}.sim_faces: faces of {k} corners", path.display());
    let bones: Vec<String> = entry["bones"].as_array().into_iter().flatten().filter_map(|b| Some(b.as_str()?.to_owned())).collect();
    let mut settings = Settings::default();
    if let Some(own) = entry["settings"].as_object() {
        set(&mut settings, own);
    }
    let copy = Copy {
        name: name.to_owned(),
        materials: texts(entry.get("materials")),
        bones,
        settings,
        points: points("sim")?,
        faces: Faces { k, corners: faces },
        pins: shares("pins")?,
        holds: shares("holds")?,
        collides: array("collides")?.i64()?.iter().map(|x| *x as u8).collect(),
        weights: array("sim_weights")?.f64()?,
        body: points("collide")?,
        skin: corners("collide_faces")?.1.as_chunks::<3>().0.to_vec(),
        body_weights: array("collide_weights")?.f64()?,
        opened: None,
        seams: Vec::new(),
        made: None,
    };
    let (n, b) = (copy.points.len(), copy.bones.len());
    let fits = [copy.pins.len(), copy.holds.len(), copy.collides.len()] == [n; 3]
        && copy.weights.len() == n * b
        && copy.body_weights.len() == copy.body.len() * b
        && copy.faces.corners.iter().all(|&i| (i as usize) < n)
        && copy.skin.iter().flatten().all(|&i| (i as usize) < copy.body.len());
    ensure!(fits, "{}: the arrays of {name} do not fit each other", path.display());
    Ok(copy)
}

/// The bones the garment's lining is told from its outside by, by what they are.
const SKELETON: [(&str, bool); 12] = [
    ("lower_body", false),
    ("upper_body", false),
    ("upper_body2", false),
    ("neck", false),
    ("head", false),
    ("shoulder", true),
    ("arm", true),
    ("elbow", true),
    ("wrist", true),
    ("leg", true),
    ("knee", true),
    ("ankle", true),
];

/// Some of a member's faces, their vertices and weights over `bones`, in the armature's space at rest.
struct Taken {
    points: Vec<DVec3>,
    triangles: Vec<[u32; 3]>,
    weights: Vec<f64>,
}

impl Taken {
    /// `k`: how many bones it is weighted over.
    fn skin(&self, k: usize) -> Skin<'_> {
        Skin { v: &self.points, t: &self.triangles, w: Weights { w: &self.weights, k } }
    }
}

fn picked(d: &MeshData, materials: &BTreeSet<String>) -> Vec<bool> {
    let slots: Vec<bool> = d.materials.iter().map(|m| m.as_deref().is_some_and(|m| materials.contains(plain(m)))).collect();
    d.material_index.iter().map(|&i| slots.get(i as usize).copied().unwrap_or(false)).collect()
}

/// The faces of `keep` apart by material, in the order of the mesh's slots.
fn by_material(d: &MeshData, keep: &[bool]) -> Vec<Vec<bool>> {
    let slots: BTreeSet<i32> = d.material_index.iter().zip(keep).filter(|(_, k)| **k).map(|(i, _)| *i).collect();
    slots.iter().map(|s| d.material_index.iter().zip(keep).map(|(i, k)| *k && i == s).collect()).collect()
}

/// From an object's space to the armature's, where the scene stands.
fn to_arm(sc: &mut Scene, m: &Member, ob: ObjectId) -> Result<DMat4> {
    Ok(of(&sc.world(m.arm)?).inverse() * of(&sc.world(ob)?))
}

fn take(sc: &mut Scene, m: &Member, materials: &BTreeSet<String>, bones: &HashMap<&str, usize>) -> Result<Taken> {
    let mut out = Taken { points: Vec::new(), triangles: Vec::new(), weights: Vec::new() };
    for &ob in &m.meshes {
        let d = sc.geometry(ob)?;
        let keep = picked(&d, materials);
        if !keep.contains(&true) {
            continue;
        }
        let into = to_arm(sc, m, ob)?;
        let (part, _) = garment::part(&d, &keep, false);
        let first = out.points.len() as u32;
        out.points.extend(part.positions.iter().map(|p| into.transform_point3(wide(*p))));
        out.triangles.extend(part.triangles.iter().map(|t| t.map(|c| first + part.corner_verts[c as usize])));
        let column: Vec<Option<usize>> = part.vertex_groups.iter().map(|g| bones.get(g.as_str()).copied()).collect();
        for held in part.deform_offsets.windows(2) {
            let row = out.weights.len();
            out.weights.resize(row + bones.len(), 0.0);
            for i in held[0] as usize..held[1] as usize {
                if let Some(c) = column[part.deform_groups[i] as usize] {
                    out.weights[row + c] = f64::from(part.deform_weights[i]);
                }
            }
        }
    }
    Ok(out)
}

/// The copy `[[cloth.<cast>.make]]` makes from the model's own faces.
fn made(sc: &mut Scene, m: &Member, spec: &Table) -> Result<Copy> {
    let name = spec["name"].as_str().unwrap_or("").to_owned();
    let at = format!("cloth.{}.make {}", m.name, name.repr());
    let (materials, collide) = (texts(spec.get("materials")), texts(spec.get("collide")));
    let record = sc[sc.armature_of(m.arm)?].bones.clone();
    let deform: Vec<&str> = record.iter().filter(|b| b.use_deform).map(|b| b.name.as_str()).collect();
    let column: HashMap<&str, usize> = deform.iter().enumerate().map(|(i, b)| (*b, i)).collect();
    let cloth = take(sc, m, &materials, &column)?;
    ensure!(!cloth.triangles.is_empty(), "{at}: the model has no faces of {}", materials.iter().collect::<Vec<_>>().repr());
    let body = take(sc, m, &collide, &column)?;
    ensure!(!body.triangles.is_empty(), "{at}: collide: the model has no faces of {}", collide.iter().collect::<Vec<_>>().repr());
    let names = SKELETON.iter().flat_map(|(s, sided)| {
        let sides: Vec<String> = if *sided { Side::BOTH.map(|side| side.of(s)).to_vec() } else { vec![(*s).to_owned()] };
        sides
    });
    let segments: Vec<_> = names.filter_map(|s| m.bones.get(&s)).filter_map(|b| record.iter().find(|r| r.name == b)).collect();
    let (a, b): (Vec<DVec3>, Vec<DVec3>) = segments.iter().map(|b| (DVec3::from(b.head_local), DVec3::from(b.tail_local))).unzip();
    let mut under: BTreeSet<&str> = Side::BOTH.iter().filter_map(|s| m.bones.get(&s.of("arm"))).collect();
    // parents come before their children or after: until none is added
    loop {
        let more: Vec<&str> = record
            .iter()
            .filter(|b| b.parent.as_deref().is_some_and(|p| under.contains(p)) && !under.contains(b.name.as_str()))
            .map(|b| b.name.as_str())
            .collect();
        if more.is_empty() {
            break;
        }
        under.extend(more);
    }
    let arm: Vec<bool> = deform.iter().map(|b| under.contains(b)).collect();
    let number = |t: Option<&Value>, key: &str, other: f64| t.and_then(|t| t.get(key)).and_then(Value::as_f64).unwrap_or(other);
    let own = Value::Object(spec.clone());
    let base = Making::default();
    let pin = match spec.get("pin") {
        Some(p) => {
            let above = p.get("above").and_then(Value::as_f64).ok_or_else(|| anyhow!("{at}: pin needs `above` (rest height, m)"))?;
            Some(Pin { above, fade: number(Some(p), "fade", 0.06) })
        }
        None => None,
    };
    let sleeves = spec.get("sleeves").map(|s| Sleeves {
        hold: number(Some(s), "hold", Sleeves::default().hold),
        collides: s.get("collides").and_then(Value::as_bool).unwrap_or(false),
    });
    let making = Making {
        pin,
        sleeves,
        inset: number(Some(&own), "inset", base.inset),
        reach: number(Some(&own), "reach", base.reach),
        thick: number(Some(&own), "thick", base.thick),
        ..base
    };
    let k = deform.len();
    let mut c = make(&cloth.skin(k), &a, &b, &arm, &body.skin(k), &making)?;
    let points: Vec<DVec3> = c.sim.iter().map(|p| wide(*p)).collect();
    let opened = match spec.get("open") {
        Some(o) => {
            let deg = o.as_f64().or_else(|| o.get("deg")?.as_f64()).ok_or_else(|| anyhow!("{at}: open is degrees, or {{deg, below, fade}}"))?;
            let free: Vec<f64> = c.pins.iter().zip(&c.holds).map(|(p, h)| if *h == 0.0 { 1.0 - f64::from(*p) } else { 0.0 }).collect();
            let how = Open { below: o.get("below").and_then(Value::as_f64), fade: number(Some(o), "fade", 0.06), ..Open::new(deg) };
            Some(open_front(&points, &c.sim_faces, &free, &how))
        }
        None => None,
    };
    // two fronts that touch buttoned are not sewn where the open garment parts them
    if let Some(open) = &opened {
        let apart = |p: &[DVec3], [a, b]: [u32; 2]| p[a as usize].distance(p[b as usize]);
        c.seams.retain(|s| apart(open, *s) - apart(&points, *s) < 0.005);
    }
    let each = |w: &[f32]| w.iter().map(|x| f64::from(*x)).collect();
    Ok(Copy {
        name,
        materials,
        bones: deform.iter().map(|b| (*b).to_owned()).collect(),
        settings: Settings::default(),
        points,
        faces: Faces { k: 3, corners: c.sim_faces.concat() },
        pins: c.pins,
        holds: c.holds,
        collides: c.collides,
        seams: c.seams,
        weights: each(&c.sim_weights),
        body: c.collide.iter().map(|p| wide(*p)).collect(),
        skin: c.collide_faces,
        body_weights: each(&c.collide_weights),
        opened,
        made: Some(spec.clone()),
    })
}

/// The copies of a member her table and her rig ask for.
pub fn copies(ctx: &mut Ctx, m: &Member, want: &[String]) -> Result<Vec<Copy>> {
    let spec = ctx.section("cloth", &m.name).cloned().unwrap_or_default();
    let list = |v: Option<&Value>| v.and_then(Value::as_array).cloned().unwrap_or_default();
    let declared = list(m.rig.as_ref().and_then(|r| r.get("cloth")));
    let mut makes: Vec<Table> = Vec::new();
    for e in list(spec.get("make")) {
        let e = e.as_object().cloned().unwrap_or_default();
        let name = e.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
        if name.is_empty() || texts(e.get("materials")).is_empty() || texts(e.get("collide")).is_empty() {
            bail!("cloth.{}.make: each copy needs a name, its materials and the materials it collides with", m.name);
        }
        if makes.iter().any(|o| o["name"] == name) {
            bail!("cloth.{}.make: two copies are named {}", m.name, name.repr());
        }
        if declared.iter().any(|d| d["name"] == name) {
            bail!("cloth.{}.make: {} is a cloth copy its rig.json has already: give it another name", m.name, name.repr());
        }
        makes.push(e);
    }
    let bones: BTreeSet<String> = ctx.sc[ctx.sc.armature_of(m.arm)?].bones.iter().map(|b| b.name.clone()).collect();
    let mut out = Vec::new();
    for name in want {
        let mut copy = match makes.iter().find(|e| e["name"] == *name) {
            Some(e) => made(&mut ctx.sc, m, e)?,
            None => load(m, declared.iter().find(|d| d["name"] == *name).unwrap_or(&Value::Null))?,
        };
        let lacks: Vec<&String> = copy.bones.iter().filter(|b| !bones.contains(*b)).collect();
        if !lacks.is_empty() {
            bail!("cloth.{}: the cloth copy {} is weighted to bones the armature lacks: {}", m.name, name.repr(), lacks.repr());
        }
        set(&mut copy.settings, &spec);
        out.push(copy);
    }
    Ok(out)
}

/// Where the armature carries a copy and its body on every frame of the build.
pub fn carried(ctx: &mut Ctx, m: &Member, c: &Copy) -> Result<Carried> {
    let mut req = Request::new();
    req.world(m.arm).bones(m.arm, &c.bones, true, false, false);
    let got = ctx.sc.sample(&req, &ctx.frames(), Then::Back)?;
    let (posed, world) = (got.bones(m.arm)?, got.matrix_world(m.arm)?);
    let record = &ctx.sc[ctx.sc.armature_of(m.arm)?].bones;
    let mut bones = Vec::with_capacity(c.bones.len());
    for b in &c.bones {
        let rest = record.iter().find(|r| r.name == *b).ok_or_else(|| anyhow!("no bone {}", b.repr()))?;
        bones.push((posed.index(b)?, DMat4::from_cols_array(&rest.matrix_local).transpose().inverse()));
    }
    let k = bones.len();
    let settle = ctx.settle.max(1) as f64;
    let turns: Vec<(DMat4, Vec<DMat4>)> = (0..got.frames.len())
        .into_par_iter()
        .map(|f| (of(&world[f]), bones.iter().map(|(i, back)| of(&posed.frame(f)[*i]) * *back).collect()))
        .collect();
    let carry = |points: &[DVec3], opened: Option<&[DVec3]>, weights: &[f64]| {
        let one = |(f, (world, turns)): (usize, &(DMat4, Vec<DMat4>))| {
            let t = (f as f64 / settle).clamp(0.0, 1.0);
            let eased = t * t * (3.0 - 2.0 * t);
            let out: Vec<DVec3> = points
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let p = opened.map_or(*p, |o| p.lerp(o[i], eased));
                    let (mut at, mut all) = (DVec3::ZERO, 0.0);
                    for (w, t) in weights[i * k..][..k].iter().zip(turns).filter(|(w, _)| **w > 0.0) {
                        at += t.transform_point3(p) * *w;
                        all += w;
                    }
                    world.transform_point3(if all > 0.0 { at / all } else { p })
                })
                .collect();
            out
        };
        let frames: Vec<Vec<DVec3>> = turns.par_iter().enumerate().map(one).collect();
        Frames { n: points.len(), at: frames.concat() }
    };
    Ok(Carried { goal: carry(&c.points, c.opened.as_deref(), &c.weights), body: carry(&c.body, None, &c.body_weights) })
}

/// A copy as the solver takes it.
pub fn cloth<'a>(c: &'a Copy, on: &'a Carried, fps: f64) -> Cloth<'a> {
    Cloth {
        faces: &c.faces,
        pins: &c.pins,
        holds: &c.holds,
        collides: &c.collides,
        seams: &c.seams,
        goal: &on.goal,
        body: &on.body,
        skin: &c.skin,
        fps,
    }
}

fn key(c: &Cloth, s: &Settings) -> String {
    let code = mk_base::code!("cloth/solve.rs");
    let numbers = [s.quality, s.mass, s.tension, s.shear, s.bending, s.air, s.distance, s.hold, s.grip, c.fps, c.faces.k as f64];
    let flat = |f: &Frames| f.at.iter().map(DVec3::to_array).collect::<Vec<_>>();
    Key::new("cloth", code)
        .pod(&numbers)
        .pod(&c.faces.corners)
        .pod(c.pins)
        .pod(c.holds)
        .pod(c.collides)
        .pod(c.seams)
        .pod(c.skin)
        .pod(&flat(c.goal))
        .pod(&flat(c.body))
        .finish()
}

/// A PC2 point cache written frame by frame.
struct Played {
    path: PathBuf,
    to: BufWriter<std::fs::File>,
    frames: i32,
}

impl Played {
    fn new(path: PathBuf, points: usize) -> Result<Played> {
        let file = std::fs::File::create(straps::beside(&path)).with_context(|| path.display().to_string())?;
        let mut to = BufWriter::with_capacity(1 << 20, file);
        to.write_all(b"POINTCACHE2\0")?;
        to.write_all(&1i32.to_le_bytes())?;
        to.write_all(&(points as i32).to_le_bytes())?;
        to.write_all(&[0.0f32, 1.0].map(f32::to_le_bytes).concat())?;
        to.write_all(&0i32.to_le_bytes())?;
        Ok(Played { path, to, frames: 0 })
    }

    fn add(&mut self, points: &[[f32; 3]]) -> Result<()> {
        self.frames += 1;
        Ok(self.to.write_all(bytemuck::cast_slice(points))?)
    }

    fn done(mut self) -> Result<PathBuf> {
        self.to.seek(SeekFrom::Start(28))?;
        self.to.write_all(&self.frames.to_le_bytes())?;
        self.to.flush()?;
        std::fs::rename(straps::beside(&self.path), &self.path).with_context(|| self.path.display().to_string())?;
        Ok(self.path)
    }
}

/// Which of a mesh's faces are the garment's, and how they move.
enum Way {
    /// With the cloth under them.
    Follow,
    /// Each loose piece whole, on the triangle nearest to it.
    Ride,
}

/// Moves faces of `ob` to a mesh of their own that plays their points: its name, how many points, how many loose pieces.
#[allow(clippy::too_many_arguments)]
fn split(
    ctx: &mut Ctx,
    m: &Member,
    ob: ObjectId,
    keep: &[bool],
    name: &str,
    file: PathBuf,
    way: &Way,
    rest: &Rest,
    on: &Carried,
    x: &Frames,
) -> Result<(ObjectId, usize, usize)> {
    let whole = ctx.sc.geometry(ob)?;
    let (mut mesh, verts) = garment::part(&whole, keep, false);
    // its one material alone: what is drawn frame by frame has one
    mesh.materials = mesh.material_index.first().and_then(|&i| mesh.materials.get(i as usize).cloned()).into_iter().collect();
    mesh.material_index.fill(0);
    let into = to_arm(&mut ctx.sc, m, ob)?;
    let points: Vec<DVec3> = mesh.positions.iter().map(|p| into.transform_point3(wide(*p))).collect();
    let bound = match way {
        Way::Follow => rest.bind(&points, &mesh.edges)?,
        Way::Ride => Vec::new(),
    };
    let mut pieces: Vec<(Vec<usize>, [u32; 3])> = Vec::new();
    if let Way::Ride = way {
        let (number, count) = garment::loose(&mesh, &vec![true; mesh.material_index.len()]);
        let mut held = vec![BTreeSet::new(); count];
        for (f, &p) in number.iter().enumerate() {
            let corners = mesh.face_offsets[f] as usize..mesh.face_offsets[f + 1] as usize;
            held[p as usize].extend(mesh.corner_verts[corners].iter().map(|v| *v as usize));
        }
        for held in held {
            let held: Vec<usize> = held.into_iter().collect();
            let on = rest.ride(&held.iter().map(|&v| points[v]).collect::<Vec<_>>())?;
            pieces.push((held, on));
        }
    }
    let mut played = Played::new(file, verts.len())?;
    let frames = ctx.frames();
    for start in (0..frames.len()).step_by(CHUNK) {
        let span = start..(start + CHUNK).min(frames.len());
        let mut req = Request::new();
        req.world(ob);
        if let Way::Follow = way {
            req.mesh(ob);
        }
        let got = ctx.sc.sample(&req, &frames[span.clone()], Then::Back)?;
        let world: Vec<DMat4> = got.matrix_world(ob)?.iter().map(of).collect();
        let mut at: Vec<Vec<DVec3>> = match way {
            Way::Follow => {
                let all = got.mesh(ob)?;
                all.par_iter().zip(&world).map(|(p, w)| verts.iter().map(|&v| w.transform_point3(wide(p[v as usize]))).collect()).collect()
            }
            Way::Ride => {
                let one = |f: usize| {
                    let mut out = vec![DVec3::ZERO; points.len()];
                    let mut some = Vec::new();
                    for (held, on) in &pieces {
                        some.clear();
                        rest.ridden(&held.iter().map(|&v| points[v]).collect::<Vec<_>>(), *on, x.frame(f), &mut some);
                        held.iter().zip(&some).for_each(|(&v, p)| out[v] = *p);
                    }
                    out
                };
                span.clone().into_par_iter().map(one).collect()
            }
        };
        if let Way::Follow = way {
            garment::follow(&bound, &rest.triangles, &on.goal, x, span, &mut at);
        }
        for (points, w) in at.iter().zip(&world) {
            let back = w.inverse();
            let own: Vec<[f32; 3]> = points.iter().map(|p| back.transform_point3(*p).as_vec3().to_array()).collect();
            played.add(&own)?;
        }
    }
    let file = played.done()?.display().to_string();

    let sc = &mut ctx.sc;
    let materials: Vec<_> = mesh.materials.iter().map(|m| m.as_deref().and_then(|m| sc.find(m))).collect();
    let count = mesh.positions.len();
    let new = sc.make_mesh(name, mesh, &materials, [0.0; 3], [0.0; 3], None, None)?;
    // it stands where the whole stands, shown when that is
    let was = sc[ob].clone();
    let data = sc[new].data.clone();
    let slots = sc[new].material_slots.clone();
    let record = sc.edit(new);
    *record = was;
    record.name = name.to_owned();
    record.data = data;
    record.material_slots = slots;
    record.modifiers.clear();
    let action = sc.action_of(ob);
    if action.is_some() {
        sc.set_action(new, action)?;
    }
    let start = ctx.start as f64;
    ctx.sc.add_modifier(new, "frames", "MESH_CACHE", |m| {
        m.props.0.set("cache_format", "PC2");
        m.props.0.set("filepath", file.as_str());
        m.props.0.set("frame_start", start);
        m.file = Some(file.clone());
    })?;
    let left: Vec<bool> = keep.iter().map(|k| !k).collect();
    if left.contains(&true) {
        let of = ctx.sc.mesh_of(ob)?;
        ctx.sc.set_geometry(of, garment::part(&whole, &left, true).0);
    } else {
        // nothing of it is left
        ctx.sc.remove_object(ob)?;
        if let Some(m) = ctx.cast.get_mut(&m.name) {
            m.meshes.iter_mut().filter(|o| **o == ob).for_each(|o| *o = new);
        }
    }
    Ok((new, count, pieces.len()))
}

/// The faces of a made copy's trims: the loose pieces of the materials `trims` that come within `gap` m of the garment.
fn trims(sc: &mut Scene, m: &Member, ob: ObjectId, materials: &BTreeSet<String>, near: &KDTree, gap: f64) -> Result<Vec<bool>> {
    let d = sc.geometry(ob)?;
    let mut keep = picked(&d, materials);
    let (number, count) = garment::loose(&d, &keep);
    let into = to_arm(sc, m, ob)?;
    let mut close = vec![f64::INFINITY; count];
    for (f, &p) in number.iter().enumerate().filter(|(f, _)| keep[*f]) {
        let corners = &d.corner_verts[d.face_offsets[f] as usize..d.face_offsets[f + 1] as usize];
        let middle = corners.iter().map(|&v| wide(d.positions[v as usize])).sum::<DVec3>() / corners.len() as f64;
        let found = near.find(Vector3::from(into.transform_point3(middle))).map_or(f64::INFINITY, |h| f64::from(h.distance));
        close[p as usize] = close[p as usize].min(found);
    }
    keep.iter_mut().zip(&number).filter(|(k, _)| **k).for_each(|(k, p)| *k = close[*p as usize] <= gap);
    Ok(keep)
}

/// Refuses what has not been proven on a real garment: a copy made from the model's own faces, its `trims`, its `open` front.
fn refuse(ctx: &Ctx) -> Result<()> {
    for name in ctx.cast.names() {
        let Some(spec) = ctx.section("cloth", name) else { continue };
        if spec.get("enabled").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        if let Some(e) = spec.get("make").and_then(Value::as_array).and_then(|m| m.first()) {
            let with: Vec<&str> = ["trims", "open"].into_iter().filter(|k| e.get(k).is_some()).collect();
            let with = if with.is_empty() { String::new() } else { format!(" (with {})", with.join(" and ")) };
            bail!("[[cloth.{name}.make]]{with} is not ready: no garment made this way has been proven yet, only a cloth copy the model's rig.json declares.");
        }
    }
    Ok(())
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    ctx.check_tables("cloth")?;
    refuse(ctx)?;
    run_any(ctx)
}

/// The stage without its refusals: how what it refuses is proven.
#[doc(hidden)]
pub fn run_any(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    let mut all: Vec<(Member, Copy, Carried, bool)> = Vec::new();
    for name in &names {
        let m = ctx.cast.get(name).expect("a name of the cast").clone();
        let want = simulated(ctx, &m)?;
        let spec = ctx.section("cloth", name);
        let flag = |key: &str| spec.and_then(|s| s.get(key)).and_then(Value::as_bool).unwrap_or(true);
        let (on, keep) = (spec.is_some() && flag("enabled"), flag("cache"));
        if want.is_empty() {
            if on {
                ctx.warn(format_args!(
                    "cloth.{name}: the model has no cloth copy (rig.json `cloth`) and the table makes none, so nothing is simulated"
                ));
            }
            continue;
        }
        for c in copies(ctx, &m, &want)? {
            let on = carried(ctx, &m, &c)?;
            all.push((m.clone(), c, on, keep));
        }
    }
    if all.is_empty() {
        return Ok(out);
    }
    let fps = ctx.fps;
    let mut jobs: Vec<Job> = all
        .par_iter()
        .map(|(m, c, on, _)| Job { tag: format!("{}-{}", m.name, c.name), key: key(&cloth(c, on, fps), &c.settings) })
        .collect();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_nanos());
    jobs.iter_mut().zip(&all).filter(|(_, a)| !a.3).for_each(|(j, _)| j.key = format!("{}-{stamp:x}", j.key));
    let from = (ctx.frame0.min(ctx.end - 2) - ctx.start).max(0) as usize;
    let first = ctx.start;
    let kept = ctx.solve_all("cloth", &jobs, |todo, keep| {
        let solved: Vec<Result<Solved>> = todo
            .par_iter()
            .map(|&i| {
                let (_, c, on, _) = &all[i];
                let input = cloth(c, on, fps);
                let t = std::time::Instant::now();
                let x = simulate(&input, &c.settings);
                let seconds = t.elapsed().as_secs_f64();
                if x.at.iter().any(|p| !p.is_finite()) {
                    bail!("{}: the cloth came apart (no number)", jobs[i].tag);
                }
                let mut report = checks(&x, &input, from, first)?;
                report["seconds"] = mk_base::np::py_round(seconds, 2).into();
                let points: Vec<f32> = x.at.iter().flat_map(|p| p.as_vec3().to_array()).collect();
                let array = Array { shape: vec![x.len(), x.n, 3], data: Column::F32(points) };
                Ok(Solved { arrays: [("x".to_owned(), array)].into(), report })
            })
            .collect();
        for (&i, s) in todo.iter().zip(solved) {
            keep.give(i, s?)?;
        }
        Ok(())
    })?;

    let side = match &ctx.out {
        Some(out) => ctx.path(out).with_extension("cloth"),
        None => ctx.cache.path("cloth", "", "").parent().map(Path::to_owned).unwrap_or_default(),
    };
    std::fs::create_dir_all(&side).with_context(|| side.display().to_string())?;
    for ((m, c, on, _), k) in all.iter().zip(&kept) {
        // (read again: a piece before may have left her fewer meshes)
        let m = ctx.cast.get(&m.name).cloned().unwrap_or_else(|| m.clone());
        let x = Frames { n: c.points.len(), at: k.solved.array("x")?.f64()?.as_chunks::<3>().0.iter().map(|p| DVec3::from(*p)).collect() };
        ensure!(x.at.len() == on.goal.at.len(), "cloth.{}: the simulation of {} holds other frames", m.name, c.name.repr());
        let rest = Rest::new(c.points.clone(), &c.faces, &c.pins);
        let base = format!("{}_{}", ctx.sc.name(m.root), c.name);
        let numbered = |stem: &str, i: usize| if i == 0 { stem.to_owned() } else { format!("{stem}.{i:03}") };
        let near = c.made.as_ref().filter(|s| s.contains_key("trims")).map(|s| -> Result<_> {
            let garment = take(&mut ctx.sc, &m, &c.materials, &HashMap::new())?;
            let tree = KDTree::of_points(&garment.points.iter().map(|p| Vector3::from(*p)).collect::<Vec<_>>());
            Ok((texts(s.get("trims")), tree, s.get("gap").and_then(Value::as_f64).unwrap_or(0.01)))
        });
        let near = near.transpose()?;
        let (mut follows, mut riders) = (Table::new(), 0);
        for &ob in &m.meshes {
            let d = ctx.sc.geometry(ob)?;
            for _ in 0..by_material(&d, &picked(&d, &c.materials)).len() {
                // (the first left: those before it are out of the mesh)
                let d = ctx.sc.geometry(ob)?;
                let keep = by_material(&d, &picked(&d, &c.materials)).swap_remove(0);
                let name = numbered(&base, follows.len());
                let file = side.join(format!("{}.{}.pc2", m.name, numbered(&c.name, follows.len())));
                let (_, n, _) = split(ctx, &m, ob, &keep, &name, file, &Way::Follow, &rest, on, &x)?;
                follows.insert(name, n.into());
            }
        }
        if follows.is_empty() {
            bail!("cloth.{}: the model has no faces of {} for {} to follow", m.name, c.materials.iter().collect::<Vec<_>>().repr(), c.name.repr());
        }
        if let Some((materials, tree, gap)) = near {
            let mut made = 0;
            let meshes = ctx.cast.get(&m.name).map(|m| m.meshes.clone()).unwrap_or_default();
            for ob in meshes {
                let all = trims(&mut ctx.sc, &m, ob, &materials, &tree, gap)?;
                for _ in 0..by_material(&*ctx.sc.geometry(ob)?, &all).len() {
                    let all = trims(&mut ctx.sc, &m, ob, &materials, &tree, gap)?;
                    let keep = by_material(&*ctx.sc.geometry(ob)?, &all).swap_remove(0);
                    let name = numbered(&format!("{base}_trims"), made);
                    let file = side.join(format!("{}.{}.pc2", m.name, numbered(&format!("{}_trims", c.name), made)));
                    riders += split(ctx, &m, ob, &keep, &name, file, &Way::Ride, &rest, on, &x)?.2;
                    made += 1;
                }
            }
        }
        let mut said = k.solved.report.clone();
        let s = &c.settings;
        said["cached"] = k.hit.into();
        said["key"] = k.key.as_str().into();
        said["verts"] = c.points.len().into();
        said["faces"] = c.faces.iter().count().into();
        said["collide_faces"] = c.skin.len().into();
        said["frames"] = json!([ctx.start, ctx.end]);
        said["settings"] = json!({"quality": s.quality, "mass": s.mass, "tension": s.tension, "shear": s.shear, "bending": s.bending,
            "air": s.air, "distance": s.distance, "hold": s.hold, "grip": s.grip});
        said["follows"] = follows.into();
        said["laps"] = rest.laps.into();
        let shown = |p: DVec3| p.to_array().map(|x| mk_base::np::py_round(x, 3));
        if let Some(i) = said["pen_vertex"].as_u64() {
            said["pen_at"] = json!(shown(c.points[i as usize]));
        }
        if let Some([a, b]) = said["stretch_edge"].as_array().and_then(|e| Some([e.first()?.as_u64()?, e.get(1)?.as_u64()?])) {
            said["stretch_at"] = json!(shown((c.points[a as usize] + c.points[b as usize]) / 2.0));
        }
        if c.made.is_some() {
            let pinned = c.pins.iter().filter(|p| **p >= 0.5).count();
            said["made"] = json!({"trims": riders, "pinned": pinned, "sleeves": c.holds.iter().filter(|h| **h > 0.0).count()});
        }
        let how = if k.hit { "cached".to_owned() } else { format!("simulated in {} s", said["seconds"]) };
        ctx.log(format_args!(
            "cloth {} {} {how} pen {} mm (frame {}), lag {} mm, jerk {} mm (pinned {}), stretch {} %",
            m.name, c.name, said["pen_mm"], said["pen_frame"], said["lag_mm"], said["jerk_mm"], said["jerk_pinned_mm"], said["stretch_pct"]
        ));
        let of = out.entry(m.name.clone()).or_insert_with(|| json!({}));
        of[c.name.as_str()] = said;
    }
    Ok(out)
}

/// The names of the cloth copies simulated for a member: none without her table (an empty one switches it on) or with
/// `enabled = false`; else its `pieces`, by default every copy her rig declares or the table makes.
pub fn simulated(ctx: &Ctx, m: &Member) -> Result<Vec<String>> {
    let Some(spec) = ctx.section("cloth", &m.name) else { return Ok(Vec::new()) };
    if spec.get("enabled").and_then(Value::as_bool) == Some(false) {
        return Ok(Vec::new());
    }
    let names = |v: Option<&Value>| -> Vec<String> {
        let entries = v.and_then(Value::as_array).into_iter().flatten();
        entries.filter_map(|e| e["name"].as_str()).map(str::to_owned).collect()
    };
    let mut have = names(m.rig.as_ref().map(|r| &r["cloth"]));
    for made in names(spec.get("make")) {
        if !have.contains(&made) {
            have.push(made);
        }
    }
    let want = match spec.get("pieces").and_then(Value::as_array).filter(|p| !p.is_empty()) {
        Some(p) => p.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
        None => have.clone(),
    };
    let unknown: Vec<&String> = want.iter().filter(|p| !have.contains(p)).collect();
    if !unknown.is_empty() {
        let has = if have.is_empty() { "none".to_owned() } else { have.repr() };
        bail!("cloth.{}: no cloth copy {} in its rig.json or its table's make (it has {has})", m.name, unknown.repr());
    }
    Ok(want)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_signed_as_sha1_signs_it() {
        assert_eq!(sha1(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(sha1(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(sha1(&[b'a'; 64]), "0098ba824b5c16427bd7a1122a5a442a25ec644d");
    }
}
