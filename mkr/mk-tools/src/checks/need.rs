//! What the checks of a run read of the scene, asked together ([`Need`]) and read in one `Scene::sample` over the union of
//! their frames ([`Data`]).

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec3};
use mk_base::project::Project;
use mk_base::pyjson::Repr;
use mk_base::xf::Matrix4;
use mk_base::families;
use mk_ctx::colliders::{Resolver, find_armature};
use mk_ctx::rig::{BoneMap, model_meshes, pmx_name, resolve_bone};
use mk_scene::{Collection, Object, ObjectId, Request, Scene, Then, Val};
use mkr_solve::geom::{Item, Shape, Shapes, Source};
use rayon::prelude::*;
use serde_json::Value;

use super::space::{self, CameraRows, Space, active_cameras, camera_rows};
use crate::common::matches;

/// A read that failed, kept for the checks that asked for it.
type Kept<T> = std::result::Result<T, String>;

fn kept<T>(r: Result<T>) -> Kept<T> {
    r.map_err(|e| format!("{e:#}"))
}

fn given<T>(r: &Kept<T>) -> Result<&T> {
    r.as_ref().map_err(|e| anyhow!("{e}"))
}

fn add<T: PartialEq>(list: &mut Vec<T>, v: T) -> usize {
    list.iter().position(|x| *x == v).unwrap_or_else(|| {
        list.push(v);
        list.len() - 1
    })
}

/// A mesh request: what a render shows under the roots `props` and the named `objects`, but `exclude`, at `frame`.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshAsk {
    pub objects: Vec<String>,
    pub props: Vec<String>,
    pub exclude: Vec<String>,
    pub frame: Option<i64>,
}

/// A region of a character's skin: its bones and what is under them, short of its `stop` bones. A name after `?` may be
/// missing.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub name: String,
    pub bones: Vec<String>,
    pub stop: Vec<String>,
}

/// Everything a run of checks reads.
#[derive(Default)]
pub struct Need {
    bones: Vec<(String, Vec<String>)>,
    families: Vec<(String, Vec<String>)>,
    objects: Vec<String>,
    boxed: Vec<String>,
    exprs: Vec<String>,
    colliders: Vec<(Value, String)>,
    meshes: Vec<MeshAsk>,
    skins: Vec<(String, Vec<Region>, Vec<[i64; 2]>)>,
    uses: Vec<String>,
    customs: Vec<(String, String)>,
    strings: Vec<String>,
    pub camera: bool,
}

fn under<'a>(list: &'a mut Vec<(String, Vec<String>)>, key: &str) -> &'a mut Vec<String> {
    let i = list.iter().position(|e| e.0 == key).unwrap_or_else(|| {
        list.push((key.to_owned(), Vec::new()));
        list.len() - 1
    });
    &mut list[i].1
}

impl Need {
    /// Bones of an armature ("" the scene's only one): the scene's, semantic or PMX names; one after `?` may be missing.
    pub fn bones<S: AsRef<str>>(&mut self, arm: &str, names: impl IntoIterator<Item = S>) {
        let list = under(&mut self.bones, arm);
        for n in names {
            add(list, n.as_ref().to_owned());
        }
    }

    /// Every bone of an armature whose name says one of these families.
    pub fn families(&mut self, arm: &str, names: &[String]) {
        self.bones::<&str>(arm, []);
        let list = under(&mut self.families, arm);
        for n in names {
            add(list, n.clone());
        }
    }

    pub fn object(&mut self, name: &str) {
        add(&mut self.objects, name.to_owned());
    }

    /// The boxes of every object the pattern matches.
    pub fn boxes(&mut self, pattern: &str) {
        add(&mut self.boxed, pattern.to_owned());
    }

    pub fn expr(&mut self, e: &str) -> usize {
        add(&mut self.exprs, e.to_owned())
    }

    /// Collider specs; one that names no armature rides on `arm`.
    pub fn colliders(&mut self, specs: &[Value], arm: &str) -> Vec<usize> {
        specs.iter().map(|s| add(&mut self.colliders, (s.clone(), arm.to_owned()))).collect()
    }

    pub fn mesh(&mut self, ask: MeshAsk) -> usize {
        add(&mut self.meshes, ask)
    }

    pub fn skin(&mut self, arm: &str, regions: Vec<Region>) -> usize {
        self.skin_in(arm, regions, vec![])
    }

    /// The same skin posed only on the frames in `spans` (none: on every frame).
    pub fn skin_in(&mut self, arm: &str, regions: Vec<Region>, spans: Vec<[i64; 2]>) -> usize {
        add(&mut self.skins, (arm.to_owned(), regions, spans))
    }

    /// A prop's card's `use`, as it was built.
    pub fn uses(&mut self, prop: &str) {
        add(&mut self.uses, prop.to_owned());
    }

    /// A custom property of an object, a value a frame.
    pub fn custom(&mut self, object: &str, key: &str) -> usize {
        add(&mut self.customs, (object.to_owned(), key.to_owned()))
    }

    /// How the strings of a prop's neck ring: `mk_amp` and `mk_u0` of each string's object.
    pub fn strings(&mut self, prop: &str) {
        self.uses(prop);
        add(&mut self.strings, prop.to_owned());
    }

    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
            && self.families.is_empty()
            && self.objects.is_empty()
            && self.boxed.is_empty()
            && self.exprs.is_empty()
            && self.colliders.is_empty()
            && self.meshes.is_empty()
            && self.skins.is_empty()
            && self.uses.is_empty()
            && self.customs.is_empty()
            && self.strings.is_empty()
            && !self.camera
    }

    pub fn has_meshes(&self) -> bool {
        !self.meshes.is_empty()
    }
}

/// An armature's bones over the frames.
pub struct Arm {
    /// The armature object.
    pub name: String,
    names: Vec<String>,
    /// The scene's name of each name asked for.
    resolved: HashMap<String, String>,
    /// Why a name asked for has none.
    missing: HashMap<String, String>,
    families: HashMap<String, Vec<String>>,
    length: Vec<f64>,
    children: Vec<Vec<String>>,
    /// Rest matrices in the armature's space.
    rest: Vec<DMat4>,
    /// World matrices, a row of bones a frame.
    world: Vec<DMat4>,
    /// The armature's own.
    pub place: Vec<DMat4>,
}

/// Bones of an armature as a check asked for them, on its frames.
pub struct Bones<'a> {
    arm: &'a Arm,
    cols: Vec<usize>,
    rows: &'a [usize],
}

impl<'a> Bones<'a> {
    pub fn len(&self) -> usize {
        self.cols.len()
    }
    /// Bone `j`'s world matrix on the check's frame `k`.
    pub fn at(&self, k: usize, j: usize) -> &'a DMat4 {
        &self.arm.world[self.rows[k] * self.arm.names.len() + self.cols[j]]
    }
    /// Its head in the world.
    pub fn head(&self, k: usize, j: usize) -> DVec3 {
        self.at(k, j).w_axis.truncate()
    }
    pub fn rest(&self, j: usize) -> &'a DMat4 {
        &self.arm.rest[self.cols[j]]
    }
    pub fn name(&self, j: usize) -> &'a str {
        &self.arm.names[self.cols[j]]
    }
    pub fn length(&self, j: usize) -> f64 {
        self.arm.length[self.cols[j]]
    }
    pub fn children(&self, j: usize) -> &'a [String] {
        &self.arm.children[self.cols[j]]
    }
    /// The armature's world matrix on frame `k`.
    pub fn place(&self, k: usize) -> &'a DMat4 {
        &self.arm.place[self.rows[k]]
    }
}

/// The evaluated geometry of a request, in the world.
#[derive(Default)]
pub struct MeshData {
    pub vertices: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Each triangle's object, into `names`.
    pub owner: Vec<u32>,
    pub names: Vec<String>,
    /// The objects tagged `mk_form_exempt`.
    pub exempt: Vec<String>,
    pub roots: Vec<(String, DMat4)>,
    pub frame: i64,
}

/// The skin of an armature's regions: every triangle with a vertex whose heaviest bone is one of a region's.
pub struct Skin {
    /// The vertices at rest, in the armature's space.
    pub rest: Vec<[f32; 3]>,
    /// Each frame's, one after the other.
    posed: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Each vertex's region into `regions`, -1 for one of a kept triangle outside them.
    pub region: Vec<i32>,
    /// Its heaviest bone into `bones`, -1 without one.
    pub bone: Vec<i32>,
    /// Its object into `objects`.
    pub object: Vec<u32>,
    pub regions: Vec<String>,
    pub bones: Vec<String>,
    pub objects: Vec<String>,
    /// The objects left out, and why.
    pub skipped: Vec<(String, String)>,
}

impl Skin {
    /// The vertices on a sampled row, in the armature's space; not numbers on a frame it was not asked for.
    pub fn posed(&self, row: usize) -> &[[f32; 3]] {
        &self.posed[row * self.rest.len()..][..self.rest.len()]
    }
}

/// What the cameras of the cut show.
struct Cut {
    names: Vec<Option<String>>,
    outputs: Vec<String>,
    /// Each output's own camera on each frame.
    of_output: Vec<Vec<Option<String>>>,
    cameras: HashMap<String, CameraRows>,
    size: [f64; 2],
}

/// The cut's camera on a check's frames.
pub struct Cameras<'a> {
    cut: &'a Cut,
    output: Option<usize>,
    rows: &'a [usize],
}

impl<'a> Cameras<'a> {
    pub fn name(&self, k: usize) -> Option<&'a str> {
        let r = self.rows[k];
        match self.output {
            Some(o) => self.cut.of_output[r][o].as_deref(),
            None => self.cut.names[r].as_deref(),
        }
    }
    /// The camera on frame `k`, and the row its numbers are in.
    pub fn at(&self, k: usize) -> Option<(&'a CameraRows, usize)> {
        Some((&self.cut.cameras[self.name(k)?], self.rows[k]))
    }
}

/// What a source of shapes is: where to read its frame.
pub enum Rider<'a> {
    Bone(Bones<'a>),
    Object(&'a [DMat4]),
    World,
}

/// Everything sampled.
pub struct Data {
    pub frames: Vec<i64>,
    arms: Vec<(String, Kept<Arm>)>,
    objects: HashMap<String, Kept<Vec<DMat4>>>,
    /// Objects of the patterns asked for, in name order a pattern, with their world boxes.
    boxes: Vec<(String, Vec<[DVec3; 2]>)>,
    exprs: Vec<Kept<Vec<Vec<f64>>>>,
    colliders: Vec<Kept<Vec<Item>>>,
    meshes: Vec<Kept<MeshData>>,
    skins: Vec<Kept<Skin>>,
    uses: HashMap<String, Value>,
    customs: Vec<Kept<Vec<Val>>>,
    strings: HashMap<String, [Vec<Vec<f64>>; 2]>,
    cut: Option<Cut>,
}

pub fn dmat(m: &[f64; 16]) -> DMat4 {
    DMat4::from_cols_array(m).transpose()
}

/// A matrix without its scale: the turn and the place.
pub fn unscaled(m: &DMat4) -> (DMat3, DVec3) {
    let col = |v: glam::DVec4| {
        let v = v.truncate();
        v / v.length().max(1e-12)
    };
    (DMat3::from_cols(col(m.x_axis), col(m.y_axis), col(m.z_axis)), m.w_axis.truncate())
}

/// How hard a string rings and where from (a share of it), on its object.
const RING: [&str; 2] = ["mk_amp", "mk_u0"];

const GEOMETRY: [&str; 5] = ["MESH", "CURVE", "SURFACE", "FONT", "META"];

impl Data {
    /// Reads all of `need` on `frames` (sorted, each once).
    pub fn read(sc: &mut Scene, need: &Need, frames: &[i64], proj: Option<&Project>) -> Result<Data> {
        let at: Vec<f64> = frames.iter().map(|&f| f as f64).collect();
        let mut names: Vec<(String, Vec<String>)> = need.bones.clone();
        let mut objects = need.objects.clone();
        let mut resolver = Resolver::new();
        let colliders: Vec<Kept<Vec<Item>>> = need.colliders.iter().map(|(s, arm)| kept(resolver.resolve(sc, s, arm))).collect();
        for it in colliders.iter().flatten().flatten() {
            let (kind, owner, name) = &it.source;
            match kind.as_str() {
                "bone" => drop(add(under(&mut names, owner), name.clone())),
                "object" => drop(add(&mut objects, name.clone())),
                _ => {}
            }
        }
        let meshes: Vec<Kept<MeshData>> = need.meshes.iter().map(|m| kept(render_mesh(sc, m))).collect();

        let mut req = Request::new();
        let mut arms: Vec<(String, Kept<(ObjectId, Arm)>)> = Vec::new();
        for (key, asked) in &names {
            let fams = need.families.iter().find(|f| f.0 == *key).map_or(&[][..], |f| &f.1);
            let got = kept(armature(sc, key, asked, fams));
            if let Ok((ob, a)) = &got {
                req.world(*ob);
                if !a.names.is_empty() {
                    req.bones(*ob, &a.names, true, false, false);
                }
            }
            arms.push((key.clone(), got));
        }
        let ids: Vec<(String, Kept<ObjectId>)> =
            objects.iter().map(|n| (n.clone(), sc.find::<Object>(n).ok_or_else(|| format!("no object {}", n.repr())))).collect();
        let mut boxed: Vec<(String, ObjectId)> = Vec::new();
        for p in &need.boxed {
            let mut hit: Vec<(String, ObjectId)> =
                sc.ids::<Object>().into_iter().map(|o| (sc[o].name.clone(), o)).filter(|(n, _)| matches(n, p)).collect();
            hit.sort_by(|a, b| a.0.cmp(&b.0));
            for h in hit {
                add(&mut boxed, h);
            }
        }
        for ob in ids.iter().filter_map(|(_, o)| o.as_ref().ok()).chain(boxed.iter().map(|b| &b.1)) {
            req.world(*ob);
        }
        let mut customs: Vec<Kept<(ObjectId, Val)>> = Vec::new();
        for (name, key) in &need.customs {
            let found = sc.find::<Object>(name).ok_or_else(|| format!("no object {}", name.repr()));
            let value = found.and_then(|o| {
                let v = sc[o].custom.0.get(key).cloned().ok_or_else(|| key.repr())?;
                Ok((o, v))
            });
            if let Ok((o, Val::Int(_) | Val::Num(_))) = &value {
                req.prop(*o, key);
            }
            customs.push(value);
        }
        let mut uses: HashMap<String, Value> = HashMap::new();
        for p in &need.uses {
            if let Some(Val::Str(s)) = sc.find::<Object>(p).and_then(|o| sc[o].custom.0.get("mk_use")) {
                uses.insert(p.clone(), serde_json::from_str(s)?);
            }
        }
        // A string's object (none: it is missing), lowest first, and whether it keeps each of the two numbers.
        let mut strung: Vec<(&String, Vec<Option<(ObjectId, [bool; 2])>>)> = Vec::new();
        for p in &need.strings {
            let necks = uses.get(p).and_then(|u| u["grip"].as_array()).into_iter().flatten().filter(|g| g["type"] == "neck");
            let of = |s: &Value| {
                let o = sc.find::<Object>(s["object"].as_str()?)?;
                Some((o, RING.map(|k| sc[o].custom.0.get(k).is_some_and(|v| matches!(v, Val::Int(_) | Val::Num(_))))))
            };
            let objects: Vec<_> = necks.flat_map(|g| g["strings"].as_array().into_iter().flatten()).map(of).collect();
            for (o, has) in objects.iter().flatten() {
                for (k, _) in RING.iter().zip(has).filter(|(_, h)| **h) {
                    req.prop(*o, k);
                }
            }
            strung.push((p, objects));
        }
        let mut cut = need.camera.then(|| cut_of(sc, &at, proj));
        let cams: Vec<ObjectId> = cut.as_ref().map_or(vec![], |c| c.1.clone());
        for &c in &cams {
            req.world(c);
        }
        let mut skins: Vec<Kept<(Skin, Vec<Part>, ObjectId)>> = need.skins.iter().map(|(a, r, _)| kept(skin(sc, a, r))).collect();
        for (_, parts, arm) in skins.iter().flatten() {
            req.world(*arm);
            for p in parts {
                req.world(p.ob);
            }
        }
        let mut space = if need.exprs.is_empty() { None } else { Some(Space::new(sc, &at, None, proj)?) };
        if let Some(s) = &mut space {
            for e in &need.exprs {
                s.want(sc, e);
            }
            s.ask(&mut req);
        }
        let got = sc.sample(&req, &at, Then::Back)?;
        if let Some(s) = &mut space {
            s.take(&got)?;
        }

        let wide = |m: &Matrix4| DMat4::from(*m);
        let mut read_arms = Vec::with_capacity(arms.len());
        for (key, a) in arms {
            read_arms.push((key, match a {
                Err(e) => Err(e),
                Ok((ob, mut a)) => {
                    let place = got.matrix_world(ob)?;
                    if !a.names.is_empty() {
                        let b = got.bones(ob)?;
                        let cols: Vec<usize> = a.names.iter().map(|n| b.index(n)).collect::<Result<_>>()?;
                        let n = b.names.len();
                        a.world = place.par_iter().enumerate()
                            .flat_map_iter(|(f, p)| {
                                let row = &b.matrix[f * n..][..n];
                                cols.iter().map(move |&c| DMat4::from(*p * row[c]))
                            })
                            .collect();
                    }
                    a.place = place.iter().map(wide).collect();
                    Ok(a)
                }
            }));
        }
        let mut read_objects = HashMap::with_capacity(ids.len());
        for (n, o) in ids {
            let rows = match o {
                Ok(o) => Ok(got.matrix_world(o)?.iter().map(wide).collect()),
                Err(e) => Err(e),
            };
            read_objects.insert(n, rows);
        }
        let geo: Vec<ObjectId> = boxed.iter().map(|b| b.1).filter(|&o| GEOMETRY.contains(&sc[o].kind.as_str())).collect();
        let mut local = space::boxes(sc, &geo, &at)?.into_iter();
        let mut boxes = Vec::with_capacity(boxed.len());
        for (n, o) in boxed {
            let world = got.matrix_world(o)?;
            let rows = if geo.contains(&o) {
                let b = local.next().expect("one an object");
                b.iter().zip(world).map(|(b, m)| world_box(b, &wide(m))).collect()
            } else {
                vec![[DVec3::ZERO; 2]; at.len()]
            };
            boxes.push((n, rows));
        }
        if let Some((c, ids)) = &mut cut {
            for &o in ids.iter() {
                let rows = camera_rows(sc, o, got.matrix_world(o)?.to_vec(), &at)?;
                c.cameras.insert(rows.name.clone(), rows);
            }
        }
        for (made, (_, _, spans)) in skins.iter_mut().zip(&need.skins) {
            let Ok((s, parts, arm)) = made else { continue };
            pose_skin(sc, s, parts, got.matrix_world(*arm)?, &at, spans, |o| Ok(got.matrix_world(o)?.to_vec()))?;
        }
        let mut exprs = Vec::with_capacity(need.exprs.len());
        if let Some(s) = &mut space {
            for e in &need.exprs {
                exprs.push(kept(s.values(sc, e).and_then(|v| {
                    v.iter().map(|v| {
                        let mut out = Vec::new();
                        space::numbers(v, &mut out)?;
                        Ok(out)
                    }).collect()
                })));
            }
        }
        let customs = customs.into_iter().zip(&need.customs).map(|(c, (_, key))| {
            c.map(|(o, v)| match (&v, got.prop(o, key)) {
                (Val::Int(_) | Val::Num(_), Ok(x)) => x.iter().map(|&x| Val::Num(x)).collect(),
                _ => vec![v; at.len()],
            })
        }).collect();
        let mut strings = HashMap::new();
        for (p, objects) in strung {
            let read = |i: usize| -> Result<Vec<Vec<f64>>> {
                objects.iter().map(|o| match o {
                    None => Ok(vec![-1.0; at.len()]),
                    Some((o, has)) if has[i] => Ok(got.prop(*o, RING[i])?.to_vec()),
                    Some(_) => Ok(vec![0.0; at.len()]),
                }).collect()
            };
            strings.insert(p.clone(), [read(0)?, read(1)?]);
        }
        Ok(Data {
            frames: frames.to_vec(),
            arms: read_arms,
            objects: read_objects,
            boxes,
            exprs,
            colliders,
            meshes,
            skins: skins.into_iter().map(|s| s.map(|s| s.0)).collect(),
            uses,
            customs,
            strings,
            cut: cut.map(|c| c.0),
        })
    }

    /// The rows of a check's frames.
    pub fn rows(&self, frames: &[i64]) -> Vec<usize> {
        frames.iter().map(|f| self.frames.binary_search(f).expect("every frame of a check is sampled")).collect()
    }

    pub fn arm(&self, arm: &str) -> Result<&Arm> {
        let a = self.arms.iter().find(|a| a.0 == arm).ok_or_else(|| anyhow!("armature {} was not sampled", arm.repr()))?;
        given(&a.1)
    }

    /// The bones of the names, those after `?` that the model lacks left out.
    pub fn bones<'a, S: AsRef<str>>(&'a self, arm: &str, names: &[S], rows: &'a [usize]) -> Result<Bones<'a>> {
        let a = self.arm(arm)?;
        let mut cols = Vec::with_capacity(names.len());
        for n in names {
            let n = n.as_ref();
            let bare = n.strip_prefix('?').unwrap_or(n);
            let found = a.resolved.get(bare).map(String::as_str).or(a.names.iter().any(|x| x == bare).then_some(bare));
            match found {
                Some(b) => cols.push(a.names.iter().position(|x| x == b).expect("every bone found was sampled")),
                None if n.starts_with('?') => {}
                None => bail!("{}", a.missing.get(bare).cloned().unwrap_or_else(|| format!("bone {} was not sampled on {}", bare.repr(), a.name))),
            }
        }
        Ok(Bones { arm: a, cols, rows })
    }

    pub fn has(&self, arm: &str, name: &str) -> Result<bool> {
        let a = self.arm(arm)?;
        let bare = name.strip_prefix('?').unwrap_or(name);
        Ok(a.resolved.contains_key(bare) || a.names.iter().any(|x| x == bare))
    }

    pub fn family(&self, arm: &str, families: &[String]) -> Result<Vec<String>> {
        let a = self.arm(arm)?;
        Ok(families.iter().filter_map(|f| a.families.get(f)).flatten().cloned().collect())
    }

    /// An object's world matrix on every sampled frame.
    pub fn object(&self, name: &str) -> Result<&[DMat4]> {
        let o = self.objects.get(name).ok_or_else(|| anyhow!("object {} was not sampled", name.repr()))?;
        Ok(given(o)?)
    }

    /// The boxes in the world (zero where an object has no geometry) of the objects a pattern asked for.
    pub fn boxes(&self) -> &[(String, Vec<[DVec3; 2]>)] {
        &self.boxes
    }

    /// An expression's numbers on each sampled frame.
    pub fn expr(&self, i: usize) -> Result<&[Vec<f64>]> {
        Ok(given(&self.exprs[i])?)
    }

    pub fn colliders(&self, idx: &[usize]) -> Result<Vec<&Item>> {
        let mut out = Vec::new();
        for &i in idx {
            out.extend(given(&self.colliders[i])?);
        }
        Ok(out)
    }

    pub fn mesh(&self, i: usize) -> Result<&MeshData> {
        given(&self.meshes[i])
    }

    pub fn skin(&self, i: usize) -> Result<&Skin> {
        given(&self.skins[i])
    }

    pub fn uses(&self, prop: &str) -> Result<&Value> {
        self.uses.get(prop).ok_or_else(|| {
            anyhow!("prop {}: no use points in the sample (rebuild the scene: they are stored when it is saved)", prop.repr())
        })
    }

    pub fn custom(&self, i: usize) -> Result<&[Val]> {
        Ok(given(&self.customs[i])?)
    }

    /// How hard each string of a prop's neck rings on every sampled frame (-1: its object is missing) and from where, the
    /// lowest string first.
    pub fn strings(&self, prop: &str) -> &[Vec<Vec<f64>>; 2] {
        &self.strings[prop]
    }

    /// The cut's cameras: the timeline's, or with an output that output's own.
    pub fn cameras<'a>(&'a self, output: Option<&str>, rows: &'a [usize]) -> Cameras<'a> {
        let cut = self.cut.as_ref().expect("a check that reads the camera asked for it");
        Cameras { cut, output: output.and_then(|o| cut.outputs.iter().position(|x| x == o)), rows }
    }

    /// The scene's own picture, pixels.
    pub fn picture(&self) -> [f64; 2] {
        self.cut.as_ref().expect("a check that reads the camera asked for it").size
    }

    /// Where each source of `shapes` is read.
    pub fn riders<'a>(&'a self, sources: &[Source], rows: &'a [usize]) -> Result<Vec<Rider<'a>>> {
        sources.iter().map(|(kind, owner, name)| {
            Ok(match kind.as_str() {
                "bone" => Rider::Bone(self.bones(owner, &[name], rows)?),
                "object" => Rider::Object(self.object(name)?),
                _ => Rider::World,
            })
        }).collect()
    }
}

impl Rider<'_> {
    /// The source's turn and place on frame `k` of row `row`, its scale left out.
    fn frame(&self, k: usize, row: usize) -> (DMat3, DVec3) {
        match self {
            Rider::Bone(b) => unscaled(b.at(k, 0)),
            Rider::Object(o) => unscaled(&o[row]),
            Rider::World => (DMat3::IDENTITY, DVec3::ZERO),
        }
    }

    /// At rest: a bone in the armature's space, any other at the origin.
    fn rest(&self) -> (DMat3, DVec3) {
        match self {
            Rider::Bone(b) => unscaled(b.rest(0)),
            _ => (DMat3::IDENTITY, DVec3::ZERO),
        }
    }
}

fn shapes_at(shapes: &Shapes, frames: &[(DMat3, DVec3)], out: &mut Vec<Shape>) {
    out.clear();
    out.extend(shapes.items.iter().map(|s| {
        let (r, p) = &frames[s.src];
        s.world(&r.transpose().to_cols_array(), p.to_array())
    }));
}

/// Shapes in the world on the check's frame `k`.
pub fn posed_shapes(shapes: &Shapes, riders: &[Rider], k: usize, row: usize) -> Vec<Shape> {
    let frames: Vec<_> = riders.iter().map(|r| r.frame(k, row)).collect();
    let mut out = Vec::with_capacity(shapes.items.len());
    shapes_at(shapes, &frames, &mut out);
    out
}

/// Shapes in the rest pose.
pub fn rest_shapes(shapes: &Shapes, riders: &[Rider]) -> Vec<Shape> {
    let frames: Vec<_> = riders.iter().map(Rider::rest).collect();
    let mut out = Vec::with_capacity(shapes.items.len());
    shapes_at(shapes, &frames, &mut out);
    out
}

/// An object's box carried into the world; zero for one without geometry.
fn world_box([lo, hi]: &[[f32; 3]; 2], m: &DMat4) -> [DVec3; 2] {
    if (0..3).all(|k| hi[k] as f64 - lo[k] as f64 <= 1e-9) {
        return [DVec3::ZERO; 2];
    }
    let (mut a, mut b) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for c in 0..8 {
        let p = m.transform_point3(DVec3::from_array(std::array::from_fn(|k| if c >> k & 1 == 0 { lo[k] } else { hi[k] } as f64)));
        a = a.min(p);
        b = b.max(p);
    }
    [a, b]
}

// ------------------------------------------------------------------------------------------------ what is found first
fn armature(sc: &mut Scene, key: &str, asked: &[String], fams: &[String]) -> Result<(ObjectId, Arm)> {
    let ob = find_armature(sc, key)?;
    let map = BoneMap::read(sc, ob);
    let mut names: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let (mut resolved, mut missing) = (HashMap::new(), HashMap::new());
    for n in asked {
        let bare = n.strip_prefix('?').unwrap_or(n);
        match resolve_bone(sc, ob, &map, bare) {
            Ok(b) => {
                if seen.insert(b.clone()) {
                    names.push(b.clone());
                }
                resolved.insert(bare.to_owned(), b);
            }
            Err(e) => drop(missing.insert(bare.to_owned(), format!("{e:#}"))),
        }
    }
    let mut families: HashMap<String, Vec<String>> = HashMap::new();
    if !fams.is_empty() {
        for b in sc[ob].pose.as_ref().map_or(&[][..], |p| &p.bones) {
            let f = families::classify([b.name.as_str(), pmx_name(b)]);
            if fams.iter().any(|x| x == f) {
                families.entry(f.to_owned()).or_default().push(b.name.clone());
                if seen.insert(b.name.clone()) {
                    names.push(b.name.clone());
                }
            }
        }
    }
    let bones = &sc[sc.armature_of(ob)?].bones;
    let at: HashMap<&str, usize> = bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let mut kids: HashMap<&str, Vec<String>> = HashMap::new();
    for b in bones {
        if let Some(p) = &b.parent {
            kids.entry(p).or_default().push(b.name.clone());
        }
    }
    let of = |n: &String| &bones[at[n.as_str()]];
    let arm = Arm {
        name: sc[ob].name.clone(),
        length: names.iter().map(|n| of(n).length).collect(),
        children: names.iter().map(|n| kids.get(n.as_str()).cloned().unwrap_or_default()).collect(),
        rest: names.iter().map(|n| dmat(&of(n).matrix_local)).collect(),
        names,
        resolved,
        missing,
        families,
        world: Vec::new(),
        place: Vec::new(),
    };
    Ok((ob, arm))
}

/// The cut's cameras by name, each output's own on every frame, and which camera objects those are.
fn cut_of(sc: &mut Scene, frames: &[f64], proj: Option<&Project>) -> (Cut, Vec<ObjectId>) {
    let mut own: HashMap<String, HashMap<String, String>> = HashMap::new();
    for e in mk_ctx::camera::shot_table(sc) {
        let cams: HashMap<String, String> =
            e["cameras"].as_object().into_iter().flatten().filter_map(|(o, c)| Some((o.clone(), c.as_str()?.to_owned()))).collect();
        for c in cams.values() {
            own.insert(c.clone(), cams.clone());
        }
    }
    let outputs: Vec<String> = proj.map_or(vec![], |p| p.outputs.iter().map(|o| o.name.clone()).collect());
    let names: Vec<Option<String>> = active_cameras(sc, frames).into_iter().map(|c| c.map(|c| sc[c].name.clone())).collect();
    let of_output: Vec<Vec<Option<String>>> = names.iter().map(|n| {
        outputs.iter().map(|o| {
            let shot = n.as_ref().and_then(|n| own.get(n)?.get(o)).filter(|c| sc.find::<Object>(c).is_some());
            shot.or(n.as_ref()).cloned()
        }).collect()
    }).collect();
    let mut ids: Vec<ObjectId> = Vec::new();
    for n in names.iter().chain(of_output.iter().flatten()).flatten() {
        if let Some(o) = sc.find::<Object>(n) {
            add(&mut ids, o);
        }
    }
    let r = |k: &str, d: f64| sc.info().render.0.get(k).and_then(Val::as_f64).unwrap_or(d);
    let size = [r("resolution_x", 1920.0), r("resolution_y", 1080.0)];
    (Cut { names, outputs, of_output, cameras: HashMap::new(), size }, ids)
}

// ------------------------------------------------------------------------------------------------ meshes
fn truthy(v: Option<&Val>) -> bool {
    !matches!(v, None | Some(Val::Null | Val::Bool(false) | Val::Int(0)))
}

/// Whether a render shows an object: no collider's shape, not hidden (itself or all its collections), seen by the camera.
fn rendered(sc: &Scene, ob: ObjectId) -> bool {
    let o = &sc[ob];
    let hidden = |c: &String| sc.find::<Collection>(c).is_some_and(|c| sc[c].hide_render);
    !truthy(o.custom.0.get("mk_collider"))
        && !o.hide_render
        && o.props.0.get("visible_camera") != Some(&Val::Bool(false))
        && (o.collections.is_empty() || !o.collections.iter().all(hidden))
}

/// The geometry under `root` a render shows, in name order, characters left out.
fn shown_under(sc: &mut Scene, root: ObjectId, out: &mut Vec<ObjectId>) {
    let mut kids = sc.children(root);
    kids.sort_by(|&a, &b| sc[a].name.cmp(&sc[b].name));
    for c in kids {
        sc.object(c);
        let o = &sc[c];
        if o.kind == "EMPTY" && matches!(o.custom.0.get("mmd_type"), Some(Val::Int(2))) {
            continue;
        }
        if GEOMETRY.contains(&o.kind.as_str()) && rendered(sc, c) {
            out.push(c);
        }
        shown_under(sc, c, out);
    }
}

fn find_named(sc: &Scene, name: &str, what: &str) -> Result<ObjectId> {
    sc.find::<Object>(name).ok_or_else(|| {
        let low = name.to_lowercase();
        let mut near: Vec<&str> = sc.ids::<Object>().into_iter().map(|o| sc[o].name.as_str()).filter(|n| n.to_lowercase().contains(&low)).collect();
        near.sort_unstable();
        near.truncate(8);
        let like = if near.is_empty() { String::new() } else { format!(" (similar: {})", near.repr()) };
        anyhow!("mesh {what} {}: no such object{like}", name.repr())
    })
}

/// The evaluated geometry of a request as a render evaluates it, in the world, at its own frame.
fn render_mesh(sc: &mut Scene, ask: &MeshAsk) -> Result<MeshData> {
    let stood = sc.frame_current();
    if let Some(f) = ask.frame.filter(|&f| f != stood as i64) {
        sc.goto(f as i32)?;
    }
    let got = render_mesh_here(sc, ask);
    if sc.frame_current() != stood {
        sc.goto(stood)?;
    }
    got
}

fn render_mesh_here(sc: &mut Scene, ask: &MeshAsk) -> Result<MeshData> {
    let mut obs = Vec::new();
    for p in &ask.props {
        let root = find_named(sc, p, "prop")?;
        shown_under(sc, root, &mut obs);
    }
    for n in &ask.objects {
        let o = find_named(sc, n, "object")?;
        if !GEOMETRY.contains(&sc[o].kind.as_str()) {
            bail!("mesh object {} is a {}, not geometry (the root of a prop goes in `prop`)", n.repr(), sc[o].kind);
        }
        obs.push(o);
    }
    let mut seen = HashSet::new();
    obs.retain(|&o| seen.insert(o) && !ask.exclude.iter().any(|p| matches(&sc[o].name, p)));
    let frame = sc.frame_current();
    let mut out = MeshData { frame: frame as i64, ..MeshData::default() };
    for (j, &o) in obs.iter().enumerate() {
        let (points, triangles) = render_geometry(sc, o, frame as f64)?;
        let m = DMat4::from(sc.world(o)?);
        let (base, turned) = (out.vertices.len() as u32, m.determinant() < 0.0);
        out.vertices.extend(points.iter().map(|p| m.transform_point3(DVec3::from_array(p.map(f64::from)))));
        // Mirrored by a negative scale: the normals stay outward.
        out.triangles.extend(triangles.iter().map(|&[a, b, c]| if turned { [c + base, b + base, a + base] } else { [a + base, b + base, c + base] }));
        out.owner.resize(out.triangles.len(), j as u32);
    }
    out.names = obs.iter().map(|&o| sc[o].name.clone()).collect();
    out.exempt = obs.iter().filter(|&&o| truthy(sc[o].custom.0.get("mk_form_exempt"))).map(|&o| sc[o].name.clone()).collect();
    for p in &ask.props {
        let root = find_named(sc, p, "prop")?;
        out.roots.push((p.clone(), DMat4::from(sc.world(root)?)));
    }
    Ok(out)
}

/// An object's vertices and triangles with its modifiers as a render has them.
fn render_geometry(sc: &mut Scene, o: ObjectId, frame: f64) -> Result<(Vec<[f32; 3]>, Vec<[u32; 3]>)> {
    if sc[o].kind == "CURVE" {
        let c = sc.curves(&[o], &[frame])?.remove(0).map_err(|e| anyhow!("{e}"))?;
        return c.mesh(0);
    }
    let mut swaps = Vec::new();
    for (i, m) in sc[o].modifiers.iter().enumerate() {
        let mut pairs = vec![("show_viewport", "show_render")];
        if matches!(m.kind.as_str(), "SUBSURF" | "MULTIRES") {
            pairs.push(("levels", "render_levels"));
        }
        for (to, from) in pairs {
            if let (Some(a), Some(b)) = (m.props.0.get(to), m.props.0.get(from))
                && a != b
            {
                swaps.push((i, to, b.clone(), a.clone()));
            }
        }
    }
    for (i, key, render, _) in &swaps {
        sc.edit(o).modifiers[*i].props.0.insert(key, render.clone());
    }
    let got = sc.mesh(o, Some(frame));
    for (i, key, _, own) in swaps {
        sc.edit(o).modifiers[i].props.0.insert(key, own);
    }
    let me = got?;
    let t = me.rest.triangle_verts().collect();
    Ok((me.vertices, t))
}

// ------------------------------------------------------------------------------------------------ skins
/// A mesh object of a skin: the vertices kept, where they start in the skin's.
struct Part {
    ob: ObjectId,
    used: Vec<u32>,
    from: usize,
}

/// The scene's names of a region's bones: its own and what is under them, short of the stops and of the chains a family
/// names (hair, a skirt: what a sim moves).
fn region_bones(sc: &Scene, arm: ObjectId, map: &BoneMap, r: &Region) -> Result<Vec<String>> {
    let named = |names: &[String]| -> Result<Vec<String>> {
        let mut out = Vec::new();
        for n in names {
            match (resolve_bone(sc, arm, map, n.strip_prefix('?').unwrap_or(n)), n.starts_with('?')) {
                (Ok(b), _) => out.push(b),
                (Err(_), true) => {}
                (Err(e), false) => return Err(e),
            }
        }
        Ok(out)
    };
    let stop = named(&r.stop)?;
    let bones = &sc[sc.armature_of(arm)?].bones;
    let mut kids: HashMap<&str, Vec<&str>> = HashMap::new();
    for b in bones {
        kids.entry(b.parent.as_deref().unwrap_or("")).or_default().push(&b.name);
    }
    let pose = sc[arm].pose.as_ref();
    let mut out: Vec<String> = Vec::new();
    let mut todo = named(&r.bones)?;
    while let Some(b) = todo.pop() {
        let jp = pose.and_then(|p| p.bone(&b)).map_or("", pmx_name);
        if stop.contains(&b) || out.contains(&b) || families::classify([b.as_str(), jp]) != "other" {
            continue;
        }
        todo.extend(kids.get(b.as_str()).into_iter().flatten().map(|k| k.to_string()));
        out.push(b);
    }
    Ok(out)
}

fn skin(sc: &mut Scene, arm: &str, regions: &[Region]) -> Result<(Skin, Vec<Part>, ObjectId)> {
    let arm = find_armature(sc, arm)?;
    let map = BoneMap::read(sc, arm);
    let mut of: HashMap<String, i32> = HashMap::new();
    for (k, r) in regions.iter().enumerate() {
        for b in region_bones(sc, arm, &map, r)? {
            of.insert(b, k as i32);
        }
    }
    let bones: HashSet<String> = sc[sc.armature_of(arm)?].bones.iter().map(|b| b.name.clone()).collect();
    let inv = DMat4::from(sc.world(arm)?).inverse();
    let mut s = Skin {
        rest: vec![],
        posed: vec![],
        triangles: vec![],
        region: vec![],
        bone: vec![],
        object: vec![],
        regions: regions.iter().map(|r| r.name.clone()).collect(),
        bones: vec![],
        objects: vec![],
        skipped: vec![],
    };
    let mut parts = Vec::new();
    let mut index: BTreeMap<String, i32> = BTreeMap::new();
    let here = sc.frame_current() as f64;
    for ob in model_meshes(sc, arm) {
        let name = sc[ob].name.clone();
        if let Some(m) = sc[ob].modifiers.iter().find(|m| matches!(m.kind.as_str(), "CLOTH" | "SOFT_BODY")) {
            s.skipped.push((name, format!("a {} modifier moves it", m.kind.to_lowercase().replace('_', " "))));
            continue;
        }
        let g = sc.geometry(ob)?;
        let n = g.positions.len();
        let made = sc.mesh(ob, Some(here))?.vertices.len();
        if made != n {
            s.skipped.push((name, format!("its modifiers make {made} vertices of its {n}")));
            continue;
        }
        // Each vertex's heaviest bone: the first of the largest weights in its own order.
        let is_bone: Vec<bool> = g.vertex_groups.iter().map(|b| bones.contains(b)).collect();
        let region: Vec<i32> = g.vertex_groups.iter().map(|b| of.get(b).copied().unwrap_or(-1)).collect();
        let heaviest: Vec<i32> = (0..n).map(|v| {
            let Some(&[a, b]) = g.deform_offsets.get(v..v + 2).and_then(|w| <&[u32; 2]>::try_from(w).ok()) else { return -1 };
            let (mut best, mut w) = (-1, 0.0);
            for e in a as usize..b as usize {
                let k = g.deform_groups[e] as usize;
                if is_bone.get(k) == Some(&true) && g.deform_weights[e] > w {
                    (best, w) = (k as i32, g.deform_weights[e]);
                }
            }
            best
        }).collect();
        let in_region = |v: u32| {
            let h = heaviest[v as usize];
            if h < 0 { -1 } else { region[h as usize] }
        };
        let tris: Vec<[u32; 3]> = g.triangle_verts().filter(|t| t.iter().any(|&v| in_region(v) >= 0)).collect();
        if tris.is_empty() {
            continue;
        }
        let mut used: Vec<u32> = tris.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        let from = s.rest.len();
        let mut place = vec![0u32; n];
        for (k, &v) in used.iter().enumerate() {
            place[v as usize] = (from + k) as u32;
        }
        s.triangles.extend(tris.iter().map(|t| t.map(|v| place[v as usize])));
        let m = inv * DMat4::from(sc.world(ob)?);
        for &v in &used {
            s.rest.push(m.transform_point3(DVec3::from_array(g.positions[v as usize].map(f64::from))).to_array().map(|x| x as f32));
            s.region.push(in_region(v));
            let h = heaviest[v as usize];
            s.bone.push(if h < 0 {
                -1
            } else {
                let name = &g.vertex_groups[h as usize];
                *index.entry(name.clone()).or_insert_with(|| {
                    s.bones.push(name.clone());
                    s.bones.len() as i32 - 1
                })
            });
            s.object.push(s.objects.len() as u32);
        }
        s.objects.push(name);
        parts.push(Part { ob, used, from });
    }
    Ok((s, parts, arm))
}

/// Fills a skin's posed vertices, a run of frames of a mesh at a time.
fn pose_skin(sc: &mut Scene, s: &mut Skin, parts: &[Part], arm: &[Matrix4], frames: &[f64], spans: &[[i64; 2]], world: impl Fn(ObjectId) -> Result<Vec<Matrix4>>) -> Result<()> {
    const RUN: usize = 512;
    let n = s.rest.len();
    s.posed = vec![[f32::NAN; 3]; n * frames.len()];
    let asked = |f: f64| spans.is_empty() || spans.iter().any(|s| s[0] as f64 <= f && f <= s[1] as f64);
    let rows: Vec<usize> = (0..frames.len()).filter(|&k| asked(frames[k])).collect();
    if n == 0 {
        return Ok(());
    }
    let inv: Vec<DMat4> = arm.par_iter().map(|m| DMat4::from(*m).inverse()).collect();
    for p in parts {
        let place = world(p.ob)?;
        for run in rows.chunks(RUN) {
            let fs: Vec<f64> = run.iter().map(|&k| frames[k]).collect();
            let points = sc.vertices_at(p.ob, &p.used, &fs)?;
            let posed: Vec<Vec<[f32; 3]>> = run.iter().zip(&points).map(|(&k, points)| {
                let m = inv[k] * DMat4::from(place[k]);
                let of = |x: &[f32; 3]| m.transform_point3(DVec3::from_array(x.map(f64::from))).to_array().map(|x| x as f32);
                points.iter().map(of).collect()
            }).collect();
            for (&k, own) in run.iter().zip(posed) {
                s.posed[k * n + p.from..][..own.len()].copy_from_slice(&own);
            }
        }
    }
    Ok(())
}
