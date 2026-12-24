//! The bake of a finished scene.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use mk_base::np::py_round;
use mk_build::typed::Word;
use mk_mat::reads::Reads;
use mk_scene::part::Lit;
use mk_scene::{Object, ObjectId, Scene};
use mkr_rig::bakerows::clipwalk::{Searcher, listed};
use mkr_rig::bakerows::{BAKE_BIN_CAP, Candidates, Frames, Frozen, Inputs, Plan, Walked, rows};
use mkr_rig::bend::{self, Done, MeshJob};
use mkr_rig::math::{DMat4, DVec3};
use mkr_rig::meshcache::Mesh as RigMesh;
use mkr_rig::scene::{Generic, Val};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::graphs::{Groups, Keyed, keyed, on, soft};
use crate::read::{self, Moves, Owner, Read, entries, is_text, list, prop};
use crate::screen::{self, Form, Typed};
use crate::surface::{Layout, Surface, added, corner_columns, draw};
use crate::{Bake, Times, tables};

/// What a bake is made with beside the scene.
pub struct Job<'a> {
    pub fps: f64,
    /// The scene's frame of the bake's first row; its rows; the clip's seconds.
    pub frame0: i64,
    pub frames: usize,
    pub duration: f64,
    /// Name and pixels.
    pub outputs: Vec<(String, [u32; 2])>,
    /// The project's folder: an image that is a file of it is named by its path there.
    pub root: PathBuf,
    /// The film's plan, for the points its effects are drawn at.
    pub cut: &'a mk_film::cut::CutPlan,
    /// Whether the clip stage's search rides the walk.
    pub clip: bool,
    /// The texts by their objects.
    pub words: &'a HashMap<String, Arc<Word>>,
    /// Where bend fits are kept between builds.
    pub fits: Option<PathBuf>,
    /// Where the pictures parts drew are kept.
    pub drawn: PathBuf,
    /// Where the bake would be written.
    pub dir: PathBuf,
}

/// Row places in the order Blender's bake laid them out, before the walk gives the real ones.
#[derive(Default)]
struct Places(usize);
impl Places {
    fn next(&mut self) -> usize {
        self.0 += 1;
        self.0
    }
}

/// What the parts captured, under the scene's names.
#[derive(Default)]
struct Captured<'a> {
    /// The later part's of a name.
    meshes: HashMap<String, (&'a Arc<Lit>, &'a Value, &'a str)>,
    objects: HashMap<String, &'a Value>,
    /// The first part's of a name, with the folder its files are in.
    images: HashMap<String, (&'a Value, Option<&'a std::path::Path>)>,
    /// Of those the ones it drew, in no file yet.
    pictures: HashMap<String, &'a mk_scene::part::Picture>,
}

impl<'a> Captured<'a> {
    fn of(sc: &'a Scene) -> Captured<'a> {
        let mut c = Captured::default();
        for p in sc.parts() {
            let Some(lit) = &p.lit else { continue };
            let new = |kind: &str, n: &str| p.names.get(kind).and_then(|m| m.get(n)).cloned().unwrap_or_else(|| n.to_owned());
            for r in &lit.meshes {
                if let Some(n) = r["name"].as_str() {
                    c.meshes.insert(new("objects", n), (lit, r, &p.key));
                }
            }
            c.objects.extend(lit.objects.iter().map(|(n, o)| (new("objects", n), o)));
            for (n, r) in &lit.images {
                let name = new("images", n);
                if let Entry::Vacant(e) = c.images.entry(name.clone()) {
                    e.insert((r, p.folder.as_deref()));
                    c.pictures.extend(lit.pictures.iter().find(|p| p.0 == *n).map(|p| (name, &*p.1)));
                }
            }
        }
        c
    }
}

/// A lit mesh on its way into the bake.
struct Track<'a> {
    name: &'a str,
    id: ObjectId,
    surface: Surface<'a>,
    /// It is skinned or has shape keys: its normals bend.
    bends: bool,
}

/// Runs of the frames where an object shows.
fn ranges(r: &[[usize; 2]]) -> Value {
    json!(r)
}

fn world_of(m: &DMat4, p: DVec3) -> DVec3 {
    m.transform_point3(p)
}

/// Whether a mesh an armature deforms was exported where it stood (`world`: its bounds there are not its rest ones), as a
/// glTF export writes it.
fn vertex_space(rest: &RigMesh, world: &DMat4) -> &'static str {
    let bounds = |f: &dyn Fn(DVec3) -> DVec3| {
        rest.positions.iter().map(|p| f(DVec3::from_array(p.map(f64::from))))
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(p), hi.max(p)))
    };
    let ((lo, hi), (a, b)) = (bounds(&|p| world_of(world, p)), bounds(&|p| p));
    let tol = 1e-3 + 1e-4 * (hi - lo).abs().max_element();
    // numpy's allclose: its relative tolerance on the second value
    let close = |x: DVec3, y: DVec3| (x - y).abs().cmple(DVec3::splat(tol) + 1e-5 * y.abs()).all();
    if close(a, lo) && close(b, hi) { "local" } else { "world" }
}

/// The frame a frozen world stands on.
pub(crate) fn held(freezes: &[Value], f: f64) -> f64 {
    freezes.iter().filter_map(|w| Some((w[0].as_f64()?, w[1].as_f64()?))).find(|w| w.0 <= f && f < w.1).map_or(f, |w| w.0)
}

/// Which clip frames the bend fits are checked and made on.
fn bend_frames(n: usize) -> (Vec<usize>, Vec<usize>) {
    let check: BTreeSet<usize> = [0, n / 2, n - 1].into();
    let fit: BTreeSet<usize> = (1..9).map(|i| (i as f64 * (n - 1) as f64 / 9.0).round_ties_even() as usize).collect();
    let fit = fit.difference(&check).copied().collect();
    (check.into_iter().collect(), fit)
}

/// The runs of frames seen through another look than the view's own (`[[look.span]]`), each with its table; a look's
/// table is made once.
fn spans(r: &Read, view: &Value, (first, last): (i64, i64), files: &mut BTreeMap<String, Arc<Vec<u8>>>) -> Result<Vec<Value>> {
    const KEYS: [&str; 3] = ["look", "exposure", "gamma"];
    let given = r.table("mk_look_spans");
    let (mut looks, mut out): (Vec<[Value; 3]>, Vec<(usize, i64, i64)>) = (Vec::new(), Vec::new());
    if view["override"] == true {
        return Ok(Vec::new());
    }
    for s in list(&given["spans"]) {
        let (from, to) = (s["frames"][0].as_i64().unwrap_or(first).max(first), s["frames"][1].as_i64().unwrap_or(last).min(last));
        let look = KEYS.map(|k| s[k].clone());
        if from > to || KEYS.iter().zip(&look).all(|(k, v)| view[*k] == *v) {
            continue;
        }
        let i = looks.iter().position(|l| *l == look).unwrap_or_else(|| {
            looks.push(look);
            looks.len() - 1
        });
        match out.last_mut() {
            Some(o) if o.0 == i && o.2 + 1 == from => o.2 = to,
            _ => out.push((i, from, to)),
        }
    }
    let recs = looks.iter().enumerate().map(|(i, look)| {
        let mut v = view.clone();
        KEYS.iter().zip(look).for_each(|(k, x)| v[*k] = x.clone());
        let t = tables::of(&v)?;
        let file = format!("view_lut_{i}.bin");
        files.insert(file.clone(), t.values.clone());
        Ok(json!({"frames": null, "lut": {"file": file, "n": t.rec["n"], "lo": t.rec["lo"], "hi": t.rec["hi"]}, "zero": t.rec["zero"],
                  "floor": t.rec["floor"], "look": look[0], "exposure": look[1], "gamma": look[2]}))
    }).collect::<Result<Vec<_>>>()?;
    Ok(out.into_iter().map(|(i, a, b)| {
        let mut s = recs[i].clone();
        s["frames"] = json!([a, b]);
        s
    }).collect())
}

/// The cameras of the shot table that are there.
pub(crate) fn shot_cameras<'a>(r: &Read, shots: &'a Value) -> BTreeSet<&'a str> {
    list(shots).iter().flat_map(|e| entries(&e["cameras"])).filter_map(|(_, c)| c.as_str()).filter(|c| r.object(c).is_some()).collect()
}

pub(crate) fn camera<'a>(r: &Read<'a>, name: &str) -> Result<&'a mkr_rig::scene::Camera> {
    r.doc.camera(r.object(name).and_then(|o| o.data.as_deref()).ok_or_else(|| anyhow!("no camera '{name}'"))?)
}

/// A camera's record, its rows at `offset` and `clip_at`.
pub(crate) fn camera_record(r: &Read, name: &str, offset: usize, clip_at: usize) -> Result<Value> {
    let cd = camera(r, name)?;
    let mut rec = json!({"name": name, "sensor": cd.f64("sensor_width")?, "sensor_height": cd.f64("sensor_height")?,
                         "fit": cd.str("sensor_fit")?, "offset": offset, "clip_at": clip_at});
    if let Some(f) = read::fisheye(cd)? {
        rec["fisheye"] = f;
    }
    Ok(rec)
}

/// The properties whose value a look tints a silhouette by, (object, property), in the order the looks name them.
pub(crate) fn tints<'a>(shots: &'a Value, medium: &'a Value) -> Vec<(&'a str, &'a str)> {
    let mut tints = Vec::new();
    for looks in list(shots).iter().chain(list(medium)).map(|e| &e["styles"]) {
        for layer in entries(looks).flat_map(|(_, l)| list(&l["silhouette"]["tint"])) {
            let pair = (layer["object"].as_str().unwrap_or(""), layer["prop"].as_str().unwrap_or(""));
            if !tints.contains(&pair) {
                tints.push(pair);
            }
        }
    }
    tints
}

/// Per output what it shows, in seconds of the clip.
pub(crate) fn cut(shots: &Value, job: &Job) -> Map<String, Value> {
    let seconds = |v: &Value| v.as_f64().map(|f| py_round((f - job.frame0 as f64) / job.fps, 4));
    let mut order: Vec<&Value> = list(shots).iter().filter(|e| !on(&e["plate"])).collect();
    order.sort_by(|a, b| a["from"].as_f64().unwrap_or(0.0).total_cmp(&b["from"].as_f64().unwrap_or(0.0)));
    job.outputs.iter().map(|(o, _)| {
        let shows = order.iter().filter(|e| on(&e["cameras"][o]))
            .map(|e| json!({"shot": e["name"], "from": seconds(&e["from"]), "to": seconds(&e["to"]), "camera": e["cameras"][o]})).collect();
        (o.clone(), shows)
    }).collect()
}

/// The rest meshes of the mesh objects `ids`.
fn rest_meshes(sc: &Scene, ids: &HashMap<&str, ObjectId>) -> HashMap<String, Arc<RigMesh>> {
    ids.par_iter().filter(|(_, i)| sc[**i].kind == "MESH").filter_map(|(n, &i)| Some(((*n).to_owned(), sc.rig_mesh(i).ok()?))).collect()
}

/// Per armature its bones by the names an expression may give them.
fn bone_names<'a>(objects: impl Iterator<Item = &'a mkr_rig::scene::Object>) -> HashMap<String, HashMap<String, String>> {
    objects.filter(|o| o.kind == "ARMATURE").filter_map(|o| {
        let bones = &o.pose.as_ref()?.bones;
        let jp = |b: &'_ mkr_rig::scene::PoseBone| b.mmd_bone.as_ref().and_then(|m| Some(m.0.get("name_j")?.as_str()?.to_owned())).unwrap_or_default();
        let jps: Vec<(String, String)> = bones.iter().map(|b| (b.name.clone(), jp(b))).collect();
        let map = mk_base::bonemap::build_map(jps.iter().map(|(a, b)| (a.as_str(), b.as_str())));
        Some((o.name.clone(), map.into_iter().collect()))
    }).collect()
}

/// What the clip search draws the objects that `may_show` from (by their places in the document), without what materials
/// read of it; `kept`: the meshes the last bake left, for those the scene no longer holds.
pub(crate) fn forms(sc: &Scene, r: &Read, words: &HashMap<String, Arc<Word>>, may_show: &[bool], kept: HashMap<String, Arc<RigMesh>>) -> Result<Inputs<'static>> {
    let shown: HashSet<&str> = r.doc.objects.iter().zip(may_show).filter(|x| *x.1).map(|x| x.0.name.as_str()).collect();
    let ids: HashMap<&str, ObjectId> = sc.ids::<Object>().into_iter().map(|i| (sc[i].name.as_str(), i)).filter(|x| shown.contains(x.0)).collect();
    let groups: HashMap<&str, &Value> = sc.node_groups().collect();
    let objects = || r.doc.objects.iter().map(|o| &**o).filter(|o| shown.contains(o.name.as_str()));
    Ok(Inputs {
        meshes: {
            let missing: HashMap<&str, ObjectId> = ids.iter().filter(|(n, _)| !kept.contains_key(**n)).map(|(n, i)| (*n, *i)).collect();
            let mut meshes = kept;
            meshes.extend(rest_meshes(sc, &missing));
            meshes
        },
        shaped: words.iter().filter(|(n, _)| ids.contains_key(n.as_str()))
            .map(|(n, w)| Ok((n.clone(), crate::letters::maker(n, w, &BTreeSet::new())?))).collect::<Result<_>>()?,
        ribbons: objects().filter_map(|o| crate::ribbon::tree(o, |g| groups.get(g).copied()).transpose().map(|t| Ok((o.name.clone(), t?))))
            .collect::<Result<_>>()?,
        ..Inputs::default()
    })
}

/// The bake of the scene as it stands.
pub fn bake(sc: &mut Scene, job: &Job) -> Result<Bake> {
    let begun = Instant::now();
    let mut times = Times::default();
    let (n, frame0) = (job.frames, job.frame0);
    sc.free_stages();
    let standing = sc.standing();
    let ev = standing.evaluator()?;
    let sc = &*sc;
    let doc = &standing.doc;
    let r = Read::new(doc, ev)?;
    times.scene = begun.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------------------------------ the rest meshes
    let t = Instant::now();
    let objects: Vec<&mkr_rig::scene::Object> = r.order.iter().map(|&i| &*doc.objects[i]).collect();
    let ids: HashMap<&str, ObjectId> = sc.ids::<Object>().into_iter().map(|i| (sc[i].name.as_str(), i)).collect();
    let id = |name: &str| ids.get(name).copied().ok_or_else(|| anyhow!("no object '{name}'"));
    let rest = rest_meshes(sc, &ids);
    let captured = Captured::of(sc);
    times.meshes = t.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------------------------------ what draws, and how
    let t = Instant::now();
    let looks: Vec<_> = objects.iter().copied()
        .filter(|o| matches!(o.kind.as_str(), "MESH" | "CURVE" | "SURFACE" | "FONT" | "META" | "CURVES" | "POINTCLOUD") && r.renders(o)).collect();
    let how: HashMap<&str, Result<&'static str, String>> = looks.iter().map(|o| Ok((o.name.as_str(), r.looked(o)?))).collect::<Result<_>>()?;
    let mut blocks: Vec<(&str, String)> = Vec::new();
    for o in objects.iter().filter(|o| r.renders(o)) {
        let inst = prop(o, "instance_type").and_then(Val::as_str).unwrap_or("NONE");
        let of = prop(o, "instance_collection").and_then(Val::as_id);
        if let ("EMPTY", "COLLECTION", Some(c)) = (o.kind.as_str(), inst, of) {
            blocks.push((&o.name, format!("instances collection '{}'", c.name)));
        } else if matches!(inst, "VERTS" | "FACES") && objects.iter().any(|x| x.parent.as_deref() == Some(&o.name)) {
            blocks.push((&o.name, "instances its children".into()));
        } else if matches!(o.kind.as_str(), "VOLUME" | "GPENCIL" | "GREASEPENCIL") {
            blocks.push((&o.name, format!("a {} object", o.kind.to_lowercase())));
        }
    }
    let plain: Vec<_> = objects.iter().copied()
        .filter(|o| o.kind == "MESH" && !is_text(o) && !matches!(how.get(o.name.as_str()), Some(h) if *h != Ok("glb"))).collect();
    let enabled = r.enabled();
    let has = |o: &mkr_rig::scene::Object, k: &str| o.custom.0.contains_key(k);
    let watch: Vec<_> = objects.iter().copied()
        .filter(|o| enabled.contains(o.name.as_str()) && !has(o, "mk_screen") && (r.renders(o) || has(o, "mk_aspect"))).collect();
    let over: Vec<_> = objects.iter().copied().filter(|o| has(o, "mk_screen")).collect();
    let (mut lights, mut tracks, mut flex, mut left) = (Vec::new(), Vec::new(), Vec::new(), BTreeMap::new());
    for o in watch.iter().copied() {
        let undrawn = match o.kind.as_str() {
            "LIGHT" => {
                lights.push(o);
                continue;
            }
            "CURVES" => "a hair curves object",
            "POINTCLOUD" => "a point cloud",
            "VOLUME" => "a volume",
            "GPENCIL" | "GREASEPENCIL" => "grease pencil",
            _ => "",
        };
        if !undrawn.is_empty() {
            left.insert(o.name.as_str(), undrawn.to_owned());
            continue;
        }
        if prop(o, "instance_type").and_then(Val::as_str) == Some("COLLECTION") && prop(o, "instance_collection").is_some_and(read::on) {
            bail!("'{}' instances a collection: instances are not baked", o.name);
        }
        if o.kind == "MESH" || read::made_of_curves(o) {
            match r.moves(o) {
                (Moves::ByFrame, why) => flex.push((o, why.unwrap_or_default())),
                (how, _) => tracks.push((o, how)),
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ the export frame
    let mut state = Frames::state(ev);
    let mut first = Frames::new_frame(ev);
    Frames::frame(ev, &mut state, frame0 as f64, &mut first)?;
    let at_first = |o: &mkr_rig::scene::Object| first.matrix_world[doc.index_of::<Object>(&o.name).expect("an object of the scene")];

    // ------------------------------------------------------------------------------------------------ graphs
    let mut handed_images: HashMap<&str, &Value> = HashMap::new();
    let materials: HashMap<&str, &Value> = sc.lit_records().map(|(n, v)| {
        handed_images.extend(entries(&v["images"]).map(|(n, r)| (n.as_str(), r)));
        (n, &**v)
    }).collect();
    let records = sc.records()?;
    let mut group_of: HashMap<&str, &Value> = records.world_groups.iter().map(|(n, g)| (n.as_str(), g)).collect();
    group_of.extend(sc.node_groups());
    let groups = Groups::new(group_of);
    let slots_of = |o: &mkr_rig::scene::Object| -> Vec<Option<String>> {
        let s: Vec<_> = match job.words.get(&o.name) {
            Some(w) => w.materials.iter().cloned().map(Some).collect(), // a text's slots are its tree's
            None => o.material_slots.iter().map(|s| s.material.clone()).collect(),
        };
        if s.is_empty() { vec![None] } else { s }
    };
    let trees = |mats: &[Option<String>]| -> Vec<&Value> {
        let mut seen = HashSet::new();
        mats.iter().flatten().filter(|m| seen.insert(m.as_str())).filter_map(|m| materials.get(m.as_str())).map(|d| &d["tree"]).collect()
    };
    let reads_of = |o: &mkr_rig::scene::Object| Reads::of(trees(&slots_of(o)), |g| groups.of.get(g).copied());

    // ------------------------------------------------------------------------------------------------ the still and skinned surfaces
    // an armature's bones as its joints' rows have them
    let bones_of = |a: &str| -> Result<Vec<(&str, bool)>> {
        let o = r.object(a).ok_or_else(|| anyhow!("no armature '{a}'"))?;
        let data = doc.armature(o.data.as_deref().unwrap_or(""))?;
        let deforms: HashMap<&str, bool> = data.bones.iter().map(|b| (b.name.as_str(), b.use_deform)).collect();
        Ok(o.pose.iter().flat_map(|p| &p.bones).map(|b| (b.name.as_str(), deforms.get(b.name.as_str()).copied().unwrap_or(false))).collect())
    };
    let surfaces: Vec<Result<Option<Track>>> = tracks.par_iter().map(|&(o, moves)| {
        let name = o.name.as_str();
        let ob = id(name)?;
        let sk = r.shape_keys(o);
        let bends = moves != Moves::Still || sk.is_some();
        let track = |surface| Ok(Some(Track { name, id: ob, surface, bends }));
        let held = captured.meshes.get(name);
        let mut new = Vec::new();
        if sc.mesh_handed(ob) || held.is_none() {
            let m = sc.drawn_mesh(ob).with_context(|| format!("lit mesh '{name}': in no part, and no stage made it"))?;
            let reads = reads_of(o);
            match held.filter(|(_, rec, _)| moves == Moves::Still && !rec["geom"].is_null()).and_then(|(lit, rec, _)| added(lit, rec, &m, &reads)) {
                Some(a) => new = a,
                None => {
                    let bones = match moves {
                        Moves::Skinned(a) => Some(bones_of(a)?),
                        _ => None,
                    };
                    return match draw(name, &m, &rest[name], &reads, slots_of(o).len(), sk, bones.as_deref())? {
                        Some(d) => track(Surface::Drawn(Box::new(d))),
                        None => Ok(None),
                    };
                }
            }
        }
        let (lit, rec, _) = held.expect("drawn above without one");
        let kind = if moves == Moves::Still { "static" } else { "skinned" };
        ensure!(rec["kind"] == kind, "lit mesh '{name}': {kind} in the scene, {} in its part", rec["kind"]);
        if rec["geom"].is_null() {
            return Ok(None);
        }
        track(Surface::Captured { lit, rec, added: new })
    }).collect();
    let mut kept: Vec<Track> = Vec::with_capacity(surfaces.len());
    let mut of_track: Vec<(&mkr_rig::scene::Object, Moves)> = Vec::new();
    for (s, &(o, moves)) in surfaces.into_iter().zip(&tracks) {
        let Some(s) = s? else { continue };
        if let (Moves::Skinned(_), Surface::Captured { rec, .. }) = (moves, &s.surface)
            && rec["geom"]["attributes"].get("joints").is_none()
        {
            left.insert(s.name, rec["why"].as_str().unwrap_or("its weights do not pack").to_owned());
            continue;
        }
        if let Surface::Drawn(d) = &s.surface
            && let Some(Err(why)) = &d.skin
        {
            left.insert(s.name, why.clone());
            continue;
        }
        of_track.push((o, moves));
        kept.push(s);
    }
    let tracks = kept;

    // ------------------------------------------------------------------------------------------------ the document
    let mut at = Places::default();
    let shots = r.table("mk_shots");
    let freezes = r.table("mk_freeze");
    let medium = r.table("mk_medium");
    let or_list = |v: &Value| if v.is_null() { json!([]) } else { v.clone() };
    let cams = shot_cameras(&r, &shots);

    let exported: Vec<_> = plain.iter().copied().filter(|o| !o.hide_viewport && (rest.contains_key(&o.name))).collect();
    let mut arms: BTreeSet<&str> = exported.iter().filter_map(|o| r.armature_of(o)).collect();
    arms.extend(of_track.iter().filter_map(|(_, m)| if let Moves::Skinned(a) = m { Some(*a) } else { None }));
    let armatures: Vec<Value> = arms.iter().map(|a| {
        let bones = r.object(a).and_then(|o| o.pose.as_ref()).map_or(&[][..], |p| &p.bones);
        json!({"name": a, "bones": bones.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), "offset": at.next()})
    }).collect();
    let (mut nodes, mut morphs) = (Vec::new(), Vec::new());
    for o in &exported {
        let arm = r.armature_of(o);
        let space = if arm.is_some() { vertex_space(&rest[&o.name], &at_first(o)) } else { "local" };
        nodes.push(json!({"name": o.name, "vertices": space, "frames": n, "offset": at.next(), "armature": arm}));
        if let Some(sk) = r.shape_keys(o).filter(|k| k.blocks.len() > 1) {
            morphs.push(json!({"name": o.name, "count": sk.blocks.len() - 1, "offset": at.next()}));
        }
    }
    let mut cameras = Vec::new();
    for c in &cams {
        cameras.push(camera_record(&r, c, at.next(), at.next())?);
    }
    let by_frame: Vec<Value> = looks.iter().filter(|o| how[o.name.as_str()] == Ok("by_frame"))
        .map(|o| json!({"name": o.name, "materials": slots_of(o), "geoms": [], "frames": vec![-1; n]})).collect();

    let known = |m: &str| materials.get_key_value(m).map(|k| *k.0).ok_or_else(|| anyhow!("material '{m}' has no record: no part made it and no stage"));
    // the materials of what is lit, in the order it is met
    let mut lit_mats: Vec<&str> = Vec::new();
    let mut met: HashSet<&str> = HashSet::new();
    for o in of_track.iter().map(|x| x.0).chain(flex.iter().map(|x| x.0)).chain(over.iter().copied()) {
        for m in slots_of(o).into_iter().flatten() {
            let m = known(&m)?;
            if met.insert(m) {
                lit_mats.push(m);
            }
        }
    }
    let doc_of = |m: &str| materials.get(m).copied().ok_or_else(|| anyhow!("material '{m}' has no record: no part made it and no stage"));
    let keys_of = |kind: &'static str, name: &str, d: &Value| -> Vec<Keyed> {
        let own: Owner = (kind, name, false);
        if kind == "node_groups" { keyed(&r, &[own], d) } else { keyed(&r, &[(kind, name, true), own], d) }
    };
    let record = |kind: &'static str, name: &str, d: &Value| -> Value {
        let mut m = d.as_object().cloned().unwrap_or_default();
        m.shift_remove("images");
        m.insert("anim".into(), json!([]));
        keys_of(kind, name, d).iter().for_each(|k| k.apply(&mut m, &first.slots, n));
        m.into()
    };
    let mat_docs: Vec<(String, Value)> = lit_mats.par_iter().map(|m| Ok(((*m).to_owned(), record("materials", m, doc_of(m)?)))).collect::<Result<_>>()?;
    let mut world = records.world.clone();
    if let Some(w) = &mut world {
        let name = w["name"].as_str().unwrap_or("").to_owned();
        *w = record("worlds", &name, &w.clone());
    }
    let world_tree = records.world.as_ref().filter(|w| !w["tree"].is_null());
    let reach = groups.reach(lit_mats.iter().map(|m| materials[m]).chain(world_tree));
    let group_docs: Vec<(String, Value)> = reach.groups.iter().filter_map(|g| Some((g.to_string(), record("node_groups", g, groups.of.get(g)?)))).collect();

    let image_of = |n: &str| handed_images.get(n).copied().or_else(|| captured.images.get(n).map(|x| x.0));
    let mut look_mats: Vec<Vec<&str>> = Vec::with_capacity(looks.len());
    let mut wb: Map<String, Value> = Map::new();
    let mut look_records = Vec::with_capacity(looks.len());
    for o in &looks {
        let slots: Vec<&str> = slots_of(o).iter().flatten().map(|m| known(m)).collect::<Result<_>>()?;
        let mut distinct = slots.clone();
        let mut seen = HashSet::new();
        distinct.retain(|m| seen.insert(*m));
        // a text's own object has no slots, its tree gives them
        let slots = if job.words.contains_key(&o.name) { Vec::new() } else { slots };
        let graph = |m: &str| materials.get(m).filter(|d| on(&d["settings"]["use_nodes"]));
        let mut names = slots;
        names.extend(distinct.iter().filter(|m| graph(m).is_some_and(|d| !d["tree"].is_null())));
        for m in &names {
            if !wb.contains_key(*m) {
                wb.insert((*m).to_owned(), groups.workbench(doc_of(m)?, &image_of));
            }
        }
        let (collections, props) = r.sorted_by(o);
        let shadow = captured.objects.get(o.name.as_str()).and_then(|c| c["shadow"].as_bool()).unwrap_or(true);
        look_records.push(json!({
            "name": o.name, "type": o.kind, "collections": collections, "props": props, "text": is_text(o),
            "soft": distinct.iter().filter_map(|m| graph(m)).any(|d| soft(d)), "materials": names, "shadow": shadow,
            "baked": null, "shows": [],
        }));
        look_mats.push(names);
    }

    let tints = tints(&shots, &medium);
    let rings = r.table("mk_rings");
    ensure!(list(&rings["rings"]).iter().all(|x| x["center"]["mode"] == "frame"), "a [[ring]] centred on a point is not baked (point rings)");

    let base = |o: &mkr_rig::scene::Object, kind: &str, why: Option<&str>| -> Map<String, Value> {
        let rec = json!({
            "name": o.name, "kind": kind, "materials": null, "visible": read::visible(o), "aspect": o.custom.0.get("mk_aspect").map(Val::to_json),
            "object": read::object_record(o), "object_attrs": {}, "instance": null, "shown": null, "matrix": null, "armature": null,
            "dqs": false,
        });
        let Value::Object(mut m) = rec else { unreachable!() };
        if let Some(w) = why {
            m.insert("why".into(), w.into());
        }
        for k in ["vertices", "attributes", "triangles", "slots", "morphs", "bend", "by_frame"] {
            m.insert(k.into(), Value::Null);
        }
        m.insert("record".into(), o.name.as_str().into());
        m
    };
    let mut lit_meshes: Vec<Value> = Vec::new();
    for (tr, (o, moves)) in tracks.iter().zip(&of_track) {
        let mut m = base(o, if let Moves::Skinned(_) = moves { "skinned" } else { "static" }, None);
        m["materials"] = json!(slots_of(o));
        if let Moves::Skinned(a) = moves {
            m["armature"] = (*a).into();
        }
        m["object_attrs"] = tr.surface.object_reads().into_iter().map(|k| (k, json!({"offset": at.next(), "frames": n}))).collect::<Map<_, _>>().into();
        m["matrix"] = json!({"offset": at.next(), "frames": n});
        let can = tr.surface.morphs();
        if !can.is_empty() && r.shape_keys(o).is_some() {
            m["morphs"] = json!({"names": can.iter().map(|x| &x.1).collect::<Vec<_>>(), "deltas": 0, "values": at.next()});
        }
        lit_meshes.push(m.into());
    }
    for (o, why) in &flex {
        let mut m = base(o, "by_frame", Some(why));
        let mut mats = slots_of(o);
        let mut seen = HashSet::new();
        mats.retain(|x| seen.insert(x.clone()));
        m["materials"] = json!(mats);
        m["by_frame"] = json!({"geoms": [], "frames": vec![-1; n]});
        m["matrix"] = json!({"offset": at.next(), "frames": n});
        lit_meshes.push(m.into());
    }
    let (mut points, points_error) = match crate::points::points(job.cut, frame0, n) {
        Ok(p) => (p, Value::Null),
        Err(e) => (Map::new(), format!("{e:#}").into()),
    };
    points.values_mut().for_each(|p| p["offset"] = at.next().into());
    let mut lit_lights = Vec::new();
    for o in &lights {
        let l = sc.get::<mk_scene::Light>(o.data.as_deref().unwrap_or(""))?;
        let p = &sc[l].props.0;
        let kind = p.get("type").and_then(Val::as_str).unwrap_or("");
        lit_lights.push(json!({
            "name": o.name, "type": kind, "shape": p.get("shape").filter(|_| kind == "AREA").map(Val::to_json),
            "use_shadow": p.get("use_shadow").map(Val::to_json), "visible": read::visible(o),
            "aspect": o.custom.0.get("mk_aspect").map(Val::to_json), "props": sc.light_record(l)?, "frames": n, "offset": at.next(),
        }));
    }
    let lit_cams: Map<String, Value> = cams.iter()
        .map(|c| Ok(((*c).to_owned(), json!({"type": camera(&r, c)?.str("type")?, "offset": at.next()})))).collect::<Result<_>>()?;
    let mut mats: Map<String, Value> = mat_docs.into_iter().collect();
    let mut group_docs: Map<String, Value> = group_docs.into_iter().collect();
    let anims = |d: &mut Value, at: &mut Places| d["anim"].as_array_mut().into_iter().flatten().for_each(|a| a["offset"] = at.next().into());
    mats.values_mut().for_each(|d| anims(d, &mut at));
    world.iter_mut().for_each(|w| anims(w, &mut at));
    group_docs.values_mut().for_each(|d| anims(d, &mut at));
    let node_objects: Map<String, Value> = reach.objects.iter().map(|o| ((*o).to_owned(), json!({"offset": at.next(), "frames": n}))).collect();
    let mut settings = Map::new();
    for (o, _) in &flex {
        let s = read::render_settings(doc, o)?;
        if !s.is_empty() {
            settings.insert(o.name.clone(), json!(s));
        }
    }
    let sorted: Map<String, Value> = of_track.iter().map(|x| x.0).chain(flex.iter().map(|x| x.0)).chain(over.iter().copied())
        .filter(|o| !how.contains_key(o.name.as_str()))
        .map(|o| { let (c, p) = r.sorted_by(o); (o.name.clone(), json!({"collections": c, "props": p})) }).collect();
    let mut view = records.view.clone();
    let (vt, lt) = (tables::of(&view)?, tables::looks()?);
    view["lut"] = json!({"file": "view_lut.bin", "n": vt.rec["n"], "lo": vt.rec["lo"], "hi": vt.rec["hi"]});
    (view["zero"], view["floor"]) = (vt.rec["zero"].clone(), vt.rec["floor"].clone());
    let mut files = BTreeMap::from([("view_lut.bin".to_owned(), vt.values.clone()), ("looks_lut.bin".to_owned(), lt.values.clone())]);
    let spans = spans(&r, &view, (frame0, frame0 + n as i64 - 1), &mut files)?;
    if !spans.is_empty() {
        view["spans"] = spans.into();
    }
    if !over.is_empty() {
        files.insert("screen_lut.bin".to_owned(), lt.values.clone());
    }
    let looks_lut = json!({"file": "looks_lut.bin", "n": lt.rec["n"], "lo": lt.rec["lo"], "hi": lt.rec["hi"], "zero": lt.rec["zero"], "floor": lt.rec["floor"]});

    let cut = cut(&shots, job);
    let (check, fit) = bend_frames(n);
    let mut out = json!({
        "version": 5, "fps": job.fps, "frame0": frame0, "frames": n, "duration": job.duration, "glb": "scene.glb",
        "outputs": job.outputs.iter().map(|(n, s)| json!({"name": n, "size": s})).collect::<Vec<_>>(),
        "cut": cut, "shots": or_list(&shots), "freezes": or_list(&freezes), "armatures": armatures, "nodes": nodes, "shown": [],
        "morphs": morphs, "cameras": cameras, "by_frame": by_frame, "objects": [],
        "blocks": blocks.iter().map(|(n, why)| json!({"name": n, "why": why, "shows": []})).collect::<Vec<_>>(),
        "materials": null, "rings": {"table": if on(&rings) { rings.clone() } else { Value::Null }, "points": {}, "errors": {}},
        "workbench": records.workbench, "screen": over.len(), "medium": or_list(&medium), "looks": {"tints": [], "lut": &looks_lut},
        "lit": {
            "file": "lit.bin", "view": view, "film": records.film, "render": records.render, "eevee": records.eevee, "world": null,
            "lights": lit_lights, "materials": null, "groups": null, "images": {}, "cameras": lit_cams, "objects": node_objects,
            "meshes": null, "left_out": left.iter().map(|(n, why)| json!({"name": n, "why": why, "shows": []})).collect::<Vec<_>>(),
            "records": sorted, "screen": null, "points": points, "points_error": points_error, "render_settings": settings,
            "check": {"frames": check, "fit_frames": fit, "native": true, "meshes": {}},
        },
        "per_frame": [],
    });
    // the large ones are moved, not copied into the literal
    out["materials"] = wb.into();
    out["objects"] = look_records.into();
    out["looks"]["tints"] = tints.iter().map(|(o, p)| json!({"object": o, "prop": p, "offset": at.next()})).collect();
    out["lit"]["world"] = world.unwrap_or(Value::Null);
    out["lit"]["materials"] = mats.into();
    out["lit"]["groups"] = group_docs.into();
    out["lit"]["meshes"] = lit_meshes.into();
    let mut typed: Vec<Typed> = Vec::new();
    let mut untyped: Vec<(&mkr_rig::scene::Object, String)> = Vec::new();
    for &object in &over {
        let reads = reads_of(object);
        let form = match job.words.get(&object.name) {
            Some(w) => Ok(Form::Word(w, reads.keys.into_iter().collect())),
            None if object.kind != "MESH" || is_text(object) => Err("no stage made its letters"),
            None if r.moves(object).0 != Moves::Still || r.shape_keys(object).is_some() => Err("its mesh changes from frame to frame"),
            None => match draw(&object.name, &*sc.drawn_mesh(id(&object.name)?)?, &rest[&object.name], &reads, slots_of(object).len(), None, None)? {
                Some(d) => Ok(Form::Mesh(Box::new(d))),
                None => Err("its mesh has no face"),
            },
        };
        match form {
            Ok(form) => {
                let slots = slots_of(object);
                let first = slots.iter().map(|m| slots.iter().position(|x| x == m).expect("itself at least")).collect();
                typed.push(Typed { object, form, first });
            }
            Err(why) => untyped.push((object, format!("screen type: {why}"))),
        }
    }

    // ------------------------------------------------------------------------------------------------ the walk, the bend fits beside it
    let index = |name: &str| doc.index_of::<Object>(name).ok_or_else(|| anyhow!("no object '{name}'"));
    let mut names: BTreeSet<&str> = looks.iter().chain(&watch).chain(&plain).map(|o| o.name.as_str()).collect();
    names.extend(blocks.iter().map(|b| b.0));
    let names: Vec<&str> = names.into_iter().collect();
    let keys: Vec<usize> = {
        let mut k: Vec<usize> = of_track.iter().filter_map(|(o, _)| r.shape_keys(o))
            .filter_map(|k| doc.index_of::<mkr_rig::scene::ShapeKeys>(&k.name)).collect();
        k.sort_unstable();
        k.dedup();
        k
    };
    let want = Candidates { objects: names.iter().map(|n| index(n)).collect::<Result<_>>()?, shape_keys: keys };
    let bone_names = bone_names(objects.iter().copied());
    let source = |k: usize| held(list(&freezes), frame0 as f64 + k as f64);
    let places = match out["lit"]["points"].as_object() {
        Some(p) => crate::points::places(p, ev, &bone_names, n, job.fps, frame0, source)?,
        None => HashMap::new(),
    };
    let inputs = Inputs {
        anim: Some(ev.anim()),
        points: places,
        bone_names,
        meshes: rest,
        shaped: flex.iter().filter_map(|(o, _)| job.words.get(&o.name).map(|w| (o, w)))
            .map(|(o, w)| Ok((o.name.clone(), crate::letters::maker(&o.name, w, &reads_of(o).keys)?))).collect::<Result<_>>()?,
        ribbons: flex.iter().filter_map(|(o, _)| crate::ribbon::tree(o, |g| groups.of.get(g).copied()).transpose().map(|t| Ok((o.name.clone(), t?))))
            .collect::<Result<_>>()?,
        reads: flex.iter().map(|(o, _)| (o.name.clone(), reads_of(o).keys.into_iter().collect())).collect(),
        columns: flex.iter().filter(|(o, _)| o.modifiers.iter().any(|m| m.kind == "MESH_CACHE"))
            .map(|(o, _)| Ok((o.name.clone(), Arc::new(corner_columns(&o.name, &*sc.drawn_mesh(id(&o.name)?)?, &reads_of(o))?)))).collect::<Result<_>>()?,
        ..Inputs::default()
    };
    let plan = Plan::from_doc(&out, doc, &inputs)?;
    let bending: Vec<MeshJob> = tracks.iter().filter(|t| t.bends).map(|t| {
        let key = captured.meshes.get(t.name).map(|c| c.2).filter(|k| !k.is_empty() && !sc.mesh_handed(t.id));
        MeshJob { name: t.name.into(), mesh: inputs.meshes[t.name].clone(), key: key.map(str::to_owned) }
    }).collect();
    let fits = bend::Job {
        fit_frames: fit.iter().map(|&k| source(k)).collect(),
        check_frames: check.iter().map(|&k| source(k)).collect(),
        meshes: bending,
        store: job.fits.clone(),
    };
    times.records = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let ((walked, fitted), lettered) = rayon::join(|| rayon::join(
        || -> Result<Walked> {
            if plan.freezes.is_empty() {
                let s = job.clip.then(|| Searcher::new(doc, &inputs, ev, &plan.outputs)).transpose()?;
                return rows(&plan, doc, ev, &mut out, Some(&want), s);
            }
            let frozen = Frozen::new(ev, doc, ev.anim().slots(), plan.freezes.clone())?;
            let s = job.clip.then(|| Searcher::new(doc, &inputs, &frozen, &plan.outputs)).transpose()?;
            rows(&plan, doc, &frozen, &mut out, Some(&want), s)
        },
        || -> Result<HashMap<String, Done>> {
            let frames: BTreeSet<u64> = fits.fit_frames.iter().chain(&fits.check_frames).map(|f| f.to_bits()).collect();
            let frames: Vec<_> = frames.into_par_iter().map(|f| {
                let mut fr = Frames::new_frame(ev);
                Frames::frame(ev, &mut Frames::state(ev), f64::from_bits(f), &mut fr)?;
                Ok(fr)
            }).collect::<Result<_>>()?;
            fits.meshes.iter().map(|m| m.name.clone()).zip(bend::run(doc, Frames::layout(ev), &fits, &frames))
                .map(|(n, d)| Ok((n, d?))).collect()
        },
    ), || if typed.is_empty() { Ok(Vec::new()) } else { screen::words(ev, &typed, frame0, n) });
    let (mut walked, fitted, lettered) = (walked?, fitted?, lettered?);
    times.walk = t.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------------------------------ what shows
    let t = Instant::now();
    let shows: HashMap<&str, &Vec<[usize; 2]>> = names.iter().copied().zip(&walked.shows).collect();
    let live: HashMap<usize, &Vec<usize>> = want.shape_keys.iter().copied().zip(&walked.live).collect();
    let baked: HashSet<String> = ["nodes", "by_frame"].iter().flat_map(|k| list(&out[*k])).filter_map(|e| e["name"].as_str().map(str::to_owned)).collect();
    let too_big = format!("too big to bake on every frame (over {} MB)", BAKE_BIN_CAP * 4 / 1_000_000);
    for rec in out["objects"].as_array_mut().into_iter().flatten() {
        let name = rec["name"].as_str().unwrap_or("").to_owned();
        let runs = shows.get(name.as_str()).map_or(&[][..], |v| v);
        let (kind, why) = match &how[name.as_str()] {
            Ok(k) if baked.contains(&name) => (Some(*k), None),
            Ok(_) if walked.over.contains(&name) => (None, Some(too_big.as_str())),
            Ok(_) => (None, Some(if runs.is_empty() { "never shows in the clip" } else { "not exported" })),
            Err(why) => (None, Some(why.as_str())),
        };
        rec["baked"] = kind.into();
        rec["shows"] = ranges(runs);
        if let Some(w) = why {
            rec["why"] = w.into();
        }
    }
    for b in out["blocks"].as_array_mut().into_iter().flatten() {
        b["shows"] = ranges(shows.get(b["name"].as_str().unwrap_or("")).map_or(&[][..], |v| v));
    }

    // ------------------------------------------------------------------------------------------------ the static arrays
    let mut layout = Layout::default();
    let of: HashMap<&str, (&Track, &mkr_rig::scene::Object)> = tracks.iter().zip(&of_track).map(|(t, o)| (t.name, (t, o.0))).collect();
    let made: HashMap<&str, &mkr_rig::bakerows::LitPart> = walked.lit.iter().map(|(n, p)| (n.as_str(), p)).collect();
    let mut checks = Map::new();
    let lit = &mut out["lit"];
    let mut lit_recs = lit["meshes"].take();
    let recs = lit_recs.as_array_mut().expect("a list made above");
    for rec in recs.iter_mut().filter(|r| r["kind"] != "by_frame") {
        let name = rec["name"].as_str().unwrap_or("").to_owned();
        let (tr, o) = of[name.as_str()];
        let moving = r.shape_keys(o).and_then(|k| doc.index_of::<mkr_rig::scene::ShapeKeys>(&k.name)).map(|k| live[&k].as_slice());
        let fit = fitted.get(&name);
        ensure!(fit.is_some() || !tr.bends, "lit mesh '{name}': it bends and has no fit");
        let rec = rec.as_object_mut().expect("a record");
        rec["vertices"] = tr.surface.vertices()?.into();
        rec["slots"] = tr.surface.slots();
        tr.surface.put(&mut layout, rec, moving, fit, inputs.meshes.get(&name).map(|m| &**m))?;
        if let Some(f) = fit {
            checks.insert(name, json!({"normal_deg": f.check}));
        }
    }
    let mut paged = false;
    for rec in recs.iter_mut().filter(|r| r["kind"] == "by_frame") {
        let Some(p) = made.get(rec["name"].as_str().unwrap_or("")) else { continue };
        if !paged {
            layout.size = layout.size.next_multiple_of(4096);
            paged = true;
        }
        let from = layout.held(&p.bytes);
        let mut geoms = p.geoms.clone();
        for g in &mut geoms {
            let moved = |s: &mut Value| s["offset"] = (s["offset"].as_u64().unwrap_or(0) as usize + from).into();
            g["attributes"].as_object_mut().into_iter().flatten().for_each(|(_, s)| moved(s));
            moved(&mut g["triangles"]);
        }
        rec["by_frame"] = json!({"geoms": geoms, "frames": p.frames});
        if let Some(o) = r.object(rec["name"].as_str().unwrap_or("")) {
            let slots = slots_of(o);
            rec["materials"] = p.slots.iter().map(|&s| slots.get(s as usize).cloned().flatten()).collect::<Vec<_>>().into();
        }
    }
    let mut rows: Vec<Value> = Vec::new();
    let mut used: HashSet<String> = recs.iter().flat_map(|r| list(&r["materials"])).filter_map(|m| m.as_str().map(str::to_owned)).collect();
    lit["meshes"] = lit_recs;
    if !over.is_empty() {
        let mut meshes: Vec<Value> = Vec::new();
        for (t, f) in typed.iter().zip(&lettered) {
            let from = layout.held(&f.bytes);
            let mut record = f.record.clone();
            record.geoms.iter_mut().for_each(|g| *g = g.relocate(from));
            record.poses.iter_mut().filter(|p| **p >= 0).for_each(|p| *p += from as i64);
            let slots = slots_of(t.object);
            let mut m = base(t.object, "by_frame", Some("screen type"));
            m.shift_remove("object_attrs");
            m["materials"] = f.slots.iter().map(|&s| slots.get(s).cloned().flatten()).collect::<Vec<_>>().into();
            if f.slots.is_empty() {
                m["materials"] = json!([null]);
            }
            m["by_frame"] = json!(record);
            m.insert("show".into(), t.object.custom.0.get("mk_show").map(Val::to_json).into());
            m.insert("knockout".into(), has(t.object, "mk_knockout").into());
            m.insert("negative".into(), has(t.object, "mk_negative").into());
            meshes.push(m.into());
        }
        used.extend(meshes.iter().flat_map(|r| list(&r["materials"])).filter_map(|m| m.as_str().map(str::to_owned)));
        rows = screen::rows(&mut meshes, &mut walked.bin, n)?;
        let mut d = screen::document(&job.outputs, &looks_lut, &lit["view"]["display"], &shots, &medium);
        d["meshes"] = meshes.into();
        d["left_out"] = untyped.iter().map(|(o, why)| json!({
            "name": o.name, "why": why, "aspect": o.custom.0.get("mk_aspect").map(Val::to_json), "show": o.custom.0.get("mk_show").map(Val::to_json),
        })).collect();
        lit["screen"] = d;
    }
    lit["check"]["meshes"] = checks.into();
    let keep = |v: &mut Value, f: &dyn Fn(&str) -> bool| v.as_object_mut().expect("a table").retain(|k, _| f(k));
    keep(&mut lit["materials"], &|m| used.contains(m));
    let reach = groups.reach(lit_mats.iter().filter(|m| used.contains(**m)).map(|m| materials[m]).chain(world_tree));
    keep(&mut lit["groups"], &|g| reach.groups.contains(g));
    keep(&mut lit["objects"], &|o| reach.objects.contains(o));
    let drawn: HashMap<&str, PathBuf> = reach.images.par_iter().filter(|n| !handed_images.contains_key(**n))
        .filter_map(|n| Some((*n, crate::drawn::file(captured.pictures.get(*n)?, &job.drawn))))
        .map(|(n, f)| Ok((n, f?))).collect::<Result<_>>()?;
    let mut images = Map::new();
    for name in &reach.images {
        let folder = captured.images.get(*name).and_then(|x| x.1);
        let mut rec = image_of(name).ok_or_else(|| anyhow!("image '{name}': no part and no stage made it"))?.clone();
        let src = rec.as_object_mut().and_then(|r| r.shift_remove("src"));
        let inside = rec.as_object_mut().and_then(|r| r.shift_remove("project_file"));
        if let Some(f) = rec["file"].as_str().filter(|f| f.starts_with("images/")).map(str::to_owned) {
            let file = src.as_ref().and_then(Value::as_str).map(PathBuf::from).or_else(|| drawn.get(*name).cloned()).or_else(|| Some(folder?.join(&f)))
                .ok_or_else(|| anyhow!("image '{name}': its pixels are in no file"))?;
            rec["file"] = file.to_string_lossy().into();
            rec["packed"] = true.into();
        } else if let Some(f) = inside.as_ref().and_then(Value::as_str) {
            rec["file"] = job.root.join(f).to_string_lossy().into();
        }
        images.insert((*name).to_owned(), rec);
    }
    lit["images"] = images.into();
    out["per_frame"].as_array_mut().into_iter().for_each(|m| m.append(&mut rows));
    let lit = Arc::new(layout.write());
    times.arrays = t.elapsed().as_secs_f64();
    times.total = begun.elapsed().as_secs_f64();
    times.walked = walked.times;
    let forms = match walked.clip {
        Some(_) => listed(doc)?.into_iter().filter_map(|o| inputs.meshes.get_key_value(&doc.objects[o].name)).map(|(n, m)| (n.clone(), m.clone())).collect(),
        None => Vec::new(),
    };
    Ok(Bake { dir: job.dir.clone(), doc: out, bin: Arc::new(walked.bin), lit, files, clip: walked.clip, times, notes: walked.notes, forms })
}
