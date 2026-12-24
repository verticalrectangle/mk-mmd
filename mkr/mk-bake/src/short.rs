//! A bake made again where only shot cameras or looks changed: their rows and records take the place of the last bake's,
//! everything else stays as it is.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use mk_base::aside::Aside;
use mk_scene::{Generic, Scene};
use mkr_rig::bakerows::clipwalk::{self, Clip, Searcher};
use mkr_rig::bakerows::{Cutout, Frozen, Inputs, Plan, rows};
use mkr_rig::eval::Scope;
use mkr_rig::clip::walk::{self, Live, Run, Seen, Shot, live};
use serde_json::{Map, Value, json};

use crate::read::{Read, entries, list};
use crate::paper::Paper;
use crate::moved::{self, Keyed, Moved};
use crate::{Bake, Job, folder, forms, screen, whole};

/// What was done and the seconds it took.
pub type Steps = Vec<(&'static str, f64)>;

fn lap(t: &mut Instant) -> f64 {
    let s = t.elapsed().as_secs_f64();
    *t = Instant::now();
    s
}

type Forms = HashMap<String, Arc<mkr_rig::meshcache::Mesh>>;

/// What changed since the last bake of a scene.
pub enum Changed<'a> {
    /// These shot cameras: where they are, their lens, their focus.
    Cameras(&'a [String]),
    /// The looks of shots and windows.
    Looks,
    /// The keys of these properties of props.
    Keys(&'a [Keyed]),
}

/// The shot table without what its looks are.
fn frame_of(shots: &Value) -> Vec<Value> {
    list(shots).iter().map(|e| {
        let mut e = e.clone();
        if let Some(e) = e.as_object_mut() {
            e.shift_remove("styles");
        }
        e
    }).collect()
}

/// The document with nothing in it to walk.
fn bare(doc: &Value) -> Value {
    let Some(top) = doc.as_object() else { return Value::Null };
    let none = |v: &Value| match v {
        Value::Array(_) => json!([]),
        Value::Object(_) => json!({}),
        v => v.clone(),
    };
    let mut out: Map<String, Value> = top.iter().map(|(k, v)| (k.clone(), match k.as_str() {
        "outputs" | "freezes" | "shots" | "cut" => v.clone(),
        "lit" => v.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), if k == "world" { Value::Null } else { none(v) })).collect(),
        _ => none(v),
    })).collect();
    out["looks"] = json!({"tints": []});
    out["rings"] = json!({"points": {}});
    out.into()
}

/// Puts what the cameras' own search found into what the last whole one did.
fn merge(old: &mut Clip, new: Clip) -> Result<()> {
    let mut at = |n: usize| old.names.iter().position(|o| *o == new.names[n]).unwrap_or_else(|| {
        old.names.push(new.names[n].clone());
        old.names.len() - 1
    });
    for (f, seen) in &new.run.frames {
        let (Some(all), Ok(row)) = (old.live.get(f), old.run.frames.binary_search_by_key(f, |r| r.0)) else {
            return Err(anyhow!("frame {f} was not searched by the last bake"));
        };
        let row = &mut old.run.frames[row].1;
        for (l, s) in new.live[f].iter().zip(seen) {
            let i = all.iter().position(|a| a == l).ok_or_else(|| anyhow!("camera '{}' was not live on frame {f} in the last bake", l.camera))?;
            row[i] = *s;
            row[i].who = s.who.map(&mut at);
        }
    }
    for (camera, keys) in new.run.keys {
        if let Some(d) = new.data.get(&camera) {
            old.data.insert(camera.clone(), d.clone());
        }
        match old.run.keys.iter_mut().find(|k| k.0 == camera) {
            Some(k) => k.1 = keys,
            None => old.run.keys.push((camera.clone(), keys)),
        }
    }
    Ok(())
}

/// Brings `last` up to the scene as it stands, of which only `changed` is another. `Some(why)`: it reaches further than
/// that and the whole bake is needed; `last` is then as it was.
pub fn again(sc: &mut Scene, job: &Job, last: &mut Bake, changed: &Changed) -> Result<Option<String>> {
    let begun = Instant::now();
    let new = match remake(sc, job, &mut last.doc, last.bin.len(), last.clip.is_some(), changed, &|_| Ok(HashMap::new()), &mut Vec::new())? {
        Ok(new) => new,
        Err(why) => return Ok(Some(why)),
    };
    if !new.rows.is_empty() {
        Arc::make_mut(&mut last.bin).extend_from_slice(&new.rows);
    }
    if let (Some(new), Some(old)) = (new.clip, &mut last.clip) {
        merge(old, new)?;
    }
    last.times = crate::Times { total: begun.elapsed().as_secs_f64(), ..Default::default() };
    Ok(None)
}

/// [`again`] on the bake in the folder `dir`: its document and clip.json are made anew beside the old, bake.bin gets the new rows at its
/// end (until the document names them nothing does), the rest is not touched. The clip search as it now stands, when the
/// bake had one.
pub fn in_folder(sc: &mut Scene, job: &Job, dir: &Path, changed: &Changed, aside: &mut Aside, steps: &mut Steps) -> Result<std::result::Result<Option<Clip>, String>> {
    let mut clock = Instant::now();
    let read = |p: &Path| -> Result<Value> { serde_json::from_slice(&fs::read(p)?).with_context(|| p.display().to_string()) };
    let (at, bin, clip_at) = (dir.join("bake.json"), dir.join("bake.bin"), dir.join(folder::CLIP));
    if !at.is_file() || !bin.is_file() {
        return Ok(Err("there is no bake yet".into()));
    }
    let text = fs::read(&at)?;
    let mut paper = Paper::read(&text, matches!(changed, Changed::Keys(_))).with_context(|| at.display().to_string())?;
    steps.push(("read", lap(&mut clock)));
    if job.clip && !(clip_at.is_file() && dir.join(forms::NAME).is_file()) {
        return Ok(Err("the last bake left no clip search to go on from".into()));
    }
    let clip = if job.clip { Some(searched(&read(&clip_at)?, &paper.doc)?) } else { None };
    let size = fs::metadata(&bin)?.len() as usize;
    if size % 4 != 0 {
        return Ok(Err("bake.bin was not written to its end".into()));
    }
    steps.push(("last search", lap(&mut clock)));
    let forms = |wanted: &(dyn Fn(&str) -> bool + Sync)| forms::read(&dir.join(forms::NAME), wanted);
    let mut clip = clip;
    let made = match changed {
        Changed::Keys(keyed) => rekeyed(sc, job, &mut paper.doc, size / 4, clip.as_mut(), keyed, &forms, steps)?.map(|rows| New { rows, clip: None }),
        _ => remake(sc, job, &mut paper.doc, size / 4, clip.is_some(), changed, &forms, steps)?,
    };
    let new = match made {
        Ok(new) => new,
        Err(why) => return Ok(Err(why)),
    };
    if !new.rows.is_empty() {
        fs::OpenOptions::new().append(true).open(&bin)?.write_all(bytemuck::cast_slice(&new.rows)).with_context(|| bin.display().to_string())?;
    }
    fs::write(aside.of(&at)?, paper.write()?).with_context(|| at.display().to_string())?;
    steps.push(("write", lap(&mut clock)));
    let Some(mut clip) = clip else { return Ok(Ok(None)) };
    let searched = new.clip.is_some() || matches!(changed, Changed::Keys(_));
    if let Some(new) = new.clip {
        merge(&mut clip, new)?;
    }
    if searched {
        fs::write(aside.of(&clip_at)?, folder::clip_text(&clip)).with_context(|| clip_at.display().to_string())?;
        steps.push(("write search", lap(&mut clock)));
    }
    Ok(Ok(Some(clip)))
}

/// What the last search found, from its clip.json and the bake's shot table.
fn searched(v: &Value, doc: &Value) -> Result<Clip> {
    let size = |o: &str| list(&doc["outputs"]).iter().find(|x| x["name"] == o).map_or([0.0; 2], |x| [0, 1].map(|i| x["size"][i].as_f64().unwrap_or(0.0)));
    let shots: Vec<Shot> = list(&doc["shots"]).iter().map(|e| Shot {
        keyed: [0, 1].map(|i| e["keyed"][i].as_f64().unwrap_or(0.0)),
        cameras: entries(&e["cameras"]).filter_map(|(o, c)| Some(Live { camera: c.as_str()?.to_owned(), size: size(o) })).collect(),
    }).collect();
    let live = live(&shots);
    let mut names: Vec<String> = Vec::new();
    let mut place: HashMap<&str, usize> = HashMap::new();
    let seen = v["seen"].as_object().ok_or_else(|| anyhow!("clip.json holds no frames"))?;
    let mut frames = Vec::with_capacity(live.len());
    for (f, on) in &live {
        let row = (0..on.len()).map(|j| {
            let s = seen.get(&format!("{f},{j}")).ok_or_else(|| anyhow!("clip.json lacks frame {f}"))?;
            let who = s[1].as_str().map(|n| *place.entry(n).or_insert_with(|| {
                names.push(n.to_owned());
                names.len() - 1
            }));
            Ok(Seen { depth: s[0].as_f64(), who, near: None })
        }).collect::<Result<_>>()?;
        frames.push((*f, row));
    }
    let (mut keys, mut data) = (Vec::new(), HashMap::new());
    for k in list(&v["keys"]) {
        let camera = k["camera"].as_str().unwrap_or("").to_owned();
        data.insert(camera.clone(), k["owner"][1].as_str().unwrap_or("").to_owned());
        let of = list(&k["frames"]).iter().zip(list(&k["values"])).filter_map(|(f, x)| Some((f.as_i64()?, x.as_f64()?))).collect();
        keys.push((camera, of));
    }
    Ok(Clip { run: Run { frames, keys, ..Run::default() }, live, names, data, times: Default::default() })
}

/// What a change made: rows to stand from the end of bake.bin on, where the document now names them, and the search of
/// the changed cameras alone.
struct New {
    rows: Vec<f32>,
    clip: Option<Clip>,
}

/// Brings the document `last` of a bake with `base` numbers in bake.bin up to the scene; `Err`: why it cannot be, the
/// document then as it was. `kept`: the meshes the last bake left.
fn remake(sc: &mut Scene, job: &Job, last: &mut Value, base: usize, search: bool, changed: &Changed, kept: &dyn Fn(&(dyn Fn(&str) -> bool + Sync)) -> Result<Forms>, steps: &mut Steps) -> Result<std::result::Result<New, String>> {
    let mut clock = Instant::now();
    let standing = sc.standing();
    let sc = &*sc;
    let ev = standing.evaluator()?;
    let doc = &standing.doc;
    let r = Read::new(doc, ev)?;
    steps.push(("evaluator", lap(&mut clock)));
    let or_list = |v: Value| if v.is_null() { json!([]) } else { v };
    let (shots, medium, freezes, rings) = (or_list(r.table("mk_shots")), or_list(r.table("mk_medium")), or_list(r.table("mk_freeze")), r.table("mk_rings"));
    let no = |why: &str| Ok(Err(why.to_owned()));
    if last["frames"] != job.frames || last["frame0"] != job.frame0 || last["fps"].as_f64() != Some(job.fps) {
        return no("the bake is of other frames");
    }
    if last["freezes"] != freezes {
        return no("the freezes changed");
    }
    if crate::graphs::on(&rings) && last["rings"]["table"] != rings {
        return no("the rings changed");
    }
    if frame_of(&shots) != frame_of(&last["shots"]) {
        return no("the shot table changed in more than its looks");
    }
    let names = match changed {
        Changed::Cameras(names) => names.to_vec(),
        Changed::Looks | Changed::Keys(_) => Vec::new(),
    };
    let there: BTreeSet<&str> = whole::shot_cameras(&r, &shots);
    if let Some(n) = names.iter().find(|n| !there.contains(n.as_str())) {
        return Ok(Err(format!("'{n}' is no camera of the shot table")));
    }

    // a document of what is made again alone; places in it are the ones in the walk's own rows
    let mut part = bare(last);
    let mut at = 0..;
    let mut next = || at.next().unwrap_or(0);
    let mut lit = Map::new();
    for n in &names {
        part["cameras"].as_array_mut().expect("emptied above").push(whole::camera_record(&r, n, next(), next())?);
        lit.insert(n.clone(), json!({"type": whole::camera(&r, n)?.str("type")?, "offset": next()}));
    }
    part["lit"]["cameras"] = lit.into();
    let tints = whole::tints(&shots, &medium);
    let same = list(&last["looks"]["tints"]).iter().map(|t| (t["object"].as_str().unwrap_or(""), t["prop"].as_str().unwrap_or(""))).eq(tints.iter().copied());
    if !same {
        part["looks"]["tints"] = tints.iter().map(|(o, p)| json!({"object": o, "prop": p, "offset": next()})).collect();
    }
    let search = search && !names.is_empty();
    // what never shows while the changed cameras are on is not looked at
    let shows = if search {
        let sizes: Vec<(String, Option<[f64; 2]>)> = job.outputs.iter().map(|(n, s)| (n.clone(), Some(s.map(f64::from)))).collect();
        let on = live(&clipwalk::shots(doc, &sizes)?).into_iter().filter(|(_, c)| c.iter().any(|l| names.contains(&l.camera))).map(|(f, _)| whole::held(list(&freezes), f as f64));
        clipwalk::may_show(doc, ev.anim(), on)?
    } else {
        Vec::new()
    };
    let here: HashSet<&str> = doc.objects.iter().zip(&shows).filter(|x| *x.1).map(|x| x.0.name.as_str()).collect();
    let inputs = Inputs { anim: Some(ev.anim()), ..if search { whole::forms(sc, &r, job.words, &shows, kept(&|n| here.contains(n))?)? } else { Inputs::default() } };
    steps.push(("meshes", lap(&mut clock)));
    let mut walked = None;
    if !names.is_empty() || !same {
        let mut plan = Plan::from_doc(&part, doc, &inputs)?;
        plan.rows_only = true;
        let w = if plan.freezes.is_empty() {
            let s = search.then(|| Searcher::new_for(doc, &inputs, ev, &plan.outputs, Some((&names, &shows)))).transpose()?;
            steps.push(("search set up", lap(&mut clock)));
            rows(&plan, doc, ev, &mut part, None, s)?
        } else {
            let frozen = Frozen::new(ev, doc, ev.anim().slots(), plan.freezes.clone())?;
            let s = search.then(|| Searcher::new_for(doc, &inputs, &frozen, &plan.outputs, Some((&names, &shows)))).transpose()?;
            rows(&plan, doc, &frozen, &mut part, None, s)?
        };
        walked = Some(w);
    }

    // into the last bake: the new rows stand at its end, the ones they replace are no longer named
    steps.push(("walk", lap(&mut clock)));
    let mut new = New { rows: Vec::new(), clip: None };
    if let Some(mut w) = walked {
        new = New { clip: w.clip.take(), rows: w.bin };
        let move_ = |v: &mut Value| *v = (v.as_u64().unwrap_or(0) as usize + base).into();
        let mut gone: BTreeSet<u64> = BTreeSet::new();
        for rec in part["cameras"].as_array_mut().into_iter().flatten() {
            ["offset", "clip_at"].iter().for_each(|k| move_(&mut rec[*k]));
            let old = last["cameras"].as_array_mut().into_iter().flatten().find(|c| c["name"] == rec["name"])
                .ok_or_else(|| anyhow!("camera {} is not in the last bake", rec["name"]))?;
            gone.extend(["offset", "clip_at"].iter().filter_map(|k| old[*k].as_u64()));
            *old = rec.take();
        }
        for (n, rec) in part["lit"]["cameras"].as_object_mut().into_iter().flatten() {
            move_(&mut rec["offset"]);
            gone.extend(last["lit"]["cameras"][n]["offset"].as_u64());
            last["lit"]["cameras"][n] = rec.take();
        }
        if !same {
            gone.extend(list(&last["looks"]["tints"]).iter().filter_map(|t| t["offset"].as_u64()));
            part["looks"]["tints"].as_array_mut().into_iter().flatten().for_each(|t| move_(&mut t["offset"]));
            last["looks"]["tints"] = part["looks"]["tints"].take();
        }
        let marks = last["per_frame"].as_array_mut().ok_or_else(|| anyhow!("a bake without per_frame"))?;
        strike(marks, &gone);
        for m in part["per_frame"].as_array_mut().into_iter().flatten() {
            move_(&mut m[0]);
            marks.push(m.take());
        }
    }
    last["cut"] = whole::cut(&shots, job).into();
    if last["lit"]["screen"].is_object() {
        last["lit"]["screen"]["pass"]["samples"]["looks"] = screen::look_samples(&shots, &medium).into();
    }
    last["shots"] = shots;
    last["medium"] = medium;
    Ok(Ok(new))
}

/// Marks the rows that begin at the places `gone` as nobody's (`-`): they stay in bake.bin, and unmarked bytes there count
/// as part of every picture (mk-film, render/reuse.rs).
pub(crate) fn strike(marks: &mut [Value], gone: &BTreeSet<u64>) {
    for m in marks.iter_mut().filter(|m| m[0].as_u64().is_some_and(|o| gone.contains(&o))) {
        *m = json!([m[0], m[1], "-"]);
    }
}

/// [`remake`] for other keys on some props' properties: the rows of what follows them, and the near ends of the cameras that
/// see it.
#[allow(clippy::too_many_arguments)]
fn rekeyed(sc: &mut Scene, job: &Job, last: &mut Value, base: usize, clip: Option<&mut Clip>, keyed: &[Keyed], kept: &dyn Fn(&(dyn Fn(&str) -> bool + Sync)) -> Result<Forms>, steps: &mut Steps) -> Result<std::result::Result<Vec<f32>, String>> {
    let mut clip = clip;
    let mut clock = Instant::now();
    let standing = sc.standing();
    let sc = &*sc;
    let ev = standing.evaluator()?;
    let doc = &standing.doc;
    let r = Read::new(doc, ev)?;
    steps.push(("evaluator", lap(&mut clock)));
    let no = |why: &str| Ok(Err(why.to_owned()));
    if last["frames"] != job.frames || last["frame0"] != job.frame0 || last["fps"].as_f64() != Some(job.fps) {
        return no("the bake is of other frames");
    }
    let m = match Moved::of(doc, keyed) {
        Ok(m) => m,
        Err(why) => return Ok(Err(why)),
    };
    let shows = clipwalk::may_show(doc, ev.anim(), (0..job.frames).map(|k| (job.frame0 + k as i64) as f64))?;
    if let Some(n) = moved::unknown(doc, last, &m, &shows) {
        return Ok(Err(format!("{n} shows now, and the last bake does not know it")));
    }
    let mut part = bare(last);
    let freezes = Plan::from_doc(&part, doc, &Inputs { anim: Some(ev.anim()), ..Inputs::default() })?.freezes;
    if let Err(why) = moved::records(last, &mut part, &m) {
        return Ok(Err(why));
    }
    let outputs: Vec<(String, Option<[f64; 2]>)> = job.outputs.iter().map(|(n, s)| (n.clone(), Some(s.map(f64::from)))).collect();
    let mine: Vec<bool> = doc.objects.iter().zip(&shows).map(|(o, s)| *s && m.objects.contains(&o.name)).collect();
    steps.push(("what follows", lap(&mut clock)));

    // the search: those things alone, and nearer than what was nearest; where one of them was the nearest, everything
    let mut seen_otherwise = BTreeSet::new();
    let anim = Inputs { anim: Some(ev.anim()), ..Inputs::default() };
    if let Some(clip) = clip.as_deref_mut()
        && doc.objects.iter().zip(&mine).any(|(o, s)| *s && o.kind != "LIGHT" && o.kind != "EMPTY")
    {
        let lost = moved::lost(clip, &m);
        let names: Vec<String> = whole::shot_cameras(&r, &r.table("mk_shots")).into_iter().map(str::to_owned).collect();
        let mut scope = Scope { objects: m.objects.iter().chain(&names).cloned().collect(), ..Scope::default() };
        scope.slots = m.slots(doc, ev.anim());
        scope.slots.extend(camera_slots(doc, ev.anim(), &names));
        let few = Cutout::new(ev, &scope)?;
        let few = Frozen::new(&few, doc, ev.anim().slots(), freezes.clone())?;
        let of = |shows: &[bool]| -> Result<Inputs> {
            let here: HashSet<&str> = doc.objects.iter().zip(shows).filter(|x| *x.1).map(|x| x.0.name.as_str()).collect();
            Ok(Inputs { anim: Some(ev.anim()), ..whole::forms(sc, &r, job.words, shows, kept(&|n| here.contains(n))?)? })
        };
        let inputs = of(&mine)?;
        let s = Searcher::new_on(doc, &inputs, &few, &outputs, |f, l| !lost.contains(&(f, l.camera.clone())), Some(&mine))?;
        seen_otherwise.extend(moved::merge(clip, clipwalk::walked(s, &few)?, true)?);
        steps.push(("search", lap(&mut clock)));
        if !lost.is_empty() {
            let frames: BTreeSet<i64> = lost.iter().map(|l| l.0).collect();
            // and the frames the world is held on
            let shows = clipwalk::may_show(doc, ev.anim(), frames.iter().map(|f| *f as f64).chain(freezes.iter().map(|w| w[0])))?;
            let inputs = of(&shows)?;
            let all = Frozen::new(ev, doc, ev.anim().slots(), freezes.clone())?;
            let s = Searcher::new_on(doc, &inputs, &all, &outputs, |f, l| lost.contains(&(f, l.camera.clone())), Some(&shows))?;
            seen_otherwise.extend(moved::merge(clip, clipwalk::walked(s, &all)?, false)?);
            steps.push(("search where it was nearest", lap(&mut clock)));
        }
        let mut at = 0..;
        for n in &seen_otherwise {
            part["cameras"].as_array_mut().expect("emptied above").push(whole::camera_record(&r, n, at.next().unwrap_or(0), at.next().unwrap_or(0))?);
        }
    }

    let mut plan = Plan::from_doc(&part, doc, &anim)?;
    plan.base = base;
    for c in &mut plan.cameras {
        let keys = clip.as_deref().and_then(|clip| clip.run.keys.iter().find(|k| k.0 == c.name)).ok_or_else(|| anyhow!("camera '{}' has no near end", c.name))?;
        c.clip = Some((0..job.frames).map(|i| walk::clip_start_at(&keys.1, (job.frame0 + i as i64) as f64)).collect::<Result<_>>()?);
    }
    let cameras: Vec<String> = plan.cameras.iter().map(|c| c.name.clone()).collect();
    let mut scope = Scope { objects: m.objects.iter().chain(&cameras).cloned().collect(), ..Scope::default() };
    scope.slots = m.slots(doc, ev.anim());
    scope.slots.extend(camera_slots(doc, ev.anim(), &cameras));
    let few = Cutout::new(ev, &scope)?;
    let few = Frozen::new(&few, doc, ev.anim().slots(), freezes)?;
    let w = rows(&plan, doc, &few, &mut part, None, None)?;
    if let Some(n) = moved::never(&part) {
        return Ok(Err(format!("{n} never shows now")));
    }
    moved::put(last, &mut part, &m)?;
    steps.push(("walk", lap(&mut clock)));
    Ok(Ok(w.bin))
}

/// The slots of what cameras are besides where they stand: their objects' and their data's properties.
fn camera_slots(doc: &mkr_rig::scene::Scene, anim: &mkr_rig::anim::Animation, names: &[String]) -> Vec<usize> {
    let of = doc.objects.iter().filter(|o| names.contains(&o.name));
    let mine: HashSet<(&str, &str)> = of.flat_map(|o| [("objects", o.name.as_str()), ("cameras", o.data.as_deref().unwrap_or(""))]).collect();
    let owner = |i: usize| (doc.anim[i].owner.collection.as_str(), doc.anim[i].owner.name.as_str());
    anim.slots().iter().enumerate().filter(|(_, s)| mine.contains(&owner(s.owner))).map(|s| s.0).collect()
}
