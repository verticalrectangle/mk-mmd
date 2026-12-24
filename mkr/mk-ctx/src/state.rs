//! A recorded state (`golden/stages/<project>/<NN>_<stage>/`: the scene and what the stages so far left, as the Python
//! build had them) read into a [`Ctx`]: a stage runs from it and its scene is compared with the next recording.
//!
//! Two things are not in a recording: the looks' checks ([`Ctx::look_checks`] is empty: they only warn) and the body a
//! member's moves keep clear of ([`MovePlan`]'s `clear` and `cloth` panic when they are called: the stage that compiles
//! moves again reads the body itself).

use crate::member::{ArmIk, BasePose, HandRig, HeldProp, Member, MovePlan, MoveProp, NeckGrip, Pluck, Seat, Station};
use crate::prop::{Flown, Prop, Set, StrapBand, Vehicle, Worn};
use crate::rig::BoneMap;
use crate::{CameraFacts, CameraReads, Clearance, Ctx, Named, Options, Side, Sides, Table};
use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DMat3, DMat4, DVec3};
use mk_base::npz::{Array, read_npz};
use mk_base::project::Project;
use mk_base::xf::{Matrix4, Quaternion, Vector3};
use mk_build::fretting::{self, Note, Slur, State};
use mk_build::moves::Marks;
use mk_build::strum;
use mk_build::wear::On;
use mk_scene::part::Names;
use mk_scene::{ObjectId, Scene};
use serde_json::{Map, Number, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The context of `project`'s build as recorded in `dir`.
pub fn load(dir: &Path, project: &Path) -> Result<Ctx> {
    let text = std::fs::read(dir.join("state.json")).with_context(|| dir.join("state.json").display().to_string())?;
    let state: Value = serde_json::from_slice(&text)?;
    let mut ctx = Ctx::new(Arc::new(Project::load(project)?), Options::default())?;
    ctx.sc = Scene::read(dir.join("scene"))?;
    ensure!(state.get("$lost").is_none(), "{}: not recorded: {}", dir.display(), state["$lost"]);

    let mut objects = HashMap::new();
    index(&state, &mut objects);
    let r = Rec { sc: &ctx.sc, arrays: read_npz(&dir.join("state.npz"))?, objects };

    let sets = r.named(&state["sets"], |n, o| Ok(Set::new(n, r.id(&o["root"])?, r.table(&o["card"])?)))?;
    let props = r.named(&state["props"], |n, o| r.prop(n, o).with_context(|| format!("prop {n}")))?;
    let cast = r.named(&state["cast"], |n, o| r.member(n, o).with_context(|| format!("member {n}")))?;
    let vehicles = r.named(&state["vehicles"], |_, o| Ok(Vehicle { s: r.floats(&o["s"])?, v: r.floats(&o["v"])?, pos: r.points(&o["pos"])? }))?;
    let flights = r.named(&state["flights"], |_, o| {
        Ok(Flown { pivot: r.id(&o["pivot"])?, frame: r.mat3(&o["R"])?, home: r.mat4(&o["home"])?.into() })
    })?;
    let texts = r.named(&state["texts"], |_, o| r.id(o))?;
    let reads = r.some(&state["shot_samples"], |o| {
        Ok(CameraReads {
            points: r.by_frame(&o["points"], |v| r.vector(v))?,
            mounts: r.by_frame(&o["mounts"], |v| Ok(r.mat4(v)?.into()))?,
            refs: r.table(&o["refs"])?.into_iter().collect(),
        })
    })?;
    let owned = r.some(&state["look_owned"], |o| {
        let names = |v: &Value| anyhow::Ok(items(v)?.iter().filter_map(Value::as_str).map(str::to_owned).collect());
        table(o)?.iter().map(|(k, v)| Ok((k.clone(), names(v)?))).collect()
    })?;
    let states = r.some(&state["camera_states"], |o| {
        table(o)?.iter().map(|(k, v)| Ok((k.clone(), text_of(v)?.to_owned()))).collect::<Result<BTreeMap<_, _>>>()
    })?;
    let facts = r.some(&state["camera_facts"], |o| {
        let list = |k: &str| items(&o[k])?.iter().map(|v| Ok(text_of(v)?.to_owned())).collect::<Result<_>>();
        Ok(CameraFacts { refused: list("refused")?, touched: list("touched")? })
    })?;
    ensure!(state["clip_reach"].is_null(), "a clip search's reach is not read from a recording");
    let aimed = state["camera_targets"].as_array().is_some_and(|l| !l.is_empty());

    let mut data = Vec::new();
    for (k, v) in state["data"].as_object().into_iter().flatten() {
        data.push((k.clone(), r.plain(v)?));
    }
    ensure!(!data.is_empty() || cast.values().all(|m| m.moves.is_none()), "recorded without the tables its moves compiled to: record it again");

    let mut parts: Vec<(PathBuf, Names)> = Vec::new();
    for p in state["merged"].as_array().into_iter().flatten() {
        let of = |kind: &str| p[1][kind].as_object().into_iter().flatten().filter_map(|(a, b)| Some((a.clone(), b.as_str()?.to_owned())));
        parts.push((text_of(&p[0])?.into(), KINDS.iter().map(|&k| (k, of(k).collect())).collect()));
    }

    for (folder, names) in parts {
        ctx.sc.remerge(&folder, names)?;
    }
    owed(&mut ctx.sc, &state["owed"], dir)?;
    for (k, v) in data {
        if v.is_null() {
            ctx.data.remove(&k);
        } else {
            ctx.data.insert(k, v);
        }
    }
    (ctx.sets, ctx.props, ctx.cast, ctx.vehicles, ctx.flights, ctx.texts) = (sets, props, cast, vehicles, flights, texts);
    ctx.camera_reads = reads;
    ctx.look_owned = owned;
    ctx.camera_states = states.unwrap_or_default();
    ctx.camera_facts = facts;
    ctx.camera_aimed = aimed;
    ctx.clip_in_bake = state["clip"] == "bake";
    Ok(ctx)
}

/// Which objects the recorded scene still owes an evaluation: the recording's word. One made before the recorder wrote
/// it (no `owed`) is taken as `MK_STAGE_OWED` says: `nothing`, or (unset) `guess`: every object whose stored values are
/// not those of its frame. The choice is printed, for a proof to show.
fn owed(sc: &mut mk_scene::Scene, v: &Value, dir: &Path) -> Result<()> {
    if v.is_null() {
        let choice = std::env::var("MK_STAGE_OWED").unwrap_or_else(|_| "guess".into());
        match choice.as_str() {
            "nothing" => sc.taken_as_evaluated(),
            "guess" => {}
            _ => bail!("MK_STAGE_OWED={choice}: `nothing` or `guess`"),
        }
        println!("owed an evaluation: {choice} (not recorded in {})", dir.display());
        return Ok(());
    }
    let names = |k: &str| -> Option<Vec<&str>> { v[k].as_array().map(|l| l.iter().filter_map(Value::as_str).collect()) };
    let set = |k: &str| names(k).with_context(|| format!("{}: owed: no '{k}'", dir.display()));
    ensure!(v.get("written").is_some(), "{}: owed: no 'written'", dir.display());
    let (changed, keyed, written) = (set("changed")?, set("keyed")?, names("written"));
    println!("owed an evaluation: {} objects, {} by keys (recorded)", changed.len(), keyed.len());
    sc.resume(&changed, &keyed, written.as_deref())
}

/// The kinds of datablock a merge names.
const KINDS: [&str; 12] = [
    "objects", "armatures", "meshes", "shape_keys", "curves", "cameras", "lights", "actions", "collections", "materials",
    "node_groups", "images",
];

/// The recorded objects by their number, for `{"$ref": n}`.
fn index<'a>(v: &'a Value, out: &mut HashMap<i64, &'a Value>) {
    match v {
        Value::Array(l) => l.iter().for_each(|x| index(x, out)),
        Value::Object(t) => {
            if let (Some(_), Some(n)) = (t.get("$o"), t.get("n").and_then(Value::as_i64)) {
                out.insert(n, v);
            }
            t.values().for_each(|x| index(x, out));
        }
        _ => {}
    }
}

fn table(v: &Value) -> Result<&Table> {
    v.as_object().ok_or_else(|| anyhow!("expected a table: {}", short(v)))
}

fn text_of(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| anyhow!("expected text: {}", short(v)))
}

fn short(v: &Value) -> String {
    v.to_string().chars().take(120).collect()
}

/// A list, a tuple or a set.
fn items(v: &Value) -> Result<&[Value]> {
    let l = v.get("$t").or_else(|| v.get("$s")).unwrap_or(v);
    l.as_array().map(Vec::as_slice).ok_or_else(|| anyhow!("expected a list: {}", short(v)))
}

/// The entries of a dict: by text, or by anything (`$d`).
fn pairs(v: &Value) -> Result<Vec<(Value, &Value)>> {
    if let Some(l) = v.get("$d").and_then(Value::as_array) {
        return Ok(l.iter().map(|p| (p[0].clone(), &p[1])).collect());
    }
    Ok(table(v)?.iter().map(|(k, x)| (Value::from(k.as_str()), x)).collect())
}

fn int(v: &Value) -> Result<i64> {
    v.as_i64().or_else(|| v.as_str()?.parse().ok()).or_else(|| v.as_f64().map(|x| x as i64)).ok_or_else(|| anyhow!("expected a whole number: {}", short(v)))
}

fn finger(v: &Value) -> Result<strum::Pluck> {
    Ok(match text_of(v)? {
        "index" => strum::Pluck::Index,
        "middle" => strum::Pluck::Middle,
        other => bail!("{other}: no plucking finger"),
    })
}

fn pose(v: &Value) -> Result<strum::Pose> {
    let all = [strum::Pose::Hover, strum::Pose::Cross, strum::Pose::Rest];
    let name = text_of(v)?;
    all.into_iter().find(|p| p.name() == name).ok_or_else(|| anyhow!("{name}: no pose of a plucking finger"))
}

struct Rec<'a> {
    sc: &'a Scene,
    arrays: BTreeMap<String, Array>,
    objects: HashMap<i64, &'a Value>,
}

impl<'a> Rec<'a> {
    /// An object's fields, wherever it was recorded; anything else as it is.
    fn fields<'b>(&self, v: &'b Value) -> Result<&'b Value>
    where
        'a: 'b,
    {
        let v = match v.get("$ref").and_then(Value::as_i64) {
            Some(n) => *self.objects.get(&n).ok_or_else(|| anyhow!("object {n} is not in the recording"))?,
            None => v,
        };
        Ok(v.get("$o").map_or(v, |_| &v["fields"]))
    }

    fn some<T>(&self, v: &'a Value, read: impl FnOnce(&'a Value) -> Result<T>) -> Result<Option<T>> {
        if v.is_null() { Ok(None) } else { read(self.fields(v)?).map(Some) }
    }

    /// A dict by name; empty when the stage that makes it has not run.
    fn named<T>(&self, v: &'a Value, read: impl Fn(&'a str, &'a Value) -> Result<T>) -> Result<Named<T>> {
        let mut out = Named::default();
        if !v.is_null() {
            for (k, x) in table(v)? {
                out.insert(k, read(k, self.fields(x)?)?);
            }
        }
        Ok(out)
    }

    fn sides<T>(&self, v: &'a Value, read: impl Fn(&'a Value) -> Result<T>) -> Result<Sides<Option<T>>> {
        let mut out = Sides([None, None]);
        for side in Side::BOTH {
            if let Some(x) = v.get(side.letter()).filter(|x| !x.is_null()) {
                out[side] = Some(read(self.fields(x)?)?);
            }
        }
        Ok(out)
    }

    fn by_frame<T>(&self, v: &'a Value, read: impl Fn(&'a Value) -> Result<T>) -> Result<BTreeMap<String, BTreeMap<i64, T>>> {
        table(v)?.iter().map(|(k, d)| Ok((k.clone(), pairs(d)?.into_iter().map(|(f, x)| Ok((int(&f)?, read(x)?))).collect::<Result<_>>()?))).collect()
    }

    /// A datablock's object.
    fn id(&self, v: &Value) -> Result<ObjectId> {
        let name = v["$id"][1].as_str().or(v.as_str()).ok_or_else(|| anyhow!("expected an object of the scene: {}", short(v)))?;
        self.sc.get(name)
    }

    fn number(&self, v: &Value) -> Result<f64> {
        if let Some(f) = v.get("$f").and_then(Value::as_str) {
            return Ok(f.parse()?);
        }
        v.as_f64().ok_or_else(|| anyhow!("expected a number: {}", short(v)))
    }

    /// The numbers of an array, a vector or a nested list, by rows.
    fn floats(&self, v: &Value) -> Result<Vec<f64>> {
        if let Some(k) = v.get("$a").and_then(Value::as_str) {
            return self.arrays.get(k).ok_or_else(|| anyhow!("array {k} is not in state.npz"))?.f64();
        }
        let mut out = Vec::new();
        for x in items(v.get("v").filter(|_| v.get("$x").is_some()).unwrap_or(v))? {
            if x.is_array() || x.get("$t").is_some() || x.get("$a").is_some() || x.get("$x").is_some() {
                out.extend(self.floats(x)?);
            } else {
                out.push(self.number(x)?);
            }
        }
        Ok(out)
    }

    fn fixed<const N: usize>(&self, v: &Value) -> Result<[f64; N]> {
        let l = self.floats(v)?;
        l.try_into().map_err(|l: Vec<f64>| anyhow!("expected {N} numbers, got {}: {}", l.len(), short(v)))
    }

    fn vector(&self, v: &Value) -> Result<Vector3> {
        Ok(self.fixed::<3>(v)?.into())
    }

    fn quaternion(&self, v: &Value) -> Result<Quaternion> {
        Ok(self.fixed::<4>(v)?.into())
    }

    fn mat4(&self, v: &Value) -> Result<DMat4> {
        Ok(DMat4::from_cols_array(&self.fixed::<16>(v)?).transpose())
    }

    fn mat3(&self, v: &Value) -> Result<DMat3> {
        Ok(DMat3::from_cols_array(&self.fixed::<9>(v)?).transpose())
    }

    fn points(&self, v: &Value) -> Result<Vec<DVec3>> {
        let l = self.floats(v)?;
        ensure!(l.len() % 3 == 0, "expected points: {}", short(v));
        Ok(l.chunks_exact(3).map(DVec3::from_slice).collect())
    }

    fn turns(&self, v: &'a Value) -> Result<Named<Quaternion>> {
        self.named(v, |_, q| self.quaternion(q))
    }

    /// Plain JSON data: tuples, arrays and vectors as lists, as a table or a card holds them.
    fn plain(&self, v: &Value) -> Result<Value> {
        Ok(match v {
            Value::Array(l) => Value::Array(l.iter().map(|x| self.plain(x)).collect::<Result<_>>()?),
            Value::Object(t) if t.keys().next().is_some_and(|k| k.starts_with('$')) => {
                if t.contains_key("$t") || t.contains_key("$s") {
                    return Ok(Value::Array(items(v)?.iter().map(|x| self.plain(x)).collect::<Result<_>>()?));
                }
                if let Some(k) = t.get("$a").and_then(Value::as_str) {
                    let a = self.arrays.get(k).ok_or_else(|| anyhow!("array {k} is not in state.npz"))?;
                    let whole = t["dtype"].as_str().is_some_and(|d| d.starts_with("int") || d.starts_with("uint"));
                    let flat: Vec<Value> = if whole {
                        a.i64()?.into_iter().map(Value::from).collect()
                    } else {
                        a.f64()?.into_iter().map(Value::from).collect()
                    };
                    let shape: Vec<usize> = items(&t["shape"])?.iter().map(|n| Ok(int(n)? as usize)).collect::<Result<_>>()?;
                    return Ok(shape.iter().skip(1).rev().fold(Value::Array(flat), |v, &n| {
                        let Value::Array(l) = v else { unreachable!() };
                        let mut l = l.into_iter();
                        let mut rows = Vec::with_capacity(l.len() / n.max(1));
                        while l.len() > 0 {
                            rows.push(Value::Array(l.by_ref().take(n).collect()));
                        }
                        Value::Array(rows)
                    }));
                }
                if t.contains_key("$x") {
                    return Ok(t["v"].clone());
                }
                if t.contains_key("$f") {
                    // JSON has no such number: serde_json makes null of it, as the project's reader does
                    return Ok(Number::from_f64(self.number(v)?).map_or(Value::Null, Value::Number));
                }
                if let Some(id) = t.get("$id") {
                    return Ok(id[1].clone());
                }
                if t.contains_key("$d") {
                    let key = |k: Value| k.as_str().map_or_else(|| k.to_string(), str::to_owned);
                    return Ok(Value::Object(pairs(v)?.into_iter().map(|(k, x)| Ok((key(k), self.plain(x)?))).collect::<Result<Map<_, _>>>()?));
                }
                bail!("not data: {}", short(v))
            }
            Value::Object(t) => Value::Object(t.iter().map(|(k, x)| Ok((k.clone(), self.plain(x)?))).collect::<Result<Map<_, _>>>()?),
            _ => v.clone(),
        })
    }

    fn table(&self, v: &Value) -> Result<Table> {
        match self.plain(v)? {
            Value::Object(t) => Ok(t),
            _ => bail!("expected a table: {}", short(v)),
        }
    }

    // -------------------------------------------------------------------------------- props
    fn prop(&self, name: &str, o: &'a Value) -> Result<Prop> {
        let mut p = Prop::new(name, self.id(&o["root"])?, self.table(&o["card"])?);
        p.worn = self.some(&o["worn"], |w| {
            let own = |k: &str| self.some(&w[k], |t| self.table(t));
            Ok(Worn {
                cast: text_of(&w["cast"])?.into(),
                entry: own("entry")?,
                over: own("override")?,
                at: self.mat4(&w["T"])?,
                // `false`: unplugged
                cable: if w["cable"].is_object() { own("cable")? } else { None },
                strap: self.some(&w["strap"], |s| self.strap(s))?,
                floor_z: self.some(&w["floor_z"], |z| self.number(z))?,
            })
        })?;
        Ok(p)
    }

    fn strap(&self, s: &Value) -> Result<StrapBand> {
        let on = |k: f64| match k as i64 {
            0 => On::Prop,
            1 => On::Her,
            _ => On::Air,
        };
        let number = |k: &str| self.number(&s[k]);
        Ok(StrapBand {
            object: self.sc.get(text_of(&s["object"])?)?,
            path: self.points(&s["path"])?,
            normals: self.points(&s["normals"])?,
            on: self.floats(&s["kind"])?.into_iter().map(on).collect(),
            under: self.points(&s["under"])?.into_iter().map(|p| (!p.is_nan()).then_some(p)).collect(),
            bones: items(&s["bones"])?.iter().map(|b| Ok(text_of(b)?.to_owned())).collect::<Result<_>>()?,
            weights: self.floats(&s["weights"])?,
            width: number("width")?,
            thick: number("thick")?,
            standoff: number("standoff")?,
            slack: number("slack")?,
            sim: s["sim"].as_bool().context("strap.sim")?,
        })
    }

    // -------------------------------------------------------------------------------- members
    fn member(&self, name: &str, o: &'a Value) -> Result<Member> {
        let arm = self.id(&o["arm"])?;
        let meshes = items(&o["meshes"])?.iter().map(|m| self.id(m)).collect::<Result<_>>()?;
        let bones = Arc::new(BoneMap::read(self.sc, arm));
        let mut m = Member::new(name, self.table(&o["spec"])?, self.id(&o["root"])?, arm, meshes, bones);
        m.rig = self.some(&o["rig"], |r| Ok(Arc::new(self.plain(r)?)))?;
        m.pmx = o["pmx"].as_str().map(PathBuf::from);
        // {} on a member the pose stage has not posed
        let posed = Some(&o["base"]).filter(|b| b.as_object().is_none_or(|b| !b.is_empty())).unwrap_or(&Value::Null);
        m.base = self.some(posed, |b| {
            let chain = |k: &str| self.quaternion(&b["chain"][k]);
            Ok(BasePose {
                spine: self.turns(&b["spine"])?,
                chain: [chain("D2")?, chain("Dn")?, chain("Dh")?],
                center: self.vector(&b["center"])?,
                lower_body: self.quaternion(&b["lower_body"])?,
                feet: self.sides(&b["feet"], |v| self.vector(v))?,
                toes: self.sides(&b["toes"], |v| self.number(v))?,
            })
        })?;
        m.ik = self.sides(&o["ik"], |p| {
            let [target, pole] = items(p)? else { bail!("an arm's goal and pole: {}", short(p)) };
            Ok(ArmIk { target: self.id(target)?, pole: self.id(pole)? })
        })?;
        m.hands = self.sides(&o["hands"], |h| self.hand(h))?;
        m.moves = self.some(&o["moves"], |p| self.moves(p).context("moves"))?;
        m.seat = self.some(&o["seat"], |s| {
            Ok(Seat {
                hip: self.vector(&s["hip"])?,
                facing: self.vector(&s["facing"])?,
                floor_z: self.number(&s["floor_z"])?,
                pelvis: self.number(&s["pelvis"])?,
                back: self.number(&s["back"])?,
                prop: self.some(&s["prop"], |p| Ok(text_of(&p["name"])?.to_owned()))?,
            })
        })?;
        m.necks = self.sides(&o["necks"], |n| self.neck(n).context("neck"))?;
        m.twitched = items(&o["twitched"])?.iter().map(|b| Ok(text_of(b)?.to_owned())).collect::<Result<_>>()?;
        m.carried = self.named(&o["carried"], |_, v| self.vector(v))?;
        Ok(m)
    }

    fn hand(&self, h: &'a Value) -> Result<HandRig> {
        let matrix = |v: &Value| Ok::<Matrix4, anyhow::Error>(self.mat4(v)?.into());
        Ok(HandRig {
            ik: ArmIk { target: self.id(&h["tgt"])?, pole: self.id(&h["pole"])? },
            fore: text_of(&h["fore"])?.into(),
            bend: self.quaternion(&h["bend"])?,
            par_inv: matrix(&h["par_inv"])?,
            ride: self.some(&h["ride_bone"], |b| Ok((text_of(b)?.to_owned(), matrix(&h["ride_set"])?)))?,
            pole_loc: self.vector(&h["pole_loc"])?,
            pole_world: self.vector(&h["pole_w"])?,
            pole_inv: matrix(&h["pole_inv"])?,
            hand: self.table(&h["h"])?,
            back: self.vector(&h["back"])?,
            out_dir: self.vector(&h["out_dir"])?,
            full: pairs(&h["full"])?
                .into_iter()
                .map(|(k, v)| {
                    let [bone, constraint] = items(&k)? else { bail!("a constraint's bone and name: {}", short(&k)) };
                    Ok((text_of(bone)?.to_owned(), text_of(constraint)?.to_owned(), self.number(v)?))
                })
                .collect::<Result<_>>()?,
            pluck: self.some(&h["pluck"], |p| self.pluck(p).context("pluck"))?,
        })
    }

    fn pluck(&self, p: &'a Value) -> Result<Pluck> {
        // {string: {finger: ..}} beside the stations, a string's own
        let of = |key: &str, string: i64| -> Result<&'a Value> {
            let all = pairs(&p[key])?;
            all.into_iter().find(|(s, _)| int(s).is_ok_and(|s| s == string)).map(|e| e.1).ok_or_else(|| anyhow!("{key}: no string {string}"))
        };
        let mut stations = Vec::new();
        for (string, s) in pairs(&p["stations"])? {
            let string = int(&string)?;
            let mut poses = Vec::new();
            for (at, turns) in table(&s["poses"])? {
                // "index.hover"
                let (f, at) = at.split_once('.').ok_or_else(|| anyhow!("{at}: expected a finger and its pose"))?;
                poses.push((finger(&f.into())?, pose(&at.into())?, self.turns(turns)?));
            }
            let mut travel = Vec::new();
            for (f, by) in pairs(of("travel", string)?)? {
                let mut t = strum::TRAVEL;
                for (at, x) in pairs(by)? {
                    t[pose(&at)? as usize] = self.number(x)?;
                }
                travel.push((finger(&f)?, t));
            }
            let mut curves = Vec::new();
            for (f, by) in pairs(of("curves", string)?)? {
                for (at, l) in pairs(by)? {
                    curves.push((finger(&f)?, pose(&at)?, self.floats(l)?));
                }
            }
            let station = Station {
                goal: self.mat4(&s["goal"])?.into(),
                local: self.mat4(&s["local"])?.into(),
                bones: self.turns(&s["bones"])?,
                poses,
                travel,
                curves,
            };
            stations.push((string, station));
        }
        Ok(Pluck { stations, first: int(&p["first"])? })
    }

    fn neck(&self, n: &'a Value) -> Result<NeckGrip> {
        let entry = self.table(&n["entry"])?;
        let strings = entry.get("strings").and_then(Value::as_array).map_or(6, Vec::len);
        let state = |s: &Value| -> Result<State> {
            let [t, fret, chord, travel] = items(s)? else { bail!("a shape in time: {}", short(s)) };
            Ok(State {
                t: self.time(t)?,
                fret: int(fret)?,
                chord: fretting::shape(&self.plain(chord)?, strings)?,
                travel: self.number(travel)?,
            })
        };
        let place = |v: &Value| if v.is_null() { Ok(None) } else { int(v).map(|i| Some(i as usize)) };
        let note = |n: &Value| -> Result<Note> {
            Ok(Note {
                t: self.number(&n["t"])?,
                midi: int(&n["midi"])?,
                string: int(&n["string"])?,
                fret: int(&n["fret"])?,
                position: int(&n["position"])?,
                finger: match &n["finger"] {
                    Value::String(f) => Some(["index", "middle", "ring", "little"].iter().position(|x| x == f).ok_or_else(|| anyhow!("{f}: no finger"))?),
                    v => place(v)?,
                },
                slur: match n["slur"].as_str() {
                    None => None,
                    Some(s) => Some([Slur::Pull, Slur::Hammer].into_iter().find(|x| x.name() == s).ok_or_else(|| anyhow!("{s}: no slur"))?),
                },
                group: place(&n["group"])?,
                held: place(&n["held"])?,
            })
        };
        Ok(NeckGrip {
            prop: text_of(&n["prop"])?.into(),
            states: items(&n["states"])?.iter().map(state).collect::<Result<_>>()?,
            press: self.number(&n["press"])?,
            placed: if n["placed"].is_null() { None } else { Some(items(&n["placed"])?.iter().map(note).collect::<Result<_>>()?) },
            entry,
        })
    }

    fn time(&self, v: &Value) -> Result<Option<f64>> {
        if v.is_null() { Ok(None) } else { self.number(v).map(Some) }
    }

    fn moves(&self, p: &'a Value) -> Result<MovePlan> {
        let body = |what: &'static str| -> Clearance { Arc::new(move |_| panic!("a recorded state has no body to keep clear of ({what}): read it again")) };
        let mut free: Sides<Vec<(f64, f64)>> = Sides::default();
        for side in Side::BOTH {
            for w in items(&p["free"][side.letter()])? {
                let [a, b] = self.fixed(w)?;
                free[side].push((a, b));
            }
        }
        // a frame as its rotation and its place
        let frame = |v: &Value| -> Result<Matrix4> {
            let [turn, at] = items(v)? else { bail!("a frame's rotation and place: {}", short(v)) };
            Ok(DMat4::from_mat3_translation(self.mat3(turn)?, self.fixed::<3>(at)?.into()).into())
        };
        Ok(MovePlan {
            entries: items(&p["entries"])?.iter().map(|e| self.plain(e)).collect::<Result<_>>()?,
            marks: Marks::read(&self.table(&p["marks"])?)?,
            beats: self.floats(&p["beats"])?,
            downbeats: self.floats(&p["downbeats"])?,
            yaw: self.number(&p["yaw"])?,
            clear: body("clear"),
            cloth: body("cloth"),
            winks: self.some(&p["winks"], |w| Ok(Sides([text_of(&w["L"])?.to_owned(), text_of(&w["R"])?.to_owned()])))?,
            props: self.named(&p["props"], |_, o| {
                Ok(MoveProp {
                    card_use: self.table(&o["use"])?,
                    bounds: self.some(&o["bounds"], |b| {
                        Ok((self.fixed::<3>(&b["min"])?.into(), self.fixed::<3>(&b["max"])?.into()))
                    })?,
                    scale: self.number(&o["scale"])?,
                })
            })?,
            free,
            held: self.named(&p["held"], |_, h| {
                Ok(match text_of(&h["bone"])? {
                    "wrist" => HeldProp::Wrist {
                        side: Side::read(text_of(&h["side"])?).context("a held prop's side")?,
                        rel: frame(&h["rel"])?,
                    },
                    _ => HeldProp::Chest { pose: frame(&h["pose"])? },
                })
            })?,
        })
    }
}
