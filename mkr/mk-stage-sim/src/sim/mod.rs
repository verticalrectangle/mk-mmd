//! sim: secondary motion (hair, ears, tails, skirts, ribbons) solved by [`mkr_solve::strands_solve`] and baked to keys.
//!
//! `[sim.<cast>]` keys:
//! - `families`: chain families to simulate (default: the hair families, ears and tails the rig has);
//! - `params = {family = {...}}`: solver parameters per family: `sag` = [root, tip] deg, `drag`, `zeta`, `radius`,
//!   `radius_max`, `friction`, `wind_drag`, `lateral`, `shear`, `inertia`, `bend_max`;
//! - `colliders = "set" | [...]`: scene collider specs or a `[colliders]` set (docs/design.md: Colliders);
//! - `props = true`: every prop card's colliders too (seats, doors, dash, wheel...); `fingers = true`: finger and palm
//!   capsules of every cast member; `floor = true`: the ground's height in metres (true: z 0, false: no floor);
//! - `wind = {direction, speed, exposure, gust, gust_period, turbulence, scale, seed, carrier = "car"}`: with a carrier the
//!   vehicle's velocity enters the air (`exposure`: the share of its motion the air does not follow); `speed` `[[t, v], ...]`
//!   and `direction` `[[t, x, y, z], ...]` may be keys on clip seconds;
//! - `use_masks = false`, `anchor_free = 0.25`, `substeps = 10`, `settle_s = 1.5`;
//! - `take = 0`: another whole number gives another, equally likely fall of the hair;
//! - `gravity = [[t, scale], ...]`: the world's gravity over time (1 as it is, 0 none: the hair floats);
//! - `loop = false`: a clip that loops: after the run, the frame before clip time 0 takes the state the last frame left and
//!   the clip is simulated again from it, so frame 0's hair goes on from the last frame's.
//!
//! A member whose `[[cast]]` says `physics = "none"` is left out; a table with no keys simulates nothing (the log says so).
//! The whole frame range is simulated (the pre-roll lets the hair settle while the character eases into its pose).
//!
//! Trunks and plain chains are solved first and keyed; then the branches are solved riding the keyed trunks, level by level
//! ([`hair::split_chains`]). Chain bones get LINEAR rotation keys on every frame. The members' passes of a level are one
//! job: one walk reads what all of them read, each pass is given the colliders within its reach ([`hair::Pass`]), and they
//! are solved side by side. A later level reads again only what the keys since moved. A member whose reads another member's
//! keys move (a collider hung on its hair) waits for that member ([`rounds`]).
//!
//! Worn props, with or without a `[sim.<cast>]` table: their cords swing ([`cables`]), their straps move as bands do
//! ([`straps`]).

mod cables;
mod hair;
pub(crate) mod sources;
pub(crate) mod straps;

use anyhow::{Result, anyhow, bail};
pub(crate) use hair::shift_keys;
use hair::{Pass, Simulated, split_chains};
use mk_base::cache::Key;
use mk_base::np::py_round;
use mk_base::npz::{Array, Data as Column};
use mk_base::pyjson::{Repr, to_toml};
use mk_base::families::HAIR_FAMILIES;
use mk_build::tables::floor_z;
use mk_ctx::colliders::Resolver;
use mk_ctx::solve::{Job, Kept, Solved};
use mk_ctx::{Ctx, Report};
use mk_scene::{Interp, KeyOptions, KeyWrite, ObjectId, Request, Scene, Then};
use mkr_solve::geom::{Rig, Source};
use mkr_solve::strands_setup::Input;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use sources::{Bone, Support, Track, ask, tracks, unscaled};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Mutex;

/// The families simulated when a table names none.
fn default_families() -> Vec<String> {
    let mut f: Vec<String> = HAIR_FAMILIES.iter().chain(&["ears", "tail"]).map(|s| s.to_string()).collect();
    f.sort();
    f
}

/// The frames of a window, first and last.
fn within([start, end]: [i64; 2]) -> Vec<f64> {
    (start..=end).map(|f| f as f64).collect()
}

/// The build's frames.
fn frames(ctx: &Ctx) -> usize {
    (ctx.end - ctx.start + 1) as usize
}

fn table(shape: Vec<usize>, v: &[[f64; 3]]) -> Array {
    Array { shape, data: Column::F64(v.as_flattened().to_vec()) }
}

/// An array of a solve as rows.
fn rows<const N: usize>(kept: &Kept, name: &str) -> Result<Vec<[f64; N]>> {
    Ok(kept.solved.array(name)?.f64()?.as_chunks::<N>().0.to_vec())
}

/// The members whose tables ask for it, their colliders where the scene stands.
fn members(ctx: &mut Ctx, report: &mut Report) -> Result<Vec<Simulated>> {
    let mut out: Vec<Simulated> = Vec::new();
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    let mut resolver = Resolver::new();
    for name in names {
        let spec = match ctx.section("sim", &name) {
            None => continue,
            Some(s) if s.is_empty() => {
                ctx.warn(format_args!("sim.{name}: the table is empty, so nothing is simulated (give it keys, or remove it)"));
                continue;
            }
            Some(s) => s.clone(),
        };
        let m = ctx.cast.get(&name).expect("a name of the cast");
        if m.spec.get("physics").and_then(Value::as_str) == Some("none") {
            report.insert(name.clone(), json!({"skipped": "physics = \"none\""}));
            ctx.log(format_args!("sim {name}: skipped, [[cast]] physics = \"none\" gives the member no secondary motion"));
            continue;
        }
        let Some(record) = m.rig.clone() else {
            bail!("sim.{name}: the cast member has no rig.json (register it with mk assets add)")
        };
        let (arm, arm_name) = (m.arm, ctx.sc.name(m.arm).to_owned());
        let mut rig = Rig::deserialize(&*record).map_err(|e| anyhow!("sim.{name}: rig.json: {e}"))?;
        let asked = match spec.get("families").and_then(Value::as_array).filter(|f| !f.is_empty()) {
            Some(f) => f.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
            None => default_families(),
        };
        let families: Vec<String> = asked.iter().filter(|f| rig.chains.iter().any(|c| c.family == **f)).cloned().collect();
        if families.is_empty() {
            ctx.log(format_args!("sim {name}: no chains in families {}", asked.repr()));
            continue;
        }
        let branching: Vec<bool> =
            record["chains"].as_array().into_iter().flatten().map(|c| c["branching"].as_bool().unwrap_or(false)).collect();
        let levels = split_chains(&rig, &branching, &families)?;
        let moved: HashSet<&str> = levels.values().flatten().flat_map(|c| &c.bones).map(String::as_str).collect();
        rig.bodies.retain(|b| b.bone.as_deref().is_none_or(|b| !moved.contains(b)));
        rig.chains.clear();
        let floor = floor_z(&spec.get("floor").and_then(to_toml).unwrap_or(toml::Value::Boolean(true)), &format!("[sim.{name}] floor"))?;
        if out.len() == 1 {
            // the members after the first resolve their colliders (an object's scale and bounds) on the last frame
            ctx.sc.goto(ctx.end as i32)?;
        }
        let mut items = Vec::new();
        for s in collider_specs(ctx, &spec, floor)? {
            items.extend(resolver.resolve(&mut ctx.sc, &s, &arm_name)?);
        }
        report.insert(
            name.clone(),
            json!({"families": families, "colliders": items.len(), "floor_z": floor, "passes": [], "bones": 0}),
        );
        // a loop runs the whole clip twice
        let window = if spec.get("loop") == Some(&Value::Bool(true)) { [ctx.start, ctx.end] } else { ctx.window(&name) };
        out.push(Simulated { name, arm, arm_name, spec, families, levels, rig, items, window });
    }
    Ok(out)
}

/// A member's collider specs: her table's own, every prop card's, every hand's, the floor.
fn collider_specs(ctx: &Ctx, spec: &mk_ctx::Table, floor: Option<f64>) -> Result<Vec<Value>> {
    let mut out: Vec<Value> = Vec::new();
    match spec.get("colliders") {
        Some(Value::String(set)) => {
            let set = ctx.data.get("colliders").and_then(|c| c.get(set)).ok_or_else(|| anyhow!("no collider set {}", set.repr()))?;
            out.extend(set.as_array().into_iter().flatten().cloned());
        }
        Some(Value::Array(own)) => out.extend(own.iter().cloned()),
        _ => {}
    }
    let on = |key: &str| spec.get(key).is_none_or(|v| v.as_bool().unwrap_or(true));
    if on("props") {
        out.extend(ctx.props.values().flat_map(|p| p.colliders()).cloned());
    }
    if on("fingers") {
        out.extend(ctx.cast.values().map(|c| {
            json!({"type": "fingers", "armature": ctx.sc.name(c.arm), "tag": format!("hand:{}", c.name)})
        }));
    }
    out.extend(floor.map(|z| json!({"type": "floor", "z": z})));
    Ok(out)
}

/// The round each member is solved in: two members of which one reads what the other's keys move go one round apart, in the
/// cast's order; the others share round 0.
fn rounds(sc: &Scene, members: &[Simulated]) -> Result<Vec<usize>> {
    if members.len() < 2 {
        return Ok(vec![0; members.len()]);
    }
    let mut support = Support::new(sc);
    let mut all: Vec<(HashSet<Bone>, HashSet<Bone>)> = Vec::new();
    for (i, m) in members.iter().enumerate() {
        let passes = m.levels.keys().map(|&l| Pass::new(i, m, l)).collect::<Result<Vec<_>>>()?;
        all.push((support.of(passes.iter().flat_map(|p| &p.reads)), keyed(m)));
    }
    let mut out: Vec<usize> = Vec::with_capacity(all.len());
    for (i, (reads, keys)) in all.iter().enumerate() {
        let apart = |j: &usize| !reads.is_disjoint(&all[*j].1) || !all[*j].0.is_disjoint(keys);
        out.push((0..i).filter(apart).map(|j| out[j] + 1).max().unwrap_or(0));
    }
    Ok(out)
}

/// The bones a member's sim keys.
fn keyed(m: &Simulated) -> HashSet<Bone> {
    m.levels.values().flatten().flat_map(|c| &c.bones).map(|b| (m.arm_name.clone(), b.clone())).collect()
}

/// Reads these sources on every frame of `window` in one walk; the scene is left where the walk leaves it, on the last of
/// them.
fn walk(ctx: &mut Ctx, sources: Vec<Source>, window: [i64; 2]) -> Result<HashMap<Source, Track>> {
    let mut req = Request::new();
    sources.iter().try_for_each(|s| ask(&ctx.sc, s, &mut req))?;
    if req.is_empty() {
        ctx.sc.goto(window[1] as i32)?;
    }
    let at = within(window);
    let got = ctx.sc.sample(&req, &at, Then::Last)?;
    tracks(&ctx.sc, &got, sources, at.len())
}

/// The key of a hair solve: all the solver reads.
fn hair_key(i: &Input) -> Result<String> {
    let s = &i.spec;
    let code = mk_base::code!(
        "../../../mkr-solve/src/strands_solve.rs",
        "../../../mkr-solve/src/strands_setup.rs",
        "../../../mkr-solve/src/strands_cpu.rs",
        "../../../mkr-solve/src/geom.rs",
        "../../../mkr-solve/src/wind.rs",
        "../../../mkr-solve/src/simd.rs",
    );
    // (not the rig's resting bones: what the solver takes of them is in `head` and `end`)
    let settings = format!(
        "{:?}",
        ((&s.rig.chains, &s.rig.bodies, &s.families, &s.sources, &s.colliders, &s.params, &s.window, s.loop_frame, s.shapes_total),
         (s.frames, s.fps, s.substeps, s.settle_s, s.use_masks, s.anchor_free))
    );
    Ok(Key::new("strands", code)
        .str(&settings)
        .json(&s.wind)?
        .pod(&i.head)
        .pod(&i.end)
        .pod(&i.bone_rest)
        .pod(&i.src_pos)
        .pod(&i.src_quat)
        .pod(&i.rest_rot)
        .pod(&i.rest_pos)
        .pod(i.carrier.as_deref().unwrap_or(&[]))
        .pod(i.gravity.as_deref().unwrap_or(&[]))
        .finish())
}

/// Solves the passes side by side, or takes their results from the cache.
fn solve_hair(ctx: &mut Ctx, jobs: &[Job], inputs: Vec<Input>) -> Result<Vec<Kept>> {
    let inputs: Vec<Mutex<Option<Input>>> = inputs.into_iter().map(|i| Mutex::new(Some(i))).collect();
    ctx.solve_all("strands", jobs, |todo, keep| {
        let mine = todo.iter().map(|&i| inputs[i].lock().unwrap().take().expect("an input is solved once")).collect();
        for (&i, got) in todo.iter().zip(mkr_solve::strands_solve::solve_all(mine)) {
            let got = got.map_err(|e| anyhow!("{}: {e}", jobs[i].tag))?;
            let (f, b) = (got.pen.len(), got.quats.len() / got.pen.len().max(1));
            let quats = Array { shape: vec![f, b, 4], data: Column::F64(got.quats.as_flattened().to_vec()) };
            let arrays = [("quats".to_owned(), quats), ("pen".to_owned(), table(vec![f, 3], &got.pen))].into();
            keep.give(i, Solved { arrays, report: got.report.into() })?;
        }
        Ok(())
    })
}

/// The quaternion product a b (w, x, y, z): the turn b, then a.
fn after(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    mkr_solve::geom::qmul(a, b)
}

/// The turn a bone's own keys give it on every frame of `at` (none where it has no curve).
fn keyed_turns(ctx: &mut Ctx, arm: ObjectId, bone: &str, at: &[f64]) -> Result<Vec<[f64; 4]>> {
    let path = format!("pose.bones[\"{bone}\"].rotation_quaternion");
    let mut out = vec![[1.0, 0.0, 0.0, 0.0]; at.len()];
    for c in 0..4 {
        if let Some(v) = ctx.sc.curve(arm, &path, c as i32, at)? {
            out.iter_mut().zip(v).for_each(|(q, v)| q[c] = v);
        }
    }
    for q in &mut out {
        let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        *q = q.map(|x| x / n);
    }
    Ok(out)
}

/// The solved turns of a pass's bones as curves: path, bone, channel, values. A twitch keyed on a chain bone rides the sim.
fn curves(ctx: &mut Ctx, p: &Pass, quats: &[[f64; 4]]) -> Result<Vec<(String, String, i32, Vec<f64>)>> {
    let (arm, n) = (p.of.arm, p.chains.len());
    let mut twitches: HashMap<usize, Vec<[f64; 4]>> = HashMap::new();
    for (i, b) in p.chains.bones.iter().enumerate() {
        if ctx.cast.get(&p.of.name).is_some_and(|m| m.twitched.contains(b)) {
            twitches.insert(i, keyed_turns(ctx, arm, b, &within(p.of.window))?);
        }
    }
    let turned: HashSet<&str> = match &ctx.sc[arm].pose {
        Some(p) => p.bones.iter().filter(|b| b.rotation_mode == "QUATERNION").map(|b| b.name.as_str()).collect(),
        None => HashSet::new(),
    };
    let other: Vec<&String> = p.chains.bones.iter().filter(|b| !turned.contains(b.as_str())).collect();
    for b in other {
        ctx.sc.set_bone_rotation_mode(arm, b, "QUATERNION")?;
    }
    let bone = |(i, b): (usize, &String)| {
        let mut q: Vec<[f64; 4]> = quats.iter().skip(i).step_by(n).copied().collect();
        if let Some(t) = twitches.get(&i) {
            q.iter_mut().zip(t).for_each(|(q, t)| *q = after(*q, *t));
        }
        mk_ctx::keys::continuous(&mut q);
        let path = format!("pose.bones[\"{b}\"].rotation_quaternion");
        (0..4).map(|c| (path.clone(), b.clone(), c as i32, q.iter().map(|q| q[c]).collect())).collect::<Vec<_>>()
    };
    Ok(p.chains.bones.par_iter().enumerate().flat_map_iter(bone).collect())
}

/// Solves the members' chains level by level and keys them; what each solve was, for the report.
fn hair(ctx: &mut Ctx, members: &[Simulated], report: &mut Report) -> Result<Vec<Value>> {
    let mut solves = Vec::new();
    let mut deepest = vec![0.0f64; members.len()];
    let round = rounds(&ctx.sc, members)?;
    for r in 0..=round.iter().copied().max().unwrap_or(0) {
        let group: Vec<usize> = (0..members.len()).filter(|&i| round[i] == r).collect();
        let mut levels: Vec<usize> = group.iter().flat_map(|&i| members[i].levels.keys().copied()).collect();
        levels.sort_unstable();
        levels.dedup();
        // by window: the members of a project without `[scene] lead` share one
        let mut known: BTreeMap<[i64; 2], HashMap<Source, Track>> = BTreeMap::new();
        for level in levels {
            let own = group.iter().filter(|&&i| members[i].levels.contains_key(&level));
            let passes = own.map(|&i| Pass::new(i, &members[i], level)).collect::<Result<Vec<_>>>()?;
            let windows: BTreeSet<[i64; 2]> = passes.iter().map(|p| p.of.window).collect();
            // each armature's place on her first frame, which the rest frames are read in
            let roots = if windows.iter().all(|w| *w == [ctx.start, ctx.end]) {
                ctx.sc.goto(ctx.start as i32)?;
                passes.iter().map(|p| Ok(unscaled(&ctx.sc.world(p.of.arm)?))).collect::<Result<Vec<_>>>()?
            } else {
                let firsts: Vec<f64> = windows.iter().map(|w| w[0] as f64).collect();
                let mut req = Request::new();
                passes.iter().for_each(|p| _ = req.world(p.of.arm));
                let got = ctx.sc.sample(&req, &firsts, Then::Last)?;
                let root = |p: &Pass| {
                    let i = windows.iter().position(|w| *w == p.of.window).expect("one of them");
                    Ok(unscaled(&got.matrix_world(p.of.arm)?[i]))
                };
                passes.iter().map(root).collect::<Result<Vec<_>>>()?
            };
            for w in windows {
                let own = || passes.iter().filter(|p| p.of.window == w);
                let known = known.entry(w).or_default();
                let mut seen: HashSet<&Source> = known.keys().collect();
                let fresh: Vec<Source> = own().flat_map(|p| &p.reads).filter(|s| seen.insert(s)).cloned().collect();
                if !fresh.is_empty() {
                    known.extend(walk(ctx, fresh, w)?);
                }
            }
            let ready = {
                let ctx: &Ctx = ctx;
                let one = |(p, root): (&Pass, &sources::Frame)| {
                    let (input, near) = p.input(ctx, &known[&p.of.window], root)?;
                    Ok((Job { tag: p.tag(), key: hair_key(&input)? }, input, near))
                };
                passes.par_iter().zip(&roots).map(one).collect::<Result<Vec<_>>>()?
            };
            let (mut jobs, mut inputs, mut near) = (Vec::new(), Vec::new(), Vec::new());
            for (j, i, n) in ready {
                jobs.push(j);
                inputs.push(i);
                near.push(n);
            }
            let solved = solve_hair(ctx, &jobs, inputs)?;
            let mut writes = Vec::new();
            for ((p, kept), near) in passes.iter().zip(&solved).zip(near) {
                writes.push((p.of.arm, within(p.of.window), curves(ctx, p, &rows(kept, "quats")?)?));
                let first = (ctx.frame0 - p.of.window[0]).max(0) as usize;
                let pen = rows::<3>(kept, "pen")?;
                let worst = &mut deepest[p.member];
                *worst = pen[first.min(pen.len())..].iter().fold(*worst, |w, x| w.max(x[0]));
                let said = &kept.solved.report;
                let info = &mut report[&p.of.name];
                let mut pass = json!({
                    "level": level, "chains": p.of.levels[&level].len(), "bones": p.chains.len(), "near": near,
                    "engine": said["engine"], "seconds": said["seconds"]["total"], "timing": said["seconds"], "report": said["report"],
                });
                if said["loop"].is_object() {
                    pass["loop"] = said["loop"].clone();
                }
                info["passes"].as_array_mut().expect("a list").push(pass);
                info["bones"] = (info["bones"].as_u64().unwrap_or(0) + p.chains.len() as u64).into();
                solves.push(json!({
                    "tag": p.tag(), "kind": "strands", "key": kept.key, "hit": kept.hit, "armature": p.of.arm_name,
                    "bones": p.chains.bones, "frame0": ctx.frame0,
                }));
            }
            let keys: Vec<KeyWrite> = writes
                .iter()
                .flat_map(|(arm, at, w)| w.iter().map(move |w| (arm, at, w)))
                .map(|(arm, at, (path, bone, index, values))| KeyWrite {
                    owner: (*arm).into(),
                    path,
                    index: *index,
                    frames: at,
                    values,
                    options: KeyOptions { group: Some(bone.clone()), ..KeyOptions::interp(Interp::Linear) },
                })
                .collect();
            ctx.sc.key_many(&keys)?;
            // what the keys just written move is read again
            let moved: HashSet<Bone> =
                passes.iter().flat_map(|p| p.chains.bones.iter().map(|b| (p.of.arm_name.clone(), b.clone()))).collect();
            let mut support = Support::new(&ctx.sc);
            known.values_mut().for_each(|k| k.retain(|s, _| support.of([s]).is_disjoint(&moved)));
        }
    }
    if ctx.lead.is_some() {
        ctx.sc.goto(ctx.end as i32)?; // where the walks over every frame leave it
    }
    for s in &mut solves {
        // the action the keys went into, made by the first key
        let arm: ObjectId = ctx.sc.get(s["armature"].as_str().unwrap_or(""))?;
        s["action"] = ctx.sc.action_of(arm).map(|a| ctx.sc.name(a)).into();
    }
    for (m, deepest) in members.iter().zip(deepest) {
        report[&m.name]["penetration_mm_max"] = py_round(deepest * 1000.0, 2).into();
        let mut said = report[&m.name].clone();
        said.as_object_mut().expect("a table").remove("passes");
        ctx.log(format_args!("sim {} {said}", m.name));
    }
    Ok(solves)
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    ctx.check_tables("sim")?;
    let mut out = Report::new();
    let members = members(ctx, &mut out)?;
    let mut solves = if members.is_empty() { Vec::new() } else { hair(ctx, &members, &mut out)? };
    let cords = cables::cords(ctx)?;
    let bands = straps::bands(ctx)?;
    if !cords.is_empty() || !bands.is_empty() {
        // one walk reads what the cords and the straps ride
        let mut req = Request::new();
        cords.iter().flat_map(|c| &c.sources).try_for_each(|s| ask(&ctx.sc, s, &mut req))?;
        bands.iter().for_each(|b| b.ask(&mut req));
        let got = ctx.sc.sample(&req, &ctx.frames(), Then::Last)?;
        if !bands.is_empty() {
            let (said, kept) = straps::simulate(ctx, &bands, &got)?;
            out.insert("straps".into(), said.into());
            solves.extend(kept);
        }
        if !cords.is_empty() {
            let (said, kept) = cables::simulate(ctx, &cords, &got)?;
            out.insert("cables".into(), said.into());
            solves.extend(kept);
        }
    }
    if !solves.is_empty() {
        out.insert("solves".into(), solves.into());
    }
    Ok(out)
}
