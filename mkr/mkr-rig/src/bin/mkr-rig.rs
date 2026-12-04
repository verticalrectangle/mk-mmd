//! The evaluator's command line.
//!
//! `mkr-rig check SCENE TRUTH [--frames A:B[:STEP]] [--worst N] [--tol 2e-5] [--ik-tol 2e-4] [--far 50]
//! [--far-tol 2e-4] [--ik-far-tol 5e-4] [--strict] [--scope NAME[,NAME..]]`: evaluates the frames (all the truth dump
//! holds, by default) on all cores and compares every kind with Blender's truth dump. Bones and objects that IK moves
//! are compared apart, and so are matrices whose world position is `--far` metres or more from the origin (Blender's
//! 32-bit floats are coarser there: 3e-5 apart at 430 m). Exits 1 when a family is beyond its tolerance. With
//! `--scope` the evaluator is scoped (`eval::Scope::parse`: an armature's name is all its bones, another object's its
//! matrix, `ARMATURE/BONE` one bone) and only the scope's matrices are compared.
//!
//! `mkr-rig time SCENE [--frames A:B[:STEP]] [--threads N] [--scope NAME[,NAME..]]`: evaluation only (the scene's
//! frame range by default); with `--scope`, the scoped evaluator's time beside the whole one's.
//!
//! `mkr-rig bake SCENE SRC_BAKE OUT_BAKE [--bones BONE_NAMES.json] [--meshes DIR] [--remap OLD=NEW]...
//! [--from-truth TRUTH] [--clip] [--cameras NAME[,NAME..]]` (feature `bakerows`): the bake's per-frame rows and by-frame meshes (`bakerows`): the
//! plan read off SRC_BAKE, the frames from the evaluator (or from Blender's truth dump), written into OUT_BAKE beside
//! SRC_BAKE's static files; prints the report with times. `--meshes`: a folder of mesh dumps by object name (the base
//! meshes of mesh caches; with `--clip` every mesh the search may draw); `--remap`: a mesh cache path's prefix OLD read
//! as NEW. `--clip`: the clip stage's search on the same frames (`bakerows::clipwalk`): the `camera_clip` rows from its
//! keys instead of the scene's, and beside OUT_BAKE `clip.json` (the keys `Clip.key` writes into the scene, the
//! stage's report, `Clip.seen`) and `clip.reach.npz` (`Reach.save`'s record). `--cameras`: those shot cameras' rows
//! alone (`Plan::only_cameras`) and the search on their live frames alone; every other row is SRC_BAKE's. Exits 1 on
//! an error.

use std::collections::BTreeMap;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;

use mkr_rig::eval::{Evaluator, Scope};
use mkr_rig::frame::Frame;
use mkr_rig::math::rows_mat4;
use mkr_rig::scene::Scene;
use mkr_rig::truth::{Comparison, Kind, Truth};

const USAGE: &str = "usage:
  mkr-rig check SCENE TRUTH [--frames A:B[:STEP]] [--worst N] [--tol 2e-5] [--ik-tol 2e-4] [--far 50]
                            [--far-tol 2e-4] [--ik-far-tol 5e-4] [--strict] [--scope NAME[,NAME..]]
  mkr-rig time SCENE [--frames A:B[:STEP]] [--threads N] [--scope NAME[,NAME..]]
  mkr-rig bake SCENE SRC_BAKE OUT_BAKE [--bones BONE_NAMES.json] [--meshes DIR] [--remap OLD=NEW]...
               [--from-truth TRUTH] [--clip] [--cameras NAME[,NAME..]]";

struct Args {
    positional: Vec<String>,
    frames: Option<(f64, f64, f64)>,
    worst: usize,
    tol: f64,
    ik_tol: f64,
    far: f64,
    far_tol: f64,
    ik_far_tol: f64,
    strict: bool,
    threads: Option<usize>,
    scope: Option<String>,
}

fn parse(args: &[String]) -> Result<Args> {
    let mut a = Args { positional: Vec::new(), frames: None, worst: 10, tol: 2e-5, ik_tol: 2e-4, far: 50.0, far_tol: 2e-4, ik_far_tol: 5e-4, strict: false, threads: None, scope: None };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| anyhow!("{name} needs a value"));
        match arg.as_str() {
            "--frames" => {
                let v = value("--frames")?;
                let p: Vec<f64> = v.split(':').map(str::parse).collect::<Result<_, _>>().with_context(|| format!("--frames {v}"))?;
                a.frames = Some(match p[..] {
                    [s, e] => (s, e, 1.0),
                    [s, e, step] if step > 0.0 => (s, e, step),
                    _ => bail!("--frames A:B[:STEP], not {v}"),
                });
            }
            "--worst" => a.worst = value("--worst")?.parse()?,
            "--tol" => a.tol = value("--tol")?.parse()?,
            "--ik-tol" => a.ik_tol = value("--ik-tol")?.parse()?,
            "--far" => a.far = value("--far")?.parse()?,
            "--far-tol" => a.far_tol = value("--far-tol")?.parse()?,
            "--ik-far-tol" => a.ik_far_tol = value("--ik-far-tol")?.parse()?,
            "--threads" => a.threads = Some(value("--threads")?.parse()?),
            "--strict" => a.strict = true,
            "--scope" => a.scope = Some(value("--scope")?),
            s if s.starts_with("--") => bail!("unknown option {s}\n{USAGE}"),
            s => a.positional.push(s.to_string()),
        }
    }
    Ok(a)
}

fn frame_list(range: (f64, f64, f64)) -> Vec<f64> {
    let (s, e, step) = range;
    let mut out = Vec::new();
    let mut i = 0.0;
    while s + i * step <= e {
        out.push(s + i * step);
        i += 1.0;
    }
    out
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("check") => parse(&args[1..]).and_then(|a| check(&a)),
        Some("time") => parse(&args[1..]).and_then(|a| time(&a)),
        Some("bake") => {
            return match bake(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("mkr-rig bake: {e:#}");
                    ExitCode::from(1)
                }
            };
        }
        #[cfg(feature = "scenediff")]
        Some("diff") => mkr_rig::scenediff::cli(&args[1..]).map(|code| code == 0),
        #[cfg(feature = "bend")]
        Some("bend") => mkr_rig::bend::cli(&args[1..]),
        _ => Err(anyhow!("{USAGE}")),
    };
    match r {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("mkr-rig: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn print_unsupported(ev: &Evaluator) {
    let mut groups: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for u in ev.unsupported() {
        groups.entry(u.why.as_str()).or_default().push(u.what.as_str());
    }
    println!("unsupported: {} ({} kinds)", ev.unsupported().len(), groups.len());
    for (why, whats) in &groups {
        let shown: Vec<&str> = whats.iter().take(3).copied().collect();
        println!("  {} x {why}: {}{}", whats.len(), shown.join("; "), if whats.len() > 3 { "; ..." } else { "" });
    }
}

fn time(a: &Args) -> Result<bool> {
    let [scene_dir] = &a.positional[..] else { bail!("{USAGE}") };
    let t = Instant::now();
    let scene = Scene::read(scene_dir)?;
    let t_read = t.elapsed().as_secs_f64();
    let s = &scene.scene;
    let frames = frame_list(a.frames.unwrap_or((s.frame_start as f64, s.frame_end as f64, s.frame_step.max(1) as f64)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(a.threads.unwrap_or(0)).build()?;
    let threads = pool.current_num_threads();
    let run = |ev: &Evaluator| -> Result<f64> {
        let t = Instant::now();
        pool.install(|| {
            frames.par_iter().try_for_each_init(
                || (ev.state(), ev.new_frame()),
                |(st, out), &f| ev.eval_with(st, f, out),
            )
        })?;
        Ok(t.elapsed().as_secs_f64())
    };
    let per_frame = |t: f64| 1000.0 * t * threads as f64 / frames.len() as f64;
    let work = |ev: &Evaluator| {
        let ([o, b, t, d], part) = ev.work();
        let store = match part {
            Some((c, g, dr)) => format!("the store's {c} curves, {g} NLA stacks, {dr} drivers"),
            None => "the whole store".into(),
        };
        format!("{o} objects, {b} bones, {t} IK trees, {d} transform drivers; {store}")
    };
    let t = Instant::now();
    let ev = Evaluator::new(&scene, a.strict)?;
    let t_build = t.elapsed().as_secs_f64();
    let t_eval = run(&ev)?;
    print_unsupported(&ev);
    println!("IK trees: {}", ev.ik_trees());
    println!(
        "times: reading {t_read:.3} s, building {t_build:.3} s, evaluating {} frames on {threads} threads {t_eval:.3} s \
         ({:.3} ms a frame a thread): {}",
        frames.len(),
        per_frame(t_eval),
        work(&ev)
    );
    if let Some(names) = &a.scope {
        let t = Instant::now();
        let sc = Evaluator::scoped(&scene, a.strict, &Scope::parse(&scene, names)?)?;
        let t_build = t.elapsed().as_secs_f64();
        let t_scope = run(&sc)?;
        println!(
            "scope {names}: building {t_build:.3} s, evaluating {t_scope:.3} s ({:.3} ms a frame a thread, {:.3} of the whole): {}",
            per_frame(t_scope),
            t_scope / t_eval,
            work(&sc)
        );
    }
    Ok(true)
}

/// A family of compared values, with its tolerance.
struct Family {
    name: &'static str,
    tol: f64,
    c: Comparison,
    /// Of the matrices beyond `tol`: how many, the largest difference in units of the 32-bit spacing (ulp) at the
    /// matrix's world position, where, and the nearest-to-origin world position among them.
    floor: Floor,
    /// Items (a matrix, a camera's fields, a value) compared, and those whose every entry rounded to 32 bits is the
    /// truth's float32, bit for bit.
    bits: [usize; 2],
}

impl Family {
    fn diff(&mut self, kind: Kind, name: &str, frame: f64, ours: &[f64], truth: &[f32]) {
        self.c.diff(kind, name, frame, ours, truth);
        self.bits[0] += 1;
        self.bits[1] += ours.iter().zip(truth).all(|(o, t)| (*o as f32).to_bits() == t.to_bits()) as usize;
    }
}

#[derive(Default)]
struct Floor {
    beyond: usize,
    max_ulps: f64,
    worst: String,
    nearest: f64,
}

/// The spacing of 32-bit floats at `x` (Blender's precision at a world coordinate of that size).
fn ulp32(x: f64) -> f64 {
    let x = (x.abs() as f32).max(f32::MIN_POSITIVE);
    (f32::from_bits(x.to_bits() + 1) - x) as f64
}

impl Floor {
    /// One matrix: ours against Blender's, `world` its world position.
    fn add(&mut self, tol: f64, ours: &[f64; 16], truth: &[f32], world: mkr_rig::math::DVec3, name: &str, frame: f64) {
        let d = ours.iter().zip(truth).map(|(o, t)| (o - *t as f64).abs()).fold(0.0, f64::max);
        if d <= tol {
            return;
        }
        let at = world.abs().max_element();
        let ulps = d / ulp32(at);
        if self.beyond == 0 || at < self.nearest {
            self.nearest = at;
        }
        self.beyond += 1;
        if ulps > self.max_ulps {
            self.max_ulps = ulps;
            self.worst = format!("{name} frame {frame}: {d:.3e} at |world| {at:.1} m (ulp {:.2e})", ulp32(at));
        }
    }
}

fn check(a: &Args) -> Result<bool> {
    let [scene_dir, truth_dir] = &a.positional[..] else { bail!("{USAGE}") };
    let t = Instant::now();
    let scene = Scene::read(scene_dir)?;
    let t_scene = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let truth = Truth::read(truth_dir)?;
    let t_truth = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let scope = a.scope.as_deref().map(|s| Scope::parse(&scene, s)).transpose()?;
    let ev = match &scope {
        Some(s) => Evaluator::scoped(&scene, a.strict, s)?,
        None => Evaluator::new(&scene, a.strict)?,
    };
    // What the scope compares: objects' matrices, bones (`ARMATURE/BONE`).
    let in_scope_object = |name: &str| scope.as_ref().is_none_or(|s| s.objects.iter().chain(&s.armatures).any(|n| n == name));
    let in_scope_bone = |arm: &str, bone: &str| {
        scope.as_ref().is_none_or(|s| s.armatures.iter().any(|n| n == arm) || s.bones.iter().any(|(a, b)| a == arm && b == bone))
    };
    let t_build = t.elapsed().as_secs_f64();
    let layout = ev.layout();
    let n_trees = ev.ik_trees();

    // What of ours each truth value is.
    let objects: Vec<(usize, usize, &str)> = truth
        .objects
        .iter()
        .enumerate()
        .map(|(ti, n)| scene.objects.iter().position(|o| &o.name == n).map(|i| (ti, i, n.as_str())).ok_or_else(|| anyhow!("the scene has no object {n:?}")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|&(_, _, n)| in_scope_object(n))
        .collect();
    // (layout armature, truth armature, per truth bone: our bone, name).
    let mut armatures = Vec::new();
    for (ta, arm) in truth.armatures.iter().enumerate() {
        let la = layout
            .armatures
            .iter()
            .position(|&o| scene.objects[o].name == arm.name)
            .ok_or_else(|| anyhow!("the scene has no armature object {:?}", arm.name))?;
        let pose = scene.objects[layout.armatures[la]].pose.as_ref().unwrap();
        let bones: Vec<(usize, String)> = arm
            .bones
            .iter()
            .map(|b| pose.bones.iter().position(|p| &p.name == b).map(|i| (i, format!("{}/{}", arm.name, b))).ok_or_else(|| anyhow!("armature {:?} has no bone {b:?}", arm.name)))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .zip(&arm.bones)
            .filter(|(_, b)| in_scope_bone(&arm.name, b))
            .map(|(x, _)| x)
            .collect();
        armatures.push((la, ta, bones));
    }
    // (truth key, our key, per truth block: our block, name).
    let mut keys = Vec::new();
    for (tk, k) in truth.shape_keys.iter().enumerate() {
        let i = scene.shape_keys.iter().position(|s| s.name == k.name).ok_or_else(|| anyhow!("the scene has no shape keys {:?}", k.name))?;
        let blocks: Vec<(usize, String)> = k
            .blocks
            .iter()
            .map(|b| scene.shape_keys[i].blocks.iter().position(|x| &x.name == b).map(|j| (j, format!("{}/{b}", k.name))).ok_or_else(|| anyhow!("shape keys {:?} have no block {b:?}", k.name)))
            .collect::<Result<_>>()?;
        keys.push((tk, i, blocks));
    }
    let by_object = |list: &[usize], name: &str| list.iter().position(|&o| scene.objects[o].name == name);
    let cameras: Vec<(usize, usize)> = truth
        .cameras
        .iter()
        .enumerate()
        .map(|(tc, c)| by_object(&layout.cameras, &c.0).map(|i| (tc, i)).ok_or_else(|| anyhow!("the evaluator has no camera {:?}", c.0)))
        .collect::<Result<_>>()?;
    let curves: Vec<(usize, usize)> = truth
        .curves
        .iter()
        .enumerate()
        .map(|(tc, c)| by_object(&layout.curves, &c.0).map(|i| (tc, i)).ok_or_else(|| anyhow!("the evaluator has no curve {:?}", c.0)))
        .collect::<Result<_>>()?;
    let influences: Vec<(usize, usize, String)> = truth
        .influence_keys
        .iter()
        .enumerate()
        .map(|(ti, k)| {
            layout
                .influences
                .iter()
                .position(|i| {
                    let o = &scene.objects[i.object];
                    o.name == k.owner
                        && i.bone.map(|b| o.pose.as_ref().unwrap().bones[b].name.as_str()) == k.bone.as_deref()
                        && match i.bone {
                            Some(b) => o.pose.as_ref().unwrap().bones[b].constraints[i.constraint].name == k.constraint,
                            None => o.constraints[i.constraint].name == k.constraint,
                        }
                })
                .map(|i| (ti, i, k.label()))
                .ok_or_else(|| anyhow!("the evaluator has no animated influence {}", k.label()))
        })
        .collect::<Result<_>>()?;

    // A scope compares its matrices only.
    let (keys, cameras, curves, influences) =
        if scope.is_some() { (Vec::new(), Vec::new(), Vec::new(), Vec::new()) } else { (keys, cameras, curves, influences) };
    let frames: Vec<(usize, f64)> = truth
        .frames
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, f)| a.frames.is_none_or(|(s, e, step)| f >= s && f <= e && ((f - s) / step).fract() == 0.0))
        .collect();
    if frames.is_empty() {
        bail!("no frame of the truth dump is in the range asked");
    }

    let fam = |name, tol| Family { name, tol, c: Comparison::new(a.worst), floor: Floor::default(), bits: [0, 0] };
    // bones 0..4 and objects 4..8: + 2 when IK moves it, + 1 when it is far from the origin.
    let mut fams = [
        fam("bones", a.tol),
        fam("bones far from the origin", a.far_tol),
        fam("bones IK moves", a.ik_tol),
        fam("bones IK moves far from the origin", a.ik_far_tol),
        fam("objects", a.tol),
        fam("objects far from the origin", a.far_tol),
        fam("objects IK moves", a.ik_tol),
        fam("objects IK moves far from the origin", a.ik_far_tol),
        fam("hide_render", 0.0),
        fam("shape keys", a.tol),
        fam("cameras", a.tol),
        fam("curve points", a.tol),
        fam("influences", a.tol),
    ];
    let far = |w: mkr_rig::math::DVec3| (w.abs().max_element() >= a.far) as usize;
    // Objects bit-equal to Blender's matrix: [Blender's arithmetic alone, under a constraint or a bone] x [compared, equal].
    let exact = ev.exact_objects();
    let mut obj_bits = [[0usize; 2]; 2];
    let cams: Vec<bool> = (0..scene.objects.len()).map(|o| layout.cameras.contains(&o)).collect();
    let exact_bones = ev.exact_bones();
    let mut bone_bits = [[0usize; 2]; 2];
    let mut cam_bits = [0usize; 2];
    let pool = rayon::ThreadPoolBuilder::new().build()?;
    let threads = pool.current_num_threads();
    let mut t_eval = 0.0;
    let mut t_cmp = 0.0;
    const CHUNK: usize = 128;
    let template = ev.new_frame();
    // A scene whose frames depend on the ones before (keyed `hide_viewport`) is walked in order by one Frame.
    let in_order = ev.walks_in_order();
    let (mut walker, mut walker_state) = (template.clone(), ev.state());
    if in_order {
        println!("frames walked in order on one thread (an object's keyed hide_viewport)");
    }
    for chunk in frames.chunks(CHUNK) {
        let mut outs: Vec<Frame> = vec![template.clone(); chunk.len()];
        let t = Instant::now();
        if in_order {
            for (out, &(_, f)) in outs.iter_mut().zip(chunk) {
                ev.eval_with(&mut walker_state, f, &mut walker)?;
                out.clone_from(&walker);
            }
        } else {
            pool.install(|| {
                outs.par_iter_mut().zip(chunk).try_for_each_init(|| ev.state(), |st, (out, &(_, f))| ev.eval_with(st, f, out))
            })?;
        }
        t_eval += t.elapsed().as_secs_f64();
        let t = Instant::now();
        for (out, &(fi, frame)) in outs.iter().zip(chunk) {
            for c in fams.iter_mut() {
                c.c.frames += 1;
            }
            for &(la, ta, ref bones) in &armatures {
                let arm = &truth.armatures[ta];
                for (tb, (b, name)) in bones.iter().enumerate() {
                    let m = &out.bones[la][*b];
                    let ours = rows_mat4(m);
                    let t = arm.matrices.item(fi, tb);
                    let world = out.matrix_world[layout.armatures[la]].transform_point3(m.w_axis.truncate());
                    let f = 2 * ev.ik_bones()[la][*b] as usize + far(world);
                    let fm = &mut fams[f];
                    fm.floor.add(fm.tol, &ours, t, world, name, frame);
                    fm.diff(Kind::Bone, name, frame, &ours, t);
                    let k = &mut bone_bits[!exact_bones[la][*b] as usize];
                    k[0] += 1;
                    k[1] += ours.iter().zip(t).all(|(x, y)| (*x as f32).to_bits() == y.to_bits()) as usize;
                }
            }
            for &(ti, o, name) in &objects {
                let f = 4 + 2 * ev.ik_objects()[o] as usize + far(out.matrix_world[o].w_axis.truncate());
                let ours = rows_mat4(&out.matrix_world[o]);
                let t = truth.matrix_world.item(fi, ti);
                let fm = &mut fams[f];
                fm.floor.add(fm.tol, &ours, t, out.matrix_world[o].w_axis.truncate(), name, frame);
                fm.diff(Kind::MatrixWorld, name, frame, &ours, t);
                let eq = ours.iter().zip(t).all(|(x, y)| (*x as f32).to_bits() == y.to_bits()) as usize;
                let k = &mut obj_bits[!exact[o] as usize];
                k[0] += 1;
                k[1] += eq;
                if cams[o] {
                    cam_bits[0] += 1;
                    cam_bits[1] += eq;
                }
                if scope.is_none() {
                    fams[8].diff(Kind::HideRender, name, frame, &[out.hide_render[o] as u8 as f64], &truth.hide_render.frame(fi)[ti..ti + 1]);
                }
            }
            for &(tk, k, ref blocks) in &keys {
                let values = truth.shape_keys[tk].values.frame(fi);
                for (i, (j, name)) in blocks.iter().enumerate() {
                    fams[9].diff(Kind::ShapeKey, name, frame, &[out.shape_keys[k][*j]], &values[i..i + 1]);
                }
            }
            for &(tc, c) in &cameras {
                fams[10].diff(Kind::Camera, &truth.cameras[tc].0, frame, &out.cameras[c], truth.cameras[tc].1.frame(fi));
            }
            for &(tc, c) in &curves {
                let t = truth.curves[tc].1.frame(fi);
                if out.curves[c].len() * 4 != t.len() {
                    bail!("curve {:?}: {} points against Blender's {}", truth.curves[tc].0, out.curves[c].len(), t.len() / 4);
                }
                fams[11].diff(Kind::CurvePoints, &truth.curves[tc].0, frame, out.curves[c].as_flattened(), t);
            }
            for (ti, i, name) in &influences {
                fams[12].diff(Kind::Influence, name, frame, &[out.influences[*i]], &truth.influences.frame(fi)[*ti..*ti + 1]);
            }
        }
        t_cmp += t.elapsed().as_secs_f64();
    }

    println!("{} frames ({} to {}), scene {scene_dir}", frames.len(), frames[0].1, frames[frames.len() - 1].1);
    let mut ok = true;
    for f in fams {
        let r = f.c.report();
        let max = r.max();
        let within = max <= f.tol;
        let verdict = if within {
            format!("within {:.0e}", f.tol)
        } else {
            ok = false;
            format!("BEYOND {:.0e}", f.tol)
        };
        let [n, eq] = f.bits;
        println!(
            "{}: {} values, largest difference {max:.3e}: {verdict}; bit-equal {eq} of {n} ({:.2} %)",
            f.name,
            r.values,
            if n > 0 { 100.0 * eq as f64 / n as f64 } else { 100.0 }
        );
        if f.floor.beyond > 0 {
            println!(
                "  {} beyond {:.0e}, all at |world| >= {:.1} m; the largest is {:.2} ulp of a 32-bit float there ({})",
                f.floor.beyond, f.tol, f.floor.nearest, f.floor.max_ulps, f.floor.worst
            );
        }
        if !within {
            for d in &r.worst {
                println!("    {d}");
            }
        }
    }
    let share = |[n, eq]: [usize; 2]| format!("bit-equal {eq} of {n} matrices ({:.2} %)", if n > 0 { 100.0 * eq as f64 / n as f64 } else { 100.0 });
    println!("objects by Blender's arithmetic alone: {}", share(obj_bits[0]));
    println!("objects under a constraint, a bone or IK: {}", share(obj_bits[1]));
    println!("camera objects: {}", share(cam_bits));
    println!("bones by Blender's arithmetic alone: {}", share(bone_bits[0]));
    println!("bones under a constraint or IK: {}", share(bone_bits[1]));
    let n_ik_bones: usize = ev.ik_bones().iter().map(|a| a.iter().filter(|&&x| x).count()).sum();
    let ik_objects: Vec<&str> =
        ev.ik_objects().iter().enumerate().filter(|&(_, &x)| x).map(|(o, _)| scene.objects[o].name.as_str()).collect();
    println!(
        "IK: {n_trees} trees; they move {n_ik_bones} bones and {} objects{}",
        ik_objects.len(),
        if ik_objects.is_empty() { String::new() } else { format!(" ({})", ik_objects.iter().take(12).copied().collect::<Vec<_>>().join(", ")) }
    );
    print_unsupported(&ev);
    println!(
        "times: reading the scene {t_scene:.3} s, the truth {t_truth:.3} s; building {t_build:.3} s; evaluating {} frames on \
         {threads} threads {t_eval:.3} s ({:.3} ms a frame a thread); comparing {t_cmp:.3} s",
        frames.len(),
        1000.0 * t_eval * threads as f64 / frames.len() as f64
    );
    Ok(ok)
}

#[cfg(not(feature = "bakerows"))]
fn bake(_: &[String]) -> Result<()> {
    bail!("this mkr-rig was built without the feature bakerows")
}

/// `mkr-rig bake SCENE SRC_BAKE OUT_BAKE [--bones BONE_NAMES.json] [--meshes DIR] [--remap OLD=NEW]...
/// [--from-truth TRUTH] [--clip] [--cameras NAME[,NAME..]]`.
#[cfg(feature = "bakerows")]
fn bake(args: &[String]) -> Result<()> {
    use mkr_rig::anim::Animation;
    use mkr_rig::bakerows::{Inputs, Plan, Report, TruthFrames};
    use std::collections::HashMap;

    mkr_rig::bakerows::keep_memory();
    let t_start = Instant::now();
    let (mut pos, mut bones, mut truth_dir, mut meshes, mut remap, mut clip) = (Vec::new(), None, None, None, Vec::new(), false);
    let mut cameras: Option<Vec<String>> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--bones" => bones = Some(it.next().ok_or_else(|| anyhow!("--bones needs a file"))?.clone()),
            "--meshes" => meshes = Some(std::path::PathBuf::from(it.next().ok_or_else(|| anyhow!("--meshes needs a folder"))?)),
            "--remap" => {
                let v = it.next().ok_or_else(|| anyhow!("--remap needs OLD=NEW"))?;
                let (a, b) = v.split_once('=').ok_or_else(|| anyhow!("--remap OLD=NEW, not {v}"))?;
                remap.push((a.to_string(), b.to_string()));
            }
            "--from-truth" => truth_dir = Some(it.next().ok_or_else(|| anyhow!("--from-truth needs a folder"))?.clone()),
            "--clip" => clip = true,
            "--cameras" => {
                let v = it.next().ok_or_else(|| anyhow!("--cameras needs NAME[,NAME..]"))?;
                cameras = Some(v.split(',').map(str::to_string).collect::<Vec<_>>());
            }
            s if s.starts_with("--") => bail!("unknown option {s}\n{USAGE}"),
            s => pos.push(s.to_string()),
        }
    }
    let [scene_dir, src, out] = pos.as_slice() else { bail!("{USAGE}") };
    let t = Instant::now();
    let scene = Scene::read(scene_dir)?;
    let t_scene = t.elapsed().as_secs_f64();
    let names: HashMap<String, HashMap<String, String>> = match &bones {
        Some(f) => serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(f).with_context(|| f.clone())?))
            .with_context(|| f.clone())?,
        None => HashMap::new(),
    };
    // the plan's slots: the property store's order, which the evaluator's own store has too (made alike)
    let t = Instant::now();
    let anim = Animation::new(&scene)?;
    let t_anim = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut inputs = Inputs { anim: Some(&anim), bone_names: names, meshes, remap, ..Inputs::default() };
    mkr_rig::bakerows::read_members_in(std::path::Path::new(src), &mut inputs)?;
    let mut plan = Plan::from_bake(src, &scene, &inputs)?;
    if let Some(c) = &cameras {
        plan = plan.only_cameras(c);
    }
    let t_plan = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (report, source, t_source): (Report, &str, f64) = match &truth_dir {
        Some(d) => {
            let truth = Truth::read(d)?;
            let frames = TruthFrames::new(&truth, &scene, Some(&anim))?;
            let ts = t.elapsed().as_secs_f64();
            (bake_with(&plan, &scene, &inputs, &frames, src.as_ref(), out.as_ref(), clip, cameras.as_deref())?, "truth dump", ts)
        }
        None => {
            let ev = Evaluator::new(&scene, false)?;
            print_unsupported(&ev);
            let ts = t.elapsed().as_secs_f64();
            (bake_with(&plan, &scene, &inputs, &ev, src.as_ref(), out.as_ref(), clip, cameras.as_deref())?, "evaluator", ts)
        }
    };
    println!("frames from the {source}");
    println!(
        "read: scene {t_scene:.2} s, property store {t_anim:.2} s, plan (bake.json) {t_plan:.2} s, frame source {t_source:.2} s"
    );
    println!(
        "compute {:.2} s, {} frames evaluated ({} for the clip alone) (CPU summed over threads: frames {:.2} s, rows {:.2} s, \
         joints' writes {:.2} s, by-frame meshes {:.2} s, storing them {:.2} s); write {:.2} s (of which lit.bin {:.2} s); \
         static copy {:.2} s; bake.bin {} bytes, {} per-frame marks",
        report.compute_s, report.evals, report.extra, report.frames_cpu_s, report.rows_cpu_s, report.joints_write_cpu_s,
        report.by_frame_s, report.by_frame_store_s, report.write_s, report.lit_s, report.copy_s, report.bytes, report.marks
    );
    if let Some((made, share)) = report.cuts {
        println!("frames cut to what each shows: {made} cuts, {:.1} % of the evaluator's steps run", 100.0 * share);
    }
    for f in &report.families {
        println!(
            "  {:28} {:4} arrays: {} per frame, {} held once, {} left out, {} copied",
            f.name, f.arrays, f.per_frame, f.held, f.omitted, f.copied
        );
    }
    let mut why: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (k, w) in &report.copied {
        why.entry(w.as_str()).or_default().push(k.as_str());
    }
    for (w, keys) in why {
        let shown: Vec<&str> = keys.iter().take(8).copied().collect();
        println!("copied from the source bake: {} ({w}): {}{}", keys.len(), shown.join(", "), if keys.len() > 8 { ", ..." } else { "" });
    }
    for n in &report.notes {
        println!("note: {n}");
    }
    if !report.dropped.is_empty() {
        println!("left out (never shown): {}: {}", report.dropped.len(), report.dropped.join(", "));
    }
    println!("total {:.2} s", t_start.elapsed().as_secs_f64());
    Ok(())
}

/// The rows from `frames`, the world held in the plan's freezes (`bakerows::Frozen`); [`walk`] does the rest.
#[cfg(feature = "bakerows")]
fn bake_with<F: mkr_rig::bakerows::Frames>(
    plan: &mkr_rig::bakerows::Plan,
    scene: &Scene,
    inputs: &mkr_rig::bakerows::Inputs,
    frames: &F,
    src: &std::path::Path,
    out: &std::path::Path,
    clip: bool,
    only: Option<&[String]>,
) -> Result<mkr_rig::bakerows::Report> {
    if plan.freezes.is_empty() {
        return walk(plan, scene, inputs, frames, src, out, clip, only);
    }
    let slots = inputs.anim.map_or(&[][..], |a| a.slots());
    let held = mkr_rig::bakerows::Frozen::new(frames, scene, slots, plan.freezes.clone())?;
    walk(plan, scene, inputs, &held, src, out, clip, only)
}

/// The rows from `frames`, in one walk over them; with `clip`, the clip stage's search riding it (the `camera_clip`
/// rows from its keys; `clip.json` and `clip.reach.npz` beside `out`).
#[cfg(feature = "bakerows")]
fn walk<F: mkr_rig::bakerows::Frames>(
    plan: &mkr_rig::bakerows::Plan,
    scene: &Scene,
    inputs: &mkr_rig::bakerows::Inputs,
    frames: &F,
    src: &std::path::Path,
    out: &std::path::Path,
    clip: bool,
    only: Option<&[String]>,
) -> Result<mkr_rig::bakerows::Report> {
    use mkr_rig::bakerows::clipwalk::{Meshes, Searcher};
    use mkr_rig::bakerows::{write, write_with};
    if !clip {
        return write(plan, scene, frames, src, out);
    }
    let t = Instant::now();
    let mut meshes = Meshes::read(scene, inputs.meshes.as_deref())?;
    meshes.add_copies(scene, plan, src)?;
    let searcher = Searcher::new_for(scene, inputs, &meshes, frames, &plan.outputs, only)?;
    let (report, c) = write_with(plan, scene, frames, src, out, Some(searcher))?;
    let c = c.ok_or_else(|| anyhow!("the walk gave back no clip"))?;
    let dir = match out.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    let t_write = Instant::now();
    std::fs::write(dir.join("clip.json"), c.json("clip.reach.npz")).with_context(|| format!("{}", dir.display()))?;
    std::fs::write(dir.join("clip.reach.npz"), c.reach_npz()).with_context(|| format!("{}", dir.display()))?;
    let (tm, n) = (&c.times, c.live.values().map(Vec::len).sum::<usize>());
    println!(
        "clip: {n} searches on {} frames, {} cameras keyed, {} of the bake's cameras' rows from them; report {}",
        c.live.len(),
        c.run.keys.len(),
        report.clip_keyed,
        c.report().text()
    );
    println!(
        "clip times: mesh dumps {:.2} s ({} read), things {:.2} s; riding the walk on {} threads (summed over threads: \
         searches {:.2} s, of which made: {} skinned meshes {:.2} s, {} cached {:.2} s, {} curves {:.2} s, {} ribbons \
         {:.2} s); keys and rows {:.2} s, records {:.2} s; total {:.2} s with the walk",
        meshes.read_s,
        meshes.dumps,
        tm.build_s,
        tm.threads,
        tm.search_cpu_s,
        tm.made[0],
        tm.make_cpu_s[0],
        tm.made[1],
        tm.make_cpu_s[1],
        tm.made[2],
        tm.make_cpu_s[2],
        tm.made[3],
        tm.make_cpu_s[3],
        report.clip_s,
        t_write.elapsed().as_secs_f64(),
        t.elapsed().as_secs_f64()
    );
    Ok(report)
}
