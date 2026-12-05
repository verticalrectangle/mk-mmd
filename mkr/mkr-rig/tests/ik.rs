#![cfg(feature = "ik")]
//! The IK solver against Blender's (`tests/data/ik/*.json`, the synthetic cases `tests/blender/ik_cases.py` writes;
//! `ik_scene_chains`: a project's chains, `ik_cases.py SCENE.blend`, from `$MK_TRUTHDATA/ik`, skipped without it).
//!
//! The aim: every bone within 2e-4 of Blender's matrix and each chain's end within 0.1 mm of Blender's. A case over
//! it passes only when the difference is Blender's own rounding (an armature far from the world's origin: Blender
//! computes the IK goal in world space in 32-bit floats) or the case is a known one ([`KNOWN`], with why); the
//! table of the worst case per kind is printed either way (`cargo test ... -- --nocapture`).
//!
//! `IK_CASES=DIR` reads another folder of cases (`ik_cases.py ... --all DIR`: every chain of the scene);
//! `IK_CASE=NAME` runs one case and prints its matrices; `IK_VERBOSE=1` prints every case.

mod common;

use mkr_rig::ik::{self, Bone, Constraint, Goal, Joint, Pole, RootParent};
use mkr_rig::math::{DMat3, DMat4, DVec3, mat4_rows};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Case {
    name: String,
    kind: Option<String>,
    bones: Vec<CaseBone>,
    root_parent: Option<CaseParent>,
    constraints: Vec<CaseCon>,
    armature_world: [f64; 16],
    expect: String,
}

#[derive(Deserialize)]
struct CaseBone {
    parent: i64,
    rest: [f64; 16],
    length: f64,
    pre: [f64; 16],
    post: [f64; 16],
    lock: [bool; 3],
    limit: [bool; 3],
    min: [f64; 3],
    max: [f64; 3],
    stiffness: [f64; 3],
    stretch: f64,
}

#[derive(Deserialize)]
struct CaseParent {
    rest: [f64; 16],
    pre: [f64; 16],
}

#[derive(Deserialize)]
struct CaseCon {
    owner: usize,
    chain_count: u32,
    use_tail: bool,
    use_stretch: bool,
    use_rotation: bool,
    use_location: bool,
    iterations: u32,
    weight: f64,
    orient_weight: f64,
    influence: f64,
    target: [f64; 3],
    pole: Option<[f64; 3]>,
    pole_angle: f64,
}

/// Cases we know miss the aim, and why.
const KNOWN: &[(&str, &str)] = &[(
    "knee_near_random_5",
    "a hinge knee asked to fold the target onto its hip: the solve never settles (it swings between poses up to \
     0.44 rad apart every ~50 iterations); Blender's answer is where its swing stands at the last iteration",
)];

/// The aim: every bone within 2e-4 of Blender's matrix, the chain's end within 0.1 mm of Blender's.
const ENTRY: f64 = 2e-4;
const END: f64 = 1e-4;

/// How far ours is from Blender's on one case.
#[derive(Default, Clone)]
struct Diff {
    /// The largest matrix entry difference.
    entry: f64,
    /// The largest distance between the chains' ends (tips' tails).
    end: f64,
    /// The largest angle between a bone's rotation and Blender's (radians).
    angle: f64,
    /// Blender's and our largest distance from a chain's end to its target.
    reach_blender: f64,
    reach_ours: f64,
    /// Blender's rounding of the goal (metres): 4 units in the last place of a 32-bit float at the goal's distance
    /// from the world's origin, and the shortest distance from the chain's root to a goal.
    noise: f64,
    root_to_goal: f64,
}

fn angle_between(a: &DMat4, b: &DMat4) -> f64 {
    let n = |m: &DMat4| {
        let m = DMat3::from_mat4(*m);
        DMat3::from_cols(m.x_axis.normalize(), m.y_axis.normalize(), m.z_axis.normalize())
    };
    let r = n(a).transpose() * n(b);
    ((r.x_axis.x + r.y_axis.y + r.z_axis.z - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
}

fn tail(m: &DMat4, length: f64) -> DVec3 {
    m.transform_point3(DVec3::new(0.0, length, 0.0))
}

/// The spacing of 32-bit floats at `x`.
fn ulp32(x: f64) -> f64 {
    2f64.powi(x.abs().max(f64::MIN_POSITIVE).log2().floor() as i32 - 23)
}

/// Solves a case's trees; the bones' matrices after IK (those IK does not move: as before).
fn run(case: &Case) -> anyhow::Result<Vec<DMat4>> {
    let parents: Vec<Option<usize>> = case.bones.iter().map(|b| usize::try_from(b.parent).ok()).collect();
    let pre: Vec<DMat4> = case.bones.iter().map(|b| mat4_rows(&b.pre)).collect();
    // in the armature's pose-bone order (the case's bones are parents first)
    let mut order: Vec<usize> = (0..case.constraints.len()).collect();
    order.sort_by_key(|&i| case.constraints[i].owner);
    let cons: Vec<Constraint> = order
        .iter()
        .map(|&i| &case.constraints[i])
        .map(|c| Constraint { owner: c.owner, chain_count: c.chain_count, use_tail: c.use_tail, iterations: c.iterations })
        .collect();
    // the bones as they are now: solved by a tree (done), or following a parent that moved
    let mut out = pre.clone();
    let mut done = vec![false; out.len()];
    // every constraint, influence 0 too: Blender keeps it in its tree (its goal holds its chain's end)
    let world = mat4_rows(&case.armature_world);
    let world32 = world.as_mat4();
    // a bone's `bone.matrix`: its rest rotation relative to its parent's (the cases keep the armature-space rests)
    let parent_rest = |i: usize| match parents[i] {
        Some(p) => Some(mat4_rows(&case.bones[p].rest)),
        None if i == 0 => case.root_parent.as_ref().map(|p| mat4_rows(&p.rest)),
        None => None,
    };
    let bone_matrix = |i: usize| {
        let rest = DMat3::from_mat4(mat4_rows(&case.bones[i].rest));
        parent_rest(i).map_or(rest, |p| DMat3::from_mat4(p).transpose() * rest).as_mat3()
    };
    let to_world = |p: [f64; 3]| world.transform_point3(DVec3::from_array(p)).as_vec3();
    for tree in ik::trees(&parents, &cons)? {
        let root = tree.bones[0];
        let root_parent = match parents[root] {
            Some(p) => Some(RootParent { pose: out[p].as_mat4() }),
            None => case.root_parent.as_ref().map(|p| RootParent { pose: mat4_rows(&p.pre).as_mat4() }),
        };
        let bones: Vec<Bone> = tree
            .bones
            .iter()
            .zip(&tree.parents)
            .map(|(&i, &parent)| {
                let b = &case.bones[i];
                Bone {
                    parent,
                    matrix: bone_matrix(i),
                    pose: out[i].as_mat4(),
                    length: b.length as f32,
                    joint: Joint { lock: b.lock, limit: b.limit, min: b.min, max: b.max, stiffness: b.stiffness, stretch: b.stretch },
                }
            })
            .collect();
        let goals: Vec<Goal> = tree
            .goals
            .iter()
            .map(|&(ci, tip)| {
                let c = &case.constraints[order[ci]];
                Goal {
                    tip,
                    target: to_world(c.target),
                    pole: c.pole.map(|p| Pole { position: to_world(p), angle: c.pole_angle as f32 }),
                    weight: c.weight as f32,
                    influence: c.influence as f32,
                    use_location: c.use_location,
                    use_rotation: c.use_rotation,
                    orient_weight: c.orient_weight,
                    use_stretch: c.use_stretch,
                }
            })
            .collect();
        let posed = ik::solve(&world32, root_parent.as_ref(), &bones, &goals, tree.iterations)?;
        for (&i, m) in tree.bones.iter().zip(posed) {
            out[i] = m.as_dmat4();
            done[i] = true;
        }
        let mut moved = done.clone();
        for i in 0..out.len() {
            if let Some(p) = parents[i].filter(|&p| moved[p] && !done[i]) {
                out[i] = out[p] * pre[p].inverse() * pre[i];
                moved[i] = true;
            }
        }
    }
    Ok(out)
}

fn compare(case: &Case, ours: &[DMat4]) -> Diff {
    let mut d = Diff { root_to_goal: f64::INFINITY, ..Diff::default() };
    for (b, m) in case.bones.iter().zip(ours) {
        let want = mat4_rows(&b.post);
        let e = (want - *m).to_cols_array().iter().fold(0.0f64, |a, x| a.max(x.abs()));
        d.entry = d.entry.max(e);
        d.angle = d.angle.max(angle_between(&want, m));
    }
    let world = mat4_rows(&case.armature_world);
    let root = mat4_rows(&case.bones[0].pre).w_axis.truncate();
    for c in &case.constraints {
        let target = DVec3::from_array(c.target);
        d.noise = d.noise.max(4.0 * ulp32(world.transform_point3(target).abs().max_element()));
        d.root_to_goal = d.root_to_goal.min((target - root).length());
        let tip = if c.use_tail { Some(c.owner) } else { usize::try_from(case.bones[c.owner].parent).ok() };
        let Some(tip) = tip else { continue };
        let b = &case.bones[tip];
        let want = tail(&mat4_rows(&b.post), b.length);
        let got = tail(&ours[tip], b.length);
        d.end = d.end.max((want - got).length());
        d.reach_blender = d.reach_blender.max((want - target).length());
        d.reach_ours = d.reach_ours.max((got - target).length());
    }
    d
}

fn load(dir: &std::path::Path) -> Vec<(String, Case)> {
    let mut files: Vec<_> =
        common::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).map(|e| e.unwrap().path()).collect();
    files.sort();
    let mut out = Vec::new();
    for f in files.into_iter().filter(|f| f.extension().is_some_and(|e| e == "json")) {
        let stem = f.file_stem().unwrap().to_string_lossy().into_owned();
        let cases: Vec<Case> = serde_json::from_slice(&common::read(&f).unwrap()).unwrap();
        for c in cases {
            out.push((c.kind.clone().unwrap_or_else(|| stem.clone()), c));
        }
    }
    out
}

/// A kind's row of the table.
#[derive(Default)]
struct Row {
    cases: usize,
    /// Over the aim, and of those within Blender's rounding, and known.
    over: usize,
    rounding: usize,
    known: usize,
    worst: Option<(String, Diff)>,
}

#[test]
fn ik_against_blender() {
    let dir = std::env::var_os("IK_CASES")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ik"));
    against_blender(&dir);
}

/// A rigged model's IK chains on frames of a project (`ik_cases.py SCENE.blend`), from `$MK_TRUTHDATA/ik`; skipped
/// without it.
#[test]
fn ik_scene_chains() {
    let Some(root) = std::env::var_os("MK_TRUTHDATA") else {
        eprintln!("skipped: MK_TRUTHDATA is not set (a project's IK chains are kept outside the repository)");
        return;
    };
    against_blender(&std::path::PathBuf::from(root).join("ik"));
}

fn against_blender(dir: &std::path::Path) {
    let mut cases = load(dir);
    if let Ok(n) = std::env::var("IK_CASE") {
        cases.retain(|(_, c)| c.name == n);
    }
    assert!(!cases.is_empty());
    let mut rows: BTreeMap<String, Row> = BTreeMap::new();
    let mut lines = Vec::new();
    let mut failures = 0;
    for (kind, case) in &cases {
        let res = run(case);
        if case.expect != "ok" {
            match res {
                Err(e) => assert!(e.to_string().contains(&case.expect), "{}: {e}", case.name),
                Ok(_) => panic!("{}: expected an error naming {}", case.name, case.expect),
            }
            continue;
        }
        let ours = res.unwrap_or_else(|e| panic!("{}: {e}", case.name));
        if std::env::var_os("IK_CASE").is_some() {
            for (b, m) in case.bones.iter().zip(&ours) {
                println!("blender {:?}\nours    {:?}", mat4_rows(&b.post).transpose().to_cols_array(), m.transpose().to_cols_array());
            }
        }
        let d = compare(case, &ours);
        if std::env::var_os("IK_VERBOSE").is_some() {
            println!("CASE {kind} {} {:.3e} {:.3e} {:.3e}", case.name, d.entry, d.end, d.angle);
        }
        let row = rows.entry(kind.clone()).or_default();
        row.cases += 1;
        if row.worst.as_ref().is_none_or(|(_, w)| d.entry > w.entry) {
            row.worst = Some((case.name.clone(), d.clone()));
        }
        if d.entry <= ENTRY && d.end <= END {
            continue;
        }
        row.over += 1;
        let rounding = d.noise / d.root_to_goal;
        let why = if d.entry <= ENTRY + rounding && d.end <= END + d.noise {
            row.rounding += 1;
            format!("within Blender's 32-bit rounding of the goal ({:.1e} m, {rounding:.1e} rad)", d.noise)
        } else if let Some((_, why)) = KNOWN.iter().find(|(n, _)| *n == case.name) {
            row.known += 1;
            format!("known: {why}")
        } else {
            failures += 1;
            "FAILS".to_string()
        };
        lines.push(format!(
            "{kind} {}: entry {:.2e} end {:.2e} angle {:.2e} (end to target: Blender {:.2e}, ours {:.2e}): {why}",
            case.name, d.entry, d.end, d.angle, d.reach_blender, d.reach_ours
        ));
    }
    println!(
        "{:<26} {:>5} {:>4} {:>4} {:>4}  {:<34} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "kind", "cases", "over", "f32", "known", "worst", "entry", "end m", "angle", "bl reach", "reach"
    );
    for (kind, r) in &rows {
        let (name, d) = r.worst.clone().unwrap();
        println!(
            "{kind:<26} {:>5} {:>4} {:>4} {:>4}  {name:<34} {:>8.1e} {:>8.1e} {:>8.1e} {:>8.1e} {:>8.1e}",
            r.cases, r.over, r.rounding, r.known, d.entry, d.end, d.angle, d.reach_blender, d.reach_ours
        );
    }
    for l in &lines {
        println!("over the aim: {l}");
    }
    // the same rig at the world's origin and far from it: how much Blender's own answer moves
    let mut pairs: BTreeMap<String, Vec<&Case>> = BTreeMap::new();
    for (_, c) in &cases {
        if let Some(stem) = c.name.strip_suffix("_near").or_else(|| c.name.strip_suffix("_far")) {
            pairs.entry(stem.to_string()).or_default().push(c);
        }
    }
    for (stem, p) in pairs.iter().filter(|(_, p)| p.len() == 2) {
        let moved = p[0].bones.iter().zip(&p[1].bones).fold(0.0f64, |a, (x, y)| {
            (mat4_rows(&x.post) - mat4_rows(&y.post)).to_cols_array().iter().fold(a, |a, v| a.max(v.abs()))
        });
        println!("Blender's own answer for {stem}, the rig moved 430 m from the origin, moves by {moved:.1e}");
    }
    assert_eq!(failures, 0, "cases over the aim (see above)");
}
