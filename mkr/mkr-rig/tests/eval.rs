#![cfg(feature = "eval")]
//! The evaluator against Blender's own evaluation: little scenes (`tests/data/eval/<case>/scene` and `truth`, written
//! by `tests/blender/eval_cases.py`) on every frame, every kind within 2e-5; and, ignored (it needs the bench's
//! files), the bench's 1000-frame-step sample.

use anyhow::{Result, anyhow};

use mkr_rig::eval::Evaluator;
use mkr_rig::math::rows_mat4;
use mkr_rig::scene::Scene;
use mkr_rig::truth::{Comparison, Kind, Report, Truth};

const TOL: f64 = 2e-5;
/// Beyond this distance from the origin Blender's 32-bit world positions are coarser (3e-5 apart at 430 m): such
/// matrices are compared apart, within `FAR_TOL`.
const FAR: f64 = 50.0;
const FAR_TOL: f64 = 2e-4;

/// Every frame of the dump, every kind but what IK moves, against ours: (the report near the origin, the report
/// far from it, the IK-moved values skipped).
fn compare(scene: &Scene, truth: &Truth, strict: bool) -> Result<(Report, Report, usize)> {
    let ev = Evaluator::new(scene, strict)?;
    let layout = ev.layout();
    let mut c = Comparison::new(10);
    let mut far = Comparison::new(10);
    let mut skipped = 0;
    let mut st = ev.state();
    let mut out = ev.new_frame();
    for (fi, &frame) in truth.frames.iter().enumerate() {
        ev.eval_with(&mut st, frame, &mut out)?;
        c.frames += 1;
        for arm in &truth.armatures {
            let la = layout.armatures.iter().position(|&o| scene.objects[o].name == arm.name).ok_or_else(|| anyhow!("no armature {}", arm.name))?;
            let pose = scene.objects[layout.armatures[la]].pose.as_ref().unwrap();
            for (tb, name) in arm.bones.iter().enumerate() {
                let b = pose.bones.iter().position(|p| &p.name == name).unwrap();
                if ev.ik_bones()[la][b] {
                    skipped += 1;
                    continue;
                }
                let world = out.matrix_world[layout.armatures[la]].transform_point3(out.bones[la][b].w_axis.truncate());
                let into = if world.abs().max_element() >= FAR { &mut far } else { &mut c };
                into.diff(Kind::Bone, &format!("{}/{name}", arm.name), frame, &rows_mat4(&out.bones[la][b]), arm.matrices.item(fi, tb));
            }
        }
        for (ti, name) in truth.objects.iter().enumerate() {
            let o = scene.objects.iter().position(|x| &x.name == name).unwrap();
            if ev.ik_objects()[o] {
                skipped += 1;
                continue;
            }
            let into = if out.matrix_world[o].w_axis.truncate().abs().max_element() >= FAR { &mut far } else { &mut c };
            into.diff(Kind::MatrixWorld, name, frame, &rows_mat4(&out.matrix_world[o]), truth.matrix_world.item(fi, ti));
        }
        for (ti, k) in truth.influence_keys.iter().enumerate() {
            let i = layout
                .influences
                .iter()
                .position(|i| {
                    let o = &scene.objects[i.object];
                    let con = match i.bone {
                        Some(b) => &o.pose.as_ref().unwrap().bones[b].constraints[i.constraint],
                        None => &o.constraints[i.constraint],
                    };
                    o.name == k.owner && con.name == k.constraint
                        && i.bone.map(|b| o.pose.as_ref().unwrap().bones[b].name.as_str()) == k.bone.as_deref()
                })
                .ok_or_else(|| anyhow!("no influence {}", k.label()))?;
            c.diff(Kind::Influence, &k.label(), frame, &[out.influences[i]], &truth.influences.frame(fi)[ti..ti + 1]);
        }
    }
    Ok((c.report(), far.report(), skipped))
}

fn case(name: &str) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/eval").join(name);
    let scene = Scene::read(dir.join("scene")).unwrap();
    let truth = Truth::read(dir.join("truth")).unwrap();
    let (report, far, skipped) = compare(&scene, &truth, true).unwrap();
    assert_eq!(far.values, 0, "{name}: the cases are near the origin");
    eprintln!("{name}: {report}");
    assert_eq!(skipped, 0, "{name}: no IK in the cases");
    assert!(report.values > 0);
    assert!(report.max() <= TOL, "{name}:\n{report}");
}

#[test]
fn empty_on_a_bone_as_another_bones_target() {
    case("bone_target_empty");
}

#[test]
fn bones_aiming_at_and_copying_another_armature() {
    case("cross_armature");
}

#[test]
fn object_stack_at_influence_0_3() {
    case("object_stack");
}

#[test]
fn objects_on_scaled_bones() {
    case("scaled_bone_parent");
}

#[test]
fn keyed_influences() {
    case("keyed_influence");
}

#[test]
fn connected_bones_under_constraints() {
    case("connected_constraints");
}

#[test]
fn armature_in_rest_position() {
    case("rest_position");
}

/// The bench's sample: bones and objects IK does not move within 2e-5 near the origin, 2e-4 far from it.
#[test]
#[ignore]
fn bench_sample() {
    let home = std::env::var("HOME").unwrap();
    let scene = Scene::read(format!("{home}/mk-scratch/native/scenes/bench13")).unwrap();
    let truth = Truth::read(format!("{home}/mk-scratch/native/truth/bench13_1000")).unwrap();
    let (report, far, skipped) = compare(&scene, &truth, false).unwrap();
    eprintln!("near the origin: {report}far from it: {far}IK-moved values skipped: {skipped}");
    assert!(report.max() <= TOL, "{report}");
    assert!(far.max() <= FAR_TOL, "{far}");
}
