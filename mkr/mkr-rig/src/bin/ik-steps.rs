//! One IK chain step by step against Blender's dump (`bl_steps.py`): the evaluator's pose matrices of the chain's
//! bones on a frame with the chain's IK constraint set to N iterations (0: muted), as 32-bit bits in hex, compared
//! with Blender's.
//!
//!   ik-steps SCENE STEPS.json ARMATURE:OWNER:FRAME [N,..]

use anyhow::{Context, Result, bail};
use mkr_rig::eval::Evaluator;
use mkr_rig::scene::Scene;
use serde_json::Value;
use std::sync::Arc;

fn hex(m: &mkr_rig::math::DMat4) -> Vec<String> {
    // Blender's `Matrix` rows
    (0..4).flat_map(|r| (0..4).map(move |c| format!("{:08x}", (m.col(c)[r] as f32).to_bits()))).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [scene_dir, steps, spec, rest @ ..] = &a[..] else { bail!("usage: ik-steps SCENE STEPS.json ARM:OWNER:FRAME [N,..]") };
    let dump: Value = serde_json::from_str(&std::fs::read_to_string(steps)?)?;
    let case = dump.get(spec.as_str()).context("no such case in the dump")?;
    let p: Vec<&str> = spec.split(':').collect();
    let (arm, owner, frame) = (p[0], p[1], p[2].parse::<f64>()?);
    let names: Vec<String> = case["names"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let ns: Vec<String> = match rest.first() {
        Some(s) => s.split(',').map(|x| format!("it{x}")).collect(),
        None => case.as_object().unwrap().keys().filter(|k| k.starts_with("it") && *k != "iterations").cloned().chain(["saved".to_string()]).collect(),
    };
    let base = Scene::read(scene_dir)?;
    for key in ns {
        let mut scene = base.clone();
        let o = scene.objects.iter().position(|o| o.name == arm).context("no armature")?;
        let obj = Arc::make_mut(&mut scene.objects[o]);
        let pose = obj.pose.as_mut().unwrap();
        let b = pose.bones.iter().position(|b| b.name == owner).context("no bone")?;
        let con = pose.bones[b].constraints.iter_mut().find(|c| c.kind == "IK").context("no IK")?;
        match key.strip_prefix("it").map(|n| n.parse::<i64>()) {
            Some(Ok(0)) => con.mute = true,
            Some(Ok(n)) => {
                con.props.0.insert("iterations".into(), n.into());
            }
            _ => {}
        }
        let ev = Evaluator::new(&scene, false)?;
        let mut out = ev.new_frame();
        ev.eval(frame, &mut out)?;
        let bones = &scene.objects[o].pose.as_ref().unwrap().bones;
        let (mut same, mut all, mut worst) = (0, 0, 0u32);
        let mut lines = Vec::new();
        for n in &names {
            let bi = bones.iter().position(|b| &b.name == n).unwrap();
            let la = ev.layout().armatures.iter().position(|&x| x == o).unwrap();
            let ours = hex(&out.bones[la][bi]);
            let theirs: Vec<String> = case[&key][n].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let mut d = 0u32;
            for (x, y) in ours.iter().zip(&theirs) {
                let (x, y) = (u32::from_str_radix(x, 16)? as i32, u32::from_str_radix(y, 16)? as i32);
                d = d.max(x.abs_diff(y));
            }
            let eq = ours.iter().zip(&theirs).filter(|(x, y)| x == y).count();
            same += eq;
            all += 16;
            worst = worst.max(d);
            lines.push(format!("    {n}: {eq}/16 equal, largest {d} ulp"));
        }
        println!("{spec} {key}: {same}/{all} equal, largest {worst} ulp");
        for l in lines {
            println!("{l}");
        }
    }
    Ok(())
}
