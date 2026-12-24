//! Props that ride a bone, and how near each hand's IK comes to its goal.

use crate::read::truthy;
use anyhow::{Result, anyhow, bail};
use glam::DMat4;
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, float};
use mk_base::xf::{Euler, EulerOrder, Matrix4, Vector3};
use mk_build::wear::CABLE;
use mk_ctx::prop::vec3;
use mk_ctx::rig::{attach_to_bone, resolve_bone};
use mk_ctx::{Ctx, Table, Worn};
use mk_scene::{ObjectId, Request, Then};
use serde_json::{Value, json};

/// A wrist this far (mm) from its goal is out of reach.
const IK_TOLERANCE_MM: f64 = 5.0;

/// `[[prop]] attach = "cast:bone"`, `offset` (metres), `attach_rot` (degrees, XYZ) in the bone's head frame: the prop rides
/// the bone; with `cable` (true, or a worn cable's table) its card's cord hangs from its jack like a worn prop's.
/// `anchor_to = "cast"`: the card's `use.anchor` entries that name a `bone` and an `object` are bone-parented to that member
/// keeping where they stand in the settled base pose (earbuds in the ears, a cord on the chest).
pub fn attach_props(ctx: &mut Ctx) -> Result<Table> {
    let mut done = Table::new();
    let specs: Vec<Table> = ctx.entries("prop").cloned().collect();
    for spec in specs {
        let name = spec.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
        let text = |k: &str| spec.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
        let member = |ctx: &Ctx, what: &str, cast: &str| {
            let m = ctx.cast.get(cast).map(|m| (m.arm, m.bones.clone()));
            m.ok_or_else(|| anyhow!("prop {}: {what} unknown cast member {}", name.repr(), cast.repr()))
        };
        let cable = spec.get("cable").filter(|c| !c.is_null());
        let attach = text("attach");
        if cable.is_some() && attach.is_none() {
            bail!("prop {}: `cable` goes with `attach` (a worn prop's is `wear.cable`)", name.repr());
        }
        let root = |ctx: &Ctx| ctx.props.get(&name).map(|p| p.root).ok_or_else(|| anyhow!("no prop {}", name.repr()));
        if let Some(on) = attach {
            let (cast, b) = on.split_once(':').unwrap_or((on, ""));
            let (arm, bones) = member(ctx, "attach to", cast)?;
            let b = resolve_bone(&ctx.sc, arm, &bones, b)?;
            let root = root(ctx)?;
            let offset = spec.get("offset").map_or(Ok(Vector3::ZERO), vec3)?;
            let turn = match spec.get("attach_rot").and_then(Value::as_array).map(Vec::as_slice) {
                None => [0.0; 3],
                Some([x, y, z]) => {
                    let rad = |v: &Value| v.as_f64().map(|d| d.to_radians() as f32);
                    let all = rad(x).zip(rad(y)).zip(rad(z)).map(|((x, y), z)| [x, y, z]);
                    all.ok_or_else(|| anyhow!("prop {}: attach_rot: expected [x, y, z] degrees", name.repr()))?
                }
                Some(_) => bail!("prop {}: attach_rot: expected [x, y, z] degrees", name.repr()),
            };
            let mut rel = Matrix4::from_translation(offset) * Euler::new(turn, EulerOrder::Xyz).to_matrix().to_4x4();
            let scale = ctx.sc.object(root).scale[0]; // the props stage's own: the bone parenting keeps it
            if scale != 1.0 {
                rel = rel * Matrix4::scale(scale, None);
            }
            attach_to_bone(&mut ctx.sc, root, arm, &b, &rel)?;
            done.insert(name.clone(), format!("{cast}:{b}").into());
            if let Some(cable) = cable {
                let own = match cable {
                    Value::Bool(true) => Table::from_iter([("anchor".to_owned(), "jack".into())]),
                    Value::Object(t) if t.keys().all(|k| CABLE.contains(&k.as_str())) => t.clone(),
                    v => bail!("prop {}: cable = {}: true or a table of {}", name.repr(), v.repr(), CABLE.join(", ")),
                };
                ctx.props.get_mut(&name).expect("found above").worn = Some(Worn {
                    cast: cast.to_owned(),
                    entry: None,
                    over: None,
                    at: DMat4::IDENTITY,
                    cable: Some(own),
                    strap: None,
                    floor_z: None,
                });
            }
        }
        if let Some(cast) = text("anchor_to") {
            let (arm, bones) = member(ctx, "anchor_to", cast)?;
            root(ctx)?;
            ctx.sc.goto(ctx.settled() as i32)?;
            let anchors: Vec<Value> = ctx.props.get(&name).map_or(Vec::new(), |p| p.uses("anchor").to_vec());
            let mut n = 0;
            for u in anchors.iter().filter(|u| truthy(&u["bone"]) && truthy(&u["object"])) {
                let ob: ObjectId = ctx.sc.get(u["object"].as_str().unwrap_or(""))?;
                let at = ctx.sc.world(ob)?;
                let b = resolve_bone(&ctx.sc, arm, &bones, u["bone"].as_str().unwrap_or(""))?;
                ctx.sc.set_parent_bone(ob, arm, &b)?;
                ctx.sc.place(ob, &at, None)?;
                n += 1;
            }
            done.insert(format!("{name}.anchors"), n.into());
        }
    }
    Ok(done)
}

/// How far each arm's wrist tail ends from its goal (mm), by "<cast>.<side>": the worst over that hand's own frames in
/// `probe` (the settled one, a moving track's, a fretting hand's landings). A goal beyond the arm's reach is a warning.
pub fn ik_errors(ctx: &mut Ctx, probe: &super::Probe) -> Result<Table> {
    let mut frames: Vec<i64> = probe.iter().flat_map(|p| &p.2).map(|f| *f as i64).collect();
    frames.sort_unstable();
    frames.dedup();
    let mut hands = Vec::with_capacity(probe.len());
    let mut req = Request::new();
    for (name, side, at) in probe {
        let m = ctx.cast.get(name).expect("a posed member");
        let target = m.ik[*side].expect("a posed hand").target;
        let wrist = m.bones.side("wrist", *side)?.to_owned();
        req.world(m.arm).bones(m.arm, &[&wrist], false, false, true).world(target);
        hands.push((name, *side, m.arm, target, wrist, at));
    }
    let mut out = Table::new();
    if hands.is_empty() {
        return Ok(out);
    }
    let at: Vec<f64> = frames.iter().map(|f| *f as f64).collect();
    let got = ctx.sc.sample_as(&req, &at, Then::Back, false)?;
    for (name, side, arm, target, wrist, at) in hands {
        let (world, goal, bones) = (got.matrix_world(arm)?, got.matrix_world(target)?, got.bones(arm)?);
        let j = bones.index(&wrist)?;
        let mut worst: f64 = 0.0;
        for f in at {
            let row = frames.binary_search(&(*f as i64)).expect("asked for");
            let tail = world[row] * Vector3::from(bones.tail[row * bones.names.len() + j]);
            worst = worst.max(py_round((tail - goal[row].translation()).length() * 1000.0, 1));
        }
        if worst > IK_TOLERANCE_MM {
            ctx.log(format_args!(
                "WARNING pose.{name}.hands.{}: the wrist ends {} mm short of its goal (out of reach: move the seat, lean forward \
                 or bring the prop closer)",
                side.letter(),
                float(worst)
            ));
        }
        out.insert(format!("{name}.{}", side.letter()), json!(worst));
    }
    Ok(out)
}
