//! The cords of worn props (docs/design.md: Playing a worn guitar): every prop whose wear `cable` has not `sim = false`. From
//! the hung shape (the pose stage's) the plug follows the jack on every frame and the cord falls against the wearer's
//! collision bodies (all but the hair's, ears' and tail's) and the floor it was hung on (the wearer's root at the settled
//! base pose: keys may lift her off it). The curve gets a control point every few centimetres, keyed on every frame
//! (LINEAR), in place of the hook that only dragged its top.

use super::sources::{rows, tracks};
use super::{frames, table};
use anyhow::{Result, anyhow};
use mk_base::cache::Key;
use mk_base::pyjson::Repr;
use mk_base::families::HAIR_FAMILIES;
use mk_ctx::solve::{Job, Solved};
use mk_ctx::{Ctx, Table};
use mk_scene::{CurveId, Data, Interp, KeyOptions, KeyWrite, ObjectId, Sample};
use mkr_solve::cable::{Input, Spec};
use mkr_solve::geom::{Rig, Shapes, Source, V3};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};

const SUBSTEPS: usize = 8;
const SETTLE_S: f64 = 2.0;
/// Curve steps between two particles (3 cm apart): 1 cm; more is too many vertices to bake on every frame of a long lead.
const STEPS: i64 = 3;

pub struct Cord {
    prop: String,
    object: ObjectId,
    curve: CurveId,
    /// The hung curve's control points, the first at the plug.
    shape: Vec<V3>,
    pub sources: Vec<Source>,
    spec: Spec,
}

pub fn cords(ctx: &Ctx) -> Result<Vec<Cord>> {
    let mut out = Vec::new();
    for (pname, prop) in ctx.props.iter() {
        let Some((worn, cable)) = prop.worn.as_ref().and_then(|w| Some((w, w.cable.as_ref()?))) else { continue };
        if cable.is_empty() || cable.get("sim").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        let m = ctx.cast.get(&worn.cast).ok_or_else(|| anyhow!("prop {}: no cast member {}", pname.repr(), worn.cast.repr()))?;
        let text = |key: &str| cable.get(key).and_then(Value::as_str);
        let jack = text("anchor").unwrap_or("jack");
        let anchor = prop.uses("anchor").iter().rfind(|a| a["name"] == jack);
        let object: Option<ObjectId> = ctx.sc.find(&text("object").map_or_else(|| format!("{pname}_cable"), str::to_owned));
        let curve = object.and_then(|o| match ctx.sc.data(o) {
            Some(Data::Curve(c)) if !ctx.sc[c].splines.is_empty() => Some((o, c)),
            _ => None,
        });
        let (Some(anchor), Some((object, curve))) = (anchor, curve) else {
            return Err(anyhow!(
                "prop {}: the cable to swing is missing (its anchor or its curve; the pose stage hangs it)",
                pname.repr()
            ));
        };
        let shape = ctx.sc[curve].splines[0].points.iter().map(|p| [p.co[0], p.co[1], p.co[2]]).collect();
        let rig = match &m.rig {
            Some(r) => Rig::deserialize(&**r).map_err(|e| anyhow!("{}: rig.json: {e}", m.name))?,
            None => Rig::default(),
        };
        let skip = |f: &str| HAIR_FAMILIES.contains(&f) || f == "ears" || f == "tail";
        let hair: Vec<&String> = rig.chains.iter().filter(|c| skip(&c.family)).flat_map(|c| &c.bones).collect();
        let solid = |b: &&mkr_solve::geom::Body| {
            b.geom.is_some() && b.bone.as_ref().is_some_and(|b| !b.is_empty() && !hair.contains(&b))
        };
        let bodies: Vec<_> = rig.bodies.iter().filter(solid).cloned().collect();
        let armature = ctx.sc.name(m.arm).to_owned();
        let mut shapes = Shapes::default();
        let on = |name: &str| -> Source { ("object".into(), String::new(), name.into()) };
        let plug = shapes.src(&on(anchor["object"].as_str().ok_or_else(|| anyhow!("prop {}: anchor {}: no object", pname.repr(), jack.repr()))?));
        let dir_src = shapes.src(&on(ctx.sc.name(prop.root)));
        shapes.add_model(&bodies, &armature, &Default::default());
        let sources = shapes.sources;
        let dir = V3::deserialize(&anchor["dir"]).unwrap_or([0.0, 0.0, -1.0]);
        let spec = Spec {
            sources: sources.iter().map(|s| vec![s.0.clone(), s.1.clone(), s.2.clone()]).collect(),
            bodies,
            armature,
            plug,
            dir_src,
            dir,
            floor_z: worn.floor_z,
            radius: cable.get("radius").and_then(Value::as_f64).unwrap_or(0.0032),
            fps: ctx.fps,
            substeps: SUBSTEPS,
            settle_s: SETTLE_S,
        };
        out.push(Cord { prop: pname.to_owned(), object, curve, shape, sources, spec });
    }
    Ok(out)
}

/// Solves the cords from the walk that read their sources and keys their curves; the reports, and what each solve was.
pub fn simulate(ctx: &mut Ctx, cords: &[Cord], got: &Sample) -> Result<(Table, Vec<Value>)> {
    let n = frames(ctx);
    let mut all: Vec<Source> = cords.iter().flat_map(|c| c.sources.iter().cloned()).collect();
    all.sort();
    all.dedup();
    let known = tracks(&ctx.sc, got, all, n)?;
    let code = mk_base::code!("../../../mkr-solve/src/cable.rs", "../../../mkr-solve/src/geom.rs");
    let ready: Vec<(Job, Input)> = cords
        .par_iter()
        .map(|c| {
            let used: Vec<_> = c.sources.iter().map(|s| &known[s]).collect();
            let input = Input {
                spec: c.spec.clone(),
                shape: c.shape.clone(),
                src_pos: rows(&used, n, |t| &t.pos),
                src_quat: rows(&used, n, |t| &t.quat),
            };
            let key = Key::new("cable", code).str(&format!("{:?}", input.spec)).pod(&input.shape).pod(&input.src_pos).pod(&input.src_quat);
            (Job { tag: format!("cable-{}", c.prop), key: key.finish() }, input)
        })
        .collect();
    let (jobs, inputs): (Vec<Job>, Vec<Input>) = ready.into_iter().unzip();
    let kept = ctx.solve_all("cable", &jobs, |todo, keep| {
        let solved: Vec<_> = todo.par_iter().map(|&i| mkr_solve::cable::simulate(&inputs[i])).collect();
        for (&i, s) in todo.iter().zip(solved) {
            let s = s.map_err(|e| anyhow!("{}: {e}", jobs[i].tag))?;
            let arrays = [("x".to_owned(), table(vec![s.x.len() / s.points, s.points, 3], &s.x))].into();
            keep.give(i, Solved { arrays, report: s.report.into() })?;
        }
        Ok(())
    })?;

    let (mut said, mut solves, mut columns) = (Table::new(), Vec::new(), Vec::new());
    let first = (ctx.frame0 - ctx.start) as usize;
    for (c, k) in cords.iter().zip(&kept) {
        let x: Vec<V3> = super::rows(k, "x")?;
        let points = x.len() / n;
        let start: Vec<[f64; 4]> = x[first * points..][..points].iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
        ctx.sc.edit(c.curve).props.0.set("resolution_u", STEPS);
        ctx.sc.set_splines(c.curve, &[("NURBS", &start)])?;
        let s = &mut ctx.sc.edit(c.curve).splines[0].props.0;
        s.set("order_u", 4);
        s.set("use_endpoint_u", true);
        let hooks: Vec<String> = ctx.sc[c.object].modifiers.iter().filter(|m| m.kind == "HOOK").map(|m| m.name.clone()).collect();
        for h in hooks {
            ctx.sc.remove_modifier(c.object, &h)?;
        }
        for i in 0..points {
            for a in 0..3 {
                let values: Vec<f64> = x.iter().skip(i).step_by(points).map(|p| p[a]).collect();
                columns.push((c.curve, format!("splines[0].points[{i}].co"), a as i32, values));
            }
        }
        let mut report = k.solved.report.clone();
        report["cache"] = json!({"key": k.key, "hit": k.hit});
        ctx.log(format_args!("cable {} {report}", c.prop));
        said.insert(c.prop.clone(), report);
        solves.push(json!({
            "tag": format!("cable-{}", c.prop), "kind": "cable", "key": k.key, "hit": k.hit, "object": ctx.sc.name(c.object),
        }));
    }
    let at = ctx.frames();
    let writes: Vec<KeyWrite> = columns
        .iter()
        .map(|(c, path, index, values)| KeyWrite {
            owner: (*c).into(),
            path,
            index: *index,
            frames: &at,
            values,
            options: KeyOptions::interp(Interp::Linear),
        })
        .collect();
    ctx.sc.key_many(&writes)?;
    Ok((said, solves))
}
