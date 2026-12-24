//! folds: the fold shapes a joint angle drives (rig.json `folds`; the maths is [`mk_build::folds`]), keyed on every frame of
//! the build.
//!
//! `[folds.<cast>]` keys, all optional (a member whose rig has folds gets them without a table):
//! - `enabled = true`: false leaves her fold shapes at 0;
//! - `depth = 1.0`: scales every fold's weight.
//!
//! A member whose rig has no folds is left alone, and so is a fold on a piece the cloth stage simulates for her (its `piece`
//! a cloth copy's name: the cloth makes its own folds there). The stage runs after sim, when every bone that drives a fold
//! has its final keys; the driving bones' rotations are read in the armature's own space (a model spinning in the world
//! turns no fold), and the weights are keyed LINEAR on the morph sliders (the bound placeholder, or the meshes).

use crate::cloth::simulated;
use crate::sim::sources::{rest_frame, unscaled};
use anyhow::{Result, anyhow};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, sorted};
use mk_build::folds::{Fold, weights};
use mk_ctx::keys::{How, key_morph};
use mk_ctx::rig::{bone, morph_holders};
use mk_ctx::{Ctx, Report};
use mk_scene::{ObjectId, Request, Then};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};

fn turn(m: &[f64; 9]) -> DMat3 {
    DMat3::from_cols_array(m).transpose()
}

/// How far each bone has turned from its rest, in the armature's space, on every frame.
fn turned(ctx: &mut Ctx, arm: ObjectId, bones: &[String]) -> Result<HashMap<String, Vec<DMat3>>> {
    let back = bones.iter().map(|b| Ok(turn(&rest_frame(&ctx.sc, arm, b)?.0).transpose())).collect::<Result<Vec<_>>>()?;
    let mut req = Request::new();
    req.bones(arm, bones, true, false, false);
    let got = ctx.sc.sample(&req, &ctx.frames(), Then::Last)?;
    let posed = got.bones(arm)?;
    let mut out = HashMap::with_capacity(bones.len());
    for (b, back) in bones.iter().zip(back) {
        let c = posed.index(b)?;
        let turns = (0..got.frames.len()).map(|f| turn(&unscaled(&posed.frame(f)[c]).0) * back).collect();
        out.insert(b.clone(), turns);
    }
    Ok(out)
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    ctx.check_tables("folds")?;
    let mut out = Report::new();
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    for name in names {
        let m = ctx.cast.get(&name).expect("a name of the cast");
        let Some(rig) = m.rig.clone() else { continue };
        let entries = rig["folds"].as_array().map_or(&[][..], Vec::as_slice);
        if entries.is_empty() {
            continue;
        }
        let spec = ctx.section("folds", &name).cloned().unwrap_or_default();
        if spec.get("enabled").and_then(Value::as_bool) == Some(false) {
            out.insert(name, json!({"skipped": "enabled = false"}));
            continue;
        }
        let depth = spec.get("depth").map_or(Ok(1.0), |v| {
            v.as_f64().ok_or_else(|| anyhow!("folds.{name}: depth = {}: expected a number", v.repr()))
        })?;
        let cloth = simulated(ctx, m)?;
        let (to_cloth, mine): (Vec<&Value>, Vec<&Value>) =
            entries.iter().partition(|f| f["piece"].as_str().is_some_and(|p| cloth.iter().any(|c| c == p)));
        let left: BTreeSet<&str> = to_cloth.iter().filter_map(|f| f["morph"].as_str()).collect();
        if mine.is_empty() {
            out.insert(name, json!({"left_to_cloth": left}));
            continue;
        }
        let folds = mine.iter().map(|f| Fold::read(f)).collect::<Result<Vec<_>>>()?;
        let bones: BTreeSet<&String> = folds.iter().flat_map(|f| [&f.bone, &f.reference]).collect();
        let arm = m.arm;
        let lacks: Vec<&&String> = bones.iter().filter(|b| bone(&ctx.sc, arm, b).is_err()).collect();
        if !lacks.is_empty() {
            let lacks = sorted(lacks);
            ctx.warn(format_args!("folds.{name}: the rig's fold drivers name bones the armature lacks: {lacks}"));
            continue;
        }
        let bones: Vec<String> = bones.into_iter().cloned().collect();
        let turns = turned(ctx, arm, &bones)?;
        let dir = |b: &str| -> Option<DVec3> {
            let end = |k: &str| -> Option<DVec3> {
                let v = rig["bones"][b][k].as_array()?;
                Some(DVec3::new(v.first()?.as_f64()?, v.get(1)?.as_f64()?, v.get(2)?.as_f64()?))
            };
            Some(end("tail")? - end("head")?)
        };
        let shown = weights(&folds, |b| turns.get(b).map(Vec::as_slice), dir, DMat3::IDENTITY)?;
        let holders = morph_holders(&mut ctx.sc, arm);
        let at = ctx.frames();
        let mut keyed = Map::new();
        for (morph, w) in shown {
            let w: Vec<f64> = w.into_iter().map(|w| (w * depth).clamp(0.0, 1.0)).collect();
            if key_morph(&mut ctx.sc, &holders, &morph, &at, &w, How::LINEAR)? > 0 {
                keyed.insert(morph, py_round(w.iter().copied().fold(0.0, f64::max), 3).into());
            }
        }
        ctx.log(format_args!("folds {name} {} shapes keyed, most of each: {}", keyed.len(), Value::from(keyed.clone()).repr()));
        let mut said = json!({"folds": folds.len(), "keyed": keyed});
        if !left.is_empty() {
            said["left_to_cloth"] = json!(left);
        }
        out.insert(name, said);
    }
    Ok(out)
}
