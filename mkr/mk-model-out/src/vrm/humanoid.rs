//! Which bones are VRM's humanoid.

use crate::lab::Model;
use anyhow::{Result, bail};
use std::collections::HashSet;

/// Each side's bones: VRM's name, mk's, and the humanoid bones its parent may be, nearest first (`!`: it must be that one).
const LIMB: [(&str, &str, &[&str]); 12] = [
    ("Eye", "eye", &["head"]),
    ("UpperLeg", "leg", &["hips"]),
    ("LowerLeg", "knee", &["+UpperLeg"]),
    ("Foot", "ankle", &["+LowerLeg"]),
    ("Toes", "toe_ex", &["+Foot"]),
    ("Shoulder", "shoulder", &["upperChest", "chest", "spine"]),
    ("UpperArm", "arm", &["+Shoulder", "upperChest", "chest", "spine"]),
    ("LowerArm", "elbow", &["+UpperArm"]),
    ("Hand", "wrist", &["+LowerArm"]),
    ("ThumbMetacarpal", "thumb0", &["+Hand"]),
    ("ThumbProximal", "thumb1", &["!", "+ThumbMetacarpal"]),
    ("ThumbDistal", "thumb2", &["!", "+ThumbProximal"]),
];
const TRUNK: [(&str, &str, &[&str]); 5] = [
    ("spine", "upper_body", &["hips"]),
    ("chest", "upper_body2", &["spine"]),
    ("upperChest", "upper_body3", &["!", "chest"]),
    ("neck", "neck", &["upperChest", "chest", "spine"]),
    ("head", "head", &["neck", "upperChest", "chest", "spine"]),
];
const REQUIRED: [&str; 15] = [
    "hips", "spine", "head", "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot",
    "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand",
];

struct Want {
    name: String,
    semantic: String,
    /// The bone that carries the leg's weights where a model has one.
    double: Option<String>,
    parents: Vec<String>,
    strict: bool,
}

/// Every bone of the humanoid but the hips, parents first.
fn wanted() -> Vec<Want> {
    let whole = |s: &str| s.to_owned();
    let mut out: Vec<Want> = TRUNK
        .iter()
        .map(|(name, semantic, up)| Want {
            name: whole(name),
            semantic: whole(semantic),
            double: None,
            parents: up.iter().filter(|u| **u != "!").map(|u| whole(u)).collect(),
            strict: up[0] == "!",
        })
        .collect();
    for (side, s) in [("left", 'L'), ("right", 'R')] {
        for (name, semantic, up) in LIMB {
            let double = matches!(semantic, "leg" | "knee" | "ankle").then(|| format!("{semantic}_d.{s}"));
            let of = |u: &&str| u.strip_prefix('+').map_or_else(|| whole(u), |u| format!("{side}{u}"));
            let parents = up.iter().filter(|u| **u != "!").map(of).collect();
            out.push(Want { name: format!("{side}{name}"), semantic: format!("{semantic}.{s}"), double, parents, strict: up[0] == "!" });
        }
        for (finger, vrm) in [("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Little")] {
            let mut up = format!("{side}Hand");
            for (k, part) in ["Proximal", "Intermediate", "Distal"].iter().enumerate() {
                let name = format!("{side}{vrm}{part}");
                let parents = vec![std::mem::replace(&mut up, name.clone())];
                out.push(Want { name, semantic: format!("{finger}{}.{s}", k + 1), double: None, parents, strict: k > 0 });
            }
        }
    }
    out
}

fn ancestors(m: &Model, b: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(m.rig.parents[b], |b| m.rig.parents[*b])
}

/// The lowest bone both the spine and the legs hang from: MMD's waist where a model has one.
fn hips(m: &Model) -> Option<usize> {
    let of = |n: &str| m.sem(n).map(|b| ancestors(m, b).collect::<HashSet<_>>());
    let (l, r) = (of("leg.L")?, of("leg.R")?);
    ancestors(m, m.sem("upper_body")?).find(|b| l.contains(b) && r.contains(b))
}

/// VRM's bones and the model's: one that breaks VRM's rules for parents is left out, one VRM requires must be there.
pub(super) fn humanoid(m: &Model, warn: &mut Vec<String>) -> Result<Vec<(String, usize)>> {
    let wanted = wanted();
    let mut out: Vec<(String, usize)> = hips(m).map(|b| ("hips".to_owned(), b)).into_iter().collect();
    for w in &wanted {
        let own = m.sem(&w.semantic);
        let double = w.double.as_ref().and_then(|d| m.sem(d));
        let double = double.filter(|d| m.rig.grants[*d].is_some_and(|(from, share)| Some(from) == own && (share - 1.0).abs() < 1e-6));
        out.extend(double.or(own).map(|b| (w.name.clone(), b)));
    }
    for w in &wanted {
        let at = |n: &str| out.iter().position(|o| o.0 == n);
        let Some(i) = at(&w.name) else { continue };
        let have = w.parents.iter().find(|p| at(p).is_some());
        let hangs = have.and_then(|p| at(p)).is_some_and(|p| ancestors(m, out[i].1).any(|b| b == out[p].1));
        if !hangs || w.strict && at(&w.parents[0]).is_none() {
            let from = have.unwrap_or(&w.parents[0]);
            warn.push(format!("humanoid {} ({}) left out: it does not hang from {from}", w.name, m.bones[out[i].1]));
            out.remove(i);
        }
    }
    for r in REQUIRED {
        if !out.iter().any(|o| o.0 == r) {
            bail!("the model has no {r} bone VRM requires (semantic bones: core.bonemap)");
        }
    }
    Ok(out)
}
