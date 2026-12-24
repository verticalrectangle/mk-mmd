//! What a build says of its parts beside the errors: how much each has, and what looks wrong without being an error.

use mk_model_core::part::{Material, Part};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};

/// How much there is of everything in a part.
pub fn stats(p: &Part) -> Value {
    let morphs: HashSet<&str> = p.meshes.iter().flat_map(|m| m.morphs.iter().map(|k| k.0.as_str())).collect();
    let subsurf: BTreeSet<u32> = p.meshes.iter().map(|m| m.subsurf).filter(|s| *s > 0).collect();
    json!({
        "meshes": p.meshes.len(), "vertices": p.meshes.iter().map(|m| m.verts.len()).sum::<usize>(),
        "faces": p.meshes.iter().map(|m| m.faces.len()).sum::<usize>(), "bones": p.bones.len(), "materials": p.materials.len(),
        "morphs": morphs.len(), "bodies": p.bodies.len(), "joints": p.joints.len(), "subsurf": subsurf,
    })
}

/// What no viewer can like: vertices without weight or face, missing uv, textures nobody uses.
pub fn doubts(parts: &[Part]) -> Vec<String> {
    let mut out = Vec::new();
    for p in parts {
        for m in &p.meshes {
            let (at, n) = (format!("{}/{}", p.name, m.name), m.verts.len());
            if n == 0 {
                out.push(format!("{at}: empty mesh"));
                continue;
            }
            if m.weights.is_empty() {
                out.push(format!("{at}: no weights (the whole mesh will follow the fallback bone)"));
            } else {
                let mut sum = vec![0.0; n];
                m.weights.iter().for_each(|(_, w)| sum.iter_mut().zip(w).for_each(|(s, w)| *s += w));
                match sum.iter().filter(|s| **s <= 1e-6).count() {
                    0 => {}
                    none => out.push(format!("{at}: {none} of {n} vertices have no bone weight")),
                }
            }
            if m.uv.is_none() {
                out.push(format!("{at}: no UV"));
            }
            let mut used = vec![false; n];
            m.faces.iter().flatten().for_each(|&v| used[v as usize] = true);
            match used.iter().filter(|u| !**u).count() {
                0 => {}
                free => out.push(format!("{at}: {free} vertices are not used by any face")),
            }
        }
    }
    let used: HashSet<&str> = parts.iter().flat_map(|p| p.materials.iter().flat_map(files)).collect();
    let unused: BTreeSet<&str> = parts.iter().flat_map(|p| &p.textures).map(|t| t.file.as_str()).filter(|f| !used.contains(f)).collect();
    if !unused.is_empty() {
        let few: Vec<_> = unused.iter().take(8).copied().collect();
        let more = if unused.len() > 8 { format!(" (+{} more)", unused.len() - 8) } else { String::new() };
        out.push(format!("textures written but no material uses them: {}{more}", few.join(", ")));
    }
    out
}

fn files(m: &Material) -> impl Iterator<Item = &str> {
    [&m.texture, &m.toon, &m.sphere].into_iter().map(String::as_str).filter(|f| !f.is_empty())
}

/// Textures a material names and no part made.
pub fn missing(parts: &[Part]) -> Vec<String> {
    let made: HashSet<&str> = parts.iter().flat_map(|p| &p.textures).map(|t| t.file.as_str()).collect();
    let of = |p: &Part| {
        let lost = |m: &Material| files(m).filter(|f| !made.contains(f)).map(|f| format!("{}/{}: {f}", p.name, m.name)).collect::<Vec<_>>();
        p.materials.iter().flat_map(lost).collect::<Vec<_>>()
    };
    parts.iter().flat_map(of).collect()
}
