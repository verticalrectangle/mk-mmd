//! A hand of an armature as the grip solvers take it: its bones and its skin at rest.

use crate::member::Side;
use crate::rig::{BoneMap, bone, model_meshes};
use anyhow::{Result, bail};
use glam::{DMat3, DVec3};
use mk_base::bonemap;
use mk_base::xf::Matrix4;
use mk_scene::{ObjectId, Scene};
use mkr_solve::grip::hand::Skin;
use std::collections::HashSet;

/// The forearm's bones: their skin counts as the hand's surroundings.
const FOREARM: [&str; 9] = [
    "elbow", "arm_twist", "arm_twist1", "arm_twist2", "arm_twist3", "wrist_twist", "wrist_twist1", "wrist_twist2", "wrist_twist3",
];
/// Metres from the wrist's head the skin is taken within.
pub const RADIUS: f64 = 0.16;
/// The wrist, and four entries a finger.
pub const CHAIN: usize = 21;

/// One hand of an armature for the grip solvers, in the world at rest: the wrist and the five fingers' bones, and the skin
/// within `radius` of the wrist with its weights on them (the last column everything else, which stays put).
pub fn skin(sc: &mut Scene, arm: ObjectId, map: &BoneMap, side: Side, radius: f64) -> Result<Skin> {
    let world = sc.world(arm)?;
    let m = world.to_f64();
    let at = |p: [f64; 3]| -> DVec3 { std::array::from_fn(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3]).into() };
    let mut names: Vec<Option<&str>> = vec![map.get(&side.of("wrist"))];
    let mut missing: Vec<String> = names[0].is_none().then(|| side.of("wrist")).into_iter().collect();
    for (_, stems) in bonemap::FINGERS {
        for (k, stem) in stems.iter().enumerate() {
            let name = map.get(&side.of(stem));
            if name.is_none() && k < 3 {
                missing.push(side.of(stem));
            }
            names.push(name);
        }
    }
    if !missing.is_empty() {
        bail!("the {} hand needs these bones, which the model lacks: {}", side.letter(), missing.join(", "));
    }
    let place = |b: &str| names.iter().position(|n| *n == Some(b));
    let (mut heads, mut tails) = (vec![DVec3::ZERO; CHAIN], vec![DVec3::ZERO; CHAIN]);
    let (mut turns, mut parents) = (vec![DMat3::IDENTITY; CHAIN], vec![-1i64; CHAIN]);
    for (i, name) in names.iter().enumerate() {
        let Some(name) = name else { continue };
        let b = bone(sc, arm, name)?;
        (heads[i], tails[i]) = (at(b.head_local), at(b.tail_local));
        let l = &b.matrix_local;
        let col = |j: usize| -> DVec3 { std::array::from_fn(|r| (0..3).fold(0.0, |s, k| s + m[r][k] * l[4 * k + j])).into() };
        turns[i] = DMat3::from_cols(col(0).normalize(), col(1).normalize(), col(2).normalize());
        parents[i] = b.parent.as_deref().and_then(place).map_or(-1, |p| p as i64);
    }

    let bones: HashSet<&str> = sc[sc.armature_of(arm)?].bones.iter().map(|b| b.name.as_str()).collect();
    let fore: Vec<&str> = FOREARM.iter().filter_map(|s| map.get(&side.of(s))).collect();
    let bones: HashSet<String> = bones.into_iter().map(str::to_owned).collect();
    let (mut v, mut w) = (Vec::new(), Vec::new());
    let mut row: Vec<(u32, f64)> = Vec::new();
    for mesh in model_meshes(sc, arm) {
        let own: Matrix4 = sc.world(mesh)?;
        let geo = sc.geometry(mesh)?;
        let o = own.to_f64();
        /// What a group's weight counts as.
        #[derive(Clone, Copy)]
        enum Of {
            Chain(usize),
            Fore,
            Other,
            None,
        }
        let groups: Vec<Of> = geo
            .vertex_groups
            .iter()
            .map(|g| match place(g) {
                Some(i) => Of::Chain(i),
                None if fore.contains(&g.as_str()) => Of::Fore,
                None if bones.contains(g) => Of::Other,
                None => Of::None,
            })
            .collect();
        for (i, p) in geo.positions.iter().enumerate() {
            let p = p.map(f64::from);
            let p: DVec3 = std::array::from_fn(|r| o[r][0] * p[0] + o[r][1] * p[1] + o[r][2] * p[2] + o[r][3]).into();
            if (p - heads[0]).length() > radius {
                continue;
            }
            row.clear();
            let mut near = false;
            for e in geo.deform_offsets[i] as usize..geo.deform_offsets[i + 1] as usize {
                let (g, weight) = (geo.deform_groups[e], f64::from(geo.deform_weights[e]));
                let of = groups.get(g as usize).copied().unwrap_or(Of::None);
                if matches!(of, Of::None) || weight <= 0.0 {
                    continue;
                }
                near |= !matches!(of, Of::Other);
                match row.iter_mut().find(|r| r.0 == g) {
                    Some(r) => r.1 += weight,
                    None => row.push((g, weight)),
                }
            }
            if !near {
                continue;
            }
            let total = row.iter().fold(0.0, |s, r| s + r.1);
            let first = w.len();
            w.resize(first + CHAIN + 1, 0.0);
            for &(g, weight) in &row {
                let k = if let Of::Chain(k) = groups[g as usize] { k } else { CHAIN };
                w[first + k] += weight / total;
            }
            v.push(p);
        }
    }
    if v.is_empty() {
        let (wrist, arm) = (names[0].unwrap_or(""), &sc[arm].name);
        bail!("no skin vertices within {radius} m of {wrist}: is the model's mesh skinned to {arm}?");
    }
    // a tip bone the model lacks: the finger goes on to where its last bone's skin ends
    for i in (0..CHAIN).filter(|&i| names[i].is_none()) {
        let p = i - 1;
        let step = heads[p] - heads[p - 1];
        let (len, d) = (step.length(), step.normalize());
        let top = |w: &[f64]| (1..w.len()).fold(0, |a, b| if w[b] > w[a] { b } else { a });
        let own = v.iter().zip(w.chunks_exact(CHAIN + 1)).filter(|(_, w)| top(w) == p).map(|(v, _)| (*v - heads[p]).dot(d));
        let end = own.reduce(f64::max).unwrap_or(0.6 * len).clamp(0.4 * len, 1.4 * len);
        heads[i] = heads[p] + d * end;
        tails[i] = heads[i] + d * 0.3 * end;
        turns[i] = turns[p];
        parents[i] = p as i64;
    }
    let mut chain = [DVec3::NAN; 3];
    for (c, stem) in chain.iter_mut().zip(["arm", "elbow", "wrist"]) {
        if let Some(b) = map.get(&side.of(stem)) {
            *c = at(bone(sc, arm, b)?.head_local);
        }
    }
    Ok(Skin {
        side: if side.right() { 'R' } else { 'L' },
        names: names.iter().map(|n| n.unwrap_or("").to_owned()).collect(),
        parents,
        heads,
        tails,
        rest_rot: turns,
        v,
        w,
        arm_chain: chain,
    })
}
