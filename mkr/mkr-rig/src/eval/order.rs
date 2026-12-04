//! The evaluation order: nodes at bone granularity (an object's transform; a pose bone, its matrix then its
//! constraint stack; an IK tree), edges from parents, constraint targets, IK targets and poles; a topological order
//! stable by node index, built once.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use anyhow::{Result, bail};

use super::build::{Arm, ObjParent, ObjectNode, Target};
use crate::ik;

/// One step of a frame's evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Object(usize),
    Bone(usize, usize),
    Tree(usize),
}

/// An IK tree (`ik::trees`) of an armature: its goals index the armature's `iks`.
#[derive(Clone, Debug)]
pub(super) struct Tree {
    pub arm: usize,
    pub ik: ik::Tree,
    /// Off when a setting of it is not implemented (it is then left before IK).
    pub solve: bool,
}

/// Every armature's IK trees, each armature's in the order Blender solves them. The constraints are the bones'
/// active IK constraints (not muted, a target, an influence animated or above 0) in `pose.bones` order; one whose
/// influence is 0 on a frame is left out of the solve on that frame (Blender would build no tree for it then: the
/// structure here is the one with every constraint on, decided once).
pub(super) fn trees(arms: &[Arm]) -> Result<Vec<Tree>> {
    let mut out = Vec::new();
    for (a, arm) in arms.iter().enumerate() {
        if arm.rest_position || arm.iks.is_empty() {
            continue;
        }
        let parents: Vec<Option<usize>> = arm.bones.iter().map(|b| b.parent).collect();
        let cons: Vec<ik::Constraint> = arm
            .iks
            .iter()
            .map(|c| ik::Constraint { owner: c.owner, chain_count: c.chain_count, use_tail: c.use_tail, iterations: c.iterations })
            .collect();
        out.extend(ik::trees(&parents, &cons)?.into_iter().map(|t| Tree { arm: a, ik: t, solve: true }));
    }
    Ok(out)
}

/// The order, and which nodes IK moves (the trees' bones and everything that depends on a tree).
pub(super) struct Order {
    pub steps: Vec<Step>,
    /// Per arm, per bone.
    pub ik_bones: Vec<Vec<bool>>,
    /// Per scene object.
    pub ik_objects: Vec<bool>,
}

pub(super) fn order(objects: &[ObjectNode], arms: &[Arm], trees: &[Tree], names: &dyn Fn(Step) -> String) -> Result<Order> {
    // Node ids: objects, then each arm's bones, then trees.
    let n_obj = objects.len();
    let mut bone_base = Vec::with_capacity(arms.len());
    let mut n = n_obj;
    for arm in arms {
        bone_base.push(n);
        n += arm.bones.len();
    }
    let tree_base = n;
    n += trees.len();
    // Per bone, the trees that hold it, in solve order (a later tree on the same root starts from an earlier one's
    // result for the bones they share).
    let mut trees_of: Vec<Vec<Vec<usize>>> = arms.iter().map(|a| vec![Vec::new(); a.bones.len()]).collect();
    for (t, tree) in trees.iter().enumerate() {
        for &b in &tree.ik.bones {
            trees_of[tree.arm][b].push(t);
        }
    }
    let step = |id: usize| -> Step {
        if id < n_obj {
            Step::Object(id)
        } else if id >= tree_base {
            Step::Tree(id - tree_base)
        } else {
            let a = bone_base.partition_point(|&b| b <= id) - 1;
            Step::Bone(a, id - bone_base[a])
        }
    };
    // A node's result as others read it: a tree's bone is final after its last tree.
    let final_bone = |a: usize, b: usize| trees_of[a][b].last().map_or(bone_base[a] + b, |&t| tree_base + t);
    // Bone `b` as it stands before tree `before` (the last earlier tree that holds it, else its own node).
    let bone_before = |a: usize, b: usize, before: usize| {
        trees_of[a][b].iter().rev().find(|&&t| t < before).map_or(bone_base[a] + b, |&t| tree_base + t)
    };
    let final_target = |t: &Target| match *t {
        Target::Object(o) => objects[o].live.then_some(o),
        Target::Bone { arm, bone, .. } => Some(final_bone(arm, bone)),
    };

    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (o, node) in objects.iter().enumerate() {
        if !node.live {
            continue;
        }
        match node.parent {
            Some(ObjParent::Object(p)) if objects[p].live => deps[o].push(p),
            Some(ObjParent::Bone { arm, bone, .. }) => deps[o].push(final_bone(arm, bone)),
            _ => {}
        }
        deps[o].extend(node.constraints.iter().filter_map(|c| c.target.as_ref().and_then(final_target)));
    }
    for (a, arm) in arms.iter().enumerate() {
        for (b, bone) in arm.bones.iter().enumerate() {
            let id = bone_base[a] + b;
            deps[id].push(arm.object);
            if let Some(p) = bone.parent {
                // The parent as it stands when this bone's first tree starts (final, when the bone is in none).
                deps[id].push(match trees_of[a][b].first() {
                    Some(&t) => bone_before(a, p, t),
                    None => final_bone(a, p),
                });
            }
            deps[id].extend(bone.constraints.iter().filter_map(|c| c.target.as_ref().and_then(final_target)));
        }
    }
    for (t, tree) in trees.iter().enumerate() {
        let arm = &arms[tree.arm];
        let id = tree_base + t;
        deps[id].extend(tree.ik.bones.iter().map(|&b| bone_before(tree.arm, b, t)));
        for &(k, _) in &tree.ik.goals {
            let ik = &arm.iks[k];
            deps[id].extend(final_target(&ik.target));
            deps[id].extend(ik.pole.as_ref().and_then(final_target));
        }
    }

    // Kahn's algorithm, the smallest ready id first.
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut waiting = vec![0usize; n];
    for (id, d) in deps.iter_mut().enumerate() {
        d.sort_unstable();
        d.dedup();
        waiting[id] = d.len();
        for &p in d.iter() {
            users[p].push(id);
        }
    }
    let live = |id: usize| id >= n_obj || objects[id].live;
    let mut ready: BinaryHeap<Reverse<usize>> = (0..n).filter(|&id| waiting[id] == 0).map(Reverse).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(id)) = ready.pop() {
        order.push(id);
        for &u in &users[id] {
            waiting[u] -= 1;
            if waiting[u] == 0 {
                ready.push(Reverse(u));
            }
        }
    }
    if order.len() < n {
        // Name one cycle: walk from a stuck node along stuck dependencies until a node repeats.
        let stuck = |id: usize| waiting[id] > 0;
        let mut path = vec![(0..n).find(|&id| stuck(id)).unwrap()];
        loop {
            let cur = *path.last().unwrap();
            let next = deps[cur].iter().copied().find(|&d| stuck(d)).unwrap();
            if let Some(at) = path.iter().position(|&p| p == next) {
                let cycle: Vec<String> = path[at..].iter().rev().map(|&id| names(step(id))).collect();
                bail!("a dependency cycle: {} (each needs the one before it)", cycle.join(" -> "));
            }
            path.push(next);
        }
    }

    // What depends on a tree.
    let mut affected = vec![false; n];
    let mut stack: Vec<usize> = (tree_base..n).collect();
    for tree in trees {
        for &b in &tree.ik.bones {
            affected[bone_base[tree.arm] + b] = true;
        }
    }
    while let Some(id) = stack.pop() {
        for &u in &users[id] {
            if !affected[u] {
                affected[u] = true;
                stack.push(u);
            }
        }
    }
    Ok(Order {
        steps: order.into_iter().filter(|&id| live(id)).map(step).collect(),
        ik_bones: arms.iter().enumerate().map(|(a, arm)| (0..arm.bones.len()).map(|b| affected[bone_base[a] + b]).collect()).collect(),
        ik_objects: (0..n_obj).map(|o| affected[o]).collect(),
    })
}
