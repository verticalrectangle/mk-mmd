//! The evaluation order: nodes at bone granularity (an object's transform; a pose bone, its matrix then its
//! constraint stack; an IK tree; a driver that reads a transform), edges from parents, constraint targets, IK targets
//! and poles, drivers' targets and the slots they write; a topological order stable by node index, built once. A
//! scope ([`Graph::closure`]) is a set of nodes and everything they depend on.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Result, bail};

use super::build::{Arm, ObjParent, ObjectNode, Target};
use crate::ik;

/// One step of a frame's evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Object(usize),
    Bone(usize, usize),
    Tree(usize),
    /// A transform driver (`anim::Animation::transform_drivers` index).
    Driver(usize),
}

/// An IK tree (`ik::trees`) of an armature: its goals index the armature's `iks`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Tree {
    pub arm: usize,
    pub ik: ik::Tree,
    /// Off when a setting of it is not implemented (it is then left before IK).
    pub solve: bool,
}

/// A transform driver as the order sees it: what it reads and the slot it writes.
pub(super) struct DriverDeps {
    pub slot: usize,
    /// The objects and bones it reads.
    pub targets: Vec<Target>,
    /// The slots its variables read.
    pub reads: Vec<usize>,
}

/// Every armature's IK trees, each armature's in the order Blender solves them. The constraints are the bones'
/// active IK constraints (not muted, valid, a target) in `pose.bones` order; one whose influence is 0 on a frame
/// stays in its tree at influence 0 (measured: the solve then holds its chain's end where it was).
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

/// The dependency graph: node ids are the objects, then each arm's bones, then the trees, then the drivers.
pub(super) struct Graph {
    n_obj: usize,
    bone_base: Vec<usize>,
    tree_base: usize,
    driver_base: usize,
    /// Per arm, per bone: the trees that hold it, in solve order.
    trees_of: Vec<Vec<Vec<usize>>>,
    deps: Vec<Vec<usize>>,
    /// Evaluated nodes (not the objects left as saved), in topological order.
    order: Vec<usize>,
    /// Per arm, per bone: whether IK moves it (a tree's bone, or a bone that depends on a tree).
    pub ik_bones: Vec<Vec<bool>>,
    /// Per scene object: whether IK moves it.
    pub ik_objects: Vec<bool>,
}

impl Graph {
    /// A graph of nothing (before [`graph`] makes the real one).
    pub fn empty() -> Graph {
        Graph {
            n_obj: 0,
            bone_base: Vec::new(),
            tree_base: 0,
            driver_base: 0,
            trees_of: Vec::new(),
            deps: Vec::new(),
            order: Vec::new(),
            ik_bones: Vec::new(),
            ik_objects: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.deps.len()
    }

    pub fn step(&self, id: usize) -> Step {
        if id < self.n_obj {
            Step::Object(id)
        } else if id >= self.driver_base {
            Step::Driver(id - self.driver_base)
        } else if id >= self.tree_base {
            Step::Tree(id - self.tree_base)
        } else {
            let a = self.bone_base.partition_point(|&b| b <= id) - 1;
            Step::Bone(a, id - self.bone_base[a])
        }
    }

    /// The node that gives a bone's final matrix (its last tree, else its own node).
    pub fn final_bone(&self, a: usize, b: usize) -> usize {
        self.trees_of[a][b].last().map_or(self.bone_base[a] + b, |&t| self.tree_base + t)
    }

    pub fn id(&self, s: Step) -> usize {
        match s {
            Step::Object(o) => o,
            Step::Bone(a, b) => self.bone_base[a] + b,
            Step::Tree(t) => self.tree_base + t,
            Step::Driver(i) => self.driver_base + i,
        }
    }

    /// The nodes a step reads.
    pub fn deps(&self, s: Step) -> &[usize] {
        &self.deps[self.id(s)]
    }

    /// The node that gives bone `b` as it stands before tree `t`: the last earlier tree that holds it, else its own.
    pub fn bone_before(&self, a: usize, b: usize, t: usize) -> usize {
        self.trees_of[a][b].iter().rev().find(|&&x| x < t).map_or(self.bone_base[a] + b, |&x| self.tree_base + x)
    }

    /// The node of transform driver `i`.
    pub fn driver(&self, i: usize) -> usize {
        self.driver_base + i
    }

    /// Every step, in order.
    pub fn steps(&self) -> Vec<Step> {
        self.order.iter().map(|&id| self.step(id)).collect()
    }

    /// This graph with objects put at the end of the objects (`live`: which are evaluated) that depend on nothing and that
    /// nothing depends on: [`graph`]'s own order with them, which takes the smallest ready node first.
    pub fn with_objects(&self, live: &[bool]) -> Graph {
        let (n, k) = (self.n_obj, live.len());
        let moved = |id: usize| if id < n { id } else { id + k };
        let old = |d: &[Vec<usize>]| d.iter().map(|d| d.iter().map(|&id| moved(id)).collect()).collect::<Vec<_>>();
        let mut deps = Vec::with_capacity(self.deps.len() + k);
        deps.extend(old(&self.deps[..n]));
        deps.resize_with(n + k, Vec::new);
        deps.extend(old(&self.deps[n..]));
        // ready from the start, they come once no old object is, before the first of what follows the objects
        let at = self.order.iter().position(|&id| id >= n).unwrap_or(self.order.len());
        let mut order = Vec::with_capacity(self.order.len() + k);
        order.extend_from_slice(&self.order[..at]);
        order.extend((0..k).filter(|&i| live[i]).map(|i| n + i));
        order.extend(self.order[at..].iter().map(|&id| moved(id)));
        let mut ik_objects = self.ik_objects.clone();
        ik_objects.resize(n + k, false);
        Graph {
            n_obj: n + k,
            bone_base: self.bone_base.iter().map(|b| b + k).collect(),
            tree_base: self.tree_base + k,
            driver_base: self.driver_base + k,
            trees_of: self.trees_of.clone(),
            deps,
            order,
            ik_bones: self.ik_bones.clone(),
            ik_objects,
        }
    }

    /// The steps of the nodes `wanted` and of everything they depend on, in order.
    pub fn closure(&self, wanted: &[usize]) -> Vec<Step> {
        self.closure_by(&self.ranks(), wanted, &mut Vec::new())
    }

    /// Node -> its place in the order (`u32::MAX`: it is not evaluated).
    pub fn ranks(&self) -> Vec<u32> {
        let mut rank = vec![u32::MAX; self.len()];
        self.order.iter().enumerate().for_each(|(k, &id)| rank[id] = k as u32);
        rank
    }

    /// [`Graph::closure`] by [`Graph::ranks`] at the cost of what it finds, for many of them. `seen`: scratch, false throughout.
    pub fn closure_by(&self, rank: &[u32], wanted: &[usize], seen: &mut Vec<bool>) -> Vec<Step> {
        seen.resize(self.len(), false);
        let mut stack = wanted.to_vec();
        let mut found = Vec::new();
        while let Some(id) = stack.pop() {
            if !std::mem::replace(&mut seen[id], true) {
                found.push(id);
                stack.extend(self.deps[id].iter().copied().filter(|&d| !seen[d]));
            }
        }
        found.iter().for_each(|&id| seen[id] = false);
        found.retain(|&id| rank[id] != u32::MAX);
        found.sort_unstable_by_key(|&id| rank[id]);
        found.into_iter().map(|id| self.step(id)).collect()
    }
}

/// What reads slots, for the drivers' users: per object, per arm and bone, per tree, the slots it reads.
pub(super) struct Reads<'r> {
    pub objects: &'r [Vec<usize>],
    pub bones: &'r [Vec<Vec<usize>>],
    pub trees: &'r [Vec<usize>],
}

pub(super) fn graph(
    objects: &[ObjectNode],
    arms: &[Arm],
    trees: &[Tree],
    drivers: &[DriverDeps],
    reads: &Reads,
    names: &dyn Fn(Step) -> String,
) -> Result<Graph> {
    let n_obj = objects.len();
    let mut bone_base = Vec::with_capacity(arms.len());
    let mut n = n_obj;
    for arm in arms {
        bone_base.push(n);
        n += arm.bones.len();
    }
    let tree_base = n;
    n += trees.len();
    let driver_base = n;
    n += drivers.len();
    // Per bone, the trees that hold it, in solve order (a later tree on the same root starts from an earlier one's
    // result for the bones they share).
    let mut trees_of: Vec<Vec<Vec<usize>>> = arms.iter().map(|a| vec![Vec::new(); a.bones.len()]).collect();
    for (t, tree) in trees.iter().enumerate() {
        for &b in &tree.ik.bones {
            trees_of[tree.arm][b].push(t);
        }
    }
    let mut g = Graph { n_obj, bone_base, tree_base, driver_base, trees_of, deps: vec![Vec::new(); n], order: Vec::new(), ik_bones: Vec::new(), ik_objects: Vec::new() };
    let final_target = |g: &Graph, t: &Target| match *t {
        Target::Object(o) => objects[o].live.then_some(o),
        Target::Bone { arm, bone, .. } => Some(g.final_bone(arm, bone)),
    };
    let writer: HashMap<usize, usize> = drivers.iter().enumerate().map(|(i, d)| (d.slot, driver_base + i)).collect();
    let writers = |slots: &[usize]| slots.iter().filter_map(|s| writer.get(s).copied()).collect::<Vec<usize>>();

    let mut deps = std::mem::take(&mut g.deps);
    for (o, node) in objects.iter().enumerate() {
        if !node.live {
            continue;
        }
        match node.parent {
            Some(ObjParent::Object(p)) if objects[p].live => deps[o].push(p),
            Some(ObjParent::Bone { arm, bone, .. }) => deps[o].push(g.final_bone(arm, bone)),
            _ => {}
        }
        deps[o].extend(node.constraints.iter().filter_map(|c| c.target.as_ref().and_then(|t| final_target(&g, t))));
        deps[o].extend(writers(&reads.objects[o]));
    }
    for (a, arm) in arms.iter().enumerate() {
        for (b, bone) in arm.bones.iter().enumerate() {
            let id = g.bone_base[a] + b;
            deps[id].push(arm.object);
            if let Some(p) = bone.parent {
                // The parent as it stands when this bone's first tree starts (final, when the bone is in none).
                deps[id].push(match g.trees_of[a][b].first() {
                    Some(&t) => g.bone_before(a, p, t),
                    None => g.final_bone(a, p),
                });
            }
            deps[id].extend(bone.constraints.iter().filter_map(|c| c.target.as_ref().and_then(|t| final_target(&g, t))));
            deps[id].extend(writers(&reads.bones[a][b]));
        }
    }
    for (t, tree) in trees.iter().enumerate() {
        let arm = &arms[tree.arm];
        let id = tree_base + t;
        deps[id].extend(tree.ik.bones.iter().map(|&b| g.bone_before(tree.arm, b, t)));
        for &(k, _) in &tree.ik.goals {
            let ik = &arm.iks[k];
            deps[id].extend(final_target(&g, &ik.target));
            deps[id].extend(ik.pole.as_ref().and_then(|p| final_target(&g, p)));
        }
        deps[id].extend(writers(&reads.trees[t]));
    }
    for (i, d) in drivers.iter().enumerate() {
        let id = driver_base + i;
        deps[id].extend(d.targets.iter().filter_map(|t| final_target(&g, t)));
        deps[id].extend(writers(&d.reads));
    }
    g.deps = deps;

    // Kahn's algorithm, the smallest ready id first.
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut waiting = vec![0usize; n];
    for (id, d) in g.deps.iter_mut().enumerate() {
        d.sort_unstable();
        d.dedup();
        waiting[id] = d.len();
        for &p in d.iter() {
            users[p].push(id);
        }
    }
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
            let next = g.deps[cur].iter().copied().find(|&d| stuck(d)).unwrap();
            if let Some(at) = path.iter().position(|&p| p == next) {
                let cycle: Vec<String> = path[at..].iter().rev().map(|&id| names(g.step(id))).collect();
                bail!("a dependency cycle: {} (each needs the one before it)", cycle.join(" -> "));
            }
            path.push(next);
        }
    }

    // What depends on a tree.
    let mut affected = vec![false; n];
    let mut stack: Vec<usize> = (tree_base..driver_base).collect();
    for tree in trees {
        for &b in &tree.ik.bones {
            affected[g.bone_base[tree.arm] + b] = true;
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
    g.order = order.into_iter().filter(|&id| id >= n_obj || objects[id].live).collect();
    g.ik_bones = arms.iter().enumerate().map(|(a, arm)| (0..arm.bones.len()).map(|b| affected[g.bone_base[a] + b]).collect()).collect();
    g.ik_objects = (0..n_obj).map(|o| affected[o]).collect();
    Ok(g)
}
