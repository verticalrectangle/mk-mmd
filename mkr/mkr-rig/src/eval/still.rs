//! Frames one after another: a step whose inputs hold the bits they had on the frame evaluated before is not run again.
//! A cast held for several frames, a hidden member, a limb at rest cost a frame no more than the comparison of the
//! slots they read. The results are [`Evaluator::eval_cut`]'s to the bit, whatever the order of the frames.

use std::sync::{Arc, OnceLock};

use anyhow::Result;

use super::order::Step;
use super::{Cut, Evaluator, ObjectSpaces, State};
use crate::frame::Frame;
use crate::math::DMat4;

const NONE: u32 = u32::MAX;

/// What a [`Cut`]'s steps read, by their place in it.
#[derive(Debug)]
pub(super) struct Plan {
    /// The slots read; the steps that read slot i of these are `readers[reader_start[i] .. reader_start[i + 1]]`.
    slots: Vec<u32>,
    reader_start: Vec<u32>,
    readers: Vec<u32>,
    /// The steps that read what step i gives (all later ones): `users[user_start[i] .. user_start[i + 1]]`.
    user_start: Vec<u32>,
    users: Vec<u32>,
    /// The objects a keyed `hide_viewport` hides on some frames.
    kept: Vec<(u32, usize)>,
    /// The transform drivers (run on every frame: their expressions may read it).
    drivers: Vec<u32>,
    /// The IK trees: their step, the tree, where the poses their bones had before them lie in `Walk::before`.
    trees: Vec<(u32, usize, usize)>,
    before: usize,
    /// The order a frame runs in: a step, or trees none of which reads another (their places in `trees`), solved
    /// together.
    order: Vec<Run>,
    /// Off when a step reads a bone as it stands before a later tree that need not run with it: every step then runs
    /// on every frame.
    sound: bool,
}

#[derive(Debug, Clone)]
enum Run {
    Step(u32),
    Trees(std::ops::Range<u32>),
}

/// The steps in an order that has the IK trees side by side: whatever is ready before a tree, then the trees ready by
/// then as one group. `users` by step; a step that reads a bone before a tree moves it comes before that tree. The
/// trees in the order run, and the order.
fn order(ev: &Evaluator, steps: &[Step], users: &[Vec<u32>], at: &[u32]) -> (Vec<u32>, Vec<Run>) {
    let mut after: Vec<Vec<u32>> = users.to_vec();
    for (i, &s) in steps.iter().enumerate() {
        let Step::Tree(t) = s else { continue };
        let tree = &ev.trees[t];
        for &b in &tree.ik.bones {
            let was = at[ev.graph.bone_before(tree.arm, b, t)];
            if was != NONE {
                for &r in &users[was as usize] {
                    if r != i as u32 {
                        after[r as usize].push(i as u32);
                    }
                }
            }
        }
    }
    let mut waits = vec![0u32; steps.len()];
    after.iter().flatten().for_each(|&u| waits[u as usize] += 1);
    let (mut trees, mut runs) = (Vec::new(), Vec::with_capacity(steps.len()));
    let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<u32>> =
        (0..steps.len() as u32).filter(|&i| waits[i as usize] == 0).map(std::cmp::Reverse).collect();
    let mut group: Vec<u32> = Vec::new();
    loop {
        let done = if let Some(std::cmp::Reverse(i)) = ready.pop() {
            if matches!(steps[i as usize], Step::Tree(_)) {
                group.push(i);
                continue;
            }
            runs.push(Run::Step(i));
            vec![i]
        } else if group.is_empty() {
            return (trees, runs);
        } else {
            let from = trees.len() as u32;
            trees.extend_from_slice(&group);
            runs.push(Run::Trees(from..trees.len() as u32));
            std::mem::take(&mut group)
        };
        for i in done {
            for &u in &after[i as usize] {
                waits[u as usize] -= 1;
                if waits[u as usize] == 0 {
                    ready.push(std::cmp::Reverse(u));
                }
            }
        }
    }
}

/// [`Cut`]'s plan, made when first walked. Clones share it.
#[derive(Debug, Clone, Default)]
pub(super) struct Lazy(Arc<OnceLock<Plan>>);

/// Compressed lists: `of[i]`'s entries one after another, and where each begins.
fn lists(of: &[Vec<u32>]) -> (Vec<u32>, Vec<u32>) {
    let mut start = Vec::with_capacity(of.len() + 1);
    start.push(0);
    let mut all = Vec::with_capacity(of.iter().map(Vec::len).sum());
    for l in of {
        all.extend_from_slice(l);
        start.push(all.len() as u32);
    }
    (start, all)
}

impl Plan {
    fn new(ev: &Evaluator, cut: &Cut) -> Plan {
        let steps = &cut.steps;
        let mut at = vec![NONE; ev.graph.len()];
        for (i, &s) in steps.iter().enumerate() {
            at[ev.graph.id(s)] = i as u32;
        }
        let mut users = vec![Vec::new(); steps.len()];
        for (i, &s) in steps.iter().enumerate() {
            for &d in ev.graph.deps(s) {
                if at[d] != NONE {
                    users[at[d] as usize].push(i as u32);
                }
            }
        }
        // A tree also reads its root's parent, as it stands before the tree.
        for (i, &s) in steps.iter().enumerate() {
            let Step::Tree(t) = s else { continue };
            let tree = &ev.trees[t];
            if let Some(p) = ev.arms[tree.arm].bones[tree.ik.bones[0]].parent {
                let was = at[ev.graph.bone_before(tree.arm, p, t)];
                if was != NONE && !users[was as usize].contains(&(i as u32)) {
                    users[was as usize].push(i as u32);
                }
            }
        }
        // A bone in several states: whoever reads one a later tree changes must make that tree run too.
        let mut sound = true;
        for (i, &s) in steps.iter().enumerate() {
            let Step::Tree(t) = s else { continue };
            let tree = &ev.trees[t];
            for &b in &tree.ik.bones {
                let was = at[ev.graph.bone_before(tree.arm, b, t)];
                sound &= was == NONE || users[was as usize].iter().all(|&r| r as usize >= i || users[r as usize].contains(&(i as u32)));
            }
        }
        let mut read: Vec<(u32, u32)> = Vec::new();
        let mut l = Vec::new();
        for (i, &s) in steps.iter().enumerate() {
            l.clear();
            ev.read_by(s, &mut l);
            read.extend(l.iter().map(|&x| (x as u32, i as u32)));
        }
        read.sort_unstable();
        read.dedup();
        let (mut slots, mut reader_start) = (Vec::new(), Vec::new());
        for (i, r) in read.iter().enumerate() {
            if slots.last() != Some(&r.0) {
                slots.push(r.0);
                reader_start.push(i as u32);
            }
        }
        reader_start.push(read.len() as u32);
        let (grouped, order) = order(ev, steps, &users, &at);
        let mut before = 0;
        let trees = grouped.into_iter().map(|i| {
            let Step::Tree(t) = steps[i as usize] else { unreachable!("a group holds trees") };
            before += ev.trees[t].ik.bones.len();
            (i, t, before - ev.trees[t].ik.bones.len())
        }).collect();
        let (mut kept, mut drivers) = (Vec::new(), Vec::new());
        for (i, &s) in steps.iter().enumerate() {
            match s {
                Step::Object(o) if ev.kept_of[o] != NONE => kept.push((i as u32, o)),
                Step::Driver(_) => drivers.push(i as u32),
                _ => {}
            }
        }
        let (user_start, users) = lists(&users);
        Plan { slots, reader_start, readers: read.into_iter().map(|r| r.1).collect(), user_start, users, kept, drivers, trees, before, order, sound }
    }
}

/// One thread's walk over the frames of a [`Cut`]: its scratch, the frame it stands on and what that frame's steps
/// read. For the evaluator and the cut it was begun with.
pub struct Walk {
    st: State,
    out: Frame,
    /// The slots of `Plan::slots` on the frame before, by their bits.
    was: Vec<u64>,
    /// Per step: whether it runs on this frame.
    runs: Vec<bool>,
    /// Per step: a hidden object, its matrix already there.
    held: Vec<bool>,
    before: Vec<DMat4>,
    begun: bool,
}

impl Walk {
    pub fn new(ev: &Evaluator) -> Walk {
        Walk { st: ev.state(), out: ev.new_frame(), was: Vec::new(), runs: Vec::new(), held: Vec::new(), before: Vec::new(), begun: false }
    }
    /// The frame it stands on: the cut's slots and matrices.
    pub fn frame(&self) -> &Frame {
        &self.out
    }
    /// Per step of the cut: whether the last frame ran it. What a step gives is the frame's before when it did not.
    pub fn ran(&self) -> &[bool] {
        &self.runs
    }
    /// Makes it one for another cut or evaluator of the same scene layout; its memory stays.
    pub fn restart(&mut self) {
        self.begun = false;
    }
}

impl Cut {
    /// Per (armature in `Frame::bones`, bone), per object: the steps that write its matrix, by their place.
    pub fn places(&self) -> impl Iterator<Item = (usize, Place)> + '_ {
        self.steps.iter().enumerate().filter_map(|(i, s)| match *s {
            Step::Object(o) => Some((i, Place::Object(o))),
            Step::Bone(a, b) => Some((i, Place::Bone(a, b))),
            _ => None,
        })
    }
}

/// What a step of a cut gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Object(usize),
    Bone(usize, usize),
}

fn same_matrix(a: &DMat4, b: &DMat4) -> bool {
    a.to_cols_array().iter().zip(&b.to_cols_array()).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn same_space(a: &ObjectSpaces, b: &ObjectSpaces) -> bool {
    match (a, b) {
        (ObjectSpaces::Free(a), ObjectSpaces::Free(b)) | (ObjectSpaces::Parented(a), ObjectSpaces::Parented(b)) => same_matrix(a, b),
        _ => false,
    }
}

impl Evaluator<'_> {
    /// [`Evaluator::eval_cut`] on `frame`, running only the steps whose inputs changed since `w`'s frame before.
    pub fn walk(&self, cut: &Cut, w: &mut Walk, frame: f64) -> Result<()> {
        let plan = cut.plan.0.get_or_init(|| Plan::new(self, cut));
        let ok = self.walk_on(cut, plan, w, frame);
        // A frame that failed leaves part of itself.
        w.begun = ok.is_ok();
        ok
    }

    fn walk_on(&self, cut: &Cut, plan: &Plan, w: &mut Walk, frame: f64) -> Result<()> {
        let Walk { st, out, was, runs, held, before, begun } = w;
        out.frame = frame;
        self.anim.eval_part(&cut.part, &mut st.anim, frame, &mut out.slots)?;
        let first = !*begun || !plan.sound;
        if first {
            runs.clear();
            runs.resize(cut.steps.len(), true);
            held.clear();
            held.resize(cut.steps.len(), false);
            was.clear();
            was.resize(plan.slots.len(), 0);
            before.resize(plan.before, DMat4::IDENTITY);
            for (x, &s) in was.iter_mut().zip(&plan.slots) {
                *x = out.slots[s as usize].to_bits();
            }
        } else {
            runs.fill(false);
            for (i, (x, &s)) in was.iter_mut().zip(&plan.slots).enumerate() {
                let now = out.slots[s as usize].to_bits();
                if now != *x {
                    *x = now;
                    for &r in &plan.readers[plan.reader_start[i] as usize..plan.reader_start[i + 1] as usize] {
                        runs[r as usize] = true;
                    }
                }
            }
            for &d in &plan.drivers {
                runs[d as usize] = true;
            }
            // A hidden object's matrix depends on nothing else of this frame: known at once, it runs no user when it
            // is the frame's before.
            for &(i, o) in &plan.kept {
                held[i as usize] = self.objects[o].hide.is_some_and(|h| h.get(&out.slots) != 0.0);
                if held[i as usize] {
                    let (m, s) = (out.matrix_world[o], st.obj_space[o]);
                    self.keep(st, self.kept_of[o] as usize, out)?;
                    runs[i as usize] = !(same_matrix(&m, &out.matrix_world[o]) && same_space(&s, &st.obj_space[o]));
                }
            }
            for i in 0..runs.len() {
                if runs[i] {
                    for &u in &plan.users[plan.user_start[i] as usize..plan.user_start[i + 1] as usize] {
                        runs[u as usize] |= !held[u as usize];
                    }
                }
            }
            // The bones of a tree that runs stand again as before it (of two that share a bone, the later one's first).
            for &(i, t, at) in plan.trees.iter().rev() {
                if runs[i as usize] {
                    let tree = &self.trees[t];
                    for (&b, m) in tree.ik.bones.iter().zip(&before[at..]) {
                        out.bones[tree.arm][b] = *m;
                    }
                }
            }
        }
        for run in &plan.order {
            match run {
                Run::Step(i) => {
                    if runs[*i as usize] {
                        self.step(st, cut.steps[*i as usize], frame, out, true)?;
                    }
                }
                Run::Trees(r) => {
                    let group = plan.trees[r.start as usize..r.end as usize].iter().filter(|(i, ..)| runs[*i as usize]);
                    for &(_, t, at) in group.clone() {
                        let tree = &self.trees[t];
                        for (&b, m) in tree.ik.bones.iter().zip(&mut before[at..]) {
                            *m = out.bones[tree.arm][b];
                        }
                    }
                    self.solve_trees(st, group.map(|g| g.1), out)?;
                }
            }
        }
        Ok(())
    }
}
