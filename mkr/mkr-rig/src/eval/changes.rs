//! What of a frame may differ between two evaluators of one scene, before and after an edit: a walk kept from the first
//! is the second's in all the rest.

use std::sync::Arc;

use super::Evaluator;
use super::order::Step;

/// [`Evaluator::changes`]: what may have another matrix.
pub struct Changes {
    /// Per object, per armature and bone.
    pub objects: Vec<bool>,
    pub bones: Vec<Vec<bool>>,
    /// Per frame asked about: whether anything may differ on it. `None`: on every frame.
    pub frames: Option<Vec<bool>>,
}

impl Changes {
    pub fn any(&self) -> bool {
        self.objects.contains(&true) || self.bones.iter().any(|b| b.contains(&true))
    }
}

/// Keys of more curves than this changed: their frames are not looked at one by one.
const MANY: usize = 64;

impl Evaluator<'_> {
    /// What may differ between `old`'s matrices and this evaluator's on `frames`. `None`: not known (the scene grew or
    /// shrank otherwise than at its lists' ends, an NLA stack or a driver changed, ...): take everything as changed.
    pub fn changes(&self, old: &Evaluator, frames: &[f64]) -> Option<Changes> {
        let (new_objects, old_objects) = (&self.objects, &old.objects);
        if self.frame_start != old.frame_start
            || new_objects.len() < old_objects.len()
            || self.arms.len() != old.arms.len()
            || self.trees.len() != old.trees.len()
            || !(Arc::ptr_eq(&self.drivers, &old.drivers) || (self.drivers.is_empty() && old.drivers.is_empty()))
        {
            return None;
        }
        let store = self.anim.changes(&old.anim)?;
        let g = &self.graph;
        let mut changed = vec![false; g.len()];
        // Other settings, whatever the frame.
        if !Arc::ptr_eq(new_objects, old_objects) || !Arc::ptr_eq(&self.basis_read, &old.basis_read) || !Arc::ptr_eq(&self.kept_of, &old.kept_of) {
            for (o, n) in new_objects.iter().enumerate() {
                changed[o] = old_objects.get(o).is_none_or(|was| {
                    was != n || self.basis_read[o] != old.basis_read[o] || (self.kept_of[o] == u32::MAX) != (old.kept_of[o] == u32::MAX)
                });
            }
        }
        for (a, (arm, was)) in self.arms.iter().zip(old.arms.iter()).enumerate() {
            if arm.object != was.object || arm.bones.len() != was.bones.len() {
                return None;
            }
            let all = arm.rest_position != was.rest_position;
            if all || !Arc::ptr_eq(&arm.bones, &was.bones) {
                for (b, (n, w)) in arm.bones.iter().zip(was.bones.iter()).enumerate() {
                    changed[g.id(Step::Bone(a, b))] = all || n != w;
                }
            }
        }
        for (t, (tree, was)) in self.trees.iter().zip(old.trees.iter()).enumerate() {
            let arm = &self.arms[tree.arm];
            let (p, q) = (&self.scene.objects[arm.object], &old.scene.objects[arm.object]);
            let bone = |b: &usize| {
                let (x, y) = (&p.pose.as_ref()?.bones[*b], &q.pose.as_ref()?.bones[*b]);
                Some(
                    x.lock_ik() == y.lock_ik()
                        && x.use_ik_limit() == y.use_ik_limit()
                        && x.ik_min() == y.ik_min()
                        && x.ik_max() == y.ik_max()
                        && x.ik_stiffness() == y.ik_stiffness()
                        && x.ik_stretch == y.ik_stretch,
                )
            };
            changed[g.id(Step::Tree(t))] = tree != was
                || arm.iks != old.arms[was.arm].iks
                || (!Arc::ptr_eq(p, q) && !tree.ik.bones.iter().all(|b| bone(b) == Some(true)));
        }
        if !Arc::ptr_eq(g, &old.graph) {
            for id in 0..old.graph.len() {
                let s = old.graph.step(id);
                let was = old.graph.deps(s).iter().map(|&d| g.id(old.graph.step(d)));
                if !was.eq(g.deps(s).iter().copied()) {
                    changed[g.id(s)] = true;
                }
            }
        }
        let still = !changed.contains(&true) && store.everywhere.is_empty();
        // What reads a slot that may differ, then what depends on that.
        let mut slots = vec![false; self.anim.len()];
        store.everywhere.iter().chain(store.curves.iter().map(|c| &c.1)).chain(&store.driven).for_each(|&s| slots[s] = true);
        if slots.contains(&true) {
            let reads = self.reads();
            let hit = |l: &[usize]| l.iter().any(|&s| slots[s]);
            reads.0.iter().enumerate().for_each(|(o, l)| changed[o] |= hit(l));
            for (a, arm) in reads.1.iter().enumerate() {
                arm.iter().enumerate().for_each(|(b, l)| changed[g.id(Step::Bone(a, b))] |= hit(l));
            }
            reads.2.iter().enumerate().for_each(|(t, l)| changed[g.id(Step::Tree(t))] |= hit(l));
            for (i, d) in self.anim.transform_drivers().iter().enumerate() {
                changed[g.driver(i)] |= hit(&d.reads);
            }
        }
        for s in g.steps() {
            let id = g.id(s);
            changed[id] = changed[id] || g.deps(s).iter().any(|&d| changed[d]);
        }
        // Only keys: they change the frames their curves have other values on; for an object hidden on a frame, whose
        // matrix is its last shown frame's, those whose last shown frame they change.
        let kept: Vec<&super::Kept> = self.kept.iter().filter(|k| changed[k.object]).collect();
        let hides_same = !kept.iter().any(|k| k.hide.slot().is_none_or(|s| slots[s]));
        let narrow = still && store.curves.len() <= MANY && hides_same;
        let frames = if narrow { Some(self.changed_frames(old, &store.curves, &kept, frames)?) } else { None };
        Some(Changes {
            objects: (0..new_objects.len()).map(|o| changed[o]).collect(),
            bones: self.arms.iter().enumerate().map(|(a, arm)| (0..arm.bones.len()).map(|b| changed[g.final_bone(a, b)]).collect()).collect(),
            frames,
        })
    }

    /// The frames on which one of `curves` has another value than in `old`, or (hidden there) one of `kept` takes its
    /// matrix from such a frame.
    fn changed_frames(&self, old: &Evaluator, curves: &[(usize, usize)], kept: &[&super::Kept], frames: &[f64]) -> Option<Vec<bool>> {
        let differ = |frames: &[f64]| {
            let mut at = vec![false; frames.len()];
            curves.iter().for_each(|&(c, _)| self.anim.differs(&old.anim, c, frames, &mut at));
            at
        };
        let mut at = differ(frames);
        let Some(&last) = frames.iter().max_by(|a, b| a.total_cmp(b)) else { return Some(at) };
        if kept.is_empty() || !last.is_finite() {
            return Some(at);
        }
        // Every whole frame a hidden object's matrix may come from: from the scene's first to the last asked.
        let first = self.frame_start;
        let whole: Vec<f64> = (first..=last.floor() as i64).map(|f| f as f64).collect();
        let source = differ(&whole);
        if !source.contains(&true) {
            return Some(at);
        }
        let mut aside = self.aside();
        for k in kept {
            // Per whole frame: whether the last shown one at or before it is changed (none: its saved matrix).
            let mut from = Vec::with_capacity(whole.len());
            let mut now = false;
            for (&f, &c) in whole.iter().zip(&source) {
                self.anim.eval_part(&k.hide_part, &mut aside.anim, f, &mut aside.slots).ok()?;
                if k.hide.get(&aside.slots) == 0.0 {
                    now = c;
                }
                from.push(now);
            }
            for (&f, at) in frames.iter().zip(&mut at) {
                *at |= usize::try_from(f.floor() as i64 - first).ok().and_then(|i| from.get(i)).is_some_and(|&c| c);
            }
        }
        Some(at)
    }
}
