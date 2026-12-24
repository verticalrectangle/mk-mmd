//! The IK trees as the `ik` module solves them: which settings it takes, and the call (behind the `ik` feature).

use crate::frame::{Frame, Unsupported};
use crate::ik;
use crate::bone::mul_f32;
use glam::Vec3;

use super::build::Target;
use super::{Evaluator, State, Step};

impl Evaluator<'_> {
    /// The trees' settings the solver does not implement: an `Unsupported` each; such a tree is left before IK.
    pub(super) fn check_trees(&mut self) {
        for t in 0..self.trees.len() {
            let tree = &self.trees[t];
            let arm = &self.arms[tree.arm];
            let pose = self.scene.objects[arm.object].pose.as_ref().unwrap();
            let mut why = Vec::new();
            if pose.ik_solver != "LEGACY" {
                why.push(format!("the IK solver {} is not implemented", pose.ik_solver));
            }
            for &(k, _) in &tree.ik.goals {
                let c = &arm.iks[k];
                if c.use_rotation && c.orient_weight != 0.0 {
                    why.push(format!("{}: use_rotation (an orientation goal) is not implemented", c.label));
                }
                if c.use_stretch && tree.ik.bones.iter().any(|&b| pose.bones[b].ik_stretch > 0.0) {
                    why.push(format!("{}: use_stretch with a bone's ik_stretch > 0 is not implemented", c.label));
                }
            }
            if !why.is_empty() {
                let what = self.step_name(Step::Tree(t));
                std::sync::Arc::make_mut(&mut self.unsupported).push(Unsupported { what, why: why.join("; ") });
                std::sync::Arc::make_mut(&mut self.trees)[t].solve = false;
            }
        }
    }

    /// An IK tree: its bones' poses after IK (`ik::solve`), from their poses now (their own constraints applied, and
    /// an earlier tree's result for the bones it shares). A goal whose influence is 0 on the frame stays in the solve
    /// at influence 0 (Blender's: its chain's end held where it was; measured by the `ik` cases).
    pub(super) fn solve_tree(&self, st: &mut State, t: usize, out: &mut Frame) -> anyhow::Result<()> {
        self.solve_trees(st, std::iter::once(t), out)
    }

    /// Trees none of which reads another's bones, together ([`ik::Batch`]).
    pub(super) fn solve_trees(&self, st: &mut State, trees: impl Iterator<Item = usize> + Clone, out: &mut Frame) -> anyhow::Result<()> {
        // a target's position in world space as Blender forms it (a bone's head through its armature's world matrix,
        // 32-bit product)
        let position = |target: &Target, out: &Frame| -> Vec3 {
            match *target {
                Target::Object(o) => out.matrix_world[o].w_axis.truncate().as_vec3(),
                Target::Bone { arm: ta, bone, .. } => {
                    let w = out.matrix_world[self.arms[ta].object].as_mat4();
                    mul_f32(&w, &out.bones[ta][bone].as_mat4()).w_axis.truncate()
                }
            }
        };
        let trees = trees.filter(|&t| self.trees[t].solve && !self.trees[t].ik.goals.is_empty());
        st.ik.clear();
        for t in trees.clone() {
            let tree = &self.trees[t];
            let a = tree.arm;
            let arm = &self.arms[a];
            let pose = self.scene.objects[arm.object].pose.as_ref().unwrap();
            let world = out.matrix_world[arm.object].as_mat4();
            st.ik_goals.clear();
            for &(k, tip) in &tree.ik.goals {
                let c = &arm.iks[k];
                // A goal of influence 0 stays in its tree (the solve holds its chain's end where it was).
                let influence = c.influence.get(&out.slots).max(0.0) as f32;
                st.ik_goals.push(ik::Goal {
                    tip,
                    target: position(&c.target, out),
                    pole: c.pole.as_ref().map(|p| ik::Pole { position: position(p, out), angle: c.pole_angle as f32 }),
                    weight: c.weight as f32,
                    influence,
                    use_location: c.use_location,
                    use_rotation: c.use_rotation,
                    orient_weight: c.orient_weight,
                    use_stretch: c.use_stretch,
                });
            }
            let bones = tree.ik.bones.iter().enumerate().map(|(i, &b)| {
                let pb = &pose.bones[b];
                let bn = &arm.bones[b];
                ik::Bone {
                    parent: tree.ik.parents[i],
                    matrix: bn.rest32.matrix,
                    pose: out.bones[a][b].as_mat4(),
                    length: bn.rest32.length,
                    joint: ik::Joint {
                        lock: pb.lock_ik(),
                        limit: pb.use_ik_limit(),
                        min: pb.ik_min(),
                        max: pb.ik_max(),
                        stiffness: pb.ik_stiffness(),
                        stretch: pb.ik_stretch,
                    },
                }
            });
            let root = arm.bones[tree.ik.bones[0]].parent.map(|p| ik::RootParent { pose: out.bones[a][p].as_mat4() });
            st.ik.add(&world, root, bones, &st.ik_goals, tree.ik.iterations)?;
        }
        st.ik.run();
        for (i, t) in trees.enumerate() {
            let tree = &self.trees[t];
            let a = tree.arm;
            let arm = &self.arms[a];
            st.ik.poses(i, &mut st.ik_poses);
            for (&b, m) in tree.ik.bones.iter().zip(&st.ik_poses) {
                out.bones[a][b] = m.as_dmat4();
            }
            // The bones' parent transforms with their parents' poses after IK (their LOCAL spaces as targets).
            for &b in &tree.ik.bones {
                let bn = &arm.bones[b];
                let pose = bn.parent.map(|p| out.bones[a][p].as_mat4());
                let parent = bn.parent.zip(pose.as_ref()).map(|(p, pose)| crate::bone::Parent32 { rest: &arm.bones[p].rest32, pose });
                st.parent_tf[a][b] = crate::bone::ParentTransform32::new(&bn.rest32, parent);
            }
        }
        Ok(())
    }
}
