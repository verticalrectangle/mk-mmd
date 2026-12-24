//! Where a frame's values come from: the [`Frames`] trait, and the evaluator behind it.

use std::collections::HashMap;

use anyhow::Result;

use crate::frame::{Frame, Layout};
use crate::scene::Scene;
use std::sync::Arc;

use super::plan::Plan;
use super::shown::{self, ShownCuts};

/// A scene's values on any frame: what the bake's walk reads after each frame change. Shared between threads: frames
/// are asked for in parallel, each thread with its own [`Frame`] (made by `new_frame`) and its own scratch (`state`),
/// both reused frame after frame. The evaluator fits as `Evaluator::new_frame`, `state` and `eval_with`.
pub trait Frames: Sync {
    /// A thread's scratch (the property store's key cursors, the evaluator's per-frame state).
    type State: Send;
    /// What the per-kind lists of a frame are about.
    fn layout(&self) -> &Layout;
    /// A frame with every list at its length.
    fn new_frame(&self) -> Frame;
    fn state(&self) -> Self::State;
    /// The values on Blender frame `frame` into `out`.
    fn frame(&self, state: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()>;
    /// The cuts of `plan`'s frames by what each shows ([`ShownCuts`]); `None`: every frame whole.
    fn shown_cuts(&self, _plan: &Plan) -> Result<Option<ShownCuts>> {
        Ok(None)
    }
    /// Frame `frame` evaluated as far as `cuts` says it shows and, of what it hides, the objects `beside`
    /// (`prev`: the thread's last cut).
    fn frame_shown(
        &self, _cuts: &ShownCuts, state: &mut Self::State, _prev: &mut Option<Arc<shown::Entry>>, _beside: &[u32], frame: f64, out: &mut Frame,
    ) -> Result<()> {
        self.frame(state, frame, out)
    }
    /// Per frame of `frames` (one after another as the bake has them), the objects it hides that one within
    /// [`shown::REACH`] of it shows, in order: their rows are read there too.
    fn beside(&self, frames: &[f64]) -> Result<Vec<Vec<u32>>> {
        Ok(vec![Vec::new(); frames.len()])
    }
    /// The true matrices on the evaluated frame `out` of the objects `beside` it, where hiding holds one elsewhere.
    fn place(&self, _state: &mut Self::State, _beside: &[u32], _frame: f64, _out: &mut Frame) -> Result<()> {
        Ok(())
    }
}

/// Every scene object's index by name.
pub(crate) fn object_index(scene: &Scene) -> HashMap<&str, usize> {
    scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect()
}

/// The evaluator as frames: its own layout, frames and per-thread state.
#[cfg(feature = "eval")]
impl Frames for crate::eval::Evaluator<'_> {
    type State = crate::eval::State;

    fn layout(&self) -> &Layout {
        crate::eval::Evaluator::layout(self)
    }

    fn new_frame(&self) -> Frame {
        crate::eval::Evaluator::new_frame(self)
    }

    fn state(&self) -> Self::State {
        crate::eval::Evaluator::state(self)
    }

    fn frame(&self, state: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()> {
        self.eval_with(state, frame, out)
    }

    fn shown_cuts(&self, plan: &Plan) -> Result<Option<ShownCuts>> {
        ShownCuts::new(self, plan)
    }

    fn frame_shown(
        &self, cuts: &ShownCuts, state: &mut Self::State, prev: &mut Option<Arc<shown::Entry>>, beside: &[u32], frame: f64, out: &mut Frame,
    ) -> Result<()> {
        cuts.frame(self, state, prev, beside, frame, out)
    }

    fn beside(&self, frames: &[f64]) -> Result<Vec<Vec<u32>>> {
        shown::beside(self, frames)
    }

    fn place(&self, state: &mut Self::State, beside: &[u32], frame: f64, out: &mut Frame) -> Result<()> {
        self.place_kept(state, beside, frame, out)
    }
}

/// An evaluator's frames as far as some things need ([`crate::eval::Evaluator::cut`]): every other entry of a frame is as a
/// new one has it.
#[cfg(feature = "eval")]
pub struct Cutout<'e, 'a> {
    ev: &'e crate::eval::Evaluator<'a>,
    cut: crate::eval::Cut,
}

#[cfg(feature = "eval")]
impl<'e, 'a> Cutout<'e, 'a> {
    /// `ev`: a whole evaluator.
    pub fn new(ev: &'e crate::eval::Evaluator<'a>, scope: &crate::eval::Scope) -> Result<Self> {
        Ok(Cutout { ev, cut: ev.cut(scope)? })
    }
}

#[cfg(feature = "eval")]
impl Frames for Cutout<'_, '_> {
    type State = crate::eval::State;

    fn layout(&self) -> &Layout {
        self.ev.layout()
    }

    fn new_frame(&self) -> Frame {
        self.ev.new_frame()
    }

    fn state(&self) -> Self::State {
        self.ev.state()
    }

    fn frame(&self, state: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()> {
        self.ev.eval_store_of(&self.cut, state, frame, out)?;
        self.ev.eval_after_store(Some(&self.cut), state, frame, out)
    }
}
