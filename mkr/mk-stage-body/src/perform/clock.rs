//! The stage's time: every frame of the scene, its clip second, and the ease from rest into the base pose; the beats a table
//! goes by.

use crate::read::{floats, num};
use anyhow::Result;
use mk_base::timeline;
use mk_build::perform::tables::beat_weights;
use mk_ctx::{Ctx, Table};

pub struct Clock {
    pub frames: Vec<f64>,
    /// Clip seconds.
    pub ts: Vec<f64>,
    /// 0..1: how much of the base pose has come in.
    pub settle: Vec<f64>,
    /// The scene's first and last second, whatever part of it this is: what is drawn by chance is drawn over all of it.
    pub whole: [f64; 2],
}

impl Clock {
    /// Of the frames `first ..= last`, after the settled one where they begin later: the hands' plans read the pose there.
    pub fn new(ctx: &Ctx, [first, last]: [i64; 2]) -> Clock {
        let settled = Some(ctx.settled()).filter(|s| *s < first);
        let frames: Vec<f64> = settled.into_iter().chain(first..=last).map(|f| f as f64).collect();
        let ts = frames.iter().map(|f| ctx.time(*f)).collect();
        let settle = frames.iter().map(|f| smooth((f - ctx.start as f64) / ctx.settle.max(1) as f64)).collect();
        Clock { frames, ts, settle, whole: [ctx.time(ctx.start as f64), ctx.time(ctx.end as f64)] }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// A value of each moment.
    pub fn each<V>(&self, f: impl Fn(f64) -> V) -> Vec<V> {
        self.ts.iter().map(|t| f(*t)).collect()
    }
}

/// 0 below 0, 1 above 1, eased between.
pub fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The times of a table's `beats = [...]`, or of its timeline's beats, these with a weight each: `accent` (its own
/// `downbeat_accent` first) on the downbeats, 1 on the others.
pub fn beat_marks(ctx: &mut Ctx, table: &Table, at: &str, accent: f64) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    if let Some(b) = table.get("beats") {
        return Ok((floats(b)?, None));
    }
    let (beats, downbeats) = timeline::beats(&*ctx.timeline(table, at)?);
    let weights = beat_weights(&beats, &downbeats, num(table, "downbeat_accent", accent)?);
    Ok((beats, Some(weights)))
}
