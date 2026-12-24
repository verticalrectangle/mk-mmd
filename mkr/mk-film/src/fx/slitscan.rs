//! Each column (or row) of the picture is of a frame of its own age: time smeared across the frame.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np;
use mkr_post::fx::{Op, slitscan as post};

use super::chk::{Chk, Ge};
use super::{FrameFx, Fx, Plan, Spec, At};

#[derive(Debug, Clone, Deserialize)]
pub struct Slitscan {
    pub depth: i64,
    pub now: String,
}

impl Spec for Slitscan {
    const KEYS: &'static [&'static str] = &["depth", "now"];

    fn defaults() -> Value {
        json!({"depth": 24, "now": "right"})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.int("depth", Ge(1.0))?;
        const EDGES: &[&str] = &["left", "right", "top", "bottom"];
        c.one_of("now", EDGES).map_err(|e| anyhow::anyhow!("{e} (the edge that shows the present)"))
    }
}

impl Plan for Slitscan {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let depth = np::rint(self.depth as f64 * fx.level(cx.t(frame)).max(0.0)) as i64;
        if depth < 1 {
            return Ok(true);
        }
        let across = matches!(self.now.as_str(), "left" | "right");
        let reverse = matches!(self.now.as_str(), "left" | "top");
        let n = if across { cx.size[0] } else { cx.size[1] };
        let step = 1.0 / (f64::from(n) - 1.0).max(1.0);
        // an age's rows or columns lie together: ages only rise or fall along the frame
        let age = |i: u32| {
            let u = if i + 1 == n && n > 1 { 1.0 } else { f64::from(i) * step };
            np::rint(depth as f64 * if reverse { u } else { 1.0 - u }) as i64
        };
        let mut bands: Vec<(u32, u32, String)> = Vec::with_capacity(depth as usize);
        let mut runs = Vec::with_capacity(depth as usize + 1);
        let mut i = 0;
        while i < n {
            let (a, i0) = (age(i), i);
            while i < n && age(i) == a {
                i += 1;
            }
            runs.push((a, i0, i));
        }
        runs.sort_unstable();
        let mut last = None;
        for k in 1..=runs.last().map_or(0, |r| r.0) {
            if frame - k >= cx.frame0 && let Some(p) = cx.frame(frame - k) {
                last = Some(p);
            }
            if let (Some(p), Ok(i)) = (&last, runs.binary_search_by_key(&k, |r| r.0)) {
                bands.push((runs[i].1, runs[i].2, p.clone()));
            }
        }
        if !bands.is_empty() {
            out.push(Op::Slitscan(post::Slitscan { across, bands }));
        }
        Ok(true)
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        out.extend((1..=self.depth).map(|j| at.frame - j));
        Ok(())
    }
}
