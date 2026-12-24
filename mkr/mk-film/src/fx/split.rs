//! A broken digital signal: bands of the frame torn sideways, the red and blue planes pulled apart.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::rng::Rng;
use mkr_post::fx::{Op, split as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec};
use super::run::round;

#[derive(Debug, Clone, Deserialize)]
pub struct Split {
    pub bands: usize,
    pub shift: f64,
    pub share: f64,
    pub rgb: f64,
    pub hold: f64,
    pub seed: i64,
}

impl Spec for Split {
    const KEYS: &'static [&'static str] = &["bands", "hold", "rgb", "seed", "share", "shift"];

    fn defaults() -> Value {
        json!({"bands": 14, "shift": 0.08, "share": 0.35, "rgb": 10.0, "hold": 0.05, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.int("bands", In(1.0, 400.0))?;
        c.nums(&[("shift", In(0.0, 1.0)), ("share", In(0.0, 1.0)), ("rgb", Ge(0.0)), ("hold", Ge(1e-3))])?;
        c.seed()
    }
}

impl Plan for Split {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.level(t).max(0.0);
        if s <= 0.0 {
            return Ok(true);
        }
        // the tear holds `hold` seconds, then the signal breaks another way: the same frames again break the same
        let step = ((t - fx.from) / self.hold + 1e-6).floor().max(0.0) as i64;
        let rng = Rng::new([self.seed, fx.index as i64, step]);
        let (shift, rgb) = (self.shift * f64::from(cx.size[0]) * s, self.rgb * cx.px * s);
        out.push(Op::Split(torn(cx.size[1], rng, self.bands, shift, self.share, rgb)));
        Ok(true)
    }
}

/// A frame `h` px high in `bands` of random heights: `share` of them torn sideways by up to `shift` px, their red and blue
/// `rgb` px apart, those of the others a third of that.
pub(super) fn torn(h: u32, mut rng: Rng, bands: usize, shift: f64, share: f64, rgb: f64) -> post::Split {
    let n = bands.min(h as usize);
    let mut edges = vec![0];
    if n > 1 {
        edges.extend(rng.sample(h as usize - 1, n - 1).into_iter().map(|i| i as u32 + 1));
        edges[1..].sort_unstable();
    }
    edges.push(h);
    let base = round(rgb / 3.0) as i32;
    let bands = edges.windows(2).map(|e| {
        if rng.random() >= share {
            return (e[0], e[1], [base, 0, -base]);
        }
        let (dx, s) = (round(rng.uniform(-1.0, 1.0) * shift) as i32, round(rgb) as i32);
        (e[0], e[1], [dx + s, dx, dx - s])
    });
    post::Split { bands: bands.collect() }
}
