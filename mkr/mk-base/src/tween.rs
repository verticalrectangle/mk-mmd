//! Timing curves of the cut effects: easing, geometric zooms and the springy pop of an insert (grade A). Every curve maps
//! progress 0..1 to a value that is exactly 0 at 0 and 1 at 1 (a pop overshoots in between).

use crate::pyjson::{Repr, float};
use anyhow::{Result, bail};

pub const EASES: [&str; 3] = ["in", "out", "inout"];

/// Python's `x ** y`: the C library's `pow`, which for a fixed exponent the compiler would write as products (another
/// last bit).
pub fn pow(x: f64, y: f64) -> f64 {
    x.powf(std::hint::black_box(y))
}

pub fn clamp01(u: f64) -> f64 {
    if u <= 0.0 {
        0.0
    } else if u >= 1.0 {
        1.0
    } else {
        u
    }
}

/// How progress is eased: `In` starts slowly and ends fast (u^2), `Out` the reverse, `InOut` is smoothstep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ease {
    In,
    Out,
    InOut,
}

impl Ease {
    pub fn parse(kind: &str) -> Result<Ease> {
        Ok(match kind {
            "in" => Ease::In,
            "out" => Ease::Out,
            "inout" => Ease::InOut,
            _ => bail!("ease {}: expected one of ('in', 'out', 'inout')", kind.repr()),
        })
    }

    pub fn at(self, u: f64) -> f64 {
        let u = clamp01(u);
        match self {
            Ease::In => u * u,
            Ease::Out => 1.0 - pow(1.0 - u, 2.0),
            Ease::InOut => u * u * (3.0 - 2.0 * u),
        }
    }
}

/// A zoom factor between `lo` and `hi`: equal steps of `p` are equal ratios (a steady apparent speed).
pub fn geometric(lo: f64, hi: f64, p: f64) -> f64 {
    lo * pow(hi / lo, p)
}

pub fn lerp(a: f64, b: f64, p: f64) -> f64 {
    a + (b - a) * p
}

/// How far above 1 the ease-out-back curve of coefficient `c` peaks: 4 c^3 / (27 (c + 1)^2).
fn overshoot_of(c: f64) -> f64 {
    4.0 * pow(c, 3.0) / (27.0 * pow(c + 1.0, 2.0))
}

/// The ease-out-back coefficient whose curve peaks `overshoot` (0.1 = 10 %) above its end value.
pub fn back_coeff(overshoot: f64) -> Result<f64> {
    if overshoot <= 0.0 {
        return Ok(0.0);
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    while overshoot_of(hi) < overshoot {
        hi *= 2.0;
        if hi > 1e6 {
            bail!("overshoot {} is out of reach", float(overshoot));
        }
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if overshoot_of(mid) < overshoot { lo = mid } else { hi = mid }
    }
    Ok(0.5 * (lo + hi))
}

/// 0 to 1 with a cubic ease-out that overshoots before settling; `c` is `back_coeff` of the overshoot.
pub fn pop(u: f64, c: f64) -> f64 {
    let u = clamp01(u);
    1.0 + (c + 1.0) * pow(u - 1.0, 3.0) + c * pow(u - 1.0, 2.0)
}

/// The progress of a part that starts at `start` and takes `span` of the whole (all in 0..1 of the parent's time).
pub fn stagger(u: f64, start: f64, span: f64) -> f64 {
    if span > 0.0 {
        clamp01((u - start) / span)
    } else if u >= start {
        1.0
    } else {
        0.0
    }
}
