//! A stem's waveform drawn round a circle, as an oscilloscope traces it.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::{linspace, rint};
use mk_base::stickers::aa::Plane;
use mkr_post::fx::{Op, scope as post};

use super::chk::{Chk, Ge, In};
use super::lettering::{covered, part, q16};
use super::run::{Film, Setup, Stem};
use super::skydraw::percentile;
use super::{FrameFx, Fx, Plan, Spec, Rgb, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Scope {
    pub stem: String,
    pub at: [f64; 2],
    /// The circle's diameter, frame heights.
    pub size: f64,
    pub color: Rgb,
    pub width: f64,
    pub glow: f64,
    pub window: f64,
    pub lag: f64,
    pub gain: f64,
    pub timeline: String,
}

impl Spec for Scope {
    const KEYS: &'static [&'static str] = &["at", "color", "gain", "glow", "lag", "size", "stem", "timeline", "width",
        "window"];

    fn defaults() -> Value {
        json!({"stem": "bass", "at": [0.5, 0.5], "size": 0.3, "color": "text", "width": 2.0, "glow": 0.6, "window":
              0.04, "lag": 0.0025, "gain": 1.0, "timeline": "audio/timeline.json"})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.one_of("stem", super::key::STEMS)?;
        c.pair("at")?;
        c.nums(&[("size", Ge(1e-6)), ("width", Ge(1e-6)), ("window", Ge(1e-4)), ("lag", Ge(0.0)), ("gain", Ge(1e-6)), ("glow", In(0.0, 1.0))])?;
        c.colour("color")
    }
}

impl Plan for Scope {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let Film::Levels(gain) = cx.film(fx) else { return Ok(false) };
        let (t, [w, h]) = (cx.t(frame), cx.wh());
        let opacity = fx.level(t);
        let s = cx.reads.stem(&self.timeline, &self.stem)?;
        let end = rint((s.before + t) * s.rate) as i64;
        let trace = self.trace(&s, end, gain[0]);
        if trace.len() < 2 || opacity <= 0.0 {
            return Ok(true);
        }
        let (centre, radius) = (cx.place(self.at), self.size * h);
        let mut on = Plane::new(w as usize, h as usize);
        // a trace of samples against samples is placed in their own 32 bits
        let fine = trace_of_samples(self.lag, s.rate);
        let at = |[x, y]: &[f64; 2]| match fine {
            false => [q16(centre[0] + x * radius), q16(centre[1] - y * radius)],
            true => {
                let ([cx, cy], r) = (centre.map(|v| v as f32), radius as f32);
                [cx + *x as f32 * r, cy - *y as f32 * r].map(|v| q16(f64::from(v)))
            }
        };
        on.line(&trace.iter().map(at).collect::<Vec<_>>(), (rint(self.width * cx.px) as i64).max(1));
        let area = covered(&on).unwrap_or_default();
        out.push(Op::Scope(post::Scope {
            a: cx.hand(format_args!("scope-{}-{frame}", fx.index), part(&on, area))?,
            bx: [area[0], area[1], area[2] - area[0], area[3] - area[1]].map(|v| v as u32),
            glow: self.glow as f32,
            sigma: GLOW * cx.px,
            opacity: opacity as f32,
            colour: f32s(self.color),
        }));
        Ok(true)
    }

    /// What its loudest makes of a sample: the stem over the span fills the circle.
    fn prepare(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        let s = cx.reads.stem(&self.timeline, &self.stem)?;
        let at = |t: f64| ((s.before + t) * s.rate) as i64;
        let (a, b) = (at(fx.from), at(fx.to));
        let n = s.samples.len();
        let mut loud: Vec<f32> = match b > a {
            true => s.samples[(a.max(0) as usize).min(n)..(b.max(a + 1).max(0) as usize).min(n)].iter().map(|v| v.abs()).collect(),
            false => Vec::new(),
        };
        let peak = if loud.is_empty() { 0.0 } else { percentile(&mut loud, 99.5) };
        Ok(Film::Levels(vec![self.gain / peak.max(1e-6)]))
    }

}

/// The spread of a trace's glow, px at 1080.
const GLOW: f64 = 6.0;

impl Scope {
    /// The points of the trace that ends at sample `end`, -1..1: each sample against the one `lag` after it, or against
    /// time.
    fn trace(&self, s: &Stem, end: i64, gain: f64) -> Vec<[f64; 2]> {
        let (n, lag) = ((self.window * s.rate) as i64, rint(self.lag * s.rate) as i64);
        let last = s.samples.len() as i64;
        let seg = &s.samples[(end - n - lag).clamp(0, last) as usize..end.clamp(0, last) as usize];
        let lag = lag as usize;
        if seg.len() <= lag + 1 {
            return Vec::new();
        }
        if lag == 0 {
            let across = linspace(-1.0, 1.0, seg.len());
            return across.into_iter().zip(seg).map(|(x, v)| [x, (f64::from(*v) * gain).clamp(-1.0, 1.0)]).collect();
        }
        let of = |v: f32| f64::from((v * gain as f32).clamp(-1.0, 1.0));
        seg.iter().zip(&seg[lag..]).map(|(a, b)| [of(*a), of(*b)]).collect()
    }
}

/// Whether a sample is drawn against a later one, not against time.
fn trace_of_samples(lag: f64, rate: f64) -> bool {
    rint(lag * rate) != 0.0
}
