//! The picture zooms into a disc about a point that shows the clip's frame at `inside`, until it fills the frame at `to`: the
//! seam of a loop.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::recipe::{File, Past, Recipe, Step};
use mkr_post::fx::{Op, push as post};

use super::chk::{Chk, Ge};
use super::{At, Body, Clock, FrameFx, Fx, Map, Plan, Point, Spec};
use super::lens::{Radius, center_radius};
use super::parts::Center;
use super::missing;

#[derive(Debug, Clone, Deserialize)]
pub struct Push {
    pub center: Center,
    #[serde(flatten)]
    pub radius: Radius,
    pub play: bool,
    pub ease: Ease,
    pub border: Border,
    /// The frame of `inside`.
    pub inside_frame: i64,
}

impl Spec for Push {
    const KEYS: &'static [&'static str] = &["border", "center", "ease", "inside", "play", "radius", "radius_m"];
    const STRENGTH: bool = false;

    fn defaults() -> Value {
        json!({"radius": 0.02, "inside": 0.0, "play": false, "ease": "log", "border": "mirror"})
    }

    fn check(c: &mut Chk) -> Result<()> {
        center_radius(c)?;
        c.num("inside", Ge(0.0))?;
        c.flag("play", "")?;
        c.one_of("ease", &["log", "smooth", "linear"])?;
        c.one_of("border", &["mirror", "extend", "fill"])
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let t = m["inside"].as_f64().unwrap_or(0.0);
        m.insert("inside_frame".into(), clock.frame(t).into());
        Ok(())
    }

    fn settled(fx: &Fx, clock: &Clock) -> Result<()> {
        let Body::Push(p) = &*fx.body else { return Ok(()) };
        let last = p.inside(fx, fx.f1 - 1);
        if clock.last_frame.is_some_and(|l| last > l) {
            anyhow::bail!("{}: the frames inside ({}..{last}) run past the clip", fx.what(), p.inside_frame);
        }
        Ok(())
    }
}

impl Plan for Push {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let (c, r0) = self.radius.at(cx, fx, &self.center, frame)?;
        let g = self.inside(fx, frame);
        // the frame inside is the cut's as it reached the push at its own time
        let (of, before) = cx.reached(fx, g)?;
        let Some(inner) = cx.frame(of) else {
            return Err(missing(format!("fx {} (push): the frame inside, {}, is not there", fx.index, self.inside_frame)));
        };
        let (w, h) = (f64::from(cx.size[0]), f64::from(cx.size[1]));
        let m = [(w - 1.0) / 2.0, (h - 1.0) / 2.0];
        let full = w.hypot(h) / 2.0 + 1.0;
        let (z, mut g) = self.ease.zoom((full / r0.max(1e-6)).max(1.0).ln(), fx.progress(frame));
        let r = r0 * z;
        let mut s = r / full;
        if self.border == Border::Fill {
            let half = (w.min(h) - 1.0) / 2.0;
            s = ((r + 1.0) / half).min(1.0);
            if half - 1.0 > r0 {
                g = ((r - r0) / (half - 1.0 - r0)).min(1.0);
            }
        }
        let p = [c[0] + (m[0] - c[0]) * g, c[1] + (m[1] - c[1]) * g];
        let f = |v: [f64; 2]| v.map(|v| v as f32);
        let border = if self.border == Border::Extend { REPLICATE } else { REFLECT };
        if !before.is_empty() {
            let laid = |from: [f64; 2], k: f64| [k, 0.0, p[0] - k * from[0], 0.0, k, p[1] - k * from[1]];
            let past = if self.border == Border::Extend { Past::Edge } else { Past::Mirror };
            out.push(Op::Recipe(Recipe {
                of: None,
                files: vec![File::Picture(inner)],
                steps: vec![
                    Step::Read { file: 0, to: "held".into() },
                    Step::Ops { on: "held".into(), ops: before, first: None },
                    Step::Warp { from: "in".into(), to: "outer".into(), size: None, m: laid(c, z), past: Past::Mirror },
                    Step::Warp { from: "held".into(), to: "inside".into(), size: None, m: laid(m, s), past },
                    Step::Formula {
                        to: "out".into(), size: None, area: None, reads: vec!["in".into(), "outer".into(), "inside".into()],
                        values: [("px", p[0]), ("py", p[1]), ("rr", r + 0.5)].map(|(n, v)| (n.into(), v as f32)).to_vec(),
                        code: "let k = clamp(rr - length(vec2<f32>(p) - vec2<f32>(px, py)), 0.0, 1.0);
                               return vec4<f32>(outer(p).xyz * (1.0 - k) + inside(p).xyz * k, in_(p).w);".into(),
                    },
                ],
            }));
            return Ok(true);
        }
        out.push(Op::Push(post::Push { inner, c: f(c), p: f(p), m: f(m), z: z as f32, s: s as f32, rr: (r + 0.5) as f32, border }));
        Ok(true)
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        out.push(self.inside(fx, at.frame));
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }

    fn holds(&self) -> bool {
        true
    }
}

/// OpenCV's names of what lies past a picture's edge.
const REPLICATE: u32 = 1;
const REFLECT: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ease {
    Log,
    Smooth,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Border {
    Mirror,
    Extend,
    Fill,
}

impl Ease {
    /// The zoom at progress `u` and the share of the way in log zoom, up to a zoom of exp(`log_max`).
    fn zoom(self, log_max: f64, u: f64) -> (f64, f64) {
        let g = match self {
            Ease::Linear => {
                let z = 1.0 + (log_max.exp() - 1.0) * u;
                return (z, if log_max > 0.0 { z.ln() / log_max } else { 1.0 });
            }
            Ease::Smooth => u * u * (3.0 - 2.0 * u),
            Ease::Log => u,
        };
        ((log_max * g).exp(), g)
    }
}

impl Push {
    /// The frame shown inside on `frame`.
    fn inside(&self, fx: &Fx, frame: i64) -> i64 {
        self.inside_frame + if self.play { frame - fx.f0 } else { 0 }
    }
}
