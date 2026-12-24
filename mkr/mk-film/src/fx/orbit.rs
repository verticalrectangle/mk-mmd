//! The figure in a ring of copies turning round a centre, the near ones before the picture, the far ones behind.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, collage as post};

use super::chk::{Any, Chk, Ge, In};
use super::collage::{back, cutout, dress, dyed};
use super::{Center, FrameFx, Fx, Plan, Point, Spec, parts};

#[derive(Debug, Clone, Deserialize)]
pub struct Orbit {
    pub center: Center,
    pub count: i64,
    /// Short sides.
    pub radius: f64,
    pub tilt: f64,
    pub scale: f64,
    pub size: f64,
    pub turn: f64,
    pub spin: f64,
    #[serde(flatten)]
    pub figure: parts::Figure,
}

impl Spec for Orbit {
    const KEYS: &'static [&'static str] = &["at", "back", "center", "count", "edge", "every", "fill", "height",
        "inks", "keys", "lane", "min_db", "objects", "offset", "pivot", "radius", "scale", "shadow", "shot", "size",
        "spin", "tilt", "times", "turn"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "shot": null, "at": null, "height": null,
              "center": [0.5, 0.5], "count": 6, "radius": 0.36, "tilt": 60.0, "scale": 1.0, "size": 0.6, "turn": 30.0,
              "spin": 0.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::figure(c)?;
        c.center("center")?;
        c.int("count", In(1.0, 32.0))?;
        c.nums(&[("radius", Ge(0.0)), ("tilt", In(0.0, 89.0)), ("scale", In(0.25, 4.0)), ("size", Ge(0.001)), ("turn", Any), ("spin", Any)])
    }
}

impl Plan for Orbit {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let k = cx.step(fx, frame);
        let f = &self.figure;
        let s = fx.share(cx.t(frame));
        if s > 0.0 {
            out.push(Op::Orbit(post::Orbit {
                figure: cutout(cx, fx, &f.stand, frame, true)?,
                back: back(cx, fx, f, frame, k),
                centre: cx.at(fx, &self.center, frame)?.0,
                radius: self.radius * f64::from(cx.size[0].min(cx.size[1])),
                tilt: self.tilt,
                theta: (self.spin * (cx.t(frame) - fx.from) + self.turn * k as f64).to_radians(),
                count: self.count as usize,
                scale: self.scale,
                size: self.size,
                fills: (0..=self.count).map(|j| dyed(cx, f, k + j)).collect(),
                dress: dress(cx, f),
                s,
            }));
        }
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn found_pivot(&self) -> bool {
        self.figure.stand.found_pivot()
    }
}
