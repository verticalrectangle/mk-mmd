//! The figure doubled by a mirror across a centre, or four ways.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, collage as post};

use super::chk::{self, Chk};
use super::collage::{back, cutout, dress, dyed};
use super::{Center, FrameFx, Fx, Plan, Point, Spec, parts};

#[derive(Debug, Clone, Deserialize)]
pub struct Mirror {
    pub center: Center,
    pub axes: Vec<String>,
    pub place: Option<[f64; 2]>,
    #[serde(flatten)]
    pub figure: parts::Figure,
}

impl Spec for Mirror {
    const KEYS: &'static [&'static str] = &["at", "axes", "back", "center", "edge", "every", "fill", "height", "inks",
        "keys", "lane", "min_db", "objects", "offset", "pivot", "place", "shadow", "shot", "times"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "shot": null, "at": null, "height": null,
              "center": [0.5, 0.5], "axes": "x", "place": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::figure(c)?;
        c.center("center")?;
        let axes = chk::names(c.get("axes")).filter(|a| a.iter().all(|a| matches!(a.as_str(), "x" | "y" | "xy")));
        let Some(axes) = axes else {
            return Err(c.fail(format_args!("axes = {}: one of x, y, xy, or a list of them", c.repr("axes"))));
        };
        c.set("axes", axes);
        if !c.is_none("place") {
            c.pair("place")?;
        }
        Ok(())
    }
}

impl Plan for Mirror {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let k = cx.step(fx, frame);
        let f = &self.figure;
        let s = fx.share(cx.t(frame));
        if s > 0.0 {
            out.push(Op::Mirror(post::Mirror {
                figure: cutout(cx, fx, &f.stand, frame, true)?,
                centre: cx.at(fx, &self.center, frame)?.0,
                axes: parts::pick(&self.axes, k).clone(),
                place: self.place.map(|p| cx.place(p)),
                backs: [0, 1, 2, 3].map(|j| back(cx, fx, f, frame, k + j)),
                fills: [0, 1, 2, 3].map(|j| dyed(cx, f, k + j)),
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
