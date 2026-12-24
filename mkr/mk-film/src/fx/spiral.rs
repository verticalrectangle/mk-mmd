//! A pattern (op-art) painted over the picture, moving, stepping on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, spiral as post};

use super::chk::{self, Chk};
use super::{FrameFx, Fx, Plan, Spec, Point};
use super::fields::{self, Lay, Pattern};
use super::parts::Center;

#[derive(Debug, Clone, Deserialize)]
pub struct Spiral {
    #[serde(flatten)]
    pub pattern: Pattern,
    #[serde(flatten)]
    pub lay: Lay,
    pub center: Center,
}

impl Spec for Spiral {
    const KEYS: &'static [&'static str] = &["angle", "arms", "blend", "center", "colors", "every", "key", "lane",
        "layout", "mask", "min_db", "moire", "motif", "objects", "offset", "opacity", "pattern", "size", "speed",
        "step", "times", "twist", "warp"];

    fn defaults() -> Value {
        json!({"pattern": "spiral", "colors": ["rose", "base"], "speed": 0.5, "step": 1.0, "center": [0.5, 0.5],
              "angle": null, "arms": null, "layout": null, "moire": null, "motif": null, "offset": null, "size": null,
              "twist": null, "warp": null, "blend": "over", "opacity": 1.0, "mask": null, "key": null, "min_db": null,
              "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let mut given = chk::Map::new();
        given.insert("pattern".into(), c.get("pattern").clone());
        let named = ["pattern", "colors", "speed", "step"];
        given.extend(c.spec.iter().filter(|(k, _)| named.contains(&k.as_str()) || fields::OWN.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())));
        let what = c.what.clone();
        let p = fields::pattern(&given, c, &what)?;
        for k in fields::OWN {
            c.out.shift_remove(*k);
        }
        c.out.extend(p);
        c.center("center")?;
        fields::lay(c)?;
        c.hits(false)
    }
}

impl Plan for Spiral {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t) * self.lay.opacity;
        if s <= 0.0 {
            return Ok(true);
        }
        // the pattern steps on the hits after the span's first frame
        let on = cx.on_frames(fx);
        let on = &on[on.partition_point(|h| *h <= cx.t(fx.f0))..];
        let q = fields::phase(&self.pattern, t, fx.from, on);
        let c = cx.at(fx, &self.center, frame)?.0;
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let (pattern, blend, mask) = (fields::spec(&self.pattern, q, c, unit), self.lay.blend(), self.lay.region(cx, fx, frame)?);
        fields::keyed(cx, fx, self.lay.key.as_ref(), out, |out| {
            out.push(Op::Spiral(post::Spiral { pattern, blend, strength: s as f32, mask }));
            Ok(())
        })?;
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}
