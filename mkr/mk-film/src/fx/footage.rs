//! The figure laid over the frames of a video, cut out like a sticker.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::collage::Dyed;
use mkr_post::fx::mandala::Back;
use mkr_post::fx::{Op, footage as post};

use super::chk::{Chk};
use super::run::Shot;
use super::{FrameFx, Fx, Plan, Spec};
use super::masked::{edge, shadow};
use super::parts;
use super::collage::{back, cutout, dyed};

#[derive(Debug, Clone, Deserialize)]
pub struct Footage {
    pub clip: String,
    #[serde(rename = "in")]
    pub start: f64,
    pub rate: f64,
    #[serde(rename = "loop")]
    pub looped: bool,
    pub fit: String,
    pub focus: [f64; 2],
    pub mirror: bool,
    #[serde(flatten)]
    pub figure: parts::Figure,
}

impl Spec for Footage {
    const KEYS: &'static [&'static str] = &["at", "back", "clip", "edge", "every", "fill", "fit", "focus", "height",
        "in", "inks", "keys", "lane", "loop", "min_db", "mirror", "objects", "offset", "pivot", "rate", "shadow",
        "shot", "times"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "shot": null, "at": null, "height": null, "in":
              0.0, "rate": 1.0, "loop": false, "fit": "cover", "focus": [0.5, 0.5], "mirror": false})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::figure(c)?;
        parts::clip_keys(c)?;
        c.one_of("fit", FITS)
    }
}

impl Plan for Footage {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let s = fx.share(cx.t(frame));
        if s <= 0.0 {
            return Ok(true);
        }
        let k = cx.step(fx, frame);
        let contain = self.fit == "contain";
        let fill = dyed(cx, &self.figure, k);
        let back = if contain { back(cx, fx, &self.figure, frame, k) } else { Back::Picture };
        let figure = cutout(cx, fx, &self.figure.stand, frame, !matches!(fill, Dyed::Flat(_)))?;
        let index = cx.reads.clip(&self.clip)?.index((frame - fx.f0) as f64 / cx.fps, self.start, self.rate, self.looped)?;
        let shot = Shot { name: &self.clip, index, entry: fx.index, cover: !contain, focus: self.focus, mirror: self.mirror, nearest: false };
        let (clip, at) = cx.reads.shot(&shot)?;
        out.push(Op::Footage(post::Footage {
            clip,
            at,
            back,
            figure,
            fill,
            edge: edge(cx, &self.figure.edge),
            shadow: shadow(cx, &self.figure.shadow),
            strength: s,
        }));
        Ok(true)
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn found_pivot(&self) -> bool {
        self.figure.stand.found_pivot()
    }
}

const FITS: &[&str] = &["cover", "contain"];
