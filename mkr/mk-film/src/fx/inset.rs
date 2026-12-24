//! The picture set into a part of a video, which then opens to the picture alone.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::vsticker::Part;
use mkr_post::fx::{Op, inset as post};

use super::chk::{self, Chk};
use super::parts::{self, keyed};
use super::{FrameFx, Fx, Plan, Spec, f32s, laid};

#[derive(Debug, Clone, Deserialize)]
pub struct Inset {
    pub clip: String,
    #[serde(rename = "in")]
    pub start: f64,
    pub rate: f64,
    #[serde(rename = "loop")]
    pub looped: bool,
    pub focus: [f64; 2],
    pub mirror: bool,
    /// The part of the clip's frame the picture is set into, fractions of it.
    pub into: [f64; 4],
    /// 0: the clip's whole frame, 1: the picture alone.
    pub view: Vec<[f64; 2]>,

}

impl Spec for Inset {
    const STRENGTH: bool = false;
    const KEYS: &'static [&'static str] = &["clip", "focus", "in", "into", "loop", "mirror", "rate", "view"];

    fn defaults() -> Value {
        json!({"in": 0.0, "rate": 1.0, "loop": false, "focus": [0.5, 0.5], "mirror": false, "view": 0.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::clip_keys(c)?;
        if c.is_none("into") {
            return Err(c.fail("`into` is required: [x0, y0, x1, y1], the part of the clip's frame the picture is set into (fractions of the clip, \
                               0, 0 its top left)"));
        }
        let into = chk::part(c.get("into"), &format!("{}: into", c.what))?;
        c.set("into", json!(into));
        if c.keys("view")?.iter().any(|k| !(0.0..=1.0).contains(&k[1])) {
            return Err(c.fail("view runs from 0 (the clip's whole frame) to 1 (the picture alone)"));
        }
        Ok(())
    }
}

impl Plan for Inset {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let v = keyed(&self.view, cx.t(frame));
        if v >= 1.0 {
            return Ok(true);
        }
        let fail = |e| anyhow::anyhow!("{}: {e}", fx.what());
        let clip = cx.reads.clip(&self.clip).map_err(fail)?;
        let index = clip.index((frame - fx.f0) as f64 / cx.fps, self.start, self.rate, self.looped).map_err(fail)?;
        let ([w, h], own) = (cx.wh(), clip.size().map(f64::from));
        // the clip as it fills the frame, unmirrored: what of it shows
        let focus = [if self.mirror { 1.0 - self.focus[0] } else { self.focus[0] }, self.focus[1]];
        let [x0, y0, x1, y1] = laid::part(&clip, index, None, cx.size, focus, false).crop.map(f64::from);
        let (cw, ch) = (x1 - x0, y1 - y0);
        let [mut a0, b0, mut a1, b1] = self.into;
        if self.mirror {
            (a0, a1) = (1.0 - a1, 1.0 - a0);
        }
        let on = |x: f64, y: f64| [(x * own[0] - x0) * w / cw, (y * own[1] - y0) * h / ch];
        let ([l, t], [r, b]) = (on(a0, b0), on(a1, b1));
        if v <= 0.0 {
            let part = laid::part(&clip, index, None, cx.size, self.focus, self.mirror);
            out.push(Op::Inset(post::Inset { clip: part, map: None, into: [l, t, r, b] }));
            return Ok(true);
        }
        // the view closes in evenly, its middle going with its size
        let window = |lo: f64, hi: f64, full: f64| {
            let (s0, s1, c0, c1) = (full / 2.0, (hi - lo) / 2.0, full / 2.0, (lo + hi) / 2.0);
            let s = s0 * (s1 / s0).powf(v);
            let c = if (s1 - s0).abs() < 1e-9 { c1 } else { c0 + (c1 - c0) * (s - s0) / (s1 - s0) };
            [c - s, c + s]
        };
        let ([wl, wr], [wt, wb]) = (window(l, r, w), window(t, b, h));
        let (ax, ay) = ((wr - wl) / w * cw / w, (wb - wt) / h * ch / h);
        let map = [ax, 0.0, x0 + wl * cw / w + 0.5 * ax - 0.5, 0.0, ay, y0 + wt * ch / h + 0.5 * ay - 0.5];
        let (kx, ky) = (w / (wr - wl), h / (wb - wt));
        let [cw, ch] = clip.size();
        let part = Part { source: clip.opencv, index, crop: [0, 0, cw, ch], size: [cw, ch], cubic: false, mirror: self.mirror };
        out.push(Op::Inset(post::Inset { clip: part, map: Some(f32s(map)), into: [(l - wl) * kx, (t - wt) * ky, (r - wl) * kx, (b - wt) * ky] }));
        Ok(true)
    }


}
