//! A video in the picture as a sticker: a shape filled with it, rimmed, moved by keys.

use std::sync::{Arc, OnceLock};

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::rint;
use mk_base::text::draw::{Align, Plane, Type};
use mk_base::text::outline::Font;
use mkr_post::fx::Op;

use super::chk::{self, Chk, In};
use super::laid::{self, Laid};
use super::parts::{self, Edge, MoveKey, Shadow, compose, move_at, move_matrix};
use super::run::{Film, Setup, once, round};
use super::{FrameFx, Fx, Plan, Spec};

#[derive(Debug, Clone, Deserialize)]
pub struct Clip {
    pub clip: Option<String>,
    #[serde(rename = "in")]
    pub start: f64,
    pub rate: f64,
    #[serde(rename = "loop")]
    pub looped: bool,
    pub focus: [f64; 2],
    pub mirror: bool,
    pub crop: Option<[f64; 4]>,
    pub shape: String,
    pub radius: f64,
    pub at: [f64; 2],
    /// Its height, frame heights.
    pub size: f64,
    pub ratio: Option<f64>,
    pub keys: Vec<MoveKey>,
    pub edge: Option<Edge>,
    pub shadow: Option<Shadow>,
    pub blend: String,
    pub text: Option<String>,
    pub font: Option<String>,
}

impl Spec for Clip {
    const KEYS: &'static [&'static str] = &["at", "blend", "clip", "crop", "edge", "focus", "font", "in", "keys",
        "loop", "mirror", "radius", "rate", "ratio", "shadow", "shape", "size", "text"];

    fn defaults() -> Value {
        json!({"in": 0.0, "rate": 1.0, "loop": false, "focus": [0.5, 0.5], "mirror": false, "crop": null, "shape":
              "rect", "radius": 0.12, "at": [0.5, 0.5], "size": 0.4, "ratio": null, "keys": null, "edge": null,
              "shadow": null, "blend": "over", "text": null, "font": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.one_of("blend", &["over", "screen", "add", "negative"])?;
        if c.str("blend") == "negative" {
            let given: Vec<&str> = ["clip", "in", "rate", "loop", "focus", "mirror", "crop"].into_iter().filter(|k| c.spec.contains_key(*k)).collect();
            if !given.is_empty() {
                return Err(c.fail(format_args!("a negative sticker shows the picture under it inverted: give it no {}", given.join(", "))));
            }
        } else {
            parts::clip_keys(c)?;
            crop(c)?;
        }
        c.one_of("shape", &["rect", "circle", "heart", "star", "text"])?;
        let shape = c.str("shape").to_owned();
        if shape != "rect" && c.spec.contains_key("radius") {
            return Err(c.fail(format_args!("radius rounds a rect's corners; a {shape} has none")));
        }
        if shape == "text" {
            if c.str("text").trim().is_empty() {
                return Err(c.fail("a text sticker needs `text`, the words its letters show the clip through"));
            }
            if c.spec.contains_key("ratio") {
                return Err(c.fail("a text sticker takes its proportions from its letters: give it no ratio"));
            }
            if !c.is_none("font") && !c.get("font").is_string() {
                return Err(c.fail("font is a font file or a font slug of the asset registry"));
            }
        } else if c.spec.contains_key("text") || c.spec.contains_key("font") {
            return Err(c.fail("text and font are a text sticker's (shape = \"text\")"));
        }
        c.num("radius", In(0.0, 0.5))?;
        c.pair("at")?;
        c.num("size", In(0.01, 10.0))?;
        if shape != "text" {
            if c.is_none("ratio") {
                c.set("ratio", match shape.as_str() {
                    "heart" => HEART,
                    "star" => STAR,
                    _ => 1.0,
                });
            } else {
                c.num("ratio", In(0.05, 20.0))?;
            }
        }
        parts::moves(c)?;
        parts::edge(c)?;
        parts::shadow(c)?;
        let rim = c.get("edge")["width"].as_f64().is_some_and(|w| w > 0.0);
        if matches!(c.str("blend"), "screen" | "add") && !c.is_none("shadow") && !rim {
            return Err(c.fail(format_args!("a {} sticker's face is light and casts no shadow: give it an `edge` (its rim casts the shadow) or no \
                                            `shadow`", c.str("blend"))));
        }
        Ok(())
    }
}

impl Plan for Clip {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let words = if let Film::Any(w) = cx.film(fx) { w.downcast_ref::<Words>() } else { None };
        let ratio = words.map_or(self.ratio.unwrap_or(1.0), |w| f64::from(w.size[0]) / f64::from(w.size[1]));
        let h = cx.wh()[1];
        let c = cx.place(self.at);
        let mv = move_at(&self.keys, t, 0.0);
        let size = [ratio * self.size * h, self.size * h];
        let map = compose(&move_matrix(mv, c, h), &[[1.0, 0.0, c[0]], [0.0, 1.0, c[1]]]);
        let part = match &self.clip {
            None => None,
            Some(name) => {
                let clip = cx.reads.clip(name).map_err(|e| anyhow::anyhow!("{}: {e}", fx.what()))?;
                let index = clip.index((frame - fx.f0) as f64 / cx.fps, self.start, self.rate, self.looped)
                    .map_err(|e| anyhow::anyhow!("{}: {e}", fx.what()))?;
                let tile = size.map(|n| round(n * mv.scale).max(1) as u32);
                let mut part = laid::part(&clip, index, self.crop, tile, self.focus, self.mirror);
                if words.is_none() {
                    part.source = clip.untagged();
                }
                Some(part)
            }
        };
        let outline = match words {
            Some(_) => laid::outline("rect", size, 0.0, STEP),
            None => laid::outline(&self.shape, size, self.radius, STEP / mv.scale.max(0.001)),
        };
        let blend = if self.blend == "negative" { "over" } else { &self.blend };
        let laid = Laid { map, size, scale: mv.scale, edge: &self.edge, shadow: &self.shadow, outline: &outline, blend, strength: s };
        match (words, part) {
            (None, Some(part)) => out.extend(laid.op(cx, part, None, None, 0).map(Op::Vsticker)),
            (words, part) => {
                let words = words.map(|w| Ok::<_, anyhow::Error>((once(&w.file, || cx.put(format_args!("letters-{}", fx.index), w.px.clone()))?.clone(), w.size)));
                out.extend(laid.letters(cx, words.transpose()?, part).map(Op::Letters));
            }
        }
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        Ok(match self.text.as_deref().filter(|_| self.shape == "text") {
            None => Film::None,
            Some(text) => Film::Any(Box::new(Words::new(text, &cx.reads.font(self.font.as_deref())?))),
        })
    }
}

/// The letters a sticker is cut to: their coverage, row by row, no wider than their ink; and the file it is read from.
struct Words {
    size: [u32; 2],
    px: Vec<f32>,
    file: OnceLock<String>,
}

impl Words {
    fn new(text: &str, font: &Arc<Font>) -> Words {
        const EM: f64 = 160.0;
        let kind = Type::new(font.clone(), EM);
        let [l, t, r, b] = kind.bbox_lines(text, Align::Center);
        let (l, t) = (l.floor(), t.floor());
        let mut on = Plane::new((r.ceil() - l + 2.0 * EM) as usize, (b.ceil() - t + 2.0 * EM) as usize);
        kind.draw_lines(&mut on, [EM - l, EM - t], text, Align::Center);
        // whole levels: what is under half of one is no ink
        on.data.iter_mut().for_each(|v| *v = rint(f64::from(*v) * 255.0) as f32 / 255.0);
        let w = on.w;
        let rows = on.data.chunks_exact(w).enumerate().filter(|(_, r)| r.iter().any(|v| *v > 0.0));
        let ink = rows.fold(None, |b: Option<[usize; 4]>, (y, r)| {
            let (x0, x1) = (r.iter().position(|v| *v > 0.0).unwrap_or(0), r.iter().rposition(|v| *v > 0.0).unwrap_or(0) + 1);
            Some(b.map_or([x0, y, x1, y + 1], |b| [b[0].min(x0), b[1], b[2].max(x1), y + 1]))
        });
        let [x0, y0, x1, y1] = ink.unwrap_or([0, 0, w, on.data.len() / w]);
        let px = (y0..y1).flat_map(|y| on.data[y * w + x0..y * w + x1].iter().copied()).collect();
        Words { size: [(x1 - x0) as u32, (y1 - y0) as u32], px, file: OnceLock::new() }
    }
}

/// The proportions of the drawn heart and star, width to height.
const HEART: f64 = 1.1064;
const STAR: f64 = 1.0443;

/// `crop`: the part of the video that is shown, fractions of it.
pub fn crop(c: &mut Chk) -> Result<()> {
    if !c.is_none("crop") {
        let p = chk::part(c.get("crop"), &format!("{}: crop", c.what))?;
        c.set("crop", json!(p));
    }
    Ok(())
}

/// Px between the points of an outline.
const STEP: f64 = 1.5;
