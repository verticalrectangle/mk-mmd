//! Small televisions (or roundels) showing clips as pixel art, their count doubling on given seconds.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, screens as post};

use super::chk::{self, Chk, Ge};
use super::pixels::{self, Drop, Ramps, cast, dither, figure, rising, some_colours};
use super::run::round;
use super::{FrameFx, Fx, Mask, Plan, Rgb, Spec, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Screens {
    pub grid: i64,
    pub clips: Vec<String>,
    /// When the count is each of `counts`.
    pub times: Vec<f64>,
    pub counts: Vec<i64>,
    #[serde(rename = "in")]
    pub start: f64,
    #[serde(rename = "loop")]
    pub looped: bool,
    pub set: String,
    pub bodies: Vec<Rgb>,
    pub ring: Rgb,
    pub line: Rgb,
    pub knob: Rgb,
    pub shadow: Option<Drop>,
    pub back: Rgb,
    pub ramp: Ramps,
    pub warmth: f64,
    pub lean: f64,
    pub levels: [f64; 2],
    pub fps: f64,
    pub sheet: Option<String>,
    pub mask: Option<Mask>,
    /// The `mask` as it was given.
    pub part: Option<Mask>,
}

impl Spec for Screens {
    const KEYS: &'static [&'static str] = &["bodies", "clips", "counts", "fps", "grid", "in", "knob", "lean",
        "levels", "line", "loop", "mask", "objects", "ramp", "ring", "set", "shadow", "sheet", "times", "warmth"];

    fn defaults() -> Value {
        json!({"grid": 4, "counts": [1, 2, 4, 8, 16], "in": 0.0, "loop": true, "set": "tv", "bodies": ["rose", "pine",
              "iris", "gold", "foam", "love"], "ring": "base", "line": "text", "knob": "surface", "shadow": {"color":
              "text", "offset": [1, 1]}, "sheet": null, "mask": null, "ramp": "warmth", "warmth": 2.2, "lean": 0.0,
              "levels": [0.04, 0.96], "fps": 12.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        dither(c)?;
        figure(c, &["ground"])?;
        let v = c.spec.get("clips").unwrap_or(&Value::Null);
        let Some(clips) = v.as_array().and_then(|_| chk::names(v)) else {
            return Err(c.fail(format_args!("clips = {}: the clips the sets show, slugs or files, one or more", v.repr())));
        };
        c.set("clips", clips);
        if !c.spec.contains_key("times") {
            return Err(c.fail("times: when the sets land, ON each the count is `counts`' next"));
        }
        let times = rising(c, "times")?;
        let v = c.get("counts");
        let Some(counts) = v.as_array().and_then(|a| a.iter().map(Value::as_i64).collect::<Option<Vec<i64>>>()) else {
            return Err(c.fail(format_args!("counts = {}: whole numbers, each double the one before", v.repr())));
        };
        if counts.first() != Some(&1) || counts.windows(2).any(|w| w[1] != 2 * w[0]) || counts.last() > Some(&64) {
            return Err(c.fail(format_args!("counts = {}: 1, 2, 4, ... each double the one before (64 at most)", v.repr())));
        }
        if times.len() != counts.len() {
            return Err(c.fail(format_args!("{} times for {} counts: one time a count", times.len(), counts.len())));
        }
        c.num("in", Ge(0.0))?;
        c.flag("loop", "")?;
        some_colours(c, "bodies", "the sets' colours")?;
        c.colour("line")?;
        c.one_of("set", &["tv", "roundel"])?;
        if c.str("set") == "tv" && c.spec.contains_key("ring") {
            return Err(c.fail("ring: a roundel's (`set = \"roundel\"`), a television has none"));
        }
        if c.str("set") == "roundel" && c.spec.contains_key("knob") {
            return Err(c.fail("knob: a television's, a roundel (`set = \"roundel\"`) has none"));
        }
        c.colour("ring")?;
        c.colour("knob")?;
        cast(c)
    }
}

impl Plan for Screens {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let first = self.times[0];
        if fx.share(t) <= 0.0 || t < first {
            return Ok(true);
        }
        let count = self.counts[self.times.iter().filter(|at| **at <= t).count() - 1];
        let cell = pixels::cell(self.grid, cx.size);
        let square = self.set == "roundel";
        let tiles = tiles(count, on_canvas(fx.rect, cx.size, cell), *self.counts.last().unwrap_or(&1), square);
        let step = ((t - first) * self.fps + 1e-9).floor() / self.fps;
        let n = self.clips.len();
        let shown = |(j, name): (usize, &String)| {
            let clip = cx.reads.clip(name).and_then(|c| Ok((c.index(step, self.start, 1.0, self.looped)?, c)));
            let (index, clip) = clip.map_err(|e| anyhow::anyhow!("{} clips[{j}]: {e}", fx.what()))?;
            Ok(post::Shown { source: clip.source, index })
        };
        let clips = self.clips.iter().take(tiles.len()).enumerate().map(shown).collect::<Result<_>>()?;
        let set = |(i, tile): (usize, [i64; 4])| {
            let landed = self.counts.iter().position(|c| *c > i as i64).map_or(first, |k| self.times[k]);
            post::Set {
                tile: tile.map(|v| v as u32),
                clip: i % n,
                mirror: i / n % 2 == 1,
                squash: f32s(pixels::squashed(&[landed], 0.0, SPRING, SQUASH, t)),
                body: f32s(self.bodies[i % self.bodies.len()]),
            }
        };
        out.push(Op::Screens(post::Screens {
            cell,
            sets: tiles.into_iter().enumerate().map(set).collect(),
            clips,
            dither: self.ramp.dither(self.warmth, self.lean, self.levels, None),
            figure: if self.part.is_some() { pixels::drawn(cx, fx, self.sheet.as_deref(), frame)? } else { None },
            set: if square { post::Kind::Roundel } else { post::Kind::Tv },
            ring: f32s(self.ring),
            line: f32s(self.line),
            knob: f32s(self.knob),
            shadow: self.shadow.as_ref().map(Drop::drawn),
        }));
        Ok(true)
    }

    fn draws_rect(&self) -> bool {
        true
    }


}

/// How a set lands: how long it springs, seconds, and how it is squashed.
const SPRING: f64 = 0.12;
const SQUASH: [f64; 2] = [1.4, 0.55];
/// A set is at most this many times larger than when all are there.
const GROW: f64 = 2.0;

/// The canvas pixels of `rect` (the whole frame without one): [x0, y0, x1, y1].
fn on_canvas(rect: Option<[f64; 4]>, size: [u32; 2], cell: u32) -> [i64; 4] {
    let r = rect.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let at = |v: f64, i: usize| round(v * f64::from(size[i]) / f64::from(cell));
    let last = size.map(|n| i64::from(n.div_ceil(cell)));
    [at(r[0], 0), at(r[1], 1), at(r[2], 0).min(last[0]), at(r[3], 1).min(last[1])]
}

/// Columns and rows for `count` sets, each doubling cutting the longer way first.
fn layout(count: i64, wide: bool) -> [i64; 2] {
    let mut n = [1, 1];
    let mut k = 0;
    while n[0] * n[1] < count {
        n[usize::from((k % 2 == 0) != wide)] *= 2;
        k += 1;
    }
    n
}

/// Where each of `count` sets stands in `rect`, larger while fewer than `most` are there.
fn tiles(count: i64, [x0, y0, x1, y1]: [i64; 4], most: i64, square: bool) -> Vec<[i64; 4]> {
    let (w, h) = (x1 - x0, y1 - y0);
    let [cols, rows] = layout(count, w >= h);
    let at = |i: i64, j: i64| [x0 + w * i / cols, y0 + h * j / rows, x0 + w * (i + 1) / cols, y0 + h * (j + 1) / rows];
    let all = (0..rows).flat_map(|j| (0..cols).map(move |i| at(i, j))).take(count as usize);
    if count >= most {
        return all.collect();
    }
    let [fc, fr] = layout(most, w >= h);
    let (mut fw, mut fh) = (w as f64 / fc as f64, h as f64 / fr as f64);
    if square {
        fw = fw.min(fh);
        fh = fw;
    }
    let sized = |[a, b, c, d]: [i64; 4]| {
        let k = ((c - a) as f64 / fw).min((d - b) as f64 / fh).min(GROW);
        let (sw, sh) = (round(fw * k).max(1), round(fh * k).max(1));
        let (x, y) = (a + (c - a - sw).div_euclid(2), b + (d - b - sh).div_euclid(2));
        [x, y, x + sw, y + sh]
    };
    all.map(sized).collect()
}
