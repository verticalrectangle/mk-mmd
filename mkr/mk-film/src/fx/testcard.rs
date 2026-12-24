//! A television test card with the picture in its circle.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::colour;
use mk_base::np::{py_round, rint};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::Repr;
use mk_base::text::draw::{Anchor, Plane, Type};
use mk_base::text::outline::Font;
use mkr_post::fx::{Op, testcard as post};

use super::chk::{self, Chk, In, Table};
use super::lettering::{self, Cover};
use super::run::{Film, Setup, round};
use super::{Center, FrameFx, Fx, Plan, Point, Spec, Rgb, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Testcard {
    pub center: Center,
    pub at: [f64; 2],
    pub radius: f64,
    pub zoom: f64,
    pub grid: f64,
    pub labels: Vec<String>,
    pub font: Option<String>,
    pub ground: Rgb,
    pub line: Rgb,
    pub open: f64,
    pub inks: Inks,
}

/// A card's white, black, the colours round its edge and its bars.
#[derive(Debug, Clone, Deserialize)]
pub struct Inks {
    pub white: Rgb,
    pub black: Rgb,
    pub accents: Vec<Rgb>,
    pub rows: Vec<Vec<Rgb>>,
}

impl Spec for Testcard {
    const KEYS: &'static [&'static str] = &["at", "bars", "center", "font", "grid", "ground", "labels", "line",
        "open", "radius", "zoom"];

    fn defaults() -> Value {
        json!({"center": [0.5, 0.5], "at": [0.5, 0.5], "radius": 0.36, "zoom": 1.0, "grid": 9, "bars": "dawn",
              "labels": ["PLEASE STAND BY"], "font": null, "ground": "muted", "line": "base", "open": 0.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.center("center")?;
        let at = c.pair("at")?;
        if !at.iter().all(|x| (0.0..=1.0).contains(x)) {
            return Err(c.fail(format_args!("at = {}: [x, y] in 0..1 of the frame", c.repr("at"))));
        }
        c.nums(&[("radius", In(0.05, 0.5)), ("zoom", In(0.1, 10.0))])?;
        c.int("grid", In(4.0, 24.0))?;
        c.one_of("bars", BARS)?;
        let v = c.get("labels");
        let short = |s: &str| !s.trim().is_empty() && s.chars().count() <= LABEL_MAX;
        let labels = match v {
            Value::Null | Value::Bool(false) => Some(Vec::new()),
            Value::Array(a) if a.is_empty() => Some(Vec::new()),
            v => chk::names(v).filter(|l| l.len() <= 4 && l.iter().all(|s| short(s))),
        };
        let Some(labels) = labels else {
            return Err(c.fail(format_args!("labels = {}: expected up to 4 short texts (1..{LABEL_MAX} characters each)", v.repr())));
        };
        c.set("labels", labels.iter().map(|l| l.trim()).collect::<Vec<_>>());
        font(c)?;
        c.colour("ground")?;
        c.colour("line")?;
        let n = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
        let span = n("to") - n("from");
        c.num("open", In(0.0, span))?;
        let inks = inks(c.pal, c.str("bars"))?;
        c.set("inks", inks);
        Ok(())
    }
}

impl Plan for Testcard {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let share = if self.open > 0.0 { ((t - (fx.to - self.open)) / self.open).clamp(0.0, 1.0).powf(3.0) } else { 0.0 };
        let covers = match cx.film(fx) {
            Film::Any(font) if share < 1.0 => font.downcast_ref().map_or_else(Vec::new, |f| self.words(f, cx.size, 1.0 - share)),
            _ => Vec::new(),
        };
        let all = |c: &[Rgb]| c.iter().copied().map(f32s).collect();
        out.push(Op::Testcard(post::Testcard {
            at: self.at,
            radius: self.radius,
            zoom: self.zoom,
            grid: self.grid,
            ground: f32s(self.ground),
            line: f32s(self.line),
            inks: post::CardInks {
                white: f32s(self.inks.white),
                black: f32s(self.inks.black),
                accents: all(&self.inks.accents),
                rows: self.inks.rows.iter().map(|r| all(r)).collect(),
            },
            centre: cx.at(fx, &self.center, frame)?.0,
            share,
            labels: lettering::inks(cx, format_args!("testcard-{}-{frame}", fx.index), covers)?,
            s: fx.share(t),
        }));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        if self.labels.is_empty() {
            return Ok(Film::None);
        }
        Ok(Film::Any(Box::new(cx.reads.font(self.font.as_deref())?)))
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

const LABEL_MAX: usize = 28;
/// The colours of a test card's bars: the palette's, a television's, or both.
pub const BARS: &[&str] = &["dawn", "true", "both"];
const TRUE: [Rgb; 7] = [[0.75, 0.75, 0.75], [0.75, 0.75, 0.0], [0.0, 0.75, 0.75], [0.0, 0.75, 0.0], [0.75, 0.0, 0.75], [0.75, 0.0, 0.0],
                        [0.0, 0.0, 0.75]];
const ACCENTS: [&str; 6] = ["gold", "rose", "foam", "iris", "love", "pine"];
const NEUTRALS: [&str; 9] = ["base", "surface", "overlay", "muted", "subtle", "text", "hl_low", "hl_med", "hl_high"];

/// `font`: a slug of the asset registry, or a file.
pub fn font(c: &Table) -> Result<()> {
    let v = c.get("font");
    if v.is_null() || v.as_str().is_some_and(|f| !f.trim().is_empty()) {
        return Ok(());
    }
    Err(c.fail(format_args!("font = {}: expected a font slug of the asset registry or a font file", v.repr())))
}

fn inks(pal: &Palette, bars: &str) -> Result<Value> {
    let of = |slots: &[&str]| slots.iter().filter_map(|s| pal.get(s)).map(palette::srgb).collect::<Result<Vec<Rgb>>>();
    let by = |a: &Rgb, b: &Rgb| colour::luminance(*a).total_cmp(&colour::luminance(*b));
    let ns = of(&NEUTRALS)?;
    let first = |more: std::cmp::Ordering| ns.iter().copied().reduce(|a, b| if by(&b, &a) == more { b } else { a });
    let (Some(white), Some(black)) = (first(std::cmp::Ordering::Greater), first(std::cmp::Ordering::Less)) else {
        anyhow::bail!("the palette has no neutral slots");
    };
    let mut dawn = of(&ACCENTS)?;
    dawn.sort_by(|a, b| by(b, a));
    dawn.insert(0, white);
    let r = |c: &Rgb| c.map(|v| py_round(v, 6));
    let row = |cs: &[Rgb]| json!(cs.iter().map(r).collect::<Vec<_>>());
    let rows = match bars {
        "dawn" => vec![row(&dawn)],
        "true" => vec![row(&TRUE)],
        _ => vec![row(&dawn), row(&TRUE)],
    };
    Ok(json!({"rows": rows, "white": r(&white), "black": r(&black), "accents": row(&dawn[1..])}))
}

impl Testcard {
    /// The card's words on their plates: the first under the circle, then two at the foot's corners and one under the
    /// bars.
    fn words(&self, font: &Arc<Font>, [w, h]: [u32; 2], alpha: f64) -> Vec<Cover> {
        let (w, h) = (f64::from(w), f64::from(h));
        let short = w.min(h);
        let p = short / self.grid;
        let edge = 0.42 * p;
        let (n, mut foot) = (self.inks.rows.len() as f64, edge + 0.12 * p);
        for _ in &self.inks.rows {
            foot += 0.8 * p / n;
        }
        let cap = 0.16 * p;
        let kind = Type::new(font.clone(), lettering::em_of(font, rint(cap).max(4.0)));
        let low = h - edge - 0.6 * p;
        let mut out = Vec::new();
        for (i, text) in self.labels.iter().enumerate() {
            let half = (kind.length(text) + 1.2 * cap) / 2.0;
            let (x, y, cap) = match i {
                0 => (self.at[0] * w, self.at[1] * h + self.radius * short, 0.24 * p),
                1 => (edge + 0.25 * p + half, low, cap),
                2 => (w - edge - 0.25 * p - half, low, cap),
                _ => (w / 2.0, foot + 0.45 * p, cap),
            };
            self.word(font, text, [x, y], cap, alpha, &mut out);
        }
        out
    }

    fn word(&self, font: &Arc<Font>, text: &str, c: [f64; 2], cap: f64, alpha: f64, out: &mut Vec<Cover>) {
        let kind = Type::new(font.clone(), lettering::em_of(font, rint(cap).max(4.0)));
        let size = [(kind.length(text) + 2.0 * (0.6 * cap)).ceil() as usize + 2, (2.4 * cap).ceil() as usize + 2];
        let mid = size.map(|v| v as f64 / 2.0);
        let at = [0, 1].map(|i| round(c[i] - mid[i]));
        // the plate, its corners round, drawn at twice the size: its last row and column stay clear
        let [w2, h2] = size.map(|v| 2 * v as i64 - 1);
        let r = cap.trunc();
        let inside = |x: i64, y: i64| {
            if x >= w2 || y >= h2 {
                return false;
            }
            let off = |v: i64, n: i64| (r - v as f64).max(v as f64 - ((n - 1) as f64 - r)).max(0.0);
            off(x, w2).hypot(off(y, h2)) <= r + 0.5
        };
        let share = |x: i64, y: i64| [(0, 0), (1, 0), (0, 1), (1, 1)].iter().filter(|(i, j)| inside(2 * x + i, 2 * y + j)).count() as f32 / 4.0;
        let plate = (0..size[1] as i64).flat_map(|y| (0..size[0] as i64).map(move |x| (x, y))).map(|(x, y)| share(x, y)).collect();
        let mut on = Plane::new(size[0], size[1]);
        kind.draw(&mut on, mid, text, Anchor::Middle);
        out.push(Cover { size, px: plate, at, color: self.inks.black, alpha });
        out.push(Cover { size, px: on.data, at, color: self.inks.white, alpha });
    }
}
