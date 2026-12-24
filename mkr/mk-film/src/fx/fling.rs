//! Stickers thrown at the lens from a point on the hits, growing and turning over as they come.

use std::collections::HashMap;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, fling as post};

use super::chk::{Any, Chk, In};
use super::parts::{Edge, Rgb, Shadow};
use super::run::{Film, Setup};
use super::{Center, FrameFx, Fx, Plan, Point, Spec, f32s, masked, of_entry, parts, sheet, tiles};

#[derive(Debug, Clone, Deserialize)]
pub struct Fling {
    pub center: Center,
    pub aim: Option<[f64; 2]>,
    pub edge: Option<Edge>,
    pub shadow: Option<Shadow>,
    /// The colours they are thrown in, in turn; none: each shape's own.
    pub colors: Option<Vec<Rgb>>,
    /// Each shape's own: `[accent, second accent, all]`.
    pub own: HashMap<String, (Rgb, Rgb, Vec<Rgb>)>,
    pub ink: Rgb,
}

impl Spec for Fling {
    const KEYS: &'static [&'static str] = &["aim", "aimed", "away", "center", "colors", "count", "edge", "every",
        "flip", "grow", "lane", "life", "min_db", "seed", "shadow", "shapes", "size", "spin", "spread", "times"];

    fn defaults() -> Value {
        json!({"count": 6, "shapes": ["star", "heart", "pick", "note", "sparkle", "cloud", "strawberry", "moon",
              "rabbit", "carrot"], "colors": null, "size": 0.035, "grow": 12.0, "life": 0.55, "spread": 0.12, "spin":
              160.0, "flip": 0.5, "aim": null, "aimed": 2, "away": false, "edge": {"color": "#ffffff", "width": 12.0},
              "shadow": {"alpha": 0.25}, "seed": 1, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        if !c.spec.contains_key("center") {
            return Err(c.fail("`center` is required: where they are thrown from, [x, y] or {point = ...}"));
        }
        c.center("center")?;
        c.hits(true)?;
        c.int("count", In(1.0, 32.0))?;
        sheet::shapes(c)?;
        c.nums(&[("size", In(0.002, 1.0)), ("grow", In(1.0, 100.0)), ("life", In(0.05, 10.0)), ("spread", In(0.0, 4.0)), ("spin", Any), ("flip", In(0.0, 1.0))])?;
        if !c.is_none("aim") {
            c.pair("aim")?;
        }
        c.int("aimed", In(0.0, 32.0))?;
        if !c.get("away").is_boolean() {
            return Err(c.fail(format_args!("away = {}: true (thrown away from the lens, into the point) or false", c.repr("away"))));
        }
        let e = sheet::edge(c, json!({"color": "#ffffff", "width": 12.0}))?;
        c.set("edge", e);
        let s = sheet::shadow(c)?;
        c.set("shadow", s);
        c.seed()
    }
}

impl Plan for Fling {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let Film::Any(entry) = cx.film(fx) else { return Ok(false) };
        let Some(entry) = entry.downcast_ref::<post::Entry>() else { return Ok(false) };
        let centre = cx.at(fx, &self.center, frame)?.0;
        let edge = self.edge.as_ref().map(|e| e.width * cx.px);
        let shadow = masked::shadow(cx, &self.shadow);
        let throws = entry.throws(cx.times(fx), t, cx.fps, (cx.size[0], cx.size[1]), centre, self.aim.map(|a| cx.place(a)), edge, shadow.as_ref());
        let mut tiles = Vec::with_capacity(throws.len());
        let mut thrown = Vec::with_capacity(throws.len());
        for th in throws {
            let (accent, other, own) = &self.own[&th.shape];
            let main = *parts::pick(self.colors.as_ref().unwrap_or(own), th.color as i64);
            let accent = if *accent == main { *other } else { *accent };
            let tl = tiles::sticker(cx, &th.shape, [main, accent, self.ink], th.size as f64, th.rim, true)?;
            thrown.push(post::Thrown { tile: tiles.len(), moments: th.moments, pull: None });
            tiles.push(post::Tile { rgba: tl.rgba, ring: tl.ring, size: tl.size, anchor: tl.anchor });
        }
        out.push(Op::Fling(post::Fling { tiles, thrown, edge: self.edge.as_ref().map(|e| f32s(e.color)), s }));
        Ok(true)
    }

    fn prepare(&self, _: &Setup, fx: &Fx) -> Result<Film> {
        Ok(Film::Any(Box::new(of_entry::<post::Entry>(fx, json!({}))?)))
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}
