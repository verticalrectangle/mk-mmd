//! A screen in the scene as a picture tube: its scan lines, its glow, and the light it throws on what is before it.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::{Op, tube as post};

use super::chk::{self, Any, Chk, In, num};
use super::{FrameFx, Fx, Plan, Spec, Figure, Point, f32s};
use super::curve::{self, Curve};
use super::parts::{Center, Rgb, keyed};
use super::run::{Film, Setup};

#[derive(Debug, Clone, Deserialize)]
pub struct Tube {
    pub screen: Vec<String>,
    pub rows: u32,
    pub lines: f64,
    pub glow: f64,
    pub spread: f64,
    pub light: Option<Light>,
}

impl Spec for Tube {
    const KEYS: &'static [&'static str] = &["glow", "light", "lines", "rows", "screen", "seed", "spread"];

    fn defaults() -> Value {
        json!({"rows": 200, "lines": 0.22, "glow": 0.35, "spread": 0.05, "light": null, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        if !c.given("screen") {
            return Err(c.fail("give `screen`, the object patterns of the glass the picture is on"));
        }
        let screen = patterns(c.get("screen"), &c.at("screen"))?;
        c.set("screen", screen);
        c.int("rows", In(1.0, 4096.0))?;
        c.nums(&[("lines", In(0.0, 1.0)), ("glow", In(0.0, 4.0)), ("spread", In(0.0, 1.0))])?;
        c.int("seed", In(0.0, f64::from(i32::MAX)))?;
        let li = c.get("light").clone();
        if li.is_null() {
            return Ok(());
        }
        let Some(m) = li.as_object() else {
            return Err(c.fail(format_args!("light = {}: expected {{objects, color, level, curve, reach}}", li.repr())));
        };
        const LIGHT: &[&str] = &["objects", "color", "level", "curve", "flicker", "reach", "at"];
        if let Some(e) = chk::extra(m, LIGHT) {
            anyhow::bail!("{}: unknown {e} (known: {})", c.at("light"), pyjson::sorted(LIGHT));
        }
        let mut l = c.sub("light", json!({"objects": null, "color": "#9cc0ff", "level": 0.2, "curve": null, "flicker": 0.08, "reach": 0.6,
                                          "at": null}), m);
        if l.is_none("objects") {
            anyhow::bail!("{}: give `objects`, the patterns of what the screen lights (her face, her hands)", l.what);
        }
        let objects = patterns(l.get("objects"), &l.at("objects"))?;
        l.set("objects", objects);
        l.colour("color")?;
        l.keys("level")?;
        let v = curve::check(l.get("curve"), &l.at("curve"), 0.05, CURVE)?;
        l.set("curve", v);
        l.nums(&[("flicker", In(0.0, 1.0)), ("reach", In(0.01, 10.0))])?;
        let at = l.get("at").clone();
        if !at.is_null() {
            let what = l.at("at");
            let p = point(at.as_object().filter(|m| m.len() == 1).and_then(|m| m.get("point")).unwrap_or(&at), &what)?;
            if p["mode"] != "point" {
                anyhow::bail!("{what} = {}: a world point [x, y, z] or {{point = \"<mk q expression>\"}} (the screen's middle)", at.repr());
            }
            l.set("at", p);
        }
        c.set("light", l.out);
        Ok(())
    }
}

impl Plan for Tube {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let [w, h] = cx.wh();
        let mut lit = None;
        if let Some(l) = &self.light {
            let level = l.level(cx, fx, t, frame - cx.frame0);
            if level > 0.0 {
                let (mut at, mut reach) = (None, l.reach * h);
                if l.at.is_some() {
                    let p = cx.seen(fx, 0, frame)?;
                    // a point behind the camera falls on the far side of the frame's middle
                    let (x, y) = (p.p[0] * w, p.p[1] * h);
                    at = Some(f32s(if p.depth < 0.0 { [w - x, h - y] } else { [x, y] }));
                    reach = l.reach * p.m * h;
                }
                lit = Some(post::Lit { figure: cx.figure(fx, 1, frame)?, color: f32s(l.color), level: level as f32, reach: reach as f32, at });
            }
        }
        out.push(Op::Tube(post::Tube {
            mix: s as f32,
            screen: cx.figure(fx, 0, frame)?,
            rows: self.rows,
            lines: self.lines as f32,
            glow: self.glow as f32,
            spread: (self.spread * h) as f32,
            lit,
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.light.as_ref().and_then(|l| l.at.as_ref()).and_then(|at| Point::of("l", at)));
    }

    fn figures(&self, out: &mut Vec<Figure>) {
        out.push(Figure { objects: self.screen.clone(), shot: None });
        out.extend(self.light.as_ref().map(|l| Figure { objects: l.objects.clone(), shot: None }));
    }

    fn prepare(&self, s: &Setup, _: &Fx) -> Result<Film> {
        let curve = self.light.as_ref().and_then(|l| l.curve.as_ref());
        Ok(curve.map_or(Film::None, |c| Film::Levels(c.levels(s.out.fps))))
    }
}

pub const CURVE: &str = "{file, path, smooth} (a project JSON file and the dotted path of its list of one number a clip frame)";

/// The light the screen throws: on what, how strong (keyed, and by a curve), how far.
#[derive(Debug, Clone, Deserialize)]
pub struct Light {
    pub objects: Vec<String>,
    pub color: Rgb,
    pub level: Vec<[f64; 2]>,
    pub curve: Option<Curve>,
    pub flicker: f64,
    pub reach: f64,
    pub at: Option<Center>,
}

impl Light {
    fn level(&self, cx: &FrameFx, fx: &Fx, t: f64, k: i64) -> f64 {
        let mut level = keyed(&self.level, t);
        if let Film::Levels(l) = cx.film(fx) {
            level *= 1.0 - self.flicker + self.flicker * curve::at(l, k);
        }
        level.clamp(0.0, 1.0)
    }
}

/// Object patterns, a list or one.
pub fn patterns(v: &Value, what: &str) -> Result<Vec<String>> {
    chk::names(v).ok_or_else(|| anyhow::anyhow!("{what} = {}: object patterns, a list or one", v.repr()))
}

/// A place of the frame, or a world point: `[x, y, z]`, an expression, or `{point = expr}`.
pub fn point(v: &Value, what: &str) -> Result<Value> {
    if let Some(e) = v.as_str() {
        return Ok(json!({"mode": "point", "expr": e}));
    }
    if let Some([x, y, z]) = v.as_array().map(Vec::as_slice) {
        let of = |v: &Value| num(v, what, Any).map(pyjson::float);
        return Ok(json!({"mode": "point", "expr": format!("Vector(({}, {}, {}))", of(x)?, of(y)?, of(z)?)}));
    }
    chk::center(v, what)
}
