//! After-images of the figure in rainbow colours, each older, stepping on the hits; or a sheet's live sticker's own.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mk_base::tween;
use mkr_post::fx::{Op, trails as post};

use super::chk::{self, Any, Chk, Ge, In};
use super::echoes::{Spiral, Spots, Train};
use super::run::{Film, Setup, centroid};
use super::{FrameFx, Fx, Plan, Spec, At, Figure, Mask, f32s};
use super::parts::{BACK, Rgb};

#[derive(Debug, Clone, Deserialize)]
pub struct Trails {
    pub count: i64,
    pub delay: i64,
    pub colors: Vec<Rgb>,
    pub cycle: f64,
    pub spread: f64,
    pub fade: f64,
    pub blend: String,
    /// Short sides a copy.
    pub step: [f64; 2],
    pub tint: f64,
    pub snap: f64,
    pub mask: Option<Within>,
    pub still: f64,
    pub sheet: Option<String>,
    pub shrink: f64,
    pub train: Option<Train>,
    pub spiral: Option<Spiral>,
}

impl Spec for Trails {
    const KEYS: &'static [&'static str] = &["blend", "colors", "count", "cycle", "delay", "every", "fade", "lane",
        "mask", "min_db", "objects", "sheet", "shrink", "snap", "spiral", "spread", "step", "still", "times", "tint",
        "train"];

    fn defaults() -> Value {
        json!({"count": 6, "delay": 2, "colors": ["love", "rose", "gold", "foam", "pine", "iris"], "cycle": 1.0,
              "spread": 1.0, "fade": 0.85, "blend": "over", "step": [0.0, 0.0], "tint": 1.0, "snap": 0.12, "min_db":
              null, "every": 1, "mask": null, "still": 0.0, "sheet": null, "spiral": null, "shrink": 0.0, "train":
              null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let sheet = !c.is_none("sheet");
        if !c.given("objects") && !sheet {
            return Err(c.fail("`objects` is required: the figure, object patterns (`name*`, `@collection`, `prop:key`); or a `sheet`, the \
                               `name` of a sheet whose live sticker leaves the trail"));
        }
        if c.given("objects") && sheet {
            return Err(c.fail("give `objects` (the figure) or `sheet` (a sheet's live sticker), not both"));
        }
        if c.given("objects") {
            c.objects(chk::PATTERNS)?;
        } else {
            c.set("objects", Value::Null);
        }
        let lone: Vec<&str> = ["spiral", "train", "shrink"].into_iter().filter(|k| c.spec.get(*k).is_some_and(chk::truthy) && !sheet).collect();
        if !lone.is_empty() {
            return Err(c.fail(format_args!("{} follow a sheet's live sticker: give the `sheet`", lone.join(", "))));
        }
        c.int("count", In(1.0, 32.0))?;
        c.int("delay", In(1.0, 60.0))?;
        c.colours("colors")?;
        c.nums(&[("cycle", Any), ("spread", Any), ("fade", In(0.0, 1.0)), ("tint", In(0.0, 1.0)), ("snap", Ge(0.0)), ("still", In(0.0, 1.0))])?;
        c.one_of("blend", BLENDS)?;
        c.pair("step")?;
        c.hits(false)?;
        let m = c.get("mask").clone();
        if !m.is_null() {
            let one = m.as_object().filter(|m| m.len() == 1).and_then(|m| m.iter().next()).filter(|(k, _)| super::MASKS.contains(&k.as_str()));
            let Some((mode, objects)) = one else {
                return Err(c.fail(format_args!("mask = {}: expected {{ground = <object patterns>}} (the copies only outside that figure: \
                                                her) or {{figure = <object patterns>}}", m.repr())));
            };
            let Some(names) = chk::names(objects) else {
                anyhow::bail!("{}: objects = {}: {}", c.at("mask"), objects.repr(), chk::PATTERNS);
            };
            c.set("mask", json!({"mode": mode, "objects": names}));
        }
        if sheet { sticker(c) } else { Ok(()) }
    }
}

impl Plan for Trails {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        if self.sheet.is_some() {
            super::echoes::draw(self, cx, fx, frame, s, out)?;
            return Ok(true);
        }
        let shift = self.shift(cx, fx, t);
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let still = self.still * unit;
        let middle = |g: i64| Ok::<_, anyhow::Error>(centroid(&cx.reads.cover(cx.figure_name(fx, 0)?, g)?));
        let now = if still > 0.0 { middle(frame)? } else { None };
        let mut copies = Vec::with_capacity(self.count as usize);
        for j in (1..=self.count).rev() {
            let g = frame - j * self.delay;
            if g < cx.frame0 {
                continue;
            }
            let k = j as f64;
            let step = self.step.map(|v| v * unit * k);
            // a copy that has not left the figure is not seen
            let left = match now {
                None => 1.0,
                Some(now) => {
                    let far = middle(g)?.map_or(0.0, |was| (was[0] + step[0] - now[0]).hypot(was[1] + step[1] - now[1]));
                    (far / still - 1.0).clamp(0.0, 1.0) as f32
                }
            };
            copies.push(post::Copy {
                figure: cx.figure(fx, 0, g)?,
                frame: if self.tint < 1.0 { cx.frame(g) } else { None },
                alpha: (tween::pow(self.fade, k) * s) as f32 * left,
                colour: f32s(ramp(&self.colors, self.spread * (j - 1) as f64 - shift)),
                shift: (step != [0.0; 2]).then_some(step),
            });
        }
        let blend = BLENDS.iter().position(|b| *b == self.blend).unwrap_or(0) as u32;
        let keep = match &self.mask {
            None => None,
            Some(m) => Some(post::Keep { figure: cx.figure(fx, 1, frame)?, inside: m.mode == Mask::Figure }),
        };
        out.push(Op::Trails(post::Trails { copies, blend, tint: self.tint as f32, keep, figure: Some(cx.figure(fx, 0, frame)?) }));
        Ok(true)
    }

    fn prepare(&self, _: &Setup, _: &Fx) -> Result<Film> {
        Ok(if self.sheet.is_some() { Film::Any(Box::<Spots>::default()) } else { Film::None })
    }

    fn measures(&self) -> bool {
        self.still > 0.0
    }

    fn follows(&self) -> Option<&str> {
        self.sheet.as_deref()
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        out.extend((1..=self.count).map(|j| at.frame - j * self.delay));
        Ok(())
    }

    fn uses_figure(&self, fx: &Fx) -> bool {
        !fx.objects.is_empty() || self.mask.is_some()
    }

    fn figures(&self, out: &mut Vec<Figure>) {
        out.extend(self.mask.as_ref().map(|m| Figure { objects: m.objects.clone(), shot: None }));
    }
}

impl Trails {
    /// How far along the ramp the colours have run by `t`.
    pub fn shift(&self, cx: &FrameFx, fx: &Fx, t: f64) -> f64 {
        self.cycle * (t - fx.from) + stepped(cx.on_frames(fx), cx.t(fx.f0), self.snap, t)
    }
}

pub const BLENDS: &[&str] = &["over", "screen", "add"];

/// The figure the copies are kept inside or outside of.
#[derive(Debug, Clone, Deserialize)]
pub struct Within {
    pub mode: super::Mask,
    pub objects: Vec<String>,
}

/// The keys of a trail a sheet's live sticker leaves: a `train` of copies it drops as it travels, or a `spiral` wound
/// round it.
fn sticker(c: &mut Chk) -> Result<()> {
    if c.str("sheet").trim().is_empty() {
        return Err(c.fail(format_args!("sheet = {}: the `name` of a sheet whose live sticker leaves the trail", c.repr("sheet"))));
    }
    if !c.is_none("mask") {
        return Err(c.fail("a sheet's trail lies under its sticker (put it before the sheet in the table): no `mask`"));
    }
    c.num("shrink", In(0.0, 0.9))?;
    const TRAIN: &[(&str, chk::Lim)] = &[("spacing", In(0.01, 10.0)), ("life", In(0.02, 10.0))];
    const SPIRAL: &[(&str, chk::Lim)] =
        &[("out", In(0.0, 20.0)), ("turn", Any), ("widen", In(0.5, 3.0)), ("scale", In(0.05, 2.0)), ("near", In(0.0, 1.0)),
          ("far", In(0.0, 1.0)), ("spin", Any), ("phase", Any), ("squash", In(0.1, 10.0)), ("breathe", In(0.0, 1.0)),
          ("beat", In(0.05, 10.0)), ("at", Any), ("arrive", In(0.0, 5.0)), ("gather", In(0.0, 5.0))];
    let train = own(c, "train", json!({"spacing": 0.17, "life": 0.5}), TRAIN)?;
    let spiral = own(c, "spiral", json!({"out": 0.6, "turn": 50.0, "widen": 1.25, "scale": 0.85, "near": 0.8, "far": 0.2,
                                         "spin": 6.0, "phase": 0.0, "squash": 1.0, "breathe": 0.06, "beat": 0.6935, "at": 0.325,
                                         "arrive": 0.3, "gather": 0.5}), SPIRAL)?;
    if let (Some(_), Some(_)) = (&train, &spiral) {
        return Err(c.fail("a `train` (copies dropped as she travels) or a `spiral` (copies wound round her), not both"));
    }
    for (k, t) in [("train", train), ("spiral", spiral)] {
        let v = match t {
            Some(mut t) => {
                t.nums(if k == "train" { TRAIN } else { SPIRAL })?;
                t.out.into()
            }
            None => Value::Null,
        };
        c.set(k, v);
    }
    Ok(())
}

fn own<'a>(c: &Chk<'a>, name: &str, defaults: Value, known: &[(&str, chk::Lim)]) -> Result<Option<chk::Table<'a>>> {
    let names: Vec<&str> = known.iter().map(|k| k.0).collect();
    let none = chk::Map::new();
    let v = c.get(name);
    let m = match v {
        Value::Null | Value::Bool(false) => return Ok(None),
        Value::Bool(true) => Some(&none),
        v => v.as_object().filter(|m| chk::extra(m, &names).is_none()),
    };
    let m = m.ok_or_else(|| c.fail(format_args!("{name} = {}: expected {{{}}}", v.repr(), names.join(", "))))?;
    Ok(Some(c.sub(name, defaults, m)))
}

/// How many hits have come by `t`, each arriving over `snap` seconds with a little overshoot; one on the span's first
/// frame is where it starts.
pub fn stepped(on: &[f64], first: f64, snap: f64, t: f64) -> f64 {
    on.iter().filter(|h| **h > first && t - **h >= -1e-9).fold(0.0, |n, h| {
        n + if snap <= 0.0 { 1.0 } else { tween::pop((t - h) / snap, *BACK) }
    })
}

/// The colour `u` along a ring of colours.
pub fn ramp(colors: &[Rgb], u: f64) -> Rgb {
    let n = colors.len() as i64;
    let f = u.floor();
    let at = |i: i64| colors[i.rem_euclid(n) as usize];
    if n == 1 {
        return colors[0];
    }
    let (a, b, w) = (at(f as i64), at(f as i64 + 1), u - f);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * w)
}
