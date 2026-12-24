//! The picture as counted cross-stitch on cloth, with floats of loose thread on the notes, slipped rows and a wash of light.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::{Op, stitch as post};

use super::chk::{self, Any, Chk, In, num, whole};
use super::{FrameFx, Fx, Plan, Spec, Figure, Point, f32s};
use super::contours::{Ink, toned};
use super::curve::{self, Curve};
use super::parts::{Center, Rgb, keyed};
use super::run::{Film, Setup};
use super::tube::{CURVE, patterns};

#[derive(Debug, Clone, Deserialize)]
pub struct Stitch {
    pub cell: f64,
    pub colors: Vec<Rgb>,
    pub half: Option<Vec<Rgb>>,
    pub cloth: Rgb,
    pub ground: Option<Ink>,
    pub bare: Option<Vec<String>>,
    pub keep: Option<Vec<String>>,
    pub full: Option<Vec<String>>,
    pub rate: f64,
    pub seed: i64,
    pub coverage: Vec<[f64; 2]>,
    pub start: [f64; 2],
    pub floats: Option<Floats>,
    pub slip: Option<Slip>,
    pub wash: Option<Wash>,
    pub spare: f64,
    pub center: Option<Center>,
    pub light: Option<Vec<Rgb>>,
}

impl Spec for Stitch {
    const KEYS: &'static [&'static str] = &["bare", "cell", "center", "cloth", "colors", "coverage", "floats", "full",
        "ground", "half", "keep", "light", "rate", "seed", "slip", "spare", "start", "wash"];

    fn defaults() -> Value {
        json!({"cell": 12.0, "half": null, "cloth": "base", "ground": null, "bare": null, "keep": null, "full": null,
              "rate": 12.0, "seed": 1, "coverage": 1.0, "start": [0.5, 0.5], "floats": null, "slip": null, "wash":
              null, "spare": 0.0, "light": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        if !c.given("colors") {
            return Err(c.fail(format_args!("give the floss `colors` (2 to {COLORS} colours: the palette's slots)")));
        }
        let n = c.colours("colors")?;
        if !(2..=COLORS).contains(&n) {
            return Err(c.fail(format_args!("colors: {n} colours, 2 to {COLORS}")));
        }
        if !c.is_none("half") {
            let n = c.colours("half")?;
            if n > HALF {
                return Err(c.fail(format_args!("half: {n} colours, at most {HALF}")));
            }
        }
        c.colour("cloth")?;
        if !c.is_none("half") && !chk::truthy(c.get("full")) {
            return Err(c.fail("half: the half stitch's floss needs `full` (the objects in full cross)"));
        }
        if !c.is_none("light") {
            if c.is_none("wash") {
                return Err(c.fail("light: the light is the wash's: give a `wash`"));
            }
            let n = c.colours("light")?;
            if n > LIGHT {
                return Err(c.fail(format_args!("light: {n} stops, at most {LIGHT} (the dawn's colours toward the sunlit cloth)")));
            }
        }
        c.num("cell", In(4.0, 64.0))?;
        if !c.is_none("ground") {
            let g = toned(c, c.get("ground"), "ground", 0.08, 0.0)?;
            c.set("ground", g);
        }
        for k in ["bare", "keep", "full"] {
            if !c.is_none(k) {
                let p = patterns(c.get(k), &c.at(k))?;
                c.set(k, p);
            }
        }
        c.num("rate", In(0.5, 120.0))?;
        c.seed()?;
        c.keys("coverage")?;
        let start = c.pair("start")?;
        for x in start {
            num(&json!(x), &c.at("start"), In(0.0, 1.0))?;
        }
        let spare = c.num("spare", In(0.0, 1.0))?;
        if spare > 0.0 {
            if c.spec.get("center").is_none_or(Value::is_null) {
                return Err(c.fail(format_args!("spare = {}: give the point it spares, `center` ([x, y] or {{point = \"<expression>\"}})", pyjson::float(spare))));
            }
            c.center("center")?;
        } else {
            c.out.shift_remove("center");
        }
        floats(c)?;
        if !c.is_none("slip") {
            let mut s = own(c, "slip", json!({"level": 0.0, "block": 3, "hold": 2}), &[])?;
            s.keys("level")?;
            s.int("block", In(1.0, 16.0))?;
            s.int("hold", In(1.0, 120.0))?;
            c.set("slip", s.out);
        }
        if !c.is_none("wash") {
            let mut w = own(c, "wash", json!({"level": 0.0, "angle": 0.0, "spread": 0.6}), &[])?;
            w.keys("level")?;
            w.nums(&[("angle", Any), ("spread", In(0.0, 4.0))])?;
            c.set("wash", w.out);
        }
        Ok(())
    }
}

impl Plan for Stitch {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        let coverage = keyed(&self.coverage, t).clamp(0.0, 1.0);
        if s <= 0.0 || coverage <= 0.0 {
            return Ok(true);
        }
        let k = frame - cx.frame0;
        let [w, h] = cx.wh();
        let cell = self.cell * cx.px;
        if cell < 2.0 {
            anyhow::bail!("{}: cell {} is {cell:.2} px on this {w} x {h} output, under 2 px", fx.what(), pyjson::float(self.cell));
        }
        let rgbs = |v: &[Rgb]| v.iter().map(|c| f32s(*c)).collect::<Vec<_>>();
        let level = |keys: &[[f64; 2]]| keyed(keys, t).clamp(0.0, 1.0);
        let mut floats = None;
        if let Some(f) = &self.floats {
            let mut level = keyed(&f.level, t);
            if let Film::Levels(l) = cx.film(fx) {
                level *= curve::at(l, k);
            }
            let live = f.times.iter().enumerate().map(|(j, [t0, s])| (j, t - t0, *s));
            let live = live.filter(|(_, age, _)| *age >= -1e-9 && *age < f.life);
            let mut notes: Vec<[f32; 3]> = live.map(|(j, age, s)| [j as f32, age as f32, s as f32]).collect();
            notes.drain(..notes.len().saturating_sub(LIVE));
            if level > 0.0 && !notes.is_empty() {
                floats = Some(post::Floats {
                    notes,
                    level: level as f32,
                    length: f.length as f32,
                    life: f.life as f32,
                    sag: f.sag as f32,
                    share: f.share as f32,
                    dir: f.dir,
                });
            }
        }
        let mut layers = [None, None, None];
        let given = [&self.keep, &self.bare, &self.full];
        for (i, (l, _)) in layers.iter_mut().zip(given).filter(|(_, g)| g.is_some()).enumerate() {
            *l = Some(cx.figure(fx, i, frame)?);
        }
        let [keep, bare, full] = layers;
        let spare = match &self.center {
            Some(c) if self.spare > 0.0 => {
                let [x, y] = cx.at(fx, c, frame)?.0;
                Some(f32s([x, y, self.spare * h]))
            }
            _ => None,
        };
        out.push(Op::Stitch(post::Stitch {
            key: format!("stitch{}", fx.index),
            frame,
            mix: s as f32,
            cell: cell as f32,
            colors: rgbs(&self.colors),
            half: rgbs(self.half.as_deref().unwrap_or_default()),
            cloth: f32s(self.cloth),
            ground: self.ground.as_ref().map(|g| post::Ground { color: f32s(g.color), tol: g.tolerance as f32 }),
            keep,
            full,
            spare,
            bare,
            seed: (self.seed * 7919 + fx.index as i64) as u32,
            step: (k as f64 * self.rate / cx.fps + 1e-9).floor() as u32,
            coverage: coverage as f32,
            start: f32s([self.start[0] * w, self.start[1] * h]),
            floats,
            slip: self.slip.as_ref().map(|s| (s, level(&s.level))).filter(|(_, l)| *l > 0.0).map(|(s, l)| post::Slip {
                level: l as f32,
                block: s.block,
                hold: s.hold,
            }),
            wash: self.wash.as_ref().map(|w| (w, level(&w.level))).filter(|(_, l)| *l > 0.0).map(|(w, l)| post::Wash {
                level: l as f32,
                angle: w.angle as f32,
                spread: w.spread as f32,
            }),
            motion: self.floats.is_some() || self.slip.is_some(),
            light: rgbs(self.light.as_deref().unwrap_or_default()),
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.center.as_ref().and_then(|c| Point::of("", c)));
    }

    fn figures(&self, out: &mut Vec<Figure>) {
        let given = [&self.keep, &self.bare, &self.full];
        out.extend(given.into_iter().flatten().map(|o| Figure { objects: o.clone(), shot: None }));
    }

    fn prepare(&self, s: &Setup, _: &Fx) -> Result<Film> {
        let curve = self.floats.as_ref().and_then(|f| f.curve.as_ref());
        Ok(curve.map_or(Film::None, |c| Film::Levels(c.levels(s.out.fps))))
    }
}

/// The most colours of floss, of half stitch and of light, and the most notes' floats at once.
const COLORS: usize = 16;
const HALF: usize = 8;
const LIGHT: usize = 4;
const LIVE: usize = 8;

/// Loose thread carried over the cloth on each note (`times`: clip second, strength).
#[derive(Debug, Clone, Deserialize)]
pub struct Floats {
    pub times: Vec<[f64; 2]>,
    pub level: Vec<[f64; 2]>,
    pub curve: Option<Curve>,
    pub length: f64,
    pub life: f64,
    pub sag: f64,
    pub share: f64,
    pub dir: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Slip {
    pub level: Vec<[f64; 2]>,
    pub block: u32,
    pub hold: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Wash {
    pub level: Vec<[f64; 2]>,
    pub angle: f64,
    pub spread: f64,
}

/// The table `key` over its defaults (true: the defaults).
fn own<'a>(c: &Chk<'a>, key: &str, defaults: Value, more: &[&str]) -> Result<chk::Table<'a>> {
    let known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).chain(more.iter().copied()).collect();
    let (v, none) = (c.get(key), chk::Map::new());
    let m = if *v == json!(true) { Some(&none) } else { v.as_object() };
    let Some(m) = m.filter(|m| chk::extra(m, &known).is_none()) else {
        let mut known = known;
        known.sort_unstable();
        anyhow::bail!("{} = {}: expected a table of {}", c.at(key), v.repr(), known.join(", "));
    };
    Ok(c.sub(key, defaults.clone(), m))
}

fn floats(c: &mut Chk) -> Result<()> {
    if c.is_none("floats") {
        return Ok(());
    }
    let defaults = json!({"level": 1.0, "curve": null, "length": 10.0, "life": 0.5, "sag": 0.8, "share": 0.08, "dir": -1});
    let mut f = own(c, "floats", defaults, &["times"])?;
    let Some(times) = f.get("times").as_array().filter(|t| !t.is_empty()).cloned() else {
        return Err(c.fail("floats times: the notes, clip seconds or [t, strength] pairs"));
    };
    let mut notes = Vec::with_capacity(times.len());
    for n in &times {
        let one = [n.clone(), json!(1.0)];
        let p = n.as_array().map_or(&one[..], Vec::as_slice);
        let [t, s] = p else {
            return Err(c.fail(format_args!("floats times: {}: a clip second or [t, strength]", n.repr())));
        };
        notes.push([num(t, &f.at("times"), Any)?, num(s, &f.at("strength"), In(0.0, 4.0))?]);
    }
    notes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    f.set("times", json!(notes));
    f.keys("level")?;
    let v = curve::check(f.get("curve"), &f.at("curve"), 0.05, CURVE)?;
    f.set("curve", v);
    f.nums(&[("length", In(1.0, 80.0)), ("life", In(0.01, 10.0)), ("sag", In(0.0, 8.0)), ("share", In(0.0, 1.0))])?;
    if whole(f.get("dir"), &f.at("dir"), In(-1.0, 1.0))? == 0 {
        return Err(c.fail("floats dir: -1 (to the left) or 1 (to the right)"));
    }
    f.int("dir", In(-1.0, 1.0))?;
    c.set("floats", f.out);
    Ok(())
}
