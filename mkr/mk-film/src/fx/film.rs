//! The cut printed on a strip of film: grain, dust, scratches, weave, light through the highlights.

use std::f64::consts::{PI, TAU};

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::{interp, linspace, rint};
use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mkr_post::fx::columns::Hold;
use mkr_post::fx::recipe::{File, Recipe, Step};
use mkr_post::fx::{Op, film as post};

use super::chk::{self, Chk, Ge, In, Map, Table, num};
use super::lettering::{covered, part, q16};
use super::run::{rect_box, rect_ramps};
use super::strokes::bend;
use super::{At, Clock, FrameFx, Fx, Plan, Spec};

#[derive(Debug, Clone, Deserialize)]
pub struct Film {
    pub mono: bool,
    pub fps: Option<f64>,
    pub grain: Grain,
    pub dust: Dust,
    pub flicker: f64,
    pub weave: f64,
    pub scratches: i64,
    pub hair: f64,
    pub vignette: f64,
    pub contrast: f64,
    pub saturation: f64,
    pub dye: f64,
    pub halation: f64,
    pub seed: i64,
    #[serde(default)]
    pub frame_rate: f64,
}

impl Spec for Film {
    const KEYS: &'static [&'static str] = &["contrast", "dust", "dye", "era", "flicker", "fps", "grain", "hair",
        "halation", "mono", "saturation", "scratches", "seed", "vignette", "weave"];

    fn era(spec: &Map, what: &str) -> Result<Option<Map>> {
        era(spec, what, "1967", || {
    json!({"fps": 24.0, "contrast": 1.3, "saturation": 1.35, "dye": 1.0, "halation": 0.35, "grain": {"amount":
                  0.035, "size": 1.3}, "flicker": 0.03, "weave": 1.2, "dust": {"count": 2, "size": 2.5}, "scratches": 1,
                  "hair": 0.08, "vignette": 0.22})
        })
    }

    fn defaults() -> Value {
        json!({"mono": false, "fps": null, "grain": 0.06, "flicker": 0.05, "weave": 1.5, "dust": 3, "scratches": 1,
              "hair": 0.0, "vignette": 0.3, "contrast": 1.0, "saturation": 1.0, "dye": 0.0, "halation": 0.0, "era":
              null, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.flag("mono", "")?;
        c.num_opt("fps", In(1.0, 240.0))?;
        amount(c, "grain", "amount", "size", 1.5)?;
        amount(c, "dust", "count", "size", 3.0)?;
        c.nums(&[("flicker", In(0.0, 1.0)), ("weave", Ge(0.0))])?;
        c.int("scratches", In(0.0, 32.0))?;
        c.nums(&[("hair", In(0.0, 1.0)), ("vignette", In(0.0, 1.0)), ("contrast", In(0.0, 4.0)), ("saturation", In(0.0, 3.0)), ("dye", In(0.0, 2.0)),
                 ("halation", In(0.0, 2.0))])?;
        c.seed()
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        m.insert("frame_rate".into(), clock.fps.into());
        Ok(())
    }
}

impl Plan for Film {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let (k, taken) = self.step(fx, frame);
        let (mut size, mut region) = (cx.size, None);
        if let Some(rect) = fx.rect {
            let feather = fx.feather * cx.px;
            let area = rect_box(cx.size, rect, feather);
            let [x0, y0, x1, y1] = area.map(|v| v as usize);
            let (rows, cols) = rect_ramps(cx.size, rect, feather);
            let ramps = cx.hand(format_args!("film-{}-ramps", fx.index), [&rows[y0..y1], &cols[x0..x1]].concat())?;
            size = [area[2] - area[0], area[3] - area[1]];
            region = Some(post::Region { area, ramps });
        }
        let film = |print, strength| Op::Film(post::Film { entry: fx.index as u32, step: k, print, strength, region: region.clone() });
        if frame != taken && frame == cx.first {
            // the step's print is made on its first frame and kept: a run that starts later makes it here, of that frame
            let (of, before) = cx.reached(fx, taken)?;
            let picture = cx.frame(of).ok_or_else(|| super::missing(format!("{}: frame {of} is not rendered", fx.what())))?;
            let key = format!("film{}", fx.index);
            out.push(Op::Hold(Hold { key: key.clone(), frame }));
            out.push(Op::Recipe(Recipe { files: vec![File::Picture(picture)], steps: vec![Step::Read { file: 0, to: "out".into() }], of: None }));
            out.extend(before);
            out.push(film(Some(self.print(cx, fx, k, size)?), 0.0));
            out.push(Op::Recipe(Recipe { files: Vec::new(), steps: vec![Step::Kept { key, frame, to: "out".into() }], of: None }));
        }
        let print = if frame == taken { Some(self.print(cx, fx, k, size)?) } else { None };
        out.push(film(print, fx.share(cx.t(frame))));
        Ok(true)
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        out.push(self.step(fx, at.frame).1);
        Ok(())
    }

    fn holds(&self) -> bool {
        true
    }

    fn draws_rect(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Grain {
    pub amount: f64,
    pub size: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Dust {
    pub count: f64,
    pub size: f64,
}

/// `{first, second}`, or the first alone.
pub fn amount(c: &mut Table, key: &str, first: &str, second: &str, default: f64) -> Result<()> {
    let v = c.get(key).clone();
    let one = json!({ first: v });
    let m = v.as_object().or(one.as_object()).filter(|m| m.contains_key(first) && chk::extra(m, &[first, second]).is_none());
    let Some(m) = m else {
        let v = if v.is_object() { &v } else { &one };
        anyhow::bail!("{} = {}: expected a number or {{{first}, {second}}}", c.at(key), v.repr());
    };
    let a = num(&m[first], &c.at(&format!("{key} {first}")), Ge(0.0))?;
    let b = num(m.get(second).unwrap_or(&json!(default)), &c.at(&format!("{key} {second}")), Ge(0.001))?;
    c.set(key, json!({ first: a, second: b }));
    Ok(())
}

/// The keys the `era` of an entry fills in, where it names one.
pub fn era(spec: &Map, what: &str, name: &str, keys: impl Fn() -> Value) -> Result<Option<Map>> {
    let given = match spec.get("era") {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    if given.as_str() != Some(name) && given.as_f64() != name.parse().ok() {
        anyhow::bail!("{what}: era {} is none of {name}", given.repr());
    }
    let mut out = chk::over(keys(), &Map::new());
    out.insert("era".into(), name.into());
    Ok(Some(out))
}

impl Film {
    /// Frames of the cut that one of the film's is shown for.
    fn hold(&self) -> f64 {
        self.fps.map_or(1.0, |fps| (self.frame_rate / fps).max(1.0))
    }

    /// The frame of the cut whose print `frame` shows.
    pub fn taken(&self, fx: &Fx, frame: i64) -> i64 {
        self.step(fx, frame).1
    }

    /// The step of the film on `frame`, and the frame it was taken on.
    fn step(&self, fx: &Fx, frame: i64) -> (i64, i64) {
        let r = self.hold();
        let k = (((frame - fx.f0) as f64 / r + 1e-9).floor() as i64).max(0);
        (k, fx.f0 + (k as f64 * r - 1e-9).ceil() as i64)
    }
}

/// The red-orange of the halation round a print's lights, and of one in greys.
const HALATION: [f32; 3] = [1.0, 0.42, 0.28];
const GREY_HALATION: [f32; 3] = [0.8; 3];

/// The planes a print's damage is drawn on, made as they are drawn on.
struct Damage {
    size: [usize; 2],
    light: Option<Plane>,
    dark: Option<Plane>,
}

impl Damage {
    fn on(&mut self, light: bool, ink: f64) -> &mut Plane {
        let [w, h] = self.size;
        let p = if light { &mut self.light } else { &mut self.dark }.get_or_insert_with(|| Plane::new(w, h));
        p.ink = rint(ink) as u8;
        p
    }
}

impl Film {
    fn rng<const N: usize>(&self, fx: &Fx, key: [i64; N]) -> Rng {
        Rng::new([&[self.seed, fx.index as i64][..], &key].concat().as_slice())
    }

    /// How step `k` is printed.
    fn print(&self, cx: &FrameFx, fx: &Fx, k: i64, [w, h]: [u32; 2]) -> Result<post::Print> {
        let px = cx.px;
        let tag = format!("film-{}-{k}", fx.index);
        let (gain, dx, dy) = self.jolt(fx, k);
        let c = 4.0 * self.contrast;
        let marks = self.damage(fx, k, [w, h], px);
        let mask = |p: Option<Plane>, what: &str| -> Result<Option<post::Mask>> {
            let Some((p, area)) = p.and_then(|p| covered(&p).map(|a| (p, a))) else { return Ok(None) };
            Ok(Some(post::Mask { area: area.map(|v| v as u32), part: cx.hand(format_args!("{tag}-{what}"), part(&p, area))? }))
        };
        let grain = if self.grain.amount > 0.0 {
            let grain = (self.grain.size * px).max(1.0);
            let size = [w, h].map(|v| rint(f64::from(v) / grain).max(2.0) as u32);
            let normals = self.rng(fx, [6, k]).standard_normals_f32((size[0] * size[1]) as usize);
            Some(post::Grain { normals: cx.hand(format_args!("{tag}-grain"), normals)?, size, amount: self.grain.amount as f32 })
        } else {
            None
        };
        Ok(post::Print {
            mono: self.mono,
            dye_on: self.dye > 0.0 || self.saturation != 1.0,
            sat: self.saturation as f32,
            dye: [0.45 * self.dye, 0.3 * self.dye, self.dye].map(|v| v as f32),
            curve: (c >= 1e-3).then(|| [(c / 2.0) as f32, (c / 4.0).tanh() as f32]),
            weave: (dx.abs() + dy.abs() > 1e-3).then_some([(dx * px) as f32, (dy * px) as f32]),
            light: mask(marks.light, "light")?,
            dark: mask(marks.dark, "dark")?,
            soft: 0.5 * px,
            gain: gain as f32,
            halation: (self.halation > 0.0).then(|| post::Halation {
                amount: self.halation as f32,
                color: if self.mono { GREY_HALATION } else { HALATION },
                near: (5.0 * px).max(0.5),
                far: (16.0 * px).max(0.5),
            }),
            grain,
            vignette: (self.vignette > 0.0).then_some(self.vignette as f32),
        })
    }

    /// Seconds of film that step `k` begins after.
    fn after(&self, k: i64) -> f64 {
        k as f64 * self.hold() / self.frame_rate
    }

    /// Step `k`'s light and how far it sits off its place, px at 1080.
    fn jolt(&self, fx: &Fx, k: i64) -> (f64, f64, f64) {
        let mut r = self.rng(fx, [3, k]);
        let ph = self.rng(fx, [4]).uniforms(0.0, TAU, 4);
        let (t, w) = (self.after(k), self.weave);
        let dx = w * (0.65 * (TAU * 0.83 * t + ph[0]).sin() + 0.35 * (TAU * 2.1 * t + ph[1]).sin());
        let dy = 0.5 * w * (0.7 * (TAU * 0.61 * t + ph[2]).sin() + 0.3 * (TAU * 1.7 * t + ph[3]).sin());
        let gain = 1.0 + self.flicker * r.uniform(-1.0, 1.0);
        let dx = dx + 0.2 * w * r.normal(0.0, 1.0);
        (gain, dx, dy + 0.1 * w * r.normal(0.0, 1.0))
    }

    /// The dust, scratches and hairs of step `k`.
    fn damage(&self, fx: &Fx, k: i64, size: [u32; 2], px: f64) -> Damage {
        let [w, h] = size.map(f64::from);
        let mut on = Damage { size: size.map(|v| v as usize), light: None, dark: None };
        let at = |x: f64, y: f64| [q16(x), q16(y)];
        let wide = |v: f64| (rint(v) as i64).max(1);
        let mut r = self.rng(fx, [5, k]);
        for _ in 0..if self.dust.count > 0.0 { r.poisson(self.dust.count) } else { 0 } {
            let fibre = r.random() < 0.2;
            let c = [r.random() * w, r.random() * h];
            let radius = self.dust.size * r.uniform(0.3, 1.0);
            let light = r.random() < 0.5;
            let on = on.on(light, 255.0 * r.uniform(0.55, 1.0));
            if !fibre {
                on.circle(at(c[0], c[1]), q16((radius * px).max(0.7)));
                continue;
            }
            let long = self.dust.size * r.uniform(3.0, 8.0) * px / 2.0;
            let turn = r.uniform(0.0, PI);
            let pull = r.uniform(-1.0, 1.0) * 0.5;
            let d = [turn.cos() * long, turn.sin() * long];
            let line = bend([c[0] - d[0], c[1] - d[1]], [c[0] - d[1] * pull, c[1] + d[0] * pull], [c[0] + d[0], c[1] + d[1]], 12);
            on.line(&line.iter().map(|p| at(p[0], p[1])).collect::<Vec<_>>(), wide(0.45 * radius * px));
        }
        for i in 0..self.scratches {
            let mut s = self.rng(fx, [7, i]);
            let life = s.integers(4, 13);
            let past = k + s.integers(0, life);
            let (nth, age) = (past.div_euclid(life), past.rem_euclid(life));
            let mut g = self.rng(fx, [7, i, nth]);
            if g.random() < 0.25 {
                continue;
            }
            let (x, drift) = (g.uniform(0.04, 0.96), g.normal(0.0, 0.0025));
            let ends = if g.random() < 0.6 { [0.0, 1.0] } else { [g.uniform(0.0, 1.0), g.uniform(0.0, 1.0)] };
            let mut j = self.rng(fx, [8, i, nth, age]);
            let x = (x + drift * age as f64 + j.normal(0.0, 0.0008)) * w;
            let width = g.uniform(0.9, 2.2);
            let ink = g.uniform(0.45, 0.95) * j.uniform(0.75, 1.0);
            let bends = g.uniform(0.0, TAU);
            let ys = linspace(ends[0].min(ends[1]) * h, ends[0].max(ends[1]) * h, 32);
            let line: Vec<_> = ys.into_iter().map(|y| at(x + 0.8 * px * (y / h * 9.0 + bends).sin(), y)).collect();
            on.on(true, 255.0 * ink).line(&line, wide(width * px));
        }
        for hair in self.hairs(fx, k) {
            let line: Vec<_> = hair.iter().map(|p| at(p[0] * w + p[2] * h, p[1] * h + p[3] * h)).collect();
            on.on(false, 235.0).line(&line, wide(1.7 * px));
        }
        on
    }

    /// The hairs caught in the gate on step `k`: points [x, y] of the frame's side they hang from, and how far from
    /// there, frame heights.
    fn hairs(&self, fx: &Fx, k: i64) -> Vec<Vec<[f64; 4]>> {
        const N: usize = 24;
        if self.hair <= 0.0 {
            return Vec::new();
        }
        let t = self.after(k);
        let now = t.floor() as i64;
        let hair = |n: i64| {
            let mut r = self.rng(fx, [9, n]);
            if r.random() >= self.hair {
                return None;
            }
            let from = n as f64 + r.random();
            if !(from <= t && t < from + r.uniform(0.4, 1.2)) {
                return None;
            }
            let (side, along, long) = (r.integers(0, 4), r.uniform(0.15, 0.85), r.uniform(0.06, 0.2));
            let turns = interp(&linspace(0.0, 1.0, N), &linspace(0.0, 1.0, 4), &r.normals(0.0, 0.35, 4));
            let shake = self.rng(fx, [10, n, k]).normals(0.0, 0.004, 2);
            // into the frame, and along the side
            let (foot, d) = match side {
                0 => ([along, 0.0], [0.0, 1.0]),
                1 => ([1.0, along], [-1.0, 0.0]),
                2 => ([along, 1.0], [0.0, -1.0]),
                _ => ([0.0, along], [1.0, 0.0]),
            };
            let (mut a, mut p) = (0.0, [0.0; 2]);
            let mut first = None;
            let at = |turn: f64| {
                a += turn;
                let b = a * (3.0 / N as f64);
                let step = [b.cos(), b.sin()].map(|v| v * (long / (N - 1) as f64));
                p = [p[0] + step[0], p[1] + step[1]];
                let f = *first.get_or_insert(step);
                let (x, y) = (p[0] - f[0] - 0.01, p[1] - f[1]);
                [foot[0], foot[1], x * d[0] - y * d[1] + shake[0], x * d[1] + y * d[0] + shake[1]]
            };
            Some(turns.into_iter().map(at).collect())
        };
        ((now - 2).max(0)..=now).filter_map(hair).collect()
    }
}
