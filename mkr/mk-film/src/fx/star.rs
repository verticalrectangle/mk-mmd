//! A star with four rays, the lower one long, their edges split into colours, twinkling and pulsing on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::rng::Rng;
use mkr_post::fx::{Op, star as post};

use super::chk::{Chk, In};
use super::{FrameFx, Fx, Plan, Spec, Mask, Point, f32s};
use super::fields::region;
use super::parts::{Center, Rgb, keyed};

#[derive(Debug, Clone, Deserialize)]
pub struct Star {
    pub center: Center,
    /// The side rays' length, frame heights.
    pub size: Vec<[f64; 2]>,
    pub long: f64,
    pub angle: f64,
    pub width: f64,
    pub core: f64,
    pub glow: f64,
    pub color: Rgb,
    pub fringe: f64,
    pub twinkle: f64,
    pub rate: f64,
    pub gain: f64,
    pub attack: f64,
    pub decay: f64,
    pub seed: i64,
    pub mask: Option<Mask>,
}

impl Spec for Star {
    const KEYS: &'static [&'static str] = &["angle", "attack", "center", "color", "core", "decay", "every", "fringe",
        "gain", "glow", "lane", "long", "mask", "min_db", "objects", "rate", "seed", "size", "times", "twinkle",
        "width"];

    fn defaults() -> Value {
        json!({"center": [0.5, 0.3], "size": 0.12, "long": 2.0, "angle": 0.0, "width": 0.035, "core": 0.06, "glow":
              0.3, "color": "#ffffff", "fringe": 0.8, "twinkle": 0.12, "rate": 0.7, "gain": 0.6, "attack": 0.06,
              "decay": 0.45, "seed": 1, "mask": null, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.center("center")?;
        if c.keys("size")?.iter().any(|k| k[1] <= 0.0) {
            return Err(c.fail("size is the side rays' length in frame heights, above 0"));
        }
        c.nums(&[("long", In(0.1, 10.0)), ("angle", In(-360.0, 360.0)), ("width", In(0.001, 0.5)), ("core", In(0.0, 2.0)), ("glow", In(0.0, 5.0))])?;
        c.colour("color")?;
        c.nums(&[("fringe", In(0.0, 3.0)), ("twinkle", In(0.0, 1.0)), ("rate", In(0.0, 20.0)), ("gain", In(0.0, 8.0)), ("attack", In(0.0, 5.0)),
                 ("decay", In(0.001, 30.0))])?;
        c.seed()?;
        c.mask(false)?;
        c.hits(false)
    }
}

impl Plan for Star {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let strength = fx.level(t).max(0.0);
        if strength <= 0.0 {
            return Ok(true);
        }
        let p = self.pulse(t, cx.on_frames(fx));
        let (shine, rays) = self.twinkled(t);
        let length = keyed(&self.size, t) * (1.0 + SWELL * self.gain * p) * cx.wh()[1];
        let light = shine * (1.0 + self.gain * p);
        let c = cx.at(fx, &self.center, frame)?.0;
        let (width, core, glow) = ((self.width * length).max(1.2 * cx.px), self.core * length, self.glow * length);
        let most = rays.iter().copied().fold(f64::MIN, f64::max);
        let reach = (length * self.long.max(1.0) * most * 1.1).max(HALO_REACH * glow).max(3.0 * core).max(4.0);
        let lo = |c: f64| (c - reach).floor().max(0.0) as u32;
        let hi = |c: f64, n: u32| ((c + reach).ceil() + 1.0).min(f64::from(n)).max(0.0) as u32;
        let mut area = [lo(c[0]), lo(c[1]), hi(c[0], cx.size[0]), hi(c[1], cx.size[1])];
        if area[2] <= area[0] || area[3] <= area[1] {
            area = [0; 4];
        }
        let (sa, ca) = self.angle.to_radians().sin_cos();
        let ray = |k: usize| length * if k == 2 { self.long } else { 1.0 } * rays[k];
        let color = f32s(self.color);
        out.push(Op::Star(post::Star {
            area,
            c: f32s(c),
            d: RAYS.map(|[dx, dy]| f32s([dx * ca + dy * sa, -dx * sa + dy * ca])),
            len: std::array::from_fn(|k| PLANES.map(|[_, lk]| (ray(k) * (1.0 + self.fringe * lk)).max(1.0) as f32)),
            wide: PLANES.map(|[wk, _]| (width * (1.0 + self.fringe * wk)).max(0.5) as f32),
            color,
            hot: color.map(|v| 0.5 + 0.5 * v),
            core: (core > 0.0).then_some((core * core) as f32),
            glow: (glow > 0.0).then(|| f32s([reach * reach, glow * glow, (2.5 * glow) * (2.5 * glow)])),
            light: (light * strength) as f32,
            k: f32s([CORE_HOT, HALO, TAPER, BURN]),
            mask: region(cx, fx, self.mask, frame)?,
        }));
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

const RAYS: [[f64; 2]; 4] = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
/// How much wider and longer each colour's ray is, by the fringe.
const PLANES: [[f64; 2]; 3] = [[1.0, 0.07], [0.0, 0.0], [-0.75, -0.06]];
const CORE_HOT: f64 = 3.0;
const HALO: f64 = 0.22;
const HALO_REACH: f64 = 10.0;
const TAPER: f64 = 0.75;
/// Where light burns out to white.
const BURN: f64 = 0.6;
/// How much larger a pulse at full gain makes it.
const SWELL: f64 = 0.35;

impl Star {
    fn pulse(&self, t: f64, hits: &[f64]) -> f64 {
        hits.iter().fold(0.0, |best: f64, h| {
            if h - self.attack <= t && t < *h {
                let u = (t - h + self.attack) / self.attack.max(1e-6);
                best.max(u * u * (3.0 - 2.0 * u))
            } else if t >= *h {
                best.max((-(t - h) / self.decay).exp())
            } else {
                best
            }
        })
    }

    /// A smooth random number of time -1..1.
    fn noise(&self, k: i64, x: f64) -> f64 {
        let i = x.floor();
        let at = |i: i64| Rng::new([self.seed, k, i]).uniform(-1.0, 1.0);
        let (a, b) = (at(i as i64 + 100_000), at(i as i64 + 100_001));
        a + (b - a) * (0.5 - 0.5 * (std::f64::consts::PI * (x - i)).cos())
    }

    /// Its light and each ray's length, as they twinkle.
    fn twinkled(&self, t: f64) -> (f64, [f64; 4]) {
        let x = self.rate * t;
        let ray = |k: usize| 1.0 + 0.5 * self.twinkle * self.noise(k as i64 + 1, 1.3 * x + 7.0 * k as f64);
        (1.0 + self.twinkle * self.noise(0, x), std::array::from_fn(ray))
    }
}
