//! A kaleidoscope: a wedge of the picture mirrored round a point, turning on the hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, kaleido as post};

use super::chk::{self, Any, Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Point, f32s};
use super::masked::{self, Masked};
use super::parts::{Center, keyed};
use super::remap::{ATTACK, lods, steps};
use super::zoom::punch;

#[derive(Debug, Clone, Deserialize)]
pub struct Kaleido {
    pub segments: u32,
    pub mirror: bool,
    pub center: Center,
    pub source: Source,
    pub turn: f64,
    pub spin: f64,
    pub step: f64,
    pub glide: f64,
    pub zoom: Vec<[f64; 2]>,
    pub pulse: f64,
    pub decay: f64,
    #[serde(flatten)]
    pub masked: Masked,
}

impl Spec for Kaleido {
    const KEYS: &'static [&'static str] = &["back", "center", "decay", "edge", "every", "glide", "lane", "mask",
        "min_db", "mirror", "objects", "pulse", "segments", "shadow", "source", "spin", "step", "times", "turn",
        "zoom"];

    fn defaults() -> Value {
        json!({"mask": null, "edge": null, "shadow": null, "back": null, "min_db": null, "every": 1, "segments": 6,
              "mirror": true, "center": [0.5, 0.5], "source": null, "turn": 8.0, "spin": 0.0, "step": 30.0, "glide":
              0.3, "zoom": 1.0, "pulse": 0.0, "decay": 0.25})
    }

    fn check(c: &mut Chk) -> Result<()> {
        masked::check(c)?;
        c.hits(false)?;
        c.center("center")?;
        let n = c.int("segments", In(2.0, 64.0))?;
        if c.flag("mirror", "")? && n % 2 != 0 {
            return Err(c.fail(format_args!("segments = {n}: a mirrored kaleidoscope's wedges alternate, so it has an even number of \
                                            them (or mirror = false: plain rotational copies)")));
        }
        let none = chk::Map::new();
        let src = c.get("source").clone();
        let ok = if src.is_null() { Some(&none) } else { src.as_object() };
        let Some(m) = ok.filter(|m| chk::extra(m, &["center", "angle", "radius"]).is_none()) else {
            return Err(c.fail(format_args!("source = {}: expected {{center, angle, radius}} (center [x, y] frame fractions, angle \
                                            degrees, radius short sides)", src.repr())));
        };
        let mut s = c.sub("source", json!({"center": null, "angle": 90.0, "radius": null}), m);
        if !s.is_none("center") {
            s.pair("center")?;
        }
        s.num("angle", Any)?;
        s.num_opt("radius", Ge(1e-3))?;
        c.set("source", s.out);
        c.nums(&[("turn", Any), ("spin", Any), ("step", Any), ("glide", Ge(0.0))])?;
        let zoom = c.get("zoom").repr();
        if c.keys("zoom")?.iter().any(|k| k[1] <= 0.0) {
            anyhow::bail!("{}: {zoom}: expected positive numbers (times as large)", c.at("zoom"));
        }
        c.nums(&[("pulse", In(-0.9, 4.0)), ("decay", Ge(1e-3))])
    }
}

impl Plan for Kaleido {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let times = cx.times(fx);
        let c = cx.at(fx, &self.center, frame)?.0;
        let sc = self.source.center.map_or(c, |p| cx.place(p));
        let mut zoom = keyed(&self.zoom, t);
        if self.pulse != 0.0 && !times.is_empty() {
            zoom *= 1.0 + self.pulse * punch(t, times, ATTACK, self.decay);
        }
        let turn = self.turn * (t - fx.from) + self.step * steps(times, t, self.glide);
        let spin = self.spin * (t - fx.from);
        let n = f64::from(self.segments);
        let a = 2.0 * std::f64::consts::PI / n;
        let axis = self.source.angle;
        let off = |d: f64| ((axis + d).to_radians() - a / 2.0) as f32;
        let [w, h] = cx.size;
        let mut op = post::Kaleido {
            mirror: self.mirror,
            c: f32s(c),
            s: f32s(sc),
            off1: off(spin),
            off2: off(turn),
            a: a as f32,
            a2: (2.0 * a) as f32,
            inv_zoom: (1.0 / zoom) as f32,
            radius: self.source.radius.map(|r| (r * f64::from(w.min(h))) as f32),
            lods: lods(1.0 / zoom).into_iter().map(|(j, w)| (j, w as f32)).collect(),
            half: [0; 2],
            kx: 0.0,
            ky: 0.0,
            half_a: 0.0,
            pi2: 0.0,
            off2p: 0.0,
            off2m: 0.0,
            mix: (s < 1.0).then_some(s),
            mask: self.masked.at(cx, fx, frame)?,
        };
        if self.mirror {
            op.half = [w.div_ceil(2), h.div_ceil(2)];
            op.kx = (f64::from(w) / f64::from(op.half[0])) as f32;
            op.ky = (f64::from(h) / f64::from(op.half[1])) as f32;
        } else {
            let wedge = 360.0 / n;
            op.half_a = (a / 2.0) as f32;
            op.pi2 = std::f64::consts::FRAC_PI_2 as f32;
            (op.off2p, op.off2m) = (off(turn + wedge), off(turn - wedge));
        }
        out.push(Op::Kaleido(op));
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

/// The wedge of the picture that is copied: where it opens from, which way, how far out it reaches (short sides).
#[derive(Debug, Clone, Deserialize)]
pub struct Source {
    pub center: Option<[f64; 2]>,
    pub angle: f64,
    pub radius: Option<f64>,
}
