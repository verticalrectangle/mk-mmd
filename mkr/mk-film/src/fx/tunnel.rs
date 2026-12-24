//! A Droste tunnel: the picture within the picture, falling inward.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mk_base::tween;
use mkr_post::fx::{Op, tunnel as post};

use super::chk::{self, Chk, Ge, In, num};
use super::{FrameFx, Fx, Plan, Spec, Mask, Point, f32s};
use super::masked::{self, Masked};
use super::parts::{Center, Rgb, pick};
use super::remap::{lods, steps};

#[derive(Debug, Clone, Deserialize)]
pub struct Tunnel {
    pub scale: f64,
    pub twist: f64,
    pub depth: i64,
    pub center: Center,
    pub speed: f64,
    pub step: f64,
    pub glide: f64,
    pub frame: Option<Line>,
    #[serde(flatten)]
    pub masked: Masked,
}

impl Spec for Tunnel {
    const KEYS: &'static [&'static str] = &["back", "center", "depth", "edge", "every", "frame", "glide", "lane",
        "mask", "min_db", "objects", "scale", "shadow", "speed", "step", "times", "twist"];

    fn defaults() -> Value {
        json!({"mask": null, "edge": null, "shadow": null, "back": null, "min_db": null, "every": 1, "scale": 0.5,
              "twist": 0.0, "depth": 10, "center": [0.5, 0.5], "speed": 0.5, "step": 1.0, "glide": 0.35, "frame":
              null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        masked::check(c)?;
        c.hits(false)?;
        c.center("center")?;
        c.nums(&[("scale", In(0.05, 0.95)), ("twist", In(-180.0, 180.0))])?;
        c.int("depth", In(1.0, 40.0))?;
        c.nums(&[("speed", In(-30.0, 30.0)), ("step", In(-8.0, 8.0)), ("glide", Ge(0.0))])?;
        let f = c.get("frame");
        if f.is_null() {
            return Ok(());
        }
        let Some(m) = f.as_object().filter(|m| m.contains_key("color") && chk::extra(m, &["color", "width"]).is_none()) else {
            return Err(c.fail(format_args!("frame = {}: expected {{color, width}} (a colour or a list of them, level by level; width px \
                                            at 1080)", f.repr())));
        };
        let v = json!({"color": chk::colours(&m["color"], c.pal, &c.at("frame color"))?,
                       "width": num(m.get("width").unwrap_or(&json!(6.0)), &c.at("frame width"), Ge(0.0))?});
        c.set("frame", v);
        Ok(())
    }
}

impl Plan for Tunnel {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let phase = self.speed * (t - fx.from) + self.step * steps(cx.times(fx), t, self.glide);
        let c = cx.at(fx, &self.center, frame)?.0;
        let mask = self.masked.at(cx, fx, frame)?;
        let nest = self.masked.mask != Some(Mask::Figure);
        let line = self.frame.as_ref().map(|f| (f, f.width * cx.px)).filter(|(_, w)| *w > 0.0);
        let [w, h] = cx.size;
        let mut seen = self.levels(cx.wh(), c, phase);
        if !nest {
            let f = phase - phase.floor();
            seen.retain_mut(|l| {
                if l.k == 0 {
                    l.alpha *= 1.0 - f;
                }
                l.k >= 0 && l.alpha > 0.0
            });
            seen.reverse();
        }
        let mut levels = Vec::with_capacity(seen.len());
        for l in seen {
            let a = l.map(c);
            let first = nest && levels.is_empty();
            let Some([x0, y0, x1, y1]) = (if first { Some([0, 0, w, h]) } else { l.area(cx.size, c) }) else { continue };
            let (x, y) = (f64::from(x0), f64::from(y0));
            let from = |r: [f64; 3]| [r[0], r[1], (r[0] * x + r[1] * y) + r[2]];
            let ab = [from(a[0]), from(a[1])];
            levels.push(post::Level {
                bx: [x0, y0, x1, y1],
                lods: lods(1.0 / l.m).into_iter().map(|(j, w)| (j, w as f32, six(ab, 0.5f64.powi(j as i32)))).collect(),
                a: six(a, 1.0),
                m: l.m as f32,
                alpha: l.alpha as f32,
                colour: line.map(|(f, _)| {
                    let [r, g, b] = f32s(*pick(&f.color, l.k + phase.floor() as i64));
                    [r, g, b, 1.0]
                }),
            });
        }
        out.push(Op::Tunnel(post::Tunnel {
            nest,
            levels,
            width: line.map_or(0.0, |l| l.1 as f32),
            wr: (f64::from(w) - 0.5) as f32,
            hr: (f64::from(h) - 0.5) as f32,
            mix: (s < 1.0).then_some(s),
            mask,
        }));
        Ok(true)
    }
    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

/// The line round each level, its colours level by level.
#[derive(Debug, Clone, Deserialize)]
pub struct Line {
    pub color: Vec<Rgb>,
    pub width: f64,
}

/// One picture within the next: how large, how far turned, how opaque.
struct Level {
    k: i64,
    m: f64,
    theta: f64,
    alpha: f64,
}

fn six(a: [[f64; 3]; 2], k: f64) -> [f32; 6] {
    std::array::from_fn(|i| (a[i / 3][i % 3] * k) as f32)
}

impl Level {
    /// The map from the frame to the level's own picture.
    fn map(&self, [cx, cy]: [f64; 2]) -> [[f64; 3]; 2] {
        let (c, s) = (self.theta.cos() / self.m, self.theta.sin() / self.m);
        [[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy]]
    }

    /// The box of the frame it covers.
    fn area(&self, [w, h]: [u32; 2], [cx, cy]: [f64; 2]) -> Option<[u32; 4]> {
        let (s, c) = self.theta.sin_cos();
        let (r, b) = (f64::from(w) - 0.5, f64::from(h) - 0.5);
        let mut lim = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for (qx, qy) in [(-0.5, -0.5), (r, -0.5), (r, b), (-0.5, b)] {
            let (dx, dy) = ((qx - cx) * self.m, (qy - cy) * self.m);
            let (x, y) = (cx + c * dx + s * dy, cy - s * dx + c * dy);
            lim = [lim[0].min(x), lim[1].min(y), lim[2].max(x), lim[3].max(y)];
        }
        let lo = |v: f64| v.floor().max(0.0) as u32;
        let hi = |v: f64, n: u32| (v.ceil() + 1.0).clamp(0.0, f64::from(n)) as u32;
        let b = [lo(lim[0]), lo(lim[1]), hi(lim[2], w), hi(lim[3], h)];
        (b[2] > b[0] && b[3] > b[1]).then_some(b)
    }
}

impl Tunnel {
    /// The levels on the frame, the outermost first: from the one that covers the frame to the last with a pixel left.
    fn levels(&self, [w, h]: [f64; 2], [cx, cy]: [f64; 2], phase: f64) -> Vec<Level> {
        let f = phase - phase.floor();
        let twist = self.twist.to_radians();
        let at = |k: i64| {
            let d = k as f64 - f;
            (tween::pow(self.scale, d), d * twist)
        };
        let covers = |(m, theta): (f64, f64)| {
            let (s, c) = theta.sin_cos();
            [(0.0, 0.0), (w - 1.0, 0.0), (w - 1.0, h - 1.0), (0.0, h - 1.0)].iter().all(|(px, py)| {
                let (dx, dy) = (px - cx, py - cy);
                let (x, y) = (cx + (c * dx - s * dy) / m, cy + (s * dx + c * dy) / m);
                (-0.5..=w - 0.5).contains(&x) && (-0.5..=h - 0.5).contains(&y)
            })
        };
        let mut k0 = 0;
        while !covers(at(k0)) && k0 > -8 {
            k0 -= 1;
        }
        let mut out = Vec::new();
        for k in k0..self.depth + 2 {
            let (m, theta) = at(k);
            let alpha = if k <= self.depth { 1.0 } else { f };
            if m * w.min(h) < 1.0 || alpha <= 0.0 {
                break;
            }
            out.push(Level { k, m, theta, alpha });
        }
        out
    }
}
