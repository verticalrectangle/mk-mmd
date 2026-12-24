//! The picture as rows of small shapes, each in the colour of its cell or one of a few inks.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::rint;
use mkr_post::fx::pixelsort::Mask as Region;
use mkr_post::fx::{Op, shapes as post};

use super::chk::{self, Chk, In, num};
use super::parts::{Rgb, keyed};
use super::{FrameFx, Fx, Mask, Plan, Spec, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Shapes {
    /// Short sides, keyed.
    pub cell: Vec<[f64; 2]>,
    pub layout: String,
    pub shape: Vec<String>,
    pub size: f64,
    pub turn: f64,
    pub spin: f64,
    pub inks: Option<Vec<Rgb>>,
    pub pick: Option<String>,
    pub back: Option<Rgb>,
    pub skip: Option<f64>,
    pub pop: f64,
    pub stagger: f64,
    pub seed: i64,
    pub mask: Option<Mask>,
}

impl Spec for Shapes {
    const KEYS: &'static [&'static str] = &["back", "cell", "every", "inks", "lane", "layout", "mask", "min_db",
        "objects", "pick", "pop", "seed", "shape", "size", "skip", "spin", "stagger", "times", "turn"];

    fn defaults() -> Value {
        json!({"cell": 0.05, "layout": "hex", "shape": ["circle", "triangle", "square"], "size": 0.92, "turn": 0.0,
              "spin": 0.0, "inks": null, "pick": null, "back": "picture", "skip": null, "pop": 0.15, "stagger": 0.1,
              "seed": 1, "min_db": null, "every": 1, "mask": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let what = c.at("cell");
        for k in c.keys("cell")? {
            num(&json!(k[1]), &what, In(0.004, 1.0))?;
        }
        c.one_of("layout", &["hex", "grid"])?;
        let Some(shapes) = chk::names(c.get("shape")).filter(|s| s.iter().all(|s| SHAPES.contains(&s.as_str()))) else {
            return Err(c.fail(format_args!("shape = {}: expected one of {}, or a list of them", c.repr("shape"), SHAPES.join(", "))));
        };
        c.set("shape", shapes);
        c.nums(&[("size", In(0.05, 1.0)), ("turn", In(0.0, 180.0)), ("spin", In(-3600.0, 3600.0))])?;
        if c.is_none("inks") {
            if !c.is_none("pick") {
                return Err(c.fail("pick chooses among `inks`: give the inks"));
            }
        } else {
            c.colours("inks")?;
            if c.is_none("pick") {
                c.set("pick", "nearest");
            }
            c.one_of("pick", &["nearest", "shape", "deal"])?;
        }
        if c.str("back") == "picture" {
            c.set("back", Value::Null);
            if !c.is_none("skip") {
                return Err(c.fail("skip leaves the cells of a flat back's colour empty: give the `back` colour"));
            }
        } else {
            c.colour("back")?;
            if c.is_none("skip") {
                c.set("skip", 0.06);
            }
            c.num("skip", In(0.0, 2.0))?;
        }
        c.nums(&[("pop", In(0.0, 2.0)), ("stagger", In(0.0, 2.0))])?;
        c.seed()?;
        c.hits(false)?;
        c.mask(false)
    }
}

impl Plan for Shapes {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let times = cx.on_frames(fx);
        let now = self.dealt(fx, t, times);
        let age = t - now.since;
        let mut layers = vec![(now.cell, now.step, Some(age))];
        if now.step > 0 && self.pop > 0.0 && age < self.pop + self.stagger {
            layers.push((self.dealt(fx, now.since - 0.5 / cx.fps, times).cell, now.step - 1, None));
        }
        let mut table = Vec::new();
        let layers = layers.into_iter().map(|(cell, step, age)| self.layer(cx.size, cell, step, age, t, &mut table)).collect();
        for c in self.inks.iter().flatten() {
            table.extend(f32s(*c));
            table.push(0.0);
        }
        let count = table.len();
        out.push(Op::Shapes(post::Shapes {
            table: cx.hand(format_args!("shapes-{}-{frame}", fx.index), table)?,
            count,
            layers,
            inks: self.inks.as_ref().map_or(0, |i| i.len() as u32),
            back: self.back.map(f32s),
            skip: self.back.and(self.skip).map(|v| v as f32),
            mask: match self.mask {
                None => None,
                Some(m) => Some(Region { figure: cx.figure(fx, 0, frame)?, inside: m == Mask::Figure }),
            },
            s: [s as f32, (1.0 - s) as f32],
        }));
        Ok(true)
    }


}

const SHAPES: &[&str] = &["circle", "square", "triangle", "diamond"];

/// How far a cell's shape springs past its size as it pops in.
const OVERSHOOT: f64 = 2.16429;

/// A layout: the size of its cells, when it came and how many came before it.
struct Dealt {
    cell: f64,
    since: f64,
    step: i64,
}

impl Shapes {
    fn dealt(&self, fx: &Fx, t: f64, times: &[f64]) -> Dealt {
        if times.is_empty() {
            return Dealt { cell: keyed(&self.cell, t), since: fx.from, step: 0 };
        }
        let past = times.iter().filter(|h| **h <= t + 1e-9);
        let since = past.clone().next_back().copied().unwrap_or(fx.from);
        Dealt { cell: keyed(&self.cell, since), since, step: past.count() as i64 }
    }

    /// A layout's cells, and the cell every row and column of the picture falls in, onto `out`; `age`: seconds since it
    /// came, None: it stands.
    fn layer(&self, [w, h]: [u32; 2], cell: f64, step: i64, age: Option<f64>, t: f64, out: &mut Vec<f32>) -> post::Layer {
        let hex = self.layout == "hex";
        let dx = (cell * f64::from(w.min(h))).max(2.0);
        let dy = if hex { dx * 3f64.sqrt() / 2.0 } else { dx };
        let last = [w, h].map(|v| f64::from(v - 1));
        let [cx, cy] = last.map(|v| v / 2.0);
        let rows = (-cy / dy).floor() as i64 - 1..=((last[1] - cy) / dy).ceil() as i64 + 1;
        let cols = (-cx / dx).floor() as i64 - 2..=((last[0] - cx) / dx).ceil() as i64 + 2;
        let (r0, q0, columns) = (*rows.start(), *cols.start(), cols.clone().count());
        let off = |r: i64| if hex && r & 1 == 1 { dx / 2.0 } else { 0.0 };
        let half = 0.5 * dx.min(dy);
        let inks = self.inks.as_ref().map_or(0, Vec::len);
        let (n, turn) = (self.shape.len(), self.turn);
        let grows = age.filter(|_| self.pop > 0.0);
        let from = out.len();
        out.reserve(8 * columns * rows.clone().count() + 4 * h as usize + 4 * w as usize);
        for (r, q) in rows.flat_map(|r| cols.clone().map(move |q| (r, q))) {
            let d = deal(q, r, step, self.seed);
            let which = ((d[0] * n as f64) as usize).min(n - 1);
            let a = ((d[1] * 2.0 - 1.0) * turn + self.spin * t).to_radians() as f32;
            let since = grows.map(|age| age - d[2] * self.stagger);
            let grown = since.map_or(1.0, |s| {
                let u = (s / self.pop).clamp(0.0, 1.0) - 1.0;
                1.0 + (OVERSHOOT + 1.0) * u.powi(3) + OVERSHOOT * u.powi(2)
            });
            let ink = match self.pick.as_deref().filter(|_| inks > 0) {
                None => OWN,
                Some("nearest") => NEAREST,
                Some("shape") => (which % inks) as f32,
                Some(_) => ((d[3] * inks as f64) as usize).min(inks - 1) as f32,
            };
            out.extend([
                rint(cx + q as f64 * dx + off(r)).clamp(0.0, last[0]) as f32, rint(cy + r as f64 * dy).clamp(0.0, last[1]) as f32,
                kind(&self.shape[which]), ink, a.cos(), a.sin(), (half * self.size * grown).min(half) as f32,
                f32::from(u8::from(since.is_none_or(|s| s > 0.0))),
            ]);
        }
        let cells = ((out.len() - from) / 8) as u32;
        for y in (0..h).map(f64::from) {
            let r = rint((y - cy) / dy);
            let row = r as i64;
            let shifted = f32::from(u8::from(off(row) != 0.0));
            out.extend([((row - r0) * columns as i64) as f32, (y - cy - r * dy) as f32, shifted, 0.0]);
        }
        for shift in [0.0, if hex { dx / 2.0 } else { 0.0 }] {
            for x in (0..w).map(f64::from) {
                let q = rint((x - cx - shift) / dx);
                out.extend([(q as i64 - q0) as f32, (x - cx - shift - q * dx) as f32]);
            }
        }
        post::Layer { cells, columns: columns as u32, blur: rint(0.8 * dx.min(dy)).max(1.0) as u32 }
    }
}

/// A cell's ink: the nearest to its colour, or its own colour.
const NEAREST: f32 = -1.0;
const OWN: f32 = -2.0;

/// A shape as mkr-post numbers it.
fn kind(name: &str) -> f32 {
    match name {
        "circle" => 0.0,
        "square" => 1.0,
        "diamond" => 2.0,
        _ => 3.0,
    }
}

/// Four chances, 0..1, of the cell in column `q` and row `r` at a deal.
fn deal(q: i64, r: i64, step: i64, seed: i64) -> [f64; 4] {
    const ODD: u64 = 11400714819323198485;
    let base = (q as u64).wrapping_mul(ODD) ^ (r as u64).wrapping_mul(14029467366897019727)
        ^ (step as u64).wrapping_mul(1609587929392839161).wrapping_add((seed as u64).wrapping_mul(2870177450012600261));
    std::array::from_fn(|i| {
        let z = base.wrapping_add((i as u64 + 1).wrapping_mul(ODD));
        let z = (z ^ z >> 30).wrapping_mul(13787848793156543929);
        let z = (z ^ z >> 27).wrapping_mul(10723151780598845931);
        ((z ^ z >> 31) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    })
}
