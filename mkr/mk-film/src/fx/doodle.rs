//! Marks drawn over the picture with a boiling pen: stars, hearts, arrows, a cat's ears.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::rint;
use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mkr_post::fx::{Op, doodle as post};

use super::chk::{self, Any, Chk, Ge, In, num};
use super::lettering::q16;
use super::strokes::{self, SHAPES};
use super::{Center, FrameFx, Fx, Plan, Point, Rgb, Spec, f32s};

#[derive(Debug, Clone, Deserialize)]
pub struct Doodle {
    pub marks: Vec<Mark>,
    pub fps: f64,
    pub width: f64,
    pub outline: f64,
    pub wobble: f64,
    pub seed: i64,
}

impl Spec for Doodle {
    const KEYS: &'static [&'static str] = &["fps", "marks", "outline", "seed", "width", "wobble"];

    fn defaults() -> Value {
        json!({"fps": 8.0, "width": 9.0, "outline": 5.0, "wobble": 1.5, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let list = c.get("marks").as_array().filter(|a| !a.is_empty() && a.iter().all(Value::is_object));
        let Some(list) = list.cloned() else {
            return Err(c.fail("`marks` is required: a list of {shape, at, size, color, angle, t}"));
        };
        let (from, to) = (c.get("from").clone(), c.get("to").as_f64().unwrap_or(0.0));
        let from_t = from.as_f64().unwrap_or(0.0);
        let mark = |(j, m): (usize, &Value)| {
            let (Value::Object(m), w) = (m, format!("{} mark {j}", c.what)) else { unreachable!("checked above") };
            if let Some(e) = chk::extra(m, MARK) {
                anyhow::bail!("{w}: unknown keys {e} (known: {})", pyjson::sorted(MARK));
            }
            let shape = m.get("shape").unwrap_or(&Value::Null);
            shaped(shape, &w)?;
            let Some(at) = m.get("at") else {
                anyhow::bail!("{w}: `at` is required: [x, y] of the frame or {{point = \"<expression>\"}}");
            };
            let at = chk::center(at, &format!("{w} at"))?;
            let get = |k: &str, d: Value| m.get(k).cloned().unwrap_or(d);
            let color = chk::colour(&get("color", json!("love")), c.pal, &format!("{w} color"))?;
            let angle = num(&get("angle", json!(0.0)), &format!("{w} angle"), Any)?;
            let t = num(&get("t", from.clone()), &format!("{w} t"), Any)?;
            let mut n = json!({"shape": shape, "at": at, "color": color, "angle": angle, "t": t});
            if let Some(s) = m.get("size_m") {
                if m.contains_key("size") {
                    anyhow::bail!("{w}: give `size` (frame heights) or `size_m` (metres), not both");
                }
                if at["mode"] != "point" {
                    anyhow::bail!("{w}: `size_m` measures at a scene point's depth: give at = {{point = ...}}");
                }
                n["size_m"] = num(s, &format!("{w} size_m"), Ge(1e-6))?.into();
            } else {
                n["size"] = num(&get("size", json!(0.08)), &format!("{w} size"), Ge(1e-4))?.into();
            }
            if !(from_t <= t && t < to) {
                anyhow::bail!("{w}: t = {} is outside the span ({} .. {})", pyjson::g(t), pyjson::g(from_t), pyjson::g(to));
            }
            Ok(n)
        };
        let marks = list.iter().enumerate().map(mark).collect::<Result<Vec<_>>>()?;
        c.set("marks", marks);
        c.nums(&[("fps", In(0.5, 60.0)), ("width", Ge(0.0)), ("outline", Ge(0.0)), ("wobble", Ge(0.0))])?;
        if c.get("width").as_f64() == Some(0.0) {
            return Err(c.fail("width = 0: the pen draws nothing"));
        }
        c.seed()
    }
}

impl Plan for Doodle {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let (t, [w, h]) = (cx.t(frame), cx.wh());
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let step = (((t - fx.from) * self.fps + 1e-9).floor() as i64).max(0);
        let mut marks = Vec::new();
        let mut points = 0;
        for (j, m) in self.marks.iter().enumerate() {
            let of_scene = m.at.expr().is_some();
            points += usize::from(of_scene);
            if t <= m.t {
                continue;
            }
            let (centre, per_metre) = match &m.at {
                Center::Frame { at } => (cx.place(*at), 1.0),
                Center::Point { .. } => cx.point(fx, points - 1, frame)?,
            };
            let size = m.size.unwrap_or(m.size_m.unwrap_or(0.0) * per_metre) * h;
            let mut rng = Rng::new([self.seed, fx.index as i64, j as i64, step]);
            let (strokes, k) = strokes::drawn(&m.shape, centre, size, m.angle, t - m.t, &mut rng, self.wobble * cx.px);
            let k = k.min(1.0);
            let (width, outline) = ((self.width * cx.px * k).max(1.0), self.outline * cx.px * k);
            let Some(area) = around(&strokes, width / 2.0 + outline + 3.0, [w, h]) else { continue };
            let [x0, y0, x1, y1] = area;
            let new = || Plane::new((x1 - x0) as usize, (y1 - y0) as usize);
            let (mut rim, mut ink) = (new(), new());
            for p in &strokes {
                let p: Vec<_> = p.iter().map(|p| [q16(p[0] - x0 as f64), q16(p[1] - y0 as f64)]).collect();
                if outline > 0.0 {
                    rim.line(&p, (rint(width + 2.0 * outline) as i64).max(1));
                }
                ink.line(&p, (rint(width) as i64).max(1));
            }
            let masks = rim.data.iter().zip(&ink.data).flat_map(|(a, b)| [*a, *b]).map(|v| f32::from(v) / 255.0).collect();
            marks.push(post::Mark {
                area: area.map(|v| v as u32),
                masks: cx.hand(format_args!("doodle-{}-{j}-{frame}", fx.index), masks)?,
                color: f32s(m.color),
            });
        }
        out.push(Op::Doodle(post::Doodle { marks, strength: s }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.marks.iter().enumerate().filter_map(|(j, m)| Point::of(&format!("m{j}"), &m.at)));
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Mark {
    pub shape: String,
    pub at: Center,
    pub color: Rgb,
    pub angle: f64,
    pub t: f64,
    /// Frame heights.
    pub size: Option<f64>,
    /// Metres at its scene point's depth.
    pub size_m: Option<f64>,
}

const MARK: &[&str] = &["shape", "at", "size", "size_m", "color", "angle", "t"];
/// Whether `v` names a shape the pen draws.
pub fn shaped(v: &Value, what: &str) -> Result<()> {
    if v.as_str().is_some_and(|s| SHAPES.contains(&s)) {
        return Ok(());
    }
    anyhow::bail!("{what}: shape {} is none of {}", v.repr(), SHAPES.join(", "))
}

/// The box of the frame that strokes and `pad` px round them lie in: [x0, y0, x1, y1].
pub fn around(strokes: &[strokes::Stroke], pad: f64, wh: [f64; 2]) -> Option<[i64; 4]> {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in strokes.iter().flatten() {
        for i in 0..2 {
            (lo[i], hi[i]) = (lo[i].min(p[i]), hi[i].max(p[i]));
        }
    }
    let first = |i: usize| (lo[i] - pad).floor().max(0.0) as i64;
    let last = |i: usize| ((hi[i] + pad).ceil() + 1.0).min(wh[i]) as i64;
    let area = [first(0), first(1), last(0), last(1)];
    (area[2] > area[0] && area[3] > area[1]).then_some(area)
}
