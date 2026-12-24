//! Short texts set in the picture, each with a leader to the point it names, typed out in turn.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mk_base::stickers::aa::Plane;
use mk_base::text::outline::Font;
use mkr_post::fx::Op;
use mkr_post::fx::inks::Inks;

use super::chk::{self, Any, Chk, In, Map, Table, num};
use super::lettering::{self, Cover, q16, shares};
use super::run::{Film, Setup, round};
use super::{Center, FrameFx, Fx, Plan, Point, Rgb, Spec};

#[derive(Debug, Clone, Deserialize)]
pub struct Label {
    pub labels: Vec<Text>,
    pub font: Option<String>,
    pub leader: Option<Leader>,
    pub tracking: f64,
    #[serde(rename = "box")]
    pub plate: Option<Plate>,
    #[serde(rename = "type")]
    pub typed: f64,
    pub draw: f64,
}

impl Spec for Label {
    const KEYS: &'static [&'static str] = &["box", "color", "draw", "font", "labels", "leader", "size", "tracking",
        "type"];

    fn defaults() -> Value {
        json!({"font": null, "size": 0.02, "color": "text", "leader": true, "tracking": 1.0, "box": false, "type":
              0.25, "draw": 0.2})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.nums(&[("size", In(0.004, 0.5)), ("tracking", In(-10.0, 60.0)), ("type", In(0.0, 10.0)), ("draw", In(0.0, 10.0))])?;
        c.colour("color")?;
        if !c.is_none("font") && !c.get("font").is_string() {
            return Err(c.fail(format_args!("font = {}: a font slug of the asset registry or a font file", c.repr("font"))));
        }
        let color = c.get("color").clone();
        for (k, base) in [("leader", json!({"color": null, "dot": 2.2, "gap": 6.0, "end": 3.5})), ("box", json!({"color": "base", "pad": 5.0, "alpha": 0.85}))] {
            let v = match part(c.get(k), base, &c.at(k))? {
                None => Value::Null,
                Some(m) => {
                    let mut t = Table { out: m, pal: c.pal, what: c.at(k) };
                    if t.is_none("color") { t.set("color", color.clone()) } else { t.colour("color")? }
                    for k in ["dot", "gap", "end", "pad", "alpha"].into_iter().filter(|k| t.out.contains_key(*k)).collect::<Vec<_>>() {
                        t.num(k, In(0.0, 400.0))?;
                    }
                    t.out.into()
                }
            };
            c.set(k, v);
        }
        let Some(list) = c.spec.get("labels").and_then(Value::as_array).filter(|a| !a.is_empty()) else {
            return Err(c.fail("`labels` is required: a list of {text, at, place or offset, t, align}"));
        };
        let labels = list.iter().enumerate().map(|(j, v)| text(c, v, &c.at(&format!("labels[{j}]")))).collect::<Result<Vec<_>>>()?;
        c.set("labels", labels);
        Ok(())
    }
}

impl Plan for Label {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let Film::Any(font) = cx.film(fx) else { return Ok(false) };
        let Some(font) = font.downcast_ref::<Arc<Font>>() else { return Ok(false) };
        let t = cx.t(frame);
        let mut covers = Vec::new();
        let mut points = 0;
        for l in &self.labels {
            points += usize::from(l.at.expr().is_some());
            let shown = l.shown(t, self.typed);
            if shown == 0 {
                continue;
            }
            let p = match &l.at {
                Center::Frame { at } => cx.place(*at),
                Center::Point { .. } => cx.point(fx, points - 1, frame)?.0,
            };
            self.lay(cx, font, l, shown, p, t, &mut covers);
        }
        out.push(Op::Inks(Inks { inks: lettering::inks(cx, format_args!("label-{}-{frame}", fx.index), covers)?, strength: fx.share(t) }));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        Ok(Film::Any(Box::new(cx.reads.font(self.font.as_deref())?)))
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(self.labels.iter().enumerate().filter_map(|(j, l)| Point::of(&format!("l{j}"), &l.at)));
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Text {
    pub text: String,
    pub at: Center,
    pub place: Option<[f64; 2]>,
    pub offset: [f64; 2],
    pub t: f64,
    pub align: Option<String>,
    pub color: Rgb,
    pub size: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Leader {
    pub color: Rgb,
    pub dot: f64,
    pub gap: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Plate {
    pub color: Rgb,
    pub pad: f64,
    pub alpha: f64,
}

/// A table of `name`'s own over its `base`: true: the base, false: none.
pub fn part(v: &Value, base: Value, what: &str) -> Result<Option<Map>> {
    let none = Map::new();
    let known: Vec<&str> = base.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    match v {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some(chk::over(base, &none))),
        Value::Object(m) if chk::extra(m, &known).is_none() => Ok(Some(chk::over(base.clone(), m))),
        v => anyhow::bail!("{what} = {}: true, false or {{{}}}", v.repr(), known.join(", ")),
    }
}

fn text(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    const KNOWN: &[&str] = &["text", "at", "place", "offset", "t", "align", "color", "size"];
    let Some(m) = v.as_object() else {
        anyhow::bail!("{what} = {}: a table {{text, at, place or offset, t, align, color, size}}", v.repr());
    };
    if let Some(e) = chk::extra(m, KNOWN) {
        anyhow::bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(KNOWN));
    }
    let line = m.get("text").and_then(Value::as_str).filter(|t| !t.trim().is_empty() && t.chars().count() <= 40 && !t.contains('\n'));
    let Some(line) = line else { anyhow::bail!("{what}: text is a short line of the entry's own (at most 40 characters)") };
    let Some(at) = m.get("at") else {
        anyhow::bail!("{what}: `at` is required: the point the leader runs to, [x, y] of the frame or {{point = \"<expression>\"}}");
    };
    let at = chk::center(at, &format!("{what} at"))?;
    if m.contains_key("place") && m.contains_key("offset") {
        anyhow::bail!("{what}: give `place` ([x, y] of the frame) or `offset` (frame heights from its point)");
    }
    let place = m.get("place").map(|p| chk::pair(p, &format!("{what} place"))).transpose()?;
    let offset = chk::pair(m.get("offset").unwrap_or(&json!([0.07, -0.06])), &format!("{what} offset"))?;
    let of = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
    let (from, to) = (of("from"), of("to"));
    let t = num(m.get("t").unwrap_or(&json!(from)), &format!("{what} t"), Any)?;
    if !(from <= t && t < to) {
        anyhow::bail!("{what}: t = {} is outside the entry's span ({} .. {})", pyjson::g(t), pyjson::g(from), pyjson::g(to));
    }
    let align = m.get("align").unwrap_or(&Value::Null);
    if !align.is_null() && !matches!(align.as_str(), Some("left" | "right")) {
        anyhow::bail!("{what}: align {} is none of left, right (default: away from its point)", align.repr());
    }
    let color = m.get("color").map_or(Ok(c.get("color").clone()), |v| chk::colour(v, c.pal, &format!("{what} color")).map(|c| json!(c)))?;
    let size = m.get("size").map_or(Ok(of("size")), |v| num(v, &format!("{what} size"), In(0.004, 0.5)))?;
    Ok(json!({"text": line, "at": at, "place": place, "offset": offset, "t": t, "align": align, "color": color, "size": size}))
}

/// The nearest a text comes to the frame's sides, frame heights.
const MARGIN: f64 = 0.025;

impl Text {
    /// How many of its letters are typed at `t`.
    fn shown(&self, t: f64, typed: f64) -> usize {
        let n = self.text.chars().count();
        if t < self.t {
            return 0;
        }
        if typed <= 0.0 { n } else { n.min(((t - self.t) / typed * n as f64 + 1e-9).floor() as usize + 1) }
    }

    /// How much of its leader is drawn at `t`.
    fn led(&self, t: f64, typed: f64, draw: f64) -> f64 {
        let u = t - self.t - typed;
        if u < 0.0 {
            return 0.0;
        }
        if draw <= 0.0 { 1.0 } else { (u / draw).min(1.0) }
    }
}

impl Label {
    /// The first `shown` letters of `l`, its plate under them and the leader to `p`, onto `out`.
    #[allow(clippy::too_many_arguments)]
    fn lay(&self, cx: &FrameFx, font: &Arc<Font>, l: &Text, shown: usize, p: [f64; 2], t: f64, out: &mut Vec<Cover>) {
        let [w, h] = cx.wh();
        let to = l.place.map_or([p[0] + l.offset[0] * h, p[1] + l.offset[1] * h], |at| cx.place(at));
        let left = l.align.as_deref().map_or(to[0] >= p[0], |a| a == "left");
        let cap = l.size * h;
        let (em, tracking) = (lettering::em_of(font, cap), self.tracking * cx.px);
        let whole = lettering::set(font, &l.text, em, tracking);
        let width = whole.length;
        let n = l.text.char_indices().nth(shown).map_or(l.text.len(), |(i, _)| i);
        let typed = if n == l.text.len() { whole } else { lettering::set(font, &l.text[..n], em, tracking) };
        let edge = MARGIN * h;
        let x = (if left { to[0] } else { to[0] - width }).max(edge).min(w - edge - width);
        let q = [if left { x } else { x + width }, to[1].max(edge + cap).min(h - edge)];
        if let Some(b) = &self.plate {
            let pad = b.pad * cx.px;
            let [x0, y0, x1, y1] = [x - pad, q[1] - cap - pad, x + width + pad, q[1] + pad + 0.25 * cap].map(round);
            if x1 > x0 && y1 > y0 {
                let size = [(x1 - x0) as usize, (y1 - y0) as usize];
                out.push(Cover { size, px: vec![1.0; size[0] * size[1]], at: [x0, y0], color: b.color, alpha: b.alpha });
            }
        }
        out.push(Cover {
            size: typed.size,
            px: typed.fill,
            at: [round(x - typed.pen[0] as f64), round(q[1] - typed.pen[1] as f64)],
            color: l.color,
            alpha: 1.0,
        });
        if let Some(ld) = &self.leader {
            let from = [if left { q[0] - 0.6 * cap } else { q[0] + 0.6 * cap }, q[1] - 0.45 * cap];
            out.extend(ld.dots(from, p, l.led(t, self.typed, self.draw), cx.px));
        }
    }
}

impl Leader {
    /// Its dots from `a` to `b`, `u` of the way drawn, the last a larger one.
    fn dots(&self, a: [f64; 2], b: [f64; 2], u: f64, px: f64) -> Option<Cover> {
        if u <= 0.0 {
            return None;
        }
        let d = [b[0] - a[0], b[1] - a[1]];
        let long = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let end = self.end * px;
        let stop = (long - end - 2.0 * px).max(0.0);
        let r = 0.5 * self.dot * px;
        let pitch = (self.dot + self.gap).max(1.0) * px;
        let n = if stop > 0.0 { (stop * u / pitch) as i64 + 1 } else { 0 };
        let at = |k: i64| [0, 1].map(|i| a[i] + d[i] / long.max(1e-9) * (k as f64 * pitch));
        let last = (u >= 1.0 && end > 0.0).then_some((b, end));
        let dots: Vec<([f64; 2], f64)> = (0..n).map(|k| (at(k), r)).chain(last).collect();
        let far = |i: usize, s: f64| dots.iter().map(|(c, _)| c[i] * s).reduce(f64::max).map(|v| v * s);
        let reach = r.max(end) + 3.0;
        let lo = [(far(0, -1.0)? - reach).floor(), (far(1, -1.0)? - reach).floor()];
        let hi = [(far(0, 1.0)? + reach).ceil(), (far(1, 1.0)? + reach).ceil()];
        let size = [0, 1].map(|i| (hi[i] - lo[i]).max(1.0) as usize);
        let mut on = Plane::new(size[0], size[1]);
        for (c, r) in &dots {
            on.circle([q16(c[0] - lo[0]), q16(c[1] - lo[1])], q16(*r).max(1));
        }
        Some(Cover { size, px: shares(&on), at: lo.map(|v| v as i64), color: self.color, alpha: 1.0 })
    }
}
