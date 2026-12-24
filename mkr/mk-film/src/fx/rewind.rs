//! The cut wound back and forth on a player's bar: the frames before it shown by a map, torn at each jump.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::Op;
use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::run::{Film, FrameFx, Setup};
use super::{At, Clock, Fx, Plan, Rgb, Spec, parts, sheet};

#[derive(Debug, Clone, Deserialize)]
pub struct Rewind {
    pub map: Vec<Segment>,
    /// Pictures a second it is held at (0: every frame its own).
    pub fps: f64,
    pub tear: Option<Tear>,
    #[serde(default)]
    pub frame_rate: f64,
    #[serde(default)]
    pub frame0: i64,
    /// How far the playhead leaves its steady drag for the second shown, 0..1.
    pub snap: f64,
    /// The frames the bar lands and the finger presses on, and the clip's length (its bar's), seconds.
    #[serde(default)]
    pub land_frame: i64,
    #[serde(default)]
    pub press_frame: i64,
    #[serde(default)]
    pub duration: f64,
    pub bar: Bar,
    pub head: Head,
    pub mark: Option<Piece>,
    pub counter: Option<Piece>,
    pub shadow: Option<parts::Shadow>,
    pub seed: i64,
}

/// The tape the clip lies on from end to end: its left end, its length in frame widths, its height in frame heights.
#[derive(Debug, Clone, Deserialize)]
pub struct Bar {
    pub at: [f64; 2],
    pub length: f64,
    pub height: f64,
    pub tilt: f64,
    pub color: Rgb,
    /// Its colour before the playhead.
    #[serde(deserialize_with = "none")]
    pub played: Option<Rgb>,
    pub ink: Rgb,
    pub ticks: f64,
}

/// The playhead: frame heights across, its rim in px at 1080.
#[derive(Debug, Clone, Deserialize)]
pub struct Head {
    pub size: f64,
    pub color: Rgb,
    pub rim: f64,
}

/// The mark or the counter: its middle (None: above the bar) and its height in frame heights.
#[derive(Debug, Clone, Deserialize)]
pub struct Piece {
    pub at: Option<[f64; 2]>,
    pub size: f64,
    pub color: Rgb,
    pub ink: Rgb,
    pub tilt: f64,
    #[serde(default)]
    pub font: Option<String>,
}

/// A colour, or `false`: none.
fn none<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Rgb>, D::Error> {
    let v = Value::deserialize(d)?;
    Ok(if v == json!(false) { None } else { Some(Rgb::deserialize(v).map_err(serde::de::Error::custom)?) })
}

impl Spec for Rewind {
    const KEYS: &'static [&'static str] = &["bar", "counter", "fps", "head", "land", "map", "mark", "press", "seed",
        "shadow", "snap", "tear"];
    const STRENGTH: bool = false;

    fn defaults() -> Value {
        json!({"fps": 12.0, "snap": 0.25, "land": null, "press": null, "bar": null, "head": null, "mark": null,
              "counter": null, "tear": null, "shadow": null, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let v = c.get("map");
        let tables: Option<Vec<&Map>> = v.as_array().and_then(|a| a.iter().map(Value::as_object).collect());
        let Some(list) = tables.filter(|l| !l.is_empty()) else {
            return Err(c.fail("`map` is required: the time map, [{t, from, to}, ...] (clip seconds: from `t` on, source seconds `from` down to `to`)"));
        };
        let mut rows: Vec<[f64; 3]> = Vec::with_capacity(list.len());
        for s in list {
            if s.len() != 3 || chk::extra(s, &["t", "from", "to"]).is_some() {
                return Err(c.fail(format_args!("map entry {}: expected {{t, from, to}} (clip seconds)", Value::Object(s.clone()).repr())));
            }
            let n = |k: &str| num(&s[k], &c.at(&format!("map {k}")), Ge(0.0));
            rows.push([n("t")?, n("from")?, n("to")?]);
        }
        let g = pyjson::g;
        let jumps = || json!(rows.iter().map(|r| r[0]).collect::<Vec<_>>()).repr();
        if rows.windows(2).any(|w| w[1][0] <= w[0][0]) {
            return Err(c.fail(format_args!("map: the segments' `t` rise ({})", jumps())));
        }
        if let Some([t, a, b]) = rows.iter().find(|r| r[1].max(r[2]) > r[0] + 1e-9) {
            return Err(c.fail(format_args!("map entry at {} s shows {}..{} s: a rewind shows seconds that came before, at most its own `t`", g(*t), g(*a),
                                           g(*b))));
        }
        let of = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
        let (from, to) = (of("from"), of("to"));
        let first = rows[0][0];
        if !(from <= first && first < to) || rows[rows.len() - 1][0] >= to {
            return Err(c.fail(format_args!("map: the segments start inside the span ({}..{} s), at {}", g(from), g(to), jumps())));
        }
        let mut worst = (0, first);
        for (i, r) in rows.iter().enumerate() {
            let n = rows[i..].iter().filter(|u| u[0] - r[0] < 1.0).count();
            if n > worst.0 {
                worst = (n, r[0]);
            }
        }
        if worst.0 > 3 {
            return Err(c.fail(format_args!("map: {} jumps in the second from {} s, each a tear: at most 3 a second (nothing strobes)", worst.0, g(worst.1))));
        }
        let map: Vec<Value> = rows.iter().map(|[t, a, b]| json!({"t": t, "from": a, "to": b})).collect();
        c.set("map", map);
        c.nums(&[("fps", In(0.0, 120.0)), ("snap", In(0.0, 1.0))])?;
        for (k, v) in [("land", FALL + from), ("press", first)] {
            if c.is_none(k) { c.set(k, v) } else { c.num(k, Any).map(drop)? }
        }
        let of = |k: &str| c.get(k).as_f64().unwrap_or(0.0);
        let (land, press) = (of("land"), of("press"));
        if !(from <= land && land <= press && press <= first) {
            return Err(c.fail(format_args!("from ({}) <= land ({}: the bar lands) <= press ({}: the finger presses the playhead) <= the first segment's t \
                                            ({})", g(from), g(land), g(press), g(first))));
        }
        let bar = json!({"at": [0.07, 0.775], "length": 0.71, "height": 0.03, "tilt": -1.2, "color": "surface:gold:0.38", "played": "love", "ink": "text",
                         "ticks": 1.0});
        if let Some(mut b) = part(c, "bar", bar, &["color", "played", "ink"], false)? {
            b.pair("at")?;
            b.nums(&[("length", In(0.05, 1.0)), ("height", In(0.004, 0.2)), ("tilt", In(-30.0, 30.0)), ("ticks", In(0.0, 60.0))])?;
            c.set("bar", b.out);
        }
        if let Some(mut h) = part(c, "head", json!({"size": 0.056, "color": "love", "rim": 14.0}), &["color"], false)? {
            h.nums(&[("size", In(0.005, 0.5)), ("rim", In(0.0, 100.0))])?;
            c.set("head", h.out);
        }
        let mark = json!({"at": null, "size": 0.042, "color": "iris", "ink": "base", "tilt": -4.0});
        let counter = json!({"at": null, "size": 0.026, "color": "surface", "ink": "text", "font": null, "tilt": 2.5});
        for (k, d) in [("mark", mark), ("counter", counter)] {
            let v = match part(c, k, d, &["color", "ink"], true)? {
                None => Value::Null,
                Some(mut m) => {
                    if !m.is_none("at") {
                        m.pair("at")?;
                    }
                    m.nums(&[("size", In(0.005, 0.5)), ("tilt", In(-45.0, 45.0))])?;
                    let f = m.get("font");
                    if !f.is_null() && f.as_str().is_none_or(|f| f.trim().is_empty()) {
                        return Err(m.fail(format_args!("font = {}: a font slug or file (none: the registry's first `mono` font)", f.repr())));
                    }
                    m.out.into()
                }
            };
            c.set(k, v);
        }
        let tear = json!({"base": 0.15, "decay": 0.12, "ghost": 0.25, "linger": 0.033, "bands": 14, "shift": 0.06, "share": 0.35, "rgb": 8.0, "hold": 0.05});
        let t = match part(c, "tear", tear, &[], true)? {
            None => Value::Null,
            Some(mut t) => {
                t.nums(&[("base", In(0.0, 1.0)), ("decay", In(0.001, 10.0)), ("ghost", In(0.0, 1.0)), ("linger", In(0.0, 10.0)), ("shift", In(0.0, 1.0)),
                         ("share", In(0.0, 1.0)), ("rgb", In(0.0, 200.0)), ("hold", In(0.001, 10.0))])?;
                t.int("bands", In(1.0, 400.0))?;
                t.out.into()
            }
        };
        c.set("tear", t);
        let s = match c.get("shadow") {
            Value::Bool(false) => Value::Null,
            Value::Null => sheet::shadow_defaults(),
            Value::Object(m) => chk::over(sheet::shadow_defaults(), m).into(),
            v => v.clone(),
        };
        c.set("shadow", s);
        parts::shadow(c)?;
        c.seed()
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let g = pyjson::g;
        let what = format!("fx {} (rewind)", m["index"]);
        let Some(last) = clock.last_frame else {
            anyhow::bail!("{what}: its bar is the clip from end to end: give [project] duration");
        };
        let n = |v: &Value| v.as_f64().unwrap_or(0.0);
        m.insert("duration".into(), ((last - clock.frame0 + 1) as f64 / clock.fps).into());
        m.insert("frame_rate".into(), clock.fps.into());
        m.insert("frame0".into(), clock.frame0.into());
        m.insert("land_frame".into(), clock.frame(n(&m["land"])).into());
        m.insert("press_frame".into(), clock.frame(n(&m["press"])).into());
        let f1 = m["f1"].as_i64().unwrap_or(0);
        let Some(map) = m.get_mut("map").and_then(Value::as_array_mut) else { return Ok(()) };
        let starts: Vec<i64> = map.iter().map(|s| clock.frame(n(&s["t"]))).chain([f1]).collect();
        for (s, w) in map.iter_mut().zip(starts.windows(2)) {
            let (t, from, to) = (n(&s["t"]), n(&s["from"]), n(&s["to"]));
            if w[1] <= w[0] {
                anyhow::bail!("{what}: the segment at {} s is under a frame long", g(t));
            }
            let (g0, g1) = (clock.frame(from), clock.frame(to));
            (s["f"], s["end"], s["g0"], s["g1"]) = (w[0].into(), w[1].into(), g0.into(), g1.into());
            if g0.min(g1) < clock.frame0 || g0.max(g1) > last {
                anyhow::bail!("{what}: the segment at {} s shows {}..{} s: outside the clip", g(t), g(from), g(to));
            }
        }
        Ok(())
    }
}

impl Plan for Rewind {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        self.wound(cx, fx, frame, out)?;
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        Ok(match &self.counter {
            None => Film::None,
            Some(c) => Film::Any(Box::new(cx.reads.font_file(c.font.as_deref())?)),
        })
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        let Some(s) = self.segment(at.frame) else { return Ok(()) };
        out.push(self.shown(at.frame).1);
        if let Some((g, _)) = self.ghost(s, at.frame)
            && !out.contains(&g) {
                out.push(g);
            }
        Ok(())
    }

    fn holds(&self) -> bool {
        true
    }

    fn points_before(&self) -> bool {
        false
    }
}

/// A stretch of the map: from second `t` (frames `f`..`end`) on, the source runs `from`..`to` (frames `g0`..`g1`).
#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub t: f64,
    pub from: f64,
    pub to: f64,
    #[serde(default)]
    pub f: i64,
    #[serde(default)]
    pub end: i64,
    #[serde(default)]
    pub g0: i64,
    #[serde(default)]
    pub g1: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tear {
    /// How hard the picture is torn while the scrub runs, and how fast a jump's full tear dies away to it, seconds.
    pub base: f64,
    pub decay: f64,
    /// How strong the picture before a jump shows, and for how long.
    pub ghost: f64,
    pub linger: f64,
    /// The bands: how many, how far they go (frame widths), the share that does, how far the colours part (px at 1080), and
    /// the seconds they hold.
    pub bands: usize,
    pub shift: f64,
    pub share: f64,
    pub rgb: f64,
    pub hold: f64,
}

/// How long the bar takes to fall onto the picture.
const FALL: f64 = 0.08;

fn part<'a>(c: &Table<'a>, name: &str, defaults: Value, colours: &[&str], none: bool) -> Result<Option<Table<'a>>> {
    let empty = Map::new();
    let known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    let m = match c.get(name) {
        Value::Bool(false) if none => return Ok(None),
        Value::Null => &empty,
        Value::Object(m) => m,
        v => {
            let tail = if none { " or false (none)" } else { "" };
            anyhow::bail!("{} = {}: expected a table of {}{tail}", c.at(name), v.repr(), pyjson::sorted(&known));
        }
    };
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{}: unknown keys {e} (known: {})", c.at(name), pyjson::sorted(&known));
    }
    let mut t = c.sub(name, defaults.clone(), m);
    for k in colours {
        if *t.get(k) != json!(false) {
            t.colour(k)?;
        }
    }
    Ok(Some(t))
}

impl Rewind {
    /// The segment on `frame`; none before the first.
    pub fn segment(&self, frame: i64) -> Option<&Segment> {
        self.map.iter().rev().find(|s| frame >= s.f)
    }

    /// The frame whose picture shows through on `frame` of `s`, just after its jump, and how strong.
    pub fn ghost(&self, s: &Segment, frame: i64) -> Option<(i64, f64)> {
        let t = self.tear.as_ref().filter(|t| t.ghost > 0.0 && t.linger > 0.0)?;
        let a = t.ghost * (1.0 - (frame - s.f) as f64 / self.frame_rate / t.linger);
        (a > 1e-6).then(|| (self.shown(s.f - 1).1, a))
    }

    /// The pose on `frame` of a segment, and how many it has.
    pub fn pose(&self, s: &Segment, frame: i64) -> (i64, i64) {
        if self.fps <= 0.0 {
            return (frame - s.f, s.end - s.f);
        }
        let per = self.frame_rate / self.fps;
        let k = |n: i64| (n as f64 / per + 1e-6).floor() as i64;
        (k(frame - s.f), k(s.end - 1 - s.f) + 1)
    }

    /// The source second and the frame of the cut shown on `frame`.
    pub fn shown(&self, frame: i64) -> (f64, i64) {
        let Some(s) = self.segment(frame) else { return ((frame - self.frame0) as f64 / self.frame_rate, frame) };
        let (k, n) = self.pose(s, frame);
        let u = if n <= 1 { 0.0 } else { (k as f64 / (n as f64 - 1.0)).min(1.0) };
        let g = if n > 1 { s.g0 + super::run::round((s.g1 - s.g0) as f64 * u) } else { s.g0 };
        (s.from + (s.to - s.from) * u, g)
    }
}
