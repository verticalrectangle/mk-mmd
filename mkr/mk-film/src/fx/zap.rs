//! A sheet's sticker torn from one place to another: its rows slip, a ghost of it stays and falls to blocks.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use super::chk::{self, Any, Chk, In, Map, Table, num};
use mkr_post::fx::{Op, zap as post};
use super::{At, Body, Clock, FrameFx, Fx, Plan, Spec};

#[derive(Debug, Clone, Deserialize)]
pub struct Zap {
    /// The names of the sheets it leaves and lands on.
    pub sheet: Vec<String>,
    pub zaps: Vec<Jump>,
    /// Its sheets: entry, first frame, the frame after its last; found by [`super::links`].
    #[serde(default)]
    pub laid: Vec<(usize, i64, i64)>,
}

impl Spec for Zap {
    const KEYS: &'static [&'static str] = &["burst", "ghost", "land", "lead", "seed", "sheet", "snap", "streak",
        "stutter", "tear", "zaps"];

    fn defaults() -> Value {
        json!({"sheet": null, "zaps": null, "lead": 0.1, "snap": 0.05, "land": 0.3, "tear": {}, "ghost": {}, "streak":
              {}, "burst": {}, "stutter": {}, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let Some(names) = chk::names(c.get("sheet")) else {
            return Err(c.fail(format_args!("sheet = {}: the `name` of the sheet whose live sticker zaps, or a list of them (she leaves the one that \
                                            lays her on the frame before a zap for the one that lays her on its frame)", c.repr("sheet"))));
        };
        c.set("sheet", names);
        if !c.is_none("rect") {
            return Err(c.fail("a zap draws in the stickers of its sheets, not in a part of the frame: no `rect`"));
        }
        c.nums(&[("lead", In(0.0, 2.0)), ("snap", In(0.0, 1.0)), ("land", In(0.0, 1.0))])?;
        c.seed()?;
        let mut t = sub(c, "tear", json!({"count": 14, "shift": 0.3, "share": 0.65, "split": 0.045, "inks": ["love", "foam"]}))?;
        let Some([a, b]) = t.get("inks").as_array().map(Vec::as_slice) else {
            return Err(c.fail(format_args!("tear inks = {}: two colours, the one her colours part to the left and the one to the right", t.repr("inks"))));
        };
        let inks = [chk::colour(a, c.pal, &t.at("inks"))?, chk::colour(b, c.pal, &t.at("inks"))?];
        t.set("inks", json!(inks));
        t.int("count", In(1.0, 64.0))?;
        t.nums(&[("shift", In(0.0, 3.0)), ("share", In(0.0, 1.0)), ("split", In(0.0, 1.0))])?;
        c.set("tear", t.out);
        let mut g = sub(c, "ghost", json!({"ink": "iris", "tint": 0.7, "alpha": 0.65, "tear": 0.4, "block": 20.0, "drop": 0.9, "jitter": 8.0,
                                           "scatter": 0.08, "life": 0.6}))?;
        g.colour("ink")?;
        g.nums(&[("tint", In(0.0, 1.0)), ("alpha", In(0.0, 1.0)), ("tear", In(0.0, 1.0)), ("block", In(2.0, 400.0)), ("drop", In(0.0, 1.0)),
                 ("jitter", In(0.0, 200.0)), ("scatter", In(0.0, 5.0)), ("life", In(0.001, 30.0))])?;
        let life = g.get("life").clone();
        c.set("ghost", g.out);
        let mut s = sub(c, "streak", json!({"frames": 4, "rows": 0.6, "width": 3.5, "tint": 0.3}))?;
        s.int("frames", In(0.0, 30.0))?;
        s.nums(&[("rows", In(0.0, 1.0)), ("width", In(0.25, 40.0)), ("tint", In(0.0, 1.0))])?;
        c.set("streak", s.out);
        let mut b = sub(c, "burst", json!({"speed": 1.4, "life": 0.3, "ripple": 3.0}))?;
        b.nums(&[("speed", In(0.0, 20.0)), ("life", In(0.001, 5.0)), ("ripple", In(0.001, 100.0))])?;
        c.set("burst", b.out);
        let mut u = sub(c, "stutter", json!({"tries": 2, "gap": 0.2}))?;
        u.int("tries", In(1.0, 8.0))?;
        u.num("gap", In(0.001, 2.0))?;
        c.set("stutter", u.out);
        let z = zaps(c, &life)?;
        c.set("zaps", z);
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let g = pyjson::g;
        let n = |m: &Map, k: &str| m.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        let of = |a: &str, k: &str| m.get(a).and_then(|a| a.get(k)).and_then(Value::as_f64).unwrap_or(0.0);
        let frames = |s: f64| super::run::round(s * clock.fps);
        let (lead, snap) = (frames(n(m, "lead")).max(1), frames(n(m, "snap")));
        let (tries, gap) = (of("stutter", "tries") as i64, of("stutter", "gap"));
        let burst = ((of("burst", "life") + 1.0 / of("burst", "ripple")) * clock.fps).ceil() as i64;
        let (i, f0, f1) = (m["index"].clone(), n(m, "f0") as i64, n(m, "f1") as i64);
        let mut before: Option<(f64, i64)> = None;
        let mut overlap = None;
        for z in m.get_mut("zaps").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
            let (t, fail) = (n(z, "t"), z["fail"] == true);
            let f = clock.frame(t);
            let on: Vec<i64> = (0..if fail { tries } else { 1 }).map(|k| clock.frame(t + k as f64 * gap)).collect();
            let ghost = if fail { 0 } else { frames(n(z, "life")).max(1) };
            let touch = z["touch"].get("t").and_then(Value::as_f64).map(|t| clock.frame(t));
            let (first, end) = (on[0] - lead, on[on.len() - 1] + snap);
            let mut last = end.max(f + ghost) - 1;
            if let Some(t) = touch {
                last = last.min(t + burst);
            }
            if first < f0 || last > f1 - 1 {
                anyhow::bail!("fx {i} (zap): the zap at {} s works on frames {first}..{last} (its tear from {lead} frames before it to its ghost's end), \
                               outside the span ({f0}..{})", g(t), f1 - 1);
            }
            if on.windows(2).any(|w| w[1] - lead < w[0] + snap) {
                anyhow::bail!("fx {i} (zap): the zap at {} s: its tries {} s apart overlap: each tears over {lead} frames and snaps shut over {snap}",
                              g(t), g(gap));
            }
            if let Some((a, _)) = before.filter(|b| overlap.is_none() && first < b.1) {
                overlap = Some((a, t));
            }
            before = Some((t, end));
            z.extend([("frame", json!(f)), ("lead", json!(lead)), ("snap", json!(snap)), ("tries", json!(on)), ("ghost", json!(ghost)),
                      ("touch_frame", json!(touch)), ("burst", json!(burst)), ("first", json!(first)), ("last", json!(last))]
                .map(|(k, v)| (k.to_owned(), v)));
        }
        if let Some((a, b)) = overlap {
            anyhow::bail!("fx {i} (zap): the zaps at {} and {} s overlap: each tears over {lead} frames before it and snaps shut over {snap} after",
                          g(a), g(b));
        }
        Ok(())
    }
}

impl Plan for Zap {
    /// The sheets it names draw it with their stickers (`of`).
    fn ops(&self, _: &FrameFx, _: &Fx, _: i64, _: &mut Vec<Op>) -> Result<bool> {
        Ok(true)
    }

    fn sources(&self, _: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        for z in self.zaps.iter().filter(|z| z.ghost_age(at.frame).is_some()) {
            out.extend(z.frame - 1..at.frame);
        }
        out.sort_unstable();
        out.dedup();
        Ok(())
    }

    fn holds(&self) -> bool {
        true
    }

    fn points_before(&self) -> bool {
        false
    }
}

/// One jump, in frames: its rows tear over `lead` frames before each of its `tries` and snap shut over `snap` after.
#[derive(Debug, Clone, Deserialize)]
pub struct Jump {
    pub t: f64,
    /// It tears and comes back to the same place.
    pub fail: bool,
    pub life: f64,
    #[serde(default)]
    pub frame: i64,
    #[serde(default)]
    pub lead: i64,
    #[serde(default)]
    pub snap: i64,
    #[serde(default)]
    pub tries: Vec<i64>,
    /// How many frames its ghost is there for.
    #[serde(default)]
    pub ghost: i64,
    #[serde(default)]
    pub first: i64,
    #[serde(default)]
    pub last: i64,
}

impl Jump {
    /// How many frames old its ghost is on `frame`, where it shows.
    pub fn ghost_age(&self, frame: i64) -> Option<i64> {
        let a = frame - self.frame;
        (!self.fail && (0..self.ghost).contains(&a) && frame <= self.last).then_some(a)
    }
}

/// The zaps that name the sheet of entry `sheet`, for it to draw on `frame`.
pub fn of(cx: &FrameFx, sheet: usize, frame: i64) -> Result<Option<post::Zaps>> {
    let mut entries = Vec::new();
    for fx in cx.fxs.iter().filter(|f| f.on(frame)) {
        let Body::Zap(z) = &*fx.body else { continue };
        if z.laid.iter().any(|l| l.0 == sheet) {
            let e: post::Entry = serde_json::from_value(Value::Object((*fx.map).clone()))?;
            entries.push(post::Entry { index: fx.index as u64, s: fx.share(cx.t(frame)), laid: z.laid.clone(), ..e });
        }
    }
    Ok((!entries.is_empty()).then_some(post::Zaps { sheet, frame, fps: cx.fps, entries }))
}

impl Zap {
    /// The entry of the sheet that lays the figure on `frame`.
    pub fn drawer(&self, frame: i64) -> Option<usize> {
        self.laid.iter().rev().find(|(_, f0, f1)| (*f0..*f1).contains(&frame)).map(|l| l.0)
    }
}

fn sub<'a>(c: &Table<'a>, name: &str, defaults: Value) -> Result<Table<'a>> {
    let none = Map::new();
    let mut known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    known.sort_unstable();
    let m = match c.get(name) {
        Value::Null | Value::Bool(true) => &none,
        Value::Object(m) => m,
        v => return Err(c.fail(format_args!("{name} = {}: expected a table ({{{}}})", v.repr(), known.join(", ")))),
    };
    if let Some(e) = chk::extra(m, &known) {
        return Err(c.fail(format_args!("{name}: unknown keys {e} (known: {})", pyjson::sorted(&known))));
    }
    Ok(c.sub(name, defaults.clone(), m))
}

fn zaps(c: &Chk, life: &Value) -> Result<Vec<Value>> {
    let v = c.get("zaps");
    if v.is_null() {
        return Err(c.fail("`zaps` is required: [{t, life, fail, touch}, ...], each `t` the clip second she is at the new place"));
    }
    let one = std::slice::from_ref(v);
    let list = if v.is_object() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    let tables: Option<Vec<&Map>> = list.iter().map(Value::as_object).collect();
    let Some(list) = tables.filter(|l| !l.is_empty()) else {
        return Err(c.fail(format_args!("zaps = {}: expected [{{t, life, fail, touch}}, ...]", v.repr())));
    };
    let what = c.at("zaps");
    let some = |m: &Map, k: &str| m.get(k).filter(|v| !v.is_null()).cloned();
    let mut got = Vec::with_capacity(list.len());
    for z in list {
        const KNOWN: &[&str] = &["fail", "life", "t", "touch"];
        if let Some(e) = chk::extra(z, KNOWN) {
            anyhow::bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(KNOWN));
        }
        let Some(t) = some(z, "t") else {
            anyhow::bail!("{what}: {} has no `t` (the clip second she is at the new place)", Value::Object(z.clone()).repr());
        };
        let t = num(&t, &format!("{what} t"), Any)?;
        let fail = z.get("fail").cloned().unwrap_or(json!(false));
        let life = num(&some(z, "life").unwrap_or(life.clone()), &format!("{what} life"), In(0.001, 30.0))?;
        let Some(fail) = fail.as_bool() else {
            anyhow::bail!("{what}: fail = {}: true (she tears and comes back to the same place, `stutter` tries times) or false", fail.repr());
        };
        let mut touch = Value::Null;
        if let Some(v) = some(z, "touch") {
            if fail {
                return Err(c.fail(format_args!("the zap at {} s fails: it leaves no ghost to touch", pyjson::g(t))));
            }
            let m = v.as_object().filter(|m| chk::extra(m, &["t", "at"]).is_none());
            let Some((m, tt)) = m.and_then(|m| some(m, "t").map(|t| (m, t))) else {
                anyhow::bail!("{what}: touch = {}: expected {{t, at}} (the clip second the ghost bursts and the frame point [x, y] it bursts \
                               from; no `at`: its middle)", v.repr());
            };
            let tt = num(&tt, &format!("{what} touch t"), Any)?;
            let at = some(m, "at").map(|a| chk::pair(&a, &format!("{what} touch at"))).transpose()?;
            if !(t <= tt && tt < t + life) {
                return Err(c.fail(format_args!("the zap at {} s: touch at {} s: its ghost is there from {} to {} s", pyjson::g(t), pyjson::g(tt),
                                               pyjson::g(t), pyjson::g(t + life))));
            }
            touch = json!({"t": tt, "at": at});
        }
        got.push((t, json!({"t": t, "fail": fail, "life": life, "touch": touch})));
    }
    got.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(got.into_iter().map(|z| z.1).collect())
}
