//! A `[perform.<cast>] marionette` table checked and filled in ([`normalize`]): the plan every other part of the module
//! works from.

use super::*;
use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::pyjson::{self, Repr, g};
use mk_base::table::Table;
use toml::Value;

const SWING_KEYS: [&str; 8] = ["deg", "m", "from", "to", "every", "lead", "beats", "first"];
const KNEE_KEYS: [&str; 9] = ["t", "side", "height", "from", "to", "every", "first", "beats", "lead"];
const CUT_KEYS: [&str; 8] = ["t", "threads", "at", "own", "back", "hang", "give", "catch"];
const SLACK_KEYS: [&str; 9] = ["t", "up", "threads", "give", "hang", "drop", "sink", "curl", "seen"];
const FLOAT_KEYS: [&str; 7] = ["from", "to", "bob", "period", "dips", "dip", "ease"];
const KICKS_KEYS: [&str; 7] = ["from", "to", "period", "height", "first", "wander", "seed"];
const SWIM_KEYS: [&str; 6] = ["from", "to", "period", "stroke", "kick", "first"];
const REACH_KEYS: [&str; 4] = ["from", "to", "at", "ease"];
const RELEASE_KEYS: [&str; 4] = ["t", "tumble", "spin", "terminal"];
const LAND_KEYS: [&str; 7] = ["t", "at", "give", "radius", "clatter", "speed", "approach"];
const YANK_KEYS: [&str; 3] = ["t", "v", "at"];
const KNOT_KEYS: [&str; 3] = ["t", "swing", "loop"];
/// The keys that move her in the world.
pub const WORLD_KEYS: [&str; 10] =
    ["lie", "float", "kicks", "arms", "reach", "swim", "release", "land", "yank", "knot"];
const SEAT_KEYS: [&str; 4] = ["at", "knees", "close", "part"];
const GATHER_KEYS: [&str; 4] = ["t", "dur", "side", "at"];
const SCISSORS_KEYS: [&str; 4] = ["prop", "t", "dur", "side"];
const SNIP_KEYS: [&str; 4] = ["t", "let", "away", "drop"];
const ASCEND_KEYS: [&str; 5] = ["t", "height", "by", "stop", "turn"];
const HAUL_KEYS: [&str; 8] = ["t", "to", "tugs", "at", "drop", "speed", "face", "jolt"];
/// The keys of a marionette set free.
pub const FREE_KEYS: [&str; 7] = ["seat", "gather", "scissors", "snip", "ascend", "haul", "crossed"];
const TAILS_KEYS: [&str; 6] = ["length", "wind", "gravity", "drag", "settle", "seed"];
/// Every key of the table.
pub const KEYS: [&str; 41] = [
    "prop", "from", "drop", "height", "lift", "hang", "lag", "timeline", "rock", "tilt", "turn", "sway", "raise", "hops",
    "knees", "cuts", "slack", "throw", "guitar", "over", "width", "lie", "float", "kicks", "arms", "reach", "swim",
    "release", "land", "yank", "knot", "loop", "seat", "gather", "scissors", "snip", "ascend", "haul", "crossed", "tails",
    "crown",
];
const ARMS: [&str; 3] = ["shoulders", "chest", "guitar"];

fn raw(v: &Value) -> Option<f64> {
    v.as_float().or(v.as_integer().map(|n| n as f64))
}

fn num(v: &Value, what: &str, lo: Option<f64>, hi: Option<f64>) -> Result<f64> {
    let Some(x) = raw(v).filter(|x| x.is_finite()) else {
        bail!("marionette.{what} = {}: expected a number", v.repr());
    };
    if lo.is_some_and(|lo| x < lo) || hi.is_some_and(|hi| x > hi) {
        bail!("marionette.{what} = {}: expected {} .. {}", x.repr(), lo.repr(), hi.repr());
    }
    Ok(x)
}

/// A part of the table and its place in it.
struct At<'a> {
    tab: &'a toml::Table,
    at: String,
}

impl<'a> At<'a> {
    /// A table of `keys`, `need` of them given.
    fn new(v: &'a Value, at: impl Into<String>, keys: &[&str], need: &[&str]) -> Result<Self> {
        let at = at.into();
        let Value::Table(tab) = v else { bail!("marionette.{at}: a table {{{}}}", keys.join(", ")) };
        known(tab, &format!("marionette.{at}"), keys, &keys.repr())?;
        let missing: Vec<&str> = need.iter().filter(|k| !tab.contains_key(**k)).copied().collect();
        if !missing.is_empty() {
            bail!("marionette.{at}: needs {}", missing.join(", "));
        }
        Ok(At { tab, at })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.tab.get(key)
    }

    fn name(&self, key: &str) -> String {
        format!("{}.{key}", self.at)
    }

    fn opt(&self, key: &str, lo: f64, hi: f64) -> Result<Option<f64>> {
        let bound = |b: f64| Some(b).filter(|b| b.is_finite());
        self.get(key).map(|v| num(v, &self.name(key), bound(lo), bound(hi))).transpose()
    }

    /// A number in `lo..=hi` (an infinite bound is none).
    fn within(&self, key: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
        Ok(self.opt(key, lo, hi)?.unwrap_or(default))
    }

    fn num(&self, key: &str, default: f64) -> Result<f64> {
        self.within(key, default, f64::NEG_INFINITY, f64::INFINITY)
    }

    /// The number of a key that was found to be there.
    fn t(&self, key: &str) -> Result<f64> {
        num(&self.tab[key], &self.name(key), None, None)
    }

    fn side(&self, key: &str, default: Side) -> Result<Side> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => {
                Side::of(v).ok_or_else(|| anyhow!("marionette.{} = {}: \"L\" or \"R\"", self.name(key), v.repr()))
            }
        }
    }

    fn window(&self) -> Result<(f64, f64)> {
        let (a, b) = (self.num("from", -1e9)?, self.num("to", 1e9)?);
        if b <= a {
            bail!("marionette.{}: from ({}) before to ({})", self.at, a.repr(), b.repr());
        }
        Ok((a, b))
    }

    fn times(&self, key: &str) -> Result<Vec<f64>> {
        let what = self.name(key);
        let list = match self.get(key).filter(|v| truthy(v)) {
            None => return Ok(Vec::new()),
            Some(Value::Array(a)) => a,
            Some(v) => bail!("marionette.{what} = {}: a list of clip seconds", v.repr()),
        };
        let mut out = list.iter().map(|t| num(t, &what, None, None)).collect::<Result<Vec<_>>>()?;
        out.sort_by(|a, b| np::order(*a, *b));
        Ok(out)
    }

    /// Three numbers; `None` when it is something else.
    fn vec(&self, key: &str, default: [f64; 3]) -> Option<[f64; 3]> {
        self.get(key).map_or(Some(default), triple)
    }
}

fn triple(v: &Value) -> Option<[f64; 3]> {
    let a: Vec<f64> = v.as_array()?.iter().map(raw).collect::<Option<_>>()?;
    a.try_into().ok()
}

fn known(tab: &toml::Table, what: &str, keys: &[&str], list: &str) -> Result<()> {
    if tab.keys().all(|k| keys.contains(&k.as_str())) {
        return Ok(());
    }
    let odd = pyjson::sorted(tab.keys().filter(|k| !keys.contains(&k.as_str())));
    bail!("{what}: unknown keys {odd} (known: {list})")
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Boolean(b) => *b,
        Value::Integer(n) => *n != 0,
        Value::Float(x) => *x != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Table(t) => !t.is_empty(),
        Value::Datetime(_) => true,
    }
}

/// `[[t, x], ...]`; `None` for anything else.
fn pairs(v: &Value) -> Option<Keys> {
    let pair = |k: &Value| match k.as_array()?.as_slice() {
        [t, x] => Some([raw(t)?, raw(x)?]),
        _ => None,
    };
    v.as_array()?.iter().map(pair).collect()
}

fn keys_of(spec: &toml::Table, key: &str, says: &str) -> Result<Keys> {
    match spec.get(key).filter(|v| truthy(v)) {
        None => Ok(Vec::new()),
        Some(v) => pairs(v).ok_or_else(|| anyhow!("marionette.{key}: {says}")),
    }
}

/// Every `every`-th beat from `lo` up to `hi`: the table's own beats or the clip's.
fn beats_in(t: &At, beats: &[f64], (lo, hi): (f64, f64), every: f64) -> Result<Vec<f64>> {
    let mut bs = t.times("beats")?;
    if bs.is_empty() {
        bs = beats.to_vec();
        bs.sort_by(|a, b| np::order(*a, *b));
    }
    let every = (t.num("every", every)? as i64).max(1) as usize;
    Ok(bs.into_iter().filter(|b| lo - 1e-6 <= *b && *b < hi - 1e-6).step_by(every).collect())
}

/// Keys of a cross channel: keys as they are, or a beat table {deg (or m), from, to, every = 1, lead = 0.15, first = 1}:
/// the value swings to +deg, -deg, +deg ... on every `every`-th beat in the window (`lead` s before it: the hand moves on
/// the beat, the puppet answers after), from 0 a swing before the first and back to 0 a swing after the last; `first` = -1
/// starts the other way. Values in the table's unit (`unit`: "deg" or "m").
pub fn swing_keys(v: Option<&Value>, beats: &[f64], what: &str, unit: &str) -> Result<Keys> {
    let bad = || anyhow!("marionette.{what}: keys [[t, {unit}], ...] or a table {{{unit}, from, to, every}}");
    let t = match v.filter(|v| truthy(v)) {
        None => return Ok(Vec::new()),
        Some(v @ Value::Array(_)) => return pairs(v).ok_or_else(bad),
        Some(v @ Value::Table(_)) => At::new(v, what, &SWING_KEYS, &[])?,
        Some(_) => return Err(bad()),
    };
    let amp = t.num(unit, 0.0)?;
    let span = (t.num("from", -1e9)?, t.num("to", 1e9)?);
    let lead = t.within("lead", 0.15, 0.0, 0.5)?;
    let sign = if t.num("first", 1.0)? < 0.0 { -1.0 } else { 1.0 };
    let bs = beats_in(&t, beats, span, 1.0)?;
    let (Some(&first), Some(&last)) = (bs.first(), bs.last()) else { return Ok(Vec::new()) };
    let gap = bs.get(1).map_or(0.5, |b| b - first);
    let mut keys = vec![[first - lead - gap, 0.0]];
    let way = |k: usize| if k % 2 == 0 { 1.0 } else { -1.0 };
    keys.extend(bs.iter().enumerate().map(|(k, b)| [b - lead, sign * amp * way(k)]));
    keys.push([last - lead + gap, 0.0]);
    Ok(keys)
}

/// When which knee is lifted how high, from `knees`: a list `[{t, side, height = 0.12}]` or a beat table {from, to, every =
/// 2, first = "L", height = 0.12}: a knee on every `every`-th beat of the window, the sides in turn.
pub fn knee_events(v: Option<&Value>, beats: &[f64]) -> Result<Vec<(f64, Side, f64)>> {
    let mut out = Vec::new();
    match v.filter(|v| truthy(v)) {
        None => {}
        Some(Value::Array(list)) => {
            for (i, e) in list.iter().enumerate() {
                let at = format!("knees[{i}]");
                let Some(tab) = e.as_table().filter(|e| e.contains_key("t")) else {
                    bail!("marionette.{at}: a table {{t, side, height}}");
                };
                let t = At { tab, at };
                out.push((t.t("t")?, t.side("side", Side::L)?, t.within("height", 0.12, 0.0, 0.4)?));
            }
            out.sort_by(|a, b| np::order(a.0, b.0).then(a.1.cmp(&b.1)).then(np::order(a.2, b.2)));
        }
        Some(v @ Value::Table(tab)) => {
            if tab.keys().any(|k| !KNEE_KEYS.contains(&k.as_str())) {
                let odd = pyjson::sorted(tab.keys().filter(|k| !KNEE_KEYS.contains(&k.as_str())));
                bail!("marionette.knees: unknown keys {odd} (known: {})", KNEE_KEYS.repr());
            }
            let t = At::new(v, "knees", &KNEE_KEYS, &[])?;
            let first = t.side("first", Side::L)?;
            let h = t.within("height", 0.12, 0.0, 0.4)?;
            let span = (t.num("from", -1e9)?, t.num("to", 1e9)?);
            let turn = |k: usize| if k % 2 == 0 { first } else { first.other() };
            out.extend(beats_in(&t, beats, span, 2.0)?.into_iter().enumerate().map(|(k, b)| (b, turn(k), h)));
        }
        Some(_) => bail!("marionette.knees: a list of {{t, side, height}} or a table {{from, to, every, first, height}}"),
    }
    Ok(out)
}

fn thread(v: &str, at: &str) -> Result<Part> {
    Part::of(v).ok_or_else(|| {
        anyhow!("marionette.{at}.threads: {} is no thread (threads: {})", v.repr(), PARTS.map(Part::name).repr())
    })
}

fn threads(v: &Value, at: &str) -> Result<Vec<Part>> {
    match v {
        Value::String(s) => Ok(vec![thread(s, at)?]),
        Value::Array(a) => {
            a.iter().map(|v| thread(v.as_str().unwrap_or(&v.repr()), at)).collect::<Result<Vec<_>>>()
        }
        v => bail!("marionette.{at}.threads = {}: a list of threads ({})", v.repr(), PARTS.map(Part::name).join(", ")),
    }
}

/// The plan from a `[perform.<cast>] marionette` table and the beats (clip seconds): the defaults filled, beat tables made
/// keys, the cuts checked (each thread cut once, after `from`). A table of `prop` and `tails` alone (no `from`) is a
/// member with no control at all, wearing six tails (`control` false).
pub fn normalize(spec: &Value, beats: &[f64]) -> Result<Plan> {
    let Value::Table(tab) = spec else { bail!("marionette: expected a table {{prop, from, ...}}") };
    known(tab, "marionette", &KEYS, &pyjson::sorted(KEYS))?;
    let has = |k: &str| tab.contains_key(k);
    if !has("prop") || !(has("from") || has("tails")) {
        bail!(
            "marionette: needs `prop` (a library:marionette prop) and `from` (the clip second the threads land on her and \
             pull taut), or `prop` and `tails` alone (six tails, no control)"
        );
    }
    let control = has("from");
    if !control {
        let mut extra: Vec<&str> =
            tab.keys().map(String::as_str).filter(|k| !["prop", "tails", "width", "lag"].contains(k)).collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            bail!(
                "marionette: {} move(s) the control or her on its threads, and with no `from` she has none (six tails \
                 alone: `prop`, `tails`, `width`)",
                extra.join(", ")
            );
        }
    }
    let top = |k: &str, default: f64, lo: Option<f64>| tab.get(k).map_or(Ok(default), |v| num(v, k, lo, None));
    let least = Some(0.0);
    let (drop, height) = (top("drop", 0.35, least)?, top("height", 0.9, least)?);
    let (lift, hang, lag) = (top("lift", 0.03, least)?, top("hang", 0.012, least)?, top("lag", 1.0, least)?);
    let over = match tab.get("over") {
        Some(v @ Value::Array(_)) => {
            Over::Keys(pairs(v).ok_or_else(|| anyhow!("marionette.over: metres, or keys [[t, metres], ...]"))?)
        }
        _ => Over::Fixed(top("over", 0.4, least)?),
    };
    let table = Table::new(tab, "marionette");
    let text = |v: &Value| v.as_str().map_or_else(|| v.repr(), str::to_string);
    let from = if control { top("from", 0.0, None)? } else { f64::INFINITY };
    let tails = tails(tab.get("tails"))?;
    let crown = match tab.get("crown") {
        None => CROWN,
        Some(v) => match v.as_array().map(Vec::as_slice) {
            Some([x, y, z]) => {
                let one = |v| num(v, "crown", None, None);
                [one(x)?, one(y)?, one(z)?]
            }
            _ => bail!(
                "marionette.crown = {}: [x, y, z] m from her head bone to where the head thread is tied, her frame (her \
                 left, behind, up)",
                v.repr()
            ),
        },
    };
    if drop < ATTACH + 0.05 {
        let least = (ATTACH + 0.05).repr();
        bail!("marionette.drop = {}: at least {least} s for the cross to fall in", drop.repr());
    }
    let swing = |k: &str, unit: &str| swing_keys(tab.get(k), beats, k, unit);
    let (rock, tilt, turn, sway) = (swing("rock", "deg")?, swing("tilt", "deg")?, swing("turn", "deg")?, swing("sway", "m")?);
    let raise = keys_of(tab, "raise", "keys [[t, metres], ...]")?;
    let width = keys_of(tab, "width", "keys [[t, metres], ...] (the threads' radius)")?;
    if width.iter().any(|k| !(0.0002..=0.01).contains(&k[1])) {
        bail!("marionette.width: a thread's radius is 0.0002 .. 0.01 m");
    }
    let (hops, landings) = hops(tab.get("hops"))?;
    let mut p = Plan {
        prop: text(&tab["prop"]),
        guitar: tab.get("guitar").filter(|v| truthy(v)).map(text),
        control,
        from,
        drop,
        height,
        lift,
        hang,
        lag: lag.max(0.2),
        over,
        tails,
        crown,
        rock,
        tilt,
        turn,
        sway,
        raise,
        width,
        hops,
        landings,
        knees: knee_events(tab.get("knees"), beats)?,
        cuts: cuts(tab.get("cuts"), from)?,
        throw: None,
        world: World::default(),
        slack: Vec::new(),
        parts: PARTS.to_vec(),
    };
    if table.truthy("throw") {
        let Some(t) = tab["throw"].as_table().filter(|t| t.contains_key("t")) else {
            bail!("marionette.throw: a table {{t, v = [x, y, z] m/s, spin = deg/s}}");
        };
        let t = At { tab: t, at: "throw".into() };
        let v = t.vec("v", [-3.0, 0.4, 2.6]);
        p.throw = Some(Throw {
            t: t.t("t")?,
            v: v.ok_or_else(|| anyhow!("marionette.throw: a table {{t, v = [x, y, z] m/s, spin = deg/s}}"))?,
            spin: t.num("spin", 540.0)?,
        });
    }
    p.world = world(tab, &p)?;
    p.slack = slack(tab.get("slack"), &p)?;
    if p.throw.is_some() && p.world.release.is_some() {
        bail!(
            "marionette: `throw` throws the cross aside and `release` lets it fall after her on her head thread: give one \
             of them"
        );
    }
    if let Some(sn) = &p.world.snip {
        // her own snip: every thread, at once, at the bundle
        if !p.cuts.is_empty() {
            bail!("marionette.snip cuts every thread at once at the bundle in her fist: give it no `cuts` of its own");
        }
        p.cuts = vec![Cut {
            t: sn.t,
            threads: PARTS.to_vec(),
            at: 0.5,
            give: 0.0,
            catch: 0.0,
            hang: HANG,
            own: None,
            back: None,
            snip: true,
        }];
    }
    Ok(p)
}

fn cuts(v: Option<&Value>, from: f64) -> Result<Vec<Cut>> {
    let mut out: Vec<Cut> = Vec::new();
    let mut seen: Vec<(Part, usize)> = Vec::new();
    let list = match v.filter(|v| truthy(v)) {
        None => return Ok(out),
        Some(Value::Array(a)) => a,
        Some(_) => bail!("marionette.cuts: a list of tables {{t, threads = [...], at}}"),
    };
    for (i, c) in list.iter().enumerate() {
        let at = format!("cuts[{i}]");
        let names = c.as_table().filter(|c| c.contains_key("t")).and_then(|c| c.get("threads"));
        let Some(names) = names.filter(|v| truthy(v)) else {
            bail!("marionette.{at}: a table {{t, threads = [...], at}}");
        };
        let c = At::new(c, at.as_str(), &CUT_KEYS, &[])?;
        let threads = threads(names, &at)?;
        for &th in &threads {
            if let Some((_, by)) = seen.iter().find(|s| s.0 == th) {
                bail!("marionette.{at}: the {} thread is cut already by cuts[{by}]", th.name());
            }
            seen.push((th, i));
        }
        let t = c.t("t")?;
        if t <= from {
            bail!("marionette.{at}.t = {}: a thread is cut after it is on her (from = {})", t.repr(), from.repr());
        }
        let window = |k: &str| -> Result<Option<(f64, f64)>> {
            let Some(v) = c.get(k) else { return Ok(None) };
            let what = c.name(k);
            let Some([a, b]) = v.as_array().map(Vec::as_slice) else {
                bail!("marionette.{what} = {}: a window after the cut ({})", v.repr(), t.repr());
            };
            let (a, b) = (num(a, &what, None, None)?, num(b, &what, None, None)?);
            if !(t <= a && a < b) {
                bail!("marionette.{what} = [{}, {}]: a window after the cut ({})", a.repr(), b.repr(), t.repr());
            }
            Ok(Some((a, b)))
        };
        let hang = c.vec("hang", HANG);
        out.push(Cut {
            t,
            at: c.within("at", 0.5, 0.05, 0.95)?,
            give: c.within("give", 0.08, 0.0, 0.3)?,
            catch: c.within("catch", 0.3, 0.0, 1.0)?,
            hang: hang.ok_or_else(|| anyhow!("marionette.{at}.hang: [x, y, z] m"))?,
            own: window("own")?,
            back: window("back")?,
            snip: false,
            threads,
        });
    }
    out.sort_by(|a, b| np::order(a.t, b.t));
    Ok(out)
}

/// The `tails` table: None without one (and with a control: the pieces a cut leaves on her then fall limp over her).
fn tails(v: Option<&Value>) -> Result<Option<Tails>> {
    let empty = Value::Table(Default::default());
    let v = match v {
        None => return Ok(None),
        Some(Value::Boolean(true)) => &empty,
        Some(v) => v,
    };
    let t = At::new(v, "tails", &TAILS_KEYS, &[])?;
    let wind = match t.get("wind") {
        None => None,
        Some(Value::Table(w)) => Some(Wind::Table(w.clone())),
        Some(v) => Some(Wind::Fixed(triple(v).ok_or_else(|| {
            anyhow!(
                "marionette.tails.wind: [x, y, z] m/s (the air's velocity, world) or a wind table as [sim.<cast>] wind's \
                 (direction, speed, gust, keys on clip seconds)"
            )
        })?)),
    };
    let gravity = match t.get("gravity") {
        None => None,
        Some(v) => Some(match raw(v) {
            Some(x) => Over::Fixed(x),
            None => Over::Keys(pairs(v).ok_or_else(|| {
                anyhow!("marionette.tails.gravity: a scale (1 the world's, 0 none) or keys [[t, scale], ...]")
            })?),
        }),
    };
    Ok(Some(Tails {
        length: t.opt("length", 0.05, 5.0)?,
        wind,
        gravity,
        drag: t.within("drag", 14.0, 0.5, 200.0)?,
        settle: t.within("settle", 1.5, 0.0, 10.0)?,
        seed: t.num("seed", 0.0)? as i64,
    }))
}

type Hops = Vec<(f64, f64)>;

/// Hops at their top on t, and hops that land on t.
fn hops(v: Option<&Value>) -> Result<(Hops, Hops)> {
    let bad = "marionette.hops: a list [{t, height, land}] or a table {land = [t, ...], height}";
    let (mut top, mut land) = (Vec::new(), Vec::new());
    match v.filter(|v| truthy(v)) {
        None => {}
        Some(Value::Table(tab)) => {
            let times = tab.get("land").and_then(Value::as_array);
            let Some(times) = times.filter(|_| tab.keys().all(|k| k == "land" || k == "height")) else {
                bail!("{bad}");
            };
            let h = At { tab, at: "hops".into() }.within("height", 0.07, 0.0, 0.5)?;
            land = times.iter().map(|t| Ok((num(t, "hops.land", None, None)?, h))).collect::<Result<_>>()?;
        }
        Some(Value::Array(list)) => {
            for (i, h) in list.iter().enumerate() {
                let Some(tab) = h.as_table().filter(|h| h.contains_key("t")) else {
                    bail!("marionette.hops[{i}]: a table {{t, height, land}}");
                };
                let h = At { tab, at: format!("hops[{i}]") };
                let e = (h.t("t")?, h.within("height", 0.07, 0.0, 0.5)?);
                if h.get("land").is_some_and(truthy) { &mut land } else { &mut top }.push(e);
            }
        }
        Some(_) => bail!("{bad}"),
    }
    land.sort_by(|a, b| np::order(a.0, b.0).then(np::order(a.1, b.1)));
    Ok((top, land))
}

/// `slack` in time order (one table or a list of them). ON `t` the threads are let go from above; `up` is when they are
/// drawn tight again: a clip second (all of them), or a table {thread = second} (one after another: without `threads`, its
/// threads are the ones it names). A standing puppet's: refused with the keys that move her in the world or set her free.
fn slack(v: Option<&Value>, p: &Plan) -> Result<Vec<Slack>> {
    let list = match v.filter(|v| truthy(v)) {
        None => return Ok(Vec::new()),
        Some(Value::Array(a)) => a.as_slice(),
        Some(v @ Value::Table(_)) => std::slice::from_ref(v),
        Some(_) => bail!("marionette.slack: a table {{t, up, threads, give, hang}} or a list of them"),
    };
    if p.world.on || p.world.free {
        bail!(
            "marionette.slack lets a standing puppet's threads go and draws them tight again: not with the keys that move \
             her in the world ({}) or set her free",
            WORLD_KEYS.join(", ")
        );
    }
    let mut out: Vec<Slack> = Vec::new();
    for (i, e) in list.iter().enumerate() {
        let at = format!("slack[{i}]");
        let e = At::new(e, at.as_str(), &SLACK_KEYS, &["t", "up"])?;
        let t = e.t("t")?;
        if t <= p.from {
            bail!("marionette.{at}.t = {}: a thread goes slack after it is on her (from = {})", t.repr(), p.from.repr());
        }
        let up = &e.tab["up"];
        let names = match (e.get("threads"), up) {
            (Some(v), _) => threads(v, &at)?,
            (None, Value::Table(up)) => up.keys().map(|k| thread(k, &at)).collect::<Result<_>>()?,
            _ => PARTS.to_vec(),
        };
        let ups: Vec<(Part, f64)> = match up {
            Value::Table(up) => {
                if up.len() != names.len() || names.iter().any(|n| !up.contains_key(n.name())) {
                    let names: Vec<&str> = names.iter().map(|n| n.name()).collect();
                    bail!(
                        "marionette.{at}.up: a clip second, or a table with a second for each of its threads ({})",
                        names.join(", ")
                    );
                }
                let one = |n: &Part| Ok((*n, num(&up[n.name()], &format!("{at}.up.{}", n.name()), None, None)?));
                names.iter().map(one).collect::<Result<_>>()?
            }
            v => {
                let u = num(v, &e.name("up"), None, None)?;
                names.iter().map(|n| (*n, u)).collect()
            }
        };
        for &(th, u) in &ups {
            let name = th.name();
            if u < t + LET + TAKE {
                bail!(
                    "marionette.{at}.up: the {name} thread is drawn tight at {}, at least {} s after it is let go ({})",
                    u.repr(),
                    g(LET + TAKE),
                    t.repr()
                );
            }
            if p.cut_time(th) < u {
                bail!(
                    "marionette.{at}: the {name} thread is cut at {}, before it is drawn tight ({})",
                    p.cut_time(th).repr(),
                    u.repr()
                );
            }
        }
        let mut hang = SLACK_HANG;
        if let Some(v) = e.get("hang").filter(|v| truthy(v)) {
            let bad = || {
                anyhow!(
                    "marionette.{at}.hang: a table {{L = [x, y, z], R = [x, y, z]}} (m, her frame: where a hand let go \
                     hangs from where it played)"
                )
            };
            for (k, v) in v.as_table().ok_or_else(bad)? {
                let side = Side::parse(k).ok_or_else(bad)?;
                hang[side as usize] = triple(v).ok_or_else(bad)?;
            }
        }
        let drop = match e.get("drop") {
            None => true,
            Some(Value::Boolean(b)) => *b,
            Some(_) => bail!(
                "marionette.{at}.drop: true (her hands drop off what they play) or false (they keep to their own keys, only \
                 the threads hang)"
            ),
        };
        let seen = e.opt("seen", f64::NEG_INFINITY, f64::INFINITY)?;
        let first = ups.iter().map(|u| u.1).fold(f64::INFINITY, f64::min);
        if let Some(seen) = seen.filter(|s| !(t <= *s && *s < first - TAKE)) {
            bail!(
                "marionette.{at}.seen = {}: the threads are seen let go from `t` ({}) on, before they are drawn tight ({})",
                seen.repr(),
                t.repr(),
                first.repr()
            );
        }
        out.push(Slack {
            t,
            up: ups,
            give: e.within("give", SLACK_GIVE, 0.0, 2.0)?,
            hang,
            drop,
            sink: e.within("sink", SAG_DIP, 0.0, 0.3)?,
            curl: e.within("curl", 0.0, 0.0, 1.0)?,
            seen,
        });
    }
    out.sort_by(|a, b| np::order(a.t, b.t));
    for w in out.windows(2) {
        let mut both: Vec<(Part, f64)> = w[0].up.iter().filter(|u| w[1].up_of(u.0).is_some()).copied().collect();
        both.sort_by_key(|u| u.0.name());
        if let Some((th, up)) = both.into_iter().find(|u| w[1].t < u.1) {
            bail!(
                "marionette.slack: the {} thread is let go again at {} before it is drawn tight ({})",
                th.name(),
                w[1].t.repr(),
                up.repr()
            );
        }
    }
    Ok(out)
}

/// The keys that move her in the world, checked; `on` whether any is given (then her root is keyed: she can lie, be flown,
/// fall and land).
fn world(spec: &toml::Table, p: &Plan) -> Result<World> {
    let given = |k: &str| spec.get(k).filter(|v| truthy(v));
    let mut w = World {
        on: WORLD_KEYS.iter().any(|k| spec.contains_key(*k)),
        lie: keys_of(spec, "lie", "keys [[t, deg], ...] (-90 on her back, face up; 90 on her front)")?,
        ..World::default()
    };
    if let Some(v) = given("float") {
        let t = At::new(v, "float", &FLOAT_KEYS, &[])?;
        let (from, to) = t.window()?;
        w.float = Some(Float {
            from,
            to,
            bob: t.within("bob", 0.02, 0.0, 0.2)?,
            period: t.within("period", 3.2, 0.5, 30.0)?,
            dips: t.times("dips")?,
            dip: t.within("dip", 0.012, 0.0, 0.2)?,
            ease: t.within("ease", 0.8, 0.05, 5.0)?,
        });
    }
    if let Some(v) = given("kicks") {
        let t = At::new(v, "kicks", &KICKS_KEYS, &[])?;
        let (from, to) = t.window()?;
        w.kicks = Some(Kicks {
            from,
            to,
            period: t.within("period", 2.4, 0.6, 20.0)?,
            height: t.within("height", 0.07, 0.0, 0.3)?,
            first: t.side("first", Side::L)?,
            wander: t.within("wander", 0.25, 0.0, 0.6)?,
            seed: t.num("seed", 0.0)? as i64,
        });
    }
    w.arms = match spec.get("arms") {
        None => Arms::Shoulders,
        Some(v) => match v.as_str() {
            Some("shoulders") => Arms::Shoulders,
            Some("chest") => Arms::Chest,
            Some("guitar") => Arms::Guitar,
            _ => bail!(
                "marionette.arms = {}: one of {} (where her wrists are held while she lies on her back; \"guitar\": her \
                 hands stay on the guitar she wears)",
                v.repr(),
                ARMS.repr()
            ),
        },
    };
    let reach = match given("reach") {
        None => &[][..],
        Some(Value::Array(a)) => a.as_slice(),
        Some(v @ Value::Table(_)) => std::slice::from_ref(v),
        Some(_) => bail!("marionette.reach: a list [{{from, to, at}}]"),
    };
    for (i, r) in reach.iter().enumerate() {
        let t = At::new(r, format!("reach[{i}]"), &REACH_KEYS, &["from", "to", "at"])?;
        let (from, to) = t.window()?;
        w.reach.push(Reach { from, to, at: t.tab["at"].clone(), ease: t.within("ease", 0.3, 0.05, 3.0)? });
    }
    if let Some(v) = given("swim") {
        let t = At::new(v, "swim", &SWIM_KEYS, &[])?;
        let (from, to) = t.window()?;
        w.swim = Some(Swim {
            from,
            to,
            period: t.within("period", 0.8, 0.3, 5.0)?,
            stroke: t.within("stroke", 0.2, 0.0, 0.5)?,
            kick: t.within("kick", 0.08, 0.0, 0.3)?,
            first: t.side("first", Side::L)?,
        });
    }
    if let Some(v) = given("release") {
        let r = At::new(v, "release", &RELEASE_KEYS, &["t"])?;
        let t = r.t("t")?;
        if t <= p.from {
            bail!("marionette.release.t = {}: the control is let go after the threads are on her", t.repr());
        }
        w.release = Some(Release {
            t,
            tumble: r.num("tumble", 0.0)?,
            spin: r.num("spin", 240.0)?,
            terminal: r.within("terminal", 4.0, 0.5, 60.0)?,
        });
    }
    if let Some(v) = given("land") {
        let l = At::new(v, "land", &LAND_KEYS, &["t", "at"])?;
        let t = l.t("t")?;
        if w.release.as_ref().is_none_or(|r| t < r.t + 0.6) {
            bail!("marionette.land.t = {}: she lands from a fall, at least 0.6 s after `release`", t.repr());
        }
        w.land = Some(Land {
            t,
            at: l.tab["at"].clone(),
            give: l.within("give", 0.1, 0.0, 0.4)?,
            radius: l.within("radius", 0.4, 0.0, 50.0)?,
            clatter: l.within("clatter", 0.35, 0.1, 2.0)?,
            speed: l.within("speed", 2.5, 0.2, 20.0)?,
            approach: l.within("approach", 0.6, 0.1, 3.0)?,
        });
    }
    if let Some(v) = given("yank") {
        let y = At::new(v, "yank", &YANK_KEYS, &["t"])?;
        let t = y.t("t")?;
        if w.land.as_ref().is_none_or(|l| t <= l.t + 0.1) {
            bail!(
                "marionette.yank.t = {}: she is yanked by her head thread from where she landed: after `land`",
                t.repr()
            );
        }
        let v = y.vec("v", [0.6, 0.0, 7.0]);
        w.yank = Some(Yank {
            t,
            v: v.ok_or_else(|| anyhow!("marionette.yank.v: [x, y, z] m/s (her frame)"))?,
            at: y.within("at", 0.6, 0.05, 0.95)?,
        });
    }
    if let Some(v) = given("knot") {
        let k = At::new(v, "knot", &KNOT_KEYS, &["t"])?;
        let t = k.t("t")?;
        let after = [
            Some(p.from),
            p.cuts.iter().map(|c| c.t).reduce(f64::max),
            w.release.as_ref().map(|r| r.t),
            w.land.as_ref().map(|l| l.t),
            w.yank.as_ref().map(|y| y.t + 1.2),
        ];
        let last = after.into_iter().flatten().fold(f64::NEG_INFINITY, f64::max);
        if t <= last {
            bail!(
                "marionette.knot.t = {}: her threads are knotted on again after the last cut, the fall and the yank \
                 (after {})",
                t.repr(),
                last.repr()
            );
        }
        w.knot = Some(Knot {
            t,
            swing: k.within("swing", 8.0, 0.0, 45.0)?,
            loop_s: k.opt("loop", t, f64::INFINITY)?,
        });
    }
    free(spec, &mut w)?;
    Ok(w)
}

/// Seconds from `a` on to `b` (around the loop when the clip loops).
fn ahead(a: f64, b: f64, clip: Option<f64>) -> f64 {
    clip.map_or(b - a, |clip| np::py_mod(b - a, clip))
}

/// The keys of a marionette set free and the clip's `loop`, checked, into `w` (`free` whether any is given; then `on` too:
/// her root is keyed).
fn free(spec: &toml::Table, w: &mut World) -> Result<()> {
    let has = |k: &&str| spec.contains_key(*k);
    w.free = FREE_KEYS.iter().any(|k| has(&k));
    w.loop_s = spec.get("loop").map(|v| num(v, "loop", Some(0.5), None)).transpose()?;
    if !w.free {
        return Ok(());
    }
    let lying: Vec<&str> =
        ["lie", "float", "kicks", "reach", "swim", "release", "land", "yank"].into_iter().filter(has).collect();
    if !lying.is_empty() {
        let set: Vec<&str> = FREE_KEYS.into_iter().filter(has).collect();
        bail!(
            "marionette: {} lay her down or fly her by the control, and {} seat her and set her free: give one or the other",
            lying.join(", "),
            set.join(", ")
        );
    }
    w.on = true;
    let clip = w.loop_s;
    let Some(seat) = spec.get("seat") else {
        bail!("marionette: a marionette set free has her place on a seat: give `seat = \"<prop>:<seat>\"`");
    };
    w.seat = Some(match seat {
        Value::String(at) => Seat { at: at.clone(), knees: 0.0, close: 0.0, part: 1.0 },
        v => {
            let t = At::new(v, "seat", &SEAT_KEYS, &["at"])?;
            Seat {
                at: t.tab["at"].as_str().map_or_else(|| t.tab["at"].repr(), String::from),
                knees: t.within("knees", 0.0, -40.0, 40.0)?,
                close: t.within("close", 0.0, 0.0, 0.08)?,
                part: t.within("part", 1.0, 0.0, 10.0)?,
            }
        }
    });
    if let Some(v) = spec.get("snip") {
        let s = At::new(v, "snip", &SNIP_KEYS, &["t"])?;
        let away = s.vec("away", [0.0, 0.25, 9.0]);
        let away =
            away.ok_or_else(|| anyhow!("marionette.snip.away: [x, y, z] m/s the control is dropped with (her frame)"))?;
        let let_go = s.within("let", 0.12, 0.0, 2.0)?;
        w.snip = Some(Snip { t: s.t("t")?, let_go, away, drop: s.within("drop", let_go, 0.0, 2.0)? });
    }
    for key in ["gather", "scissors"] {
        let Some(v) = spec.get(key) else { continue };
        let gather = key == "gather";
        let e = if gather {
            At::new(v, key, &GATHER_KEYS, &["t"])?
        } else {
            At::new(v, key, &SCISSORS_KEYS, &["t", "prop"])?
        };
        let Some(snip) = &w.snip else {
            let what = if gather { "gather the threads" } else { "bring the scissors" };
            bail!("marionette.{key}: there is no `snip` to {what} for");
        };
        let side = e.side("side", if gather { Side::L } else { Side::R })?;
        let (t, dur) = (e.t("t")?, e.within("dur", 0.4, 0.15, 3.0)?);
        if ahead(t + dur, snip.t, clip) < 0.0 || ahead(t, snip.t, clip) < dur {
            bail!(
                "marionette.{key}: from {} it takes {} s and is done before the snip ({})",
                t.repr(),
                dur.repr(),
                snip.t.repr()
            );
        }
        if gather {
            let at = e.vec("at", [0.14, -0.04, 0.14]).ok_or_else(|| {
                anyhow!("marionette.gather.at: [x, y, z] m from her crown, her frame (her left, behind, up)")
            })?;
            w.gather = Some(Gather { t, dur, side, at });
        } else {
            let prop = &e.tab["prop"];
            w.scissors = Some(Scissors { t, dur, side, prop: prop.as_str().map_or_else(|| prop.repr(), String::from) });
        }
    }
    if let (Some(g), Some(s)) = (&w.gather, &w.scissors) {
        if g.side == s.side {
            bail!("marionette: the scissors are in the hand that does not hold the bundle (`side`)");
        }
    }
    if let Some(v) = spec.get("ascend") {
        let a = At::new(v, "ascend", &ASCEND_KEYS, &[])?;
        let Some(snip) = &w.snip else {
            bail!("marionette.ascend: she floats up once her threads are cut: give a `snip`");
        };
        let t = a.num("t", snip.t)?;
        if ahead(snip.t, t, clip) > 1.0 || (clip.is_none() && t < snip.t) {
            bail!("marionette.ascend.t = {}: at the snip ({}) or within a second after", t.repr(), snip.t.repr());
        }
        w.ascend = Some(Ascend {
            t,
            height: a.within("height", 1.2, 0.05, 20.0)?,
            by: match a.get("by") {
                Some(_) => a.within("by", 0.0, t + 0.2, f64::INFINITY)?,
                None => t + 1.0,
            },
            stop: a.opt("stop", 0.1, 100.0)?,
            turn: a.within("turn", 25.0, -360.0, 360.0)?,
        });
    }
    if let Some(v) = spec.get("haul") {
        let h = At::new(v, "haul", &HAUL_KEYS, &["t", "to"])?;
        let (t, to) = (h.t("t")?, h.t("to")?);
        if to <= t + 0.3 {
            bail!("marionette.haul: to = {} after t = {}", to.repr(), t.repr());
        }
        if w.snip.is_none() {
            bail!("marionette.haul: a hand hauls her in by the tails a `snip` left on her: give one");
        }
        let tugs = h.times("tugs")?;
        if tugs.iter().any(|x| !(t < *x && *x < to)) {
            bail!("marionette.haul.tugs: each between t ({}) and to ({})", t.repr(), to.repr());
        }
        let Some(at) = h.vec("at", [0.0, -0.3, -1.6]).filter(|at| at[2] <= -0.5) else {
            bail!(
                "marionette.haul.at: [x, y, z] m from her hips where the hand holds the ends (her frame, below her: z under \
                 -0.5)"
            );
        };
        let Some(knot) = &w.knot else {
            bail!(
                "marionette.haul: let go at `to`, she falls into her seat and lands ON the `knot` (every thread on her \
                 again): give one"
            );
        };
        let fall = ahead(to, knot.t, clip);
        if !(0.25..=3.0).contains(&fall) {
            bail!(
                "marionette.haul.to = {}: she falls from there into her seat, landing ON the knot ({}): 0.25 .. 3 s before it",
                to.repr(),
                knot.t.repr()
            );
        }
        w.haul = Some(Haul {
            t,
            to,
            tugs,
            at,
            fall,
            drop: h.within("drop", 0.35, 0.0, 3.0)?,
            speed: h.within("speed", 1.0, 0.0, 10.0)?,
            face: h.within("face", 0.0, -180.0, 180.0)?,
            jolt: h.within("jolt", 0.3, 0.0, 2.0)?,
        });
    }
    w.crossed = keys_of(spec, "crossed", "windows [[from, to], ...] (clip seconds) her arms are crossed")?;
    if w.crossed.iter().any(|c| c[1] <= c[0]) {
        bail!("marionette.crossed: each window's `to` after its `from`");
    }
    Ok(())
}
