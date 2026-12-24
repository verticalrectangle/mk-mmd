//! A sheet that is a table: a video seen from above, a cup on it with the coffee's own map and the picture inside, pads and
//! rings on the coffee, a camera over it, punches through the cup; and the pin that carries the figure's sticker along with
//! the video.

use anyhow::{Result, bail};
use mk_base::pyjson::{self, Repr};
use serde_json::{Value, json};

use super::chk::{self, Any, Chk, Ge, In, Map, Table, num};
use super::grade::{self, table};

pub const KEYS: &[&str] = &["clip", "in", "rate", "loop", "grade", "view", "cup", "inside", "touch", "pads", "rings", "drops", "track",
                            "punch", "lift", "smear", "pin"];
const NOT_ON_TABLE: &[&str] = &["hollows", "paper", "peel", "scribbles", "slap", "tapes"];

pub fn list(v: Option<&Value>) -> Vec<Value> {
    match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(v) => vec![v.clone()],
    }
}

fn some<'a>(m: &'a Map, k: &str) -> Option<&'a Value> {
    m.get(k).filter(|v| !v.is_null())
}

/// A table of its own keys within `what`, its messages named `{what} {name}`.
fn part<'a>(c: &Table<'a>, v: &Value, d: Value, what: &str, name: &str, required: &[&str]) -> Result<Table<'a>> {
    Ok(Table { out: table(v, d, what, name, required)?, pal: c.pal, what: format!("{what} {name}") })
}

/// The table's keys of a sheet; true when it is one (it has a `clip`).
pub fn check(c: &mut Chk) -> Result<bool> {
    if some(c.spec, "clip").is_none() {
        let mut given: Vec<&str> = KEYS[1..].iter().copied().filter(|k| some(c.spec, k).is_some()).collect();
        if !given.is_empty() {
            given.sort_unstable();
            return Err(c.fail(format_args!("{} belong to a table: give its `clip` (the video under it)", given.join(", "))));
        }
        for k in KEYS {
            c.set(k, Value::Null);
        }
        return Ok(false);
    }
    let paper: Vec<&str> = NOT_ON_TABLE.iter().copied().filter(|k| some(c.spec, k).is_some_and(|v| *v != json!(false))).collect();
    if !paper.is_empty() {
        return Err(c.fail(format_args!("{}: not on a table (its clip is the ground, and her sticker lands on it by a `touch`): leave them \
                                        out", paper.join(", "))));
    }
    for k in ["paper", "peel", "tapes", "scribbles"] {
        c.set(k, Value::Null);
    }
    c.set("hollows", json!([]));
    c.set("slap", json!([]));
    if c.str("clip").trim().is_empty() {
        return Err(c.fail(format_args!("clip = {}: a video file (project-relative or absolute) or an asset slug", c.repr("clip"))));
    }
    for (k, d) in [("in", json!(0.0)), ("rate", json!(1.0)), ("loop", json!(false))] {
        let v = c.spec.get(k).cloned().unwrap_or(d);
        c.set(k, v);
    }
    c.nums(&[("in", Ge(0.0)), ("rate", In(0.0, 16.0))])?;
    c.flag("loop", "")?;
    let what = c.what.clone();
    let none = json!({});
    let g = some(c.spec, "grade").unwrap_or(&none);
    let Some(gm) = g.as_object() else {
        return Err(c.fail(format_args!("grade = {}: expected a table ({{at, cool, floor, gain, gamma, lean, lumas, map, saturation, \
                                        soften, stretch, warm, warmth}})", g.repr())));
    };
    let grade = grade::check(gm, c.pal, &what)?;
    let view = grade::view(c.get("view"), &what)?;
    let cup = cup(c, &what)?;
    if !grade["lumas"].is_null()
        && (gm.contains_key("stretch") || gm.contains_key("at"))
        && (cup.is_null() || cup["map"].is_null() || !cup["lumas"].is_null())
    {
        return Err(c.fail("grade: `lumas` place the map's colours on the clip's own luma, so no map is spread over a measured `stretch` \
                           (or one at `at`): leave them out"));
    }
    if !grade["true"].is_null() && !cup.is_null() && !cup["map"].is_null() {
        return Err(c.fail("cup map: under a true-colour grade the coffee shows the clip's own colours too: leave out the cup's `map` and \
                           `lumas`"));
    }
    let inside = inside(c, &what)?;
    if !inside.is_null() && cup.is_null() {
        return Err(c.fail("inside: the cut's own frame lies in the cup: give the `cup`"));
    }
    let pads = list(c.spec.get("pads")).iter().enumerate().map(|(i, p)| pad(c, p, &format!("{what} pads[{i}]"))).collect::<Result<Vec<_>>>()?;
    let mut touch = list(c.spec.get("touch")).iter().map(|t| touch(c, t, &format!("{what} touch"))).collect::<Result<Vec<_>>>()?;
    by_t(&mut touch);
    if pads.is_empty() && touch.iter().any(|t| t["at"].is_null()) {
        return Err(c.fail("a touch without `at` lands on the first pad: give `pads`, or the touch's `at`"));
    }
    let rings = rings(c, &what)?;
    if !rings.is_null() && touch.is_empty() {
        return Err(c.fail("rings run out from a touch: give `touch`"));
    }
    if (!rings.is_null() || !pads.is_empty()) && cup.is_null() {
        return Err(c.fail("rings and pads float on the coffee: give the `cup`"));
    }
    let track = track(c, &what)?;
    let pin = pin(c, &what)?;
    let mut punch = list(c.spec.get("punch")).iter().map(|p| punch(c, p, &what)).collect::<Result<Vec<_>>>()?;
    by_t(&mut punch);
    if !punch.is_empty() && cup.is_null() {
        return Err(c.fail("a punch goes through the cup: give the `cup`"));
    }
    for w in punch.windows(2) {
        if window(&w[0]).1 > window(&w[1]).0 + 1e-9 {
            return Err(c.fail(format_args!("the punches at {} and {} s overlap", pyjson::g(sec(&w[0], "t")), pyjson::g(sec(&w[1], "t")))));
        }
    }
    if !c.is_none("lift") {
        c.keys("lift")?;
    }
    let smear = match some(c.spec, "smear") {
        None => Value::Null,
        Some(s) => super::sky::smear(c, s, &format!("{what} smear"), true)?,
    };
    if !smear.is_null() && c.num("from", Any)? + sec(&smear, "dur") > c.num("to", Any)? + 1e-9 {
        return Err(c.fail(format_args!("smear: {} s is longer than the table is on", pyjson::g(sec(&smear, "dur")))));
    }
    for (k, v) in [("grade", grade), ("view", view), ("cup", cup), ("inside", inside), ("pads", pads.into()), ("touch", touch.into()),
                   ("rings", rings), ("track", track), ("pin", pin), ("punch", punch.into()), ("smear", smear)] {
        c.set(k, v);
    }
    Ok(true)
}

fn sec(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(0.0)
}

fn by_t(v: &mut [Value]) {
    v.sort_by(|a, b| sec(a, "t").total_cmp(&sec(b, "t")));
}

/// The clip seconds a punch goes through the cup in.
fn window(p: &Value) -> (f64, f64) {
    let (t, dur) = (sec(p, "t"), sec(p, "dur"));
    if p["out"] == json!(true) { (t, t + dur) } else { (t - dur, t) }
}

fn cup(c: &Chk, what: &str) -> Result<Value> {
    let Some(v) = some(c.spec, "cup") else { return Ok(Value::Null) };
    let line = json!({"color": "surface", "width": 2.0, "alpha": 0.55});
    let mut s = part(c, v, json!({"line": line, "map": null, "lumas": null}), what, "cup", &["center", "radius"])?;
    let r = s.get("radius").clone();
    let [rx, ry] = chk::pair(&if chk::is_num(&r) { json!([r, r]) } else { r.clone() }, &s.at("radius"))?;
    if rx.min(ry) <= 0.0 {
        bail!("{what}: cup radius = {}: table heights, positive (or [across, down])", r.repr());
    }
    s.set("radius", json!([rx, ry]));
    let l = s.get("line").clone();
    if l.is_null() || l == json!(false) {
        s.set("line", Value::Null);
    } else {
        let mut l = part(c, &l, line, what, "cup line", &[])?;
        let col = chk::colour(l.get("color"), c.pal, &l.what)?;
        l.set("color", json!(col));
        l.nums(&[("width", In(0.0, 40.0)), ("alpha", In(0.0, 1.0))])?;
        s.set("line", l.out);
    }
    if s.is_none("map") {
        if !s.is_none("lumas") {
            bail!("{what}: cup lumas place the coffee's own `map`: give it");
        }
    } else {
        let (cols, lumas) = grade::ramp(s.get("map"), s.get("lumas"), c.pal, what, "cup")?;
        s.set("map", json!(cols));
        s.set("lumas", json!(lumas));
    }
    s.pair("center")?;
    Ok(s.out.into())
}

fn world(t: &Table, what: &str, name: &str) -> Result<()> {
    if t.str("point").trim().is_empty() {
        bail!("{what}: {name} point = {}: a world point (an `mk q` expression) that stays still", t.repr("point"));
    }
    Ok(())
}

fn inside(c: &Chk, what: &str) -> Result<Value> {
    let Some(v) = some(c.spec, "inside") else { return Ok(Value::Null) };
    let inner = json!({"color": "text", "alpha": 0.35, "width": 0.012, "offset": [0.008, 0.012]});
    let mut s = part(c, v, json!({"shadow": inner}), what, "inside", &["point", "at", "metre"])?;
    world(&s, what, "inside")?;
    let sh = s.get("shadow").clone();
    if sh.is_null() || sh == json!(false) {
        s.set("shadow", Value::Null);
    } else {
        let mut d = part(c, &sh, inner, what, "inside shadow", &[])?;
        let col = chk::colour(d.get("color"), c.pal, &d.what)?;
        d.set("color", json!(col));
        d.nums(&[("alpha", In(0.0, 1.0)), ("width", In(1e-4, 1.0))])?;
        d.pair("offset")?;
        s.set("shadow", d.out);
    }
    s.pair("at")?;
    s.num("metre", In(1e-5, 100.0))?;
    Ok(s.out.into())
}

fn touch(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let t = table(v, json!({"at": null, "dip": 0.05, "settle": 1.3}), what, "touch", &["t"])?;
    let mut t = Table { out: t, pal: c.pal, what: what.to_owned() };
    t.num("t", Any)?;
    if !t.is_none("at") {
        t.pair("at")?;
    }
    t.nums(&[("dip", In(0.0, 0.5)), ("settle", In(0.1, 10.0))])?;
    Ok(t.out.into())
}

fn pad(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let d = json!({"size": 0.1, "turn": 0.0, "notch": 36.0, "color": "pine", "light": "foam", "veins": true, "edge": 2.0, "seed": 1});
    let mut p = Table { out: table(v, d, what, "pad", &["at"])?, pal: c.pal, what: what.to_owned() };
    p.flag("veins", "")?;
    p.pair("at")?;
    p.nums(&[("size", In(0.001, 4.0)), ("turn", Any), ("notch", In(0.0, 120.0)), ("edge", In(0.0, 40.0))])?;
    p.colour("color")?;
    p.colour("light")?;
    p.seed()?;
    Ok(p.out.into())
}

fn rings(c: &Chk, what: &str) -> Result<Value> {
    let none = json!({});
    let v = match some(c.spec, "rings") {
        None | Some(Value::Bool(false)) => return Ok(Value::Null),
        Some(Value::Bool(true)) => &none,
        Some(v) => v,
    };
    let d = json!({"colors": ["text", "iris", "rose", "surface"], "size": 0.012, "speed": 0.09, "count": 3, "gap": 0.24, "life": 2.0,
                   "band": 3.0, "opacity": 0.45, "motif": "tie", "seed": 1});
    let mut r = part(c, v, d, what, "rings", &[])?;
    let Some(cs) = r.get("colors").as_array().filter(|a| (2..=4).contains(&a.len())).cloned() else {
        bail!("{what}: rings colors = {}: 2 to 4 colours (the drift's tones, by their luma)", r.repr("colors"));
    };
    if !matches!(r.str("motif"), "tie" | "wheel") {
        bail!("{what}: rings motif {} is none of tie, wheel", r.repr("motif"));
    }
    let w = r.at("colors");
    let cs = cs.iter().map(|v| chk::colour(v, c.pal, &w)).collect::<Result<Vec<_>>>()?;
    r.set("colors", json!(cs));
    r.nums(&[("size", In(1e-4, 1.0)), ("speed", In(1e-4, 10.0))])?;
    r.int("count", In(1.0, 12.0))?;
    r.nums(&[("gap", In(0.0, 10.0)), ("life", In(0.05, 20.0)), ("band", In(0.5, 40.0)), ("opacity", In(0.0, 1.0))])?;
    r.seed()?;
    Ok(r.out.into())
}

fn track(c: &Chk, what: &str) -> Result<Value> {
    let Some(v) = some(c.spec, "track") else { return Ok(Value::Null) };
    let mut t = part(c, v, json!({}), what, "track", &["point", "at", "metre"])?;
    if some(c.spec, "shot").is_none() {
        bail!("{what}: track follows the camera of the figure's plate: give its `shot`");
    }
    let placed: Vec<&str> = ["at", "height"].into_iter().filter(|k| some(c.spec, k).is_some()).collect();
    if !placed.is_empty() {
        bail!("{what}: {}: a tracked figure lies where `track` puts it (its `at`, `metre`)", placed.join(", "));
    }
    world(&t, what, "track")?;
    t.pair("at")?;
    t.num("metre", In(1e-5, 100.0))?;
    Ok(t.out.into())
}

fn punch(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let mut p = part(c, v, json!({"dur": 0.3, "out": false, "fade": 0.35}), what, "punch", &["t"])?;
    if !p.get("out").is_boolean() {
        bail!("{what}: punch out is true or false");
    }
    p.nums(&[("t", Any), ("dur", In(0.02, 10.0)), ("fade", In(0.0, 1.0))])?;
    Ok(p.out.into())
}

/// `[[x, y], ...]`, an outline on the table.
fn outline(v: &Value, what: &str) -> Result<Value> {
    let Some(a) = v.as_array().filter(|a| a.len() >= 3) else {
        bail!("{what} = {}: an outline is [[x, y], ...], three points or more (table fractions)", v.repr());
    };
    Ok(json!(a.iter().map(|q| chk::pair(q, what)).collect::<Result<Vec<_>>>()?))
}

/// The figure's sticker carried along a track of the video, its shadow on the ground there, what of the video is before it.
fn pin(c: &Chk, what: &str) -> Result<Value> {
    let Some(v) = some(c.spec, "pin") else { return Ok(Value::Null) };
    let p = table(v, json!({"shadow": null, "front": null}), what, "pin", &["track"])?;
    if some(c.spec, "objects").is_none() {
        bail!("{what}: pin carries the figure sticker: give its `objects`");
    }
    let w = format!("{what} pin");
    let shadows = list(p.get("shadow"));
    let fronts = list(p.get("front"));
    let shadows = shadows.iter().enumerate().map(|(i, s)| pin_shadow(c, s, &format!("{w} shadow[{i}]"))).collect::<Result<Vec<_>>>()?;
    let fronts = fronts.iter().enumerate().map(|(i, f)| pin_front(c, f, &format!("{w} front[{i}]"))).collect::<Result<Vec<_>>>()?;
    Ok(json!({"track": pin_track(&p["track"], &format!("{w} track"))?, "shadow": shadows, "front": fronts}))
}

fn pin_track(v: &Value, what: &str) -> Result<Vec<Vec<f64>>> {
    let rows: Option<Vec<&Vec<Value>>> = v.as_array().filter(|a| a.len() >= 2).and_then(|a| a.iter().map(Value::as_array).collect());
    let Some(rows) = rows else {
        bail!("{what} = {}: [[video second, x, y, scale, turn], ...] (or [[video second, x, y], ...]), two rows or more", v.repr());
    };
    let n = rows[0].len();
    if !matches!(n, 3 | 5) || rows.iter().any(|r| r.len() != n) {
        bail!("{what}: every row is [video second, x, y] or every row [video second, x, y, scale, turn]");
    }
    let mut out = rows.iter().map(|r| r.iter().map(|x| num(x, what, Any)).collect()).collect::<Result<Vec<Vec<f64>>>>()?;
    if n == 3 {
        out.iter_mut().for_each(|r| r.extend([1.0, 0.0]));
    }
    if out.windows(2).any(|w| w[1][0] <= w[0][0]) {
        bail!("{what}: a track's video seconds rise from row to row");
    }
    if out.iter().any(|r| r[3] <= 0.0) {
        bail!("{what}: a row's scale is positive (the picture's size against the track's own frame)");
    }
    Ok(out)
}

fn pin_shadow(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let d = json!({"at": null, "size": null, "turn": 0.0, "alpha": 0.45, "color": "text", "soft": 1.0, "on": null});
    let mut s = Table { out: table(v, d, what, "shadow", &["at", "size"])?, pal: c.pal, what: what.to_owned() };
    let size = s.pair("size")?;
    if size[0].min(size[1]) <= 0.0 {
        bail!("{what}: size = {}: [width, height] table heights, both positive", v["size"].repr());
    }
    if s.keys("alpha")?.iter().any(|k| !(0.0..=1.0).contains(&k[1])) {
        bail!("{what}: alpha = {}: 0..1, a number or [[t, alpha], ...]", v["alpha"].repr());
    }
    s.pair("at")?;
    s.num("turn", Any)?;
    s.colour("color")?;
    s.num("soft", In(0.05, 1.0))?;
    if !s.is_none("on") {
        let o = outline(s.get("on"), &s.at("on"))?;
        s.set("on", o);
    }
    Ok(s.out.into())
}

fn pin_front(c: &Chk, v: &Value, what: &str) -> Result<Value> {
    let mut f = Table { out: table(v, json!({"outline": null, "key": null, "soft": 1.0}), what, "front", &["outline"])?, pal: c.pal, what: what.to_owned() };
    if !f.is_none("key") {
        let mut k = part(c, f.get("key"), json!({"luma": null, "soft": 0.04}), what, "key", &["luma"])?;
        let given = k.repr("luma");
        let [lo, hi] = k.pair("luma")?;
        if !(0.0 <= lo && lo < hi && hi <= 1.0) {
            bail!("{what}: key luma = {given}: [low, high], 0 <= low < high <= 1");
        }
        k.num("soft", In(0.0, 0.5))?;
        f.set("key", k.out);
    }
    let o = outline(f.get("outline"), &f.at("outline"))?;
    f.set("outline", o);
    f.num("soft", In(0.0, 40.0))?;
    Ok(f.out.into())
}
