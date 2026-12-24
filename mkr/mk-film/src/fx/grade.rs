//! How a clip is coloured: through ramps of the palette by its luma (one map, or a cool and a warm one by its warmth), or in
//! its own colours (a true-colour grade); and how it is laid in the frame (a view keyed in time).

use anyhow::{Result, bail};
use mk_base::np;
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr};
use mk_base::tween::{Ease, clamp01};
use serde::Deserialize;
use serde_json::{Value, json};

use super::chk::{self, Any, Ge, In, Map, Table, num};
use super::parts::{Affine, Rgb};

/// A true-colour grade eases into its floor over this many times the floor.
pub const TOE: f64 = 1.6;
pub const TRUE: &[&str] = &["floor", "saturation", "gamma", "gain"];
const BY_WARMTH: &[&str] = &["cool", "warm", "lean", "warmth"];
/// How much warmer than its neutral a pixel is before it is all the warm ramp's.
const WARMTH: f64 = 2.2;

/// A grade by warmth's own ramps: `[[u, colour], ...]`, dark to light.
pub fn ramp_of(name: &str) -> Value {
    if name == "cool" {
        json!([[0.0, "text"], [0.28, "pine"], [0.55, "foam"], [0.8, "foam:surface:0.6"], [1.0, "surface"]])
    } else {
        json!([[0.0, "text"], [0.25, "love"], [0.5, "rose"], [0.75, "gold:surface:0.45"], [1.0, "surface"]])
    }
}

/// Colours placed along the luma, dark to light.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Ramp {
    pub colors: Vec<Rgb>,
    pub at: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct True {
    pub floor: Rgb,
    pub saturation: f64,
    pub gamma: f64,
    pub gain: Rgb,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Grade {
    #[serde(rename = "true")]
    pub own: Option<True>,
    pub map: Option<Vec<Rgb>>,
    pub lumas: Option<Vec<f64>>,
    /// Percentiles of the luma the ramps are stretched over.
    pub stretch: Option<[f64; 2]>,
    /// The clip second those are measured at.
    pub at: Option<f64>,
    pub soften: f64,
    pub cool: Option<Ramp>,
    pub warm: Option<Ramp>,
    pub lean: Option<f64>,
    pub warmth: Option<f64>,
}

/// `v` over its `defaults` (whose keys are what it may give, with those `required`).
pub fn table(v: &Value, defaults: Value, what: &str, name: &str, required: &[&str]) -> Result<Map> {
    let mut known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).chain(required.iter().copied()).collect();
    known.sort_unstable();
    known.dedup();
    let Some(m) = v.as_object() else {
        bail!("{what}: {name} = {}: expected a table ({{{}}})", v.repr(), known.join(", "));
    };
    if let Some(e) = chk::extra(m, &known) {
        bail!("{what}: {name}: unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    let lack: Vec<String> = required.iter().filter(|k| m.get(**k).is_none_or(Value::is_null)).map(|k| format!("`{k}`")).collect();
    if !lack.is_empty() {
        bail!("{what}: {name} needs {}", lack.join(", "));
    }
    Ok(chk::over(defaults.clone(), m))
}

fn given(v: &Map, k: &str) -> bool {
    v.get(k).is_some_and(|x| !x.is_null())
}

fn list(m: &Value) -> Option<&Vec<Value>> {
    m.as_array().filter(|a| (2..=8).contains(&a.len()))
}

/// A map of colours, dark to light, and the lumas they stand at where those are given.
pub fn ramp(m: &Value, lumas: &Value, pal: &Palette, what: &str, name: &str) -> Result<(Vec<Rgb>, Option<Vec<f64>>)> {
    let Some(cols) = list(m) else {
        bail!("{what}: {name} map = {}: 2 to 8 colours, dark to light (palette slots)", m.repr());
    };
    let cs = cols.iter().map(|c| chk::colour(c, pal, &format!("{what} {name} map"))).collect::<Result<Vec<_>>>()?;
    if lumas.is_null() {
        return Ok((cs, None));
    }
    let Some(ls) = lumas.as_array().filter(|a| a.len() == cs.len()) else {
        bail!("{what}: {name} lumas = {}: one luma (0..1) for each of the map's {} colours", lumas.repr(), cs.len());
    };
    let at = ls.iter().map(|x| num(x, &format!("{what} {name} lumas"), In(0.0, 1.0))).collect::<Result<Vec<_>>>()?;
    if at.windows(2).any(|w| w[1] <= w[0]) {
        bail!("{what}: {name} lumas = {}: rising, as the map's colours go dark to light", lumas.repr());
    }
    Ok((cs, Some(at)))
}

/// A ramp of a grade by warmth: colours spread evenly, or each at its place `[u, colour]`.
pub fn ramp_by(m: &Value, pal: &Palette, what: &str, name: &str) -> Result<Value> {
    let fail = |s: &str| anyhow::anyhow!("{what}: grade {name} = {}: {s}", m.repr());
    let Some(cs) = list(m) else { return Err(fail("2 to 8 colours, dark to light, or [[u, colour], ...]")) };
    let pairs = cs.iter().filter(|c| c.is_array()).count();
    let col = |c: &Value| chk::colour(c, pal, &format!("{what} grade {name}"));
    let (at, cols) = if pairs == cs.len() {
        let two = cs.iter().filter_map(Value::as_array).map(|c| <&[Value; 2]>::try_from(c.as_slice()).ok()).collect::<Option<Vec<_>>>();
        let Some(two) = two else { return Err(fail("each [u, colour] (u 0..1 of the stretched luma)")) };
        let at = two.iter().map(|c| num(&c[0], &format!("{what} grade {name} u"), In(0.0, 1.0))).collect::<Result<Vec<_>>>()?;
        if at.windows(2).any(|w| w[1] <= w[0]) {
            return Err(fail("its u rising, as its colours go dark to light"));
        }
        (at, two.iter().map(|c| col(&c[1])).collect::<Result<Vec<_>>>()?)
    } else if pairs == 0 {
        (np::linspace(0.0, 1.0, cs.len()), cs.iter().map(col).collect::<Result<Vec<_>>>()?)
    } else {
        return Err(fail("all colours (spread evenly) or all [u, colour]"));
    };
    Ok(json!({"colors": cols, "at": at}))
}

/// `grade`: through one map, by warmth, or in the clip's own colours.
pub fn check(v: &Map, pal: &Palette, what: &str) -> Result<Value> {
    let defaults = json!({"map": ["text", "iris", "rose", "overlay", "surface"], "stretch": [1.0, 99.0], "at": null, "lumas": null,
                          "soften": 0.0, "cool": null, "warm": null, "lean": null, "warmth": null, "floor": null,
                          "saturation": null, "gamma": null, "gain": null});
    let g = table(&Value::Object(v.clone()), defaults, what, "grade", &[])?;
    let given = |k: &&str| given(v, k);
    let soften = |g: &Map| num(&g["soften"], &format!("{what} grade soften"), In(0.0, 0.05));
    if TRUE.iter().any(given) {
        let mut ramped: Vec<&str> = ["map", "lumas", "stretch", "at"].iter().chain(BY_WARMTH).copied().filter(|k| given(k)).collect();
        ramped.sort_unstable();
        if !ramped.is_empty() {
            bail!("{what}: grade: {} grade the clip through ramps, `floor`, `saturation`, `gamma` and `gain` keep its own colours (a \
                   true-colour grade): give one or the other", ramped.join(", "));
        }
        let own: Map = TRUE.iter().filter_map(|k| Some(((*k).to_owned(), v.get(*k)?.clone()))).collect();
        return Ok(json!({"true": true_grade(&own.into(), pal, &format!("{what} grade"))?, "map": null, "lumas": null, "stretch": null,
                         "at": null, "soften": soften(&g)?, "cool": null, "warm": null, "lean": null, "warmth": null}));
    }
    let [lo, hi] = chk::pair(&g["stretch"], &format!("{what} grade stretch"))?;
    if !(0.0 <= lo && lo < hi && hi <= 100.0) {
        bail!("{what}: grade stretch = {}: [low, high] percentiles of the luma, 0 <= low < high <= 100", g["stretch"].repr());
    }
    let at = if g["at"].is_null() { Value::Null } else { num(&g["at"], &format!("{what} grade at"), Ge(0.0))?.into() };
    let mut out = json!({"true": null, "map": null, "lumas": null, "stretch": [lo, hi], "at": at, "soften": soften(&g)?,
                         "cool": null, "warm": null, "lean": null, "warmth": null});
    if !BY_WARMTH.iter().any(given) {
        let (cols, lumas) = ramp(&g["map"], &g["lumas"], pal, what, "grade")?;
        (out["map"], out["lumas"]) = (json!(cols), json!(lumas));
        return Ok(out);
    }
    let one: Vec<&str> = ["lumas", "map"].into_iter().filter(|k| given(k)).collect();
    if !one.is_empty() {
        bail!("{what}: grade: {} make a grade of one map, `cool`, `warm`, `lean` and `warmth` a grade by warmth: give one or the \
               other", one.join(", "));
    }
    for k in ["cool", "warm"] {
        let own = if g[k].is_null() { ramp_of(k) } else { g[k].clone() };
        out[k] = ramp_by(&own, pal, what, k)?;
    }
    for (k, v, lim) in [("lean", 0.0, In(-1.0, 1.0)), ("warmth", WARMTH, In(0.0, 20.0))] {
        out[k] = if g[k].is_null() { v } else { num(&g[k], &format!("{what} grade {k}"), lim)? }.into();
    }
    Ok(out)
}

/// A true-colour grade: the clip's own colours, their floor, saturation, gamma and gain.
pub fn true_grade(v: &Value, pal: &Palette, what: &str) -> Result<Value> {
    let none = Map::new();
    let Some(m) = (if v.is_null() { Some(&none) } else { v.as_object() }) else {
        bail!("{what} = {}: a table of a true-colour grade's keys ({})", v.repr(), TRUE.join(", "));
    };
    if let Some(e) = chk::extra(m, TRUE) {
        bail!("{what}: unknown keys {e} (a true-colour grade's: {})", TRUE.join(", "));
    }
    let own: Map = m.iter().filter(|(_, x)| !x.is_null()).map(|(k, x)| (k.clone(), x.clone())).collect();
    let mut g = Table { out: chk::over(json!({"floor": "#232136", "saturation": 1.0, "gamma": 1.0, "gain": 1.0}), &own), pal, what: what.into() };
    let gain = g.get("gain").clone();
    let all = [gain.clone(), gain.clone(), gain.clone()];
    let Some(gains) = (if chk::is_num(&gain) { Some(&all[..]) } else { gain.as_array().map(Vec::as_slice) }).filter(|a| a.len() == 3) else {
        bail!("{what} gain = {}: a number or [r, g, b]", gain.repr());
    };
    g.colour("floor")?;
    g.nums(&[("saturation", In(0.0, 4.0)), ("gamma", In(0.1, 10.0))])?;
    let gains = gains.iter().map(|x| num(x, &g.at("gain"), In(0.0, 16.0))).collect::<Result<Vec<_>>>()?;
    g.set("gain", json!(gains));
    Ok(g.out.into())
}

// ------------------------------------------------------------------------------------------------- where it is laid

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ViewEase {
    Inout,
    In,
    Out,
    Linear,
    Step,
}

/// A clip seen at `at` (fractions of it), the frame `height` (or `width`) of its heights tall (or wide), turned.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct View {
    pub t: f64,
    pub at: [f64; 2],
    pub height: Option<f64>,
    pub width: Option<f64>,
    pub turn: f64,
    pub ease: ViewEase,
}

pub fn view(v: &Value, what: &str) -> Result<Value> {
    if v.is_null() {
        return Ok(Value::Null);
    }
    let one = std::slice::from_ref(v);
    let keys = if v.is_object() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    let maps: Option<Vec<&Map>> = keys.iter().map(Value::as_object).collect();
    let Some(maps) = maps.filter(|m| !m.is_empty()) else {
        bail!("{what}: view = {}: a key or a list of {{t, at, height, width, turn, ease}}", v.repr());
    };
    let mut raw = Vec::with_capacity(maps.len());
    for k in &maps {
        if let Some(e) = chk::extra(k, &["t", "at", "height", "width", "turn", "ease"]) {
            bail!("{what}: view: unknown keys {e} (known: t, at, ease, height, turn, width)");
        }
        if !given(k, "t") && maps.len() > 1 {
            bail!("{what}: view: {} has no `t` (clip seconds)", Value::Object((*k).clone()).repr());
        }
        raw.push((num(k.get("t").unwrap_or(&json!(0.0)), &format!("{what} view t"), Any)?, *k));
    }
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    if raw.windows(2).any(|w| w[0].0 == w[1].0) {
        bail!("{what}: view: two keys at the same second");
    }
    let mut last = json!({"at": [0.5, 0.5], "height": 1.0, "width": null, "turn": 0.0, "ease": "inout"});
    let mut out = Vec::with_capacity(raw.len());
    for (t, k) in raw {
        for (c, x) in k.iter().filter(|(c, _)| *c != "t") {
            last[c] = x.clone();
        }
        match (k.contains_key("height"), k.contains_key("width")) {
            (true, false) => last["width"] = Value::Null,
            (false, true) => last["height"] = Value::Null,
            _ => {}
        }
        const EASES: &[&str] = &["inout", "in", "out", "linear", "step"];
        if !last["ease"].as_str().is_some_and(|e| EASES.contains(&e)) {
            bail!("{what}: view ease {} is none of {}", last["ease"].repr(), EASES.join(", "));
        }
        for c in ["height", "width"] {
            if !last[c].is_null() {
                last[c] = num(&last[c], &format!("{what} view {c}"), In(0.001, 100.0))?.into();
            }
        }
        if last["height"].is_null() && last["width"].is_null() {
            bail!("{what}: view: a key needs its `height` or `width` (table heights)");
        }
        let mut key = last.clone();
        key["t"] = t.into();
        key["at"] = json!(chk::pair(&last["at"], &format!("{what} view at"))?);
        key["turn"] = num(&last["turn"], &format!("{what} view turn"), Any)?.into();
        out.push(key);
    }
    Ok(out.into())
}

/// The view of a clip none is given for: whole, in the frame's middle.
const REST: View = View { t: 0.0, at: [0.5, 0.5], height: Some(1.0), width: None, turn: 0.0, ease: ViewEase::Inout };

/// The map that zooms `z` times, turns by `a` and puts point `q` at `p`.
pub fn similarity(p: [f64; 2], z: f64, a: f64, q: [f64; 2]) -> Affine {
    let (s, c) = a.sin_cos();
    let m = [[z * c, z * s], [z * -s, z * c]];
    std::array::from_fn(|i| [m[i][0], m[i][1], p[i] - (m[i][0] * q[0] + m[i][1] * q[1])])
}

fn middle(size: [f64; 2]) -> [f64; 2] {
    size.map(|n| (n - 1.0) / 2.0)
}

/// A map that lays a clip in the frame, as its zoom, its turn and the clip's pixel in the frame's middle.
type Pose = (f64, f64, [f64; 2]);

impl View {
    fn pose(&self, size: [f64; 2], clip: [f64; 2]) -> Pose {
        let aspect = size[0] / size[1];
        let tall = self.height.unwrap_or(0.0).max(self.width.unwrap_or(0.0) / aspect);
        (size[1] / (tall * clip[1]), self.turn.to_radians(), [self.at[0] * clip[0] - 0.5, self.at[1] * clip[1] - 0.5])
    }
}

/// Between two poses: the zoom and turn go evenly, and the point the closer one looks at goes evenly over the frame.
pub fn between((za, ta, qa): Pose, (zb, tb, qb): Pose, e: f64, size: [f64; 2]) -> Affine {
    let c = middle(size);
    let p = if zb >= za { qb } else { qa };
    let to = |m: Affine| m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2]);
    let (pa, pb) = (to(similarity(c, za, ta, qa)), to(similarity(c, zb, tb, qb)));
    similarity([pa[0] + (pb[0] - pa[0]) * e, pa[1] + (pb[1] - pa[1]) * e], za + (zb - za) * e, ta + (tb - ta) * e, p)
}

/// The map that lays a clip of `clip` px in a frame of `size` px at clip second `t`.
pub fn view_map(view: Option<&[View]>, t: f64, size: [f64; 2], clip: [f64; 2], half: f64) -> Affine {
    let view = view.unwrap_or(std::slice::from_ref(&REST));
    let whole = |v: &View| {
        let (z, a, q) = v.pose(size, clip);
        similarity(middle(size), z, a, q)
    };
    if t <= view[0].t || view.len() == 1 {
        return whole(&view[0]);
    }
    for w in view.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if b.ease == ViewEase::Step && b.t - half <= t && t < b.t {
            return view_map(Some(view), b.t, size, clip, half);
        }
        if t < b.t {
            let u = (t - a.t) / (b.t - a.t);
            let e = match b.ease {
                ViewEase::Step => f64::from(u >= 1.0),
                ViewEase::Linear => clamp01(u),
                ViewEase::In => Ease::In.at(u),
                ViewEase::Out => Ease::Out.at(u),
                ViewEase::Inout => Ease::InOut.at(u),
            };
            return between(a.pose(size, clip), b.pose(size, clip), e, size);
        }
    }
    whole(&view[view.len() - 1])
}
