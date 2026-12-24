//! A shot's look: the flat silhouette, the flat vector look (fills, lines, a pencil's sketch, cut paper) and the
//! reflection in a window, read from a `[[shot]]` or a `[[medium]]` table; and which objects and materials it draws how.
//! Grade A. The scene and the bake keep these structs as they are written here.

use super::spec::*;
use anyhow::{Result, anyhow, bail};
use mk_base::palette::Palette;
use mk_base::pyjson::{self, Repr, float, g};
use mk_base::table::{self, Table};
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use toml::Value;

pub const STYLES: [&str; 2] = ["silhouette", "vector"];
const VECTOR_ONLY: [&str; 6] = ["tones", "materials", "lines", "sketch", "cutout", "light"];
const SILHOUETTE_ONLY: [&str; 5] = ["accent", "tint", "knockout", "grow", "samples"];
/// Toward the light: x right, y up, z toward a lens in front (the world's X, Z and -Y).
const LIGHT: [f64; 3] = [0.45, -0.35, 0.82];
/// The share of full light above which a pixel is lit, before the look's own `shadow`.
pub const LIGHT_FULL: f64 = 0.4;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Look {
    Silhouette(Silhouette),
    Vector(Box<Vector>),
    Reflection(Reflection),
}

impl Look {
    pub fn kind(&self) -> &'static str {
        match self {
            Look::Silhouette(_) => "silhouette",
            Look::Vector(_) => "vector",
            Look::Reflection(_) => "reflection",
        }
    }
}

/// A look per output, as the bake keeps it: no look is an empty table.
pub mod per_output {
    use super::*;

    pub fn serialize<S: Serializer>(v: &Named<Option<Look>>, s: S) -> Result<S::Ok, S::Error> {
        s.collect_map(v.iter().map(|(k, l)| (k, Slot(l.clone()))))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Named<Option<Look>>, D::Error> {
        Ok(ordered::deserialize::<Slot, D>(d)?.into_iter().map(|(k, s)| (k, s.0)).collect())
    }

    struct Slot(Option<Look>);

    impl Serialize for Slot {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            match &self.0 {
                Some(l) => l.serialize(s),
                None => s.collect_map(std::iter::empty::<((), ())>()),
            }
        }
    }

    impl<'de> Deserialize<'de> for Slot {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let v = serde_json::Value::deserialize(d)?;
            if v.as_object().is_none_or(|o| o.is_empty()) {
                return Ok(Slot(None));
            }
            serde_json::from_value(v).map(|l| Slot(Some(l))).map_err(serde::de::Error::custom)
        }
    }
}

/// A map kept in its written order.
pub(crate) mod ordered {
    use super::*;

    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(d: D) -> Result<Named<T>, D::Error> {
        struct V<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for V<T> {
            type Value = Named<T>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a table")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Named<T>, A::Error> {
                let mut out = Vec::new();
                while let Some(e) = m.next_entry()? {
                    out.push(e);
                }
                Ok(out)
            }
        }
        d.deserialize_map(V(PhantomData))
    }

    pub fn serialize<T: Serialize, S: Serializer>(v: &Named<T>, s: S) -> Result<S::Ok, S::Error> {
        as_map(v, s)
    }
}

// ================================================================================================= the silhouette
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Silhouette {
    pub colors: Roles,
    pub hide: Vec<String>,
    pub keep: Vec<String>,
    pub accent: Vec<String>,
    pub tint: Vec<Tint>,
    pub knockout: Option<Knockout>,
    pub samples: i64,
    pub grow: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Roles {
    pub background: Rgb,
    pub subject: Rgb,
    pub accent: Rgb,
}

/// The background moves toward `color` by `gain` times the custom property `prop` of an object, whole or as a bloom.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tint {
    pub object: String,
    pub prop: String,
    pub color: Rgb,
    pub gain: f64,
    pub glow: Option<Glow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Glow {
    pub at: [f64; 2],
    pub size: [f64; 2],
}

/// Type reversed out of the silhouette.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Knockout {
    pub objects: Vec<String>,
    pub color: Rgb,
}

/// The names of a `hide`, a `keep`, an `accent`: object names with wildcards, `@collection`, `prop:key`.
fn patterns(t: &Table, key: &str) -> Result<Vec<String>> {
    match t.get(key) {
        None => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(v) => v.as_array().and_then(|a| a.iter().map(|p| p.as_str().map(str::to_owned)).collect()).ok_or_else(|| {
            anyhow!("{key} = {}: expected a list of object name patterns ('name*', '@collection', 'prop:key')", v.repr())
        }),
    }
}

fn hue(v: Option<&Value>, default: &str, pal: &Palette) -> Result<Rgb> {
    Ok(six(match v {
        Some(v) => mk_base::colour::resolve_colour(v, pal)?,
        None => mk_base::colour::resolve_name(default, pal)?,
    }))
}

fn shift_pair(v: Option<&Value>, default: [f64; 2], what: &str) -> Result<[f64; 2]> {
    let Some(v) = v else { return Ok(default) };
    table::vector::<2>(v, "").map_err(|_| anyhow!("{what} = {}: expected [x, y] (fractions of the larger image side)", v.repr()))
}

fn tint(v: &Value, pal: &Palette) -> Result<Tint> {
    let Value::Table(tab) = v else { bail!("tint entry {}: expected {{object, prop, color, gain, glow}}", v.repr()) };
    let known = ["object", "prop", "color", "gain", "glow"];
    if tab.keys().any(|k| !known.contains(&k.as_str())) {
        bail!("tint entry: unknown keys {}", pyjson::sorted(tab.keys().filter(|k| !known.contains(&k.as_str()))));
    }
    if let Some(k) = ["object", "prop", "color"].into_iter().find(|k| !tab.contains_key(*k)) {
        bail!("tint entry {}: needs {k}", v.repr());
    }
    let t = Table::new(tab, "tint entry");
    let glow = match t.get("glow") {
        None => None,
        Some(Value::Table(g)) if g.keys().all(|k| k == "at" || k == "size") => {
            let glow = Glow {
                at: shift_pair(g.get("at"), [0.5, 0.5], "glow.at")?,
                size: shift_pair(g.get("size"), [1.0, 1.0], "glow.size")?,
            };
            if glow.size[0].min(glow.size[1]) <= 0.0 {
                bail!("tint glow size must be positive");
            }
            Some(glow)
        }
        Some(g) => bail!("tint glow {}: expected {{at = [x, y], size = [sx, sy]}}", g.repr()),
    };
    Ok(Tint {
        object: super::transition::plain(&tab["object"]),
        prop: super::transition::plain(&tab["prop"]),
        color: hue(tab.get("color"), "", pal)?,
        gain: t.f64("gain", 1.0)?,
        glow,
    })
}

/// A role table (`colors`), every key of it one of `roles`.
fn roles<'a>(v: Option<&'a Value>, roles: &[&str], what: &str) -> Result<Option<&'a toml::Table>> {
    match v {
        None => Ok(None),
        Some(Value::Table(t)) if t.keys().all(|k| roles.contains(&k.as_str())) => Ok(Some(t)),
        Some(v) if !table::truthy(v) => Ok(None),
        Some(v) => bail!("{what} = {}: expected a table with {}", v.repr(), roles.join(", ")),
    }
}

fn silhouette(t: &Table, pal: &Palette) -> Result<Silhouette> {
    let c = roles(t.get("colors"), &["background", "subject", "accent"], "colors")?;
    let of = |role: &str, default: &str| hue(c.and_then(|c| c.get(role)), default, pal);
    let colors = Roles { background: of("background", "base")?, subject: of("subject", "text")?, accent: of("accent", "surface")? };
    let samples = t.f64("samples", 16.0)?.trunc() as i64;
    if samples < 1 {
        bail!("samples must be at least 1");
    }
    let knockout = match t.get("knockout") {
        None => None,
        Some(Value::Table(k)) if k.contains_key("objects") && k.keys().all(|x| x == "objects" || x == "color") => {
            Some(Knockout { objects: patterns(&Table::new(k, "knockout"), "objects")?, color: hue(k.get("color"), "text", pal)? })
        }
        Some(k) => bail!("knockout = {}: expected {{objects = [patterns], color = slot}}", k.repr()),
    };
    let tints = match t.get("tint") {
        None => Vec::new(),
        Some(Value::Array(a)) => a.iter().map(|v| tint(v, pal)).collect::<Result<_>>()?,
        Some(v) => vec![tint(v, pal)?],
    };
    let grow = t.f64("grow", 1.0)?;
    if grow < 0.0 {
        bail!("grow must not be negative");
    }
    let (hide, keep, accent) = (patterns(t, "hide")?, patterns(t, "keep")?, patterns(t, "accent")?);
    Ok(Silhouette { colors, hide, keep, accent, tint: tints, knockout, samples, grow })
}

// ================================================================================================= the reflection
/// The world seen in a pane of glass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reflection {
    pub object: String,
    pub strength: f64,
    pub dim: f64,
    pub roughness: f64,
    pub tint: Option<Rgb>,
    pub probe: serde_json::Map<String, serde_json::Value>,
    pub hide: Vec<String>,
    pub only: Vec<String>,
    pub bend: bool,
    pub world: bool,
}

fn reflection(v: &Value, pal: &Palette) -> Result<Reflection> {
    let Some(tab) = v.as_table().filter(|t| t.contains_key("object")) else {
        bail!("reflection = {}: expected {{object = '<glass object>', strength, dim, roughness}}", v.repr());
    };
    let t = Table::new(tab, "reflection");
    t.only_sorted(&["object", "strength", "dim", "roughness", "tint", "probe", "hide", "only", "bend", "world"])?;
    let share = |k: &str, d: f64| -> Result<f64> {
        let x = t.f64(k, d)?;
        if (0.0..=1.0).contains(&x) { Ok(x) } else { bail!("reflection {k} = {}: expected 0..1", float(x)) }
    };
    let probe = match t.get("probe").map(pyjson::from_toml) {
        Some(serde_json::Value::Object(o)) => o,
        _ => serde_json::Map::new(),
    };
    Ok(Reflection {
        object: super::transition::plain(&tab["object"]),
        strength: share("strength", 0.5)?,
        dim: share("dim", 0.0)?,
        roughness: share("roughness", 0.0)?,
        tint: t.get("tint").map(|v| hue(Some(v), "", pal)).transpose()?,
        probe,
        hide: patterns(&t, "hide")?,
        only: patterns(&t, "only")?,
        bend: t.truthy("bend"),
        world: t.truthy("world"),
    })
}

// ================================================================================================= the vector look
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Vector {
    pub colors: Pens,
    /// The fills, by name, in their written order.
    #[serde(with = "ordered")]
    pub tones: Named<Tone>,
    /// What a ring turns the picture into.
    pub opposite: Option<Opposite>,
    pub materials: Vec<Rule>,
    /// The tone of a material no rule takes.
    pub default: String,
    pub lines: Lines,
    /// The share of the light under which a pixel is in shadow.
    pub shadow: f64,
    pub light: [f64; 3],
    pub sketch: Option<Sketch>,
    pub cutout: Option<Cutout>,
    pub hide: Vec<String>,
    pub keep: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pens {
    pub background: Rgb,
    pub line: Rgb,
    pub inner: Rgb,
}

/// Px at 1080 on the short side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lines {
    pub outline: f64,
    pub inner: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Tone {
    Flat { lit: Rgb },
    Lit { lit: Rgb, shade: Rgb },
    /// The model's own texture, its shadow side in `shade`.
    Cel { lit: Rgb, shade: Option<Rgb> },
    /// The texture's brightness in steps, each a colour.
    Drawn { colors: Vec<Rgb>, at: Vec<f64>, grey: f64 },
}

impl Tone {
    fn kind(&self) -> &'static str {
        match self {
            Tone::Flat { .. } => "flat",
            Tone::Lit { .. } => "lit",
            Tone::Cel { .. } => "cel",
            Tone::Drawn { .. } => "drawn",
        }
    }

    /// Whether it is drawn from the model's textures.
    pub fn textured(&self) -> bool {
        matches!(self, Tone::Cel { .. } | Tone::Drawn { .. })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Opposite {
    pub colors: Pens,
    #[serde(with = "ordered")]
    pub tones: Named<Tone>,
}

/// Which materials take a tone, and which piece of the picture they are.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rule {
    #[serde(rename = "match")]
    pub patterns: Vec<String>,
    pub tone: String,
    pub group: Option<String>,
    /// The words an error names it by.
    #[serde(rename = "where")]
    pub said: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearer: Option<f64>,
    #[serde(flatten)]
    pub scope: Scope,
}

/// The model a rule is for, and that model's materials once the scene is built.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scope {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
}

impl Scope {
    fn takes(&self, name: &str) -> bool {
        self.asset.is_none() || self.only.as_ref().is_some_and(|o| o.iter().any(|n| n == name))
    }
}

fn dense_hatch() -> f64 {
    2.0
}

fn dense_strokes() -> i64 {
    4
}

fn pencil() -> String {
    "pencil".to_owned()
}

/// Lines drawn by hand, again and again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sketch {
    pub paper: Rgb,
    pub ink: Rgb,
    pub boil: f64,
    pub fps: f64,
    pub grain: f64,
    pub hatch: f64,
    // what a look of an earlier build does not say is as it was then
    #[serde(default)]
    pub fill: f64,
    #[serde(default = "dense_hatch")]
    pub dense_hatch: f64,
    pub strokes: i64,
    pub seed: i64,
    #[serde(default = "pencil")]
    pub pen: String,
    #[serde(default)]
    pub inks: Option<Inks>,
    #[serde(default = "dense_strokes")]
    pub dense_strokes: i64,
    #[serde(default)]
    pub dense: Option<Vec<Hatched>>,
    #[serde(default)]
    pub bare: Option<Vec<Hatched>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Inks {
    /// "tones": each line in its own fill's colour.
    Word(String),
    Turns(Vec<Rgb>),
}

/// Materials a pencil hatches close, or leaves bare.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hatched {
    #[serde(rename = "match")]
    pub patterns: Vec<String>,
    #[serde(flatten)]
    pub scope: Scope,
}

/// The picture cut out of paper.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cutout {
    pub rough: f64,
    pub grain: f64,
    pub lift: f64,
    pub fps: f64,
    pub seed: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuck: Option<f64>,
    pub rim: Option<Trim>,
    pub shadow: Option<Drop>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trim {
    pub color: Rgb,
    pub width: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Drop {
    pub color: Rgb,
    pub offset: [f64; 2],
    pub blur: f64,
    pub alpha: f64,
}

fn tone(name: &str, v: &Value, pal: &Palette) -> Result<Tone> {
    let col = |v: &Value| hue(Some(v), "", pal);
    let Value::Table(t) = v else { return Ok(Tone::Flat { lit: col(v)? }) };
    let what = format!("vector tone {}", name.repr());
    let known: &[&str] = if t.contains_key("colors") {
        &["colors", "at", "grey"]
    } else if t.contains_key("texture") {
        &["texture", "shade"]
    } else {
        &["lit", "shade"]
    };
    if t.keys().any(|k| !known.contains(&k.as_str())) {
        bail!(
            "{what}: unknown keys {} (a tone is a colour, {{lit, shade}}, {{colors, at, grey}} or {{texture = true, shade}})",
            pyjson::sorted(t.keys().filter(|k| !known.contains(&k.as_str())))
        );
    }
    let shade = t.get("shade").map(col).transpose()?;
    if let Some(c) = t.get("colors") {
        let bad = || anyhow!("{what}: colors = [n colours] and at = [n - 1 brightness steps]");
        let none = Vec::new();
        let colors = c.as_array().filter(|c| c.len() >= 2).ok_or_else(bad)?;
        let steps = t.get("at").map_or(Some(&none), Value::as_array).filter(|a| a.len() == colors.len() - 1).ok_or_else(bad)?;
        let at = steps.iter().map(|v| table::number(v, &what)).collect::<Result<Vec<_>>>()?;
        if at.iter().any(|a| !(*a > 0.0 && *a < 1.0)) || !at.is_sorted() {
            bail!("{what}: at = {}: increasing brightness steps inside 0..1", at.repr());
        }
        let grey = t.get("grey").map_or(Ok(1.0), |v| table::number(v, format_args!("{what} grey")))?;
        if !(grey > 0.0 && grey <= 1.0) {
            bail!("{what}: grey = {}: a saturation in 0..1", float(grey));
        }
        return Ok(Tone::Drawn { colors: colors.iter().map(col).collect::<Result<_>>()?, at, grey });
    }
    if let Some(x) = t.get("texture") {
        if x.as_bool() != Some(true) {
            bail!("{what}: texture = {}: true (the model's own colours)", x.repr());
        }
        return Ok(Tone::Cel { lit: [1.0; 3], shade });
    }
    let Some(lit) = t.get("lit") else { bail!("{what}: needs lit (or colors, or texture)") };
    let lit = col(lit)?;
    Ok(shade.map_or(Tone::Flat { lit }, |shade| Tone::Lit { lit, shade }))
}

/// One name or a list of them, none of them missing.
fn matched(v: &Value) -> Option<Vec<String>> {
    match v {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(a) if !a.is_empty() => a.iter().map(|p| p.as_str().map(str::to_owned)).collect(),
        _ => None,
    }
}

fn names<T>(v: &Named<T>) -> String {
    v.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ")
}

fn rule(what: String, v: &Value, tones: &Named<Tone>) -> Result<Rule> {
    let known = ["match", "tone", "group", "asset", "nearer"];
    let t = v.as_table().filter(|t| {
        t.keys().all(|k| known.contains(&k.as_str())) && t.contains_key("match") && t.contains_key("tone")
    });
    let Some(t) = t else {
        bail!("{what} = {}: expected {{match = [material name patterns], tone, group, asset, nearer}}", v.repr());
    };
    let Some(patterns) = matched(&t["match"]) else {
        bail!("{what}: match = {}: expected material name patterns", t["match"].repr());
    };
    let tone = super::transition::plain(&t["tone"]);
    if find(tones, &tone).is_none() {
        bail!("{what}: tone {} is not one of the tones ({})", t["tone"].repr(), names(tones));
    }
    let nearer = match t.get("nearer") {
        None => None,
        Some(v) => Some(table::number(v, "").ok().filter(|x| x.is_finite()).ok_or_else(|| {
            anyhow!("{what}: nearer = {}: metres nearer the camera (negative: farther)", v.repr())
        })?),
    };
    let scope = scope(t, &what, "the slug of the model whose materials the rule is for")?;
    Ok(Rule { patterns, tone, group: t.get("group").map(super::transition::plain), said: what, nearer, scope })
}

fn scope(t: &toml::Table, what: &str, is: &str) -> Result<Scope> {
    match t.get("asset") {
        None => Ok(Scope::default()),
        Some(Value::String(s)) if !s.is_empty() => Ok(Scope { asset: Some(s.clone()), only: Some(Vec::new()) }),
        Some(v) => bail!("{what}: asset = {}: {is}", v.repr()),
    }
}

fn lines(v: Option<&Value>, said: &str, base: Lines) -> Result<Lines> {
    let Some(v) = v else { return Ok(base) };
    let Some(t) = v.as_table().filter(|t| t.keys().all(|k| k == "outline" || k == "inner")) else {
        bail!("{said} = {}: expected {{outline, inner}} (px at 1080)", v.repr());
    };
    let mut out = base;
    for (k, v) in t {
        let x = table::number(v, "").map_err(|_| anyhow!("{said}.{k} = {}: a width in px at 1080", v.repr()))?;
        if x < 0.0 {
            bail!("{said}.{k} must not be negative");
        }
        *(if k == "outline" { &mut out.outline } else { &mut out.inner }) = x;
    }
    Ok(out)
}

const SKETCH_KEYS: [&str; 15] = [
    "paper", "ink", "boil", "fps", "strokes", "grain", "hatch", "seed", "pen", "inks", "fill", "dense", "bare", "dense_hatch",
    "dense_strokes",
];

fn hatched(v: Option<&Value>, what: &str) -> Result<Option<Vec<Hatched>>> {
    let Some(v) = v else { return Ok(None) };
    let items = match v {
        Value::String(_) | Value::Table(_) => std::slice::from_ref(v),
        Value::Array(a) if !a.is_empty() => a,
        v => bail!("{what} = {}: expected material name patterns or {{match, asset}} tables", v.repr()),
    };
    let one = |r: &Value| -> Result<Hatched> {
        if let Value::String(s) = r {
            return Ok(Hatched { patterns: vec![s.clone()], scope: Scope::default() });
        }
        let t = r.as_table().filter(|t| t.contains_key("match") && t.keys().all(|k| k == "match" || k == "asset"));
        let Some(t) = t else {
            bail!("{what}: {}: a material name pattern or {{match = [patterns], asset = <slug>}}", r.repr());
        };
        let Some(patterns) = matched(&t["match"]) else {
            bail!("{what}: match = {}: expected material name patterns", t["match"].repr());
        };
        Ok(Hatched { patterns, scope: scope(t, what, "the slug of the model whose materials it takes")? })
    };
    items.iter().map(one).collect::<Result<_>>().map(Some)
}

/// `sketch = true` or a table over the film's own (`[vector] sketch`).
fn sketch(v: Option<&Value>, house: Option<&Value>, pal: &Palette) -> Result<Option<Sketch>> {
    let v = match v {
        None | Some(Value::Boolean(false)) => return Ok(None),
        Some(v) => v,
    };
    let known = SKETCH_KEYS.join(", ");
    let mut t = match house {
        None => toml::Table::new(),
        Some(Value::Table(h)) => h.clone(),
        Some(h) => bail!("[vector] sketch = {}: expected a table {{{known}}}", h.repr()),
    };
    match v {
        Value::Boolean(_) => {}
        Value::Table(own) => t.extend(own.iter().map(|(k, v)| (k.clone(), v.clone()))),
        v => bail!("sketch = {}: expected true or a table {{{known}}}", v.repr()),
    }
    Table::new(&t, "sketch").only(&SKETCH_KEYS)?;
    let crayon = t.get("pen").and_then(Value::as_str) == Some("crayon");
    let num = |k: &str, d: f64| {
        t.get(k).map_or(Ok(d), |v| table::number(v, "").map_err(|_| anyhow!("sketch: {k} = {} is not a number", v.repr())))
    };
    let (boil, fps) = (num("boil", 1.2)?, num("fps", 12.0)?);
    let grain = num("grain", if crayon { 0.8 } else { 0.35 })?;
    let (hatch, fill, dense_hatch) = (num("hatch", 0.0)?, num("fill", 0.0)?, num("dense_hatch", dense_hatch())?);
    if boil < 0.0 || hatch < 0.0 {
        bail!("sketch: boil and hatch are px at 1080, 0 or more");
    }
    if dense_hatch < 1.0 {
        bail!("sketch: dense_hatch = {}: px at 1080 between the close strokes, 1 or more", float(dense_hatch));
    }
    let count = |k: &str, d: i64, ok: &dyn Fn(i64) -> bool, is: &str| match t.get(k) {
        None => Ok(d),
        Some(Value::Integer(n)) if ok(*n) => Ok(*n),
        Some(v) => Err(anyhow!("sketch: {k} = {}: {is}", v.repr())),
    };
    let dense_strokes = count("dense_strokes", dense_strokes(), &|n| (1..=8).contains(&n), "how many passes hatch a dense material, 1 .. 8")?;
    let (dense, bare) = (hatched(t.get("dense"), "sketch dense")?, hatched(t.get("bare"), "sketch bare")?);
    if fps <= 0.0 {
        bail!("sketch: fps = {}: how many times a second the lines are drawn again, above 0", float(fps));
    }
    for (k, x) in [("grain", grain), ("fill", fill)] {
        if !(0.0..=1.0).contains(&x) {
            bail!("sketch: {k} = {}: a share in 0..1", float(x));
        }
    }
    let strokes = count("strokes", 2, &|n| (1..=4).contains(&n), "how many times each line is drawn, 1 .. 4")?;
    let seed = count("seed", 1, &|n| n >= 0, "a whole number, 0 or more")?;
    let pen = match t.get("pen") {
        None => "pencil",
        Some(v) => match v.as_str() {
            Some(p @ ("pencil" | "crayon")) => p,
            _ => bail!("sketch: pen = {} (known: pencil, crayon)", v.repr()),
        },
    };
    if !crayon && (t.contains_key("inks") || fill > 0.0) {
        bail!("sketch: inks and fill are a crayon's (pen = \"crayon\")");
    }
    let inks = match t.get("inks") {
        None => None,
        Some(Value::String(s)) if s == "tones" => Some(Inks::Word(s.clone())),
        Some(v @ Value::String(_)) => Some(Inks::Turns(vec![hue(Some(v), "", pal)?])),
        Some(Value::Array(a)) if !a.is_empty() => {
            Some(Inks::Turns(a.iter().map(|c| hue(Some(c), "", pal)).collect::<Result<_>>()?))
        }
        Some(v) => bail!("sketch: inks = {}: \"tones\", a colour or a list of them (one per line group in turn)", v.repr()),
    };
    Ok(Some(Sketch {
        paper: hue(t.get("paper"), "text", pal)?,
        ink: hue(t.get("ink"), "base", pal)?,
        boil,
        fps,
        grain,
        hatch,
        fill,
        dense_hatch,
        strokes,
        seed,
        pen: pen.to_owned(),
        inks,
        dense_strokes,
        dense,
        bare,
    }))
}

fn cutout(v: Option<&Value>, pal: &Palette) -> Result<Option<Cutout>> {
    let none = toml::Table::new();
    let known = ["rim", "shadow", "rough", "grain", "lift", "fps", "seed", "tuck"];
    let t = match v {
        None | Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Boolean(true)) => &none,
        Some(Value::Table(t)) => t,
        Some(v) => bail!("cutout = {}: expected true or a table {{{}}}", v.repr(), known.join(", ")),
    };
    Table::new(t, "cutout").only(&known)?;
    fn num(v: Option<&Value>, d: f64, what: &str, range: Option<(f64, f64)>) -> Result<f64> {
        let Some(v) = v else { return Ok(d) };
        let x = table::number(v, "").ok().filter(|x| x.is_finite());
        let x = x.ok_or_else(|| anyhow!("cutout: {what} = {} is not a number", v.repr()))?;
        match range {
            Some((lo, hi)) if x < lo || x > hi => {
                bail!("cutout: {what} = {} is out of range ({} .. {})", g(x), float(lo), float(hi))
            }
            _ => Ok(x),
        }
    }
    let seed = match t.get("seed") {
        None => 1,
        Some(Value::Integer(n)) if *n >= 0 => *n,
        Some(v) => bail!("cutout: seed = {}: a whole number, 0 or more", v.repr()),
    };
    let tuck = match t.get("tuck") {
        None | Some(Value::Boolean(false)) => None,
        Some(Value::Boolean(true)) => Some(0.01),
        v => Some(num(v, 0.0, "tuck", Some((0.0, 1.0)))?),
    };
    // a part of it: on by default, off, or a table of its own keys
    let part = |key: &str, keys: &[&str], form: &str| match t.get(key) {
        None | Some(Value::Boolean(true)) => Ok(Some(&none)),
        Some(Value::Boolean(false)) => Ok(None),
        Some(Value::Table(p)) if p.keys().all(|k| keys.contains(&k.as_str())) => Ok(Some(p)),
        Some(v) => Err(anyhow!("cutout: {key} = {}: expected false or {form}", v.repr())),
    };
    let rim = match part("rim", &["color", "width"], "{color, width} (px at 1080)")? {
        None => None,
        Some(r) => Some(Trim {
            color: hue(r.get("color"), "#FFFFFF", pal)?,
            width: num(r.get("width"), 10.0, "rim width", Some((0.0, 200.0)))?,
        }),
    };
    let shadow = match part("shadow", &["color", "offset", "blur", "alpha"], "{color, offset, blur, alpha}")? {
        None => None,
        Some(s) => {
            let offset = match s.get("offset") {
                None => [0.005, 0.008],
                Some(v) => match v.as_array().map(Vec::as_slice) {
                    Some([x, y]) => {
                        [num(Some(x), 0.0, "shadow offset", None)?, num(Some(y), 0.0, "shadow offset", None)?]
                    }
                    _ => bail!("cutout: shadow offset = {}: expected [dx, dy] in frame heights", v.repr()),
                },
            };
            Some(Drop {
                color: hue(s.get("color"), "#000000", pal)?,
                offset,
                blur: num(s.get("blur"), 5.0, "shadow blur", Some((0.0, 200.0)))?,
                alpha: num(s.get("alpha"), 0.35, "shadow alpha", Some((0.0, 1.0)))?,
            })
        }
    };
    Ok(Some(Cutout {
        rough: num(t.get("rough"), 1.6, "rough", Some((0.0, 40.0)))?,
        grain: num(t.get("grain"), 0.6, "grain", Some((0.0, 1.0)))?,
        lift: num(t.get("lift"), 3.0, "lift", Some((0.0, 40.0)))?,
        fps: num(t.get("fps"), 8.0, "fps", Some((0.0, 120.0)))?,
        seed,
        tuck,
        rim,
        shadow,
    }))
}

const PENS: [&str; 3] = ["background", "line", "inner"];

/// A shot's vector look over the film's own (`[vector]`).
fn vector(t: &Table, pal: &Palette, film: Option<&Value>) -> Result<Vector> {
    let none = toml::Table::new();
    let film = match film {
        None => &none,
        Some(Value::Table(f)) => f,
        Some(_) => bail!("[vector] must be a table"),
    };
    Table::new(film, "[vector]").only(&["colors", "tones", "materials", "lines", "shadow", "light", "opposite", "sketch"])?;
    let other: Vec<&str> = SILHOUETTE_ONLY.into_iter().filter(|k| t.has(k)).collect();
    if !other.is_empty() {
        bail!("{}: silhouette keys; a vector shot does not read them", other.join(", "));
    }
    let mut pens = toml::Table::new();
    pens.insert("background".into(), "base".into());
    pens.insert("line".into(), "text".into());
    for (said, c) in [("[vector] colors", film.get("colors")), ("colors", t.get("colors"))] {
        match c {
            None => {}
            Some(Value::Table(c)) if c.keys().all(|k| PENS.contains(&k.as_str())) => {
                pens.extend(c.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Some(c) => bail!("{said} = {}: expected a table with {}", c.repr(), PENS.join(", ")),
        }
    }
    if !pens.contains_key("inner") {
        pens.insert("inner".into(), pens["line"].clone());
    }
    let mut asked: Named<&Value> = Vec::new();
    let mut fill = toml::Table::new();
    fill.insert("lit".into(), "text".into());
    fill.insert("shade".into(), "subtle".into());
    let fill = Value::Table(fill);
    let given = film.get("tones").filter(|v| table::truthy(v));
    if given.is_none() {
        asked.push(("fill".into(), &fill));
    }
    for (said, v) in [("[vector] tones", given), ("tones", t.get("tones").filter(|v| table::truthy(v)))] {
        let Some(v) = v else { continue };
        let Value::Table(tones) = v else { bail!("{said} = {}: expected a table of tones", v.repr()) };
        for (name, v) in tones {
            match asked.iter_mut().find(|(n, _)| n == name) {
                Some(e) => e.1 = v,
                None => asked.push((name.clone(), v)),
            }
        }
    }
    let tones: Named<Tone> = asked.iter().map(|(n, v)| Ok((n.clone(), tone(n, v, pal)?))).collect::<Result<_>>()?;
    let rules = |v: Option<&'_ Value>, said: &str| -> Result<Vec<Value>> {
        match v {
            None => Ok(Vec::new()),
            Some(Value::Array(a)) => Ok(a.clone()),
            Some(v) if !table::truthy(v) => Ok(Vec::new()),
            Some(_) => bail!("{said}: expected a list of {{match, tone, group}}"),
        }
    };
    let theirs = rules(film.get("materials"), "[vector] materials")?;
    let own = rules(t.get("materials"), "materials")?;
    let base = lines(film.get("lines"), "[vector] lines", Lines { outline: 5.0, inner: 2.0 })?;
    let lines = lines(t.get("lines"), "lines", base)?;
    let shadow = Table::new(film, "[vector]").f64("shadow", 0.3)?;
    if !(0.0..=1.0).contains(&shadow) {
        bail!("[vector] shadow = {}: a share of the light in 0..1", float(shadow));
    }
    let light = match t.get("light").or(film.get("light")) {
        None => LIGHT,
        Some(v) => table::vector::<3>(v, "").ok().filter(|l| l.iter().all(|x| x.is_finite()) && l.iter().any(|x| *x != 0.0)).ok_or_else(
            || {
                let said = if t.has("light") { "light" } else { "[vector] light" };
                anyhow!("{said} = {}: expected [x, y, z] toward the light, three finite numbers", v.repr())
            },
        )?,
    };
    let inked = |c: &toml::Table| -> Result<Pens> {
        let of = |k: &str| hue(c.get(k), "", pal);
        Ok(Pens { background: of("background")?, line: of("line")?, inner: of("inner")? })
    };
    let colors = inked(&pens)?;
    let sketch = sketch(t.get("sketch"), film.get("sketch"), pal)?;
    let cutout = cutout(t.get("cutout"), pal)?;
    if sketch.is_some() && cutout.is_some() {
        bail!("sketch and cutout: a look is drawn in lines or cut out of paper, not both");
    }
    let opposite = opposite(film.get("opposite"), &pens, &tones, pal, inked)?;
    let mut materials = Vec::with_capacity(own.len() + theirs.len());
    for (list, said) in [(&own, "materials"), (&theirs, "[vector] materials")] {
        for (i, r) in list.iter().enumerate() {
            materials.push(rule(format!("{said}[{i}]"), r, &tones)?);
        }
    }
    let default = if find(&tones, "fill").is_some() { "fill".to_owned() } else { tones[0].0.clone() };
    let (hide, keep) = (patterns(t, "hide")?, patterns(t, "keep")?);
    Ok(Vector { colors, tones, opposite, materials, default, lines, shadow, light, sketch, cutout, hide, keep })
}

fn opposite(
    v: Option<&Value>,
    pens: &toml::Table,
    tones: &Named<Tone>,
    pal: &Palette,
    inked: impl Fn(&toml::Table) -> Result<Pens>,
) -> Result<Option<Opposite>> {
    let Some(v) = v else { return Ok(None) };
    let Some(t) = v.as_table().filter(|t| t.keys().all(|k| k == "colors" || k == "tones")) else {
        bail!("[vector] opposite = {}: expected {{colors, tones}}", v.repr());
    };
    let mut colors = pens.clone();
    if let Some(c) = roles(t.get("colors"), &PENS, "[vector] opposite colors")? {
        colors.extend(c.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    let mut out = tones.clone();
    let none = toml::Table::new();
    let own = match t.get("tones") {
        None => &none,
        Some(Value::Table(o)) => o,
        Some(v) => bail!("[vector] opposite tones = {}: expected a table of tones", v.repr()),
    };
    for (name, v) in own {
        let Some(slot) = out.iter_mut().find(|(n, _)| n == name) else {
            bail!("[vector] opposite tone {} is not one of the tones ({})", name.repr(), names(tones));
        };
        let base = &slot.1;
        let kept = format!(
            "[vector] opposite tone {}: a {} tone keeps its kind (and its colours' count)",
            name.repr(),
            base.kind()
        );
        // a drawn tone may change its colours alone: its steps stay
        let new = match (base, v.as_table()) {
            (Tone::Drawn { colors, at, grey }, Some(t)) if t.len() == 1 && t.contains_key("colors") => {
                let Some(c) = t["colors"].as_array().filter(|c| c.len() == colors.len()) else { bail!("{kept}") };
                Tone::Drawn { colors: c.iter().map(|v| hue(Some(v), "", pal)).collect::<Result<_>>()?, at: at.clone(), grey: *grey }
            }
            _ => tone(name, v, pal)?,
        };
        let same = match (base, &new) {
            (Tone::Drawn { colors: a, .. }, Tone::Drawn { colors: b, .. }) => a.len() == b.len(),
            (Tone::Cel { shade: a, .. }, Tone::Cel { shade: b, .. }) => a.is_some() == b.is_some(),
            (a, b) => a.kind() == b.kind(),
        };
        if !same {
            let more = if new.kind() == "cel" { "; a cel tone keeps its shade or its lack of one" } else { "" };
            bail!("{kept}{more}");
        }
        slot.1 = new;
    }
    Ok(Some(Opposite { colors: inked(&colors)?, tones: out }))
}

// ================================================================================================= one shot's look
/// The look of a shot's table (its aspect table laid over it already); `film` is `[vector]`. `None`: lit by the scene.
pub fn normalize(spec: &toml::Table, pal: &Palette, film: Option<&Value>) -> Result<Option<Look>> {
    let name = || spec.get("name").repr();
    let t = Table::new(spec, "");
    let vector_only = || -> Result<()> {
        let given: Vec<&str> = VECTOR_ONLY.into_iter().filter(|k| spec.contains_key(*k)).collect();
        if given.is_empty() { Ok(()) } else { bail!("shot {}: {} belong to the vector style", name(), given.join(", ")) }
    };
    let style = spec.get("style");
    let look = match style.map(|s| s.as_str()) {
        None => {
            vector_only()?;
            None
        }
        Some(Some("none")) => None,
        Some(Some("vector")) => Some(Look::Vector(Box::new(vector(&t, pal, film)?))),
        Some(Some("silhouette")) => {
            vector_only()?;
            Some(Look::Silhouette(silhouette(&t, pal)?))
        }
        Some(_) => bail!("shot {}: style = {} (known: {})", name(), style.repr(), STYLES.join(", ")),
    };
    match spec.get("reflection") {
        None | Some(Value::Boolean(false)) => Ok(look),
        Some(_) if look.is_some() => {
            bail!("shot {}: a {} shot cannot have a reflection", name(), style.map(super::transition::plain).unwrap_or_default())
        }
        Some(v) => Ok(Some(Look::Reflection(reflection(v, pal)?))),
    }
}

/// The keys an aspect table lays over the shot's own key by key; it replaces every other key whole.
const TABLES: [&str; 11] = [
    "frame", "dof", "follow", "fisheye", "colors", "tones", "lines", "sketch", "cutout", "knockout", "reflection",
];

/// A table with one output's laid over it.
pub fn merged(spec: &toml::Table, over: Option<&toml::Table>) -> toml::Table {
    fn deep(base: &toml::Table, over: &toml::Table) -> toml::Table {
        let mut out = base.clone();
        for (k, v) in over {
            let v = match (out.get(k), v) {
                (Some(Value::Table(a)), Value::Table(b)) => Value::Table(deep(a, b)),
                _ => v.clone(),
            };
            out.insert(k.clone(), v);
        }
        out
    }
    let mut out = spec.clone();
    for (k, v) in over.into_iter().flatten() {
        let v = match (spec.get(k), v) {
            (Some(Value::Table(a)), Value::Table(b)) if TABLES.contains(&k.as_str()) => Value::Table(deep(a, b)),
            _ => v.clone(),
        };
        out.insert(k.clone(), v);
    }
    out
}

// ================================================================================================= which objects, how
/// What a pattern looks at of an object.
#[derive(Clone, Copy, Debug)]
pub struct Obj<'a> {
    pub name: &'a str,
    pub collections: &'a [String],
    pub props: &'a [String],
}

/// A shell pattern against a whole name, case and all (`*`, `?`, `[ab]`, `[!a-c]`).
pub fn fnmatch(name: &str, pattern: &str) -> bool {
    fn class(p: &[char], c: char) -> Option<(bool, usize)> {
        let not = p.first() == Some(&'!');
        let start = usize::from(not);
        // a `]` first in the class is one of its letters
        let end = start + 1 + p.get(start + 1..)?.iter().position(|x| *x == ']')?;
        let (set, mut i, mut hit) = (&p[start..end], 0, false);
        while i < set.len() {
            if i + 2 < set.len() && set[i + 1] == '-' {
                hit |= set[i] <= c && c <= set[i + 2];
                i += 3;
            } else {
                hit |= set[i] == c;
                i += 1;
            }
        }
        Some((hit != not, end + 1))
    }
    fn go(n: &[char], p: &[char]) -> bool {
        match p.first() {
            None => n.is_empty(),
            Some('*') => (0..=n.len()).any(|i| go(&n[i..], &p[1..])),
            Some('?') => !n.is_empty() && go(&n[1..], &p[1..]),
            Some('[') => match n.first().map(|c| class(&p[1..], *c)) {
                None => false,
                Some(Some((hit, used))) => hit && go(&n[1..], &p[1 + used..]),
                Some(None) => n[0] == '[' && go(&n[1..], &p[1..]),
            },
            Some(c) => n.first() == Some(c) && go(&n[1..], &p[1..]),
        }
    }
    if !pattern.contains(['*', '?', '[']) {
        return name == pattern;
    }
    if let Some(head) = pattern.strip_suffix('*').filter(|h| !h.contains(['*', '?', '['])) {
        return name.starts_with(head);
    }
    let (n, p): (Vec<char>, Vec<char>) = (name.chars().collect(), pattern.chars().collect());
    go(&n, &p)
}

pub fn matches(pattern: &str, ob: Obj) -> bool {
    if let Some(p) = pattern.strip_prefix('@') {
        ob.collections.iter().any(|c| fnmatch(c, p))
    } else if let Some(p) = pattern.strip_prefix("prop:") {
        ob.props.iter().any(|x| x == p)
    } else {
        fnmatch(ob.name, pattern)
    }
}

/// The places in `objects` of those a pattern matches.
pub fn select<'a, S: AsRef<str>>(objects: impl IntoIterator<Item = Obj<'a>>, patterns: &[S]) -> Vec<usize> {
    let hit = |ob| patterns.iter().any(|p| matches(p.as_ref(), ob));
    objects.into_iter().enumerate().filter(|(_, ob)| hit(*ob)).map(|(i, _)| i).collect()
}

/// How a vector look draws the materials of a frame, in the order of their numbers (0 is the background).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MaterialTable {
    /// The tone of each, by its place in the look's tones.
    pub tones: Vec<usize>,
    /// The piece each belongs to.
    pub groups: Vec<u32>,
    /// By piece, how much nearer the camera it stands than it is (metres, the bits of an f64).
    pub nearer: Vec<u64>,
    /// 1 hatched close, 2 left bare, 0 as the light falls; empty when all are 0.
    pub hatch: Vec<u8>,
}

/// A material's name without the number a copy of it carries.
pub fn vector_name(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((head, n)) if n.len() == 3 && n.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => name,
    }
}

impl Vector {
    /// Whether fills are drawn at all: a pencil draws lines alone.
    pub fn draws_fills(&self) -> bool {
        self.sketch.as_ref().is_none_or(|s| s.pen == "crayon" && s.fill > 0.0)
    }

    pub fn textured(&self) -> bool {
        self.draws_fills() && self.tones.iter().any(|(_, t)| t.textured())
    }

    /// Gives each rule for one model that model's materials.
    pub fn scope(&mut self, owned: &HashMap<String, Vec<String>>) {
        let sk = self.sketch.as_mut();
        let hatched = sk.into_iter().flat_map(|s| s.dense.iter_mut().chain(&mut s.bare)).flatten().map(|h| &mut h.scope);
        for s in self.materials.iter_mut().map(|r| &mut r.scope).chain(hatched) {
            if let Some(a) = &s.asset {
                let mut only = owned.get(a).cloned().unwrap_or_default();
                only.sort_unstable();
                s.only = Some(only);
            }
        }
    }

    pub fn table<S: AsRef<str>>(&self, materials: &[S]) -> Result<MaterialTable> {
        let takes = |rules: Option<&Vec<Hatched>>, name: &str, base: &str| {
            rules.into_iter().flatten().any(|r| r.patterns.iter().any(|p| fnmatch(base, p)) && r.scope.takes(name))
        };
        let index = |tone: &str| self.tones.iter().position(|(n, _)| n == tone).unwrap_or(0);
        let mut out = MaterialTable { tones: vec![0], groups: vec![0], nearer: Vec::new(), hatch: vec![0] };
        let mut ids: HashMap<String, u32> = HashMap::new();
        let mut near: HashMap<u32, (f64, &str)> = HashMap::new();
        for name in materials.iter().map(AsRef::as_ref) {
            let base = vector_name(name);
            let sk = self.sketch.as_ref();
            out.hatch.push(if takes(sk.and_then(|s| s.dense.as_ref()), name, base) {
                1
            } else if takes(sk.and_then(|s| s.bare.as_ref()), name, base) {
                2
            } else {
                0
            });
            let rule = self.materials.iter().find(|r| r.patterns.iter().any(|p| fnmatch(base, p)) && r.scope.takes(name));
            out.tones.push(index(rule.map_or(&self.default, |r| &r.tone)));
            let own = rule.and_then(|r| r.scope.asset.as_ref()).map(|a| format!("{a}:")).unwrap_or_default();
            let group = match rule.and_then(|r| r.group.as_ref()).filter(|g| !g.is_empty()) {
                Some(g) => format!("{own}{g}"),
                None => format!("material:{own}{base}"),
            };
            let next = ids.len() as u32 + 1;
            let id = *ids.entry(group.clone()).or_insert(next);
            out.groups.push(id);
            if let Some((r, v)) = rule.and_then(|r| r.nearer.map(|v| (r, v))) {
                let was = *near.entry(id).or_insert((v, &r.said));
                if was.0 != v {
                    bail!(
                        "piece {}: nearer = {} ({}) and {} ({}): the rules of one piece give it one `nearer`",
                        group.repr(),
                        g(was.0),
                        was.1,
                        g(v),
                        r.said
                    );
                }
            }
        }
        out.nearer = vec![0f64.to_bits(); ids.len() + 1];
        for (id, (v, _)) in near {
            out.nearer[id as usize] = v.to_bits();
        }
        if out.hatch.iter().all(|h| *h == 0) {
            out.hatch.clear();
        }
        Ok(out)
    }

    /// The first of the 256 levels of a pixel's light that is lit.
    pub fn shade_level(&self) -> u32 {
        let least = (self.shadow * LIGHT_FULL) as f32;
        (0..256u32).find(|v| *v as f32 / 255.0f32 >= least).unwrap_or(256)
    }
}

/// The names of `lists` once each, in the order they come.
pub fn vector_materials<'a>(lists: impl IntoIterator<Item = &'a [String]>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    lists.into_iter().flatten().map(String::as_str).filter(|n| seen.insert(*n)).collect()
}
