//! The spec's `[vrm]` table over its defaults.

use anyhow::{Result, bail};
use mk_base::pyjson::from_toml;
use mk_base::table::Table;
use serde_json::{Map, Value, json};

/// The VRM Public License 1.0, which the meta's permissions set.
const LICENCE: &str = "https://vrm.dev/licenses/1.0/";

/// How a chain swings: the pull back to its rest direction, gravity, drag (0..1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spring {
    pub stiffness: f64,
    pub gravity: f64,
    pub drag: f64,
}

const SPRINGS: [(&str, [f64; 3]); 15] = [
    ("bangs", [2.0, 0.05, 0.6]), ("side_hair", [1.0, 0.15, 0.45]), ("back_hair", [0.8, 0.15, 0.45]),
    ("twintail", [0.8, 0.2, 0.4]), ("braid", [0.9, 0.2, 0.45]), ("hair", [0.9, 0.15, 0.45]), ("ears", [4.0, 0.0, 0.5]),
    ("tail", [1.2, 0.1, 0.4]), ("skirt", [1.0, 0.1, 0.5]), ("ribbon", [0.6, 0.3, 0.4]), ("breasts", [4.0, 0.0, 0.7]),
    ("sleeve", [1.2, 0.3, 0.5]), ("coat", [1.2, 0.2, 0.5]), ("accessory", [1.0, 0.2, 0.45]), ("other", [1.0, 0.1, 0.5]),
];

/// VRM's expressions, each from the morphs (by their semantic names) that make it.
pub(super) const PRESETS: &[(&str, &[(&str, f64)])] = &[
    ("happy", &[("smile_eyes", 1.0), ("cheerful", 1.0), ("mouth_smile", 1.0)]),
    ("angry", &[("angry", 1.0), ("jito", 0.4), ("mouth_down", 1.0)]),
    ("sad", &[("sad", 1.0), ("mouth_down", 1.0)]),
    ("relaxed", &[("calm", 1.0), ("mouth_smile", 0.6)]),
    ("surprised", &[("surprised", 1.0), ("brow_up", 1.0), ("o", 0.35)]),
    ("aa", &[("a", 1.0)]),
    ("ih", &[("i", 1.0)]),
    ("ou", &[("u", 1.0)]),
    ("ee", &[("e", 1.0)]),
    ("oh", &[("o", 1.0)]),
    ("blink", &[("blink", 1.0)]),
    ("blinkLeft", &[("wink_l", 1.0)]),
    ("blinkRight", &[("wink_r", 1.0)]),
];
pub(super) const EMOTIONS: [&str; 5] = ["happy", "angry", "sad", "relaxed", "surprised"];

/// Every name VRM keeps for itself.
pub(super) fn all_presets() -> impl Iterator<Item = &'static str> {
    PRESETS.iter().map(|p| p.0).chain(["lookUp", "lookDown", "lookLeft", "lookRight", "neutral"])
}

/// Degrees the eyes turn at most.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub inner: f64,
    pub outer: f64,
    pub up: f64,
    pub down: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub enabled: bool,
    /// The licence and permissions, as VRM names them.
    pub meta: Map<String, Value>,
    /// The outline's width as a share of the picture's height, for a PMX edge of size one.
    pub outline: f64,
    pub look: Look,
    /// By chain family.
    pub springs: Vec<(&'static str, Spring)>,
    /// A VRM expression from other morphs (PMX or semantic names) than its own.
    pub expressions: Vec<(String, Vec<(String, f64)>)>,
}

impl Default for Config {
    fn default() -> Self {
        let meta = json!({
            "name": "", "version": "", "authors": ["unknown"], "copyrightInformation": "", "contactInformation": "",
            "references": [], "licenseUrl": LICENCE, "avatarPermission": "onlyAuthor", "allowExcessivelyViolentUsage": false,
            "allowExcessivelySexualUsage": false, "commercialUsage": "personalNonProfit",
            "allowPoliticalOrReligiousUsage": false, "allowAntisocialOrHateUsage": false, "creditNotation": "required",
            "allowRedistribution": false, "modification": "prohibited",
        });
        Config {
            enabled: true,
            meta: meta.as_object().cloned().unwrap_or_default(),
            outline: 0.0016,
            look: Look { inner: 10.0, outer: 10.0, up: 10.0, down: 10.0 },
            springs: SPRINGS.map(|(f, [stiffness, gravity, drag])| (f, Spring { stiffness, gravity, drag })).to_vec(),
            expressions: Vec::new(),
        }
    }
}

impl Config {
    pub(super) fn spring(&self, family: &str) -> Spring {
        let of = |f: &str| self.springs.iter().find(|s| s.0 == f).map(|s| s.1);
        of(family).or_else(|| of("other")).unwrap_or(Spring { stiffness: 1.0, gravity: 0.1, drag: 0.5 })
    }
}

fn known<'k>(t: &toml::Table, keys: impl Iterator<Item = &'k str> + Clone, at: &str) -> Result<()> {
    for k in t.keys() {
        if !keys.clone().any(|d| d == k) {
            bail!("[{at}] {k}: unknown key (keys: {})", keys.collect::<Vec<_>>().join(", "));
        }
    }
    Ok(())
}

/// The spec's `[vrm]` table (None: it has none) over the defaults. A key there is no default for is an error: a misspelt one
/// must not pass for one that works.
pub fn config(own: Option<&toml::Table>) -> Result<Config> {
    let mut out = Config::default();
    let Some(own) = own else { return Ok(out) };
    known(own, ["enabled", "meta", "outline", "look", "springs", "expressions"].into_iter(), "vrm")?;
    let t = Table::new(own, "vrm");
    out.enabled = t.bool("enabled", true)?;
    out.outline = t.f64("outline", out.outline)?;
    if let Some(meta) = t.table("meta")? {
        known(meta.tab(), out.meta.keys().map(String::as_str), "vrm.meta")?;
        out.meta.extend(meta.tab().iter().map(|(k, v)| (k.clone(), from_toml(v))));
    }
    if let Some(look) = t.table("look")? {
        known(look.tab(), ["inner", "outer", "up", "down"].into_iter(), "vrm.look")?;
        let l = out.look;
        out.look = Look {
            inner: look.f64("inner", l.inner)?,
            outer: look.f64("outer", l.outer)?,
            up: look.f64("up", l.up)?,
            down: look.f64("down", l.down)?,
        };
    }
    if let Some(springs) = t.table("springs")? {
        known(springs.tab(), SPRINGS.iter().map(|s| s.0), "vrm.springs")?;
        for (family, s) in &mut out.springs {
            let Some(own) = springs.table(family)? else { continue };
            known(own.tab(), ["stiffness", "gravity", "drag"].into_iter(), &format!("vrm.springs.{family}"))?;
            *s = Spring {
                stiffness: own.f64("stiffness", s.stiffness)?,
                gravity: own.f64("gravity", s.gravity)?,
                drag: own.f64("drag", s.drag)?,
            };
        }
    }
    if let Some(e) = t.table("expressions")? {
        for (name, v) in e.tab() {
            if !all_presets().any(|p| p == name) {
                bail!("[vrm.expressions] {name}: not a VRM preset ({})", all_presets().collect::<Vec<_>>().join(", "));
            }
            let pair = |p: &toml::Value| Some((p.get(0)?.as_str()?.to_owned(), mk_base::table::number(p.get(1)?, "weight").ok()?));
            let Some(morphs) = v.as_array().and_then(|a| a.iter().map(pair).collect()) else {
                bail!("[vrm.expressions] {name}: expected [[morph, weight], ...]");
            };
            out.expressions.push((name.clone(), morphs));
        }
    }
    Ok(out)
}
