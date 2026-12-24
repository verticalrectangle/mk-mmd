//! The `[[shot]]` table (docs/design.md: Shots): the keys a shot takes, the per-output tables laid over it, and the checks
//! the shots stage makes before it builds a camera. The stage reads the keys; this is the list of the ones it reads, so a key
//! added to the stage is added here too. Grade A.

use crate::fisheye;
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::{Repr, Style, dumps, from_toml};
use mk_base::table::{deep_merge, truthy};
use std::borrow::Cow;
use toml::{Table, Value};

/// What makes a shot's look.
#[rustfmt::skip]
pub const LOOK: [&str; 16] = [
    "style", "colors", "tones", "materials", "lines", "sketch", "cutout", "light", "hide", "keep", "accent", "tint", "knockout",
    "grow", "samples", "reflection",
];
/// A shot's own: no per-output table changes them.
const OWN: [&str; 5] = ["name", "from", "to", "plate", "aspect"];
/// What a shot and an output's table over it both take, but the look.
#[rustfmt::skip]
const BODY: [&str; 13] = [
    "mount", "at", "look", "lens", "roll", "lag", "shake", "keys", "frame", "shift", "dof", "follow", "fisheye",
];
/// What makes a shot's camera.
#[rustfmt::skip]
pub const CAMERA: [&str; 14] = [
    "from", "to", "mount", "at", "look", "lens", "roll", "lag", "shake", "keys", "frame", "shift", "dof", "follow",
];
const FRAME: [&str; 3] = ["subject", "fill", "solve"];
const SOLVES: [&str; 3] = ["lens", "distance", "dolly"];
const DOF: [&str; 3] = ["focus", "fstop", "offset"];
const FOLLOW: [&str; 4] = ["target", "axes", "lag", "from"];
const KEYS: [&str; 6] = ["t", "at", "look", "lens", "roll", "shift"];
/// Laid over the shot's own key by key.
#[rustfmt::skip]
const TABLES: [&str; 11] = [
    "frame", "dof", "follow", "fisheye", "colors", "tones", "lines", "sketch", "cutout", "knockout", "reflection",
];
/// What a fisheye camera refuses, and why.
const NOT_FISHEYE: [(&str, &str); 5] = [
    ("lens", "a fisheye's focal length comes from its `fov` and `fill`, for each output's picture"),
    (
        "frame",
        "automatic framing solves a perspective lens or distance; a fisheye is sized by `fov` and `fill` and placed with `at`",
    ),
    ("shift", "a fisheye's picture is centred on its axis: aim it with `look` and `roll`"),
    ("style", "a look is drawn with Workbench and EEVEE, which draw no fisheye (Cycles alone does)"),
    ("reflection", "the reflection is drawn with EEVEE, which draws no fisheye (Cycles alone does)"),
];

fn known(table: &Table, known: &[&str], at: &str) -> Result<()> {
    let mut odd: Vec<&String> = table.keys().filter(|k| !known.contains(&k.as_str())).collect();
    if odd.is_empty() {
        return Ok(());
    }
    odd.sort_unstable();
    let odd: Vec<String> = odd.iter().map(|k| k.repr()).collect();
    let many = if odd.len() > 1 { "s" } else { "" };
    bail!("{at}: unknown key{many} {} (known: {})", odd.join(", "), known.join(", "))
}

/// The keys of a shot, or of one output's table over it, and of the tables inside them.
fn body(spec: &Table, keys: &[&str], at: &str) -> Result<()> {
    known(spec, keys, at)?;
    let inner: [(&str, &[&str]); 4] =
        [("frame", &FRAME), ("dof", &DOF), ("follow", &FOLLOW), ("fisheye", &fisheye::KEYS)];
    for (key, inner) in inner {
        if let Some(Value::Table(t)) = spec.get(key) {
            known(t, inner, &format!("{at} {key}"))?;
        }
    }
    for (i, k) in keys_of(spec).iter().enumerate() {
        if let Value::Table(k) = k {
            known(k, &KEYS, &format!("{at} keys[{i}]"))?;
        }
    }
    Ok(())
}

fn keys_of(spec: &Table) -> &[Value] {
    spec.get("keys").and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn number(v: &Value) -> Option<f64> {
    v.as_float().or_else(|| v.as_integer().map(|n| n as f64))
}

/// A key that says something: there, and not `false`.
fn said<'a>(sp: &'a Table, key: &str) -> Option<&'a Value> {
    sp.get(key).filter(|v| v.as_bool() != Some(false))
}

/// What a camera moves with.
#[derive(Clone, Debug, PartialEq)]
pub struct Follow {
    pub target: Value,
    /// Which of x, y, z it follows, in the order given.
    pub axes: Vec<usize>,
    /// Seconds.
    pub lag: f64,
    /// Clip seconds; None: the shot's `from`.
    pub from: Option<f64>,
}

/// The `follow` of a shot as one output sees it ([`merged`]), checked: `None` when it has none (or `follow = false`).
pub fn follow_spec(sp: &Table, at: &str) -> Result<Option<Follow>> {
    let Some(fol) = said(sp, "follow") else { return Ok(None) };
    let Value::Table(fol) = fol else {
        bail!("{at}: follow is a table {{target, axes, lag, from}} (or false in an aspect table)");
    };
    let Some(target) = fol.get("target") else {
        bail!("{at} follow: give `target`, what the camera moves with (a target, e.g. \"cast:rin\")");
    };
    let index = |c: char| "xyz".find(c);
    let axes: Option<Vec<usize>> = fol.get("axes").map_or(Some("x"), Value::as_str).and_then(|a| a.chars().map(index).collect());
    let alone = |a: &Vec<usize>| !a.is_empty() && a.iter().enumerate().all(|(i, x)| !a[..i].contains(x));
    let Some(axes) = axes.filter(alone) else {
        bail!(
            "{at} follow: axes = {} is not a string of distinct letters from \"xyz\" (\"x\", \"xz\")",
            fol["axes"].repr()
        );
    };
    let Some(lag) = fol.get("lag").map_or(Some(0.0), number).filter(|l| !(*l < 0.0)) else {
        bail!("{at} follow: lag = {} is not seconds (0 or more)", fol["lag"].repr());
    };
    let from = fol.get("from").map(|v| number(v).ok_or_else(|| anyhow!("{at} follow: from = {} is not clip seconds", v.repr())));
    let from = from.transpose()?;
    if sp.get("mount").is_some_and(truthy) {
        bail!("{at}: `follow` and `mount` together: a camera rides a mount or follows a target, not both");
    }
    Ok(Some(Follow { target: target.clone(), axes, lag, from }))
}

/// The `fisheye` of a shot as one output sees it ([`merged`]), checked, with what a fisheye refuses beside it (`lens`,
/// `frame`, `shift` and the looks; a key's `lens` and `shift` too): `None` when it has none (or `fisheye = false`).
pub fn fisheye_spec(sp: &Table, at: &str) -> Result<Option<fisheye::Spec>> {
    let Some(fe) = fisheye::spec(sp.get("fisheye"), at)? else { return Ok(None) };
    if let Some((key, why)) = NOT_FISHEYE.iter().find(|(key, _)| said(sp, key).is_some()) {
        bail!(
            "{at}: `{key}` with `fisheye`: {why} (an output without the fisheye takes `{key}` in its own \
             [shot.aspect.<output>] table)"
        );
    }
    for (i, k) in keys_of(sp).iter().enumerate() {
        let has = |n: &&(&str, &str)| (n.0 == "lens" || n.0 == "shift") && k.get(n.0).is_some();
        if let Some((key, why)) = NOT_FISHEYE.iter().find(has) {
            bail!("{at} keys[{i}]: `{key}` with `fisheye`: {why}");
        }
    }
    Ok(Some(fe))
}

/// What a shot as one output sees must make sense: its `follow`, its `frame` solve and its `fisheye`.
fn settings(sp: &Table, at: &str) -> Result<()> {
    follow_spec(sp, at)?;
    if let Some(solve) = sp.get("frame").and_then(|f| f.get("solve"))
        && solve.as_str().is_none_or(|s| !SOLVES.contains(&s))
    {
        bail!("{at} frame: solve = {} is none of {}", solve.repr(), SOLVES.join(", "));
    }
    fisheye_spec(sp, at).map(drop)
}

/// Refuses a shot with an unknown key (in the shot, `frame`, `dof`, `follow`, `fisheye`, `keys[]` or an `aspect` table), a
/// plate with `from` but no `to` (or the reverse), an `aspect` table for an output the project does not have (`outputs`: their
/// names), or, as any output sees the shot, a `follow` that is wrong or rides with a `mount`, an unknown solve, or a `fisheye`
/// that is wrong or comes with a key it refuses.
pub fn check(spec: &Table, outputs: &[&str]) -> Result<()> {
    let at = format!("shot {}", spec.get("name").map_or_else(|| "None".to_string(), |n| n.repr()));
    let over: Vec<&str> = BODY.iter().chain(&LOOK).copied().collect();
    body(spec, &[&OWN[..], &over].concat(), &at)?;
    let from = spec.contains_key("from");
    if from != spec.contains_key("to") && spec.get("plate").is_some_and(truthy) {
        let has = if from { "from" } else { "to" };
        bail!("{at}: a plate takes `from` and `to` together (or neither): it has only `{has}`");
    }
    let none = Table::new();
    let aspects = match spec.get("aspect").filter(|a| truthy(a)) {
        None => &none,
        Some(Value::Table(t)) => t,
        Some(_) => bail!("{at}: `aspect` holds one table per output, [shot.aspect.<output>]"),
    };
    for (out, table) in aspects {
        if !outputs.contains(&out.as_str()) {
            bail!(
                "{at}: [shot.aspect.{out}] is for an output the project does not have (outputs: {})",
                outputs.join(", ")
            );
        }
        let Value::Table(table) = table else { bail!("{at}: [shot.aspect.{out}] is a table of the keys it changes") };
        body(table, &over, &format!("{at} aspect.{out}"))?;
    }
    settings(spec, &at)?; // the shot as it is, then as each output's table makes it
    for (out, table) in aspects {
        settings(&merged(spec, table.as_table()), &format!("{at} aspect.{out}"))?;
    }
    Ok(())
}

/// A shot as one output sees it: `over`, its `[shot.aspect.<output>]` table, laid over it. Tables that hold settings merge
/// key by key; every other key (`at`, `look`, `keys`, targets all) is replaced whole.
pub fn merged<'a>(spec: &'a Table, over: Option<&Table>) -> Cow<'a, Table> {
    let Some(over) = over.filter(|o| !o.is_empty()) else { return Cow::Borrowed(spec) };
    let mut out = spec.clone();
    for (k, v) in over {
        let v = match (spec.get(k), v) {
            (Some(Value::Table(was)), Value::Table(new)) if TABLES.contains(&k.as_str()) => {
                Value::Table(deep_merge(was, Some(new)))
            }
            _ => v.clone(),
        };
        out.insert(k.clone(), v);
    }
    Cow::Owned(out)
}

/// The targets one output's version of a shot ([`merged`]) reads on every frame: its `at`, `look`, its keys' `at` and `look`,
/// `follow.target`, `dof.focus` and each of `frame.subject` (one world point written `[[x, y, z]]`).
pub fn refs(sp: &Table) -> Vec<&Value> {
    let mut out: Vec<&Value> = ["at", "look"].iter().filter_map(|k| sp.get(*k)).collect();
    out.extend(keys_of(sp).iter().flat_map(|k| ["at", "look"].map(|x| k.get(x))).flatten());
    out.extend(sp.get("follow").and_then(|f| f.get("target")));
    out.extend(sp.get("dof").and_then(|d| d.get("focus")));
    match sp.get("frame").and_then(|f| f.get("subject")) {
        Some(Value::Array(list)) if !(list.len() == 3 && list.iter().all(|v| number(v).is_some())) => out.extend(list),
        one => out.extend(one),
    }
    out
}

/// Whether a target is a world point `[x, y, z]`: it reads nothing of the scene.
pub fn is_point(target: &Value) -> bool {
    target.as_array().is_some_and(|a| a.len() == 3)
}

/// A target as one string (what the shots stage keeps its readings under).
pub fn ref_key(target: &Value) -> Result<String> {
    fn sorted(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Array(a) => a.iter_mut().for_each(sorted),
            serde_json::Value::Object(o) => {
                o.sort_keys();
                o.values_mut().for_each(sorted);
            }
            _ => (),
        }
    }
    let mut v = from_toml(target);
    sorted(&mut v);
    dumps(&v, Style::UTF8)
}
