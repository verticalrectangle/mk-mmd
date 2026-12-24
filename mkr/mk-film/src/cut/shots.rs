//! `[[shot]]` as the build takes it: the keys a shot and its per-output tables may have, and what may not go together.
//! Grade A. A key added to the shots stage is added here.

use super::look::merged;
use super::medium::LOOK;
use anyhow::{Result, bail};
use mk_base::pyjson::{Repr, g};
use mk_base::table;
use toml::Value;

const OWN: [&str; 5] = ["name", "from", "to", "plate", "aspect"];
const CAMERA: [&str; 13] =
    ["mount", "at", "look", "lens", "roll", "lag", "shake", "keys", "frame", "shift", "dof", "follow", "fisheye"];
/// The keys of a shot's own tables.
const INNER: [(&str, &[&str]); 4] = [
    ("frame", &["subject", "fill", "solve"]),
    ("dof", &["focus", "fstop", "offset"]),
    ("follow", &["target", "axes", "lag", "from"]),
    ("fisheye", &["fov", "projection", "fill"]),
];
const KEYS: [&str; 6] = ["t", "at", "look", "lens", "roll", "shift"];
/// What a fisheye does without, and why.
const NOT_FISHEYE: [(&str, &str); 5] = [
    ("lens", "a fisheye's focal length comes from its `fov` and `fill`, for each output's picture"),
    (
        "frame",
        "automatic framing solves a perspective lens or distance; a fisheye is sized by `fov` and `fill` and placed with `at`",
    ),
    ("shift", "a fisheye's picture is centred on its axis: aim it with `look` and `roll`"),
    ("style", "a flat look is drawn in perspective alone"),
    ("reflection", "a reflection is drawn in perspective alone"),
];

/// What the camera moves with, along which axes (0, 1, 2) and how many seconds behind.
#[derive(Clone, Debug, PartialEq)]
pub struct Follow<'a> {
    pub target: &'a Value,
    pub axes: Vec<usize>,
    pub lag: f64,
    pub from: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fisheye<'a> {
    /// Degrees across the frame's diagonal, or across the circle.
    pub fov: f64,
    pub projection: &'a str,
    pub fill: &'a str,
}

fn known(t: &toml::Table, known: &[&str], what: &str) -> Result<()> {
    let mut extra: Vec<&str> = t.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
    if extra.is_empty() {
        return Ok(());
    }
    extra.sort_unstable();
    let names: Vec<String> = extra.iter().map(|k| k.repr()).collect();
    bail!("{what}: unknown key{} {} (known: {})", if extra.len() > 1 { "s" } else { "" }, names.join(", "), known.join(", "))
}

fn body(t: &toml::Table, keys: &[&str], what: &str) -> Result<()> {
    known(t, keys, what)?;
    for (key, inner) in INNER {
        if let Some(Value::Table(t)) = t.get(key) {
            known(t, inner, &format!("{what} {key}"))?;
        }
    }
    for (i, k) in t.get("keys").and_then(Value::as_array).into_iter().flatten().enumerate() {
        if let Value::Table(k) = k {
            known(k, &KEYS, &format!("{what} keys[{i}]"))?;
        }
    }
    Ok(())
}

fn given<'a>(t: &'a toml::Table, key: &str) -> Option<&'a Value> {
    t.get(key).filter(|v| v.as_bool() != Some(false))
}

/// `follow`, checked.
pub fn follow_spec<'a>(sp: &'a toml::Table, what: &str) -> Result<Option<Follow<'a>>> {
    let Some(v) = given(sp, "follow") else { return Ok(None) };
    let Value::Table(f) = v else { bail!("{what}: follow is a table {{target, axes, lag, from}} (or false in an aspect table)") };
    let Some(target) = f.get("target") else {
        bail!("{what} follow: give `target`, what the camera moves with (a target, e.g. \"cast:rin\")");
    };
    let axes = f.get("axes").map_or(Some("x"), Value::as_str);
    let axes: Option<Vec<usize>> = axes.filter(|a| !a.is_empty()).and_then(|a| a.chars().map(|c| "xyz".find(c)).collect());
    let once = |a: &Vec<usize>| a.iter().enumerate().all(|(i, x)| !a[..i].contains(x));
    let Some(axes) = axes.filter(once) else {
        bail!("{what} follow: axes = {} is not a string of distinct letters from \"xyz\" (\"x\", \"xz\")", f.get("axes").repr());
    };
    let lag = f.get("lag").map_or(Ok(0.0), |v| table::number(v, "")).ok().filter(|l| *l >= 0.0);
    let Some(lag) = lag else { bail!("{what} follow: lag = {} is not seconds (0 or more)", f.get("lag").repr()) };
    let Ok(from) = f.get("from").map(|v| table::number(v, "")).transpose() else {
        bail!("{what} follow: from = {} is not clip seconds", f.get("from").repr());
    };
    if sp.get("mount").is_some_and(table::truthy) {
        bail!("{what}: `follow` and `mount` together: a camera rides a mount or follows a target, not both");
    }
    Ok(Some(Follow { target, axes, lag, from }))
}

/// `fisheye`, checked against the keys it does without.
pub fn fisheye_spec<'a>(sp: &'a toml::Table, what: &str) -> Result<Option<Fisheye<'a>>> {
    let Some(v) = given(sp, "fisheye") else { return Ok(None) };
    let Value::Table(f) = v else { bail!("{what}: fisheye is a table {{fov, projection, fill}} (or false in an aspect table)") };
    let fov = f.get("fov").map_or(Ok(180.0), |v| table::number(v, "")).ok().filter(|v| (30.0..=360.0).contains(v));
    let Some(fov) = fov else {
        bail!(
            "{what} fisheye: fov = {} is not degrees from {} to {} (the field across the frame's diagonal, or across the circle)",
            f.get("fov").repr(),
            g(30.0),
            g(360.0)
        );
    };
    let word = |k: &str, words: [&'static str; 2], more: &str| match f.get(k) {
        None => Ok(words[0]),
        Some(v) => match v.as_str().and_then(|s| words.into_iter().find(|w| *w == s)) {
            Some(w) => Ok(w),
            None => bail!("{what} fisheye: {k} = {} is none of {}{more}", v.repr(), words.join(", ")),
        },
    };
    let projection = word("projection", ["equisolid", "equidistant"], "")?;
    let fill = word(
        "fill",
        ["frame", "circle"],
        " (frame: the image circle round the frame, its diagonal spanning fov; circle: the whole circle inside the short side)",
    )?;
    for (key, why) in NOT_FISHEYE {
        if given(sp, key).is_some() {
            bail!(
                "{what}: `{key}` with `fisheye`: {why} (an output without the fisheye takes `{key}` in its own \
                 [shot.aspect.<output>] table)"
            );
        }
    }
    for (i, k) in sp.get("keys").and_then(Value::as_array).into_iter().flatten().enumerate() {
        for (key, why) in NOT_FISHEYE.iter().filter(|(k, _)| *k == "lens" || *k == "shift") {
            if k.get(*key).is_some() {
                bail!("{what} keys[{i}]: `{key}` with `fisheye`: {why}");
            }
        }
    }
    Ok(Some(Fisheye { fov, projection, fill }))
}

fn settings(sp: &toml::Table, what: &str) -> Result<()> {
    follow_spec(sp, what)?;
    if let Some(v) = sp.get("frame").and_then(|f| f.get("solve"))
        && !matches!(v.as_str(), Some("lens" | "distance" | "dolly"))
    {
        bail!("{what} frame: solve = {} is none of lens, distance, dolly", v.repr());
    }
    fisheye_spec(sp, what).map(drop)
}

/// That a shot's table says only what the shots stage reads, in every output.
pub fn check(spec: &toml::Table, outputs: &[String]) -> Result<()> {
    let what = format!("shot {}", spec.get("name").repr());
    // the reflection is a shot's look too
    let look = || LOOK.into_iter().chain(["reflection"]);
    let all: Vec<&str> = OWN.into_iter().chain(CAMERA).chain(look()).collect();
    body(spec, &all, &what)?;
    let ends = [spec.contains_key("from"), spec.contains_key("to")];
    if ends[0] != ends[1] && spec.get("plate").is_some_and(table::truthy) {
        bail!(
            "{what}: a plate takes `from` and `to` together (or neither): it has only `{}`",
            if ends[0] { "from" } else { "to" }
        );
    }
    let none = toml::Table::new();
    let aspects = match spec.get("aspect") {
        None => &none,
        Some(Value::Table(a)) => a,
        Some(_) => bail!("{what}: `aspect` holds one table per output, [shot.aspect.<output>]"),
    };
    let theirs: Vec<&str> = CAMERA.into_iter().chain(look()).collect();
    for (out, over) in aspects {
        if !outputs.contains(out) {
            bail!("{what}: [shot.aspect.{out}] is for an output the project does not have (outputs: {})", outputs.join(", "));
        }
        let Value::Table(over) = over else { bail!("{what}: [shot.aspect.{out}] is a table of the keys it changes") };
        body(over, &theirs, &format!("{what} aspect.{out}"))?;
    }
    settings(spec, &what)?;
    for (out, over) in aspects {
        settings(&merged(spec, over.as_table()), &format!("{what} aspect.{out}"))?;
    }
    Ok(())
}

/// The targets one output's version of a shot reads on every frame: what its camera stands at, looks at, moves with,
/// focuses on and frames.
pub fn refs(sp: &toml::Table) -> Vec<&Value> {
    let keys = sp.get("keys").and_then(Value::as_array).into_iter().flatten();
    let mut out: Vec<&Value> = [sp.get("at"), sp.get("look")].into_iter().flatten().collect();
    out.extend(keys.flat_map(|k| [k.get("at"), k.get("look")]).flatten());
    out.extend([("follow", "target"), ("dof", "focus")].into_iter().filter_map(|(t, k)| sp.get(t)?.get(k)));
    if let Some(s) = sp.get("frame").and_then(|f| f.get("subject")) {
        match s.as_array() {
            // a world point is one target, any other list several
            Some(a) if !(a.len() == 3 && a.iter().all(|v| table::number(v, "").is_ok())) => {
                out.extend(a);
            }
            _ => out.push(s),
        }
    }
    out
}
