//! Between a project's `[[move]]` tables and [`compile`](super::compile), and between what it gives and the pose's tables.

use super::HandKey;
use crate::lanes;
use crate::nums::{Table, float_or};
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::{Repr, g, to_toml};
use mk_base::table::Table as TomlTable;
use mk_base::xf::{Matrix3, Matrix4, Vector3};
use serde_json::{Map, Value, json};
use std::borrow::Cow;

const KEYS: [&str; 5] = ["lane", "min_db", "every", "from", "to"];

/// The entry with its `hits` and `accents` given as a lane of the `[audio] hits` file ({lane, min_db, every, from, to}: from
/// and to default to the move's own span) read off it into clip seconds. `at`: what an error calls the entry; `hits` the
/// file's lanes, None when the project has no such file.
pub fn read_lanes<'a>(entry: &'a Table, at: &str, hits: Option<&Map<String, Value>>) -> Result<Cow<'a, Table>> {
    let mut out = Cow::Borrowed(entry);
    for key in ["hits", "accents"] {
        let Some(spec) = entry.get(key).and_then(Value::as_object) else { continue };
        let Some(hits) = hits else {
            bail!("{at}: a lane reads the [audio] hits file (write it with `mk timeline hits`)");
        };
        let t0 = float_or(entry, "t", 0.0)?;
        let t1 = t0 + float_or(entry, "dur", 1.0)?;
        if spec.keys().any(|k| !KEYS.contains(&k.as_str())) {
            bail!("{at}: {key} = {{{}}}, not {}", KEYS.join(", "), mk_base::pyjson::sorted(spec.keys()));
        }
        let wrong = |e: anyhow::Error| anyhow!("{at}.{key}: {e}");
        let spec: toml::Table = spec.iter().filter_map(|(k, v)| Some((k.clone(), to_toml(v)?))).collect();
        let mut c = lanes::choice(&TomlTable::new(&spec, at), &format!("{at}.{key}")).map_err(wrong)?;
        c.t0 = Some(c.t0.map_or(t0, |t| t.max(t0)));
        c.t1 = Some(c.t1.map_or(t1, |t| t.min(t1)));
        let ts = lanes::pick(hits, &c).map_err(wrong)?;
        if ts.is_empty() && key == "hits" {
            bail!("{at}: lane {} has no hit inside the move ({} .. {} s)", c.lane.repr(), g(t0), g(t1));
        }
        out.to_mut().insert(key.to_owned(), json!(ts));
    }
    Ok(out)
}

/// A hand's compiled keys as the pose stage reads them: their places, and the elbow's pole of a place that holds the elbow its
/// own way, are points in member `name`'s own frame, so targets of it. They are made from the landmarks of the body at rest,
/// standing, so each key also names the bone it goes with, `carry`: the `chest`, or the head for a place seen through. The
/// pose stage moves its places by how far the settled base pose has moved that bone from where it is at rest, so a seat or a
/// hip shift takes them along with the body. A key on a motion strip is where the strip has the hand: it carries nothing.
pub fn hand_keys(name: &str, keys: &[HandKey], chest: &str) -> Vec<Value> {
    let point = |p: &[f64; 3]| json!({"cast": name, "point": p});
    keys.iter()
        .map(|k| {
            let mut out = k.json();
            out["at"] = point(&k.at);
            if let Some(p) = &k.pole {
                out["pole"] = point(p);
            }
            if !k.strip {
                out["carry"] = if k.sight { "head" } else { chest }.into();
            }
            out
        })
        .collect()
}

/// A prop held in a fist, relative to the wrist bone's head frame at rest `wrist` (the world): `turn` and `offset` place it in
/// the hand's frame, whose axes are the way the wrist bone points, the rest `palm`'s normal square to it and their cross (how
/// the pose stage turns the wrist to a goal); `scale` the prop's own. None when the wrist's frame is flat.
pub fn in_hand(wrist: &Matrix4, palm: Vector3, turn: Matrix3, offset: Vector3, scale: f64) -> Option<Matrix4> {
    let y = (wrist.to_3x3() * Vector3::from([0.0f32, 1.0, 0.0])).normalized();
    let n = (palm - y * palm.dot(y)).normalized();
    let hand = Matrix3::from_cols([y, n, y.cross(n)]);
    let at = Matrix4::from_translation(wrist.translation() + hand * offset) * (hand * turn).to_4x4();
    Some(wrist.inverted()? * (at * Matrix4::scale(scale, None)))
}
