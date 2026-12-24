//! Whole-figure changes of the `[proportions]` tables, made before any part reads a height.
//!
//! `leg_extra`: metres the legs grow. Every height from the hip joint (landmark leg.L) up rises by it, heights between the
//! ankle and the hip stretch by one factor (thigh and shin alike), the ankle and the feet stay. The torso's sections rise
//! whole, the cuts under the hip joint too: they are the torso's, not the legs'.

use anyhow::{Result, bail};
use mk_base::table::number;
use toml::{Table, Value};

/// Where a table's key holds a height.
#[derive(Clone, Copy)]
enum At {
    /// The value itself.
    Value,
    /// One entry of a list.
    Entry(usize),
    /// Every entry of a list, which rises whole wherever it is.
    Whole,
}

/// The absolute heights the parts read, by table under `[proportions]`. A part that reads a new one adds it here, or
/// `leg_extra` leaves it behind.
const HEIGHTS: &[(&[&str], &[(&str, At)])] = &[
    (&["sections", "torso"], &[("z", At::Whole)]),
    (&["sections", "neck"], &[("z", At::Value)]),
    (&["head"], &[("crown_skull", At::Value), ("chin_point", At::Entry(1)), ("forehead_front", At::Entry(1))]),
    (&["face"], &[("eye_z", At::Value), ("brow_z", At::Value), ("nose_tip", At::Entry(1)), ("mouth_z", At::Value)]),
    (&["hair_guides"], &[("hairline_centre_z", At::Value), ("hairline_temple", At::Entry(1)), ("cat_ear_base", At::Entry(2))]),
    (&["outfit_guides"], &[("collar_top_z", At::Value), ("sash_z", At::Value)]),
];

fn entry<'a>(list: &'a mut Value, i: usize, what: &str) -> Result<&'a mut Value> {
    match list.as_array_mut().and_then(|a| a.get_mut(i)) {
        Some(v) => Ok(v),
        None => bail!("[proportions] {what}: expected a list of at least {} numbers", i + 1),
    }
}

/// Makes the spec's `[proportions]` changes in its tables.
pub fn apply(spec: &mut Table) -> Result<()> {
    let Some(Value::Table(prop)) = spec.get_mut("proportions") else { return Ok(()) };
    let extra = prop.get("leg_extra").map_or(Ok(0.0), |v| number(v, "[proportions] leg_extra"))?;
    if extra == 0.0 {
        return Ok(());
    }
    let height = |name: &str| prop.get("landmarks")?.get(name)?.get(2);
    let (Some(hip), Some(ankle)) = (height("leg.L"), height("ankle.L")) else {
        bail!("[proportions] leg_extra needs the landmarks leg.L (hip joint) and ankle.L");
    };
    let (hip, ankle) = (number(hip, "[proportions.landmarks] leg.L")?, number(ankle, "[proportions.landmarks] ankle.L")?);
    let k = (hip + extra - ankle) / (hip - ankle);
    let stretch = |v: &mut Value, what: &str| -> Result<()> {
        let z = number(v, format_args!("[proportions] {what}"))?;
        *v = Value::Float(if z >= hip { z + extra } else if z <= ankle { z } else { ankle + (z - ankle) * k });
        Ok(())
    };
    if let Some(Value::Table(land)) = prop.get_mut("landmarks") {
        for (name, p) in land.iter_mut() {
            stretch(entry(p, 2, name)?, name)?;
        }
    }
    for (path, keys) in HEIGHTS {
        let mut table = Some(&mut *prop);
        for name in *path {
            table = table.and_then(|t| t.get_mut(*name)).and_then(Value::as_table_mut);
        }
        let Some(table) = table else { continue };
        for (key, at) in *keys {
            let Some(v) = table.get_mut(*key) else { continue };
            match at {
                At::Value => stretch(v, key)?,
                At::Entry(i) => stretch(entry(v, *i, key)?, key)?,
                At::Whole => {
                    for z in v.as_array_mut().into_iter().flatten() {
                        *z = Value::Float(number(&*z, format_args!("[proportions] {key}"))? + extra);
                    }
                }
            }
        }
    }
    Ok(())
}
