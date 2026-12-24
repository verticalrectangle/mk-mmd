//! Grip frames in the world: where a prop's grip frame lies and where the wrist goes for a solved grip.
//!
//! A grip solver gives `target_in_wrist`: the style's grip frame expressed in the wrist bone's rest frame at the wrist's
//! head. The build knows the grip frame G in the world (from the prop's card and its current transform), so the wrist's head
//! frame is `W = G inv(target_in_wrist)`; the arm IK's goal acts on the bone's tail, the head frame moved along the bone by
//! its length. Frames are 4x4 matrices whose columns are x, y, z and the origin. Grade A for the wrist's goal, B for the
//! frames.

use crate::fretting::{self as fr, Neck};
use crate::nums::{Table, float, float_or, floats, have, int, square};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec3};
use mk_base::exact;
use mk_base::pyjson::{Repr, g};
use serde_json::{Value, json};

/// The palm on the side of a wheel's rim that faces the character.
pub const WHEEL_APPROACH: f64 = 90.0;
/// The fingers round the outside of the rim, then the front.
pub const WHEEL_WRAP: i64 = -1;
/// deg: a pick's squeeze axis leans from the bass side toward the neck (or the bridge).
pub const STRUM_LEAN: f64 = 45.0;
/// m: the pick hand's skin stays this far above the strings' plane (a card or a hand may ask more).
pub const STRUM_CLEAR: f64 = 0.004;
/// deg: the wrist anywhere on the hand's side of the pick (the arm places it).
pub const STRUM_HEADING: f64 = 90.0;
/// deg: held across, the fingers lie along the pick's width within this (the wrist bends for it).
pub const ACROSS_HEADING: f64 = 35.0;

/// How the fingers lie on a pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// The index finger and the thumb point down the pick at the strings, its tip beyond their tips and its wide end between
    /// them, in the open (a card held by its edge).
    Along,
    /// The thumb lies across the pick along the strings, its pad on the wide end, and the tip comes out under the thumb's side
    /// toward the strings: how a plectrum is held.
    Across,
}

fn unit(v: DVec3) -> Result<DVec3> {
    let n = v.length();
    if n < 1e-12 {
        bail!("a direction of zero length");
    }
    Ok(v / n)
}

fn frame(x: DVec3, y: DVec3, z: DVec3, origin: DVec3) -> DMat4 {
    DMat4::from_mat3_translation(DMat3::from_cols(x, y, z), origin)
}

/// The grip frame on a ring (steering wheel, hoop) in the world: origin on the tube's centreline at `clock` o'clock, x
/// radially outward there, z the ring's axis, y = z cross x.
///
/// The character looks at the ring along -z (z points at the character: pass `toward`, a point on the character's side, and
/// the axis is flipped if it points away). `up` is the prop's up direction; 12 o'clock is its part square to the axis and 3
/// o'clock lies to the character's right. Gives the axis used, and whether it was flipped, too.
pub fn ring_frame(
    center: DVec3,
    axis: DVec3,
    radius: f64,
    up: DVec3,
    clock: f64,
    toward: Option<DVec3>,
) -> Result<(DMat4, DVec3, bool)> {
    let mut a = unit(axis)?;
    let flipped = toward.is_some_and(|t| (t - center).dot(a) < 0.0);
    if flipped {
        a = -a;
    }
    let u = square(up, a);
    if u.length() < 1e-6 {
        bail!("the ring lies flat (its axis is vertical): 12 o'clock is undefined");
    }
    let u = unit(u)?;
    let right = unit((-a).cross(u))?; // forward x up, the viewer looking along -axis
    let (sin, cos) = (30.0 * clock).to_radians().sin_cos();
    let x = cos * u + sin * right;
    Ok((frame(x, a.cross(x), a, center + radius * x), a, flipped))
}

/// The grip frame on a surface: origin at `point`, z the normal (out of the surface), x the heading laid on the surface.
pub fn surface_frame(point: DVec3, normal: DVec3, heading: DVec3) -> Result<DMat4> {
    let z = unit(normal)?;
    let h = square(heading, z);
    if h.length() < 1e-6 {
        bail!("the hand's heading is along the surface normal");
    }
    let x = unit(h)?;
    Ok(frame(x, z.cross(x), z, point))
}

/// The grip frame on a strap or handle: z the squeeze axis (axis x normal; the thumb's side is the one toward the character
/// when `toward` is given), x = -normal (from the hand toward the held part, the strap's depth `span` runs along it), y = z
/// cross x (along the strap). The origin is `edge` inside the strap's outer face.
pub fn pinch_frame(
    center: DVec3,
    axis: DVec3,
    normal: DVec3,
    span: f64,
    edge: f64,
    toward: Option<DVec3>,
) -> Result<DMat4> {
    let (n, a) = (unit(normal)?, unit(axis)?);
    let z = a.cross(n);
    if z.length() < 1e-6 {
        bail!("a pinch grip needs an axis (along the strap) and a normal (outward) that are not parallel");
    }
    let mut z = unit(z)?;
    if toward.is_some_and(|t| (t - center).dot(z) < 0.0) {
        z = -z;
    }
    Ok(frame(-n, z.cross(-n), z, center + n * (span / 2.0 - edge)))
}

/// The wrist's head frame whose `target_in_wrist` frame lies on `g`, and the arm IK's goal: that frame moved along the bone
/// by its length (the IK acts on the bone's tail).
pub fn wrist_goal(g: &DMat4, target_in_wrist: &DMat4, bone_length: f64) -> Result<(DMat4, DMat4)> {
    let rows = target_in_wrist.transpose().to_cols_array_2d();
    let back = DMat4::from_cols_array_2d(&exact::inv4(&rows)?).transpose();
    let w = *g * back;
    Ok((w, w * DMat4::from_translation(DVec3::new(0.0, bone_length, 0.0))))
}

/// The pinch frame of a pick whose tip rests at `center` on a guitar's strings: x = the pick's direction toward its tip =
/// into the face; z = the squeeze axis from the index's pad to the thumb's: the thumb lies on top of the pick, on the bass
/// side (against `across`, which runs from the lowest string to the highest), leaning `lean` degrees toward the nut (`neck`)
/// or the bridge, as a hand that comes over the body's edge holds a pick (0 holds its face square to the strings' sweep, 90
/// edge on). The origin (midway between the pads) is `tip` above `center`, since the pick's tip stands out that far.
pub fn strum_frame(
    center: DVec3,
    normal: DVec3,
    along: DVec3,
    across: DVec3,
    tip: f64,
    neck: bool,
    lean: f64,
) -> Result<DMat4> {
    let n = unit(normal)?;
    let (a, c) = (square(along, n), square(across, n));
    if a.length() < 1e-6 || c.length() < 1e-6 {
        bail!("a strum zone's string direction or its across direction lies along its normal");
    }
    let (sin, cos) = lean.to_radians().sin_cos();
    let z = unit(-cos * unit(c)? + sin * unit(a)? * if neck { 1.0 } else { -1.0 })?;
    Ok(frame(-n, z.cross(-n), z, center + n * tip))
}

/// How a pick is held: the hand's `hold`, else the strum entry's, else along.
pub fn hold_of(entry: &Table, hand: &Table) -> Result<Hold> {
    let hold = hand.get("hold").or_else(|| entry.get("hold"));
    match hold.map(|h| (h, h.as_str())) {
        None | Some((_, Some("along"))) => Ok(Hold::Along),
        Some((_, Some("across"))) => Ok(Hold::Across),
        Some((h, _)) => bail!("grip {} (strum): hold must be one of along, across, got {}", name_of(entry), h.repr()),
    }
}

fn name_of(entry: &Table) -> String {
    entry.get("name").map_or("'?'".to_owned(), Repr::repr)
}

/// The frame the hand's pinch is solved in for a pick whose frame is `g` ([`strum_frame`]): `g` itself held along, turned a
/// quarter about the squeeze axis held across (the way the fingers lie is then the pick's -y, along the strings from the
/// hand's side). The pick itself stays in `g`.
pub fn hand_frame(g: &DMat4, hold: Hold) -> DMat4 {
    match hold {
        Hold::Along => *g,
        Hold::Across => *g * frame(DVec3::NEG_Y, DVec3::X, DVec3::Z, DVec3::ZERO),
    }
}

/// The hour on a wheel's clock face as the character sees it (12 = top, 3 = its right) the hand holds it at.
pub fn clock_of(hand: &Table, right: bool) -> Result<f64> {
    float_or(hand, "clock", if right { 2.0 } else { 10.0 })
}

/// What a grip solver is asked: a style, the prop's numbers and the solver's own.
#[derive(Clone, Debug)]
pub struct Style {
    pub name: &'static str,
    pub prop: Table,
    pub params: Table,
}

fn style(name: &'static str, prop: Value, mut params: Table, more: Value) -> Style {
    let table = |v: Value| if let Value::Object(t) = v { t } else { Table::new() };
    params.extend(table(more));
    Style { name, prop: table(prop), params }
}

/// The style, prop and solver numbers for a `use.grip` card entry and the pose's hand table that names it.
///
/// ```text
/// ring / wheel   style wheel, prop {radius, tube}; hand keys approach (default 90) and wrap (default -1)
/// pen            style pen, prop {length, radius, tip, nib_offset}; needs the hand's `posture` (pen grips are tuned for one
///                hand shape and do not generalise yet)
/// pinch          style pinch, prop {width, depth = span, length}; hand key edge
/// neck           style neck, prop = the neck problem ([`fr::solver_prop`]) for the hand's `fret` (the position) and `chord`;
///                hand key press (the pad's place behind the wire)
/// strum          style pinch of the card's `pick` {thickness, length, width, tip}: edge = length - tip (hand key `tip`
///                overrides the card's), stop = tip - clear (the hand stays above the strings: in [`strum_frame`] they lie
///                at x = tip; `clear` is the hand's key, else the card entry's). Held across, the same slab in the hand's
///                frame: depth = the pick's width with the pads on its middle line, length = twice its longer end, and the
///                stop on y
/// ```
pub fn card_style(entry: &Table, hand: &Table) -> Result<Style> {
    let kind = entry.get("type").and_then(Value::as_str).unwrap_or("");
    let name = name_of(entry);
    let need = |keys: &[&str]| -> Result<Table> {
        let missing: Vec<&str> = keys.iter().copied().filter(|k| have(entry, k).is_none()).collect();
        if !missing.is_empty() {
            bail!("grip {name} ({kind}): the card lacks {}", missing.join(", "));
        }
        Ok(keys.iter().map(|k| ((*k).to_owned(), entry[*k].clone())).collect())
    };
    let mut params = Table::new();
    if let Some(seeds) = have(hand, "seeds") {
        params.insert("seeds".into(), int(seeds)?.into());
    }
    match kind {
        "ring" | "wheel" => {
            let approach = float_or(hand, "approach", WHEEL_APPROACH)?;
            let wrap = hand.get("wrap").map_or(Ok(WHEEL_WRAP), int)?;
            Ok(style("wheel", need(&["radius", "tube"])?.into(), params, json!({"approach": approach, "wrap": wrap})))
        }
        "pen" => {
            let Some(posture) = hand.get("posture").filter(|p| p.is_object()) else {
                bail!(
                    "grip {name} (pen): a pen grip needs `posture` (a table with the nib, shoulder, pole and table of the \
                     writing arm); pen grips are tuned for one hand shape and do not generalise yet"
                );
            };
            let mut prop = need(&["length", "radius"])?;
            for k in ["tip", "nib_offset"] {
                if let Some(v) = have(entry, k) {
                    prop.insert(k.into(), v.clone());
                }
            }
            params.insert("posture".into(), posture.clone());
            // {finger: numbers} with as many numbers as each finger asks, None when it is anything else
            let lists = |v: &Value, sizes: &[(&str, usize)]| -> Option<Value> {
                let mut out = Table::new();
                for (k, v) in v.as_object()? {
                    let n = sizes.iter().find(|s| s.0 == k)?.1;
                    out.insert(k.clone(), v.as_array().filter(|a| a.len() == n).and_then(|_| floats(v).ok())?.into());
                }
                Some(out.into())
            };
            if let Some(c) = have(hand, "contacts") {
                // where the pads take the barrel
                let slots = lists(c, &[("index", 3), ("thumb", 3), ("middle", 3)]).ok_or_else(|| {
                    anyhow!(
                        "grip {name} (pen): contacts = {{index, thumb, middle}}, each [clock deg, from m, to m] along the \
                         barrel from the nib"
                    )
                })?;
                params.insert("slots".into(), slots);
            }
            if let Some(c) = have(hand, "curls") {
                // the joint bends wanted
                let curls = lists(c, &[("index", 3), ("middle", 3), ("thumb", 2)]).ok_or_else(|| {
                    anyhow!(
                        "grip {name} (pen): curls = {{index = [mcp, pip, dip], middle = [mcp, pip, dip], thumb = [mcp, \
                         ip]}}, degrees of bend"
                    )
                })?;
                params.insert("curls".into(), curls);
            }
            Ok(Style { name: "pen", prop, params })
        }
        "pinch" => {
            let mut prop = need(&["width"])?;
            for (key, from) in [("depth", "span"), ("length", "length")] {
                if let Some(v) = have(entry, from) {
                    prop.insert(key.into(), v.clone());
                }
            }
            if let Some(edge) = have(hand, "edge") {
                params.insert("edge".into(), float(edge)?.into());
            }
            Ok(Style { name: "pinch", prop, params })
        }
        "neck" => {
            let (Some(fret), Some(chord)) = (have(hand, "fret"), have(hand, "chord")) else {
                bail!(
                    "grip {name} (neck): give `fret` (the position, under the index finger) and `chord` ({} or a table)",
                    fr::chord_names()
                );
            };
            let neck = Neck::read(entry)?;
            let chord = fr::shape(chord, neck.strings.len())?;
            let prop = fr::solver_prop(&neck, &chord, int(fret)?, float_or(hand, "press", fr::PRESS)?)?.0;
            Ok(Style { name: "neck", prop, params })
        }
        "strum" => {
            let pick = have(entry, "pick").and_then(Value::as_object);
            let size = pick.and_then(|p| Some((have(p, "thickness")?, have(p, "length")?, have(p, "width")?, p)));
            let Some((thickness, length, width, pick)) = size else {
                bail!("grip {name} (strum): the card needs `pick` {{thickness, length, width, tip}}");
            };
            let (thickness, length, width) = (float(thickness)?, float(length)?, float(width)?);
            let tip = float_or(hand, "tip", float_or(pick, "tip", 0.008)?)?;
            let mm = |m: f64| g(m * 1e3);
            if !(0.0 < tip && tip < length) {
                let (tip, length) = (mm(tip), mm(length));
                bail!("grip {name} (strum): the pick's tip ({tip} mm) must be inside its length ({length} mm)");
            }
            let clear = float_or(hand, "clear", float_or(entry, "clear", STRUM_CLEAR)?)?;
            if !(0.0 < clear && clear <= tip) {
                bail!(
                    "grip {name} (strum): clear ({} mm, the skin's distance from the strings) must be above 0 and at most the \
                     pick's tip ({} mm)",
                    mm(clear),
                    mm(tip)
                );
            }
            let stop = tip - clear;
            Ok(match hold_of(entry, hand)? {
                // the slab turned with the hand: the pick's width under the fingers, its length across them
                Hold::Across => style(
                    "pinch",
                    json!({"width": thickness, "depth": width, "length": 2.0 * (length - tip).max(tip)}),
                    params,
                    json!({"edge": 0.5 * width, "heading": ACROSS_HEADING, "stop": stop, "stop_axis": "y"}),
                ),
                Hold::Along => style(
                    "pinch",
                    json!({"width": thickness, "depth": length, "length": width}),
                    params,
                    json!({"edge": length - tip, "heading": STRUM_HEADING, "stop": stop}),
                ),
            })
        }
        _ => {
            let kind = entry.get("type").unwrap_or(&Value::Null).repr();
            bail!("grip {name}: type {kind} has no grip style (ring, pen, pinch, neck, strum)")
        }
    }
}
