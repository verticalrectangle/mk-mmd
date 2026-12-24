//! The materials of the café's corner room: its window glass, the street behind it and its world. What they read of the
//! room is a `kit.params(...)` ([`super::house`]); `C` are the street's colours by name, a list where there are several.

use mk_base::rng::PyRandom;
use mk_kit::Pixels;
use mk_mat::kit::Cols;
use mk_mat::sets::{cafe, cafe_glass, cafe_street::Outside};

use super::{Shape, fog};
use super::house::room_of;
use super::makers::{cols, lasting};
use super::scene::material;
use crate::lang::{Call, Res, Value, type_error, value_error};

/// The street's colours: `pavers = [a, b]` as `pavers.0` and `pavers.1`.
fn street(v: &Value) -> Res<Cols<4>> {
    let Value::Dict(d) = v else { return Err(type_error(format!("C: colours by name are needed, not {}", v.said()))) };
    let mut all = Vec::new();
    for (k, c) in d.get().iter() {
        let k = k.need_str("C")?;
        match c {
            Value::List(_) => {
                for (i, c) in c.items()?.iter().enumerate() {
                    all.push((lasting(&format!("{k}.{i}")), c.point("C")?));
                }
            }
            c => all.push((lasting(k), c.point("C")?)),
        }
    }
    Ok(Cols(all))
}

impl Shape {
    /// `None`: it is none of these.
    pub(super) fn cafe_set(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        let outside = || -> Res<Outside> { Ok(Outside { r: room_of(call.need(0, "R")?, "R")?, c: street(call.need(1, "C")?)? }) };
        let m = match name {
            // (R, L): the room's ambient becomes the world
            "cafe.build_world" => {
                call.only(&["R", "L"])?;
                let w = cafe::build_world(&room_of(call.need(0, "R")?, "R")?, &cols(call.need(1, "L")?, "L")?);
                self.live()?.world_of(w, &[]);
                return Ok(Some(Value::None));
            }
            // (name): the picture of the pane's condensation -> its name
            "cafe_glass.fog" => {
                call.only(&["name"])?;
                let name = call.need(0, "name")?.need_str("name")?;
                let ([w, h], px) = fog::picture();
                let rows = px.chunks_exact(w).rev().flatten().map(|&g| [g, g, g, 1.0]).collect();
                self.live()?.image(name, [w as u32, h as u32], Pixels::Floats(rows), "Non-Color");
                return Ok(Some(name.into()));
            }
            // (R, name, splats, seed, fog_tint, image, kind): the pane; `splats`: (seconds, u, v, radius) of every drop that lands
            "cafe_glass.mat_glass" => {
                call.only(&["R", "name", "splats", "seed", "fog_tint", "image", "kind"])?;
                let (r, name) = (room_of(call.need(0, "R")?, "R")?, call.need(1, "name")?.need_str("name")?);
                let kind = call.need(6, "kind")?.need_str("kind")?;
                let kind = ["refract", "clear"].into_iter().find(|k| *k == kind).ok_or_else(|| value_error(format!("kind is refract or clear, not {kind}")))?;
                let drops = cafe_glass::splat_group(&format!("{name}_splat"));
                let m = cafe_glass::mat_glass(
                    name, r.params, &drops, &call.need(2, "splats")?.rows("splats")?, &mut PyRandom::new(call.need(3, "seed")?.need_whole("seed")?),
                    call.need(4, "fog_tint")?.point("fog_tint")?, call.need(5, "image")?.need_str("image")?, kind,
                );
                self.live()?.group(&drops);
                m
            }
            // (R, C, name, colour, mist): a plain wall outside; `mist`: from, to (metres) and how much of the haze
            "cafe_street.wall" => {
                call.only(&["R", "C", "name", "colour", "mist"])?;
                let colour: [f64; 4] = call.need(3, "colour")?.point("colour")?;
                let mist = call.get(4, "mist").filter(|v| !v.is_none()).map(|v| v.point("mist")).transpose()?;
                outside()?.mat_out(call.need(2, "name")?.need_str("name")?, |_| (colour.into(), None), 1.0, mist)
            }
            // (R, C, rig, kind): one shell of a bolt; `kind`: core, halo or glow and which of the two shapes, `core0`
            "cafe_street.mat_bolt" => {
                call.only(&["R", "C", "rig", "kind"])?;
                outside()?.mat_bolt(call.need(2, "rig")?.need_number("rig")?, lasting(call.need(3, "kind")?.need_str("kind")?))
            }
            "cafe_street.mat_sky" | "cafe_street.mat_ground" | "cafe_street.mat_facade" | "cafe_street.mat_foliage" | "cafe_street.mat_rain" => {
                call.only(&["R", "C"])?;
                let o = outside()?;
                match name {
                    "cafe_street.mat_sky" => o.mat_sky(),
                    "cafe_street.mat_ground" => o.mat_ground(),
                    "cafe_street.mat_facade" => o.mat_facade(),
                    "cafe_street.mat_foliage" => o.mat_foliage(),
                    _ => o.mat_rain(),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(material(self.live()?.material(m))))
    }
}
