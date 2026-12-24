//! What the truck's and the convertible's files call beside the common words: their paints, which read the root's animated
//! properties, a picture on a van's wall, and rays against a finished shell.

use glam::DVec3;
use mk_geo::Probe;
use mk_mat::graph::Group;
use mk_mat::ng::params_group;
use mk_mat::props::convertible_mats::{self as convertible, BarGraph};
use mk_mat::props::convertible_palette as colours;
use mk_mat::props::semi_truck_mats as truck;
use mk_scene::Val;

use super::makers::Make;
use super::scene::{handle, material, object_of, pal_of};
use super::{Shape, plain};
use crate::lang::{Array, Call, Res, Value, value_error};

fn part(o: &Value, name: &str) -> Res<Value> {
    match o {
        Value::Dict(d) | Value::Record(d) => d.get().named(name).cloned(),
        _ => None,
    }.ok_or_else(|| value_error(format!("the table has no {name}")))
}

/// The same roles for mk-mat's makers: of a `kit.Pal`, or of a file's own record with `palette` and `specs`.
fn pal(p: &Value) -> Res<colours::Pal> {
    if let Value::Record(_) = p {
        let texts = |name: &str| -> Res<Vec<(String, String)>> {
            let Value::Dict(d) = part(p, name)? else { return Err(value_error(format!("pal: {name} is no table"))) };
            d.get().iter().map(|(k, v)| Ok((k.need_str(name)?.to_owned(), v.need_str(name)?.to_owned()))).collect()
        };
        let (slots, specs) = (texts("palette")?, texts("specs")?);
        return named(slots.iter().map(|(k, v)| (&**k, &**v)), &specs);
    }
    let p = pal_of(p)?;
    named(p.palette.slots(), &p.specs)
}
fn named<'a>(slots: impl Iterator<Item = (&'a str, &'a str)>, specs: &[(String, String)]) -> Res<colours::Pal> {
    let specs: Vec<(&str, &str)> = specs.iter().map(|(r, s)| (r.as_str(), s.as_str())).collect();
    plain(colours::Pal::new(&slots.collect::<Vec<_>>(), &specs))
}

impl Shape {
    /// The paints of `module` (`semi_truck_mats`, `convertible_mats`), each made by its role: `params` names the root's properties
    /// they read, `bar` is where the convertible's bar graph lies {first, last, axis, cells}. `None`: another family.
    pub(super) fn car_paints(&mut self, module: &str, call: &Call) -> Res<Option<Make>> {
        let truck = match module {
            "semi_truck_mats" => true,
            "convertible_mats" => false,
            _ => return Ok(None),
        };
        let colours = pal(call.need(1, "pal")?)?;
        let params = call.need(4, "params")?.items()?;
        let bar = call.get(5, "bar").map(|b| -> Res<BarGraph> {
            let at = |name: &str| part(b, name)?.point::<3>(name).map(DVec3::from);
            Ok(BarGraph { first: at("first")?, last: at("last")?, axis: at("axis")?, cells: part(b, "cells")?.need_number("cells")? })
        }).transpose()?;
        let k = self.live()?;
        let now = |name: &str| k.sc[k.root].custom.0.get(name).and_then(Val::as_f64).unwrap_or(0.0);
        let params = params.iter().map(|p| p.need_str("params").map(|p| (p, now(p)))).collect::<Res<Vec<_>>>()?;
        let group: Group = params_group(&k.name, &params, k.name_of(k.root));
        k.group(&group);
        Ok(Some(Box::new(move |name, role, _, _| if truck {
            truck::Materials { name, pal: &colours, params: &group }.get(role)
        } else {
            convertible::Materials { name, pal: &colours, params: &group, bar }.get(role)
        })))
    }

    /// (name, side, path, panel [u0, u1, v0, v1], fit, skin): a wall's finish with a picture over its panel
    pub(super) fn mural(&mut self, call: &Call) -> Res<Value> {
        call.only(&["name", "side", "path", "panel", "fit", "skin"])?;
        let (name, side) = (call.need(0, "name")?.need_str("name")?, call.need(1, "side")?.need_str("side")?);
        let k = self.live()?;
        let path = mk_kit::picture_card::locate(k, call.need(2, "path")?.need_str("path")?);
        let unread = || value_error(format!("semi_truck: the mural {} has no pixels that can be read", path.display()));
        let [w, h] = mk_kit::photoworld::size(&path).map_err(|_| unread())?;
        let image = k.load_image(&path, "sRGB").ok_or_else(unread)?;
        let panel = call.need(3, "panel")?.point("panel")?;
        let m = truck::mural(name, side, &image, w / h, panel, call.need(4, "fit")?.need_str("fit")?, call.need(5, "skin")?.point("skin")?);
        Ok(material(k.material(m)))
    }

    /// `kit.probe(o)`: rays against an object's mesh, in its own frame, or against a mesh.
    pub(super) fn probe(&mut self, call: &Call) -> Res<Value> {
        call.only(&["o"])?;
        if let Ok(m) = super::geo::mesh_of(call.need(0, "o")?, "o") {
            return Ok(handle("probe", Probe::from_mesh(&super::geo::held(m))));
        }
        let o = object_of(call.need(0, "o")?, "o")?;
        Ok(handle("probe", self.live()?.probe(o)))
    }

    pub(super) fn probe_method(p: &Probe, name: &str, call: &Call) -> Res<Option<Value>> {
        Ok(Some(match name {
            // (origin, direction): the nearest hit (distance, point, unit normal facing the origin), or None
            "ray" => {
                call.only(&["origin", "direction"])?;
                let point = |v: DVec3| Array::floats(v.to_array().to_vec(), &[3]).value();
                let d = DVec3::from(call.need(1, "direction")?.point::<3>("direction")?).normalize();
                p.ray(call.need(0, "origin")?.point::<3>("origin")?, d).map_or(Value::None, |h| Value::tuple(vec![h.t.into(), point(h.point), point(h.normal)]))
            }
            // (x, y, z0=10): how high the top-most surface is there, or None
            "height" => {
                call.only(&["x", "y", "z0"])?;
                let z0 = call.get(2, "z0").map_or(Ok(10.0), |v| v.need_number("z0"))?;
                p.height(call.need(0, "x")?.need_number("x")?, call.need(1, "y")?.need_number("y")?, z0).map_or(Value::None, Value::from)
            }
            _ => return Ok(None),
        }))
    }
}
