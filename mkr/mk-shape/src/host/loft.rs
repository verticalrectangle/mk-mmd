//! `geo`'s words for a body lofted from sections: control points, stations, panel gaps, the loft and what is cut out of it
//! (`core/shell`), under the Python's names, places and defaults. A point is (name, x, z, y, crease), a station (y, points,
//! hard, ring), a gap (y, width, depth, cols, mat): plain tuples.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use mk_geo::shell::*;

use super::geo::{Take, mesh, role, rows2};
use super::makers::lasting;
use super::words::rows3;
use super::{Shape, plain};
use crate::lang::{Call, Handle, Res, Value, type_error};

type Held = Mutex<Loft>;

fn name(v: &Value) -> Res<Cow<'static, str>> {
    Ok(lasting(v.need_str("a point's name")?).into())
}
fn between(v: Option<&Value>) -> Res<Option<[Cow<'static, str>; 2]>> {
    let Some(v) = v.filter(|v| !v.is_none()) else { return Ok(None) };
    match &v.items()?[..] {
        [a, b] => Ok(Some([name(a)?, name(b)?])),
        _ => Err(type_error("cols: the names of the first and the last point")),
    }
}
fn point(v: &Value) -> Res<Pt> {
    let [n, x, z, y, crease] = &v.items()?[..] else { return Err(type_error("a point of a section is pt(name, x, z, y, crease)")) };
    Ok(pt(name(n)?, x.need_number("x")?, z.need_number("z")?).y(y.need_number("y")?).crease(crease.need_number("crease")?))
}
fn stations(v: &Value) -> Res<Vec<Station>> {
    v.items()?.iter().map(|s| {
        let [y, pts, hard, ring] = &s.items()?[..] else { return Err(type_error("a loft goes through stations: station(y, pts, hard, ring)")) };
        let mut s = station(y.need_number("y")?, pts.items()?.iter().map(point).collect::<Res<_>>()?);
        s.hard = hard.truthy()?;
        s.ring = match ring.number() {
            Some(0.0) => RingCrease::None,
            Some(w) => RingCrease::All(w),
            None => {
                let [w, a, b] = &ring.items()?[..] else { return Err(type_error("ring: a weight, or (weight, first point, last point)")) };
                RingCrease::Between(w.need_number("ring")?, name(a)?, name(b)?)
            }
        };
        Ok(s)
    }).collect()
}
fn gaps(v: &Value) -> Res<Vec<Gap>> {
    v.items()?.iter().map(|g| {
        let [y, width, depth, cols, mat] = &g.items()?[..] else { return Err(type_error("gaps: gap(y, width, depth, cols, mat) each")) };
        Ok(Gap {
            y: y.need_number("y")?, width: width.need_number("width")?, depth: depth.need_number("depth")?,
            cols: between(Some(cols))?.map(|[a, b]| (a, b)), mat: role(mat, "mat")?,
        })
    }).collect()
}

fn fields(names: &[&str], values: Vec<Value>) -> Res<Value> {
    let mut d = crate::lang::Dict::default();
    names.iter().zip(values).try_for_each(|(n, v)| d.set((*n).into(), v))?;
    Ok(crate::lang::record(d))
}

impl Shape {
    /// `None`: it is none of these.
    pub(super) fn loft_word(&mut self, word: &str, call: &Call) -> Res<Option<Value>> {
        let a = Take(call);
        let or = |i: usize, n: &str, or: Value| a.get(i, n).cloned().unwrap_or(or);
        Ok(Some(match word {
            "pt" => fields(&["name", "x", "z", "y", "crease"], vec![
                a.need(0, "name")?.need_str("name")?.into(), a.req(1, "x")?.into(), a.req(2, "z")?.into(), a.num(3, "y", 0.0)?.into(), a.num(4, "crease", 0.0)?.into(),
            ])?,
            "station" => fields(&["y", "pts", "hard", "ring"], vec![
                a.req(0, "y")?.into(), Value::tuple(a.need(1, "pts")?.items()?.to_vec()), a.flag(2, "hard", false)?.into(), or(3, "ring", 0.0.into()),
            ])?,
            "gap" => fields(&["y", "width", "depth", "cols", "mat"], vec![
                a.req(0, "y")?.into(), a.num(1, "width", 0.006)?.into(), a.num(2, "depth", 0.003)?.into(), or(3, "cols", Value::None), i64::from(a.mat(4)?).into(),
            ])?,
            // (stations, spacing, mirror, caps, cap_bulge, cap_rings, gaps, uv, mat): `.mesh`, `.assign(mat, y, cols, side)`
            "loft" => {
                let caps = match a.get(3, "caps") {
                    None => [true; 2],
                    Some(v) => match &v.items()?[..] {
                        [a, b] => [!a.is_none(), !b.is_none()],
                        _ => return Err(type_error("caps: \"fan\" or None at each end")),
                    },
                };
                let o = LoftOpts {
                    spacing: a.num(1, "spacing", 0.06)?.into(), mirror: a.flag(2, "mirror", true)?, caps, cap_bulge: a.pair(4, "cap_bulge", [0.0; 2])?,
                    cap_rings: a.whole(5, "cap_rings", 2)?, gaps: a.get(6, "gaps").map_or(Ok(Vec::new()), gaps)?, uv: a.flag(7, "uv", false)?, mat: a.mat(8)?,
                };
                let l = plain(loft(&stations(a.need(0, "stations")?)?, o))?;
                Value::from(Handle::new("loft", super::NEXT.fetch_add(1, super::Ordering::Relaxed), Arc::new(Held::new(l))))
            }
            // (center (y, z), radius, x0, x1, flare, lip, seg, lip_n, mat): the solid a round wheel arch is cut with
            "arch_cutter" => {
                let [y, z] = a.need(0, "center")?.point("center")?;
                let o = ArchOpts { flare: a.num(4, "flare", 0.025)?, lip: a.num(5, "lip", 0.03)?, seg: a.whole(6, "seg", 64)?, lip_n: a.whole(7, "lip_n", 4)?, mat: a.mat(8)? };
                mesh(arch_cutter((y, z), a.req(1, "radius")?, a.req(2, "x0")?, a.req(3, "x1")?, o))
            }
            // (c, R, a0, a1, n): n + 1 points on a circle, from a0 to a1 (radians)
            "arc" => rows2(&arc(a.need(0, "c")?.point::<2>("c")?, a.req(1, "R")?, a.req(2, "a0")?, a.req(3, "a1")?, a.whole(4, "n", 1)?)),
            // (path, up, closed) -> (along, across, up) at each point
            "frames" => {
                let f = frames(&a.path(0, "path")?, a.point(1, "up")?, a.flag(2, "closed", false)?);
                let (u, v): (Vec<_>, Vec<_>) = f.into_iter().unzip();
                let t: Vec<_> = u.iter().zip(&v).map(|(u, v)| u.cross(*v)).collect();
                Value::tuple(vec![rows3(&t), rows3(&u), rows3(&v)])
            }
            // (mesh, levels, bevel, cutters, cutter_role): what is to be a smooth shell, for `kit.shell_object`
            "smooth" => {
                fields(&["mesh", "levels", "bevel", "cutters", "cutter_role"], vec![
                    a.need(0, "mesh")?.clone(), or(1, "levels", 2i64.into()), or(2, "bevel", Value::None), or(3, "cutters", Value::tuple(Vec::new())), or(4, "cutter_role", Value::None),
                ])?
            }
            _ => return Ok(None),
        }))
    }

    pub(super) fn loft_attr(of: &Handle, name: &str) -> Option<Value> {
        (name == "mesh").then(|| of.of::<Held>().map(|l| mesh(l.lock().expect("no maker panics").mesh.clone())))?
    }
    pub(super) fn loft_method(of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        let Some(l) = of.of::<Held>().filter(|_| name == "assign") else { return Ok(None) };
        call.only(&["mat", "y", "cols", "side"])?;
        let a = Take(call);
        let y = a.get(1, "y").map(|y| y.point::<2>("y")).transpose()?.map(|[a, b]| (a, b));
        let cols = between(a.get(2, "cols"))?;
        let side = a.get(3, "side").map(|s| s.need_number("side")).transpose()?.map(|s| s as i32);
        of.changes();
        l.lock().expect("no maker panics").assign(a.mat(0)?, y, cols.as_ref().map(|[a, b]| (&**a, &**b)), side);
        Ok(Some(Handle::new(of.kind, of.id, of.data.clone()).into()))
    }
}
