//! Materials of the bedroom's library files that take more than colours and numbers: a printed pattern, a spec of many
//! parts, a set of several.

use std::collections::HashMap;

use mk_mat::field::{Field, Roles, Shine, pattern_material};
use mk_mat::kit::Cols;
use mk_mat::props::{bedroom_decor_clock as clock, bedroom_furniture, bedroom_tech_player as player, bedroom_tech_tape as tape, bedroom_soft_mats as soft, bedroom_tech_lamp as lamp};

use super::Shape;
use super::scene::{cafe_of, material};
use crate::lang::{Call, Dict, Res, Value, error, type_error, value_error};

/// A part of a spec: `spec["ground"]`.
fn part(spec: &Value, name: &str) -> Res<Value> {
    match spec {
        Value::Dict(d) | Value::Record(d) => d.get().named(name).cloned(),
        _ => None,
    }.ok_or_else(|| value_error(format!("the spec has no {name}")))
}
fn number(spec: &Value, name: &str) -> Res<f64> {
    part(spec, name)?.need_number(name)
}
fn count(spec: &Value, name: &str) -> Res<usize> {
    usize::try_from(part(spec, name)?.need_whole(name)?).map_err(|_| value_error(format!("{name} is 0 or more")))
}
fn colour(spec: &Value, name: &str) -> Res<[f64; 4]> {
    part(spec, name)?.point::<4>(name)
}
fn colours(spec: &Value, name: &str) -> Res<Vec<[f64; 4]>> {
    part(spec, name)?.items()?.iter().map(|c| c.point::<4>(name)).collect()
}
type Stops = Vec<(f64, [f64; 4])>;
fn tables(spec: &Value) -> Res<Vec<(Stops, Stops)>> {
    let stops = |v: &Value| -> Res<Stops> {
        v.items()?.iter().map(|s| match &s.items()?[..] {
            [at, c] => Ok((at.need_number("a stop's place")?, c.point::<4>("a stop's colour")?)),
            _ => Err(type_error("a stop is a place and a colour")),
        }).collect()
    };
    part(spec, "tables")?.items()?.iter().map(|t| match &t.items()?[..] {
        [a, b] => Ok((stops(a)?, stops(b)?)),
        _ => Err(type_error("a table is two lists of stops")),
    }).collect()
}

fn quilt(s: &Value) -> Res<soft::Quilt> {
    Ok(soft::Quilt {
        nx: count(s, "nx")?, ny: count(s, "ny")?, sx: number(s, "sx")?, sy: number(s, "sy")?, tables: tables(s)?, ground: colour(s, "ground")?,
        colors: colours(s, "colors")?, ink: colour(s, "ink")?, gold: colour(s, "gold")?, blobs: colours(s, "blobs")?, specks: colours(s, "specks")?,
        binding: colour(s, "binding")?, lining: colour(s, "lining")?, pitch: number(s, "pitch")?,
    })
}
fn rug(s: &Value) -> Res<soft::Rug> {
    let (b, edge) = (part(s, "bands")?, part(s, "border")?);
    let span = |name: &str| part(&b, name)?.point::<2>(name);
    Ok(soft::Rug {
        nx: count(s, "nx")?, ny: count(s, "ny")?, sx: number(s, "sx")?, sy: number(s, "sy")?, ox: number(s, "ox")?, oy: number(s, "oy")?, tables: tables(s)?,
        colors: colours(s, "colors")?, ground: colour(s, "ground")?, blobs: colours(s, "blobs")?, specks: colours(s, "specks")?,
        width: number(s, "width")?, height: number(s, "height")?,
        bands: soft::Bands {
            edge: number(&b, "edge")?, band: span("band")?, line: span("line")?, saw: span("saw")?, saw_pitch: number(&b, "saw_pitch")?, inner: span("inner")?,
            field: number(&b, "field")?,
        },
        border: Cols(["edge", "band", "line", "saw", "saw2", "inner"].into_iter().map(|n| Ok((n, colour(&edge, n)?))).collect::<Res<_>>()?),
    })
}

/// A file's expression (`kind`, `op`, `args`, `attrs` and its number `n`) in a field of ours.
pub(super) fn term(f: &Field, e: &Value, known: &mut HashMap<i64, u32>) -> Res<u32> {
    let n = part(e, "n")?.need_whole("n")?;
    if let Some(id) = known.get(&n) {
        return Ok(*id);
    }
    let args = part(e, "args")?.items()?.iter().map(|a| term(f, a, known)).collect::<Res<Vec<_>>>()?;
    let (kind, op) = (part(e, "kind")?, part(e, "op")?);
    let id = f.term(kind.need_str("kind")? == "c", op.need_str("op")?, &args, &part(e, "attrs")?.to_json(), part(e, "out")?.need_whole("out")? as u8)
        .map_err(|e| error("ValueError", e.to_string()))?;
    known.insert(n, id);
    Ok(id)
}

impl Shape {
    /// `None`: it is none of these.
    pub(super) fn room(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        let kit = || -> Res<&mk_mat::kit::Kit> { Ok(&cafe_of(call.need(0, "K")?, "K")?.kit) };
        let m = match name {
            "bedroom_soft_mats.quilt" | "bedroom_soft_mats.lining" => {
                call.only(&["K", "spec"])?;
                let spec = quilt(call.need(1, "spec")?)?;
                if name.ends_with("quilt") { soft::quilt(kit()?, &spec) } else { soft::lining(kit()?, &spec) }
            }
            "bedroom_soft_mats.rug_wool" => {
                call.only(&["K", "spec"])?;
                soft::rug_wool(kit()?, &rug(call.need(1, "spec")?)?)
            }
            "bedroom_furniture.fabric_mat" => {
                call.only(&["K", "base", "color", "sheen", "stripe", "thread"])?;
                let stripe = match call.get(4, "stripe").filter(|v| !v.is_none()) {
                    None => None,
                    Some(v) => match &v.items()?[..] {
                        [z, h, c] => Some((z.need_number("stripe")?, h.need_number("stripe")?, c.point::<4>("stripe")?)),
                        _ => return Err(type_error("stripe is (height, half width, colour)")),
                    },
                };
                let thread = call.get(5, "thread").filter(|v| !v.is_none()).map(|v| v.point::<4>("thread")).transpose()?;
                bedroom_furniture::fabric_mat(kit()?, call.need(1, "base")?.need_str("base")?, call.need(2, "color")?.point("color")?, call.need(3, "sheen")?.point("sheen")?, stripe, thread)
            }
            // (K, name, pal, colour, plane): `colour` is an expression over the object's own (x, y) or (x, z)
            "bedroom_decor_nodes.pattern_material" => {
                call.only(&["K", "name", "pal", "colour", "plane", "rough", "coat", "spec", "bump"])?;
                let upright = match call.get(4, "plane").map_or(Ok("xy"), |v| v.need_str("plane"))? {
                    "xy" => false,
                    "xz" => true,
                    p => return Err(value_error(format!("plane is xy or xz, not {p}"))),
                };
                if call.number(7, "spec", 0.5)? != 0.5 {
                    return Err(value_error("spec is 0.5"));
                }
                let k = cafe_of(call.need(0, "K")?, "K")?;
                let field = Field::default();
                let colour = field.ink(term(&field, call.need(3, "colour")?, &mut HashMap::new())?);
                let roles = Roles::new(&k.kit, &k.table()).map_err(|e| error("ValueError", e.to_string()))?;
                let shine = Shine { rough: call.number(5, "rough", 0.4)?, coat: call.number(6, "coat", 0.0)?, bump: call.number(8, "bump", 0.0)? };
                pattern_material(&roles, call.need(1, "name")?.need_str("name")?, &field, colour, upright, shine)
            }
            "bedroom_tech_player.make_materials" => {
                call.only(&["K", "C"])?;
                let all = player::make_materials(kit()?, &super::makers::cols::<4>(call.need(1, "C")?, "C")?);
                let mut d = Dict::default();
                for (role, m) in all {
                    d.set(role.into(), material(self.live()?.material(m)))?;
                }
                return Ok(Some(d.into()));
            }
            // (K, C, prefix): [shell, window], [label, hub, tape, dark, steel]
            "bedroom_tech_tape.cassette_materials" => {
                call.only(&["K", "C", "prefix"])?;
                let prefix = call.get(2, "prefix").map_or(Ok(""), |v| v.need_str("prefix"))?;
                let (shell, body) = tape::cassette_materials(kit()?, &super::makers::cols::<4>(call.need(1, "C")?, "C")?, prefix);
                let k = self.live()?;
                let mut list = |all: Vec<_>| Value::from(all.into_iter().map(|m| material(k.material(m))).collect::<Vec<Value>>());
                return Ok(Some(Value::tuple(vec![list(shell), list(body)])));
            }
            "bedroom_decor_clock.led_mat" => {
                call.only(&["K", "base", "colour", "dark", "on", "off", "level"])?;
                let level = call.get(6, "level").filter(|v| !v.is_none()).map(|v| v.need_str("level")).transpose()?;
                let (colour, dark) = (call.need(2, "colour")?.point("colour")?, call.need(3, "dark")?.point("dark")?);
                clock::led_mat(kit()?, call.need(1, "base")?.need_str("base")?, colour, dark, call.need(4, "on")?.need_number("on")?, call.need(5, "off")?.need_number("off")?, level)
            }
            "bedroom_tech_lamp.make_materials" => {
                call.only(&["K", "paint_spec"])?;
                let all = lamp::make_materials(kit()?, call.need(1, "paint_spec")?.need_str("paint_spec")?);
                let mut d = Dict::default();
                for (role, m) in all {
                    d.set(role.into(), material(self.live()?.material(m)))?;
                }
                return Ok(Some(d.into()));
            }
            _ => return self.night(name, call),
        };
        Ok(Some(material(self.live()?.material(m))))
    }
}
