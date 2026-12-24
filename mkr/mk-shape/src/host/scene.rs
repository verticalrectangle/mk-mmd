//! The scene itself, for files that say it object by object (the library's converted files): `geo.lathe(...)`, a mesh as
//! arrays; `kit.object(...)`, `kit.key(...)`: one line each over the verbs of [`mk_kit::Kit`], under the Python's names.
//!
//! While such a file runs, [`Shape::kit`] is the live kit of its part. A word that is wrong in Blender's names panics in the
//! kit; the caller turns that into the file's error, with its line. A file that used the kit is not kept warm.
//!
//! | Of | Words |
//! |---|---|
//! | `geo` | meshes: [`super::geo`] |
//! | `kit` | [`KIT`]: objects, keys, drivers, colours, the card, and `.name .root .clock .materials` |
//! | `kit.materials` | the exact materials of `mk-mat`, `kit.materials.burst.glass(...)`: [`super::makers`] |
//! | `kit.Kit(slots)`, `kit.Pal(slots, roles)` | the two colour tables of the library's makers |

use std::sync::Arc;

use mk_base::palette::Palette;
use mk_base::pyjson::{from_toml, to_toml};
use mk_base::table::Table;
use mk_base::xf::{EulerOrder, Matrix};
use mk_geo::finish::{self, Stored};
use mk_geo::Poly;
use mk_kit::convertible_palette::{Of, Pal};
use mk_kit::picture_card::{Picture, locate};
use mk_kit::{Interp, Kit, Mat, Obj, Pixels, Place, Smooth, Spline, showkit};
use mk_mat::graph::{At, In};
use mk_mat::kit::Kit as Colours;
use mk_scene::{AttributeData, Data, Domain, KeyOptions, MeshId};

use super::geo::{self, Held, Take, held, mesh_of};
use super::{plane, poly};
use super::{Shape, plain};
use crate::lang::{Array, Call, Dict, Handle, Res, Value, Vm, error, type_error, value_error};

const KIT: &[&str] = &[
    "DAWN", "Kit", "PALETTES", "Pal", "aim", "as_collider", "attribute", "bounds", "box", "by_box", "card", "clear_drivers", "clock", "collection", "colors", "constraint", "curve", "custom", "data_file", "describe", "drive", "empty", "euler", "exempt", "hashed", "hook", "image", "key_times", "keys",
    "lean", "light", "linear", "load_image", "material", "materials", "mesh_data", "mesh_obj", "mesh_object", "mirror", "mix", "name", "node_value", "number", "object", "params", "parse", "picture", "points", "poly_object", "prop", "purge", "put_in", "resolve", "rgb", "rgba", "role", "roles", "root",
    "seed_of", "set_fcurve", "shape_key", "shell_data", "shell_object", "srgb", "srgb_to_linear", "thing",
];
const CLOCK: &[&str] = &["end", "fps", "frame", "frame0", "start"];
const COLOURS: &[&str] = &["blend", "card", "collider", "colors", "follow", "p", "resolved", "simple_mat", "empty", "fps", "light", "name", "oname", "p", "prop", "role", "root", "size", "slot", "slots", "to_obj"];
const PAL: &[&str] = &["lin", "mix", "roles", "slot_hex", "slot_lin"];
const OBJECT: &[&str] = &["location", "name", "rotation_euler", "scale", "type"];

/// The colours of the café kit's makers, with the `slots` they came from.
pub(super) struct Cafe {
    pub kit: Colours,
    slots: Value2,
    /// The same, as a table.
    given: toml::Table,
}
impl Cafe {
    pub fn table(&self) -> Table<'_> {
        Table::new(&self.given, "slots")
    }
}
/// `slots` as they were given, outside the engine's thread.
struct Value2(serde_json::Value);
/// `kit.materials.burst`: a module of makers.
struct Makers(String);

pub(super) fn handle<T: std::any::Any + Send + Sync>(kind: &'static str, of: T) -> Value {
    Value::from(Handle::new(kind, super::NEXT.fetch_add(1, super::Ordering::Relaxed), Arc::new(of)))
}
fn held_as<'a, T: 'static>(v: &'a Value, what: &str, kind: &str) -> Res<&'a T> {
    let h = if let Value::Host(h) = v { h.of::<T>() } else { None };
    h.ok_or_else(|| type_error(format!("{what}: {kind} is needed, not {}", v.said())))
}
pub(super) fn object(o: Obj) -> Value {
    // its own number, not a new one: `parent is kit.root` asks whether both are one object
    struct Number(u64);
    impl std::hash::Hasher for Number {
        fn write(&mut self, bytes: &[u8]) {
            bytes.iter().for_each(|b| self.0 = self.0 << 8 | *b as u64);
        }
        fn write_u32(&mut self, v: u32) {
            self.0 = self.0 << 32 | v as u64;
        }
        fn finish(&self) -> u64 {
            self.0
        }
    }
    let mut n = Number(0);
    std::hash::Hash::hash(&o, &mut n);
    Value::from(Handle::new("object", n.0, Arc::new(o)))
}
pub(super) fn object_of(v: &Value, what: &str) -> Res<Obj> {
    held_as::<Obj>(v, what, "an object").copied()
}
/// Whose value a key or a driver is: an object's, its shape keys', a curve's or a light's own, a material's nodes'.
fn data_of(v: &Value, what: &str) -> Res<Data> {
    held_as::<Data>(v, what, "an object").copied().or_else(|e| match v {
        // a material: the numbers of its nodes
        Value::Host(h) => h.of::<Obj>().map(|&o| o.into()).or_else(|| h.of::<Mat>().map(|&m| Data::NodeTree(m))).ok_or(e),
        _ => Err(e),
    })
}
/// A mesh under a name of its own that several objects may show (`kit.mesh_data`).
pub(super) struct Shared(pub MeshId);
pub(super) fn pal_of(v: &Value) -> Res<&Pal> {
    match v {
        Value::Host(h) => h.of::<Pal>().ok_or_else(|| type_error(format!("pal is a kit.Pal, not {}", v.said()))),
        _ => Err(type_error(format!("pal is a kit.Pal, not {}", v.said()))),
    }
}
/// A material of the part, as a file holds it.
pub(super) fn material(m: Mat) -> Value {
    handle("material", m)
}
pub(super) fn material_of(v: &Value, what: &str) -> Res<Mat> {
    held_as::<Mat>(v, what, "a material").copied()
}
pub(super) fn cafe_of<'a>(v: &'a Value, what: &str) -> Res<&'a Cafe> {
    held_as(v, what, "a kit.Kit(slots)")
}
fn numbers(v: &[f64]) -> Value {
    Value::tuple(v.iter().map(|&x| x.into()).collect())
}
/// The size of what the part shows, everything standing where it was put.
fn size(k: &mut Kit) -> Res<Value> {
    plain(k.sc.update())?;
    Ok(mk_kit::cafe_kit::size(k).map(Value::from).to_vec().into())
}
/// Three numbers as the kit stores a place.
fn three(v: Option<&Value>, what: &str, default: f64) -> Res<[f64; 3]> {
    v.filter(|v| !v.is_none()).map_or(Ok([default; 3]), |v| v.point::<3>(what))
}
fn interp(v: Option<&Value>) -> Res<Interp> {
    match v.map_or(Ok("BEZIER"), |v| v.need_str("interp"))? {
        "CONSTANT" => Ok(Interp::Constant),
        "LINEAR" => Ok(Interp::Linear),
        "BEZIER" => Ok(Interp::Bezier),
        i => Err(value_error(format!("interp is \"CONSTANT\", \"LINEAR\" or \"BEZIER\", not {i:?}"))),
    }
}
pub(super) fn toml_of(v: &Value, what: &str) -> Res<toml::Value> {
    to_toml(&v.to_json()).ok_or_else(|| type_error(format!("{what}: {} is no plain value", v.said())))
}
/// A file's dictionary as a prop's `slots` (an entry that is `None` is not there).
pub(super) fn table(v: Option<&Value>) -> Res<toml::Table> {
    match v.filter(|v| !v.is_none()).map(|v| toml_of(v, "slots")).transpose()? {
        None => Ok(toml::Table::new()),
        Some(toml::Value::Table(t)) => Ok(t),
        Some(_) => Err(type_error("slots: a dictionary is needed")),
    }
}
/// `{role: default}` in its order.
fn defaults(v: &Value, what: &str) -> Res<Vec<(String, String)>> {
    let Value::Dict(d) = v else { return Err(type_error(format!("{what}: a dictionary is needed, not {}", v.said()))) };
    d.get().iter().map(|(k, v)| Ok((k.need_str(what)?.to_owned(), v.text()))).collect()
}
fn pairs(v: &[(String, String)]) -> Vec<(&str, &str)> {
    v.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect()
}
pub(super) fn dict(all: impl IntoIterator<Item = (String, Value)>) -> Value {
    let mut d = Dict::default();
    for (k, v) in all {
        d.set(k.as_str().into(), v).expect("a text is a key");
    }
    d.into()
}
fn palette_of(v: &Value) -> Res<Palette> {
    let given = defaults(v, "palette")?;
    plain(mk_base::palette::get(mk_base::palette::DEFAULT, pairs(&given)))
}
/// A value as the kit's custom properties hold it.
fn custom(v: &Value) -> Res<mk_scene::Val> {
    Ok(match v {
        Value::Bool(b) => (*b).into(),
        Value::Int(i) => (*i).into(),
        Value::Float(f) => (*f).into(),
        Value::Str(s) => (***s).into(),
        // a colour, a place
        Value::Tuple(_) | Value::List(_) | Value::Array(_) => serde_json::Value::from(v.numbers("a property")?).into(),
        v => return Err(type_error(format!("a property is a number, a flag, a text or a list of numbers, not {}", v.said()))),
    })
}

impl Shape {
    pub(super) fn live(&mut self) -> Res<&mut Kit> {
        self.direct = true;
        self.kit.as_mut().ok_or_else(|| error("RuntimeError", "`kit` is there while the file is made into a part of a scene"))
    }

    /// `geo`, `kit`: a handle whose methods are the words here.
    pub(super) fn scene_constant(&mut self, name: &str) -> Option<Value> {
        match name {
            // always the same thing: what only reads it stands
            "geo" => Some(Handle::new("geo", 0, Arc::new(())).into()),
            "kit" => Some(handle("kit", ())),
            _ => None,
        }
    }

    /// `None`: not one of these handles, or it has nothing of that name.
    pub(super) fn scene_attr(&mut self, of: &Handle, name: &str) -> Res<Option<Value>> {
        Ok(match of.kind {
            "mesh" => of.of::<Held>().and_then(|m| geo::mesh_attr(m, name)),
            "poly" => of.of::<poly::Held>().and_then(|m| poly::poly_attr(m, name)),
            "loft" => Self::loft_attr(of, name),
            "kit" => match name {
                "name" => Some(self.live()?.name.as_str().into()),
                "root" => Some(object(self.live()?.root)),
                // the film's colours by their slots' names
                "colors" => Some(dict(self.live()?.palette.slots().map(|(k, v)| (k.to_owned(), v.into())))),
                "clock" => Some(handle("clock", ())),
                "materials" => Some(handle("materials", ())),
                "PALETTES" => Some(dict(mk_base::palette::PALETTES.iter().map(|(n, slots)| {
                    ((*n).to_owned(), dict(slots.iter().map(|(k, v)| ((*k).to_owned(), (*v).into()))))
                }))),
                "DAWN" => Some(dict(mk_base::palette::PALETTES.iter().find(|p| p.0 == "rose-pine-dawn").expect("a palette of ours").1.iter().map(|(k, v)| ((*k).to_owned(), (*v).into())))),
                _ => None,
            },
            "clock" => {
                let c = self.live()?.clock;
                match name {
                    "start" => Some(i64::from(c.start).into()),
                    "end" => Some(i64::from(c.end).into()),
                    "frame" => Some(i64::from(c.frame).into()),
                    "fps" => Some(c.rate().into()),
                    "frame0" => Some(c.zero().into()),
                    _ => None,
                }
            }
            "materials" => Some(handle("makers", Makers(name.to_owned()))),
            "object" => {
                let Some(&o) = of.of::<Obj>() else { return Ok(None) };
                let k = self.live()?;
                match name {
                    "name" => Some(k.name_of(o).into()),
                    "location" => Some(numbers(&k.sc[o].location)),
                    "rotation_euler" => Some(numbers(&k.sc[o].rotation_euler)),
                    "scale" => Some(numbers(&k.sc[o].scale)),
                    "type" => Some(k.sc[o].kind.as_str().into()),
                    // a light's or a curve's own settings, to drive one
                    "data" if k.sc[o].kind == "LIGHT" => Some(handle("data", Data::from(k.light_of(o)))),
                    "data" if k.sc[o].kind == "CURVE" => Some(handle("data", Data::from(k.curve_of(o)))),
                    _ => None,
                }
            }
            "colours" => {
                let Some(c) = of.of::<Cafe>() else { return Ok(None) };
                match name {
                    "name" => Some(c.kit.name.as_str().into()),
                    "root" => Some(object(self.live()?.root)),
                    // where an object goes is the kit's business here
                    "coll" => Some(Value::None),
                    "fps" => Some(c.kit.fps.into()),
                    // its colours' own words are the kit's: `K.colors.resolved()`; `p`: the palette
                    "colors" => Some(Value::from(Handle::new(of.kind, of.id, of.data.clone()))),
                    "p" => Some(dict(c.kit.colors.slots().map(|(k, v)| (k.to_owned(), v.into())))),
                    "slots" => Some(super::calls::value(&c.slots.0)),
                    _ => None,
                }
            }
            _ => None,
        })
    }

    pub(super) fn scene_method(&mut self, vm: &mut Vm, of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        match of.kind {
            "geo" => match plane::word(name, call)? {
                None => self.geo(vm, name, call),
                v => Ok(v),
            },
            "mesh" => geo::mesh_method(self, vm, of, name, call),
            "poly" => self.poly_method(of, name, call),
            "loft" => Self::loft_method(of, name, call),
            "kit" => self.kit_word(vm, name, call),
            "makers" => match of.of::<Makers>() {
                Some(m) => self.maker(vm, &format!("{}.{name}", m.0), call),
                None => Ok(None),
            },
            "colours" => match of.of::<Cafe>() {
                Some(c) => self.cafe(c, name, call),
                None => Ok(None),
            },
            "roles" => match of.of::<super::makers::Roles>() {
                Some(r) => self.roles_method(r, name, call),
                None => Ok(None),
            },
            "probe" => match of.of::<mk_geo::Probe>() {
                Some(p) => Self::probe_method(p, name, call),
                None => Ok(None),
            },
            "pal" => match of.of::<Pal>() {
                Some(p) => pal(p, name, call),
                None => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// `mesh.V = ...`: false when it cannot be set.
    pub(super) fn scene_set(&mut self, of: &Handle, name: &str, v: &Value) -> Res<bool> {
        if let Some(m) = of.of::<Held>() {
            of.changes();
            return geo::mesh_set(m, name, v);
        }
        if let Some(m) = of.of::<poly::Held>() {
            of.changes();
            return poly::poly_set(m, name, v);
        }
        if let Some(&m) = of.of::<Mat>() {
            let v = match v {
                Value::Tuple(_) | Value::List(_) | Value::Array(_) => serde_json::Value::from(v.numbers(name)?).into(),
                v => custom(v)?,
            };
            self.live()?.set(m, name, v);
            return Ok(true);
        }
        let Some(&o) = of.of::<Obj>() else { return Ok(false) };
        let k = self.live()?;
        let to = |v: &Value| v.point::<3>(name).map(|p| p.map(|x| x as f32 as f64));
        match name {
            "location" => k.sc.edit(o).location = to(v)?,
            "rotation_euler" => k.sc.edit(o).rotation_euler = to(v)?,
            "scale" => k.sc.edit(o).scale = to(v)?,
            "parent" => k.parent(o, object_of(v, "parent")?),
            // where the light is not traced
            "casts_shadow" => k.casts_shadow(o, v.truthy()?),
            // four rows of four: its place, turn and scale in its parent
            "matrix_basis" => {
                let m = v.rows::<4>(name)?;
                let m: [[f64; 4]; 4] = m.try_into().map_err(|_| type_error("a matrix is four rows of four"))?;
                plain(k.sc.set_basis(o, &Matrix(m.map(|r| r.map(|x| x as f32)))))?;
            }
            // the turn as Euler angles about x, y, z is what every object starts with
            "rotation_mode" if v.str() == Some("XYZ") => {}
            "rotation_mode" => k.rotation_mode(o, v.need_str("rotation_mode")?),
            _ => k.set(o, name, custom(v)?),
        }
        Ok(true)
    }

    /// `object["power"]`: a property the file gave it. `None`: it is no object.
    pub(super) fn scene_item(&mut self, of: &Handle, key: &Value) -> Res<Option<Value>> {
        let Some(&o) = of.of::<Obj>() else { return Ok(None) };
        let name = key.need_str("a property's name")?;
        let x = &self.live()?.sc[o];
        match x.custom.0.get(name) {
            Some(v) => Ok(Some(super::calls::value(&v.to_json()))),
            None => Err(error("KeyError", format!("{} has no property {name}", x.name))),
        }
    }
    /// `object["mk_part"] = ...`
    pub(super) fn scene_set_item(&mut self, of: &Handle, key: &Value, v: &Value) -> Res<bool> {
        let Some(&o) = of.of::<Obj>() else { return Ok(false) };
        let v = custom(v)?;
        self.live()?.custom(o, key.need_str("a property's name")?, v);
        Ok(true)
    }

    /// The names a handle of this kind answers to, for the nearest one to a wrong name.
    pub(super) fn scene_members(kind: &str) -> &'static [&'static str] {
        match kind {
            "geo" => {
                static ALL: std::sync::LazyLock<Vec<&str>> = std::sync::LazyLock::new(|| [geo::WORDS, plane::WORDS, poly::WORDS].concat());
                &ALL
            }
            "mesh" => geo::MESH,
            "poly" => poly::POLY,
            "kit" => KIT,
            "clock" => CLOCK,
            "colours" => COLOURS,
            "pal" => PAL,
            "object" => OBJECT,
            "roles" => &["of", "role", "tortoise"],
            "probe" => &["height", "ray"],
            "loft" => &["assign", "mesh"],
            _ => &[],
        }
    }

    /// The file has run: what waited for its end goes into the kit.
    pub(super) fn scene_end(&mut self) -> Res<()> {
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------ kit.word(...)
    fn kit_word(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Option<Value>> {
        let a = Take(call);
        Ok(Some(match name {
            // (name, mesh, parent, mat_of, loc, rot, normals): degrees, as the library's shell words take them; `normals`: one a
            // corner of its faces in their order, in place of the faces' own
            "mesh_object" => {
                let m = held(mesh_of(a.need(1, "mesh")?, "mesh")?).clone();
                let mats = self.slots_of(vm, &m, a.need(3, "mat_of")?)?;
                let at = Place::at(three(a.get(4, "loc"), "loc", 0.0)?).deg(three(a.get(5, "rot"), "rot", 0.0)?);
                let parent = a.get(2, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let normals = a.get(6, "normals").map(|n| n.rows::<3>("normals")).transpose()?;
                let (name, k) = (a.need(0, "name")?.need_str("name")?, self.live()?);
                object(match normals {
                    None => k.mesh_object(name, &m, parent, |i| mats[&i], at),
                    Some(n) => {
                        let n: Vec<_> = n.into_iter().map(glam::DVec3::from).collect();
                        if n.len() != m.q.len() * 4 + m.t.len() * 3 {
                            return Err(value_error(format!("normals: one for each corner of the faces ({}), not {}", m.q.len() * 4 + m.t.len() * 3, n.len())));
                        }
                        k.stored_object(name, finish::with_corner_normals(&m, &n), parent, |i| mats[&i], at)
                    }
                })
            }
            // (name, mesh, mat_of, smooth, normals): a mesh no object shows yet, and its roles
            "mesh_data" => {
                let m = held(mesh_of(a.need(1, "mesh")?, "mesh")?).clone();
                let mats = self.slots_of(vm, &m, a.need(2, "mat_of")?)?;
                let (smooth, normals) = (a.flag(3, "smooth", true)?, a.flag(4, "normals", true)?);
                let name = a.need(0, "name")?.need_str("name")?;
                let me = if smooth && normals {
                    self.live()?.mesh(name, &m, |i| mats[&i])
                } else {
                    let own = if normals { finish::finish(&m) } else { finish::from_mesh(&m, None) };
                    let roles = own.materials.clone();
                    let stored = if smooth {
                        own
                    } else {
                        let mut p = Poly::from_mesh(&m);
                        p.smooth.fill(false);
                        p.mat = own.material_index;
                        finish::store(&p, None)
                    };
                    self.live()?.stored_mesh(name, Stored { materials: roles, ..stored }, |r| mats[&r])
                };
                Value::tuple(vec![handle("mesh_data", Shared(me)), Value::None])
            }
            // (name, data, parent, loc, rot in radians): an object that shows a mesh, or nothing
            "object" => {
                let name = a.need(0, "name")?.need_str("name")?;
                let parent = a.get(2, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let at = Place::at(three(a.get(3, "loc"), "loc", 0.0)?).rad(three(a.get(4, "rot"), "rot", 0.0)?);
                let k = self.live()?;
                object(match a.get(1, "data") {
                    None => k.object(name, None, parent, at),
                    Some(d) => k.object(name, Some(held_as::<Shared>(d, "data", "a kit.mesh_data(...)")?.0), parent, at),
                })
            }
            // (name, lines, mat, parent, loc, ...): points in rows, or several such; what else is given is a setting of the
            // curve by Blender's name (bevel_depth=0.002); order=4: a NURBS, bezier=True: through the points;
            // radii: how thick it is at each point, a share of its bevel
            "curve" => {
                const OWN: [&str; 9] = ["name", "lines", "mat", "parent", "loc", "order", "bezier", "cyclic", "radii"];
                let lines = a.need(1, "lines")?;
                let several = matches!(lines, Value::List(_)) && lines.items()?.first().is_some_and(|l| l.rows::<3>("lines").is_ok());
                let lines = if several { lines.items()?.iter().map(|l| l.rows::<3>("lines")).collect::<Res<Vec<_>>>()? } else { vec![lines.rows::<3>("lines")?] };
                let (order, bezier, cyclic) = (a.num(5, "order", 0.0)? as i64, a.flag(6, "bezier", false)?, a.flag(7, "cyclic", false)?);
                let mut splines: Vec<Spline> = lines.into_iter().map(|l| if bezier {
                    Spline { bezier: l, cyclic, ..Spline::default() }
                } else {
                    Spline { points: l.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect(), order, endpoint: order > 0, cyclic, ..Spline::default() }
                }).collect();
                if let Some(r) = a.get(8, "radii") {
                    let radii = if several { r.items()?.iter().map(|r| r.numbers("radii")).collect::<Res<Vec<_>>>()? } else { vec![r.numbers("radii")?] };
                    if radii.len() != splines.len() || radii.iter().zip(&splines).any(|(r, s)| r.len() != s.points.len()) {
                        return Err(value_error("radii: one is needed for every point of every line"));
                    }
                    splines.iter_mut().zip(radii).for_each(|(s, r)| s.radii = r);
                }
                let mat = a.get(2, "mat").map(|m| material_of(m, "mat")).transpose()?;
                let parent = a.get(3, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let at = Place::at(three(a.get(4, "loc"), "loc", 0.0)?);
                let k = self.live()?;
                let o = k.curve(a.need(0, "name")?.need_str("name")?, &splines, mat.as_slice(), parent, at);
                let cu = k.curve_of(o);
                for (n, v) in call.named.iter().filter(|n| !OWN.contains(&&*n.0)) {
                    k.set(cu, n, custom(v)?);
                }
                object(o)
            }
            // (name, kind, parent, loc, rot in radians, ...): what else is given is a setting of the light by Blender's name
            "light" => {
                const OWN: [&str; 5] = ["name", "kind", "parent", "loc", "rot"];
                let parent = a.get(2, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let at = Place::at(three(a.get(3, "loc"), "loc", 0.0)?).rad(three(a.get(4, "rot"), "rot", 0.0)?);
                let k = self.live()?;
                let o = k.light(a.need(0, "name")?.need_str("name")?, a.need(1, "kind")?.need_str("kind")?, parent, at);
                let l = k.light_of(o);
                for (n, v) in call.named.iter().filter(|n| !OWN.contains(&&*n.0)) {
                    k.set(l, n, custom(v)?);
                }
                object(o)
            }
            // (name, cage, parent, mat_of, levels, render_levels, bevel, loc, rot, cutters, cutter_role): a cage as a smooth shell; the finer of
            // its two numbers of levels is the one a render shows
            "shell_object" => {
                let m = held(mesh_of(a.need(1, "cage")?, "cage")?).clone();
                let cutters = match a.get(9, "cutters") {
                    Some(c) => c.items()?.iter().map(|c| Ok(held(mesh_of(c, "cutters")?).clone())).collect::<Res<Vec<_>>>()?,
                    None => Vec::new(),
                };
                let of = a.need(3, "mat_of")?;
                let mut mats = std::collections::HashMap::new();
                for c in cutters.iter().chain([&m]) {               // the cutters' own come first
                    mats.extend(self.slots_of(vm, c, of)?);
                }
                if let (false, Some(role)) = (cutters.is_empty(), a.get(10, "cutter_role").filter(|r| !r.is_none())) {
                    let cut = mk_geo::Mesh { qm: vec![role.need_whole("cutter_role")? as u16], ..Default::default() };
                    mats.extend(self.slots_of(vm, &cut, of)?);
                }
                let levels = a.get(4, "levels").map_or(Ok(2), |v| v.need_whole("levels"))?;
                let levels = a.get(5, "render_levels").map_or(Ok(levels + 1), |v| v.need_whole("render_levels"))?;
                let bevel = a.get(6, "bevel").map(|v| v.point::<2>("bevel")).transpose()?.map(|b| (b[0], b[1] as usize));
                let at = Place::at(three(a.get(7, "loc"), "loc", 0.0)?).deg(three(a.get(8, "rot"), "rot", 0.0)?);
                let parent = a.get(2, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let cutter_role = a.get(10, "cutter_role").filter(|r| !r.is_none()).map_or(Ok(0), |r| r.need_whole("cutter_role"))? as u16;
                let how = Smooth { bevel, cutters: &cutters, cutter_role, ..Smooth::levels(levels.max(0) as usize) };
                object(plain(self.live()?.shell_object(a.need(0, "name")?.need_str("name")?, &m, parent, |i| mats[&i], how, at))?)
            }
            // (name, bm, parent, mats, loc, rot in degrees): polygons as an object
            "poly_object" => {
                let mats = a.get(3, "mats").map_or(Ok(Vec::new()), |v| v.items()?.iter().map(|m| material_of(m, "mats")).collect::<Res<_>>())?;
                let at = Place::at(three(a.get(4, "loc"), "loc", 0.0)?).deg(three(a.get(5, "rot"), "rot", 0.0)?);
                let parent = a.get(2, "parent").map(|p| object_of(p, "parent")).transpose()?;
                object(self.poly_object(a.need(0, "name")?.need_str("name")?, a.need(1, "bm")?, &mats, parent, at)?)
            }
            // (name, center, size, parent, rot in degrees, mat, collider): a plain box
            "box" => {
                let parent = a.get(3, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let mat = a.get(5, "mat").map(|m| material_of(m, "mat")).transpose()?;
                let (at, size, rot) = (three(a.get(1, "center"), "center", 0.0)?, three(a.get(2, "size"), "size", 1.0)?, three(a.get(4, "rot"), "rot", 0.0)?);
                let k = self.live()?;
                let o = k.cuboid(a.need(0, "name")?.need_str("name")?, at, size, parent, rot, mat);
                if a.flag(6, "collider", false)? {
                    k.as_collider(o);
                }
                object(o)
            }
            // (slots, extremes): the palette's slots with what `slots` says of them; extremes: `ink` and `paper` too
            "palette" => {
                let t = table(a.get(0, "slots"))?;
                let p = showkit::palette(&Table::new(&t, "slots"), a.flag(1, "extremes", true)?);
                dict(p.slots().map(|(k, v)| (k.to_owned(), v.into())))
            }
            // (spec, palette): a slot, a hex, a mix of two or three numbers -> its numbers as a screen has them
            "resolve_colour" => {
                let p = palette_of(a.need(1, "palette")?)?;
                numbers(&plain(mk_base::colour::resolve_colour(&toml_of(a.need(0, "spec")?, "spec")?, &p))?)
            }
            // one channel as a screen has it -> linear light
            "srgb_to_linear" => mk_base::colour::srgb_to_linear(a.req(0, "c")?).into(),
            // (name, hex, rough, metal, emission, strength): one plain paint
            "material" => {
                let glow = a.get(4, "emission").map(|v| v.need_str("emission")).transpose()?;
                let m = mk_mat::props::mesh::material(a.need(0, "name")?.need_str("name")?, a.need(1, "colour")?.need_str("colour")?, a.num(2, "rough", 0.5)?, a.num(3, "metal", 0.0)?, glow, a.num(5, "strength", 0.0)?);
                material(self.live()?.material(m))
            }
            // (name, bm, parent, mat): polygons of one material
            "mesh_obj" => {
                let parent = a.get(2, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let mat = a.get(3, "mat").map(|m| material_of(m, "mat")).transpose()?;
                object(self.poly_object(a.need(0, "name")?.need_str("name")?, a.need(1, "bm")?, mat.as_slice(), parent, Place::at([0.0; 3]))?)
            }
            // (path, what): a picture file of the project as (h, w, 4) numbers 0 to 1, its first row the top; `what` begins
            // the message of one that is not there
            "picture" => {
                let path = a.need(0, "path")?.need_str("path")?;
                let what = a.get(1, "what").map_or(Ok("picture"), |v| v.need_str("what"))?;
                let p = plain(Picture::load(&locate(self.live()?, path), what))?;
                Array::floats(p.px.as_flattened().to_vec(), &[p.h, p.w, 4]).value()
            }
            // (o): the vertices of its mesh, in its own frame
            "points" => {
                let o = object_of(a.need(0, "o")?, "o")?;
                let k = self.live()?;
                if k.sc[o].kind != "MESH" {
                    return Err(value_error(format!("{} is no mesh", k.name_of(o))));
                }
                let p = &k.stored(o).positions;
                Array::floats(p.iter().flat_map(|p| p.to_array().map(f64::from)).collect(), &[p.len(), 3]).value()
            }
            // (o): the shapes its mesh slides to (`shape_key`), for `set_fcurve` and `drive`
            "keys" => {
                let o = object_of(a.need(0, "o")?, "o")?;
                let k = self.live()?;
                let keys = k.keys_of(o).ok_or_else(|| value_error(format!("{} has no shape keys", k.name_of(o))))?;
                handle("shape_keys", Data::from(keys))
            }
            // (path): what a JSON file of the project says; None: there is no such file
            "data_file" => {
                let p = locate(self.live()?, a.need(0, "path")?.need_str("path")?);
                match std::fs::read(&p) {
                    Ok(t) => super::calls::value(&plain(serde_json::from_slice(&t).map_err(|e| anyhow::anyhow!("{}: {e}", p.display())))?),
                    Err(_) => Value::None,
                }
            }
            // a turn as three rows of three -> its Euler angles about x, y, z (radians)
            "euler" => {
                let r: [[f64; 3]; 3] = a.need(0, "R")?.rows::<3>("R")?.try_into().map_err(|_| type_error("R: a turn is three rows of three"))?;
                let e = Matrix(r.map(|r| r.map(|x| x as f32))).to_euler(EulerOrder::Xyz, None);
                numbers(&e.angles.map(f64::from))
            }
            // (o, kind, target, ...): a constraint of Blender's kind; what else is given is a setting of it
            "constraint" => {
                const OWN: [&str; 3] = ["o", "kind", "target"];
                let (o, kind) = (object_of(a.need(0, "o")?, "o")?, a.need(1, "kind")?.need_str("kind")?);
                let target = a.get(2, "target").map(|t| object_of(t, "target")).transpose()?;
                let more = call.named.iter().filter(|n| !OWN.contains(&&*n.0)).map(|(n, v)| Ok((n, custom(v)?))).collect::<Res<Vec<_>>>()?;
                let k = self.live()?;
                let target = target.map(|t| k.name_of(t).to_owned());
                k.constraint(o, kind, |c| {
                    c.target = target.or(c.target.take());
                    more.into_iter().for_each(|(n, v)| c.props.0.set(n, v));
                });
                Value::None
            }
            // (o, name, target, points): these points of a curve or mesh (their numbers) go where the object `target` goes
            "hook" => {
                let (o, target) = (object_of(a.need(0, "o")?, "o")?, object_of(a.need(2, "target")?, "target")?);
                let name = a.need(1, "name")?.need_str("name")?;
                let points = a.need(3, "points")?.numbers("points")?;
                let k = self.live()?;
                plain(k.sc.update())?;
                let Some(back) = plain(k.sc.world(target))?.inverted() else {
                    return Err(value_error(format!("hook: {} is scaled to nothing", k.name_of(target))));
                };
                let to = mk_scene::IdRef { id_type: "OBJECT".into(), name: k.name_of(target).to_owned(), library: None };
                k.modifier(o, name, "HOOK", |m| {
                    m.props.0.set("object", mk_scene::Val::Id(to.into()));
                    m.props.0.set("matrix_inverse", mk_scene::Val::List(back.0.as_flattened().iter().map(|&x| f64::from(x).into()).collect()));
                    m.props.0.set("vertex_indices", mk_scene::Val::List(points.iter().map(|&i| (i as i64).into()).collect()));
                });
                Value::None
            }
            // a number in [0, 1) that goes with a text, the same everywhere (BLAKE2b, 8 bytes, low first)
            "hashed" => {
                let h = blake2b8(a.need(0, "text")?.need_str("text")?.as_bytes());
                (h as f64 / 2f64.powi(64)).into()
            }
            // (o, name, min, max, default): what a property that is there may be, and falls back to
            "describe" => {
                let bound = |i: usize, n: &str| a.get(i, n).map(|v| v.need_number(n)).transpose();
                let (lo, hi, default) = (bound(2, "min")?, bound(3, "max")?, a.get(4, "default").map(custom).transpose()?);
                self.live()?.describe(object_of(a.need(0, "o")?, "o")?, a.need(1, "name")?.need_str("name")?, lo, hi, default);
                Value::None
            }
            // (o): lowest and highest corner of its shape in its own frame
            "bounds" => {
                let b = self.live()?.bounds(object_of(a.need(0, "o")?, "o")?);
                Value::tuple(b.iter().map(|p| Array::floats(p.to_array().to_vec(), &[3]).value()).collect())
            }
            // (o, name, values, kind): what a material reads per vertex: a number, or a linear colour of three or four; `kind`
            // "INT" or "FLOAT_VECTOR" says that it is a whole number or a vector
            "attribute" => {
                let v = Array::of(a.need(2, "values")?)?;
                let n = a.need(2, "values")?.numbers("values")?;
                let data = match (v.shape(), a.get(3, "kind").map(|k| k.need_str("kind")).transpose()?.unwrap_or("")) {
                    ([_], "INT") => AttributeData::Int(n.iter().map(|&x| x as i32).collect()),
                    ([_, 3], "FLOAT_VECTOR") => AttributeData::Vector(n.as_chunks().0.iter().map(|p: &[f64; 3]| p.map(|x| x as f32)).collect()),
                    ([_], _) => AttributeData::Float(n.iter().map(|&x| x as f32).collect()),
                    ([_, w @ (3 | 4)], _) => AttributeData::Color(n.chunks_exact(*w).map(|c| std::array::from_fn(|i| c.get(i).map_or(1.0, |&x| x as f32))).collect()),
                    (s, _) => return Err(value_error(format!("values: a number, or a colour of 3 or 4, per vertex, not {s:?}"))),
                };
                let o = object_of(a.need(0, "o")?, "o")?;
                self.live()?.attribute(o, a.need(1, "name")?.need_str("name")?, Domain::Point, data);
                Value::None
            }
            // (name, picture, colorspace, packed: a fourth channel that is no coverage): an image of 8 bits a channel, its first row the top: (h, w), (h, w, 3) or
            // (h, w, 4) numbers 0 to 1; its name, for a material
            "image" => {
                let v = Array::of(a.need(1, "picture")?)?;
                let (h, w, c) = match *v.shape() {
                    [h, w] => (h, w, 1),
                    [h, w, c @ (3 | 4)] => (h, w, c),
                    ref s => return Err(value_error(format!("picture: rows of points of 1, 3 or 4 numbers, not {s:?}"))),
                };
                let n = a.need(1, "picture")?.numbers("picture")?;
                let px = n.chunks_exact((w * c).max(1)).rev().flat_map(|r| r.chunks_exact(c)).map(|p| match *p {
                    [g] => [g as f32, g as f32, g as f32, 1.0],
                    _ => std::array::from_fn(|i| p.get(i).map_or(1.0, |&x| x as f32)),
                }).collect();
                let name = a.need(0, "name")?.need_str("name")?;
                let space = a.get(2, "colorspace").map_or(Ok("sRGB"), |v| v.need_str("colorspace"))?;
                let packed = a.flag(3, "packed", false)?;
                let k = self.live()?;
                k.image(name, [w as u32, h as u32], Pixels::Rounded(px), space);
                if packed {
                    k.channel_packed(name);
                }
                name.into()
            }
            // (o, name, points, max, min): a shape of an object's mesh to slide to; its keys, for `drive` and `set_fcurve`
            "shape_key" => {
                let o = object_of(a.need(0, "o")?, "o")?;
                let p: Vec<_> = a.need(2, "points")?.rows::<3>("points")?.into_iter().map(glam::DVec3::from).collect();
                let max = a.num(3, "max", 1.0)?;
                let (name, min) = (a.need(1, "name")?.need_str("name")?, a.num(4, "min", 0.0)?);
                let k = self.live()?;
                let keys = k.shape_key(o, name, &p, max);
                k.sc.edit(keys).blocks.iter_mut().find(|b| b.name == name).expect("made above").slider_min = min;
                handle("shape_keys", Data::from(keys))
            }
            "empty" => {
                let parent = a.get(1, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let (kind, size) = (a.get(2, "kind").map_or(Ok("PLAIN_AXES"), |v| v.need_str("kind"))?, a.num(3, "size", 1.0)?);
                let at = Place::at(three(a.get(4, "loc"), "loc", 0.0)?).rad(three(a.get(5, "rot"), "rot", 0.0)?);
                let (name, k) = (a.need(0, "name")?.need_str("name")?, self.live()?);
                k.purge(name);
                object(k.empty(name, parent, kind, size, at))
            }
            "exempt" => {
                let o = object_of(a.need(0, "o")?, "o")?;
                self.live()?.exempt(o, a.get(1, "why").map_or(Ok("graphic layer"), |v| v.need_str("why"))?);
                a.need(0, "o")?.clone()
            }
            "as_collider" => {
                self.live()?.as_collider(object_of(a.need(0, "o")?, "o")?);
                a.need(0, "o")?.clone()
            }
            "custom" => {
                let v = custom(a.need(2, "value")?)?;
                self.live()?.custom(object_of(a.need(0, "o")?, "o")?, a.need(1, "name")?.need_str("name")?, v);
                Value::None
            }
            "prop" => {
                self.prop(&a)?;
                Value::None
            }
            // takes out the object of a name (what is made under a taken name replaces it); a new part has no drivers
            "purge" => {
                self.live()?.purge(a.need(0, "name")?.need_str("name")?);
                Value::None
            }
            "clear_drivers" => Value::None,
            "set_fcurve" => {
                let o = data_of(a.need(0, "id_data")?, "id_data")?;
                let (f, v) = (a.need(3, "frames")?.numbers("frames")?, a.need(4, "values")?.numbers("values")?);
                if f.len() != v.len() {
                    return Err(value_error(format!("{} values for {} frames", v.len(), f.len())));
                }
                let index = a.need(2, "index")?.need_whole("index")? as i32;
                let mut how = KeyOptions::interp(interp(a.get(5, "interp"))?);
                if a.flag(6, "goes_on", false)? {               // past its ends as it was going
                    how.linear_ends = Some(true);
                }
                // the name of its action, when this is its first curve
                if let Some(name) = a.get(7, "action") {
                    plain(self.live()?.sc.action_for(o, Some(name.need_str("action")?)))?;
                }
                plain(self.live()?.sc.key(o, a.need(1, "path")?.need_str("path")?, index, &f, &v, how))?;
                Value::None
            }
            // (o, path, expression, index, (name, object, path) or a list of such): index -1 is every lane of a place, a turn or a scale
            "drive" => {
                let o = data_of(a.need(0, "id_data")?, "id_data")?;
                let (path, expression) = (a.need(1, "data_path")?.need_str("data_path")?, a.need(2, "expr")?.need_str("expr")?);
                let index = a.get(3, "index").map_or(Ok(-1), |v| v.need_whole("index"))? as i32;
                // an object alone: whatever names of the properties it has the expression reads
                let whole = a.get(4, "var").filter(|v| matches!(v, Value::Host(_))).map(|v| object_of(v, "var")).transpose()?;
                let own = whole.map_or(Ok(Vec::new()), |w| -> Res<Vec<(String, Obj, String)>> {
                    let has = &self.live()?.sc[w].custom.0;
                    let mut names: Vec<&str> = expression.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|n| has.contains_key(n)).collect();
                    names.sort_unstable();
                    names.dedup();
                    Ok(names.into_iter().map(|n| (n.to_owned(), w, format!("[\"{n}\"]"))).collect())
                })?;
                let var = match a.get(4, "var").filter(|_| whole.is_none()) {
                    None => Vec::new(),
                    Some(v @ Value::List(_)) => v.items()?.iter().map(Value::items).collect::<Res<_>>()?,
                    Some(v) => vec![v.items()?],
                };
                // (name, object, "", "ROT_X"): the object's turn or place in the world instead of a property
                let (mut vars, mut turns): (Vec<(&str, Data, &str)>, _) = (own.iter().map(|(n, o, p)| (n.as_str(), (*o).into(), p.as_str())).collect(), Vec::new());
                for (i, v) in var.iter().enumerate() {
                    match &v[..] {
                        [n, whose, p] => vars.push((n.need_str("var")?, data_of(whose, "var")?, p.need_str("var")?)),
                        [n, whose, _, turn] => turns.push((i, n.need_str("var")?, object_of(whose, "var")?, turn.need_str("var")?)),
                        _ => return Err(value_error("var is (name, object, path)")),
                    }
                }
                let lanes = if index >= 0 { index..index + 1 } else if ["location", "rotation_euler", "scale"].contains(&path) { 0..3 } else { 0..1 };
                let k = self.live()?;
                for i in lanes {
                    k.drive(o, path, i, expression, &vars);
                    if !turns.is_empty() {
                        let more = turns.iter().map(|&(at, n, whose, turn)| Ok((at, k.sc.transform_variable(n, whose, turn)?))).collect::<anyhow::Result<Vec<_>>>();
                        let more = plain(more)?;
                        plain(k.sc.edit_driver(o, path, i, |d| more.into_iter().for_each(|(at, v)| d.variables.insert(at.min(d.variables.len()), v))))?;
                    }
                }
                Value::None
            }
            "key_times" => {
                let c = |i: usize, n: &str| a.need(i, n)?.need_number(n);
                let t = plain(mk_kit::paper_theatre::key_times(
                    c(0, "frame_start")? as i64, c(1, "frame_end")? as i64, c(2, "frame0")?, c(3, "fps")?, a.num(4, "step", 0.0)?, a.num(5, "step_from", 0.0)?,
                ))?;
                let n = t.frames.len();
                let how = if t.held { "CONSTANT" } else { "LINEAR" };
                Value::tuple(vec![Array::floats(t.frames, &[n]).value(), Array::floats(t.times, &[n]).value(), how.into()])
            }
            "seed_of" => {
                let words: Vec<String> = call.args.iter().map(Value::text).collect();
                i64::from(mk_kit::paper_theatre::crc32(&words.join(":"))).into()
            }

            // ---- colours
            "rgb" | "rgba" => {
                let t = table(a.get(1, "slots"))?;
                let what = a.get(2, "what").map_or(Ok("colour"), |v| v.need_str("what"))?;
                let c = plain(showkit::rgb(&toml_of(a.need(0, "spec")?, what)?, &Table::new(&t, what), what))?;
                if name == "rgb" { numbers(&c) } else { numbers(&[c[0], c[1], c[2], 1.0]) }
            }
            "roles" => {
                let (t, prop) = (table(a.get(0, "slots"))?, a.need(2, "prop")?.need_str("prop")?);
                let d = defaults(a.need(1, "defaults")?, "defaults")?;
                let r = plain(showkit::roles(&Table::new(&t, prop), &pairs(&d), prop))?;
                dict(r.iter().map(|(k, v)| (k.to_owned(), super::calls::value(&from_toml(v)))))
            }
            "number" => {
                let (t, prop) = (table(a.get(0, "slots"))?, a.need(3, "prop")?.need_str("prop")?);
                let key = a.need(1, "key")?.need_str("key")?;
                let (lo, hi) = (a.num(4, "lo", f64::NEG_INFINITY)?, a.num(5, "hi", f64::INFINITY)?);
                if a.flag(6, "whole", false)? {
                    let default = a.need(2, "default")?.need_whole("default")?;
                    plain(showkit::whole(&Table::new(&t, prop), key, default, prop, lo, hi))?.into()
                } else {
                    plain(showkit::number(&Table::new(&t, prop), key, a.req(2, "default")?, prop, lo, hi))?.into()
                }
            }
            "linear" => numbers(&plain(mk_base::palette::linear(a.need(0, "hexstr")?.need_str("hexstr")?))?),
            "resolve" => {
                let p = palette_of(a.need(1, "palette")?)?;
                plain(mk_base::palette::resolve(a.need(0, "colour")?.need_str("colour")?, &p))?.into()
            }
            // (c1, c2, t): two linear colours, or two hex ones: then as a screen mixes them, `#rrggbb` again
            "mix" => {
                if let (Some(a1), Some(a2)) = (a.need(0, "c1")?.str(), a.need(1, "c2")?.str()) {
                    return Ok(Some(plain(mk_base::palette::mix(a1, a2, a.req(2, "t")?))?.as_str().into()));
                }
                let c = |i: usize, n: &str| a.need(i, n)?.point::<4>(n);
                numbers(&mk_mat::cafe_colors::mix(c(0, "c1")?, c(1, "c2")?, a.req(2, "t")?))
            }
            "parse" => {
                let (name, w) = mk_kit::convertible_palette::parse(a.need(0, "part")?.need_str("part")?);
                Value::tuple(vec![name.into(), w.into()])
            }
            "Kit" => {
                // (name, root, slots): the first two are the part's own
                let given = a.get(2, "slots").cloned().unwrap_or_else(|| Dict::default().into());
                let t = table(Some(&given))?;
                let kit = plain(self.live()?.mats(&Table::new(&t, "slots")))?;
                handle("colours", Cafe { kit, slots: Value2(given.to_json()), given: t })
            }
            "Pal" => {
                let t = table(a.get(0, "slots"))?;
                let d = a.get(1, "roles").map(|v| defaults(v, "roles")).transpose()?;
                let d = d.as_deref().map_or_else(|| mk_kit::convertible_palette::ROLES.to_vec(), pairs);
                handle("pal", Pal::new(&Table::new(&t, "slots"), &d))
            }
            "card" => {
                let v = a.need(0, "card")?.to_json();
                let serde_json::Value::Object(m) = v else { return Err(type_error("a card is a dictionary")) };
                self.live()?;
                self.did(super::Deed::Card(m));
                Value::None
            }
            _ => return self.night_word(name, call),
        }))
    }

    /// The material in the slot of every number the mesh's faces have: from a function of the number, or a list.
    fn slots_of(&mut self, vm: &mut Vm, m: &mk_geo::Mesh, of: &Value) -> Res<std::collections::HashMap<u16, Mat>> {
        let mut used: Vec<u16> = m.qm.iter().chain(&m.tm).copied().collect();
        used.sort_unstable();
        used.dedup();
        let list = matches!(of, Value::List(_) | Value::Tuple(_)).then(|| of.items()).transpose()?;
        used.into_iter().map(|i| {
            let v = match (&list, of) {
                (Some(l), _) => l.get(i as usize).cloned().ok_or_else(|| error("IndexError", format!("a face is of material {i}, there are {}", l.len())))?,
                (None, Value::Host(_)) => of.clone(),
                _ => vm.call(self, of, &[i64::from(i).into()])?,
            };
            Ok((i, material_of(&v, "mat_of")?))
        }).collect()
    }

    fn prop(&mut self, a: &Take) -> Res<()> {
        let bound = |i: usize, n: &str| a.get(i, n).map(|v| v.need_number(n)).transpose();
        let (v, lo, hi) = (custom(a.need(1, "value")?)?, bound(2, "lo")?, bound(3, "hi")?);
        self.live()?.prop(a.need(0, "name")?.need_str("name")?, v, lo, hi);
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------ K = kit.Kit(...)
    fn cafe(&mut self, c: &Cafe, name: &str, call: &Call) -> Res<Option<Value>> {
        let a = Take(call);
        let weights = || -> Res<Vec<(&str, f64)>> { call.named.iter().map(|(n, v)| Ok((&**n, v.need_number(n)?))).collect() };
        Ok(Some(match name {
            "slot" => {
                let mut v = c.kit.slot(a.need(0, "name")?.need_str("name")?);
                v[3] = a.num(1, "a", 1.0)?;
                numbers(&v)
            }
            "blend" => numbers(&c.kit.blend_row(&weights()?)),
            "light" => {
                // a blend, tilted as `blend` tilts it, brought to a largest channel of `k`
                let mut w = weights()?;
                let k = w.iter().position(|w| w.0 == "k").map_or(1.0, |i| w.remove(i).1);
                let [r, g, b, _] = c.kit.blend_row(&w);
                let top = r.max(g).max(b);
                let m = if top == 0.0 { 1.0 } else { top };
                numbers(&[r / m * k, g / m * k, b / m * k, 1.0])
            }
            "role" => {
                let role = a.need(0, "role")?.need_str("role")?;
                let d = defaults(a.need(1, "roles")?, "roles")?;
                let d = d.iter().find(|d| d.0 == role).ok_or_else(|| error("KeyError", format!("{role:?}")))?;
                numbers(&plain(c.kit.role(role, &d.1))?)
            }
            // `#rrggbb` of a slot, `paper`, `ink`, a `#hex` or a mix `a:b:t` of two
            "hex" => plain(c.kit.colors.hex(a.need(0, "spec")?.need_str("spec")?))?.into(),
            "oname" => c.kit.oname(a.need(0, "base")?.need_str("base")?).into(),
            "prop" => {
                self.prop(&a)?;
                if let Some(v) = a.need(1, "value")?.number() {
                    c.kit.props.write().expect("no maker panics").push((a.need(0, "name")?.need_str("name")?.to_owned(), v));
                }
                Value::None
            }
            "empty" => {
                let parent = a.get(5, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let kind = a.get(3, "kind").map_or(Ok("PLAIN_AXES"), |v| v.need_str("kind"))?;
                let at = Place::at(three(a.get(1, "loc"), "loc", 0.0)?).rad(three(a.get(2, "rot"), "rot", 0.0)?);
                let (size, hidden) = (a.num(4, "size", 0.02)?, a.flag(6, "hidden", false)?);
                let k = self.live()?;
                let o = k.empty(&c.kit.oname(a.need(0, "base")?.need_str("base")?), parent.unwrap_or(k.root), kind, size, at);
                if hidden {
                    k.hide(o);
                }
                object(o)
            }
            // (base, color, rough, metal, coat, spec, sheen, emit, emit_strength, coat_rough): one plain paint
            "simple_mat" => {
                let mut of: Vec<(At, In)> = mk_mat::ins![
                    "Roughness" => a.num(2, "rough", 0.6)?, "Metallic" => a.num(3, "metal", 0.0)?, "Coat Weight" => a.num(4, "coat", 0.0)?,
                    "Specular IOR Level" => a.num(5, "spec", 0.5)?, "Sheen Weight" => a.num(6, "sheen", 0.0)?
                ].to_vec();
                if a.get(9, "coat_rough").is_some() {
                    of.extend(mk_mat::ins!["Coat Roughness" => a.req(9, "coat_rough")?]);
                }
                if let Some(e) = a.get(7, "emit") {
                    of.extend(mk_mat::ins!["Emission Color" => e.point::<4>("emit")?, "Emission Strength" => a.num(8, "emit_strength", 0.0)?]);
                }
                let m = c.kit.simple_mat(a.need(0, "base")?.need_str("base")?, a.need(1, "color")?.point("color")?, &of);
                material(self.live()?.material(m))
            }
            // a property of the root that follows the set's of the same name, where there is one
            "follow" => {
                self.live()?.follow(a.need(0, "name")?.need_str("name")?);
                Value::None
            }
            // (use, colliders, origin, front, size, ...): the prop's card as a dictionary, to add to
            "card" => {
                const OWN: [&str; 5] = ["use", "colliders", "origin", "front", "size"];
                let size = match a.get(4, "size") {
                    Some(s) => s.clone(),
                    None => size(self.live()?)?,
                };
                let slots = dict(c.kit.colors.resolved().into_iter().map(|(k, v)| (k, super::calls::value(&v))));
                let given = |i: usize, n: &str, d: Value| a.get(i, n).cloned().unwrap_or(d);
                let own = [
                    ("size", size), ("origin", given(2, "origin", "floor_center".into())), ("front", given(3, "front", "-Y".into())), ("slots", slots),
                    ("use", given(0, "use", Dict::default().into())), ("colliders", given(1, "colliders", Value::from(Vec::<Value>::new()))),
                ];
                let more = call.named.iter().filter(|n| !OWN.contains(&&*n.0)).map(|(n, v)| (n.to_string(), v.clone()));
                dict(own.into_iter().map(|(n, v)| (n.to_owned(), v)).chain(more))
            }
            // (base, bm, mats, loc, rot in radians, scale, parent): polygons as `<name>_<base>`, face material i mats[i]
            "to_obj" => {
                let mats = a.get(2, "mats").map_or(Ok(Vec::new()), |v| v.items()?.iter().map(|m| material_of(m, "mats")).collect::<Res<_>>())?;
                let mut at = Place::at(three(a.get(3, "loc"), "loc", 0.0)?).rad(three(a.get(4, "rot"), "rot", 0.0)?);
                at.scale = three(a.get(5, "scale"), "scale", 1.0)?;
                let parent = match a.get(6, "parent") {
                    Some(p) => object_of(p, "parent")?,
                    None => self.live()?.root,
                };
                let name = c.kit.oname(a.need(0, "base")?.need_str("base")?);
                object(self.poly_object(&name, a.need(1, "bm")?, &mats, Some(parent), at)?)
            }
            "collider" => {
                self.live()?.as_collider(object_of(a.need(0, "o")?, "o")?);
                a.need(0, "o")?.clone()
            }
            "size" => size(self.live()?)?,
            // the slots its colours came from: `K.colors.resolved()` in the card
            "resolved" => dict(c.kit.colors.resolved().into_iter().map(|(k, v)| (k, super::calls::value(&v)))),
            _ => return Ok(None),
        }))
    }
}

fn pal(p: &Pal, name: &str, call: &Call) -> Res<Option<Value>> {
    let a = Take(call);
    Ok(Some(match name {
        "lin" => numbers(&plain(p.lin(a.need(0, "spec")?.need_str("spec")?))?),
        "slot_lin" => numbers(&plain(p.slot_lin(a.need(0, "name")?.need_str("name")?))?),
        "slot_hex" => plain(p.slot_hex(a.need(0, "name")?.need_str("name")?))?.into(),
        "roles" => super::calls::value(&p.roles()),
        // (colour or (colour, weight), ..., k=1): a colour is a name or three numbers
        "mix" => {
            let k = call.named.iter().find(|n| &*n.0 == "k").map_or(Ok(1.0), |n| n.1.need_number("k"))?;
            let parts: Vec<(Value, f64)> = call.args.iter().map(|v| {
                if v.str().is_some() || v.length()? == 3 {
                    return Ok((v.clone(), 1.0));
                }
                match v.items()?.as_slice() {
                    [c, w] => Ok((c.clone(), w.need_number("a weight")?)),
                    _ => Err(value_error("mix takes colours, or (colour, weight)")),
                }
            }).collect::<Res<_>>()?;
            let parts: Vec<(Of, f64)> = parts.iter().map(|(c, w)| {
                Ok((c.str().map_or_else(|| c.point::<3>("a colour").map(Of::from), |s| Ok(Of::from(s)))?, *w))
            }).collect::<Res<_>>()?;
            numbers(&plain(p.mix(&parts, k))?)
        }
        _ => return Ok(None),
    }))
}

/// BLAKE2b with a digest of 8 bytes, as a number, its first byte the lowest (`hashlib.blake2b(text, digest_size=8)`).
fn blake2b8(text: &[u8]) -> u64 {
    const IV: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1, 0x510e527fade682d1, 0x9b05688c2b3e6c1f,
        0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    const SIGMA: [[usize; 16]; 10] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
        [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4], [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
        [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13], [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
        [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11], [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
        [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5], [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    ];
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ 8;
    let blocks = text.len().div_ceil(128).max(1);
    for b in 0..blocks {
        let part = &text[b * 128..text.len().min((b + 1) * 128)];
        let mut block = [0u8; 128];
        block[..part.len()].copy_from_slice(part);
        let m: [u64; 16] = std::array::from_fn(|i| u64::from_le_bytes(std::array::from_fn(|j| block[8 * i + j])));
        let last = b + 1 == blocks;
        let mut v: [u64; 16] = std::array::from_fn(|i| if i < 8 { h[i] } else { IV[i - 8] });
        v[12] ^= (b * 128 + part.len()) as u64;
        if last {
            v[14] = !v[14];
        }
        for round in 0..12 {
            let s = &SIGMA[round % 10];
            let mut g = |a: usize, b: usize, c: usize, d: usize, x: u64, y: u64| {
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
                v[d] = (v[d] ^ v[a]).rotate_right(32);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(24);
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
                v[d] = (v[d] ^ v[a]).rotate_right(16);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(63);
            };
            for (i, [a, b, c, d]) in [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15], [0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]]
                .into_iter().enumerate()
            {
                g(a, b, c, d, m[s[2 * i]], m[s[2 * i + 1]]);
            }
        }
        for i in 0..8 {
            h[i] ^= v[i] ^ v[i + 8];
        }
    }
    h[0]
}

#[cfg(test)]
mod tests {
    #[test]
    fn blake2b_is_pythons() {
        assert_eq!(super::blake2b8(b"abc").to_le_bytes(), [0xd8, 0xbb, 0x14, 0xd8, 0x33, 0xd5, 0x95, 0x59]);
        assert_eq!(super::blake2b8(&[b'x'; 300]).to_le_bytes(), [0x12, 0xb5, 0x39, 0xc1, 0xca, 0xd9, 0x46, 0x15]);
    }
}
