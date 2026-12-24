//! What the bedroom's, the café table's and the stage's library files call beside the common words: a room's animated
//! values, its materials, another library thing hung in it.
//!
//! `P = kit.params(name, {"neon": 0.7})` is the node group a room's materials read its root's properties through; every maker
//! of [`mk_mat::sets`] that takes a room takes it: `kit.materials.bedroom_mats.mat_neon(P, L)`.

use std::collections::{HashMap, HashSet};

use glam::DVec2;
use mk_base::table::Table;
use mk_base::xf::Vector3;
use mk_geo::num::set_order;
use mk_geo::plane;
use mk_kit::picture_card::locate;
use mk_kit::{Obj, Place, Smooth};
use mk_mat::field::{Field, Roles, Sheet, poster_material};
use mk_mat::graph::Group;
use mk_mat::ng::{Ctx, params_group};
use mk_mat::props::{cafe_deco, cafe_ipod, speaker_stack};
use mk_mat::sets::{bedroom_lights, bedroom_mats};
use mk_mat::nightkit;

use super::makers::{cols, lasting};
use super::room::term;
use super::scene::{Shared, cafe_of, dict, handle, material, material_of, object, object_of, table};
use super::{Shape, geo, part, plain, source};
use crate::lang::{Array, Call, Res, Value, type_error, value_error};

/// A room's name (its materials are `NAME_part`) and the group of its animated values.
pub(super) struct Room {
    name: String,
    group: Group,
}
pub(super) fn room_of<'a>(v: &'a Value, what: &str) -> Res<Ctx<'a>> {
    let r = if let Value::Host(h) = v { h.of::<Room>() } else { None };
    r.map(|r| Ctx { name: &r.name, params: &r.group }).ok_or_else(|| type_error(format!("{what}: a kit.params(...) is needed, not {}", v.said())))
}

/// `{slot: weight}`: a blend of the palette.
fn blend(v: &Value, what: &str) -> Res<Vec<(&'static str, f64)>> {
    let Value::Dict(d) = v else { return Err(type_error(format!("{what}: slots and their weights, not {}", v.said()))) };
    d.get().iter().map(|(k, w)| Ok((lasting(k.need_str(what)?), w.need_number(what)?))).collect()
}

/// What another library thing is made with ([`Shape::hang`]).
struct Hung<'a> {
    name: &'a str,
    of: &'a str,
    parent: Obj,
    options: toml::Table,
    /// A room and the name of its value that every lamp in it is multiplied by.
    lit: Option<(Room, String)>,
}

impl Shape {
    /// `None`: it is none of these.
    pub(super) fn house(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        let number = |i: usize, name: &str, or: f64| call.number(i, name, or);
        let m = match name {
            "bedroom_mats.mat_plain" => {
                call.only(&["R", "name", "color", "rough", "metal", "spec"])?;
                bedroom_mats::mat_plain(
                    &room_of(call.need(0, "R")?, "R")?, call.need(1, "name")?.need_str("name")?, call.need(2, "color")?.point("color")?, number(3, "rough", 0.9)?,
                    number(4, "metal", 0.0)?, number(5, "spec", 0.5)?, &[],
                )
            }
            // (name, colour, haze, distance, cap): the dark street level under a window, light of its own, lost in the haze
            "bedroom_lights.ground" => {
                call.only(&["name", "colour", "haze", "distance", "cap"])?;
                let m = nightkit::new_material(call.need(0, "name")?.need_str("name")?, false);
                let light = m.emission(call.need(1, "colour")?.point::<3>("colour")?, 1.0);
                let far = call.need(3, "distance")?.need_number("distance")?;
                m.output(nightkit::haze(&m, light, call.need(2, "haze")?.point::<3>("haze")?, far, call.need(4, "cap")?.need_number("cap")?, 1.0));
                m
            }
            // (R, L): the plain dim world of a room without a sky
            "bedroom_lights.build_world" => {
                call.only(&["R", "L"])?;
                let w = bedroom_lights::build_world(&room_of(call.need(0, "R")?, "R")?, &cols::<4>(call.need(1, "L")?, "L")?);
                self.live()?.world_of(w, &[]);
                return Ok(Some(Value::None));
            }
            "cafe_ipod.ipod_materials" => {
                call.only(&["K", "c"])?;
                let all = cafe_ipod::ipod_materials(&cafe_of(call.need(0, "K")?, "K")?.kit, &cols::<4>(call.need(1, "c")?, "c")?);
                let k = self.live()?;
                return Ok(Some(all.into_iter().map(|m| material(k.material(m))).collect::<Vec<_>>().into()));
            }
            // (K, name, pal, fin, w, h, margin): `fin`: the printed sheet's albedo, rough, spec, height and alpha as expressions
            "bedroom_decor_nodes.poster_material" => {
                call.only(&["K", "name", "pal", "fin", "w", "h", "margin"])?;
                let k = cafe_of(call.need(0, "K")?, "K")?;
                let Value::Dict(fin) = call.need(3, "fin")? else { return Err(type_error("fin: expressions by name")) };
                let (field, mut known) = (Field::default(), HashMap::new());
                let mut of = |n: &str| -> Res<u32> {
                    let e = fin.get().named(n).cloned().ok_or_else(|| value_error(format!("fin has no {n}")))?;
                    term(&field, &e, &mut known)
                };
                let ids = [of("albedo")?, of("rough")?, of("spec")?, of("height")?, of("alpha")?];
                let [rough, spec, height, alpha] = [ids[1], ids[2], ids[3], ids[4]].map(|i| field.number(i));
                let sheet = Sheet { albedo: field.ink(ids[0]), rough, spec, height, alpha };
                let roles = Roles::new(&k.kit, &k.table()).map_err(|e| value_error(e.to_string()))?;
                let size = [call.need(4, "w")?.need_number("w")?, call.need(5, "h")?.need_number("h")?];
                poster_material(&roles, call.need(1, "name")?.need_str("name")?, &field, &sheet, size, call.need(6, "margin")?.need_number("margin")?)
            }
            "cafe_deco.paper_mat" => {
                call.only(&["K", "image"])?;
                let image = call.get(1, "image").filter(|v| !v.is_none()).map(|v| v.need_str("image")).transpose()?;
                cafe_deco::paper_mat(&cafe_of(call.need(0, "K")?, "K")?.kit, image)
            }
            "cafe_deco.tape_mat" => {
                call.only(&["K", "base", "ground", "pattern", "kind", "a_base", "a_alt"])?;
                let kind = call.need(4, "kind")?.need_str("kind")?;
                let kind = ["stripe", "dots", "check"].into_iter().find(|k| *k == kind).ok_or_else(|| value_error(format!("kind is stripe, dots or check, not {kind}")))?;
                cafe_deco::tape_mat(
                    &cafe_of(call.need(0, "K")?, "K")?.kit, call.need(1, "base")?.need_str("base")?, &blend(call.need(2, "ground")?, "ground")?,
                    &blend(call.need(3, "pattern")?, "pattern")?, kind, call.need(5, "a_base")?.need_number("a_base")?, call.need(6, "a_alt")?.need_number("a_alt")?,
                )
            }
            "speaker_stack.material" => {
                call.only(&["K", "role", "color", "rough", "metal", "spec", "coat", "sheen", "bump"])?;
                let bump = call.get(8, "bump").filter(|v| !v.is_none()).map(|v| v.point::<2>("bump")).transpose()?;
                speaker_stack::material(
                    &cafe_of(call.need(0, "K")?, "K")?.kit, call.need(1, "role")?.need_str("role")?, call.need(2, "color")?.point("color")?, number(3, "rough", 0.5)?,
                    number(4, "metal", 0.0)?, number(5, "spec", 0.5)?, number(6, "coat", 0.0)?, number(7, "sheen", 0.0)?, bump,
                )
            }
            _ => return self.cafe_set(name, call),
        };
        Ok(Some(material(self.live()?.material(m))))
    }

    /// `kit.word(...)`; `None`: it is none of these.
    pub(super) fn house_word(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        Ok(Some(match name {
            // (hexstr): `#rrggbb` as three numbers 0 to 1, as a screen takes them
            "srgb" => {
                call.only(&["hexstr"])?;
                Value::tuple(plain(mk_base::palette::srgb(call.need(0, "hexstr")?.need_str("hexstr")?))?.map(Value::from).to_vec())
            }
            // (path, colorspace): a picture file for a material, by its name in the part; None: there is no such file
            "load_image" => {
                call.only(&["path", "colorspace"])?;
                let space = call.get(1, "colorspace").map_or(Ok("sRGB"), |v| v.need_str("colorspace"))?;
                let k = self.live()?;
                let path = locate(k, call.need(0, "path")?.need_str("path")?);
                k.load_image(path, space).map_or(Value::None, |n| n.as_str().into())
            }
            // (name, {property: what it holds now}): the node group a room's materials read the root's properties through
            "params" => {
                call.only(&["name", "values"])?;
                let name = call.need(0, "name")?.need_str("name")?;
                let Value::Dict(d) = call.need(1, "values")? else { return Err(type_error("values: properties by name")) };
                let d = d.get();
                let now = d.iter().map(|(k, v)| Ok((k.need_str("a property")?, v.need_number("a property")?))).collect::<Res<Vec<_>>>()?;
                let k = self.live()?;
                let group = params_group(name, &now, k.name_of(k.root));
                k.group(&group);
                handle("room", Room { name: name.to_owned(), group })
            }
            // (material, node, value): what a node's driven value is at the frame the part is made on
            "node_value" => {
                call.only(&["material", "node", "value"])?;
                let (m, node) = (material_of(call.need(0, "material")?, "material")?, call.need(1, "node")?.need_str("node")?);
                let v = call.need(2, "value")?.need_number("value")?;
                let k = self.live()?;
                let mut record = k.sc.lit(m).map(|r| (**r).clone()).unwrap_or_default();
                let nodes = record["tree"]["nodes"].as_array_mut();
                let n = nodes.and_then(|n| n.iter_mut().find(|n| n["name"] == node)).ok_or_else(|| value_error(format!("the material has no node {node}")))?;
                n["outputs"][0]["value"] = v.into();
                k.sc.set_lit(m, record);
                Value::None
            }
            // (o, lo, hi): where it counts as standing, for what is placed on or by the part, it is this box in its own frame (none
            // given: that of its shape), not its faces: as an object with a live modifier counts in the original
            "by_box" => {
                call.only(&["o", "lo", "hi"])?;
                let o = object_of(call.need(0, "o")?, "o")?;
                let corner = |i: usize, n: &str| call.get(i, n).map(|v| v.point::<3>(n)).transpose();
                let k = self.live()?;
                let own = k.bounds(o).map(|p| p.to_array());
                k.by_box.insert(o, [corner(1, "lo")?.unwrap_or(own[0]), corner(2, "hi")?.unwrap_or(own[1])]);
                call.need(0, "o")?.clone()
            }
            // (o, axis): turns an object's +Z the shortest way onto `axis`
            "lean" => {
                call.only(&["o", "axis"])?;
                let axis = call.need(1, "axis")?.point::<3>("axis")?.map(|v| v as f32);
                let turn = Vector3::from([0.0f32, 0.0, 1.0]).rotation_difference(Vector3::from(axis).normalized());
                self.live()?.quat(object_of(call.need(0, "o")?, "o")?, turn.0.map(f64::from));
                call.need(0, "o")?.clone()
            }
            // (o, direction): turns a light or a camera to look along it, its top up
            "aim" => {
                call.only(&["o", "direction"])?;
                self.live()?.aim(object_of(call.need(0, "o")?, "o")?, call.need(1, "direction")?.point("direction")?);
                call.need(0, "o")?.clone()
            }
            // (part): makes the set's own collection `<set>_<part>`, which may stay empty
            "collection" => {
                call.only(&["part"])?;
                self.live()?.collection(call.need(0, "part")?.need_str("part")?);
                Value::None
            }
            // (o, part): moves an object to the set's own collection `<set>_<part>`
            "put_in" => {
                call.only(&["o", "part"])?;
                self.live()?.put_in(object_of(call.need(0, "o")?, "o")?, call.need(1, "part")?.need_str("part")?);
                call.need(0, "o")?.clone()
            }
            // (name, parent, loc, rot in radians, scale): a plane the renderer mirrors the room in, two metres wide at scale 1
            "mirror" => {
                call.only(&["name", "parent", "loc", "rot", "scale"])?;
                let mut at = Place::at(call.need(2, "loc")?.point("loc")?).rad(call.need(3, "rot")?.point("rot")?);
                at.scale = call.need(4, "scale")?.point("scale")?;
                let parent = object_of(call.need(1, "parent")?, "parent")?;
                object(self.live()?.mirror(call.need(0, "name")?.need_str("name")?, parent, at))
            }
            // (name, cage, mats, levels, cutters, cutter_role, sharp): a cage as a smooth shell with solids taken out of it, a mesh
            // no object shows yet (`kit.object`); `mats`: by a face's number, those the cuts leave being `cutter_role`; edges
            // sharper than `sharp` degrees are shaded sharp
            "shell_data" => {
                call.only(&["name", "cage", "mats", "levels", "cutters", "cutter_role", "sharp"])?;
                let cage = geo::held(geo::mesh_of(call.need(1, "cage")?, "cage")?).clone();
                let mats = call.need(2, "mats")?.items()?.iter().map(|m| material_of(m, "mats")).collect::<Res<Vec<_>>>()?;
                let whole = |i: usize, n: &str| call.get(i, n).map_or(Ok(0), |v| v.need_whole(n));
                let cutters = match call.get(4, "cutters") {
                    Some(c) => c.items()?.iter().map(|c| Ok(geo::held(geo::mesh_of(c, "cutters")?).clone())).collect::<Res<Vec<_>>>()?,
                    None => Vec::new(),
                };
                let role = whole(5, "cutter_role")? as u16;
                let most = cage.qm.iter().chain(&cage.tm).copied().max().unwrap_or(0).max(role) as usize;
                if most >= mats.len() {
                    return Err(value_error(format!("mats: a face is of material {most}, there are {}", mats.len())));
                }
                let how = Smooth {
                    cutters: &cutters, cutter_role: role, sharp: call.get(6, "sharp").map(|v| v.need_number("sharp")).transpose()?,
                    ..Smooth::levels(whole(3, "levels")?.max(0) as usize)
                };
                let name = call.need(0, "name")?.need_str("name")?;
                handle("mesh_data", Shared(plain(self.live()?.shell_mesh(name, &cage, |i| mats[i as usize], how))?))
            }
            // (name, of, parent, options, lit): another library thing (`of`) hung from `parent` under a name of its own:
            // {card, objects}; lit=(P, "city_glow"): its lamps burn as that property of the room says
            "thing" => {
                call.only(&["name", "of", "parent", "options", "lit"])?;
                let lit = call.get(4, "lit").filter(|v| !v.is_none()).map(|v| match &v.items()?[..] {
                    [r, n] => {
                        let r = room_of(r, "lit")?;
                        Ok((Room { name: r.name.to_owned(), group: r.params.clone() }, n.need_str("lit")?.to_owned()))
                    }
                    _ => Err(type_error("lit is a kit.params(...) and the name of one of its values")),
                }).transpose()?;
                self.hang(Hung {
                    name: call.need(0, "name")?.need_str("name")?, of: call.need(1, "of")?.need_str("of")?, parent: object_of(call.need(2, "parent")?, "parent")?,
                    options: table(call.get(3, "options"))?, lit,
                })?
            }
            _ => return Ok(None),
        }))
    }

    /// `geo.word(...)`; `None`: it is none of these.
    pub(super) fn flat(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        let rings = |i: usize, name: &str| -> Res<Vec<Vec<DVec2>>> {
            call.need(i, name)?.items()?.iter().map(|r| Ok(r.rows::<2>(name)?.into_iter().map(DVec2::from).collect())).collect()
        };
        let corners = |t: Vec<[u32; 3]>| {
            let n = t.len();
            Array::ints(t.into_flattened().into_iter().map(i64::from).collect(), &[n, 3]).value()
        };
        Ok(Some(match name {
            // (pairs): the places of the pairs of whole numbers in the order a Python set of them gives them back, each once
            "set_order" => {
                call.only(&["pairs"])?;
                let a = Array::of(call.need(0, "pairs")?)?;
                if a.shape().last() != Some(&2) {
                    return Err(value_error("set_order: pairs are needed, (n, 2)"));
                }
                let order = set_order(a.to_ints().as_chunks::<2>().0);
                let n = order.len();
                Array::ints(order.into_iter().map(i64::from).collect(), &[n]).value()
            }
            // (rings): a flat polygon, the first ring, with holes, the others: triangles of its corners, counted through all rings
            "tessellate" => {
                call.only(&["rings"])?;
                corners(plain(plane::tessellate(&rings(0, "rings")?))?)
            }
            // (polygons, eps): flat polygons that lie over each other as triangles that do not: (points, triangles, and for each
            // the places of the polygons over it); points nearer than eps become one
            "arrange" => {
                call.only(&["polygons", "eps"])?;
                let (v, t, over) = plain(plane::arrange(&rings(0, "polygons")?, call.need(1, "eps")?.need_number("eps")?))?;
                let n = v.len();
                let over: Vec<Value> = over.into_iter().map(|o| Value::tuple(o.into_iter().map(|i| i64::from(i).into()).collect())).collect();
                Value::tuple(vec![Array::floats(v.into_iter().flat_map(|p| p.to_array()).collect(), &[n, 2]).value(), corners(t), over.into()])
            }
            _ => return Ok(None),
        }))
    }

    /// Runs another library file in this part, its root `parent`.
    fn hang(&mut self, h: Hung) -> Res<Value> {
        let file = source::find(&format!("library:{}", h.of), None).ok().flatten().ok_or_else(|| value_error(format!("the library has no {}", h.of)))?;
        let k = self.live()?;
        let before: HashSet<Obj> = k.sc.ids::<mk_scene::Object>().into_iter().collect();
        let own = (std::mem::replace(&mut k.name, h.name.to_owned()), std::mem::replace(&mut k.root, h.parent));
        k.touch = h.lit.map(|(room, name)| -> mk_kit::Touch { Box::new(move |t| bedroom_mats::scale_emission(t, &room.group, &name)) });
        let made = part::build(k, &Table::new(&h.options, h.of), &file);
        k.touch = None;
        (k.name, k.root) = own;
        let card = plain(made)?;
        // in the order they were made: that of their collection
        let mut new: Vec<Obj> = k.sc.ids::<mk_scene::Object>().into_iter().filter(|o| !before.contains(o)).collect();
        let into = new.first().and_then(|o| k.sc[*o].collections.first()).and_then(|c| k.sc.find::<mk_scene::Collection>(c));
        if let Some(c) = into {
            let order: HashMap<&str, usize> = k.sc[c].objects.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
            new.sort_by_key(|o| order.get(k.sc[*o].name.as_str()).copied());
        }
        let new = new.into_iter().map(object).collect::<Vec<_>>();
        Ok(dict([("card".to_owned(), super::calls::value(&card)), ("objects".to_owned(), new.into())]))
    }
}
