//! `geo.Poly()`: a mesh of polygons a file builds face by face, and the turned and swept pieces the library's furniture is
//! made of (`cafe_kit`'s `bm_*`), under the Python's names, places and defaults. Matrices are plain (4, 4) arrays.
//!
//! | word | gives |
//! |---|---|
//! | `bm.vert(p)`, `bm.face(ids, mat=0, smooth=False, uv=None, facing=None)` | the number of a new vertex, of a new face (turned to look along `facing`) |
//! | `bm.V`, `bm.V = V` | the points (n, 3), to read and to put back |
//! | `bm.uv(U)`, `bm.colour(C)` | a pair, a colour of four per face corner |
//! | `bm.vert(p, seed=0.3)`, `bm.face(ids, UVLeaf=[...])`, `bm.layer(name, values, "point")` | what a material reads per vertex, face or corner: a number, a pair (a UV map), a colour of 3 or 4 |
//! | `bm.bisect(co, no, faces=None, dist=1e-7)`, `bm.delete_faces(faces)`, `bm.centre(ids)` | cuts faces along a plane (which face each was), takes some away, the middle of some vertices |
//! | `geo.cone(segments, r1, r2, depth, caps=True)`, `geo.cube(size)`, `geo.uvsphere(...)`, `geo.icosphere(...)` | a new one |

use std::cell::RefCell;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

use glam::{DMat4, DVec2, DVec3};
use mk_base::xf::Vector;
use mk_geo::bevel;
use mk_geo::poly::{self, Poly};
use mk_kit::cafe_kit::{self as cafe, Cap, Lathe, Radius, Tube};
use mk_scene::{AttributeData, Domain};

use super::geo::Take;
use super::Shape;
use crate::lang::{Array, Call, Handle, Res, Value, Vm, error, type_error, value_error};

pub(super) const WORDS: &[&str] = &[
    "Poly", "bm_append", "bm_box", "bm_lathe", "bm_quad", "bm_transform", "bm_tube", "bm_uv_sphere", "catmull", "circle_pts", "cone", "cube",
    "arrange", "icosphere", "path_length", "poly", "rotation", "scaling", "set_order", "tessellate", "translation", "turn_between", "uvsphere", "vec",
];
pub(super) const POLY: &[&str] = &[
    "V", "bevel", "bisect", "centre", "colour", "copy", "delete_faces", "face", "faces", "layer", "mat", "normals", "recalc_face_normals",
    "reverse_faces", "sharp", "smooth", "uv", "vert",
];

/// The polygons, and what a material reads of them beside the first UV map.
#[derive(Clone, Default)]
pub(super) struct Built {
    pub poly: Poly,
    layers: Vec<Layer>,
}
/// Numbers of its own per vertex, face or corner; where a file gave none 0, and white for a colour, as Blender's.
#[derive(Clone)]
struct Layer {
    name: String,
    domain: Domain,
    /// 1: a number, 2: a UV map, 4: a colour.
    width: usize,
    data: Vec<f32>,
}
impl Layer {
    fn blank(&self) -> f32 {
        if self.width == 4 { 1.0 } else { 0.0 }
    }
}
impl Built {
    fn layer(&mut self, name: &str, domain: Domain, width: usize) -> Res<&mut Layer> {
        let i = match self.layers.iter().position(|l| l.name == name) {
            Some(i) => i,
            None => {
                self.layers.push(Layer { name: name.to_owned(), domain, width, data: Vec::new() });
                self.layers.len() - 1
            }
        };
        let l = &mut self.layers[i];
        if l.domain != domain || l.width != width {
            return Err(value_error(format!("{name} is a layer of {} per {:?}, not of {width} per {domain:?}", l.width, l.domain)));
        }
        Ok(l)
    }
    /// Writes `v` from item `at` on.
    fn put(&mut self, name: &str, domain: Domain, width: usize, at: usize, v: &[f32]) -> Res<()> {
        let l = self.layer(name, domain, width)?;
        let (a, b) = (at * width, at * width + v.len());
        if l.data.len() < b {
            l.data.resize(b, l.blank());
        }
        l.data[a..b].copy_from_slice(v);
        Ok(())
    }
    /// Runs what cuts or removes faces, and takes the layers along: the mesh carries only a UV map and a colour through it, so
    /// for each layer the same is done once more to a copy that has the layer in their place.
    fn through<R>(&mut self, run: impl Fn(&mut Poly) -> R) -> R {
        let before = (!self.layers.is_empty()).then(|| Poly { uv: None, colour: None, ..self.poly.clone() });
        let said = run(&mut self.poly);
        let Some(before) = before else { return said };
        for l in &mut self.layers {
            let mut p = before.clone();
            let (w, blank, domain) = (l.width, l.blank(), l.domain);
            let faces = &p.faces;
            let of = (0..faces.len()).flat_map(|f| faces.span(f).map(move |c| match domain {
                Domain::Point => faces.flat[c] as usize,
                Domain::Corner => c,
                _ => f,
            }));
            let at = |i: usize, k: usize| l.data.get(i * w + k).copied().unwrap_or(blank);
            if w == 2 {
                p.uv = Some(of.map(|i| DVec2::new(at(i, 0).into(), at(i, 1).into())).collect());
            } else {
                p.colour = Some(of.map(|i| std::array::from_fn(|k| if k < w { at(i, k) } else { 0.0 })).collect());
            }
            run(&mut p);
            let corner = |c: usize, k: usize| match (&p.uv, &p.colour) {
                (Some(uv), _) => uv[c][k] as f32,
                (_, Some(colour)) => colour[c][k],
                _ => blank,
            };
            let faces = &p.faces;
            l.data = match domain {
                Domain::Corner => (0..faces.flat.len()).flat_map(|c| (0..w).map(move |k| (c, k))).map(|(c, k)| corner(c, k)).collect(),
                Domain::Point => {
                    let mut all = vec![blank; p.v.len() * w];
                    for (c, &v) in faces.flat.iter().enumerate() {
                        (0..w).for_each(|k| all[v as usize * w + k] = corner(c, k));
                    }
                    all
                }
                _ => (0..faces.len()).flat_map(|f| (0..w).map(move |k| (faces.span(f).start, k))).map(|(c, k)| corner(c, k)).collect(),
            };
        }
        said
    }
    fn count(&self, d: Domain) -> usize {
        match d {
            Domain::Point => self.poly.v.len(),
            Domain::Corner => self.poly.faces.flat.len(),
            _ => self.poly.mat.len(),
        }
    }
}
fn known(faces: &[u32], p: &Poly) -> Res<()> {
    match faces.iter().find(|&&f| f as usize >= p.faces.len()) {
        Some(f) => Err(error("IndexError", format!("face {f} of {}", p.faces.len()))),
        None => Ok(()),
    }
}
/// The numbers of a layer's `n` items: how many each has (3 become 4, opaque), one after another. One given is for all.
fn items(v: &Value, what: &str, n: usize) -> Res<(usize, Vec<f32>)> {
    let shape = v.number().map_or_else(|| Array::of(v).map(|a| a.shape().to_vec()), |_| Ok(Vec::new()))?;
    let all = if let Some(x) = v.number() { vec![x] } else { Array::of(v)?.to_floats() };
    let all: Vec<f32> = all.into_iter().map(|x| x as f32).collect();
    let (each, w) = match shape[..] {
        [] => (all.repeat(n), 1),
        [k] if k == n && k != 4 => (all, 1),
        [w @ (3 | 4)] => (all.repeat(n), w),
        [k] if k == n => (all, 1),
        [k, w @ (2..=4)] if k == n => (all, w),
        _ => return Err(value_error(format!("{what}: numbers for {n}, not {shape:?}"))),
    };
    Ok(if w == 3 { (4, each.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 1.0]).collect()) } else { (w, each) })
}
pub(super) type Held = Mutex<Built>;

pub(super) fn held(m: &Held) -> MutexGuard<'_, Built> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
fn built(p: Poly) -> Value {
    Value::from(Handle::new("poly", super::NEXT.fetch_add(1, super::Ordering::Relaxed), Arc::new(Held::new(Built { poly: p, layers: Vec::new() }))))
}
pub(super) fn poly_of<'a>(v: &'a Value, what: &str) -> Res<&'a Held> {
    let h = if let Value::Host(h) = v { h.of::<Held>() } else { None };
    h.ok_or_else(|| type_error(format!("{what}: a geo.Poly is needed, not {}", v.said())))
}

/// Points as a list of arrays, so a file can join and turn round what it got.
fn points(p: &[DVec3]) -> Value {
    Value::from(p.iter().map(|p| Array::floats(p.to_array().to_vec(), &[3]).value()).collect::<Vec<_>>())
}
fn matrix(m: DMat4) -> Value {
    Array::floats(m.transpose().to_cols_array().to_vec(), &[4, 4]).value()
}
fn matrix_of(v: &Value, what: &str) -> Res<DMat4> {
    let r: [[f64; 4]; 4] = v.rows::<4>(what)?.try_into().map_err(|_| type_error(format!("{what}: a matrix is four rows of four")))?;
    Ok(DMat4::from_cols_array_2d(&r).transpose())
}
fn ids(r: Range<u32>) -> Value {
    let v: Vec<i64> = r.map(i64::from).collect();
    let n = v.len();
    Array::ints(v, &[n]).value()
}
fn cap(v: &Value) -> Res<Cap> {
    Ok(match v.need_str("cap")? {
        "flat" => Cap::Flat,
        "round" => Cap::Round,
        "none" => Cap::None,
        c => return Err(value_error(format!("cap is \"flat\", \"round\" or \"none\", not {c:?}"))),
    })
}
fn colours(v: &Value, what: &str) -> Res<Vec<[f32; 4]>> {
    let a = Array::of(v)?;
    let w = match *a.shape() {
        [_, w @ (3 | 4)] => w,
        ref s => return Err(value_error(format!("{what}: colours of 3 or 4 numbers, not {s:?}"))),
    };
    Ok(a.to_floats().chunks_exact(w).map(|c| std::array::from_fn(|i| c.get(i).map_or(1.0, |&x| x as f32))).collect())
}
fn domain(v: Option<&Value>) -> Res<Domain> {
    Ok(match v.map_or(Ok("point"), |v| v.need_str("domain"))? {
        "point" => Domain::Point,
        "face" => Domain::Face,
        "corner" => Domain::Corner,
        d => return Err(value_error(format!("a layer is per \"point\", \"face\" or \"corner\", not {d:?}"))),
    })
}

impl Shape {
    /// `geo.word(...)` of the polygon builders.
    pub(super) fn poly_word(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Option<Value>> {
        // `geo.bm_box(bm, ...)` adds to its first argument
        if let (true, Some(Value::Host(h))) = (name.starts_with("bm_"), call.args.first().or_else(|| call.get(0, "bm"))) {
            h.changes();
        }
        let a = Take(call);
        Ok(Some(match name {
            "Poly" => built(Poly::default()),
            "cone" => built(poly::create_cone(a.whole(0, "segments", 32)?, a.req(1, "radius1")?, a.req(2, "radius2")?, a.req(3, "depth")?, a.flag(4, "caps", true)?)),
            // (V, F, mat, smooth): polygons of rows of vertex numbers, a material number for each
            "poly" => {
                let f = Array::of(a.need(1, "F")?)?;
                let (v, [n, k]) = (a.need(0, "V")?.rows::<3>("V")?, f.shape()) else { return Err(value_error("F: rows of vertex numbers")) };
                let flat = f.to_ints();
                if let Some(i) = flat.iter().find(|i| **i < 0 || **i as usize >= v.len()) {
                    return Err(error("IndexError", format!("a face of vertex {i}, there are {}", v.len())));
                }
                let mut p = Poly::new(v.into_iter().map(DVec3::from).collect(), mk_geo::geo::Faces {
                    flat: flat.into_iter().map(|i| i as u32).collect(), ends: (1..=*n).map(|i| (i * k) as u32).collect(),
                });
                if let Some(m) = a.get(2, "mat").filter(|m| !m.is_none()) {
                    let m = m.numbers("mat")?;
                    if m.len() != *n {
                        return Err(value_error(format!("mat: {} for {n} faces", m.len())));
                    }
                    p.mat = m.into_iter().map(|m| m as u16).collect();
                }
                p.smooth.fill(a.flag(3, "smooth", false)?);
                built(p)
            }
            "cube" => built(poly::create_cube(a.num(0, "size", 1.0)?)),
            "uvsphere" => built(poly::create_uvsphere(a.whole(0, "u_segments", 32)?, a.whole(1, "v_segments", 16)?, a.req(2, "radius")?)),
            "icosphere" => built(poly::create_icosphere(a.whole(0, "subdivisions", 2)?, a.req(1, "radius")?)),
            "catmull" => points(&cafe::catmull(&a.path(0, "pts")?, a.whole(1, "n", 8)?, a.flag(2, "closed", false)?)),
            "path_length" => cafe::path_length(&a.path(0, "pts")?).into(),
            "circle_pts" => {
                let c = a.get(3, "c").map_or(Ok([0.0; 2]), |v| v.point::<2>("c"))?;
                points(&cafe::circle_pts(a.req(0, "r")?, a.whole(1, "n", 48)?, a.num(2, "z", 0.0)?, c, a.num(4, "a0", 0.0)?))
            }
            "bm_tube" => {
                let bm = poly_of(a.need(0, "bm")?, "bm")?;
                let pts = a.path(1, "pts")?;
                let ends = match a.get(5, "cap") {
                    None => [Cap::Flat; 2],
                    Some(v) if v.str().is_some() => [cap(v)?; 2],
                    Some(v) => match &v.items()?[..] {
                        [a, b] => [cap(a)?, cap(b)?],
                        _ => return Err(value_error("cap is one word, or one for each end")),
                    },
                };
                let o = Tube {
                    sides: a.whole(3, "sides", 12)?,
                    mat: a.whole(4, "mat", 0)? as u16,
                    cap: ends,
                    closed: a.flag(6, "closed", false)?,
                    profile: a.get(7, "profile").map_or(Ok([1.0; 2]), |v| v.point::<2>("profile"))?,
                    up: a.point_or(8, "up", DVec3::Z)?,
                    smooth: a.flag(9, "smooth", true)?,
                    uv: a.flag(10, "uv", true)?,
                    phase: a.num(11, "phase", 0.0)?,
                };
                let r = a.need(2, "radius")?;
                let rings = if let Some(r) = r.number() {
                    cafe::bm_tube(&mut held(bm).poly, &pts, r, o)
                } else if matches!(r, Value::List(_) | Value::Tuple(_) | Value::Array(_)) {
                    let r = r.numbers("radius")?;
                    if r.len() != pts.len() {
                        return Err(value_error(format!("radius: {} for {} points", r.len(), pts.len())));
                    }
                    cafe::bm_tube(&mut held(bm).poly, &pts, &r[..], o)
                } else {
                    // a function of the share of the way: asked first, for the mesh is ours while it is built
                    let with = RefCell::new((vm, self, None));
                    let of = |t: f64| {
                        let (vm, host, wrong) = &mut *with.borrow_mut();
                        match vm.call(*host, r, &[t.into()]).and_then(|v| v.need_number("radius")) {
                            Ok(r) => r,
                            Err(e) => {
                                wrong.get_or_insert(e);
                                1.0
                            }
                        }
                    };
                    let rings = cafe::bm_tube(&mut held(bm).poly, &pts, Radius::Of(&of), o);
                    if let Some(e) = with.into_inner().2 {
                        return Err(e);
                    }
                    rings
                };
                Value::from(rings.into_iter().map(ids).collect::<Vec<_>>())
            }
            "bm_lathe" => {
                let bm = poly_of(a.need(0, "bm")?, "bm")?;
                let ranges = a.get(8, "mat_ranges").map_or(Ok(Vec::new()), |v| {
                    v.items()?.iter().map(|r| r.point::<2>("mat_ranges").map(|[i, m]| (i as usize, m as u16))).collect::<Res<Vec<_>>>()
                })?;
                let o = Lathe {
                    segs: a.whole(2, "segs", 48)?,
                    mat: a.whole(3, "mat", 0)? as u16,
                    smooth: a.flag(4, "smooth", true)?,
                    phase: a.num(5, "phase", 0.0)?,
                    center: a.point_or(6, "center", DVec3::ZERO)?,
                    uv: a.flag(7, "uv", true)?,
                    mat_ranges: &ranges,
                };
                let rings = cafe::bm_lathe(&mut held(bm).poly, &a.flat(1, "prof")?, o);
                Value::from(rings.into_iter().map(ids).collect::<Vec<_>>())
            }
            "bm_quad" => {
                let bm = poly_of(a.need(0, "bm")?, "bm")?;
                let p = [a.point(1, "p0")?, a.point(2, "p1")?, a.point(3, "p2")?, a.point(4, "p3")?];
                let uv = a.get(7, "uvs").map(|v| v.rows::<2>("uvs")).transpose()?;
                let uv = uv.map(|u| u.try_into().map_err(|_| value_error("uvs: four pairs"))).transpose()?;
                (cafe::bm_quad(&mut held(bm).poly, p, a.whole(5, "mat", 0)? as u16, a.flag(6, "smooth", false)?, uv) as i64).into()
            }
            "bm_transform" => {
                let m = matrix_of(a.need(2, "m")?, "m")?;
                let mut bm = held(poly_of(a.need(0, "bm")?, "bm")?);
                for i in a.need(1, "verts")?.numbers("verts")? {
                    let p = bm.poly.v.get_mut(i as usize).ok_or_else(|| error("IndexError", format!("there is no vertex {i}")))?;
                    *p = m.transform_point3(*p);
                }
                Value::None
            }
            // what is named beside is a layer over every corner of the new faces: bulb_var=(0.2, 0.7, 1.0, 1.0)
            "bm_append" => {
                const OWN: [&str; 4] = ["dst", "src", "m", "mat_offset"];
                let src = held(poly_of(a.need(1, "src")?, "src")?).clone();
                let m = a.get(2, "m").map(|m| matrix_of(m, "m")).transpose()?;
                let offset = a.whole(3, "mat_offset", 0)? as u16;
                let mut dst = held(poly_of(a.need(0, "dst")?, "dst")?);
                let at = [dst.count(Domain::Point), dst.count(Domain::Face), dst.count(Domain::Corner)];
                let new = cafe::bm_append(&mut dst.poly, &src.poly, m, offset);
                for l in &src.layers {
                    let at = match l.domain { Domain::Point => at[0], Domain::Corner => at[2], _ => at[1] };
                    dst.put(&l.name, l.domain, l.width, at, &l.data)?;
                }
                for (n, v) in call.named.iter().filter(|n| !OWN.contains(&&*n.0)) {
                    let (w, v) = items(v, n, src.poly.faces.flat.len())?;
                    dst.put(n, Domain::Corner, w, at[2], &v)?;
                }
                ids(new)
            }
            "bm_uv_sphere" => {
                let bm = poly_of(a.need(0, "bm")?, "bm")?;
                let (loc, scale) = (a.point_or(2, "loc", DVec3::ZERO)?, a.point_or(6, "scale", DVec3::ONE)?);
                let (seg, rings) = (a.whole(3, "seg", 16)?, a.whole(4, "rings", 8)?);
                ids(cafe::bm_uv_sphere(&mut held(bm).poly, a.req(1, "r")?, loc, seg, rings, a.whole(5, "mat", 0)? as u16, scale))
            }
            "bm_box" => {
                let bm = poly_of(a.need(0, "bm")?, "bm")?;
                let (size, loc) = (a.point(1, "size")?, a.point_or(2, "loc", DVec3::ZERO)?);
                ids(cafe::bm_box(&mut held(bm).poly, size, loc, a.whole(3, "mat", 0)? as u16, a.num(4, "rot_z", 0.0)?, a.flag(5, "smooth", false)?))
            }
            // three numbers as an array of them
            "vec" => {
                let v = a.need(0, "v")?.numbers("v")?;
                let n = v.len();
                Array::floats(v, &[n]).value()
            }
            "translation" => matrix(DMat4::from_translation(a.point(0, "by")?)),
            "scaling" => {
                let by = a.need(0, "by")?;
                matrix(DMat4::from_scale(by.number().map_or_else(|| by.point::<3>("by").map(DVec3::from), |x| Ok(DVec3::splat(x)))?))
            }
            // (angle in radians, "X" | "Y" | "Z" or an axis)
            "rotation" => {
                let (t, axis) = (a.req(0, "angle")?, a.need(1, "axis")?);
                let axis = match axis.str() {
                    Some("X") => DVec3::X,
                    Some("Y") => DVec3::Y,
                    Some("Z") => DVec3::Z,
                    Some(s) => return Err(value_error(format!("axis is \"X\", \"Y\", \"Z\" or three numbers, not {s:?}"))),
                    None => DVec3::from(axis.point::<3>("axis")?).normalize_or(DVec3::Z),
                };
                matrix(DMat4::from_axis_angle(axis, t))
            }
            // the shortest turn that takes direction a to b
            "turn_between" => {
                let of = |p: DVec3| Vector(p.as_vec3().to_array());
                let q = of(a.point(0, "a")?).rotation_difference(of(a.point(1, "b")?));
                let [w, x, y, z] = q.0.map(f64::from);
                let q = glam::DQuat::from_xyzw(x, y, z, w).normalize();
                matrix(DMat4::from_quat(q))
            }
            _ => return match self.loft_word(name, call)? {
                None => self.flat(name, call),
                v => Ok(v),
            },
        }))
    }

    pub(super) fn poly_method(&mut self, of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        let (Some(b), a) = (of.of::<Held>(), Take(call)) else { return Ok(None) };
        if name == "copy" {
            return Ok(Some(Value::from(Handle::new("poly", super::NEXT.fetch_add(1, super::Ordering::Relaxed), Arc::new(Held::new(held(b).clone()))))));
        }
        of.changes();
        let mut b = held(b);
        let p = &mut b.poly;
        Ok(Some(match name {
            // (p, ...): what is named beside is a layer's number at the vertex: seed=0.3
            "vert" => {
                let i = p.vert(a.point(0, "p")?);
                for (n, v) in call.named.iter().filter(|n| &*n.0 != "p") {
                    b.put(n, Domain::Point, 1, i as usize, &[v.need_number(n)? as f32])?;
                }
                i64::from(i).into()
            }
            // (ids, mat, smooth, uv, facing, ...): what is named beside is a layer over its corners: pairs (a UV map of that
            // name), colours, or one of them for all
            "face" => {
                const OWN: [&str; 5] = ["ids", "mat", "smooth", "uv", "facing"];
                let all = a.need(0, "ids")?.numbers("ids")?;
                if let Some(i) = all.iter().find(|&&i| i < 0.0 || i as usize >= p.v.len()) {
                    return Err(error("IndexError", format!("a face of vertex {i}, there are {}", p.v.len())));
                }
                let all: Vec<u32> = all.into_iter().map(|i| i as u32).collect();
                let f = p.face(&all, a.whole(1, "mat", 0)? as u16, a.flag(2, "smooth", false)?);
                if let Some(uv) = a.get(3, "uv") {
                    let uv = uv.rows::<2>("uv")?;
                    if uv.len() != all.len() {
                        return Err(value_error(format!("uv: {} for {} corners", uv.len(), all.len())));
                    }
                    p.uv_mut(f).iter_mut().zip(uv).for_each(|(to, u)| *to = DVec2::from(u));
                }
                let turned = if let Some(to) = a.get(4, "facing") { p.normal(f).dot(to.point::<3>("facing")?.into()) < 0.0 } else { false };
                if turned {
                    p.reverse_face(f);
                }
                let from = p.faces.flat.len() - all.len();
                let now = p.faces.flat[from..].to_vec();
                for (n, v) in call.named.iter().filter(|n| !OWN.contains(&&*n.0)) {
                    let (w, mut v) = items(v, n, all.len())?;
                    if turned {
                        v = now.iter().flat_map(|i| {
                            let k = all.iter().position(|j| j == i).expect("the same corners");
                            v[k * w..(k + 1) * w].to_vec()
                        }).collect();
                    }
                    b.put(n, Domain::Corner, w, from, &v)?;
                }
                (f as i64).into()
            }
            "uv" => {
                let uv = a.flat(0, "U")?;
                corners(p, uv.len(), "a pair")?;
                p.uv = Some(uv);
                Value::None
            }
            "colour" => {
                let c = colours(a.need(0, "C")?, "C")?;
                corners(p, c.len(), "a colour")?;
                p.colour = Some(c);
                Value::None
            }
            "layer" => {
                let (v, d) = (a.need(1, "values")?, domain(a.get(2, "domain"))?);
                let n = b.count(d);
                let (w, v) = items(v, "values", n)?;
                b.put(a.need(0, "name")?.need_str("name")?, d, w, 0, &v)?;
                Value::None
            }
            // (on): all faces, or a flag for each
            "smooth" => {
                match a.get(0, "on") {
                    Some(Value::Array(on)) if on.rank() == 1 && on.size() == p.smooth.len() => p.smooth = on.to_bools(),
                    Some(Value::Array(on)) => return Err(value_error(format!("smooth: {} flags for {} faces", on.size(), p.smooth.len()))),
                    _ => p.smooth.fill(a.flag(0, "on", true)?),
                }
                Value::None
            }
            // (width, segments, edges, angle, clamp, smooth, mat): the edges given, or those of more than `angle` degrees, or all;
            // the new faces are smooth or not when `smooth` says so, and of the material `mat` (else of the face beside them). How many edges it took.
            "bevel" => {
                let edges: Vec<[u32; 2]> = match (a.get(2, "edges"), a.get(3, "angle")) {
                    (Some(e), _) => e.rows::<2>("edges")?.into_iter().map(|e| e.map(|i| i as u32)).collect(),
                    (_, Some(d)) => bevel::hard_edges(p, d.need_number("angle")?.to_radians()),
                    _ => {
                        // each once, in the order the faces name them
                        let mut seen = std::collections::HashSet::new();
                        (0..p.faces.len()).flat_map(|f| {
                            let c = p.faces[f].to_vec();
                            (0..c.len()).map(move |i| poly::edge_key(c[i], c[(i + 1) % c.len()])).collect::<Vec<_>>()
                        }).filter(|e| seen.insert(*e)).collect()
                    }
                };
                if edges.is_empty() {
                    return Ok(Some(0i64.into()));
                }
                let o = bevel::BevelOpts { width: a.req(0, "width")?, segments: a.whole(1, "segments", 1)?, clamp: a.flag(4, "clamp", false)? };
                let new = b.through(|p| {
                    let (q, new) = bevel::bevel(p, &edges, o);
                    *p = q;
                    new
                });
                if let Some(on) = a.get(5, "smooth") {
                    b.poly.smooth[new.clone()].fill(on.truthy()?);
                }
                if a.get(6, "mat").is_some() {
                    b.poly.mat[new].fill(a.whole(6, "mat", 0)? as u16);
                }
                edges.len().into()
            }
            // (co, no, faces, dist): cuts the faces (all of them) along a plane; for every face there is now, which one it was
            "bisect" => {
                let faces: Vec<u32> = match a.get(2, "faces") {
                    Some(f) => f.numbers("faces")?.into_iter().map(|i| i as u32).collect(),
                    None => (0..p.faces.len() as u32).collect(),
                };
                known(&faces, p)?;
                let (co, no, dist) = (a.point(0, "co")?, a.point(1, "no")?, a.num(3, "dist", 1e-7)?);
                let old = b.through(|p| p.bisect(&faces, co, no, dist));
                Array::ints(old.iter().map(|&i| i.into()).collect(), &[old.len()]).value()
            }
            // (faces): takes them away, their vertices stay
            "delete_faces" => {
                let gone: Vec<u32> = a.need(0, "faces")?.numbers("faces")?.into_iter().map(|i| i as u32).collect();
                known(&gone, p)?;
                b.through(|p| drop(p.delete_faces(&gone)));
                Value::None
            }
            // (ids): the middle of these vertices
            "centre" => {
                let ids = a.need(0, "ids")?.numbers("ids")?;
                let mut c = DVec3::ZERO;
                for &i in &ids {
                    c += *p.v.get(i as usize).ok_or_else(|| error("IndexError", format!("vertex {i} of {}", p.v.len())))?;
                }
                let c = c / ids.len() as f64;
                Array::floats(c.to_array().to_vec(), &[3]).value()
            }
            "recalc_face_normals" => {
                p.recalc_face_normals();
                Value::None
            }
            "reverse_faces" => {
                p.reverse_faces();
                Value::None
            }
            "sharp" => {
                let e = a.need(0, "edges")?.rows::<2>("edges")?;
                p.sharp.extend(e.into_iter().map(|[a, b]| poly::edge_key(a as u32, b as u32)));
                Value::None
            }
            _ => return Ok(None),
        }))
    }
}

fn corners(p: &Poly, n: usize, what: &str) -> Res<()> {
    let need = p.faces.flat.len();
    if n == need { Ok(()) } else { Err(value_error(format!("{what} per face corner: {need}, not {n}"))) }
}

/// `bm.V`, `bm.faces` (each face's vertices), `bm.mat`.
pub(super) fn poly_attr(m: &Held, name: &str) -> Option<Value> {
    let b = held(m);
    Some(match name {
        "V" => Array::floats(b.poly.v.iter().flat_map(|p| p.to_array()).collect(), &[b.poly.v.len(), 3]).value(),
        "normals" => Array::floats((0..b.poly.faces.len()).flat_map(|f| b.poly.normal(f).to_array()).collect(), &[b.poly.faces.len(), 3]).value(),
        "mat" => Array::ints(b.poly.mat.iter().map(|&m| i64::from(m)).collect(), &[b.poly.mat.len()]).value(),
        "faces" => {
            let mut from = 0;
            Value::from(b.poly.faces.ends.iter().map(|&to| {
                let f = b.poly.faces.flat[from as usize..to as usize].iter().map(|&i| i64::from(i).into()).collect::<Vec<Value>>();
                from = to;
                Value::tuple(f)
            }).collect::<Vec<_>>())
        }
        _ => return None,
    })
}
pub(super) fn poly_set(m: &Held, name: &str, v: &Value) -> Res<bool> {
    let mut b = held(m);
    match name {
        "V" => {
            let v = v.rows::<3>("V")?;
            if v.len() != b.poly.v.len() {
                return Err(value_error(format!("V: {} points, the mesh has {}", v.len(), b.poly.v.len())));
            }
            b.poly.v = v.into_iter().map(DVec3::from).collect();
        }
        "mat" => {
            let v = v.numbers("mat")?;
            if v.len() != b.poly.mat.len() {
                return Err(value_error(format!("mat: {} for {} faces", v.len(), b.poly.mat.len())));
            }
            b.poly.mat = v.into_iter().map(|m| m as u16).collect();
        }
        _ => return Ok(false),
    }
    Ok(true)
}

impl Shape {
    /// Polygons as an object of the kit: `mats[i]` the material of the faces numbered i.
    pub(super) fn poly_object(
        &mut self, name: &str, bm: &Value, mats: &[mk_kit::Mat], parent: Option<mk_kit::Obj>, at: mk_kit::Place,
    ) -> Res<mk_kit::Obj> {
        let mut b = held(poly_of(bm, "bm")?).clone();
        let k = self.live()?;
        let o = k.poly_object(name, &b.poly, parent, mats, at);
        for mut l in std::mem::take(&mut b.layers) {
            l.data.resize(b.count(l.domain) * l.width, l.blank());
            match l.width {
                1 => k.attribute(o, &l.name, l.domain, AttributeData::Float(l.data)),
                2 => k.uv_map(o, &l.name, l.data.chunks_exact(2).map(|u| [u[0], u[1]]).collect()),
                _ => k.attribute(o, &l.name, l.domain, AttributeData::Color(l.data.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())),
            }
        }
        Ok(o)
    }
}
