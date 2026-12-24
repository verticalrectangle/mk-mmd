//! `geo`: the mesh words of the library's converted files, under the Python's names, places and defaults (`core/shell`, the
//! plates of `electric_guitar_geo` and the paper theatre, the paper craft): one line each over `mk-geo` and `mk-kit`.
//!
//! A mesh is a handle whose `.V .Q .T .Qm .Tm .UV` are arrays, read as copies and set whole; its methods give a new mesh,
//! but for `crease`, `crease_where` and `assign`, which change it and give it back.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard};

use glam::{DMat3, DVec2, DVec3};
use mk_geo::shell::*;
use mk_geo::{Mesh, merge};
use mk_kit::paper_theatre::{self as theatre, Bow, Cut, Plate};
use mk_kit::paper_theatre_parts::{holed_slab, plate_mesh};
use mk_kit::slab;

use super::{Shape, plain};
use crate::lang::{Array, Call, Dict, Handle, Res, Value, Vm, error, type_error, value_error};

/// A mesh as a file holds it.
pub(super) type Held = Mutex<Mesh>;

pub(super) const WORDS: &[&str] = &[
    "Mesh", "cage", "ccw", "contours", "densify", "ellipse", "extrude_profile", "fill", "fillet", "holed_slab", "inset", "lathe", "merge",
    "mitre_offsets", "offset_rings", "orient", "pchip", "place", "plate_mesh", "polygon_area", "resample_loop", "ribbon", "rot_matrix",
    "rotation_between", "rounded_box", "rounded_frame", "rounded_panel", "rrect", "skin", "slab", "spline", "stadium", "subsurf", "superellipse",
    "sweep", "torus_path", "tube",
];
pub(super) const MESH: &[&str] = &[
    "V", "Q", "T", "Qm", "Tm", "UV", "Ce", "Cw", "apply", "area", "assign", "bbox", "copy", "crease", "crease_where", "empty", "face_centres", "face_vectors",
    "flip", "mirrored_x", "mirrored_y", "moved", "nfaces", "rot", "size", "volume", "weld",
];

pub(super) fn held(m: &Held) -> MutexGuard<'_, Mesh> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
pub(super) fn mesh(m: Mesh) -> Value {
    Value::from(Handle::new("mesh", super::NEXT.fetch_add(1, super::Ordering::Relaxed), Arc::new(Held::new(m))))
}
pub(super) fn mesh_of<'a>(v: &'a Value, what: &str) -> Res<&'a Held> {
    let h = if let Value::Host(h) = v { h.of::<Held>() } else { None };
    h.ok_or_else(|| type_error(format!("{what}: a mesh is needed, not {}", v.said())))
}

/// A call's arguments by place or name; one given as `None` is as good as not given where that is the default.
pub(super) struct Take<'a>(pub &'a Call<'a>);

/// A file's record as the kit's plate.
fn plate(p: &Dict) -> Res<Plate> {
    let of = |k: &str| p.named(k).filter(|v| !v.is_none());
    let need = |k: &str| of(k).ok_or_else(|| type_error(format!("a plate has {k}")));
    let role = |k: &str| of(k).map(|v| v.need_str(k).map(super::makers::lasting)).transpose();
    let ring = |v: &Value| -> Res<Vec<DVec2>> { Ok(v.rows::<2>("a plate's outline")?.into_iter().map(DVec2::from).collect()) };
    Ok(Plate {
        role: role("role")?.ok_or_else(|| type_error("a plate has a role"))?,
        outline: ring(need("outline")?)?,
        holes: of("holes").map_or(Ok(Vec::new()), |h| h.items()?.iter().map(ring).collect())?,
        y: need("y")?.need_number("y")?,
        thick: need("thick")?.need_number("thick")?,
        bow: of("bow").map(|b| b.point::<3>("bow")).transpose()?.map(|[amount, x0, x1]| Bow { amount, x0, x1 }),
        cut: of("cut").map(|c| c.point::<3>("cut")).transpose()?.map(|[snip, wobble, step]| Cut { snip, wobble, step }),
        frame: of("frame").map(|f| {
            let f = f.items()?;
            let [r, t] = &f[..] else { return Err(type_error("a plate's frame is (R, t)")) };
            let r: [[f64; 3]; 3] = r.rows::<3>("frame")?.try_into().map_err(|_| type_error("a turn is three rows of three"))?;
            Ok((theatre::rows3(r), t.point::<3>("frame")?.into()))
        }).transpose()?,
        edge: role("edge")?,
        spacing: of("spacing").map(|v| v.need_number("spacing")).transpose()?,
    })
}

impl<'a> Take<'a> {
    pub fn get(&self, i: usize, name: &str) -> Option<&'a Value> {
        self.0.get(i, name).filter(|v| !v.is_none())
    }
    pub fn need(&self, i: usize, name: &str) -> Res<&'a Value> {
        self.0.need(i, name)
    }
    pub fn num(&self, i: usize, name: &str, default: f64) -> Res<f64> {
        self.get(i, name).map_or(Ok(default), |v| v.need_number(name))
    }
    pub fn req(&self, i: usize, name: &str) -> Res<f64> {
        self.need(i, name)?.need_number(name)
    }
    pub fn whole(&self, i: usize, name: &str, default: usize) -> Res<usize> {
        let v = self.get(i, name).map_or(Ok(default as i64), |v| v.need_whole(name))?;
        usize::try_from(v).map_err(|_| value_error(format!("{name} must not be negative: {v}")))
    }
    pub fn mat(&self, i: usize) -> Res<u16> {
        self.get(i, "mat").map_or(Ok(0), |v| role(v, "mat"))
    }
    pub fn flag(&self, i: usize, name: &str, default: bool) -> Res<bool> {
        self.get(i, name).map_or(Ok(default), Value::truthy)
    }
    pub fn flags(&self, i: usize, name: &str, default: bool) -> Res<[bool; 2]> {
        let Some(v) = self.get(i, name) else { return Ok([default; 2]) };
        match v.items()?.as_slice() {
            [a, b] => Ok([a.truthy()?, b.truthy()?]),
            _ => Err(value_error(format!("{name}: two are needed, not {}", v.short()))),
        }
    }
    pub fn point(&self, i: usize, name: &str) -> Res<DVec3> {
        Ok(self.need(i, name)?.point::<3>(name)?.into())
    }
    pub fn point_or(&self, i: usize, name: &str, default: DVec3) -> Res<DVec3> {
        self.get(i, name).map_or(Ok(default), |v| Ok(v.point::<3>(name)?.into()))
    }
    pub fn pair(&self, i: usize, name: &str, default: [f64; 2]) -> Res<[f64; 2]> {
        self.get(i, name).map_or(Ok(default), |v| v.point::<2>(name))
    }
    pub fn flat(&self, i: usize, name: &str) -> Res<Vec<DVec2>> {
        flat(self.need(i, name)?, name)
    }
    pub fn path(&self, i: usize, name: &str) -> Res<Vec<DVec3>> {
        path(self.need(i, name)?, name)
    }
    /// One number, or one for each point.
    pub fn each(&self, i: usize, name: &str) -> Res<Option<Many>> {
        self.get(i, name).map(|v| v.number().map_or_else(|| v.numbers(name).map(Many::Each), |x| Ok(Many::One(x)))).transpose()
    }
}

pub(super) enum Many {
    One(f64),
    Each(Vec<f64>),
}
impl Many {
    fn per(&self) -> Per<'_> {
        match self {
            Many::One(x) => Per::One(*x),
            Many::Each(x) => Per::Each(x),
        }
    }
}

/// A material's number.
pub(super) fn role(v: &Value, what: &str) -> Res<u16> {
    let i = v.need_whole(what)?;
    u16::try_from(i).map_err(|_| value_error(format!("{what}: {i} is no material's number")))
}
fn flat(v: &Value, what: &str) -> Res<Vec<DVec2>> {
    Ok(v.rows::<2>(what)?.into_iter().map(DVec2::from).collect())
}
fn path(v: &Value, what: &str) -> Res<Vec<DVec3>> {
    Ok(v.rows::<3>(what)?.into_iter().map(DVec3::from).collect())
}
/// Sections of as many points each: an (n, m, 3) array, or a list of (m, 3) ones.
fn rings(v: &Value, what: &str) -> Res<Rings> {
    let a = Array::of(v)?;
    let &[n, m, 3] = a.shape() else {
        return Err(value_error(format!("{what}: rings x points x 3 numbers are needed, not {:?}", a.shape())));
    };
    let p = a.to_floats();
    Ok(Rings::from_fn(n, m, |i, j| DVec3::from_slice(&p[3 * (i * m + j)..])))
}

pub(super) fn rows2(p: &[DVec2]) -> Value {
    Array::floats(p.iter().flat_map(|p| p.to_array()).collect(), &[p.len(), 2]).value()
}
pub(super) fn rows3(p: &[DVec3]) -> Value {
    Array::floats(p.iter().flat_map(|p| p.to_array()).collect(), &[p.len(), 3]).value()
}
fn matrix(r: DMat3) -> Value {
    Array::floats(r.transpose().to_cols_array().to_vec(), &[3, 3]).value()
}
fn matrix_of(v: &Value, what: &str) -> Res<DMat3> {
    let r = v.rows::<3>(what)?;
    let r: [[f64; 3]; 3] = r.try_into().map_err(|_| value_error(format!("{what}: a 3 x 3 matrix is needed")))?;
    Ok(DMat3::from_cols_array_2d(&r).transpose())
}
fn faces<const N: usize>(f: &[[u32; N]]) -> Value {
    Array::ints(f.iter().flatten().map(|&i| i.into()).collect(), &[f.len(), N]).value()
}
fn faces_of<const N: usize>(v: Option<&Value>, what: &str) -> Res<Vec<[u32; N]>> {
    let Some(v) = v else { return Ok(Vec::new()) };
    let a = Array::of(v)?;
    if a.size() == 0 {
        return Ok(Vec::new());
    }
    if a.shape() != [a.size() / N, N] {
        return Err(value_error(format!("{what}: rows of {N} point numbers are needed, not {:?}", a.shape())));
    }
    let i = a.to_ints();
    let bad = |i: &i64| u32::try_from(*i).map_err(|_| error("IndexError", format!("{what}: {i} is no point's number")));
    i.chunks_exact(N).map(|f| Ok(std::array::from_fn(|k| f[k] as u32)).and_then(|q| f.iter().try_for_each(|i| bad(i).map(drop)).map(|()| q))).collect()
}
/// One material's number, or one for each of n faces.
fn roles_of(v: &Value, n: usize, what: &str) -> Res<Vec<u16>> {
    if v.number().is_some() {
        return Ok(vec![role(v, what)?; n]);
    }
    let a = Array::of(v)?;
    if a.size() != n {
        return Err(value_error(format!("{what}: {} numbers for {n} faces", a.size())));
    }
    a.to_ints().iter().map(|&i| role(&Value::Int(i), what)).collect()
}
/// Every point of a face is one of the mesh's.
fn whole(m: Mesh) -> Res<Mesh> {
    let n = m.v.len();
    match m.q.iter().flatten().chain(m.t.iter().flatten()).find(|&&i| i as usize >= n) {
        Some(i) => Err(error("IndexError", format!("a face names point {i} of {n}"))),
        None => Ok(m),
    }
}

/// `Mesh(V, Q, T, Qm, Tm, UV, mat)`: `mat` where the faces' own are not given.
fn new(a: &Take) -> Res<Mesh> {
    let v = a.get(0, "V").map_or(Ok(Vec::new()), |v| path(v, "V"))?;
    let mut m = Mesh::new(v, faces_of(a.get(1, "Q"), "Q")?, faces_of(a.get(2, "T"), "T")?, a.mat(6)?);
    if let Some(r) = a.get(3, "Qm") {
        m.qm = roles_of(r, m.q.len(), "Qm")?;
    }
    if let Some(r) = a.get(4, "Tm") {
        m.tm = roles_of(r, m.t.len(), "Tm")?;
    }
    if let Some(uv) = a.get(5, "UV") {
        m.uv = Some(uvs(uv, m.v.len())?);
    }
    if a.get(7, "Ce").is_some() {
        return Err(type_error("Mesh takes no creases: mesh.crease(pairs, weight)"));
    }
    whole(m)
}
fn uvs(v: &Value, n: usize) -> Res<Vec<DVec2>> {
    let uv = flat(v, "UV")?;
    if uv.len() == n { Ok(uv) } else { Err(value_error(format!("UV: {} pairs for {n} points", uv.len()))) }
}

impl Shape {
    /// A face of a plate as the file gives it: a number, or a function of arrays x and z. The plate asks for a point at a
    /// time and cannot stop half way: the first error is kept in `wrong`.
    fn face<'f>(host: &'f RefCell<(&mut Shape, &mut Vm)>, f: &'f Value, wrong: &'f RefCell<Option<crate::lang::Error>>) -> impl Fn(f64, f64) -> f64 + 'f {
        let flat = f.number();
        move |x, z| {
            if let Some(y) = flat {
                return y;
            }
            let one = |v: f64| Array::floats(vec![v], &[1]).value();
            let h = &mut *host.borrow_mut();
            match h.1.call(h.0, f, &[one(x), one(z)]).and_then(|v| v.need_number("the plate's face")) {
                Ok(y) => y,
                Err(e) => {
                    wrong.borrow_mut().get_or_insert(*e);
                    0.0
                }
            }
        }
    }

    pub(super) fn geo(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Option<Value>> {
        let a = Take(call);
        Ok(Some(match name {
            "Mesh" => mesh(new(&a)?),
            "cage" => {
                let (cols, along) = (a.each(7, "crease_cols")?, a.each(8, "crease_rings")?);
                let axes = match a.get(4, "cap_axes") {
                    None => [None; 2],
                    Some(v) => {
                        let v = v.items()?;
                        let axis = |i: usize| v.get(i).filter(|v| !v.is_none()).map(|v| v.point::<3>("cap_axes").map(DVec3::from)).transpose();
                        [axis(0)?, axis(1)?]
                    }
                };
                let o = CageOpts {
                    closed: a.flag(1, "closed", true)?, looped: a.flag(2, "loop", false)?, caps: a.flags(3, "caps", false)?, cap_axes: axes,
                    cap_bulge: a.pair(5, "cap_bulge", [0.0; 2])?, cap_rings: a.whole(6, "cap_rings", 2)?,
                    crease_cols: cols.as_ref().map(Many::per), crease_rings: along.as_ref().map(Many::per),
                    flip: a.get(9, "flip").map(Value::truthy).transpose()?, uv: a.flag(10, "uv", false)?, mat: a.mat(11)?,
                };
                mesh(cage(rings(a.need(0, "rings")?, "rings")?, o))
            }
            "ccw" => rows2(&slab::ccw(&a.flat(0, "P")?)),
            "densify" => rows2(&theatre::densify(&a.flat(0, "P")?, a.req(1, "step")?)),
            "subsurf" => {
                let m = held(mesh_of(a.need(0, "mesh")?, "mesh")?).clone();
                mesh(plain(mk_geo::subdiv::subsurf(&m, a.need(1, "levels")?.need_whole("levels")?.max(0) as usize))?)
            }
            // (F, xs, zs): the closed loops where a field on a lattice crosses 0
            "contours" => {
                let (f, xs, zs) = (Array::of(a.need(0, "F")?)?.to_floats(), a.need(1, "xs")?.numbers("xs")?, a.need(2, "zs")?.numbers("zs")?);
                if f.len() != xs.len() * zs.len() {
                    return Err(value_error(format!("F: {} numbers for {} rows of {}", f.len(), zs.len(), xs.len())));
                }
                Value::from(theatre::Grid { xs, zs, f }.contours().iter().map(|l| rows2(l)).collect::<Vec<_>>())
            }
            // (outline, holes, top, bottom, r, spacing, mat): a plate with holes, every rim rolled; top and bottom: how far
            // its faces stand along y, a number or a function of x and z in arrays
            "holed_slab" => {
                let holes = a.need(1, "holes")?.items()?.iter().map(|h| flat(h, "holes")).collect::<Res<Vec<_>>>()?;
                let bad = RefCell::new((vm, self, None));
                let side = |v: &Value, x: f64, z: f64| -> f64 {
                    if let Some(n) = v.number() {
                        return n;
                    }
                    let (vm, host, wrong) = &mut *bad.borrow_mut();
                    match vm.call(*host, v, &[x.into(), z.into()]).and_then(|v| v.need_number("top, bottom")) {
                        Ok(y) => y,
                        Err(e) => {
                            wrong.get_or_insert(e);
                            0.0
                        }
                    }
                };
                let (top, bottom) = (a.need(2, "top")?, a.need(3, "bottom")?);
                let m = holed_slab(&a.flat(0, "outline")?, &holes, |x, z| side(top, x, z), |x, z| side(bottom, x, z), a.req(4, "r")?, a.req(5, "spacing")?, a.mat(6)?);
                if let Some(e) = bad.into_inner().2 {
                    return Err(e);
                }
                mesh(m)
            }
            // (plate, seed): a plate of paper as a closed mesh: cut, filled, rolled, bowed, placed
            "plate_mesh" => {
                let Value::Record(p) = a.need(0, "p")? else { return Err(type_error("plate_mesh: a Plate is needed")) };
                mesh(plate_mesh(&plate(&p.get())?, a.need(1, "seed")?.need_whole("seed")? as u64))
            }
            "ellipse" => rows2(&ellipse(a.req(0, "a")?, a.req(1, "b")?, a.whole(2, "n", 24)?)),
            "extrude_profile" => {
                let flush = a.flags(8, "flush", true)?;
                let o = ExtrudeOpts {
                    r0: a.num(4, "r0", 0.0)?, r1: a.num(5, "r1", 0.0)?, k0: a.whole(6, "k0", 2)?, k1: a.whole(7, "k1", 2)?, flush,
                    caps: a.flags(9, "caps", true)?, mat: a.mat(10)?, taper: a.num(11, "taper", 0.012)?,
                };
                mesh(plain(extrude_profile(&a.flat(0, "bottom")?, &a.flat(1, "top")?, a.req(2, "x0")?, a.req(3, "x1")?, o))?)
            }
            "fill" => {
                let (p, t) = slab::fill(&a.flat(0, "ring")?, a.num(1, "spacing", 0.009)?, a.num(2, "margin", 0.7)?);
                Value::tuple(vec![rows2(&p), faces(&t)])
            }
            "fillet" => {
                let r = a.each(1, "radius")?.ok_or_else(|| type_error("radius is missing"))?;
                rows2(&fillet(&a.flat(0, "pts")?, r.per(), a.whole(2, "n", 4)?, a.flag(3, "closed", false)?))
            }
            "inset" => rows2(&slab::inset(&a.flat(0, "P")?, a.req(1, "d")?)),
            "lathe" => {
                let o = LatheOpts { seg: a.whole(1, "seg", 32)?, mat: a.mat(2)?, closed_ends: a.flag(3, "closed_ends", false)?, phase: a.num(4, "phase", 0.0)? };
                mesh(lathe(&a.flat(0, "profile")?, o))
            }
            "merge" => {
                let all = a.need(0, "meshes")?.items()?;
                let all = all.iter().map(|v| mesh_of(v, "merge").map(|m| held(m).clone())).collect::<Res<Vec<_>>>()?;
                mesh(merge(all))
            }
            "mitre_offsets" => rows2(&mitre_offsets(&a.flat(0, "P")?)),
            "offset_rings" => {
                let profile: Vec<(f64, f64)> = a.flat(1, "profile")?.iter().map(|p| (p.x, p.y)).collect();
                let r = offset_rings(&a.flat(0, "outline")?, &profile);
                Array::floats(r.p.iter().flat_map(|p| p.to_array()).collect(), &[r.count(), r.m, 3]).value()
            }
            "orient" => {
                // each triangle wound so it looks along `direction`
                let (v, mut t) = (a.path(0, "V")?, faces_of::<3>(Some(a.need(1, "T")?), "T")?);
                let to = a.point(2, "direction")?;
                for f in &mut t {
                    let [p, q, r] = f.map(|i| v.get(i as usize).copied());
                    let (Some(p), Some(q), Some(r)) = (p, q, r) else { return Err(error("IndexError", format!("a face names point {f:?} of {}", v.len()))) };
                    if (q - p).cross(r - p).dot(to) < 0.0 {
                        f.reverse();
                    }
                }
                faces(&t)
            }
            "pchip" => {
                let at = Array::of(a.need(2, "xq")?)?;
                let (x, y, q) = (a.need(0, "x")?.numbers("x")?, Array::of(a.need(1, "y")?)?, at.to_floats());
                let v = y.to_floats();
                // y in columns: each on its own
                let &[_, k] = y.shape() else { return Ok(Some(Array::floats(pchip(&x, &v, &q), at.shape()).value())) };
                let mut out = vec![0.0; q.len() * k];
                for c in 0..k {
                    let column: Vec<f64> = v.iter().skip(c).step_by(k).copied().collect();
                    pchip(&x, &column, &q).into_iter().enumerate().for_each(|(i, y)| out[i * k + c] = y);
                }
                Array::floats(out, &[q.len(), k]).value()
            }
            "place" => {
                let m = held(mesh_of(a.need(0, "mesh")?, "place")?).clone();
                mesh(place(m, a.point(1, "origin")?, a.point(2, "normal")?, a.point_or(3, "up", DVec3::Z)?))
            }
            "polygon_area" => polygon_area(&a.flat(0, "P")?).into(),
            "resample_loop" => {
                let (p, n) = (Array::of(a.need(0, "P")?)?, a.whole(1, "n", 0)?);
                if p.shape().get(1) == Some(&3) { rows3(&resample_loop(&a.path(0, "P")?, n)) } else { rows2(&resample_loop(&a.flat(0, "P")?, n)) }
            }
            "ribbon" => {
                let normal = a.need(2, "normal")?;
                let one = Array::of(normal)?.rank() == 1;
                let normal = if one { vec![DVec3::from(normal.point::<3>("normal")?)] } else { path(normal, "normal")? };
                let o = RibbonOpts { lift: a.num(3, "lift", 0.0)?, thick: a.num(4, "thick", 0.0)?, mat: a.mat(5)?, closed: a.flag(6, "closed", false)? };
                mesh(ribbon(&a.path(0, "path")?, a.req(1, "width")?, &normal, o))
            }
            "rot_matrix" => matrix(rot_matrix(a.num(0, "rx", 0.0)?, a.num(1, "ry", 0.0)?, a.num(2, "rz", 0.0)?)),
            "rotation_between" => matrix(rotation_between(a.point(0, "a")?, a.point(1, "b")?)),
            "rounded_box" => {
                let o = BoxOpts {
                    center: a.point_or(1, "center", DVec3::ZERO)?, r: a.num(2, "r", 0.01)?, k: a.whole(3, "k", 1)?, div: a.num(4, "div", 0.0)?,
                    mat: a.mat(5)?, faces: a.get(6, "faces").map_or(Ok("xXyYzZ"), |v| v.need_str("faces"))?,
                };
                mesh(rounded_box(a.point(0, "size")?, o))
            }
            "rounded_frame" => {
                let o = FrameOpts {
                    r_out: a.num(3, "r_out", 0.003)?, r_in: a.num(4, "r_in", 0.002)?, n: a.whole(5, "n", 3)?,
                    floor: a.get(6, "floor").map(|v| v.need_number("floor")).transpose()?, mat: a.mat(7)?, draft: a.num(8, "draft", 0.0)?,
                };
                mesh(rounded_frame(&a.flat(0, "outer")?, &a.flat(1, "inner")?, a.req(2, "height")?, o))
            }
            "rounded_panel" => {
                let o = PanelOpts {
                    r_edge: a.num(2, "r_edge", 0.003)?, n: a.whole(3, "n", 3)?, dome: a.num(4, "dome", 0.0)?, rings: a.whole(5, "rings", 2)?,
                    uv: a.flag(6, "uv", false)?, mat: a.mat(7)?, r_back: a.num(8, "r_back", 0.0)?,
                };
                mesh(rounded_panel(&a.flat(0, "outline")?, a.req(1, "thickness")?, o))
            }
            "rrect" => rows2(&rrect(a.req(0, "w")?, a.req(1, "h")?, a.req(2, "r")?, a.whole(3, "n", 3)?)),
            "skin" => {
                let r = rings(a.need(0, "sections")?, "sections")?;
                mesh(skin(r, a.flags(1, "caps", true)?, a.flag(2, "closed", true)?, a.mat(3)?, a.flag(4, "uv", false)?))
            }
            "slab" => {
                let r = SlabTake::of(&a)?;
                let (host, wrong) = (RefCell::new((self, vm)), RefCell::new(None));
                let o = slab::SlabOpts {
                    r: r.r, n: r.n, wall: r.wall, spacing: r.spacing, mat: r.mat, mat_wall: &r.walls, mat_back: r.back,
                };
                let m = slab::slab(&r.outline, Shape::face(&host, r.top, &wrong), Shape::face(&host, r.bottom, &wrong), o);
                match wrong.into_inner() {
                    Some(e) => return Err(e.into()),
                    None => mesh(m),
                }
            }
            "spline" => {
                let corners = a.get(1, "corners").map_or(Ok(Vec::new()), |v| v.numbers("corners"))?;
                let corners: Vec<usize> = corners.iter().map(|&c| c as usize).collect();
                rows2(&slab::spline(&a.flat(0, "points")?, &corners, a.num(2, "spacing", 0.004)?))
            }
            "stadium" => rows2(&stadium(a.req(0, "w")?, a.req(1, "h")?, a.whole(2, "n", 8)?)),
            "superellipse" => rows2(&superellipse(a.req(0, "w")?, a.req(1, "h")?, a.num(2, "p", 3.0)?, a.whole(3, "n", 48)?)),
            "sweep" => {
                let path = a.path(0, "path")?;
                let (each, both);
                let scale = match a.get(2, "scale") {
                    None => Scale::One(1.0),
                    Some(v) if v.number().is_some() => Scale::One(v.need_number("scale")?),
                    Some(v) if Array::of(v)?.rank() == 2 => {
                        both = flat(v, "scale")?;
                        Scale::Both(&both)
                    }
                    Some(v) => {
                        each = v.numbers("scale")?;
                        Scale::Each(&each)
                    }
                };
                let o = SweepOpts {
                    scale, up: a.point_or(3, "up", DVec3::Z)?, caps: a.flags(4, "caps", true)?, closed: a.flag(5, "closed", false)?, mat: a.mat(6)?,
                    uv: a.flag(7, "uv", false)?,
                };
                mesh(sweep(&path, &a.flat(1, "section")?, o))
            }
            "torus_path" => {
                let plane = match a.get(2, "plane").map_or(Ok("xy"), |v| v.need_str("plane"))? {
                    "xy" => Plane::Xy,
                    "yz" => Plane::Yz,
                    "xz" => Plane::Xz,
                    p => return Err(value_error(format!("plane is \"xy\", \"yz\" or \"xz\", not {p:?}"))),
                };
                rows3(&torus_path(a.req(0, "R")?, a.whole(1, "n", 48)?, plane, a.point_or(3, "center", DVec3::ZERO)?))
            }
            "tube" => {
                let r = a.each(1, "radius")?.ok_or_else(|| type_error("radius is missing"))?;
                let o = TubeOpts {
                    sides: a.whole(2, "sides", 12)?, caps: a.flags(3, "caps", true)?, closed: a.flag(4, "closed", false)?, mat: a.mat(5)?,
                    up: a.point_or(6, "up", DVec3::Z)?, aspect: a.num(7, "aspect", 1.0)?,
                };
                mesh(tube(&a.path(0, "path")?, r.per(), o))
            }
            _ => return self.poly_word(vm, name, call),
        }))
    }
}

/// What `slab` was given.
struct SlabTake<'a> {
    outline: Vec<DVec2>,
    top: &'a Value,
    bottom: &'a Value,
    r: f64,
    n: usize,
    wall: usize,
    spacing: f64,
    mat: u16,
    walls: Vec<u16>,
    back: Option<u16>,
}
impl<'a> SlabTake<'a> {
    fn of(a: &Take<'a>) -> Res<SlabTake<'a>> {
        let walls = match a.get(8, "mat_wall") {
            None => Vec::new(),
            Some(v) if v.number().is_some() => vec![role(v, "mat_wall")?],
            Some(v) => v.items()?.iter().map(|v| role(v, "mat_wall")).collect::<Res<_>>()?,
        };
        Ok(SlabTake {
            outline: a.flat(0, "outline")?, top: a.need(1, "top")?, bottom: a.need(2, "bottom")?, r: a.num(3, "r", 0.004)?,
            n: a.whole(4, "n", 4)?, wall: a.whole(5, "wall", 1)?, spacing: a.num(6, "spacing", 0.009)?, mat: a.mat(7)?, walls,
            back: a.get(9, "mat_back").map(|v| role(v, "mat_back")).transpose()?,
        })
    }
}

// ------------------------------------------------------------------------------------------------ what a mesh answers to
pub(super) fn mesh_attr(m: &Held, name: &str) -> Option<Value> {
    let m = held(m);
    let numbers = |r: &[u16]| Array::ints(r.iter().map(|&i| i.into()).collect(), &[r.len()]).value();
    Some(match name {
        "V" => rows3(&m.v),
        "Q" => faces(&m.q),
        "T" => faces(&m.t),
        "Qm" => numbers(&m.qm),
        "Tm" => numbers(&m.tm),
        "UV" => m.uv.as_deref().map_or(Value::None, rows2),
        // its creases: vertex pairs, and how sharp each is
        "Ce" => Array::ints(m.creases.iter().flat_map(|c| c.0.map(i64::from)).collect(), &[m.creases.len(), 2]).value(),
        "Cw" => Array::floats(m.creases.iter().map(|c| c.1).collect(), &[m.creases.len()]).value(),
        "nfaces" => (m.nfaces() as i64).into(),
        "empty" => m.is_empty().into(),
        _ => return None,
    })
}

pub(super) fn mesh_set(m: &Held, name: &str, v: &Value) -> Res<bool> {
    let mut m = held(m);
    match name {
        "V" => {
            let p = path(v, "V")?;
            if p.len() != m.v.len() && !m.is_empty() {
                return Err(value_error(format!("V: {} points where the faces know {}", p.len(), m.v.len())));
            }
            m.v = p;
        }
        "Qm" => m.qm = roles_of(v, m.q.len(), "Qm")?,
        "Tm" => m.tm = roles_of(v, m.t.len(), "Tm")?,
        "UV" => m.uv = if v.is_none() { None } else { Some(uvs(v, m.v.len())?) },
        "Q" | "T" => {
            let mut new = m.clone();
            if name == "Q" {
                new.q = faces_of(Some(v), "Q")?;
                new.qm.resize(new.q.len(), 0);
            } else {
                new.t = faces_of(Some(v), "T")?;
                new.tm.resize(new.t.len(), 0);
            }
            *m = whole(new)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// `of`: the mesh's own handle, given back by what changes it.
pub(super) fn mesh_method(host: &mut Shape, vm: &mut Vm, of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
    let Some(m) = of.of::<Held>() else { return Ok(None) };
    let a = Take(call);
    let now = || held(m).clone();
    let itself = || Value::from(Handle::new(of.kind, of.id, of.data.clone()));
    Ok(Some(match name {
        "copy" => mesh(now()),
        "moved" => mesh(now().moved(a.point(0, "t")?)),
        "rot" => {
            let (x, y, z) = (a.num(0, "rx", 0.0)?, a.num(1, "ry", 0.0)?, a.num(2, "rz", 0.0)?);
            mesh(now().rot_about(x, y, z, a.point_or(3, "about", DVec3::ZERO)?))
        }
        "apply" => {
            let r = a.get(0, "R").map_or(Ok(DMat3::IDENTITY), |v| match v.number() {
                Some(k) => Ok(DMat3::from_diagonal(DVec3::splat(k))),
                None => matrix_of(v, "R"),
            })?;
            mesh(now().apply(r, a.point_or(1, "t", DVec3::ZERO)?))
        }
        "flip" => mesh(now().flip()),
        "mirrored_x" => mesh(now().mirrored_x()),
        "mirrored_y" => mesh(now().mirrored_y()),
        "weld" => mesh(now().weld(a.num(0, "tol", 1e-7)?)),
        "volume" => held(m).volume().into(),
        "nfaces" => (held(m).nfaces() as i64).into(),
        "bbox" => {
            let (lo, hi) = held(m).bbox();
            Value::tuple(vec![rows3(&[lo]).row0(), rows3(&[hi]).row0()])
        }
        "size" => Array::floats(held(m).size().to_array().to_vec(), &[3]).value(),
        "face_centres" => {
            let (q, t) = held(m).face_centres();
            Value::tuple(vec![rows3(&q), rows3(&t)])
        }
        "face_vectors" => {
            let (q, t) = held(m).face_vectors();
            Value::tuple(vec![rows3(&q), rows3(&t)])
        }
        "crease" => {
            let pairs = faces_of::<2>(Some(a.need(0, "pairs")?), "pairs")?;
            of.changes();
            match a.each(1, "w")? {
                Some(Many::Each(w)) if w.len() == pairs.len() => held(m).crease_each(pairs.into_iter().zip(w)),
                Some(Many::Each(w)) => return Err(value_error(format!("w: {} weights for {} edges", w.len(), pairs.len()))),
                Some(Many::One(w)) => held(m).crease(pairs, w),
                None => held(m).crease(pairs, 1.0),
            };
            itself()
        }
        "assign" => {
            // f(centres, unit normals) of all quads, then of all triangles, as the Python calls it
            let (number, f, now) = (role(a.need(0, "mat")?, "mat")?, a.need(1, "fn")?, now());
            let (nq, nt) = now.face_vectors();
            let unit = |n: Vec<DVec3>| rows3(&n.iter().map(|n| if n.length() > mk_geo::EPS { *n / n.length() } else { *n }).collect::<Vec<_>>());
            let mid = |f: &[u32]| f.iter().map(|&i| now.v[i as usize]).sum::<DVec3>() / f.len() as f64;
            let sides = [
                (now.q.iter().map(|f| mid(f)).collect::<Vec<_>>(), nq, true),
                (now.t.iter().map(|f| mid(f)).collect(), nt, false),
            ];
            of.changes();
            for (centres, normals, quads) in sides {
                if centres.is_empty() {
                    continue;
                }
                let on = Array::of(&vm.call(host, f, &[rows3(&centres), unit(normals)])?)?.to_bools();
                let mut m = held(m);
                let all = if quads { &mut m.qm } else { &mut m.tm };
                if on.len() != all.len() {
                    return Err(value_error(format!("assign: {} answers for {} faces", on.len(), all.len())));
                }
                all.iter_mut().zip(on).filter(|p| p.1).for_each(|p| *p.0 = number);
            }
            itself()
        }
        "area" => {
            let (q, t) = held(m).face_vectors();
            q.iter().chain(&t).map(|n| n.length()).sum::<f64>().into()
        }
        "empty" => held(m).is_empty().into(),
        "crease_where" => {
            // f(a, b) of all edges at once, as the Python calls it
            let (f, w, m0) = (a.need(0, "f")?, a.num(1, "w", 1.0)?, now());
            let e = m0.edges();
            let end = |k: usize| rows3(&e.iter().map(|e| m0.v[e[k] as usize]).collect::<Vec<_>>());
            let on = Array::of(&vm.call(host, f, &[end(0), end(1)])?)?.to_bools();
            of.changes();
            held(m).crease(e.iter().zip(on).filter(|p| p.1).map(|p| *p.0), w);
            itself()
        }
        _ => return Ok(None),
    }))
}

trait Row0 {
    fn row0(self) -> Value;
}
impl Row0 for Value {
    /// The first row of an array.
    fn row0(self) -> Value {
        if let Value::Array(a) = &self { a.row(0) } else { self }
    }
}
