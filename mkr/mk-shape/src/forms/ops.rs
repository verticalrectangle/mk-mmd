//! What is made of forms.

use super::{Form, Place, mm};
use anyhow::{Result, bail, ensure};
use glam::{DMat3, DQuat, DVec3};
use mk_base::rng::Rng;
use mk_geo::{Poly, Solid};
use mk_geo::bevel::{BevelOpts, bevel, hard_edges, widest};
use mk_geo::boolean::{Op, combine};
use mk_geo::subdiv::{split_long, subsurf_poly};
use std::collections::HashMap;
use std::sync::Arc;

/// `b` in the frame of `a`.
fn into_frame(a: &Form, b: &Form) -> Poly {
    let to = b.place.within(&a.place.inverse());
    let mut p = b.whole().poly.clone();
    p.v.iter_mut().for_each(|v| *v = to.point(*v));
    p
}

/// The mesh as one form that keeps the first one's name, place and anchors.
fn made(first: &Form, mesh: Poly) -> Form {
    Form { name: first.name.clone(), place: first.place, spots: first.spots.clone(), mesh: Arc::new(mesh), ..Default::default() }
}

/// Every mesh of a form (its own and its parts') in the frame of `a`, with the name of what it belongs to.
fn pieces<'f>(a: &Form, f: &'f Form) -> Vec<(&'f str, Poly)> {
    fn walk<'f>(f: &'f Form, at: Place, out: &mut Vec<(&'f str, Poly)>) {
        if !f.mesh.faces.is_empty() {
            let mut p = (*f.mesh).clone();
            p.v.iter_mut().for_each(|v| *v = at.point(*v));
            out.push((f.label(), p));
        }
        f.parts.iter().for_each(|p| walk(p, p.place.within(&at), out));
    }
    let mut out = Vec::with_capacity(1 + f.parts.len());
    walk(f, f.place.within(&a.place.inverse()), &mut out);
    out
}

/// Pieces that may run through each other as one mesh without inner walls. What is no closed solid only lies beside the rest.
fn fused(pieces: Vec<(&str, Poly)>) -> Result<Poly> {
    let mut pieces = pieces.into_iter();
    let Some((mut name, mut out)) = pieces.next() else { return Ok(Poly::default()) };
    let mut boxes: Vec<_> = out.bounds().into_iter().collect();
    let mut closed = out.is_closed();
    for (next, p) in pieces {
        let Some((lo, hi)) = p.bounds() else { continue };
        let apart = boxes.iter().all(|(a, b)| lo.cmpgt(*b).any() || hi.cmplt(*a).any());
        let solid = p.is_closed();
        if apart || !solid || !closed {
            out.append(&p);
            closed &= solid;
        } else {
            out = combine(&out, &p, Op::Union, None).map_err(|e| anyhow::anyhow!("union of {name} and {next}: {e}"))?;
        }
        boxes.push((lo, hi));
        name = next;
    }
    Ok(out)
}

/// All of them as one solid without inner walls.
pub fn union(forms: &[Form]) -> Result<Form> {
    let Some(first) = forms.first() else { bail!("a union needs at least one form") };
    Ok(made(first, fused(forms.iter().flat_map(|f| pieces(first, f)).collect())?))
}

/// The round surface a solid's flat triangles stand for: smooth over what bends by less than 35 degrees.
struct Rounded<'a> {
    solid: &'a Solid,
    /// The normals of each triangle at its corners.
    normals: Vec<[DVec3; 3]>,
    /// The triangle across the edge opposite each corner.
    beside: Vec<[u32; 3]>,
}

impl<'a> Rounded<'a> {
    fn new(solid: &'a Solid) -> Rounded<'a> {
        let (v, tris) = (&solid.v, &solid.tris);
        let mut flat = Vec::with_capacity(tris.len());
        // each triangle counts by its angle at the corner: how a flat face was split does not matter then
        let mut at: Vec<Vec<DVec3>> = vec![Vec::new(); v.len()];
        let mut across = HashMap::with_capacity(tris.len() * 3);
        for (i, t) in tris.iter().enumerate() {
            let [a, b, c] = t.map(|i| v[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            flat.push(n);
            for k in 0..3 {
                let [o, x, y] = [k, (k + 1) % 3, (k + 2) % 3].map(|j| t[j]);
                let [p, q, r] = [o, x, y].map(|j| v[j as usize]);
                at[o as usize].push(n * (q - p).angle_between(r - p));
                across.insert((x, y), i as u32);
            }
        }
        let limit = 35f64.to_radians().cos();
        let normals = tris.iter().zip(&flat).map(|(t, &own)| {
            t.map(|v| at[v as usize].iter().filter(|n| n.dot(own) >= limit * n.length()).sum::<DVec3>().normalize_or(own))
        });
        let beside = tris.iter().enumerate().map(|(i, t)| {
            [0, 1, 2].map(|k| across.get(&(t[(k + 2) % 3], t[(k + 1) % 3])).copied().unwrap_or(i as u32))
        });
        Rounded { solid, normals: normals.collect(), beside: beside.collect() }
    }

    /// How far the round surface stands off triangle `t` at its point `q`, and the corner whose edge across `q` lies on.
    fn bulge(&self, t: u32, q: DVec3) -> (DVec3, Option<usize>) {
        let corners = self.solid.tris[t as usize].map(|i| self.solid.v[i as usize]);
        let [a, b, c] = corners;
        let whole = (b - a).cross(c - a);
        let share = |x: DVec3, y: DVec3| (x - q).cross(y - q).dot(whole) / whole.length_squared().max(1e-300);
        let shares = [share(b, c), share(c, a), share(a, b)];
        let normals = &self.normals[t as usize];
        let off = (0..3).map(|k| normals[k] * (shares[k] * (corners[k] - q).dot(normals[k]) / 2.0)).sum();
        (off, (0..3).find(|&k| shares[k] < 1e-9))
    }

    fn distance(&self, p: DVec3) -> f64 {
        let Some(n) = self.solid.nearest(p) else { return f64::INFINITY };
        let (mut off, edge) = self.bulge(n.face, n.point);
        // on an edge the side that bulges more counts, whichever was found: a cap's rim is as round as the wall below it
        if let Some(k) = edge {
            let other = self.bulge(self.beside[n.face as usize][k], n.point).0;
            if other.length_squared() > off.length_squared() {
                off = other;
            }
        }
        n.d - off.dot(((p - n.point) * n.d.signum()).try_normalize().unwrap_or(n.normal))
    }
}

/// All of them as one solid that flows from one into the next: where two are nearer than `by` to each other they melt together.
/// cell: how fine (None: a third of `by`, no finer than a 160th of the whole).
pub fn melt(forms: &[Form], by: f64, cell: Option<f64>) -> Result<Form> {
    let Some(first) = forms.first() else { bail!("melt needs at least one form") };
    ensure!(by > 0.0, "melt: the width must be more than 0");
    let polys: Vec<Poly> = forms.iter().map(|f| into_frame(first, f)).collect();
    for (p, f) in polys.iter().zip(forms) {
        ensure!(p.is_closed(), "melt: {} is no closed solid", f.label());
    }
    let solids: Vec<Solid> = polys.iter().map(Solid::from_poly).collect();
    let (lo, hi) = solids.iter().map(Solid::bounds).fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), (c, d)| (a.min(c), b.max(d)));
    let cell = cell.unwrap_or((by / 3.0).max((hi - lo).max_element() / 160.0));
    let rounded: Vec<_> = solids.iter().map(Rounded::new).collect();
    let f = |p: DVec3| rounded.iter().map(|s| s.distance(p)).reduce(|a, b| mk_geo::field::melt(a, b, by)).unwrap_or(1.0);
    let mut out = mk_geo::field::contour(&f, lo - by - cell, hi + by + cell, cell, Some(1.3))?;
    let faces: Vec<Vec<u32>> = polys.iter().map(|p| p.triangles().1).collect();
    for i in 0..out.faces.len() {
        let at = out.centre(i);
        let near = solids.iter().enumerate().filter_map(|(k, s)| s.nearest(at).map(|n| (k, n)));
        if let Some((k, n)) = near.min_by(|a, b| a.1.d.abs().total_cmp(&b.1.d.abs())) {
            out.mat[i] = polys[k].mat[faces[k][n.face as usize] as usize];
        }
    }
    Ok(made(first, out))
}

/// `a` without what lies in the others. mat: the material of the faces the cut leaves (None: the cutters' own).
pub fn cut(a: &Form, cutters: &[Form], mat: Option<u16>) -> Result<Form> {
    let mut out = fused(pieces(a, a))?;
    for c in cutters {
        for (name, p) in pieces(a, c) {
            out = combine(&out, &p, Op::Cut, mat).map_err(|e| anyhow::anyhow!("cut of {name} from {}: {e}", a.label()))?;
            if out.faces.is_empty() {
                bail!("cut: {name} takes away all of {}", a.label());
            }
        }
    }
    Ok(made(a, out))
}

/// What lies in both.
pub fn intersect(a: &Form, b: &Form) -> Result<Form> {
    let out = combine(&fused(pieces(a, a))?, &fused(pieces(a, b))?, Op::Intersect, None)
        .map_err(|e| anyhow::anyhow!("intersect of {} and {}: {e}", a.label(), b.label()))?;
    if out.faces.is_empty() {
        let g = super::gap(a, b)?;
        bail!("intersect: {} and {} share nothing, they are {} apart", a.label(), b.label(), mm(g));
    }
    Ok(made(a, out))
}

/// Its own mesh and every part's changed by `f`; names and places stay.
fn each(form: &Form, f: &mut dyn FnMut(&Poly) -> Result<Poly>) -> Result<Form> {
    let mesh = if form.mesh.faces.is_empty() { form.mesh.clone() } else { Arc::new(f(&form.mesh)?) };
    let parts = form.parts.iter().map(|p| each(p, f)).collect::<Result<_>>()?;
    Ok(Form {
        name: form.name.clone(), place: form.place, mesh, parts, spots: form.spots.clone(), joints: form.joints.clone(),
        ..Default::default()
    })
}

/// Every edge sharper than `angle` degrees rounded with that radius (segments pieces a quarter).
pub fn round(form: &Form, radius: f64, angle: f64, segments: usize) -> Result<Form> {
    ensure!(radius > 0.0, "round: the radius must be more than 0");
    let label = form.label();
    each(form, &mut |p| {
        let edges = hard_edges(p, angle.to_radians());
        let most = widest(p, &edges);
        // what reads the same is the same: the last digits of a wall are not the file's to know
        let radius = if mm(radius) == mm(most) { radius.min(most) } else { radius };
        ensure!(radius <= most, "round: {} is too much for {label}: at most {}", mm(radius), mm(most));
        Ok(bevel(p, &edges, BevelOpts::new(radius, segments.max(1))).0)
    })
}

/// Subdivided smooth, `levels` times; the creases of its meshes stay sharp.
pub fn subdivide(form: &Form, levels: usize) -> Result<Form> {
    ensure!(levels <= 5, "subdivide: {levels} levels make {} faces of one, at most 5", 4u64.pow(levels.min(20) as u32));
    each(form, &mut |p| subsurf_poly(p, levels))
}

/// Its surface moved outward by `d` (inward when negative), edges kept sharp.
pub fn offset(form: &Form, d: f64) -> Result<Form> {
    let label = form.label();
    each(form, &mut |p| {
        let q = moved_out(p, d);
        // a surface that has passed through itself has faces that look the other way
        let turned = (0..p.faces.len()).filter(|&i| p.normal(i).dot(q.normal(i)) < 0.0).count();
        ensure!(turned == 0, "offset: {} is more than {label} can give: {turned} of its faces turn inside out", mm(d.abs()));
        Ok(q)
    })
}

/// Each vertex moved so that its faces all move by `d` along their normals.
fn moved_out(p: &Poly, d: f64) -> Poly {
    // least squares over the planes round a vertex, held to the mean normal where they leave it free
    let mut sums = vec![(DMat3::ZERO, DVec3::ZERO, DVec3::ZERO); p.v.len()];
    for (i, f) in p.faces.iter().enumerate() {
        let n = p.normal(i);
        let m = DMat3::from_cols(n * n.x, n * n.y, n * n.z);
        for &k in f {
            let s = &mut sums[k as usize];
            *s = (s.0 + m, s.1 + n, s.2 + n);
        }
    }
    let mut q = p.clone();
    for (v, (m, b, n)) in q.v.iter_mut().zip(sums) {
        let n = n.normalize_or_zero();
        let hold = 1e-6 * (m.x_axis.x + m.y_axis.y + m.z_axis.z).max(1e-300);
        let free = DMat3::from_diagonal(DVec3::splat(hold));
        let step = (m + free).inverse() * (b + n * hold);
        *v += step.clamp_length_max(4.0) * d;
    }
    q
}

/// A solid made hollow: `wall` thick. open: the side that is left out ((0, 0, 1): open at the top).
pub fn shell(form: &Form, wall: f64, open: Option<DVec3>) -> Result<Form> {
    ensure!(wall > 0.0, "shell: the wall must be more than 0");
    let whole = made(form, form.whole().poly.clone());
    let mut inner = offset(&whole, -wall)?;
    if let Some(dir) = open {
        let d = form.place.inverse().dir(dir.normalize_or(DVec3::Z));
        let m = Arc::make_mut(&mut inner.mesh);
        let far = m.v.iter().map(|p| p.dot(d)).fold(f64::NEG_INFINITY, f64::max);
        m.v.iter_mut().filter(|p| far - p.dot(d) < wall * 0.5).for_each(|p| *p += d * wall * 3.0);
    }
    cut(&whole, &[inner], None)
}

/// Its mirror image across the plane x = 0 (axis 0), y = 0 or z = 0 of its parent.
pub fn mirror(form: &Form, axis: usize) -> Form {
    let mut s = DVec3::ONE;
    s[axis.min(2)] = -1.0;
    // the frame is mirrored too: a turn seen in a mirror runs the other way
    let q = form.place.turn;
    let turn = DQuat::from_xyzw(q.x * s.x, q.y * s.y, q.z * s.z, -q.w).normalize();
    let mut mesh = (*form.mesh).clone();
    mesh.v.iter_mut().for_each(|v| *v *= s);
    mesh.reverse_faces();
    let flip = |a: &super::Anchor| super::Anchor { at: a.at * s, out: a.out * s, up: a.up * s, size: a.size };
    let mut spots = form.spots.clone();
    spots.ends.iter_mut().for_each(|a| *a = flip(a));
    spots.middle = spots.middle.as_ref().map(flip);
    spots.out = spots.out.map(|o| o * s);
    Form {
        name: form.name.clone(), place: Place { turn, at: form.place.at * s }, mesh: Arc::new(mesh), spots,
        parts: form.parts.iter().map(|p| mirror(p, axis)).collect(), joints: form.joints.clone(), ..Default::default()
    }
}

/// n of it, each `step` on from the last.
pub fn array(form: &Form, n: usize, step: DVec3) -> Form {
    let one = |i: usize| form.clone().moved(step * i as f64).named(format!("{}{i}", form.name));
    Form::group((0..n).map(one).collect()).named(form.name.clone())
}

/// n of it round an upright axis through `about`, spread over `angle` degrees (360: a full turn, else from end to end).
pub fn around(form: &Form, n: usize, about: DVec3, angle: f64) -> Form {
    let steps = if (angle.abs() - 360.0).abs() < 1e-9 { n } else { n.saturating_sub(1).max(1) } as f64;
    let one = |i: usize| {
        form.clone()
            .turned(DQuat::from_rotation_z((angle * i as f64 / steps).to_radians()), about)
            .named(format!("{}{i}", form.name))
    };
    Form::group((0..n).map(one).collect()).named(form.name.clone())
}

/// n copies of forms (in turn) strewn over a surface, standing on it, no two nearer than `spacing`. seed: the draw. pick: where
/// they may stand (point, normal).
pub fn scatter(
    forms: &[Form], on: &Form, n: usize, spacing: f64, seed: u64, pick: &mut dyn FnMut(DVec3, DVec3) -> bool,
) -> Result<Form> {
    ensure!(!forms.is_empty(), "scatter: nothing to strew");
    let w = on.whole();
    let areas: Vec<f64> = w.solid.tris.iter().map(|t| {
        let [a, b, c] = t.map(|i| w.solid.v[i as usize]);
        (b - a).cross(c - a).length() / 2.0
    }).collect();
    let mut upto = Vec::with_capacity(areas.len());
    let mut sum = 0.0;
    areas.iter().for_each(|a| {
        sum += a;
        upto.push(sum);
    });
    ensure!(sum > 0.0, "scatter: {} has no surface", on.label());
    let mut rng = Rng::new(seed);
    let mut stand: Vec<DVec3> = Vec::with_capacity(n);
    let mut parts = Vec::with_capacity(n);
    for _ in 0..n * 60 {
        if stand.len() == n {
            break;
        }
        let t = upto.partition_point(|x| *x < rng.random() * sum).min(areas.len() - 1);
        let (mut u, mut v) = (rng.random(), rng.random());
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let [a, b, c] = w.solid.tris[t].map(|i| on.place.point(w.solid.v[i as usize]));
        let p = a + (b - a) * u + (c - a) * v;
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let turn = rng.random() * std::f64::consts::TAU;
        if !pick(p, normal) || stand.iter().any(|q| q.distance_squared(p) < spacing * spacing) {
            continue;
        }
        let f = &forms[stand.len() % forms.len()];
        let foot = f.bottom()?.at;
        let q = DQuat::from_rotation_arc(DVec3::Z, normal) * DQuat::from_rotation_z(turn);
        parts.push(f.clone().moved(-foot).turned(q, DVec3::ZERO).moved(p).named(format!("{}{}", f.name, stand.len())));
        stand.push(p);
    }
    if stand.len() < n {
        bail!("scatter: only {} of {n} find room on {} at {} apart", stand.len(), on.label(), mm(spacing));
    }
    Ok(Form::group(parts))
}

/// Every point moved by `f` (where the form stands). finest: edges longer than this are split first (None: a fortieth of its
/// size), so that long faces can bend.
pub fn warp(form: &Form, finest: Option<f64>, f: &mut dyn FnMut(DVec3) -> DVec3) -> Result<Form> {
    let edge = finest.unwrap_or(form.size()?.max_element() / 40.0);
    ensure!(edge > 0.0, "warp: the finest edge must be more than 0");
    warp_in(form, &Place::default(), edge, None, f)
}

/// Warped so that level lines stay straight (bent, twisted): only how far an edge rises needs splitting.
fn warp_upright(form: &Form, f: &mut dyn FnMut(DVec3) -> DVec3) -> Result<Form> {
    warp_in(form, &Place::default(), form.size()?.z.max(1e-300) / PIECES, Some(DVec3::Z), f)
}

/// along: see [`split_long`], in the outer frame.
fn warp_in(form: &Form, outer: &Place, edge: f64, along: Option<DVec3>, f: &mut dyn FnMut(DVec3) -> DVec3) -> Result<Form> {
    // the warped form stands without a turn of its own: its vertices are where they come to lie
    let here = form.place.within(outer);
    let mut mesh = if edge.is_finite() { split_long(&form.mesh, edge, along.map(|d| here.inverse().dir(d)))? } else { (*form.mesh).clone() };
    mesh.v.iter_mut().for_each(|v| *v = f(here.point(*v)));
    if let Some(i) = mesh.v.iter().position(|v| !v.is_finite()) {
        bail!("warp: {} has no place for a point (vertex {i})", form.label());
    }
    let mut spots = form.spots.clone();
    for a in spots.ends.iter_mut().chain(&mut spots.middle) {
        let (at, step) = (here.point(a.at), 1e-5);
        let (p, q) = (f(at), f(at + here.dir(a.out) * step));
        *a = super::Anchor { size: a.size, ..super::Anchor::new(p, q - p) };
    }
    spots.out = spots.middle.map(|m| m.out).filter(|_| form.spots.out.is_some());
    let parts = form.parts.iter().map(|p| warp_in(p, &here, edge, along, f)).collect::<Result<_>>()?;
    Ok(Form { name: form.name.clone(), mesh: Arc::new(mesh), parts, spots, joints: form.joints.clone(), ..Default::default() })
}

/// A form bent or twisted has its edges cut to rise at most its height over this, whatever the angle: one that sways keeps its points.
const PIECES: f64 = 48.0;

/// Bent by `angle` degrees over its height: its foot stays, its top leans towards `to` (a direction in x, y).
pub fn bend(form: &Form, angle: f64, to: DVec3) -> Result<Form> {
    let (lo, hi) = form.bounds()?;
    let (tall, foot) = (hi.z - lo.z, DVec3::new((lo.x + hi.x) / 2.0, (lo.y + hi.y) / 2.0, lo.z));
    let d = DVec3::new(to.x, to.y, 0.0).normalize_or(DVec3::X);
    let total = angle.to_radians();
    if tall <= 0.0 {
        return Ok(form.clone());
    }
    // no bend is a very small one: the points stay the same ones while an angle passes through 0
    let r = tall / if total.abs() < 1e-9 { 1e-9 } else { total };
    let total = tall / r;
    let reach = form.poly().v.iter().map(|p| (*p - foot).dot(d)).fold(0.0, f64::max);
    ensure!(reach < r.abs(), "bend: {angle} degrees is too much: {} is {} wide there, at most {:.1} degrees", form.label(), mm(reach), (tall / reach).to_degrees());
    warp_upright(form, &mut |p| {
        let q = p - foot;
        let (x, a) = (q.dot(d), total * q.z / tall);
        let side = q - d * x - DVec3::Z * q.z;
        foot + side + d * (r - (r - x) * a.cos()) + DVec3::Z * ((r - x) * a.sin())
    })
}

/// Twisted by `angle` degrees over its height about its own upright axis: the foot stays.
pub fn twist(form: &Form, angle: f64) -> Result<Form> {
    let (lo, hi) = form.bounds()?;
    let mid = (lo + hi) / 2.0;
    let tall = (hi.z - lo.z).max(1e-300);
    warp_upright(form, &mut |p| {
        let (s, c) = (angle.to_radians() * (p.z - lo.z) / tall).sin_cos();
        let (x, y) = (p.x - mid.x, p.y - mid.y);
        DVec3::new(mid.x + c * x - s * y, mid.y + s * x + c * y, p.z)
    })
}

/// Scaled about a point of its parent. Rigid parts stay whole; a mirroring scale is an error (see [`mirror`]).
pub fn scale(form: &Form, by: DVec3, about: DVec3) -> Result<Form> {
    ensure!(by.min_element() > 0.0, "scale: every factor must be more than 0, not {by}");
    warp(form, Some(f64::INFINITY), &mut |p| about + (p - about) * by)
}
