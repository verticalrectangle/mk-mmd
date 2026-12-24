//! The fillet where one form meets another: a ring that leaves both surfaces along them. It is a form of its own that covers the
//! seam; neither surface is touched, so nothing about it can fail but the room it needs.

use super::{Form, mm};
use anyhow::{Result, bail, ensure};
use glam::DVec3;
pub use mk_geo::boolean::{Seam, seams};
use mk_geo::{CageOpts, Poly, Rings, Solid, cage};
use std::f64::consts::{FRAC_PI_2, PI};

/// Pieces of the arc across a fillet.
const PIECES: usize = 8;

/// The fillet of that radius where `a` meets `b`, in the own frame of `a`.
pub fn collar(a: &Form, b: &Form, radius: f64) -> Result<Form> {
    ensure!(radius > 0.0, "blend: the radius must be more than 0");
    let own = &a.whole().poly;
    let to = b.place.within(&a.place.inverse());
    let mut other = b.whole().poly.clone();
    other.v.iter_mut().for_each(|v| *v = to.point(*v));
    let lines = seams(own, &other);
    if lines.is_empty() {
        bail!("blend: {} does not meet {}: they are {} apart", a.label(), b.label(), mm(super::gap(a, b)?));
    }
    let (sa, sb) = (&a.whole().solid, Solid::from_poly(&other));
    let mut parts = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        ensure!(line.closed, "blend: the line where {} meets {} is open: is one of them no solid?", a.label(), b.label());
        let Some(ring) = fillet(line, sa, &sb, radius) else {
            // the widest that does go
            let (mut low, mut high) = (0.0, radius);
            for _ in 0..12 {
                let mid = (low + high) / 2.0;
                if fillet(line, sa, &sb, mid).is_some() { low = mid } else { high = mid }
            }
            bail!("blend: {} is wider than there is room where {} meets {}: at most {}", mm(radius), a.label(), b.label(), mm(low));
        };
        let mat = own.mat.first().copied().unwrap_or(0);
        parts.push(Form::new(ring.with_mat(mat)).named(format!("blend{i}")));
    }
    Ok(Form::group(parts).named("blend"))
}

/// Points evenly spaced along a closed line, with the normals there eased over a radius.
fn even(line: &Seam, step: f64, ease: f64) -> Vec<(DVec3, DVec3, DVec3)> {
    let n = line.points.len();
    let mut s = vec![0.0];
    for i in 0..n {
        s.push(s[i] + line.points[i].distance(line.points[(i + 1) % n]));
    }
    let total = s[n];
    let count = ((total / step).ceil() as usize).clamp(16, 400);
    let at = |d: f64| {
        let d = d.rem_euclid(total);
        let i = (s.partition_point(|x| *x <= d) - 1).min(n - 1);
        (i, (d - s[i]) / (s[i + 1] - s[i]).max(1e-300))
    };
    (0..count)
        .map(|k| {
            let d = total * k as f64 / count as f64;
            let (i, t) = at(d);
            let (mut na, mut nb) = (DVec3::ZERO, DVec3::ZERO);
            for j in -4..=4 {
                let (i, _) = at(d + ease * j as f64 / 4.0);
                let w = 5.0 - f64::from(j as i32).abs();
                na += line.a[i] * w;
                nb += line.b[i] * w;
            }
            (line.points[i].lerp(line.points[(i + 1) % n], t), na.normalize_or(line.a[i]), nb.normalize_or(line.b[i]))
        })
        .collect()
}

/// The ring along one seam; None where the surfaces leave no room for it.
fn fillet(line: &Seam, a: &Solid, b: &Solid, radius: f64) -> Option<Poly> {
    let stations = even(line, radius / 2.0, radius / 2.0);
    let n = stations.len();
    let mut rings = Rings { p: Vec::with_capacity(n * (PIECES + 2)), m: 0 };
    let mut feet: Vec<[DVec3; 2]> = Vec::with_capacity(n);
    for &(m, na, nb) in &stations {
        // the free angle between the two, and how far along each the arc begins
        let free = PI - na.dot(nb).clamp(-1.0, 1.0).acos();
        let w = (radius / (free / 2.0).tan()).min(3.0 * radius);
        let along = |n: DVec3, other: DVec3| (other - n * n.dot(other)).normalize_or_zero();
        let foot = |s: &Solid, d: DVec3| {
            let p = m + d * w;
            let near = s.nearest(p)?;
            // a surface that ends or bends away before the fillet does
            (near.point.distance(p) < 0.5 * w && near.point.distance(m) > 0.5 * w).then_some((near.point, near.normal))
        };
        let ((pa, ka), (pb, kb)) = (foot(a, along(na, nb))?, foot(b, along(nb, na))?);
        feet.push([pa, pb]);
        // the rims a hair under the surfaces
        let (pa, pb) = (pa - ka * 1e-5, pb - kb * 1e-5);
        let c = pa + pb - m;
        let arc = (0..=PIECES).map(|i| {
            let (s, t) = (FRAC_PI_2 * i as f64 / PIECES as f64).sin_cos();
            c + (pa - c) * t + (pb - c) * s
        });
        let hidden = m - (na + nb).normalize_or(na) * w * 0.4;
        rings.push(arc.chain([hidden]));
    }
    // where the feet run back the ring folds over itself
    for k in 0..n {
        let next = (k + 1) % n;
        let way = stations[next].0 - stations[k].0;
        if (0..2).any(|i| (feet[next][i] - feet[k][i]).dot(way) < -1e-3 * way.length_squared()) {
            return None;
        }
    }
    let m = cage(rings, CageOpts { looped: true, ..Default::default() });
    let mut p = Poly::from_mesh(&m);
    let width = PIECES as u32 + 2;
    for k in 0..n as u32 {
        let next = (k + 1) % n as u32;
        for j in [0, PIECES as u32] {
            p.sharp.insert(mk_geo::poly::edge_key(k * width + j, next * width + j));
        }
    }
    Some(p)
}
