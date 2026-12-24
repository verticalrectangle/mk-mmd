//! What is in front of what: a picture of distances and of which form is seen in every pixel.
use glam::{DVec3, Vec3};
use rayon::prelude::*;

use super::{Look, View};

/// Rows top first, a number a pixel.
#[derive(Clone, Debug)]
pub struct Depth {
    /// Metres from the plane through the view's middle toward the viewer; `-inf`: nothing there.
    pub toward: Vec<f32>,
    /// The number of the form seen; `u32::MAX`: none.
    pub form: Vec<u32>,
    /// The pixels each form would cover with nothing before it.
    pub alone: Vec<u32>,
}

/// A triangle in the picture: its corners' pixels and nearness.
struct Flat {
    p: [Vec3; 3],
    lo: [i32; 2],
    hi: [i32; 2],
}

impl Depth {
    pub fn draw(look: &Look, view: &View, size: [usize; 2]) -> Depth {
        let [w, h] = size;
        let toward = view.toward();
        let k = h as f64 / view.height;
        // each form for itself, then the nearest wins
        let one = |i: usize| {
            let f = &look.forms[i];
            let turn = f.turn.transpose();
            let local = |d: DVec3| (turn * d).as_vec3();
            let (r, u, t) = (local(view.right), local(view.up), local(toward));
            let q = f.at - view.centre;
            let o = Vec3::new(q.dot(view.right) as f32, q.dot(view.up) as f32, q.dot(toward) as f32);
            let flat: Vec<Vec3> = f
                .body
                .v
                .iter()
                .map(|p| {
                    let q = Vec3::new(p.dot(r), p.dot(u), p.dot(t)) + o;
                    let s = view.distance.map_or(1.0, |d| d as f32 / (d as f32 - q.z).max(1e-6)) * k as f32;
                    // through an eye, 1 / distance runs straight across a triangle, the distance does not
                    let z = view.distance.map_or(q.z, |d| 1.0 / (d as f32 - q.z).max(1e-6));
                    Vec3::new(w as f32 / 2.0 + q.x * s, h as f32 / 2.0 - q.y * s, z)
                })
                .collect();
            let tris: Vec<Flat> = f
                .body
                .tri
                .iter()
                .filter_map(|t| {
                    let p = t.map(|i| flat[i as usize]);
                    let lo = p[0].min(p[1]).min(p[2]);
                    let hi = p[0].max(p[1]).max(p[2]);
                    let lo = [(lo.x - 0.5).ceil().max(0.0) as i32, (lo.y - 0.5).ceil().max(0.0) as i32];
                    let hi = [((hi.x - 0.5).floor() as i32).min(w as i32 - 1), ((hi.y - 0.5).floor() as i32).min(h as i32 - 1)];
                    (lo[0] <= hi[0] && lo[1] <= hi[1]).then_some(Flat { p, lo, hi })
                })
                .collect();
            let mut z = vec![f32::NEG_INFINITY; w * h];
            tris.iter().for_each(|t| fill(t, w, &mut z));
            z
        };
        let each: Vec<Vec<f32>> = (0..look.forms.len()).into_par_iter().map(one).collect();
        let mut out = Depth { toward: vec![f32::NEG_INFINITY; w * h], form: vec![u32::MAX; w * h], alone: Vec::new() };
        for (i, z) in each.iter().enumerate() {
            let mut n = 0;
            for ((a, b), f) in z.iter().zip(&mut out.toward).zip(&mut out.form) {
                n += (*a > f32::NEG_INFINITY) as u32;
                if *a > *b {
                    (*b, *f) = (*a, i as u32);
                }
            }
            out.alone.push(n);
        }
        if let Some(d) = view.distance {
            out.toward.iter_mut().filter(|z| **z > 0.0).for_each(|z| *z = d as f32 - 1.0 / *z);
        }
        out
    }

    /// Pixels in which a form is seen.
    pub fn seen(&self, form: usize) -> u32 {
        self.form.iter().filter(|f| **f == form as u32).count() as u32
    }
}

fn fill(t: &Flat, w: usize, z: &mut [f32]) {
    let [a, b, c] = t.p;
    let (e1, e2) = (b - a, c - a);
    let area = e1.x * e2.y - e1.y * e2.x;
    if area == 0.0 {
        return;
    }
    let inv = 1.0 / area;
    // how the two weights and the nearness change along a row and down
    let (ux, uy) = (e2.y * inv, -e2.x * inv);
    let (vx, vy) = (-e1.y * inv, e1.x * inv);
    let (zx, zy) = (ux * e1.z + vx * e2.z, uy * e1.z + vy * e2.z);
    let n = (t.hi[0] - t.lo[0] + 1) as usize;
    let x0 = t.lo[0] as f32 + 0.5 - a.x;
    for y in t.lo[1]..=t.hi[1] {
        let dy = y as f32 + 0.5 - a.y;
        let (u0, v0, z0) = (ux * x0 + uy * dy, vx * x0 + vy * dy, a.z + zx * x0 + zy * dy);
        let row = &mut z[y as usize * w + t.lo[0] as usize..][..n];
        for (i, o) in row.iter_mut().enumerate() {
            let x = i as f32;
            let (u, v) = (u0 + ux * x, v0 + vx * x);
            let q = z0 + zx * x;
            let inside = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001) & (q > *o);
            *o = if inside { q } else { *o };
        }
    }
}
