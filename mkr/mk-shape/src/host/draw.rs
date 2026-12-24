//! A quick picture of a thing: its forms and paints under one plain light, on the processor, in milliseconds. For seeing
//! where things are; how it will look in a film is the renderer's to say.

use glam::{DVec3, DVec4, Vec3};
use image::{Rgb, RgbImage};
use mk_geo::Poly;
use rayon::prelude::*;

use super::{Ink, Paint, Thing};
use crate::eyes::{SIDES, View};
use crate::formula::cpu::{Feed, Loop};
use crate::forms::Place;

/// Samples a pixel's side.
const FINE: usize = 2;
const NONE: u32 = u32::MAX;

/// A view by a side's name, `corner` (from the front, the right and above), or the direction the viewer is in: `1,-1,0.5`.
pub fn view(name: &str) -> anyhow::Result<View> {
    if name == "corner" {
        return Ok(View::from(DVec3::new(0.7, -1.0, 0.6)));
    }
    if let Some(v) = View::side(name) {
        return Ok(v);
    }
    let d: Vec<f64> = name.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    match d[..] {
        [x, y, z] if [x, y, z] != [0.0; 3] => Ok(View::from(DVec3::new(x, y, z))),
        _ => anyhow::bail!("no side is called {name:?}: {}, corner, or a direction x,y,z", SIDES.join(", ")),
    }
}

struct Shown<'a> {
    mesh: &'a Poly,
    place: Place,
    /// Of every corner, in its own frame.
    normals: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    faces: Vec<u32>,
    /// Of every face, unit length.
    flat: Vec<DVec3>,
    /// The rows a triangle can touch come from these: its points in the picture.
    points: Vec<Vec3>,
}

/// The normal of every corner: the faces round its point that turn less than the angle away.
fn normals(m: &Poly, angle: f64, flat: &[DVec3]) -> Vec<Vec3> {
    let faces: Vec<DVec3> = (0..m.faces.len()).map(|i| m.face_vector(i)).collect();
    let mut round: Vec<Vec<u32>> = vec![Vec::new(); m.v.len()];
    for (i, f) in m.faces.iter().enumerate() {
        f.iter().for_each(|v| round[*v as usize].push(i as u32));
    }
    let least = angle.to_radians().cos();
    let mut out = Vec::with_capacity(m.faces.flat.len());
    for (i, f) in m.faces.iter().enumerate() {
        let n = flat[i];
        out.extend(f.iter().map(|v| {
            let sum: DVec3 = round[*v as usize].iter().filter(|g| flat[**g as usize].dot(n) >= least).map(|g| faces[*g as usize]).sum();
            sum.normalize_or(n).as_vec3()
        }));
    }
    out
}

#[derive(Clone, Copy)]
struct Hit {
    depth: f32,
    unit: u32,
    tri: u32,
    /// Weights of the triangle's second and third corner.
    at: [f32; 2],
}

/// The thing as `view` shows it, framed, on a light ground.
pub fn picture(t: &Thing, view: View, size: [u32; 2]) -> RgbImage {
    let units = super::motion::units(t);
    let mut shown: Vec<Shown> = units.par_iter().map(|u| {
        let (tris, faces) = corners(&u.mesh);
        let flat: Vec<DVec3> = (0..u.mesh.faces.len()).map(|i| u.mesh.face_vector(i).normalize_or_zero()).collect();
        Shown { mesh: &u.mesh, place: u.place, normals: normals(&u.mesh, u.angle, &flat), tris, faces, flat, points: Vec::new() }
    }).collect();
    let ends = shown.iter().flat_map(|s| s.mesh.v.iter().map(|p| s.place.point(*p)));
    let (lo, hi) = ends.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |a, p| (a.0.min(p), a.1.max(p)));
    let (w, h) = (size[0] as usize * FINE, size[1] as usize * FINE);
    let ground = Vec3::new(0.80, 0.79, 0.77);
    let mut colour = vec![ground; w * h];
    let mut hits = vec![Hit { depth: f32::NEG_INFINITY, unit: NONE, tri: 0, at: [0.0; 2] }; w * h];
    if lo.x <= hi.x {
        // the picture's height shows the whole box, its width too
        let mut v = view.framing(lo, hi);
        let half = (hi - lo) / 2.0;
        let wide = 2.0 * (half * v.right.abs()).element_sum() * 1.1 * h as f64 / w as f64;
        let tall = 2.0 * (half * v.up.abs()).element_sum() * 1.1;
        v.height = wide.max(tall).max(1e-6);
        let scale = h as f64 / v.height;
        let toward = v.toward();
        shown.par_iter_mut().for_each(|s| s.points = s.mesh.v.iter().map(|p| {
            let d = s.place.point(*p) - v.centre;
            Vec3::new((d.dot(v.right) * scale) as f32 + w as f32 / 2.0, h as f32 / 2.0 - (d.dot(v.up) * scale) as f32, d.dot(toward) as f32)
        }).collect());
        let rows = h.div_ceil(rayon::current_num_threads() * 2).max(1);
        hits.par_chunks_mut(rows * w).enumerate().for_each(|(b, out)| {
            for (u, s) in shown.iter().enumerate() {
                for (i, t) in s.tris.iter().enumerate() {
                    let p = t.map(|c| s.points[s.mesh.faces.flat[c as usize] as usize]);
                    fill(p, (u as u32, i as u32), out, w, b * rows);
                }
            }
        });
        shade(t, &shown, &hits, &v, &mut colour);
        lines(&shown, &hits, w, (v.height / h as f64) as f32, &mut colour);
    }
    let to = |x: f32| (255.0 * if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }).round().clamp(0.0, 255.0) as u8;
    RgbImage::from_fn(size[0], size[1], |x, y| {
        let (x, y) = (x as usize * FINE, y as usize * FINE);
        let sum: Vec3 = (0..FINE * FINE).map(|k| colour[(y + k / FINE) * w + x + k % FINE]).sum();
        let c = sum / (FINE * FINE) as f32;
        Rgb(c.to_array().map(to))
    })
}

/// The triangles as places in the faces' flat list, and the face of each.
fn corners(m: &Poly) -> (Vec<[u32; 3]>, Vec<u32>) {
    let (tris, faces) = m.triangles();
    let out = tris.iter().zip(&faces).map(|(t, f)| {
        let span = m.faces.span(*f as usize);
        t.map(|v| (span.start + m.faces[*f as usize].iter().position(|x| *x == v).unwrap_or(0)) as u32)
    }).collect();
    (out, faces)
}

fn fill(p: [Vec3; 3], id: (u32, u32), out: &mut [Hit], w: usize, first: usize) {
    let area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y);
    if area.abs() < 1e-9 {
        return;
    }
    let rows = out.len() / w;
    let range = |a: f32, b: f32, from: usize, n: usize| {
        let lo = (a - 0.5).ceil().max(from as f32) as usize;
        let hi = (b - 0.5).floor().min((from + n) as f32 - 1.0);
        lo..if hi < lo as f32 { lo } else { hi as usize + 1 }
    };
    let (x0, x1) = (p[0].x.min(p[1].x).min(p[2].x), p[0].x.max(p[1].x).max(p[2].x));
    let (y0, y1) = (p[0].y.min(p[1].y).min(p[2].y), p[0].y.max(p[1].y).max(p[2].y));
    for y in range(y0, y1, first, rows) {
        for x in range(x0, x1, 0, w) {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let b = ((fx - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (fy - p[0].y)) / area;
            let c = ((p[1].x - p[0].x) * (fy - p[0].y) - (fx - p[0].x) * (p[1].y - p[0].y)) / area;
            if b < 0.0 || c < 0.0 || b + c > 1.0 {
                continue;
            }
            let depth = p[0].z + (p[1].z - p[0].z) * b + (p[2].z - p[0].z) * c;
            let h = &mut out[(y - first) * w + x];
            if depth > h.depth {
                *h = Hit { depth, unit: id.0, tri: id.1, at: [b, c] };
            }
        }
    }
}

/// Colours by paint: a formula runs over all its samples at once.
fn shade(t: &Thing, shown: &[Shown], hits: &[Hit], v: &View, colour: &mut [Vec3]) {
    let toward = v.toward();
    let sun = (v.up * 0.9 - v.right * 0.6 + toward * 0.8).normalize().as_vec3();
    let most = t.paints.iter().map(|p| p.number as usize).max().unwrap_or(0);
    let mut by: Vec<Vec<u32>> = vec![Vec::new(); most + 1];
    for (i, h) in hits.iter().enumerate().filter(|h| h.1.unit != NONE) {
        let s = &shown[h.unit as usize];
        by[(s.mesh.mat[s.faces[h.tri as usize] as usize] as usize).min(most)].push(i as u32);
    }
    for (number, of) in by.iter().enumerate().filter(|b| !b.1.is_empty()) {
        // p and n in the form's own frame, and n in the world
        let at: Vec<[f64; 6]> = of.par_iter().map(|&i| {
            let h = &hits[i as usize];
            let s = &shown[h.unit as usize];
            let c = s.tris[h.tri as usize].map(|c| c as usize);
            let p = c.map(|c| s.mesh.v[s.mesh.faces.flat[c] as usize]);
            let (b, c2) = (h.at[0] as f64, h.at[1] as f64);
            let q = p[0] + (p[1] - p[0]) * b + (p[2] - p[0]) * c2;
            let n = s.normals[c[0]] * (1.0 - h.at[0] - h.at[1]) + s.normals[c[1]] * h.at[0] + s.normals[c[2]] * h.at[1];
            let n = n.normalize_or_zero();
            [q.x, q.y, q.z, n.x as f64, n.y as f64, n.z as f64]
        }).collect();
        let paint: Option<&Paint> = t.paints.iter().find(|p| p.number as usize == number);
        let ink = |name: &str, or: f64| -> Vec<DVec4> {
            match paint.and_then(|p| p.ink(name)) {
                None => vec![DVec4::splat(or)],
                Some(Ink::Flat(v)) => vec![*v],
                Some(Ink::By(f)) => {
                    let feeds: Vec<Feed> = f.inputs.iter().map(|i| {
                        let from = match i.split_once('.') {
                            Some(("p", k)) => k.parse().ok(),
                            Some(("n", k)) => k.parse().ok().map(|k: usize| k + 3),
                            _ => None,
                        };
                        from.map_or(Feed::Same(if i == "t" { t.t } else { 0.0 }), |from| Feed::Each { data: at.as_flattened(), from, step: 6 })
                    }).collect();
                    let n = f.outputs.len();
                    let mut out = vec![0.0; n * at.len()];
                    Loop::new(f).run(&feeds, &mut out);
                    out.chunks(n).map(|c| if n == 3 { DVec4::new(c[0], c[1], c[2], 1.0) } else { DVec4::splat(c[0]) }).collect()
                }
            }
        };
        let (base, emit, glow, rough) = (ink("base", 0.5), ink("emit", 0.0), ink("glow", 1.0), ink("rough", 0.5));
        let pick = |v: &[DVec4], i: usize| v[i % v.len()].truncate().as_vec3();
        let done: Vec<Vec3> = of.par_iter().enumerate().map(|(k, &i)| {
            let place = &shown[hits[i as usize].unit as usize].place;
            let n = place.dir(DVec3::new(at[k][3], at[k][4], at[k][5])).as_vec3();
            let sky = 0.5 + 0.5 * n.z;
            let lit = 0.28 + 0.27 * sky + 0.6 * n.dot(sun).max(0.0);
            let half = (sun + toward.as_vec3()).normalize();
            let r = pick(&rough, k).x.clamp(0.05, 1.0);
            let shine = n.dot(half).max(0.0).powf(2.0 / (r * r)) * 0.35 * (1.0 - r);
            // a face seen from behind is wrong side out: it is drawn in the colour of a mistake
            let behind = n.dot(toward.as_vec3()) < -0.05;
            if behind { Vec3::new(0.7, 0.05, 0.4) } else { pick(&base, k) * lit + shine + pick(&emit, k) * pick(&glow, k).x }
        }).collect();
        of.iter().zip(done).for_each(|(&i, c)| colour[i as usize] = c);
    }
}

/// Thin dark lines where one form ends before another, or the ground.
fn lines(shown: &[Shown], hits: &[Hit], w: usize, pixel: f32, colour: &mut [Vec3]) {
    let differ = |a: &Hit, b: &Hit| {
        a.unit != b.unit
            || a.unit != NONE && {
                let s = &shown[a.unit as usize];
                let n = |h: &Hit| s.flat[s.faces[h.tri as usize] as usize];
                (a.depth - b.depth).abs() > 12.0 * pixel || a.tri != b.tri && n(a).dot(n(b)) < 0.7
            }
    };
    colour.par_iter_mut().enumerate().for_each(|(i, c)| {
        let right = i % w + 1 < w && differ(&hits[i], &hits[i + 1]);
        let below = i + w < hits.len() && differ(&hits[i], &hits[i + w]);
        if right || below {
            *c *= 0.35;
        }
    });
}
