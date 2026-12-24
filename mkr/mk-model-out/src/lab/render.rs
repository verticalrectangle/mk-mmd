//! An orthographic toon drawing: a depth buffer, two tones, a line where the depth jumps.

use super::{Model, unit};
use crate::picture::{self, Filter};
use glam::DVec3;
use image::{Rgb, RgbImage};

/// A cool grey, clear of pale skin.
pub const BG: [u8; 3] = [222, 224, 230];
const LINE: [f64; 3] = [120.0, 80.0, 75.0];
/// The shadow is the lit colour times this.
const SHADE: DVec3 = DVec3::new(0.90, 0.80, 0.80);

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub centre: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    /// From what is seen towards the camera.
    pub towards: DVec3,
    /// Half the picture's width (m).
    pub half: f64,
}

impl Camera {
    /// A camera on the `towards` side of `centre` looking back at it, `up` kept up.
    pub fn new(centre: DVec3, towards: DVec3, up: DVec3, half: f64) -> Camera {
        let c = unit(towards);
        let r = up.cross(c);
        let r = unit(if r.length() < 1e-6 { DVec3::Y.cross(c) } else { r });
        Camera { centre, right: r, up: c.cross(r), towards: c, half }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The square picture's side.
    pub size: u32,
    /// Samples a pixel, each way.
    pub ss: u32,
    pub outline: bool,
    /// Only triangles whose middle lies this far from the centre towards the camera.
    pub depth: Option<[f64; 2]>,
}

impl Default for Frame {
    fn default() -> Self {
        Frame { size: 360, ss: 2, outline: true, depth: None }
    }
}

/// The drawn triangles, and each one's colour in the light and in the shade.
pub fn scene_colours(m: &Model) -> (Vec<[u32; 3]>, Vec<[DVec3; 2]>) {
    let drawn = m.tris.iter().zip(&m.tri_mat).filter(|(_, mat)| !m.hidden[**mat as usize]);
    drawn.map(|(t, mat)| (*t, [m.lit[*mat as usize], m.lit[*mat as usize] * SHADE])).unzip()
}

/// What a sample shows: the triangle, and the shares of its second and third corner.
#[derive(Clone, Copy)]
struct Seen {
    z: f64,
    tri: u32,
    b: [f64; 2],
}

/// The picture, and where the model covers it.
pub fn render(verts: &[DVec3], normals: &[DVec3], tris: &[[u32; 3]], colours: &[[DVec3; 2]], cam: &Camera, f: Frame) -> (RgbImage, Vec<bool>) {
    let w = (f.size * f.ss) as usize;
    let s = w as f64 / (2.0 * cam.half);
    let at: Vec<DVec3> = verts
        .iter()
        .map(|v| *v - cam.centre)
        .map(|p| DVec3::new(w as f64 / 2.0 + p.dot(cam.right) * s, w as f64 / 2.0 - p.dot(cam.up) * s, p.dot(cam.towards)))
        .collect();
    let mut buf = vec![Seen { z: f64::NEG_INFINITY, tri: u32::MAX, b: [0.0; 2] }; w * w];
    // small triangles before large ones: of two at one depth the later stays
    let mut todo: Vec<(u32, u32, [u32; 4])> = Vec::with_capacity(tris.len());
    for (i, t) in tris.iter().enumerate() {
        let [a, b, c] = t.map(|v| at[v as usize]);
        if f.depth.is_some_and(|[lo, hi]| !(lo..=hi).contains(&((a.z + b.z + c.z) / 3.0))) {
            continue;
        }
        let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
        let first = |v: f64| (v - 0.5).ceil().max(0.0);
        let last = |v: f64| (v - 0.5).floor().min(w as f64 - 1.0);
        let (i0, i1, j0, j1) = (first(lo.x), last(hi.x), first(lo.y), last(hi.y));
        if i0 > i1 || j0 > j1 {
            continue;
        }
        let wide = (i1 - i0).max(j1 - j0) as u32 + 1;
        let class = if wide > 64 { 128 } else { wide.next_power_of_two() };
        todo.push((class, i as u32, [i0 as u32, i1 as u32, j0 as u32, j1 as u32]));
    }
    todo.sort_unstable_by_key(|t| (t.0, t.1));
    const EPS: f64 = 1e-6;
    for (_, i, [i0, i1, j0, j1]) in todo {
        let [a, b, c] = tris[i as usize].map(|v| at[v as usize]);
        let (e, g) = (b - a, c - a);
        let det = e.x * g.y - g.x * e.y;
        if det.abs() <= 1e-12 {
            continue;
        }
        for y in j0..=j1 {
            let dy = f64::from(y) + 0.5 - a.y;
            let row = &mut buf[y as usize * w..][..w];
            for (x, seen) in (i0..=i1).zip(&mut row[i0 as usize..]) {
                let dx = f64::from(x) + 0.5 - a.x;
                let b1 = (dx * g.y - g.x * dy) / det;
                let b2 = (e.x * dy - dx * e.y) / det;
                let b0 = 1.0 - b1 - b2;
                if b0 >= -EPS && b1 >= -EPS && b2 >= -EPS {
                    let z = b0 * a.z + b1 * b.z + b2 * c.z;
                    if z >= seen.z {
                        *seen = Seen { z, tri: i, b: [b1, b2] };
                    }
                }
            }
        }
    }

    let light = unit(0.30 * cam.right + 0.55 * cam.up + 0.75 * cam.towards);
    let mut px: Vec<[u8; 3]> = buf
        .iter()
        .map(|s| {
            if s.tri == u32::MAX {
                return BG;
            }
            let [a, b, c] = tris[s.tri as usize].map(|v| normals[v as usize]);
            let mut n = unit((1.0 - s.b[0] - s.b[1]) * a + s.b[0] * b + s.b[1] * c);
            if n.dot(cam.towards) < 0.0 {
                n = -n; // the back of an open sheet shades like its front
            }
            let d = n.dot(light);
            let k = ((d - 0.05) / 0.12).clamp(0.0, 1.0);
            let k = k * k * (3.0 - 2.0 * k);
            let [lit, shade] = colours[s.tri as usize];
            ((shade * (1.0 - k) + lit * k) * (0.92 + 0.08 * d.clamp(0.0, 1.0))).to_array().map(|v| v.clamp(0.0, 255.0) as u8)
        })
        .collect();
    if f.outline {
        let far = 0.004f64.max(4.0 / s);
        let z = |i: usize| if buf[i].z.is_finite() { buf[i].z } else { -1e3 };
        for y in 0..w {
            for x in 0..w {
                let i = y * w + x;
                let below = y + 1 < w;
                let jumps = |j: usize| (z(i) - z(j)).abs() > far;
                if x + 1 < w && jumps(i + 1) || below && (jumps(i + w) || x + 1 < w && jumps(i + w + 1) || x > 0 && jumps(i + w - 1)) {
                    px[i] = LINE.map(|v| v as u8);
                }
            }
        }
    }
    let (n, ss) = (f.size as usize, f.ss as usize);
    if ss > 1 {
        px = picture::resize(&px, [w, w], [n, n], Filter::Lanczos);
    }
    let covered = |i: usize| {
        let (x, y) = (i % n * ss, i / n * ss);
        let hits = (y..y + ss).map(|y| buf[y * w + x..][..ss].iter().filter(|s| s.tri != u32::MAX).count()).sum::<usize>();
        2 * hits >= ss * ss
    };
    let mask = (0..n * n).map(covered).collect();
    (RgbImage::from_fn(f.size, f.size, |x, y| Rgb(px[y as usize * n + x as usize])), mask)
}
