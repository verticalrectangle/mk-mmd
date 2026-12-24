//! Pixel maps (`mk look --map`, `mk measure`, `mk mark`): what is at each pixel of a rendered image, from the scene's own
//! geometry rasterised through the camera the image was rendered with. Grade B.
//!
//! A map is made of an image's camera and its frame's geometry: every mesh that renders, as it renders (`posed`: world
//! metres) and at rest (`rest`: its mesh's own coordinates; NaN where a modifier changes the vertex count), in triangles with
//! their object, material and polygon. [`rasterise`] finds the nearest triangle on each pixel's centre ray (both faces, every
//! material, transparent ones too). It is saved beside its image as `<image stem>.map.npz`:
//!
//! | array | what |
//! |---|---|
//! | tri (h, w) i32 | the triangle at each pixel (-1: nothing) |
//! | bary (h, w, 2) f32 | its weights of the triangle's 2nd and 3rd corners, exact on the pixel's ray |
//! | depth (h, w) f32 | metres along the camera's view axis (inf: nothing); through a fisheye, along the pixel's ray |
//! | posed, rest (n, 3) | the vertices |
//! | tris (t, 3) | the triangles, with tri_object, tri_material and tri_face (t): indices into `objects` and `materials` (names) and the polygon of the object's mesh each comes from |
//! | camera | JSON: matrix (4x4 world), type, lens (mm), sensor (w, h mm), fit, shift (x, y), ortho_scale, clip_start, size (w, h px), and for a fisheye `fisheye` (the camera's own fields) |
//!
//! Pixels are (x, y) from the image's top left, x right, y down: pixel (x, y) covers [x, x + 1) x [y, y + 1) and is sampled at
//! its centre. The camera follows Blender: the sensor fit (AUTO: the sensor's width on the image's longer side), the lens
//! shift in units of the fitted side (the view window moves, so the picture moves the other way), perspective, orthographic
//! or a fisheye, whose rays bend: a triangle's pixels are found from its edges' images. Ranges of pixels are inclusive.

use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use glam::{DMat3, DVec2, DVec3};
use mk_base::np;
use mk_base::npz::{Array, Data, read_npz, write_npz};
use mk_base::pyjson::{self, Repr, Style};
use mk_build::fisheye::{Lens, Projection, Sensor, Settings};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::common::round;

/// A fisheye triangle's edges are sampled every ARC at most to find its pixels ...
const ARC: f64 = 3.0 * std::f64::consts::PI / 180.0;
/// ... in this many pieces; one wider than ARC * ARCS takes the whole picture.
const ARCS: usize = 16;
/// Rows of the picture filled at once.
const BAND: usize = 16;

/// A camera as an image saw it.
pub struct Camera {
    pub info: Value,
    /// Columns: right, up, back.
    turn: DMat3,
    at: DVec3,
    pub w: usize,
    pub h: usize,
    ortho: bool,
    lens: Option<Lens>,
    /// Where the view axis meets the picture (px from the top left).
    c: DVec2,
    /// Perspective: pixels per metre at a metre's depth; orthographic: pixels per metre.
    f: f64,
    near: f64,
}

fn numbers<const K: usize>(v: &Value) -> Option<[f64; K]> {
    v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
}

/// The lens of a panoramic camera from its own fields, `None` for a camera that is not one.
fn fisheye(cam: &Value, size: [f64; 2]) -> Result<Option<Lens>> {
    if cam["type"].as_str() != Some("PANO") {
        return Ok(None);
    }
    let num = |k: &str| cam[k].as_f64();
    let kind = cam["panorama_type"].as_str().unwrap_or_default();
    let k = [0, 1, 2, 3, 4].map(|i| num(&format!("fisheye_polynomial_k{i}")).unwrap_or(0.0));
    let s = Settings::of(kind, num("fisheye_lens").unwrap_or(0.0), num("fisheye_fov").context("fisheye_fov")?, k)?;
    let (sw, sh) = (num("sensor_width").context("sensor_width")?, num("sensor_height").unwrap_or(24.0));
    let sensor = match cam["sensor_fit"].as_str() {
        Some("VERTICAL") => Sensor::Vertical(sh),
        Some("HORIZONTAL") => Sensor::Horizontal(sw),
        _ => Sensor::Auto(sw),
    };
    Ok(Some(Lens::new(&s, size, sensor, [num("shift_x").unwrap_or(0.0), num("shift_y").unwrap_or(0.0)])))
}

impl Camera {
    pub fn new(info: Value) -> Result<Camera> {
        let m: Vec<[f64; 4]> = info["matrix"].as_array().into_iter().flatten().filter_map(numbers).collect();
        let [a, b, c, _] = m.as_slice() else { bail!("the camera has no matrix") };
        let column = |i: usize| DVec3::new(a[i], b[i], c[i]);
        let [w, h] = numbers::<2>(&info["size"]).context("the camera has no size")?;
        let [sw, sh] = numbers(&info["sensor"]).unwrap_or([36.0, 24.0]);
        let (side, sensor) = match info["fit"].as_str() {
            Some("VERTICAL") => (h, sh),
            Some("HORIZONTAL") => (w, sw),
            _ => (w.max(h), sw),
        };
        let [sx, sy] = numbers(&info["shift"]).unwrap_or([0.0; 2]);
        let ortho = info["type"].as_str() == Some("ORTHO");
        let f = if ortho {
            side / info["ortho_scale"].as_f64().context("the camera has no ortho_scale")?
        } else {
            info["lens"].as_f64().context("the camera has no lens")? / sensor * side
        };
        Ok(Camera {
            turn: DMat3::from_cols(column(0).normalize(), column(1).normalize(), column(2).normalize()),
            at: column(3),
            w: w as usize,
            h: h as usize,
            ortho,
            lens: if crate::common::truthy(&info["fisheye"]) { fisheye(&info["fisheye"], [w, h])? } else { None },
            c: DVec2::new(w / 2.0 - sx * side, h / 2.0 + sy * side),
            f,
            near: info["clip_start"].as_f64().unwrap_or(1e-3),
            info,
        })
    }

    /// A point in the camera's axes: x right, y up, looking down -z.
    fn to_camera(&self, p: DVec3) -> DVec3 {
        self.turn.transpose() * (p - self.at)
    }

    /// Where a point of the camera's axes is in the picture and its depth.
    fn place(&self, q: DVec3) -> (DVec2, f64) {
        if let Some(l) = &self.lens {
            return l.pixels(q);
        }
        let depth = -q.z;
        let k = if self.ortho { self.f } else { self.f / depth };
        (DVec2::new(self.c.x + k * q.x, self.c.y - k * q.y), depth)
    }

    /// Pixel coordinates of a world point (from the top left) and metres along the view axis (not positive: behind the
    /// camera); through a fisheye, metres from the camera (negative past its field).
    pub fn project(&self, p: DVec3) -> (DVec2, f64) {
        self.place(self.to_camera(p))
    }

    /// Where the ray through the centre of a pixel starts and its direction, in the camera's axes; a perspective ray's
    /// direction has z = -1, so its parameter at a hit is the depth there; a fisheye's is a unit vector (zero where the
    /// picture is black), its parameter the distance.
    fn ray(&self, x: usize, y: usize) -> (DVec3, DVec3) {
        if let Some(l) = &self.lens {
            return (DVec3::ZERO, l.ray(DVec2::new(x as f64, y as f64)));
        }
        let a = (x as f64 + 0.5 - self.c.x) / self.f;
        let b = (self.c.y - y as f64 - 0.5) / self.f;
        if self.ortho { (DVec3::new(a, b, 0.0), DVec3::NEG_Z) } else { (DVec3::ZERO, DVec3::new(a, b, -1.0)) }
    }

    /// Metres one pixel spans at `depth`.
    fn m_per_px(&self, depth: f64, x: usize, y: usize) -> f64 {
        match &self.lens {
            Some(l) => l.m_per_px(depth, DVec2::new(x as f64, y as f64)),
            None if self.ortho => 1.0 / self.f,
            None => depth / self.f,
        }
    }
}

/// The pixels a triangle may cover: its columns and rows.
type Box2 = (Range<usize>, Range<usize>);

/// The box, before rounding, of the images of a triangle's edges through a fisheye: a great circle's image bends, so each
/// edge is sampled every ARC at most and the box padded by how far an image can bow between samples. `None`: the whole
/// picture, for a triangle wider than ARC * ARCS or reaching round towards the ray straight behind the lens.
fn fisheye_box(l: &Lens, q: &[DVec3; 3]) -> Option<(DVec2, DVec2)> {
    let d = q.map(|p| p / p.length().max(1e-12));
    let cos = d[0].dot(d[1]).min(d[1].dot(d[2])).min(d[2].dot(d[0]));
    let wide = cos.clamp(-1.0, 1.0).acos();
    let theta = q.iter().map(|p| p.x.hypot(p.y).atan2(-p.z)).fold(f64::NEG_INFINITY, f64::max);
    if wide > ARC * ARCS as f64 || theta + wide > std::f64::consts::PI - 2.0 * ARC {
        return None;
    }
    let pieces = if wide > ARC { ARCS } else { 1 };
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for (a, b) in [(q[0], q[1]), (q[1], q[2]), (q[2], q[0])] {
        for k in 0..pieces {
            let (p, _) = l.pixels(a + k as f64 / pieces as f64 * (b - a));
            (lo, hi) = (lo.min(p), hi.max(p));
        }
    }
    let far = (theta + wide).min(std::f64::consts::PI - 1e-3);
    let across = match l.projection {
        Projection::Equisolid => l.f / (far / 2.0).cos().max(1e-12),
        Projection::Equidistant if far > 1e-6 => l.f * far / far.sin().max(1e-12),
        Projection::Equidistant => l.f,
    };
    // twice the bow of an arc between samples
    let pad = 1.0 + l.k * across * (wide / pieces as f64).powi(2) / 4.0;
    Some((lo - pad, hi + pad))
}

/// The pixels whose centres a triangle (its corners in the camera's axes) may cover: none when it lies wholly behind the
/// camera; the whole picture for a perspective triangle that reaches behind it (its corners have no place there).
fn pixels_of(cam: &Camera, q: &[DVec3; 3]) -> Option<Box2> {
    let all = Some((0..cam.w, 0..cam.h));
    let (lo, hi) = if let Some(l) = &cam.lens {
        if !q.iter().any(|p| p.length() > cam.near) {
            return None;
        }
        match fisheye_box(l, q) {
            Some(b) => b,
            None => return all,
        }
    } else {
        let front = q.iter().filter(|p| -p.z > cam.near).count();
        match front {
            0 => return None,
            1 | 2 if !cam.ortho => return all,
            _ => {}
        }
        let p = q.map(|p| cam.place(p).0);
        (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]))
    };
    let span = |lo: f64, hi: f64, n: usize| {
        let from = (lo - 0.5).ceil().clamp(0.0, n as f64);
        let to = (hi - 0.5).floor().clamp(-1.0, n as f64 - 1.0) + 1.0;
        from as usize..to as usize
    };
    let b = (span(lo.x, hi.x, cam.w), span(lo.y, hi.y, cam.h));
    (!b.0.is_empty() && !b.1.is_empty()).then_some(b)
}

/// What a ray meets first.
#[derive(Clone, Copy)]
struct Hit {
    t: f64,
    tri: i32,
    uv: [f32; 2],
}

const NOTHING: Hit = Hit { t: f64::INFINITY, tri: -1, uv: [0.0; 2] };

/// The triangle, the weights and the depth at each pixel, row by row, of the triangles `tris` over the world points
/// `points`: the nearest one the pixel's centre ray meets in front of the camera, of two as near the first.
pub fn rasterise(points: &[DVec3], tris: &[[u32; 3]], cam: &Camera) -> (Vec<i32>, Vec<[f32; 2]>, Vec<f32>) {
    let seen: Vec<DVec3> = points.par_iter().map(|p| cam.to_camera(*p)).collect();
    let placed: Vec<(i32, [DVec3; 3], Box2)> = tris
        .par_iter()
        .enumerate()
        .filter_map(|(i, t)| {
            let q = t.map(|v| seen[v as usize]);
            pixels_of(cam, &q).map(|b| (i as i32, [q[0], q[1] - q[0], q[2] - q[0]], b))
        })
        .collect();
    let mut hits = vec![NOTHING; cam.w * cam.h];
    hits.par_chunks_mut((cam.w * BAND).max(1)).enumerate().for_each(|(band, hits)| {
        let top = band * BAND;
        let rows = top..top + hits.len() / cam.w;
        for (tri, [a, e1, e2], (xs, ys)) in &placed {
            for y in ys.start.max(rows.start)..ys.end.min(rows.end) {
                for x in xs.clone() {
                    let (o, d) = cam.ray(x, y);
                    let p = d.cross(*e2);
                    let det = e1.dot(p);
                    if det.abs() <= 1e-15 {
                        continue;
                    }
                    let (inv, s) = (1.0 / det, o - *a);
                    let u = s.dot(p) * inv;
                    let r = s.cross(*e1);
                    let v = d.dot(r) * inv;
                    let t = e2.dot(r) * inv;
                    const EPS: f64 = 1e-9;
                    let hit = &mut hits[(y - top) * cam.w + x];
                    if u >= -EPS && v >= -EPS && u + v <= 1.0 + EPS && t > cam.near && t < hit.t {
                        *hit = Hit { t, tri: *tri, uv: [u as f32, v as f32] };
                    }
                }
            }
        }
    });
    (
        hits.iter().map(|h| h.tri).collect(),
        hits.iter().map(|h| h.uv).collect(),
        hits.iter().map(|h| h.t as f32).collect(),
    )
}

/// The triangles a map is made of.
pub struct Geometry {
    pub posed: Vec<DVec3>,
    pub rest: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
    /// Of each triangle: its object, its material and the polygon it comes from.
    pub object: Vec<i32>,
    pub material: Vec<i32>,
    pub face: Vec<i32>,
    pub objects: Vec<String>,
    pub materials: Vec<String>,
}

/// A pixel map.
pub struct Map {
    pub w: usize,
    pub h: usize,
    pub tri: Vec<i32>,
    pub bary: Vec<[f32; 2]>,
    pub depth: Vec<f32>,
    pub geo: Geometry,
    pub camera: Camera,
}

type Pixel = [usize; 2];

fn rounded(p: Option<DVec3>, places: usize) -> Option<[f64; 3]> {
    p.filter(|p| p.is_finite()).map(|p| p.to_array().map(|v| np::round(v, places as i32)))
}

/// Inclusive ends of the runs of `true`.
fn runs(row: &[bool]) -> Vec<[usize; 2]> {
    let mut out: Vec<[usize; 2]> = Vec::new();
    for i in (0..row.len()).filter(|i| row[*i]) {
        match out.last_mut() {
            Some(r) if r[1] + 1 == i => r[1] = i,
            _ => out.push([i, i]),
        }
    }
    out
}

/// Pixel indices of an inclusive range `A:B` or `A:B:STEP` (or one index `A`), kept inside the picture.
pub fn parse_span(spec: &str, limit: usize, what: &str) -> Result<Vec<usize>> {
    let parts: Option<Vec<i64>> = spec.split(':').map(|p| p.trim().parse::<f64>().ok().map(|v| v as i64)).collect();
    let (a, b, step) = match parts.as_deref() {
        None => bail!("{what} {}: want A, A:B or A:B:STEP (pixels)", spec.repr()),
        Some(&[a]) => (a, a, 1),
        Some(&[a, b]) => (a, b, 1),
        Some(&[a, b, s]) if s > 0 => (a, b, s),
        _ => bail!("{what} {}: want A, A:B or A:B:STEP (pixels, STEP > 0)", spec.repr()),
    };
    let last = limit as i64 - 1;
    let out: Vec<usize> = (a.min(b).max(0)..=a.max(b).min(last)).step_by(step as usize).map(|v| v as usize).collect();
    if out.is_empty() {
        bail!("{what} {} lies outside the image (0 .. {last})", spec.repr());
    }
    Ok(out)
}

/// The map beside an image: `<image stem>.map.npz`.
pub fn map_path(image: &Path) -> PathBuf {
    image.with_file_name(format!("{}.map.npz", crate::common::stem(image)))
}

const NEED: [&str; 12] = [
    "tri", "bary", "depth", "posed", "rest", "tris", "tri_object", "tri_material", "tri_face", "objects", "materials",
    "camera",
];

fn i32s(a: Array) -> Result<Vec<i32>> {
    match a.data {
        Data::I32(v) => Ok(v),
        _ => Ok(a.i64()?.into_iter().map(|v| v as i32).collect()),
    }
}

fn f32s(a: Array) -> Result<Vec<f32>> {
    match a.data {
        Data::F32(v) => Ok(v),
        _ => Ok(a.f64()?.into_iter().map(|v| v as f32).collect()),
    }
}

fn texts(a: Array) -> Result<Vec<String>> {
    match a.data {
        Data::Text(v) => Ok(v),
        _ => bail!("names are not text"),
    }
}

impl Map {
    pub fn make(geo: Geometry, camera: Camera) -> Map {
        let (tri, bary, depth) = rasterise(&geo.posed, &geo.tris, &camera);
        Map { w: camera.w, h: camera.h, tri, bary, depth, geo, camera }
    }

    pub fn load(path: &Path) -> Result<Map> {
        let mut z = read_npz(path).map_err(|e| anyhow!("{}: not a pixel map ({e:#})", path.display()))?;
        let miss: Vec<&str> = NEED.into_iter().filter(|k| !z.contains_key(*k)).collect();
        if !miss.is_empty() {
            bail!("{}: not a pixel map (missing {})", path.display(), miss.join(", "));
        }
        let mut take = |k: &str| z.remove(k).context("taken twice");
        let points = |a: Array| -> Result<Vec<DVec3>> { Ok(a.rows::<3>()?.into_iter().map(DVec3::from).collect()) };
        let tri = take("tri")?;
        let &[h, w] = tri.shape.as_slice() else { bail!("{}: not a pixel map (tri is not a picture)", path.display()) };
        let camera = texts(take("camera")?)?;
        Ok(Map {
            w,
            h,
            tri: i32s(tri)?,
            bary: f32s(take("bary")?)?.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
            depth: f32s(take("depth")?)?,
            geo: Geometry {
                posed: points(take("posed")?)?,
                rest: points(take("rest")?)?,
                tris: i32s(take("tris")?)?.chunks_exact(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect(),
                object: i32s(take("tri_object")?)?,
                material: i32s(take("tri_material")?)?,
                face: i32s(take("tri_face")?)?,
                objects: texts(take("objects")?)?,
                materials: texts(take("materials")?)?,
            },
            camera: Camera::new(pyjson::loads(camera.first().map_or(&b""[..], |c| c.as_bytes()))?)?,
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let g = &self.geo;
        let flat = |p: &[DVec3]| -> Vec<f32> { p.iter().flat_map(|p| p.as_vec3().to_array()).collect() };
        let ids = |v: &[i32]| Array::new([v.len()], v.to_vec());
        let names = |v: &[String]| Array { shape: vec![v.len()], data: Data::Text(v.to_vec()) };
        let tris: Vec<i32> = g.tris.iter().flatten().map(|v| *v as i32).collect();
        let camera = Data::Text(vec![pyjson::dumps(&self.camera.info, Style::PLAIN)?]);
        let arrays = [
            Array::new([self.h, self.w], self.tri.clone()),
            Array::new([self.h, self.w, 2], self.bary.as_flattened().to_vec()),
            Array::new([self.h, self.w], self.depth.clone()),
            Array::new([g.posed.len(), 3], flat(&g.posed)),
            Array::new([g.rest.len(), 3], flat(&g.rest)),
            Array::new([g.tris.len(), 3], tris),
            ids(&g.object),
            ids(&g.material),
            ids(&g.face),
            names(&g.objects),
            names(&g.materials),
            Array { shape: vec![], data: camera },
        ];
        write_npz(path, NEED.into_iter().zip(&arrays), true)
    }

    // -------------------------------------------------------------------------------------------- what is where
    fn tri_at(&self, [x, y]: Pixel) -> Option<usize> {
        usize::try_from(self.tri[y * self.w + x]).ok()
    }

    fn material_at(&self, p: Pixel) -> Option<usize> {
        usize::try_from(self.geo.material[self.tri_at(p)?]).ok()
    }

    /// Which materials a comma list names, `None` for any surface.
    fn chosen(&self, names: Option<&str>) -> Result<Option<Vec<bool>>> {
        let Some(names) = names.filter(|n| *n != "*") else { return Ok(None) };
        let names: Vec<&str> = names.split(',').map(str::trim).filter(|n| !n.is_empty()).collect();
        let have = &self.geo.materials;
        let bad: Vec<String> = names.iter().filter(|n| !have.iter().any(|h| h == *n)).map(|n| n.repr()).collect();
        if !bad.is_empty() {
            bail!("no material {} in this map (it has: {})", bad.join(", "), have.join(", "));
        }
        // of two materials of one name the first is meant
        let first = |i: usize, h: &String| names.contains(&h.as_str()) && have.iter().position(|x| x == h) == Some(i);
        Ok(Some(have.iter().enumerate().map(|(i, h)| first(i, h)).collect()))
    }

    fn shows(&self, chosen: &Option<Vec<bool>>, p: Pixel) -> bool {
        match chosen {
            None => self.tri_at(p).is_some(),
            Some(c) => self.material_at(p).is_some_and(|m| c[m]),
        }
    }

    /// The surface point at a pixel: where it renders (world), or on the model at rest.
    fn point(&self, p: Pixel, rest: bool) -> Option<DVec3> {
        let v = if rest { &self.geo.rest } else { &self.geo.posed };
        let [a, b, c] = self.geo.tris[self.tri_at(p)?].map(|i| v[i as usize]);
        let [s, t] = self.bary[p[1] * self.w + p[0]].map(f64::from);
        Some((1.0 - s - t) * a + s * b + t * c)
    }

    fn cm_per_px(&self, [x, y]: Pixel) -> Option<f64> {
        let d = self.depth[y * self.w + x] as f64;
        d.is_finite().then(|| self.camera.m_per_px(d, x, y) * 100.0)
    }

    fn inside(&self, x: i64, y: i64) -> Result<Pixel> {
        if !(0..self.w as i64).contains(&x) || !(0..self.h as i64).contains(&y) {
            bail!("pixel ({x}, {y}) lies outside the image ({} x {})", self.w, self.h);
        }
        Ok([x as usize, y as usize])
    }

    /// What a pixel shows: material, object, polygon, the point in the world and at rest, depth and the centimetres a pixel
    /// spans there.
    pub fn at(&self, [x, y]: [i64; 2]) -> Result<Value> {
        let p = self.inside(x, y)?;
        let Some(t) = self.tri_at(p) else { return Ok(json!({"x": x, "y": y, "material": null})) };
        let g = &self.geo;
        Ok(json!({"x": x, "y": y, "material": g.materials[g.material[t] as usize],
                  "object": g.objects[g.object[t] as usize], "face": g.face[t],
                  "world": rounded(self.point(p, false), 4), "rest": rounded(self.point(p, true), 4),
                  "depth": round(self.depth[p[1] * self.w + p[0]] as f64, 4),
                  "cm_per_px": self.cm_per_px(p).map(|v| round(v, 4))}))
    }

    /// Centimetres between the surface points at two pixels, in the world and at rest.
    fn between(&self, a: Pixel, b: Pixel) -> [Option<f64>; 2] {
        [false, true].map(|rest| {
            let d = (self.point(b, rest)? - self.point(a, rest)?).length() * 100.0;
            d.is_finite().then(|| round(d, 2))
        })
    }

    /// Centimetres `px` pixels span as seen, at the mean depth of two pixels.
    fn seen(&self, a: Pixel, b: Pixel, px: usize) -> Option<f64> {
        let c: Vec<f64> = [a, b].into_iter().filter_map(|p| self.cm_per_px(p)).collect();
        (!c.is_empty()).then(|| round(px as f64 * (c.iter().sum::<f64>() / c.len() as f64), 2))
    }

    // --------------------------------------------------------------------------------------------- measurements
    /// Per column of `xs`: the first and last row showing the materials `names` (within the rows `ys` when given), the rows
    /// between in pixels, the centimetres they span as seen (`seen_cm`) and between their surface points (`cm` in the
    /// world, `cm_rest` at rest), and how many separate runs the column has (2 or more: something crosses the material).
    pub fn edges(&self, names: &str, xs: &[usize], ys: Option<&[usize]>) -> Result<Vec<Value>> {
        let chosen = self.chosen(Some(names))?;
        let all: Vec<usize> = (0..self.h).collect();
        let rows = ys.unwrap_or(&all);
        let one = |&x: &usize| {
            let col: Vec<bool> = rows.iter().map(|y| self.shows(&chosen, [x, *y])).collect();
            let runs = runs(&col);
            let (Some(first), Some(last)) = (runs.first(), runs.last()) else { return json!({"x": x, "top": null}) };
            let (top, bottom) = (rows[first[0]], rows[last[1]]);
            let (a, b, px) = ([x, top], [x, bottom], bottom - top + 1);
            let [cm, cm_rest] = self.between(a, b);
            json!({"x": x, "top": top, "bottom": bottom, "px": px, "seen_cm": self.seen(a, b, px), "cm": cm,
                   "cm_rest": cm_rest, "runs": runs.len(), "top_world": rounded(self.point(a, false), 4),
                   "bottom_world": rounded(self.point(b, false), 4)})
        };
        Ok(xs.iter().map(one).collect())
    }

    /// Per row of `ys`: the first and last column showing the materials (within the columns `xs` when given), and what
    /// [`Map::edges`] says between them.
    pub fn extent(&self, names: &str, ys: &[usize], xs: Option<&[usize]>) -> Result<Vec<Value>> {
        let chosen = self.chosen(Some(names))?;
        let all: Vec<usize> = (0..self.w).collect();
        let cols = xs.unwrap_or(&all);
        let one = |&y: &usize| {
            let row: Vec<bool> = cols.iter().map(|x| self.shows(&chosen, [*x, y])).collect();
            let runs = runs(&row);
            let (Some(first), Some(last)) = (runs.first(), runs.last()) else { return json!({"y": y, "left": null}) };
            let (left, right) = (cols[first[0]], cols[last[1]]);
            let (a, b, px) = ([left, y], [right, y], right - left + 1);
            let [cm, cm_rest] = self.between(a, b);
            json!({"y": y, "left": left, "right": right, "px": px, "seen_cm": self.seen(a, b, px), "cm": cm,
                   "cm_rest": cm_rest, "runs": runs.len()})
        };
        Ok(ys.iter().map(one).collect())
    }

    /// Per row of `ys`: the gaps, runs of pixels that do not show the materials `names` (default: any surface, so a gap shows
    /// nothing) with such pixels on both sides (within the columns `xs` when given): their ends, their width in pixels, in
    /// centimetres as seen and between the surface points that bound them.
    pub fn gaps(&self, ys: &[usize], names: Option<&str>, xs: Option<&[usize]>) -> Result<Vec<Value>> {
        let chosen = self.chosen(names)?;
        let all: Vec<usize> = (0..self.w).collect();
        let cols = xs.unwrap_or(&all);
        let one = |&y: &usize| {
            let row: Vec<bool> = cols.iter().map(|x| !self.shows(&chosen, [*x, y])).collect();
            // one that reaches the last column is open to the side: outside, not a gap
            let closed = runs(&row).into_iter().filter(|[a, b]| *a > 0 && *b + 1 < cols.len());
            let gaps = closed.map(|[a, b]| {
                let (l, r, px) = (cols[a], cols[b], cols[b] - cols[a] + 1);
                let (pa, pb) = ([cols[a - 1], y], [cols[b + 1], y]);
                json!({"left": l, "right": r, "px": px, "seen_cm": self.seen(pa, pb, px), "cm": self.between(pa, pb)[0]})
            });
            json!({"y": y, "gaps": gaps.collect::<Vec<_>>()})
        };
        Ok(ys.iter().map(one).collect())
    }

    /// Centimetres between the surface points at two pixels, in the world and at rest.
    pub fn distance(&self, a: [i64; 2], b: [i64; 2]) -> Result<Value> {
        let (p, q) = (self.inside(a[0], a[1])?, self.inside(b[0], b[1])?);
        let [cm, cm_rest] = self.between(p, q);
        Ok(json!({"from": a, "to": b, "cm": cm, "cm_rest": cm_rest}))
    }

    /// Where a world point is in the image, its depth, and whether it is hidden behind a surface there.
    pub fn at_point(&self, point: [f64; 3]) -> Value {
        let (p, d) = self.camera.project(point.into());
        let on = p.is_finite() && (0.0..self.w as f64).contains(&p.x) && (0.0..self.h as f64).contains(&p.y) && d > 0.0;
        let hidden = on.then(|| {
            let seen = self.depth[p.y as usize * self.w + p.x as usize] as f64;
            seen.is_finite() && seen < d - 0.005
        });
        json!({"point": point, "x": round(p.x, 2), "y": round(p.y, 2), "depth": round(d, 4), "on_picture": on, "hidden": hidden})
    }

    /// The image size, the camera and every material seen: its pixels and box, most pixels first.
    pub fn summary(&self) -> Value {
        // per material: pixels, x0, y0, x1, y1
        let mut seen = vec![(0usize, [usize::MAX, usize::MAX, 0, 0]); self.geo.materials.len()];
        for y in 0..self.h {
            for x in 0..self.w {
                if let Some(m) = self.material_at([x, y]) {
                    let (n, b) = &mut seen[m];
                    *n += 1;
                    *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
                }
            }
        }
        let mut mats: Vec<_> = self.geo.materials.iter().zip(seen).filter(|(_, s)| s.0 > 0).collect();
        mats.sort_by_key(|(_, s)| std::cmp::Reverse(s.0));
        let mats: Vec<Value> = mats.iter().map(|(m, (n, b))| json!({"material": m, "pixels": n, "box": b})).collect();
        let c = &self.camera.info;
        json!({"size": [self.w, self.h], "camera": {"type": c["type"], "lens": c["lens"], "size": c["size"]},
               "objects": self.geo.objects, "materials": mats})
    }
}
