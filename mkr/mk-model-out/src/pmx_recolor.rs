//! Colour edits of an imported head's textures (`model/pmx_recolor.py`, and `pmx_take.py`'s gradient map; grade A in the
//! bytes): an iris, lashes or a tinted patch take a character's colours while the painting (gradients, highlights,
//! shading) stays.
//!
//! A rule works on a rectangle of a texture, in this order: colours (`hue`, `sat`, `val`), `warp`, `almond`; or it is a
//! `ramp`. Alpha is kept but by `almond`, and pixels that are not seen at all are skipped.

use anyhow::{Result, bail, ensure};
use glam::{DVec2, DVec3};
use image::RgbaImage;
use mk_base::np::{interp1, py_mod, unwrap};
use mk_base::table::{Table, number, vector};
use rayon::prelude::*;
use std::ops::Range;
use toml::Value;

/// A number that multiplies, or a curve of (from, to).
#[derive(Clone, Debug, PartialEq)]
pub enum Curve {
    Times(f64),
    Through(Vec<[f64; 2]>),
}

/// The picture shrunk or grown about a point, whole there and fading to nothing at the ellipse's rim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Warp {
    pub centre: DVec2,
    pub radius: DVec2,
    pub scale: DVec2,
}

/// Alpha times a soft upright lens that ends in points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Almond {
    pub centre: DVec2,
    pub half: DVec2,
    pub soft: f64,
    pub tip: f64,
}

/// One edit. Places and sizes are shares of the picture, v from the top row.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// The texture's path in the model's folder.
    pub texture: String,
    /// u0, v0, u1, v1; None: the whole picture.
    pub rect: Option<[f64; 4]>,
    /// Hues (degrees) and what they become, linear between them round the circle.
    pub hue: Option<Vec<[f64; 2]>>,
    pub sat: Option<Curve>,
    pub val: Option<Curve>,
    /// Pixels of a saturation below the first stay as they are; from the second up they are edited in full.
    pub protect: Option<[f64; 2]>,
    /// Pixels over which the rectangle's edge fades.
    pub feather: f64,
    pub warp: Option<Warp>,
    pub almond: Option<Almond>,
    /// Colours by luma (0..1), linear between the stops: the painting takes exactly these.
    pub ramp: Option<Vec<(f64, DVec3)>>,
}

impl Default for Rule {
    fn default() -> Self {
        Rule {
            texture: String::new(), rect: None, hue: None, sat: None, val: None, protect: None, feather: 0.0, warp: None,
            almond: None, ramp: None,
        }
    }
}

/// `#rrggbb` as 0..1.
pub fn hex_rgb(c: &str) -> Result<DVec3> {
    let h = c.trim_start_matches('#');
    ensure!(h.len() >= 6 && h.is_ascii(), "'{c}': expected a colour #rrggbb");
    let at = |i: usize| anyhow::Ok(f64::from(u8::from_str_radix(&h[i..i + 2], 16)?) / 255.0);
    let rgb = || -> Result<DVec3> { Ok(DVec3::new(at(0)?, at(2)?, at(4)?)) };
    rgb().or_else(|_| bail!("'{c}': expected a colour #rrggbb"))
}

impl Rule {
    /// A `[[...recolor]]` table of the spec.
    pub fn read(t: &toml::Table) -> Result<Rule> {
        let t = Table::new(t, "recolor rule");
        let pairs = |v: &Value, key: &str| match v {
            Value::Array(a) => a.iter().map(|p| vector::<2>(p, format_args!("recolor {key}"))).collect(),
            _ => bail!("recolor {key}: expected [[from, to], ...]"),
        };
        let curve = |key: &str| {
            let read = |v: &Value| match v {
                Value::Array(_) => pairs(v, key).map(Curve::Through),
                v => number(v, format_args!("recolor {key}")).map(Curve::Times),
            };
            t.get(key).map(read).transpose()
        };
        let two = |t: &Table, k: &str| t.vec_req::<2>(k).map(DVec2::from);
        let ramp = |v: &Value| {
            let stop = |s: &Value| match s.as_array().map(Vec::as_slice) {
                Some([at, Value::String(c)]) => Ok((number(at, "recolor ramp")?, hex_rgb(c)?)),
                _ => bail!("recolor ramp: expected [[luma, \"#rrggbb\"], ...]"),
            };
            v.as_array().into_iter().flatten().map(stop).collect::<Result<Vec<_>>>()
        };
        let rule = Rule {
            texture: t.str_req("texture")?.to_owned(),
            rect: t.vec_opt("rect")?,
            hue: t.get("hue").map(|v| pairs(v, "hue")).transpose()?,
            sat: curve("sat")?,
            val: curve("val")?,
            protect: t.vec_opt("protect")?,
            feather: t.f64("feather", 0.0)?,
            warp: match t.table("warp")? {
                None => None,
                Some(w) => Some(Warp {
                    centre: two(&w, "centre")?,
                    radius: two(&w, "radius")?,
                    scale: DVec2::new(w.f64("sx", 1.0)?, w.f64("sy", 1.0)?),
                }),
            },
            almond: match t.table("almond")? {
                None => None,
                Some(a) => Some(Almond {
                    centre: two(&a, "centre")?,
                    half: two(&a, "half")?,
                    soft: a.f64("soft", 0.3)?,
                    tip: a.f64("tip", 1.7)?,
                }),
            },
            ramp: t.get("ramp").map(ramp).transpose()?,
        };
        ensure!(rule.hue.as_ref().is_none_or(|h| !h.is_empty()), "recolor hue: no pairs");
        ensure!(rule.ramp.as_ref().is_none_or(|r| !r.is_empty()), "recolor ramp: no stops");
        Ok(rule)
    }

    /// The rows and columns of the rectangle.
    fn area(&self, im: &RgbaImage) -> (Range<usize>, Range<usize>) {
        let (w, h) = (im.width() as usize, im.height() as usize);
        let [u0, v0, u1, v1] = self.rect.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        // a negative end counts from the far side, as an array's does
        let at = |s: f64, n: usize| {
            let i = (s * n as f64).round_ties_even() as i64;
            (if i < 0 { i + n as i64 } else { i }).clamp(0, n as i64) as usize
        };
        (at(v0, h)..at(v1, h), at(u0, w)..at(u1, w))
    }

    /// How much of the edit each pixel of the rectangle takes, from its place and its saturation.
    fn share(&self, x: usize, y: usize, [w, h]: [usize; 2], alpha: u8, sat: f64) -> f64 {
        let mut s = if alpha > 0 { 1.0 } else { 0.0 };
        if let Some([lo, hi]) = self.protect {
            s *= smooth((sat - lo) / (hi - lo).max(1e-6));
        }
        if self.feather > 0.0 {
            s *= smooth(y.min(h - 1 - y).min(x).min(w - 1 - x) as f64 / self.feather);
        }
        s
    }

    /// Every pixel of the rectangle mixed with what `edit` makes of its colour (and of its hue, saturation and value).
    fn over(&self, im: &mut RgbaImage, edit: impl Fn(DVec3, [f64; 3]) -> DVec3 + Sync) {
        let (rows, cols) = self.area(im);
        let size = [cols.len(), rows.len()];
        each_row(im, rows.clone(), |y, row| {
            for x in cols.clone() {
                let p = &mut row[x];
                let rgb = DVec3::new(p[0].into(), p[1].into(), p[2].into()) / 255.0;
                let hsv = rgb_to_hsv(rgb);
                let s = self.share(x - cols.start, y - rows.start, size, p[3], hsv[1]);
                let mixed = rgb * (1.0 - s) + edit(rgb, hsv) * s;
                (0..3).for_each(|c| p[c] = byte(mixed[c] * 255.0));
            }
        });
    }
}

/// Every row of the picture in `rows`, with its number.
fn each_row(im: &mut RgbaImage, rows: Range<usize>, edit: impl Fn(usize, &mut [[u8; 4]]) + Sync) {
    let w = im.width() as usize;
    let px = im.as_chunks_mut::<4>().0;
    px.par_chunks_mut(w.max(1)).enumerate().skip(rows.start).take(rows.len()).for_each(|(y, row)| edit(y, row));
}

fn byte(v: f64) -> u8 {
    (v + 0.5).clamp(0.0, 255.0) as u8
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Hue in degrees, saturation and value.
pub fn rgb_to_hsv(c: DVec3) -> [f64; 3] {
    let (hi, lo) = (c.x.max(c.y).max(c.z), c.x.min(c.y).min(c.z));
    let d = hi - lo;
    let h = if d <= 1e-9 {
        0.0
    } else if hi == c.x {
        py_mod((c.y - c.z) / d, 6.0)
    } else if hi == c.y {
        (c.z - c.x) / d + 2.0
    } else {
        (c.x - c.y) / d + 4.0
    };
    [py_mod(h * 60.0, 360.0), if hi > 1e-9 { d / hi } else { 0.0 }, hi]
}

pub fn hsv_to_rgb([h, s, v]: [f64; 3]) -> DVec3 {
    let h = py_mod(h, 360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let rgb = match h.floor() as i64 % 6 {
        0 => [c, x, 0.0],
        1 => [x, c, 0.0],
        2 => [0.0, c, x],
        3 => [0.0, x, c],
        4 => [x, 0.0, c],
        _ => [c, 0.0, x],
    };
    DVec3::from(rgb) + (v - c)
}

/// The hues' map as two rising lists, three turns of the circle long.
fn hue_table(pairs: &[[f64; 2]]) -> [Vec<f64>; 2] {
    let mut p = pairs.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let to: Vec<f64> = p.iter().map(|p| p[1].to_radians()).collect();
    // the target may cross 360: it is kept continuous
    let to: Vec<f64> = unwrap(&to).iter().map(|r| r * 180.0 / std::f64::consts::PI).collect();
    let thrice = |v: &[f64]| [-360.0, 0.0, 360.0].iter().flat_map(|t| v.iter().map(move |v| v + t)).collect();
    [thrice(&p.iter().map(|p| p[0]).collect::<Vec<_>>()), thrice(&to)]
}

/// A curve as two lists for looking up.
enum Lookup {
    Times(f64),
    Through([Vec<f64>; 2]),
}

impl Lookup {
    fn new(c: &Curve) -> Lookup {
        match c {
            Curve::Times(k) => Lookup::Times(*k),
            Curve::Through(p) => {
                let mut p = p.clone();
                p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
                Lookup::Through([p.iter().map(|p| p[0]).collect(), p.iter().map(|p| p[1]).collect()])
            }
        }
    }

    /// The curve at `x`, kept within 0..1.
    fn at(&self, x: f64) -> f64 {
        match self {
            Lookup::Times(k) => x * k,
            Lookup::Through([xs, ys]) => interp1(x, xs, ys),
        }
        .clamp(0.0, 1.0)
    }
}

fn recolour(im: &mut RgbaImage, r: &Rule) {
    if r.hue.is_none() && r.sat.is_none() && r.val.is_none() {
        return;
    }
    let hue = r.hue.as_deref().map(hue_table);
    let (sat, val) = (r.sat.as_ref().map(Lookup::new), r.val.as_ref().map(Lookup::new));
    r.over(im, |_, [h, s, v]| {
        hsv_to_rgb([
            hue.as_ref().map_or(h, |[from, to]| py_mod(interp1(h, from, to), 360.0)),
            sat.as_ref().map_or(s, |c| c.at(s)),
            val.as_ref().map_or(v, |c| c.at(v)),
        ])
    });
}

/// The picture at a place between pixels, its edge held.
fn sampled(im: &RgbaImage, p: DVec2) -> [f64; 4] {
    let last = DVec2::new(f64::from(im.width() - 1), f64::from(im.height() - 1));
    let p = p.clamp(DVec2::ZERO, last);
    let (lo, f) = (p.floor(), p - p.floor());
    let hi = (lo + 1.0).min(last);
    let at = |x: f64, y: f64| im.get_pixel(x as u32, y as u32).0.map(f64::from);
    let (a, b, c, d) = (at(lo.x, lo.y), at(hi.x, lo.y), at(lo.x, hi.y), at(hi.x, hi.y));
    std::array::from_fn(|i| {
        let (top, bottom) = (a[i] * (1.0 - f.x) + b[i] * f.x, c[i] * (1.0 - f.x) + d[i] * f.x);
        top * (1.0 - f.y) + bottom * f.y
    })
}

fn warp(im: &mut RgbaImage, w: &Warp) {
    let size = DVec2::new(im.width().into(), im.height().into());
    let c = w.centre * size;
    let r = (w.radius * size).max(DVec2::ONE);
    let from = im.clone();
    let span = |c: f64, r: f64, n: f64| ((c - r) as i64 - 1).max(0) as usize..((c + r) as i64 + 2).clamp(0, n as i64) as usize;
    let cols = span(c.x, r.x, size.x);
    each_row(im, span(c.y, r.y, size.y), |y, row| {
        for x in cols.clone() {
            let d = DVec2::new(x as f64, y as f64) - c;
            let k = 1.0 - smooth((d.x / r.x).hypot(d.y / r.y));
            let local = 1.0 + (w.scale - 1.0) * k;
            row[x] = sampled(&from, c + d / local).map(byte);
        }
    });
}

fn almond(im: &mut RgbaImage, a: &Almond, rule: &Rule) {
    let size = DVec2::new(im.width().into(), im.height().into());
    let (rows, cols) = rule.area(im);
    each_row(im, rows, |y, row| {
        for x in cols.clone() {
            let p = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
            let u = ((p.y - a.centre.y * size.y) / (a.half.y * size.y).max(1.0)).abs();
            let half = (a.half.x * size.x * (1.0 - u.min(1.0).powf(a.tip))).max(1e-3);
            let out = if u >= 1.0 { 2.0 } else { (p.x - a.centre.x * size.x).abs() / half };
            let keep = 1.0 - smooth((out - (1.0 - a.soft)) / a.soft.max(1e-3));
            row[x][3] = byte(f64::from(row[x][3]) * keep);
        }
    });
}

/// The picture with the rules' edits, one after another.
pub fn recolor(im: &RgbaImage, rules: &[Rule]) -> RgbaImage {
    let mut out = im.clone();
    for r in rules {
        if let Some(stops) = &r.ramp {
            let mut stops = stops.clone();
            stops.sort_by(|a, b| a.0.total_cmp(&b.0));
            let at: Vec<f64> = stops.iter().map(|s| s.0).collect();
            let to: [Vec<f64>; 3] = std::array::from_fn(|c| stops.iter().map(|s| s.1[c]).collect());
            r.over(&mut out, |rgb, _| {
                let luma = rgb.x * 0.299 + rgb.y * 0.587 + rgb.z * 0.114;
                DVec3::from(std::array::from_fn(|c| interp1(luma, &at, &to[c])))
            });
            continue;
        }
        recolour(&mut out, r);
        if let Some(w) = &r.warp {
            warp(&mut out, w);
        }
        if let Some(a) = &r.almond {
            almond(&mut out, a, r);
        }
    }
    out
}
