//! Grey and colour pictures for the character maker's files: what they ask of Pillow in the Python.
//!
//! - `picture(array)`: a picture of 8 bits (h, w) or (h, w, c), or of floats (h, w); `picture((w, h))`: a black grey one.
//! - `p.pixels()`: its array; `p.width`, `p.height`.
//! - `p.resize((w, h), "lanczos", box=(x0, y0, x1, y1))`, also `"box"`: Pillow's filters, in its arithmetic.
//! - `p.paste(other, (x, y))`; `p.line(points, fill=255, width=3, joint="curve")`; `p.ellipse((x0, y0, x1, y1), fill=255)`.
//!   Straight lines are Pillow's to the pixel; where a round line turns, one or two pixels of its edge may differ.

use crate::lang::array::Kind;
use crate::lang::{Array, Call, Handle, Res, Value, type_error, value_error};
use glam::{DVec2, dvec2};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, MutexGuard};

pub(super) const WORDS: &[&str] = &["picture"];
pub(super) const MEMBERS: &[&str] = &["ellipse", "height", "line", "paste", "pixels", "resize", "width"];
pub(super) const KIND: &str = "picture";

#[derive(Debug, Clone, PartialEq)]
enum Pixels {
    Bytes(Vec<u8>),
    Floats(Vec<f32>),
}

#[derive(Debug, Clone)]
pub(super) struct Picture {
    size: [usize; 2],
    /// Values a pixel.
    bands: usize,
    pixels: Pixels,
}

type Held = Mutex<Picture>;

fn held(p: &Held) -> MutexGuard<'_, Picture> {
    p.lock().unwrap_or_else(|e| e.into_inner())
}

fn value(p: Picture) -> Value {
    Handle::new(KIND, super::NEXT.fetch_add(1, super::Ordering::Relaxed), Arc::new(Held::new(p))).into()
}

#[derive(Clone, Copy)]
enum Filter {
    Box,
    Lanczos,
}

impl Filter {
    fn reach(self) -> f64 {
        match self {
            Filter::Box => 0.5,
            Filter::Lanczos => 3.0,
        }
    }

    fn at(self, x: f64) -> f64 {
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * PI).sin() / (x * PI) };
        match self {
            Filter::Box if x > -0.5 && x <= 0.5 => 1.0,
            Filter::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            _ => 0.0,
        }
    }
}

/// For every new pixel along one axis: the first old one it takes from, and their shares.
fn shares(filter: Filter, from: usize, (lo, hi): (f64, f64), to: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = (hi - lo) / to as f64;
    let wide = scale.max(1.0);
    let reach = filter.reach() * wide;
    (0..to)
        .map(|i| {
            let center = lo + (i as f64 + 0.5) * scale;
            let first = (center - reach + 0.5).max(0.0) as usize;
            let last = ((center + reach + 0.5).max(0.0) as usize).min(from);
            let mut w: Vec<f64> = (first..last).map(|x| filter.at((x as f64 - center + 0.5) / wide)).collect();
            let sum: f64 = w.iter().sum();
            if sum != 0.0 {
                w.iter_mut().for_each(|w| *w /= sum);
            }
            (first, w)
        })
        .collect()
}

/// A kind of pixel value and how it is mixed.
trait Level: Copy + Default + Send + Sync {
    /// A share as it is multiplied with, and the sum it goes into.
    type Share: Copy + Send + Sync;
    fn share(w: f64) -> Self::Share;
    fn mix(taken: impl Iterator<Item = (Self, Self::Share)>) -> Self;
}

impl Level for u8 {
    type Share = i32;
    fn share(w: f64) -> i32 {
        (w * (1 << 22) as f64 + 0.5f64.copysign(w)) as i32
    }
    fn mix(taken: impl Iterator<Item = (u8, i32)>) -> u8 {
        (taken.fold(1i64 << 21, |s, (v, w)| s + v as i64 * w as i64) >> 22).clamp(0, 255) as u8
    }
}

impl Level for f32 {
    type Share = f64;
    fn share(w: f64) -> f64 {
        w
    }
    fn mix(taken: impl Iterator<Item = (f32, f64)>) -> f32 {
        taken.fold(0.0, |s, (v, w)| s + v as f64 * w) as f32
    }
}

/// First along the rows, then down the columns, a pass that changes nothing left out.
fn resized<T: Level>(pixels: &[T], [w, h]: [usize; 2], bands: usize, filter: Filter, b: [f64; 4], [to_w, to_h]: [usize; 2]) -> Vec<T> {
    let of = |s: Vec<(usize, Vec<f64>)>| -> Vec<(usize, Vec<T::Share>)> { s.into_iter().map(|(at, w)| (at, w.into_iter().map(T::share).collect())).collect() };
    let whole = |from: usize, lo: f64, hi: f64, to: usize| from == to && lo == 0.0 && hi == from as f64;
    let mut out: Vec<T>;
    let mut rows = pixels;
    if !whole(w, b[0], b[2], to_w) {
        let along = of(shares(filter, w, (b[0], b[2]), to_w));
        out = vec![T::default(); to_w * h * bands];
        out.par_chunks_mut(to_w * bands).zip(pixels.par_chunks(w * bands)).for_each(|(to, from)| {
            for (to, (first, share)) in to.chunks_exact_mut(bands).zip(&along) {
                for (c, to) in to.iter_mut().enumerate() {
                    *to = T::mix(share.iter().enumerate().map(|(i, w)| (from[(first + i) * bands + c], *w)));
                }
            }
        });
        rows = &out;
    }
    if whole(h, b[1], b[3], to_h) {
        return rows.to_vec();
    }
    let down = of(shares(filter, h, (b[1], b[3]), to_h));
    let row = to_w * bands;
    let mut last = vec![T::default(); row * to_h];
    last.par_chunks_mut(row).zip(&down).for_each(|(to, (first, share))| {
        for (x, to) in to.iter_mut().enumerate() {
            *to = T::mix(share.iter().enumerate().map(|(i, w)| (rows[(first + i) * row + x], *w)));
        }
    });
    last
}

/// The nearest whole number, a half away from nothing.
fn away(v: f64) -> i64 {
    v.round() as i64
}

/// The nearest whole number, a half toward nothing.
fn toward(v: f64) -> i64 {
    ((v.abs() - 0.5).ceil()).copysign(v) as i64
}

impl Picture {
    fn of(v: &Value) -> Res<Picture> {
        if let Value::Tuple(_) = v {
            let [w, h] = v.point::<2>("size")?.map(|n| n as usize);
            return Ok(Picture { size: [w, h], bands: 1, pixels: Pixels::Bytes(vec![0; w * h]) });
        }
        let a = Array::of(v)?;
        let (h, w, bands) = match *a.shape() {
            [h, w] => (h, w, 1),
            [h, w, c] => (h, w, c),
            _ => return Err(value_error(format!("a picture is (h, w) or (h, w, bands), not {:?}", a.shape()))),
        };
        let pixels = match a.kind() {
            Kind::Float => Pixels::Floats(a.to_floats().into_iter().map(|v| v as f32).collect()),
            _ => Pixels::Bytes(a.to_ints().into_iter().map(|v| v.clamp(0, 255) as u8).collect()),
        };
        Ok(Picture { size: [w, h], bands, pixels })
    }

    fn array(&self) -> Array {
        let [w, h] = self.size;
        let shape: &[usize] = if self.bands == 1 { &[h, w] } else { &[h, w, self.bands] };
        match &self.pixels {
            Pixels::Bytes(p) => Array::ints(p.iter().map(|v| *v as i64).collect(), shape),
            Pixels::Floats(p) => Array::floats(p.iter().map(|v| *v as f64).collect(), shape),
        }
    }

    fn resize(&self, to: [usize; 2], filter: Filter, area: [f64; 4]) -> Picture {
        let pixels = match &self.pixels {
            Pixels::Bytes(p) => Pixels::Bytes(resized(p, self.size, self.bands, filter, area, to)),
            Pixels::Floats(p) => Pixels::Floats(resized(p, self.size, self.bands, filter, area, to)),
        };
        Picture { size: to, bands: self.bands, pixels }
    }

    /// Sets the pixels whose centres `inside` holds, looking no farther than the rectangle.
    fn fill(&mut self, lo: DVec2, hi: DVec2, ink: u8, inside: impl Fn(DVec2) -> bool) {
        let ([w, h], bands) = (self.size, self.bands);
        let Pixels::Bytes(p) = &mut self.pixels else { return };
        for y in lo.y.floor().max(0.0) as usize..(hi.y.ceil() + 1.0).clamp(0.0, h as f64) as usize {
            for x in lo.x.floor().max(0.0) as usize..(hi.x.ceil() + 1.0).clamp(0.0, w as f64) as usize {
                if inside(dvec2(x as f64, y as f64)) {
                    p[(y * w + x) * bands..][..bands].fill(ink);
                }
            }
        }
    }

    /// The pixels of a row from one to another, both among them.
    fn row(&mut self, y: i64, from: i64, to: i64, ink: u8) {
        let ([w, h], bands) = (self.size, self.bands);
        let Pixels::Bytes(p) = &mut self.pixels else { return };
        let (from, to) = (from.max(0), to.min(w as i64 - 1));
        if (0..h as i64).contains(&y) && from <= to {
            p[(y as usize * w + from as usize) * bands..(y as usize * w + to as usize + 1) * bands].fill(ink);
        }
    }

    /// A line one pixel wide.
    fn thin(&mut self, mut a: [i64; 2], b: [i64; 2], ink: u8) {
        let d = [b[0] - a[0], b[1] - a[1]];
        let long = usize::from(d[0].abs() <= d[1].abs());
        let (steps, side) = (d[long].abs(), d[1 - long].abs());
        let way = d.map(|d| if d < 0 { -1 } else { 1 });
        let mut over = 2 * side - steps;
        for _ in 0..=steps {
            self.row(a[1], a[0], a[0], ink);
            if over >= 0 && side > 0 {
                a[1 - long] += way[1 - long];
                over -= 2 * steps;
            }
            over += 2 * side;
            a[long] += way[long];
        }
    }

    /// Four corners filled as Pillow fills them: row by row between its edges, which it follows in 32 bits.
    fn quad(&mut self, corner: [[i64; 2]; 4], ink: u8) {
        struct Edge {
            top: i64,
            end: i64,
            from: [i64; 2],
            lean: f32,
        }
        impl Edge {
            fn at(&self, y: i64) -> f32 {
                (y - self.from[1]) as f32 * self.lean + self.from[0] as f32
            }
        }
        let mut edges: Vec<Edge> = Vec::with_capacity(4);
        for (i, a) in corner.into_iter().enumerate() {
            let b = corner[(i + 1) % 4];
            if a[1] == b[1] {
                self.row(a[1], a[0].min(b[0]), a[0].max(b[0]), ink);
            } else {
                let lean = ((b[0] - a[0]) as f64 / (b[1] - a[1]) as f64) as f32;
                edges.push(Edge { top: a[1].min(b[1]), end: a[1].max(b[1]), from: a, lean });
            }
        }
        let (top, last) = (corner.iter().map(|c| c[1]).min().unwrap(), corner.iter().map(|c| c[1]).max().unwrap());
        let last = last.min(self.size[1] as i64);
        for y in top.max(0)..=last {
            let mut at: Vec<f32> = Vec::with_capacity(8);
            for (i, e) in edges.iter().enumerate().filter(|(_, e)| (e.top..=e.end).contains(&y)) {
                let x = e.at(y);
                at.push(x);
                if y == e.end && y < last {
                    at.push(x);
                } else if e.lean != 0.0 && at.len() % 2 == 1 && x.round() == x {
                    // where two edges make a corner the row reaches as far as the next one does
                    let Some(k) = edges[..i].iter().position(|o| (e.lean > 0.0) == (o.lean > 0.0) && o.lean != 0.0 && o.at(y) == x) else { continue };
                    let next = if y == last { y - 1 } else { y + 1 };
                    let (p, q) = (e.at(next), edges[k].at(next));
                    let reach = match (y == e.end, e.lean > 0.0) {
                        (true, true) => p.max(q) + 1.0,
                        (true, false) => p.min(q) - 1.0,
                        (false, true) => p.min(q),
                        (false, false) => p.max(q) + 1.0,
                    };
                    if at.len() <= k {
                        at.resize(k + 1, 0.0);
                    }
                    at[k] = reach;
                }
            }
            at.sort_by(f32::total_cmp);
            let mut done = 0;
            for &[from, to] in at.as_chunks::<2>().0 {
                let (from, to) = (away(from as f64).max(done), toward(to as f64));
                if to >= from {
                    self.row(y, from, to, ink);
                    done = to + 1;
                }
            }
        }
    }

    /// A line between two points, `width` pixels wide.
    fn stroke(&mut self, a: DVec2, b: DVec2, ink: u8, width: i64) {
        // from whole pixel to whole pixel
        let ([ax, ay], [bx, by]) = ([a.x as i64, a.y as i64], [b.x as i64, b.y as i64]);
        if width <= 1 || (ax, ay) == (bx, by) {
            return self.thin([ax, ay], [bx, by], ink);
        }
        let (dx, dy) = ((bx - ax) as f64, (by - ay) as f64);
        let (half, long) = ((width - 1) as f64 / 2.0, dx.hypot(dy));
        let (less, more) = (toward(half) as f64 / long, away(half) as f64 / long);
        let ([lx, mx], [ly, my]) = ([less, more].map(|r| toward(r * dy)), [less, more].map(|r| away(r * dx)));
        self.quad([[ax - lx, ay + my], [bx - lx, by + my], [bx + mx, by - ly], [ax + mx, ay - ly]], ink);
    }

    fn line(&mut self, points: &[DVec2], ink: u8, width: i64, round: bool) {
        for s in points.windows(2) {
            self.stroke(s[0], s[1], ink, width);
        }
        if !round || width <= 4 {
            return;
        }
        // where it turns, a slice of a disc over the gap
        let reach = width as f64 / 2.0 - 1.0;
        for s in points.windows(3) {
            let [a, b] = [s[1] - s[0], s[2] - s[1]].map(|d| d.x.atan2(-d.y).to_degrees().rem_euclid(360.0));
            if a == b {
                continue;
            }
            let left = (b > a && b - 180.0 > a) || (b < a && b + 180.0 > a);
            let (from, to) = if left { (b, a) } else { (a + 180.0, b + 180.0) };
            let [u, v] = [from, to].map(|q| DVec2::from_angle(q.to_radians()));
            let wide = (to - from).rem_euclid(360.0) > 180.0;
            let (lo, hi) = ((s[1] - reach).trunc(), (s[1] + reach).trunc());
            let (center, size) = (0.5 * (lo + hi), 0.5 * (hi - lo) + 0.5);
            self.fill(lo, hi, ink, |p| {
                let q = p - center;
                let (past, before) = (u.perp_dot(q) >= -0.25, v.perp_dot(q) <= 0.25);
                (q / size).length_squared() <= 1.0 && if wide { past || before } else { past && before }
            });
            if width > 8 {
                let end = |q: f64| {
                    let d = reach * DVec2::from_angle((q + if left { 0.0 } else { 180.0 }).to_radians());
                    s[1] + DVec2::new(if d.x > 0.0 { d.x.floor() } else { d.x.ceil() }, if d.y > 0.0 { d.y.floor() } else { d.y.ceil() })
                };
                self.stroke(end(a), s[1], ink, 3);
                self.stroke(s[1], end(b), ink, 3);
            }
        }
    }

    fn ellipse(&mut self, [x0, y0, x1, y1]: [f64; 4], ink: u8) {
        let (lo, hi) = (dvec2(x0, y0).trunc(), dvec2(x1, y1).trunc());
        let (center, reach) = (0.5 * (lo + hi), 0.5 * (hi - lo) + 0.5);
        self.fill(lo, hi, ink, |p| ((p - center) / reach).length_squared() <= 1.0);
    }

    fn paste(&mut self, other: &Picture, at: [i64; 2]) -> Res<()> {
        let (Pixels::Bytes(to), Pixels::Bytes(from), true) = (&mut self.pixels, &other.pixels, self.bands == other.bands) else {
            return Err(type_error("paste: both pictures must be of 8 bits and of as many bands"));
        };
        let (w, b) = (self.size[0] as i64, self.bands);
        for y in (0..other.size[1] as i64).filter(|y| (0..self.size[1] as i64).contains(&(y + at[1]))) {
            for x in (0..other.size[0] as i64).filter(|x| (0..w).contains(&(x + at[0]))) {
                let (i, j) = (((y + at[1]) * w + x + at[0]) as usize * b, (y as usize * other.size[0] + x as usize) * b);
                to[i..i + b].copy_from_slice(&from[j..j + b]);
            }
        }
        Ok(())
    }
}

pub(super) fn word(call: &Call) -> Res<Value> {
    call.only(&["of"])?;
    Ok(value(Picture::of(call.need(0, "of")?)?))
}

pub(super) fn attr(of: &Handle, name: &str) -> Option<Value> {
    let p = held(of.of::<Held>()?);
    match name {
        "width" => Some(Value::Int(p.size[0] as i64)),
        "height" => Some(Value::Int(p.size[1] as i64)),
        _ => None,
    }
}

pub(super) fn method(of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
    let Some(p) = of.of::<Held>() else { return Ok(None) };
    let ink = |i: usize| -> Res<u8> { Ok(call.need(i, "fill")?.need_whole("fill")?.clamp(0, 255) as u8) };
    match name {
        "pixels" => return Ok(Some(held(p).array().value())),
        "resize" => {
            call.only(&["size", "filter", "box"])?;
            let to = call.need(0, "size")?.point::<2>("size")?.map(|n| n as usize);
            let filter = match call.need(1, "filter")?.need_str("filter")? {
                "box" => Filter::Box,
                "lanczos" => Filter::Lanczos,
                f => return Err(value_error(format!("filter {f:?} is none of box, lanczos"))),
            };
            let from = held(p).clone();
            let whole = [0.0, 0.0, from.size[0] as f64, from.size[1] as f64];
            let area = call.get(2, "box").filter(|b| !b.is_none()).map_or(Ok(whole), |b| b.point::<4>("box"))?;
            if to.contains(&0) || !(area[0] >= 0.0 && area[1] >= 0.0 && area[2] <= whole[2] && area[3] <= whole[3] && area[0] < area[2] && area[1] < area[3]) {
                return Err(value_error(format!("resize to {to:?} from {area:?} of a picture of {:?}", from.size)));
            }
            return Ok(Some(value(from.resize(to, filter, area))));
        }
        "paste" => {
            call.only(&["picture", "at"])?;
            let other = match call.need(0, "picture")? {
                Value::Host(h) => h.of::<Held>(),
                _ => None,
            };
            let other = held(other.ok_or_else(|| type_error("paste: a picture is needed"))?).clone();
            of.changes();
            held(p).paste(&other, call.need(1, "at")?.point::<2>("at")?.map(|v| v as i64))?;
        }
        "line" => {
            call.only(&["points", "fill", "width", "joint"])?;
            let points = call.need(0, "points")?.items()?.iter().map(|p| Ok(DVec2::from_array(p.point::<2>("points")?))).collect::<Res<Vec<_>>>()?;
            let round = call.get(3, "joint").is_some_and(|j| j.str() == Some("curve"));
            of.changes();
            held(p).line(&points, ink(1)?, call.number(2, "width", 1.0)? as i64, round);
        }
        "ellipse" => {
            call.only(&["box", "fill"])?;
            of.changes();
            held(p).ellipse(call.need(0, "box")?.point::<4>("box")?, ink(1)?);
        }
        _ => return Ok(None),
    }
    Ok(Some(Value::None))
}
