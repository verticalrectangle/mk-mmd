//! Pictures painted on.
//!
//! `laid(img, colour, a)`: `img + (colour - img) * a[..., None]`: `colour` (one, or a picture of them) laid over a picture
//! (h, w, n) or a row of pixels (h, n), as thick as `a` (h, w), (h, 1) or (h,) says.
//! `eight_bits(rgb, noise=None)`: a picture (h, w, 3) of numbers 0..1 as (h, w, 4) whole ones 0..255, opaque: rounded, or
//! with `noise` (h, w, 1) of 0..1 added and cut.
//! `d, s, total = along(u, v, pts)`: how far each place (u, v) lies from the line through `pts` (k, 2), how far along it, and
//! how long the line is.

use super::*;
use rayon::prelude::*;

pub const WORDS: &[Word] = &[("laid", laid), ("eight_bits", eight_bits), ("along", along)];

fn laid(c: &Call) -> Res<Value> {
    c.only(&["img", "colour", "a"])?;
    let (img, colour, a) = (array(c, 0, "img")?, array(c, 1, "colour")?, array(c, 2, "a")?);
    let [lead @ .., n] = img.shape() else { return Err(value_error("img: a picture (h, w, n) is needed")) };
    let (n, a) = (*n, a.spread(lead)?);
    if colour.size() != n && colour.shape() != img.shape() {
        return Err(value_error(format!("colours {:?} do not lie over {:?}", colour.shape(), img.shape())));
    }
    let (one, colour, a) = (colour.size() == n, colour.to_floats(), a.to_floats());
    let mut out = img.to_floats();
    out.par_chunks_mut(n.max(1)).zip(&a).enumerate().with_min_len(4096).filter(|(_, (_, a))| **a != 0.0).for_each(|(i, (p, a))| {
        let colour = if one { &colour[..] } else { &colour[i * n..] };
        p.iter_mut().zip(colour).for_each(|(x, c)| *x += (c - *x) * a);
    });
    Ok(Array::floats(out, img.shape()).value())
}

fn eight_bits(c: &Call) -> Res<Value> {
    c.only(&["rgb", "noise"])?;
    let rgb = array(c, 0, "rgb")?;
    let noise = c.get(1, "noise").filter(|n| !n.is_none()).map(|n| Array::of(n).map(|n| n.to_floats())).transpose()?;
    let &[h, w, 3] = rgb.shape() else { return Err(value_error(format!("rgb: a picture (h, w, 3) is needed, not {:?}", rgb.shape()))) };
    let v = rgb.to_floats();
    if noise.as_ref().is_some_and(|n| n.len() != h * w) {
        return Err(value_error(format!("noise: one number for each of {h} x {w} pixels is needed")));
    }
    let pixel = |(i, p): (usize, &[f64; 3])| {
        let [r, g, b] = p.map(|x| match &noise {
            None => (x.clamp(0.0, 1.0) * 255.0).round_ties_even() as i64,
            Some(n) => (x * 255.0 + n[i]).clamp(0.0, 255.0) as i64,
        });
        [r, g, b, 255]
    };
    let out: Vec<[i64; 4]> = v.as_chunks::<3>().0.par_iter().enumerate().with_min_len(16384).map(pixel).collect();
    Ok(Array::ints(out.into_flattened(), &[h, w, 4]).value())
}

fn along(c: &Call) -> Res<Value> {
    c.only(&["u", "v", "pts"])?;
    let (u, v, pts) = (array(c, 0, "u")?, array(c, 1, "v")?, rows::<2>(c, 2, "pts")?);
    if u.shape() != v.shape() {
        return Err(value_error(format!("u is {:?}, v {:?}", u.shape(), v.shape())));
    }
    let mut total = 0.0;
    let pieces: Vec<_> = pts.windows(2).filter_map(|p| {
        let (a, d) = (p[0], [p[1][0] - p[0][0], p[1][1] - p[0][1]]);
        let long = d[0].hypot(d[1]);
        let from = total;
        (long >= 1e-9).then(|| { total += long; (a, d, long, from) })
    }).collect();
    let near = |(u, v): (&f64, &f64)| {
        let (mut best, mut at) = (f64::INFINITY, 0.0);
        for (a, d, long, from) in &pieces {
            let t = (((u - a[0]) * d[0] + (v - a[1]) * d[1]) / (long * long)).clamp(0.0, 1.0);
            let far = (u - a[0] - t * d[0]).hypot(v - a[1] - t * d[1]);
            if far < best {
                (best, at) = (far, from + t * long);
            }
        }
        (best, at)
    };
    let (x, y) = (u.to_floats(), v.to_floats());
    let (d, s): (Vec<f64>, Vec<f64>) = x.par_iter().zip(&y).with_min_len(4096).map(near).unzip();
    Ok(Value::tuple(vec![Array::floats(d, u.shape()).value(), Array::floats(s, u.shape()).value(), total.into()]))
}
