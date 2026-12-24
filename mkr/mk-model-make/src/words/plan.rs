//! Points, outlines and height fields in a plan.
//!
//! - `in_outline(p, poly)`: whether points (n, 2) lie inside a closed outline (k, 2). `outline_distance(p, poly)`: how far
//!   they are from it.
//! - `nearest_place(p, q)`: for each point (n, 2) which of the points `q` (k, 2) is nearest, the first of equal ones.
//! - `leaves_field(at, way, phi, ts, field, corner, step, low)`: rays from `at` (x, y, z) in the upright plane along `way`
//!   (2,), risen by each of `phi`: the last of the lengths `ts` up to which a ray stays above `low` and under a height
//!   field (nx, ny) whose first place lies at `corner` and the next ones every `step`; 0 where it starts outside.

use super::*;
use rayon::prelude::*;

pub const WORDS: &[Word] =
    &[("in_outline", in_outline), ("outline_distance", outline_distance), ("nearest_place", nearest_place), ("leaves_field", leaves_field)];

fn in_outline(c: &Call) -> Res<Value> {
    c.only(&["p", "poly"])?;
    let (p, poly) = (rows::<2>(c, 0, "p")?, rows::<2>(c, 1, "poly")?);
    let inside = |[x, y]: &[f64; 2]| {
        let mut odd = false;
        for (i, a) in poly.iter().enumerate() {
            let b = poly[(i + 1) % poly.len()];
            if (a[1] > *y) != (b[1] > *y) && *x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
                odd = !odd;
            }
        }
        odd
    };
    let out: Vec<bool> = p.par_iter().with_min_len(256).map(inside).collect();
    let n = [out.len()];
    Ok(Array::from(out, &n).value())
}

fn outline_distance(c: &Call) -> Res<Value> {
    c.only(&["p", "poly"])?;
    let (p, poly) = (rows::<2>(c, 0, "p")?, rows::<2>(c, 1, "poly")?);
    let edges: Vec<_> = poly.iter().enumerate().map(|(i, a)| {
        let b = poly[(i + 1) % poly.len()];
        let e = [b[0] - a[0], b[1] - a[1]];
        (*a, e, (e[0] * e[0] + e[1] * e[1]).max(1e-18))
    }).collect();
    let far = |p: &[f64; 2]| {
        edges.iter().map(|(a, e, long)| {
            let t = (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / long).clamp(0.0, 1.0);
            let d = [p[0] - (a[0] + t * e[0]), p[1] - (a[1] + t * e[1])];
            (d[0] * d[0] + d[1] * d[1]).sqrt()
        }).fold(f64::INFINITY, f64::min)
    };
    Ok(of_floats(p.par_iter().with_min_len(256).map(far).collect()))
}

fn nearest_place(c: &Call) -> Res<Value> {
    c.only(&["p", "q"])?;
    let (p, q) = (rows::<2>(c, 0, "p")?, rows::<2>(c, 1, "q")?);
    if q.is_empty() {
        return Err(value_error("q: there is no point to be near to"));
    }
    let near = |p: &[f64; 2]| {
        let (mut best, mut at) = (f64::INFINITY, 0);
        for (i, q) in q.iter().enumerate() {
            let d = [p[0] - q[0], p[1] - q[1]];
            let d = d[0] * d[0] + d[1] * d[1];
            if d < best {
                (best, at) = (d, i as i64);
            }
        }
        at
    };
    Ok(of_ints(p.par_iter().with_min_len(1024).map(near).collect()))
}

fn leaves_field(c: &Call) -> Res<Value> {
    c.only(&["at", "way", "phi", "ts", "field", "corner", "step", "low"])?;
    let [x, y, z] = c.need(0, "at")?.point::<3>("at")?;
    let way = c.need(1, "way")?.point::<2>("way")?;
    let (phi, ts, field) = (floats(c, 2, "phi")?, floats(c, 3, "ts")?, array(c, 4, "field")?);
    let corner = c.need(5, "corner")?.point::<2>("corner")?;
    let (step, low) = (c.need(6, "step")?.need_number("step")?, c.need(7, "low")?.need_number("low")?);
    let &[nx, ny] = field.shape() else { return Err(value_error("field: heights (nx, ny) are needed")) };
    let heights = field.to_floats();
    if heights.is_empty() {
        return Err(value_error("field: it has no places"));
    }
    let place = |v: f64, from: f64, n: usize| ((v - from) / step).round_ties_even().clamp(0.0, (n - 1) as f64) as usize;
    let last = |phi: &f64| {
        let (cos, sin) = (phi.cos(), phi.sin());
        let inside = |t: &&f64| {
            let (r, z) = (**t * cos, z + **t * sin);
            z >= low && z <= heights[place(x + r * way[0], corner[0], nx) * ny + place(y + r * way[1], corner[1], ny)]
        };
        ts.iter().take_while(inside).last().copied().unwrap_or(0.0)
    };
    Ok(of_floats(phi.par_iter().with_min_len(32).map(last).collect()))
}
