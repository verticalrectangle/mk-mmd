//! What lies on what: the outline round points, heights over a grid.
//!
//! `h = hull_half(points, order)`: of points (n, 2) in an order along one axis, the places of those a taut line under them
//! touches (Andrew's monotone chain; over them for the order turned round).
//! `H = heights(corners, x0, y0, n, step)`: the highest z of triangles (m, 3, 3) over each cell of an n x n grid from (x0, y0),
//! the first index along x; -inf where there is none. The triangles are sampled at half a step or closer.
//! `H = bowls(H, step, span, up)`: H with a bowl of curvature radius `span`, a `span` wide, set on every cell: how high (`up`: how
//! low, the bowls upside down) they reach.

use super::*;
use rayon::prelude::*;

pub const WORDS: &[Word] = &[("bowls", bowls), ("heights", heights), ("hull_half", hull_half)];

fn hull_half(c: &Call) -> Res<Value> {
    c.only(&["points", "order"])?;
    let (p, order) = (rows::<2>(c, 0, "points")?, array(c, 1, "order")?.to_ints());
    let mut h: Vec<i64> = Vec::new();
    for i in order {
        let q = *p.get(i as usize).ok_or_else(|| value_error(format!("order: there is no point {i}")))?;
        while let [.., a, b] = h[..] {
            let (a, b) = (p[a as usize], p[b as usize]);
            if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) > 0.0 {
                break;
            }
            h.pop();
        }
        h.push(i);
    }
    Ok(of_ints(h))
}

fn heights(c: &Call) -> Res<Value> {
    c.only(&["corners", "x0", "y0", "n", "step"])?;
    let corners = points(c, 0, "corners")?;
    let [x0, y0, step] = [(1, "x0"), (2, "y0"), (4, "step")].map(|(i, name)| c.need(i, name).and_then(|v| v.need_number(name)));
    let (x0, y0, step, n) = (x0?, y0?, step?, c.need(3, "n")?.need_whole("n")?.max(0) as usize);
    let mut high = vec![f64::NEG_INFINITY; n * n];
    for &[a, b, d] in corners.as_chunks::<3>().0 {
        let edge = [(a, d), (b, a), (d, b)].map(|(p, q)| p.truncate().distance(q.truncate())).into_iter().fold(0.0, f64::max);
        let k = (edge / (0.5 * step)).ceil().clamp(1.0, 64.0) as usize;
        for i in 0..=k {
            for j in 0..=k - i {
                let (w1, w2) = (i as f64 / k as f64, j as f64 / k as f64);
                let p = a * (1.0 - w1 - w2) + b * w1 + d * w2;
                let (x, y) = (((p.x - x0) / step + 0.5).floor(), ((p.y - y0) / step + 0.5).floor());
                if x >= 0.0 && x < n as f64 && y >= 0.0 && y < n as f64 {
                    let to = &mut high[x as usize * n + y as usize];
                    *to = to.max(p.z);
                }
            }
        }
    }
    Ok(Array::floats(high, &[n, n]).value())
}

fn bowls(c: &Call) -> Res<Value> {
    c.only(&["heights", "step", "span", "up"])?;
    let a = array(c, 0, "heights")?;
    let &[rows, columns] = a.shape() else { return Err(value_error(format!("heights: a grid is needed, not {:?}", a.shape()))) };
    let (step, span) = (c.need(1, "step")?.need_number("step")?, c.need(2, "span")?.need_number("span")?);
    let sign = if flag(c, 3, "up")? { -1.0 } else { 1.0 };
    let from = a.to_floats();
    let k = ((span / step) as i64).max(1);
    let reach = (k as f64 * step).powi(2);
    let mut dents = Vec::new();
    for di in -k..=k {
        for dj in -k..=k {
            let d2 = (di * di + dj * dj) as f64 * step * step;
            if d2 <= reach {
                dents.push((di, dj, sign * d2 / (2.0 * span)));
            }
        }
    }
    let mut out = vec![-sign * f64::INFINITY; rows * columns];
    out.par_chunks_mut(columns.max(1)).enumerate().for_each(|(i, to)| {
        for (di, dj, dent) in &dents {
            let at = i as i64 + di;
            if !(0..rows as i64).contains(&at) {
                continue;
            }
            let row = &from[at as usize * columns..][..columns];
            let (first, last) = ((-dj).max(0) as usize, (columns as i64 - dj.max(&0)).max(0) as usize);
            for j in first..last {
                let h = row[(j as i64 + dj) as usize];
                if h.is_finite() {
                    let h = h - dent;
                    to[j] = if sign > 0.0 { to[j].max(h) } else { to[j].min(h) };
                }
            }
        }
    });
    Ok(Array::floats(out, &[rows, columns]).value())
}
