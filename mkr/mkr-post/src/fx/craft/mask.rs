//! Coverages of letters and paper worked out once a piece, before the GPU paints it, as OpenCV works them out: a letter
//! turned, a shape grown, its holes filled, its narrow bays closed, a blur, an outline cut with scissors.

use mk_base::np::rint;
use mk_base::stickers::aa;
use mk_base::text::draw::Plane;
use rayon::prelude::*;

use super::super::{cut, cv, figure};

/// `m` over `on`, the larger of both, its first pixel at (x, y) rounded.
pub fn paste(on: &mut Plane, m: &Plane, x: f64, y: f64) {
    over(on.w, on.h, m, x, y, |i, v| on.data[i] = on.data[i].max(v));
}

/// Each pixel of `m`, its first at (x, y) rounded, that lies in a plane of w x h: its place there and its value.
pub fn over(w: usize, h: usize, m: &Plane, x: f64, y: f64, mut see: impl FnMut(usize, f32)) {
    let (x, y) = (rint(x) as i64, rint(y) as i64);
    let (x0, x1) = (x.max(0), (x + m.w as i64).min(w as i64));
    for v in y.max(0)..(y + m.h as i64).min(h as i64) {
        for u in x0..x1 {
            see(v as usize * w + u as usize, m.data[(v - y) as usize * m.w + (u - x) as usize]);
        }
    }
}

/// `m` turned `deg` degrees counter-clockwise about its middle on a plane that holds it all, and how far its first pixel
/// moved.
pub fn turned(m: &Plane, deg: f64) -> (Plane, [f64; 2]) {
    if deg.abs() < 1e-3 {
        return (m.clone(), [0.0; 2]);
    }
    let (w, h) = (m.w as f64, m.h as f64);
    let d = h.hypot(w).ceil() + 2.0;
    let mut a = cut::rotation([w / 2.0, h / 2.0], deg, 1.0);
    a[2] += (d - w) / 2.0;
    a[5] += (d - h) / 2.0;
    let i = figure::inverse64(&a);
    let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= m.w as i64 || y >= m.h as i64 { 0.0 } else { m.data[y as usize * m.w + x as usize] };
    let n = d as usize;
    let mut out = Plane::new(n, n);
    for (k, o) in out.data.iter_mut().enumerate() {
        let (x, y) = ((k % n) as f32, (k / n) as f32);
        let q = [i[0] * x + i[1] * y + i[2], i[3] * x + i[4] * y + i[5]];
        let (fx, fy) = (q[0].floor(), q[1].floor());
        let (tx, ty) = (q[0] - fx, q[1] - fy);
        let (u, v) = (fx as i64, fy as i64);
        let row = |v: i64| at(u, v) * (1.0 - tx) + at(u + 1, v) * tx;
        *o = row(v) * (1.0 - ty) + row(v + 1) * ty;
    }
    (out, [-(d - w) / 2.0, -(d - h) / 2.0])
}

/// The rows of a plane, one after another, on every core.
fn rows<T: Send>(w: usize, data: &mut [T], each: impl Fn(usize, &mut [T]) + Sync) {
    data.par_chunks_mut(w).enumerate().for_each(|(y, r)| each(y, r));
}

/// `a` grown by `r` px, its edge antialiased, its corners round.
pub fn grow(a: &Plane, r: f64) -> Plane {
    let (w, h) = (a.w, a.h);
    let on: Vec<bool> = a.data.iter().map(|v| *v >= 0.5).collect();
    if r <= 0.0 || !on.contains(&true) {
        return a.clone();
    }
    // how far up or down the nearest covered pixel is, then the nearest over the row's columns
    let reach = (r + 0.5).ceil() as i64;
    let far = reach + 1;
    let mut near = vec![far; w * h];
    for back in [false, true] {
        for k in 0..h {
            let y = if back { h - 1 - k } else { k };
            for x in 0..w {
                let i = y * w + x;
                let before = if k == 0 { far } else { near[if back { i + w } else { i - w }] + 1 };
                near[i] = if on[i] { 0 } else { near[i].min(before).min(far) };
            }
        }
    }
    let mut out = a.clone();
    let edge = (r + 0.5) as f32;
    rows(w, &mut out.data, |y, row| {
        let near = &near[y * w..(y + 1) * w];
        // the lower envelope of the columns' parabolas
        let (mut at, mut from): (Vec<usize>, Vec<f64>) = (Vec::new(), Vec::new());
        let sq = |x: usize| (near[x] * near[x] + (x * x) as i64) as f64;
        for x in (0..w).filter(|x| near[*x] < far) {
            let mut s = f64::NEG_INFINITY;
            while let Some(&b) = at.last() {
                s = (sq(x) - sq(b)) / (2.0 * (x - b) as f64);
                if s > from[from.len() - 1] {
                    break;
                }
                at.pop();
                from.pop();
                s = f64::NEG_INFINITY;
            }
            at.push(x);
            from.push(s);
        }
        let mut k = 0;
        for (x, o) in row.iter_mut().enumerate() {
            let Some(_) = at.first() else { break };
            while k + 1 < at.len() && from[k + 1] < x as f64 {
                k += 1;
            }
            let dx = x as i64 - at[k] as i64;
            let d = ((dx * dx + near[at[k]] * near[at[k]]) as f64).sqrt() as f32;
            *o = o.max((edge - d).clamp(0.0, 1.0));
        }
    });
    out
}

/// A coverage with every hole in it filled.
pub fn fill_holes(a: &Plane) -> Plane {
    let (w, h) = (a.w, a.h);
    let mut outside = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1])).collect();
    while let Some(i) = stack.pop() {
        if outside[i] || a.data[i] >= 0.5 {
            continue;
        }
        outside[i] = true;
        let (x, y) = (i % w, i / w);
        if x > 0 { stack.push(i - 1) }
        if x + 1 < w { stack.push(i + 1) }
        if y > 0 { stack.push(i - w) }
        if y + 1 < h { stack.push(i + w) }
    }
    Plane { w, h, data: a.data.iter().zip(outside).map(|(v, out)| if out { *v } else { 1.0 }).collect() }
}

/// What a disc `r` px out (OpenCV's MORPH_ELLIPSE) touches when its middle is on a pixel of `on`.
fn dilate(on: &[bool], w: usize, h: usize, r: i64) -> Vec<bool> {
    let wide: Vec<u16> = (0..=r).map(|dy| rint(((r * r - dy * dy) as f64).sqrt()) as u16).collect();
    let mut near = vec![u16::MAX; w * h];
    rows(w, &mut near, |y, row| {
        let on = &on[y * w..(y + 1) * w];
        for back in [false, true] {
            let mut d = u16::MAX;
            for k in 0..w {
                let x = if back { w - 1 - k } else { k };
                d = if on[x] { 0 } else { d.saturating_add(1) };
                row[x] = row[x].min(d);
            }
        }
    });
    let mut out = vec![false; w * h];
    rows(w, &mut out, |y, row| {
        for v in y.saturating_sub(r as usize)..(y + r as usize + 1).min(h) {
            let reach = wide[v.abs_diff(y)];
            for (o, d) in row.iter_mut().zip(&near[v * w..(v + 1) * w]) {
                *o |= *d <= reach;
            }
        }
    });
    out
}

/// The coverage with every bay narrower than a disc `r` px out closed.
pub fn close(a: &Plane, r: i64) -> Plane {
    let on: Vec<bool> = a.data.iter().map(|v| *v >= 0.5).collect();
    let off: Vec<bool> = dilate(&on, a.w, a.h, r).into_iter().map(|v| !v).collect();
    let open = dilate(&off, a.w, a.h, r);
    Plane { w: a.w, h: a.h, data: a.data.iter().zip(open).map(|(v, open)| if open { *v } else { v.max(1.0) }).collect() }
}

/// cv2.GaussianBlur; none under a sigma of 0.3 px.
pub fn blur(a: Plane, sigma: f64) -> Plane {
    if sigma < 0.3 {
        return a;
    }
    let (w, h) = (a.w, a.h);
    let taps = figure::gaussian_taps(sigma);
    let half = (taps.len() / 2) as i64;
    let mirrored = |i: i64, n: usize| -> usize {
        let p = 2 * (n as i64 - 1).max(1);
        let q = i.rem_euclid(p);
        q.min(p - q).min(n as i64 - 1) as usize
    };
    let mut across = vec![0.0f32; w * h];
    rows(w, &mut across, |y, row| {
        let from = &a.data[y * w..(y + 1) * w];
        for (x, o) in row.iter_mut().enumerate() {
            *o = taps.iter().enumerate().map(|(k, t)| t * from[mirrored(x as i64 + k as i64 - half, w)]).sum();
        }
    });
    let mut out = Plane::new(w, h);
    rows(w, &mut out.data, |y, row| {
        for (k, t) in taps.iter().enumerate() {
            let v = mirrored(y as i64 + k as i64 - half, h);
            for (o, s) in row.iter_mut().zip(&across[v * w..(v + 1) * w]) {
                *o += t * s;
            }
        }
    });
    out
}

/// A letter as scissors would cut it: its outlines as straight cuts at most `tol` px off.
pub fn scissored(m: &Plane, tol: f64) -> Plane {
    const K: usize = 4;
    let on: Vec<bool> = m.data.iter().map(|v| *v >= 0.5).collect();
    let mut big = aa::Plane::new(m.w * K, m.h * K);
    for (line, hole) in cv::outlines(&on, m.w, m.h) {
        let p: Vec<[i32; 2]> = cv::fewer(&line, tol).into_iter().map(|q| q.map(|v| v * 16 * K as i32 + 8 * K as i32)).collect();
        if p.len() >= 3 {
            big.ink = if hole { 0 } else { 255 };
            big.fill(&p);
        }
    }
    let of = |i: usize| {
        let (x, y) = (i % m.w * K, i / m.w * K);
        let sum: u32 = (y..y + K).flat_map(|v| &big.data[v * big.width + x..v * big.width + x + K]).map(|v| *v as u32).sum();
        (sum as f32 / (K * K) as f32).round_ties_even() / 255.0
    };
    Plane { w: m.w, h: m.h, data: (0..m.w * m.h).map(of).collect() }
}
