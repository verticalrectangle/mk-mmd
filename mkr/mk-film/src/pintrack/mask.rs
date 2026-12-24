//! Where corners may be taken: the pixels inside an outline or a circle, whole pixels, the very ones OpenCV's `fillPoly`
//! and `circle` fill from points in sixteenths of a pixel (grade A; the ways are OpenCV's, Apache 2.0).

use super::image::Grey;

/// Points are in 1/65536 of a pixel here, in 1/16 as they come.
const SHIFT: i64 = 16;
const ONE: i64 = 1 << SHIFT;
const HALF: i64 = ONE >> 1;
const FINE: i64 = SHIFT - 4;

type P = [i64; 2];

/// 255 where the mask takes a pixel.
fn blank(w: usize, h: usize) -> Grey {
    Grey { w, h, data: vec![0; w * h] }
}

impl Grey {
    fn dot(&mut self, x: i64, y: i64) {
        if (0..self.w as i64).contains(&x) && (0..self.h as i64).contains(&y) {
            self.data[y as usize * self.w + x as usize] = 255;
        }
    }

    /// Pixels `x0` to `x1` of a row inside the picture, both ends.
    fn run(&mut self, y: i64, x0: i64, x1: i64) {
        let (x0, x1) = (x0.max(0), x1.min(self.w as i64 - 1));
        if x0 <= x1 {
            let at = y as usize * self.w;
            self.data[at + x0 as usize..=at + x1 as usize].fill(255);
        }
    }

    /// A line of whole pixels between two whole pixels.
    fn thin(&mut self, a: P, b: P) {
        let Some((mut a, mut b)) = clipped([self.w as i64, self.h as i64], a, b) else { return };
        if b[0] < a[0] {
            std::mem::swap(&mut a, &mut b);
        }
        let d = [b[0] - a[0], (b[1] - a[1]).abs()];
        let down = (b[1] - a[1]).signum();
        let steep = d[1] > d[0];
        let (long, short) = if steep { (d[1], d[0]) } else { (d[0], d[1]) };
        let mut err = long - 2 * short;
        for _ in 0..=long {
            self.dot(a[0], a[1]);
            let aside = err < 0;
            err += if aside { 2 * long - 2 * short } else { -2 * short };
            a[0] += i64::from(!steep || aside);
            a[1] += if steep || aside { down } else { 0 };
        }
    }

    /// A line of whole pixels between two places between pixels.
    fn fine(&mut self, a: P, b: P) {
        let Some((mut a, mut b)) = clipped([(self.w as i64) << SHIFT, (self.h as i64) << SHIFT], a, b) else { return };
        let d = [b[0] - a[0], b[1] - a[1]];
        let long = usize::from(d[0].abs() <= d[1].abs());
        if d[long] < 0 {
            std::mem::swap(&mut a, &mut b);
        }
        let rise = if d[long] < 0 { -d[1 - long] } else { d[1 - long] };
        let step = rise * ONE / (d[long].abs() | 1);
        self.dot((b[0] + HALF) >> SHIFT, (b[1] + HALF) >> SHIFT);
        let n = (b[long] - a[long]) >> SHIFT;
        let (mut on, mut off) = ((a[long] + HALF) >> SHIFT, a[1 - long] + HALF);
        for _ in 0..=n {
            let at = if long == 0 { [on, off >> SHIFT] } else { [off >> SHIFT, on] };
            self.dot(at[0], at[1]);
            on += 1;
            off += step;
        }
    }
}

/// The part of a line inside a picture; None: none of it.
fn clipped(size: P, a: P, b: P) -> Option<(P, P)> {
    let (a, b, inside) = clip(size, a, b);
    inside.then_some((a, b))
}

/// A line's ends taken to the picture's edges as far as they come, and whether it shows.
fn clip(size: P, mut a: P, mut b: P) -> (P, P, bool) {
    let edge = size.map(|n| n - 1);
    let side = |p: P| i32::from(p[0] < 0) + i32::from(p[0] > edge[0]) * 2;
    let code = |p: P| side(p) + i32::from(p[1] < 0) * 4 + i32::from(p[1] > edge[1]) * 8;
    let (mut ca, mut cb) = (code(a), code(b));
    let cross = |to: i64, from: i64, num: i64, den: i64| ((to - from) as f64 * num as f64 / den as f64) as i64;
    if ca & cb == 0 && ca | cb != 0 {
        if ca & 12 != 0 {
            let y = if ca < 8 { 0 } else { edge[1] };
            a[0] += cross(y, a[1], b[0] - a[0], b[1] - a[1]);
            a[1] = y;
            ca = side(a);
        }
        if cb & 12 != 0 {
            let y = if cb < 8 { 0 } else { edge[1] };
            b[0] += cross(y, b[1], b[0] - a[0], b[1] - a[1]);
            b[1] = y;
            cb = side(b);
        }
        if ca & cb == 0 && ca | cb != 0 {
            if ca != 0 {
                let x = if ca == 1 { 0 } else { edge[0] };
                a[1] += cross(x, a[0], b[1] - a[1], b[0] - a[0]);
                a[0] = x;
                ca = 0;
            }
            if cb != 0 {
                let x = if cb == 1 { 0 } else { edge[0] };
                b[1] += cross(x, b[0], b[1] - a[1], b[0] - a[0]);
                b[0] = x;
                cb = 0;
            }
        }
    }
    (a, b, ca | cb == 0)
}

/// A side of an outline from row `y0` to row `y1`, its x at the row in hand, and how far that goes a row.
#[derive(Clone, Copy)]
struct Side {
    y0: i64,
    y1: i64,
    x: i64,
    dx: i64,
}

/// The pixels inside an outline (points in sixteenths of a pixel), those its sides cross included.
pub fn outline(w: usize, h: usize, points: &[[i32; 2]]) -> Grey {
    let mut m = blank(w, h);
    let place = |p: [i32; 2]| [i64::from(p[0]) << FINE, (i64::from(p[1]) + 8) >> 4];
    let mut sides = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let (a, b) = (place(points[(i + points.len() - 1) % points.len()]), place(p));
        let near = |p: P| [(p[0] + HALF) >> SHIFT, p[1]];
        let (mut s, mut e) = (near(a), near(b));
        m.thin(s, e);
        let (mut ay, mut by) = (a[1], b[1]);
        let out = |p: P| !(0..w as i64).contains(&p[0]) || !(0..h as i64).contains(&p[1]);
        if out(s) || out(e) {
            // a side that leaves the picture runs on from where it leaves
            (s, e, _) = clip([w as i64, h as i64], s, e);
            if s[1] != e[1] {
                (ay, by) = (s[1], e[1]);
            }
        }
        if a[1] == b[1] {
            continue;
        }
        let (ax, bx) = (s[0] << SHIFT, e[0] << SHIFT);
        let dx = (bx - ax) / (by - ay);
        sides.push(if a[1] < b[1] {
            Side { y0: a[1], y1: b[1], x: ax + (a[1] - ay) * dx, dx }
        } else {
            Side { y0: b[1], y1: a[1], x: bx + (b[1] - by) * dx, dx }
        });
    }
    sides.sort_by_key(|s| (s.y0, s.x, s.dx));
    let (Some(first), Some(last)) = (sides.first().map(|s| s.y0), sides.iter().map(|s| s.y1).max()) else { return m };
    let (mut open, mut next): (Vec<Side>, _) = (Vec::new(), 0);
    for y in first..last.min(h as i64) {
        open.retain(|s| s.y1 != y);
        let mut at = 0;
        while let Some(s) = sides.get(next).filter(|s| s.y0 == y) {
            at += open[at..].iter().take_while(|o| o.x < s.x).count();
            open.insert(at, *s);
            at += 1;
            next += 1;
        }
        for pair in open.as_chunks_mut::<2>().0 {
            if y >= 0 {
                let (l, r) = (pair[0].x.min(pair[1].x), pair[0].x.max(pair[1].x));
                m.run(y, (l + ONE - 1) >> SHIFT, r >> SHIFT);
            }
            pair.iter_mut().for_each(|s| s.x += s.dx);
        }
        open.sort_by_key(|s| s.x);
    }
    m
}

/// The pixels within `r` of `c`, both in sixteenths of a pixel.
pub fn disc(w: usize, h: usize, c: [i32; 2], r: i32) -> Grey {
    let (c, r) = (c.map(|v| i64::from(v) << FINE), (i64::from(r) << FINE).abs());
    let step = match (r + HALF) >> SHIFT {
        ..3 => 90,
        3..10 => 30,
        10..15 => 18,
        _ => 5,
    };
    let mut p: Vec<P> = Vec::with_capacity(360 / step + 1);
    for a in (0..=360).step_by(step) {
        // the sines as OpenCV's table has them: seven places
        let table = |deg: usize| f64::from(((deg as f64).to_radians().sin() * 1e7).round() as f32 / 1e7);
        let at = [c[0] as f64 + r as f64 * table(450 - a), c[1] as f64 + r as f64 * table(a)];
        let at = at.map(|v| {
            let whole = ((v / ONE as f64).round_ties_even() as i64) << SHIFT;
            whole + (v - whole as f64).round_ties_even() as i64
        });
        if p.last() != Some(&at) {
            p.push(at);
        }
    }
    if p.len() <= 1 {
        p = vec![c; 2];
    }
    let mut m = blank(w, h);
    convex(&mut m, &p);
    m
}

fn convex(m: &mut Grey, p: &[P]) {
    let n = p.len();
    (0..n).for_each(|i| m.fine(p[(i + n - 1) % n], p[i]));
    let row = |v: i64| (v + HALF) >> SHIFT;
    let span = |k: usize| (row(p.iter().map(|p| p[k]).min().unwrap()), row(p.iter().map(|p| p[k]).max().unwrap()));
    let ((x0, x1), (y0, y1)) = (span(0), span(1));
    if n < 3 || x1 < 0 || y1 < 0 || x0 >= m.w as i64 || y0 >= m.h as i64 {
        return;
    }
    let y1 = y1.min(m.h as i64 - 1);
    let top = (0..n).min_by_key(|&i| p[i][1]).unwrap();
    // two sides going down from the top point, one each way round
    let mut sides = [(top, 1, y0, -ONE, 0), (top, n - 1, y0, -ONE, 0)];
    let mut left = n as i64;
    for y in y0..=y1 {
        for (at, turn, end, x, dx) in &mut sides {
            if y < *end {
                continue;
            }
            let (mut from, mut to) = (*at, (*at + *turn) % n);
            loop {
                left -= 1;
                if left < 0 {
                    break;
                }
                let ty = row(p[to][1]);
                if ty > y {
                    (*at, *end, *x) = (to, ty, p[from][0]);
                    *dx = ((p[to][0] - p[from][0]) * 2 + (ty - y)) / (2 * (ty - y));
                    break;
                }
                (from, to) = (to, (to + *turn) % n);
            }
        }
        if left < 0 {
            break;
        }
        if y >= 0 {
            let (a, b) = (sides[0].3.min(sides[1].3), sides[0].3.max(sides[1].3));
            m.run(y, (a + HALF) >> SHIFT, (b + HALF) >> SHIFT);
        }
        sides.iter_mut().for_each(|s| s.3 += s.4);
    }
}
