//! Antialiased polygons and lines on an 8-bit plane, the bits OpenCV's `fillPoly` and `polylines` give with `LINE_AA`
//! and four fractional bits (grade A; the algorithm is OpenCV's, Apache 2.0).

/// Points are in 1/65536 of a pixel here, in 1/16 as they come.
const SHIFT: i64 = 16;
const ONE: i64 = 1 << SHIFT;
const FINE: i64 = SHIFT - 4;

/// A pixel's weight by its distance across the line, in 1/32 of a pixel.
const FILTER: [i32; 64] = [
    168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254, 254, 254, 252, 249, 246, 241, 236, 231, 224, 218,
    210, 202, 194, 185, 177, 168, 158, 149, 140, 131, 122, 114, 105, 97, 89, 82, 75, 68, 62, 56, 50, 45, 40, 36, 32, 28, 25, 22, 19, 16,
    14, 12, 11, 9, 8, 7, 5, 5,
];
/// What a slope makes of it: a steep line is as dark as a level one.
const SLOPE: [i32; 32] = [
    181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201, 203, 206, 209, 211, 214, 218, 221, 224, 227, 231, 235,
    238, 242, 246, 250, 254,
];

/// A plane of coverage, 0 to 255.
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
    /// What a covered pixel comes to: 255 unless set.
    pub ink: u8,
}

type P = [i64; 2];

impl Plane {
    pub fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0; width * height], ink: 255 }
    }

    fn put(&mut self, x: i64, y: i64, a: i32) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let p = y as usize * self.width + x as usize;
        let mut v = i32::from(self.data[p]);
        for _ in 0..2 {
            v += ((i32::from(self.ink) - v) * a + 127) >> 8;
        }
        self.data[p] = v as u8;
    }

    fn row(&mut self, y: i64, x0: i64, x1: i64) {
        if y < 0 || y >= self.height as i64 || x1 < 0 || x0 >= self.width as i64 || x0 > x1 {
            return;
        }
        let at = y as usize * self.width;
        self.data[at + x0.max(0) as usize..=at + x1.min(self.width as i64 - 1) as usize].fill(self.ink);
    }

    /// The part of a line inside the plane, cut as OpenCV cuts one: its slope is then taken from the whole numbers cut to.
    fn clipped(&self, a: P, b: P) -> Option<(P, P)> {
        let last = [((self.width as i64) << SHIFT) - 1, ((self.height as i64) << SHIFT) - 1];
        // which side of the plane a point is out on: 1 before it, 2 past it
        let out = |p: P, i: usize| if p[i] < 0 { 1 } else if p[i] > last[i] { 2 } else { 0 };
        let mut p = [a, b];
        for i in [1, 0] {
            let sides = [out(p[0], i), out(p[1], i)];
            // both out on one side, up and down or across, whichever is met first
            if [0, 1].iter().any(|i| out(p[0], *i) & out(p[1], *i) != 0) {
                return None;
            }
            for e in 0..2 {
                if sides[e] != 0 {
                    let to = if sides[e] == 1 { 0 } else { last[i] };
                    let run = (p[1][i] - p[0][i]) as f64;
                    p[e][1 - i] += ((to - p[e][i]) as f64 * (p[1][1 - i] - p[0][1 - i]) as f64 / run) as i64;
                    p[e][i] = to;
                }
            }
        }
        Some((p[0], p[1]))
    }

    /// A line one pixel wide.
    fn hair(&mut self, a: P, b: P) {
        let Some((a, b)) = self.clipped(a, b) else { return };
        let steep = (b[0] - a[0]).abs() <= (b[1] - a[1]).abs();
        // m runs along the line, n across it
        let (m, n) = if steep { (1, 0) } else { (0, 1) };
        let (a, mut b) = if b[m] < a[m] { (b, a) } else { (a, b) };
        let step = ((b[n] - a[n]) << SHIFT) / ((b[m] - a[m]) | 1);
        b[m] += ONE;
        let mut left = (b[m] >> SHIFT) - (a[m] >> SHIFT);
        let mut across = a[n] + ((step * -(a[m] & (ONE - 1))) >> SHIFT) + (ONE >> 1);
        let slope = ((step >> (SHIFT - 5)) & 0x3f) ^ if step < 0 { 0x3f } else { 0 };
        let slope = if slope & 0x20 != 0 { 0x100 } else { SLOPE[slope as usize] as i64 };
        // the ends cover their pixels in part
        let (i, j) = ((a[m] >> (SHIFT - 7)) & 0x78, (b[m] >> (SHIFT - 7)) & 0x78);
        let (t0, t1, t2) = (slope << 7, ((0x78 - i) | 4) * slope, (j | 4) * slope);
        let one = ((((j - i) & 0x78) | 4) * slope >> 8) & 0x1ff;
        let ends = [
            0, one, (t1 >> 8) & 0x1ff, one, ((((j - i) + 0x80) | 4) * slope >> 8) & 0x1ff, ((t1 + t0) >> 8) & 0x1ff, (t2 >> 8) & 0x1ff,
            ((t2 + t0) >> 8) & 0x1ff, slope,
        ];
        let near = |c: i64| if c >= 2 { 2 } else { c };
        let mut along = a[m] >> SHIFT;
        let mut done = 0;
        while left >= 0 {
            let share = ends[(near(done) * 3 + near(left)) as usize] as i32;
            let first = (across >> SHIFT) - 1;
            let dist = ((across >> (SHIFT - 5)) & 31) as usize;
            for (k, f) in [dist + 32, dist, 63 - dist].into_iter().enumerate() {
                let w = (share * FILTER[f] >> 8) & 0xff;
                let c = first + k as i64;
                if steep { self.put(c, along, w) } else { self.put(along, c, w) }
            }
            along += 1;
            across += step;
            done += 1;
            left -= 1;
        }
    }

    /// The polygon `p` closes (points in 1/16 of a pixel), filled where an odd number of its edges lie to the left.
    pub fn fill(&mut self, p: &[[i32; 2]]) {
        self.fill_all(&[p]);
    }

    /// Several polygons as one: where two of them lie over each other it stays open.
    pub fn fill_all<T: AsRef<[[i32; 2]]>>(&mut self, all: &[T]) {
        struct Edge {
            y0: i64,
            y1: i64,
            x: i64,
            dx: i64,
        }
        // the rows are whole pixels
        let whole = |q: &[i32; 2]| [(q[0] as i64) << FINE, (q[1] as i64 + 8) >> 4];
        let mut edges = Vec::with_capacity(all.iter().map(|p| p.as_ref().len()).sum());
        for p in all.iter().map(AsRef::as_ref) {
            let Some(last) = p.last() else { continue };
            let mut a = whole(last);
            for q in p {
                let b = whole(q);
                self.hair([a[0], a[1] << SHIFT], [b[0], b[1] << SHIFT]);
                if a[1] != b[1] {
                    let (top, foot) = if a[1] < b[1] { (a, b) } else { (b, a) };
                    edges.push(Edge { y0: top[1], y1: foot[1], x: top[0], dx: (b[0] - a[0]) / (b[1] - a[1]) });
                }
                a = b;
            }
        }
        let (Some(from), Some(to)) = (edges.iter().map(|e| e.y0).min(), edges.iter().map(|e| e.y1).max()) else { return };
        let mut cuts = Vec::new();
        for y in from..to {
            cuts.clear();
            cuts.extend(edges.iter().filter(|e| e.y0 <= y && y < e.y1).map(|e| e.x + (y - e.y0) * e.dx));
            cuts.sort_unstable();
            for c in cuts.chunks_exact(2) {
                self.row(y, (c[0] + ONE - 1) >> SHIFT, c[1] >> SHIFT);
            }
        }
    }

    /// A convex polygon.
    fn convex(&mut self, p: &[P]) {
        let n = p.len();
        for i in 0..n {
            self.hair(p[(i + n - 1) % n], p[i]);
        }
        let whole = |y: i64| (y + (ONE >> 1)) >> SHIFT;
        let first = (0..n).fold(0, |m, i| if p[i][1] < p[m][1] { i } else { m });
        let (top, foot) = (whole(p[first][1]), whole(p.iter().map(|q| q[1]).max().expect("a polygon")).min(self.height as i64 - 1));
        if n < 3 {
            return;
        }
        struct Side {
            at: usize,
            by: usize,
            x: i64,
            dx: i64,
            until: i64,
        }
        let mut sides = [1, n - 1].map(|by| Side { at: first, by, x: -ONE, dx: 0, until: top });
        let mut left = n;
        for y in top..=foot {
            if y < foot || y == top {
                for s in &mut sides {
                    if y < s.until {
                        continue;
                    }
                    let mut from = s.at;
                    let mut to = (from + s.by) % n;
                    while left > 0 {
                        left -= 1;
                        let ty = whole(p[to][1]);
                        if ty > y {
                            let run = ty - y;
                            (s.until, s.dx, s.x, s.at) = (ty, ((p[to][0] - p[from][0]) * 2 + run) / (2 * run), p[from][0], to);
                            break;
                        }
                        (from, to) = (to, (to + s.by) % n);
                    }
                }
            }
            let (a, b) = (sides[0].x.min(sides[1].x), sides[0].x.max(sides[1].x));
            self.row(y, (a + ONE - 1) >> SHIFT, b >> SHIFT);
            sides.iter_mut().for_each(|s| s.x += s.dx);
        }
    }

    /// A round end `half` (1/65536 of a pixel) out.
    fn disc(&mut self, c: P, half: i64) {
        let r = (half + (ONE >> 1)) >> SHIFT;
        let step = if r < 3 { 90 } else if r < 10 { 30 } else if r < 15 { 18 } else { 5 };
        let sin = |d: i64| ((d as f64).to_radians().sin() * 1e7).round() / 1e7;
        let mut p: Vec<P> = Vec::with_capacity(74);
        let mut d = 0;
        while d < 360 + step {
            let a = d.min(360);
            let at = [c[0] as f64 + half as f64 * sin(450 - a), c[1] as f64 + half as f64 * sin(a)].map(|v| v.round_ties_even() as i64);
            if p.last() != Some(&at) {
                p.push(at);
            }
            d += step;
        }
        if p.len() == 1 {
            p = vec![c; 2];
        }
        self.convex(&p);
    }

    /// A filled circle about `c`, `r` out (both 1/16 of a pixel).
    pub fn circle(&mut self, c: [i32; 2], r: i32) {
        self.disc(c.map(|v| i64::from(v) << FINE), i64::from(r) << FINE);
    }

    /// A line through the points (1/16 of a pixel), `width` whole pixels wide, its ends and corners round.
    pub fn line(&mut self, p: &[[i32; 2]], width: i64) {
        let of = |q: &[i32; 2]| [(q[0] as i64) << FINE, (q[1] as i64) << FINE];
        for (i, w) in p.windows(2).enumerate() {
            let (a, b) = (of(&w[0]), of(&w[1]));
            if width <= 1 {
                self.hair(a, b);
                continue;
            }
            let half = width << (SHIFT - 1);
            let (dx, dy) = ((a[0] - b[0]) as f64 / ONE as f64, (b[1] - a[1]) as f64 / ONE as f64);
            let long = dx * dx + dy * dy;
            if long > f64::EPSILON {
                let r = (half as f64 + (width & 1) as f64 * ONE as f64 * 0.5) / long.sqrt();
                let d = [(dy * r).round_ties_even() as i64, (dx * r).round_ties_even() as i64];
                self.convex(&[[a[0] + d[0], a[1] + d[1]], [a[0] - d[0], a[1] - d[1]], [b[0] - d[0], b[1] - d[1]], [b[0] + d[0], b[1] + d[1]]]);
            }
            if i == 0 {
                self.disc(a, half);
            }
            self.disc(b, half);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// OpenCV 5.0's own pixels along a row and a column of two rectangles, and across a thick line.
    #[test]
    fn edges_are_opencvs() {
        let rect = |x0: i32, y0: i32, x1: i32, y1: i32| {
            let mut p = Plane::new(24, 26);
            p.fill(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
            p
        };
        let p = rect(64, 88, 288, 328); // rows are whole pixels: 5.5 is 6, 20.5 is 21
        let column: Vec<u8> = (3..9).chain(18..23).map(|y| p.data[y * 24 + 10]).collect();
        assert_eq!(column, [0, 0, 53, 255, 255, 255, 255, 255, 255, 232, 58]);
        let p = rect(68, 80, 292, 320);
        assert_eq!(p.data[12 * 24 + 2..12 * 24 + 7], [0, 18, 217, 255, 255]);
        assert_eq!(p.data[12 * 24 + 16..12 * 24 + 21], [255, 255, 255, 118, 0]);
        let mut p = Plane::new(120, 120);
        p.line(&[[160, 160], [1760, 1760]], 5);
        let across: Vec<u8> = (54..67).map(|y| p.data[y * 120 + 60]).collect();
        assert_eq!(across, [0, 145, 255, 255, 255, 255, 255, 255, 255, 255, 255, 145, 0]);
    }

    /// 400 lines, circles and polygons that reach over the plane's edges, in inks of their own, as OpenCV 5.0 draws them:
    /// `default_rng(4)`, points `integers(-600, 1400, (5, 2))`, width `integers(1, 9)`, ink `integers(20, 256)` each.
    #[test]
    fn what_reaches_over_the_edge_is_cut_as_opencv_cuts_it() {
        let mut g = crate::rng::Rng::new(4i64);
        let (mut all, mut seen) = (0u32, Vec::new());
        for i in 0..400 {
            let q: Vec<[i32; 2]> = (0..5).map(|_| [0; 2].map(|_: i32| g.integers(-600, 1400) as i32)).collect();
            let (w, ink) = (g.integers(1, 9), g.integers(20, 256));
            let mut p = Plane::new(50, 40);
            p.ink = ink as u8;
            match i % 3 {
                0 => p.line(&q, w),
                1 => p.circle(q[0], w as i32 * 40),
                _ => p.fill(&q),
            }
            all = p.data.iter().fold(all, |h, v| h.wrapping_mul(31).wrapping_add(u32::from(*v)));
            if [0, 1, 2, 30, 31, 32, 399].contains(&i) {
                seen.push(all);
            }
        }
        assert_eq!(seen, [206664839, 1518222983, 1119332743, 4113497154, 973293634, 2846172638, 2327350999]);
    }
}
