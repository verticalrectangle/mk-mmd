//! What effects take of a picture before the GPU draws it, as OpenCV works it out: the outline of a shape and fewer
//! points along it, the distance to the nearest zero, connected parts, a small median, clusters of colours, and the
//! filling of holes from their rims (Telea). A plane is row after row, `w` wide.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;

/// The outer border of the largest part of `m` (cv2.findContours RETR_EXTERNAL, CHAIN_APPROX_NONE; max by contourArea).
pub fn outline(m: &[bool], w: usize, h: usize) -> Option<Vec<[i32; 2]>> {
    let at = |x: i32, y: i32| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && m[y as usize * w + x as usize];
    let mut seen = vec![false; w * h];
    let mut best: Option<(f64, Vec<[i32; 2]>)> = None;
    for y in 0..h as i32 {
        let mut before = false;
        for x in 0..w as i32 {
            let now = m[y as usize * w + x as usize];
            if now && !before && !seen[y as usize * w + x as usize] {
                let c = follow(&at, [x, y], 4);
                for p in &c {
                    seen[p[1] as usize * w + p[0] as usize] = true;
                }
                let a = area(&c);
                // OpenCV lists the last found first: of two as large the later one is met first
                if best.as_ref().is_none_or(|b| a >= b.0) {
                    best = Some((a, c));
                }
            }
            before = now;
        }
    }
    best.map(|b| b.1)
}

/// The outline of every part of `m` and of every hole in one, in the order they are met, and whether it is a hole's
/// (cv2.findContours RETR_CCOMP, CHAIN_APPROX_NONE): a hole's runs along the pixels round it.
pub fn outlines(m: &[bool], w: usize, h: usize) -> Vec<(Vec<[i32; 2]>, bool)> {
    let at = |x: i32, y: i32| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && m[y as usize * w + x as usize];
    // `like`'s part, 8 ways (on) or 4 (off), marked as met
    let mut met = vec![false; w * h];
    let mut stack = Vec::new();
    let mut spread = |met: &mut Vec<bool>, from: usize| {
        let like = m[from];
        met[from] = true;
        stack.push(from);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            for v in y.saturating_sub(1)..(y + 2).min(h) {
                for u in x.saturating_sub(1)..(x + 2).min(w) {
                    let j = v * w + u;
                    if m[j] == like && !met[j] && (like || u == x || v == y) {
                        met[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
    };
    let rim = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1]));
    for i in rim {
        if !m[i] && !met[i] {
            spread(&mut met, i);
        }
    }
    let mut out = Vec::new();
    for i in 0..w * h {
        if met[i] {
            continue;
        }
        spread(&mut met, i);
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        out.push(if m[i] { (follow(&at, [x, y], 4), false) } else { (follow(&at, [x - 1, y], 0), true) });
    }
    out
}

/// The border followed from its first pixel (Suzuki's, 8 ways round), looking first the way `from` (4: from the left, an
/// outer border's; 0: from the right, a hole's).
fn follow(at: &impl Fn(i32, i32) -> bool, p0: [i32; 2], from: usize) -> Vec<[i32; 2]> {
    const D: [[i32; 2]; 8] = [[1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 1]];
    let on = |p: [i32; 2], s: usize| at(p[0] + D[s][0], p[1] + D[s][1]);
    let step = |p: [i32; 2], s: usize| [p[0] + D[s][0], p[1] + D[s][1]];
    let mut s = from;
    loop {
        s = (s + 7) & 7;
        if on(p0, s) {
            break;
        }
        if s == from {
            return vec![p0];
        }
    }
    let p1 = step(p0, s);
    let (mut p, mut out) = (p0, Vec::new());
    loop {
        loop {
            s = (s + 1) & 7;
            if on(p, s) {
                break;
            }
        }
        out.push(p);
        let next = step(p, s);
        if next == p0 && p == p1 {
            return out;
        }
        p = next;
        s = (s + 4) & 7;
    }
}

/// cv2.contourArea.
fn area(c: &[[i32; 2]]) -> f64 {
    let Some(mut p) = c.last() else { return 0.0 };
    let mut a = 0.0;
    for q in c {
        a += p[0] as f64 * q[1] as f64 - p[1] as f64 * q[0] as f64;
        p = q;
    }
    (0.5 * a).abs()
}

/// cv2.approxPolyDP of a closed outline.
pub fn fewer(src: &[[i32; 2]], eps: f64) -> Vec<[i32; 2]> {
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }
    let eps = eps * eps;
    let d = |a: [i32; 2], b: [i32; 2]| [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64];
    let mut out: Vec<[i32; 2]> = Vec::new();
    // two points far from each other
    let (mut pos, mut far, mut start, mut near) = (0, 0, src[0], false);
    for _ in 0..3 {
        pos = (pos + far) % n;
        start = src[pos];
        pos = (pos + 1) % n;
        let mut most = 0.0;
        for j in 1..n {
            let v = d(start, src[pos]);
            pos = (pos + 1) % n;
            let r = v[0] * v[0] + v[1] * v[1];
            if r > most {
                (most, far) = (r, j);
            }
        }
        near = most <= eps;
    }
    let mut stack: Vec<(usize, usize)> = Vec::new();
    if near {
        out.push(start);
    } else {
        let a = pos % n;
        let b = (far + a) % n;
        stack.extend([(b, a), (a, b)]);
    }
    while let Some((from, to)) = stack.pop() {
        let (end, mut start) = (src[to], src[from]);
        let mut pos = (from + 1) % n;
        let mut cut = from;
        let fits = if pos != to {
            let v = d(start, end);
            let mut most = 0.0;
            while pos != to {
                let q = d(start, src[pos]);
                let r = (q[1] * v[0] - q[0] * v[1]).abs();
                if r > most {
                    (most, cut) = (r, pos);
                }
                pos = (pos + 1) % n;
            }
            most * most <= eps * (v[0] * v[0] + v[1] * v[1])
        } else {
            start = src[from];
            true
        };
        if fits {
            out.push(start);
        } else {
            stack.extend([(cut, to), (from, cut)]);
        }
    }
    // points on nearly straight lines go
    let count = out.len();
    let mut left = count;
    let next = |p: &mut usize| {
        let q = *p;
        *p = (*p + 1) % count;
        q
    };
    let mut pos = count - 1;
    let mut start = out[next(&mut pos)];
    let mut w = pos;
    let mut pt = out[next(&mut pos)];
    let mut i = 0;
    while i < count && left > 2 {
        let end = out[next(&mut pos)];
        let v = d(start, end);
        let q = d(start, pt);
        let e = d(pt, end);
        let r = (q[0] * v[1] - q[1] * v[0]).abs();
        let on = q[0] * e[0] + q[1] * e[1];
        if r * r <= 0.5 * eps * (v[0] * v[0] + v[1] * v[1]) && v[0] != 0.0 && v[1] != 0.0 && on >= 0.0 {
            left -= 1;
            start = end;
            out[next(&mut w)] = end;
            pt = out[next(&mut pos)];
            i += 2;
            continue;
        }
        start = pt;
        out[next(&mut w)] = pt;
        pt = end;
        i += 1;
    }
    out.truncate(left);
    out
}

const NEAR: [(i32, i32, i64); 8] = {
    // 1, 1.4 and 2.1969 in 65536ths
    const A: i64 = 65536;
    const B: i64 = 91750;
    const C: i64 = 143976;
    [(-1, -2, C), (1, -2, C), (-2, -1, C), (-1, -1, B), (0, -1, A), (1, -1, B), (2, -1, C), (-1, 0, A)]
};

/// cv2.distanceTransform(DIST_L2, 5) of the pixels where `off` is false: how far the nearest `off` is, and which it is
/// (its index; cv2.DIST_LABEL_PIXEL's owner).
pub fn distance(off: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<u32>) {
    const FAR: i64 = i64::MAX / 4;
    let (sw, pad) = (w + 4, 2);
    let mut d = vec![FAR; sw * (h + 4)];
    let mut who = vec![u32::MAX; sw * (h + 4)];
    let mut walk = |back: bool| {
        for k in 0..w * h {
            let j = if back { w * h - 1 - k } else { k };
            let i = (j / w + pad) * sw + j % w + pad;
            if !back && off[j] {
                (d[i], who[i]) = (0, j as u32);
                continue;
            }
            let (mut a, mut b) = (d[i], who[i]);
            for (x, y, c) in NEAR {
                let o = (y as isize * sw as isize + x as isize) * if back { -1 } else { 1 };
                let q = (i as isize + o) as usize;
                if d[q] + c < a {
                    (a, b) = (d[q] + c, who[q]);
                }
            }
            (d[i], who[i]) = (a, b);
        }
    };
    walk(false);
    walk(true);
    let mut out = (Vec::with_capacity(w * h), Vec::with_capacity(w * h));
    for y in 0..h {
        let r = (y + pad) * sw + pad;
        out.0.extend(d[r..r + w].iter().map(|v| (*v as f64 / 65536.0) as f32));
        out.1.extend_from_slice(&who[r..r + w]);
    }
    out
}

/// cv2.connectedComponents, 8 ways: each pixel's part (0: none) counted in the order they are met, and each part's size.
pub fn parts(m: &[bool], w: usize, h: usize) -> (Vec<u32>, Vec<usize>) {
    let mut lab = vec![0; w * h];
    let (mut sizes, mut stack) = (vec![0], Vec::new());
    for i in 0..w * h {
        if !m[i] || lab[i] != 0 {
            continue;
        }
        let l = sizes.len() as u32;
        sizes.push(0);
        lab[i] = l;
        stack.push(i);
        while let Some(j) = stack.pop() {
            sizes[l as usize] += 1;
            let (x, y) = (j % w, j / w);
            for v in y.saturating_sub(1)..(y + 2).min(h) {
                for u in x.saturating_sub(1)..(x + 2).min(w) {
                    let q = v * w + u;
                    if m[q] && lab[q] == 0 {
                        lab[q] = l;
                        stack.push(q);
                    }
                }
            }
        }
    }
    (lab, sizes)
}

/// cv2.medianBlur of 5 x 5, the edge repeated.
pub fn median5(a: &[u8], w: usize, h: usize) -> Vec<u8> {
    let at = |x: i64, y: i64| a[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let mut v = [0; 25];
            for (k, v) in v.iter_mut().enumerate() {
                *v = at(x + k as i64 % 5 - 2, y + k as i64 / 5 - 2);
            }
            out.push(*v.select_nth_unstable(12).1);
        }
    }
    out
}

/// OpenCV's own random numbers.
struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u32 {
        self.0 = (self.0 as u32 as u64) * 4164903690 + (self.0 >> 32);
        self.0 as u32
    }

    fn unit(&mut self) -> f64 {
        let t = self.next() as u64;
        ((t << 32) | self.next() as u64) as f64 * 5.421_010_862_427_522e-20
    }
}

fn far(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// cv2.kmeans(KMEANS_PP_CENTERS) after cv2.setRNGSeed(seed): each point's cluster.
pub fn clusters(data: &[[f32; 3]], k: usize, seed: u64, iterations: usize, eps: f64, attempts: usize) -> Vec<u32> {
    let n = data.len();
    let mut rng = Rand(if seed == 0 { 0xffff_ffff } else { seed });
    let (attempts, iterations) = if k == 1 { (1, 2) } else { (attempts.max(1), iterations.clamp(2, 100)) };
    let mut best = (f64::MAX, Vec::new());
    let mut labels = vec![0u32; n];
    for _ in 0..attempts {
        let mut centers = spread(data, k, &mut rng);
        let mut iter = 0;
        let mut shift = f64::MAX;
        loop {
            if iter > 0 {
                let old = centers;
                centers = means(data, k, &mut labels);
                shift = centers.iter().zip(&old).map(|(a, b)| (0..3).map(|j| ((a[j] - b[j]) as f64).powi(2)).sum()).fold(0.0, f64::max);
            }
            iter += 1;
            if iter == iterations || shift <= eps * eps {
                break;
            }
            for (l, s) in labels.iter_mut().zip(data) {
                let mut near = f64::MAX;
                for (j, c) in centers.iter().enumerate() {
                    let r = far(s, c) as f64;
                    if r < near {
                        (near, *l) = (r, j as u32);
                    }
                }
            }
        }
        let sum: f64 = labels.iter().zip(data).map(|(l, s)| far(s, &centers[*l as usize]) as f64).sum();
        if sum < best.0 {
            best = (sum, labels.clone());
        }
    }
    best.1
}

/// The first centres, each likelier the farther it is from those before (three tries each).
fn spread(data: &[[f32; 3]], k: usize, rng: &mut Rand) -> Vec<[f32; 3]> {
    let n = data.len();
    let mut centers = vec![data[rng.next() as usize % n]];
    let mut dist: Vec<f32> = data.iter().map(|p| far(p, &centers[0])).collect();
    let mut sum: f64 = dist.iter().map(|d| *d as f64).sum();
    for _ in 1..k {
        let mut best = (f64::MAX, 0, Vec::new());
        for _ in 0..3 {
            let mut p = rng.unit() * sum;
            let mut c = 0;
            while c < n - 1 {
                p -= dist[c] as f64;
                if p <= 0.0 {
                    break;
                }
                c += 1;
            }
            let t: Vec<f32> = data.iter().zip(&dist).map(|(q, d)| far(q, &data[c]).min(*d)).collect();
            let s: f64 = t.iter().map(|d| *d as f64).sum();
            if s < best.0 {
                best = (s, c, t);
            }
        }
        centers.push(data[best.1]);
        (sum, dist) = (best.0, best.2);
    }
    centers
}

fn means(data: &[[f32; 3]], k: usize, labels: &mut [u32]) -> Vec<[f32; 3]> {
    let (mut sum, mut count) = (vec![[0f32; 3]; k], vec![0i64; k]);
    for (l, s) in labels.iter().zip(data) {
        let c = &mut sum[*l as usize];
        (0..3).for_each(|j| c[j] += s[j]);
        count[*l as usize] += 1;
    }
    for e in 0..k {
        if count[e] != 0 {
            continue;
        }
        // an empty one takes the point of the largest that is farthest from its middle
        let big = (0..k).fold(0, |b, j| if count[b] < count[j] { j } else { b });
        let s = 1.0 / count[big] as f32;
        let mid = sum[big].map(|v| v * s);
        let (mut most, mut who) = (0.0, 0);
        for (i, p) in data.iter().enumerate().filter(|(i, _)| labels[*i] as usize == big) {
            let r = far(p, &mid) as f64;
            if most <= r {
                (most, who) = (r, i);
            }
        }
        count[big] -= 1;
        count[e] += 1;
        labels[who] = e as u32;
        for j in 0..3 {
            sum[big][j] -= data[who][j];
            sum[e][j] += data[who][j];
        }
    }
    sum.iter().zip(count).map(|(c, n)| c.map(|v| v * (1.0 / n as f32))).collect()
}

// --------------------------------------------------------------------------------------------------- filling
const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;
const CHANGE: u8 = 3;

/// A pixel waiting: the nearest first, of as near ones the one that came first.
struct Wait(f32, u32, u32);

impl PartialEq for Wait {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Wait {}
impl PartialOrd for Wait {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Wait {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

/// The march's planes, a pixel of border all round.
struct March {
    w: usize,
    h: usize,
    t: Vec<f32>,
}

impl March {
    fn solve(&self, f: &[u8], a: usize, b: usize) -> f32 {
        let (p, q) = (self.t[a] as f64, self.t[b] as f64);
        let m = p.min(q);
        (match (f[a] != INSIDE, f[b] != INSIDE) {
            (true, true) if (p - q).abs() >= 1.0 => 1.0 + m,
            (true, true) => (p + q + (2.0 - (p - q) * (p - q)).sqrt()) * 0.5,
            (true, false) => 1.0 + p,
            (false, true) => 1.0 + q,
            (false, false) => 1.0 + m,
        }) as f32
    }

    fn arrive(&self, f: &[u8], i: usize) -> f32 {
        let w = self.w;
        self.solve(f, i - w, i - 1).min(self.solve(f, i + w, i - 1)).min(self.solve(f, i - w, i + 1).min(self.solve(f, i + w, i + 1)))
    }

    /// Pixels taken from the nearest to the band outwards; `reach` sees each new one before it joins.
    fn run(&mut self, f: &mut [u8], band: &[u32], done: u8, mut reach: impl FnMut(&March, &[u8], usize)) {
        let mut heap: BinaryHeap<Wait> = band.iter().enumerate().map(|(n, i)| Wait(0.0, n as u32, *i)).collect();
        let mut n = heap.len() as u32;
        let (w, h) = (self.w, self.h);
        while let Some(Wait(_, _, at)) = heap.pop() {
            let at = at as usize;
            f[at] = done;
            for i in [at.wrapping_sub(w), at.wrapping_sub(1), at + w, at + 1] {
                let (x, y) = (i % w, i / w);
                if i >= w * h || x == 0 || y == 0 || f[i] != INSIDE {
                    continue;
                }
                let d = self.arrive(f, i);
                self.t[i] = d;
                reach(self, f, i);
                f[i] = BAND;
                heap.push(Wait(d, n, i as u32));
                n += 1;
            }
        }
    }
}

/// cv2.inpaint(INPAINT_TELEA): the pixels of `pic` where `hole` is set filled from their rims, in place. Holes too far
/// from each other to see one another are filled at once.
pub fn fill(pic: &mut [[u8; 3]], hole: &[bool], w: usize, h: usize, radius: f64) {
    let range = (radius.round_ties_even() as i64).clamp(1, 100);
    let (part, sizes) = parts(&dilate(hole, w, h, range as usize + 1), w, h);
    let from: &[[u8; 3]] = pic;
    let done: Vec<Vec<(u32, [u8; 3])>> = (1..sizes.len() as u32).into_par_iter().map(|l| {
        let own: Vec<bool>;
        let mine = if sizes.len() == 2 { hole } else {
            own = hole.iter().zip(&part).map(|(h, p)| *h && *p == l).collect();
            &own
        };
        fill_part(from, mine, w, h, range)
    }).collect();
    done.into_iter().flatten().for_each(|(i, c)| pic[i as usize] = c);
}

/// The filled pixels of holes near each other.
fn fill_part(pic: &[[u8; 3]], hole: &[bool], w: usize, h: usize, range: i64) -> Vec<(u32, [u8; 3])> {
    let Some((x0, y0, x1, y1)) = bounds(hole, w, h) else { return Vec::new() };
    // nothing farther than twice the radius from a hole is read: only that box is worked on
    let grow = 2 * range as usize + 3;
    let (x0, y0, x1, y1) = (x0.saturating_sub(grow), y0.saturating_sub(grow), (x1 + grow).min(w), (y1 + grow).min(h));
    let (bw, bh) = (x1 - x0, y1 - y0);
    let (ew, eh) = (bw + 2, bh + 2);
    let mut mask = vec![false; ew * eh];
    for y in 0..bh {
        for x in 0..bw {
            mask[(y + 1) * ew + x + 1] = hole[(y + y0) * w + x + x0];
        }
    }
    let inner = |i: usize| !i.is_multiple_of(ew) && i % ew < ew - 1 && i / ew > 0 && i / ew < eh - 1;
    let mut f = vec![KNOWN; ew * eh];
    let mut band = Vec::new();
    for i in (0..ew * eh).filter(|i| inner(*i)) {
        if mask[i] {
            f[i] = INSIDE;
        } else if mask[i - 1] || mask[i + 1] || mask[i - ew] || mask[i + ew] {
            f[i] = BAND;
            band.push(i as u32);
        }
    }
    let mut m = March { w: ew, h: eh, t: vec![1e6; ew * eh] };
    band.iter().for_each(|i| m.t[*i as usize] = 0.0);
    // how far the known pixels round a hole are from its rim, as a time before
    let r = range as usize;
    let wide = dilate(&mask, ew, eh, r);
    let mut near: Vec<u8> = (0..ew * eh).map(|i| if wide[i] && inner(i) && f[i] == KNOWN { INSIDE } else { KNOWN }).collect();
    m.run(&mut near, &band, CHANGE, |_, _, _| {});
    for (i, n) in near.iter().enumerate() {
        if *n == CHANGE {
            m.t[i] = -m.t[i];
        }
    }
    let mut own: Vec<[f32; 4]> = (y0..y1).flat_map(|y| pic[y * w + x0..y * w + x1].iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 0.0])).collect();
    let at = |k: usize, l: usize| k * bw + l;
    // the pixels round one it is filled from, nearest rows first as OpenCV walks them: how far each is and what that weighs
    let n = range as i32;
    let near: Vec<(isize, f32, f32, f32)> = (-n..=n).flat_map(|k| (-n..=n).map(move |l| (k, l)))
        .filter(|(k, l)| (*k, *l) != (0, 0) && k * k + l * l <= n * n)
        .map(|(k, l)| {
            let r = (k * k + l * l) as f32 as f64;
            (k as isize * ew as isize + l as isize, -l as f32, -k as f32, (1.0 / (r * r.sqrt())) as f32)
        }).collect();
    m.run(&mut f, &band, KNOWN, |m, f, i| {
        let (y, x) = (i / ew, i % ew);
        let t = |i: usize| m.t[i];
        let slope = |a: usize, b: usize| match (f[b] != INSIDE, f[a] != INSIDE) {
            (true, true) => (t(b) - t(a)) * 0.5,
            (true, false) => t(b) - t(i),
            (false, true) => t(i) - t(a),
            _ => 0.0,
        };
        let g = [slope(i - 1, i + 1), slope(i - ew, i + ew)];
        let ti = t(i);
        let zero = [0f32; 4];
        let (mut ia, mut jx, mut jy, mut s) = (zero, zero, zero, 1e-20f32);
        for &(o, rx, ry, dst) in &near {
            let q = i as isize + o;
            // (a row past either end of the picture; a column is told by the row it wraps to)
            let (k, l) = (y as i32 - ry as i32, x as i32 - rx as i32);
            if k < 1 || l < 1 || k > eh as i32 - 2 || l > ew as i32 - 2 || f[q as usize] == INSIDE {
                continue;
            }
            let (q, k, l) = (q as usize, k as usize, l as usize);
            let lev = (1.0 / (1.0 + (t(q) - ti).abs() as f64)) as f32;
            let mut dir = rx * g[0] + ry * g[1];
            if (dir.abs() as f64) <= 0.01 {
                dir = 0.000001;
            }
            let wt = (dst * lev * dir).abs();
            // (OpenCV reads the slopes a pixel off at the picture's own edges)
            let (km, lm) = (k - 1 + (k == 1) as usize, l - 1 + (l == 1) as usize);
            let (kp, lp) = (k - 1 - (k == eh - 2) as usize, l - 1 - (l == ew - 2) as usize);
            let here = own[at(km, lm)];
            let minus = |a: [f32; 4], b: [f32; 4], by: f32| -> [f32; 4] { std::array::from_fn(|c| (a[c] - b[c]) * by) };
            let gx = match (f[q + 1] != INSIDE, f[q - 1] != INSIDE) {
                (true, true) => minus(own[at(km, lp + 1)], own[at(km, lm - 1)], 2.0),
                (true, false) => minus(own[at(km, lp + 1)], here, 1.0),
                (false, true) => minus(own[at(km, lp)], own[at(km, lm - 1)], 1.0),
                _ => zero,
            };
            let gy = match (f[q + ew] != INSIDE, f[q - ew] != INSIDE) {
                (true, true) => minus(own[at(kp + 1, lm)], own[at(km - 1, lm)], 2.0),
                (true, false) => minus(own[at(kp + 1, lm)], here, 1.0),
                (false, true) => minus(own[at(kp, lm)], own[at(km - 1, lm)], 1.0),
                _ => zero,
            };
            let c = own[at(k - 1, l - 1)];
            for j in 0..4 {
                ia[j] += wt * c[j];
                jx[j] -= wt * (gx[j] * rx);
                jy[j] -= wt * (gy[j] * ry);
            }
            s += wt;
        }
        own[at(y - 1, x - 1)] = std::array::from_fn(|c| {
            let j = ((jx[c] * jx[c] + jy[c] * jy[c]) as f64).sqrt() + 1e-20f32 as f64;
            let v = ((ia[c] / s) as f64 + (jx[c] + jy[c]) as f64 / j + 0.5) as f32;
            v.round_ties_even().clamp(0.0, 255.0)
        });
    });
    (0..bw * bh).filter(|i| mask[(i / bw + 1) * ew + i % bw + 1])
        .map(|i| (((i / bw + y0) * w + i % bw + x0) as u32, [own[i][0] as u8, own[i][1] as u8, own[i][2] as u8])).collect()
}

/// The box (x0, y0, x1, y1) of what is set.
pub fn bounds(m: &[bool], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let mut b = (w, h, 0, 0);
    for (y, row) in m.chunks_exact(w).enumerate() {
        if let Some(a) = row.iter().position(|v| *v) {
            let z = row.iter().rposition(|v| *v).unwrap_or(a);
            b = (b.0.min(a), b.1.min(y), b.2.max(z + 1), y + 1);
        }
    }
    (b.2 > 0).then_some(b)
}

/// `m` grown by `r` pixels each way (a square of 2r + 1).
pub fn dilate(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let line = |src: &[bool], dst: &mut [bool], start: usize, step: usize, n: usize| {
        let mut left = 0;
        let mut ahead = (0..r.min(n)).rev().find(|i| src[start + i * step]).map_or(0, |i| i + r + 1);
        for i in 0..n {
            if i + r < n && src[start + (i + r) * step] {
                ahead = i + 2 * r + 1;
            }
            left = left.max(ahead);
            dst[start + i * step] = i < left;
        }
    };
    let (mut a, mut b) = (vec![false; w * h], vec![false; w * h]);
    (0..h).for_each(|y| line(m, &mut a, y * w, 1, w));
    (0..w).for_each(|x| line(&a, &mut b, x, w, h));
    b
}
