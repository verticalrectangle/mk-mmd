//! What a thing covers, seen from any side: its outline, exact between the pixels.
//!
//! No triangle is filled. Seen from one side only the edges between a face that looks at the viewer and one that looks
//! away can bound the picture; every edge inside cancels out. So those few are found (one pass over the faces, one over
//! the edges), and each row of the picture is filled between where they cross it. The crossings keep their fraction of a
//! pixel and the edge they came from, so a place on the outline is also a place on the thing. Open sheets and forms
//! through each other need nothing special: a row is covered where the crossings before it do not add up to nothing.
use std::sync::Arc;

use glam::{DVec2, DVec3, Vec3};

use super::Placed;
use super::body::Body;
use super::wide::fast;

const NONE: u32 = u32::MAX;

/// Where the viewer stands and what the picture shows. World axes: +Z up, the front looks to -Y, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// The picture's right and up in the world, unit vectors.
    pub right: DVec3,
    pub up: DVec3,
    /// The point in the picture's middle.
    pub centre: DVec3,
    /// How much of the plane through `centre` the picture's height shows.
    pub height: f64,
    /// How far from `centre` the eye is; none: everything is seen from the same side.
    pub distance: Option<f64>,
}

/// The sides by name: where the viewer stands.
pub const SIDES: [&str; 6] = ["front", "back", "left", "right", "top", "bottom"];

impl View {
    /// A side by its name, framing nothing yet ([`View::framing`]).
    pub fn side(name: &str) -> Option<View> {
        let (right, up) = match name {
            "front" => (DVec3::X, DVec3::Z),
            "back" => (DVec3::NEG_X, DVec3::Z),
            "left" => (DVec3::NEG_Y, DVec3::Z),
            "right" => (DVec3::Y, DVec3::Z),
            "top" => (DVec3::X, DVec3::Y),
            "bottom" => (DVec3::X, DVec3::NEG_Y),
            _ => return None,
        };
        Some(View { right, up, centre: DVec3::ZERO, height: 1.0, distance: None })
    }

    /// Seen from the direction `from` (from the thing to the viewer), upright.
    pub fn from(from: DVec3) -> View {
        let d = from.normalize_or(DVec3::NEG_Y);
        let right = DVec3::Z.cross(d);
        let right = if right.length() > 1e-6 { right.normalize() } else { DVec3::X };
        View { right, up: d.cross(right), centre: DVec3::ZERO, height: 1.0, distance: None }
    }

    /// From the thing to the viewer.
    pub fn toward(&self) -> DVec3 {
        self.right.cross(self.up)
    }

    /// The same side, the box lo..hi in the picture's middle with a twentieth of room on every side.
    pub fn framing(self, lo: DVec3, hi: DVec3) -> View {
        let half = (hi - lo) / 2.0;
        let wide = |d: DVec3| (half * d.abs()).element_sum() * 2.0;
        View { centre: (lo + hi) / 2.0, height: (wide(self.right).max(wide(self.up)) * 1.1).max(1e-9), ..self }
    }

    /// Where a point is in the picture: metres right of and above its middle, on the plane through `centre`.
    pub fn flat(&self, p: DVec3) -> DVec2 {
        let q = p - self.centre;
        let k = self.distance.map_or(1.0, |d| d / (d - q.dot(self.toward())).max(1e-9));
        DVec2::new(q.dot(self.right), q.dot(self.up)) * k
    }
}

/// The edges that can bound a form's picture from one side: two vertices, and what crossing it rightward adds.
pub struct Silhouette(Vec<([u32; 2], i32)>);

fast! {
    fn front_faces(plane: &[Vec<f32>; 4], eye: Vec3, near: f32, out: &mut Vec<i8>) {
        // near 1: the eye is a point; 0: a direction
        let n = plane[0].len();
        out.clear();
        out.resize(n, 0);
        let (x, y, z, d) = (&plane[0][..n], &plane[1][..n], &plane[2][..n], &plane[3][..n]);
        for (i, o) in out[..n].iter_mut().enumerate() {
            let s = x[i] * eye.x + y[i] * eye.y + z[i] * eye.z - near * d[i];
            *o = if s >= 0.0 { 1 } else { -1 };
        }
    }
}

impl Silhouette {
    /// `eye` in the body's frame: a direction, or a point.
    fn new(b: &Body, eye: Vec3, point: bool) -> Silhouette {
        let mut s = Vec::new();
        front_faces(&b.plane, eye, if point { 1.0 } else { 0.0 }, &mut s);
        let mut out = Vec::with_capacity(b.edges.len() / 16 + 64);
        for e in &b.edges {
            let one = s[e.f[0] as usize] as i32;
            let two = if e.f[1] == NONE { 0 } else { s[e.f[1] as usize] as i32 };
            let c = if e.same { one + two } else { one - two };
            if c != 0 {
                out.push(([e.a, e.b], c));
            }
        }
        Silhouette(out)
    }

    fn of(b: &Body, eye: Vec3, point: bool) -> Arc<Silhouette> {
        if point {
            return Arc::new(Silhouette::new(b, eye, true));
        }
        let key = (eye * 1e6).round().as_ivec3().to_array();
        let mut kept = b.sides.lock().expect("no view panicked");
        if let Some(s) = kept.get(&key) {
            return s.clone();
        }
        let s = Arc::new(Silhouette::new(b, eye, false));
        // a camera that wanders is not worth remembering
        if kept.len() < 32 {
            kept.insert(key, s.clone());
        }
        s
    }
}

/// A covered stretch of a row (or a column): from, to in pixels, and the edge at either end.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub from: f32,
    pub to: f32,
    pub by: [Edge; 2],
}

/// Which form's edge an outline's place comes from, and how far along it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub form: u32,
    pub v: [u32; 2],
    pub along: f32,
}
const NO_EDGE: Edge = Edge { form: NONE, v: [NONE; 2], along: 0.0 };

/// The covered stretches of every row, or of every column.
#[derive(Clone, Debug, Default)]
pub struct Runs {
    first: Vec<u32>,
    runs: Vec<Run>,
}
impl Runs {
    pub fn line(&self, i: usize) -> &[Run] {
        &self.runs[self.first[i] as usize..self.first[i + 1] as usize]
    }
}

/// An edge in the picture.
struct Seg {
    p: [[f32; 2]; 2],
    add: i32,
    edge: Edge,
}

#[derive(Clone, Copy)]
struct Crossing {
    x: f32,
    add: i32,
    edge: Edge,
}

/// Fills lines: `across` is the axis along a line (0: rows, 1: columns).
fn fill(segs: &[Seg], lines: usize, across: usize) -> Runs {
    let up = 1 - across;
    let mut first = vec![0u32; lines + 2];
    // the lines whose middle a segment passes, its lower end counted, its upper one not
    let span = |s: &Seg| {
        let (a, b) = (s.p[0][up], s.p[1][up]);
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let from = (lo - 0.5).ceil().max(0.0) as usize;
        let to = ((hi - 0.5).ceil().max(0.0) as usize).min(lines);
        from..to.max(from)
    };
    for s in segs {
        for i in span(s) {
            first[i + 2] += 1;
        }
    }
    (2..first.len()).for_each(|i| first[i] += first[i - 1]);
    let mut all = vec![Crossing { x: 0.0, add: 0, edge: NO_EDGE }; first[lines + 1] as usize];
    for s in segs {
        let [a, b] = s.p;
        let k = 1.0 / (b[up] - a[up]);
        // columns are walked the other way round, so what is added turns its sign
        let add = if (b[up] > a[up]) == (across == 0) { s.add } else { -s.add };
        for i in span(s) {
            let t = (i as f32 + 0.5 - a[up]) * k;
            all[first[i + 1] as usize] = Crossing { x: a[across] + (b[across] - a[across]) * t, add, edge: Edge { along: t, ..s.edge } };
            first[i + 1] += 1;
        }
    }
    let mut out = Runs { first: Vec::with_capacity(lines + 1), runs: Vec::with_capacity(all.len() / 2) };
    out.first.push(0);
    for i in 0..lines {
        let own = &mut all[first[i] as usize..first[i + 1] as usize];
        if own.len() > 24 {
            own.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        } else {
            for i in 1..own.len() {
                let mut j = i;
                while j > 0 && own[j - 1].x > own[j].x {
                    own.swap(j - 1, j);
                    j -= 1;
                }
            }
        }
        let mut sum = 0;
        let mut open: Option<Crossing> = None;
        for c in own.iter() {
            let was = sum;
            sum += c.add;
            if was == 0 && sum != 0 {
                open = Some(*c);
            } else if was != 0
                && sum == 0
                && let Some(o) = open.take()
            {
                // two forms that share a face make one stretch
                match out.runs[out.first[i] as usize..].last_mut() {
                    Some(r) if o.x - r.to < 1e-3 => (r.to, r.by[1]) = (c.x, c.edge),
                    _ => out.runs.push(Run { from: o.x, to: c.x, by: [o.edge, c.edge] }),
                }
            }
        }
        out.first.push(out.runs.len() as u32);
    }
    out
}

/// What is covered in a picture. Row 0 is the top one, a pixel's middle is at a half.
#[derive(Clone, Debug)]
pub struct Outline {
    pub view: View,
    /// Width and height, pixels.
    pub size: [usize; 2],
    pub rows: Runs,
    pub cols: Runs,
    /// A bit a pixel, `words` to a row.
    pub bits: Vec<u64>,
    pub words: usize,
}

/// A place on an outline.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    /// Pixels.
    pub at: [f32; 2],
    pub edge: Edge,
}

fn bits_of(rows: &Runs, w: usize, h: usize) -> (Vec<u64>, usize) {
    let words = w.div_ceil(64);
    let mut bits = vec![0u64; words * h];
    for y in 0..h {
        let row = &mut bits[y * words..(y + 1) * words];
        for r in rows.line(y) {
            let a = (r.from - 0.5).ceil().max(0.0) as usize;
            let b = ((r.to - 0.5).ceil().max(0.0) as usize).min(w);
            if a >= b {
                continue;
            }
            let (i, j) = (a / 64, (b - 1) / 64);
            let (lo, hi) = (!0u64 << (a % 64), !0u64 >> (63 - (b - 1) % 64));
            if i == j {
                row[i] |= lo & hi;
            } else {
                row[i] |= lo;
                row[i + 1..j].fill(!0);
                row[j] |= hi;
            }
        }
    }
    (bits, words)
}

impl Outline {
    /// Forms seen from one side, in a picture of `size` pixels, with or without what stands round them all.
    pub fn draw(forms: &[Placed], view: &View, size: [usize; 2], backdrop: bool) -> Outline {
        let [w, h] = size;
        let k = h as f64 / view.height;
        let toward = view.toward();
        let mut segs = Vec::new();
        for (i, f) in forms.iter().enumerate().filter(|f| backdrop || !f.1.backdrop) {
            let turn = f.turn.transpose();
            let local = |d: DVec3| (turn * d).as_vec3();
            let (r, u, t) = (local(view.right), local(view.up), local(toward));
            let q = f.at - view.centre;
            let (ox, oy, oz) = (q.dot(view.right), q.dot(view.up), q.dot(toward));
            let eye = view.distance.map(|d| (turn * (view.centre + toward * d - f.at)).as_vec3());
            let edges = Silhouette::of(&f.body, eye.unwrap_or(t), eye.is_some());
            let (kx, x0) = (k as f32, (w as f64 / 2.0 + ox * k) as f32);
            let (ky, y0) = (k as f32, (h as f64 / 2.0 - oy * k) as f32);
            let flat = |v: u32| {
                let p = f.body.v[v as usize];
                match view.distance {
                    None => [x0 + p.dot(r) * kx, y0 - p.dot(u) * ky],
                    Some(d) => {
                        let s = d as f32 / (d as f32 - oz as f32 - p.dot(t)).max(1e-6);
                        [w as f32 / 2.0 + (ox as f32 + p.dot(r)) * kx * s, h as f32 / 2.0 - (oy as f32 + p.dot(u)) * ky * s]
                    }
                }
            };
            segs.extend(edges.0.iter().map(|&(v, add)| Seg { p: v.map(flat), add, edge: Edge { form: i as u32, v, along: 0.0 } }));
        }
        let rows = fill(&segs, h, 0);
        let cols = fill(&segs, w, 1);
        let (bits, words) = bits_of(&rows, w, h);
        Outline { view: *view, size, rows, cols, bits, words }
    }

    /// The outline of what is over a half in a picture of numbers, rows top first (a photo's mask).
    pub fn of_mask(mask: &[f32], size: [usize; 2], view: &View) -> Outline {
        let [w, h] = size;
        let lines = |n: usize, m: usize, at: &dyn Fn(usize, usize) -> f32| {
            let mut out = Runs { first: vec![0], runs: Vec::new() };
            for i in 0..n {
                let mut from = (at(i, 0) > 0.5).then_some(0.0);
                for j in 1..m {
                    let (a, b) = (at(i, j - 1), at(i, j));
                    if (a > 0.5) != (b > 0.5) {
                        let x = j as f32 - 0.5 + (0.5 - a) / (b - a);
                        match from.take() {
                            Some(f) => out.runs.push(Run { from: f, to: x, by: [NO_EDGE; 2] }),
                            None => from = Some(x),
                        }
                    }
                }
                if let Some(f) = from {
                    out.runs.push(Run { from: f, to: m as f32, by: [NO_EDGE; 2] });
                }
                out.first.push(out.runs.len() as u32);
            }
            out
        };
        let rows = lines(h, w, &|y, x| mask[y * w + x]);
        let cols = lines(w, h, &|x, y| mask[y * w + x]);
        let (bits, words) = bits_of(&rows, w, h);
        Outline { view: *view, size, rows, cols, bits, words }
    }

    /// Whether a pixel is covered.
    pub fn covers(&self, x: isize, y: isize) -> bool {
        let [w, h] = self.size;
        x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && self.bits[y as usize * self.words + x as usize / 64] >> (x as usize % 64) & 1 == 1
    }

    /// Covered pixels.
    pub fn count(&self) -> u32 {
        self.bits.iter().map(|b| b.count_ones()).sum()
    }

    /// Metres a pixel.
    pub fn pixel(&self) -> f64 {
        self.view.height / self.size[1] as f64
    }

    /// The box of what is covered: from and to, pixels.
    pub fn frame(&self) -> Option<[[f32; 2]; 2]> {
        let mut o = [[f32::INFINITY; 2], [f32::NEG_INFINITY; 2]];
        for r in &self.rows.runs {
            o[0][0] = o[0][0].min(r.from);
            o[1][0] = o[1][0].max(r.to);
        }
        for r in &self.cols.runs {
            o[0][1] = o[0][1].min(r.from);
            o[1][1] = o[1][1].max(r.to);
        }
        (o[0][0] < o[1][0] && o[0][1] < o[1][1]).then_some(o)
    }

    /// Places all along the outline, about a pixel apart, in no order. What the picture's border cuts is none.
    pub fn marks(&self) -> Vec<Mark> {
        let mut out = Vec::with_capacity(2 * (self.rows.runs.len() + self.cols.runs.len()));
        for (axis, runs) in [&self.rows, &self.cols].into_iter().enumerate() {
            let most = self.size[axis] as f32;
            for i in 0..self.size[1 - axis] {
                for r in runs.line(i) {
                    for (x, edge) in [(r.from, r.by[0]), (r.to, r.by[1])] {
                        if x > 0.0 && x < most {
                            let m = i as f32 + 0.5;
                            out.push(Mark { at: if axis == 0 { [x, m] } else { [m, x] }, edge });
                        }
                    }
                }
            }
        }
        out
    }

    /// The outline as closed lines, metres right of and above the picture's middle: the thing on their left. `slack`:
    /// how far, in pixels, a line may leave the outline to be shorter (0.25 is not seen).
    pub fn lines(&self, slack: f32) -> Vec<Vec<DVec2>> {
        let [w, h] = [self.size[0] as isize, self.size[1] as isize];
        // where the outline passes between two pixels' middles, by the left or the upper one
        let at = |x: isize, y: isize| ((y + 1) * (w + 2) + x + 1) as usize;
        let mut cross = [vec![f32::NAN; ((w + 2) * (h + 2)) as usize], vec![f32::NAN; ((w + 2) * (h + 2)) as usize]];
        for (axis, runs) in [&self.rows, &self.cols].into_iter().enumerate() {
            for i in 0..self.size[1 - axis] {
                for r in runs.line(i) {
                    for x in [r.from, r.to] {
                        let j = ((x - 0.5).floor() as isize).clamp(-1, self.size[axis] as isize - 1);
                        let k = if axis == 0 { at(j, i as isize) } else { at(i as isize, j) };
                        cross[axis][k] = x;
                    }
                }
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                // start where the thing begins from the left
                if !self.covers(x, y) || self.covers(x - 1, y) || seen.contains(&(x, y)) {
                    continue;
                }
                // walk with the thing on the left: down its left side first. (x, y): the covered pixel, d: from it to the
                // empty one beside it
                let start = (x, y, (-1isize, 0isize));
                let mut c = start;
                let mut line: Vec<[f32; 2]> = Vec::new();
                loop {
                    let (px, py, d) = c;
                    if d == (-1, 0) {
                        seen.insert((px, py));
                    }
                    let edge = |axis: usize, k: usize, mid: f32| if cross[axis][k].is_nan() { mid } else { cross[axis][k] };
                    line.push(match d {
                        (-1, 0) => [edge(0, at(px - 1, py), px as f32), py as f32 + 0.5],
                        (1, 0) => [edge(0, at(px, py), px as f32 + 1.0), py as f32 + 0.5],
                        (0, -1) => [px as f32 + 0.5, edge(1, at(px, py - 1), py as f32)],
                        _ => [px as f32 + 0.5, edge(1, at(px, py), py as f32 + 1.0)],
                    });
                    // onward: square to d, turning toward the empty side
                    let f = (d.1, -d.0);
                    let (ax, ay) = (px + f.0, py + f.1);
                    c = if self.covers(ax + d.0, ay + d.1) && self.covers(ax, ay) {
                        (ax + d.0, ay + d.1, (-f.0, -f.1))
                    } else if self.covers(ax, ay) {
                        (ax, ay, d)
                    } else {
                        (px, py, f)
                    };
                    if c == start || line.len() > 8 * (w * h) as usize {
                        break;
                    }
                }
                let line = shorten(&line, slack);
                let k = self.pixel();
                out.push(line.into_iter().map(|[x, y]| DVec2::new(x as f64 - w as f64 / 2.0, h as f64 / 2.0 - y as f64) * k).collect());
            }
        }
        out
    }

    /// Where a mark is on the thing: the form's number and the point in the world.
    pub fn on_thing(&self, forms: &[Placed], m: &Mark) -> Option<(usize, DVec3)> {
        let f = forms.get(m.edge.form as usize)?;
        let [a, b] = m.edge.v.map(|v| f.world(f.body.v[v as usize]));
        let mut t = m.edge.along as f64;
        if let Some(d) = self.view.distance {
            // a step along the picture is not the same step along the edge
            let far = |p: DVec3| d - (p - self.view.centre).dot(self.view.toward());
            let (za, zb) = (far(a), far(b));
            t = t * za / (zb + t * (za - zb));
        }
        Some((m.edge.form as usize, a.lerp(b, t)))
    }
}

/// A closed line with fewer points, none of the old ones farther than `slack` from it.
fn shorten(p: &[[f32; 2]], slack: f32) -> Vec<[f32; 2]> {
    if slack <= 0.0 || p.len() < 8 {
        return p.to_vec();
    }
    let half = p.len() / 2;
    let mut keep = vec![false; p.len() + 1];
    (keep[0], keep[half], keep[p.len()]) = (true, true, true);
    let mut todo = vec![(0, half), (half, p.len())];
    while let Some((a, b)) = todo.pop() {
        let (s, e) = (p[a], p[b % p.len()]);
        let d = [e[0] - s[0], e[1] - s[1]];
        let l = d[0].hypot(d[1]);
        let off = |q: [f32; 2]| {
            let w = [q[0] - s[0], q[1] - s[1]];
            if l > 1e-6 { ((w[0] * d[1] - w[1] * d[0]) / l).abs() } else { w[0].hypot(w[1]) }
        };
        if let Some((i, far)) = (a + 1..b).map(|i| (i, off(p[i]))).max_by(|x, y| x.1.total_cmp(&y.1))
            && far > slack
        {
            keep[i] = true;
            todo.extend([(a, i), (i, b)]);
        }
    }
    (0..p.len()).filter(|&i| keep[i]).map(|i| p[i]).collect()
}
