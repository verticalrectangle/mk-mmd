//! The move, scale and turn that most of a set of points made (RANSAC, then the best fit of those), as OpenCV's
//! `estimateAffinePartial2D` finds it: the same points kept, by its own random draws, and the same fit (grade A). The ways
//! are OpenCV's, Apache 2.0.

/// A move, a scale and a turn: x' = a x - b y + tx, y' = b x + a y + ty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity {
    /// Nothing moved.
    pub const NONE: Similarity = Similarity { a: 1.0, b: 0.0, tx: 0.0, ty: 0.0 };

    pub fn at(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        [x * self.a - y * self.b + self.tx, x * self.b + y * self.a + self.ty]
    }

    /// This one after `first`.
    pub fn after(&self, first: &Similarity) -> Similarity {
        let [tx, ty] = self.at([first.tx, first.ty]);
        Similarity { a: self.a * first.a - self.b * first.b, b: self.b * first.a + self.a * first.b, tx, ty }
    }

    pub fn rows(&self) -> [f64; 6] {
        [self.a, -self.b, self.tx, self.b, self.a, self.ty]
    }

    /// The one that takes two points onto two others.
    fn of_two(p: [[f32; 2]; 2], q: [[f32; 2]; 2]) -> Similarity {
        let [[x1, y1], [x2, y2]] = p.map(|p| p.map(f64::from));
        let [[u1, v1], [u2, v2]] = q.map(|p| p.map(f64::from));
        let d = 1.0 / ((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
        let (u, v, cross) = (u1 - u2, v1 - v2, x1 * y2 - x2 * y1);
        Similarity {
            a: d * (u * (x1 - x2) + v * (y1 - y2)),
            b: d * (v * (x1 - x2) - u * (y1 - y2)),
            tx: d * (v * cross - (u1 * y2 - u2 * y1) * (y1 - y2) - (u1 * x2 - u2 * x1) * (x1 - x2)),
            ty: d * (-u * cross - (v1 * x2 - v2 * x1) * (x1 - x2) - (v1 * y2 - v2 * y1) * (y1 - y2)),
        }
    }
}

/// OpenCV's random numbers.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = u64::from(self.0 as u32) * 4_164_903_690 + (self.0 >> 32);
        self.0 as u32 as usize % n
    }
}

/// Draws RANSAC makes at most, and how sure it is to be to have drawn a clean pair.
const DRAWS: usize = 4000;
const SURE: f64 = 0.999;

/// How many draws are enough when a share `bad` of the points is off.
fn enough(bad: f64, most: usize) -> usize {
    let none = 1.0 - (1.0 - bad).powi(2);
    if none < f64::MIN_POSITIVE {
        return 0;
    }
    let (sure, none) = ((1.0 - SURE).ln(), none.ln());
    if none >= 0.0 || -sure >= most as f64 * -none { most } else { (sure / none).round_ties_even() as usize }
}

/// The similarity most of `p` (three points or more) made onto `q`, and which of them lie within `near` of where it takes
/// them. None: there is none.
pub fn fit(p: &[[f32; 2]], q: &[[f32; 2]], near: f64) -> Option<(Similarity, Vec<bool>)> {
    let n = p.len();
    let near = (near * near) as f32;
    let mut rng = Rng(u64::MAX);
    let (mut best, mut most, mut draws) = (None, 1, DRAWS);
    let mut i = 0;
    while i < draws {
        i += 1;
        let one = rng.below(n);
        let two = std::iter::repeat_with(|| rng.below(n)).find(|&k| k != one)?;
        let s = Similarity::of_two([p[one], p[two]], [q[one], q[two]]);
        let kept = p.iter().zip(q).filter(|(p, q)| off(&s, **p, **q) <= near).count();
        if kept > most {
            (best, most) = (Some(s), kept);
            draws = enough((n - kept) as f64 / n as f64, draws);
        }
    }
    let s = best?;
    let keep: Vec<bool> = p.iter().zip(q).map(|(p, q)| off(&s, *p, *q) <= near).collect();
    let pairs: Vec<_> = p.iter().zip(q).zip(&keep).filter(|(_, k)| **k).map(|((p, q), _)| (p.map(f64::from), q.map(f64::from))).collect();
    Some((refined(s, &pairs), keep))
}

/// How far (squared) a point is from where the similarity takes it.
#[inline]
fn off(s: &Similarity, p: [f32; 2], q: [f32; 2]) -> f32 {
    let [a, b, c, d, e, f] = s.rows().map(|v| v as f32);
    let x = a * p[0] + b * p[1] + c - q[0];
    let y = d * p[0] + e * p[1] + f - q[1];
    x * x + y * y
}

type V4 = [f64; 4];

/// The similarity nearest all the pairs, in steps from `s` (Levenberg and Marquardt).
///
/// The steps are OpenCV's, its look at the curve ahead of each (`BEND`) included. There is no curve here: what that look
/// finds is rounding, a hundred million times over (some 1e-5 px at the seat), and the frames after hang on it. So the
/// sums run in the very order OpenCV's do ([`dot`], [`square`]), and the fit is the Python's to the last bit.
fn refined(s: Similarity, pairs: &[([f64; 2], [f64; 2])]) -> Similarity {
    const STEPS: usize = 20;
    const SMALL: f64 = 1e-6;
    const BEND: f64 = 1e-4;
    // how each miss changes with a, b, tx and ty: two rows a point, kept as columns
    let slopes: [Vec<f64>; 4] = [
        pairs.iter().flat_map(|([x, y], _)| [*x, *y]).collect(),
        pairs.iter().flat_map(|([x, y], _)| [-y, *x]).collect(),
        pairs.iter().flat_map(|_| [1.0, 0.0]).collect(),
        pairs.iter().flat_map(|_| [0.0, 1.0]).collect(),
    ];
    // whole numbers, as the corners are
    let curve: [V4; 4] = std::array::from_fn(|i| std::array::from_fn(|j| slopes[i].iter().zip(&slopes[j]).map(|(a, b)| a * b).sum()));
    let misses = |h: &V4, out: &mut Vec<f64>| {
        out.clear();
        out.extend(pairs.iter().flat_map(|([x, y], q)| [h[0] * x - h[1] * y + h[2] - q[0], h[1] * x + h[0] * y + h[3] - q[1]]));
    };
    let pull = |miss: &[f64]| -> V4 { std::array::from_fn(|i| dot(&slopes[i], miss)) };
    let mut h = [s.a, s.b, s.tx, s.ty];
    let mut miss = Vec::with_capacity(2 * pairs.len());
    misses(&h, &mut miss);
    let (mut slope, mut energy) = (pull(&miss), square(&miss));
    let (mut hold, mut harder) = (1e-4, 2.0);
    for _ in 0..STEPS {
        let extra: V4 = std::array::from_fn(|i| (curve[i][i] * hold).clamp(1e-6, 1e32));
        let mut m = curve;
        (0..4).for_each(|i| m[i][i] = extra[i] + curve[i][i]);
        let m = Solver::of(m);
        let mut step = m.solve(slope.map(|v| -v));
        let hoped = -0.5 * (0..4).map(|i| step[i] * (slope[i] - extra[i] * step[i])).sum::<f64>();
        let length = step.iter().map(|v| v * v).sum::<f64>();
        misses(&std::array::from_fn(|i| h[i] + step[i] * BEND), &mut miss);
        let ahead = pull(&miss);
        const MORE: f64 = 1.0 / (BEND * BEND);
        let bend = m.solve(std::array::from_fn(|i| {
            let more = slope[i].mul_add(BEND - 1.0, ahead[i]);
            -more.mul_add(MORE, BEND * extra[i] * step[i] * MORE)
        }));
        if (bend.iter().map(|v| v * v).sum::<f64>() / length).sqrt() < 1.0 {
            (0..4).for_each(|i| step[i] += bend[i] * 0.5);
        }
        let to: V4 = std::array::from_fn(|i| h[i] + step[i]);
        misses(&to, &mut miss);
        let left = square(&miss);
        let gain = energy - left;
        if gain < 0.0 || gain.is_nan() {
            hold *= harder;
            harder *= 2.0;
            if hold >= 1e32 {
                break;
            }
            continue;
        }
        hold *= (1.0f64 / 3.0).max(1.0 - (2.0 * (gain / hoped) - 1.0).powi(3));
        harder = 2.0;
        let flat = slope.iter().all(|v| v.abs() < SMALL);
        (h, energy) = (to, left);
        if flat || length < SMALL || gain / left < SMALL {
            break;
        }
        slope = pull(&miss);
    }
    Similarity { a: h[0], b: h[1], tx: h[2], ty: h[3] }
}

/// The sum of the products, added in the order OpenCV's matrix product adds them: few in four sums side by side, many one
/// after the other in blocks of 256, each rounded once.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    const BLOCK: usize = 256;
    if a.len() < 100 {
        let mut s = [0.0; 4];
        let ((a4, a), (b4, b)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
        a4.iter().zip(b4).for_each(|(a, b)| (0..4).for_each(|i| s[i] += a[i] * b[i]));
        a.iter().zip(b).for_each(|(a, b)| s[0] += a * b);
        return s[0] + s[1] + s[2] + s[3];
    }
    let (mut at, mut sum) = (0, 0.0);
    while at < a.len() {
        let n = match a.len() - at {
            n if n >= 2 * BLOCK => BLOCK,
            n if n > BLOCK => (n / 2).next_multiple_of(4),
            n => n,
        };
        sum += a[at..at + n].iter().zip(&b[at..at + n]).fold(0.0, |s: f64, (a, b)| a.mul_add(*b, s));
        at += n;
    }
    sum
}

/// The sum of the squares, in OpenCV's order: sixteen sums side by side, then what is left over.
fn square(v: &[f64]) -> f64 {
    let (whole, rest) = v.as_chunks::<16>();
    let mut s = [0.0; 16];
    whole.iter().for_each(|v| (0..16).for_each(|i| s[i] = v[i].mul_add(v[i], s[i])));
    let four: V4 = std::array::from_fn(|i| s[i] + s[4 + i] + s[8 + i] + s[12 + i]);
    let sum = (four[0] + four[1]) + (four[2] + four[3]);
    let (fours, rest) = rest.as_chunks::<4>();
    let sum = fours.as_flattened().iter().fold(sum, |s, v| s + v * v);
    rest.iter().fold(sum, |s, v| v.mul_add(*v, s))
}

/// A symmetric 4 x 4 matrix taken apart into turns and stretches (Jacobi's way), to solve with.
struct Solver {
    /// its columns turned square to each other, each of length 1; the turns; the lengths
    u: [V4; 4],
    v: [V4; 4],
    w: V4,
}

impl Solver {
    fn of(m: [V4; 4]) -> Solver {
        let dot = |a: &V4, b: &V4| (0..4).fold(0.0, |s, k| s + a[k] * b[k]);
        let turn = |a: V4, b: V4, c: f64, s: f64| -> (V4, V4) {
            (std::array::from_fn(|k| c * a[k] + s * b[k]), std::array::from_fn(|k| -s * a[k] + c * b[k]))
        };
        let mut u = m;
        let mut v: [V4; 4] = std::array::from_fn(|i| std::array::from_fn(|k| f64::from(i == k)));
        let mut w = u.map(|a| dot(&a, &a));
        for _ in 0..30 {
            let mut turned = false;
            for i in 0..3 {
                for j in i + 1..4 {
                    let (a, b, p) = (w[i], w[j], dot(&u[i], &u[j]));
                    if p.abs() <= 10.0 * f64::EPSILON * (a * b).sqrt() {
                        continue;
                    }
                    let (p, beta) = (2.0 * p, a - b);
                    let gamma = hypot(p, beta);
                    let (c, s);
                    if beta < 0.0 {
                        s = ((gamma - beta) * 0.5 / gamma).sqrt();
                        c = p / (gamma * s * 2.0);
                    } else {
                        c = ((gamma + beta) / (gamma * 2.0)).sqrt();
                        s = p / (gamma * c * 2.0);
                    }
                    (u[i], u[j]) = turn(u[i], u[j], c, s);
                    (v[i], v[j]) = turn(v[i], v[j], c, s);
                    (w[i], w[j]) = (dot(&u[i], &u[i]), dot(&u[j], &u[j]));
                    turned = true;
                }
            }
            if !turned {
                break;
            }
        }
        w = u.map(|a| dot(&a, &a).sqrt());
        for i in 0..3 {
            let most = (i + 1..4).fold(i, |j, k| if w[j] < w[k] { k } else { j });
            w.swap(i, most);
            u.swap(i, most);
            v.swap(i, most);
        }
        for (u, w) in u.iter_mut().zip(w) {
            let s = 1.0 / w;
            u.iter_mut().for_each(|x| *x *= s);
        }
        Solver { u, v, w }
    }

    fn solve(&self, b: V4) -> V4 {
        let least = self.w.iter().fold(0.0, |s, w| s + w) * (2.0 * f64::EPSILON);
        let mut x = [0.0; 4];
        for ((u, v), w) in self.u.iter().zip(&self.v).zip(self.w).filter(|(_, w)| *w > least) {
            let s = (0..4).fold(0.0, |s, k| s + u[k] * b[k]) * (1.0 / w);
            (0..4).for_each(|k| x[k] += s * v[k]);
        }
        x
    }
}

fn hypot(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    let (long, short) = if a > b { (a, b) } else { (b, a) };
    if long > 0.0 { long * (1.0 + (short / long) * (short / long)).sqrt() } else { 0.0 }
}
