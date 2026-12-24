//! A made-up motion for a mosh: which way each block of the frame is carried at every step.

use mk_base::np;
use mk_base::rng::Rng;
use serde::Deserialize;

use super::run::Cover;

/// Blocks across a patch of a made-up motion's stuck blocks.
const PATCH: usize = 6;
/// A masked mosh's blocks take nothing from pixels its mask gives less than this.
const SOLID: f32 = 0.98;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Way {
    Drift { angle: f64 },
    Zoom { center: [f64; 2] },
    Swirl { center: [f64; 2] },
    Noise { size: f64 },
}

#[derive(Debug, Clone, Deserialize)]
pub struct Flow {
    #[serde(flatten)]
    pub way: Way,
    /// px at 1080 a step.
    pub amount: f64,
    pub steps: u32,
    pub jitter: f64,
    pub stuck: f64,
    pub seed: i64,
    pub add: bool,
}

/// How far each block moves a step (whole px), and the block of each of the frame's columns and rows.
#[derive(Debug, Clone)]
pub struct Moves {
    pub gw: u32,
    pub gh: u32,
    pub cols: Vec<u32>,
    pub rows: Vec<u32>,
    pub moves: Vec<[i32; 2]>,
}

/// `src` (`w` x `h`, `C` numbers a place) enlarged to `gw` x `gh` as OpenCV's cubic resize does it, to its last bit or two.
pub fn cubic<const C: usize>(src: &[[f32; C]], [w, h]: [usize; 2], [gw, gh]: [usize; 2]) -> Vec<[f32; C]> {
    let taps = |n: usize, g: usize| -> Vec<([usize; 4], [f64; 4])> {
        let scale = n as f64 / g as f64;
        (0..g)
            .map(|d| {
                let at = (d as f64 + 0.5) * scale - 0.5;
                let i = at.floor();
                let x = at - i;
                const A: f64 = -0.75;
                let near = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
                let a = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
                let (b, c) = (near(x), near(1.0 - x));
                (std::array::from_fn(|k| (i as i64 - 1 + k as i64).clamp(0, n as i64 - 1) as usize), [a, b, c, 1.0 - a - b - c])
            })
            .collect()
    };
    let (tx, ty) = (taps(w, gw), taps(h, gh));
    let mut rows = Vec::with_capacity(h * gw);
    for r in src.chunks_exact(w) {
        rows.extend(tx.iter().map(|(at, k)| -> [f64; C] { std::array::from_fn(|c| (0..4).map(|i| f64::from(r[at[i]][c]) * k[i]).sum()) }));
    }
    let mut out = Vec::with_capacity(gw * gh);
    for (at, k) in &ty {
        out.extend((0..gw).map(|x| -> [f32; C] { std::array::from_fn(|c| (0..4).map(|i| rows[at[i] * gw + x][c] * k[i]).sum::<f64>() as f32) }));
    }
    out
}

impl Flow {
    pub fn moves(&self, size: [u32; 2], block: f64, px: f64, index: i64) -> Moves {
        let [w, h] = size.map(f64::from);
        let b = block.max(1.0);
        let of = |n: u32| (0..n).map(|x| (f64::from(x) / b) as u32).collect::<Vec<_>>();
        let (cols, rows) = (of(size[0]), of(size[1]));
        let (gw, gh) = (cols[cols.len() - 1] as usize + 1, rows[rows.len() - 1] as usize + 1);
        let n = gw * gh;
        let amount = self.amount * px;
        let at = |i: usize| [((i % gw) as f64 + 0.5) * b - 0.5, ((i / gw) as f64 + 0.5) * b - 0.5];
        // from the centre, as far as the frame's farthest corner is `amount` away
        let about = |c: [f64; 2], i: usize| {
            let c = [c[0] * w - 0.5, c[1] * h - 0.5];
            let far = |a: f64, n: f64| (-0.5 - a).abs().max((n - 0.5 - a).abs());
            let k = amount / far(c[0], w).hypot(far(c[1], h));
            let p = at(i);
            [(p[0] - c[0]) * k, (p[1] - c[1]) * k]
        };
        let mut v: Vec<[f64; 2]> = match &self.way {
            Way::Drift { angle } => {
                let a = angle.to_radians();
                vec![[amount * a.cos(), -amount * a.sin()]; n]
            }
            Way::Zoom { center } => (0..n).map(|i| about(*center, i)).collect(),
            Way::Swirl { center } => (0..n).map(|i| about(*center, i)).map(|[x, y]| [y, -x]).collect(),
            Way::Noise { size } => {
                let cell = size * h;
                let (lw, lh) = ((w / cell).ceil() as usize + 2, (h / cell).ceil() as usize + 2);
                let r = Rng::new([self.seed, index, 0]).standard_normals(lw * lh * 2);
                let lattice: Vec<[f32; 2]> = r.as_chunks::<2>().0.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
                let v: Vec<[f64; 2]> = cubic(&lattice, [lw, lh], [gw, gh]).into_iter().map(|p| p.map(f64::from)).collect();
                let most = v.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max).max(1e-9);
                v.into_iter().map(|p| p.map(|x| x * (amount / most))).collect()
            }
        };
        let mut rng = Rng::new([self.seed, index, 1]);
        let (r, t) = (rng.randoms(n), rng.randoms(n));
        for ((v, r), t) in v.iter_mut().zip(r).zip(t) {
            let (r, t) = (r.sqrt() * (self.jitter * amount.abs()), t * (2.0 * std::f64::consts::PI));
            v[0] += r * t.cos();
            v[1] += r * t.sin();
        }
        let stuck = np::rint(self.stuck * gw as f64 * gh as f64) as usize;
        if stuck > 0 {
            let (pw, ph) = (gw.div_ceil(PATCH) + 1, gh.div_ceil(PATCH) + 1);
            let r = Rng::new([self.seed, index, 2]).standard_normals(pw * ph);
            let patches: Vec<[f32; 1]> = r.into_iter().map(|v| [v as f32]).collect();
            let s = cubic(&patches, [pw, ph], [gw, gh]);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| s[*a][0].total_cmp(&s[*b][0]));
            for i in &order[..stuck.min(n)] {
                v[*i] = [0.0; 2];
            }
        }
        let moves = v.into_iter().map(|p| p.map(|x| np::rint(x) as i32)).collect();
        Moves { gw: gw as u32, gh: gh as u32, cols, rows, moves }
    }
}

impl Moves {
    /// The blocks whose source holds anything outside the mask (`inside`: the figure, else what is round it) kept still, so
    /// neither's colours smear into the other.
    pub fn stay(&mut self, c: &Cover, inside: bool) {
        let [w, h] = c.size.map(|n| n as usize);
        let mut s = vec![0u32; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut run = 0;
            for x in 0..w {
                let v = f32::from(c.px[y * w + x]) / 255.0;
                run += u32::from((if inside { v } else { 1.0 - v }) < SOLID);
                s[(y + 1) * (w + 1) + x + 1] = s[y * (w + 1) + x + 1] + run;
            }
        }
        let span = |of: &[u32], i: u32, d: i32, n: usize| {
            let (a, b) = (of.partition_point(|v| *v < i) as i64, of.partition_point(|v| *v <= i) as i64);
            let last = n as i64 - 1;
            ((a - i64::from(d)).clamp(0, last) as usize, (b - i64::from(d) - 1).clamp(0, last) as usize + 1)
        };
        for (i, m) in self.moves.iter_mut().enumerate() {
            let (gx, gy) = (i as u32 % self.gw, i as u32 / self.gw);
            let ((x0, x1), (y0, y1)) = (span(&self.cols, gx, m[0], w), span(&self.rows, gy, m[1], h));
            let at = |x: usize, y: usize| i64::from(s[y * (w + 1) + x]);
            if at(x1, y1) - at(x1, y0) - at(x0, y1) + at(x0, y0) > 0 {
                *m = [0; 2];
            }
        }
    }

    pub fn floats(&self) -> Vec<f32> {
        self.moves.iter().flat_map(|m| m.map(|v| v as f32)).collect()
    }
}
