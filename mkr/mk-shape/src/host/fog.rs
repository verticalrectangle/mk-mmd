//! The condensation on the café's window pane.

use std::f64::consts::{PI, TAU};

use mk_base::rng::Rng;
use rayon::prelude::*;

const SIZE: [usize; 2] = [2048, 1732];

/// Gauss's filter down the columns of `f` (`n` rows of numbers), `by` rows wide and round the edges; the answer lies on its
/// side, a column a row. Few of the waves a column is made of outlive a wide filter: only those are taken.
fn soften(f: &[f64], n: usize, by: f64) -> Vec<f64> {
    const TOGETHER: usize = 64;
    let width = f.len() / n;
    let wave: Vec<[f64; 2]> = (0..n).map(|i| (TAU * i as f64 / n as f64).sin_cos().into()).collect();
    let kept: Vec<f64> = (0..n.div_ceil(2)).map(|k| (-2.0 * (PI * by * k as f64 / n as f64).powi(2)).exp()).take_while(|g| *g > 1e-17).collect();
    let mut out = vec![0.0; f.len()];
    out.par_chunks_mut(TOGETHER * n).enumerate().for_each(|(b, out)| {
        let (from, m) = (b * TOGETHER, out.len() / n);
        let mut made = vec![0.0; n * m];
        let (mut sin, mut cos) = (vec![0.0; m], vec![0.0; m]);
        for (k, g) in kept.iter().enumerate() {
            (sin.fill(0.0), cos.fill(0.0));
            for i in 0..n {
                let [s, c] = wave[k * i % n];
                let row = &f[i * width + from..][..m];
                for ((x, s_), c_) in row.iter().zip(&mut sin).zip(&mut cos) {
                    *s_ += x * s;
                    *c_ += x * c;
                }
            }
            let g = g * if k == 0 { 1.0 } else { 2.0 } / n as f64;
            for (i, row) in made.chunks_exact_mut(m).enumerate() {
                let [s, c] = wave[k * i % n].map(|x| x * g);
                for ((x, s_), c_) in row.iter_mut().zip(&sin).zip(&cos) {
                    *x += s_ * s + c_ * c;
                }
            }
        }
        for (i, row) in made.chunks_exact(m).enumerate() {
            row.iter().enumerate().for_each(|(j, x)| out[j * n + i] = *x);
        }
    });
    out
}

fn spread(f: &[f64]) -> (f64, f64) {
    let n = f.len() as f64;
    let mean = f.iter().sum::<f64>() / n;
    (mean, (f.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt())
}

/// The pane's size in points and its rows from the top, numbers 0 to 1, each as frequent as any other: a threshold at `1 - L`
/// covers a share `L` of the glass. Feathered round patches (taller than wide: condensation drips) over a finer bead
/// grain; the bottom of the glass fogs first.
pub(super) fn picture() -> ([usize; 2], Vec<f32>) {
    let [w, h] = SIZE;
    let mut rng = Rng::new(7);
    let mut field = vec![0.0; w * h];
    // patches of 10 to 16 cm, of 3 to 6 cm, a grain of 1 cm: how strong, how wide across and down
    for (share, across, down) in [(1.0, 85.0, 140.0), (0.42, 26.0, 52.0), (0.14, 7.0, 9.0)] {
        let blobs = soften(&soften(&rng.standard_normals(w * h), h, down), w, across);
        let (mean, sd) = spread(&blobs);
        field.iter_mut().zip(&blobs).for_each(|(f, b)| *f += share * ((b - mean) / sd));
    }
    let lift = 0.9 * spread(&field).1 * 0.5;
    for (i, row) in field.chunks_exact_mut(w).enumerate() {
        let more = lift * ((i as f64 + 0.5) / h as f64).powf(1.3);
        row.iter_mut().for_each(|f| *f += more);
    }
    let mut order: Vec<u32> = (0..field.len() as u32).collect();
    order.par_sort_unstable_by(|a, b| field[*a as usize].total_cmp(&field[*b as usize]).then(a.cmp(b)));
    let last = (order.len() - 1) as f64;
    let mut out = vec![0.0; order.len()];
    for (rank, i) in order.into_iter().enumerate() {
        out[i as usize] = ((rank as f64 / last * 65535.0).round_ties_even() / 65535.0) as f32;
    }
    (SIZE, out)
}
