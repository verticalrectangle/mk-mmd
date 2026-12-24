//! The processor's engine joins steps that a graph keeps apart; what comes out is what each step says by itself.

use mk_tools::nn::cpu::Cpu;
use mk_tools::nn::weights::Weight;
use mk_tools::nn::{Engine, Fun, Graph, Slide};

/// Values that look random, -1 to 1.
fn some(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

#[test]
fn convolutions_with_a_bias_and_a_bend_are_what_their_sums_say() {
    let (h, w) = (11, 13);
    for (c, out, groups, stride) in [(5, 19, 1, 1), (3, 24, 1, 2), (40, 40, 40, 1), (9, 9, 9, 2)] {
        let part = c / groups;
        let (x, k, b, slope) = (some(h * w * c, 1), some(out * 9 * part, 2), some(out, 3), some(out, 4));
        let mut g = Graph::default();
        let v = g.input(&[1, h, w, c]);
        let weights = g.constant(Weight::own(vec![out, 3, 3, part], k.clone()));
        let bias = g.constant(Weight::own(vec![out], b.clone()));
        let how = Slide { stride: [stride; 2], pad: [(1, 1); 2], ..Slide::default() };
        let y = g.conv(&v, &weights, Some(&bias), how, groups);
        let bend = g.constant(Weight::own(vec![1, 1, out], slope.clone()));
        let y = g.map(Fun::Prelu, &[&y, &bend]);
        g.output(&y);
        for parallel in [false, true] {
            let mut e = Cpu::new(parallel);
            let id = e.load(g.clone()).expect("a graph");
            let got = e.run(id, 0, &[&x]).expect("a result").remove(0);
            let (nh, nw) = (h.div_ceil(stride), w.div_ceil(stride));
            assert_eq!(got.len(), nh * nw * out);
            for (i, got) in got.iter().enumerate() {
                let (r, q, o) = (i / out / nw * stride, i / out % nw * stride, i % out);
                let mut sum = b[o];
                for (dy, dx) in (0..9).map(|k| (k / 3, k % 3)).filter(|(dy, dx)| (1..=h).contains(&(r + dy)) && (1..=w).contains(&(q + dx))) {
                    for p in 0..part {
                        let from = if groups == 1 { p } else { o };
                        sum += x[((r + dy - 1) * w + q + dx - 1) * c + from] * k[((o * 3 + dy) * 3 + dx) * part + p];
                    }
                }
                let want = if sum < 0.0 { sum * slope[o] } else { sum };
                assert!((got - want).abs() < 1e-4, "{c} to {out} in {groups}, step {stride}, value {i}: {got} for {want}");
            }
        }
    }
}

#[test]
fn a_picture_cut_into_squares_is_no_convolution() {
    let (h, w, c, m) = (8, 8, 6, 5);
    let (x, k) = (some(h * w * c, 1), some(c * m, 2));
    for side in [2, 4] {
        let mut g = Graph::default();
        let v = g.input(&[1, h, w, c]);
        // [1, down, across, side, side, c], as an attention over squares lays its picture out.
        let squares = v.split(1, side).split(3, side).permute(&[0, 1, 3, 2, 4, 5]);
        let rows = g.reshape(&squares, &[h * w, c]);
        let weights = g.constant(Weight::own(vec![c, m], k.clone()));
        let y = g.matmul(&rows, &weights);
        g.output(&y);
        let mut e = Cpu::new(false);
        let id = e.load(g).expect("a program");
        let got = e.run(id, 0, &[&x]).expect("a result").remove(0);
        for (i, got) in got.iter().enumerate() {
            let (row, o) = (i / m, i % m);
            let (square, at) = (row / (side * side), row % (side * side));
            let (r, q) = (square / (w / side) * side + at / side, square % (w / side) * side + at % side);
            let want: f32 = (0..c).map(|p| x[(r * w + q) * c + p] * k[p * m + o]).sum();
            assert!((got - want).abs() < 1e-5, "squares of {side}, value {i}: {got} for {want}");
        }
    }
}
