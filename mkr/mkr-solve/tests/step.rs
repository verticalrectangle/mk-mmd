//! A one-bone strand held horizontal from an anchor far from the world's origin, stepped twice on the GPU, against the
//! step worked out by hand: gravity's drop, the pull back toward the rest shape (alpha), the length made exact, the
//! velocity the move leaves. Needs the GPU: `mk gpu run -- cargo test --release -p mkr-solve -- --ignored`.

use mkr_solve::{Gpu, Plan, run};

const DT: f64 = 1.0 / 30.0;
const L: f64 = 0.1;
const ALPHA: f64 = 0.5;
const ANCHOR: [f64; 3] = [400.0, -200.0, 1.0];

fn plan() -> Plan {
    let f = 3;
    let gz = -9.81 * DT * DT;
    let x0 = [ANCHOR[0] + L, ANCHOR[1], ANCHOR[2]];
    let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    Plan {
        nb: 1,
        nc: 1,
        nk: 0,
        f,
        nsrc: 1,
        substeps: 1,
        settle: 0,
        osrc: 0,
        dt: DT,
        ftl: 1.0,
        sweeps: 4,
        samples: [1.0 / 3.0, 2.0 / 3.0, 1.0],
        tpush: 0.07,
        cut: 0.32,
        nwords: 1,
        // d0, L, alpha, rr, wgain, stick, sdec, decay, heavy, bcos
        bone_f: vec![1.0, 0.0, 0.0, L, ALPHA, 0.01, 0.0, 1.0, 1.0, 1.0, 1.0, -2.0],
        bone_i: vec![0, 0],
        en: vec![0],
        chain_i: vec![0, 1, 0],
        chain_f: [vec![0.0, 0.0, 0.0, 0.0], eye.to_vec()].concat(),
        src_pos: (0..f).flat_map(|_| ANCHOR).collect(),
        src_quat: (0..f).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect(),
        x0: x0.to_vec(),
        tgt0: x0.to_vec(),
        tgtp0: x0.to_vec(),
        d0: eye.to_vec(),
        h0p: ANCHOR.to_vec(),
        dap: eye.to_vec(),
        air: vec![0.0; 10 * f],
        gz: vec![gz; f],
        ..Default::default()
    }
}

/// The step by hand, relative to the anchor: drop by gravity, pull alpha of the way back to the rest target, put the
/// particle at the segment's length along the line to the anchor.
fn by_hand(x: [f64; 3], v: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let gz = -9.81 * DT * DT;
    let mut p = [x[0] + v[0] * DT, x[1] + v[1] * DT, (x[2] + v[2] * DT) + gz];
    let tgt = [L, 0.0, 0.0];
    for i in 0..3 {
        p[i] += ALPHA * (tgt[i] - p[i]);
    }
    let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let x1 = [p[0] * L / n, p[1] * L / n, p[2] * L / n];
    (x1, [(x1[0] - x[0]) / DT, (x1[1] - x[1]) / DT, (x1[2] - x[2]) / DT])
}

#[test]
#[ignore = "needs the GPU: mk gpu run -- cargo test --release -p mkr-solve -- --ignored"]
fn a_horizontal_bone_drops_and_is_pulled_back_as_worked_out_by_hand() {
    let gpu = Gpu::new().expect("GPU");
    let pl = plan();
    let (solved, _) = run(&gpu, &[pl.clone()], &mut |_| {}).expect("run");
    let s = &solved[0];
    assert_eq!(s.org, vec![0, 0, 1], "records keep the origin frame they were written in");
    let (x1, v1) = by_hand([L, 0.0, 0.0], [0.0; 3]);
    let (x2, _) = by_hand(x1, v1);
    for (slot, want) in [(0, [L, 0.0, 0.0]), (1, x1), (2, x2)] {
        let r = s.rec[2 * slot];
        for i in 0..3 {
            assert!((r[i] as f64 - want[i]).abs() < 2e-6, "record {slot}: {:?} against {want:?}", r);
        }
        assert!(r[3] <= -1e38, "no shape near: no depth");
        assert_eq!(s.who[slot], u32::MAX);
        // the bone's frame: the least turn from +x to its direction, about +y
        let th = (-want[2]).atan2(want[0]);
        let q = s.rec[2 * slot + 1];
        let qw = [(th / 2.0).cos(), 0.0, (th / 2.0).sin(), 0.0];
        for i in 0..4 {
            assert!((q[i] as f64 - qw[i]).abs() < 1e-6, "record {slot}: quaternion {q:?} against {qw:?}");
        }
    }
    assert!(x1[2] < -1e-3 && (x2[2] - x1[2]).abs() > 1e-4, "it fell, and kept moving");
}

#[test]
fn the_program_settles_records_frame_zero_then_every_frame() {
    let mut pl = plan();
    pl.settle = 5;
    pl.substeps = 2;
    pl.air = vec![0.0; 10 * ((pl.f - 1) * 2 + 1)];
    pl.gz = vec![0.0; (pl.f - 1) * 2 + 1];
    let rows = pl.rows();
    assert_eq!(rows.len(), 5 + 1 + 2 * 2);
    assert!(rows[..5].iter().all(|r| r[3] == 3 && r[2] == 4), "settle steps on the settle's air row");
    assert_eq!(rows[5][3], 8 | 4, "start and record frame 0");
    assert_eq!(rows[7], [0, 1.0f32.to_bits(), 1, 1 | 4 | (1 << 8)]);
    assert_eq!(rows[9], [1, 1.0f32.to_bits(), 3, 1 | 4 | (2 << 8)]);
    pl.loop_k = Some(1);
    let rows = pl.rows();
    assert_eq!(rows[10][3], 4 | ((3 + 1) << 8), "the loop's second run records its frame first");
    assert_eq!(rows[12][3], 1 | 4 | ((3 + 2) << 8));
    assert_eq!(pl.slots(), 6);
}
