//! `np` and `npz` against numpy: inputs and numpy's own results in `data/np.npz`, compared bit for bit but for the
//! convolution (numpy's BLAS adds in lanes: within 1e-13).

use std::collections::BTreeMap;

use mk_base::np::{self, Mode};
use mk_base::npz::{self, Array, Data};

fn cases() -> BTreeMap<String, Array> {
    npz::parse_npz(include_bytes!("data/np.npz")).unwrap()
}

#[track_caller]
fn same(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{name}[{i}]: {g:e} is not numpy's {w:e}");
    }
}

#[test]
fn results_are_numpys() {
    let c = cases();
    let f = |k: &str| c[k].f64().unwrap();
    for i in 0..9 {
        let v = f(&format!("sum{i}.in"));
        let mut got = vec![np::sum(&v), np::mean(&v), np::std(&v), np::median(&v)];
        got.extend([0.0, 12.5, 50.0, 93.0, 100.0].map(|q| np::percentile(&v, q)));
        same(&format!("sum{i}"), &got, &f(&format!("sum{i}.out")));
        let Data::F32(v) = &c[&format!("sumf{i}.in")].data else { panic!("not f32") };
        same(&format!("sumf{i}"), &[np::sum_f32(v) as f64], &f(&format!("sumf{i}.out")));
    }
    same("rows", &np::mean_rows(&c["rows.in"].rows::<3>().unwrap()), &f("rows.out"));
    let lin = c["lin.in"].rows::<3>().unwrap();
    let mut got: Vec<f64> = lin.iter().flat_map(|a| np::linspace(a[0], a[1], a[2] as usize)).collect();
    got.extend(lin.iter().flat_map(|a| np::linspace_open(a[0], a[1], a[2] as usize)));
    same("linspace", &got, &f("lin.out"));
    let got: Vec<f64> = c["ar.in"].rows::<3>().unwrap().iter().flat_map(|a| np::arange(a[0], a[1], a[2])).collect();
    same("arange", &got, &f("ar.out"));
    same("interp", &np::interp(&f("interp.in0"), &f("interp.in1"), &f("interp.in2")), &f("interp.out"));
    let got: Vec<f64> = f("round.in")
        .into_iter()
        .flat_map(|x| [np::rint(x), np::round(x, 2), np::round(x, -1), np::py_round(x, 2), np::py_round(x, 3), np::py_mod(x, 7.0), np::py_mod(x, -0.3)])
        .collect();
    same("round", &got, &f("round.out"));
    let (v, first, inverse) = np::unique_of(&c["unique.in"].i64().unwrap());
    let got: Vec<i64> = v.into_iter().chain(first.into_iter().map(|i| i as i64)).chain(inverse.into_iter().map(|i| i as i64)).collect();
    assert_eq!(got, c["unique.out"].i64().unwrap());
    let (g, x) = (f("grad.in0"), f("grad.in1"));
    let turns: Vec<f64> = g.iter().map(|v| v * 9.0).collect();
    let (a, b, u) = (np::gradient(&g, 0.3), np::gradient_at(&g, &x), np::unwrap(&turns));
    let got: Vec<f64> = (0..g.len()).flat_map(|i| [a[i], b[i], u[i]]).collect();
    same("gradient, unwrap", &got, &f("grad.out"));
    same("trapezoid", &[np::trapezoid(&g, &x)], &f("trap.out"));
    let (a, k) = (f("conv.in0"), f("conv.in1"));
    let got = [np::convolve(&a, &k, Mode::Full), np::convolve(&a, &k, Mode::Same), np::convolve(&a, &k, Mode::Valid), np::convolve(&k, &a, Mode::Same)].concat();
    let want = f("conv.out");
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-13));
}

#[test]
fn files_keep_every_kind() {
    let c = cases();
    assert_eq!(c["kinds.fortran"].shape, [2, 3, 4]);
    assert_eq!(c["kinds.fortran"].i64().unwrap(), (0..24).collect::<Vec<i64>>());
    assert_eq!(c["kinds.text"].data, Data::Text(vec!["a".into(), "手首".into(), "".into()]));
    for k in ["f4", "i1", "u1", "u2", "i4", "u4", "u8", "i8"] {
        assert_eq!(c[&format!("kinds.{k}")].f64().unwrap(), [0.0, 1.0, 2.0, 3.0, 4.0], "{k}");
    }
    for pack in [false, true] {
        let path = std::env::temp_dir().join(format!("mk_base_np_{}_{pack}.npz", std::process::id()));
        npz::write_npz(&path, c.iter().map(|(k, a)| (k.as_str(), a)), pack).unwrap();
        let back = npz::read_npz(&path);
        std::fs::remove_file(&path).unwrap();
        let back = back.unwrap();
        assert_eq!(back.len(), c.len());
        for (k, a) in &c {
            assert_eq!(npz::npy_bytes(a), npz::npy_bytes(&back[k]), "{k}");
        }
    }
}
