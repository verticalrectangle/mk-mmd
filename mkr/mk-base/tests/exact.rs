//! `exact` against Blender's own numpy (1.24, its OpenBLAS), bit for bit, on recorded cases.

use mk_base::exact;
use mk_base::npz::{Array, Data, read_npz};
use std::collections::BTreeMap;
use std::path::Path;

struct Cases(BTreeMap<String, Array>);

impl Cases {
    /// The (.., R, C) array `name` as its matrices.
    fn mats<const R: usize, const C: usize>(&self, name: &str) -> Vec<[[f64; C]; R]> {
        self.0[name].rows::<C>().unwrap().chunks_exact(R).map(|c| c.try_into().unwrap()).collect()
    }

    fn rows<const C: usize>(&self, name: &str) -> Vec<[f64; C]> {
        self.0[name].rows().unwrap()
    }

    fn is(&self, name: &str, got: &[f64]) {
        let want = self.0[name].f64().unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(bad, 0, "{name}: of {}", want.len());
    }

    fn is32(&self, name: &str, got: &[f32]) {
        assert!(matches!(self.0[name].data, Data::F32(_)), "{name} is not float32");
        self.is(name, &got.iter().map(|&x| x.into()).collect::<Vec<_>>());
    }
}

fn narrow<const R: usize, const C: usize>(m: &[[f64; C]; R]) -> [[f32; C]; R] {
    m.map(|r| r.map(|x| x as f32))
}

#[test]
fn products_norms_and_inverses_are_blender_s_numpy_to_the_bit() {
    let z = Cases(read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/exact_blender_numpy.npz")).unwrap());
    let (a, b) = (z.mats::<4, 4>("A4"), z.mats::<4, 4>("B4"));
    let (r, v) = (z.mats::<3, 3>("R"), z.rows::<3>("v"));
    let mm44: Vec<_> = a.iter().zip(&b).map(|(a, b)| exact::mm(a, b)).collect();
    z.is("mm44", mm44.as_flattened().as_flattened());
    let each = |f: &dyn Fn(&[[f64; 3]; 3], &[f64; 3]) -> [f64; 3]| -> Vec<[f64; 3]> { r.iter().zip(&v).map(|(r, v)| f(r, v)).collect() };
    z.is("mv", each(&|r, v| exact::mv(r, v)).as_flattened());
    z.is("mvT", each(&|r, v| exact::mv(&exact::transpose(r), v)).as_flattened());
    z.is("vm", each(&|r, v| exact::vm(v, r)).as_flattened());
    z.is("dot", &r.iter().zip(&v).map(|(r, v)| exact::dot(v, &r[0])).collect::<Vec<_>>());
    z.is("norm1", &v.iter().map(exact::norm).collect::<Vec<_>>());
    z.is("norm0", r.iter().map(|r| exact::transpose(r).map(|c| exact::norm(&c))).collect::<Vec<_>>().as_flattened());
    let p = z.rows::<3>("P");
    let many = |t: bool| -> Vec<[f64; 3]> {
        r[..20].iter().flat_map(|r| exact::rows_mm(&p, &if t { exact::transpose(r) } else { *r })).collect()
    };
    z.is("PR", many(false).as_flattened());
    z.is("PRT", many(true).as_flattened());

    let f4: Vec<[[f32; 4]; 4]> = z.mats::<4, 4>("F4").iter().map(narrow).collect();
    let mm44f: Vec<_> = f4.iter().zip(f4.iter().rev()).map(|(a, b)| exact::mm(a, b)).collect();
    z.is32("mm44f", mm44f.as_flattened().as_flattened());
    let f3 = z.rows::<3>("F3");
    let mv4f: Vec<_> = f4
        .iter()
        .zip(&f3)
        .map(|(m, v)| exact::mv::<f32, 3, 3>(&std::array::from_fn(|i| std::array::from_fn(|j| m[i][j])), &v.map(|x| x as f32)))
        .collect();
    z.is32("mv4f", mv4f.as_flattened());

    z.is("inv", z.mats::<4, 4>("I").iter().map(|m| exact::inv4(m).unwrap()).collect::<Vec<_>>().as_flattened().as_flattened());
    z.is("inv3", z.mats::<3, 3>("I3").iter().map(|m| exact::inv3(m).unwrap()).collect::<Vec<_>>().as_flattened().as_flattened());
    assert!(exact::inv4(&[[0.0; 4]; 4]).is_err());
}
