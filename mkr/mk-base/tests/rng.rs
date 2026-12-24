//! The random streams against numpy's and Python's own draws (`data/rng.txt.gz`: `stream|seed|call|values`, the calls of
//! one seed made one after another on one generator, so a call that draws a word too many fails the next).

use std::io::Read;

use mk_base::rng::{Legacy, PyRandom, Rng};

const P: [f64; 5] = [0.1, 0.0, 0.45, 0.05, 0.4];

fn ints(v: impl IntoIterator<Item = i64>) -> String {
    v.into_iter().flat_map(|x| x.to_le_bytes()).map(|b| format!("{b:02x}")).collect()
}

fn idx(v: Vec<usize>) -> String {
    ints(v.into_iter().map(|x| x as i64))
}

fn reals(v: impl IntoIterator<Item = f64>) -> String {
    v.into_iter().flat_map(|x| x.to_le_bytes()).map(|b| format!("{b:02x}")).collect()
}

enum Gen {
    New(Rng),
    Old(Legacy),
    Py(PyRandom),
}

fn call(g: &mut Gen, name: &str) -> String {
    let mut w = name.split(' ');
    let f = w.next().unwrap();
    let a: Vec<f64> = w.map(|x| x.parse().unwrap()).collect();
    let n = |i: usize| a[i] as usize;
    let z = |i: usize| a[i] as i64;
    match g {
        Gen::New(g) => match f {
            "random" => reals([g.random()]),
            "randoms" => reals(g.randoms(n(0))),
            "randoms_f32" => reals(g.randoms_f32(n(0)).into_iter().map(f64::from)),
            "uniform" => reals([g.uniform(a[0], a[1])]),
            "normals" => reals(g.normals(a[0], a[1], n(2))),
            "standard_normal" => reals([g.standard_normal()]),
            "exponentials" => reals((0..n(0)).map(|_| g.standard_exponential())),
            "power" => reals([g.power(a[0])]),
            "lognormal" => reals([g.lognormal(a[0], a[1])]),
            "poisson" => ints([g.poisson(a[0])]),
            "integers" => ints([g.integers(z(0), z(1))]),
            "integers_n" => ints(g.integers_n(z(0), z(1), n(2))),
            "index" => idx(vec![g.index(n(0))]),
            "indices" => idx(g.indices(n(0), n(1))),
            "indices_p" => idx(g.indices_p(&P, n(0))),
            "sample" => idx(g.sample(n(0), n(1))),
            "sample_p" => idx(g.sample_p(&P, n(0))),
            "permutation" => idx(g.permutation(n(0))),
            _ => panic!("no such call: {f}"),
        },
        Gen::Old(g) => match f {
            "random" => reals([g.random()]),
            "randoms" => reals(g.randoms(n(0))),
            "uniform" => reals([g.uniform(a[0], a[1])]),
            "normals" => reals(g.normals(a[0], a[1], n(2))),
            "standard_normal" => reals([g.standard_normal()]),
            "randint" => ints([g.randint(z(0), z(1))]),
            "permutation" => idx(g.permutation(n(0))),
            _ => panic!("no such call: {f}"),
        },
        Gen::Py(g) => match f {
            "random" => reals([g.random()]),
            "uniform" => reals([g.uniform(a[0], a[1])]),
            "randint" => ints([g.randint(z(0), z(1))]),
            "randrange" => idx(vec![g.randrange(n(0))]),
            "weighted" => idx(vec![g.weighted(&P)]),
            "shuffle" => {
                let mut v: Vec<usize> = (0..n(0)).collect();
                g.shuffle(&mut v);
                idx(v)
            }
            "sample" => idx(g.sample(n(0), n(1))),
            "gauss" => reals([g.gauss(a[0], a[1])]),
            _ => panic!("no such call: {f}"),
        },
    }
}

#[test]
fn draws_are_numpys_and_pythons() {
    let mut text = String::new();
    flate2::read::GzDecoder::new(&include_bytes!("data/rng.txt.gz")[..]).read_to_string(&mut text).unwrap();
    let mut on: Option<(String, Gen)> = None;
    let mut wrong = Vec::new();
    for line in text.lines() {
        let p: Vec<&str> = line.split('|').collect();
        let (kind, seed, name, want) = (p[0], p[1], p[2], p[3]);
        let id = format!("{kind}|{seed}");
        if on.as_ref().is_none_or(|(k, _)| *k != id) {
            let g = match kind {
                "rng" => Gen::New(Rng::new(seed.parse::<u64>().unwrap())),
                "rngs" => {
                    let s: Vec<u64> = seed.split(' ').map(|x| x.parse().unwrap()).collect();
                    Gen::New(Rng::new(&s[..]))
                }
                "legacy" => Gen::Old(Legacy::new(seed.parse().unwrap())),
                "py" => Gen::Py(PyRandom::new(seed.parse().unwrap())),
                _ => Gen::Py(PyRandom::from_text(seed)),
            };
            on = Some((id.clone(), g));
        }
        if call(&mut on.as_mut().unwrap().1, name) != want {
            wrong.push(format!("{id}: {name}"));
        }
    }
    assert!(wrong.is_empty(), "{} calls differ, first: {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
}

/// `r = default_rng([3, 5]); r.standard_normal(300_001, dtype=np.float32)`, then `r.random()`.
#[test]
fn normals_of_32_bits_are_numpys() {
    let mut r = Rng::new([3i64, 5]);
    let bits = r.standard_normals_f32(300_001).iter().fold(0u32, |h, x| h.rotate_left(5) ^ x.to_bits());
    assert_eq!((bits, r.random().to_bits()), (2256980558, 4600319022414105840));
}

/// `r = default_rng([3, 5])`, 200 000 of `r.poisson(10 + i % 90)`, then `r.random()`.
#[test]
fn counts_of_ten_and_more_are_numpys() {
    let mut r = Rng::new([3i64, 5]);
    let all = (0..200_000).fold(0u32, |h, i| h.wrapping_mul(31).wrapping_add(r.poisson(f64::from(10 + i % 90)) as u32));
    assert_eq!((all, r.random().to_bits()), (1599576864, 4576419563657814848));
}
