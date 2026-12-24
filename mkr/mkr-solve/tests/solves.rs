//! Whole solves against the results of the numpy and numba solvers these were written from (`want_*` in the files).

use std::collections::BTreeMap;
use std::path::PathBuf;

use mk_base::npz::{self, Array};
use mkr_solve::geom::Solid;
use mkr_solve::{cable, strands_setup, strands_solve, strap, strapfit};

fn file(name: &str) -> (PathBuf, BTreeMap<String, Array>) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    let z = npz::read_npz(&p).unwrap();
    (p, z)
}

fn furthest(got: &[f64], want: &Array) -> f64 {
    let want = want.f64().unwrap();
    assert_eq!(got.len(), want.len());
    got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// Locks and a tied, sheared skirt in wind, under changing gravity, against every kind of shape, in a clip that loops.
#[test]
fn hair_and_a_skirt() {
    let (p, z) = file("strands.npz");
    let Ok(o) = strands_solve::solve(1, |_| strands_setup::Input::read(&p)).pop().unwrap() else { panic!("no result") };
    let x = furthest(o.x.as_flattened(), &z["want_x"]);
    assert!(x < 1e-6, "particles are {x} m off");
    let q = furthest(o.quats.as_flattened(), &z["want_quats"]);
    assert!(q < 1e-5, "the keys are {q} off");
    let d = furthest(o.pen.as_flattened(), &z["want_pen"]);
    assert!(d < 1e-6, "the penetration is {d} off");
}

/// The same figure far under the floor: it is pushed up with all the strength there is, and stays in one piece.
#[test]
fn a_figure_under_the_floor() {
    let (p, _) = file("strands.npz");
    let (_, want) = file("under_the_floor.npz");
    for deep in [13, 5] {
        let read = |_| {
            let mut i = strands_setup::Input::read(&p)?;
            for c in &mut i.spec.colliders {
                if let Solid::Floor { z } = &mut c.solid {
                    *z = f64::from(deep);
                }
            }
            Ok(i)
        };
        let o = strands_solve::solve(1, read).pop().unwrap().unwrap();
        let x = furthest(o.x.as_flattened(), &want[&format!("want_x_{deep}")]);
        assert!(x < 1e-6, "{deep} m under it the particles are {x} m off");
        let d = furthest(o.pen.as_flattened(), &want[&format!("want_pen_{deep}")]);
        assert!(d < 1e-6, "{deep} m under it the penetration is {d} off");
    }
}

/// A cord dragged off along the floor by a plug that walks away.
#[test]
fn a_cord() {
    let (p, z) = file("cable.npz");
    let o = cable::simulate(&cable::Input::read(&p).unwrap()).unwrap();
    let x = furthest(o.x.as_flattened(), &z["want_x"]);
    assert!(x < 1e-5, "particles are {x} m off");
}

/// A strap with free runs over a wearer who turns.
#[test]
fn a_strap() {
    let (p, z) = file("strap.npz");
    let o = strap::simulate(&strap::Input::read(&p).unwrap()).unwrap();
    let (x, n) = (furthest(o.x.as_flattened(), &z["want_x"]), furthest(o.n.as_flattened(), &z["want_n"]));
    assert!(x < 1e-6 && n < 1e-5, "points are {x} m off, facings {n}");
}

/// The fit's sweeps give the same bits.
#[test]
fn a_strap_s_fit() {
    let (_, z) = file("strapfit.npz");
    let mut k = 0;
    while let Some(g) = z.get(&format!("G{k}")) {
        let g = g.rows::<3>().unwrap();
        let v = |n: &str| z[&format!("{n}{k}")].f64().unwrap();
        let r = |n: &str| z[&format!("{n}{k}")].rows::<3>().unwrap();
        let sweeps = v("sweeps")[0] as usize;
        let (n, b) = (r("N"), r("B"));
        assert_eq!(strapfit::strap_side(&g, &n, &b, &v("F"), 0.005, &v("most"), sweeps, 5e-6), (v("side"), v("h")), "case {k}");
        assert_eq!(strapfit::taut(&g, &n, &v("floor"), 3 * sweeps, 2e-6), v("taut"), "case {k}");
        k += 1;
    }
    assert!(k > 0);
}
