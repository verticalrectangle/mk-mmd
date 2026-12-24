//! The filling of plates: the triangles decide on rounding where points lie in a line or on one circle, and a plate's look and every
//! bend of it hang on them.

use glam::DVec2;
use mk_kit::slab::delaunay;

/// The Python's own way: every circle asked for every point.
fn plain(p: &[DVec2], least: f64) -> Vec<[u32; 3]> {
    let n = p.len();
    let (lo, hi) = p.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &q| (lo.min(q), hi.max(q)));
    let (c, r) = (0.5 * (lo + hi), (hi - lo).max_element().max(1e-9) * 1000.0);
    let mut p = p.to_vec();
    p.extend([c + DVec2::new(-r, -0.7 * r), c + DVec2::new(r, -0.7 * r), c + DVec2::new(0.0, r)]);
    let circle = |t: [u32; 3]| {
        let [a, b, c] = t.map(|k| p[k as usize]);
        let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
        let d = if d.abs() < least { least } else { d };
        let (a2, b2, c2) = (a.length_squared(), b.length_squared(), c.length_squared());
        let x = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d;
        let y = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d;
        (t, DVec2::new(x, y), (a - DVec2::new(x, y)).length_squared() * (1.0 - 1e-10))
    };
    let mut all = vec![circle([n as u32, n as u32 + 1, n as u32 + 2])];
    for i in 0..n {
        let (hit, left): (Vec<_>, Vec<_>) = all.into_iter().partition(|(_, u, r2)| (*u - p[i]).length_squared() < *r2);
        let mut edges: Vec<_> = hit.iter().flat_map(|(t, ..)| (0..3).map(|k| [t[k], t[(k + 1) % 3]])).collect();
        edges.sort_by_key(|e| (e[0].min(e[1]), e[0].max(e[1])));
        all = left;
        for e in edges.chunk_by(|a, b| a == b || *a == [b[1], b[0]]).filter(|c| c.len() == 1) {
            all.push(circle([e[0][0], e[0][1], i as u32]));
        }
    }
    all.into_iter().map(|t| t.0).filter(|t| t.iter().all(|&k| (k as usize) < n)).collect()
}

#[test]
fn points_in_lines_and_on_circles_give_the_same_triangles() {
    let grid = |n: usize, step: f64| (0..n * n).map(move |k| DVec2::new((k % n) as f64, (k / n) as f64) * step);
    // a square's sides cut into equal steps, then a grid inside
    let side = |a: DVec2, b: DVec2| (0..24).map(move |k| a.lerp(b, k as f64 / 24.0));
    let (o, x, y) = (DVec2::ZERO, DVec2::X, DVec2::Y);
    let card = side(o, x).chain(side(x, DVec2::ONE)).chain(side(DVec2::ONE, y)).chain(side(y, o)).chain(grid(11, 0.08).map(|q| q + 0.1));
    let ring = (0..90).map(|k| DVec2::from_angle(k as f64 * std::f64::consts::TAU / 90.0));
    // the same points again
    let twice = grid(9, 0.1).chain(grid(9, 0.1));
    for p in [card.collect::<Vec<_>>(), grid(13, 0.1).collect(), ring.collect(), twice.collect(), Vec::new()] {
        for least in [1e-12, 1e-18] {
            assert_eq!(delaunay(&p, least), plain(&p, least));
        }
    }
}
