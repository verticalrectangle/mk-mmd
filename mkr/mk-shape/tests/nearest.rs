//! The kd-tree goes through equally near points as scipy's does: which of two mirrored or neighbouring triangles a garment's
//! vertex takes its bones from hangs on it.

use glam::{DVec3, dvec3};
use mk_shape::host::maker::Tree;

/// A grid of 4 x 4 x 4 is nothing but ties; the numbers are scipy 1.18's (`cKDTree(grid).indices`, `.query(p, k=4)`).
#[test]
fn ties_come_in_scipys_order() {
    let at = |i: i32| f64::from(i);
    let grid: Vec<DVec3> = (0..64).map(|i| dvec3(at(i / 16), at(i / 4 % 4), at(i % 4))).collect();
    let tree = Tree::new(grid);
    let order = [
        1, 19, 18, 17, 16, 0, 7, 22, 21, 20, 2, 3, 4, 23, 5, 6, 10, 11, 25, 9, 8, 24, 26, 15, 13, 12,
        27, 28, 29, 30, 31, 14, 52, 32, 51, 50, 49, 48, 33, 34, 35, 36, 37, 39, 38, 55, 53, 54, 59, 43, 58, 57,
        56, 40, 47, 46, 45, 44, 41, 42, 60, 61, 62, 63,
    ];
    assert_eq!(tree.order(), order);
    let near = |p: DVec3| tree.nearest(p, 4).into_iter().map(|n| n.1).collect::<Vec<_>>();
    assert_eq!(near(dvec3(1.5, 1.5, 1.5)), [22, 21, 38, 37]);
    assert_eq!(near(dvec3(0.0, 0.0, 0.0)), [0, 1, 4, 16]);
    assert_eq!(near(dvec3(1.0, 2.0, 1.5)), [26, 25, 9, 10]);
    assert_eq!(near(dvec3(3.0, 1.5, 0.0)), [56, 52, 36, 57]);
    assert_eq!(near(dvec3(-1.0, 1.5, 1.5)), [5, 6, 9, 10]);
}
