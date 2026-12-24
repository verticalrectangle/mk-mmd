//! Materials: the node graphs mkr shades, made from palette colours.
//!
//! The Python makes a material by building a Blender node tree, which the bake then records. This crate makes the same
//! record directly (grade A, every value): [`graph`] is the builder and the record's form, [`defaults`] what Blender 4.2
//! gives a fresh node, [`nb`] the short names formulas are written with, [`material`] materials, worlds and lights. The
//! other modules are the library's named makers, one per Python module and under its names.
pub mod cafe_colors;
pub mod curves;
pub mod defaults;
pub mod ex;
pub mod field;
pub mod graph;
pub mod kit;
pub mod material;
pub mod nb;
pub mod ng;
pub mod nightkit;
pub mod props;
pub mod reads;
pub mod ring;
pub mod sets;
pub mod type_mats;

/// A colour with an alpha.
pub fn rgba([r, g, b]: [f64; 3], a: f64) -> [f64; 4] {
    [r, g, b, a]
}

/// A colour's channels put through `f`, opaque.
pub fn tint<const N: usize>(c: [f64; N], f: impl Fn(f64) -> f64) -> [f64; 4] {
    [f(c[0]), f(c[1]), f(c[2]), 1.0]
}

/// Linear RGB of a `#rrggbb` colour that a maker's caller has checked.
pub fn linear(hex: &str) -> [f64; 3] {
    mk_base::palette::linear(hex).unwrap_or_else(|e| panic!("colour {hex:?}: {e}"))
}
