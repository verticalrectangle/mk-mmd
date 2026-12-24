//! The type of a video, the numbers (docs/design.md: Text, Lyrics): layouts, effects and keys of words set in the picture.
//! What a font file draws ([`glyphs`]), a block on a panel ([`typeset`]), the looks a word can wear ([`typefx`]), and what
//! moves the words of lyrics ([`wordtype`]): a tape ([`tapefx`]), a ripple ([`typewobble`]), a ring ([`typering`]), a cut
//! ([`typezones`]). [`outline`] reads the letters' shapes, [`draw`] draws
//! them into a picture, [`fonts`] finds the font of labels, [`screen`] says where type of the picture stands. Capitals of
//! one line, written by a moving pen, are [`linecaps`].
//!
//! Frames and choices grade A; places and angles within 1e-9 of the Python. A message never carries the string a text
//! shows.

pub mod draw;
pub mod fonts;
pub mod glyphs;
pub mod linecaps;
pub mod outline;
pub mod screen;
pub mod tapefx;
pub mod typefx;
pub mod typering;
pub mod typeset;
pub mod typewobble;
pub mod typezones;
pub mod wordtype;

use toml::Value;

/// Keys over time: clip second and value.
pub type Keys = Vec<(f64, f64)>;

/// A number of a table; `true` is not one.
pub(crate) fn number(v: &Value) -> Option<f64> {
    v.as_float().or(v.as_integer().map(|n| n as f64))
}

/// 0 at `a` and before, 1 at `b` and after, flat at both ends.
pub(crate) fn sstep(a: f64, b: f64, x: f64) -> f64 {
    let u = ((x - a) / (b - a)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}
