//! The ten toon ramps a PMX may name by number instead of a file: 32 by 32 pixels, light above, shade below.
//!
//! Drawn from their colours here, so that no picture has to be shipped or found. Eight are one or two flat bands, the same
//! to the level as the ones MMD ships. The fifth and sixth are soft hand-made ramps whose rows vary a little from left to
//! right, the sixth with a band of glints: here every row is one colour, its middle one.

use mk_scene::part::{Picture, Pixels};

const SIDE: usize = 32;

/// By ramp: the row a colour starts at, from the top, and the colour (sRGB).
#[rustfmt::skip]
const RAMPS: [&[(usize, [u8; 3])]; 10] = [
    &[(0, [255, 255, 255]), (16, [205, 205, 205])],
    &[(0, [255, 255, 255]), (16, [245, 225, 225])],
    &[(0, [255, 255, 255]), (16, [154, 154, 154])],
    &[(0, [255, 255, 255]), (16, [248, 239, 235])],
    &[(0, [255, 255, 255]), (19, [255, 253, 252]), (20, [255, 250, 247]), (21, [255, 245, 240]), (22, [255, 240, 234]), (23, [255, 236, 229]), (24, [254, 232, 223]), (25, [255, 231, 222]), (26, [255, 231, 221]), (28, [255, 230, 221]), (29, [255, 231, 221]), (31, [254, 231, 222])],
    &[(0, [255, 237, 97]), (8, [255, 239, 110]), (9, [255, 250, 204]), (10, [255, 250, 207]), (11, [255, 238, 106]), (12, [255, 237, 97]), (22, [251, 233, 91]), (23, [229, 209, 56]), (24, [203, 181, 15]), (25, [196, 173, 4]), (26, [195, 172, 3])],
    &[(0, [255, 255, 255])],
    &[(0, [255, 255, 255])],
    &[(0, [255, 255, 255])],
    &[(0, [255, 255, 255])],
];

/// Ramp `i` of the ten (from 0).
pub fn draw(i: usize) -> Option<Picture> {
    let ramp = RAMPS.get(i)?;
    let mut pixels = Vec::with_capacity(SIDE * SIDE);
    for (k, (from, [r, g, b])) in ramp.iter().enumerate() {
        let to = ramp.get(k + 1).map_or(SIDE, |n| n.0);
        pixels.resize(pixels.len() + (to - from) * SIDE, [*r, *g, *b, 255]);
    }
    Some(Picture { size: [SIDE as u32; 2], pixels: Pixels::Bytes(pixels) })
}
