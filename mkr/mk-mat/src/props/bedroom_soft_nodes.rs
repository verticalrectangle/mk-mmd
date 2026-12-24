//! The Memphis print of the bedroom's soft furnishings as shader nodes (`bedroom_soft_nodes.py`): one motif a cell, its
//! kind, turn, size and colours from lookup tables.
use std::f64::consts::TAU;

use crate::ex::{Ex, Exs};

const S3: f64 = 0.8660254037844386;
const TRI_IN: f64 = 0.5;
const RING_R: f64 = 0.6;
const RING_W: f64 = 0.18;
const SQ_P: f64 = 0.76;
const SQ_A: f64 = 0.22;
const SQ_W: f64 = 0.15;
const SQ_L: f64 = 0.9;
const ZZ_P: f64 = 0.5;
const ZZ_A: f64 = 0.19;
const ZZ_W: f64 = 0.14;
const ZZ_L: f64 = 0.9;
const ST_PITCH: f64 = 0.5;
const ST_W: f64 = 0.15;
const ST_BOX: f64 = 0.66;
const ARCH_SHIFT: f64 = 0.3;
const ARCH_R: f64 = 0.5;
const ARCH_W: f64 = 0.2;
const CROSS_L: f64 = 0.72;
const CROSS_W: f64 = 0.19;
const SCALE_LO: f64 = 0.5;
const MOTIF_R: f64 = 0.44;
const DOT_SET: [[f64; 3]; 3] = [[-0.42, -0.26, 0.33], [0.45, -0.12, 0.24], [0.02, 0.52, 0.17]];
/// Cells one lookup table holds.
pub const LUT_SIZE: usize = 32;

/// Stops of a cell table: place and RGBA.
pub type Stops = Vec<(f64, [f64; 4])>;

/// Signed distance to motif `kind` (1 triangle, 2 dots, 3 ring, 4 squiggle, 5 zigzag, 6 stripes, 7 arch, 8 cross) of
/// radius `r` at (x, y).
pub fn motif_nodes<'t>(nb: Exs<'t>, kind: usize, x: Ex<'t>, y: Ex<'t>, r: Ex<'t>) -> Ex<'t> {
    match kind {
        1 => nb.max(nb.max(-y, S3 * x + 0.5 * y), -S3 * x + 0.5 * y) - TRI_IN * r,
        2 => {
            let [a, b, c] = DOT_SET.map(|[cx, cy, cr]| nb.hypot(x - cx * r, y - cy * r) - cr * r);
            nb.min(nb.min(a, b), c)
        }
        3 => nb.abs(nb.hypot(x, y) - RING_R * r) - RING_W * r,
        4 | 5 => {
            let (yc, g, w, half);
            if kind == 4 {
                let k = TAU / (SQ_P * r);
                let a = SQ_A * r;
                let kx = k * x;
                yc = a * nb.sin(kx);
                let slope = a * k * nb.cos(kx);
                g = 1.0 / nb.sqrt(slope * slope + 1.0);
                w = SQ_W * r;
                half = SQ_L * r;
            } else {
                let xp = x / (ZZ_P * r);
                yc = (ZZ_A * r) * (4.0 * nb.abs(nb.fract(xp) - 0.5) - 1.0);
                g = nb.c(1.0 / (1.0 + (4.0 * ZZ_A / ZZ_P).powi(2)).sqrt());
                w = ZZ_W * r;
                half = ZZ_L * r;
            }
            let q1 = nb.abs(x) - (half - w);
            let q2 = nb.abs(y - yc) * g;
            nb.hypot(nb.max(q1, 0.0), nb.max(q2, 0.0)) + nb.min(nb.max(q1, q2), 0.0) - w
        }
        6 => {
            let pitch = ST_PITCH * r;
            let bars = nb.abs(nb.fract(y / pitch + 0.5) - 0.5) * pitch - ST_W * r;
            nb.max(bars, nb.max(nb.abs(x), nb.abs(y)) - ST_BOX * r)
        }
        7 => {
            let yy = y + ARCH_SHIFT * r;
            nb.max(nb.abs(nb.hypot(x, yy) - ARCH_R * r) - ARCH_W * r, -yy)
        }
        8 => {
            let across = nb.max(nb.abs(x) - CROSS_L * r, nb.abs(y) - CROSS_W * r);
            nb.min(across, nb.max(nb.abs(x) - CROSS_W * r, nb.abs(y) - CROSS_L * r))
        }
        k => panic!("no motif {k}"),
    }
}

/// The print over a lattice of nx x ny cells of sx x sy metres: the soft coverage of the cell's motif, its two colour
/// numbers and the signed distance to it. `tables`: one pair of lookup tables per LUT_SIZE cells (at most two).
#[allow(clippy::too_many_arguments)]
pub fn memphis<'t>(
    nb: Exs<'t>,
    u: Ex<'t>,
    v: Ex<'t>,
    nx: usize,
    ny: usize,
    sx: f64,
    sy: f64,
    tables: &[(Stops, Stops)],
    aa: f64,
) -> (Ex<'t>, Ex<'t>, Ex<'t>, Ex<'t>) {
    let rows = (LUT_SIZE / nx) as f64;
    let (nx, ny) = (nx as f64, ny as f64);
    let cx = nb.clamp(nb.floor(u / sx), 0.0, nx - 1.0);
    let cy = nb.clamp(nb.floor(v / sy), 0.0, ny - 1.0);
    let px = u - (cx + 0.5) * sx;
    let py = v - (cy + 0.5) * sy;
    let tab = if tables.len() > 1 { nb.floor(cy / rows) } else { nb.c(0.0) };
    let row = cy - tab * rows;
    let fac = (cx + row * nx + 0.5) / LUT_SIZE as f64;
    let read = |stops: &Stops| {
        let n = nb.table(stops, fac);
        let (r, g, b) = nb.csplit(n.out("Color"));
        [r, g, b, nb.wrap(n.out("Alpha"))]
    };
    let vals: Vec<[[Ex; 4]; 2]> = tables.iter().map(|(a, b)| [read(a), read(b)]).collect();
    let [[ar, ag, ab, _], [br, bg, bb, ba]] = match vals[..] {
        [one] => one,
        [p, q] => [0, 1].map(|t| std::array::from_fn(|i| nb.mix(p[t][i], q[t][i], tab))),
        _ => panic!("the print takes one or two lookup tables, not {}", vals.len()),
    };
    let kind = nb.floor(ar * 8.0 + 0.5);
    let rot = ag * TAU;
    let scale = ab + SCALE_LO;
    let px = px - (br - 0.5) * sx;
    let py = py - (bg - 0.5) * sy;
    let (cs, sn) = (nb.cos(rot), nb.sin(rot));
    let x = cs * px + sn * py;
    let y = cs * py - sn * px;
    let r = scale * (MOTIF_R * sx.min(sy));
    let mut d = nb.eq(kind, 0.0) * 1000.0;
    for k in 1..9 {
        d = d + nb.eq(kind, k as f64) * motif_nodes(nb, k, x, y, r);
    }
    (nb.edge(d, aa), nb.floor(bb * 7.0 + 0.5), nb.floor(ba * 7.0 + 0.5), d)
}
