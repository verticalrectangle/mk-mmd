//! A sheet in space before the lens (sheet3d): the frame at height 0, the lens LENS long sides away, the light
//! from the upper left.

pub type M3 = [[f64; 3]; 3];
const LENS: f64 = 2.5;

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / n)
}

/// The direction to the light.
pub fn light() -> [f64; 3] {
    unit([-0.45, -0.55, 0.70])
}

/// Halfway between the light and the lens: where a sheet facing it shines.
pub fn half() -> [f64; 3] {
    let l = light();
    unit([l[0], l[1], l[2] + 1.0])
}

/// How far along the page a shadow falls for a px of height.
pub fn shadow_run() -> [f64; 2] {
    let l = light();
    [-l[0] / l[2], -l[1] / l[2]]
}

/// The lens's distance (px).
pub fn distance(w: f64, h: f64) -> f64 {
    LENS * w.max(h)
}

/// A point in space on the frame, and how many times its size what is there looks.
pub fn project([x, y, z]: [f64; 3], w: f64, h: f64) -> ([f64; 2], f64) {
    let d = distance(w, h);
    let (cx, cy) = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
    let m = d / (d - z);
    ([cx + (x - cx) * m, cy + (y - cy) * m], m)
}

/// The map from a plane to the frame through the lens: `a` takes the plane's (x, y, 1) to a point in space.
pub fn view(a: &M3, w: f64, h: f64) -> M3 {
    let d = distance(w, h);
    let (cx, cy) = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
    let one = [0.0, 0.0, 1.0];
    [std::array::from_fn(|q| d * a[0][q] - cx * a[2][q]),
     std::array::from_fn(|q| d * a[1][q] - cy * a[2][q]), std::array::from_fn(|q| -a[2][q] + d * one[q])]
}

pub fn apply(m: &M3, p: [f64; 2]) -> [f64; 2] {
    let r = |i: usize| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2];
    [r(0) / r(2), r(1) / r(2)]
}

pub fn invert(m: &M3) -> M3 {
    let c = |a: usize, b: usize, i: usize, j: usize| m[a][i] * m[b][j] - m[a][j] * m[b][i];
    let det = m[0][0] * c(1, 2, 1, 2) - m[0][1] * c(1, 2, 0, 2) + m[0][2] * c(1, 2, 0, 1);
    [[c(1, 2, 1, 2), -c(0, 2, 1, 2), c(0, 1, 1, 2)], [-c(1, 2, 0, 2), c(0, 2, 0, 2), -c(0, 1, 0, 2)],
     [c(1, 2, 0, 1), -c(0, 2, 0, 1), c(0, 1, 0, 1)]].map(|r| r.map(|v| v / det))
}

/// The convex hull of `p` (Andrew's chain).
pub fn hull(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut p = p.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut out: Vec<[f64; 2]> = Vec::new();
    for back in [false, true] {
        let base = out.len();
        let mut add = |q: [f64; 2]| {
            while out.len() >= base + 2 && cross(out[out.len() - 2], out[out.len() - 1], q) <= 0.0 {
                out.pop();
            }
            out.push(q);
        };
        if back { p.iter().rev().for_each(|&q| add(q)) } else { p.iter().for_each(|&q| add(q)) }
        out.pop();
    }
    out
}
