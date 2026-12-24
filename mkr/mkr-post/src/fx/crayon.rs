//! Wax crayon on toothed paper (crayon): seeded noise, the paper's fibres and tooth, a stroke along a line, a
//! region scribbled over. The noise is drawn here; a frame's own is laid out on the GPU from its lattice.

use mk_base::rng::Rng;
use rayon::prelude::*;

use super::plan::{Plan, values};
use super::recipe::{Name, Step};

const TOOTH: [([f64; 2], f32); 3] = [([1.3, 1.3], 0.55), ([1.6, 11.0], 0.3), ([6.0, 6.0], 0.15)];
const EDGE_CELL: f64 = 2.5;
const PRESS_CELL: f64 = 60.0;
const SCRIBBLE: f64 = 12.0;

/// Values -1..1 on a lattice `cell` (y, x) pixels apart, joined smoothly.
pub struct Noise {
    grid: Vec<f32>,
    size: [usize; 2],
    cell: [f64; 2],
}

impl Noise {
    pub fn new(rng: &mut Rng, [w, h]: [u32; 2], cell: [f64; 2]) -> Noise {
        let cell = cell.map(|c| c.max(1.0));
        let size = [(w as f64 / cell[1]) as usize + 2, (h as f64 / cell[0]) as usize + 2];
        let grid = rng.uniforms(-1.0, 1.0, size[0] * size[1]).into_iter().map(|v| v as f32).collect();
        Noise { grid, size, cell }
    }

    /// Every pixel of a `w` x `h` picture.
    fn all(&self, [w, h]: [u32; 2]) -> Vec<f32> {
        let axis = |n: u32, c: f64| -> Vec<(usize, f32)> {
            (0..n).map(|i| {
                let u = i as f64 / c;
                let f = (u - u.floor()) as f32;
                (u as usize, f * f * (3.0 - 2.0 * f))
            }).collect()
        };
        let (ys, xs) = (axis(h, self.cell[0]), axis(w, self.cell[1]));
        let gw = self.size[0];
        ys.par_iter().flat_map_iter(|&(i, f)| {
            let row: Vec<f32> = (0..gw).map(|x| self.grid[i * gw + x] * (1.0 - f) + self.grid[(i + 1) * gw + x] * f).collect();
            xs.iter().map(move |&(j, g)| row[j] * (1.0 - g) + row[j + 1] * g)
        }).collect()
    }

    /// Its lattice as the plane `to`; `noise` reads it.
    fn put(&self, to: &'static str) -> Step {
        Step::Put { to: to.into(), size: self.size.map(|v| v as u32), data: self.grid.iter().map(|v| [*v; 4]).collect() }
    }
}

/// WGSL: `let NAME = ` the noise of lattice `plane` at the pixel `q` (vec2<f32>), its cell the values `NAME_x`, `NAME_y`.
fn noise(name: &str, plane: &str) -> String {
    format!("let {name}_u = q / vec2<f32>({name}_x, {name}_y);
let {name}_f = fract({name}_u);
let {name} = {plane}_at({name}_u - {name}_f + {name}_f * {name}_f * (3.0 - 2.0 * {name}_f)).x;\n")
}

/// The paper's tooth 0..1 (mean 0.5), which the wax takes hold of.
pub fn tooth(size: [u32; 2], px: f64, seed: u64) -> Vec<[f32; 4]> {
    let px = (px * 1000.0).round_ties_even() / 1000.0;
    let mut rng = Rng::new(&[seed, 7007][..]);
    let mut t = vec![0f32; (size[0] * size[1]) as usize];
    for (cell, w) in TOOTH {
        let n = Noise::new(&mut rng, size, cell.map(|c| c * px)).all(size);
        t.iter_mut().zip(n).for_each(|(t, n)| *t += w * n);
    }
    let n = t.len() as f64;
    let mean = t.iter().map(|v| *v as f64).sum::<f64>() / n;
    let sd = (t.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt().max(1e-6);
    t.iter().map(|v| [(0.5 + 0.2 * ((*v - mean as f32) / sd as f32)).clamp(0.0, 1.0); 4]).collect()
}

/// `paper`'s light and dark of fibres round 1.
pub fn fibres(size: [u32; 2], px: f64, seed: u64, amount: f64, paper: [f32; 3]) -> Vec<[f32; 4]> {
    let mut rng = Rng::new(&[seed, 1515][..]);
    let mut n = |cell: [f64; 2]| Noise::new(&mut rng, size, cell.map(|c| c * px)).all(size);
    let (mottle, long, wide, fine) = (n([90.0; 2]), n([1.4, 10.0]), n([30.0; 2]), n([1.2; 2]));
    (0..mottle.len()).map(|i| {
        let v = 1.0 + amount as f32 * (0.035 * mottle[i] + 0.06 * (long[i] * wide[i]) + 0.03 * fine[i]);
        [paper[0] * v, paper[1] * v, paper[2] * v, 1.0]
    }).collect()
}

const WAX: &str = "let covered = smoothstep(1.0 - press - 0.12, 1.0 - press + 0.12, grain);\n";

/// A crayon's stroke laid on `on`, `area` the box of the frame its coverage `mask` (drawn whole or not at all at 0.5) is of:
/// `width` px, waxy inside, its edge broken by the paper; `tooth` the frame's.
#[allow(clippy::too_many_arguments)]
pub fn stroke(p: &mut Plan, on: &'static str, mask: &'static str, area: [i32; 4], width: f64, px: f64, rng: &mut Rng, amount: f64,
              color: [f32; 3], alpha: f64) {
    let size = super::plan::size(area);
    p.plane("ridge", size, &[mask], Vec::new(), format!("return vec4<f32>(select(0.0, 1.0, {mask}(p).x * 255.0 > 127.5));"));
    p.box_blur("ridge", "ridge_t", size, (0.3 * width).max(1.0).round_ties_even() as i64);
    let edge = Noise::new(rng, size, [EDGE_CELL * px; 2]);
    let press = Noise::new(rng, size, [PRESS_CELL * px; 2]);
    p.steps.extend([edge.put("lattice_a"), press.put("lattice_b")]);
    let c = |n: &Noise| (n.cell[1], n.cell[0]);
    let v = values([("n1_x", c(&edge).0), ("n1_y", c(&edge).1), ("n2_x", c(&press).0), ("n2_y", c(&press).1), ("x", area[0] as f64),
                    ("y", area[1] as f64), ("amount", amount), ("r", color[0] as f64), ("g", color[1] as f64), ("b", color[2] as f64),
                    ("alpha", alpha)]);
    p.formula(on, Some(area), &["ridge", "lattice_a", "lattice_b", "tooth"], v, format!(
        "let at = p - vec2<i32>(i32(x), i32(y));
         let q = vec2<f32>(at);
         let grain = tooth(p).x;
         let ridge_v = ridge(at).x;
         {}{}let inside = smoothstep(0.3, 0.42, ridge_v + 0.22 * n1);
         let press = (0.8 + 0.14 * n2) * (0.45 + 0.4 * min(ridge_v * 1.4, 1.0));
         {WAX}let a = inside * (1.0 - amount + amount * covered) * alpha;
         return vec4<f32>(old.xyz * (1.0 - a) + vec3<f32>(r, g, b) * a, old.w);", noise("n1", "lattice_a"), noise("n2", "lattice_b")));
}

/// A region scribbled over: strokes side by side at `angle` degrees.
pub struct Scribble<'a> {
    /// The plane drawn on, and the box of it.
    pub on: &'static str,
    pub area: [i32; 4],
    /// WGSL: whether the pixel `at` of the box is of the region, reading `reads`.
    pub region: &'a str,
    pub reads: &'static [&'static str],
    pub label: f64,
    /// The tooth's plane, read at the pixel of `on`.
    pub tooth: &'static str,
    pub angle: f64,
    pub density: f64,
    pub color: [f32; 3],
    pub alpha: f64,
}

impl Scribble<'_> {
    /// Laid with the coverage kept in the fourth (a premultiplied plane) or left as it was (a picture).
    pub fn lay(&self, p: &mut Plan, px: f64, rng: &mut Rng, cover: bool) {
        let size = super::plan::size(self.area);
        let (wave, press) = (Noise::new(rng, size, [60.0 * px; 2]), Noise::new(rng, size, [2.0 * PRESS_CELL * px; 2]));
        p.steps.extend([wave.put("lattice_a"), press.put("lattice_b")]);
        let a = self.angle.to_radians();
        let c = self.color.map(f64::from);
        let v = values([("n1_x", wave.cell[1]), ("n1_y", wave.cell[0]), ("n2_x", press.cell[1]), ("n2_y", press.cell[0]),
                        ("x", self.area[0] as f64), ("y", self.area[1] as f64), ("cs", a.cos()), ("sn", a.sin()),
                        ("per", (SCRIBBLE * px).max(1.0)), ("density", self.density), ("label", self.label),
                        ("r", c[0]), ("g", c[1]), ("b", c[2]), ("alpha", self.alpha)]);
        let mut reads = vec!["lattice_a", "lattice_b", self.tooth];
        reads.extend(self.reads);
        let last = if cover { "old.w * (1.0 - a) + a" } else { "old.w" };
        p.formula(self.on, Some(self.area), &reads, v, format!(
            "let at = p - vec2<i32>(i32(x), i32(y));
             let q = vec2<f32>(at);
             if (!({})) {{ return old; }}
             let grain = {}(p).x;
             {}{}let u = (q.x * cs + q.y * sn) / per + 0.5 * n1;
             let lines = 1.0 - abs(2.0 * (u - floor(u)) - 1.0);
             let press = density * (0.3 + 0.7 * smoothstep(0.25, 0.85, lines)) * (0.8 + 0.2 * n2);
             {WAX}let a = covered * alpha;
             return vec4<f32>(old.xyz * (1.0 - a) + vec3<f32>(r, g, b) * a, {last});",
            self.region, self.tooth, noise("n1", "lattice_a"), noise("n2", "lattice_b")));
    }
}

/// A plane of numbers put down whole.
pub fn put(p: &mut Plan, to: Name, size: [u32; 2], data: Vec<[f32; 4]>) {
    p.steps.push(Step::Put { to: "put".into(), size, data });
    p.steps.push(Step::Copy { from: "put".into(), to });
}
