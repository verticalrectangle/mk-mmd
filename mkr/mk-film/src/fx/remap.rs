//! What the remaps share: how they turn and step in time, and which sizes of the picture they read.

/// A pyramid level is read once the picture is shrunk past this.
const SHRINK: f64 = 1.25;
/// Seconds a pulse takes to rise.
pub const ATTACK: f64 = 0.04;

/// The pyramid levels a picture shrunk `shrink` times is read from, and their weights.
pub fn lods(shrink: f64) -> Vec<(u32, f64)> {
    if shrink <= SHRINK {
        return vec![(0, 1.0)];
    }
    let lod = (shrink / SHRINK).log2();
    let j = lod.floor();
    let f = lod - j;
    let j = j as u32;
    if f > 1e-3 { vec![(j, 1.0 - f), (j + 1, f)] } else { vec![(j, 1.0)] }
}

/// How many hits have come by `t`, each gliding in over `glide` seconds.
pub fn steps(times: &[f64], t: f64, glide: f64) -> f64 {
    times.iter().map(|h| t - h).filter(|a| *a >= 0.0).fold(0.0, |n, a| {
        let u = 1.0 - if glide <= 0.0 { 1.0 } else { (a / glide).min(1.0) };
        n + (1.0 - u * u)
    })
}
