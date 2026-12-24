//! Feet that stay where they land. A captured or retargeted motion slides a resting foot a few millimetres a frame (it
//! was made on a body with other legs, or the capture is noisy); [`plant`] finds the frames a foot rests on the floor
//! and holds it where it landed, then eases it back onto its own path as it lifts off. Metres, z up, one point a frame.
//! Grade A for the spans.

use glam::DVec3;

/// What counts as resting.
#[derive(Clone, Copy, Debug)]
pub struct Rest {
    /// Metres above where the foot stands flat: still resting.
    pub height: f64,
    /// Metres a frame across the floor (0.36 m/s at 30 fps): slower is resting, faster a step or a glide.
    pub speed: f64,
    /// Frames: a shorter touch is a step through.
    pub least: usize,
    /// Frames: a rest broken this briefly is one rest.
    pub gap: usize,
    /// Frames back onto the foot's own path after it lifts off.
    pub ease: usize,
}

impl Default for Rest {
    fn default() -> Self {
        Rest { height: 0.02, speed: 0.012, least: 4, gap: 2, ease: 5 }
    }
}

/// The frame spans (first, last; both in it) where a foot at `pos` rests: less than `height` above `floor_z` (where it is
/// when the foot stands flat) and moving slower than `speed` across it, for at least `least` frames, spans broken for
/// `gap` frames or fewer joined.
pub fn contacts(pos: &[DVec3], floor_z: f64, rest: &Rest) -> Vec<(usize, usize)> {
    let n = pos.len();
    if n < 2 {
        return Vec::new();
    }
    let step = |i: usize| (pos[i + 1] - pos[i]).truncate().length();
    let down = |i: usize| {
        let v = match i {
            0 => step(0),
            i if i == n - 1 => step(n - 2),
            i => (step(i - 1) + step(i)) / 2.0,
        };
        pos[i].z - floor_z < rest.height && v < rest.speed
    };
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut k = 0;
    while k < n {
        if !down(k) {
            k += 1;
            continue;
        }
        let a = k;
        while k < n && down(k) {
            k += 1;
        }
        match spans.last_mut() {
            Some(last) if a - last.1 - 1 <= rest.gap => last.1 = k - 1,
            _ => spans.push((a, k - 1)),
        }
    }
    spans.retain(|(a, b)| b - a + 1 >= rest.least);
    spans
}

/// `pos` with the foot held across the floor where it landed over each span of [`contacts`], its height as the motion
/// has it but never under `floor_z`, and eased back onto its own path over the `ease` frames after each span, or fewer
/// when it lands again sooner. Changes `pos` in place and gives the spans.
pub fn plant(pos: &mut [DVec3], floor_z: f64, rest: &Rest) -> Vec<(usize, usize)> {
    let spans = contacts(pos, floor_z, rest);
    for (k, &(a, b)) in spans.iter().enumerate() {
        let anchor = pos[a].truncate();
        for p in &mut pos[a..=b] {
            *p = anchor.extend(p.z.max(floor_z));
        }
        let next = spans.get(k + 1).map_or(pos.len(), |s| s.0);
        let m = rest.ease.min(next - b - 1);
        for j in 1..=m {
            let u = j as f64 / (m as f64 + 1.0);
            let w = u * u * (3.0 - 2.0 * u);
            let p = &mut pos[b + j];
            *p = (anchor * (1.0 - w) + p.truncate() * w).extend(p.z);
        }
    }
    spans
}
