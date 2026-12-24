//! What of a photo is the thing.
//!
//! **Before a plain ground** the ground's own colour is known to a few levels of 255, so everything that is another colour
//! is the thing, however little: white on white too. What fades softly into the ground may be a shadow or a side of the thing:
//! its rim tells, a thing's begins with a step. What is the ground's colour and enclosed is a hole where its rim is a
//! step, a highlight where it is not.
//!
//! **Before anything else** colour alone does not tell. What the agent says of the photo ([`Hints`]) goes to a network
//! that cuts out things pointed at, when one is at hand ([`with_cutter`]), and its rough mask is brought to the photo's own
//! edges; without one the hints' colours are followed ([`tighten`]).
//!
//! **What is not seen is said.** Every place of the outline is looked at again: where the photo has no step there, it is not
//! known ([`Mask::blind`]) and nothing is measured by it. Is too much of it so, or may a large part be the thing or not,
//! the outline is not sure ([`Mask::unsure`]) and no number is given for it.
use std::path::Path;
use std::sync::{LazyLock, OnceLock};

use anyhow::{Result, ensure};
use glam::DVec3;
use rayon::prelude::*;

use super::photo::Mask;

/// What is said of a photo, in shares of its width and height.
#[derive(Clone, Debug, Default)]
pub struct Hints {
    /// On the thing.
    pub on: Vec<[f64; 2]>,
    /// Beside it.
    pub off: Vec<[f64; 2]>,
    /// A box round it: left, top, right, bottom.
    pub around: Option<[f64; 4]>,
}
impl Hints {
    pub fn is_empty(&self) -> bool {
        self.on.is_empty() && self.off.is_empty() && self.around.is_none()
    }
}

/// A part of the photo that may be the thing or not.
#[derive(Clone, Debug)]
pub struct Open {
    pub px: Vec<u32>,
    /// How much of its rim is a step.
    pub step: f32,
}

/// A mask in the rough: above 0 where the thing is.
pub struct Rough {
    pub size: [usize; 2],
    pub on: Vec<f32>,
}
/// Cuts out the thing hints point at: a photo and what is said of it.
pub type Cutter = fn(&Path, &Hints) -> Result<Rough>;
static CUTTER: OnceLock<Cutter> = OnceLock::new();
/// Photos before a ground that is not plain are cut by this one from here on.
pub fn with_cutter(c: Cutter) {
    let _ = CUTTER.set(c);
}

/// sRGB bytes to a space where a distance is how different two colours look.
fn oklab(c: [u8; 4]) -> [f32; 3] {
    static LINE: LazyLock<[f32; 256]> = LazyLock::new(|| {
        std::array::from_fn(|v| {
            let v = v as f32 / 255.0;
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        })
    });
    let [r, g, b] = [0, 1, 2].map(|k| LINE[c[k] as usize]);
    let x = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let y = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let z = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * x + 0.793_617_8 * y - 0.004_072_047 * z,
        1.977_998_5 * x - 2.428_592_2 * y + 0.450_593_7 * z,
        0.025_904_037 * x + 0.782_771_77 * y - 0.808_675_77 * z,
    ]
}

fn at_part(v: &mut [f32], part: usize) -> f32 {
    let k = (v.len() * part / 100).min(v.len().saturating_sub(1));
    if v.is_empty() { 0.0 } else { *v.select_nth_unstable_by(k, f32::total_cmp).1 }
}
fn median(v: &mut [f32]) -> f32 {
    at_part(v, 50)
}
fn far(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The plane a + b x + c y through some values, the ones far off left out after each round.
fn plane(p: &[([f32; 2], f32)]) -> [f32; 3] {
    let mut keep: Vec<bool> = vec![true; p.len()];
    let mut out = [0f32; 3];
    for round in 0..4 {
        let mut m = glam::DMat3::ZERO;
        let mut r = DVec3::ZERO;
        for (q, _) in p.iter().zip(&keep).filter(|x| *x.1) {
            let v = DVec3::new(1.0, q.0[0] as f64, q.0[1] as f64);
            m += glam::DMat3::from_cols(v * v.x, v * v.y, v * v.z);
            r += v * q.1 as f64;
        }
        if m.determinant().abs() > 1e-12 {
            let s = m.inverse() * r;
            out = [s.x as f32, s.y as f32, s.z as f32];
        }
        let off = |q: &([f32; 2], f32)| (q.1 - out[0] - out[1] * q.0[0] - out[2] * q.0[1]).abs();
        let mut all: Vec<f32> = p.iter().map(off).collect();
        let most = 3.0 * median(&mut all) + 0.002;
        if round < 3 {
            keep.iter_mut().zip(p).for_each(|(k, q)| *k = off(q) <= most);
        }
    }
    out
}

/// The largest value within `r` of every place, along rows then columns.
pub(super) fn widest(v: &[f32], [w, h]: [usize; 2], r: usize) -> Vec<f32> {
    let row = |x: &[f32], o: &mut [f32]| {
        for (i, o) in o.iter_mut().enumerate() {
            *o = x[i.saturating_sub(r)..(i + r + 1).min(x.len())].iter().fold(0.0, |a, b| a.max(*b));
        }
    };
    let mut a = vec![0f32; w * h];
    a.par_chunks_mut(w).zip(v.par_chunks(w)).for_each(|(o, x)| row(x, o));
    let mut b = vec![0f32; w * h];
    b.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for k in y.saturating_sub(r)..(y + r + 1).min(h) {
            o.iter_mut().zip(&a[k * w..(k + 1) * w]).for_each(|(o, x)| *o = o.max(*x));
        }
    });
    b
}
pub(super) fn numbers(v: &[bool]) -> Vec<f32> {
    v.iter().map(|b| f32::from(u8::from(*b))).collect()
}

/// The four neighbours of a pixel that are in the picture.
pub(super) fn beside(i: usize, [w, h]: [usize; 2]) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    [(x > 0).then(|| i - 1), (x + 1 < w).then_some(i + 1), (y > 0).then(|| i - w), (y + 1 < h).then_some(i + w)].into_iter().flatten()
}

/// Areas of pixels that hang together: the number of each pixel's, and their sizes.
pub(super) fn areas(on: &[bool], size: [usize; 2]) -> (Vec<u32>, Vec<usize>) {
    let mut id = vec![u32::MAX; on.len()];
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    for i in 0..on.len() {
        if id[i] != u32::MAX {
            continue;
        }
        let k = sizes.len() as u32;
        sizes.push(0);
        id[i] = k;
        stack.push(i);
        while let Some(j) = stack.pop() {
            sizes[k as usize] += 1;
            for n in beside(j, size) {
                if id[n] == u32::MAX && on[n] == on[j] {
                    id[n] = k;
                    stack.push(n);
                }
            }
        }
    }
    (id, sizes)
}

/// What can be reached from `from` over pixels that are `free`.
fn flood(from: impl Iterator<Item = usize>, free: &[bool], size: [usize; 2]) -> Vec<bool> {
    let mut out = vec![false; free.len()];
    let mut todo: Vec<usize> = from.filter(|&i| free[i]).collect();
    todo.iter().for_each(|&i| out[i] = true);
    while let Some(i) = todo.pop() {
        for k in beside(i, size) {
            if free[k] && !out[k] {
                out[k] = true;
                todo.push(k);
            }
        }
    }
    out
}

/// A photo as colours that can be told apart evenly.
struct Colours {
    lab: Vec<[f32; 3]>,
    size: [usize; 2],
    /// How much a colour of the ground differs from its surroundings' by chance.
    grain: f32,
}

impl Colours {
    fn new(px: &[[u8; 4]], size: [usize; 2]) -> Colours {
        let lab: Vec<[f32; 3]> = px.par_iter().map(|p| oklab(*p)).collect();
        let [w, h] = size;
        let edge = rim(size, 6);
        let mut own: Vec<f32> = edge
            .iter()
            .map(|&i| {
                let (x, y) = (i % w, i / w);
                let (mut s, mut n) = ([0f32; 3], 0.0);
                for v in y.saturating_sub(2)..(y + 3).min(h) {
                    for u in x.saturating_sub(2)..(x + 3).min(w) {
                        (0..3).for_each(|c| s[c] += lab[v * w + u][c]);
                        n += 1.0;
                    }
                }
                far(lab[i], s.map(|v| v / n))
            })
            .collect();
        let grain = at_part(&mut own, 75);
        Colours { lab, size, grain }
    }
    /// Each colour the mean of those within `r`.
    fn blurred(&self, r: usize) -> Vec<[f32; 3]> {
        let [w, h] = self.size;
        let mean = |v: &dyn Fn(usize) -> [f32; 3], i: usize, n: usize| {
            let (a, b) = (i.saturating_sub(r), (i + r + 1).min(n));
            let mut s = [0f32; 3];
            (a..b).for_each(|k| {
                let c = v(k);
                (0..3).for_each(|j| s[j] += c[j]);
            });
            s.map(|v| v / (b - a) as f32)
        };
        let across: Vec<[f32; 3]> = (0..w * h).into_par_iter().map(|i| mean(&|k| self.lab[i / w * w + k], i % w, w)).collect();
        (0..w * h).into_par_iter().map(|i| mean(&|k| across[k * w + i % w], i / w, h)).collect()
    }
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let [w, h] = self.size;
        let (x, y) = ((x - 0.5).clamp(0.0, w as f32 - 1.0), (y - 0.5).clamp(0.0, h as f32 - 1.0));
        let (i, j) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
        let (u, v) = (x - i as f32, y - j as f32);
        let p = |x: usize, y: usize| self.lab[y * w + x];
        let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i, j + 1), p(i + 1, j + 1));
        std::array::from_fn(|k| (a[k] * (1.0 - u) + b[k] * u) * (1.0 - v) + (c[k] * (1.0 - u) + d[k] * u) * v)
    }
    /// The pixels at the border of `on` from within, and whether the photo has a step there: most of what the colours either
    /// side differ by, within two pixels. A shadow fades over many.
    fn steps(&self, on: &[bool]) -> Vec<Rim> {
        let all: Vec<u32> = (0..on.len() as u32).into_par_iter().filter(|&i| on[i as usize]).collect();
        self.steps_of(&all, on)
    }
    /// The same of some of its pixels.
    fn steps_of(&self, px: &[u32], on: &[bool]) -> Vec<Rim> {
        let [w, h] = self.size;
        let borders = |i: usize| on[i] && beside(i, self.size).any(|k| !on[k]);
        px.par_iter()
            .map(|&i| i as usize)
            .filter(|&i| borders(i))
            .map(|i| {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut n = [0f32; 2];
                for v in -3..=3 {
                    for u in -3..=3 {
                        let (a, b) = (x + u, y + v);
                        if a >= 0 && b >= 0 && a < w as isize && b < h as isize && !on[b as usize * w + a as usize] {
                            n = [n[0] + u as f32, n[1] + v as f32];
                        }
                    }
                }
                let l = n[0].hypot(n[1]);
                if l < 1e-3 {
                    return Rim { at: i, step: true, across: 1.0 };
                }
                let n = n.map(|v| v / l);
                // on a ground with a grain a few places along the edge say it together
                let beside: &[f32] = if self.grain > 0.001 { &[-2.0, -1.0, 0.0, 1.0, 2.0] } else { &[0.0] };
                let go = |t: f32| {
                    let mut c = [0f32; 3];
                    for b in beside {
                        let p = self.at(x as f32 + 0.5 + n[0] * (t + 0.5) - n[1] * b, y as f32 + 0.5 + n[1] * (t + 0.5) + n[0] * b);
                        (0..3).for_each(|k| c[k] += p[k] / beside.len() as f32);
                    }
                    c
                };
                let mut out = [0f32; 3];
                [1.5, 2.25, 3.0].iter().for_each(|t| {
                    let c = go(*t);
                    (0..3).for_each(|k| out[k] += c[k] / 3.0);
                });
                // a thin wire is its own colour only for a pixel or two
                let across = [-0.75f32, -1.5, -2.5, -3.5, -4.5].iter().map(|t| far(go(*t), out)).fold(0.0, f32::max);
                let step = (-6..=6).map(|k| k as f32 / 2.0).map(|t| far(go(t + 1.0), go(t - 1.0))).fold(0.0, f32::max);
                // four levels of 255 beside white, where the ground has no grain
                // where little differs, a shadow's slope looks much like a step from this near: it goes on beyond, a step does not
                let on_and_on = across < FAINT && far(go(-8.0), go(-4.5)) > step;
                Rim { at: i, step: across > (3.0 * self.grain).max(0.0115) && step > 0.42 * across && !on_and_on, across }
            })
            .collect()
    }
}

/// A pixel at the border of something in the photo.
struct Rim {
    at: usize,
    /// The photo has a step there.
    step: bool,
    /// How different the colours on either side are.
    across: f32,
}

/// The pixels within `n` of the picture's edge.
fn rim([w, h]: [usize; 2], n: usize) -> Vec<usize> {
    (0..w * h).filter(|i| i % w < n || i % w >= w - n || i / w < n || i / w >= h - n).collect()
}

/// Colours on either side of an edge that are hardly another: a dozen levels of 255 beside white. The thing may well go on
/// beyond it in the ground's own colour.
const FAINT: f32 = 0.035;

/// What of a photo is the thing. `path`: where the photo is, for a cutter; `px`: its colours; `scale`: pixels of the photo
/// to one of those.
pub fn cut(path: Option<&Path>, px: &[[u8; 4]], size: [usize; 2], scale: f64, hints: &Hints) -> Result<Mask> {
    let c = Colours::new(px, size);
    let [w, h] = size;
    let edge = rim(size, 2);
    // the ground: a colour that may change evenly across the picture, read off its edge
    let place = |i: usize| [(i % w) as f32 / w as f32 - 0.5, (i / w) as f32 / h as f32 - 0.5];
    let back: [[f32; 3]; 3] = std::array::from_fn(|k| plane(&edge.iter().map(|&i| (place(i), c.lab[i][k])).collect::<Vec<_>>()));
    let ground = |i: usize| -> [f32; 3] {
        let [x, y] = place(i);
        std::array::from_fn(|k| back[k][0] + back[k][1] * x + back[k][2] * y)
    };
    let off: Vec<f32> = (0..px.len()).into_par_iter().map(|i| far(c.lab[i], ground(i))).collect();
    // three levels of 255 beside white are another colour, if the ground has no grain of its own
    let least = (5.0 * c.grain + 0.004).max(0.0085);
    let mut beside: Vec<f32> = edge.iter().map(|&i| off[i]).collect();
    let odd = beside.iter().filter(|d| **d > 1.5 * least).count() as f32 / beside.len() as f32;
    let even = median(&mut beside) < least;
    // darker light keeps the ratio of a colour's parts
    let shade = |i: usize| {
        let b = ground(i);
        let l = c.lab[i][0] / b[0].max(1e-3);
        l < 1.03 && l > 0.45 && (c.lab[i][1] - b[1] * l).hypot(c.lab[i][2] - b[2] * l) < 1.5 * c.grain + 0.012
    };
    // grass and gravel are no plain ground, however evenly they lie there
    let mut m = if odd <= 0.12 && even && c.grain < 0.007 {
        plain(&c, &off, least, &shade, hints)?
    } else {
        busy(&c, path, hints)?
    };
    m.scale = scale;
    m.judge(&c, hints);
    Ok(m)
}

/// Before a plain ground: what differs from it by `least`.
fn plain(c: &Colours, off: &[f32], least: f32, shade: &(dyn Fn(usize) -> bool + Sync), hints: &Hints) -> Result<Mask> {
    let (size, [w, h], n) = (c.size, c.size, off.len());
    let same: Vec<bool> = off.iter().map(|d| *d < least).collect();
    let edge = rim(size, 2);
    let out = flood(edge.iter().copied(), &same, size);
    let mut on: Vec<bool> = out.iter().map(|o| !o).collect();
    let whole = on.iter().filter(|v| **v).count();
    ensure!(whole > 0, "nothing in it stands out from the ground: a mask file is needed");
    let mut open: Vec<Open> = Vec::new();
    let mut doubts = Vec::new();
    // a part goes by its rim, by what is said of it, or stays open
    let mut part = |on: &mut Vec<bool>, px: Vec<u32>, thing: bool, step: f32, sure: [f32; 2]| {
        let within = |p: &[f64; 2]| {
            let i = ((p[1] * h as f64) as usize).min(h - 1) * w + ((p[0] * w as f64) as usize).min(w - 1);
            px.binary_search(&(i as u32)).is_ok()
        };
        let said = if hints.on.iter().any(within) { Some(true) } else if hints.off.iter().any(within) { Some(false) } else { None };
        let is = said.unwrap_or(if thing { step > (sure[0] + sure[1]) / 2.0 } else { step < (sure[0] + sure[1]) / 2.0 });
        px.iter().for_each(|&i| on[i as usize] = is);
        if said.is_none() && step > sure[0] && step < sure[1] {
            open.push(Open { px, step });
            return None;
        }
        Some(is)
    };
    let gather = |v: &[bool], least: usize| -> Vec<Vec<u32>> {
        let (id, sizes) = areas(v, size);
        let mut at = vec![usize::MAX; sizes.len()];
        let mut out: Vec<Vec<u32>> = Vec::new();
        for i in (0..n).filter(|&i| v[i] && sizes[id[i] as usize] > least) {
            let k = id[i] as usize;
            if at[k] == usize::MAX {
                at[k] = out.len();
                out.push(Vec::with_capacity(sizes[k]));
            }
            out[at[k]].push(i as u32);
        }
        out
    };
    // what can be reached from the ground without a step: a shadow, or a side of the thing that is nearly its colour
    // (on a ground with a grain of its own, seen through half-closed eyes)
    let smooth = if c.grain > 0.001 { c.blurred(2) } else { Vec::new() };
    let lab = if smooth.is_empty() { &c.lab } else { &smooth };
    let slope: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let p = |x: usize, y: usize| lab[y.min(h - 1) * w + x.min(w - 1)];
            let (a, b) = (far(p(x + 1, y), p(x.saturating_sub(1), y)), far(p(x, y + 1), p(x, y.saturating_sub(1))));
            // or it goes on changing on both sides as much as here
            let (l, r, u, d) = (p(x.saturating_sub(6), y), p(x + 6, y), p(x, y.saturating_sub(6)), p(x, y + 6));
            (1.5 * a.hypot(b) < least || a.hypot(b) < 0.3 * far(l, r).hypot(far(u, d))) && shade(i)
        })
        .collect();
    // where the shadow is just as bright as the thing it touches there is no step between them, and the way is open into the
    // thing: a narrow way in is closed first, a wider one only when what it leads to is no shadow
    let mut steep: Vec<bool> = slope.iter().zip(&out).map(|(s, o)| !*s && !*o).collect();
    let (id, sizes) = areas(&steep, size);
    steep.iter_mut().zip(&id).for_each(|(b, k)| *b &= sizes[*k as usize] > 40);
    let steep = numbers(&steep);
    let mut shadow = 0;
    let mut alone = vec![false; n];
    let mut settled = vec![false; n];
    let first = (w.max(h) / 250).max(2);
    for gap in [first, 3 * first, 6 * first, 12 * first] {
        let free: Vec<bool> = widest(&steep, size, gap).iter().map(|v| *v < 0.5).collect();
        let near = widest(&numbers(&flood((0..n).filter(|&i| out[i]), &free, size)), size, gap);
        let soft: Vec<bool> = (0..n).map(|i| near[i] > 0.5 && slope[i] && !out[i] && !settled[i]).collect();
        let mut closed = false;
        for px in gather(&soft, whole / 500) {
            px.iter().for_each(|&i| alone[i as usize] = true);
            let (mut rim, mut hard) = (0, 0);
            let all = c.steps_of(&px, &alone);
            let round = all.len();
            for r in all {
                if beside(r.at, size).any(|k| out[k]) {
                    rim += 1;
                    hard += usize::from(r.step);
                }
            }
            px.iter().for_each(|&i| alone[i as usize] = false);
            // a shadow is open to the ground along a good part of its rim; what is only reached through a gap is the thing's side
            if rim * 4 < round {
                closed |= rim > 0;
                continue;
            }
            px.iter().for_each(|&i| settled[i as usize] = true);
            let size = px.len();
            if part(&mut on, px, true, hard as f32 / rim.max(1) as f32, [0.3, 0.6]) == Some(false) {
                shadow += size;
            }
        }
        if !closed {
            break;
        }
    }
    if shadow * 50 > whole {
        doubts.push("there is a shadow in it, left out as well as it can be".into());
    }
    // enclosed, and the ground's colour: seen through the thing, or a highlight on it
    let like: Vec<bool> = on.iter().zip(&same).map(|(o, s)| *o && *s).collect();
    for px in gather(&like, whole / 2000) {
        px.iter().for_each(|&i| alone[i as usize] = true);
        let s = c.steps_of(&px, &alone);
        px.iter().for_each(|&i| alone[i as usize] = false);
        let hard = s.iter().filter(|s| s.step).count();
        part(&mut on, px, false, hard as f32 / s.len().max(1) as f32, [0.45, 0.7]);
    }
    // a side of the thing that is just the ground's colour cannot be cut out; where it is said to be, nothing is measured
    let said = hints.on.iter().map(|p| ((p[1] * h as f64) as usize).min(h - 1) * w + ((p[0] * w as f64) as usize).min(w - 1)).filter(|&i| !on[i] && same[i]).collect();
    // at the thing's edge a pixel is part one, part the other: half way is half of what the thing is near there
    let near = widest(off, size, (h.max(w) / 200).max(2));
    let border = widest(&numbers(&on.iter().map(|o| !o).collect::<Vec<_>>()), size, 3);
    let on = (0..n)
        .into_par_iter()
        .map(|i| match (on[i], border[i] > 0.5) {
            (false, _) => 0.0,
            (true, false) => 1.0,
            _ => (off[i] / near[i].max(2.0 * least)).min(1.0),
        })
        .collect();
    Ok(Mask { size, on, doubts, open, said, ..Default::default() })
}

/// Before anything else: what is pointed at.
fn busy(c: &Colours, path: Option<&Path>, hints: &Hints) -> Result<Mask> {
    let size = c.size;
    let [w, h] = size;
    let followed = reached(c);
    let deep = || {
        // the middle of what the ground does not reach
        let mut left: Vec<f32> = numbers(&followed.iter().map(|o| !o).collect::<Vec<_>>());
        let mut some = None;
        while let Some(i) = left.iter().position(|v| *v < 0.5) {
            let k = left.iter().enumerate().skip(i).filter(|v| *v.1 < 0.5).map(|v| v.0).collect::<Vec<_>>();
            some = Some(k[k.len() / 2]);
            left = widest(&left, size, 6);
        }
        some
    };
    let mut said = hints.clone();
    if hints.is_empty() {
        match deep() {
            Some(i) => said.on.push([((i % w) as f64 + 0.5) / w as f64, ((i / w) as f64 + 0.5) / h as f64]),
            None => anyhow::bail!("nothing in it stands out from the ground: say where the thing is (`on`: [[x, y]], a point or more on it), or give a mask"),
        }
    }
    let mut doubts = Vec::new();
    let mut lost = None;
    let made = match (CUTTER.get(), path) {
        (Some(cut), Some(p)) => match cut(p, &said) {
            Ok(r) => Some(r),
            Err(e) => {
                doubts.push(format!("the network that cuts things out did not run ({e:#})"));
                None
            }
        },
        _ => None,
    };
    let on = match made {
        Some(r) => {
            let on = Mask { size: r.size, on: r.on.iter().map(|v| 0.5 + (v / 8.0).clamp(-0.5, 0.5)).collect(), ..Default::default() }.resized(size);
            let rough: Vec<bool> = on.iter().map(|v| *v > 0.5).collect();
            ensure!(rough.contains(&true), "nothing was found where the photo was pointed at");
            let on = tighten(c, &rough, (w.max(h) / 100).max(3), None);
            // one point may mean a highlight or a screw as well as the thing it is on
            ensure!(
                on.iter().filter(|v| **v).count() * 500 > w * h,
                "only a speck was found where the photo was pointed at: give more points of the thing under `on`, or a box round it (`around`)"
            );
            if hints.is_empty() {
                let (mut both, mut any) = (0, 0);
                on.iter().zip(&followed).for_each(|(a, b)| {
                    both += usize::from(*a && *b);
                    any += usize::from(*a || *b);
                });
                if both * 100 < any * 85 {
                    lost = Some("the ground is not plain and nothing says which thing is meant: give `on`, a point or more on it ([[x, y]] in the photo's pixels)".into());
                }
            }
            on
        }
        None if hints.is_empty() => {
            lost = Some("the ground is not plain and nothing says which thing is meant: give `on`, a point or more on it ([[x, y]] in the photo's pixels), or a `mask`".into());
            tighten(c, &followed, (w.max(h) / 100).max(3), None)
        }
        None => by_colour(c, hints),
    };
    // between two pixels' middles by how many of their neighbours are the thing
    let flat = numbers(&on);
    let on = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (mut s, mut n) = (0.0, 0.0);
            for v in y.saturating_sub(1)..(y + 2).min(h) {
                for u in x.saturating_sub(1)..(x + 2).min(w) {
                    s += flat[v * w + u];
                    n += 1.0;
                }
            }
            0.5 * s / n + 0.5 * flat[i]
        })
        .collect();
    Ok(Mask { size, on, doubts, lost, ..Default::default() })
}

/// What the ground reaches from the picture's edge without crossing a step is not the thing; the rest is.
fn reached(c: &Colours) -> Vec<bool> {
    let size @ [w, h] = c.size;
    let edge = rim(size, 2);
    let step: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let v = |x: usize, y: usize, k: usize| c.lab[y.min(h - 1) * w + x.min(w - 1)][k];
            let (l, r, u, d) = (x.saturating_sub(1), x + 1, y.saturating_sub(1), y + 1);
            let one = |k: usize| {
                let gx = v(r, u, k) + 2.0 * v(r, y, k) + v(r, d, k) - v(l, u, k) - 2.0 * v(l, y, k) - v(l, d, k);
                let gy = v(l, d, k) + 2.0 * v(x, d, k) + v(r, d, k) - v(l, u, k) - 2.0 * v(x, u, k) - v(r, u, k);
                gx * gx + gy * gy
            };
            (one(0) + one(1) + one(2)).sqrt() / 8.0
        })
        .collect();
    let mut grain: Vec<f32> = edge.iter().map(|&i| step[i]).collect();
    let sharp = (4.0 * median(&mut grain) + 0.0035).max(0.009);
    let mut wall: Vec<bool> = step.iter().map(|s| *s > sharp).collect();
    // a speck stops nothing
    let (id, sizes) = areas(&wall, size);
    wall.iter_mut().zip(&id).for_each(|(b, k)| *b &= sizes[*k as usize] * 40 > w.max(h));
    // a gap in the outline as narrow as this is closed
    let r = (w.max(h) / 500).max(1);
    let free: Vec<bool> = widest(&numbers(&wall), size, r).iter().map(|v| *v < 0.5).collect();
    let out = flood(edge.iter().copied(), &free, size);
    let mut on: Vec<bool> = widest(&numbers(&out), size, r + 1).iter().map(|v| *v < 0.5).collect();
    keep_large(&mut on, size);
    on
}

/// Specks go, and pinholes.
fn keep_large(on: &mut [bool], size: [usize; 2]) {
    let (id, sizes) = areas(on, size);
    let most = id.iter().zip(&*on).filter(|x| *x.1).map(|x| sizes[*x.0 as usize]).max().unwrap_or(0);
    for (b, k) in on.iter_mut().zip(&id) {
        let s = sizes[*k as usize];
        *b = if *b { s * 50 >= most } else { s * 500 < most };
    }
}

/// How often each colour is there, as chances.
struct Often(Vec<f32>);
const BINS: usize = 24;
impl Often {
    fn bin(c: [f32; 3]) -> [usize; 3] {
        let b = |v: f32| ((v * BINS as f32) as isize).clamp(0, BINS as isize - 1) as usize;
        [b(c[0]), b(c[1] * 1.6 + 0.5), b(c[2] * 1.6 + 0.5)]
    }
    fn of(c: impl Iterator<Item = [f32; 3]>) -> Often {
        let mut v = vec![0f32; BINS * BINS * BINS];
        let mut n = 0.0;
        for c in c {
            let [i, j, k] = Often::bin(c);
            // a colour is also a little of those next to it
            for (a, wa) in [(i.wrapping_sub(1), 0.25), (i, 0.5), (i + 1, 0.25)] {
                for (b, wb) in [(j.wrapping_sub(1), 0.25), (j, 0.5), (j + 1, 0.25)] {
                    for (d, wd) in [(k.wrapping_sub(1), 0.25), (k, 0.5), (k + 1, 0.25)] {
                        if a < BINS && b < BINS && d < BINS {
                            v[(a * BINS + b) * BINS + d] += wa * wb * wd;
                        }
                    }
                }
            }
            n += 1.0;
        }
        v.iter_mut().for_each(|v| *v = (*v + 0.002) / (n + 1.0));
        Often(v)
    }
    fn chance(&self, c: [f32; 3]) -> f32 {
        let [i, j, k] = Often::bin(c);
        self.0[(i * BINS + j) * BINS + k]
    }
}

/// A rough mask brought to the photo's own edges: within `r` pixels of its border every pixel goes to the side whose
/// colours it has, the border where the colours change most (a least cut). `known`: pixels that stay as they are.
fn tighten(c: &Colours, rough: &[bool], r: usize, known: Option<&[bool]>) -> Vec<bool> {
    let size = c.size;
    let not: Vec<bool> = rough.iter().map(|b| !b).collect();
    let (wide, tight) = (widest(&numbers(rough), size, r), widest(&numbers(&not), size, r));
    let band: Vec<usize> = (0..rough.len()).filter(|&i| wide[i] > 0.5 && tight[i] > 0.5 && known.is_none_or(|k| !k[i])).collect();
    let around = widest(&numbers(rough), size, r * 4);
    let thing = Often::of((0..rough.len()).filter(|&i| rough[i] && (tight[i] < 0.5 || known.is_some())).map(|i| c.lab[i]));
    let ground = Often::of((0..rough.len()).filter(|&i| !rough[i] && wide[i] < 0.5 && around[i] > 0.5).map(|i| c.lab[i]));
    let mut place = vec![u32::MAX; rough.len()];
    band.iter().enumerate().for_each(|(k, &i)| place[i] = k as u32);
    let [w, h] = size;
    // to the right, down, and the two slants: what parting two neighbours costs
    let next = |i: usize| {
        let (x, y) = (i % w, i / w);
        [(x + 1 < w).then_some(i + 1), (y + 1 < h).then_some(i + w), (x + 1 < w && y + 1 < h).then_some(i + w + 1), (x > 0 && y + 1 < h).then(|| i + w - 1)]
    };
    let (mut sum, mut n) = (0f64, 0f64);
    for &i in &band {
        for k in next(i).into_iter().flatten() {
            sum += f64::from(far(c.lab[i], c.lab[k]).powi(2));
            n += 1.0;
        }
    }
    let soft = (2.0 * sum / n.max(1.0)).max(1e-9) as f32;
    const PART: f32 = 12.0;
    const UNIT: f32 = 1000.0;
    let mut net = Net::new(band.len());
    for (k, &i) in band.iter().enumerate() {
        let mut to = ((thing.chance(c.lab[i]) / ground.chance(c.lab[i])).ln().clamp(-3.0, 3.0) * UNIT) as i32;
        for (d, j) in next(i).into_iter().enumerate() {
            let Some(j) = j else { continue };
            let cost = (PART * (-far(c.lab[i], c.lab[j]).powi(2) / soft).exp() * if d < 2 { 1.0 } else { std::f32::consts::FRAC_1_SQRT_2 } * UNIT) as i32;
            match place[j] {
                u32::MAX => to += if rough[j] { cost } else { -cost },
                q => net.join(k, q as usize, cost),
            }
        }
        // neighbours before it that are not in the band
        let (x, y) = (i % w, i / w);
        for (d, j) in [(x > 0).then(|| i - 1), (y > 0).then(|| i - w), (x > 0 && y > 0).then(|| i - w - 1), (x + 1 < w && y > 0).then(|| i - w + 1)].into_iter().enumerate() {
            let Some(j) = j.filter(|&j| place[j] == u32::MAX) else { continue };
            let cost = (PART * (-far(c.lab[i], c.lab[j]).powi(2) / soft).exp() * if d < 2 { 1.0 } else { std::f32::consts::FRAC_1_SQRT_2 } * UNIT) as i32;
            to += if rough[j] { cost } else { -cost };
        }
        net.pull[k] = to;
    }
    let side = net.cut();
    let mut on = rough.to_vec();
    band.iter().zip(side).for_each(|(&i, s)| on[i] = s);
    keep_large(&mut on, size);
    on
}

/// Without a network: the colours at the hints against those outside of the box, followed and brought to the edges a few
/// times over.
fn by_colour(c: &Colours, hints: &Hints) -> Vec<bool> {
    let [w, h] = c.size;
    let n = w * h;
    let share = |i: usize| [((i % w) as f64 + 0.5) / w as f64, ((i / w) as f64 + 0.5) / h as f64];
    let within = |i: usize, b: [f64; 4]| {
        let [x, y] = share(i);
        x > b[0] && x < b[2] && y > b[1] && y < b[3]
    };
    let close = |p: &[[f64; 2]], i: usize, r: f64| {
        let [x, y] = share(i);
        p.iter().any(|p| ((p[0] - x) * w as f64).hypot((p[1] - y) * h as f64) < r)
    };
    let r = w.max(h) as f64 / 60.0;
    let all = hints.around.unwrap_or([0.02, 0.02, 0.98, 0.98]);
    let known: Vec<bool> = (0..n).map(|i| !within(i, all) || close(&hints.on, i, r) || close(&hints.off, i, r)).collect();
    // to begin with: what is more like the points than like what is outside of the box
    let begun = Often::of((0..n).filter(|&i| if hints.on.is_empty() { within(i, all) } else { close(&hints.on, i, r) }).map(|i| c.lab[i]));
    let ground = Often::of((0..n).filter(|&i| !within(i, all) || close(&hints.off, i, r)).map(|i| c.lab[i]));
    let mut on: Vec<bool> = (0..n)
        .map(|i| if known[i] { within(i, all) && !close(&hints.off, i, r) } else { begun.chance(c.lab[i]) > ground.chance(c.lab[i]) })
        .collect();
    for _ in 0..5 {
        let new = tighten(c, &on, w.max(h) / 40, Some(&known));
        let turned = new.iter().zip(&on).filter(|(a, b)| a != b).count();
        on = new;
        if turned * 2000 < n {
            break;
        }
    }
    on
}

/// A net whose places each are pulled to one side and joined to up to eight others; [`Net::cut`] parts it where that costs
/// least (Dinic's search, over the eight joints a place of a picture has).
struct Net {
    /// Above 0: how strongly to the thing.
    pull: Vec<i32>,
    to: Vec<[u32; 8]>,
    left: Vec<[i32; 8]>,
    back: Vec<[u8; 8]>,
    used: Vec<u8>,
}
impl Net {
    fn new(n: usize) -> Net {
        Net { pull: vec![0; n], to: vec![[u32::MAX; 8]; n], left: vec![[0; 8]; n], back: vec![[0; 8]; n], used: vec![0; n] }
    }
    fn join(&mut self, a: usize, b: usize, cost: i32) {
        let (i, j) = (self.used[a] as usize, self.used[b] as usize);
        (self.to[a][i], self.left[a][i], self.back[a][i]) = (b as u32, cost, j as u8);
        (self.to[b][j], self.left[b][j], self.back[b][j]) = (a as u32, cost, i as u8);
        self.used[a] += 1;
        self.used[b] += 1;
    }
    /// The side of each place: true, the thing.
    fn cut(mut self) -> Vec<bool> {
        let n = self.pull.len();
        let mut give: Vec<i32> = self.pull.iter().map(|p| (*p).max(0)).collect();
        let mut take: Vec<i32> = self.pull.iter().map(|p| (-*p).max(0)).collect();
        let mut level = vec![u32::MAX; n];
        loop {
            level.fill(u32::MAX);
            let mut queue: Vec<u32> = (0..n as u32).filter(|&i| give[i as usize] > 0).collect();
            queue.iter().for_each(|&i| level[i as usize] = 0);
            let (mut k, mut end) = (0, false);
            while k < queue.len() {
                let i = queue[k] as usize;
                k += 1;
                end |= take[i] > 0;
                for e in 0..self.used[i] as usize {
                    let j = self.to[i][e] as usize;
                    if self.left[i][e] > 0 && level[j] == u32::MAX {
                        level[j] = level[i] + 1;
                        queue.push(j as u32);
                    }
                }
            }
            if !end {
                return level.iter().map(|l| *l != u32::MAX).collect();
            }
            let mut arc = vec![0u8; n];
            let mut path: Vec<(usize, usize)> = Vec::new();
            for s in 0..n {
                while give[s] > 0 {
                    // forward from the source along falling levels until something takes
                    path.clear();
                    let mut i = s;
                    let found = loop {
                        if take[i] > 0 {
                            break true;
                        }
                        let mut e = arc[i] as usize;
                        while e < self.used[i] as usize && !(self.left[i][e] > 0 && level[self.to[i][e] as usize] == level[i] + 1) {
                            e += 1;
                        }
                        arc[i] = e as u8;
                        if e < self.used[i] as usize {
                            path.push((i, e));
                            i = self.to[i][e] as usize;
                        } else {
                            let Some((p, _)) = path.pop() else { break false };
                            arc[p] += 1;
                            i = p;
                        }
                    };
                    if !found {
                        break;
                    }
                    let most = path.iter().map(|&(i, e)| self.left[i][e]).min().unwrap_or(i32::MAX).min(give[s]).min(take[i]);
                    give[s] -= most;
                    take[i] -= most;
                    for &(i, e) in &path {
                        self.left[i][e] -= most;
                        self.left[self.to[i][e] as usize][self.back[i][e] as usize] += most;
                    }
                }
            }
        }
    }
}

impl Mask {
    /// Looks at every place of the outline again, and says what is not known of it.
    fn judge(&mut self, c: &Colours, hints: &Hints) {
        self.tidy();
        let size @ [w, h] = self.size;
        let on: Vec<bool> = self.on.iter().map(|v| *v > 0.5).collect();
        let steps = c.steps(&on);
        // one place alone may err: what most near it say
        let mut seen = vec![0i8; w * h];
        steps.iter().for_each(|r| seen[r.at] = if r.step { 1 } else { -1 });
        let mut faint = vec![0f32; w * h];
        steps.iter().filter(|r| r.across < FAINT).for_each(|r| faint[r.at] = 1.0);
        self.faint = widest(&faint, size, 2).iter().map(|v| *v > 0.5).collect();
        let r = 7isize;
        let blind: Vec<usize> = steps
            .par_iter()
            .filter(|s| {
                let i = s.at;
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut sum = 0i32;
                for v in (y - r).max(0)..(y + r + 1).min(h as isize) {
                    for u in (x - r).max(0)..(x + r + 1).min(w as isize) {
                        sum += i32::from(seen[v as usize * w + u as usize]);
                    }
                }
                sum < 0
            })
            .map(|s| s.at)
            .collect();
        let part = blind.len() as f32 / steps.len().max(1) as f32;
        if !blind.is_empty() {
            let mut b = vec![0f32; w * h];
            blind.iter().for_each(|&i| b[i] = 1.0);
            self.blind = widest(&b, size, 3).iter().map(|v| *v > 0.5).collect();
        }
        let missed = hints.on.iter().map(|p| (p, true)).chain(hints.off.iter().map(|p| (p, false))).find(|(p, is)| {
            let (x, y) = (((p[0] * w as f64) as usize).min(w - 1), ((p[1] * h as f64) as usize).min(h - 1));
            on[y * w + x] != *is && !self.said.contains(&(y * w + x))
        });
        if self.lost.is_some() {
            return;
        }
        if let Some((p, is)) = missed {
            let at = self.place((p[1] * h as f64) as usize * w + (p[0] * w as f64) as usize);
            let (does, on) = if is { ("leaves out", "on") } else { ("takes in", "beside") };
            self.lost = Some(format!("what was found {does} the point {at}, which is said to be {on} the thing"));
        } else if part > 0.2 {
            self.lost = Some(format!("along {:.0} % of the outline found the photo shows no edge", 100.0 * part));
        } else if part > 0.03 {
            let at = self.place(blind[blind.len() / 2]);
            self.doubts.push(format!("along {:.0} % of its outline, about {at}, the photo shows no edge: nothing is measured there", 100.0 * part));
        }
    }

    /// A pixel's place in the photo itself.
    fn place(&self, i: usize) -> String {
        let at = |v: usize| ((v as f64 + 0.5) * self.scale).round();
        format!("({}, {})", at(i % self.size[0]), at(i / self.size[0]))
    }

    /// Why nothing can be measured by it; none: it can.
    pub fn unsure(&self) -> Option<String> {
        if self.lost.is_some() {
            return self.lost.clone();
        }
        let whole = self.on.iter().filter(|v| **v > 0.5).count();
        let most = self.open.iter().max_by_key(|o| o.px.len()).filter(|o| o.px.len() * 33 > whole)?;
        let part = 100.0 * most.px.len() as f32 / whole.max(1) as f32;
        Some(format!("whether {part:.0} % of it, at {}, is the thing or the ground does not show: that point under `on` or `off` says it", self.place(most.px[most.px.len() / 2] as usize)))
    }

    /// Parts that may be the thing or not go to where the thing as it is made lies: `own` is what it covers.
    pub fn settle(&mut self, own: &super::Outline) -> bool {
        let w = self.size[0];
        let open = std::mem::take(&mut self.open);
        if open.is_empty() {
            return false;
        }
        for o in open {
            let on = o.px.iter().filter(|&&i| own.covers(i as isize % w as isize, i as isize / w as isize)).count();
            let part = on as f32 / o.px.len() as f32;
            if (0.25..0.75).contains(&part) {
                self.open.push(o);
            } else {
                o.px.iter().for_each(|&i| self.on[i as usize] = if part > 0.5 { 1.0 } else { 0.0 });
            }
        }
        true
    }
}
