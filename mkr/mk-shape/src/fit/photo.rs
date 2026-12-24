//! What is asked: photos with what is known about them, and that made ready to be compared with.
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use super::near::{Near, Spot, of_mask};
use crate::eyes::{Hints, Look, Mask, Small, shrunk};
use crate::host::Thing;
use glam::DVec3;

/// A reference photo.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Photo {
    pub path: PathBuf,
    /// A picture of what is the thing (white, or by its alpha), where the photo itself does not tell.
    pub mask: Option<PathBuf>,
    /// The side it was taken from, roughly: front, back, left, right, top, bottom, or a direction to the viewer `x,y,z`.
    pub side: Option<String>,
    /// The height of the picture in degrees; 0: a drawing, no perspective. None: found.
    pub lens: Option<f64>,
    /// Named places: `"handle top"` is at these pixels of the photo.
    pub points: Vec<Point>,
    /// Where the thing is, for a photo whose ground does not tell: pixels on it, pixels beside it, and a box round it (left,
    /// top, right, bottom).
    pub on: Vec<[f64; 2]>,
    pub off: Vec<[f64; 2]>,
    pub around: Option<[f64; 4]>,
    /// Forms the photo or its mask does not show, by name or by what their names begin with (`cord`, `spoke`): a comparison
    /// leaves them out.
    pub leave: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Point {
    /// A form and `top`, `bottom`, `left` (-x), `right`, `front` (-y), `back` or `middle`; or a use point's name.
    pub what: String,
    pub at: [f64; 2],
}
/// A size that is known, metres.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Size {
    /// A form; empty: the whole thing.
    #[serde(default)]
    pub of: String,
    /// `width` (x), `depth` (y) or `height` (z).
    pub along: String,
    pub metres: f64,
}

/// A photo at one size of picture.
#[derive(Debug)]
pub struct Level {
    pub size: [usize; 2],
    pub near: Near,
    /// Some of its outline's spots, evenly.
    pub some: Vec<Spot>,
    pub frame: [[f32; 2]; 2],
    /// Edges within the thing; none where the photo shows none.
    pub inner: Near,
}
#[derive(Debug)]
pub struct Ready {
    pub mask: Mask,
    pub levels: Vec<Level>,
    /// Named points in parts of the picture's height, from its left upper corner.
    pub points: Vec<(String, [f64; 2])>,
}
pub const ROUGH: usize = 0;
pub const MIDDLE: usize = 1;
pub const FINE: usize = 2;
const ROWS: [usize; 3] = [64, 128, 384];

/// Every so many-th, `n` at most.
pub fn some<T: Copy>(v: &[T], n: usize) -> Vec<T> {
    let m = v.len().min(n);
    (0..m).map(|i| v[i * v.len() / m]).collect()
}

impl Photo {
    pub fn name(&self) -> String {
        self.path.file_name().map_or_else(|| "photo".into(), |n| n.to_string_lossy().into_owned())
    }
    pub fn ready(&self) -> Result<Ready> {
        let photo = Small::open(&self.path)?;
        let mask = match &self.mask {
            Some(m) => Mask::read(m)?,
            None => {
                let [w, h] = photo.whole.map(|s| s as f64);
                let share = |p: &[f64; 2]| [p[0] / w, p[1] / h];
                let within = |p: &[f64; 2]| p.iter().all(|v| (0.0..=1.0).contains(v));
                let hints = Hints {
                    on: self.on.iter().map(share).collect(),
                    off: self.off.iter().map(share).collect(),
                    around: self.around.map(|b| [b[0] / w, b[1] / h, b[2] / w, b[3] / h]),
                };
                ensure!(hints.on.iter().chain(&hints.off).all(within), "{}: a point of `on` or `off` is outside of the picture ({w} x {h})", self.name());
                Mask::seen(&self.path, &photo, &hints)?
            }
        };
        self.with(mask, &photo)
    }
    /// With a mask at hand.
    pub(crate) fn with(&self, mask: Mask, photo: &Small) -> Result<Ready> {
        self.of(mask, Some((photo.grey(), photo.size)), photo.whole)
    }
    /// From a mask at hand; `grey`: the photo's brightness and its size; `size`: what the points are measured in.
    pub fn of(&self, mask: Mask, grey: Option<(Vec<f32>, [usize; 2])>, size: [usize; 2]) -> Result<Ready> {
        if let Some(s) = &self.side {
            // a thing has four corners, and a photo laid on the wrong one gives a number all the same
            ensure!(s != "corner", "{}: which corner? Leave `side` out, or give the direction to the viewer: \"-1,-1,0.3\" is from the front left, a little above", self.name());
            crate::host::draw::view(s).with_context(|| self.name())?;
        }
        let [w, h] = size.map(|s| s as f64);
        for p in &self.points {
            ensure!((0.0..=w).contains(&p.at[0]) && (0.0..=h).contains(&p.at[1]), "{}: the point {:?} is outside of the picture ({w} x {h})", self.name(), p.what);
        }
        let mut levels = Vec::new();
        for rows in ROWS {
            let m = mask.rows(rows.min(mask.size[1]));
            let (spots, frame) = of_mask(&m.on, m.size);
            let frame = frame.with_context(|| format!("{}: its outline is empty", self.name()))?;
            ensure!(spots.len() > 8, "{}: the picture's border cuts nearly all of the outline", self.name());
            let inner = grey.as_ref().map_or_else(Vec::new, |(g, size)| {
                // a photo smaller than that is stretched by what is next
                let g: Vec<f32> = if m.size[0] <= size[0] && m.size[1] <= size[1] {
                    shrunk::<1>(g.as_chunks().0, *size, m.size).into_iter().map(|[v]| v).collect()
                } else {
                    (0..m.size[0] * m.size[1]).map(|i| g[(i / m.size[0] * size[1] / m.size[1]) * size[0] + i % m.size[0] * size[0] / m.size[0]]).collect()
                };
                inner(&g, &m.on, m.size)
            });
            levels.push(Level { size: m.size, some: some(&spots, 300), near: Near::new(spots, m.size), frame, inner: Near::new(inner, m.size) });
        }
        Ok(Ready { mask, levels, points: self.points.iter().map(|p| (p.what.clone(), p.at.map(|v| v / h))).collect() })
    }
}

/// The ridges of a picture's changes in brightness, well inside of the mask. An edge has two sides: a spot each.
fn inner(g: &[f32], on: &[f32], [w, h]: [usize; 2]) -> Vec<Spot> {
    let at = |x: usize, y: usize| g[y * w + x];
    let mut d = vec![[0f32; 3]; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1);
            d[y * w + x] = [gx / 8.0, gy / 8.0, gx.hypot(gy) / 8.0];
        }
    }
    let deep = 3usize;
    let mut out = Vec::new();
    for y in deep + 1..h - deep - 1 {
        for x in deep + 1..w - deep - 1 {
            let [gx, gy, m] = d[y * w + x];
            if m < 0.02 || [(x - deep, y), (x + deep, y), (x, y - deep), (x, y + deep)].iter().any(|&(a, b)| on[b * w + a] < 0.99) {
                continue;
            }
            let n = [gx / (8.0 * m).max(1e-9) * 8.0, gy / (8.0 * m).max(1e-9) * 8.0];
            let (a, b) = if n[0].abs() > n[1].abs() { (d[y * w + x - 1][2], d[y * w + x + 1][2]) } else { (d[(y - 1) * w + x][2], d[(y + 1) * w + x][2]) };
            if m < a || m <= b {
                continue;
            }
            let along = if n[0].abs() > n[1].abs() { 0 } else { 1 };
            let mut p = [x as f32 + 0.5, y as f32 + 0.5];
            let curve = a - 2.0 * m + b;
            if curve < -1e-9 {
                p[along] += (0.5 * (a - b) / curve).clamp(-0.5, 0.5);
            }
            out.push(Spot { at: p, out: n, form: 0, ends: [0; 2], t: 0.0 });
            out.push(Spot { at: p, out: [-n[0], -n[1]], form: 0, ends: [0; 2], t: 0.0 });
        }
    }
    out
}

/// Whether a form is called so or is a part of one that is.
fn under(name: &str, of: &str) -> bool {
    name.strip_prefix(of).is_some_and(|r| r.is_empty() || r.starts_with('/'))
}

/// The whole name of a form that is asked for: its own, or a part's last names (`button` of `dial/button`) when only one is
/// called so.
fn named<'a>(look: &'a Look, of: &'a str) -> Option<&'a str> {
    if look.forms.iter().any(|f| under(&f.name, of)) {
        return Some(of);
    }
    let mut found = None;
    for f in &look.forms {
        for (i, _) in f.name.match_indices('/').filter(|(i, _)| under(&f.name[i + 1..], of)) {
            let whole = &f.name[..i + 1 + of.len()];
            if found.is_some_and(|w| w != whole) {
                return None;
            }
            found = Some(whole);
        }
    }
    found
}

/// The box of a form and all under it, or of the thing.
fn frame(look: &Look, of: &str) -> Option<(DVec3, DVec3)> {
    if of.is_empty() {
        return Some(look.frame());
    }
    let of = named(look, of)?;
    let mut own = look.forms.iter().filter(|f| under(&f.name, of)).map(|f| (f.lo, f.hi));
    let first = own.next()?;
    Some(own.fold(first, |a, b| (a.0.min(b.0), a.1.max(b.1))))
}

impl Size {
    fn axis(&self) -> Option<usize> {
        ["width", "depth", "height"].iter().position(|a| *a == self.along)
    }
    pub fn check(&self, look: &Look) -> Result<()> {
        ensure!(self.axis().is_some(), "a size is along width (x), depth (y) or height (z), not {:?}", self.along);
        ensure!(self.metres > 0.0, "a size is above zero");
        ensure!(frame(look, &self.of).is_some(), "no form {:?}: {}", self.of, names(look));
        Ok(())
    }
    pub fn of(&self, look: &Look) -> Option<f64> {
        let (lo, hi) = frame(look, &self.of)?;
        Some((hi - lo)[self.axis()?])
    }
}
fn names(look: &Look) -> String {
    look.forms.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ")
}

/// Where a named point is on the thing.
pub fn point(look: &Look, thing: &Thing, what: &str) -> Result<DVec3> {
    let used = thing.uses.values().filter_map(|l| l.as_array()).flatten().find(|u| u["name"] == what);
    if let Some(p) = used.and_then(|u| u["point"].as_array()) {
        return Ok(DVec3::from_array(std::array::from_fn(|i| p.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0))));
    }
    let (of, spot) = what.rsplit_once(' ').unwrap_or(("", what));
    let (lo, hi) = frame(look, of).with_context(|| format!("no form {of:?} for the point {what:?}: {}", names(look)))?;
    let way = match spot {
        "middle" => return Ok((lo + hi) / 2.0),
        "top" => DVec3::Z,
        "bottom" => DVec3::NEG_Z,
        "left" => DVec3::NEG_X,
        "right" => DVec3::X,
        "front" => DVec3::NEG_Y,
        "back" => DVec3::Y,
        _ => anyhow::bail!("the point {what:?} is no use point and does not end in top, bottom, left, right, front, back or middle"),
    };
    let of = if of.is_empty() { of } else { named(look, of).expect("it has a box") };
    let own = look.forms.iter().filter(|f| of.is_empty() || under(&f.name, of));
    let mut all: Vec<(f64, DVec3)> = own.flat_map(|f| f.body.v.iter().map(|v| f.turn * v.as_dvec3() + f.at)).map(|p| (p.dot(way), p)).collect();
    let most = all.iter().map(|p| p.0).fold(f64::MIN, f64::max);
    all.retain(|p| p.0 > most - 1e-3 * (hi - lo).length());
    Ok(all.iter().map(|p| p.1).sum::<DVec3>() / all.len().max(1) as f64)
}
