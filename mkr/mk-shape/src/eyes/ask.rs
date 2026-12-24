//! What a shape file's checks ask of a look. Forms by name; a name that is not there is an `Err` that offers the nearest.
use anyhow::{Result, anyhow, ensure};
use glam::{DVec2, DVec3, Vec3};

use super::body::Rim;
use super::depth::Depth;
use super::wall::spread;
use super::{Look, Placed, View, length, meet, place, tree};

/// The room between two forms.
#[derive(Clone, Copy, Debug)]
pub struct Gap {
    /// The least distance; of two that touch the widest opening between them (what a finger goes through); of two that
    /// touch and leave no opening the depth one stands in the other, below zero.
    pub room: f64,
    /// They touch or go into each other.
    pub meet: bool,
    pub at: DVec3,
}

/// Whether a thing stays up.
#[derive(Clone, Debug)]
pub struct Stands {
    pub holds: bool,
    /// How far its weight is inside what it stands on (below zero: outside).
    pub margin: f64,
    /// The angle it can be tipped by before it falls, degrees.
    pub tips: f64,
    pub weight: DVec3,
    pub says: String,
}

/// The thinnest place of a form.
#[derive(Clone, Copy, Debug)]
pub struct Thin {
    pub least: f64,
    pub usual: f64,
    pub at: DVec3,
}

impl Look {
    fn need(&self, name: &str) -> Result<&Placed> {
        self.find(name).ok_or_else(|| {
            let mut names: Vec<&str> = self.forms.iter().map(|f| f.name.as_str()).collect();
            names.sort_by_key(|n| edits(n, name));
            match names.first() {
                Some(n) if edits(n, name) <= 1 + name.len() / 3 => anyhow!("there is no form {name:?}: did you mean {n:?}?"),
                _ => anyhow!("there is no form {name:?} (there are {})", names.join(", ")),
            }
        })
    }

    fn two(&self, a: &str, b: &str) -> Result<(usize, usize)> {
        let at = |f: &Placed| self.forms.iter().position(|g| std::ptr::eq(f, g)).expect("a form of this look");
        let (i, j) = (at(self.need(a)?), at(self.need(b)?));
        ensure!(i != j, "{a:?} and {b:?} are one form");
        for k in [i, j] {
            ensure!(!self.forms[k].body.tri.is_empty(), "{} has no faces", self.forms[k].name);
        }
        Ok((i, j))
    }

    pub fn size(&self, name: &str) -> Result<DVec3> {
        Ok(self.need(name)?.size())
    }

    pub fn gap(&self, a: &str, b: &str) -> Result<Gap> {
        let (i, j) = self.two(a, b)?;
        let (p, q) = (&self.forms[i], &self.forms[j]);
        let far = tree::least(&p.body.tree, &q.body.tree, &meet::pose(p, q), f32::INFINITY, &|_, _| false).map_or(0.0, |l| l.0);
        let m = meet::meet(&self.forms, i, j, 1e-6, 1.0001 * far as f64 + 1e-6).ok_or_else(|| anyhow!("{a} and {b}: no distance"))?;
        if m.gap > 1e-6 {
            return Ok(Gap { room: if m.inside.is_some() { -m.gap } else { m.gap }, meet: m.inside.is_some(), at: m.at });
        }
        let open = self.opening(i, j).or_else(|| self.opening(j, i));
        Ok(match open {
            Some((d, at)) => Gap { room: d, meet: true, at },
            None => Gap { room: -m.sunk, meet: true, at: if m.sunk > 0.0 { m.sunk_at } else { m.at } },
        })
    }

    /// The widest way across free space from one form to the other.
    fn opening(&self, i: usize, j: usize) -> Option<(f64, DVec3)> {
        let (a, b) = (&self.forms[i], &self.forms[j]);
        let p = meet::pose(b, a);
        let mut best: Option<(f32, Vec3)> = None;
        for (f, x) in spread(&a.body, 512) {
            let q = p.at(x);
            let Some((_, near, d)) = b.body.tree.nearest(q, f32::INFINITY) else { continue };
            if d < 1e-5 || best.is_some_and(|o| d <= o.0) {
                continue;
            }
            let to = (near - q) / d;
            if to.dot(p.r * a.body.normal(f)) < 0.5 || (b.body.solid() && b.body.holds(q)) {
                continue;
            }
            // nothing of the form itself is in the way
            let own = p.r.transpose() * to;
            if a.body.tree.ray(x + own * 1e-5, own, 1e-5, d - 2e-5, &|_| true).is_none() {
                best = Some((d, (q + near) / 2.0));
            }
        }
        best.map(|(d, at)| (d as f64, b.world(at)))
    }

    /// The least distance of a point from a form's surface; below zero inside it.
    pub fn distance(&self, p: DVec3, form: &str) -> Result<f64> {
        let f = self.need(form)?;
        let q = f.local(p);
        let (_, _, d) = f.body.tree.nearest(q, f32::INFINITY).ok_or_else(|| anyhow!("{form} has no faces"))?;
        Ok(if f.body.solid() && f.body.holds(q) { -d as f64 } else { d as f64 })
    }

    /// No farther apart than `within` (metres).
    pub fn touches(&self, a: &str, b: &str, within: f64) -> Result<bool> {
        let (i, j) = self.two(a, b)?;
        Ok(meet::meet(&self.forms, i, j, within.max(1e-6), within.max(1e-6)).is_some())
    }

    /// The share of a's surface that lies in b: 1 is wholly inside.
    pub fn inside(&self, a: &str, b: &str) -> Result<f64> {
        let (i, j) = self.two(a, b)?;
        let (a, b) = (&self.forms[i], &self.forms[j]);
        ensure!(b.body.solid(), "{} is an open surface: nothing is inside it", b.name);
        let p = meet::pose(b, a);
        let all = spread(&a.body, 400);
        Ok(all.iter().filter(|x| b.body.holds(p.at(x.1))).count() as f64 / all.len().max(1) as f64)
    }

    /// The volume two forms share, cubic metres.
    pub fn overlap(&self, a: &str, b: &str) -> Result<f64> {
        let (i, j) = self.two(a, b)?;
        for k in [i, j] {
            ensure!(self.forms[k].body.solid(), "{} is an open surface: it has no volume", self.forms[k].name);
        }
        Ok(meet::overlap(&self.forms[i], &self.forms[j]).map_or(0.0, |v| v.0))
    }

    pub fn thickness(&self, form: &str) -> Result<Thin> {
        let f = self.need(form)?;
        let w = f.body.wall().ok_or_else(|| anyhow!("{form} has no thickness: it is an open surface"))?;
        Ok(Thin { least: w.least as f64, usual: w.usual as f64, at: f.world(w.at) })
    }

    /// How much of what a form shows from a side is seen past the others: 0 to 1.
    pub fn visible(&self, form: &str, from: &View) -> Result<f64> {
        let f = self.need(form)?;
        let i = self.forms.iter().position(|g| std::ptr::eq(f, g)).expect("a form of this look");
        let (lo, hi) = self.frame();
        let v = if from.height == 1.0 && from.centre == DVec3::ZERO { from.framing(lo, hi) } else { *from };
        let d = Depth::draw(self, &v, [256, 256]);
        ensure!(d.alone[i] > 0, "{form} is not in that picture, or smaller than a pixel of it");
        Ok(d.seen(i) as f64 / d.alone[i] as f64)
    }

    /// Whether the whole thing (none), or one form with nothing under it but the ground, stays up on its lowest points.
    pub fn stands(&self, form: Option<&str>) -> Result<Stands> {
        let own: Vec<&Placed> = match form {
            Some(n) => vec![self.need(n)?],
            None => self.forms.iter().filter(|f| !f.body.tri.is_empty()).collect(),
        };
        let name = form.unwrap_or("it");
        // weight by volume; what has none counts by its surface as if a millimetre thick
        let (mut sum, mut at) = (0.0, DVec3::ZERO);
        for f in &own {
            for p in &f.body.pieces {
                let w = if p.closed && !p.sheet { p.volume.abs() as f64 } else { p.area as f64 * 1e-3 };
                sum += w;
                at += f.world(p.mid) * w;
            }
        }
        ensure!(sum > 0.0, "{name} has no faces to stand on");
        at /= sum;
        let floor = own.iter().map(|f| f.lo.z).fold(f64::INFINITY, f64::min);
        let tall = own.iter().map(|f| f.hi.z).fold(floor, f64::max) - floor;
        let room = (2e-3 * tall).clamp(1e-5, 5e-4);
        let mut feet: Vec<DVec2> = own.iter().filter(|f| f.lo.z < floor + room).flat_map(|f| f.body.v.iter().map(|&v| f.world(v))).filter(|p| p.z < floor + room).map(|p| p.truncate()).collect();
        let hull = hull(&mut feet);
        let c = at.truncate();
        let n = hull.len();
        let margin = if n < 3 {
            // a point or an edge: it stands only in theory
            -hull.iter().map(|p| p.distance(c)).fold(f64::INFINITY, f64::min).max(1e-6)
        } else {
            (0..n).map(|i| (hull[(i + 1) % n] - hull[i]).normalize().perp_dot(c - hull[i])).fold(f64::INFINITY, f64::min)
        };
        let high = (at.z - floor).max(1e-9);
        let tips = (margin / high).atan().to_degrees();
        let on = place((hull.iter().sum::<DVec2>() / n.max(1) as f64).extend(floor));
        let says = if n < 3 {
            format!("{name} stands on {} at {on}: it falls", if n < 2 { "a point" } else { "an edge" })
        } else if margin < 0.0 {
            format!("{name} falls over: its weight is {} outside its feet, above {}", length(margin), place(c.extend(floor)))
        } else {
            format!("{name} stands, its weight {} inside its feet; it falls when tipped {tips:.0} degrees", length(margin))
        };
        Ok(Stands { holds: margin > 0.0, margin, tips, weight: at, says })
    }

    /// Where a form goes through itself (one of its pieces, not two of them), if it does. Slow on big forms, so no report
    /// looks for it unasked.
    pub fn crosses_itself(&self, form: &str) -> Result<Option<DVec3>> {
        let f = self.need(form)?;
        Ok(meet::folds(&f.body).map(|p| f.world(p)))
    }

    /// Holes and open ends of a form: what a cut or a missing face left.
    pub fn open(&self, form: &str) -> Result<usize> {
        Ok(self.need(form)?.body.loops.iter().filter(|l| matches!(l.rim, Rim::Hole | Rim::End)).count())
    }
}

/// The corners round some points, counter-clockwise.
fn hull(p: &mut Vec<DVec2>) -> Vec<DVec2> {
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup_by(|a, b| a.distance(*b) < 1e-7);
    if p.len() < 3 {
        return p.clone();
    }
    let half = |it: &mut dyn Iterator<Item = DVec2>| {
        let mut h: Vec<DVec2> = Vec::new();
        for q in it {
            while h.len() > 1 && (h[h.len() - 1] - h[h.len() - 2]).perp_dot(q - h[h.len() - 1]) <= 1e-14 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
        h
    };
    let mut h = half(&mut p.iter().copied());
    h.extend(half(&mut p.iter().rev().copied()));
    h
}

/// Letters to change to make one word of the other.
fn edits(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut last = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let now = (last + (x != *y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
            last = row[j + 1];
            row[j + 1] = now;
        }
    }
    row[b.len()]
}
