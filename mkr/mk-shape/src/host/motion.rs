//! A thing over time: the file run at every frame, and what came out differently from the first said in the fewest keys.
//!
//! A form that only moved gets places. One whose points moved gets shapes with weights: the few movements all its frames are
//! made of, found one at a time until no point of any frame is off by more than [`NEAR`]. Looks and lights get numbers.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use glam::{DVec3, DVec4, Vec3};
use mk_geo::Poly;
use mk_mat::cafe_colors::Colors;
use rayon::prelude::*;
use serde_json::Value as Json;

use super::source::Source;
use super::{Bench, INKS, Ink, Lamp, Thing};
use crate::forms::{Form, Place};

/// Metres a point may be off between what the file says and what the keys give.
const NEAR: f64 = 2e-5;
/// A form whose movement takes more shapes than this is not one that bends.
const MOST: usize = 96;
/// A group of more parts than this is one object.
const APART: usize = 64;

/// One object of a thing.
#[derive(Clone)]
pub struct Unit {
    pub name: String,
    pub place: Place,
    /// In its own frame.
    pub mesh: Arc<Poly>,
    pub angle: f64,
}

/// A form and its parts as one mesh in its own frame.
pub fn own(f: &Form) -> Arc<Poly> {
    if f.parts.is_empty() { f.mesh.clone() } else { Arc::new(f.whole().poly.clone()) }
}

/// The objects of a thing: every form one, a group's parts one each.
pub fn units(t: &Thing) -> Vec<Unit> {
    fn walk(f: &Form, outer: &Place, path: &str, angle: f64, out: &mut Vec<Unit>) {
        let place = f.place.within(outer);
        let name = match (path, f.name.as_str()) {
            ("", n) | (n, "") => n.to_owned(),
            (p, n) if n.starts_with(p) => n.to_owned(),
            (p, n) => format!("{p}_{n}"),
        };
        let group = f.mesh.faces.is_empty() && f.parts.len() <= APART;
        if group {
            for (i, p) in f.parts.iter().enumerate() {
                if p.name.is_empty() {
                    walk(p, &place, &format!("{name}{}", i + 1), angle, out);
                } else {
                    walk(p, &place, &name, angle, out);
                }
            }
        } else if !f.is_empty() {
            out.push(Unit { name, place, mesh: own(f), angle });
        }
    }
    let mut out = Vec::new();
    t.forms.iter().zip(&t.angles).for_each(|(f, a)| walk(f, &Place::default(), "", *a, &mut out));
    apart(out.iter_mut().map(|u| &mut u.name));
    out
}
/// Gives each a name of its own: a scene has one object of a name, and one made later takes its place. The first keeps its
/// name, the others get the next free number.
pub fn apart<'a>(names: impl Iterator<Item = &'a mut String>) {
    let names: Vec<&mut String> = names.collect();
    let mut taken: HashSet<String> = names.iter().map(|n| (**n).clone()).collect();
    let mut seen: HashMap<String, usize> = HashMap::new();
    for n in names {
        let Some(last) = seen.get_mut(n.as_str()) else {
            seen.insert(n.clone(), 1);
            continue;
        };
        *n = loop {
            *last += 1;
            let new = format!("{n}_{last}");
            if taken.insert(new.clone()) {
                break new;
            }
        };
    }
}

/// How a mesh bends: at frame f its points are `rest` + the sum of `weights[k][f]` * `shapes[k]`, every weight 0 to 1.
pub struct Bend {
    pub rest: Vec<DVec3>,
    pub shapes: Vec<Vec<Vec3>>,
    pub weights: Vec<Vec<f64>>,
}

#[derive(Default)]
pub struct Motion {
    /// By unit: where it is at every frame; `None`: it stays.
    pub places: Vec<Option<Vec<Place>>>,
    pub bends: Vec<Option<Bend>>,
    /// By paint and ink ([`INKS`]).
    pub inks: HashMap<(usize, usize), Vec<DVec4>>,
    pub lamps: Vec<Option<Vec<Lamp>>>,
}

/// What some moments in a row say, by thing; `None`: as the first moment has it at each of them. Most of what a file makes
/// stands still, and a film has thousands of moments.
struct Stretch {
    moments: usize,
    places: Vec<Option<Vec<Place>>>,
    /// By unit: how far each point is from the first moment's, when any is.
    bends: Vec<Option<Vec<Option<Arc<Vec<Vec3>>>>>>,
    inks: Vec<Option<Vec<DVec4>>>,
    /// By moment.
    lamps: Vec<Vec<Lamp>>,
}

/// The same numbers to the bit: -0 is not 0 here.
trait Same: Clone {
    fn same(&self, other: &Self) -> bool;
}
impl Same for DVec4 {
    fn same(&self, o: &Self) -> bool {
        self.to_array().map(f64::to_bits) == o.to_array().map(f64::to_bits)
    }
}
impl Same for Place {
    fn same(&self, o: &Self) -> bool {
        self.turn.to_array().map(f64::to_bits) == o.turn.to_array().map(f64::to_bits) && self.at.to_array().map(f64::to_bits) == o.at.to_array().map(f64::to_bits)
    }
}
impl<T> Same for Option<Arc<T>> {
    fn same(&self, o: &Self) -> bool {
        self.is_none() && o.is_none()
    }
}

/// Puts `x`, the `at`th moment of `n`, into a column that is made when something first differs from `base`.
fn put<T: Same>(column: &mut Option<Vec<T>>, base: &T, x: T, at: usize, n: usize) {
    match column {
        Some(c) => c.push(x),
        None if x.same(base) => {}
        None => {
            let mut c = Vec::with_capacity(n);
            c.resize(at, base.clone());
            c.push(x);
            *column = Some(c);
        }
    }
}

/// A column over all the stretches; `None`: it is `base` at every moment.
fn whole<T: Clone>(all: &[Stretch], of: impl Fn(&Stretch) -> &Option<Vec<T>>, base: &T) -> Option<Vec<T>> {
    all.iter().any(|s| of(s).is_some()).then(|| {
        let mut out = Vec::with_capacity(all.iter().map(|s| s.moments).sum());
        for s in all {
            match of(s) {
                Some(c) => out.extend_from_slice(c),
                None => out.resize(out.len() + s.moments, base.clone()),
            }
        }
        out
    })
}

/// Everything a run needs beside the time.
pub struct Setting<'a> {
    pub source: &'a Source,
    pub sets: &'a [(String, Json)],
    pub colors: &'a Colors,
    pub given: &'a HashMap<String, Json>,
}

/// Runs the file at each of `times` (seconds), on every core.
pub fn sample(s: &Setting, first: &Thing, times: &[f64]) -> Result<Motion> {
    let base = units(first);
    let chunk = times.len().div_ceil(rayon::current_num_threads()).max(8);
    // colours stay on their thread: each gets a copy
    let mut jobs: Vec<(&[f64], Colors)> = times.chunks(chunk).map(|t| (t, s.colors.clone())).collect();
    let (source, sets, given) = (s.source, s.sets, s.given);
    let flat = |i: &Option<Ink>| match i {
        Some(Ink::Flat(v)) => Some(*v),
        _ => None,
    };
    let all: Vec<Stretch> = jobs.par_drain(..).map(|(times, colors)| -> Result<Stretch> {
        let mut bench = Bench::new(colors, source.home.clone());
        bench.shape.given.clone_from(given);
        // what each unit's mesh was last, and what it came to
        let mut last: Vec<Option<(Arc<Poly>, Option<Arc<Vec<Vec3>>>)>> = vec![None; base.len()];
        let n = times.len();
        let mut out = Stretch {
            moments: n,
            places: vec![None; base.len()],
            bends: vec![None; base.len()],
            inks: vec![None; first.paints.len() * INKS.len()],
            lamps: Vec::with_capacity(if first.lamps.is_empty() { 0 } else { n }),
        };
        for (at, &t) in times.iter().enumerate() {
            let made = bench.run(&source.text, &source.file, sets, t).map_err(|e| anyhow!("at {t:.3} s: {e}"))?;
            let now = units(&made.thing);
            if now.len() != base.len() || made.thing.paints.len() != first.paints.len() || made.thing.lamps.len() != first.lamps.len() {
                bail!("{}: at {t:.3} s it has {} forms, {} paints and {} lights, at the start {}, {} and {}: what is there may move, not come and go \
                       (make it small, or paint it with alpha)", source.file, now.len(), made.thing.paints.len(), made.thing.lamps.len(), base.len(), first.paints.len(), first.lamps.len());
            }
            for (i, ((u, b), last)) in now.iter().zip(&base).zip(&mut last).enumerate() {
                put(&mut out.places[i], &b.place, u.place, at, n);
                if let Some((m, off)) = last
                    && Arc::ptr_eq(m, &u.mesh)
                {
                    put(&mut out.bends[i], &None, off.clone(), at, n);
                    continue;
                }
                if u.mesh.v.len() != b.mesh.v.len() || u.mesh.faces.flat != b.mesh.faces.flat {
                    bail!("{}: {} has {} points at {t:.3} s and {} at the start: a form that changes over time keeps its points and faces \
                           (move, turn, warp or bend it; do not cut it anew)", source.file, u.name, u.mesh.v.len(), b.mesh.v.len());
                }
                let far = u.mesh.v.iter().zip(&b.mesh.v).any(|(a, b)| a.distance_squared(*b) > 1e-14);
                let off = far.then(|| Arc::new(u.mesh.v.iter().zip(&b.mesh.v).map(|(a, b)| (*a - *b).as_vec3()).collect::<Vec<_>>()));
                *last = Some((u.mesh.clone(), off.clone()));
                put(&mut out.bends[i], &None, off, at, n);
            }
            let was = first.paints.iter().flat_map(|p| &p.inks);
            for ((is, was), column) in made.thing.paints.iter().flat_map(|p| &p.inks).zip(was).zip(&mut out.inks) {
                if let Some(v) = flat(was) {
                    put(column, &v, flat(is).unwrap_or(v), at, n);
                }
            }
            if !first.lamps.is_empty() {
                out.lamps.push(made.thing.lamps);
            }
        }
        Ok(out)
    }).collect::<Result<_>>()?;

    let near = |a: &Place, b: &Place| a.at.distance(b.at) < 1e-7 && a.turn.dot(b.turn).abs() > 1.0 - 1e-13;
    let mut out = Motion::default();
    for (i, b) in base.iter().enumerate() {
        let moves = whole(&all, |s| &s.places[i], &b.place).filter(|p| p.iter().any(|p| !near(p, &b.place)));
        out.places.push(moves.map(|mut p| {
            // q and -q are one turn: take the one nearer to the frame before
            for k in 1..p.len() {
                if p[k].turn.dot(p[k - 1].turn) < 0.0 {
                    p[k].turn = -p[k].turn;
                }
            }
            p
        }));
        out.bends.push(match whole(&all, |s| &s.bends[i], &None) {
            None => None,
            Some(off) => Some(bend(&b.mesh.v, &off).ok_or_else(|| {
                anyhow!("{}: {} moves in more than {MOST} ways of its own: as a thing that bends it is too wild", source.file, b.name)
            })?),
        });
    }
    for (p, paint) in first.paints.iter().enumerate() {
        for k in 0..INKS.len() {
            let Some(Ink::Flat(v)) = paint.inks[k] else { continue };
            let Some(line) = whole(&all, |s| &s.inks[p * INKS.len() + k], &v) else { continue };
            if line.iter().any(|x| (*x - v).abs().max_element() > 1e-6) {
                out.inks.insert((p, k), line);
            }
        }
    }
    for (i, l) in first.lamps.iter().enumerate() {
        let of = || all.iter().flat_map(|s| &s.lamps).map(|m| &m[i]);
        out.lamps.push(of().any(|m| m != l).then(|| of().cloned().collect()));
    }
    Ok(out)
}

/// The shapes a mesh's frames are made of: the frame farthest from what the shapes so far can say gives the next.
fn bend(rest: &[DVec3], off: &[Option<Arc<Vec<Vec3>>>]) -> Option<Bend> {
    let n = rest.len();
    let mut left: Vec<Vec<Vec3>> = off.par_iter().map(|o| o.as_deref().cloned().unwrap_or_default()).collect();
    let (mut shapes, mut weights): (Vec<Vec<Vec3>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
    loop {
        let (worst, far) = left.par_iter().enumerate()
            .map(|(i, v)| (i, v.iter().map(|d| d.length_squared()).fold(0.0f32, f32::max)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if (far as f64).sqrt() < NEAR {
            break;
        }
        if shapes.len() == MOST {
            return None;
        }
        let long = left[worst].iter().map(|d| d.length_squared() as f64).sum::<f64>().sqrt();
        let shape: Vec<Vec3> = left[worst].iter().map(|d| (d.as_dvec3() / long).as_vec3()).collect();
        weights.push(left.par_iter_mut().map(|v| {
            if v.is_empty() {
                return 0.0;
            }
            let w: f64 = v.iter().zip(&shape).map(|(d, s)| d.dot(*s) as f64).sum();
            v.iter_mut().zip(&shape).for_each(|(d, s)| *d -= *s * w as f32);
            w
        }).collect());
        shapes.push(shape);
    }
    // a slider runs from 0 to 1
    let mut at = rest.to_vec();
    for (s, w) in shapes.iter_mut().zip(&mut weights) {
        let (lo, hi) = w.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
        let span = (hi - lo).max(1e-12);
        (0..n).for_each(|i| at[i] += s[i].as_dvec3() * lo);
        s.iter_mut().for_each(|d| *d *= span as f32);
        w.iter_mut().for_each(|x| *x = (*x - lo) / span);
    }
    Some(Bend { rest: at, shapes, weights })
}

/// The fewest of the values that, joined by lines, stay within `near` of all of them. `v[i]`: N numbers at frame i.
pub fn thin<const N: usize>(v: &[[f64; N]], near: f64) -> Vec<usize> {
    let mut keep = vec![0];
    if v.len() < 2 {
        return keep;
    }
    let mut from = 0;
    while from + 1 < v.len() {
        // the slopes that pass every value since `from` closely enough
        let (mut lo, mut hi) = ([f64::NEG_INFINITY; N], [f64::INFINITY; N]);
        let mut good = from + 1;
        for i in from + 1..v.len() {
            let d = (i - from) as f64;
            let slope: [f64; N] = std::array::from_fn(|k| (v[i][k] - v[from][k]) / d);
            if (0..N).all(|k| slope[k] >= lo[k] - 1e-15 && slope[k] <= hi[k] + 1e-15) {
                good = i;
            }
            for k in 0..N {
                lo[k] = lo[k].max(slope[k] - near / d);
                hi[k] = hi[k].min(slope[k] + near / d);
            }
            if (0..N).any(|k| lo[k] > hi[k]) {
                break;
            }
        }
        keep.push(good);
        from = good;
    }
    // what never moves needs one key
    if keep.len() == 2 && (0..N).all(|k| (v[0][k] - v[keep[1]][k]).abs() <= near) {
        keep.pop();
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the keys give back is what the file said: a bend found from its frames, and lines through few of many values.
    #[test]
    fn keys_say_what_the_frames_said() {
        let rest: Vec<DVec3> = (0..40).map(|i| DVec3::new(0.0, 0.0, i as f64 * 0.01)).collect();
        let frames: Vec<Vec<Vec3>> = (0..50).map(|f| {
            let a = 0.4 * (f as f64 * 0.2).sin();
            rest.iter().map(|p| (glam::DQuat::from_rotation_x(a * p.z / 0.4) * *p - *p).as_vec3()).collect()
        }).collect();
        let off: Vec<_> = frames.iter().map(|f| Some(Arc::new(f.clone()))).collect();
        let b = bend(&rest, &off).expect("a sway is few shapes");
        assert!(b.shapes.len() <= 4, "{} shapes", b.shapes.len());
        for (f, off) in frames.iter().enumerate() {
            for (i, d) in off.iter().enumerate() {
                let p = b.rest[i] + b.shapes.iter().zip(&b.weights).map(|(s, w)| s[i].as_dvec3() * w[f]).sum::<DVec3>();
                assert!(p.distance(rest[i] + d.as_dvec3()) < 3e-5);
            }
        }

        let v: Vec<[f64; 1]> = (0..100).map(|i| [if i < 50 { i as f64 } else { 50.0 }]).collect();
        assert_eq!(thin(&v, 1e-6), [0, 50, 99]);
        let v: Vec<[f64; 2]> = (0..200).map(|i| [(i as f64 * 0.05).sin(), (i as f64 * 0.03).cos()]).collect();
        let k = thin(&v, 1e-2);
        // 31 is the fewest there are
        assert_eq!(k.len(), 31);
        for w in k.windows(2) {
            for i in w[0]..=w[1] {
                let t = (i - w[0]) as f64 / (w[1] - w[0]) as f64;
                (0..2).for_each(|c| assert!((v[w[0]][c] + (v[w[1]][c] - v[w[0]][c]) * t - v[i][c]).abs() <= 1e-2 + 1e-12));
            }
        }
    }
}
