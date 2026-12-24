//! Parameters that need no run of the file. Where one moves every point of the thing along a straight line (a size, a
//! scale, a move, a width), the thing for any of its values is the thing of one run with its points moved, which takes a
//! thousandth of the time of a run full of cuts. Nothing in the file says so: it is learned from a few runs, over the
//! whole range, by itself and with the others, and held against runs it was not learned from.
use std::sync::Arc;

use glam::{DMat3, DVec3, Vec3};
use serde_json::Value as Json;

use super::crew::{Crew, Made};
use super::solve::{Knob, Shared};
use crate::eyes::{Look, Placed};

/// Of the thing's size: a point further from where it should be is no straight line. Points are kept in 32 bits.
const NEAR: f64 = 2e-6;

/// What a point's way is proportional to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Law {
    /// The value itself.
    Straight,
    /// One over it: so many pixels a metre.
    Inverse,
}
impl Law {
    /// How far a value is from the first one, in parts of the far one.
    fn at(self, [first, far]: [f64; 2], v: f64) -> f64 {
        match self {
            Law::Straight => (v - first) / (far - first),
            Law::Inverse => (1.0 / v - 1.0 / first) / (1.0 / far - 1.0 / first),
        }
    }
}

/// By form, what a step does to its points; none: nothing.
enum Way {
    /// Each point's own.
    Points(Vec<Vec<DVec3>>),
    /// The form as a whole, scaled and moved: holds for whatever the others make of the form.
    Whole(Vec<Option<(DMat3, DVec3)>>),
}

pub struct Lines {
    /// By parameter: its law, the value of the run it starts from and the far one.
    laws: Vec<Option<(Law, [f64; 2])>>,
    /// What one or two of them do.
    ways: Vec<(usize, Option<usize>, Way)>,
    /// The values it was learned at, and the thing there.
    first: Vec<(String, Json)>,
    base: Made,
    /// Every free parameter is one of these: the file is not run again.
    pub all: bool,
    /// The checks held wherever it was tried.
    pub holds: bool,
}

/// Every form's points in the world.
fn points(l: &Look) -> Vec<Vec<DVec3>> {
    l.forms.iter().map(|f| f.body.v.iter().map(|v| f.turn * v.as_dvec3() + f.at).collect()).collect()
}
/// The same points and faces, by their numbers.
fn alike(a: &Look, b: &Look) -> bool {
    a.forms.len() == b.forms.len() && a.forms.iter().zip(&b.forms).all(|(f, g)| f.body.v.len() == g.body.v.len() && f.body.tri.len() == g.body.tri.len())
}
fn size(l: &Look) -> f64 {
    let (lo, hi) = l.frame();
    (hi - lo).length()
}
/// `a - b`, form by form; a form that does not move at all has none.
fn minus(a: &[Vec<DVec3>], b: &[Vec<DVec3>], near: f64) -> Vec<Vec<DVec3>> {
    a.iter().zip(b).map(|(a, b)| {
        let d: Vec<DVec3> = a.iter().zip(b).map(|(a, b)| *a - *b).collect();
        if d.iter().all(|d| d.abs().max_element() < 0.02 * near) { Vec::new() } else { d }
    }).collect()
}

impl Lines {
    /// How many runs of the file it takes to learn `n` parameters.
    pub fn runs(n: usize) -> usize {
        4 * n + n * n.saturating_sub(1) / 2 + 3
    }

    /// None: no free parameter is of this kind, or the file fails somewhere in the ranges.
    pub fn learn(crew: &Crew, p: &Shared, still: &[bool]) -> Option<Lines> {
        let np = p.knobs.len();
        let start: Vec<f64> = p.knobs.iter().map(|k| k.was).collect();
        let free: Vec<usize> = (0..np).filter(|&i| !still[i] && !p.knobs[i].whole).collect();
        let other = (0..np).any(|i| !still[i] && p.knobs[i].whole);
        let run = |xs: Vec<Vec<f64>>| -> Vec<Option<(Made, bool)>> {
            let p = p.clone();
            crew.map(xs.len(), move |w, i| w.run_whole(&p.sets(&xs[i])).ok())
        };
        let with = |v: &[(usize, f64)]| {
            let mut x = start.clone();
            v.iter().for_each(|&(i, v)| x[i] = v);
            x
        };
        let far = |k: &Knob| if k.hi - k.was >= k.was - k.lo { k.hi } else { k.lo };
        // each alone: both ends and two places between
        let places = |k: &Knob| [far(k), k.lo, k.hi, k.was + 0.37 * (far(k) - k.was), k.lo + 0.61 * (k.hi - k.lo)];
        let alone = run(std::iter::once(start.clone()).chain(free.iter().flat_map(|&i| places(&p.knobs[i]).map(|v| with(&[(i, v)])))).collect());
        let (base, mut holds) = alone[0].clone()?;
        let near = NEAR * size(&base.look);
        let zero = points(&base.look);
        let mut laws: Vec<Option<(Law, [f64; 2])>> = vec![None; np];
        let mut one: Vec<(usize, Vec<Vec<DVec3>>)> = Vec::new();
        for (n, &i) in free.iter().enumerate() {
            let k = &p.knobs[i];
            let made: Option<Vec<&(Made, bool)>> = alone[1 + 5 * n..6 + 5 * n].iter().map(Option::as_ref).collect();
            let Some(made) = made.filter(|m| m.iter().all(|m| alike(&m.0.look, &base.look))) else { continue };
            holds &= made.iter().all(|m| m.1);
            let there: Vec<Vec<Vec<DVec3>>> = made.iter().map(|m| points(&m.0.look)).collect();
            let way = minus(&there[0], &zero, near);
            let ends = [k.was, far(k)];
            let fits = |law: &Law| {
                places(k).iter().zip(&there).all(|(v, at)| {
                    let s = law.at(ends, *v);
                    s.is_finite() && at.iter().zip(&zero).zip(&way).all(|((at, z), w)| straight(at, z, |j| if w.is_empty() { DVec3::ZERO } else { w[j] * s }, near))
                })
            };
            if let Some(law) = [Law::Straight, Law::Inverse].iter().find(|l| fits(l)) {
                laws[i] = Some((*law, ends));
                one.push((i, way));
            }
        }
        let all = !other && one.len() == free.len();
        if one.is_empty() {
            return None;
        }
        // two at a time: a width of something scaled
        let pairs: Vec<(usize, usize)> = (0..one.len()).flat_map(|a| (a + 1..one.len()).map(move |b| (a, b))).collect();
        let far_of = |i: usize| laws[i].expect("found above").1[1];
        let both = run(pairs.iter().map(|&(a, b)| with(&[(one[a].0, far_of(one[a].0)), (one[b].0, far_of(one[b].0))])).collect());
        let mut two = Vec::new();
        for (&(a, b), m) in pairs.iter().zip(both) {
            let (m, held) = m.filter(|m| alike(&m.0.look, &base.look))?;
            holds &= held;
            let mut left = minus(&points(&m.look), &zero, 0.0);
            for w in [&one[a].1, &one[b].1] {
                for (l, w) in left.iter_mut().zip(w) {
                    l.iter_mut().zip(w).for_each(|(l, w)| *l -= *w);
                }
            }
            left.iter_mut().for_each(|l| if l.iter().all(|d| d.abs().max_element() < near) { l.clear() });
            if left.iter().any(|l| !l.is_empty()) {
                two.push((one[a].0, one[b].0, left));
            }
        }
        let mut ways: Vec<(usize, Option<usize>, Way)> = Vec::new();
        for (i, j, w) in one.into_iter().map(|(i, w)| (i, None, w)).chain(two.into_iter().map(|(i, j, w)| (i, Some(j), w))) {
            ways.push((i, j, if all { Way::Points(w) } else {
                // the others make other points of it: only what holds for the form as a whole goes on
                let of: Option<Vec<_>> = w.iter().zip(&zero).map(|(w, z)| if w.is_empty() { Some(None) } else { whole(z, w, near).map(Some) }).collect();
                match of {
                    Some(v) => Way::Whole(v),
                    None => {
                        laws[i] = None;
                        continue;
                    }
                }
            }));
        }
        ways.retain(|w| laws[w.0].is_some() && w.1.is_none_or(|j| laws[j].is_some()));
        if ways.is_empty() {
            return None;
        }
        let lines = Lines { laws, ways, first: p.sets(&start), base, all, holds };
        // and all at once, where nothing was learned
        let tests: Vec<Vec<f64>> = [0.2, 0.55, 0.83].iter().enumerate().map(|(n, at)| {
            p.knobs.iter().enumerate().map(|(i, k)| {
                let part = (at + 0.381_966 * (i * (n + 1)) as f64).fract();
                if still[i] || (k.whole && all) { k.was } else if k.whole { (k.lo + part * (k.hi - k.lo)).round().clamp(k.lo, k.hi) } else { k.lo + part * (k.hi - k.lo) }
            }).collect()
        }).collect();
        let same: Vec<Vec<(String, Json)>> = tests.iter().map(|x| lines.under(&p.sets(x))).collect();
        let from = run(tests.iter().cloned().chain(tests.iter().map(|x| (0..np).map(|i| if lines.laws[i].is_some() { start[i] } else { x[i] }).collect())).collect());
        let (real, under) = from.split_at(tests.len());
        for ((x, real), (under, _)) in tests.iter().zip(real).zip(under.iter().zip(&same)) {
            let ((real, held), (under, _)) = (real.as_ref()?, under.as_ref()?);
            let said = lines.over(under, &p.sets(x))?;
            if !alike(&said.look, &real.look) || !points(&said.look).iter().zip(&points(&real.look)).all(|(a, b)| straight(a, b, |_| DVec3::ZERO, 3.0 * near)) {
                return None;
            }
            holds &= held;
        }
        Some(Lines { holds, ..lines })
    }

    /// The values of the run it needs: its own parameters where they were first.
    pub fn under(&self, sets: &[(String, Json)]) -> Vec<(String, Json)> {
        sets.iter().zip(&self.first).zip(&self.laws).map(|((s, f), l)| if l.is_some() { f.clone() } else { s.clone() }).collect()
    }
    /// The thing of the first run.
    pub fn base(&self) -> &Made {
        &self.base
    }
    /// The thing for some values, from that of [`Lines::under`]. None: its points are other ones.
    pub fn over(&self, under: &Made, sets: &[(String, Json)]) -> Option<Made> {
        if under.look.forms.len() != self.base.look.forms.len() {
            return None;
        }
        let step: Vec<f64> = sets.iter().zip(&self.laws).map(|(s, l)| l.map_or(0.0, |(law, ends)| law.at(ends, s.1.as_f64().unwrap_or(ends[0])))).collect();
        let by: Vec<(f64, &Way)> = self.ways.iter().map(|(i, j, w)| (step[*i] * j.map_or(1.0, |j| step[j]), w)).filter(|w| w.0 != 0.0).collect();
        let forms: Option<Vec<Placed>> = under.look.forms.iter().enumerate().map(|(k, f)| {
            let own = |w: &&(f64, &Way)| match w.1 {
                Way::Points(v) => !v[k].is_empty(),
                Way::Whole(v) => v[k].is_some(),
            };
            let own: Vec<&(f64, &Way)> = by.iter().filter(own).collect();
            if own.is_empty() {
                return Some(f.clone());
            }
            let mut v: Vec<DVec3> = f.body.v.iter().map(|v| f.turn * v.as_dvec3() + f.at).collect();
            let mut whole: Option<(DMat3, DVec3)> = None;
            for (s, w) in own {
                match w {
                    Way::Points(w) => v.iter_mut().zip(&w[k]).for_each(|(v, w)| *v += *w * *s),
                    Way::Whole(w) => {
                        let (m, b) = w[k].expect("asked above");
                        let so = whole.unwrap_or((DMat3::ZERO, DVec3::ZERO));
                        whole = Some((so.0 + m * *s, so.1 + b * *s));
                    }
                }
            }
            if let Some((m, b)) = whole {
                v.iter_mut().for_each(|v| *v += m * *v + b);
            }
            let body = Arc::new(f.body.moved(&v)?);
            let (at, lo, hi) = (body.centre, body.lo, body.hi);
            let (lo, hi): (Vec3, Vec3) = (lo, hi);
            Some(Placed { turn: DMat3::IDENTITY, at, lo: at + lo.as_dvec3(), hi: at + hi.as_dvec3(), body, ..f.clone() })
        }).collect();
        Some(Made { look: Arc::new(Look { forms: forms? }), thing: under.thing.clone() })
    }
}

fn straight(at: &[DVec3], from: &[DVec3], way: impl Fn(usize) -> DVec3, near: f64) -> bool {
    at.iter().zip(from).enumerate().all(|(j, (at, z))| (*at - *z - way(j)).abs().max_element() < near)
}

/// The scaling, turning and moving that takes every point its way; none: there is none.
fn whole(at: &[DVec3], way: &[DVec3], near: f64) -> Option<(DMat3, DVec3)> {
    let n = at.len() as f64;
    let (c, d) = (at.iter().sum::<DVec3>() / n, way.iter().sum::<DVec3>() / n);
    let outer = |a: DVec3, b: DVec3| DMat3::from_cols(a * b.x, a * b.y, a * b.z);
    let (mut s, mut t) = (DMat3::ZERO, DMat3::ZERO);
    for (p, w) in at.iter().zip(way) {
        s += outer(*p - c, *p - c);
        t += outer(*w - d, *p - c);
    }
    // a flat form says nothing across itself: there it stays as it is
    let most = s.x_axis.x + s.y_axis.y + s.z_axis.z;
    let m = t * (s + DMat3::from_diagonal(DVec3::splat(1e-12 * most.max(1e-30)))).inverse();
    let b = d - m * c;
    (m.is_finite() && straight(way, &vec![DVec3::ZERO; way.len()], |j| m * at[j] + b, near)).then_some((m, b))
}
