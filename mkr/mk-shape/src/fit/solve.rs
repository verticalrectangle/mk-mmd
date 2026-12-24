//! How far a try is from the photos, and Gauss-Newton steps that bring it nearer.
//!
//! Everything is counted in pixels of a picture 256 rows high. For a photo: from places of its outline to the thing's,
//! from the thing's to the photo's, and from the outlines of the thing's forms within it to the edges the photo shows
//! there. Every place of the thing's outline lies on an edge of a form, so what a parameter or the camera does to it is
//! how that edge's two points move: one run of the file, no picture. Only a form whose points became others is drawn.
use std::sync::Arc;

use glam::DVec3;
use serde_json::Value as Json;

use super::camera::{Cam, FREE};
use super::crew::{Made, Worker};
use super::near::{Near, Spot, spots};
use super::photo::{FINE, ROUGH, Ready, Size, point, some};
use crate::eyes::depth::Depth;
use crate::eyes::outline::Outline;
use crate::eyes::{Look, View};

/// A parameter with a range.
#[derive(Clone, Debug)]
pub struct Knob {
    pub name: String,
    pub was: f64,
    pub lo: f64,
    pub hi: f64,
    pub whole: bool,
}

/// Everything a try is measured by.
pub struct Problem {
    pub knobs: Vec<Knob>,
    pub photos: Vec<Arc<Ready>>,
    pub sizes: Vec<Size>,
    /// By photo: the lens is known.
    pub lens: Vec<bool>,
}

#[derive(Clone, Debug)]
pub struct Try {
    pub x: Vec<f64>,
    pub cams: Vec<Cam>,
    pub cost: f64,
    /// Checks that do not hold.
    pub broken: Vec<String>,
}

/// How to climb.
#[derive(Clone, Copy)]
pub struct How<'a> {
    pub level: usize,
    pub steps: usize,
    /// Pixels beyond which a place counts less and less.
    pub scale: f64,
    pub inner: bool,
    /// Parameters that stay.
    pub still: &'a [bool],
}

/// What a broken check costs in a search: more than any likeness gains.
pub const BROKEN: f64 = 3000.0;
/// What moving a parameter over its whole range costs: hardly anything, so that what no photo shows stays.
const STAY: f64 = 0.02;
const EACH: f64 = 100.0;
/// The step a slope is taken over, of a range: points are exact, so it may be small.
const SMALL: f64 = 1e-3;
const SEEN: f64 = 0.02;

/// One thing measured: how far off, and how much it counts.
#[derive(Clone, Copy)]
struct Term {
    r: f64,
    w: f64,
    /// It may be wrong (an outline's place); else it is as it was said.
    loose: bool,
}
/// What a term hangs on: a spot of the thing's outline, and what the term gains for each pixel that spot moves outward.
struct Hook {
    spot: Spot,
    by: f32,
}
/// A thing in one photo's picture.
struct Drawn {
    own: Near,
    inner: Near,
    points: Vec<Option<[f64; 2]>>,
}

fn draw(p: &Ready, m: &Made, view: &View, level: usize, inner: bool) -> Drawn {
    let l = &p.levels[level];
    let o = m.look.outline(view, l.size);
    let own = Near::new(spots(&o, &m.look, None), l.size);
    let mut within = Vec::new();
    if inner && m.look.forms.len() > 1 && !l.inner.spots.is_empty() {
        // half the size is enough to say which form is in front
        let half = l.size.map(|s| s.div_ceil(2));
        let depth = Depth::draw(&m.look, view, half);
        for (i, f) in m.look.forms.iter().enumerate().filter(|f| !f.1.backdrop) {
            let alone = Outline::draw(std::slice::from_ref(f), view, l.size, false);
            for s in spots(&alone, &m.look, Some(i as u32)) {
                let at = |k: f32| [0, 1].map(|a| (s.at[a] + s.out[a] * k).floor() as isize);
                let ([x, y], [u, v]) = (at(-2.0), at(3.0));
                if o.covers(x, y) && o.covers(u, v) && depth.form[y as usize / 2 * half[0] + x as usize / 2] == i as u32 {
                    within.push(s);
                }
            }
        }
    }
    Drawn { own, inner: Near::new(within, l.size), points: named(p, m, view) }
}

/// Where the named points are in the picture, parts of its height.
fn named(p: &Ready, m: &Made, view: &View) -> Vec<Option<[f64; 2]>> {
    let [w, h] = p.levels[FINE].size.map(|s| s as f64);
    let one = |what: &str| {
        let q: DVec3 = point(&m.look, &m.thing, what).ok()?;
        let f = view.flat(q) / view.height;
        Some([w / h / 2.0 + f.x, 0.5 - f.y])
    };
    p.points.iter().map(|(what, _)| one(what)).collect()
}

fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

/// The furthest a point of the one is from its place in the other, in parts of the thing's size.
pub fn apart(a: &Look, b: &Look) -> f64 {
    if !same_points(a, b) {
        return f64::INFINITY;
    }
    let (lo, hi) = b.frame();
    let far = |(f, g): (&crate::eyes::Placed, &crate::eyes::Placed)| f.body.v.iter().zip(&g.body.v).map(|(p, q)| ((f.turn * p.as_dvec3() + f.at) - (g.turn * q.as_dvec3() + g.at)).length()).fold(0.0, f64::max);
    a.forms.iter().zip(&b.forms).map(far).fold(0.0, f64::max) / (hi - lo).length()
}

fn same_points(a: &Look, b: &Look) -> bool {
    a.forms.len() == b.forms.len() && a.forms.iter().zip(&b.forms).all(|(f, g)| f.body.v.len() == g.body.v.len() && f.body.tri.len() == g.body.tri.len())
}

/// How far places of one picture's outline are moved outward in another's, pixels.
struct Mover<'a> {
    from: (&'a Look, View),
    to: (&'a Look, View),
    rows: f64,
    /// By form: its points are the same ones, so an edge's place is known without a picture.
    same: Vec<bool>,
    /// The other picture, for the forms that have other points.
    drawn: Option<Near>,
}
impl<'a> Mover<'a> {
    fn new(from: (&'a Look, View), to: (&'a Look, View), size: [usize; 2]) -> Mover<'a> {
        let there = |i: usize| to.0.forms.get(i);
        let same: Vec<bool> = from.0.forms.iter().enumerate().map(|(i, f)| there(i).is_some_and(|g| f.body.v.len() == g.body.v.len() && f.body.tri.len() == g.body.tri.len())).collect();
        let drawn = same.contains(&false).then(|| {
            let o = to.0.outline(&to.1, size);
            Near::new(spots(&o, to.0, None), size)
        });
        Mover { from, to, rows: size[1] as f64, same, drawn }
    }
    fn moved(&self, s: &Spot) -> f32 {
        if !self.same[s.form as usize] {
            return self.drawn.as_ref().and_then(|d| d.from(s.at, s.out, 16.0, 0.3)).map_or(0.0, |h| -h.off);
        }
        let at = |(look, view): &(&Look, View), v: u32| {
            let f = &look.forms[s.form as usize];
            view.flat(f.turn * f.body.v[v as usize].as_dvec3() + f.at) * (self.rows / view.height)
        };
        let [a, b] = s.ends.map(|v| at(&self.to, v) - at(&self.from, v));
        let d = a.lerp(b, f64::from(s.t));
        (d.x * f64::from(s.out[0]) - d.y * f64::from(s.out[1])) as f32
    }
}

impl Problem {
    pub fn sets(&self, x: &[f64]) -> Vec<(String, Json)> {
        let of = |(k, v): (&Knob, &f64)| (k.name.clone(), if k.whole { Json::from(v.round() as i64) } else { Json::from(v.clamp(k.lo, k.hi)) });
        self.knobs.iter().zip(x).map(of).collect()
    }

    /// A photo's terms, and what the first of them hang on; the last ones are its named points'.
    fn photo(&self, k: usize, d: &Drawn, level: usize, out: &mut Vec<Term>) -> Vec<Hook> {
        let l = &self.photos[k].levels[level];
        let px = 256.0 / l.size[1] as f64;
        let cap = l.size[1] as f32 / 4.0;
        let mut hooks = Vec::with_capacity(800);
        let mut give = |spot: Spot, off: f32, by: f32, w: f64| {
            hooks.push(Hook { spot, by });
            out.push(Term { r: f64::from(off) * px, w, loose: true });
        };
        let w = EACH / 2.0 / l.some.len() as f64;
        for s in &l.some {
            match d.own.from(s.at, s.out, cap, 0.1) {
                Some(h) => {
                    let o = d.own.spots[h.spot];
                    give(o, h.off, -dot(h.way, o.out), w);
                }
                None => give(*s, cap, 0.0, w),
            }
        }
        let own = some(&d.own.spots, 300);
        let w = EACH / 2.0 / own.len().max(1) as f64;
        for s in own {
            let hit = l.near.from(s.at, s.out, cap, 0.1);
            give(s, hit.map_or(cap, |h| h.off), hit.map_or(0.0, |h| dot(h.way, s.out)), w);
        }
        let inner = some(&d.inner.spots, 200);
        // an edge the photo does not show costs what one just too far off does, and that is little
        let w = EACH * 0.1 / inner.len().max(60) as f64;
        let near = cap / 24.0;
        for s in inner {
            let hit = l.inner.from(s.at, s.out, near, 0.9);
            give(s, hit.map_or(near, |h| h.off), hit.map_or(0.0, |h| dot(h.way, s.out)), w);
        }
        for ((_, at), own) in self.photos[k].points.iter().zip(&d.points) {
            for i in 0..2 {
                out.push(Term { r: own.map_or(64.0, |o| (o[i] - at[i]) * 256.0), w: 1.0, loose: false });
            }
        }
        hooks
    }

    /// What a step does to a photo's terms, for each unit of it.
    fn slopes(&self, k: usize, level: usize, hooks: &[Hook], was: &Drawn, move_: &Mover, made: &Made, by: f64, out: &mut Vec<f64>) {
        let px = 256.0 / self.photos[k].levels[level].size[1] as f64 / by;
        out.extend(hooks.iter().map(|h| if h.by == 0.0 { 0.0 } else { f64::from(move_.moved(&h.spot) * h.by) * px }));
        if !was.points.is_empty() {
            for (a, b) in was.points.iter().zip(named(&self.photos[k], made, &move_.to.1)) {
                out.extend((0..2).map(|i| a.zip(b).map_or(0.0, |(a, b)| (b[i] - a[i]) * 256.0 / by)));
            }
        }
    }

    /// Terms no photo has: known sizes, and staying where the file is.
    fn rest(&self, look: &Look, x: &[f64], out: &mut Vec<Term>) {
        for s in &self.sizes {
            out.push(Term { r: s.of(look).map_or(10.0, |v| (v / s.metres - 1.0) * 1000.0), w: 4.0, loose: false });
        }
        for (k, v) in self.knobs.iter().zip(x) {
            out.push(Term { r: (v - k.was) / (k.hi - k.lo), w: STAY, loose: false });
        }
    }

    /// The cost of a try as its pictures stand: `cams` may be better placed on the way.
    pub fn score(&self, m: &Made, x: &[f64], cams: &[Cam], level: usize, scale: f64) -> f64 {
        let mut t = Vec::with_capacity(1024);
        for (k, c) in cams.iter().enumerate() {
            let d = draw(&self.photos[k], m, &c.view(), level, false);
            self.photo(k, &d, level, &mut t);
        }
        self.rest(&m.look, x, &mut t);
        total(&t, scale)
    }

    /// The cost of one photo alone, the thing as it is.
    pub fn alone(&self, k: usize, m: &Made, cam: &Cam, level: usize, scale: f64) -> f64 {
        let mut t = Vec::with_capacity(700);
        self.photo(k, &draw(&self.photos[k], m, &cam.view(), level, false), level, &mut t);
        total(&t, scale)
    }

    /// One photo's camera brought to where it suits the thing as it is.
    pub fn aim(&self, w: &mut Worker, k: usize, from: &Try) -> Try {
        self.aimed(w, k, from, ROUGH, 10, &[16.0, 6.0], false)
    }
    pub fn aimed(&self, w: &mut Worker, k: usize, from: &Try, level: usize, steps: usize, scales: &[f64], inner: bool) -> Try {
        let still = vec![true; self.knobs.len()];
        let mut at = from.clone();
        for &scale in scales {
            at = self.steps(w, &at, How { level, steps, scale, inner, still: &still }, false, Some(k)).0;
        }
        at
    }

    /// Steps towards the photos until they bring nothing more. The place it ends at, and how sure it is of it when asked.
    pub fn climb(&self, w: &mut Worker, from: &Try, how: How, ask: bool) -> (Try, Option<Sure>) {
        self.steps(w, from, how, ask, None)
    }
    /// `only`: the try's one camera is that photo's.
    fn steps(&self, w: &mut Worker, from: &Try, how: How, ask: bool, only: Option<usize>) -> (Try, Option<Sure>) {
        let of = |k: usize| only.unwrap_or(k);
        let np = self.knobs.len();
        let mut at = from.clone();
        let Ok(mut made) = w.make(&self.sets(&at.x)) else {
            at.cost = f64::INFINITY;
            return (at, None);
        };
        let free: Vec<usize> = (0..np)
            .filter(|&i| !how.still[i] && !self.knobs[i].whole)
            .chain((0..from.cams.len()).flat_map(|k| (0..FREE).filter(move |&i| i < 6 || !self.lens[of(k)]).map(move |i| np + k * FREE + i)))
            .collect();
        let see = |m: &Made, cams: &[Cam]| -> Vec<Drawn> {
            cams.iter().enumerate().map(|(k, c)| draw(&self.photos[of(k)], m, &c.view(), how.level, how.inner)).collect()
        };
        let measure = |m: &Made, x: &[f64], cams: &[Cam]| {
            let drawn = see(m, cams);
            let (mut t, mut hooks, mut starts) = (Vec::with_capacity(1024), Vec::new(), Vec::new());
            for (k, d) in drawn.iter().enumerate() {
                starts.push(t.len());
                hooks.push(self.photo(of(k), d, how.level, &mut t));
            }
            starts.push(t.len());
            self.rest(&m.look, x, &mut t);
            (t, (drawn, hooks), starts)
        };
        let (mut terms, mut bounds, mut starts) = measure(&made, &at.x, &at.cams);
        at.broken = if only.is_some() { Vec::new() } else { w.broken(&self.sets(&at.x)) };
        let mut cost = total(&terms, how.scale) + BROKEN * at.broken.len() as f64;
        let mut damp = 1e-2;
        let mut sure = None;
        for step in 0..=how.steps {
            // when the time is over, what it is and how sure
            let last = step == how.steps || w.late();
            if last && !ask {
                break;
            }
            // what each one does: edges are followed, no picture is drawn
            let mut cols: Vec<Vec<f64>> = Vec::with_capacity(free.len());
            for &i in &free {
                if !ask && w.late() {
                    return (at, None);
                }
                let mut col = Vec::with_capacity(terms.len());
                if i < np {
                    let k = &self.knobs[i];
                    let range = k.hi - k.lo;
                    let mut x = at.x.clone();
                    let up = if at.x[i] + SMALL * range > k.hi { -SMALL } else { SMALL };
                    let mut go = |by: f64| {
                        x[i] = at.x[i] + by * range;
                        w.make(&self.sets(&x)).ok().map(|m| (m, by))
                    };
                    // a round form has more points from some size on: the other way from there it has not
                    let mut hit = None;
                    for by in [up, -up] {
                        let new = go(by);
                        let same = new.as_ref().is_some_and(|(m, _)| same_points(&made.look, &m.look));
                        hit = if same { new } else { hit.or(new) };
                        if same {
                            break;
                        }
                    }
                    // a picture is not exact: where one is drawn the step has to be seen in it
                    if hit.as_ref().is_some_and(|(m, _)| !same_points(&made.look, &m.look)) {
                        let far = if at.x[i] + SEEN * range > k.hi { -SEEN } else { SEEN };
                        hit = go(far).or(hit);
                    }
                    let Some((m, by)) = hit else {
                        cols.push(vec![0.0; terms.len()]);
                        continue;
                    };
                    for (c, cam) in at.cams.iter().enumerate() {
                        let v = cam.view();
                        let mover = Mover::new((&made.look, v), (&m.look, v), self.photos[of(c)].levels[how.level].size);
                        self.slopes(of(c), how.level, &bounds.1[c], &bounds.0[c], &mover, &m, by, &mut col);
                    }
                    let mut t = Vec::new();
                    x[i] = at.x[i] + by * range;
                    self.rest(&m.look, &x, &mut t);
                    col.extend(t.iter().zip(&terms[starts[at.cams.len()]..]).map(|(a, b)| (a.r - b.r) / by));
                } else {
                    let (c, j) = ((i - np) / FREE, (i - np) % FREE);
                    let by = if j == 6 && at.cams[c].lens > 2.4 { -1e-4 } else { 1e-4 };
                    let mut d = [0.0; FREE];
                    d[j] = by;
                    // seen from afar is a matter of its own: the first of a lens is past where a view has none
                    let from = if j == 6 { Cam { lens: at.cams[c].lens.max(2e-3), ..at.cams[c] } } else { at.cams[c] };
                    let mover = Mover::new((&made.look, from.view()), (&made.look, from.moved(&d).view()), self.photos[of(c)].levels[how.level].size);
                    col.resize(starts[c], 0.0);
                    let mut own = Vec::new();
                    self.slopes(of(c), how.level, &bounds.1[c], &Drawn { own: Near::default(), inner: Near::default(), points: named(&self.photos[of(c)], &made, &from.view()) }, &mover, &made, by, &mut own);
                    col.extend(own);
                    col.resize(terms.len(), 0.0);
                }
                cols.push(col);
            }
            let n = free.len();
            let weight: Vec<f64> = terms.iter().map(|t| if t.loose { t.w / (1.0 + (t.r / how.scale).powi(2)) } else { t.w }).collect();
            let mut h = vec![0.0; n * n];
            let mut g = vec![0.0; n];
            for a in 0..n {
                g[a] = (0..terms.len()).map(|i| cols[a][i] * weight[i] * terms[i].r).sum();
                for b in a..n {
                    let s: f64 = (0..terms.len()).map(|i| cols[a][i] * weight[i] * cols[b][i]).sum();
                    (h[a * n + b], h[b * n + a]) = (s, s);
                }
                // a camera hardly leaves where it is for nothing
                if free[a] >= np {
                    h[a * n + a] += 0.05;
                }
            }
            if last {
                sure = Some(self.sure(&terms, &cols, &h, &free, &made, &at, w));
                break;
            }
            let mut better = false;
            for _ in 0..7 {
                if w.late() {
                    break;
                }
                let mut m = h.clone();
                for a in 0..n {
                    m[a * n + a] += damp * h[a * n + a] + 1e-9;
                }
                let Some(mut s) = solved(&mut m, &g, n) else {
                    damp *= 10.0;
                    continue;
                };
                // what a range stops is held, the others go on without it
                let mut held = vec![false; n];
                loop {
                    let hit = (0..n).find(|&a| {
                        free[a] < np && !held[a] && {
                            let k = &self.knobs[free[a]];
                            let to = at.x[free[a]] - s[a] * (k.hi - k.lo);
                            to < k.lo - 1e-12 || to > k.hi + 1e-12
                        }
                    });
                    let Some(a) = hit else { break };
                    held[a] = true;
                    let k = &self.knobs[free[a]];
                    let to = (at.x[free[a]] - s[a] * (k.hi - k.lo)).clamp(k.lo, k.hi);
                    let fixed: Vec<f64> = (0..n).map(|b| if held[b] { if b == a { (at.x[free[a]] - to) / (k.hi - k.lo) } else { s[b] } } else { 0.0 }).collect();
                    let mut m = h.clone();
                    let mut v = g.clone();
                    for b in 0..n {
                        m[b * n + b] += damp * h[b * n + b] + 1e-9;
                        if !held[b] {
                            v[b] -= (0..n).filter(|&c| held[c]).map(|c| h[b * n + c] * fixed[c]).sum::<f64>();
                        }
                    }
                    for b in (0..n).filter(|&b| held[b]) {
                        for c in 0..n {
                            (m[b * n + c], m[c * n + b]) = (0.0, 0.0);
                        }
                        m[b * n + b] = 1.0;
                        v[b] = fixed[b];
                    }
                    match solved(&mut m, &v, n) {
                        Some(q) => s = q,
                        None => break,
                    }
                }
                let mut to = at.clone();
                let mut cam = vec![[0.0; FREE]; at.cams.len()];
                for a in 0..n {
                    if free[a] < np {
                        let k = &self.knobs[free[a]];
                        to.x[free[a]] = (at.x[free[a]] - s[a] * (k.hi - k.lo)).clamp(k.lo, k.hi);
                    } else {
                        let (k, j) = ((free[a] - np) / FREE, (free[a] - np) % FREE);
                        cam[k][j] = (-s[a]).clamp(-0.5, 0.5);
                    }
                }
                to.cams.iter_mut().zip(&cam).for_each(|(c, d)| *c = c.moved(d));
                if let Ok(m) = w.make(&self.sets(&to.x)) {
                    let (t, b, st) = measure(&m, &to.x, &to.cams);
                    let c = total(&t, how.scale);
                    // the checks are only asked where it would go
                    if c < cost {
                        to.broken = if only.is_some() { Vec::new() } else { w.broken(&self.sets(&to.x)) };
                        let c = c + BROKEN * to.broken.len() as f64;
                        if c < cost {
                            better = cost - c > 1e-4 * cost.min(cost - BROKEN * at.broken.len() as f64).max(1e-3);
                            (at, made, terms, bounds, starts, cost) = (to, m, t, b, st, c);
                            damp = (damp * 0.2).max(1e-7);
                            break;
                        }
                    }
                }
                damp *= 6.0;
            }
            if !better && !ask {
                break;
            }
        }
        at.cost = cost;
        (at, sure)
    }

    fn sure(&self, terms: &[Term], cols: &[Vec<f64>], h: &[f64], free: &[usize], made: &Made, at: &Try, w: &mut Worker) -> Sure {
        let (n, np) = (free.len(), self.knobs.len());
        let loose: Vec<&Term> = terms.iter().filter(|t| t.loose && t.r.abs() < 8.0).collect();
        let rms = (loose.iter().map(|t| t.w * t.r * t.r).sum::<f64>() / loose.iter().map(|t| t.w).sum::<f64>().max(1e-9)).sqrt();
        // an outline is not known to better than that, whatever the fit says
        let noise = rms.max(0.15);
        let _ = h;
        let said: Vec<usize> = (0..terms.len()).filter(|&i| terms[i].w != STAY).collect();
        let mut h = vec![0.0; n * n];
        for a in 0..n {
            for b in 0..n {
                let sum = |i: &usize| {
                    let t = &terms[*i];
                    // what was said is not subject to the outline's noise
                    cols[a][*i] * cols[b][*i] * if t.loose { t.w / (1.0 + (t.r / 2.0).powi(2)) / (noise * noise) } else { t.w }
                };
                h[a * n + b] = said.iter().map(sum).sum::<f64>();
            }
            // before any photo: somewhere in its range; a camera, anywhere
            h[a * n + a] += if free[a] < np { 4.0 } else { 0.01 };
        }
        let spread = |h: &[f64]| inverse(h, n).unwrap_or_else(|| vec![1e6; n * n]);
        let cov = spread(&h);
        // the same if somebody said how large the thing is
        let long = |l: &Look| {
            let (lo, hi) = l.frame();
            (hi - lo).length().ln()
        };
        let size = long(&made.look);
        let grow: Vec<f64> = free
            .iter()
            .map(|&i| {
                if i >= np {
                    return 0.0;
                }
                let k = &self.knobs[i];
                let by = if at.x[i] + 0.01 * (k.hi - k.lo) > k.hi { -0.01 } else { 0.01 };
                let mut x = at.x.clone();
                x[i] += by * (k.hi - k.lo);
                w.make(&self.sets(&x)).map_or(0.0, |m| (long(&m.look) - size) / by)
            })
            .collect();
        let mut known = h.clone();
        for a in 0..n {
            for b in 0..n {
                known[a * n + b] += 1e6 * grow[a] * grow[b];
            }
        }
        let known = spread(&known);
        let mut out = Sure { rms, knobs: vec![None; np] };
        for a in (0..n).filter(|&a| free[a] < np) {
            let range = self.knobs[free[a]].hi - self.knobs[free[a]].lo;
            let sees: f64 = cols[a].iter().zip(terms).filter(|x| x.1.w != STAY).map(|(c, t)| t.w * c * c).sum::<f64>().sqrt();
            let own = 2.0 * cov[a * n + a].max(0.0).sqrt();
            let with = (0..n)
                .filter(|&b| b != a && free[b] < np)
                .map(|b| (free[b], (cov[a * n + b] / (cov[a * n + a] * cov[b * n + b]).max(1e-300).sqrt()).abs()))
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .filter(|x| x.1 > 0.9)
                .map(|x| x.0);
            out.knobs[free[a]] = Some(One { by: own * range, sized: 2.0 * known[a * n + a].max(0.0).sqrt() * range, blind: sees < 0.5, with });
        }
        out
    }
}

/// What a fit knows of its result.
#[derive(Clone, Debug)]
pub struct Sure {
    /// What is left between the outlines, pixels of 256.
    pub rms: f64,
    pub knobs: Vec<Option<One>>,
}
#[derive(Clone, Copy, Debug)]
pub struct One {
    /// It may be off by that much (two standard deviations).
    pub by: f64,
    /// The same, were the size of the thing known.
    pub sized: f64,
    /// It changes nothing in the pictures.
    pub blind: bool,
    /// The one it cannot be told apart from.
    pub with: Option<usize>,
}

fn total(t: &[Term], scale: f64) -> f64 {
    let c = scale * scale;
    t.iter().map(|t| t.w * if t.loose { c * (t.r * t.r / c).ln_1p() } else { t.r * t.r }).sum()
}

/// `m s = g` for a matrix that is even and above zero, which is spent.
pub(crate) fn solved(m: &mut [f64], g: &[f64], n: usize) -> Option<Vec<f64>> {
    lower(m, n)?;
    let mut s = g.to_vec();
    back(m, &mut s, n);
    Some(s)
}
fn lower(m: &mut [f64], n: usize) -> Option<()> {
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = m[i * n + j] - (0..j).map(|k| m[i * n + k] * m[j * n + k]).sum::<f64>();
            if i == j {
                if !(s > 1e-14) {
                    return None;
                }
                m[i * n + i] = s.sqrt();
            } else {
                m[i * n + j] = s / m[j * n + j];
            }
        }
    }
    Some(())
}
fn back(m: &[f64], s: &mut [f64], n: usize) {
    for i in 0..n {
        s[i] = (s[i] - (0..i).map(|k| m[i * n + k] * s[k]).sum::<f64>()) / m[i * n + i];
    }
    for i in (0..n).rev() {
        s[i] = (s[i] - (i + 1..n).map(|k| m[k * n + i] * s[k]).sum::<f64>()) / m[i * n + i];
    }
}
fn inverse(h: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = h.to_vec();
    (0..n).for_each(|i| m[i * n + i] += 1e-9);
    lower(&mut m, n)?;
    let mut out = vec![0.0; n * n];
    for c in 0..n {
        let mut s = vec![0.0; n];
        s[c] = 1.0;
        back(&m, &mut s, n);
        (0..n).for_each(|r| out[r * n + c] = s[r]);
    }
    Some(out)
}

pub type Shared = Arc<Problem>;
