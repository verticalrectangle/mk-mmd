//! mk finds the numbers. An agent writes how a thing is made, with sizes as `param(value, low, high)`, and gives photos;
//! [`fit`] moves the parameters within their ranges, and each photo's camera, until the outlines lie on each other and
//! the file's checks hold. The numbers go back into the text.
//!
//! ```ignore
//! let ask = Ask { photos: vec![Photo { path: "side.jpg".into(), ..Default::default() }], ..Default::default() };
//! let got = fit(&source::open("mug.shape")?, &ask)?;
//! got.text;      // the file with its new numbers
//! got.words();   // what each parameter ended at, how sure that is, what is left and where
//! ```
//!
//! **What a photo cannot tell is said.** A parameter no picture shows keeps the file's value and is named as unseen; one
//! that only goes with another is named with it; without a known size only the proportions are sure.
//! **Checks are limits.** A result that breaks one is an error that names it.
//! **It has a time.** [`Ask::seconds`]: when they are over, the best so far is the answer. A file so slow that they allow
//! fewer than a hundred tries is refused at once, with what a try takes.
//!
//! | File | What |
//! |---|---|
//! | [`photo`] | photos, named points, known sizes; edges within a photo |
//! | [`camera`] | a photo's camera and its seven numbers |
//! | [`near`] | how far a place is from an outline |
//! | [`crew`] | threads that keep the file warm |
//! | [`line`] | parameters that only move points: no run of the file |
//! | [`solve`] | how far off a try is; Gauss-Newton |
//! | [`write`] | the numbers put back into the text |
//! | [`compare`] | the thing as it is on the photos |
//! | [`trace`] | a photo's outline as points |
//! | [`cli`] | `mk shape fit` |

pub mod camera;
pub mod cli;
pub mod compare;
pub mod crew;
pub mod line;
pub mod near;
pub mod photo;
pub mod solve;
pub mod trace;
pub mod write;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};

pub use camera::Cam;
pub use photo::{Photo, Point, Ready, Size};
use photo::{FINE, MIDDLE, ROUGH};
use solve::{How, Knob, Problem, Shared, Sure, Try};

use crate::eyes::{Against, SIDES, View, against};
use crate::host::source::Source;
use crew::Crew;
use line::Lines;

/// What a fit is asked.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Ask {
    pub photos: Vec<Photo>,
    pub sizes: Vec<Size>,
    /// Parameters that stay as they are.
    pub keep: Vec<String>,
    /// Things it may make in the search.
    pub tries: usize,
    /// How long it may take, by the clock.
    pub seconds: f64,
    pub threads: usize,
    pub seed: u64,
}
impl Default for Ask {
    fn default() -> Ask {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        Ask { photos: Vec::new(), sizes: Vec::new(), keep: Vec::new(), tries: 6000, seconds: 8.0, threads, seed: 1 }
    }
}

/// How well a parameter is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Known {
    Sure,
    /// The photos allow a wide range.
    Loose,
    /// No photo shows it: it is what the file had.
    Unseen,
    /// It was not to be moved.
    Kept,
}
/// Where a parameter ended.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Found {
    pub name: String,
    pub was: f64,
    pub now: f64,
    /// It may be off by that much either way.
    pub by: f64,
    pub known: Known,
    /// It stands at the end of its range: a wider one may do better.
    pub at_end: bool,
    /// The one it cannot be told apart from.
    pub with: Option<String>,
}
#[derive(Clone, Debug)]
pub struct Shot {
    pub name: String,
    pub cam: Cam,
    /// The file as it was, from the camera that suits it best.
    pub before: Against,
    pub before_cam: Cam,
    pub after: Against,
}
#[derive(Clone, Debug)]
pub struct Fit {
    pub text: String,
    pub params: Vec<Found>,
    pub shots: Vec<Shot>,
    /// Only the thing's proportions are known: nothing says how large it is.
    pub no_size: bool,
    /// Pixels of a picture 256 high between the outlines.
    pub rms: f64,
    /// Things that were made, by how many runs of the file, and the seconds it all took.
    pub tries: usize,
    pub runs: usize,
    pub seconds: f64,
    /// Of one try, on each thread.
    pub each: f64,
    /// The time was over before the search was.
    pub cut: bool,
    pub cost: f64,
}

/// A stream of draws, the same for the same seed.
struct Draw(u64);
impl Draw {
    fn one(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bell(&mut self) -> f64 {
        (-2.0 * (1.0 - self.one()).ln()).sqrt() * (std::f64::consts::TAU * self.one()).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.one() * n as f64) as usize).min(n - 1)
    }
}

/// Fits a file to photos.
pub fn fit(source: &Source, ask: &Ask) -> Result<Fit> {
    fit_said(source, ask, &|_| ())
}
/// The same; what a try takes is said before the search begins.
pub fn fit_said(source: &Source, ask: &Ask, say: &dyn Fn(&str)) -> Result<Fit> {
    let from = Instant::now();
    let photos = ask.photos.iter().map(|p| p.ready().map(Arc::new)).collect::<Result<Vec<_>>>()?;
    fit_from(source, ask, photos, from, say)
}
/// So many tries at least make a fit.
const LEAST: f64 = 100.0;
/// From so many seconds a run on it is worth learning which parameters need none.
const SLOW: f64 = 0.004;
/// So much of the time is left for how sure the numbers are, and for the last run.
const LAST: f64 = 0.2;

/// The same with the photos made ready ([`Photo::of`]).
pub fn fit_ready(source: &Source, ask: &Ask, photos: Vec<Arc<Ready>>, from: Instant) -> Result<Fit> {
    fit_from(source, ask, photos, from, &|_| ())
}
fn fit_from(source: &Source, ask: &Ask, photos: Vec<Arc<Ready>>, from: Instant, say: &dyn Fn(&str)) -> Result<Fit> {
    let ready = Instant::now();
    // a fit to a wrong outline is a wrong file
    for (p, r) in ask.photos.iter().zip(&photos) {
        if let Some(why) = r.mask.unsure() {
            bail!("{}: its outline is not sure, nothing was fitted: {why}; or give a `mask`", p.name());
        }
    }
    ensure!(ask.seconds > 0.0, "a fit takes some seconds, not {}", ask.seconds);
    ensure!(!photos.is_empty(), "a fit needs a photo");
    let mut bench = source.bench()?;
    let made = bench.run(&source.text, &source.file, &[], 0.0).map_err(|e| anyhow!("{e}"))?;
    let look = crate::eyes::Eyes::default().look(&made.thing.items());
    ensure!(look.forms.iter().any(|f| !f.backdrop), "{}: it makes nothing", source.file);
    for k in &ask.keep {
        ensure!(made.knobs.iter().any(|p| p.name == *k), "no parameter {k:?}: {}", made.knobs.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", "));
    }
    let knobs: Vec<Knob> = made
        .knobs
        .iter()
        .filter_map(|k| {
            let (lo, hi) = (k.lo?, k.hi?);
            (hi > lo).then(|| Knob { name: k.name.clone(), was: k.value.as_f64().unwrap_or(lo), lo, hi, whole: k.value.is_i64() })
        })
        .collect();
    ensure!(!knobs.is_empty(), "{}: no size of it may move: write some as param(value, low, high)", source.file);
    for s in &ask.sizes {
        s.check(&look)?;
    }
    for p in photos.iter().flat_map(|p| &p.points) {
        photo::point(&look, &made.thing, &p.0)?;
    }
    let once = ready.elapsed().as_secs_f64();
    let np = knobs.len();
    let kept: Vec<bool> = knobs.iter().map(|k| ask.keep.contains(&k.name)).collect();
    let lens = ask.photos.iter().map(|p| p.lens.is_some()).collect();
    let problem: Shared = Arc::new(Problem { knobs, photos, sizes: ask.sizes.clone(), lens });
    let threads = ask.threads.max(1);
    let start: Vec<f64> = problem.knobs.iter().map(|k| k.was).collect();

    // what a try takes, and whether the time allows enough of them
    let left = |part: f64| (ask.seconds * part - from.elapsed().as_secs_f64()).max(0.0);
    let triangles: usize = look.forms.iter().map(|f| f.body.tri.len()).sum();
    let refuse = |each: f64, allows: f64, before: f64| {
        let need = (before + LEAST * each / threads as f64) / (1.0 - LAST);
        // the file is quick enough: it was the photos
        let cutting = (ready - from).as_secs_f64();
        if need - cutting / (1.0 - LAST) <= ask.seconds {
            return anyhow!(
                "{}: reading the photos and finding the thing in them took {cutting:.1} of the {} s, which left too few for a fit. An agent's server keeps what was found: the same call again does not take \
                 that time. Else give it {:.0} s",
                source.file, ask.seconds, (need * 1.3).ceil()
            );
        }
        anyhow!(
            "{}: a try takes {} ({triangles} triangles; {threads} side by side): {} s allow {allows:.0}, and a fit needs {LEAST:.0} at least. Give it {:.0} s, or make the file lighter while it is fitted: fewer \
             points and cuts, and only the params the photo shows",
            source.file, spell(each), ask.seconds, (need * 1.3).ceil()
        )
    };
    let free: Vec<usize> = (0..np).filter(|&i| !kept[i]).collect();
    let nudged = {
        let (p, start) = (problem.clone(), start.clone());
        move |n: usize| {
            let mut x = start.clone();
            if n > 0 && !free.is_empty() {
                let i = free[(n - 1) % free.len()];
                let k = &p.knobs[i];
                let by = (k.hi - k.lo) * (0.05 + 0.01 * n as f64 / threads as f64);
                x[i] = if x[i] + by > k.hi { x[i] - by } else { x[i] + by };
            }
            p.sets(&x)
        }
    };
    // one alone first: a file too slow even so is refused before every thread has run it
    let lone = {
        let from = Instant::now();
        let made = bench.run(&source.text, &source.file, &nudged(1), 0.0).map_err(|e| anyhow!("{e}"))?;
        drop(crate::eyes::Eyes::default().look(&made.thing.items()));
        from.elapsed().as_secs_f64()
    };
    drop(bench);
    let allows = left(1.0 - LAST) * threads as f64 / lone.max(1e-9);
    if allows < LEAST {
        return Err(refuse(lone, allows, from.elapsed().as_secs_f64()));
    }
    let crew = Crew::new(source, threads)?;
    let mut each = crew.each(nudged.clone()).as_secs_f64();
    let warm = from.elapsed().as_secs_f64();
    let learning = (Lines::runs(kept.iter().filter(|k| !**k).count()) as f64 / threads as f64).ceil() + 2.0;
    if each > SLOW && !by_use(&made.thing, &problem.photos) && learning * each.max(once) < left(0.7) {
        if let Some(l) = Lines::learn(&crew, &problem, &kept) {
            crew.follow(Some(l));
            each = crew.each(nudged).as_secs_f64();
        }
    }
    let allows = left(1.0 - LAST) * threads as f64 / each.max(1e-9);
    if allows < LEAST {
        return Err(refuse(each, allows, warm));
    }
    say(&format!("a try takes {} on each of {threads} threads: {} s allow about {:.0}", spell(each), ask.seconds, allows));
    // two times how sure, a parameter some two tries on one thread; half of the time stays for the search
    let last = (4.0 * (np + 2) as f64 * each).clamp(ask.seconds * LAST, ask.seconds * 0.5);
    crew.until(from + std::time::Duration::from_secs_f64(ask.seconds - last));

    // the cameras, for the thing as the file has it
    let seen: Vec<Vec<Try>> = (0..problem.photos.len()).map(|k| cameras(&crew, &problem, &ask.photos[k], k, &start)).collect();
    if let Some(k) = seen.iter().position(Vec::is_empty) {
        bail!("{}: from no side does the thing look like it", ask.photos[k].name());
    }
    let first: Vec<Cam> = seen.iter().map(|s| s[0].cams[0]).collect();
    let look = Arc::new(look);
    let before = shots(&look, ask, &problem, &first)?;

    // from there to the photos, each of the likeliest cameras
    let n = seen.iter().map(Vec::len).max().unwrap_or(1).min(6);
    let mut pool: Vec<Try> = (0..n)
        .map(|i| Try { x: start.clone(), cams: seen.iter().map(|s| s[i.min(s.len() - 1)].cams[0]).collect(), cost: f64::INFINITY, broken: Vec::new() })
        .collect();
    let climb = |crew: &Crew, from: Vec<Try>, level: usize, steps: usize, scales: &'static [f64], inner: bool| -> Vec<Try> {
        let (p, kept) = (problem.clone(), kept.clone());
        let mut out = crew.map(from.len(), move |w, i| {
            let mut t = from[i].clone();
            for &scale in scales {
                t = p.climb(w, &t, How { level, steps, scale, inner, still: &kept }, false).0;
            }
            t
        });
        out.retain(|t| t.cost.is_finite());
        out.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        out
    };
    pool = climb(&crew, pool, MIDDLE, 30, &[12.0, 4.0], false);
    // a drawing of the thing itself comes that near: else the search, in case there is better
    let good = |t: &Try| t.broken.is_empty() && t.cost < 100.0 * 0.15f64.powi(2) * problem.photos.len() as f64;
    let whole = problem.knobs.iter().zip(&kept).any(|(k, s)| k.whole && !s);
    if (whole || !pool.first().is_some_and(good)) && np > 0 && !crew.late() {
        let mut found = search(&crew, &problem, &seen, &pool, &kept, ask);
        found.truncate(ask.threads.max(8));
        pool.extend(climb(&crew, found, MIDDLE, 30, &[8.0, 3.0], false));
    }
    pool.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    // the cameras were found for the file's first shape: look again from every side, one photo at a time
    for _ in 0..3 {
        let Some(best) = pool.first().filter(|t| !good(t) && !crew.late()).cloned() else { break };
        let mut from = Vec::new();
        for k in 0..problem.photos.len() {
            for t in cameras(&crew, &problem, &ask.photos[k], k, &best.x).into_iter().take(6) {
                let mut other = best.clone();
                other.cams[k] = t.cams[0];
                from.push(other);
            }
        }
        // seen from higher up a thing looks lower: tilt and width give way to each other, which a climb alone hardly leaves
        for tilt in [-0.3f64, -0.12, 0.12, 0.3] {
            for k in 0..=problem.photos.len() {
                let mut other = best.clone();
                let all = k == problem.photos.len();
                for (_, c) in other.cams.iter_mut().enumerate().filter(|c| all || c.0 == k) {
                    *c = c.moved(&[tilt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
                }
                from.push(other);
            }
        }
        pool.extend(climb(&crew, from, MIDDLE, 30, &[8.0, 3.0], false));
        pool.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        if pool[0].cost > best.cost * 0.98 {
            break;
        }
    }
    let cut = crew.late();
    distinct(&mut pool, &problem, if cut { 1 } else { 6 });
    pool = climb(&crew, pool, FINE, 50, &[2.0], true);
    let best = pool.first().context("no values give the thing at all")?.clone();
    if !best.broken.is_empty() {
        bail!("no fit within the ranges keeps every check. The nearest breaks: {}", best.broken.join("; "));
    }

    // what was made without the file has to be what the file makes
    if crew.follows() {
        let (sets, near) = (problem.sets(&best.x), problem.clone());
        let off = crew.map(1, move |w, _| {
            let (Ok(a), Ok((b, holds))) = (w.make(&sets), w.run_whole(&sets)) else { return None };
            let _ = &near;
            Some((solve::apart(&a.look, &b.look), holds))
        }).pop().flatten();
        match off {
            Some((off, _)) if off < 1e-5 => {}
            _ => crew.follow(None),
        }
        if let Some((_, false)) = off {
            crew.follow(None);
            let sets = problem.sets(&best.x);
            let broken = crew.map(1, move |w, _| w.broken(&sets)).pop().unwrap_or_default();
            bail!("the best fit breaks a check: {}", broken.join("; "));
        }
    }

    // how sure, and what the photos do not show back to where the file has it
    let began = Instant::now();
    let (mut best, mut sure) = settle(&crew, &problem, best, &kept);
    let again = from.elapsed() + began.elapsed() <= std::time::Duration::from_secs_f64(ask.seconds);
    let unseen = |s: &Sure| -> Vec<bool> { (0..np).map(|i| kept[i] || s.knobs[i].is_some_and(|o| blind(&problem.knobs[i], &o))).collect() };
    let still = unseen(&sure);
    if still.iter().zip(&kept).any(|(a, b)| a != b) {
        let mut t = best.clone();
        for i in (0..np).filter(|&i| still[i]) {
            t.x[i] = problem.knobs[i].was;
        }
        // no time to ask again how sure: only whether it is as good so
        let (t, s) = if again { settle(&crew, &problem, t, &still) } else { (weigh(&crew, &problem, t, &still), sure.clone()) };
        if t.broken.is_empty() && t.cost <= best.cost * 1.1 + 2.0 {
            let old = std::mem::replace(&mut sure, s);
            for i in (0..np).filter(|&i| still[i]) {
                sure.knobs[i] = old.knobs[i];
            }
            best = t;
        }
    }
    // another place as good is another answer: what differs is not sure
    for o in pool.iter().filter(|o| o.broken.is_empty() && o.cost <= best.cost * 1.1 + 0.5) {
        for i in 0..np {
            if let Some(s) = &mut sure.knobs[i] {
                s.by = s.by.max((o.x[i] - best.x[i]).abs() / 2.0);
            }
        }
    }
    let loose = |k: &Knob, by: f64, now: f64| by > (0.02 * now.abs()).max(0.002 * (k.hi - k.lo));
    let no_size = ask.sizes.is_empty() && (0..np).any(|i| sure.knobs[i].is_some_and(|s| !blind(&problem.knobs[i], &s) && loose(&problem.knobs[i], s.by, best.x[i]) && s.sized < 0.3 * s.by));
    let params: Vec<Found> = problem
        .knobs
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let now = best.x[i];
            let (known, by, with) = match &sure.knobs[i] {
                _ if kept[i] => (Known::Kept, 0.0, None),
                None => (Known::Sure, 0.0, None),
                Some(o) if blind(k, o) => (Known::Unseen, o.by.min(k.hi - k.lo), o.with),
                Some(o) if loose(k, o.by, now) => (Known::Loose, o.by.min(k.hi - k.lo), o.with),
                Some(o) => (Known::Sure, o.by, None),
            };
            let at_end = known != Known::Unseen && known != Known::Kept && (now - k.lo).min(k.hi - now) < 1e-4 * (k.hi - k.lo);
            Found { name: k.name.clone(), was: k.was, now, by, known, at_end, with: with.map(|j| problem.knobs[j].name.clone()) }
        })
        .collect();

    let moved: Vec<(String, String)> = params
        .iter()
        .zip(&problem.knobs)
        .filter(|(p, _)| !matches!(p.known, Known::Unseen | Known::Kept) || p.now != p.was)
        .map(|(p, k)| (p.name.clone(), if k.whole { format!("{}", p.now.round() as i64) } else { write::number(p.now.clamp(k.lo, k.hi), p.by) }))
        .collect();
    let (text, lost) = write::write(&source.text, &moved);
    ensure!(lost.is_empty(), "no line `{} = param(...)` in {} to write its number to", lost.join(", "), source.file);

    // what is offered is what the text gives
    let mut bench = source.bench()?;
    let made = bench.run(&text, &source.file, &[], 0.0).map_err(|e| anyhow!("the numbers written back: {e}"))?;
    if let Some(c) = made.thing.checks.iter().find(|c| !c.holds) {
        bail!("written back, the numbers just break a check: {}", c.says);
    }
    let look = crate::eyes::Eyes::default().look(&made.thing.items());
    let after = shots(&look, ask, &problem, &best.cams)?;
    let shots = before
        .into_iter()
        .zip(after)
        .enumerate()
        .map(|(k, (before, after))| Shot { name: ask.photos[k].name(), cam: best.cams[k], before, before_cam: first[k], after })
        .collect();
    Ok(Fit { text, params, shots, no_size, rms: sure.rms, tries: crew.tries.load(Ordering::Relaxed), runs: crew.runs.load(Ordering::Relaxed), each, cut, seconds: from.elapsed().as_secs_f64(), cost: best.cost })
}

/// 3.1 ms, 2.9 s.
fn spell(s: f64) -> String {
    if s < 0.1 { format!("{:.1} ms", s * 1e3) } else { format!("{s:.1} s") }
}
/// Whether a photo's named point is one of the thing's use points: only a run of the file says where that is.
fn by_use(thing: &crate::host::Thing, photos: &[Arc<Ready>]) -> bool {
    let named = |n: &str| thing.uses.values().filter_map(|l| l.as_array()).flatten().any(|u| u["name"] == n);
    photos.iter().flat_map(|p| &p.points).any(|p| named(&p.0))
}
/// Whether the photos say nothing of it: they leave most of its range open.
fn blind(k: &Knob, o: &solve::One) -> bool {
    o.blind || o.by.min(o.sized) > 0.4 * (k.hi - k.lo)
}

fn shots(look: &crate::eyes::Look, ask: &Ask, p: &Problem, cams: &[Cam]) -> Result<Vec<Against>> {
    ask.photos.iter().zip(&p.photos).zip(cams).map(|((a, r), c)| against(look, &a.name(), &r.mask, &c.view())).collect()
}

/// What a try costs as it stands.
fn weigh(crew: &Crew, p: &Shared, t: Try, still: &[bool]) -> Try {
    let (p, still) = (p.clone(), still.to_vec());
    crew.map(1, move |w, _| p.climb(w, &t, How { level: FINE, steps: 0, scale: 2.0, inner: true, still: &still }, false).0).pop().expect("one")
}
fn settle(crew: &Crew, p: &Shared, from: Try, still: &[bool]) -> (Try, Sure) {
    let (p, still) = (p.clone(), still.to_vec());
    let mut v = crew.map(1, move |w, _| p.climb(w, &from, How { level: FINE, steps: 20, scale: 2.0, inner: true, still: &still }, true));
    let (t, s) = v.pop().expect("one");
    let n = t.x.len();
    (t, s.unwrap_or(Sure { rms: f64::INFINITY, knobs: vec![None; n] }))
}

/// Tries of nearly the same values are one.
fn distinct(v: &mut Vec<Try>, p: &Problem, most: usize) {
    let same = |a: &Try, b: &Try| {
        let x = a.x.iter().zip(&b.x).zip(&p.knobs).all(|((a, b), k)| (a - b).abs() < 0.01 * (k.hi - k.lo));
        x && a.cams.iter().zip(&b.cams).all(|(a, b)| a.apart(b) < 2.0)
    };
    let mut out: Vec<Try> = Vec::new();
    for t in v.drain(..) {
        if out.len() < most && !out.iter().any(|o| same(o, &t)) {
            out.push(t);
        }
    }
    *v = out;
}

/// The angle of the long way of some places in a picture (y down), counted the way a camera turns; none: they have none.
fn long(at: impl Iterator<Item = [f32; 2]>) -> Option<f64> {
    let (mut n, mut s, mut q) = (0.0, [0.0f64; 2], [0.0f64; 3]);
    for [x, y] in at {
        let (x, y) = (f64::from(x), -f64::from(y));
        n += 1.0;
        s = [s[0] + x, s[1] + y];
        q = [q[0] + x * x, q[1] + x * y, q[2] + y * y];
    }
    let (a, b, c) = (q[0] / n - (s[0] / n).powi(2), q[1] / n - s[0] * s[1] / n / n, q[2] / n - (s[1] / n).powi(2));
    let d = ((a - c).powi(2) + 4.0 * b * b).sqrt();
    // near enough round
    (d > 0.2 * (a + c)).then(|| 0.5 * (2.0 * b).atan2(a - c))
}

/// The likeliest cameras of a photo for the thing as it is, the best first.
fn cameras(crew: &Crew, p: &Shared, photo: &Photo, k: usize, x: &[f64]) -> Vec<Try> {
    let (round, up): (Vec<f64>, Vec<f64>) = match photo.side.as_deref() {
        None => ((0..24).map(|i| i as f64 * 15.0).collect(), vec![-15.0, 0.0, 12.0, 25.0, 40.0, 60.0, 85.0]),
        Some("top") => (vec![0.0], vec![60.0, 75.0, 89.9]),
        Some("bottom") => (vec![0.0], vec![-60.0, -75.0, -89.9]),
        // from about there, as a picture of the thing is asked for
        Some(s) if !SIDES.contains(&s) => {
            let d = crate::host::draw::view(s).expect("it was read before").toward();
            let (at, high) = (d.x.atan2(-d.y).to_degrees(), d.z.clamp(-1.0, 1.0).asin().to_degrees());
            ([-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0].map(|d| at + d).to_vec(), [-20.0, -10.0, 0.0, 10.0, 20.0].map(|d| (high + d).clamp(-89.9, 89.9)).to_vec())
        }
        Some(s) => {
            let at = [("front", 0.0), ("right", 90.0), ("back", 180.0), ("left", 270.0)].iter().find(|a| a.0 == s).map_or(0.0, |a| a.1);
            ([-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0].map(|d| at + d).to_vec(), vec![-10.0, 0.0, 10.0, 20.0, 35.0])
        }
    };
    let lens = photo.lens.map_or_else(|| vec![0.1, 0.5], |d| vec![2.0 * (d.to_radians() / 2.0).tan()]);
    let all: Vec<[f64; 3]> = round.iter().flat_map(|&r| up.iter().flat_map({ let lens = lens.clone(); move |&u| lens.clone().into_iter().map(move |l| [r, u, l]) })).collect();
    let (q, start) = (p.clone(), x.to_vec());
    let tilted = photo.side.is_none();
    let mut found: Vec<Try> = crew
        .map(all.len(), move |w, i| {
            let m = w.make(&q.sets(&start)).ok()?;
            let l = &q.photos[k].levels[ROUGH];
            let [r, u, lens] = all[i];
            let (lo, hi) = m.look.frame();
            let place = |mut c: Cam| -> Option<Cam> {
                for _ in 0..2 {
                    c = c.onto(m.look.outline(&c.view(), l.size).frame()?, l.frame, l.size);
                }
                Some(c)
            };
            let c = place(Cam::from(r, u, (lo + hi) / 2.0, (hi - lo).length() * 1.2, lens))?;
            let mut all = vec![c];
            // a picture held askew: the long way of the one onto the long way of the other, either end up
            let own = m.look.outline(&c.view(), l.size).marks();
            if tilted && let (Some(a), Some(b)) = (long(own.iter().map(|m| m.at)), long(l.some.iter().map(|s| s.at))) {
                all.extend([a - b, a - b + std::f64::consts::PI].into_iter().filter_map(|t| place(c.moved(&[0.0, 0.0, t, 0.0, 0.0, 0.0, 0.0]))));
            }
            let one = |c: Cam| Try { x: start.clone(), cams: vec![c], cost: q.alone(k, &m, &c, ROUGH, 20.0), broken: Vec::new() };
            Some(all.into_iter().map(one).collect::<Vec<_>>())
        })
        .into_iter()
        .flatten()
        .flatten()
        .collect();
    found.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let mut few: Vec<Try> = Vec::new();
    for t in found {
        if few.len() < 16 && !few.iter().any(|o| o.cams[0].apart(&t.cams[0]) < 12.0) {
            few.push(t);
        }
    }
    let q = p.clone();
    let mut out = crew.map(few.len(), move |w, i| q.aim(w, k, &few[i]));
    out.retain(|t| t.cost.is_finite());
    out.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let mut few: Vec<Try> = Vec::new();
    for t in out {
        if !few.iter().any(|o| o.cams[0].apart(&t.cams[0]) < 3.0) {
            few.push(t);
        }
    }
    few
}

/// Differential evolution over the parameters; each try keeps the cameras that suit it best.
fn search(crew: &Crew, p: &Shared, seen: &[Vec<Try>], from: &[Try], kept: &[bool], ask: &Ask) -> Vec<Try> {
    let np = p.knobs.len();
    let many = (8 * np).clamp(48, 128);
    let mut d = Draw(ask.seed);
    let seen: Arc<Vec<Vec<Cam>>> = Arc::new(seen.iter().map(|s| s.iter().take(6).map(|t| t.cams[0]).collect()).collect());
    let try_all = |xs: Vec<Vec<f64>>, cams: Vec<Option<Vec<Cam>>>, least: Vec<f64>, round: u64| -> Vec<Try> {
        let (p, seen) = (p.clone(), seen.clone());
        crew.map(xs.len(), move |w, i| {
            let x = &xs[i];
            let mut d = Draw(round << 20 | i as u64);
            let none = Try { x: x.clone(), cams: seen.iter().map(|s| s[0]).collect(), cost: f64::INFINITY, broken: Vec::new() };
            if w.late() {
                return none;
            }
            let Ok(m) = w.make(&p.sets(x)) else { return none };
            let mut best = Vec::with_capacity(seen.len());
            for k in 0..seen.len() {
                let mut few = match &cams[i] {
                    Some(c) => vec![c[k]],
                    None => seen[k].clone(),
                };
                if cams[i].is_some() {
                    let by: [f64; camera::FREE] = std::array::from_fn(|j| d.bell() * if j < 3 { 0.05 } else if j == 6 && !p.lens[k] { 0.08 } else { 0.0 });
                    few.push(few[0].moved(&by));
                }
                let l = &p.photos[k].levels[ROUGH];
                let placed: Vec<Cam> = few.iter().filter_map(|c| Some(c.onto(m.look.outline(&c.view(), l.size).frame()?, l.frame, l.size))).collect();
                few.extend(placed);
                let one = few.into_iter().map(|c| (p.alone(k, &m, &c, ROUGH, 10.0), c)).min_by(|a, b| a.0.total_cmp(&b.0)).expect("one at least");
                best.push(one.1);
            }
            let mut cost = p.score(&m, x, &best, ROUGH, 10.0);
            // the checks are only asked of one that would stay
            if cost < least[i] {
                cost += solve::BROKEN * w.broken(&p.sets(x)).len() as f64;
            }
            Try { x: x.clone(), cams: best, cost, broken: Vec::new() }
        })
    };
    let fair = |x: f64, k: &Knob| if k.whole { x.round().clamp(k.lo, k.hi) } else { x.clamp(k.lo, k.hi) };
    let mut xs: Vec<Vec<f64>> = from.iter().map(|t| t.x.clone()).collect();
    let mut cams: Vec<Option<Vec<Cam>>> = from.iter().map(|t| Some(t.cams.clone())).collect();
    while xs.len() < many {
        let wide = xs.len() % 2 == 0;
        xs.push(p.knobs.iter().zip(kept).map(|(k, s)| if *s { k.was } else if wide { fair(k.lo + d.one() * (k.hi - k.lo), k) } else { fair(k.was + d.bell() * 0.15 * (k.hi - k.lo), k) }).collect());
        cams.push(None);
    }
    let mut all = try_all(xs, cams, vec![f64::INFINITY; many.max(from.len())], 1);
    let (mut best, mut idle, mut round) = (f64::INFINITY, 0, 2);
    while crew.tries.load(Ordering::Relaxed) < ask.tries && idle < 12 && !crew.late() {
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by(|&a, &b| all[a].cost.total_cmp(&all[b].cost));
        let now = all[order[0]].cost;
        idle = if now < best * 0.99 { 0 } else { idle + 1 };
        best = best.min(now);
        let (mut xs, mut cams) = (Vec::new(), Vec::new());
        for i in 0..all.len() {
            let good = &all[order[d.below(all.len() / 6 + 1)]];
            let (a, b) = (&all[d.below(all.len())], &all[d.below(all.len())]);
            let (f, cross, sure) = (0.4 + 0.5 * d.one(), 0.5 + 0.5 * d.one(), d.below(np));
            let own = &all[i];
            xs.push((0..np).map(|j| {
                if kept[j] || (j != sure && d.one() > cross) {
                    return own.x[j];
                }
                let k = &p.knobs[j];
                let v = own.x[j] + f * (good.x[j] - own.x[j]) + f * (a.x[j] - b.x[j]);
                // beyond an end: half way to it
                fair(if v < k.lo { (own.x[j] + k.lo) / 2.0 } else if v > k.hi { (own.x[j] + k.hi) / 2.0 } else { v }, k)
            }).collect());
            cams.push(Some(if d.one() < 0.5 { good.cams.clone() } else { own.cams.clone() }));
        }
        for (i, t) in try_all(xs, cams, all.iter().map(|t| t.cost).collect(), round).into_iter().enumerate() {
            if t.cost < all[i].cost {
                all[i] = t;
            }
        }
        round += 1;
    }
    all.retain(|t| t.cost.is_finite());
    all.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    distinct(&mut all, p, 16);
    all
}

/// Several ways to make the same thing, each fitted, the likest first; of two as like, the one with fewer numbers. The
/// number is the place in what was given; one that fits nothing comes last with why.
pub fn variants(sources: &[Source], ask: &Ask) -> Result<Vec<(usize, Result<Fit>)>> {
    ensure!(!sources.is_empty(), "no variants");
    let mut all: Vec<(usize, Result<Fit>)> = sources.iter().enumerate().map(|(i, s)| (i, fit(s, ask))).collect();
    // a tenth of a pixel is no difference
    let key = |f: &Result<Fit>| f.as_ref().map_or((f64::INFINITY, usize::MAX), |f| ((f.off() * 10.0).round(), f.params.len()));
    all.sort_by(|a, b| key(&a.1).partial_cmp(&key(&b.1)).expect("numbers"));
    Ok(all)
}

impl Fit {
    /// Between the outlines on average, thousandths of the picture's height.
    pub fn off(&self) -> f64 {
        self.shots.iter().map(|s| s.after.mean / s.cam.height * 1000.0).sum::<f64>() / self.shots.len() as f64
    }
    pub fn view(&self, photo: usize) -> View {
        self.shots[photo].cam.view()
    }
}
