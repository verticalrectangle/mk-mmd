//! A thing that moves: the moments at which something goes wrong that was right before.
use std::collections::BTreeMap;

use glam::DVec3;

use super::meet::Meet;
use super::{Eyes, Item, length, place};

/// The forms at one time.
#[derive(Clone, Debug)]
pub struct Moment {
    pub t: f64,
    pub items: Vec<Item>,
}

/// What one pair does over time.
#[derive(Default)]
struct Pair {
    /// Moments at which they touch.
    touch: Vec<usize>,
    /// Moments at which one goes deeper into the other than it ever rests in it: (moment, how deep, where).
    deep: Vec<(usize, f64, DVec3)>,
}

/// Runs of moments that follow each other.
fn runs(at: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &i in at {
        match out.last_mut() {
            Some(r) if r.1 + 1 == i => r.1 = i,
            _ => out.push((i, i)),
        }
    }
    out
}

/// What goes wrong in a movement, a line each with its times: a form that jumps, one that goes into another it
/// otherwise only touches or stays clear of, one that leaves what held it. `moments` in the order of time, evenly
/// apart. Forms that do not change shape are measured once.
pub fn watch(eyes: &mut Eyes, moments: &[Moment]) -> Vec<String> {
    let looks: Vec<_> = moments.iter().map(|m| eyes.look(&m.items)).collect();
    let mut out = Vec::new();
    if looks.len() < 2 {
        return out;
    }
    let time = |i: usize| format!("{:.2} s", moments[i].t);
    let span = |r: (usize, usize)| if r.0 == r.1 { format!("at {}", time(r.0)) } else { format!("from {} to {}", time(r.0), time(r.1)) };
    // jumps: a step many times what the form does in the steps before and after
    let names: Vec<String> = looks[0].forms.iter().map(|f| f.name.clone()).collect();
    for n in &names {
        let at: Vec<Option<DVec3>> = looks.iter().map(|l| l.forms.iter().find(|f| f.name == *n).map(|f| f.at)).collect();
        let size = looks[0].find(n).map_or(0.0, |f| f.size().length());
        let step: Vec<f64> = at.windows(2).map(|w| w[0].zip(w[1]).map_or(0.0, |(a, b)| a.distance(b))).collect();
        for i in 0..step.len() {
            let side = |k: Option<usize>| k.and_then(|k| step.get(k)).copied().unwrap_or(0.0);
            let around = side(i.checked_sub(1)).max(side(Some(i + 1)));
            if step[i] > 0.5 * size && step[i] > 6.0 * around + 1e-3 {
                out.push(format!("{n} jumps {} between {} and {}", length(step[i]), time(i), time(i + 1)));
            }
        }
    }
    let mut pairs: BTreeMap<(String, String), Pair> = BTreeMap::new();
    let mut least = f64::INFINITY;
    let mut met = super::report::Met::default();
    for (i, l) in looks.iter().enumerate() {
        let s = l.scale();
        least = least.min(s.near);
        let meets: Vec<Meet> = l.meets(&s, &mut met);
        for m in meets.iter().filter(|m| m.gap <= s.near || m.inside.is_some()) {
            let p = pairs.entry((l.forms[m.a].name.clone(), l.forms[m.b].name.clone())).or_default();
            p.touch.push(i);
            let deep = if m.inside.is_some() { l.forms[m.a].size().length().min(l.forms[m.b].size().length()) } else { m.sunk };
            p.deep.push((i, deep, if m.sunk > 0.0 { m.sunk_at } else { m.at }));
        }
    }
    let n = looks.len();
    for ((a, b), p) in &pairs {
        // how deep they are together most of the time is how they were made
        let mut d: Vec<f64> = p.deep.iter().map(|x| x.1).collect();
        d.sort_by(f64::total_cmp);
        let rest = if p.touch.len() * 2 > n { d[d.len() / 2] } else { 0.0 };
        let bad: Vec<usize> = p.deep.iter().filter(|x| x.1 > 1.5 * rest + least).map(|x| x.0).collect();
        for r in runs(&bad) {
            let w = p.deep.iter().filter(|x| (r.0..=r.1).contains(&x.0)).max_by(|x, y| x.1.total_cmp(&y.1)).expect("a run has a moment");
            out.push(format!("{a} goes {} into {b} {}, deepest at {} at {}", length(w.1), span(r), time(w.0), place(w.2)));
        }
        // held, let go, held again
        if p.touch.len() * 2 > n {
            for w in runs(&p.touch).windows(2) {
                out.push(format!("{a} and {b} come apart {}", span((w[0].1 + 1, w[1].0 - 1))));
            }
        }
    }
    // what nothing holds while it does not stand
    for (i, name) in names.iter().enumerate() {
        let alone: Vec<usize> = (0..n)
            .filter(|&k| {
                looks[k].forms.get(i).is_some_and(|f| f.name == *name && f.lo.z > looks[k].frame().0.z + 4.0 * least)
                    && !pairs.iter().any(|(p, v)| (p.0 == *name || p.1 == *name) && v.touch.contains(&k))
            })
            .collect();
        if alone.len() < n {
            for r in runs(&alone).into_iter().filter(|r| r.1 > r.0) {
                out.push(format!("nothing holds {name} {}", span(r)));
            }
        }
    }
    out
}
