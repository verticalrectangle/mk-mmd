//! What is left between a thing's outline and a photo's, piece by piece: every stretch of the outline that is off by the
//! form it belongs to, with how far it would have to go and which way, and what part of the whole miss it is. Their shares
//! add up to nearly all that keeps the outline from a hundred percent, so nothing that is left stays unsaid.
//!
//! Then each form as one piece: is what is off about it mostly that it stands wrong, is turned, or is too large? Then one
//! number of it mends many places at once, and which one is said ([`Whole`]).
use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use super::cut::{areas, beside, numbers, widest};
use super::report::{length, place, way};
use super::{Look, Mask, Outline};
use crate::fit::near::{Near, Spot, of_mask, spots};

/// A stretch of a form's outline that lies off the photo's.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stretch {
    pub form: String,
    /// Where it is farthest off in the photo's pixels.
    pub photo: [f64; 2],
    /// Where it begins and ends on the thing, and where it is farthest off, metres.
    pub from: [f64; 3],
    pub till: [f64; 3],
    pub worst: [f64; 3],
    /// Along the outline, metres.
    pub long: f64,
    /// How the outline has to move, on average.
    pub to: [f64; 3],
    pub off: f64,
    pub most: f64,
    /// Beyond the photo's outline: the form is too large there, or stands too far out.
    pub over: bool,
    /// What it costs of the overlap, 0 to 1.
    pub share: f64,
}

/// A patch only one of the two covers, which no edge of the other explains: a gap the thing has and the photo has not, a part
/// that is missing or too many.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Patch {
    /// The form next to it, and where, metres.
    pub form: String,
    pub at: [f64; 3],
    /// Its middle in the photo's pixels, and how wide and high it is there, metres.
    pub photo: [f64; 2],
    pub size: [f64; 2],
    /// The thing covers it and the photo does not.
    pub over: bool,
    /// A part of its rim hardly shows in the photo: the thing may be there in the ground's own colour.
    pub faint: bool,
    pub share: f64,
}

impl Patch {
    pub fn says(&self) -> String {
        let (size, by) = (format!("{} x {}", length(self.size[0]), length(self.size[1])), format!("next to {} at {}", self.form, place(DVec3::from(self.at))));
        let at = format!("about ({:.0}, {:.0}) of the photo", self.photo[0], self.photo[1]);
        let what = match (self.over, self.faint) {
            (true, true) => "covered, but open in the photo, or there in just the ground's colour: that point under `on` says the latter",
            (true, false) => "covered, but open in the photo",
            _ => "open, but the photo shows the thing there",
        };
        format!("{:.2} %  {size} {by}, {at}: {what}", 100.0 * self.share)
    }
}

/// All that is left between two outlines.
pub struct Left {
    pub runs: Vec<Stretch>,
    pub patches: Vec<Patch>,
    pub wholes: Vec<Whole>,
    /// What both cover of what either covers, where the photo tells.
    pub overlap: f64,
    /// Patches the photo does not tell of, in words.
    pub unknown: Vec<String>,
    /// How much of the thing that is, 0 to 1.
    pub dark: f64,
    /// By pixel: nothing is measured there.
    pub untold: Vec<bool>,
}

/// What one change of a whole form would take away.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Whole {
    pub form: String,
    /// `move`, `turn`, `size`.
    pub kind: String,
    /// Metres in the world; for a size, how much longer it gets along each axis of the picture.
    pub by: [f64; 3],
    /// Degrees about the line of sight, counter-clockwise in the photo.
    pub turn: f64,
    /// Longer than now across the photo and up it, as factors.
    pub grow: [f64; 2],
    /// What the form costs of the overlap now, and what of it goes.
    pub share: f64,
    pub takes: f64,
}

impl Stretch {
    pub fn says(&self) -> String {
        let v = |a: [f64; 3]| DVec3::from(a);
        let how = format!("{} too far {}", length(self.off), way(-v(self.to)));
        let worst = if self.most > 1.4 * self.off { format!(", {} at {}", length(self.most), place(v(self.worst))) } else { String::new() };
        let worst = format!("{worst}; ({:.0}, {:.0}) of the photo", self.photo[0], self.photo[1]);
        let run = if self.long > 2.0 * self.most { format!("{} from {} to {}", length(self.long), place(v(self.from)), place(v(self.till))) } else { format!("at {}", place(v(self.worst))) };
        format!("{:.2} %  {}, {run}: {how}{worst}", 100.0 * self.share, self.form)
    }
}

impl Whole {
    pub fn says(&self) -> String {
        let by = DVec3::from(self.by);
        let mut how = Vec::new();
        if self.kind == "turn" && self.turn.abs() > 0.05 {
            how.push(format!("turned {:.1} degrees {} in the photo", self.turn.abs(), if self.turn > 0.0 { "counter-clockwise" } else { "clockwise" }));
        }
        if self.kind == "size" {
            for (k, name) in ["wide", "high"].iter().enumerate() {
                if (self.grow[k] - 1.0).abs() > 0.004 {
                    how.push(format!("{:.3} times as {name} in the photo", self.grow[k]));
                }
            }
        }
        if by.length() > 1e-6 {
            how.push(format!("moved {} {}", length(by.length()), way(by)));
        }
        format!("{} as one piece {}: {:.0} % of its {:.2} % goes", self.form, how.join(" and "), 100.0 * self.takes, 100.0 * self.share)
    }
}

/// A place of the outline with what it stands for.
struct Off {
    s: Spot,
    /// Pixels of outline it stands for.
    ds: f64,
    /// Outside of the photo's outline: above zero, pixels.
    off: f64,
}

/// What is left between the thing's outline `own` and the photo's, `photo` at its size and `shown` its outline.
pub fn left(look: &Look, own: &Outline, photo: &Mask, shown: &Outline) -> Left {
    let v = &own.view;
    let size @ [w, h] = own.size;
    let px = own.pixel();
    let (theirs, _) = of_mask(&photo.on, photo.size);
    let theirs = Near::new(theirs, photo.size);
    let cap = h.max(w) as f32 * 0.06;
    let pixel = |p: [f32; 2]| (p[1].max(0.0) as usize).min(h - 1) * w + (p[0].max(0.0) as usize).min(w - 1);
    let blind = |p: [f32; 2]| !photo.blind.is_empty() && photo.blind[pixel(p)];
    let faint = |p: [f32; 2]| !photo.faint.is_empty() && photo.faint[pixel(p)];
    let bit = |o: &Outline, i: usize| o.bits[i / w * o.words + i % w / 64] >> (i % w % 64) & 1 == 1;
    let told = |i: usize| photo.untold.is_empty() || !photo.untold[i];
    // where only one of them is
    let odd: Vec<bool> = (0..w * h).map(|i| bit(own, i) != bit(shown, i) && told(i)).collect();
    let mut any = (0..w * h).filter(|&i| (bit(own, i) || bit(shown, i)) && (told(i) || bit(own, i) && bit(shown, i))).count().max(1) as f64;
    let mut explained = vec![false; w * h];
    let mut all: Vec<Off> = Vec::new();
    for s in spots(own, look, None) {
        // each place of the outline is met by a row and by a column: the one that crosses it more squarely counts
        let row = (s.at[1].fract() - 0.5).abs() < 1e-4;
        let (n, beside) = (s.out[usize::from(!row)].abs(), s.out[usize::from(row)].abs());
        if n < beside || (n == beside && !row) {
            continue;
        }
        let Some(hit) = theirs.from(s.at, s.out, cap, 0.35) else { continue };
        let there = theirs.spots[hit.spot].at;
        // the way from the one edge to the other is where only one of them is: else it is another edge's
        let steps = (hit.off.abs() * 2.0).ceil().max(1.0) as usize;
        let on_way = |k: usize| pixel([0, 1].map(|a| s.at[a] + (there[a] - s.at[a]) * k as f32 / steps as f32));
        // a faint edge far off may not be the thing's own at all
        if hit.off > 6.0 && faint(there) {
            continue;
        }
        if hit.off.abs() > 1.5 && (1..steps).filter(|&k| odd[on_way(k)]).count() * 5 < (steps - 1) * 4 {
            continue;
        }
        (0..=steps).for_each(|k| explained[on_way(k)] = true);
        if blind(there) {
            continue;
        }
        all.push(Off { s, ds: 1.0 / f64::from(n), off: f64::from(hit.off) });
    }

    // what no edge explains
    let mut patches = Vec::new();
    let mut unknown = Vec::new();
    let mut alone: Vec<bool> = odd.iter().zip(&explained).map(|(o, e)| *o && !e).collect();
    // a line a pixel wide is the two outlines' grain
    let thick: Vec<bool> = (0..w * h).map(|i| {
        let (x, y) = (i % w, i / w);
        (x.saturating_sub(1)..=x).any(|x| (y.saturating_sub(1)..=y).any(|y| x + 1 < w && y + 1 < h && [0, 1, w, w + 1].iter().all(|d| alone[y * w + x + d])))
    }).collect();
    alone = thick;
    let (id, sizes) = areas(&alone, size);
    let mut boxes = std::collections::HashMap::new();
    for i in (0..w * h).filter(|&i| alone[i]) {
        let b = boxes.entry(id[i]).or_insert_with(|| ([usize::MAX, usize::MAX, 0, 0], [0usize; 4], 0usize, bit(own, i)));
        let (x, y) = (i % w, i / w);
        b.0 = [b.0[0].min(x), b.0[1].min(y), b.0[2].max(x), b.0[3].max(y)];
        for k in beside(i, size) {
            // its border with the photo's outline, and how much of that the photo does not show
            if bit(shown, k) != bit(shown, i) {
                b.1[usize::from(!photo.blind.is_empty() && (photo.blind[k] || photo.blind[i]))] += 1;
                b.1[2] += usize::from(!photo.faint.is_empty() && (photo.faint[k] || photo.faint[i]));
            } else if bit(own, k) != bit(own, i) {
                b.1[3] += 1;
            }
        }
        b.2 += 1;
    }
    let said: Vec<u32> = photo.said.iter().filter(|&&i| alone[i]).map(|&i| id[i]).collect();
    let mut boxes: Vec<_> = boxes.into_iter().filter(|b| b.1.2 >= 6 && sizes[b.0 as usize] as f64 > 2e-4 * any).collect();
    boxes.sort_unstable_by_key(|b| b.0);
    let near = Near::new(spots(own, look, None), size);
    let mut lost = std::collections::HashSet::new();
    let mut dark = 0.0;
    for (k, (b, [seen, not, faint, own_edge], n, over)) in boxes {
        let mid = [(b[0] + b[2] + 1) as f32 / 2.0, (b[1] + b[3] + 1) as f32 / 2.0];
        let around = [0.0f32, 1.0, 2.0, 3.0].map(|q| (q * std::f32::consts::FRAC_PI_2).sin_cos());
        let next = around.iter().filter_map(|&(s, c)| near.from(mid, [c, s], w.max(h) as f32 / 3.0, 0.0)).min_by(|a, b| a.off.abs().total_cmp(&b.off.abs()));
        let Some(next) = next else { continue };
        let o = Off { s: near.spots[next.spot], ds: 0.0, off: 0.0 };
        let form = look.forms[o.s.form as usize].name.clone();
        // it ends where the photo shows no edge, or for a good part hardly one, and is open to the ground: a side of the thing
        // in just the ground's colour looks like that, and so does a thing that is not there
        let hardly = over && 6 * (faint + not) > seen + not && 12 * own_edge > seen + not + own_edge;
        if said.contains(&k) || not > seen || hardly {
            any -= n as f64;
            lost.insert(k);
            dark += n as f64;
            if n as f64 > 2e-3 * any {
                let at = format!("about ({:.0}, {:.0}) of the photo", f64::from(mid[0]) * photo.scale, f64::from(mid[1]) * photo.scale);
                let part = 100.0 * n as f64 / any;
                unknown.push(if said.contains(&k) {
                    format!("{form} {at} is said to be there, and the photo shows no edge of it: {part:.1} % of the thing, not measured")
                } else {
                    format!("whether {form} is there, {at}, does not show against the ground: {part:.1} % of the thing, not measured")
                });
            }
            continue;
        }
        patches.push((o, Patch {
            form,
            at: [0.0; 3],
            photo: mid.map(|m| f64::from(m) * photo.scale),
            size: [(b[2] + 1 - b[0]) as f64 * px, (b[3] + 1 - b[1]) as f64 * px],
            over,
            faint: over && faint + not > 0,
            share: n as f64,
        }));
    }
    let both = (0..w * h).filter(|&i| bit(own, i) && bit(shown, i)).count() as f64;
    let mut untold: Vec<bool> = (0..w * h).map(|i| alone[i] && lost.contains(&id[i])).collect();
    if !lost.is_empty() {
        untold = widest(&numbers(&untold), size, 3).iter().map(|v| *v > 0.5).collect();
    }
    if !photo.blind.is_empty() {
        untold.iter_mut().zip(&photo.blind).for_each(|(u, b)| *u |= b);
    }

    let mut out = Vec::new();
    // what hangs together: the same form, the same side of the photo's outline, hardly a gap
    const NEXT: f32 = 4.0;
    let mut cells: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
    let cell = |p: [f32; 2]| ((p[0] / NEXT).floor() as i32, (p[1] / NEXT).floor() as i32);
    let large = |o: &Off| o.off.abs() > 0.6;
    all.iter().enumerate().filter(|o| large(o.1)).for_each(|(i, o)| cells.entry(cell(o.s.at)).or_default().push(i));
    let mut seen = vec![false; all.len()];
    let world = |o: &Off| {
        let f = &look.forms[o.s.form as usize];
        let [a, b] = o.s.ends.map(|e| f.world(f.body.v[e as usize]));
        let mut t = f64::from(o.s.t);
        if let Some(d) = v.distance {
            let far = |p: DVec3| d - (p - v.centre).dot(v.toward());
            let (za, zb) = (far(a), far(b));
            t = t * za / (zb + t * (za - zb));
        }
        a.lerp(b, t)
    };
    let mut patches: Vec<Patch> = patches.into_iter().map(|(o, p)| Patch { at: world(&o).to_array(), share: p.share / any, ..p }).collect();
    patches.sort_by(|a, b| b.share.total_cmp(&a.share));
    for i in 0..all.len() {
        if seen[i] || !large(&all[i]) {
            continue;
        }
        seen[i] = true;
        let mut run = vec![i];
        let mut k = 0;
        while k < run.len() {
            let a = &all[run[k]];
            k += 1;
            let (x, y) = cell(a.s.at);
            for c in (x - 1..=x + 1).flat_map(|x| (y - 1..=y + 1).map(move |y| (x, y))) {
                for &j in cells.get(&c).into_iter().flatten() {
                    let b = &all[j];
                    let near = (a.s.at[0] - b.s.at[0]).hypot(a.s.at[1] - b.s.at[1]) <= NEXT && a.s.out[0] * b.s.out[0] + a.s.out[1] * b.s.out[1] > 0.3;
                    if !seen[j] && near && b.s.form == all[i].s.form && (b.off > 0.0) == (all[i].off > 0.0) {
                        seen[j] = true;
                        run.push(j);
                    }
                }
            }
        }
        let long: f64 = run.iter().map(|&j| all[j].ds).sum();
        let area: f64 = run.iter().map(|&j| all[j].ds * all[j].off.abs()).sum();
        let far = |from: [f32; 2]| *run.iter().max_by(|&&a, &&b| {
            let d = |i: usize| (all[i].s.at[0] - from[0]).hypot(all[i].s.at[1] - from[1]);
            d(a).total_cmp(&d(b))
        }).expect("one at least");
        let from = far(all[i].s.at);
        let till = far(all[from].s.at);
        let worst = *run.iter().max_by(|&&a, &&b| all[a].off.abs().total_cmp(&all[b].off.abs())).expect("one at least");
        let mut to = DVec2::ZERO;
        run.iter().for_each(|&j| to -= DVec2::new(f64::from(all[j].s.out[0]), -f64::from(all[j].s.out[1])) * all[j].off * all[j].ds / long);
        let to = to.normalize_or_zero() * area / long;
        out.push(Stretch {
            form: look.forms[all[i].s.form as usize].name.clone(),
            photo: all[worst].s.at.map(|v| f64::from(v) * photo.scale),
            from: world(&all[from]).to_array(),
            till: world(&all[till]).to_array(),
            worst: world(&all[worst]).to_array(),
            long: long * px,
            to: ((v.right * to.x + v.up * to.y) * px).to_array(),
            off: area / long * px,
            most: all[worst].off.abs() * px,
            over: all[i].off > 0.0,
            share: area / any,
        });
    }
    out.sort_by(|a, b| b.share.total_cmp(&a.share));

    let mut wholes: Vec<Whole> = (0..look.forms.len() as u32)
        .filter_map(|f| {
            let own: Vec<&Off> = all.iter().filter(|o| o.s.form == f).collect();
            whole(&own, any).map(|(kind, x, takes, share)| Whole {
                form: look.forms[f as usize].name.clone(),
                kind: kind.into(),
                by: ((v.right * x[0] - v.up * x[1]) * px).to_array(),
                turn: -x[4].to_degrees(),
                grow: [1.0 + x[2], 1.0 + x[3]],
                share,
                takes,
            })
        })
        .collect();
    // what hardly brings anything is not worth a change
    wholes.retain(|w| w.takes * w.share > 5e-4);
    wholes.sort_by(|a, b| (b.takes * b.share).total_cmp(&(a.takes * a.share)));
    Left { runs: out, patches, wholes, overlap: both / any, unknown, dark: dark / (any + dark), untold }
}

/// The one change of a form that takes most of what is off about it: its shift (pixels, y down), growth across and down, turn.
fn whole(own: &[&Off], any: f64) -> Option<(&'static str, [f64; 5], f64, f64)> {
    let long: f64 = own.iter().map(|o| o.ds).sum();
    let area: f64 = own.iter().map(|o| o.ds * o.off.abs()).sum();
    // a pixel's part all along it is the grain of the photo, not a miss
    if long < 12.0 || area / any < 8e-4 || area / long < 0.3 {
        return None;
    }
    let at = |o: &Off| DVec2::new(f64::from(o.s.at[0]), f64::from(o.s.at[1]));
    let mid = own.iter().map(|o| at(o) * o.ds).sum::<DVec2>() / long;
    let size = (own.iter().map(|o| (at(o) - mid).length_squared() * o.ds).sum::<f64>() / long).sqrt().max(1.0);
    let row = |o: &Off| {
        let (n, p) = (DVec2::new(f64::from(o.s.out[0]), f64::from(o.s.out[1])), (at(o) - mid) / size);
        [n.x, n.y, n.x * p.x, n.y * p.y, n.y * p.x - n.x * p.y]
    };
    let mut best: Option<(&'static str, [f64; 5], f64)> = None;
    for (kind, free) in [("move", &[0usize, 1][..]), ("size", &[0, 1, 2, 3]), ("turn", &[0, 1, 4])] {
        let mut x = [0f64; 5];
        // a few rounds, in which what does not go along counts less
        for round in 0..6 {
            let k = free.len();
            let (mut m, mut r) = (vec![0.0; k * k], vec![0.0; k]);
            for o in own {
                let a = row(o);
                let left = o.off + (0..5).map(|i| a[i] * x[i]).sum::<f64>();
                let w = o.ds / if round == 0 { 1.0 + o.off.abs() } else { 0.5 + left.abs() };
                for i in 0..k {
                    r[i] -= w * a[free[i]] * o.off;
                    (0..k).for_each(|j| m[i * k + j] += w * a[free[i]] * a[free[j]]);
                }
            }
            // what its edges hardly show does not move
            let trace: f64 = (0..k).map(|i| m[i * k + i]).sum();
            (0..k).for_each(|i| m[i * k + i] += 0.01 * trace);
            let s = crate::fit::solve::solved(&mut m, &r, k)?;
            free.iter().zip(&s).for_each(|(&i, s)| x[i] = *s);
        }
        let left: f64 = own.iter().map(|o| o.ds * (o.off + row(o).iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()).abs()).sum();
        let takes = 1.0 - left / area;
        // a form that would be half or twice as large is another form
        let grown = [2, 3].iter().all(|&i| (x[i] / size).abs() < 0.4);
        // what moves less is the simpler answer
        if grown && takes > best.as_ref().map_or(0.45, |b| b.2 + 0.12) {
            best = Some((kind, x, takes));
        }
    }
    let (kind, mut x, takes) = best?;
    (2..5).for_each(|i| x[i] /= size);
    Some((kind, x, takes, area / any))
}
