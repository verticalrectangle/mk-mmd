//! The report of a look: what is where, how the forms stand to each other, what is wrong, what changed.
use glam::{DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::body::{Body, Rim, Sets};
use super::meet::{self, Meet};
use super::wall::spread;
use super::{Against, Look, Placed, View};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    /// A mistake whatever the thing is.
    Wrong,
    /// True, and most often a mistake: worth a look.
    Look,
}

/// Something wrong, in words, with where and how much for a program.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Problem {
    pub level: Level,
    /// `hole`, `open`, `inside out`, `flipped`, `doubled`, `thin`, `sliver`, `fold`, `one plane`, `floats`, `comes out`,
    /// `into`, `short`, `buried`, `twice`, `scale`, `broken`, `empty`.
    pub kind: String,
    pub form: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other: Option<String>,
    pub at: [f64; 3],
    /// Metres, square metres or a count, as the kind has it.
    pub amount: f64,
    pub says: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FormReport {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub size: [f64; 3],
    /// The middle of its box.
    pub at: [f64; 3],
    pub closed: bool,
    pub triangles: usize,
    pub pieces: usize,
    /// Cubic metres; 0 for a sheet.
    pub volume: f64,
    pub area: f64,
    /// The way through it: a twentieth is thinner than the first, a twentieth thicker than the second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinnest: Option<([f64; 3], f64)>,
    /// `mirror x`, `round z`, `almost mirror x`...
    pub same: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Relation {
    /// The form it is said of (the smaller of the two), and the other.
    pub form: String,
    pub other: String,
    /// `joins`, `touches`, `rests on`, `goes through`, `inside`, `near`.
    pub kind: String,
    pub at: [f64; 3],
    pub gap: f64,
    pub sunk: f64,
    pub places: u32,
    pub says: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Change {
    pub form: String,
    /// `new`, `gone`, `moved`, `turned`, `size`, `shape`, `open`, `faces`, `relation`, `outline`.
    pub kind: String,
    pub amount: f64,
    pub says: String,
}

/// A check of the file's own, as the file's host found it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Check {
    pub holds: bool,
    pub says: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Report {
    pub name: String,
    pub size: [f64; 3],
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub closed: bool,
    pub triangles: usize,
    /// How long the looking took.
    pub ms: f64,
    pub forms: Vec<FormReport>,
    pub relations: Vec<Relation>,
    pub changed: Vec<Change>,
    pub photos: Vec<Against>,
    pub problems: Vec<Problem>,
    pub checks: Vec<Check>,
}

// ------------------------------------------------------------------------------------------------ words
/// A length as one says it: `0.31 mm`, `4.2 mm`, `38 mm`, `1.240 m`.
pub fn length(m: f64) -> String {
    let mm = m.abs() * 1e3;
    match mm {
        _ if mm < 0.1 => format!("{mm:.3} mm"),
        _ if mm < 1.0 => format!("{mm:.2} mm"),
        _ if mm < 100.0 => format!("{mm:.1} mm"),
        _ if mm < 1000.0 => format!("{mm:.0} mm"),
        _ => format!("{:.3} m", m.abs()),
    }
}

/// A place: metres to the millimetre, or to a tenth of one on small things.
pub fn place(p: DVec3) -> String {
    let d = if p.abs().max_element() < 0.1 { 4 } else { 3 };
    let one = |x: f64| {
        let s = format!("{x:.d$}");
        let s = if s.trim_start_matches(['-', '0', '.']).is_empty() { "0".to_owned() } else { s };
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s }
    };
    format!("({}, {}, {})", one(p.x), one(p.y), one(p.z))
}

fn sizes(s: DVec3) -> String {
    let d = if s.max_element() < 0.02 { 4 } else { 3 };
    format!("{:.d$} x {:.d$} x {:.d$} m", s.x, s.y, s.z)
}

fn percent(x: f64) -> String {
    format!("{:.1} %", 100.0 * x)
}

/// Which way, in the thing's own words.
pub fn way(d: DVec3) -> String {
    let a = d.abs();
    let most = a.max_element();
    let names = [("+x", "-x"), ("+y (back)", "-y (front)"), ("up", "down")];
    let mut out: Vec<(f64, &str)> = (0..3).filter(|&i| a[i] > 0.35 * most).map(|i| (a[i], if d[i] > 0.0 { names[i].0 } else { names[i].1 })).collect();
    out.sort_by(|x, y| y.0.total_cmp(&x.0));
    out.iter().map(|x| x.1).collect::<Vec<_>>().join(" and ")
}

/// Whereabouts on a form a point is: `top`, `left side`, `middle`.
pub fn whereabouts(p: DVec3, lo: DVec3, hi: DVec3) -> &'static str {
    let s = (hi - lo).max(DVec3::splat(1e-9));
    let q = (p - lo) / s * 2.0 - 1.0;
    let a = q.abs();
    if a.z > 0.6 && a.z >= a.x.max(a.y) - 0.15 {
        return if q.z > 0.0 { "top" } else { "bottom" };
    }
    if a.max_element() < 0.5 {
        return "middle";
    }
    match (a.x >= a.y, a.x >= a.y && q.x > 0.0, q.y > 0.0) {
        (true, true, _) => "+x side",
        (true, false, _) => "-x side",
        (_, _, true) => "back",
        _ => "front",
    }
}

fn times(n: u32, one: &str) -> String {
    if n == 1 { format!("1 {one}") } else { format!("{n} {one}s") }
}

// ------------------------------------------------------------------------------------------------ measures of a thing
/// How every two forms stood at the last look, by their shapes and places.
#[derive(Default)]
pub struct Met(std::collections::HashMap<[u8; 32], Option<Meet>>);

/// Closer than `near` two forms touch; a gap over `far` is nobody's business.
pub struct Scale {
    pub near: f64,
    pub far: f64,
    pub diagonal: f64,
}

impl Look {
    pub fn scale(&self) -> Scale {
        let (lo, hi) = self.frame();
        let d = if lo.x <= hi.x { (hi - lo).length() } else { 0.0 };
        // in steps of a tenth: what counts as near stays the same while the whole grows a little, and with it all that is
        // known of forms that did not move
        let step = if d > 0.0 { 1.1f64.powf((d.ln() / 1.1f64.ln()).round()) } else { 0.0 };
        Scale { near: (0.002 * step).clamp(1e-4, 2e-3), far: (0.02 * step).clamp(5e-4, 0.02), diagonal: d }
    }

    /// Every two forms near each other.
    pub(super) fn meets(&self, s: &Scale, met: &mut Met) -> Vec<Meet> {
        let f = &self.forms;
        let mut by: Vec<usize> = (0..f.len()).filter(|&i| !f[i].body.tri.is_empty() && !f[i].backdrop).collect();
        by.sort_by(|&a, &b| f[a].lo.x.total_cmp(&f[b].lo.x));
        let mut two = Vec::new();
        for (k, &a) in by.iter().enumerate() {
            for &b in &by[k + 1..] {
                if f[b].lo.x > f[a].hi.x + s.far {
                    break;
                }
                if (f[a].lo - s.far).cmple(f[b].hi).all() && (f[b].lo - s.far).cmple(f[a].hi).all() {
                    two.push((a.min(b), a.max(b)));
                }
            }
        }
        two.sort_unstable();
        let key = |a: usize, b: usize| {
            let mut h = blake3::Hasher::new();
            for i in [a, b] {
                h.update(&f[i].key);
                h.update(bytemuck::cast_slice(&f[i].turn.to_cols_array()));
                h.update(bytemuck::cast_slice(&f[i].at.to_array()));
            }
            h.update(bytemuck::cast_slice(&[s.near, s.far]));
            *h.finalize().as_bytes()
        };
        let old = &met.0;
        let all: Vec<([u8; 32], Option<Meet>)> = two
            .into_par_iter()
            .map(|(a, b)| {
                let k = key(a, b);
                let m = match old.get(&k) {
                    Some(m) => m.clone().map(|m| m.renumbered(a, b)),
                    None => meet::meet(f, a, b, s.near, s.far),
                };
                (k, m)
            })
            .collect();
        met.0 = all.iter().cloned().collect();
        all.into_iter().filter_map(|x| x.1).collect()
    }
}

/// What hangs together: groups of pieces, the biggest first.
struct Group {
    /// (form, piece)
    pieces: Vec<(usize, usize)>,
    area: f64,
    lo: DVec3,
    hi: DVec3,
}

fn groups(look: &Look, meets: &[Meet], near: f64) -> Vec<Group> {
    let f = &look.forms;
    let mut first = vec![0u32];
    f.iter().for_each(|x| first.push(first[first.len() - 1] + x.body.pieces.len() as u32));
    let mut sets = Sets::new(first[f.len()] as usize);
    let near32 = near as f32;
    for (i, x) in f.iter().enumerate() {
        for (k, r) in x.body.inner().root.iter().enumerate() {
            sets.join(first[i] + k as u32, first[i] + r);
        }
        // a small form was measured by its own size: here its pieces touch when any two of the thing's would
        let n = x.body.pieces.len() as u32;
        if (2..4000).contains(&n) && !x.backdrop && (1..n).any(|k| sets.root(first[i] + k) != sets.root(first[i])) {
            meet::join(&x.body, &x.body, &meet::pose(x, x), near32, [first[i]; 2], &mut sets);
        }
    }
    for m in meets {
        let (a, b) = (&f[m.a], &f[m.b]);
        if m.gap <= near {
            meet::join(&a.body, &b.body, &meet::pose(a, b), near32, [first[m.a], first[m.b]], &mut sets);
        }
    }
    let solid: Vec<usize> = (0..f.len()).filter(|&i| f[i].body.solid() && !f[i].backdrop).collect();
    let mut out: Vec<Group> = Vec::new();
    let build = |sets: &mut Sets, out: &mut Vec<Group>| {
        out.clear();
        let mut number = std::collections::HashMap::new();
        for (i, x) in f.iter().enumerate().filter(|x| !x.1.backdrop) {
            for (k, p) in x.body.pieces.iter().enumerate() {
                let g = *number.entry(sets.root(first[i] + k as u32)).or_insert_with(|| {
                    out.push(Group { pieces: Vec::new(), area: 0.0, lo: DVec3::INFINITY, hi: DVec3::NEG_INFINITY });
                    out.len() - 1
                });
                let g = &mut out[g];
                g.pieces.push((i, k));
                g.area += p.area as f64;
                for c in 0..8 {
                    let q = Vec3::new(if c & 1 == 0 { p.lo.x } else { p.hi.x }, if c & 2 == 0 { p.lo.y } else { p.hi.y }, if c & 4 == 0 { p.lo.z } else { p.hi.z });
                    let w = x.world(q);
                    g.lo = g.lo.min(w);
                    g.hi = g.hi.max(w);
                }
            }
        }
        out.sort_by(|a, b| b.area.total_cmp(&a.area));
    };
    build(&mut sets, &mut out);
    if out.len() > 1 {
        // what lies wholly inside something touches nothing and is held all the same
        let mut joined = false;
        // (rain has thousands of drops, and none is held)
        for g in out[1..].iter().take(400) {
            let (i, k) = g.pieces[0];
            let p = f[i].world(f[i].body.v[f[i].body.pieces[k].vertex as usize]);
            let own = first[i] + k as u32;
            for &j in &solid {
                if p.cmplt(f[j].lo).any() || p.cmpgt(f[j].hi).any() {
                    continue;
                }
                let q = f[j].local(p);
                let b = &f[j].body;
                let keep = |t: u32| {
                    let c = b.piece[t as usize] as usize;
                    b.pieces[c].closed && !b.pieces[c].sheet && !(j == i && c == k)
                };
                if b.winding(q, &keep) != 0 {
                    // some piece that holds it: the nearest face's of those
                    if let Some(h) = b.tree.ray(q, Vec3::new(0.2713, 0.5121, 0.8149), 0.0, f32::INFINITY, &keep) {
                        joined |= sets.join(own, first[j] + b.piece[h.tri as usize]);
                    }
                }
            }
        }
        if joined {
            build(&mut sets, &mut out);
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------ the report
/// About how far a group is from the rest, and whose form is nearest: from its corners to the others' surfaces.
fn alone(look: &Look, g: &Group) -> Option<(f64, usize, DVec3)> {
    let own: std::collections::HashSet<(usize, usize)> = g.pieces.iter().copied().collect();
    let mut best: Option<(f64, usize, DVec3)> = None;
    for &(i, k) in g.pieces.iter().take(4) {
        let a = &look.forms[i];
        let mut corners: Vec<u32> = (0..a.body.tri.len()).filter(|&t| a.body.piece[t] == k as u32).flat_map(|t| a.body.tri[t]).collect();
        corners.sort_unstable();
        corners.dedup();
        for v in corners.iter().step_by(corners.len().div_ceil(160)) {
            let p = a.world(a.body.v[*v as usize]);
            for (j, b) in look.forms.iter().enumerate() {
                let far = best.map_or(f64::INFINITY, |x| x.0);
                if b.body.tri.is_empty() || b.backdrop || (p - b.hi).max(b.lo - p).max(DVec3::ZERO).length() > far {
                    continue;
                }
                let keep = |t: u32| !own.contains(&(j, b.body.piece[t as usize] as usize));
                if let Some((_, _, d)) = b.body.tree.nearest_of(b.local(p), far as f32, &keep)
                    && (d as f64) < far
                {
                    best = Some((d as f64, j, p));
                }
            }
        }
    }
    best
}

struct Found<'a> {
    look: &'a Look,
    out: Vec<Problem>,
}
impl Found<'_> {
    fn add(&mut self, level: Level, kind: &str, form: usize, other: Option<usize>, at: DVec3, amount: f64, says: String) {
        let name = |i: usize| self.look.forms[i].name.clone();
        self.out.push(Problem { level, kind: kind.into(), form: name(form), other: other.map(name), at: at.to_array(), amount, says });
    }
}

/// What is wrong with one form alone.
fn alone_wrong(o: &mut Found, i: usize, s: &Scale) {
    use Level::*;
    let f = &o.look.forms[i];
    let (b, n) = (&*f.body, &f.name);
    let full = b.hi.distance(b.lo) as f64;
    if b.broken > 0 {
        o.add(Wrong, "broken", i, None, f.at, b.broken as f64, format!("{n}: {} at no place (not a number)", times(b.broken, "point")));
    }
    if b.tri.is_empty() {
        o.add(Wrong, "empty", i, None, f.at, 0.0, format!("{n} has no faces"));
        return;
    }
    // rims
    let mut ends = Vec::new();
    let mut holes = Vec::new();
    for l in &b.loops {
        let sheet = b.pieces[l.piece as usize].sheet;
        match l.rim {
            // an opening cut in a sheet is a design; one that is a face or two is a face gone
            Rim::Hole if !sheet || (l.edges <= 6 && l.size[0] * l.size[1] < 5.0 * l.face) => holes.push(l),
            // an opening as wide as the piece is long is a mouth, not an end left open
            Rim::End if !sheet => ends.push(l),
            _ => {}
        }
    }
    // what goes into something, or has another piece all along its rim, shows no inside
    let covered = |l: &super::body::Loop| {
        let size = l.size[1];
        let into = f.world(l.at + l.out * (0.02 * size).max(1e-5));
        let along = |g: &Placed, own: bool| {
            let on = |p: &&Vec3| {
                let q = g.local(f.world(**p));
                g.body.tree.nearest_of(q, (0.12 * size).max(s.near as f32), &|t| !own || g.body.piece[t as usize] != l.piece).is_some()
            };
            l.some.iter().filter(on).count() * 4 >= l.some.len() * 3
        };
        o.look.forms.iter().enumerate().filter(|g| !g.1.backdrop).any(|(j, g)| {
            let close = (into - g.lo).min_element() > -(size as f64) && (g.hi - into).min_element() > -(size as f64);
            close && (g.body.holds(g.local(into)) || (j != i || b.pieces.len() > 1) && along(g, j == i))
        })
    };
    let ends: Vec<_> = ends.into_iter().filter(|l| {
        let at = f.world(l.at);
        let on_floor = (f.turn * l.out.as_dvec3()).z < -0.9 && at.z < o.look.frame().0.z + 2.0 * s.near;
        l.size[0] > 3e-3 && l.size[0] as f64 > 0.005 * s.diagonal && !on_floor && !covered(l)
    }).collect();
    // a rim another piece runs along is a joint; one face gone is a mistake wherever it is
    let hidden: Vec<_> = holes.iter().filter(|l| l.edges <= 4 && covered(l)).map(|l| (f.world(l.at), l.size[0] as f64)).collect();
    holes.retain(|l| !covered(l));
    if let Some((at, size)) = hidden.first() {
        let n = &f.name;
        o.add(Look, "hole", i, None, *at, *size, format!("{n}: a face is missing at {}, behind something else", place(*at)));
    }
    holes.sort_by(|x, y| y.size[0].total_cmp(&x.size[0]));
    let mut said = Vec::new();
    for l in holes.iter().take(3) {
        let at = f.world(l.at);
        let what = if l.edges <= 4 && l.size[0] * l.size[1] < 3.0 * l.face { "a face is missing" } else { "there is a hole" };
        said.push((at, l.size[0] as f64, format!("{n}: {what}, {} x {}, at {} ({})", length(l.size[0] as f64), length(l.size[1] as f64), place(at), whereabouts(at, f.lo, f.hi))));
    }
    for (at, a, t) in said {
        o.add(Wrong, "hole", i, None, at, a, t);
    }
    if holes.len() > 3 {
        o.add(Wrong, "hole", i, None, f.world(holes[3].at), holes.len() as f64, format!("{n}: {} holes more", holes.len() - 3));
    }
    if let Some(l) = ends.iter().max_by(|x, y| x.size[0].total_cmp(&y.size[0])) {
        let at = f.world(l.at);
        let more = if ends.len() > 1 { format!(" (and {} more)", ends.len() - 1) } else { String::new() };
        let t = format!("{n} is hollow and open at {}, {} wide: its inside shows{more}", place(at), length(l.size[0] as f64));
        o.add(Look, "open", i, None, at, l.size[0] as f64, t);
    }
    // which way faces look
    let mut inward = 0u32;
    for (k, p) in b.pieces.iter().enumerate() {
        if p.closed && !p.sheet && p.volume < 0.0 {
            // the wall of a cavity looks inward rightly
            let own = |t: u32| b.piece[t as usize] != k as u32;
            if f.backdrop || b.pieces.len() > 1 && b.winding(b.v[p.vertex as usize], &own) > 0 {
                continue;
            }
            inward += 1;
            if inward > 2 {
                continue;
            }
            let at = f.world(p.mid);
            let what = if b.pieces.len() == 1 { n.clone() } else { format!("{n}: a piece at {}", place(at)) };
            o.add(Wrong, "inside out", i, None, at, p.area as f64, format!("{what} is inside out: all its faces look inward"));
        }
    }
    // one with an open end has an inside too, but may be meant to be looked into
    let hollow = |p: &&super::body::Piece| !p.closed && !p.sheet && 2.0 * p.lidded.abs() / p.area.max(1e-20) > 0.05 * p.area.sqrt();
    let turned: Vec<_> = b.pieces.iter().filter(hollow).filter(|p| p.lidded < 0.0).collect();
    if let Some(p) = turned.first().filter(|_| !f.backdrop) {
        let at = f.world(p.mid);
        let what = match (b.pieces.len(), turned.len()) {
            (1, _) => format!("{n} is"),
            (_, 1) => format!("{n}: a piece at {} is", place(at)),
            (_, k) => format!("{n}: {k} pieces, the first at {}, are", place(at)),
        };
        o.add(Look, "inside out", i, None, at, p.area as f64, format!("{what} open, and the faces look inward: right only if it is looked into"));
    }
    if inward > 2 {
        o.add(Wrong, "inside out", i, None, f.at, inward as f64, format!("{n}: {} more inside out", times(inward - 2, "piece")));
    }
    if let Some(p) = &b.flipped {
        let at = f.world(p.at);
        let t = if p.count == 1 { "1 triangle looks".into() } else { format!("{} triangles look", p.count) };
        let (t, first) = if p.pieces > 1 { (format!("{t} the wrong way in {} pieces", p.pieces), "the first ") } else { (format!("{t} the wrong way"), "") };
        o.add(Wrong, "flipped", i, None, at, p.count as f64, format!("{n}: {t}, {first}at {} ({})", place(at), whereabouts(at, f.lo, f.hi)));
    }
    if let Some(p) = &b.doubled {
        let at = f.world(p.at);
        o.add(Wrong, "doubled", i, None, at, p.count as f64, format!("{n}: {} twice in the same place, at {}", times(p.count, "face"), place(at)));
    }
    if let Some(p) = &b.folded {
        let at = f.world(p.at);
        o.add(Look, "fold", i, None, at, p.count as f64, format!("{n}: the surface is folded flat onto itself at {} ({})", place(at), times(p.count, "face")));
    }
    if let Some(p) = &b.slivers {
        let at = f.world(p.at);
        let t = format!("{n}: {} with hardly any width, at {}: they shade wrong", times(p.count, "triangle"), place(at));
        o.add(Look, "sliver", i, None, at, p.count as f64, t);
    }
    // walls: a thin place in a thicker form; a form thin all over is made of paper
    if let Some(w) = b.wall()
        && w.least < 1e-3
        && w.least < 0.5 * w.usual
        && w.share < 0.35
        && w.least as f64 > 1e-9 * full
    {
        let at = f.world(w.at);
        let t = format!("{n}: the wall is only {} at {} ({}), {} elsewhere", length(w.least as f64), place(at), whereabouts(at, f.lo, f.hi), length(w.usual as f64));
        o.add(Wrong, "thin", i, None, at, w.least as f64, t);
    }
    if let Some(x) = &b.inner().flat
        && x.area > 1e-5f32.max(5e-5 * (full * full) as f32)
    {
        let at = f.world(x.at);
        let role = |m: u16| f.roles.get(m as usize).cloned().unwrap_or_else(|| m.to_string());
        let t = format!("{n}: faces of {} and {} lie in one plane at {}, {:.1} cm2: they will flicker", role(x.mats[0]), role(x.mats[1]), place(at), x.area * 1e4);
        o.add(Wrong, "one plane", i, None, at, x.area as f64, t);
    }
}

fn describe(f: &Placed) -> FormReport {
    let b = &*f.body;
    let mut same = Vec::new();
    if !b.tri.is_empty() {
        let m = b.mirror();
        // the axes are the form's own; they are the world's only when it is not turned
        let own = if f.turn.abs_diff_eq(glam::DMat3::IDENTITY, 1e-6) { "" } else { " (its own)" };
        let axis = ["x", "y", "z"];
        if m.plane.iter().all(|x| *x) && m.round.iter().all(|x| *x) {
            same.push("a ball".into());
        } else {
            (0..3).filter(|&i| m.round[i]).for_each(|i| same.push(format!("round {}{own}", axis[i])));
            let p: Vec<&str> = (0..3).filter(|&i| m.plane[i]).map(|i| axis[i]).collect();
            if !p.is_empty() {
                same.push(format!("mirror {}{own}", p.join(" ")));
            }
        }
        if let Some((a, at, d)) = m.almost {
            same.push(format!("almost mirror {}{own}: {} off at {}", axis[a], length(d as f64), place(f.world(at))));
        }
    }
    let wall = b.wall();
    FormReport {
        name: f.name.clone(),
        parent: f.parent.clone(),
        size: f.size().to_array(),
        at: ((f.lo + f.hi) / 2.0).to_array(),
        closed: b.closed(),
        triangles: b.tri.len(),
        pieces: b.pieces.len(),
        volume: b.volume() as f64,
        area: b.area.iter().sum::<f32>() as f64,
        // a solid lump has no wall, and a plate's is its size
        wall: wall.filter(|w| w.measured > 0.3 && (w.usual as f64) < 0.6 * f.size().min_element()).map(|w| [w.low as f64, w.high as f64]),
        thinnest: wall.map(|w| (f.world(w.at).to_array(), w.least as f64)),
        same,
    }
}

impl Report {
    pub fn of(name: &str, look: &Look) -> Report {
        Report::with(name, look, &mut Met::default())
    }

    /// `met`: what is known of the forms' pairs from the look before.
    pub(super) fn with(name: &str, look: &Look, met: &mut Met) -> Report {
        let s = look.scale();
        // every form by itself, and every two that are near each other, side by side
        let alone = || -> Vec<FormReport> {
            look.forms
                .par_iter()
                .map(|f| {
                    rayon::join(|| f.body.inner(), || rayon::join(|| f.body.wall(), || f.body.mirror()));
                    describe(f)
                })
                .collect()
        };
        let (forms, meets) = rayon::join(alone, || look.meets(&s, met));
        let mut o = Found { look, out: Vec::new() };
        for i in 0..look.forms.len() {
            alone_wrong(&mut o, i, &s);
        }
        let relations = related(&mut o, &meets, &s);
        together(&mut o, &meets, &s);
        o.out.sort_by_key(|p| p.level == Level::Look);
        let (lo, hi) = look.frame();
        let (lo, hi) = if lo.x <= hi.x { (lo, hi) } else { (DVec3::ZERO, DVec3::ZERO) };
        Report {
            name: name.into(), size: (hi - lo).to_array(), lo: lo.to_array(), hi: hi.to_array(), closed: forms.iter().all(|f| f.closed),
            triangles: forms.iter().map(|f| f.triangles).sum(), forms, relations, problems: o.out, ..Default::default()
        }
    }

    /// Nothing wrong and every check holds. (What is only worth a look does not count.)
    pub fn good(&self) -> bool {
        self.problems.iter().all(|p| p.level == Level::Look) && self.checks.iter().all(|c| c.holds)
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("a report is plain data")
    }

    /// The report as an agent reads it.
    pub fn text(&self) -> String {
        use std::fmt::Write;
        let mut t = String::new();
        let v = |a: [f64; 3]| DVec3::from(a);
        let open = if self.closed { "closed" } else { "open" };
        let _ = writeln!(t, "{}  {}, {open}, {} triangles, {:.1} ms", self.name, sizes(v(self.size)), self.triangles, self.ms);
        // many of a kind make one line
        const MOST: usize = 40;
        let wide = self.forms.iter().take(MOST).map(|f| f.name.chars().count()).max().unwrap_or(0).min(28);
        for f in self.forms.iter().take(MOST) {
            let _ = write!(t, "  {:wide$}  {} at {}", f.name, sizes(v(f.size)), place(v(f.at)));
            let mut say = |s: String| {
                let _ = write!(t, "   {s}");
            };
            if !f.closed {
                say("open".into());
            }
            if f.pieces > 1 {
                say(format!("{} pieces", f.pieces));
            }
            if let Some([a, b]) = f.wall {
                say(if b - a < 0.1 * b { format!("wall {}", length((a + b) / 2.0)) } else { format!("wall {} to {}", length(a), length(b)) });
            }
            if !f.same.is_empty() {
                say(f.same.join(", "));
            }
            let own: Vec<&str> = self.relations.iter().filter(|r| r.form == f.name).map(|r| r.says.as_str()).collect();
            if !own.is_empty() {
                let more = if own.len() > 6 { format!("; and {} more", own.len() - 6) } else { String::new() };
                say(own[..own.len().min(6)].join("; ") + &more);
            }
            t.push('\n');
        }
        if self.forms.len() > MOST {
            let _ = writeln!(t, "  and {} forms more", self.forms.len() - MOST);
        }
        let mut list = |head: &str, lines: Vec<String>| {
            for (i, l) in lines.iter().enumerate() {
                let _ = writeln!(t, "{:9} {l}", if i == 0 { head } else { "" });
            }
        };
        list("changed", self.changed.iter().map(|c| c.says.clone()).collect());
        list("photo", self.photos.iter().map(|p| p.text()).collect());
        let of = |l: Level| self.problems.iter().filter(move |p| p.level == l).map(|p| p.says.clone()).collect::<Vec<_>>();
        let wrong = of(Level::Wrong);
        list("problems", if wrong.is_empty() { vec!["none".into()] } else { wrong });
        list("look at", of(Level::Look));
        if !self.checks.is_empty() {
            let held = self.checks.iter().filter(|c| c.holds).count();
            let mut l = vec![format!("{held} of {} hold", self.checks.len())];
            l.extend(self.checks.iter().filter(|c| !c.holds).map(|c| format!("NOT: {}", c.says)));
            list("checks", l);
        }
        t
    }
}

/// The relations in words, and what is wrong about them.
fn related(o: &mut Found, meets: &[Meet], s: &Scale) -> Vec<Relation> {
    let look = o.look;
    let f = &look.forms;
    let area = |i: usize| f[i].body.area.iter().sum::<f32>();
    let spoken = f.iter().any(|x| !x.joints.is_empty());
    let meant = |a: usize, b: usize| {
        let says = |x: usize, y: usize| {
            let short = f[y].name.rsplit('/').next();
            f[x].joints.iter().any(|j| *j == f[y].name || Some(j.as_str()) == short)
        };
        f[a].filler || f[b].filler || says(a, b) || says(b, a)
    };
    // faces of two forms in one plane, by pair
    let flats: Vec<Option<meet::Flat>> = meets
        .par_iter()
        .map(|m| {
            let (p, q) = (&f[m.a], &f[m.b]);
            let same = p.key == q.key && (p.at - q.at).length() < 1e-5 && p.turn.abs_diff_eq(q.turn, 1e-5);
            if same || m.gap >= 1e-4 {
                return None;
            }
            let differ = |x: u16, y: u16| p.roles.get(x as usize).is_none_or(|r| q.roles.get(y as usize) != Some(r));
            meet::flat(&p.body, &q.body, &meet::pose(p, q), &differ)
        })
        .collect();
    let mut out = Vec::new();
    for (m, flat) in meets.iter().zip(flats) {
        // said of the smaller one
        let (i, j) = if area(m.a) <= area(m.b) { (m.a, m.b) } else { (m.b, m.a) };
        let (a, b) = (&f[i].name, &f[j].name);
        let mut kind = "near";
        let says = if let Some(x) = m.inside {
            kind = "inside";
            let y = m.a + m.b - x;
            format!("{} {}", if x == i { "lies inside" } else { "lies round" }, f[y].name)
        } else if let Some(t) = &m.through {
            kind = "goes through";
            let who = if t.form == i { format!("goes through {b}") } else { format!("{b} goes through it") };
            format!("{who}, out {} at {}", length(t.out), place(t.at))
        } else if m.crosses {
            kind = "joins";
            let at = if m.places > 1 { format!(" at {} places", m.places) } else { String::new() };
            let sunk = if m.sunk > 0.0 { format!(", sunk {}", length(m.sunk)) } else { String::new() };
            format!("joins {b}{at}{sunk}")
        } else if let Some(x) = m.rests {
            kind = "rests on";
            if x == i { format!("rests on {b}") } else { format!("carries {b}") }
        } else if m.gap <= s.near {
            kind = "touches";
            if m.gap > 2e-5 { format!("touches {b} ({} between)", length(m.gap)) } else { format!("touches {b}") }
        } else {
            format!("{} from {b}", length(m.gap))
        };
        if let Some((x, d, p)) = m.short {
            let y = m.a + m.b - x;
            let t = format!("{} joins {} in one place and stops {} short of it in another, at {}", f[x].name, f[y].name, length(d), place(p));
            o.add(Level::Look, "short", x, Some(y), p, d, t);
        }
        out.push(Relation {
            form: a.clone(), other: b.clone(), kind: kind.into(), at: m.at.to_array(), gap: m.gap, sunk: m.sunk, places: m.places, says,
        });
        if let Some(t) = m.through.filter(|_| !f[i].filler && !f[j].filler) {
            let (x, y) = (t.form, m.a + m.b - t.form);
            // a tip that comes out where the rest does not is an end pushed too far
            if !meant(i, j) && spoken {
                let v = meet::overlap(&f[i], &f[j]);
                let v = v.map_or(String::new(), |v| format!(", {:.2} cm3 in common", v.0 * 1e6));
                let t = format!("{} goes right through {} and stands out {} at {}{v}", f[x].name, f[y].name, length(t.out), place(t.at));
                o.add(Level::Wrong, "comes out", x, Some(y), DVec3::from(out[out.len() - 1].at), m.sunk, t);
            } else if t.share < 0.2 && t.out < 0.3 * f[x].size().length() {
                let says = format!("{} comes out of {} again, {} at {}", f[x].name, f[y].name, length(t.out), place(t.at));
                o.add(Level::Look, "comes out", x, Some(y), t.at, t.out, says);
            }
        } else if m.crosses && m.inside.is_none() && spoken && !meant(i, j) && m.sunk > 1e-4 {
            let t = format!("{a} goes {} into {b} at {}, and nothing says it should", length(m.sunk), place(m.sunk_at));
            o.add(Level::Wrong, "into", i, Some(j), m.sunk_at, m.sunk, t);
        }
        if let Some(x) = m.inside {
            let y = m.a + m.b - x;
            let cavity = f[y].body.pieces.iter().any(|p| p.volume < 0.0);
            if !cavity {
                let t = format!("{} lies wholly inside {}: it is seen only if that is clear", f[x].name, f[y].name);
                o.add(Level::Look, "buried", x, Some(y), f[x].at, 0.0, t);
            }
        }
        if let Some(x) = flat.filter(|x| x.area as f64 > (5e-5 * s.diagonal * s.diagonal).max(1e-5)) {
            let (p, q) = (&f[m.a], &f[m.b]);
            let at = p.world(x.at);
            let t = format!("faces of {} and {} lie in one plane at {}, {:.1} cm2: they will flicker", p.name, q.name, place(at), x.area * 1e4);
            o.add(Level::Wrong, "one plane", m.a, Some(m.b), at, x.area as f64, t);
        }
    }
    out
}

/// What is wrong with the thing as a whole.
fn together(o: &mut Found, meets: &[Meet], s: &Scale) {
    let look = o.look;
    let f = &look.forms;
    let g = groups(look, meets, s.near);
    let Some(main) = g.first() else { return };
    let floor = look.frame().0.z;
    let mut loose: Vec<&Group> = g[1..].iter().filter(|x| x.lo.z > floor + 2.0 * s.near || x.lo.z > main.lo.z + 2.0 * s.near && main.lo.z <= floor + 2.0 * s.near).collect();
    loose.sort_by(|a, b| b.area.total_cmp(&a.area));
    // of a form in many pieces (gravel, rain, leaves) one line, not one a piece
    let mut free = vec![0usize; f.len()];
    loose.iter().filter(|x| x.pieces.iter().all(|p| p.0 == x.pieces[0].0)).for_each(|x| free[x.pieces[0].0] += x.pieces.len());
    let scattered = |x: &Group| {
        let i = x.pieces[0].0;
        free[i] > 5 && f[i].body.pieces.len() > free[i] && x.pieces.iter().all(|p| p.0 == i)
    };
    for i in 0..f.len() {
        if let Some(x) = loose.iter().find(|x| x.pieces[0].0 == i && scattered(x)) {
            let at = (x.lo + x.hi) / 2.0;
            let t = format!("{}: {} of its {} pieces touch nothing, the largest at {}", f[i].name, free[i], f[i].body.pieces.len(), place(at));
            o.add(Level::Look, "floats", i, None, at, free[i] as f64, t);
        }
    }
    loose.retain(|x| !scattered(x));
    for x in loose.iter().take(5) {
        let i = x.pieces[0].0;
        let whole = x.pieces.iter().filter(|p| p.0 == i).count() == f[i].body.pieces.len();
        let mut names: Vec<usize> = x.pieces.iter().map(|p| p.0).collect();
        names.dedup();
        let at = (x.lo + x.hi) / 2.0;
        let who = match (whole, names.len()) {
            (true, 1) => f[i].name.clone(),
            (true, n) if n < 4 => names.iter().map(|&k| f[k].name.as_str()).collect::<Vec<_>>().join(", ") + " together",
            (true, n) => format!("{} and {} more together", f[i].name, n - 1),
            (false, 1) if x.pieces.len() == 1 => format!("a piece of {}, {},", f[i].name, sizes(x.hi - x.lo)),
            (false, 1) => format!("{} pieces of {}, {} together,", x.pieces.len(), f[i].name, sizes(x.hi - x.lo)),
            (false, n) => format!("a part of {} with {} more, {} together,", f[i].name, times(n as u32 - 1, "form"), sizes(x.hi - x.lo)),
        };
        let near = alone(look, x);
        let one = x.pieces.len() == 1 || (whole && names.len() == 1);
        let (d, t) = match near {
            Some((d, j, p)) => (d, format!("; {} is nearest, {} off at {}", f[j].name, length(d), place(p))),
            None => (0.0, String::new()),
        };
        // a hair above what it lies on is seldom seen
        let level = if d < 1e-3 && d < 0.1 * (x.hi - x.lo).length() { Level::Look } else { Level::Wrong };
        o.add(level, "floats", i, near.map(|n| n.1), at, d, format!("{who} {} nothing at {}{t}", if one { "touches" } else { "touch" }, place(at)));
    }
    if loose.len() > 5 {
        let x = loose[5];
        o.add(Level::Look, "floats", x.pieces[0].0, None, (x.lo + x.hi) / 2.0, loose.len() as f64, format!("{} more touch nothing", times(loose.len() as u32 - 5, "loose piece")));
    }
    // one form more than once in one place
    let mut told = vec![false; f.len()];
    for i in 0..f.len() {
        if told[i] || f[i].body.tri.is_empty() {
            continue;
        }
        let again: Vec<usize> = (i + 1..f.len()).filter(|&j| f[j].key == f[i].key && (f[i].at - f[j].at).length() < 1e-5 && f[i].turn.abs_diff_eq(f[j].turn, 1e-5)).collect();
        again.iter().for_each(|&j| told[j] = true);
        if let Some(&j) = again.first() {
            let more = if again.len() > 1 { format!(" and {} more", again.len() - 1) } else { String::new() };
            let t = format!("{} and {}{more} are the same form in the same place", f[i].name, f[j].name);
            o.add(Level::Wrong, "twice", i, Some(j), f[i].at, again.len() as f64, t);
        }
    }
    // a form a hundred times the size of the others is most often in the wrong unit
    if f.len() > 2 {
        let mut l: Vec<(f64, usize)> = f.iter().enumerate().filter(|x| !x.1.body.tri.is_empty() && !x.1.backdrop).map(|(i, x)| (x.size().length(), i)).collect();
        l.sort_by(|a, b| a.0.total_cmp(&b.0));
        if l.len() > 2 {
            let (big, i) = l[l.len() - 1];
            let next = l[l.len() - 2].0;
            if big > 150.0 * next {
                let t = format!("{} is {} long, {:.0} times the next largest form: is it in metres?", f[i].name, length(big), big / next);
                o.add(Level::Look, "scale", i, None, f[i].at, big, t);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ what changed
/// What is different between two looks, form by form, then the outline from three sides.
pub fn changes(old: &Look, new: &Look) -> Vec<Change> {
    let mut out = Vec::new();
    let mut add = |form: &str, kind: &str, amount: f64, says: String| out.push(Change { form: form.into(), kind: kind.into(), amount, says });
    let mut any = false;
    for f in &new.forms {
        let n = &f.name;
        let Some(o) = old.forms.iter().find(|o| o.name == *n) else {
            any = true;
            add(n, "new", f.size().length(), format!("{n} is new: {} at {}", sizes(f.size()), place((f.lo + f.hi) / 2.0)));
            continue;
        };
        if o.key == f.key && (o.at - f.at).length() < 1e-9 && o.turn.abs_diff_eq(f.turn, 1e-9) {
            continue;
        }
        any = true;
        let mid = |f: &Placed| (f.lo + f.hi) / 2.0;
        let d = mid(f) - mid(o);
        let mut says = Vec::new();
        let least = 1e-5;
        if d.length() > least {
            says.push(("moved", d.length(), format!("moved {} {}", length(d.length()), way(d))));
        }
        let r = f.turn * o.turn.transpose();
        let angle = ((r.x_axis.x + r.y_axis.y + r.z_axis.z - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
        if angle > 0.01 {
            says.push(("turned", angle, format!("turned {angle:.1} degrees")));
        }
        if o.key != f.key {
            let g = f.size() - o.size();
            let axes = ["x", "y", "z"];
            let parts: Vec<String> = (0..3).filter(|&i| g[i].abs() > least).map(|i| format!("{} {} in {}", length(g[i]), if g[i] > 0.0 { "longer" } else { "shorter" }, axes[i])).collect();
            if !parts.is_empty() && angle <= 0.01 {
                says.push(("size", g.abs().max_element(), parts.join(", ")));
            }
            if let Some((most, at)) = farthest(&o.body, &f.body)
                && most as f64 > least
                && (parts.is_empty() || most as f64 > 1.5 * g.abs().max_element())
            {
                let at = f.world(at);
                says.push(("shape", most as f64, format!("its surface is up to {} elsewhere, at {} ({})", length(most as f64), place(at), whereabouts(at, f.lo, f.hi))));
            }
            // a rim where there was none: a face or a cap is gone
            let rims = |b: &Body| b.loops.iter().filter(|l| l.rim != Rim::Seam).map(|l| (l.at, l.size, l.edges, l.rim)).collect::<Vec<_>>();
            let (was, now) = (rims(&o.body), rims(&f.body));
            let slack = 1e-5 + 0.5 * g.length() as f32 + 0.05 * f.size().length() as f32 * (was.len() == now.len()) as i32 as f32;
            for l in now.iter().filter(|l| !was.iter().any(|w| w.0.distance(l.0) <= slack && w.2 == l.2)).take(2) {
                let at = f.world(l.0);
                if l.3 == Rim::Border {
                    says.push(("open", 0.0, format!("has another edge than before, {} round {}", times(l.2, "side"), place(at))));
                    continue;
                }
                says.push(("open", l.1[0] as f64, format!("is open where it was not, {} x {}, at {}", length(l.1[0] as f64), length(l.1[1] as f64), place(at))));
            }
            if let Some((count, at)) = reversed(&o.body, &f.body) {
                // turned round, the rims are walked another way: no news beside this
                says.retain(|x| x.0 != "open");
                let all = f.body.tri.len();
                let at = f.world(at);
                says.push(("faces", count as f64, match count {
                    _ if count == all => "now looks the other way".into(),
                    _ => format!("has {} of {all} that now look the other way, at {}", times(count as u32, "triangle"), place(at)),
                }));
            }
            if says.is_empty() {
                let (a, b) = (o.body.tri.len(), f.body.tri.len());
                says.push(("shape", 0.0, if a == b { "the same shape, its faces or materials ordered anew".into() } else { format!("the same shape in {b} triangles, before {a}") }));
            }
        }
        for (kind, amount, t) in says {
            add(n, kind, amount, format!("{n} {t}"));
        }
    }
    for o in old.forms.iter().filter(|o| !new.forms.iter().any(|f| f.name == o.name)) {
        any = true;
        add(&o.name, "gone", 0.0, format!("{} is gone", o.name));
    }
    if any && let Some(t) = outlines(old, new) {
        add("", "outline", t.0, t.1);
    }
    out
}

/// What two forms are to each other now and were not before: joined, through, apart.
pub(super) fn regrouped(old: &[Relation], new: &[Relation]) -> Vec<Change> {
    let find = |all: &[Relation], r: &Relation| all.iter().find(|o| (o.form == r.form && o.other == r.other) || (o.form == r.other && o.other == r.form)).cloned();
    let holds = |r: &Relation| r.kind != "near";
    let mut out = Vec::new();
    for r in new.iter().filter(|r| holds(r)) {
        let was = find(old, r);
        if was.as_ref().is_none_or(|o| o.kind != r.kind) {
            let says = format!("{} now {}, at {}", r.form, r.says, place(DVec3::from(r.at)));
            out.push(Change { form: r.form.clone(), kind: "relation".into(), amount: r.sunk, says });
        }
    }
    for r in old.iter().filter(|r| holds(r) && find(new, r).is_none_or(|n| !holds(&n))) {
        let now = find(new, r).map_or(String::new(), |n| format!(": {} between", length(n.gap)));
        let says = format!("{} and {} no longer touch{now}", r.form, r.other);
        out.push(Change { form: r.form.clone(), kind: "relation".into(), amount: 0.0, says });
    }
    out
}

/// The triangles of b that are a's turned round: how many, and where the first is. None when the two are not made of the
/// same points.
fn reversed(a: &Body, b: &Body) -> Option<(usize, Vec3)> {
    let slack = 1e-3 * (a.hi - a.lo).length().max((b.hi - b.lo).length());
    if a.v.len() != b.v.len() || a.v.iter().zip(&b.v).any(|(p, q)| p.distance(*q) > slack) {
        return None;
    }
    // begun at its lowest corner a triangle and its reverse differ in the order of the other two
    let key = |t: &[u32; 3]| {
        let k = (0..3).min_by_key(|&k| t[k]).unwrap_or(0);
        [t[k], t[(k + 1) % 3], t[(k + 2) % 3]]
    };
    let was: std::collections::HashSet<[u32; 3]> = a.tri.iter().map(key).collect();
    let mut found = (0, Vec3::ZERO);
    for (f, t) in b.tri.iter().enumerate() {
        let [x, y, z] = key(t);
        if !was.contains(&[x, y, z]) && was.contains(&[x, z, y]) {
            if found.0 == 0 {
                found.1 = b.middle(f as u32);
            }
            found.0 += 1;
        }
    }
    (found.0 > 0).then_some(found)
}

/// The farthest any place of b's surface is from a's, both from their own middles.
fn farthest(a: &Body, b: &Body) -> Option<(f32, Vec3)> {
    if a.tree.is_empty() {
        return None;
    }
    let mut reach = meet::Reach::default();
    spread(b, 256)
        .into_iter()
        .chain(b.v.iter().step_by(b.v.len().div_ceil(128).max(1)).map(|p| (0, *p)))
        .filter_map(|(_, p)| reach.of(&a.tree, p).map(|d| (d, p)))
        .max_by(|x, y| x.0.total_cmp(&y.0))
}

/// How much of the picture from the front, the side and above is another's now.
fn outlines(old: &Look, new: &Look) -> Option<(f64, String)> {
    let ((a, b), (c, d)) = (old.frame(), new.frame());
    let (lo, hi) = (a.min(c), b.max(d));
    if lo.x > hi.x {
        return None;
    }
    let said: Vec<(f64, String)> = ["front", "right", "top"]
        .par_iter()
        .filter_map(|side| {
            let v = View::side(side)?.framing(lo, hi);
            let draw = |l: &Look| l.outline(&v, [256, 256]);
            let (x, y) = (draw(old), draw(new));
            let was = x.count().max(1) as f64;
            let other: u32 = x.bits.iter().zip(&y.bits).map(|(a, b)| (a ^ b).count_ones()).sum();
            let more = (y.count() as f64 - was) / was;
            let name = if *side == "right" { "side" } else { side };
            (other as f64 / was >= 0.001).then(|| {
                let o = other as f64 / was;
                (o, if more.abs() > 0.8 * o { format!("{name} {}{}", if more > 0.0 { "+" } else { "-" }, percent(more.abs())) } else { format!("{name} {} elsewhere", percent(o)) })
            })
        })
        .collect();
    let most = said.iter().map(|x| x.0).fold(0.0, f64::max);
    (!said.is_empty()).then(|| (most, format!("outline: {}", said.into_iter().map(|x| x.1).collect::<Vec<_>>().join(", "))))
}
