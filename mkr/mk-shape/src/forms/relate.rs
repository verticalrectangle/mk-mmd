//! What puts forms in their places, and what measures how they stand to each other. A relation that cannot hold is an error that
//! says by how much.

use super::{Anchor, Form, Joint, Place, collar, mm, upright};
use anyhow::{Result, bail, ensure};
use glam::{DMat3, DQuat, DVec3};
use mk_geo::Solid;
use mk_geo::geo::Track;

/// How [`attach`] joins.
#[derive(Clone, Copy, Debug, Default)]
pub struct Attached {
    /// How deep the ends stand in the other form (None: just deep enough that no end shows its rim).
    pub sink: Option<f64>,
    /// > 0: a fillet of that radius where the two meet.
    pub blend: f64,
    /// Degrees it is turned about the way it stands off.
    pub turn: f64,
}

/// `a` put to `to` with its `ends` (one or several, as `a` gives them) at the spot `at` of `to`: it stands off the way the spot
/// looks. Several ends are all brought to the surface: the form slides and tilts until each stands `sink` deep.
pub fn attach(a: &Form, ends: &[Anchor], to: &Form, at: &Anchor, o: Attached) -> Result<Form> {
    ensure!(!ends.is_empty(), "attach: {} has no ends to attach it by", a.label());
    let (own, other) = (a.label(), to.label());
    let mean = |f: &dyn Fn(&Anchor) -> DVec3| ends.iter().map(f).sum::<DVec3>() / ends.len() as f64;
    let away = if ends.len() > 1 && a.spots.out.is_some() { a.out()? } else { -mean(&|e| e.out) };
    ensure!(away.length() > 1e-6, "attach: the ends of {own} look opposite ways; attach it by one of them, or put it between two spots");
    let away = away.normalize();
    let from = Anchor { at: mean(&|e| e.at), out: away, up: upright(away), size: 0.0 };
    let turn = DMat3::from_axis_angle(at.out, o.turn.to_radians()) * at.frame() * from.frame().transpose();
    let start = Place { turn: DQuat::from_mat3(&turn), at: at.at - turn * from.at };

    // the outline of each end, to see that none of it shows
    let whole = a.poly();
    let rims: Vec<Vec<DVec3>> = ends
        .iter()
        .map(|e| {
            let near = |p: &&DVec3| (**p - e.at).dot(e.out).abs() < 1e-5 + 1e-3 * e.size && p.distance(e.at) <= 1.02 * e.size;
            if e.size > 0.0 { whole.v.iter().filter(near).copied().collect() } else { Vec::new() }
        })
        .collect();
    let clear = |p: &Place| {
        rims.iter().flatten().map(|&r| to.distance(p.point(r))).fold(f64::NEG_INFINITY, f64::max)
    };
    let mut sink = o.sink.unwrap_or(0.0);
    let mut place = settle(&start, ends, to, at, sink);
    for _ in 0..4 {
        let shows = clear(&place);
        if shows <= 1e-6 {
            break;
        }
        if let Some(s) = o.sink {
            bail!("attach: the end of {own} stands {} clear of {other} at its rim: sink it by {} at least", mm(shows), mm(s + shows));
        }
        sink += shows + 1e-4;
        place = settle(&start, ends, to, at, sink);
    }
    for (i, e) in ends.iter().enumerate() {
        let off = to.distance(place.point(e.at)) + sink;
        ensure!(off.abs() < 2e-5, "attach: end {} of {own} stays {} {} {other}", i + 1, mm(off.abs()), if off > 0.0 { "off" } else { "too deep in" });
    }
    let mut out = a.clone();
    out.place = a.place.within(&place);
    let back = out.place.inverse();
    out.joints.push(Joint {
        to: to.name.clone(), at: ends.iter().map(|e| back.point(place.point(e.at))).collect(), sink, blend: o.blend,
    });
    if o.blend > 0.0 {
        let fillet = collar(&out, to, o.blend)?;
        out.parts.push(fillet);
        out.whole = Default::default();
    }
    Ok(out)
}

/// The place near `start` where every end lies `sink` under the surface of `to`: slid along the way it stands off, and tilted.
fn settle(start: &Place, ends: &[Anchor], to: &Form, at: &Anchor, sink: f64) -> Place {
    let middle = at.at;
    let axes = [at.up.cross(at.out), at.up];
    let put = |x: [f64; 3]| {
        let tilt = DQuat::from_axis_angle(axes[0], x[1]) * DQuat::from_axis_angle(axes[1], x[2]);
        Place { turn: (tilt * start.turn).normalize(), at: tilt * (start.at - middle) + middle + at.out * x[0] }
    };
    let off = |x: [f64; 3]| -> Vec<f64> {
        let p = put(x);
        ends.iter().map(|e| to.distance(p.point(e.at)) + sink).collect()
    };
    let mut x = [-sink, 0.0, 0.0];
    if ends.len() == 1 {
        // on a bent surface the depth is not the way slid
        for _ in 0..20 {
            let r = off(x)[0];
            if r.abs() < 1e-9 {
                break;
            }
            x[0] -= r;
        }
        return put(x);
    }
    let mut r = off(x);
    for _ in 0..60 {
        if r.iter().all(|r| r.abs() < 1e-9) {
            break;
        }
        let h = [1e-6, 1e-5, 1e-5];
        let slopes: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                let mut y = x;
                y[k] += h[k];
                off(y).iter().zip(&r).map(|(a, b)| (a - b) / h[k]).collect()
            })
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        // least squares, held a little: a tilt no end notices stays none
        let mut m = DMat3::ZERO;
        for (i, si) in slopes.iter().enumerate() {
            for (j, sj) in slopes.iter().enumerate() {
                m.col_mut(j)[i] = dot(si, sj) + if i == j { 1e-9 } else { 0.0 };
            }
        }
        let step = m.inverse() * DVec3::new(dot(&slopes[0], &r), dot(&slopes[1], &r), dot(&slopes[2], &r));
        let size = |r: &[f64]| r.iter().map(|r| r * r).sum::<f64>();
        let mut part = 1.0;
        let mut better = false;
        while part > 1e-3 {
            let y = [x[0] - step.x * part, x[1] - step.y * part, x[2] - step.z * part];
            let s = off(y);
            if size(&s) < size(&r) {
                (x, r, better) = (y, s, true);
                break;
            }
            part /= 2.0;
        }
        if !better {
            break;
        }
    }
    put(x)
}

/// How far `a` can go along `dir` before it meets `b` (negative: it has gone too far already). None: it never does.
fn way(a: &Form, b: &Form, dir: DVec3) -> Option<f64> {
    let (pa, pb) = (a.poly(), b.poly());
    let used = |p: &mk_geo::Poly| {
        let mut u = vec![false; p.v.len()];
        p.faces.flat.iter().for_each(|&i| u[i as usize] = true);
        p.v.iter().zip(u).filter(|x| x.1).map(|x| *x.0).collect::<Vec<DVec3>>()
    };
    let (va, vb) = (used(&pa), used(&pb));
    let far = |v: &[DVec3], d: DVec3| v.iter().map(|p| p.dot(d)).fold(f64::NEG_INFINITY, f64::max);
    // begin with all of a before b
    let back = (far(&va, dir) + far(&vb, -dir)).max(0.0) + 1e-3;
    let (sa, sb) = (Solid::from_poly(&pa), Solid::from_poly(&pb));
    let a_hits = va.iter().filter_map(|&p| sb.probe.ray(p - dir * back, dir).map(|h| h.t));
    let b_hits = vb.iter().filter_map(|&p| sa.probe.ray(p + dir * back, -dir).map(|h| h.t));
    let mut t = a_hits.chain(b_hits).min_by(f64::total_cmp)? - back;
    // two edges may still cross
    for _ in 0..30 {
        let moved = Solid::new(pa.v.iter().map(|p| *p + dir * t).collect(), sa.tris.clone());
        match moved.gap(&sb) {
            Some(g) if g.d < -1e-7 => t += g.d,
            _ => break,
        }
    }
    Some(t)
}

/// How far two boxes lie beside each other across `dir`, for a message.
fn beside(a: &Form, b: &Form, dir: DVec3) -> Result<String> {
    let ((alo, ahi), (blo, bhi)) = (a.bounds()?, b.bounds()?);
    let names = ["x", "y", "z"];
    let off = |k: usize| (blo[k] - ahi[k]).max(alo[k] - bhi[k]);
    let k = (0..3).filter(|&k| dir[k].abs() < 0.5).max_by(|&i, &j| off(i).total_cmp(&off(j))).unwrap_or(0);
    Ok(if off(k) > 0.0 { format!("they are {} apart in {}", mm(off(k)), names[k]) } else { "their outlines miss each other".into() })
}

/// `a` moved along `dir` until it touches `b`, or `sink` into it.
pub fn touch(a: &Form, b: &Form, dir: DVec3, sink: f64) -> Result<Form> {
    let Some(d) = dir.try_normalize() else { bail!("touch: the direction must not be 0") };
    match way(a, b, d) {
        Some(t) => {
            let mut out = a.clone().moved(d * (t + sink));
            let back = out.place.inverse();
            let at = out.whole().solid.gap(&b.whole_in(&out).1).map(|g| g.a).unwrap_or(back.at);
            out.joints.push(Joint { to: b.name.clone(), at: vec![at], sink, blend: 0.0 });
            Ok(out)
        }
        None => bail!("touch: {} does not meet {} that way: {}", a.label(), b.label(), beside(a, b, d)?),
    }
}

/// `a` set down on `on` (None: on the ground, z = 0), where it stands in x and y; `sink` deep.
pub fn rest(a: &Form, on: Option<&Form>, sink: f64) -> Result<Form> {
    match on {
        None => {
            let low = a.bounds()?.0.z;
            Ok(a.clone().moved(DVec3::Z * (-low - sink)))
        }
        Some(b) => touch(a, b, DVec3::NEG_Z, sink)
            .map_err(|_| match beside(a, b, DVec3::NEG_Z) {
                Ok(s) => anyhow::anyhow!("rest: nothing of {} lies under {}: {s}", b.label(), a.label()),
                Err(e) => e,
            }),
    }
}

/// `a` moved along one axis (0 x, 1 y, 2 z) so that its spot `own` lies at the spot `other` of `b`, `off` beyond it: 0 is the low
/// end of a form, 0.5 its middle, 1 the high end.
pub fn align(a: &Form, b: &Form, axis: usize, own: f64, other: f64, off: f64) -> Result<Form> {
    ensure!(axis < 3, "align: the axis is 0 (x), 1 (y) or 2 (z), not {axis}");
    let ((alo, ahi), (blo, bhi)) = (a.bounds()?, b.bounds()?);
    let mut by = DVec3::ZERO;
    by[axis] = blo[axis] + (bhi[axis] - blo[axis]) * other + off - (alo[axis] + (ahi[axis] - alo[axis]) * own);
    Ok(a.clone().moved(by))
}

/// `a` with its first end at `p` and its second at `q`. stretch: made longer or shorter to reach; else its length must fit.
pub fn between(a: &Form, p: DVec3, q: DVec3, stretch: bool) -> Result<Form> {
    let ends = a.ends()?;
    ensure!(ends.len() == 2, "between: {} has {} ends, it needs 2", a.label(), ends.len());
    let (from, to) = (ends[1].at - ends[0].at, q - p);
    let (have, want) = (from.length(), to.length());
    ensure!(have > 1e-9 && want > 1e-9, "between: the two ends lie in one place");
    let mut out = a.clone();
    if (have - want).abs() > 1e-6 {
        ensure!(
            stretch,
            "between: {} is {} too {} (it is {}, the way is {})",
            a.label(), mm((have - want).abs()), if have > want { "long" } else { "short" }, mm(have), mm(want)
        );
        let (o, d, k) = (ends[0].at, from / have, want / have);
        out = super::warp(&out, Some(f64::INFINITY), &mut |x| x + d * ((x - o).dot(d) * (k - 1.0)))?;
    }
    let turn = DQuat::from_rotation_arc(from / have, to / want);
    Ok(out.turned(turn, ends[0].at).moved(p - ends[0].at))
}

/// `a` kept inside `b`, `margin` from its surface at least: moved the least that does it.
pub fn inside(a: &Form, b: &Form, margin: f64) -> Result<Form> {
    let points = a.poly();
    let mut used: Vec<u32> = points.faces.flat.clone();
    used.sort_unstable();
    used.dedup();
    let solid = &b.whole().solid;
    let back = b.place.inverse();
    let (mut by, mut best) = (DVec3::ZERO, (f64::INFINITY, DVec3::ZERO));
    for _ in 0..200 {
        let worst = used
            .iter()
            .filter_map(|&i| solid.nearest(back.point(points.v[i as usize] + by)))
            .max_by(|x, y| x.d.total_cmp(&y.d));
        let Some(w) = worst else { bail!("inside: {} is empty", b.label()) };
        if w.d < best.0 {
            best = (w.d, by);
        }
        if w.d <= -margin + 1e-7 {
            return Ok(a.clone().moved(by));
        }
        by -= b.place.dir(w.normal) * (w.d + margin).max(1e-7);
    }
    bail!("inside: {} does not fit in {} with {} to spare: it lacks {}", a.label(), b.label(), mm(margin), mm(best.0 + margin))
}

/// n of it along a path, evenly spaced, both ends included (a ring: once round). follow: turned with the path, its x along it.
pub fn along(a: &Form, path: &[DVec3], n: usize, closed: bool, follow: bool) -> Result<Form> {
    ensure!(n >= 1 && path.len() >= 2, "along: it needs a path and at least one copy");
    let track = Track::new(path, closed)?;
    let step = track.length() / if closed { n } else { n.max(2) - 1 } as f64;
    let parts = (0..n)
        .map(|i| {
            let (p, t) = track.at(step * i as f64);
            let mut f = a.clone().named(format!("{}{i}", a.name));
            if follow {
                let up = upright(t);
                f = f.turned(DQuat::from_mat3(&DMat3::from_cols(t, up.cross(t), up)), DVec3::ZERO);
            }
            f.moved(p)
        })
        .collect();
    Ok(Form::group(parts).named(a.name.clone()))
}

impl Form {
    /// Another form's surface in this one's own frame.
    fn whole_in(&self, me: &Form) -> (Place, Solid) {
        let to = self.place.within(&me.place.inverse());
        let w = &self.whole().solid;
        (to, Solid::new(w.v.iter().map(|p| to.point(*p)).collect(), w.tris.clone()))
    }
}

/// How two forms stand to each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clearance {
    /// The least distance between them; negative: how deep one stands in the other.
    pub least: f64,
    /// Where that is: on the first, on the second.
    pub at: [DVec3; 2],
    /// Of two that touch: the widest opening between them (through which a finger or a strap goes).
    pub opening: Option<f64>,
}

pub fn clearance(a: &Form, b: &Form) -> Result<Clearance> {
    let (_, other) = b.whole_in(a);
    let own = &a.whole().solid;
    let Some(g) = own.gap(&other) else {
        bail!("gap: {} is empty", if a.is_empty() { a.label() } else { b.label() });
    };
    let mut opening = None;
    if g.d <= 1e-6 {
        // from where a looks at b across free space
        let n = a.whole().poly.to_mesh().vertex_normals();
        for (p, n) in own.v.iter().zip(&n) {
            let Some(near) = other.nearest(*p).filter(|x| x.d > 1e-6) else { continue };
            let to = (near.point - *p) / near.d;
            if to.dot(*n) < 0.5 || opening.is_some_and(|o| near.d <= o) {
                continue;
            }
            if own.probe.ray(*p + to * 1e-6, to).is_none_or(|h| h.t >= near.d) {
                opening = Some(near.d);
            }
        }
    }
    Ok(Clearance { least: g.d, at: [a.place.point(g.a), a.place.point(g.b)], opening })
}

/// The room between two forms: their least distance; of two that are joined the widest opening between them; negative when one
/// stands in the other and leaves none.
pub fn gap(a: &Form, b: &Form) -> Result<f64> {
    clearance(a, b).map(|c| c.opening.unwrap_or(c.least))
}
