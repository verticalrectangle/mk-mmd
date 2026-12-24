//! What entries take from each other once all are planned: a thread the sheet it is tied to, a cutout what carries it, a zap
//! the sheets it leaves and lands on.

use anyhow::{Result, bail};
use mk_base::pyjson::{self, Repr};
use serde_json::json;

use super::cutout::Place;
use super::parts::{MoveKey, move_at};
use super::thread::Tie;
use super::zap::Jump;
use super::{Body, Fx};

/// A cut effect's frames, `first`..=`last`, and what it is called.
pub struct Window {
    pub first: i64,
    pub last: i64,
    pub what: String,
}

/// What the entries are tied by, besides each other.
struct Cut<'a> {
    transitions: &'a [(&'a str, f64)],
    fps: f64,
    frame0: i64,
}

/// Ties every entry to those it goes by. `transitions`: the kind and clip second of each of the cut's, in their order;
/// `windows`: the frames of all its cut effects.
pub fn link(fxs: &mut [Fx], transitions: &[(&str, f64)], windows: &[Window], fps: f64, frame0: i64) -> Result<()> {
    let cut = Cut { transitions, fps, frame0 };
    for tie in [ride, thread, zap, trail, fuse, brushes] {
        for i in 0..fxs.len() {
            let mut fx = fxs[i].clone();
            tie(&mut fx, fxs, &cut)?;
            fxs[i] = fx;
        }
    }
    check_windows(fxs, windows)
}

/// The sheet whose sticker leaves a trail.
fn trail(fx: &mut Fx, fxs: &[Fx], _: &Cut) -> Result<()> {
    let body = fx.body.clone();
    let Body::Trails(t) = &*body else { return Ok(()) };
    let Some(name) = &t.sheet else { return Ok(()) };
    let what = format!("fx {} (trails)", fx.index);
    let Some(s) = sheet(fxs, name).filter(|s| !s.objects.is_empty()) else {
        bail!("{what}: sheet = {}: no sheet of that `name` lays a live sticker (`objects`)", name.repr());
    };
    if fx.aspect.iter().any(|(_, e)| !matches!(&*e.body, Body::Trails(e) if e.sheet == t.sheet)) {
        bail!("{what}: an aspect.<output> table may not change the sheet");
    }
    fx.change(|m| drop(m.insert("sheet_index".into(), s.index.into())))
}

/// The shot the threads of a fuse in a sheet's sticker are seen through.
fn fuse(fx: &mut Fx, fxs: &[Fx], _: &Cut) -> Result<()> {
    let body = fx.body.clone();
    let Body::Fuse(super::fuse::Fuse { sheet: Some(name), .. }) = &*body else { return Ok(()) };
    let Some(s) = own_camera(fxs, name) else {
        bail!("fx {} (fuse): sheet = {}: no sheet of that `name` lays a live sticker of its own (`objects` and no `clip`) for its threads to be \
               seen in", fx.index, name.repr());
    };
    fx.change(|m| drop(m.insert("through".into(), json!(s.shot))))
}

/// The shots the brushes of a paint program see their sheets' stickers through (its own entry alone: its outputs' keep none).
fn brushes(fx: &mut Fx, fxs: &[Fx], _: &Cut) -> Result<()> {
    let body = fx.body.clone();
    let Body::Paintapp(p) = &*body else { return Ok(()) };
    for (j, name) in p.brush.iter().enumerate().filter_map(|(j, b)| b.sheet.as_ref().map(|n| (j, n))) {
        let Some(s) = own_camera(fxs, name) else {
            bail!("fx {} (paintapp) brush: sheet = {}: no sheet of that `name` lays a live sticker of its own (`objects` and no `clip`) for its \
                   point to ride", fx.index, name.repr());
        };
        *fx = fx.with(|m| m["brush"][j]["through"] = json!(s.shot))?;
    }
    Ok(())
}

/// The sheet named `name`.
fn sheet<'a>(fxs: &'a [Fx], name: &str) -> Option<&'a Fx> {
    fxs.iter().find(|s| matches!(&*s.body, Body::Sheet(_)) && s.name.as_deref() == Some(name))
}

/// The same, where it lays a figure's sticker of its own: its figure is seen through one camera.
fn own_camera<'a>(fxs: &'a [Fx], name: &str) -> Option<&'a Fx> {
    sheet(fxs, name).filter(|s| !s.objects.is_empty() && matches!(&*s.body, Body::Sheet(b) if b.clip.is_none()))
}

fn seconds(ts: Vec<f64>) -> String {
    if ts.is_empty() { "none".to_owned() } else { json!(ts).repr() }
}

/// Finds what carries a cutout, and those of its outputs.
fn ride(fx: &mut Fx, fxs: &[Fx], &Cut { transitions, fps, .. }: &Cut) -> Result<()> {
    let what = format!("fx {} (cutout)", fx.index);
    let g = pyjson::g;
    let near = |a: f64, b: f64| (a - b).abs() <= 0.5 / fps;
    fx.revise(|e, m| {
        let Body::Cutout(c) = &*e.body else { return Ok(false) };
        let tr = match &c.at {
            Place::Frame { .. } | Place::Point { .. } => return Ok(false),
            Place::Table { .. } => {
                let on = |s: &&Fx| matches!(&*s.body, Body::Sheet(b) if b.clip.is_some()) && s.f0 <= e.f0 && e.f1 <= s.f1;
                let Some(s) = fxs.iter().rev().find(on) else {
                    bail!("{what}: at rides a table, and no table (a sheet with a `clip`) spans its {}..{} s", g(e.from), g(e.to));
                };
                json!(s.index)
            }
            Place::Rewind { t, .. } => {
                let rewinds = || fxs.iter().filter(|r| matches!(&*r.body, Body::Rewind(_)));
                let Some(r) = rewinds().find(|r| near(r.from, *t)) else {
                    bail!("{what}: at rides the rewind from {} s; the rewinds start at {}", g(*t), seconds(rewinds().map(|r| r.from).collect()));
                };
                if r.index > e.index {
                    bail!("{what}: it rides the playhead of fx {} (rewind), which comes after it in the table: put the cutout after the \
                           rewind, over its bar", r.index);
                }
                json!(r.index)
            }
            Place::Sticker { t, .. } => {
                let peels = || {
                    fxs.iter().filter_map(|s| if let Body::Sheet(b) = &*s.body { Some((s.index, b)) } else { None }).flat_map(|(s, b)| {
                        let hollows = b.hollows.iter().enumerate().filter_map(move |(i, h)| h.peel.as_ref().map(|p| (s, Some(i), p.peel.t)));
                        b.peel.iter().map(move |p| (s, None, p.t)).chain(hollows)
                    })
                };
                let Some((s, i, _)) = peels().find(|p| near(p.2, *t)) else {
                    let mut ts: Vec<f64> = peels().map(|p| p.2).collect();
                    ts.sort_by(f64::total_cmp);
                    bail!("{what}: at rides the sticker peeled from {} s; the sheets' peels start at {}", g(*t), seconds(ts));
                };
                json!([s, i])
            }
            Place::Peel { t, .. } | Place::Tear { t, .. } => {
                let kind = if matches!(c.at, Place::Peel { .. }) { "peel" } else { "tear" };
                let Some(i) = transitions.iter().position(|(k, at)| *k == kind && near(*at, *t)) else {
                    let have = transitions.iter().filter(|(k, _)| *k == kind).map(|(_, at)| *at).collect();
                    bail!("{what}: at rides the {kind} at {} s; the {kind} transitions are at {}", g(*t), seconds(have));
                };
                json!(i)
            }
        };
        m["at"]["tr"] = tr;
        Ok(true)
    })
}

/// The shot a thread's scene point is seen through, and how many frames before its own it is looked up on.
fn thread(fx: &mut Fx, fxs: &[Fx], &Cut { fps, frame0, .. }: &Cut) -> Result<()> {
    let Body::Thread(t) = &*fx.body else { return Ok(()) };
    if !matches!(t.at, Tie::Point { .. }) {
        return Ok(());
    }
    let Some(s) = own_camera(fxs, &t.sheet) else {
        bail!("fx {} (thread): sheet = {}: no sheet of that `name` lays a live sticker of its own (`objects` and no `clip`) for its world point \
               to be seen with", fx.index, t.sheet.repr());
    };
    let lag = |e: &Fx| if let Body::Thread(t) = &*e.body { (t.lag * fps - 1e-9).ceil() as i64 } else { 0 };
    let back = fx.all().map(lag).max().unwrap_or(0);
    let first = (fx.f0 - back).max(frame0);
    fx.revise(|e, m| {
        let point = matches!(&*e.body, Body::Thread(t) if matches!(t.at, Tie::Point { .. }));
        if point {
            (m["at"]["shot"], m["at"]["back"], m["at"]["first"]) = (json!(s.shot), back.into(), first.into());
        }
        Ok(point)
    })
}

fn keys(fx: &Fx) -> &[MoveKey] {
    if let Body::Sheet(s) = &*fx.body { &s.figure.stand.keys } else { &[] }
}

/// The sheets a figure's zaps leave and land on.
fn zap(fx: &mut Fx, fxs: &[Fx], &Cut { fps, frame0, .. }: &Cut) -> Result<()> {
    let what = format!("fx {} (zap)", fx.index);
    let g = pyjson::g;
    let Body::Zap(z) = &*fx.body else { return Ok(()) };
    let mut sheets: Vec<&Fx> = Vec::new();
    for name in &z.sheet {
        let Some(s) = sheet(fxs, name).filter(|s| !s.objects.is_empty()) else {
            bail!("{what}: sheet = {}: no sheet of that `name` lays a live sticker (`objects`)", name.repr());
        };
        if !sheets.iter().any(|t| t.index == s.index) {
            sheets.push(s);
        }
    }
    sheets.sort_by_key(|s| s.index);
    for (_, e) in &fx.aspect {
        let same = |e: &super::zap::Zap| e.sheet == z.sheet && e.zaps.iter().map(|z| z.t).eq(z.zaps.iter().map(|z| z.t));
        if !matches!(&*e.body, Body::Zap(e) if same(e)) {
            bail!("{what}: an aspect.<output> table may not change the sheets or the zaps' times");
        }
    }
    let on = |g: i64| sheets.iter().rev().find(|s| (s.f0..s.f1).contains(&g)).copied();
    let index = |g: i64| on(g).map(|s| s.index);
    for z in &z.zaps {
        let Jump { t, frame, .. } = *z;
        let (a, b) = (z.tries[0], z.tries[z.tries.len() - 1]);
        if let Some(g0) = (a - 1..b + z.snap.max(1)).find(|g| on(*g).is_none()) {
            bail!("{what}: the zap at {} s: none of its sheets ({}) lays her on frame {g0}", g(t), names(fx));
        }
        let (Some(before), Some(after)) = (on(frame - 1), on(frame)) else { unreachable!("found above") };
        if z.fail && (a..=b).any(|g| index(g) != Some(before.index)) {
            bail!("{what}: the zap at {} s fails: she stays where she is, so one sheet lays her there through its tries", g(t));
        }
        let pose = |e: &Fx, g: i64| move_at(keys(e), (g - frame0) as f64 / fps, 0.5 / fps);
        if !z.fail && before.index == after.index && before.all().all(|e| pose(e, frame - 1) == pose(e, frame)) {
            bail!("{what}: the zap at {} s: sheet {} lays her in the same place on frames {} and {frame}: step its keys there (`ease = \"step\"` \
                   at {}), zap to another sheet, or give it `fail = true`", g(t), before.name.as_deref().unwrap_or_default().repr(), frame - 1, g(t));
        }
        if let Some(gone) = (frame..(frame + z.ghost).min(z.last + 1)).find(|g| on(*g).is_none()) {
            bail!("{what}: the ghost of the zap at {} s shows on frames {frame}..{}, but none of its sheets lays her on frame {gone} (the sheet \
                   that does draws it): name the sheet she is on then in `sheet`, or give the zap a shorter `life`", g(t),
                  (frame + z.ghost).min(z.last + 1) - 1);
        }
    }
    let laid: Vec<_> = sheets.iter().map(|s| json!([s.index, s.f0, s.f1])).collect();
    let by: Vec<_> = z.zaps.iter().map(|z| (index(z.frame - 1), index(z.frame))).collect();
    fx.change(|m| {
        m.insert("laid".into(), laid.clone().into());
        for (z, (before, after)) in m.get_mut("zaps").and_then(serde_json::Value::as_array_mut).into_iter().flatten().zip(&by) {
            (z["before"], z["after"]) = (json!(before), json!(after));
        }
    })
}

fn names(fx: &Fx) -> String {
    if let Body::Zap(z) = &*fx.body { z.sheet.join(", ") } else { String::new() }
}

/// A rewind shows the frames the cut was rendered to, not its cut effects.
fn check_windows(fxs: &[Fx], windows: &[Window]) -> Result<()> {
    for fx in fxs {
        let Body::Rewind(r) = &*fx.body else { continue };
        for s in &r.map {
            let (lo, hi) = (s.g0.min(s.g1), s.g0.max(s.g1));
            if let Some(w) = windows.iter().find(|w| lo <= w.last && w.first <= hi) {
                bail!("fx {} (rewind): the segment at {} s shows {}..{} s, into {}: a rewind shows the rendered frames with the effects before it, \
                       not the cut effects: choose seconds outside the window", fx.index, pyjson::g(s.t), pyjson::g(s.from), pyjson::g(s.to), w.what);
            }
        }
    }
    Ok(())
}
