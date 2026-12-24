//! The googly eyes and the smile a sprite may wear: checked, found on its picture, painted on its tile, and how the pupils
//! swing in them.

use std::f64::consts::{PI, TAU};

use anyhow::{Context, Result, bail};
use mk_base::np;
use mk_base::pyjson::{self, Repr};
use serde::Deserialize;
use serde_json::{Value, json};

use super::chk::{self, Chk, In, Map, Table};
use super::f32s;
use super::lettering::Cover;
use super::parts::{Affine, Rgb, carried};
use crate::cut::portal::{Face, Gaze};

pub const KEYS: &[&str] = &["eyes", "mouth"];

/// `eyes` (true, or a table) and `mouth` of a sprite source; None: neither.
pub fn face(src: &Map, t: &Table, what: &str) -> Result<Value> {
    let no = json!(false);
    let (e, m) = (src.get("eyes").unwrap_or(&no), src.get("mouth").unwrap_or(&no));
    let Some(mouth) = m.as_bool() else {
        bail!("{what}: mouth = {}: true (a small doodled smile under the eyes) or false", m.repr());
    };
    let none = Map::new();
    let (eyes, e) = match e {
        Value::Bool(true) => (true, &none),
        Value::Bool(false) | Value::Null => (false, &none),
        Value::Object(m) => (true, m),
        _ => bail!("{what}: eyes = {}: true or a table {{size, wobble, look, seed, lane, times}}", e.repr()),
    };
    if !eyes && !mouth {
        return Ok(Value::Null);
    }
    const KNOWN: &[&str] = &["size", "wobble", "look", "seed", "times", "lane", "min_db", "every"];
    if let Some(e) = chk::extra(e, KNOWN) {
        bail!("{what}: eyes: unknown keys {e} (known: {})", pyjson::sorted(KNOWN));
    }
    let mut c = Chk {
        t: Table { out: json!({"size": 1.0, "seed": 1, "times": null, "lane": null, "min_db": null, "every": 1}).as_object().cloned().unwrap_or_default(),
                   pal: t.pal, what: format!("{what} eyes") },
        spec: e,
        kind: "eyes",
    };
    for k in ["size", "seed"] {
        if let Some(v) = e.get(k) {
            c.set(k, v.clone());
        }
    }
    c.num("size", In(0.1, 4.0))?;
    c.seed()?;
    wobble(&mut c, e)?;
    look(&mut c, e)?;
    if ["times", "lane", "min_db", "every"].iter().any(|k| e.contains_key(*k)) {
        for k in ["lane", "min_db", "every"] {
            if let Some(v) = e.get(k) {
                c.set(k, v.clone());
            }
        }
        c.hits(true)?;
    }
    c.set("eyes", eyes);
    c.set("mouth", mouth);
    Ok(c.t.out.into())
}

/// How the pupils swing: `wobble`, a number or `{amount, hz, damping}`.
fn wobble(c: &mut Chk, e: &Map) -> Result<()> {
    let one = json!(1.0);
    let v = e.get("wobble").unwrap_or(&one);
    let alone = json!({"amount": v}).as_object().cloned().unwrap_or_default();
    let m = v.as_object().unwrap_or(&alone);
    const KNOWN: &[&str] = &["amount", "hz", "damping"];
    if let Some(x) = chk::extra(m, KNOWN) {
        bail!("{} wobble: unknown keys {x} (known: {})", c.what, pyjson::sorted(KNOWN));
    }
    let mut w = c.sub("wobble", json!({"amount": 1.0, "hz": 3.0, "damping": 0.15}), m);
    w.nums(&[("amount", In(0.0, 10.0)), ("hz", In(0.3, 12.0)), ("damping", In(0.02, 0.9))])?;
    c.out.extend(w.out);
    Ok(())
}

/// Where the pupils look: "down", "viewer", "center" or a place of the frame.
fn look(c: &mut Chk, e: &Map) -> Result<()> {
    let down = json!("down");
    let v = e.get("look").unwrap_or(&down);
    let v = match v.as_str() {
        Some("down" | "viewer" | "center") => v.clone(),
        Some(_) => bail!("{} look {}: one of down, viewer, center, or [x, y] (frame fractions)", c.what, v.repr()),
        None => json!(chk::pair(v, &c.at("look"))?),
    };
    c.set("look", v);
    Ok(())
}

// ------------------------------------------------------------------------------------------------ on a tile
/// The pupils and the smile, the line round an eye, its white and that of its lower right.
const INK: Rgb = [0.055, 0.05, 0.065];
const RIM_INK: Rgb = [0.12, 0.11, 0.13];
const WHITE: Rgb = [1.0; 3];
const SHADE: Rgb = [0.78, 0.79, 0.85];
/// The rim line's width and the room between a pupil and it, shares of the eye's radius; a pupil's radius, of the white's.
const RIM: f64 = 0.1;
const MARGIN: f64 = 0.03;
const PUPIL: f64 = 0.52;
/// The glint on an eye, shares of the white's radius: its middle, its radii, its tilt in degrees, its opacity.
const GLINT: ([f64; 2], [f64; 2], f64, f64) = ([-0.34, -0.4], [0.19, 0.12], -38.0, 0.9);
/// The smile, eye radii: half its width, how far its middle dips, its line (no thinner than so many px).
const SMILE: [f64; 3] = [0.62, 0.34, 0.17];
const LEAST_LINE: f64 = 1.1;

/// A resting pupil hangs this far down its free radius, or looks this far toward what it looks at.
const SAG: f64 = 0.72;
const GAZE: f64 = 0.8;
/// The swing: steps a second, over so many of the spring's decay times before the frame, or seconds at most.
const RATE: f64 = 60.0;
const SETTLE: f64 = 4.0;
const LONGEST: f64 = 3.0;
/// A hit's kick (free radii it swings), how far off straight up it goes and each eye of it apart (radians); what a pupil
/// keeps of its speed off the rim; its fastest, free radii a second per radian a second of the spring.
const KICK: f64 = 1.8;
const SPREAD: f64 = 1.0;
const JITTER: f64 = 0.3;
const BOUNCE: f64 = 0.35;
const FASTEST: f64 = 8.0;

/// A face that is found: an eye's radius as a share of the widest part's width, and between which shares of the box's
/// longer side; half the gap between the eyes, eye radii; the widest part is the rows at least this share of the widest;
/// the eyes sit this far down it; the smile so many eye radii below them, the first that is on the sprite.
const EYE: [f64; 3] = [0.19, 0.055, 0.12];
const APART: f64 = 1.15;
const WIDE: f64 = 0.9;
const UPPER: f64 = 0.3;
const DROPS: [f64; 3] = [1.75, 1.45, 1.2];

/// Where a sprite's face sits, shares of its box: its eyes, their radius (of the longer side), the middle of its smile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchors {
    pub at: [[f64; 2]; 2],
    pub r: f64,
    pub mouth: Option<[f64; 2]>,
}

/// A face on a tile, px: its eyes' middles, their radius, that of the white and of a pupil, how far a pupil's middle may
/// stray, the smile's middle, and where pupils rest (free radii) unless told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawn {
    pub eyes: Option<[[f64; 2]; 2]>,
    pub radius: f64,
    pub white: f64,
    pub pupil: f64,
    pub free: f64,
    pub mouth: Option<[f64; 2]>,
    pub rest: [f64; 2],
}

/// A picture in premultiplied colour and coverage.
pub struct Picture {
    pub size: [usize; 2],
    pub px: Vec<[f32; 4]>,
}

/// A sprite's anchors: what its registry entry says (`extra.eyes`: at, r, mouth), over what its coverage (`w` px wide)
/// shows where it says less.
pub fn anchors(said: Option<&Value>, alpha: &[f32], w: usize, what: &str) -> Result<Anchors> {
    let Some(said) = said.filter(|v| !v.is_null()) else { return Ok(found(alpha, w)) };
    let bad = || format!("{what}: extra.eyes = {}: expected {{at = [[x, y], [x, y]], r, mouth = [x, y] or false}} (fractions of the sprite's box)", said.repr());
    let Some(m) = said.as_object().filter(|m| m.keys().all(|k| ["at", "r", "mouth"].contains(&k.as_str()))) else { bail!(bad()) };
    let pair = |v: &Value| <[f64; 2]>::deserialize(v).with_context(bad);
    let all = m.len() == 3;
    let mut out = if all { Anchors { at: [[0.0; 2]; 2], r: 0.0, mouth: None } } else { found(alpha, w) };
    if let Some(v) = m.get("at") {
        out.at = <[[f64; 2]; 2]>::deserialize(v).with_context(bad)?;
        if out.at.iter().flatten().any(|v| !(-0.5..=1.5).contains(v)) {
            bail!("{what}: extra.eyes at = {}: fractions of the sprite's box (0..1, a little past it)", v.repr());
        }
    }
    if let Some(v) = m.get("r") {
        out.r = v.as_f64().filter(|r| (0.005..=0.5).contains(r)).with_context(|| format!("{what} extra.eyes r = {}: 0.005 .. 0.5", v.repr()))?;
    }
    if let Some(v) = m.get("mouth") {
        out.mouth = if v.is_null() || v == false { None } else { Some(pair(v)?) };
    }
    Ok(out)
}

/// A face found on a sprite: its eyes side by side on the upper middle of its widest part, where both lie on it, a smile
/// under them.
fn found(alpha: &[f32], wide: usize) -> Anchors {
    let tall = alpha.len() / wide;
    // averaged down in whole blocks to at most 256 px a side
    let k = wide.max(tall).div_ceil(256).max(1);
    let (w, h) = (wide.div_ceil(k), tall.div_ceil(k));
    let mut a = vec![0.0f64; w * h];
    if k == 1 {
        a.iter_mut().zip(alpha).for_each(|(o, v)| *o = f64::from(*v));
    } else {
        for (y, row) in alpha.chunks_exact(wide).enumerate() {
            row.iter().enumerate().for_each(|(x, v)| a[y / k * w + x / k] += f64::from(*v));
        }
        a.iter_mut().for_each(|v| *v /= (k * k) as f64);
    }
    let least = if a.iter().any(|v| *v >= 0.5) { 0.5 } else { f64::MIN_POSITIVE };
    let on: Vec<bool> = a.iter().map(|v| *v >= least).collect();
    // the longest run of each row: its length and its middle
    let runs: Vec<(f64, f64)> = on.chunks_exact(w).map(longest).collect();
    let widths: Vec<f64> = runs.iter().map(|r| r.0).collect();
    let n = (np::rint(0.05 * h as f64) as usize | 1).max(1);
    let smooth = np::convolve(&widths, &vec![1.0 / n as f64; n], np::Mode::Same);
    let most = smooth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let rows: Vec<usize> = (0..h).filter(|y| smooth[*y] >= WIDE * most).collect();
    let (top, bottom) = (rows[0] as f64, rows[rows.len() - 1] as f64);
    let middles: Vec<f64> = rows.iter().filter(|y| widths[**y] > 0.0).map(|y| runs[*y].1).collect();
    let cx = if middles.is_empty() { 0.5 * (w as f64 - 1.0) } else { np::median(&middles) };
    let long = wide.max(tall) as f64 / k as f64;
    let r = (EYE[0] * widths.iter().copied().fold(0.0, f64::max)).clamp(EYE[1] * long, EYE[2] * long);
    let covered = |cx: f64, cy: f64, r: f64| -> f64 {
        let (mut all, mut hit) = (0, 0);
        for (i, j) in (0..81).map(|i| (i % 9, i / 9)) {
            let (x, y) = (i as f64 / 4.0 - 1.0, j as f64 / 4.0 - 1.0);
            if x * x + y * y <= 1.0 {
                all += 1;
                let (px, py) = (np::rint(cx + r * x), np::rint(cy + r * y));
                hit += usize::from(px >= 0.0 && py >= 0.0 && px < w as f64 && py < h as f64 && on[py as usize * w + px as usize]);
            }
        }
        hit as f64 / all as f64
    };
    let want = top + UPPER * (bottom - top);
    let dx = r * APART;
    let mut best: Option<((bool, f64), f64, f64)> = None;
    for y in np::arange(want - r, want + 2.0 * r + 1e-9, 0.25 * r) {
        if !(0.0..=h as f64 - 1.0).contains(&y) {
            continue;
        }
        let row = runs[np::rint(y) as usize].1;
        let x0 = 0.5 * (if row.is_finite() { row } else { cx } + cx);
        let c = covered(x0 - dx, y, r).min(covered(x0 + dx, y, r));
        let score = if c >= 0.95 { (true, -(y - want).abs()) } else { (false, c - 0.02 * (y - want).abs() / r) };
        if best.as_ref().is_none_or(|(b, ..)| score > *b) {
            best = Some((score, x0, y));
        }
    }
    let (x0, y) = best.map_or((cx, want), |(_, x, y)| (x, y));
    let last = h as f64 - 1.0;
    let on_it = DROPS.iter().map(|d| y + d * r).find(|m| *m <= last && covered(x0, *m, 0.45 * r) >= 0.9);
    let mouth = on_it.unwrap_or((y + DROPS[0] * r).min(last));
    let share = |x: f64, n: usize| (x + 0.5) * k as f64 / n as f64;
    Anchors {
        at: [[share(x0 - dx, wide), share(y, tall)], [share(x0 + dx, wide), share(y, tall)]],
        r: r / long,
        mouth: Some([share(x0, wide), share(mouth, tall)]),
    }
}

/// The longest run of a row's pixels: how many, and its middle (none: not a number).
fn longest(row: &[bool]) -> (f64, f64) {
    let (mut best, mut from) = ((0, 0), None);
    for (x, on) in row.iter().chain(&[false]).enumerate() {
        match (on, from) {
            (true, None) => from = Some(x),
            (false, Some(s)) => {
                if x - s > best.0 {
                    best = (x - s, s);
                }
                from = None;
            }
            _ => {}
        }
    }
    match best {
        (0, _) => (0.0, f64::NAN),
        (n, s) => (n as f64, 0.5 * (2 * s + n) as f64 - 0.5),
    }
}

impl Drawn {
    /// A face on a sprite drawn `size` px.
    fn of(face: &Face, a: &Anchors, size: [usize; 2]) -> Drawn {
        let [w, h] = size.map(|n| n as f64);
        let base = a.r * w.max(h);
        let radius = base * face.size;
        let white = radius * (1.0 - RIM);
        let pupil = PUPIL * white;
        let px = |[x, y]: [f64; 2]| [x * w - 0.5, y * h - 0.5];
        let mouth = a.mouth.filter(|_| face.mouth).map(|m| {
            let [mx, my] = px(m);
            if !face.eyes {
                return [mx, my];
            }
            // the smile keeps its place under eyes that are drawn larger
            let ([x0, y], [x1, _]) = (a.at[0], a.at[1]);
            let (ex, ey) = ((x0 + x1) * 0.5 * w - 0.5, y * h - 0.5);
            [ex + (mx - ex), ey + (my - ey) * if base > 0.0 { radius / base } else { 1.0 }]
        });
        let rest = if face.look == Gaze::Way("viewer") { [0.0; 2] } else { [0.0, SAG] };
        Drawn { eyes: face.eyes.then(|| a.at.map(px)), radius, white, pupil, free: (white - pupil - MARGIN * radius).max(0.0), mouth, rest }
    }

    pub fn moved(mut self, by: [f64; 2]) -> Drawn {
        for [x, y] in self.eyes.iter_mut().flatten().chain(&mut self.mouth) {
            (*x, *y) = (*x + by[0], *y + by[1]);
        }
        self
    }

    /// The smile's line, and its width.
    fn smile(&self, [mx, my]: [f64; 2]) -> (Vec<[f64; 2]>, f64) {
        let [half, sag, line] = SMILE.map(|v| v * self.radius);
        let (a, b, c) = ([mx - half, my - sag], [mx - 0.05 * half, my + 1.075 * sag], [mx + half, my - 1.15 * sag]);
        let at = |u: f64| [0, 1].map(|i| (1.0 - u).powi(2) * a[i] + 2.0 * (1.0 - u) * u * b[i] + u * u * c[i]);
        (np::linspace(0.0, 1.0, 24).into_iter().map(at).collect(), line.max(LEAST_LINE))
    }

    /// The box the face reaches (None: nothing of it).
    fn reach(&self) -> Option<[f64; 4]> {
        let mut out: Option<[f64; 4]> = None;
        let mut take = |[x, y]: [f64; 2], r: f64| {
            let [a, b, c, d] = out.unwrap_or([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]);
            out = Some([a.min(x - r), b.min(y - r), c.max(x + r), d.max(y + r)]);
        };
        self.eyes.iter().flatten().for_each(|e| take(*e, self.radius));
        if let Some(m) = self.mouth {
            let (line, width) = self.smile(m);
            line.into_iter().for_each(|p| take(p, width));
        }
        out
    }
}

/// A sprite's picture (its middle at `anchor`) with a face's whites and smile painted on, grown where they stick out: the
/// picture, its anchor and the face on it.
pub fn paint(pic: Picture, anchor: [f64; 2], face: &Face, a: &Anchors) -> (Picture, [f64; 2], Drawn) {
    let [w, h] = pic.size;
    let drawn = Drawn::of(face, a, pic.size);
    let Some([x0, y0, x1, y1]) = drawn.reach() else { return (pic, anchor, drawn) };
    let past = |v: f64| (v.ceil() + 1.0).max(0.0) as usize;
    let (left, top) = (past(-x0), past(-y0));
    let mut pic = pic.padded([left, top, past(x1 - (w as f64 - 1.0)), past(y1 - (h as f64 - 1.0))]);
    let by = [left as f64, top as f64];
    let (anchor, drawn) = ([anchor[0] + by[0], anchor[1] + by[1]], drawn.moved(by));
    for [x, y] in drawn.eyes.into_iter().flatten() {
        let flat = |c: Rgb| move |_: f32, _: f32| f32s(c);
        pic.lay(disc(pic.size, [x, y], drawn.radius), flat(RIM_INK));
        let (sx, sy) = ((x - 0.3 * drawn.white) as f32, (y - 0.35 * drawn.white) as f32);
        let white = drawn.white.max(1e-6) as f32;
        let (light, shade) = (f32s(WHITE), f32s(SHADE));
        pic.lay(disc(pic.size, [x, y], drawn.white), |gx, gy| {
            let d = ((gx - sx) * (gx - sx) + (gy - sy) * (gy - sy)).sqrt();
            let k = ((d / white - 0.55) / 0.75).clamp(0.0, 1.0);
            std::array::from_fn(|i| light[i] + (shade[i] - light[i]) * (k * k))
        });
    }
    if let Some(m) = drawn.mouth {
        let (line, width) = drawn.smile(m);
        let ink = f32s(INK);
        pic.lay(stroke(pic.size, &line, width), |_, _| ink);
    }
    (pic, anchor, drawn)
}

impl Picture {
    /// With clear pixels round it: left, top, right, bottom.
    pub fn padded(self, [l, t, r, b]: [usize; 4]) -> Picture {
        if [l, t, r, b] == [0; 4] {
            return self;
        }
        let [w, h] = self.size;
        let size = [w + l + r, h + t + b];
        let mut px = vec![[0.0; 4]; size[0] * size[1]];
        for (row, from) in px.chunks_exact_mut(size[0]).skip(t).zip(self.px.chunks_exact(w)) {
            row[l..l + w].copy_from_slice(from);
        }
        Picture { size, px }
    }

    /// A colour laid over it where `on` covers.
    fn lay(&mut self, on: Option<Coverage>, colour: impl Fn(f32, f32) -> [f32; 3]) {
        let Some(on) = on else { return };
        for (i, c) in on.px.iter().enumerate() {
            let (x, y) = (on.at[0] as usize + i % on.size[0], on.at[1] as usize + i / on.size[0]);
            let p = &mut self.px[y * self.size[0] + x];
            let col = colour(x as f32, y as f32);
            for k in 0..3 {
                p[k] = p[k] * (1.0 - c) + col[k] * c;
            }
            p[3] = p[3] * (1.0 - c) + c;
        }
    }
}

/// How much of a shape covers each pixel of the box round it.
struct Coverage {
    at: [i64; 2],
    size: [usize; 2],
    px: Vec<f32>,
}

/// A shape within `reach` px of `mid`, in a picture of `size` px: None where it misses it.
fn coverage(size: [usize; 2], mid: [f64; 2], reach: f64, on: impl Fn(f32, f32) -> f32) -> Option<Coverage> {
    let at = mid.map(|v| ((v - reach).floor() as i64).max(0));
    let to = [0, 1].map(|i| ((mid[i] + reach).ceil() as i64 + 1).min(size[i] as i64));
    let n = [0, 1].map(|i| usize::try_from(to[i] - at[i]).ok().filter(|n| *n > 0));
    let size = [n[0]?, n[1]?];
    let px = (0..size[0] * size[1]).map(|i| on((at[0] as usize + i % size[0]) as f32, (at[1] as usize + i / size[0]) as f32)).collect();
    Some(Coverage { at, size, px })
}

fn disc(size: [usize; 2], mid: [f64; 2], r: f64) -> Option<Coverage> {
    let [cx, cy] = mid.map(|v| v as f32);
    let far = (r + 0.5) as f32;
    coverage(size, mid, r + 1.0, |x, y| (far - ((x - cx) * (x - cx) + (y - cy) * (y - cy)).sqrt()).clamp(0.0, 1.0))
}

/// An ellipse turned `angle` degrees counter-clockwise on screen.
fn ellipse(size: [usize; 2], mid: [f64; 2], [rx, ry]: [f64; 2], angle: f64) -> Option<Coverage> {
    let [cx, cy] = mid.map(|v| v as f32);
    let a = angle.to_radians();
    let (c, s, fx, fy, small) = (a.cos() as f32, a.sin() as f32, rx as f32, ry as f32, rx.min(ry) as f32);
    coverage(size, mid, rx.max(ry) + 1.0, |x, y| {
        let (u, v) = (((x - cx) * c - (y - cy) * s) / fx, ((x - cx) * s + (y - cy) * c) / fy);
        ((1.0 - (u * u + v * v).sqrt()) * small + 0.5).clamp(0.0, 1.0)
    })
}

/// A line `width` px wide, its ends round.
fn stroke(size: [usize; 2], line: &[[f64; 2]], width: f64) -> Option<Coverage> {
    let line: Vec<[f32; 2]> = line.iter().map(|p| p.map(|v| v as f32)).collect();
    let bound = |i: usize| line.iter().fold([f32::INFINITY, f32::NEG_INFINITY], |m, p| [m[0].min(p[i]), m[1].max(p[i])]);
    let (bx, by) = (bound(0), bound(1));
    let mid = [bx, by].map(|[lo, hi]| f64::from(0.5 * (lo + hi)));
    let half = 0.5 * width;
    let reach = 0.5 * f64::from((bx[1] - bx[0]).max(by[1] - by[0])) + half + 1.0;
    let far = (half + 0.5) as f32;
    coverage(size, mid, reach, |x, y| {
        let near = line.windows(2).map(|p| {
            let ([ax, ay], d) = (p[0], [p[1][0] - p[0][0], p[1][1] - p[0][1]]);
            let t = (((x - ax) * d[0] + (y - ay) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-9)).clamp(0.0, 1.0);
            let (u, v) = (ax + t * d[0] - x, ay + t * d[1] - y);
            (u * u + v * v).sqrt()
        });
        (far - near.fold(f32::INFINITY, f32::min)).clamp(0.0, 1.0)
    })
}

// ------------------------------------------------------------------------------------------------ the pupils
/// What a face's pupils look at in a picture of `size` px, `middle` what shows it: a point, px; None: they hang, or look
/// straight out (`Drawn::rest`).
pub fn looked_at(face: &Face, size: [f64; 2], middle: Option<[f64; 2]>) -> Option<[f64; 2]> {
    let share = |[x, y]: [f64; 2]| [x * size[0] - 0.5, y * size[1] - 0.5];
    match face.look {
        Gaze::Way("center") => Some(middle.unwrap_or_else(|| share([0.5; 2]))),
        Gaze::Way(_) => None,
        Gaze::At(p) => Some(share(p)),
    }
}

/// Two pupils' offsets, free radii, at clip second `t`: of the face `on` a tile that `laid` puts on the picture at any
/// clip second, kicked on the `hits`, looking at `look`. `key`: which copy it is.
#[allow(clippy::too_many_arguments)]
pub fn pupils(face: &Face, on: &Drawn, t: f64, hits: &[f64], key: &[i64], least: Option<f64>, laid: impl Fn(f64) -> Affine, look: Option<[f64; 2]>) -> Option<[[f64; 2]; 2]> {
    let eyes = on.eyes?;
    let decay = 1.0 / (TAU * face.hz * face.damping);
    let n = ((SETTLE * decay).min(LONGEST) * RATE).ceil() as i64;
    let g = (t * RATE + 1e-9).floor() as i64;
    let mut ts: Vec<f64> = (g - n..=g).map(|i| i as f64 / RATE).collect();
    let last = ts.len() - 1;
    if t - ts[last] > 1e-9 { ts.push(t) } else { ts[last] = t }
    let maps: Vec<Affine> = ts.iter().map(|t| laid(*t)).collect();
    let scales: Vec<f64> = maps.iter().map(|[[a, b, _], [c, d, _]]| (a * d - b * c).abs().sqrt()).collect();
    let least = least.unwrap_or_else(|| 0.3 * scales.iter().copied().fold(1e-6, f64::max));
    let free: Vec<f64> = scales.iter().map(|s| (on.free * s.max(least)).max(1e-3)).collect();
    let seen: Vec<[[f64; 2]; 2]> = maps.iter().map(|m| eyes.map(|e| carried(m, e))).collect();
    Some([0, 1].map(|e| swing(face, on.rest, &ts, &seen.iter().map(|c| c[e]).collect::<Vec<_>>(), &free, hits, &[key, &[e as i64]].concat(), look)))
}

/// A pupil's offset at the last of the clip seconds `ts` that its eye was at `at` (px) with a free radius of `free` px:
/// a spring about its rest, run exactly between events, that bounces off the rim.
#[allow(clippy::too_many_arguments)]
fn swing(face: &Face, hang: [f64; 2], ts: &[f64], at: &[[f64; 2]], free: &[f64], hits: &[f64], key: &[i64], look: Option<[f64; 2]>) -> [f64; 2] {
    let rest = |c: [f64; 2]| {
        let Some(l) = look else { return hang };
        let d = [l[0] - c[0], l[1] - c[1]];
        let n = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if n > 1e-6 { d.map(|v| GAZE * v / n) } else { [0.0; 2] }
    };
    let n = ts.len();
    if face.amount <= 0.0 || n < 2 {
        return rest(at[n - 1]);
    }
    let w = TAU * face.hz;
    let (al, wd) = (face.damping * w, w * (1.0 - face.damping * face.damping).sqrt());
    let run = |p: &mut [f64; 2], v: &mut [f64; 2], p0: [f64; 2], dt: f64| {
        if dt <= 0.0 {
            return;
        }
        let (e, cs, sn) = ((-al * dt).exp(), (wd * dt).cos(), (wd * dt).sin());
        for i in 0..2 {
            let (y, u) = (p[i] - p0[i], v[i]);
            p[i] = p0[i] + e * (y * cs + (u + al * y) / wd * sn);
            v[i] = e * (u * cs - (w * w * y + al * u) / wd * sn);
        }
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        if r > 1.0 {
            let m = p.map(|x| x / r);
            let out = v[0] * m[0] + v[1] * m[1];
            *p = m;
            if out > 0.0 {
                *v = [0, 1].map(|i| v[i] - (1.0 + BOUNCE) * out * m[i]);
            }
        }
    };
    let mut kicked: Vec<f64> = hits.iter().copied().filter(|h| ts[0] < *h && *h <= ts[n - 1]).collect();
    kicked.sort_by(f64::total_cmp);
    let mut kicked = kicked.into_iter().peekable();
    let (mut p, mut v, mut before) = (rest(at[0]), [0.0; 2], None::<[f64; 2]>);
    for i in 1..n {
        let dt = ts[i] - ts[i - 1];
        if dt <= 1e-12 {
            continue;
        }
        let u = [0, 1].map(|k| (at[i][k] - at[i - 1][k]) / dt);
        if let Some(b) = before {
            v = [0, 1].map(|k| v[k] - face.amount * (u[k] - b[k]) / free[i - 1]);
        }
        before = Some(u);
        let (p0, mut now) = (rest(at[i - 1]), ts[i - 1]);
        while let Some(h) = kicked.next_if(|h| *h <= ts[i]) {
            run(&mut p, &mut v, p0, h - now);
            let k = kick(face, h, key, look.is_some() || hang == [0.0; 2]);
            v = [v[0] + k[0], v[1] + k[1]];
            now = h;
        }
        let (s, most) = ((v[0] * v[0] + v[1] * v[1]).sqrt(), FASTEST * w);
        if s > most {
            v = v.map(|x| x * (most / s.max(1e-9)));
        }
        run(&mut p, &mut v, p0, ts[i] - now);
    }
    p
}

/// The speed a hit at clip second `h` gives a pupil, free radii a second: up from where it hangs, any way with `any`.
fn kick(face: &Face, h: f64, key: &[i64], any: bool) -> [f64; 2] {
    let hit = np::rint(h * 1000.0) as i64;
    // the copy goes one way, each of its eyes a little off it
    let drawn = |n: i64, key: &[i64]| hashed(&[&[face.seed, hit, n], key].concat());
    let u = drawn(1, &key[..key.len() - 1]);
    let a = if any { TAU * u } else { -0.5 * PI + (2.0 * u - 1.0) * SPREAD };
    let a = a + (2.0 * drawn(2, key) - 1.0) * JITTER;
    let s = face.amount * KICK * TAU * face.hz * (0.85 + 0.3 * drawn(3, key));
    [a.cos() * s, a.sin() * s]
}

/// 0 to 1 hashed from whole numbers.
fn hashed(parts: &[i64]) -> f64 {
    const STEP: u64 = 0x9E37_79B9_7F4A_7C15;
    let x = parts.iter().fold(0u64, |x, p| {
        let x = (x ^ *p as u64).wrapping_add(STEP);
        let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    });
    (x >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

/// The pupils and the glints of a tile's face, laid by `m` on a picture of `size` px, as coverages in their order;
/// `at`: the pupils' offsets (None: at rest).
pub fn pupil_inks(on: &Drawn, m: &Affine, at: Option<[[f64; 2]; 2]>, size: [u32; 2]) -> Vec<Cover> {
    let size = size.map(|n| n as usize);
    let [[a, b, _], [c, d, _]] = m;
    let s = (a * d - b * c).abs().sqrt();
    let mut out = Vec::new();
    let mut take = |got: Option<Coverage>, color: Rgb, alpha: f64| {
        out.extend(got.map(|g| Cover { size: g.size, px: g.px, at: g.at, color, alpha }));
    };
    for (e, eye) in on.eyes.into_iter().flatten().enumerate() {
        let [cx, cy] = carried(m, eye);
        let [dx, dy] = at.map_or(on.rest, |o| o[e]);
        take(disc(size, [cx + dx * on.free * s, cy + dy * on.free * s], on.pupil * s), INK, 1.0);
        let (r, ([gx, gy], [rx, ry], tilt, alpha)) = (on.white * s, GLINT);
        take(ellipse(size, [cx + gx * r, cy + gy * r], [(rx * r).max(0.6), (ry * r).max(0.45)], tilt), WHITE, alpha);
    }
    out
}

/// The face of a sprite source as [`face`] leaves it; None: it wears none.
pub fn worn(v: &Value) -> Option<Face> {
    let m = v.as_object()?;
    let num = |k: &str| m.get(k).and_then(Value::as_f64);
    let on = |k: &str| m.get(k).and_then(Value::as_bool).unwrap_or(false);
    let look = match (m.get("look").and_then(Value::as_str), m.get("look").and_then(Value::as_array)) {
        (_, Some(p)) => Gaze::At([0, 1].map(|i| p.get(i).and_then(Value::as_f64).unwrap_or(0.5))),
        (Some("viewer"), _) => Gaze::Way("viewer"),
        (Some("center"), _) => Gaze::Way("center"),
        _ => Gaze::Way("down"),
    };
    Some(Face {
        eyes: on("eyes"),
        mouth: on("mouth"),
        size: num("size")?,
        seed: num("seed")? as i64,
        amount: num("amount")?,
        hz: num("hz")?,
        damping: num("damping")?,
        look,
        times: m.get("times").and_then(Value::as_array).map(|t| t.iter().filter_map(Value::as_f64).collect()),
        lane: m.get("lane").and_then(Value::as_str).map(str::to_owned),
        min_db: num("min_db"),
        every: num("every").map_or(1, |v| v as i64),
    })
}

/// The clip seconds that kick the pupils of a face: its own, those of its lane over the whole song, or `own`.
pub fn kicks(v: &Value, own: &[f64], hits: Option<&Map>) -> Result<Vec<f64>> {
    let Some(m) = v.as_object() else { return Ok(Vec::new()) };
    if let Some(t) = m.get("times").and_then(Value::as_array) {
        return Ok(t.iter().filter_map(Value::as_f64).collect());
    }
    let Some(lane) = m.get("lane").filter(|l| !l.is_null()) else { return Ok(own.to_vec()) };
    let Some(hits) = hits else {
        bail!("eyes: lane {} needs the [audio] hits file (`mk timeline hits` writes it)", lane.repr());
    };
    super::lanes::pick(hits, &super::lanes::choice(m, "eyes")?, f64::NEG_INFINITY, f64::INFINITY).context("eyes")
}
