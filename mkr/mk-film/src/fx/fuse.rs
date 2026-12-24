//! An ember running along the threads of the scene, sparks off it, the thread behind it still hot.

use std::f64::consts::PI;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np;
use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mk_base::tween::Ease;
use mkr_post::fx::lines::Segment;
use mkr_post::fx::{Op, fuse as post};

use super::chk::{self, Any, Chk, In, num};
use super::fields::region;
use super::parts::{carried, keyed};
use super::run::round;
use super::{FrameFx, Fx, Mask, Missing, Plan, Point, Rgb, Spec, f32s, sheet};

#[derive(Debug, Clone, Deserialize)]
pub struct Fuse {
    /// The threads it runs along, one after another.
    pub legs: Vec<Leg>,
    pub lit: Vec<[f64; 2]>,
    pub color: Rgb,
    pub core: Rgb,
    pub width: f64,
    pub glow: f64,
    pub hot: f64,
    pub ember: f64,
    pub sparks: f64,
    pub flash: f64,
    pub breath: f64,
    pub seed: i64,
    pub mask: Option<Mask>,
    /// The `name` of the sheet whose sticker the threads are in, and the shot that one is seen through ([`super::links`]).
    pub sheet: Option<String>,
    pub through: Option<String>,
}

impl Spec for Fuse {
    const KEYS: &'static [&'static str] = &["breath", "color", "core", "ember", "flash", "girth", "glow", "hot",
        "legs", "lit", "mask", "objects", "seed", "sheet", "sparks", "width"];

    fn defaults() -> Value {
        json!({"lit": 1.0, "color": "love", "core": "gold", "width": 3.0, "girth": null, "glow": 7.0, "hot": 0.3,
              "ember": 10.0, "sparks": 60.0, "flash": 1.0, "breath": 0.35, "seed": 1, "mask": null, "sheet": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let Some(list) = c.get("legs").as_array().filter(|a| !a.is_empty()) else {
            return Err(c.fail("legs = [{yarn = \"<name>\", t = [set off, arrive]}, ...]: the threads the ember runs along, one after another"));
        };
        let mut legs = list.iter().enumerate().map(|(j, v)| leg(v, &c.at(&format!("legs[{j}]")))).collect::<Result<Vec<_>>>()?;
        let t = |l: &Value, i: usize| l["t"][i].as_f64().unwrap_or(0.0);
        if let Some(w) = legs.windows(2).find(|w| t(&w[1], 0) < t(&w[0], 1) - 1e-9) {
            return Err(c.fail(format_args!("legs run one after another: one sets off at {}, before the one before it arrives ({})", pyjson::g(t(&w[1], 0)),
                                           pyjson::g(t(&w[0], 1)))));
        }
        c.keys("lit")?;
        c.colour("color")?;
        c.colour("core")?;
        c.num("width", In(0.2, 60.0))?;
        if !c.is_none("girth") {
            let g = c.num("girth", In(0.0, 1.0))?;
            for l in &mut legs {
                l["girth"] = g.into();
            }
        }
        c.set("legs", legs);
        c.nums(&[("glow", In(0.0, 200.0)), ("hot", In(0.0, 30.0)), ("ember", In(0.0, 200.0)), ("sparks", In(0.0, 2000.0)), ("flash", In(0.0, 4.0)),
                 ("breath", In(0.0, 1.0))])?;
        c.seed()?;
        c.mask(false)?;
        if !c.is_none("sheet") {
            if c.str("sheet").is_empty() {
                return Err(c.fail(format_args!("sheet = {}: the `name` of the sheet whose live sticker the threads are in", c.repr("sheet"))));
            }
            if !c.is_none("mask") {
                return Err(c.fail("a fuse in a sheet's sticker takes no `mask` (the sheet lays the sticker over the picture: the light goes over it)"));
            }
        }
        c.set("through", Value::Null);
        Ok(())
    }
}

impl Plan for Fuse {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 || self.legs.iter().all(|l| l.at(t).is_none()) {
            return Ok(true);
        }
        let m = self.marks(cx, fx, frame)?;
        let px = cx.px * m.scale;
        let lit = !m.lines[0].is_empty() || !m.lines[1].is_empty();
        let mut masks = m.lines.to_vec();
        let mut embers = Vec::with_capacity(m.embers.len());
        for (j, p, r, k) in m.embers {
            let mut sparks = None;
            if self.sparks > 0.0 {
                let segs = self.sparkle(cx, fx, j, frame)?;
                if !segs.is_empty() {
                    sparks = Some(masks.len() as u32);
                    masks.push(segs);
                }
            }
            embers.push(post::Ember { at: f32s(p), r2: [blob(r), blob(0.45 * r), blob(2.6 * r)], k: f32s([(1.1 * k).min(1.0), 2.2 * k, 0.28 * k]), sparks });
        }
        let core: [f32; 3] = f32s(self.core);
        let sigma = self.glow * px;
        out.push(Op::Fuse(post::Fuse {
            masks,
            color: f32s(self.color),
            core,
            mid: core.map(|c| 0.5 * c + 0.5),
            white: (1.0f32 / 255.0) * WHITE as f32,
            glow: (self.glow > 0.0 && lit).then(|| post::Glow {
                sigma,
                gain: (-(1.0 - GLOW_PEAK).ln() * (2.0 * PI).sqrt() * sigma / (self.width * px).max(1.0)) as f32,
            }),
            embers,
            flares: m.flares.into_iter().map(|(p, r, k)| post::Flare { at: f32s(p), r2: [blob(r), blob(3.0 * r)], k: f32s([(1.4 * k).min(1.0), 0.25 * k]) }).collect(),
            strength: s as f32,
            mask: region(cx, fx, self.mask, frame)?,
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        if self.sheet.is_none() {
            out.extend(self.along());
        }
    }

    fn own_points(&self, _: &Fx, out: &mut Vec<(Point, Option<String>)>) {
        if self.sheet.is_some() {
            out.extend(self.along().map(|p| (p, self.through.clone())));
        }
    }
}

/// A thread the ember runs along from `t[0]` to `t[1]`: a poly curve of the scene and how many points it has.
#[derive(Debug, Clone, Deserialize)]
pub struct Leg {
    pub object: String,
    pub points: usize,
    pub t: [f64; 2],
    pub back: bool,
    pub span: [f64; 2],
    pub ease: String,
    /// Metres across.
    pub girth: f64,
}

impl Fuse {
    /// Every point of its threads, in the order they are run along.
    fn along(&self) -> impl Iterator<Item = Point> {
        self.legs.iter().enumerate().flat_map(|(j, l)| {
            let o = l.object.repr();
            (0..l.points).map(move |k| Point {
                tail: format!("f{j}p{k}"),
                expr: format!("(lambda o: o.matrix_world @ Vector(o.data.splines[0].points[{k}].co[:3]))\
                               (bpy.data.objects[{o}].evaluated_get(bpy.context.evaluated_depsgraph_get()))"),
            })
        })
    }
}

fn leg(v: &Value, w: &str) -> Result<Value> {
    const KNOWN: &[&str] = &["yarn", "thread", "object", "points", "t", "back", "span", "ease"];
    const PARTS: &[&str] = &["head", "back", "wrist_L", "wrist_R", "knee_L", "knee_R"];
    let Some(m) = v.as_object() else {
        anyhow::bail!("{w}: a table {{yarn | thread | object, t = [set off, arrive], back, span, ease}}");
    };
    if let Some(e) = chk::extra(m, KNOWN) {
        anyhow::bail!("{w}: unknown keys {e} (known: {})", KNOWN.join(", "));
    }
    let which: Vec<&str> = KNOWN[..3].iter().copied().filter(|k| m.contains_key(*k)).collect();
    let &[k] = &which[..] else {
        anyhow::bail!("{w}: give one of `yarn` (a [[yarn]]'s name), `thread` (\"<marionette prop>:<part>\") or `object` (a poly curve's name, \
                       with its `points`)");
    };
    let Some(name) = m[k].as_str().filter(|n| !n.is_empty()) else { anyhow::bail!("{w}: {k} = {}: a name", m[k].repr()) };
    // the threads the build makes: their curves' names, points and thickness
    let (object, n, girth) = match k {
        "yarn" => (format!("{name}_thread"), Some(40), 2.0 * 0.002),
        "thread" => {
            let (prop, part) = name.split_once(':').unwrap_or((name, ""));
            if prop.is_empty() || !PARTS.contains(&part) {
                anyhow::bail!("{w}: thread = {}: \"<marionette prop>:<part>\", a part of {}", name.repr(), PARTS.join(", "));
            }
            (format!("{prop}_thread_{part}"), Some(24), 2.0 * 0.0015)
        }
        _ => (name.to_owned(), None, 0.0),
    };
    let n = m.get("points").map(|v| chk::whole(v, &format!("{w} points"), In(2.0, 400.0))).transpose()?.or(n);
    let Some(n) = n else { anyhow::bail!("{w}: an `object` needs its `points` (how many its poly curve has)") };
    let two = |v: &Value| v.as_array().filter(|a| a.len() == 2).cloned();
    let t = m.get("t").unwrap_or(&Value::Null);
    let Some(t) = two(t) else { anyhow::bail!("{w}: t = {}: [set off, arrive] clip seconds", t.repr()) };
    let at = |v: &Value| num(v, &format!("{w} t"), Any);
    let t = [at(&t[0])?, at(&t[1])?];
    if t[1] < t[0] {
        anyhow::bail!("{w}: t = {}: it arrives before it sets off", json!(t).repr());
    }
    let whole = json!([0.0, 1.0]);
    let s = m.get("span").unwrap_or(&whole);
    let Some(s) = two(s) else { anyhow::bail!("{w}: span = {}: [from, to] shares of the way along it", s.repr()) };
    let of = |v: &Value| num(v, &format!("{w} span"), In(0.0, 1.0));
    let s = [of(&s[0])?, of(&s[1])?];
    if s[1] < s[0] {
        anyhow::bail!("{w}: span = {}: it runs from the first share to the second (`back` turns it round)", json!(s).repr());
    }
    let back = m.get("back").unwrap_or(&Value::Bool(false));
    if !back.is_boolean() {
        anyhow::bail!("{w}: back is true or false");
    }
    let linear = json!("linear");
    let ease = m.get("ease").unwrap_or(&linear);
    if !matches!(ease.as_str(), Some("linear" | "in" | "out" | "inout")) {
        anyhow::bail!("{w}: ease {} is none of linear, in, out, inout", ease.repr());
    }
    Ok(json!({"object": object, "points": n, "t": t, "back": back, "span": s, "ease": ease, "girth": girth}))
}

/// A point nearer the camera than this (metres) is behind it.
const NEAR: f64 = 0.02;
/// How bright a glow is over a thread, and how white its hottest part burns.
const GLOW_PEAK: f64 = 0.45;
const WHITE: f64 = 0.6;
/// A flare lasts this long, a spark between these, seconds; frame heights a second squared it falls by.
const FLASH: f64 = 0.3;
const SPARK_LIFE: [f64; 2] = [0.12, 0.32];
const GRAVITY: f64 = 0.9;
const BREATH_RATE: f64 = 1.1;

/// The square of a blob's radius.
fn blob(r: f64) -> f32 {
    r.max(0.001).powi(2) as f32
}

/// A thread's run in front of the camera: where each point is seen, how deep, its share of the way along, how thick the
/// thread is there, px.
struct Run {
    p: Vec<[f64; 2]>,
    d: Vec<f64>,
    u: Vec<f64>,
    wide: Vec<f64>,
}

/// The place `s` of the way between two seen points, straight in the scene; `c`: the middle of the picture.
fn between(c: [f64; 2], (p, dp): ([f64; 2], f64), (q, dq): ([f64; 2], f64), s: f64) -> ([f64; 2], f64) {
    let d = dp + s * (dq - dp);
    let on = |i: usize| {
        let (a, b) = ((p[i] - c[i]) * dp, (q[i] - c[i]) * dq);
        c[i] + (a + s * (b - a)) / d.max(1e-6)
    };
    ([on(0), on(1)], d)
}

/// The runs of a thread's points that are in front of the camera, cut where it goes behind.
fn runs(p: &[[f64; 2]], d: &[f64], us: &[f64], c: [f64; 2]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    let mut cur: Option<Run> = None;
    let push = |r: &mut Run, (p, d): ([f64; 2], f64), u: f64| {
        r.p.push(p);
        r.d.push(d);
        r.u.push(u);
    };
    for k in 0..p.len() {
        if d[k] > NEAR {
            let r = cur.get_or_insert_with(|| {
                let mut r = Run { p: Vec::new(), d: Vec::new(), u: Vec::new(), wide: Vec::new() };
                if k > 0 {
                    let s = (NEAR - d[k - 1]) / (d[k] - d[k - 1]);
                    push(&mut r, between(c, (p[k - 1], d[k - 1]), (p[k], d[k]), s.clamp(0.0, 1.0) + 1e-4), us[k - 1] + s * (us[k] - us[k - 1]));
                }
                r
            });
            push(r, (p[k], d[k]), us[k]);
        } else if let Some(mut r) = cur.take() {
            let s = (d[k - 1] - NEAR) / (d[k - 1] - d[k]);
            push(&mut r, between(c, (p[k - 1], d[k - 1]), (p[k], d[k]), s.clamp(0.0, 1.0) - 1e-4), us[k - 1] + s * (us[k] - us[k - 1]));
            out.push(r);
        }
    }
    out.extend(cur);
    out.retain(|r| r.p.len() >= 2);
    out
}

impl Run {
    /// Where share `u` of the way along is seen, and the point before it.
    fn at(&self, c: [f64; 2], u: f64) -> Option<([f64; 2], usize)> {
        let n = self.u.len();
        if u < self.u[0] - 1e-9 || u > self.u[n - 1] + 1e-9 {
            return None;
        }
        let k = np::searchsorted_right(&self.u, u).saturating_sub(1).min(n - 2);
        let du = self.u[k + 1] - self.u[k];
        let s = if du <= 1e-12 { 0.0 } else { (u - self.u[k]) / du };
        Some((between(c, (self.p[k], self.d[k]), (self.p[k + 1], self.d[k + 1]), s).0, k))
    }
}

/// A line of brightness `value` (0..255), `thick` px, cut to `area`, its ends in 1/16 px.
fn segment(p: [f64; 2], q: [f64; 2], value: f64, thick: f64, [x0, y0, x1, y1]: [f64; 4]) -> Option<Segment> {
    let d = [q[0] - p[0], q[1] - p[1]];
    let (mut u0, mut u1) = (0.0f64, 1.0f64);
    for (a, b) in [(-d[0], p[0] - x0), (d[0], x1 - p[0]), (-d[1], p[1] - y0), (d[1], y1 - p[1])] {
        if a == 0.0 {
            if b < 0.0 {
                return None;
            }
        } else if a < 0.0 {
            u0 = u0.max(b / a);
        } else {
            u1 = u1.min(b / a);
        }
    }
    if u0 > u1 || value <= 0.0 {
        return None;
    }
    let at = |u: f64, i: usize| round((p[i] + u * d[i]) * 16.0);
    // both its ends are round
    Some([at(u0, 0), at(u0, 1), at(u1, 0), at(u1, 1), round(value).min(255), round(thick).max(1), 3])
}

/// What the ember leaves on a frame: the cool, the hot and the white lines; the embers (leg, place, radius, brightness);
/// the flares (place, radius, brightness); and how much larger the sheet's sticker shows them.
struct Marks {
    lines: [Vec<Segment>; 3],
    embers: Vec<(usize, [f64; 2], f64, f64)>,
    flares: Vec<([f64; 2], f64, f64)>,
    scale: f64,
}

/// A leg as a frame sees it.
struct Way {
    runs: Vec<Run>,
    /// The middle of the picture its points are seen in.
    c: [f64; 2],
    scale: f64,
}

impl Leg {
    /// How far along it the ember is at `t`; None: it has not set off.
    fn at(&self, t: f64) -> Option<f64> {
        let [t0, t1] = self.t;
        if t < t0 {
            return None;
        }
        let s = if t1 <= t0 { 1.0 } else { ((t - t0) / (t1 - t0)).min(1.0) };
        let e = match self.ease.as_str() {
            "in" => Ease::In.at(s),
            "out" => Ease::Out.at(s),
            "inout" => Ease::InOut.at(s),
            _ => s,
        };
        Some(self.span[0] + (self.span[1] - self.span[0]) * e)
    }

    /// When the ember passed share `u` of the way.
    fn passed(&self, u: f64) -> f64 {
        let ([t0, t1], [u0, u1]) = (self.t, self.span);
        if u1 <= u0 || t1 <= t0 {
            return t0;
        }
        let e = ((u - u0) / (u1 - u0)).clamp(0.0, 1.0);
        let s = match self.ease.as_str() {
            "in" => e.sqrt(),
            "out" => 1.0 - (1.0 - e).sqrt(),
            "inout" => {
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..30 {
                    let mid = 0.5 * (lo + hi);
                    if mid * mid * (3.0 - 2.0 * mid) < e { lo = mid } else { hi = mid }
                }
                0.5 * (lo + hi)
            }
            _ => e,
        };
        t0 + s * (t1 - t0)
    }

    /// Whether the ember stays where it is.
    fn still(&self) -> bool {
        self.span[1] - self.span[0] < 1e-6
    }

    fn burning(&self, t: f64) -> bool {
        self.t[0] <= t && t <= self.t[1]
    }
}

impl Fuse {
    /// How hot, and how bright, leg `l` is at share `u` of its way.
    fn heat(&self, l: &Leg, u: f64, t: f64) -> [f64; 2] {
        if l.at(t).is_none_or(|e| u > e + 1e-9) || u < l.span[0] - 1e-9 {
            return [0.0; 2];
        }
        let age = t - l.passed(u);
        let hot = if self.hot <= 0.0 { 0.0 } else { (1.0 - age / self.hot).max(0.0) };
        [hot, keyed(&self.lit, t).max(0.0).max(hot)]
    }

    /// Leg `j` as `frame` sees it.
    fn way(&self, cx: &FrameFx, fx: &Fx, j: usize, frame: i64) -> Result<Way> {
        let l = &self.legs[j];
        let first: usize = self.legs[..j].iter().map(|l| l.points).sum();
        let mut seen = (0..l.points).map(|k| cx.seen(fx, first + k, frame)).collect::<Result<Vec<_>>>()?;
        let near: Vec<f64> = seen.iter().filter(|s| s.depth > NEAR && s.m > 0.0).map(|s| s.m * s.depth).collect();
        let unit = if near.is_empty() { 0.0 } else { np::median(&near) };
        if l.back {
            seen.reverse();
        }
        let p: Vec<[f64; 2]> = seen.iter().map(|s| cx.place(s.p)).collect();
        let d: Vec<f64> = seen.iter().map(|s| s.depth).collect();
        let mut c = cx.place([0.5; 2]);
        let mut runs = runs(&p, &d, &np::linspace(0.0, 1.0, l.points), c);
        let mut scale = 1.0;
        if let Some(name) = &self.sheet {
            let Some((sheet, body)) = sheet::named(cx, name) else {
                anyhow::bail!("fx {} (fuse): sheet = {}: this output has no sheet of that name", fx.index, name.repr());
            };
            let a = body.carry(cx, sheet, frame as f64, cx.t(frame))?;
            runs.iter_mut().flat_map(|r| &mut r.p).for_each(|p| *p = carried(&a, *p));
            c = carried(&a, c);
            scale = (a[0][0] * a[1][1] - a[0][1] * a[1][0]).abs().sqrt();
        }
        let girth = l.girth * unit * cx.wh()[1] * scale;
        for r in &mut runs {
            r.wide = r.d.iter().map(|d| girth / d.max(NEAR)).collect();
        }
        Ok(Way { runs, c, scale })
    }

    fn marks(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Marks> {
        let ([w, h], px, t) = (cx.wh(), cx.px, cx.t(frame));
        let area = [-4.0 * w, -4.0 * h, 5.0 * w, 5.0 * h];
        let mut out = Marks { lines: Default::default(), embers: Vec::new(), flares: Vec::new(), scale: 1.0 };
        for (j, l) in self.legs.iter().enumerate() {
            let Some(e) = l.at(t) else { continue };
            let way = self.way(cx, fx, j, frame)?;
            out.scale = way.scale;
            let least = self.width * px * way.scale;
            for r in &way.runs {
                for k in 0..r.u.len() - 1 {
                    let (a, b) = (r.u[k].max(l.span[0]), r.u[k + 1].min(e));
                    if b <= a + 1e-9 {
                        continue;
                    }
                    let (Some((p, _)), Some((q, _))) = (r.at(way.c, a), r.at(way.c, b)) else { continue };
                    let ([ha, la], [hb, lb]) = (self.heat(l, a, t), self.heat(l, b, t));
                    let (hot, lit) = (0.5 * (ha + hb), 0.5 * (la + lb));
                    let thick = least.max(0.5 * (r.wide[k] + r.wide[k + 1]));
                    let looks = [(255.0 * lit * (1.0 - hot), thick), (255.0 * lit * hot, thick), (255.0 * hot * hot, (0.45 * thick).max(1.0))];
                    for (m, (v, th)) in out.lines.iter_mut().zip(looks) {
                        m.extend(segment(p, q, v, th, area));
                    }
                }
            }
            if l.burning(t) && let Some((r, (p, k))) = way.runs.iter().find_map(|r| r.at(way.c, e).map(|g| (r, g))) {
                let breath = if l.still() { 1.0 + self.breath * (2.0 * PI * BREATH_RATE * (t - l.t[0])).sin() } else { 1.0 };
                out.embers.push((j, p, 0.5 * (r.wide[k] + r.wide[k + 1]), breath));
            }
            let age = t - l.t[1];
            let flare = if l.still() || !(0.0..=FLASH).contains(&age) { 0.0 } else { self.flash * (1.0 - age / FLASH).powi(2) };
            if flare > 0.0 && let Some((p, _)) = way.runs.iter().rev().find_map(|r| r.at(way.c, l.span[1])) {
                out.flares.push((p, age / FLASH, flare));
            }
        }
        let r0 = self.ember * px * out.scale;
        for (j, _, r, k) in &mut out.embers {
            *r = r0.max(*r);
            *k *= 0.82 + 0.36 * self.flicker(fx, *j, frame);
        }
        for (_, r, _) in &mut out.flares {
            *r = r0 * (2.5 + 5.0 * *r);
        }
        Ok(out)
    }

    fn flicker(&self, fx: &Fx, j: usize, frame: i64) -> f64 {
        let r = |g: i64| Rng::new([self.seed, fx.index as i64, j as i64, g]).random();
        let (g, u) = (frame.div_euclid(3), frame.rem_euclid(3) as f64 / 3.0);
        (1.0 - u) * r(g) + u * r(g + 1)
    }

    /// The sparks off leg `j`'s ember that are in the air on `frame`.
    fn sparkle(&self, cx: &FrameFx, fx: &Fx, j: usize, frame: i64) -> Result<Vec<Segment>> {
        let [w, h] = cx.wh();
        let area = [-10.0, -10.0, w + 10.0, h + 10.0];
        let l = &self.legs[j];
        let mut out = Vec::new();
        for g in frame - (SPARK_LIFE[1] * cx.fps).ceil() as i64..=frame {
            let mut rng = Rng::new([self.seed, fx.index as i64, j as i64, g + 1_000_000]);
            let mut from = None;
            for _ in 0..rng.poisson(self.sparks / cx.fps) {
                let a = rng.uniform(0.0, 2.0 * PI);
                let speed = rng.uniform(0.05, 0.22);
                let life = rng.uniform(SPARK_LIFE[0], SPARK_LIFE[1]);
                let age = (frame - g) as f64 / cx.fps;
                if age > life {
                    continue;
                }
                let bright = rng.uniform(0.5, 1.0);
                if g < fx.f0 {
                    continue;
                }
                let p = match from {
                    Some(p) => p,
                    None => *from.insert(self.ember_at(cx, fx, l, j, g)?),
                };
                let Some(p) = p else { continue };
                let v = [speed * a.cos(), speed * a.sin() - 0.08];
                let at = |a: f64| [p[0] + v[0] * a * h, p[1] + (v[1] * a + 0.5 * GRAVITY * a * a) * h];
                let fade = (1.0 - age / life).powi(2);
                let before = (age - 1.0 / cx.fps).max(0.0);
                out.extend(segment(at(before), at(age), 255.0 * bright * fade, (1.6 * cx.px).max(1.0), area));
            }
        }
        Ok(out)
    }

    /// Where leg `j`'s ember is seen on frame `g`; None where it does not burn, is behind the camera, or was not looked up.
    fn ember_at(&self, cx: &FrameFx, fx: &Fx, l: &Leg, j: usize, g: i64) -> Result<Option<[f64; 2]>> {
        let t = cx.t(g);
        let Some(u) = l.at(t).filter(|_| l.burning(t)) else { return Ok(None) };
        match self.way(cx, fx, j, g) {
            Ok(w) => Ok(w.runs.iter().find_map(|r| r.at(w.c, u)).map(|p| p.0)),
            Err(e) if e.is::<Missing>() => Ok(None),
            Err(e) => Err(e),
        }
    }
}
