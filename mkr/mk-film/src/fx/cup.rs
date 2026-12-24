//! The cup on a table: its coffee, the rings and the pads on it, the cut's own frame seen in it, the punches through it and
//! the doodles that lie round it.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Mutex;

use anyhow::{Result, anyhow, bail};
use mk_base::np::{linspace, rint};
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mk_base::tween::{Ease, clamp01};
use mkr_post::fx::columns::Hold;
use mkr_post::fx::figure::Shadow;
use mkr_post::fx::fling::{Fling, Moment, Thrown, Tile};
use mkr_post::fx::recipe::{By, Name, Past, Recipe, Step};
use mkr_post::fx::{Op, spiral as post};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::fields::{self, Pattern};
use super::flow::cubic;
use super::parts::{Affine, Rgb, carried, compose};
use super::sheet::{Sheet, spring};
use super::sheetdesk::{self, Doodle, Doodles, Draw, Shape};
use super::{FrameFx, Fx, f32s, grade, masked, skydraw, tiles};

type P2 = [f64; 2];

#[derive(Debug, Deserialize)]
pub struct Cup {
    pub center: P2,
    /// Table heights across and down.
    pub radius: P2,
    line: Option<Line>,
    pub map: Option<Vec<Rgb>>,
    pub lumas: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct Line {
    color: Rgb,
    width: f64,
    alpha: f64,
}

/// The cut's own frame as the coffee: a world point of it laid on the table.
#[derive(Debug, Deserialize)]
struct Inside {
    at: P2,
    metre: f64,
    shadow: Option<Wall>,
}

/// The shadow the cup's wall casts inside it.
#[derive(Debug, Deserialize)]
struct Wall {
    color: Rgb,
    alpha: f64,
    width: f64,
    offset: P2,
}

#[derive(Debug, Deserialize)]
struct Touch {
    t: f64,
    at: Option<P2>,
    dip: f64,
    settle: f64,
}

#[derive(Debug, Deserialize)]
struct Pad {
    at: P2,
    size: f64,
    turn: f64,
    notch: f64,
    color: Rgb,
    light: Rgb,
    veins: bool,
    seed: i64,
}

#[derive(Debug, Deserialize)]
struct Rings {
    colors: Vec<Rgb>,
    size: f64,
    speed: f64,
    count: usize,
    gap: f64,
    life: f64,
    band: f64,
    opacity: f64,
    motif: String,
}

#[derive(Debug, Deserialize)]
struct Drops {
    #[serde(flatten)]
    group: Doodles,
    reach: f64,
    own_area: bool,
}

/// A way through the cup: into the cut's own picture that lies under the table, or out of it.
#[derive(Debug, Deserialize)]
pub struct Punch {
    t: f64,
    dur: f64,
    pub out: bool,
    fade: f64,
}

impl Punch {
    fn window(&self) -> (f64, f64) {
        if self.out { (self.t, self.t + self.dur) } else { (self.t - self.dur, self.t) }
    }

    /// How much of the cup shows the picture under the table `u` of the way through.
    fn shown(&self, u: f64) -> f64 {
        if self.fade <= 0.0 {
            return 1.0;
        }
        Ease::InOut.at(clamp01(if self.out { 1.0 - u } else { u } / self.fade))
    }
}

/// What a table carries that floats in its cup or lies round it.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Floats {
    pub cup: Option<Cup>,
    inside: Option<Inside>,
    touch: Option<Vec<Touch>>,
    pads: Option<Vec<Pad>>,
    rings: Option<Rings>,
    drops: Option<Drops>,
    doodles: Option<Doodles>,
    punch: Option<Vec<Punch>>,
}

/// A ring of water running out: where from (table fractions), how far it has come (table heights) and how strong it is.
struct Front {
    at: P2,
    r: f64,
    a: f64,
}

/// Seconds a front takes to come up, and how much fainter each later one of a touch is.
const COMES: f64 = 0.12;
const FAINTER: f64 = 0.18;
/// A pad's bob as a front passes under it: a share of its size, Hz, the seconds it dies away in.
const BOB: (f64, f64, f64) = (0.012, 1.8, 1.1);
const PAD_SHADOW: f64 = 0.35;
/// The cut is shrunk by area first where it is seen smaller than this.
const SHRINK: f64 = 0.7;

/// What the check leaves for a film to fill in: drops leave at the first touch, from it.
pub fn filled(map: &Map<String, Value>) -> Value {
    let mut map = map.clone();
    let first = map.get("touch").and_then(|t| t[0].get("t")).cloned();
    if let Some(jump) = map.get_mut("drops").and_then(|d| d.get_mut("jump")).filter(|j| j.is_object()) {
        if let Some(t) = first.filter(|_| jump["t"].is_null()) {
            jump["t"] = t;
        }
        if jump["from"].is_null() {
            jump["from"] = json!("figure");
        }
    }
    Value::Object(map)
}

impl Floats {
    fn touches(&self) -> &[Touch] {
        self.touch.as_deref().unwrap_or(&[])
    }

    fn pads(&self) -> &[Pad] {
        self.pads.as_deref().unwrap_or(&[])
    }

    pub fn strewn(&self) -> bool {
        self.doodles.is_some() || self.drops.is_some()
    }

    /// The punch going on at `t` and how far through it is.
    pub fn punch(&self, t: f64) -> Option<(&Punch, f64)> {
        self.punch.iter().flatten().find_map(|p| {
            let (a, b) = p.window();
            (a <= t && t < b).then(|| (p, (t - a) / (b - a)))
        })
    }

    /// Whether the cut's own picture is what there is at `t`: the table was left through its cup, or not yet come out of.
    pub fn gone(&self, t: f64) -> bool {
        let all = self.punch.as_deref().unwrap_or(&[]);
        let start = all.first().is_some_and(|p| p.out);
        all.iter().filter(|p| p.t <= t).fold(start, |_, p| !p.out)
    }

    /// The view through punch `p`: table px to frame px, and how large the picture in the cup is shown.
    pub fn through(&self, p: &Punch, u: f64, rest: &dyn Fn(f64) -> Affine, size: P2, table: P2) -> (Affine, f64) {
        let Some(cup) = &self.cup else { return (rest(p.t), 1.0) };
        let (a, b) = p.window();
        let rest = rest(if p.out { b } else { a });
        let last = size[0].hypot(size[1]) / 2.0 / (cup.radius[0].min(cup.radius[1]) * table[1]);
        let turn = rest[0][1].atan2(rest[0][0]);
        let from = (zoom(&rest), turn, back(&rest, size.map(|v| (v - 1.0) / 2.0)));
        let to = (last, turn, [cup.center[0] * table[0] - 0.5, cup.center[1] * table[1] - 0.5]);
        let m = if p.out { grade::between(to, from, Ease::Out.at(u), size) } else { grade::between(from, to, Ease::In.at(u), size) };
        (m, zoom(&m) / last)
    }

    /// Where a touch lands.
    fn lands(&self, t: &Touch) -> P2 {
        t.at.or_else(|| self.pads().first().map(|p| p.at)).unwrap_or([0.5; 2])
    }

    /// The pad a touch lands on.
    fn pad_of(&self, t: &Touch, aspect: f64) -> Option<usize> {
        let Some(at) = t.at else { return Some(0) };
        let mut best = None;
        let mut near = f64::INFINITY;
        for (i, p) in self.pads().iter().enumerate() {
            let d = ((p.at[0] - at[0]) * aspect).hypot(p.at[1] - at[1]);
            if d <= 0.6 * p.size && d < near {
                (best, near) = (Some(i), d);
            }
        }
        best
    }

    /// How far from a touch its rings start: the rim of the pad it pushes down.
    fn start(&self, t: &Touch, aspect: f64) -> f64 {
        self.pad_of(t, aspect).and_then(|i| self.pads().get(i)).map_or(0.0, |p| 0.5 * p.size)
    }

    fn fronts(&self, t: f64, aspect: f64) -> Vec<Front> {
        let Some(rings) = &self.rings else { return Vec::new() };
        let mut out = Vec::new();
        for k in self.touches() {
            let start = self.start(k, aspect);
            for j in 0..rings.count {
                let age = t - k.t - j as f64 * rings.gap;
                if age > 0.0 && age < rings.life {
                    let a = (age / COMES).min(1.0) * (1.0 - age / rings.life).powi(2) * (1.0 - FAINTER * j as f64).max(0.1);
                    out.push(Front { at: self.lands(k), r: start + rings.speed * age, a });
                }
            }
        }
        out
    }

    /// How far pad `i` is pushed into the coffee at `t`, a share of its size.
    fn dip(&self, i: usize, t: f64, fronts: &[Front], aspect: f64) -> f64 {
        let pushed: f64 = self.touches().iter().filter(|k| self.pad_of(k, aspect) == Some(i)).map(|k| spring(t - k.t, k.dip, k.settle)).sum();
        let (Some(pad), Some(rings)) = (self.pads().get(i), &self.rings) else { return pushed };
        let bob: f64 = fronts.iter().map(|f| {
            let d = ((pad.at[0] - f.at[0]) * aspect).hypot(pad.at[1] - f.at[1]);
            let since = (f.r - d) / rings.speed;
            if since > 0.0 && since < BOB.2 { BOB.0 * f.a * (2.0 * PI * BOB.1 * since).sin() * (1.0 - since / BOB.2) } else { 0.0 }
        }).sum();
        pushed + bob
    }

    /// How the figure's sticker dips with the first pad, on the table.
    pub fn dipped(&self, t: f64, table: P2) -> Option<Affine> {
        let pad = self.pads().first()?;
        let aspect = table[0] / table[1];
        let dip = self.dip(0, t, &self.fronts(t, aspect), aspect);
        let c = [pad.at[0] * table[0] - 0.5, pad.at[1] * table[1] - 0.5];
        Some([[1.0 - dip, 0.0, c[0] * dip], [0.0, 1.0 - dip, c[1] * dip]])
    }
}

pub fn zoom(m: &Affine) -> f64 {
    m[0][0].hypot(m[1][0])
}

/// The degrees counter-clockwise a map turns by.
pub fn turn(m: &Affine) -> f64 {
    m[0][1].atan2(m[0][0]).to_degrees()
}

fn inverse(m: &Affine) -> Affine {
    let [[a, b, x], [c, d, y]] = *m;
    let k = 1.0 / (a * d - b * c);
    [[d * k, -b * k, (b * y - d * x) * k], [-c * k, a * k, (c * x - a * y) * k]]
}

fn back(m: &Affine, p: P2) -> P2 {
    carried(&inverse(m), p)
}

/// What lies on a table for good: the doodles round the cup and the drops in it.
pub struct Strewn {
    doodles: Vec<Doodle>,
    drops: Vec<Doodle>,
}

/// What a cup keeps from frame to frame.
pub struct Shelf {
    pads: Mutex<HashMap<(usize, i64), Tile>>,
    /// The seconds its doodles hop on, and its drops.
    hops: [Vec<f64>; 2],
}

impl Shelf {
    pub fn new(v: &Floats, fx: &Fx, hits: Option<&Map<String, Value>>) -> Result<Shelf> {
        let of = |d: Option<&Doodles>, name: &str| sheetdesk::hops(d, fx.map.get(name), fx, hits);
        Ok(Shelf { pads: Mutex::default(), hops: [of(v.doodles.as_ref(), "doodles")?, of(v.drops.as_ref().map(|d| &d.group), "drops")?] })
    }
}

/// A frame of a table with what floats on it.
pub struct Afloat<'a, 'c> {
    pub on: Draw<'a, 'c>,
    pub floats: &'a Floats,
    pub shelf: &'a Shelf,
    pub frame: i64,
    /// Table px.
    pub table: P2,
    /// Table px to frame px.
    pub map: Affine,
    pub hit: Option<(&'a Punch, f64)>,
    /// How large the picture in the cup is shown through a punch.
    pub scale: f64,
}

/// The cup's rim as it is seen: how far each pixel is from it.
struct Rim {
    m: Affine,
    r: P2,
    zoom: f64,
}

impl Rim {
    const CODE: &'static str = "let rim = vec2<f32>(rimx, rimy);
        let on_rim = vec2<f32>(ka * f32(p.x) + kb * f32(p.y) + kc, kd * f32(p.x) + ke * f32(p.y) + kf);
        let dist = (dot(on_rim, on_rim) - 1.0) / (2.0 * length(on_rim / rim) + 1e-9) * zoom;";

    /// The ellipse round `c` (table px) of radii `r`.
    fn new(map: &Affine, c: P2, r: P2) -> Rim {
        let [a, b] = inverse(map);
        Rim { m: [[a[0] / r[0], a[1] / r[0], (a[2] - c[0]) / r[0]], [b[0] / r[1], b[1] / r[1], (b[2] - c[1]) / r[1]]], r, zoom: zoom(map) }
    }

    fn values(&self) -> Vec<(Name, f32)> {
        let [[a, b, c], [d, e, f]] = self.m;
        values(["ka", "kb", "kc", "kd", "ke", "kf", "rimx", "rimy", "zoom"], [a, b, c, d, e, f, self.r[0], self.r[1], self.zoom])
    }

    /// The farthest a pixel of the frame is from it, past it.
    fn far(&self, [w, h]: P2) -> f64 {
        let at = |p: P2| {
            let [u, v] = carried(&self.m, p);
            (u * u + v * v - 1.0) / (2.0 * (u / self.r[0]).hypot(v / self.r[1]) + 1e-9) * self.zoom
        };
        [[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]].map(at).into_iter().fold(f64::MIN, f64::max)
    }
}

fn values<const N: usize>(names: [&'static str; N], v: [f64; N]) -> Vec<(Name, f32)> {
    names.into_iter().zip(v).map(|(n, v)| (n.into(), v as f32)).collect()
}

fn formula(area: Option<[u32; 4]>, reads: &[&'static str], values: Vec<(Name, f32)>, code: String) -> Step {
    Step::Formula { to: "out".into(), size: None, area, reads: reads.iter().map(|r| (*r).into()).collect(), values, code: code.into() }
}

fn recipe(steps: Vec<Step>, out: &mut Vec<Op>) {
    out.push(Op::Recipe(Recipe { files: Vec::new(), steps, of: None }));
}

impl<'a> Afloat<'a, '_> {
    fn t(&self) -> f64 {
        self.on.cx.t(self.frame)
    }

    fn key(&self, what: &str) -> String {
        format!("table{}-{what}", self.on.fx.index)
    }

    fn hold(&self, what: &str, out: &mut Vec<Op>) {
        out.push(Op::Hold(Hold { key: self.key(what), frame: self.frame }));
    }

    fn held(&self, what: &str, to: &'static str) -> Step {
        Step::Kept { key: self.key(what), frame: self.frame, to: to.into() }
    }

    fn place(&self, [x, y]: P2) -> P2 {
        [x * self.table[0] - 0.5, y * self.table[1] - 0.5]
    }

    fn rim(&self) -> Option<(&'a Cup, Rim)> {
        let cup = self.floats.cup.as_ref()?;
        Some((cup, Rim::new(&self.map, self.place(cup.center), cup.radius.map(|r| r * self.table[1]))))
    }

    /// The cut's own frame lies in the cup.
    fn inside(&self) -> Option<&'a Inside> {
        self.floats.inside.as_ref().filter(|_| self.hit.is_none())
    }

    /// Keeps the cut's own frame, where something of it is to be seen in the cup.
    pub fn keep(&self, out: &mut Vec<Op>) {
        if self.inside().is_some() || self.hit.is_some() {
            self.hold("cut", out);
        }
    }

    /// Whether the cup covers the frame with nothing of the clip in it.
    pub fn covers(&self) -> bool {
        self.inside().is_some() && self.rim().is_some_and(|(_, r)| r.far(self.on.cx.wh()) < -0.5)
    }

    /// The coffee over the clip; `own` draws it where it has colours of its own.
    pub fn coffee(&self, own: impl FnOnce(&mut Vec<Op>) -> Result<()>, out: &mut Vec<Op>) -> Result<()> {
        let Some((cup, rim)) = self.rim() else { return Ok(()) };
        let v = self.floats;
        let fronts = v.fronts(self.t(), self.table[0] / self.table[1]);
        if self.inside().is_none() && cup.map.is_none() && fronts.is_empty() && v.pads().is_empty() {
            return Ok(());
        }
        let covers = self.covers();
        if !covers {
            self.hold("clip", out);
        }
        match self.inside() {
            Some(i) => self.cut(i, out)?,
            None if cup.map.is_some() => own(out)?,
            None => {}
        }
        if let Some(r) = &v.rings {
            self.rings(r, &fronts, out)?;
        }
        self.pads(&fronts, out)?;
        if let Some(w) = self.inside().and_then(|i| i.shadow.as_ref()) {
            self.wall(cup, w, out);
        }
        if !covers {
            let code = format!("{} return vec4<f32>(mix(clip(p).xyz, in_(p).xyz, clamp(0.5 - dist, 0.0, 1.0)), 1.0);", Rim::CODE);
            recipe(vec![self.held("clip", "clip"), formula(None, &["clip", "in"], rim.values(), code)], out);
        }
        Ok(())
    }

    /// The cut's own frame carried onto the coffee.
    fn cut(&self, i: &Inside, out: &mut Vec<Op>) -> Result<()> {
        let cx = self.on.cx;
        let size = cx.wh();
        let (p, metre) = cx.point(self.on.fx, 0, self.frame)?;
        if metre <= 0.0 {
            bail!("fx {} (sheet): inside: its point has no size on frame {}: it lies behind the cut's camera or at it", self.on.fx.index, self.frame);
        }
        let upright = super::tabledraw::similarity(self.place(i.at), i.metre * self.table[1] / (metre * size[1]), -turn(&self.map).to_radians(), p);
        let mut m = compose(&self.map, &upright);
        let mut steps = vec![self.held("cut", "cut")];
        let warp = |m: Affine| Step::Warp { from: "cut".into(), to: "out".into(), size: None, m: [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]],
                                            past: Past::MirrorOnce };
        let still = (0..2).all(|i| (0..2).all(|j| (m[i][j] - f64::from(u8::from(i == j))).abs() < 1e-4));
        let z = zoom(&m);
        if still {
            // at its own size it is laid on whole pixels, untouched
            steps.push(warp([[1.0, 0.0, rint(m[0][2])], [0.0, 1.0, rint(m[1][2])]]));
        } else if z > 1.0 {
            let [[a, b, c], [d, e, f]] = inverse(&m);
            let v = values(["ka", "kb", "kc", "kd", "ke", "kf", "w", "h"], [a, b, c, d, e, f, size[0], size[1]]);
            steps.push(formula(None, &["cut"], v, CUBIC.into()));
        } else {
            if z < SHRINK {
                let small = size.map(|n| rint(n * z / SHRINK).max(1.0));
                let k = [small[0] / size[0], small[1] / size[1]];
                steps.push(Step::Resize { from: "cut".into(), to: "small".into(), size: small.map(|n| n as u32), by: By::Area });
                m = compose(&m, &[[1.0 / k[0], 0.0, 0.5 / k[0] - 0.5], [0.0, 1.0 / k[1], 0.5 / k[1] - 0.5]]);
                steps.push(match warp(m) {
                    Step::Warp { to, size, m, past, .. } => Step::Warp { from: "small".into(), to, size, m, past },
                    s => s,
                });
            } else {
                steps.push(warp(m));
            }
        }
        recipe(steps, out);
        Ok(())
    }

    /// Rings of a drift that stands still, shown where the fronts run.
    fn rings(&self, rings: &Rings, fronts: &[Front], out: &mut Vec<Op>) -> Result<()> {
        let cx = self.on.cx;
        let unit = zoom(&self.map) * self.table[1];
        let mut centres: Vec<P2> = Vec::new();
        for f in fronts {
            if !centres.contains(&f.at) {
                centres.push(f.at);
            }
        }
        let drift: Pattern = serde_json::from_value(json!({"pattern": "drift", "colors": rings.colors, "speed": 0.0, "step": 0.0, "layout": "rings",
                                                           "motif": rings.motif, "size": rings.size}))?;
        let band = rings.band * rings.size;
        for c in centres {
            let own = || fronts.iter().filter(|f| f.at == c);
            let p = carried(&self.map, self.place(c));
            let reach = own().map(|f| f.r).fold(0.0, f64::max) * unit + 2.0;
            let Some(area) = super::run::around(&[p], cx.size, reach) else { continue };
            self.hold("still", out);
            out.push(Op::Spiral(post::Spiral { pattern: fields::spec(&drift, 0.0, p, unit), blend: 0, strength: 1.0, mask: None }));
            let mut v = values(["mx", "my", "unit", "soft", "band", "opacity"], [p[0], p[1], unit, (0.12 * band * unit).max(1.5), band, rings.opacity]);
            let mut code = String::from("let rho = length(vec2<f32>(p) - vec2<f32>(mx, my)) / unit; var m = 0.0; var tail = 0.0;");
            for (i, f) in own().enumerate() {
                v.extend([(format!("r{i}").into(), f.r as f32), (format!("a{i}").into(), f.a as f32)]);
                code += &format!("tail = clamp(1.0 - (r{i} - rho) / band, 0.0, 1.0);
                                  m = max(m, a{i} * clamp((r{i} - rho) * unit / soft + 0.5, 0.0, 1.0) * tail * tail);");
            }
            code += "return vec4<f32>(mix(old.xyz, in_(p).xyz, m * opacity), old.w);";
            recipe(vec![self.held("still", "out"), formula(Some(area), &["in"], v, code)], out);
        }
        Ok(())
    }

    fn shadow(&self) -> Option<Shadow> {
        masked::shadow(self.on.cx, &self.on.sheet.figure.shadow)
    }

    fn pads(&self, fronts: &[Front], out: &mut Vec<Op>) -> Result<()> {
        let cx = self.on.cx;
        let unit = zoom(&self.map) * self.table[1];
        let shadow = self.shadow().map(|s| Shadow { offset: s.offset.map(|v| 0.5 * v), blur: (0.5 * s.blur).max(1.0), alpha: PAD_SHADOW, ..s });
        let (mut tiles, mut thrown) = (Vec::new(), Vec::new());
        for (i, pad) in self.floats.pads().iter().enumerate() {
            let size = pad.size * unit * (1.0 - self.floats.dip(i, self.t(), fronts, self.table[0] / self.table[1]));
            let at = carried(&self.map, self.place(pad.at));
            if size < 1.0 || !sheetdesk::near(at, size, cx.wh()) {
                continue;
            }
            let (cut, scale) = sheetdesk::step_up(size);
            let tile = self.pad(i, pad, cut)?;
            thrown.push(Thrown {
                tile: tiles.len(),
                moments: vec![Moment { at, angle: pad.turn + turn(&self.map), scale: [scale; 2], shade: 1.0, over: false, shadow }],
                pull: None,
            });
            tiles.push(tile);
        }
        if !thrown.is_empty() {
            out.push(Op::Fling(Fling { tiles, thrown, edge: None, s: 1.0 }));
        }
        Ok(())
    }

    fn pad(&self, i: usize, pad: &Pad, size: f64) -> Result<Tile> {
        let key = (i, size as i64);
        let kept = || self.shelf.pads.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(t) = kept().get(&key) {
            return Ok(t.clone());
        }
        let (n, px) = pad.painted(size);
        let mid = n as f64 / 2.0 - 0.5;
        let rgba = self.on.cx.put(format_args!("pad-{}-{i}-{}", self.on.fx.index, key.1), px.into_iter().flatten().collect())?;
        let t = Tile { rgba, ring: None, size: [n as u32; 2], anchor: [mid; 2] };
        kept().insert(key, t.clone());
        Ok(t)
    }

    fn wall(&self, cup: &Cup, w: &Wall, out: &mut Vec<Op>) {
        let high = self.table[1];
        let c = self.place(cup.center);
        let rim = Rim::new(&self.map, [c[0] + w.offset[0] * high, c[1] + w.offset[1] * high], cup.radius.map(|r| r * high));
        let mut v = rim.values();
        v.extend(values(["wide", "alpha", "r", "g", "b"], [(w.width * high * zoom(&self.map)).max(0.5), w.alpha, w.color[0], w.color[1], w.color[2]]));
        let code = format!("{} let u = clamp((dist + wide) / (2.0 * wide), 0.0, 1.0);
                            let c = in_(p); return vec4<f32>(mix(c.xyz, vec3<f32>(r, g, b), u * u * (3.0 - 2.0 * u) * alpha), c.w);", Rim::CODE);
        recipe(vec![formula(None, &["in"], v, code)], out);
    }

    /// The picture under the table in the cup, through a punch.
    pub fn under(&self, out: &mut Vec<Op>) {
        let (Some((p, u)), Some((cup, rim))) = (self.hit, self.rim()) else { return };
        let shown = p.shown(u);
        if shown <= 0.0 {
            return;
        }
        let size = self.on.cx.wh();
        let q = carried(&self.map, self.place(cup.center));
        let s = self.scale.max(2.0 * zoom(&self.map) * cup.radius[0].min(cup.radius[1]) * self.table[1] / size[0].min(size[1])).min(1.0);
        let m = [s, 0.0, q[0] - s * (size[0] - 1.0) / 2.0, 0.0, s, q[1] - s * (size[1] - 1.0) / 2.0];
        let mut v = rim.values();
        v.push(("shown".into(), shown as f32));
        let code = format!("{} let c = in_(p); return vec4<f32>(mix(c.xyz, seen(p).xyz, clamp(0.5 - dist, 0.0, 1.0) * shown), c.w);", Rim::CODE);
        recipe(vec![self.held("cut", "cut"), Step::Warp { from: "cut".into(), to: "seen".into(), size: None, m, past: Past::MirrorOnce },
                    formula(None, &["in", "seen"], v, code)], out);
    }

    /// The line along the cup's rim.
    pub fn line(&self, out: &mut Vec<Op>) {
        let Some((Cup { line: Some(l), .. }, rim)) = self.rim() else { return };
        let width = l.width * self.on.cx.px;
        if width <= 0.0 || rim.far(self.on.cx.wh()) <= -(width + 1.0) {
            return;
        }
        let mut v = rim.values();
        v.extend(values(["wide", "alpha", "r", "g", "b"], [width, l.alpha, l.color[0], l.color[1], l.color[2]]));
        let code = format!("{} let a = clamp(0.5 - (abs(dist + wide / 2.0) - wide / 2.0), 0.0, 1.0) * alpha;
                            let c = in_(p); return vec4<f32>(mix(c.xyz, vec3<f32>(r, g, b), a), c.w);", Rim::CODE);
        recipe(vec![formula(None, &["in"], v, code)], out);
    }

    /// The doodles and the drops laid out on the table, clear of the figure as it lies on it on the span's first frame by `figure`.
    pub fn strewn(&self, figure: Option<Affine>) -> Result<Strewn> {
        const HIGH: f64 = 1080.0;
        let (v, fx, sheet) = (self.floats, self.on.fx, self.on.sheet);
        let r = HIGH / self.table[1];
        let [w, h] = [rint(self.table[0] * r).max(1.0) as usize, HIGH as usize];
        let (wide, high) = (w as f64, HIGH);
        let mut taken = vec![0.0f32; w * h];
        let mut centre = v.touches().first().map_or([0.5; 2], |k| v.lands(k));
        if let Some(m) = figure {
            let c = self.on.figure(fx.f0)?;
            if !c.px.iter().any(|v| *v >= 0.5) {
                bail!("fx {} (sheet): the figure is not in its frame on the span's first frame ({}), which lays the table out round it", fx.index, fx.f0);
            }
            let m = compose(&[[r, 0.0, 0.5 * r - 0.5], [0.0, r, 0.5 * r - 0.5]], &m);
            let on = c.carried(&m, [w, h]);
            if on.px.iter().any(|v| *v >= 0.5) {
                let [cx, cy] = middle(&on);
                centre = [(cx + 0.5) / wide, (cy + 0.5) / high];
            }
            taken = on.px;
        }
        let far = |on: &dyn Fn(f64, f64) -> bool| {
            let mut taken = taken.clone();
            for (i, t) in taken.iter_mut().enumerate() {
                if on((i % w) as f64, (i / w) as f64) {
                    *t = 1.0;
                }
            }
            tiles::distance(&taken, w)
        };
        let cup = |x: f64, y: f64| v.cup.as_ref().map(|c| {
            ((x + 0.5) / high - c.center[0] * wide / high).powi(2) / c.radius[0].powi(2) + ((y + 0.5) / high - c.center[1]).powi(2) / c.radius[1].powi(2)
        });
        let mut out = Strewn { doodles: Vec::new(), drops: Vec::new() };
        let lay = |dd: &Doodles, seed: i64, area: [f64; 4], centre: P2, far: &[f32]| {
            let away = |p: P2| {
                let x = (rint(p[0] * high - 0.5) as i64).clamp(0, w as i64 - 1) as usize;
                let y = (rint(p[1] * high - 0.5) as i64).clamp(0, h as i64 - 1) as usize;
                f64::from(far[y * w + x]) / high
            };
            sheetdesk::lie(dd, seed, 0.0, wide / high, area, &mut dd.clear.clone(), centre, &away)
        };
        if let Some(dd) = &v.doodles {
            let far = far(&|x, y| cup(x, y).is_some_and(|e| e <= 1.12));
            out.doodles = lay(dd, sheet.seed, dd.area, centre, &far);
        }
        if let Some(d) = &v.drops {
            let pads: Vec<([f64; 2], f64)> = v.pads().iter().map(|p| (([rint(p.at[0] * wide - 0.5), rint(p.at[1] * high - 0.5)]), (0.5 * p.size * high).ceil())).collect();
            let far = far(&|x, y| cup(x, y).is_some_and(|e| e >= 0.9) || pads.iter().any(|(c, r)| (x - c[0]).hypot(y - c[1]) <= *r));
            let first = v.touches().first();
            let at = first.map_or(centre, |k| v.lands(k));
            let k = d.reach;
            let area = if d.own_area { d.group.area } else { [at[0] - k * high / wide, at[1] - k, at[0] + k * high / wide, at[1] + k] };
            out.drops = lay(&d.group, sheet.seed * 31 + 7, area, at, &far);
            if d.group.jump.as_ref().is_some_and(|j| matches!(j.from, sheetdesk::From::Figure(_))) {
                // out from under the rim of the pad, never across what lies on it
                let aspect = self.table[0] / self.table[1];
                let start = first.map_or(0.0, |k| v.start(k, aspect));
                for o in &mut out.drops {
                    let to = [(o.at[0] - at[0]) * aspect, o.at[1] - at[1]];
                    let k = (start / to[0].hypot(to[1]).max(1e-12)).min(1.0);
                    o.from = [at[0] + to[0] * k / aspect, at[1] + to[1] * k];
                }
            }
        }
        Ok(out)
    }

    pub fn drops(&self, on: &Strewn, out: &mut Vec<Op>) -> Result<()> {
        let Some(d) = &self.floats.drops else { return Ok(()) };
        self.on.group(&d.group, &on.drops, &self.shelf.hops[1], Some(self.table), self.t(), &self.map, out)
    }

    pub fn doodles(&self, on: &Strewn, out: &mut Vec<Op>) -> Result<()> {
        let Some(d) = &self.floats.doodles else { return Ok(()) };
        self.on.group(d, &on.doodles, &self.shelf.hops[0], Some(self.table), self.t(), &self.map, out)
    }
}

/// The middle of a coverage by its weight.
fn middle(s: &Shape) -> P2 {
    let (mut m, mut mx, mut my) = (0.0, 0.0, 0.0);
    for (y, r) in s.px.chunks_exact(s.w).enumerate() {
        for (x, v) in r.iter().enumerate() {
            let v = f64::from(*v);
            m += v;
            mx += v * x as f64;
            my += v * y as f64;
        }
    }
    [mx / m, my / m]
}

/// A picture seen larger than it is, by a cubic through its pixels, mirrored past its edge.
const CUBIC: &str = "let at = vec2<f32>(ka * f32(p.x) + kb * f32(p.y) + kc, kd * f32(p.x) + ke * f32(p.y) + kf);
    let i = floor(at); let f = at - i; let g = 1.0 - f;
    let a = -0.75;
    var k: array<vec2<f32>, 4>;
    k[0] = ((a * (f + 1.0) - 5.0 * a) * (f + 1.0) + 8.0 * a) * (f + 1.0) - 4.0 * a;
    k[1] = ((a + 2.0) * f - (a + 3.0)) * f * f + 1.0;
    k[2] = ((a + 2.0) * g - (a + 3.0)) * g * g + 1.0;
    k[3] = 1.0 - k[0] - k[1] - k[2];
    let last = vec2<i32>(i32(w) - 1, i32(h) - 1);
    var sum = vec3<f32>(0.0);
    for (var v = 0; v < 4; v++) { for (var u = 0; u < 4; u++) {
        var q = abs(vec2<i32>(i) + vec2<i32>(u - 1, v - 1)) % max(2 * last, vec2<i32>(1));
        q = min(q, 2 * last - q);
        sum += cut(q).xyz * k[u].x * k[v].y;
    } }
    return vec4<f32>(sum, 1.0);";

// ------------------------------------------------------------------------------------------------ a pad's paper
/// Even noise on a lattice, one number a point.
fn hashed(x: i64, y: i64, seed: i64) -> f32 {
    let salt = (seed.wrapping_mul(0x9E37_79B1).wrapping_add(0x632B_E5AB)) as u32;
    let mut h = (x as u32).wrapping_mul(0x8DA6_B343) ^ (y as u32).wrapping_mul(0xD816_3841) ^ salt;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

/// Smooth noise through that lattice.
fn noise(x: f32, y: f32, seed: i64) -> f32 {
    let taps = |f: f32| {
        const A: f32 = -0.75;
        let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let a = ((A * (f + 1.0) - 5.0 * A) * (f + 1.0) + 8.0 * A) * (f + 1.0) - 4.0 * A;
        let (b, c) = (near(f), near(1.0 - f));
        [a, b, c, 1.0 - a - b - c]
    };
    let (i, j) = (x.floor(), y.floor());
    let (kx, ky) = (taps(x - i), taps(y - j));
    (0..4).map(|v| ky[v] * (0..4).map(|u| kx[u] * hashed(i as i64 + u as i64 - 1, j as i64 + v as i64 - 1, seed)).sum::<f32>()).sum()
}

impl Pad {
    /// Its outline round (0, 0): a disc a little irregular with a wedge cut in.
    fn outline(&self) -> Vec<P2> {
        let mut rng = Rng::new([self.seed, 41]);
        let half = self.notch.max(1.0).to_radians() / 2.0;
        let ph = rng.uniforms(0.0, 2.0 * PI, 3);
        let rim = linspace(half, 2.0 * PI - half, 180).into_iter().map(|a| {
            let r = 1.0 + 0.018 * (3.0 * a + ph[0]).sin() + 0.012 * (5.0 * a + ph[1]).sin() + 0.008 * (9.0 * a + ph[2]).sin();
            [r * a.cos(), -r * a.sin()]
        });
        std::iter::once([0.07, 0.0]).chain(rim).collect()
    }

    /// Cut from mottled paper `size` px across: the tile's side and its pixels, premultiplied.
    fn painted(&self, size: f64) -> (usize, Vec<[f32; 4]>) {
        const LAMP: [f32; 2] = [-0.6, -0.8];
        let k = if size < 300.0 { 3 } else if size < 700.0 { 2 } else { 1 };
        let n = size.ceil() as usize + 4;
        let big = n * k;
        let rad = size / 2.0 * k as f64;
        let c = big as f64 / 2.0;
        let at = |p: &[P2]| -> Vec<[i32; 2]> { p.iter().map(|p| p.map(|v| rint((v * rad + c) * 16.0) as i32)).collect() };
        let outline = at(&self.outline());
        let plane = || Plane::new(big, big);
        let mut cover = plane();
        cover.fill(&outline);
        let mut edge = plane();
        let mut round = outline;
        round.push(round[0]);
        edge.line(&round, (rint(1.4 * k as f64) as i64).max(1));

        let mut rng = Rng::new([self.seed, 43]);
        let g = big.clamp(8, 256);
        let clouds: Vec<[f32; 1]> = (0..g * g).into_par_iter().map(|i| {
            let on = |i: usize| ((i as f32 + 0.5) * (big as f32 / g as f32) - c as f32) / rad as f32;
            let (u, v) = (on(i % g), on(i / g));
            let mottle: f32 = [(2.5, 0.55), (6.0, 0.3), (15.0, 0.15)].into_iter().filter(|(f, _)| rad / f64::from(*f) >= 2.0)
                .map(|(f, w): (f32, f32)| w * (noise(u * f, v * f, self.seed * 7 + f as i64) - 0.5)).sum();
            let lamp = (-(u * LAMP[0] + v * LAMP[1]) * 0.5).clamp(-1.0, 1.0);
            [(0.34 + 0.9 * mottle + 0.12 * lamp).clamp(0.0, 1.0)]
        }).collect();
        let shade = cubic(&clouds, [g, g], [big, big]);
        let tooth = skydraw::blurred(&rng.standard_normals_f32(big * big), big, 0.6 * k as f64);
        let mut veins = plane();
        if self.veins {
            let from = self.notch.to_radians() / 2.0 + 0.3;
            let thick = (rint(0.007 * rad) as i64).max(1);
            for a in linspace(from, 2.0 * PI - from, 8) {
                let a = a + rng.uniform(-0.12, 0.12);
                let bend = rng.uniform(-0.3, 0.3);
                let way: Vec<P2> = linspace(0.1, 0.86, 32).into_iter().map(|s| [s * (a + bend * s * s).cos(), -s * (a + bend * s * s).sin()]).collect();
                veins.line(&at(&way), thick);
            }
        }
        let (color, light) = (f32s(self.color), f32s(self.light));
        let whole: Vec<[f32; 4]> = (0..big * big).into_par_iter().map(|i| {
            let share = |p: &Plane| f32::from(p.data[i]) / 255.0;
            let on = share(&cover);
            if on == 0.0 {
                return [0.0; 4];
            }
            let dark = (shade[i][0] + 0.05 * tooth[i]) * 0.55;
            let away = |i: usize| (i as f32 - c as f32) / rad as f32;
            let vein = share(&veins) * 0.32 * (1.15 - away(i % big).hypot(away(i / big))).clamp(0.0, 1.0);
            let rim = share(&edge) * 0.55;
            let [r, g, b] = std::array::from_fn(|j| {
                let mut v = color[j] + (light[j] - color[j]) * dark;
                v += (light[j] + (1.0 - light[j]) * 0.3 - v) * vein;
                v += (light[j] + (1.0 - light[j]) * 0.6 - v) * rim;
                v * on
            });
            [r, g, b, on]
        }).collect();
        if k == 1 {
            return (n, whole);
        }
        let share = 1.0 / (k * k) as f32;
        let small = (0..n * n).into_par_iter().map(|i| {
            let mut sum = [0.0f32; 4];
            for y in 0..k {
                let at = ((i / n) * k + y) * big + (i % n) * k;
                whole[at..at + k].iter().for_each(|p| (0..4).for_each(|j| sum[j] += p[j]));
            }
            sum.map(|v| v * share)
        }).collect();
        (n, small)
    }
}

/// The point `at` of table `fx` on `frame`: where it is seen, how much larger, and turned by how much.
pub fn point(cx: &FrameFx, fx: &Fx, sheet: &Sheet, at: P2, frame: i64) -> Result<(P2, f64, f64)> {
    let (map, table) = super::tabledraw::seen(cx, fx, sheet, frame)?.ok_or_else(|| anyhow!("{}: not a table", fx.what()))?;
    let p = carried(&map, [at[0] * table[0] - 0.5, at[1] * table[1] - 0.5]);
    Ok((p, zoom(&map) * table[1] / cx.wh()[1], turn(&map)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(v: Value) -> Floats {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn a_table_is_gone_from_the_punch_into_its_cup_to_the_one_out_of_it() {
        let v = floats(json!({"punch": [{"t": 1.0, "dur": 0.3, "out": false, "fade": 0.3}, {"t": 2.0, "dur": 0.4, "out": true, "fade": 0.3}]}));
        assert_eq!([0.5, 0.9, 1.0, 1.9, 2.0, 2.5].map(|t| v.gone(t)), [false, false, true, true, false, false]);
        assert_eq!([0.6, 0.8, 1.1, 2.2, 2.5].map(|t| v.punch(t).is_some()), [false, true, false, true, false]);
        // one that begins inside the cup
        let v = floats(json!({"punch": [{"t": 1.0, "dur": 0.3, "out": true, "fade": 0.3}]}));
        assert!(v.gone(0.2) && !v.gone(1.0));
    }

    #[test]
    fn rings_run_out_from_under_the_rim_of_the_pad_that_is_touched() {
        let pad = json!({"at": [0.5, 0.5], "size": 0.2, "turn": 0.0, "notch": 30.0, "color": [0, 0, 0], "light": [1, 1, 1], "veins": true, "seed": 1});
        let rings = json!({"colors": [[0, 0, 0], [1, 1, 1]], "size": 0.01, "speed": 0.1, "count": 2, "gap": 0.5, "life": 2.0, "band": 3.0,
                           "opacity": 0.5, "motif": "tie"});
        let touch = |at: Value| json!([{"t": 1.0, "at": at, "dip": 0.1, "settle": 1.0}]);
        let on = floats(json!({"pads": [pad], "rings": rings, "touch": touch(json!([0.51, 0.5]))}));
        let beside = floats(json!({"pads": [pad], "rings": rings, "touch": touch(json!([0.8, 0.5]))}));
        let r = |v: &Floats, t: f64| v.fronts(t, 1.0).iter().map(|f| (f.r * 1000.0).round()).collect::<Vec<_>>();
        assert_eq!((r(&on, 1.0), r(&on, 1.2), r(&on, 1.7)), (vec![], vec![120.0], vec![170.0, 120.0]));
        assert_eq!(r(&beside, 1.2), vec![20.0]);
        assert!(on.dip(0, 1.1, &[], 1.0) > 0.05 && beside.dip(0, 1.1, &[], 1.0) == 0.0);
    }
}
