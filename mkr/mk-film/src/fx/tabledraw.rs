//! A table under the figure's sticker: a clip through a view and a grade, and what pins the sticker to the clip, its contact
//! shadows under it and the pieces of the clip in front of it.

use std::sync::OnceLock;

use anyhow::{Result, anyhow, bail};
use mk_base::np::rint;
use mk_base::pyjson::g;
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mkr_post::fx::columns::Hold;
use mkr_post::fx::recipe::{File, Name, Recipe, Step};
use mkr_post::fx::{Op, sky as post};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::cup::{self, Cup, Floats, Shelf, Strewn};
use super::grade::{Grade, View, view_map};
use super::parts::{Affine, Rgb, carried, compose, keyed, move_at, move_matrix, placement, Move};
use super::run::{Clip, Film, once};
use super::sheetdesk::Draw;
use super::sheet::{Kept, Sheet, World};
use super::sky::Smear;
use super::skydraw::{self, Order, Shown};
use super::{Body, FrameFx, Fx};

/// A fine grain over the graded clip, so that a smooth one never bands.
const GRAIN: f64 = 0.6 / 255.0;

#[derive(Debug, Deserialize)]
struct Table {
    clip: String,
    #[serde(rename = "in")]
    start: f64,
    rate: f64,
    #[serde(rename = "loop")]
    looped: bool,
    grade: Grade,
    view: Option<Vec<View>>,
    smear: Option<Smear>,
    pin: Option<Pin>,
    lift: Option<Vec<[f64; 2]>>,
    #[serde(flatten)]
    floats: Floats,
}

/// The sticker carried along a track of the clip: rows of video second, x, y, scale, turn.
#[derive(Debug, Deserialize)]
struct Pin {
    track: Vec<[f64; 5]>,
    shadow: Vec<Contact>,
    front: Vec<Front>,
}

#[derive(Debug, Deserialize)]
struct Contact {
    at: [f64; 2],
    /// Table heights across and down.
    size: [f64; 2],
    turn: f64,
    alpha: Vec<[f64; 2]>,
    color: Rgb,
    soft: f64,
    on: Option<Vec<[f64; 2]>>,
}

#[derive(Debug, Deserialize)]
struct Front {
    outline: Vec<[f64; 2]>,
    key: Option<Key>,
    soft: f64,
}

#[derive(Debug, Deserialize)]
struct Key {
    luma: [f64; 2],
    soft: f64,
}

/// What a table keeps for a film.
pub struct Ground {
    table: Table,
    layer: OnceLock<(Clip, Option<post::Ramps>)>,
    order: OnceLock<Order>,
    grain: OnceLock<String>,
    coffee: OnceLock<Option<post::Ramps>>,
    shelf: Shelf,
    strewn: OnceLock<Strewn>,
}

/// What is kept of the table a sheet is; None: it is none.
pub fn kept(fx: &Fx, hits: Option<&Map<String, Value>>) -> Result<Option<Ground>> {
    if fx.map.get("clip").is_none_or(Value::is_null) {
        return Ok(None);
    }
    let table: Table = serde_json::from_value(cup::filled(&fx.map)).map_err(|e| anyhow!("{}: {e}", fx.what()))?;
    let shelf = Shelf::new(&table.floats, fx, hits)?;
    Ok(Some(Ground { table, layer: OnceLock::new(), order: OnceLock::new(), grain: OnceLock::new(), coffee: OnceLock::new(), shelf, strewn: OnceLock::new() }))
}

fn ground_of<'c>(cx: &'c FrameFx, fx: &Fx) -> Option<&'c Ground> {
    match cx.film(fx) {
        Film::Any(k) => k.downcast_ref::<Kept>()?.table.as_ref(),
        _ => None,
    }
}

/// The map that puts `q` at `p`, zoomed `z` and turned `a` radians counter-clockwise about it.
pub fn similarity(p: [f64; 2], z: f64, a: f64, q: [f64; 2]) -> Affine {
    let (s, c) = a.sin_cos();
    let (s, c) = (s * z, c * z);
    [[c, s, p[0] - (c * q[0] + s * q[1])], [-s, c, p[1] - (-s * q[0] + c * q[1])]]
}

/// The clip of table `fx` alone on `frame`, without what smears into it; None: mkr-post does not draw it.
pub fn segment(cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Option<post::Segment>> {
    let (Body::Sheet(sheet), Some(ground)) = (&*fx.body, ground_of(cx, fx)) else { return Ok(None) };
    let (_, ramps) = ground.layer(cx, fx)?;
    ground.shown(cx, fx, sheet, frame, ramps.as_ref()).map(Some)
}

/// Table px to frame px on `frame`, and the table's size in px; None: `fx` is no table.
pub fn seen(cx: &FrameFx, fx: &Fx, sheet: &Sheet, frame: i64) -> Result<Option<(Affine, [f64; 2])>> {
    let Some(ground) = ground_of(cx, fx) else { return Ok(None) };
    let (clip, _) = ground.layer(cx, fx)?;
    Ok(Some((ground.view(cx, sheet, cx.t(frame), clip), clip.size().map(f64::from))))
}

impl Ground {
    /// Whether the table was left through its cup, or not yet come out of, at `t`.
    pub fn gone(&self, t: f64) -> bool {
        self.table.floats.gone(t)
    }

    /// The clip on `frame` through `ramps`, without what smears into it.
    fn shown(&self, cx: &FrameFx, fx: &Fx, sheet: &Sheet, frame: i64, ramps: Option<&post::Ramps>) -> Result<post::Segment> {
        let (v, t) = (&self.table, cx.t(frame));
        let (clip, _) = self.layer(cx, fx)?;
        let shown = Shown {
            clip,
            index: clip.index(t - fx.from, v.start, v.rate, v.looped)?,
            view: v.view.as_deref(),
            grade: v.grade.own.as_ref(),
            soften: v.grade.soften * f64::from(clip.size()[1]),
            ramps,
            nearest: false,
            opencv: v.floats.cup.is_some() || v.floats.strewn(),
        };
        Ok(skydraw::alone(shown.through(cx, &self.view(cx, sheet, t, clip))))
    }

    /// Lays the fine grain over the picture.
    fn grained(&self, cx: &FrameFx, fx: &Fx, out: &mut Vec<Op>) -> Result<()> {
        let grain = once(&self.grain, || {
            let n = cx.size[0] as usize * cx.size[1] as usize;
            let v = Rng::new([fx.index as i64, 59]).standard_normals(n);
            cx.put(format_args!("grain-{}", fx.index), v.into_iter().flat_map(|v| [v as f32 * GRAIN as f32, 0.0, 0.0, 0.0]).collect())
        })?;
        out.push(Op::Recipe(Recipe {
            of: None,
            files: vec![File::Floats(grain.clone(), cx.size)],
            steps: vec![Step::Read { file: 0, to: "grain".into() },
                        formula(None, vec!["in".into(), "grain".into()], Vec::new(),
                                "return vec4<f32>(clamp(in_(p).xyz + grain(p).x, vec3<f32>(0.0), vec3<f32>(1.0)), in_(p).w);".into())],
        }));
        Ok(())
    }

    fn layer(&self, cx: &FrameFx, fx: &Fx) -> Result<&(Clip, Option<post::Ramps>)> {
        let v = &self.table;
        once(&self.layer, || {
            let clip = cx.reads.clip(&v.clip).map_err(|e| anyhow!("fx {} (sheet): {e}", fx.index))?;
            if let Some(pin) = &v.pin {
                let mut span = [f64::MAX, f64::MIN];
                for f in fx.f0..fx.f1 {
                    let s = self.second(fx, &clip, cx.t(f))?;
                    span = [span[0].min(s), span[1].max(s)];
                }
                let (Some(a), Some(b)) = (pin.track.first(), pin.track.last()) else { bail!("{}: pin track: no rows", fx.what()) };
                const EPS: f64 = 1e-6;
                if a[0] > span[0] + EPS || b[0] < span[1] - EPS {
                    bail!("fx {} (sheet): pin track: its rows run over video seconds {} .. {}, and the span shows the clip's frames from \
                           {:.4} to {:.4} s: track every frame it shows", fx.index, g(a[0]), g(b[0]), span[0], span[1]);
                }
            }
            let ramps = match v.grade.own {
                Some(_) => None,
                None => Some(skydraw::ramps(cx, &v.grade, v.grade.stretch, v.grade.at.unwrap_or(v.start), v.grade.lean, v.looped, &clip,
                                            &format!("table-{}", fx.index))?),
            };
            Ok((clip, ramps))
        })
    }

    /// The video second of the clip's frame shown at `t`.
    fn second(&self, fx: &Fx, clip: &Clip, t: f64) -> Result<f64> {
        let v = &self.table;
        Ok(f64::from(clip.index(t - fx.from, v.start, v.rate, v.looped)?) / clip.source.fps)
    }

    /// Table px to frame px at `t`.
    fn view(&self, cx: &FrameFx, sheet: &Sheet, t: f64, clip: &Clip) -> Affine {
        self.punched(cx, sheet, t, clip).0
    }

    /// The same, with how large the picture in the cup is shown by a punch's way through it. A punch leaves the table where it
    /// lies: its drift fades.
    fn punched(&self, cx: &FrameFx, sheet: &Sheet, t: f64, clip: &Clip) -> (Affine, f64) {
        let (size, table) = (cx.wh(), clip.size().map(f64::from));
        let rest = |t: f64| view_map(self.table.view.as_deref(), t, size, table, 0.5 / cx.fps);
        match self.table.floats.punch(t) {
            None => (compose(&sheet.desk(cx, t), &rest(t)), 1.0),
            Some((p, u)) => {
                let (m, scale) = self.table.floats.through(p, u, &rest, size, table);
                (compose(&sheet.adrift(cx, t, if p.out { u } else { 1.0 - u }), &m), scale)
            }
        }
    }

    /// How what lies on the table on the span's first frame has gone with the clip by `frame`.
    fn seat(&self, cx: &FrameFx, fx: &Fx, frame: i64, clip: &Clip) -> Result<Affine> {
        let Some(pin) = &self.table.pin else { return Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) };
        let [w, h] = clip.size().map(f64::from);
        let at = |s: f64| {
            let r = &pin.track;
            let i = r.partition_point(|r| r[0] <= s);
            let row = match (i.checked_sub(1).map(|j| &r[j]), r.get(i)) {
                (Some(a), Some(b)) => std::array::from_fn(|k| a[k] + (b[k] - a[k]) * ((s - a[0]) / (b[0] - a[0]))),
                (Some(a), None) | (None, Some(a)) => *a,
                (None, None) => [0.0, 0.0, 0.0, 1.0, 0.0],
            };
            let [_, x, y, k, turn] = row;
            ([x * w - 0.5, y * h - 0.5], k, turn)
        };
        let (p0, k0, a0) = at(self.second(fx, clip, cx.t(fx.f0))?);
        let (p1, k1, a1) = at(self.second(fx, clip, cx.t(frame))?);
        Ok(similarity(p1, k1 / k0, (a1 - a0).to_radians(), p0))
    }
}

/// Where the figure of table `fx` is seen on `frame`, its own px to the frame's, and how far it is lifted.
pub fn figure(cx: &FrameFx, fx: &Fx, sheet: &Sheet, frame: i64) -> Result<(Affine, f64)> {
    let ground = ground_of(cx, fx).ok_or_else(|| anyhow!("{}: not a table", fx.what()))?;
    let (clip, _) = ground.layer(cx, fx)?;
    let t = cx.t(frame);
    let mut m = lies(cx, fx, sheet, ground, frame)?;
    if let Some(dip) = ground.table.floats.dipped(t, clip.size().map(f64::from)) {
        m = compose(&dip, &m);
    }
    let lift = ground.table.lift.as_ref().map_or(0.0, |k| keyed(k, t));
    Ok((compose(&ground.view(cx, sheet, t, clip), &m), lift))
}

/// Where the figure lies on the table on `frame`: its own px to the table's.
fn lies(cx: &FrameFx, fx: &Fx, sheet: &Sheet, ground: &Ground, frame: i64) -> Result<Affine> {
    let (clip, _) = ground.layer(cx, fx)?;
    let [w, h] = clip.size().map(f64::from);
    let place = |[x, y]: [f64; 2]| [x * w - 0.5, y * h - 0.5];
    let t = cx.t(frame);
    let stand = &sheet.figure.stand;
    let (mut m, to) = match (&sheet.track, stand.at, stand.height) {
        (Some(World { at, metre, .. }), ..) => {
            let (p, px) = cx.point(fx, usize::from(sheet.inside.is_some()), frame)?;
            if px <= 0.0 {
                bail!("fx {} (sheet): track: its point has no size on frame {frame}: it lies behind the plate's camera or at it", fx.index);
            }
            (similarity(place(*at), metre * h / (px * cx.wh()[1]), 0.0, p), place(*at))
        }
        (None, Some(at), Some(tall)) => (placement(cx.pivot(fx, stand)?, place(at), tall * h / cx.tall(fx)?), place(at)),
        _ => bail!("fx {} (sheet): a table's figure lies where `at` and `height` (table fractions and heights) or a `track` put it", fx.index),
    };
    let mv = move_at(&stand.keys, t, 0.5 / cx.fps);
    if mv != Move::REST {
        m = compose(&move_matrix(mv, to, h), &m);
    }
    Ok(compose(&ground.seat(cx, fx, frame, clip)?, &m))
}

/// The table on `frame`, `sticker` laying the figure on it; false: mkr-post does not draw it.
pub fn draw(cx: &FrameFx, fx: &Fx, sheet: &Sheet, frame: i64, out: &mut Vec<Op>, sticker: impl FnOnce(&mut Vec<Op>) -> Result<()>) -> Result<bool> {
    let Some(ground) = ground_of(cx, fx) else { return Ok(false) };
    let (clip, _) = ground.layer(cx, fx)?;
    let t = cx.t(frame);
    let v = &ground.table;
    let table = clip.size().map(f64::from);
    let (map, scale) = ground.punched(cx, sheet, t, clip);
    let on = cup::Afloat { on: Draw { cx, fx, sheet }, floats: &v.floats, shelf: &ground.shelf, frame, table, map, hit: v.floats.punch(t), scale };
    on.keep(out);
    let sky = |own, smear| Op::Sky(post::Sky { picture: post::Picture { id: fx.index as u32, frame, segment: own, smear, melts: Vec::new(), size: cx.size }, s: 1.0 });
    let (mut own, mut smear) = (None, None);
    // under a cup that covers the frame there is nothing of the clip to see
    match v.smear.as_ref().filter(|s| !on.covers() && skydraw::share(s, t, fx.from).is_some()) {
        Some(s) => {
            smear = skydraw::smear(cx, fx, s, (0, fx.from), frame, &ground.order, None, &|g| segment(cx, fx, g))?;
            if smear.is_none() {
                return Ok(false);
            }
        }
        None if on.covers() => {}
        None => own = segment(cx, fx, frame)?,
    }
    if own.is_some() || smear.is_some() {
        out.push(sky(own, smear));
        ground.grained(cx, fx, out)?;
    }
    on.coffee(|out| {
        let ramps = once(&ground.coffee, || match &v.floats.cup {
            Some(Cup { map: Some(m), lumas, .. }) => {
                let tag = format!("coffee-{}", fx.index);
                skydraw::coffee(cx, &v.grade, (m, lumas.as_deref()), v.grade.at.unwrap_or(v.start), v.looped, clip, &tag).map(Some)
            }
            _ => Ok(None),
        })?;
        out.push(sky(Some(ground.shown(cx, fx, sheet, frame, ramps.as_ref())?), None));
        ground.grained(cx, fx, out)
    }, out)?;
    let strewn = if v.floats.strewn() {
        let lies = || if fx.objects.is_empty() { Ok(None) } else { lies(cx, fx, sheet, ground, fx.f0).map(Some) };
        Some(once(&ground.strewn, || on.strewn(lies()?))?)
    } else {
        None
    };
    if let Some(s) = strewn {
        on.drops(s, out)?;
    }
    laid(cx, fx, sheet, ground, frame, out, sticker)?;
    on.under(out);
    on.line(out);
    if let Some(s) = strewn {
        on.doodles(s, out)?;
    }
    Ok(true)
}

/// The figure's sticker laid on the table, with what of the clip it lies under and what shades it.
fn laid(cx: &FrameFx, fx: &Fx, sheet: &Sheet, ground: &Ground, frame: i64, out: &mut Vec<Op>, sticker: impl FnOnce(&mut Vec<Op>) -> Result<()>) -> Result<()> {
    let (v, t) = (&ground.table, cx.t(frame));
    let (clip, _) = ground.layer(cx, fx)?;
    let pin = v.pin.as_ref().filter(|_| !fx.objects.is_empty());
    let Some(pin) = pin else { return sticker(out) };
    let m = compose(&ground.view(cx, sheet, t, clip), &ground.seat(cx, fx, frame, clip)?);
    let on = Pinned { cx, m, clip: clip.size().map(f64::from) };
    let key = format!("table{}", fx.index);
    if !pin.front.is_empty() {
        out.push(Op::Hold(Hold { key: key.clone(), frame }));
    }
    on.over(pin.shadow.iter().filter_map(|s| on.contact(s, t)).flatten().collect(), None, out);
    sticker(out)?;
    let held = Step::Kept { key, frame, to: "held".into() };
    on.over(pin.front.iter().filter_map(|f| on.front(f)).flatten().collect(), Some(held), out);
    Ok(())
}

fn formula(area: Option<[u32; 4]>, reads: Vec<Name>, values: Vec<(Name, f32)>, code: String) -> Step {
    Step::Formula { to: "out".into(), size: None, area, reads, values, code: code.into() }
}

fn values<const N: usize>(names: [&'static str; N], v: [f64; N]) -> Vec<(Name, f32)> {
    names.into_iter().zip(v).map(|(n, v)| (n.into(), v as f32)).collect()
}

/// What goes with the clip, as it is seen on a frame: clip px to frame px.
struct Pinned<'a, 'c> {
    cx: &'a FrameFx<'c>,
    m: Affine,
    clip: [f64; 2],
}

impl Pinned<'_, '_> {
    /// The frame's picture changed by `steps`, where there are any.
    fn over(&self, steps: Vec<Step>, first: Option<Step>, out: &mut Vec<Op>) {
        if !steps.is_empty() {
            let start = first.into_iter().chain([Step::Copy { from: "in".into(), to: "out".into() }]);
            out.push(Op::Recipe(Recipe { files: Vec::new(), steps: start.chain(steps).collect(), of: None }));
        }
    }

    fn seen(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        carried(&self.m, [x * self.clip[0] - 0.5, y * self.clip[1] - 0.5])
    }

    /// The box `pad` px round `points` in the frame.
    fn around(&self, points: &[[f64; 2]], pad: f64) -> Option<[u32; 4]> {
        let lo: [f64; 2] = std::array::from_fn(|k| (points.iter().fold(f64::MAX, |v, p| v.min(p[k])) - pad).floor().max(0.0));
        let hi: [f64; 2] = std::array::from_fn(|k| ((points.iter().fold(f64::MIN, |v, p| v.max(p[k])) + pad).ceil() + 1.0).min(self.cx.wh()[k]));
        (hi[0] > lo[0] && hi[1] > lo[1]).then_some([lo[0] as u32, lo[1] as u32, hi[0] as u32, hi[1] as u32])
    }

    /// How much of each pixel of box `b` the polygon through `points` covers, its edge blurred by `sigma`, as a plane `mask`.
    fn filled(&self, points: &[[f64; 2]], b: [u32; 4], sigma: f64) -> Step {
        let size = [b[2] - b[0], b[3] - b[1]];
        let mut on = Plane::new(size[0] as usize, size[1] as usize);
        let at: Vec<[i32; 2]> = points.iter().map(|p| std::array::from_fn(|k| rint((p[k] - f64::from(b[k])) * 16.0) as i32)).collect();
        on.fill(&at);
        let mut v: Vec<f32> = on.data.iter().map(|v| f32::from(*v) / 255.0).collect();
        if sigma > 0.3 {
            v = skydraw::blurred(&v, size[0] as usize, sigma);
        }
        Step::Put { to: "mask".into(), size, data: v.into_iter().map(|v| [v, 0.0, 0.0, 0.0]).collect() }
    }

    /// A shadow where the sticker touches the clip.
    fn contact(&self, s: &Contact, t: f64) -> Option<Vec<Step>> {
        let a = keyed(&s.alpha, t);
        if a <= 0.0 {
            return None;
        }
        let z = self.m[0][0].hypot(self.m[1][0]);
        let turn = self.m[0][1].atan2(self.m[0][0]);
        let c = self.seen(s.at);
        let [ra, rb] = s.size.map(|v| 0.5 * v * self.clip[1] * z);
        let b = self.around(&[c], ra.max(rb) + 2.0)?;
        let (sin, cos) = (s.turn.to_radians() + turn).sin_cos();
        let mut steps = Vec::with_capacity(2);
        let (mut reads, mut cut) = (Vec::new(), "1.0");
        if let Some(on) = &s.on {
            let points: Vec<[f64; 2]> = on.iter().map(|p| self.seen(*p)).collect();
            steps.push(self.filled(&points, b, 0.0));
            reads.push(Name::from("mask"));
            cut = "mask(p - vec2<i32>(i32(bx), i32(by))).x";
        }
        let [r, g, blue] = s.color;
        steps.push(formula(Some(b), reads,
            values(["mx", "my", "co", "si", "ra", "rb", "soft", "al", "r", "g", "bl", "bx", "by"],
                   [c[0], c[1], cos, sin, ra, rb, s.soft, a, r, g, blue, f64::from(b[0]), f64::from(b[1])]),
            format!("let d = vec2<f32>(p) - vec2<f32>(mx, my);
                      let k = clamp((1.0 - length(vec2<f32>((d.x * co - d.y * si) / ra, (d.x * si + d.y * co) / rb))) / soft, 0.0, 1.0);
                      let m = k * k * (3.0 - 2.0 * k) * al * {cut};
                      return vec4<f32>(old.xyz + (vec3<f32>(r, g, bl) - old.xyz) * m, old.w);")));
        Some(steps)
    }

    /// A piece of the clip before the sticker.
    fn front(&self, f: &Front) -> Option<Vec<Step>> {
        let points: Vec<[f64; 2]> = f.outline.iter().map(|p| self.seen(*p)).collect();
        let sigma = 0.5 * f.soft * self.cx.px;
        let b = self.around(&points, 3.0 * sigma + 2.0)?;
        let mut v = values(["bx", "by"], [b[0], b[1]].map(f64::from));
        let mut keyed = "";
        if let Some(k) = &f.key {
            v.extend(values(["lo", "hi", "soft"], [k.luma[0], k.luma[1], k.soft.max(1e-4)]));
            keyed = "let l = dot(g, vec3<f32>(0.299, 0.587, 0.114));
                     m = m * clamp((l - lo) / soft + 1.0, 0.0, 1.0) * clamp((hi - l) / soft + 1.0, 0.0, 1.0);";
        }
        Some(vec![self.filled(&points, b, sigma),
                  formula(Some(b), vec!["held".into(), "mask".into()], v,
                          format!("let g = held(p).xyz; var m = mask(p - vec2<i32>(i32(bx), i32(by))).x; {keyed}
                                    return vec4<f32>(old.xyz + (g - old.xyz) * m, old.w);"))])
    }
}
