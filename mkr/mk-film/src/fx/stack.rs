//! The figure in front of a stack of flat copies of it, each a step further: a banded echo, the poses before, a tunnel that
//! recedes, clones that peel off to places of their own.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mk_base::{np, tween};
use mkr_post::fx::mandala::{self as post_mandala, Mandala, Sticker};
use mkr_post::fx::{Op, stack as post};

use super::chk::{self, Any, Chk, Ge, In, Map, num, whole};
use super::{FrameFx, Fx, Plan, Spec, At, Clock, Point, frame_of, f32s};
use super::collage::{back, cutout, feet, printed, scale_of};
use super::eyes;
use super::masked::{edge, shadow};
use crate::cut::portal::Face;
use super::parts::{self, Affine, Center, MOVE_EASES, MoveEase, Rgb, pick};
use super::run::{Film, Setup, round};
use super::tiles::{self, Sprite, Tile};

#[derive(Debug, Clone, Deserialize)]
pub struct Stack {
    pub count: i64,
    /// Short sides a copy.
    pub step: [f64; 2],
    pub scale: f64,
    pub center: Center,
    pub bands: Vec<Option<Band>>,
    pub delay: Delay,
    pub mirror: bool,
    pub looks: Option<Vec<String>>,
    pub recede: Option<Recede>,
    pub peel: Option<Peel>,
    pub squash: Option<Squash>,
    #[serde(default)]
    pub hang_frames: Vec<[i64; 2]>,
    #[serde(default)]
    pub since_frame: Option<i64>,
    #[serde(flatten)]
    pub figure: parts::Figure,
}

impl Spec for Stack {
    const KEYS: &'static [&'static str] = &["at", "back", "bands", "center", "count", "delay", "edge", "every",
        "fill", "hang", "height", "inks", "keys", "lane", "looks", "min_db", "mirror", "objects", "offset", "peel",
        "pivot", "recede", "scale", "shadow", "shot", "since", "squash", "step", "times"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "shot": null, "at": null, "height": null,
              "count": 5, "step": [-0.02, -0.006], "scale": 1.0, "center": [0.5, 0.5], "bands": ["text", "base"],
              "delay": 0, "mirror": false, "looks": null, "recede": null, "peel": null, "squash": null, "hang": [],
              "since": null})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::figure(c)?;
        c.int("count", In(1.0, 32.0))?;
        c.pair("step")?;
        c.num("scale", In(0.25, 2.0))?;
        c.center("center")?;
        bands(c)?;
        let v = c.get("delay").clone();
        let what = c.at("delay");
        let delay = match v.as_array() {
            Some(a) if a.is_empty() => return Err(c.fail("delay = []: frames between copies, or a list of each copy's own")),
            Some(a) => json!(a.iter().map(|d| whole(d, &what, Ge(0.0))).collect::<Result<Vec<_>>>()?),
            None => whole(&v, &what, Ge(0.0))?.into(),
        };
        c.set("delay", delay);
        hang(c)?;
        c.num_opt("since", Ge(0.0))?;
        c.flag("mirror", " (true: the stack again, reflected about `center`)")?;
        let v = c.get("looks").clone();
        if !v.is_null() {
            let looks = chk::names(&v).filter(|n| n.iter().all(|x| LOOKS.contains(&x.as_str())));
            let Some(looks) = looks else {
                return Err(c.fail(format_args!("looks = {}: one of {}, or a list of them (read round the copies)", v.repr(), LOOKS.join(", "))));
            };
            c.set("looks", looks);
        }
        recede(c)?;
        peel(c)?;
        if !c.is_none("recede") && !c.is_none("peel") {
            return Err(c.fail("recede and peel: a tunnel's copies stay in it; give one of them"));
        }
        squash(c)
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let hang = m.get("hang").and_then(Value::as_array).cloned().unwrap_or_default();
        let at = |v: &Value| clock.frame(v.as_f64().unwrap_or(0.0));
        let hang: Vec<[i64; 2]> = hang.iter().map(|w| [at(&w[0]), at(&w[1])]).collect();
        m.insert("hang_frames".into(), json!(hang));
        let since = m["since"].as_f64().map_or(Value::Null, |s| clock.frame(s).into());
        m.insert("since_frame".into(), since);
        m.insert("frame_rate".into(), clock.fps.into());
        Ok(())
    }
}

impl Plan for Stack {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let f = &self.figure;
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        let Some(kept) = kept.downcast_ref::<Kept>() else { return Ok(false) };
        let k = cx.step(fx, frame);
        let centre = cx.at(fx, &self.center, frame)?.0;
        let (edge, shadow) = (edge(cx, &f.edge), shadow(cx, &f.shadow));
        let width = edge.as_ref().map_or(0.0, |e| e.width);
        let thin = self.recede.is_some();
        let copies = self.copies(fx, t, k, cx.on_frames(fx), cx.t(fx.f0));
        let mut layers = Vec::with_capacity((copies.len() + 1) * 2);
        let layer = |figure, fill: Option<parts::Rgb>, m: Affine, alpha: f64, thin: bool| {
            let s = scale_of(&m);
            let edge = if width <= 0.0 { 0.0 } else { width * if thin { s } else { 1.0 } };
            let map = std::array::from_fn(|i| m[i / 3][i % 3]);
            post::Layer { figure, fill: fill.map(f32s), map, flip: None, alpha, s, edge, wall: None, look: None, silk: None }
        };
        for c in copies {
            let look = self.looks.as_ref().map(|l| pick(l, c.band)).filter(|l| *l != "none");
            let band = pick(&self.bands, c.band);
            let (mut wall, mut silk) = (None, None);
            let fill = match band {
                Some(Band::Fill(parts::Fill::Flat(c))) => Some(*c),
                None => None,
                Some(Band::Sprites(b)) => {
                    let i = c.band.rem_euclid(self.bands.len() as i64) as usize;
                    let Some(p) = &kept.papers[i] else { return Ok(false) };
                    wall = Some(b.hung(cx, fx, i, p, t)?);
                    None
                }
                Some(Band::Fill(parts::Fill::Silk(_))) => {
                    silk = Some(printed(cx, f, c.band));
                    None
                }
            };
            let look = match look {
                None => None,
                Some(name) => Some(mkr_post::fx::looks::Look::deserialize(json!(name))?),
            };
            let g = self.copy_frame(frame, c.delay);
            if g < cx.frame0 {
                continue;
            }
            let pictured = fill.is_none() && wall.is_none();
            let mut cut = cutout(cx, fx, &f.stand, g, pictured)?;
            if pictured && c.delay != 0 && fx.shot.is_none() {
                let Some(p) = cx.frame(g) else { continue };
                cut.plate = Some(p);
            }
            let m = self.squashed(cx, fx, kept, self.map(cx, fx, &c, centre)?, g, t - c.delay as f64 / cx.fps)?;
            layers.push(post::Layer { look, wall, silk, ..layer(cut, fill, m, c.alpha, thin) });
        }
        let (fill, silk) = match pick(&f.fill, k) {
            Some(parts::Fill::Silk(_)) => (None, Some(printed(cx, f, k))),
            Some(parts::Fill::Flat(c)) => (Some(*c), None),
            None => (None, None),
        };
        const REST: Affine = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let m = self.squashed(cx, fx, kept, REST, frame, t)?;
        // squashed, she no longer covers where she stands in the picture
        let bare = (m != REST && pick(&f.back, k).is_none() && fx.shot.is_none()).then_some(layers.len());
        let main = cutout(cx, fx, &f.stand, frame, fill.is_none())?;
        layers.push(post::Layer { silk, ..layer(main, fill, m, 1.0, false) });
        if self.mirror {
            // the stack again, reflected left for right about the centre
            let x = round(2.0 * centre[0]);
            let f = x as f64;
            for i in 0..layers.len() {
                let mut l = layers[i].clone();
                let [a, b, c, d, e, g] = l.map;
                l.map = [a, -b, f - a * f - c, -d, e, g + d * f];
                l.flip = Some(x as i32);
                layers.push(l);
            }
        }
        let back = back(cx, fx, f, frame, k);
        out.push(Op::Stack(post::Stack { back, layers, edge: edge.map(|e| e.color), shadow, strength: s, t, bare }));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        let of = |b: &Option<Band>| {
            let Some(Band::Sprites(w)) = b else { return Ok(None) };
            let files = cx.reads.sprites(&w.sprites.iter().map(super::sprites::named).collect::<Vec<_>>())?;
            let kicks = w.face.as_ref().map_or(Ok(Vec::new()), |f| eyes::kicks(f, cx.times, cx.hits))?;
            Ok(Some(Paper { files, face: w.face.as_ref().and_then(eyes::worn), kicks }))
        };
        let papers = self.bands.iter().map(of).collect::<Result<Vec<_>>>()?;
        let squash = match (&self.squash, fx.map.get("squash").and_then(Value::as_object)) {
            // from a little before the span: a copy behind in time may still be squashing
            (Some(q), Some(given)) => {
                let oldest = (1..=self.recede.as_ref().map_or(self.count, |r| r.count)).map(|j| self.delay_of(j as f64)).max().unwrap_or(0);
                let before = oldest as f64 / cx.out.fps + SETTLED * q.decay + q.attack;
                let mut on = super::picked(given, &Fx { from: fx.from - before, ..fx.clone() }, cx.hits)
                    .map_err(|e| anyhow::anyhow!(e.to_string().replacen("(stack)", "(stack squash)", 1)))?;
                on.sort_by(f64::total_cmp);
                on
            }
            _ => Vec::new(),
        };
        Ok(Film::Any(Box::new(Kept { papers, squash })))
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        let mut add = |d: i64| {
            let g = self.copy_frame(at.frame, d);
            if d > 0 && g != at.frame && !out.contains(&g) {
                out.push(g);
            }
        };
        let Some(r) = &self.recede else {
            (1..=self.count).for_each(|j| add(self.delay_of(j as f64)));
            return Ok(());
        };
        let reach = (1..=r.count).map(|j| self.delay_of(j as f64)).max().unwrap_or(0);
        if reach == 0 {
            return Ok(());
        }
        let timed = fx.map.get("times").is_some_and(Value::is_array);
        if !timed && at.hits.is_none() {
            (1..=reach).for_each(add);
            return Ok(());
        }
        let second = |g: i64| (g - at.frame0) as f64 / at.fps;
        let on: Vec<f64> = fx.hit_times(at.hits)?.iter().map(|t| second(frame_of(*t, at.fps, at.frame0))).collect();
        for c in self.copies(fx, second(at.frame), 0, &on, second(fx.f0)).iter().rev() {
            add(c.delay);
        }
        Ok(())
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn measures(&self) -> bool {
        self.squash.is_some()
    }

    fn found_pivot(&self) -> bool {
        self.figure.stand.found_pivot() || (self.peel.is_some() && matches!(self.figure.stand.pivot, parts::Pivot::Found(_)))
    }
}

const LOOKS: &[&str] = &["none", "halftone", "flat", "vhs", "pixel", "chrome"];

/// What a copy is drawn in, where it is not the figure's picture: a colour, a silkscreen, or a wallpaper of sprites.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Band {
    Fill(parts::Fill),
    Sprites(Wall),
}

/// A wallpaper of sprites on a colour.
#[derive(Debug, Clone, Deserialize)]
pub struct Wall {
    pub color: Rgb,
    pub sprites: Vec<Value>,
    pub face: Option<Value>,
    /// Short sides, and a second.
    pub size: f64,
    pub scroll: [f64; 2],
    pub tint: f64,
    pub line: f64,
    pub seed: i64,
}

/// What a stack keeps for a whole film: its bands' wallpapers, and the seconds it is squashed on.
struct Kept {
    papers: Vec<Option<Paper>>,
    squash: Vec<f64>,
}

/// Hits that press the whole stack down: by `amount` of its height over `attack` seconds, swinging back over `decay`.
#[derive(Debug, Clone, Deserialize)]
pub struct Squash {
    pub amount: f64,
    pub decay: f64,
    pub attack: f64,
}

/// The first stretch after a squash comes this many decays later, one this old is over, and how far up (negative) and down
/// those close together add up to at most.
const REBOUND: f64 = 0.9;
const SETTLED: f64 = 8.0;
const PRESS: [f64; 2] = [-0.5, 0.8];

impl Squash {
    /// How large it is across and up at clip second `t`.
    fn at(&self, t: f64, on: &[f64]) -> [f64; 2] {
        let mut v = 0.0;
        for a in on.iter().map(|h| t - h).take_while(|a| *a >= 0.0) {
            let b = a - self.attack;
            if b < 0.0 {
                v += self.amount * tween::Ease::Out.at(a / self.attack);
            } else if b < SETTLED * self.decay {
                v += self.amount * (-b / self.decay).exp() * (std::f64::consts::PI * b / (REBOUND * self.decay)).cos();
            }
        }
        let y = 1.0 - v.clamp(PRESS[0], PRESS[1]);
        [1.0 / y, y]
    }
}

/// A wallpaper's pictures, the face they wear and the seconds its pupils are kicked on.
struct Paper {
    files: Vec<Arc<Sprite>>,
    face: Option<Face>,
    kicks: Vec<f64>,
}

impl Wall {
    /// The wallpaper at clip second `t`: a tile of sprites in rows that stagger, each a little turned and larger or smaller,
    /// those over its edges drawn again across it.
    fn hung(&self, cx: &FrameFx, fx: &Fx, band: usize, p: &Paper, t: f64) -> Result<post::Wall> {
        const SPACING: f64 = 1.3;
        const SIDE: usize = 4;
        const TURN: f64 = 16.0;
        const JITTER: f64 = 0.12;
        const EDGE: f64 = 3.0;
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let size = (self.size * unit).max(4.0);
        let gap = SPACING * size;
        let n = SIDE as f64;
        let area = [round(n * gap).max(1), round(n * gap * 3f64.sqrt() / 2.0).max(1)];
        let [w, h] = area.map(|v| v as f64);
        let mut rng = Rng::new([self.seed, fx.index as i64, band as i64]);
        let order = rng.permutation(SIDE * SIDE);
        let (mut tiles, mut stickers): (Vec<Tile>, Vec<Sticker>) = (Vec::new(), Vec::new());
        let mut moves = false;
        for (i, k) in order.into_iter().enumerate() {
            let file = &p.files[k % p.files.len()];
            let tile = tiles::tinted(cx, file, size, EDGE * cx.px, p.face.as_ref(), Some((self.color, self.tint)))?;
            let at = tiles.iter().position(|k| k.rgba == tile.rgba).unwrap_or_else(|| {
                tiles.push(tile.clone());
                tiles.len() - 1
            });
            let (x, y) = ((i % SIDE) as f64, i / SIDE);
            let mid = [(x + 0.5 + 0.5 * (y % 2) as f64) * w / n, (y as f64 + 0.5) * h / n];
            let (angle, scale) = (rng.uniform(-TURN, TURN), 1.0 + rng.uniform(-JITTER, JITTER));
            let swung = match (&p.face, &tile.face) {
                (Some(face), Some(on)) if face.eyes => {
                    moves = true;
                    let own = tile.size.map(f64::from);
                    let key = [fx.index as i64, band as i64, i as i64];
                    eyes::pupils(face, on, t, &p.kicks, &key, None, |_| [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], eyes::looked_at(face, own, None))
                }
                _ => None,
            };
            for dx in [-w, 0.0, w] {
                for dy in [-h, 0.0, h] {
                    let m = tiles::placed(tile.anchor, [mid[0] + dx, mid[1] + dy], angle, scale, false);
                    let Some((area, warp)) = tiles::laid_in(area.map(|v| v as u32), tile.size, &m, None) else { continue };
                    let covers = tile.face.as_ref().map_or_else(Vec::new, |on| eyes::pupil_inks(on, &m, swung, [w as u32, h as u32]));
                    let inks = super::lettering::inks(cx, format_args!("wall-{}-{band}-{i}-{dx}-{dy}-{t}", fx.index), covers)?;
                    stickers.push(Sticker { tile: Some(at), area, warp: Some(warp), opacity: 1.0, inks });
                }
            }
        }
        Ok(post::Wall {
            size: area.map(|v| v as u32),
            color: f32s(self.color),
            stickers: vec![Op::Mandala(Mandala {
                back: post_mandala::Back::Picture,
                figure: None,
                pose: None,
                tiles: tiles.iter().map(Tile::file).collect(),
                stickers,
                edge: Some([1.0; 3]),
                shadow: None,
                strength: 1.0,
            })],
            key: (!moves).then(|| format!("{}-{band}-{:?}", fx.index, self.color)),
            scroll: self.scroll.map(|v| v * unit * t),
            line: self.line * cx.px,
        })
    }
}

/// Frames between the poses of the copies: the same between each, or each copy's own.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Delay {
    Even(i64),
    Own(Vec<i64>),
}

/// A tunnel of copies receding for ever.
#[derive(Debug, Clone, Deserialize)]
pub struct Recede {
    pub count: i64,
    pub scale: f64,
    pub fade: f64,
    pub speed: f64,
    pub snap: f64,
}

/// Copies that come off to places of their own.
#[derive(Debug, Clone, Deserialize)]
pub struct Peel {
    pub at: Vec<[f64; 2]>,
    pub t: Option<f64>,
    pub dur: f64,
    pub gap: f64,
    pub scale: Vec<f64>,
    pub ease: MoveEase,
}

/// A copy on a frame: its number, the band it shows, how deep it lies, how old its pose is, how far it has peeled.
struct Copy {
    j: i64,
    band: i64,
    depth: f64,
    delay: i64,
    alpha: f64,
    peel: f64,
}

fn bands(c: &mut Chk) -> Result<()> {
    let v = c.get("bands").clone();
    let one = std::slice::from_ref(&v);
    let list = if v.is_object() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if !list.iter().any(Value::is_object) {
        let b = chk::fills(&v, c.pal, &c.at("bands"))?;
        c.set("bands", b);
        return Ok(());
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, b) in list.iter().enumerate() {
        let what = format!("{} bands[{i}]", c.what);
        let Some(m) = b.as_object() else {
            let mut got = chk::fills(b, c.pal, &what)?;
            if got.len() != 1 {
                anyhow::bail!("{what} = {}: a band is a colour, \"picture\", \"silkscreen\" or a table {{color, sprites, ...}}", b.repr());
            }
            out.append(&mut got);
            continue;
        };
        const KNOWN: &[&str] = &["color", "sprites", "size", "scroll", "tint", "line", "seed", "eyes", "mouth"];
        if let Some(e) = chk::extra(m, KNOWN) {
            anyhow::bail!("{what}: unknown keys {e} (known: {})", pyjson::sorted(KNOWN));
        }
        for k in ["color", "sprites"] {
            if !m.contains_key(k) {
                anyhow::bail!("{what}: `{k}` is required (a band of sprites is {{color, sprites, ...}})");
            }
        }
        let mut p = c.sub(&format!("bands[{i}]"), json!({"size": 0.1, "scroll": [0.02, -0.04], "tint": 0.3, "line": 6.0, "seed": 1}), m);
        p.colour("color")?;
        let refs = super::sprites::refs(p.get("sprites"), &what, "sprites")?;
        p.set("sprites", refs);
        p.nums(&[("size", In(0.01, 1.0)), ("tint", In(0.0, 1.0)), ("line", Ge(0.0))])?;
        p.pair("scroll")?;
        p.seed()?;
        let face = super::eyes::face(m, c, &what)?;
        p.out.retain(|k, _| !super::eyes::KEYS.contains(&k.as_str()));
        p.set("face", face);
        out.push(p.out.into());
    }
    c.set("bands", out);
    Ok(())
}

/// Windows of clip seconds, each after the one before.
pub fn hang(c: &mut Chk) -> Result<()> {
    let v = c.get("hang").clone();
    let pairs = v.as_array().filter(|a| a.iter().all(|w| w.as_array().is_some_and(|w| w.len() == 2)));
    let Some(pairs) = pairs else {
        return Err(c.fail(format_args!("hang = {}: expected [[from, to], ...] clip seconds", v.repr())));
    };
    let what = c.at("hang");
    let h = pairs.iter().map(|w| Ok([num(&w[0], &what, Any)?, num(&w[1], &what, Any)?])).collect::<Result<Vec<_>>>()?;
    if h.iter().any(|w| w[1] <= w[0]) || h.windows(2).any(|w| w[1][0] < w[0][1]) {
        return Err(c.fail(format_args!("hang = {}: each window's `to` after its `from`, the windows in order and apart", v.repr())));
    }
    c.set("hang", json!(h));
    Ok(())
}

/// The table `key` over its defaults: `known` is how an error lists its keys.
fn own<'a>(c: &Chk<'a>, key: &str, defaults: Value, known: &[&str]) -> Result<chk::Table<'a>> {
    let (v, none) = (c.get(key), Map::new());
    let Some(m) = (if *v == json!(true) { Some(&none) } else { v.as_object() }) else {
        return Err(c.fail(format_args!("{key} = {}: expected a table {{{}}}", v.repr(), known.join(", "))));
    };
    if let Some(e) = chk::extra(m, known) {
        return Err(c.fail(format_args!("{key}: unknown keys {e} (known: {})", pyjson::sorted(known))));
    }
    Ok(c.sub(key, defaults, m))
}

fn recede(c: &mut Chk) -> Result<()> {
    if matches!(c.get("recede"), Value::Null | Value::Bool(false)) {
        c.set("recede", Value::Null);
        return Ok(());
    }
    let d = json!({"count": 16, "scale": 0.8, "fade": 0.3, "speed": 0.0, "snap": 0.15});
    let mut r = own(c, "recede", d, &["count", "scale", "fade", "speed", "snap"])?;
    r.int("count", In(2.0, 32.0))?;
    r.nums(&[("scale", In(0.3, 0.98)), ("fade", In(0.0, 1.0)), ("speed", Any), ("snap", Ge(0.0))])?;
    c.set("recede", r.out);
    Ok(())
}

fn peel(c: &mut Chk) -> Result<()> {
    if c.is_none("peel") {
        return Ok(());
    }
    let d = json!({"t": null, "dur": 0.45, "gap": 0.12, "scale": 1.0, "ease": "back"});
    let mut p = own(c, "peel", d, &["at", "t", "dur", "gap", "scale", "ease"])?;
    if !p.out.contains_key("at") {
        return Err(c.fail("peel: `at` is required: where the copies go, [[x, y], ...] (frame fractions, copy j the j-th, round and round)"));
    }
    let at = p.get("at").clone();
    let one = std::slice::from_ref(&at);
    let single = at.as_array().is_some_and(|a| a.len() == 2 && a.iter().all(chk::is_num));
    let pts = if single { one } else { at.as_array().map_or(&[][..], Vec::as_slice) };
    if pts.is_empty() {
        return Err(c.fail(format_args!("peel at = {}: expected [x, y] or [[x, y], ...] (frame fractions)", at.repr())));
    }
    if !p.get("ease").as_str().is_some_and(|e| MOVE_EASES.contains(&e)) {
        return Err(c.fail(format_args!("peel ease {} is none of {}", p.repr("ease"), MOVE_EASES.join(", "))));
    }
    let what = p.at("at");
    let pts = pts.iter().map(|q| chk::pair(q, &what)).collect::<Result<Vec<_>>>()?;
    p.set("at", json!(pts));
    p.num_opt("t", Any)?;
    p.nums(&[("dur", Ge(1e-3)), ("gap", Ge(0.0))])?;
    let v = p.get("scale").clone();
    let one = std::slice::from_ref(&v);
    let what = p.at("scale");
    let list = v.as_array().filter(|a| !a.is_empty()).map_or(one, Vec::as_slice);
    let scales = list.iter().map(|s| num(s, &what, In(0.05, 4.0))).collect::<Result<Vec<_>>>()?;
    p.set("scale", json!(scales));
    c.set("peel", p.out);
    Ok(())
}

fn squash(c: &mut Chk) -> Result<()> {
    if c.is_none("squash") {
        return Ok(());
    }
    let d = json!({"amount": 0.2, "decay": 0.15, "attack": 0.03, "min_db": null, "every": 1});
    let known = ["times", "lane", "amount", "decay", "attack", "min_db", "every"];
    let t = own(c, "squash", d, &known)?;
    let v = c.get("squash").as_object().cloned().unwrap_or_default();
    let mut s = Chk { t, spec: &v, kind: "squash" };
    s.hits(true)?;
    s.nums(&[("amount", In(0.0, 0.8)), ("decay", Ge(1e-3)), ("attack", Ge(0.0))])?;
    let out = s.t.out;
    c.set("squash", out);
    Ok(())
}

impl Stack {
    /// `m` after the squash at clip second `t`, about where the figure of frame `g` stands once laid by it.
    fn squashed(&self, cx: &FrameFx, fx: &Fx, kept: &Kept, m: Affine, g: i64, t: f64) -> Result<Affine> {
        let Some(q) = &self.squash else { return Ok(m) };
        let [x, y] = q.at(t, &kept.squash);
        if (y - 1.0).abs() < 1e-4 {
            return Ok(m);
        }
        let Some(at) = feet(cx, fx, &self.figure.stand, g)? else { return Ok(m) };
        let p = parts::carried(&m, at);
        Ok(parts::compose(&[[x, 0.0, p[0] - x * p[0]], [0.0, y, p[1] - y * p[1]]], &m))
    }

    /// How many frames before the figure's own the pose of a copy at `depth` is.
    fn delay_of(&self, depth: f64) -> i64 {
        match &self.delay {
            Delay::Even(d) => np::rint(depth * *d as f64) as i64,
            Delay::Own(d) => {
                let lo = depth.floor() as i64;
                let at = |j: i64| if j <= 0 { 0 } else { *pick(d, j - 1) };
                np::rint(at(lo) as f64 + (at(lo + 1) - at(lo)) as f64 * (depth - lo as f64)) as i64
            }
        }
    }

    /// The frame the pose `d` frames before `frame` is of: a hanging figure's from before it hung, none before `since`.
    fn copy_frame(&self, frame: i64, d: i64) -> i64 {
        if d <= 0 {
            return frame;
        }
        let base = self.hang_frames.iter().find(|[a, b]| (*a..*b).contains(&frame)).map_or(frame, |h| h[0]);
        self.since_frame.map_or(base - d, |s| (base - d).max(s))
    }

    /// The copies on a frame, the farthest first. `on`: the hits, each on its frame; `first`: the span's first frame.
    fn copies(&self, fx: &Fx, t: f64, k: i64, on: &[f64], first: f64) -> Vec<Copy> {
        let Some(r) = &self.recede else {
            let peel = |j: i64| self.peel.as_ref().map_or(0.0, |p| p.at(fx, j, t));
            let copy = |j: i64| Copy { j, band: k + j - 1, depth: j as f64, delay: self.delay_of(j as f64), alpha: 1.0, peel: peel(j) };
            return (1..=self.count).rev().map(copy).collect();
        };
        let p = super::trails::stepped(on, first, r.snap, t) + r.speed * (t - fx.from);
        let q = p.floor();
        let f = p - q;
        let q = q as i64;
        let count = r.count as f64;
        (0..=r.count)
            .rev()
            .filter_map(|n| {
                let u = n as f64 + f;
                let alpha = if u >= count {
                    0.0
                } else if r.fade <= 0.0 {
                    1.0
                } else {
                    ((count - u) / (r.fade * count)).clamp(0.0, 1.0)
                };
                (u > 1e-9 && alpha > 0.0).then(|| Copy { j: n - q, band: n - q - 1, depth: u, delay: self.delay_of(u), alpha, peel: 0.0 })
            })
            .collect()
    }

    /// Where a copy lies.
    fn map(&self, cx: &FrameFx, fx: &Fx, c: &Copy, centre: [f64; 2]) -> Result<Affine> {
        if let Some(r) = &self.recede {
            return Ok(parts::placement(centre, centre, tween::pow(r.scale, c.depth)));
        }
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let j = c.j as f64;
        let to = std::array::from_fn(|k| centre[k] + j * (self.step[k] * unit));
        let m = parts::placement(centre, to, tween::pow(self.scale, j));
        let Some(p) = self.peel.as_ref().filter(|_| c.peel != 0.0) else { return Ok(m) };
        let pivot = match cx.placing(fx, &self.figure.stand)? {
            Some((_, p)) => p,
            None => cx.pivot(fx, &self.figure.stand)?,
        };
        let off = parts::placement(pivot, cx.place(*pick(&p.at, c.j - 1)), *pick(&p.scale, c.j - 1));
        Ok(std::array::from_fn(|r| std::array::from_fn(|k| m[r][k] + (off[r][k] - m[r][k]) * c.peel)))
    }
}

impl Peel {
    /// How far copy `j` has peeled off by `t`.
    fn at(&self, fx: &Fx, j: i64, t: f64) -> f64 {
        let u = (t - (self.t.unwrap_or(fx.from) + (j - 1) as f64 * self.gap)) / self.dur;
        if u <= 0.0 {
            0.0
        } else if u >= 1.0 {
            1.0
        } else {
            self.ease.at(u)
        }
    }
}
