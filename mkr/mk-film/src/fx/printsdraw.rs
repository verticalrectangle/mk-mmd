//! What an entry of prints lays on a frame: which photographs are down or falling, where, how large, and their pins.

use std::f64::consts::{PI, TAU};

use anyhow::{Result, anyhow};
use mk_base::rng::Rng;
use mk_base::tween::{self, Ease};
use mkr_post::fx::pieces::{Art, Card, Laid, Pieces, Tape, Window};
use mkr_post::fx::{Op, figure};

use super::parts::{Affine, carried, pick};
use super::prints::{Fix, Mode, Order, Prints, Style};
use super::run::{Film, FrameFx, Setup, round};
use super::tiles::placed;
use super::{Fx, Rgb, f32s};

/// Prints drawn at most, the latest.
const SHOWN: usize = 64;
/// A best place is picked from so many.
const TRIES: usize = 32;
/// The slide and spin a print has left as it lands, the hop it makes (a share of its lift) and how much of its settling
/// the hop takes.
const LAND: f64 = 0.3;
const BOUNCE: f64 = 0.06;
const HOP: f64 = 0.45;
/// Seconds a pin takes to go in, and how much larger it comes.
const PUSH: f64 = 0.07;
const COMES: f64 = 0.6;
/// A stereocard's height over its width.
const STEREO: f64 = 0.5;
/// The corners two strips of tape cross: top left 0 and round by the right.
const CORNERS: [[usize; 2]; 3] = [[0, 2], [1, 3], [0, 1]];
/// How much of a strip is over the card.
const TAPE_ON: f64 = 0.45;
/// The corners' radius, shares of the card's shorter side.
const ROUND: f64 = 0.012;
const STEREO_ROUND: f64 = 0.05;
/// A shadow in the air: how its offset, its blur and its thinness grow with the print's height.
const AIR: [f64; 3] = [3.0, 4.0, 1.2];
/// A pin's shadow: its offset and blur in the pin's size, its opacity.
const PIN_SHADOW: [f64; 4] = [0.22, 0.35, 0.3, 0.5];

type P = [f64; 2];

struct Photo {
    path: String,
    size: [u32; 2],
}

/// The photographs of an entry, those of the other eye beside them, and its base's.
pub(super) struct Photos {
    all: Vec<[Photo; 2]>,
    base: Option<[Photo; 2]>,
}

/// A print at rest: its card, and about the card's middle its pins and its (first) photograph's box.
struct Print {
    card: Card,
    pins: Vec<P>,
    photo: [f64; 4],
}

/// How high a print hangs (0..1) and the share of its slide and spin it has left; None: it has not come.
fn fall(p: &Prints, t: f64, land: f64) -> Option<(f64, f64)> {
    if land == f64::NEG_INFINITY {
        return Some((0.0, 0.0));
    }
    if t < land {
        if p.drop <= 0.0 || t < land - p.drop {
            return None;
        }
        let s = (t - (land - p.drop)) / p.drop;
        return Some((1.0 - s * s, LAND + (1.0 - LAND) * (1.0 - s * s)));
    }
    let v = if p.settle > 0.0 { (t - land) / p.settle } else { 1.0 };
    if v >= 1.0 {
        return Some((0.0, 0.0));
    }
    let h = if v < HOP { BOUNCE * (PI * (v / HOP).min(1.0)).sin() } else { 0.0 };
    let over = tween::back_coeff(0.08).unwrap_or(0.0);
    Some((h, LAND * (1.0 - tween::pop(v, over))))
}

/// `n` places in a box of `size`, each far from those before it.
fn spread(n: usize, size: P, mut r: Rng) -> Vec<P> {
    let mut out: Vec<P> = Vec::with_capacity(n);
    for _ in 0..n {
        let of: Vec<P> = r.uniform_rows::<2>(0.0, 1.0, TRIES).into_iter().map(|p| [p[0] * size[0], p[1] * size[1]]).collect();
        // the first is the one nearest the middle, the others those farthest from all that lie
        let far = |c: &P| if out.is_empty() { -(c[0] - size[0] / 2.0).hypot(c[1] - size[1] / 2.0) } else {
            out.iter().map(|p| (c[0] - p[0]).hypot(c[1] - p[1])).fold(f64::MAX, f64::min)
        };
        let best = of.iter().map(far).enumerate().fold((0, f64::MIN), |b, (i, d)| if d > b.1 { (i, d) } else { b }).0;
        out.push(of[best]);
    }
    out
}

/// `lo`..`hi` moved in by `by` at both ends; its middle where it is too short.
fn inset(lo: f64, hi: f64, by: f64) -> [f64; 2] {
    if hi - lo > 2.0 * by { [lo + by, hi - by] } else { [(lo + hi) / 2.0; 2] }
}

impl Prints {
    pub(super) fn found(&self, cx: &Setup, fx: &Fx) -> Result<Film> {
        let photo = |path: String| -> Result<Photo> {
            let (w, h) = image::image_dimensions(&path).map_err(|e| anyhow!("photo {path}: {e}"))?;
            Ok(Photo { path, size: [w, h] })
        };
        let of = |refs: &[serde_json::Value], stereo: bool| -> Result<Vec<[Photo; 2]>> {
            let files = cx.reads.photographs(&refs.iter().map(super::sprites::named).collect::<Vec<_>>())
                .map_err(|e| anyhow!("fx {} (prints) photos: {e}", fx.index))?;
            files.into_iter().map(|f| {
                let [a, b] = if stereo { cx.reads.halves(&f)? } else { [f.clone(), f] };
                Ok([photo(a)?, photo(b)?])
            }).collect()
        };
        let all = of(&self.photos, self.style == Style::Stereo)?;
        let base = match &self.base {
            None => None,
            Some(b) => of(&[b.photo.clone().into()], false)?.into_iter().next(),
        };
        Ok(Film::Any(Box::new(Photos { all, base })))
    }

    /// Half a print's width and height, short sides of the frame.
    fn half(&self) -> P {
        let s = self.size / 2.0;
        [s, if self.style == Style::Stereo { s * STEREO } else { s }]
    }

    /// Print `k`'s own: its tilt and the spin it comes with (degrees), where its slide starts (short sides from its place),
    /// and which corners its tape crosses.
    fn own(&self, fx: &Fx, k: usize) -> (f64, f64, P, usize) {
        let mut r = Rng::new([self.seed, fx.index as i64, 7, k as i64]);
        let tilt = r.uniform(-1.0, 1.0) * self.tilt;
        let way = *r.choice(&[-1.0, 1.0]);
        let spin = way * r.uniform(0.5, 1.0) * self.spin;
        let a = r.uniform(0.0, TAU);
        let reach = 0.25 * self.size * r.uniform(0.5, 1.0);
        (tilt, spin, [reach * a.cos(), reach * a.sin()], r.index(CORNERS.len()))
    }

    fn photo_of(&self, fx: &Fx, k: usize, n: usize) -> usize {
        if self.order == Order::Given {
            return k % n;
        }
        Rng::new([self.seed, fx.index as i64, 11, (k / n) as i64]).permutation(n)[k % n]
    }

    fn strips(&self, [w, h]: P, corners: usize, k: usize) -> Vec<Tape> {
        let t = &self.tape;
        let s = w.min(h);
        let (width, length) = (t.width * s, t.length * s);
        let d = TAPE_ON * length / (2.0 * 2f64.sqrt());
        let color = f32s(*pick(&t.colors, k as i64));
        CORNERS[corners].iter().map(|c| {
            let at = [[d, d], [w - d, d], [w - d, h - d], [d, h - d]][*c];
            Tape { at, angle: if c % 2 == 0 { 45.0 } else { -45.0 }, width, length, color, alpha: t.alpha }
        }).collect()
    }

    /// A print of `photos` (the second for a stereocard), its longer side `size` px. `tape`: the corners it crosses and
    /// whose turn its colour is.
    fn print(&self, photos: &[Photo; 2], size: f64, tone: &Option<Vec<Rgb>>, stereo: bool, tape: Option<(usize, usize)>) -> Print {
        let c = &self.card;
        let taped = |size: P| tape.map_or_else(Vec::new, |(corners, k)| self.strips(size, corners, k));
        // where px count from: past what the tape sticks out
        let pad = |tape: &[Tape]| tape.iter().fold(2.0f64, |m, t| m.max(t.length / 2.0 + t.width)).ceil();
        let made = |size: P, corner: f64, worn: f64, windows: Vec<Window>, tape: Vec<Tape>, seed: Vec<u64>| Card {
            size,
            corner,
            color: f32s(c.color),
            worn,
            windows,
            tone: tone.iter().flatten().map(|t| f32s(*t)).collect(),
            toning: self.toning,
            tape,
            seed,
        };
        if !stereo {
            let [pw, ph] = photos[0].size.map(f64::from);
            let card = |[w, h]: P| {
                let b = c.border * w.min(h);
                ([w + 2.0 * b, h + b + c.foot * b], b)
            };
            let ([cw, ch], _) = card([pw, ph]);
            let s = size / cw.max(ch);
            let n = [pw, ph].map(|v| round(v * s).max(1));
            let [w, h] = n.map(|v| v as f64);
            let (card, b) = card([w, h]);
            let tape = taped(card);
            let pad = pad(&tape);
            let at = (round(pad + b) as f64) - pad;
            let least = card[0].min(card[1]);
            let window = Window { photo: photos[0].path.clone(), at: [at as i64; 2], size: n.map(|v| v as u32), arch: None };
            return Print {
                pins: vec![[0.0, at - card[1] / 2.0]],
                photo: [at - card[0] / 2.0 + 0.5, at - card[1] / 2.0 + 0.5, w, h],
                card: made(card, ROUND * least, least, vec![window], tape, vec![self.seed as u64, n[0] as u64, n[1] as u64, 1]),
            };
        }
        let (cw, ch) = (size, size * STEREO);
        let aspects = photos.each_ref().map(|p| f64::from(p.size[0]) / f64::from(p.size[1]));
        let (gap, side, sum) = (0.03 * cw, 0.045 * cw, aspects[0] + aspects[1]);
        let mut tall = 0.76 * ch;
        if tall * sum + gap > cw - 2.0 * side {
            tall = (cw - 2.0 * side - gap) / sum;
        }
        let wide = aspects.map(|a| tall * a);
        let (left, top) = ((cw - (wide[0] + wide[1]) - gap) / 2.0, 0.07 * ch);
        let tape = taped([cw, ch]);
        let pad = pad(&tape);
        let whole = |v: f64| (round(pad + v) as f64) - pad;
        let mut pins = Vec::with_capacity(2);
        let windows: Vec<Window> = photos.iter().zip([left, left + (wide[0] + gap)]).zip(wide).map(|((p, x), w)| {
            let n = [w, tall].map(|v| round(v).max(1) as u32);
            pins.push([whole(x) + f64::from(n[0]) / 2.0 - cw / 2.0, top * 0.5 - ch / 2.0]);
            Window { photo: p.path.clone(), at: [whole(x) as i64, whole(top) as i64], size: n, arch: Some(c.arch * f64::from(n[0])) }
        }).collect();
        let photo = [whole(left) - cw / 2.0 + 0.5, whole(top) - ch / 2.0 + 0.5, round(wide[0]) as f64, round(tall) as f64];
        Print { card: made([cw, ch], STEREO_ROUND * ch, ch, windows, tape, vec![self.seed as u64, round(size) as u64, 2]), pins, photo }
    }

    pub(super) fn lay(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        let t = cx.t(frame);
        let strength = fx.share(t);
        let Film::Any(photos) = cx.film(fx) else { return Ok(()) };
        let (true, Some(photos)) = (strength > 0.0, photos.downcast_ref::<Photos>()) else { return Ok(()) };
        let [w, h] = cx.wh();
        let unit = w.min(h);
        let mut put = Put { of: self, unit, tall: h, px: cx.px, arts: Vec::new(), laid: Vec::new() };
        let mut turn = 0.0;
        let places: Vec<P> = match (self.mode, &self.base, &photos.base) {
            (Mode::Pin, Some(b), Some(photo)) => {
                let Some((up, left)) = fall(self, t, b.t.unwrap_or(f64::NEG_INFINITY)) else { return Ok(()) };
                turn = b.angle;
                let print = self.print(photo, b.size * unit, &b.tone, false, None);
                let [x0, y0, pw, ph] = print.photo;
                let m = put.print(print, cx.place(b.at), b.angle + 0.25 * self.spin * left, up, None);
                let half = self.half();
                self.pinned(fx, pw / ph, [half[0] * unit / pw, half[1] * unit / ph]).into_iter()
                    .map(|[u, v]| carried(&m, [x0 + u * pw - 0.5, y0 + v * ph - 0.5])).collect()
            }
            (Mode::Ring, ..) => {
                let Some(c) = &self.center else { return Ok(()) };
                let (c, _) = cx.at(fx, c, frame)?;
                (0..self.count).map(|j| {
                    let a = (self.phase + 360.0 * j as f64 / self.count as f64 + self.turn * (t - fx.from)).to_radians();
                    [c[0] - self.radius * a.sin() * unit, c[1] - self.radius * a.cos() * unit]
                }).collect()
            }
            _ => self.scattered(fx, w / h).into_iter().map(|p| p.map(|v| v * unit - 0.5)).collect(),
        };
        let lands: Vec<f64> = if cx.times(fx).is_empty() && fx.map.get("lane").is_none_or(serde_json::Value::is_null) {
            vec![f64::NEG_INFINITY; self.count]
        } else {
            let mut ts: Vec<f64> = cx.times(fx).iter().copied().filter(|h| *h < fx.to).collect();
            ts.sort_by(f64::total_cmp);
            ts
        };
        let come: Vec<usize> = (0..lands.len()).filter(|k| t >= lands[*k] - self.drop).collect();
        for &k in &come[come.len().saturating_sub(SHOWN)..] {
            let Some((up, left)) = fall(self, t, lands[k]) else { continue };
            let (tilt, spin, off, corners) = self.own(fx, k);
            let at = places[k % self.count];
            let photo = &photos.all[self.photo_of(fx, k, photos.all.len())];
            let print = self.print(photo, self.size * unit, &self.tone, self.style == Style::Stereo, (self.fix == Fix::Tape).then_some((corners, k)));
            // a pin goes in once its print is down
            let age = t - lands[k];
            let pin = (self.fix == Fix::Pins && age >= 0.0).then(|| (k, 1.0 + COMES * (1.0 - Ease::Out.at(age / PUSH))));
            put.print(print, [0, 1].map(|i| at[i] + off[i] * unit * left), turn + tilt + spin * left, up, pin);
        }
        if !put.laid.is_empty() {
            out.push(Op::Pieces(Pieces { arts: put.arts, laid: put.laid, strength }));
        }
        Ok(())
    }

    fn scattered(&self, fx: &Fx, aspect: f64) -> Vec<P> {
        let [w, h] = if aspect >= 1.0 { [aspect, 1.0] } else { [1.0, 1.0 / aspect] };
        let ([hw, hh], [a, b, c, d]) = (self.half(), self.region());
        let ([x0, x1], [y0, y1]) = (inset(a * w, c * w, hw), inset(b * h, d * h, hh));
        let r = Rng::new([self.seed, fx.index as i64, 3]);
        spread(self.count, [x1 - x0, y1 - y0], r).into_iter().map(|p| [x0 + p[0], y0 + p[1]]).collect()
    }

    /// The places over a base photograph, fractions of it; `half` a print's half there.
    fn pinned(&self, fx: &Fx, aspect: f64, half: P) -> Vec<P> {
        let [a, b, c, d] = self.region();
        let ([u0, u1], [v0, v1]) = (inset(a, c, half[0]), inset(b, d, half[1]));
        let r = Rng::new([self.seed, fx.index as i64, 5]);
        spread(self.count, [(u1 - u0) * aspect, v1 - v0], r).into_iter().map(|p| [u0 + p[0] / aspect, v0 + p[1]]).collect()
    }
}

/// The pieces laid on a frame so far.
struct Put<'a> {
    of: &'a Prints,
    unit: f64,
    tall: f64,
    px: f64,
    arts: Vec<Art>,
    laid: Vec<Laid>,
}

impl Put<'_> {
    /// A print's middle laid at `at`, turned `angle` degrees, `up` (0..1) in the air; `pin`: whose turn its colour is, and
    /// how large it is. The map from px about its middle to the frame's.
    fn print(&mut self, p: Print, at: P, angle: f64, up: f64, pin: Option<(usize, f64)>) -> Affine {
        let up = self.of.lift * up;
        let m = placed([0.0; 2], at, angle, 1.0 + up, false);
        let shadow = self.of.shadow.as_ref().map(|s| figure::Shadow {
            color: f32s(s.color),
            offset: s.offset.map(|o| o * self.tall * (1.0 + AIR[0] * up)),
            blur: s.blur * self.px * (1.0 + AIR[1] * up),
            alpha: s.alpha / (1.0 + AIR[2] * up),
        });
        self.put(Art::Card(p.card), &m, shadow);
        if let Some((k, scale)) = pin {
            let size = self.of.pins.size * self.unit;
            let color = f32s(*pick(&self.of.pins.colors, k as i64));
            for q in p.pins {
                let [x, y] = carried(&m, q);
                let shadow = self.of.shadow.as_ref().map(|s| figure::Shadow {
                    color: f32s(s.color),
                    offset: [PIN_SHADOW[0] * size * scale, PIN_SHADOW[1] * size * scale],
                    blur: PIN_SHADOW[2] * size,
                    alpha: PIN_SHADOW[3],
                });
                self.put(Art::Pin { color, size }, &[[scale, 0.0, x], [0.0, scale, y]], shadow);
            }
        }
        m
    }

    fn put(&mut self, art: Art, m: &Affine, shadow: Option<figure::Shadow>) {
        self.laid.push(Laid { art: self.arts.len(), m: [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]], shadow, played: None });
        self.arts.push(art);
    }
}
