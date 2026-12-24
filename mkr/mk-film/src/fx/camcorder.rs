//! A home video tape of the eighties: its bleed and noise, a date and a clock.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np::{self, Mode, rint};
use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use mk_base::text::outline::Font;
use mkr_post::fx::{Op, camcorder as post};

use super::chk::{Chk, Ge, In, Map};
use super::lettering::{self, Cover, Line};
use super::run::{Film, Setup, round};
use super::{FrameFx, Fx, Plan, Spec, Rgb, booth::{short, font}, film::{amount, era}};

#[derive(Debug, Clone, Deserialize)]
pub struct Camcorder {
    pub date: Option<String>,
    pub time: Option<String>,
    pub clock: Option<Time>,
    pub font: Option<String>,
    pub corner: String,
    pub indicator: Option<String>,
    pub color: Rgb,
    pub size: f64,
    pub tracking: Tracking,
    pub chroma: f64,
    pub jitter: f64,
    pub soft: f64,
    pub noise: f64,
    pub scanlines: f64,
    pub saturation: f64,
    pub switching: f64,
    pub seed: i64,
}

impl Spec for Camcorder {
    const KEYS: &'static [&'static str] = &["chroma", "color", "corner", "date", "era", "font", "indicator", "jitter",
        "noise", "saturation", "scanlines", "seed", "size", "soft", "switching", "tick", "time", "tracking"];

    fn era(spec: &Map, what: &str) -> Result<Option<Map>> {
        era(spec, what, "1985", || {
    json!({"date": "JUL. 4 1985", "time": "PM 3:12", "tick": true, "indicator": "PLAY", "tracking": {"amount":
                  0.3, "speed": 0.18}, "chroma": 9.0, "scanlines": 0.2, "jitter": 1.5, "soft": 2.0, "saturation": 0.7,
                  "noise": 0.06, "switching": 0.7})
        })
    }

    fn defaults() -> Value {
        json!({"date": null, "time": null, "tick": false, "font": null, "corner": "bottom-right", "indicator": "PLAY",
              "color": "#FFFFFF", "size": 0.05, "tracking": 0.3, "chroma": 6.0, "scanlines": 0.15, "jitter": 1.0,
              "soft": 1.2, "saturation": 0.8, "noise": 0.04, "switching": 0.0, "era": null, "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        short(c, "date", 24)?;
        short(c, "time", 24)?;
        c.set("clock", Value::Null);
        if c.flag("tick", "")? {
            if c.is_none("time") {
                return Err(c.fail("tick counts the seconds of the `time`: give the time (\"8:41 PM\")"));
            }
            let t = clock(c.str("time"), &c.at("time"))?;
            c.set("clock", t);
        }
        font(c)?;
        c.one_of("corner", super::digicam::CORNERS)?;
        let v = c.get("indicator");
        let ind = match v.as_str().map(str::to_uppercase) {
            Some(i) if i == "PLAY" || i == "REC" => i.into(),
            Some(i) if i == "NONE" => Value::Null,
            None if v.is_null() || *v == json!(false) => Value::Null,
            _ => return Err(c.fail(format_args!("indicator {} is \"PLAY\", \"REC\" or \"none\"", v.repr()))),
        };
        c.set("indicator", ind);
        c.colour("color")?;
        c.num("size", In(0.005, 0.3))?;
        amount(c, "tracking", "amount", "speed", 0.25)?;
        c.nums(&[("chroma", Ge(0.0)), ("jitter", Ge(0.0)), ("soft", Ge(0.0)), ("noise", Ge(0.0)), ("scanlines", In(0.0, 1.0)), ("saturation", In(0.0, 2.0)),
                 ("switching", In(0.0, 1.0))])?;
        c.seed()
    }
}

impl Plan for Camcorder {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let Film::Any(font) = cx.film(fx) else { return Ok(false) };
        let Some(font) = font.downcast_ref::<Arc<Font>>() else { return Ok(false) };
        let (t, px) = (cx.t(frame), cx.px);
        let strength = fx.share(t);
        if strength <= 0.0 {
            return Ok(true);
        }
        let tag = format!("camcorder-{}-{frame}", fx.index);
        let tape = self.tape(fx, frame, t, cx.size, px);
        let put = |what: &str, v: Vec<f32>| cx.hand(format_args!("{tag}-{what}"), v);
        let noise = match tape.noise {
            None => None,
            Some([(ny, ny_size), (nc, nc_size)]) => Some(post::Noise {
                ny: put("ny", ny)?,
                ny_size,
                nc: put("nc", nc)?,
                nc_size,
                amount: [self.noise as f32, (0.5 * self.noise) as f32],
            }),
        };
        let snow = match tape.snow {
            None => None,
            Some((v, size)) => Some(post::Snow { path: put("snow", v)?, size }),
        };
        out.push(Op::Camcorder(post::Camcorder {
            soft: (self.soft > 0.0).then(|| [self.soft * px, (0.35 * (self.soft * px)).max(0.3)]),
            chroma: (self.chroma > 0.0).then(|| {
                let r = self.chroma * px;
                post::Bleed { n: rint(2.0 * r).max(1.0) as u32, sigma: [(0.5 * r).max(0.3), (0.6 * px).max(0.3)], shift: COLOUR_RUNS * r }
            }),
            saturation: self.saturation as f32,
            noise,
            rows: put("rows", tape.rows.into_flattened())?,
            lines: cx.size[1],
            tear: tape.torn,
            snow,
            inks: lettering::inks(cx, format_args!("{tag}-ink"), self.stamp(fx, t, cx.size, px, font))?,
            strength,
        }));
        Ok(true)
    }

    fn prepare(&self, cx: &Setup, _: &Fx) -> Result<Film> {
        Ok(Film::Any(Box::new(cx.reads.font(self.font.as_deref())?)))
    }

}

#[derive(Debug, Clone, Deserialize)]
pub struct Tracking {
    pub amount: f64,
    pub speed: f64,
}

/// A time of day as it was written: before or after its AM or PM, its hour padded, in capitals.
#[derive(Debug, Clone, Deserialize)]
pub struct Time {
    pub seconds: i64,
    pub ampm: Option<String>,
    pub pad: bool,
    pub upper: bool,
}

fn clock(text: &str, what: &str) -> Result<Value> {
    let read = || {
        let half = |s: &str| matches!(s.to_ascii_uppercase().as_str(), "AM" | "PM");
        let s = text.trim();
        let (pre, s) = match s.get(..2).filter(|h| half(h)) {
            Some(h) => (Some(h), s[2..].trim_start()),
            None => (None, s),
        };
        let (post, s) = match s.len().checked_sub(2).and_then(|n| s.get(n..)).filter(|h| half(h)) {
            Some(h) => (Some(h), s[..s.len() - 2].trim_end()),
            None => (None, s),
        };
        let parts: Vec<&str> = s.split(':').collect();
        let digits = parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_digit()));
        let sized = parts.iter().enumerate().all(|(i, p)| p.len() == 2 || i == 0 && p.len() == 1);
        (digits && sized && matches!(parts.len(), 2 | 3) && (pre.is_none() || post.is_none())).then(|| {
            let n = |i: usize| parts.get(i).and_then(|p| p.parse::<i64>().ok()).unwrap_or(0);
            (pre, post, parts[0], [n(0), n(1), n(2)])
        })
    };
    let Some((pre, post, hh, [mut h, mi, s])) = read() else {
        anyhow::bail!("{what} = {}: expected a time such as \"8:41 PM\", \"PM 8:41\" or \"20:41:07\"", text.repr());
    };
    let half = pre.or(post).map(str::to_ascii_uppercase);
    if mi > 59 || s > 59 || if half.is_some() { !(1..=12).contains(&h) } else { h > 23 } {
        anyhow::bail!("{what} = {}: not a time of day", text.repr());
    }
    if let Some(half) = &half {
        h = h % 12 + if half == "PM" { 12 } else { 0 };
    }
    let ampm = if pre.is_some() { Some("pre") } else { post.map(|_| "post") };
    Ok(json!({"seconds": h * 3600 + mi * 60 + s, "ampm": ampm, "pad": hh.starts_with('0') || half.is_none() && hh.len() == 2,
              "upper": text.to_uppercase() == text}))
}

/// The colour runs this share of `chroma` to the right.
const COLOUR_RUNS: f64 = 0.6;
/// How far a tracking band tears a line sideways at its full amount, px at 1080, and half its height, frame heights.
const TEAR: f64 = 22.0;
const BAND: f64 = 0.07;
/// The tear where the heads switch: its share of the frame's height at the foot, and how far it tears the last line.
const SWITCH_BAND: f64 = 0.022;
const SWITCH_TEAR: f64 = 30.0;
/// The scanlines' period, px at 1080.
const SCANLINE: f64 = 4.0;
/// The stamp from the frame's sides, px at 1080, and the dot it blinks as it records.
const MARGIN: f64 = 0.065 * 1080.0;
const RED: Rgb = [0.95, 0.12, 0.1];

/// Values and their size.
type Sheet = (Vec<f32>, [u32; 2]);

/// What a frame of tape does to the picture: the noise on it (luma, colour), each line's tear, wash, snow and
/// scanline, whether any is torn, and the snow.
struct Tape {
    noise: Option<[Sheet; 2]>,
    rows: Vec<[f32; 4]>,
    torn: bool,
    snow: Option<Sheet>,
}

impl Camcorder {
    fn tape(&self, fx: &Fx, frame: i64, t: f64, [w, h]: [u32; 2], px: f64) -> Tape {
        let mut rng = Rng::new([self.seed, fx.index as i64, 21, frame]);
        let lines = h as usize;
        let noise = (self.noise > 0.0).then(|| {
            let streak = rint(3.0 * px).max(1.0) as u32;
            let y = [(w / streak).max(2), h];
            let c = [(w / (4 * streak)).max(2), (h / 2).max(2)];
            [(rng.standard_normals_f32((y[0] * y[1]) as usize), y), (rng.standard_normals_f32(2 * (c[0] * c[1]) as usize), c)]
        });
        let mut rows = vec![[0.0f32, 0.0, 0.0, 1.0]; lines];
        if self.jitter > 0.0 {
            let k = (self.jitter * px) as f32;
            for (r, v) in rows.iter_mut().zip(np::convolve(&rng.standard_normals(lines), &[1.0 / 3.0; 3], Mode::Same)) {
                r[0] += k * v as f32;
            }
        }
        let mut band = Vec::new();
        if self.tracking.amount > 0.0 {
            let (mid, half) = (self.tracked(fx, t) * f64::from(h), BAND * f64::from(h));
            band = (0..h).map(|y| (self.tracking.amount * (-((f64::from(y) - mid) / half).powi(2)).exp()) as f32).collect();
            let tear = np::convolve(&rng.standard_normals(lines), &[0.5; 2], Mode::Same);
            for ((r, b), v) in rows.iter_mut().zip(&band).zip(tear) {
                r[0] += b * (TEAR * px) as f32 * (v + 0.6) as f32;
            }
        }
        if self.switching > 0.0 {
            let foot = (rint(SWITCH_BAND * f64::from(h)) as usize).max(2);
            let k = (self.switching * SWITCH_TEAR * px) as f32;
            let shaken = rng.standard_normals(foot);
            for ((r, u), v) in rows[lines - foot..].iter_mut().zip(np::linspace(0.0, 1.0, foot)).zip(shaken) {
                r[0] += k * (u as f32).powf(1.5) * (1.0 + 0.35 * v) as f32;
            }
        }
        let snow = band.iter().any(|b| *b > 0.01).then(|| {
            let wide = (w / rint(9.0 * px).max(1.0) as u32).max(2);
            let drops = rng.randoms((wide * h) as usize);
            let lit = drops.chunks_exact(wide as usize).zip(&band).flat_map(|(row, b)| {
                let chance = f64::from(0.45 * b);
                row.iter().map(move |v| f32::from(u8::from(*v < chance)))
            });
            (lit.collect(), [wide, h])
        });
        if snow.is_some() {
            for (r, b) in rows.iter_mut().zip(&band) {
                (r[1], r[2]) = (0.45 * b, (b * 1.6).min(1.0));
            }
        }
        if self.scanlines > 0.0 {
            let (k, period) = (self.scanlines as f32, (SCANLINE * px) as f32);
            for (y, r) in rows.iter_mut().enumerate() {
                r[3] = 1.0 - k * (0.5 - 0.5 * (std::f64::consts::TAU as f32 * y as f32 / period).cos());
            }
        }
        let torn = rows.iter().any(|r| r[0].abs() > 0.01);
        Tape { noise, rows, torn, snow }
    }

    /// Where the tracking band's middle is, frame heights: it climbs the frame and comes back at its foot.
    fn tracked(&self, fx: &Fx, t: f64) -> f64 {
        let span = 1.0 + 4.0 * BAND;
        let u = np::py_mod(self.tracking.speed * (t - fx.from) + 0.37 + 0.13 * self.seed as f64, span) / span;
        1.0 + 2.0 * BAND - u * span
    }

    /// The date, the clock and what the machine is doing, in the frame's corners.
    fn stamp(&self, fx: &Fx, t: f64, [w, h]: [u32; 2], px: f64, font: &Arc<Font>) -> Vec<Cover> {
        let (w, h) = (f64::from(w), f64::from(h));
        let cap = self.size * 1080.0 * px;
        let em = lettering::em_of(font, np::py_round(cap, 1));
        let edge = rint(0.08 * cap).max(1.0) as i64;
        let mut on = Stamp { shadow: rint(0.07 * cap).max(1.0) as i64, inks: Vec::new() };
        let margin = MARGIN * px;
        let (right, bottom) = (self.corner.ends_with("right"), self.corner.starts_with("bottom"));
        let time = self.clock.as_ref().map(|c| c.at(t - fx.from)).or_else(|| self.time.clone());
        let lines: Vec<String> = [time, self.date.clone()].into_iter().flatten().filter(|l| !l.is_empty()).collect();
        for (i, text) in lines.iter().enumerate() {
            let line = lettering::line(font, text, em, edge);
            let base = match bottom {
                true => h - margin - (lines.len() - 1 - i) as f64 * 1.45 * cap,
                false => margin + cap + i as f64 * 1.45 * cap,
            };
            on.put(&line, if right { w - margin - line.length } else { margin }, base, self.color);
        }
        let Some(doing) = self.indicator.as_deref() else { return on.inks };
        let word = (lettering::line(font, doing, em, edge), Some(self.color));
        let blinks = np::py_mod(t - fx.from, 1.0) < 0.5;
        let items = match doing {
            "PLAY" => [word, (mark(true, rint(cap), edge), Some(self.color))],
            _ => [(mark(false, rint(cap), edge), blinks.then_some(RED)), word],
        };
        let gap = 0.4 * cap;
        let mut x = match self.corner == "top-left" {
            true => w - margin - (items[0].0.length + items[1].0.length + gap),
            false => margin,
        };
        for (item, color) in &items {
            if let Some(color) = color {
                on.put(item, x, margin + cap, *color);
            }
            x += item.length + gap;
        }
        on.inks
    }
}

struct Stamp {
    shadow: i64,
    inks: Vec<Cover>,
}

impl Stamp {
    /// A line with its shadow and its dark rim.
    fn put(&mut self, l: &Line, x: f64, base: f64, color: Rgb) {
        let at = [round(x - l.pen[0] as f64), round(base - l.pen[1] as f64)];
        let mut lay = |px: &[f32], by: i64, color: Rgb, alpha: f64| {
            self.inks.push(Cover { size: l.size, px: px.to_vec(), at: at.map(|v| v + by), color, alpha });
        };
        lay(&l.rim, self.shadow, [0.0; 3], 0.45);
        lay(&l.rim, 0, [0.02, 0.02, 0.03], 0.8);
        lay(&l.fill, 0, color, 1.0);
    }
}

/// The triangle of a tape that plays, or the dot of one that records, `cap` px high, and the same grown by `edge`.
fn mark(plays: bool, cap: f64, edge: i64) -> Line {
    const FINE: usize = 4;
    let wide = if plays { 0.8 * cap } else { 0.78 * cap };
    let size = [wide, cap].map(|v| v.ceil() as usize + 2 * edge as usize + 6);
    let (x0, base) = ((edge + 3) as f64, (edge + 3) as f64 + cap);
    let corners = [[x0, base - cap], [x0 + wide, base - cap / 2.0], [x0, base]];
    let out = |x: f64, y: f64| {
        if !plays {
            return (x - (x0 + wide / 2.0)).hypot(y - (base - cap / 2.0)) - wide / 2.0;
        }
        // how far outside a side, or from the nearest corner's reach of it
        let (mut inside, mut near) = (true, f64::INFINITY);
        for i in 0..3 {
            let (a, b) = (corners[i], corners[(i + 1) % 3]);
            let (d, p) = ([b[0] - a[0], b[1] - a[1]], [x - a[0], y - a[1]]);
            let u = ((p[0] * d[0] + p[1] * d[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
            near = near.min((p[0] - d[0] * u).hypot(p[1] - d[1] * u));
            inside &= d[0] * p[1] - d[1] * p[0] >= 0.0;
        }
        if inside { -near } else { near }
    };
    let cover = |grow: f64| {
        let fine = |i: usize, k: usize| i as f64 + (k as f64 + 0.5) / FINE as f64;
        let at = |x: usize, y: usize| {
            let hits = (0..FINE * FINE).filter(|k| out(fine(x, k % FINE), fine(y, k / FINE)) <= grow).count();
            hits as f32 / (FINE * FINE) as f32
        };
        (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| (x, y))).map(|(x, y)| at(x, y)).collect()
    };
    Line { size, fill: cover(0.0), rim: cover(edge as f64), pen: [edge + 3, round(base)], length: wide }
}

impl Time {
    /// What the clock shows `after` seconds.
    fn at(&self, after: f64) -> String {
        let s = (self.seconds + (after + 1e-9).floor() as i64).rem_euclid(86400);
        let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
        let hour = |h: i64| if self.pad { format!("{h:02}:{m:02}") } else { format!("{h}:{m:02}") };
        let Some(side) = &self.ampm else { return format!("{}:{s:02}", hour(h)) };
        let half = match (h >= 12, self.upper) {
            (true, true) => "PM",
            (true, false) => "pm",
            (false, true) => "AM",
            (false, false) => "am",
        };
        let hm = hour(if h % 12 == 0 { 12 } else { h % 12 });
        if side == "pre" { format!("{half} {hm}:{s:02}") } else { format!("{hm}:{s:02} {half}") }
    }
}
