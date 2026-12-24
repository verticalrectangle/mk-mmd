//! Kinetic type (docs/design.md: Text): surface frames, alignment words, number formats, the strings a keyed number will ever
//! show, the typewriter's keys and the character count they stand for, blink and flicker keys, and the layout (size, fit,
//! alignment) of a measured string block on a panel. Only the ink of strings is measured elsewhere; everything else is
//! decided here.
//!
//! The frame of a surface, keys and strings grade A; sizes within 1e-9 of the Python.

use super::{Keys, number};
use crate::pyjson::Repr;
use crate::rng::Rng;
use crate::{exact, np, palette};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use toml::{Table, Value};

// -------------------------------------------------------------------------------------------------------- frames
fn unit(v: [f64; 3]) -> Result<[f64; 3]> {
    let n = exact::norm(&v);
    if n < 1e-12 {
        bail!("zero-length direction");
    }
    Ok(v.map(|x| x / n))
}

/// m a text stands in front of its surface unless it says otherwise.
pub const LIFT: f64 = 0.002;

/// The frame of a text on a card's surface ([`surface_matrix`]); on its `back`, the text faces the other way.
pub fn on_surface(center: [f64; 3], normal: [f64; 3], up: [f64; 3], back: bool, lift: f64) -> Result<[[f64; 4]; 4]> {
    surface_matrix(center, if back { normal.map(|v| -v) } else { normal }, up, lift)
}

/// The frame of a surface (the card's use.surface convention) as rows: x = right = up x normal (what a viewer in front of the
/// surface sees to the right), y = up, z = normal (out of the surface), origin at `center` + `lift` along the normal. `up`
/// need not be perpendicular to `normal`; when it is parallel to it (a panel facing straight up with the default hint) +Y
/// stands in.
pub fn surface_matrix(center: [f64; 3], normal: [f64; 3], up: [f64; 3], lift: f64) -> Result<[[f64; 4]; 4]> {
    let n = unit(normal)?;
    let square = |u: [f64; 3]| {
        let d = exact::dot(&u, &n);
        std::array::from_fn(|k| u[k] - n[k] * d)
    };
    let mut u: [f64; 3] = square(up);
    if exact::norm(&u) < 1e-6 {
        u = square(if n[2].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] });
    }
    let u = unit(u)?;
    let x = [u[1] * n[2] - u[2] * n[1], u[2] * n[0] - u[0] * n[2], u[0] * n[1] - u[1] * n[0]];
    let row = |k: usize| [x[k], u[k], n[k], center[k] + n[k] * lift];
    Ok([row(0), row(1), row(2), [0.0, 0.0, 0.0, 1.0]])
}

// ----------------------------------------------------------------------------------------------------- alignment
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Valign {
    Top,
    Middle,
    Bottom,
}

/// The two ways a text is aligned, from `align` and `valign`. `align` may carry both words ("left top", "center middle",
/// ["right", "bottom"], either order); a single word sets one axis. "center" is the horizontal centre, or the vertical one
/// when the horizontal word is already given. Defaults: center, middle.
pub fn parse_align(align: Option<&Value>, valign: Option<&Value>) -> Result<(Align, Valign)> {
    let mut words: Vec<String> = Vec::new();
    for src in [align, valign].into_iter().flatten() {
        match src {
            Value::String(s) => {
                let split = |c: char| c.is_whitespace() || matches!(c, ',' | '/' | '+');
                words.extend(s.trim().to_lowercase().split(split).map(String::from));
            }
            Value::Array(a) => {
                let word = |w: &Value| w.as_str().map_or_else(|| w.repr(), String::from).trim().to_lowercase();
                words.extend(a.iter().map(word));
            }
            v => bail!("align {}: words, or a list of them", v.repr()),
        }
    }
    let (mut h, mut v, mut centres) = (None, None, 0);
    for w in words.iter().filter(|w| !w.is_empty()) {
        match w.as_str() {
            "left" | "right" => {
                let to = if w == "left" { Align::Left } else { Align::Right };
                if h.replace(to).is_some_and(|h| h != to) {
                    bail!("align {}: two horizontal words", align.repr());
                }
            }
            "top" | "middle" | "bottom" => {
                let to = match w.as_str() {
                    "top" => Valign::Top,
                    "middle" => Valign::Middle,
                    _ => Valign::Bottom,
                };
                if v.replace(to).is_some_and(|v| v != to) {
                    bail!("align {}: two vertical words", align.repr());
                }
            }
            "center" | "centre" => centres += 1,
            _ => bail!("align word {}: use left | center | right and top | middle | bottom", w.repr()),
        }
    }
    for _ in 0..centres {
        if h.is_none() {
            h = Some(Align::Center);
        } else if v.is_none() {
            v = Some(Valign::Middle);
        }
    }
    Ok((h.unwrap_or(Align::Center), v.unwrap_or(Valign::Middle)))
}

// ------------------------------------------------------------------------------------------------------- numbers
/// A number format the text's shader can reproduce: literal prefix, one number with `decimals` digits after the point (padded
/// to `width`, with zeros or spaces), literal suffix.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumberFormat {
    pub prefix: String,
    pub suffix: String,
    pub decimals: usize,
    pub width: usize,
    pub zeros: bool,
}

impl NumberFormat {
    pub fn format(&self, v: f64) -> String {
        let s = format!("{v:.*}", self.decimals);
        let s = match s.strip_prefix('-') {
            Some(rest) if rest.bytes().all(|b| b == b'0' || b == b'.') => rest,
            _ => &s,
        };
        let (prefix, suffix, width) = (&self.prefix, &self.suffix, self.width);
        match s.strip_prefix('-') {
            Some(rest) if self.zeros => format!("{prefix}-{rest:0>w$}{suffix}", w = width.saturating_sub(1)),
            _ if self.zeros => format!("{prefix}{s:0>width$}{suffix}"),
            _ => format!("{prefix}{s:>width$}{suffix}"),
        }
    }
}

/// A format such as "{:.0f}", "{:.1f} MPH", "{:03d}", "{:4.0f}": text, one `{:[0][width][.precision][f|d]}` field, text.
/// Anything else (other types, signs, alignment, several fields) cannot be rebuilt by the shader and is an error.
pub fn parse_format(fmt: &str) -> Result<NumberFormat> {
    let bad = || {
        anyhow!("format {}: use literal text around one field like {{:.0f}}, {{:.1f}}, {{:03d}} or {{:4.0f}}", fmt.repr())
    };
    let (prefix, rest) = fmt.split_once("{:").ok_or_else(bad)?;
    let (field, suffix) = rest.split_once('}').ok_or_else(bad)?;
    if [prefix, suffix].iter().any(|s| s.contains(['{', '}'])) {
        return Err(bad());
    }
    let digits = |s: &str| s.len() - s.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let zeros = field.starts_with('0');
    let field = &field[zeros as usize..];
    let (width, field) = field.split_at(digits(field));
    let (precision, kind) = match field.strip_prefix('.') {
        Some(f) => {
            let (p, kind) = f.split_at(digits(f));
            (Some(p), kind)
        }
        None => (None, field),
    };
    let said = !width.is_empty() || precision.is_some() || !kind.is_empty();
    if width.starts_with('0') || precision == Some("") || !matches!(kind, "" | "f" | "d") || !said {
        return Err(bad());
    }
    if kind == "d" && precision.is_some() {
        bail!("format {}: d takes no precision", fmt.repr());
    }
    let count = |s: &str| if s.is_empty() { Ok(0) } else { s.parse().map_err(|_| bad()) };
    Ok(NumberFormat {
        prefix: prefix.into(),
        suffix: suffix.into(),
        decimals: count(precision.unwrap_or(""))?,
        width: count(width)?,
        zeros,
    })
}

/// `n` items spread evenly over a list (all of them when it is shorter), first and last included.
fn spread<'a>(items: &[&'a String], n: usize) -> Vec<&'a String> {
    if items.len() <= n {
        return items.to_vec();
    }
    let at = np::linspace(0.0, (items.len() - 1) as f64, n);
    at.into_iter().map(|i| items[np::rint(i) as usize]).collect()
}

/// Every distinct string a number sweeping from `lo` to `hi` can show, to measure the widest: all of them when there are at
/// most `limit` (48), else the longest ones and an even spread over the sweep.
pub fn candidate_strings(lo: f64, hi: f64, nf: &NumberFormat, limit: usize) -> Vec<String> {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    let step = 10f64.powi(-(nf.decimals as i32));
    let (k0, k1) = ((lo / step - 1e-9).ceil() as i64, (hi / step + 1e-9).floor() as i64);
    let sweep = if k1 < k0 {
        Vec::new()
    } else if k1 - k0 > 4000 {
        np::linspace(lo, hi, 4001)
    } else {
        (k0..=k1).map(|k| k as f64 * step).collect()
    };
    let mut seen = HashSet::new();
    let shown = [lo, hi].into_iter().chain(sweep).map(|v| nf.format(v));
    let mut out: Vec<String> = shown.filter(|s| seen.insert(s.clone())).collect();
    if out.len() > limit {
        let long = |s: &String| s.chars().count();
        let longest = out.iter().map(long).max().unwrap();
        let widest: Vec<&String> = out.iter().filter(|s| long(s) == longest).collect();
        let mut keep: HashSet<String> = spread(&widest, limit / 2).into_iter().cloned().collect();
        keep.extend(spread(&out.iter().collect::<Vec<_>>(), limit - limit / 2).into_iter().cloned());
        out.retain(|s| keep.contains(s));
    }
    out
}

/// The unlit-segments string of a display: every letter and digit becomes 8 (all segments), the rest stays.
pub fn ghost_string(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() { '8' } else { c }).collect()
}

/// The colour of the unlit segments of a display: the lit colour pulled toward the palette's muted grey (0.5 of the way), so
/// the segments that are off are darker and less saturated than the ones that are on.
pub fn ghost_colour(lit: &str, muted: &str, share: f64) -> Result<String> {
    palette::mix(lit, muted, share)
}

/// Emission, as a share of a lit emission, that shows at `share` of the lit brightness once the view transform has encoded it
/// (about a 2.2 gamma: segments with 8 % of the emission are not 8 % as bright to the eye, they are about 30 %). 1 -> 1, 0.08
/// -> 0.004.
pub fn display_share(share: f64) -> Result<f64> {
    if !(0.0..=1.0).contains(&share) {
        bail!("a brightness share must be in [0, 1]");
    }
    Ok(share.powf(2.2))
}

// ---------------------------------------------------------------------------------------------------- typewriter
/// The reveal ramp (linear keys). Below 0: nothing is typed yet; in 0..=1: character k (from 0) of n appears at k / (n - 1),
/// so the first one comes at `from` and the last at `to`.
pub fn reveal_keys(from: f64, to: f64, fps: f64) -> Result<Keys> {
    if !(to > from) {
        bail!("reveal: `to` must be later than `from`");
    }
    Ok(vec![(from - 1.0 / fps, -1.0), (from, 0.0), (to, 1.0)])
}

/// Characters shown at ramp value `r` of `n`: what the shader computes.
pub fn reveal_count(r: f64, n: usize) -> usize {
    if r < -1e-6 || n == 0 {
        return 0;
    }
    ((r.max(0.0) * (n - 1) as f64 + 1e-5).floor() as usize + 1).min(n)
}

// ------------------------------------------------------------------------------------------------ blink, flicker
fn or(t: &Table, what: &str, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| number(v).ok_or_else(|| anyhow!("{what} {key} = {}: a number", v.repr())))
}

fn window(spec: &Table, what: &str, lo: f64, hi: f64) -> Result<(f64, f64)> {
    let (a, b) = (or(spec, what, "from", lo)?, or(spec, what, "to", hi)?);
    if !(b > a) {
        bail!("`to` must be later than `from`");
    }
    Ok((a, b))
}

/// Piecewise-constant gain of a blinking light: on for `duty` of every `period` seconds (from `phase`), `low` otherwise, only
/// between `from` and `to` (else `lo..hi`, the clip); on outside.
pub fn blink_keys(spec: &Table, lo: f64, hi: f64) -> Result<Keys> {
    let n = |key: &str, default: f64| or(spec, "blink", key, default);
    let (period, duty, low, phase) = (n("period", 1.0)?, n("duty", 0.5)?, n("low", 0.0)?, n("phase", 0.0)?);
    if period <= 0.0 || !(duty > 0.0 && duty <= 1.0) {
        bail!("blink: period > 0 and 0 < duty <= 1");
    }
    let (a, b) = window(spec, "blink", lo, hi)?;
    let mut keys = vec![(a - 1e-4, 1.0)];
    let mut t = a + phase;
    while t < b {
        keys.push((t.max(a), 1.0));
        if duty < 1.0 && t + duty * period < b {
            keys.push((t + duty * period, low));
        }
        t += period;
    }
    keys.push((b, 1.0));
    Ok(dedupe(keys))
}

/// Piecewise-constant gain of a failing tube: every 1/`rate` s a new level, mostly near 1 with random dips of depth up to
/// `amount` (a share `dips` of the steps), only between `from` and `to`; 1 outside.
pub fn flicker_keys(spec: &Table, lo: f64, hi: f64) -> Result<Keys> {
    let n = |key: &str, default: f64| or(spec, "flicker", key, default);
    let (amount, rate, dips, seed) = (n("amount", 0.5)?, n("rate", 12.0)?, n("dips", 0.25)?, n("seed", 1.0)? as u64);
    if !(0.0..=1.0).contains(&amount) || rate <= 0.0 || !(0.0..=1.0).contains(&dips) {
        bail!("flicker: 0 <= amount <= 1, rate > 0, 0 <= dips <= 1");
    }
    let (a, b) = window(spec, "flicker", lo, hi)?;
    let mut rng = Rng::new(seed);
    let steps = (((b - a) * rate).ceil() as i64).max(1) as usize;
    let [dip, depth, jitter] = [(); 3].map(|_| rng.randoms(steps));
    let mut keys = vec![(a - 1e-4, 1.0)];
    keys.extend((0..steps).map(|i| {
        let gain = if dip[i] < dips {
            1.0 - amount * (0.3 + 0.7 * depth[i])
        } else {
            1.0 - 0.06 * amount * jitter[i]
        };
        (a + i as f64 / rate, gain)
    }));
    keys.push((b, 1.0));
    Ok(dedupe(keys))
}

fn dedupe(keys: Keys) -> Keys {
    let mut out: Keys = Vec::with_capacity(keys.len());
    for k in keys {
        match out.last_mut() {
            Some(last) if (last.0 - k.0).abs() < 1e-9 => *last = k,
            Some(last) if (last.1 - k.1).abs() < 1e-9 => {}
            _ => out.push(k),
        }
    }
    out
}

/// The product of two piecewise-constant gains (the value before the first key is its first).
pub fn product_keys(a: &[(f64, f64)], b: &[(f64, f64)]) -> Keys {
    let mut ts: Vec<f64> = a.iter().chain(b).map(|k| k.0).collect();
    ts.sort_by(|a, b| np::order(*a, *b));
    ts.dedup();
    let at = |keys: &[(f64, f64)], t: f64| keys.iter().rev().find(|k| k.0 <= t + 1e-12).unwrap_or(&keys[0]).1;
    dedupe(ts.into_iter().map(|t| (t, at(a, t) * at(b, t))).collect())
}

// -------------------------------------------------------------------------------------------------------- layout
/// A string block on its panel (metres).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Layout {
    /// the font's size
    pub em: f64,
    /// translation of the string block in the text frame
    pub tx: f64,
    pub ty: f64,
    /// resulting cap height
    pub cap: f64,
    /// width and height of the reference string's ink
    pub ink: [f64; 2],
    /// the region text is aligned in (panel x fit)
    pub usable: [f64; 2],
    /// the ink lies inside the panel (when the panel is known)
    pub fits: bool,
}

/// What a string block is set on, and how.
#[derive(Clone, Copy, Debug)]
pub struct Setting {
    /// width and height (m), or none for free text anchored at the origin
    pub panel: Option<[f64; 2]>,
    /// cap height (m)
    pub size: Option<f64>,
    /// share of the panel the ink may fill (also the margin of the region text is aligned in). With both, `size` is the
    /// largest cap height `fit` allows; with neither, `default_fit`
    pub fit: Option<f64>,
    pub align: Align,
    pub valign: Valign,
    pub offset: [f64; 2],
    pub default_fit: f64,
}

impl Default for Setting {
    fn default() -> Self {
        Setting {
            panel: None,
            size: None,
            fit: None,
            align: Align::Center,
            valign: Valign::Middle,
            offset: [0.0; 2],
            default_fit: 0.9,
        }
    }
}

/// Sizes and places a string block on a panel. `ink`: (x0, y0, x1, y1) of the widest / tallest string the text ever shows, at
/// em size 1 and with its alignment already applied (so the box carries its own origin); `cap_ratio`: cap height of the font
/// per em. The text frame has its origin at the panel's centre, x right, y up.
pub fn plan_layout([x0, y0, x1, y1]: [f64; 4], cap_ratio: f64, s: &Setting) -> Result<Layout> {
    let (rw, rh) = (x1 - x0, y1 - y0);
    if !(rw > 0.0 || rh > 0.0) {
        bail!("nothing to draw (the text has no ink)");
    }
    if cap_ratio <= 0.0 {
        bail!("the font has no capital height");
    }
    let [pw, ph] = s.panel.unwrap_or([0.0; 2]);
    let f = s.fit.unwrap_or(s.default_fit);
    if !(f > 0.0 && f <= 1.0) {
        bail!("fit must be in (0, 1]");
    }
    let (aw, ah) = (pw * f, ph * f);
    let mut em_fit = f64::INFINITY;
    if aw > 0.0 && rw > 0.0 {
        em_fit = em_fit.min(aw / rw);
    }
    if ah > 0.0 && rh > 0.0 {
        em_fit = em_fit.min(ah / rh);
    }
    let em = match s.size {
        Some(size) if size > 0.0 => {
            let em = size / cap_ratio;
            if s.fit.is_some() { em.min(em_fit) } else { em }
        }
        Some(_) => bail!("size must be positive"),
        None if em_fit.is_infinite() => {
            bail!("give `size` (cap height, m) or a panel to fit the text in (`on`, or `box`)")
        }
        None => em_fit,
    };
    let (ax, tx) = match s.align {
        Align::Left => (x0, -aw / 2.0),
        Align::Center => ((x0 + x1) / 2.0, 0.0),
        Align::Right => (x1, aw / 2.0),
    };
    let (ay, ty) = match s.valign {
        Valign::Bottom => (y0, -ah / 2.0),
        Valign::Middle => ((y0 + y1) / 2.0, 0.0),
        Valign::Top => (y1, ah / 2.0),
    };
    let ink = [rw * em, rh * em];
    let inside = |ink: f64, side: f64| side <= 0.0 || ink <= side * (1.0 + 1e-9);
    Ok(Layout {
        em,
        tx: tx - ax * em + s.offset[0],
        ty: ty - ay * em + s.offset[1],
        cap: cap_ratio * em,
        ink,
        usable: [aw, ah],
        fits: inside(ink[0], pw) && inside(ink[1], ph),
    })
}
