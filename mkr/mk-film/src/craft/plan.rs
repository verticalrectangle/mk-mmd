//! One craft `[[text]]` as one output shows it: its units chosen and timed, where they stand, and how each moves on every
//! frame. Lengths are frame heights, times clip seconds, frames counted from the clip's first. A unit is one rigid piece:
//! its letters keep their places while it arrives, sits and leaves. Grade A.

use anyhow::{Result, anyhow, bail};
use mk_base::palette::Palette;
use mk_base::pyjson::{Repr, g, sorted};
use mk_base::table::truthy;
use mk_base::text::screen;
use mk_base::text::wordtype::{Word, cut_frame, h01, landing_frame, select};
use mkr_post::fx::craft::Peel;
use toml::{Table, Value};

use super::spec::{Leave, Spec, craft_spec, extra, leave_spec, num, pair, rows};

const ENTRY_KEYS: [&str; 16] = [
    "name", "screen", "at", "box", "size", "fit", "align", "offset", "font", "craft", "under", "lyrics", "aspect", "extends", "abstract",
    "lead",
];
const LYRICS_KEYS: [&str; 10] = ["timeline", "line", "words", "case", "clean", "units", "to", "leave", "gap", "stagger"];
const UNIT_KEYS: [&str; 10] = ["words", "t", "at", "tilt", "scale", "to", "leave", "shift", "rows", "late"];
/// s: a unit timed by hand further than this after its first word is sung is refused.
const LATE: f64 = 0.25;
/// s: every unit is on screen this much before its sung moment.
const LEAD: f64 = 0.08;
/// Capitals between stacked units, and the share of the panel they may fill.
const ROW_GAP: f64 = 0.35;
const FIT: f64 = 0.9;
/// The capitals' height where nothing says it, frame heights.
pub const CAP: f64 = 0.06;

/// Where an entry's type goes among the frame effects.
#[derive(Clone, Debug, PartialEq)]
pub enum Under {
    /// Over them all, with the screen type.
    No,
    All,
    /// Just before the `[[fx]]` of this name.
    Fx(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug)]
pub struct Unit {
    pub words: Vec<Word>,
    pub t: f64,
    pub to: f64,
    pub leave: Leave,
    pub leave_frame: i64,
    /// The frame it is off screen from.
    pub gone: i64,
    pub at: Option<[f64; 2]>,
    /// Degrees counter-clockwise.
    pub tilt: f64,
    pub scale: f64,
    pub shift: f64,
    pub rows: usize,
    pub seed: i64,
    /// The first frame it is at rest, and the first it is on screen (below 0: it lands in the clip's first frames).
    pub contact: i64,
    pub land: i64,
    /// When a pen or a brush starts and ends each word, seconds.
    pub pen: Option<Vec<[f64; 2]>>,
    /// Its middle (from the picture's, y up) and its size, once laid out.
    pub center: [f64; 2],
    pub dims: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub name: String,
    pub craft: Spec,
    pub under: Under,
    pub font: Option<String>,
    pub units: Vec<Unit>,
    /// The panel's middle and its size.
    pub panel: ([f64; 2], [f64; 2]),
    pub size: Option<f64>,
    pub fit: f64,
    pub align: Align,
    pub offset: [f64; 2],
    pub gap: f64,
    pub stagger: f64,
    /// The capitals' height, once laid out.
    pub cap: f64,
}

/// How a unit stands on a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub center: [f64; 2],
    pub rot: f64,
    pub scale: [f64; 2],
    pub alpha: f64,
    /// How far above the paper it is, 0..1: what carries its shadow out.
    pub lift: f64,
    /// How far its ink is laid: words whole and the share of the next.
    pub reveal: f64,
    pub peel: Option<Peel>,
    pub wipe: Option<f64>,
}

fn ease_io(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn sstep(a: f64, b: f64, x: f64) -> f64 {
    ease_io((x - a) / (b - a))
}

/// A damped spring let go of `a` away.
fn spring(t: f64, a: f64, td: f64, tp: f64) -> f64 {
    if t >= 0.0 { a * (-t / td).exp() * (2.0 * std::f64::consts::PI * t / tp).cos() } else { a }
}

/// A frame of `seconds`, whole and at least one.
fn frames(seconds: f64, fps: f64) -> i64 {
    ((seconds * fps).ceil() as i64).max(1)
}

/// What a unit says of itself, before it is timed.
struct Asked<'a> {
    said: &'a Table,
    /// The first and the last of its words.
    words: [i64; 2],
    what: String,
}

impl Plan {
    /// The entry `spec` of an output of `size` px, its words from the timeline `tl`.
    pub fn new(spec: &Table, tl: &serde_json::Value, palette: &Palette, fps: f64, size: [u32; 2]) -> Result<Plan> {
        let name = spec.get("name").and_then(Value::as_str).unwrap_or("?").to_owned();
        let what = format!("text {}", name.repr());
        if let Some(bad) = extra(spec, &ENTRY_KEYS) {
            bail!("{what}: unknown keys {bad} for craft type (known: {})", sorted(ENTRY_KEYS));
        }
        let craft = craft_spec(spec.get("craft"), palette, &what)?;
        let under = match spec.get("under") {
            None | Some(Value::Boolean(false)) => Under::No,
            Some(Value::Boolean(true)) => Under::All,
            Some(Value::String(s)) if !s.trim().is_empty() => Under::Fx(s.clone()),
            Some(v) => bail!(
                "{what}: under = {}: true (laid on before every [[fx]], which act on it), false (over them) or the `name` of the [[fx]] it \
                 is laid just before",
                v.repr()
            ),
        };
        let band = screen::screen(spec).map_err(|e| anyhow!("{what}: {e}"))?;
        let band = band.ok_or_else(|| anyhow!("{what}: craft type is laid on the picture: give it `screen` (true or a band)"))?;
        let two = |key: &str| spec.get(key).map(|v| pair(v, format_args!("{what} {key}"))).transpose();
        let panel = screen::panel(&band, size.map(f64::from), two("at")?, two("box")?);
        let Some(lyr) = spec.get("lyrics").and_then(Value::as_table) else {
            bail!("{what}: craft type sets sung words: give `lyrics = {{timeline, line, units, ...}}`");
        };
        if let Some(bad) = extra(lyr, &LYRICS_KEYS) {
            bail!("{what}: unknown lyrics keys {bad} for craft type (known: {})", sorted(LYRICS_KEYS));
        }
        if !lyr.contains_key("line") {
            bail!("{what}: lyrics.line (one line of the timeline) is required");
        }
        let mut asked: Table = ["line", "words", "case", "clean"].iter().filter_map(|k| Some(((*k).to_owned(), lyr.get(*k)?.clone()))).collect();
        asked.entry("case").or_insert_with(|| Value::from(craft.case));
        let words = select(tl, &asked, fps).map_err(|e| anyhow!("{what}: {e}"))?;
        let to = match lyr.get("to") {
            Some(v) => num(v, format_args!("{what} lyrics.to"), Some(0.0), None)?,
            None => words.iter().map(|w| w.end).fold(f64::MIN, f64::max),
        };
        let leave = leave_spec(lyr.get("leave"), &format!("{what} lyrics.leave"))?;
        let mut units = units(lyr.get("units"), &words, (to, leave), fps, &what, &craft)?;
        let lead = spec.get("lead").map_or(Ok(LEAD), |v| num(v, format_args!("{what} lead"), Some(0.0), Some(2.0)))?;
        let painted = craft.kind == "brush";
        for (k, u) in units.iter_mut().enumerate() {
            let style = match u.leave {
                Leave::Peel { .. } if painted => Some(("peel", "stickers and tape, not paint (use drop or wipe)")),
                Leave::Wipe { .. } if !painted => Some(("wipe", "paint (brush)")),
                _ => None,
            };
            if let Some((style, on)) = style {
                bail!("{what}: unit {}: leave = {} is for {on}", k + 1, style.repr());
            }
            u.time(&craft, lead, fps);
            if u.leave_frame <= u.contact {
                bail!("{what}: unit {} leaves (to = {} s) before it lands ({} s)", k + 1, g(u.to), g(u.t));
            }
        }
        let or = |t: &Table, key: &str, name: &str, default: f64, lo: f64, hi: f64| {
            t.get(key).map_or(Ok(default), |v| num(v, format_args!("{what} {name}"), Some(lo), Some(hi)))
        };
        let size = spec.get("size").map(|v| num(v, format_args!("{what} size"), Some(1e-4), Some(1.0))).transpose()?;
        let fit = or(spec, "fit", "fit", FIT, 0.05, 1.0)?;
        let align = match spec.get("align").map_or(Some("center"), Value::as_str) {
            Some("left") => Align::Left,
            Some("center") => Align::Center,
            Some("right") => Align::Right,
            _ => bail!("{what}: align is left, center or right"),
        };
        let offset = two("offset")?.unwrap_or_default();
        let gap = or(lyr, "gap", "lyrics.gap", ROW_GAP, 0.0, 5.0)?;
        let stagger = or(lyr, "stagger", "lyrics.stagger", 0.0, -5.0, 5.0)?;
        let font = spec.get("font").filter(|v| truthy(v)).map(|v| v.as_str().map_or_else(|| v.repr(), str::to_owned));
        Ok(Plan { name, craft, under, font, units, panel, size, fit, align, offset, gap, stagger, cap: 0.0 })
    }

    /// Where each unit stands, from its size at rest with capitals 1 tall. The capitals are `size` tall, or as large as the
    /// stacked units fit their share of the panel. A unit with its own `at` stands there.
    pub fn layout(&mut self, sizes: &[[f64; 2]]) {
        let (([pu, pv], [pw, ph]), gap) = (self.panel, self.gap);
        let stacked: Vec<usize> = (0..self.units.len()).filter(|k| self.units[*k].at.is_none()).collect();
        let n = stacked.len() as f64;
        let tall = stacked.iter().map(|k| sizes[*k][1] * self.units[*k].scale).sum::<f64>();
        let cap = if stacked.is_empty() {
            self.size.unwrap_or(CAP)
        } else {
            let wide = stacked.iter().map(|k| sizes[*k][0] * self.units[*k].scale + self.stagger.abs() + self.units[*k].shift.abs());
            let wide = wide.fold(f64::MIN, f64::max);
            let fits = (self.fit * pw / wide.max(1e-9)).min(self.fit * ph / (tall + gap * (n - 1.0)).max(1e-9));
            self.size.map_or(fits, |s| s.min(fits))
        };
        self.cap = cap;
        let [ox, oy] = self.offset;
        let mut y = pv + 0.5 * (tall * cap + gap * cap * (n - 1.0));
        for (j, k) in stacked.iter().enumerate() {
            let u = &mut self.units[*k];
            let [w, h] = sizes[*k].map(|v| v * u.scale * cap);
            let side = if stacked.len() < 2 { 0.0 } else if j % 2 == 1 { 1.0 } else { -1.0 };
            let x = match self.align {
                Align::Left => pu - 0.5 * pw * self.fit + 0.5 * w,
                Align::Center => pu,
                Align::Right => pu + 0.5 * pw * self.fit - 0.5 * w,
            } + (self.stagger * side + u.shift) * cap;
            (u.center, u.dims) = ([x + ox, y - 0.5 * h + oy], [w, h]);
            y -= h + gap * cap;
        }
        for (u, size) in self.units.iter_mut().zip(sizes) {
            if let Some([x, y]) = u.at {
                (u.center, u.dims) = ([x + ox, y + oy], size.map(|v| v * u.scale * cap));
            }
        }
    }
}

/// The units of a selection: the whole line, each word, or the chunks asked for. Words no chunk takes are not shown.
fn units(v: Option<&Value>, words: &[Word], (to, leave): (f64, Leave), fps: f64, what: &str, craft: &Spec) -> Result<Vec<Unit>> {
    let none = Table::new();
    let named = |k: usize| format!("{what} lyrics.units[{k}]");
    let whole = |k: usize, a: &Word, b: &Word| Asked { said: &none, words: [a.index, b.index], what: named(k) };
    let chunks = v.and_then(Value::as_array).filter(|a| !a.is_empty() && a.iter().all(Value::is_table));
    let asked: Vec<Asked> = match (v.map_or(Some("line"), Value::as_str), chunks) {
        (Some("line"), _) => words.first().zip(words.last()).map(|(a, b)| whole(0, a, b)).into_iter().collect(),
        (Some("words"), _) => words.iter().enumerate().map(|(k, w)| whole(k, w, w)).collect(),
        (_, Some(chunks)) => chunks.iter().filter_map(Value::as_table).enumerate().map(|(k, said)| chunk(said, named(k))).collect::<Result<_>>()?,
        _ => bail!("{what}: lyrics.units = {}: \"line\", \"words\" or [{{words = [i, j], t, ...}}, ...]", v.repr()),
    };
    let mut taken: Vec<i64> = Vec::new();
    let mut out = Vec::with_capacity(asked.len());
    for (k, Asked { said, words: [a, b], what }) in asked.into_iter().enumerate() {
        let of = |i: i64| words.iter().find(|w| w.index == i);
        let lacks: Vec<i64> = (a..=b).filter(|i| of(*i).is_none()).collect();
        if !lacks.is_empty() {
            let (lo, hi) = (words.iter().map(|w| w.index).min(), words.iter().map(|w| w.index).max());
            bail!("{what}: words {} are not in the selection (it has {}..{})", lacks.repr(), lo.repr(), hi.repr());
        }
        let twice: Vec<i64> = (a..=b).filter(|i| taken.contains(i)).collect();
        if !twice.is_empty() {
            bail!("{what}: words {} are in another unit already", twice.repr());
        }
        taken.extend(a..=b);
        let words: Vec<Word> = (a..=b).filter_map(of).cloned().collect();
        let said_num = |key: &str, default: f64, lo: Option<f64>, hi: Option<f64>| said.get(key).map_or(Ok(default), |v| num(v, format_args!("{what} {key}"), lo, hi));
        let sung = words[0].start;
        let t = said_num("t", sung, Some(0.0), None)?;
        if t - sung > LATE && !said.get("late").is_some_and(truthy) {
            bail!(
                "{what}: t = {} lands {:.2} s after its first word (word {a}, sung at {} s): a line is there when it is sung. Leave `t` out \
                 (the unit goes by that word), give a time near it, or say `late = true` when it is meant to come after it",
                g(t), t - sung, g(sung)
            );
        }
        let to = said_num("to", to, Some(0.0), None)?;
        let leave = if said.contains_key("leave") { leave_spec(said.get("leave"), &format!("{what} leave"))? } else { leave };
        let leave_frame = cut_frame(to, fps, 0);
        let seed = craft.seed * 7919 + words[0].line * 131 + k as i64;
        let at = said.get("at").map(|v| pair(v, format_args!("{what} at"))).transpose()?;
        // a few degrees off level, the same every time
        let tilt = said_num("tilt", (2.0 * h01(&[seed, 3]) - 1.0) * craft.tilt, Some(-90.0), Some(90.0))?;
        out.push(Unit {
            t,
            to,
            leave,
            leave_frame,
            gone: leave_frame + leave.takes().map_or(0, |s| frames(s, fps)),
            at,
            tilt,
            scale: said_num("scale", 1.0, Some(0.1), Some(10.0))?,
            shift: said_num("shift", 0.0, Some(-10.0), Some(10.0))?,
            rows: said.get("rows").map_or(Ok(craft.rows), |v| rows(v, format_args!("{what} rows")))?,
            seed,
            contact: 0,
            land: 0,
            pen: None,
            center: [0.0; 2],
            dims: [0.0; 2],
            words,
        });
    }
    Ok(out)
}

fn chunk(said: &Table, what: String) -> Result<Asked<'_>> {
    if let Some(bad) = extra(said, &UNIT_KEYS) {
        bail!("{what}: unknown keys {bad} (known: {})", sorted(UNIT_KEYS));
    }
    let words = match said.get("words") {
        Some(Value::Integer(n)) => Some([*n, *n]),
        Some(Value::Array(a)) => match a[..] {
            [Value::Integer(a), Value::Integer(b)] if a <= b => Some([a, b]),
            _ => None,
        },
        _ => None,
    };
    let Some(words) = words else { bail!("{what}: words = {}: [first, last] (1-based within the line)", said.get("words").repr()) };
    Ok(Asked { said, words, what })
}

impl Unit {
    /// Its frames: when it lands, and when a pen or a brush lays each word: at the speed of one go, and never later than
    /// the word is sung.
    fn time(&mut self, craft: &Spec, lead: f64, fps: f64) {
        let a = &craft.arrive;
        let inked = matches!(craft.kind, "masking" | "brush");
        self.contact = landing_frame(self.t - lead - if inked { a.lead } else { 0.0 }, fps, None);
        self.land = self.contact - (a.fall * fps - 1e-9).ceil() as i64;
        if !inked {
            return;
        }
        let long = |w: &Word| (w.text.chars().count() + 1) as f64;
        let per = craft.write / self.words.iter().map(long).sum::<f64>().max(1.0);
        let mut start = self.contact as f64 / fps;
        let word = |w: &Word| {
            let due = landing_frame(w.start.max(self.t) - lead, fps, None) as f64 / fps;
            let end = (start + per * long(w)).min(due).max(start + 1.0 / fps);
            [std::mem::replace(&mut start, end), end]
        };
        self.pen = Some(self.words.iter().map(word).collect());
    }

    pub fn on_screen(&self, frame: i64) -> bool {
        self.land <= frame && frame < self.gone
    }

    /// Words laid whole on `frame`, and the share of the next.
    fn laid(&self, pen: &[[f64; 2]], frame: i64, fps: f64) -> f64 {
        let x = frame as f64 / fps;
        match pen.iter().position(|[_, end]| x < *end) {
            Some(i) => {
                let [a, b] = pen[i];
                i as f64 + if x > a { ease_io((x - a) / (b - a)) } else { 0.0 }
            }
            None => pen.len() as f64,
        }
    }

    /// How it stands on `frame`; None: not on screen.
    pub fn state(&self, craft: &Spec, frame: i64, fps: f64) -> Option<State> {
        if !self.on_screen(frame) {
            return None;
        }
        let a = &craft.arrive;
        let odd = self.seed.rem_euclid(2) == 1;
        let way = if odd { 1.0 } else { -1.0 };
        let t = (frame - self.contact) as f64 / fps;
        let mut s = State {
            center: self.center,
            rot: self.tilt,
            scale: [1.0; 2],
            alpha: 1.0,
            lift: 0.0,
            reveal: self.pen.as_ref().map_or(1.0, |p| self.laid(p, frame, fps)),
            peel: None,
            wipe: None,
        };
        if a.big != 1.0 || a.squash > 0.0 || a.fall > 0.0 {
            if t < 0.0 {
                // coming down, faster and faster
                let q = if a.fall > 0.0 { (1.0 + t / a.fall).max(0.0).powi(2) } else { 1.0 };
                s.scale = [a.big + (1.0 - a.big) * q; 2];
                s.rot += a.spin * (1.0 - q) * way;
                s.center[1] += a.drop * (1.0 - q);
                s.lift = ((1.0 - q) * (a.big - 1.0) / 0.5 + 0.15).min(1.0);
            } else {
                // down: a squash that rings out, the spin settles
                let k = spring(t, a.squash, a.td, a.tp);
                s.scale = [1.0 + k, 1.0 - k];
                s.rot += spring(t, 0.35 * a.spin, 2.0 * a.td, 1.6 * a.tp) * way;
            }
        }
        if frame >= self.leave_frame {
            self.leaving(&mut s, (frame - self.leave_frame) as f64 / fps, way);
        }
        s.alpha = s.alpha.clamp(0.0, 1.0);
        Some(s)
    }

    /// `t` seconds into its leaving.
    fn leaving(&self, s: &mut State, t: f64, way: f64) {
        match self.leave {
            Leave::Cut => {}
            Leave::Peel { lift, pull, flick, corner } => {
                let corner = corner.unwrap_or([if way > 0.0 { 1.0 } else { 0.0 }, 0.0]);
                let fold = if t < lift {
                    s.lift = s.lift.max(0.4 * t / lift);
                    0.2 * (t / lift).powf(1.6)
                } else if t < lift + pull {
                    s.lift = 0.6;
                    0.2 + 0.55 * ease_io((t - lift) / pull.max(1e-6))
                } else {
                    // flicked off toward the corner, turning
                    let q = ((t - (lift + pull)) / flick.max(1e-6)).min(1.0);
                    let [side, up] = [2.0 * corner[0] - 1.0, 1.0 - 2.0 * corner[1]];
                    let e = q.powf(1.4);
                    s.center = [s.center[0] + side * 0.8 * e, s.center[1] + up * 0.6 * e];
                    s.rot -= side * up * 35.0 * e;
                    s.scale = s.scale.map(|v| v * (1.0 + 0.15 * e));
                    s.lift = 1.0;
                    s.alpha *= 1.0 - sstep(0.6, 1.0, q);
                    0.75 + 0.2 * q
                };
                s.peel = Some(Peel { fold, corner });
            }
            Leave::Wipe { life } => s.wipe = Some((t / life.max(1e-6)).min(1.0)),
            Leave::Drop { g, spin, life } => {
                s.center[1] -= 0.5 * g * t * t;
                s.rot += spin * t * way;
                s.lift = s.lift.max((t * 6.0).min(1.0));
                s.alpha *= 1.0 - sstep(0.55 * life, life, t);
            }
        }
    }
}

impl State {
    /// The map from px round the unit's middle (y down) to the px of a frame of `size`.
    pub fn matrix(&self, [w, h]: [f64; 2]) -> [f64; 6] {
        let (s, c) = self.rot.to_radians().sin_cos();
        let [sx, sy] = self.scale;
        [c * sx, s * sy, 0.5 * w + self.center[0] * h, -s * sx, c * sy, 0.5 * h - self.center[1] * h]
    }
}
