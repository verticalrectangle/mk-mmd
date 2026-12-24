//! Toy alphabet blocks (docs/design.md: Text, Block type).
//!
//! A `[[text]]` with `lyrics = {style = "blocks", ...}` (the sung words) or with `text` and `blocks = {...}` (a label) is set
//! in toy blocks: one wooden cube per letter or digit, its edges rounded, its faces painted in palette colours, the letter
//! raised (or printed) on the front and other letters or little pictures on the other five faces. This module decides which
//! blocks there are and what each face shows, where they stand (rows that build up from the bottom, as real blocks do), how big
//! they are on the panel, and how each one moves, on every frame:
//! - fall: dropped from above so that it lands ON its word's onset, tilted as it falls and straight as it lands, then bouncing
//!   and squashing on each impact; the letters of a word land `stagger` s apart, the first on the onset;
//! - hits: on the hits of a lane of the [audio] hits file: `jump`, a hop off the floor rippling along the rows, or `slam`,
//!   lifted a moment before the hit and slammed down on it;
//! - next: when the next lyric line comes the earlier lines `stack` (they stay and the new rows build on top of them) or
//!   `tumble` away, knocked off from where the new line's first block comes down;
//! - crash: at a clip second every block still up tumbles away.
//!
//! The motion is ballistics in units of the block's edge. The geometry of a block (a rounded cube, raised or printed glyphs, a
//! rim round each lettered face, the pictures) is made here too, in the block's own frame (edge 1, centred).
//!
//! The letters live only in [`Unit`], [`MeshSpec`] and the geometry made from them, kept out of every debug text: messages,
//! tags and the summary carry (line, word) numbers, letter places and counts. Choices and frames grade A, positions grade B.

use crate::lanes::{self, Choice};
use crate::maths::smoothstep;
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g, sorted};
use mk_base::table::{self, truthy};
use mk_base::text::tapefx::wrap_rows;
use mk_base::text::typeset::{Align, Valign, parse_align};
use mk_base::text::wordtype::{cut_frame, h01, landing_frame, select};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;
use toml::{Table, Value};

#[rustfmt::skip]
const ENTRY_KEYS: [&str; 22] = [
    "name", "on", "mount", "at", "facing", "up", "box", "back", "lift", "size", "fit", "align", "valign", "offset", "font",
    "glow", "lit", "screen", "aspect", "text", "lyrics", "blocks",
];
/// Keys the text stage adds.
const OWN_KEYS: [&str; 2] = ["_aspect", "_multi"];
#[rustfmt::skip]
const BLOCK_KEYS: [&str; 22] = [
    "paint", "ink", "wood", "ground", "letter", "relief", "round", "rim", "sides", "pictures", "layout", "rows", "gap", "space",
    "view", "fall", "hits", "next", "crash", "tumble", "land", "to",
];
const LYRIC_KEYS: [&str; 9] = ["timeline", "line", "lines", "words", "case", "clean", "style", "from", "to"];
const PAINT: [&str; 6] = ["love", "gold", "foam", "iris", "rose", "pine"];
const INK: &str = "surface";
const WOOD: &str = "gold:base:0.6";
const GROUND: &str = "surface";
const LETTERS: [&str; 2] = ["raised", "printed"];
const SIDES: [&str; 4] = ["mixed", "letters", "pictures", "plain"];
const LAYOUTS: [&str; 2] = ["flow", "stack"];
const NEXTS: [&str; 2] = ["stack", "tumble"];
const MOVES: [&str; 2] = ["jump", "slam"];
const FALL_KEYS: [&str; 6] = ["height", "g", "bounce", "stagger", "spin", "squash"];
const TUMBLE_KEYS: [&str; 6] = ["kick", "pop", "spin", "gap", "life", "floor"];
/// edges/s^2: a 5 cm block under the earth's gravity.
const G_EDGE: f64 = 9.81 / 0.05;
/// Degrees (pitch, yaw) the blocks of the picture's own type are turned, to show their tops and sides.
const VIEW_SCREEN: [f64; 2] = [16.0, 12.0];
/// s: the damped spring of a squash.
const SQUASH_TAU: f64 = 0.05;
const SQUASH_PERIOD: f64 = 0.18;
/// edges: a fall from this high squashes by the whole `squash`.
const REF_DROP: f64 = 4.0;
/// edges: a bounce lower than this is the block coming to rest.
const MIN_HOP: f64 = 0.012;
/// edges from a block's centre to its farthest corner (half the diagonal, rounded up).
const REACH: f64 = 0.87;
/// The share of a slam's lead spent rising; the rest is the plunge.
const SLAM_PEAK: f64 = 0.6;
/// A slammed block bounces back with this share of the fall's restitution.
const SLAM_BOUNCE: f64 = 0.5;
/// s: the step of a tumble that lands on the floor.
const TUMBLE_DT: f64 = 1.0 / 240.0;
/// The share of its speed along the floor and of its spin a block keeps at each bounce.
const FLOOR_KEEP: f64 = 0.6;
/// s: the time constant its slide and spin die away with while it lies on the floor.
const SLIDE_TAU: f64 = 0.15;
/// s a nearly stopped block takes to lie flat on its nearest face.
const SETTLE: f64 = 0.15;
/// Keys closer than this to the straight line between their neighbours are dropped.
pub const TOL: f64 = 1e-6;
/// edges a printed glyph or picture sits above its face, and a raised glyph's walls reach into it.
const PRINT_LIFT: f64 = 0.0012;
const SINK: f64 = 0.003;
/// edges: the rim round a lettered face, in from the painted square's edge.
const RIM_INSET: f64 = 0.035;
const RIM_WIDTH: f64 = 0.045;
/// Grid steps over the 45 degrees of a rounded edge each face carries.
const ARC_STEPS: usize = 3;
/// The frame a label without an end is cut at.
const NEVER: i64 = 1_000_000_000;

// ------------------------------------------------------------------------------------------------- pictures
/// A part of a picture: star-shaped about its centroid.
enum Shape {
    Disc { at: [f64; 2], r: [f64; 2], deg: f64 },
    Poly(Vec<DVec2>),
}

fn disc(x: f64, y: f64, rx: f64, ry: f64, deg: f64) -> Shape {
    Shape::Disc { at: [x, y], r: [rx, ry], deg }
}

fn poly(points: &[[f64; 2]]) -> Shape {
    Shape::Poly(points.iter().map(|p| DVec2::from(*p)).collect())
}

/// A star with `n` points (outer radius `ro`, inner `ri`), the first point at `deg`.
fn star(cx: f64, cy: f64, ro: f64, ri: f64, n: usize, deg: f64) -> Shape {
    let point = |i: usize| {
        let a = deg.to_radians() + PI * i as f64 / n as f64;
        let r = if i % 2 == 0 { ro } else { ri };
        DVec2::new(cx + r * a.cos(), cy + r * a.sin())
    };
    Shape::Poly((0..2 * n).map(point).collect())
}

/// A half disc standing on its flat side (a mushroom's cap).
fn arch(cx: f64, cy: f64, r: f64) -> Shape {
    let point = |i: i32| {
        let a = PI * i as f64 / 14.0;
        DVec2::new(cx + r * a.cos(), cy + r * a.sin())
    };
    Shape::Poly((0..=14).map(point).collect())
}

/// Little pictures for the faces that show no letter.
#[rustfmt::skip]
pub const PICTURES: [&str; 12] = [
    "carrot", "tomato", "peapod", "eggplant", "radish", "broccoli", "corn", "mushroom", "apple", "sun", "star", "heart",
];

/// A picture's parts in a [-0.5, 0.5] square (x right, y up), in drawing order, each with its palette colour.
#[rustfmt::skip]
fn picture(name: &str) -> Vec<(&'static str, Shape)> {
    match name {
        "carrot" => vec![
            ("pine", disc(-0.11, 0.30, 0.055, 0.15, 25.0)), ("pine", disc(0.0, 0.33, 0.055, 0.17, 0.0)),
            ("pine", disc(0.11, 0.30, 0.055, 0.15, -25.0)),
            ("gold", poly(&[[-0.17, 0.20], [0.17, 0.20], [0.05, -0.36], [0.0, -0.44], [-0.05, -0.36]])),
        ],
        "tomato" => vec![
            ("love", disc(0.0, -0.06, 0.37, 0.32, 0.0)), ("pine", star(0.0, 0.20, 0.17, 0.06, 5, 90.0)),
            ("pine", disc(0.0, 0.30, 0.025, 0.07, 0.0)),
        ],
        "peapod" => {
            let (s, c) = 18f64.to_radians().sin_cos();
            let mut parts = vec![("foam", disc(0.0, 0.0, 0.44, 0.17, 18.0))];
            parts.extend([-0.22, 0.0, 0.22].map(|t| ("pine", disc(t * c, t * s, 0.085, 0.085, 0.0))));
            parts
        }
        "eggplant" => vec![
            ("iris", disc(0.04, -0.08, 0.21, 0.33, 28.0)), ("pine", star(-0.115, 0.21, 0.13, 0.05, 4, 45.0)),
            ("pine", disc(-0.16, 0.31, 0.025, 0.08, 30.0)),
        ],
        "radish" => vec![
            ("pine", disc(-0.08, 0.30, 0.05, 0.14, 25.0)), ("pine", disc(0.08, 0.30, 0.05, 0.14, -25.0)),
            ("love", disc(0.0, -0.02, 0.27, 0.26, 0.0)), ("rose", poly(&[[-0.06, -0.24], [0.06, -0.24], [0.0, -0.46]])),
        ],
        "broccoli" => vec![
            ("foam", poly(&[[-0.08, -0.42], [0.08, -0.42], [0.12, -0.02], [-0.12, -0.02]])),
            ("pine", disc(-0.17, 0.08, 0.17, 0.16, 0.0)), ("pine", disc(0.17, 0.08, 0.17, 0.16, 0.0)),
            ("pine", disc(0.0, 0.20, 0.20, 0.18, 0.0)),
        ],
        "corn" => vec![
            ("gold", disc(0.0, 0.04, 0.16, 0.38, 0.0)), ("pine", poly(&[[-0.02, -0.42], [-0.30, -0.05], [-0.14, -0.18]])),
            ("pine", poly(&[[0.02, -0.42], [0.30, -0.05], [0.14, -0.18]])),
        ],
        "mushroom" => vec![
            ("subtle", poly(&[[-0.10, -0.40], [0.10, -0.40], [0.12, 0.02], [-0.12, 0.02]])), ("love", arch(0.0, -0.02, 0.36)),
            ("surface", disc(-0.15, 0.13, 0.05, 0.05, 0.0)), ("surface", disc(0.08, 0.21, 0.05, 0.05, 0.0)),
            ("surface", disc(0.19, 0.06, 0.04, 0.04, 0.0)),
        ],
        "apple" => vec![
            ("love", disc(0.0, -0.05, 0.34, 0.33, 0.0)), ("pine", disc(0.12, 0.33, 0.12, 0.05, 30.0)),
            ("subtle", disc(0.0, 0.30, 0.025, 0.09, -10.0)),
        ],
        "sun" => vec![("gold", star(0.0, 0.0, 0.45, 0.28, 10, 90.0))],
        "star" => vec![("gold", star(0.0, -0.02, 0.45, 0.19, 5, 90.0))],
        "heart" => vec![
            ("love", disc(-0.13, 0.08, 0.17, 0.17, 0.0)), ("love", disc(0.13, 0.08, 0.17, 0.17, 0.0)),
            ("love", poly(&[[-0.29, 0.03], [0.29, 0.03], [0.0, -0.38]])),
        ],
        _ => panic!("no picture {name}"),
    }
}

/// The faces of a block.
pub const FACES: [&str; 6] = ["front", "back", "top", "bottom", "right", "left"];
/// Each face's normal, then u (right) and v (up) as the face reads from outside, upright when the block is turned so that face
/// looks at the viewer by the shortest turn.
const FRAMES: [[DVec3; 3]; 6] = [
    [DVec3::Z, DVec3::X, DVec3::Y],
    [DVec3::NEG_Z, DVec3::NEG_X, DVec3::Y],
    [DVec3::Y, DVec3::X, DVec3::NEG_Z],
    [DVec3::NEG_Y, DVec3::X, DVec3::Z],
    [DVec3::X, DVec3::NEG_Z, DVec3::Y],
    [DVec3::NEG_X, DVec3::Z, DVec3::Y],
];
/// How far on in the paint list each face is.
const PAINT_STEP: [usize; 6] = [0, 2, 4, 3, 1, 5];
/// The material slots: wood, the faces' paint (1 to 6, in [`FACES`]' order), ink, then the pictures' colours.
const SLOT_WOOD: u32 = 0;
const SLOT_INK: u32 = 7;
const SLOT_EXTRA: u32 = 8;

/// What a face but the front shows.
#[derive(Clone, Copy, PartialEq)]
enum What {
    /// The letter in the other case, one a few places on in the alphabet, a digit.
    Case,
    Step(i64),
    Digit,
    Picture,
    Plain,
}

fn what_on(sides: &str) -> [What; 5] {
    use What::*;
    match sides {
        "mixed" => [Case, Picture, Digit, Step(1), Picture],
        "letters" => [Case, Step(1), Digit, Step(2), Step(-1)],
        "pictures" => [Picture; 5],
        _ => [Plain; 5],
    }
}

// -------------------------------------------------------------------------------------------------- options
/// How a block falls.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Fall {
    /// edges; None: from just above the picture.
    pub height: Option<f64>,
    /// edges/s^2
    pub g: f64,
    pub bounce: f64,
    /// Seconds between the letters of a word.
    pub stagger: f64,
    /// Degrees it is tilted by at most.
    pub spin: f64,
    pub squash: f64,
}

/// How a block goes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Tumble {
    /// edges/s sideways and up, degrees/s.
    pub kick: f64,
    pub pop: f64,
    pub spin: f64,
    /// s a block further off waits.
    pub gap: f64,
    /// s before a block that flies off is gone.
    pub life: f64,
    /// It lands on the floor of the bottom row and lies there.
    pub floor: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Move {
    /// Degrees it turns on the way.
    Jump { turn: f64 },
    /// s from the lift to the hit, the squash.
    Slam { lead: f64, squash: f64 },
}

/// A move on the hits of a lane.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hit {
    /// edges
    pub height: f64,
    /// s it takes to go from one block to the next.
    pub wave: f64,
    pub kind: Move,
    pub on: Choice,
}

/// The checked block options of an entry, every default filled in.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Options {
    pub paint: Vec<String>,
    pub ink: String,
    pub wood: String,
    pub ground: String,
    pub letter: &'static str,
    pub relief: f64,
    pub round: f64,
    pub rim: bool,
    pub sides: &'static str,
    pub pictures: Vec<&'static str>,
    pub layout: &'static str,
    /// Rows a line takes; None: those that set the blocks biggest.
    pub rows: Option<usize>,
    /// edges between the blocks of a word, and between words.
    pub gap: f64,
    pub space: f64,
    /// Degrees (pitch, yaw).
    pub view: [f64; 2],
    pub fall: Fall,
    pub hits: Vec<Hit>,
    pub next: &'static str,
    /// Clip seconds.
    pub crash: Option<f64>,
    pub tumble: Tumble,
    /// A label's: when it lands and goes, clip seconds.
    pub land: f64,
    pub to: Option<f64>,
    pub align: Align,
    pub valign: Valign,
    pub offset: [f64; 2],
    /// The edge of a block, m.
    pub size: Option<f64>,
    /// The share of the panel they fill.
    pub fit: Option<f64>,
}

/// Whether a `[[text]]` entry is set in blocks: it has `blocks` (a table or true) or `lyrics.style = "blocks"`.
pub fn is_blocks(entry: &Table) -> bool {
    entry.get("blocks").is_some_and(|b| b.as_bool() != Some(false))
        || entry.get("lyrics").and_then(|l| l.get("style")).is_some_and(|s| s.as_str() == Some("blocks"))
}

fn number(v: &Value, what: &str) -> Result<f64> {
    let x = v.as_float().or_else(|| v.as_integer().map(|n| n as f64)).filter(|x| x.is_finite());
    x.ok_or_else(|| anyhow!("{what} must be a number"))
}

/// What a number may be: from (or, open, more than) the first to the second.
#[derive(Clone, Copy)]
enum Range {
    Shut(f64, f64),
    Open(f64, f64),
}

use Range::{Open, Shut};

fn inside(v: &Value, what: &str, range: Range) -> Result<f64> {
    let x = number(v, what)?;
    let (ok, open, lo, hi) = match range {
        Shut(lo, hi) => (x >= lo && x <= hi, '[', lo, hi),
        Open(lo, hi) => (x > lo && x <= hi, '(', lo, hi),
    };
    if !ok {
        bail!("{what} = {} is outside {open}{}, {}]", g(x), lo.repr(), hi.repr());
    }
    Ok(x)
}

/// A table of options and what its keys are called in a message.
struct Tab<'a> {
    tab: Option<&'a Table>,
    what: String,
}

impl<'a> Tab<'a> {
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.tab?.get(key)
    }

    fn num(&self, key: &str, default: f64, range: Range) -> Result<f64> {
        self.get(key).map_or(Ok(default), |v| inside(v, &format!("{}{key}", self.what), range))
    }

    fn choice(&self, key: &str, choices: &[&'static str]) -> Result<&'static str> {
        let Some(v) = self.get(key) else { return Ok(choices[0]) };
        let found = choices.iter().find(|c| v.as_str() == Some(c)).copied();
        found.ok_or_else(|| anyhow!("{}{key} is one of {}", self.what, choices.to_vec().repr()))
    }

    fn colour(&self, key: &str, default: &str) -> Result<String> {
        self.get(key).map_or(Ok(default.to_string()), |v| colour(v, &format!("{}{key}", self.what)))
    }

    /// The table at a key (`true` or absent: all defaults), its keys checked.
    fn table(&self, key: &str, known: &[&str]) -> Result<Tab<'a>> {
        let what = format!("{}{key}", self.what);
        let tab = match self.get(key) {
            None | Some(Value::Boolean(true)) => None,
            Some(Value::Table(t)) => Some(t),
            Some(_) => {
                let mut known = known.to_vec();
                known.sort_unstable();
                bail!("{what} is a table ({})", known.join(", "));
            }
        };
        let odd = unknown(tab, known);
        if !odd.is_empty() {
            bail!("{what}: unknown keys {} (known: {})", sorted(odd), sorted(known));
        }
        Ok(Tab { tab, what: what + "." })
    }
}

fn unknown<'a>(tab: Option<&'a Table>, known: &[&str]) -> Vec<&'a str> {
    tab.into_iter().flat_map(|t| t.keys()).map(String::as_str).filter(|k| !known.contains(k)).collect()
}

fn colour(v: &Value, what: &str) -> Result<String> {
    match v.as_str() {
        Some(c) if !c.is_empty() => Ok(c.to_string()),
        _ => bail!("{what} is a palette slot, a #hex colour or a mix 'slot:slot:t'"),
    }
}

/// A list, or the one thing it would hold.
fn many(v: &Value) -> &[Value] {
    match v {
        Value::Array(a) => a,
        v => std::slice::from_ref(v),
    }
}

fn pair(v: &Value) -> Option<[&Value; 2]> {
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => Some([a, b]),
        _ => None,
    }
}

fn hit_options(h: &Value, i: usize) -> Result<Hit> {
    let at = format!("blocks.hits[{i}]");
    let Value::Table(h) = h else { bail!("{at} is a table {{lane, move, ...}}") };
    let name = h.get("move").map_or(Some("jump"), Value::as_str).filter(|m| MOVES.contains(m));
    let Some(name) = name else { bail!("{at}: move is one of {}", MOVES.to_vec().repr()) };
    let jump = name == "jump";
    let own: &[&str] = if jump { &["height", "wave", "turn"] } else { &["height", "wave", "lead", "squash"] };
    let known: Vec<&str> = lanes::KEYS.iter().chain(&["move"]).chain(own).copied().collect();
    let odd = unknown(Some(h), &known);
    if !odd.is_empty() {
        bail!("{at}: unknown keys {} (a {name} takes {})", sorted(odd), sorted(known));
    }
    let on = lanes::choice(&table::Table::new(h, &*at), &at)?;
    let t = Tab { tab: Some(h), what: format!("{at}.") };
    let height = t.num("height", if jump { 0.6 } else { 0.35 }, Open(0.0, 20.0))?;
    let wave = t.num("wave", if jump { 0.012 } else { 0.0 }, Shut(0.0, 1.0))?;
    let kind = if jump {
        let turn = t.num("turn", 0.0, Shut(-1080.0, 1080.0))?;
        if (turn / 360.0 - (turn / 360.0).round_ties_even()).abs() > 1e-9 {
            bail!("{at}.turn is whole turns (a multiple of 360 degrees): the block lands on its floor face again");
        }
        Move::Jump { turn }
    } else {
        Move::Slam { lead: t.num("lead", 0.09, Open(0.0, 1.0))?, squash: t.num("squash", 0.28, Shut(0.0, 0.6))? }
    };
    Ok(Hit { height, wave, kind, on })
}

/// The checked block options of an entry. `screen`: the entry is type of the picture (its default `view` turns the blocks to
/// show their tops and sides).
pub fn options(entry: &Table, screen: bool) -> Result<Options> {
    named(entry, |_| checked(entry, screen))
}

/// Runs `f` on the entry's name and says it in its error.
fn named<T>(entry: &Table, f: impl FnOnce(&Value) -> Result<T>) -> Result<T> {
    let Some(name) = entry.get("name").filter(|n| truthy(n)) else { bail!("a [[text]] set in blocks needs a name") };
    f(name).map_err(|e| anyhow!("text {}: {e}", name.repr()))
}

fn checked(entry: &Table, screen: bool) -> Result<Options> {
    let odd: Vec<&str> = unknown(Some(entry), &ENTRY_KEYS).into_iter().filter(|k| !OWN_KEYS.contains(k)).collect();
    if !odd.is_empty() {
        bail!(
            "{} do not apply to blocks (an entry set in blocks takes {}; the colours are blocks.paint, blocks.ink, blocks.wood \
             and blocks.ground)",
            sorted(odd),
            sorted(ENTRY_KEYS)
        );
    }
    let sung = match entry.get("lyrics") {
        None if entry.contains_key("text") => false,
        None => bail!("blocks set a label (`text`) or the sung words (`lyrics = {{style = \"blocks\", ...}}`)"),
        Some(Value::Table(lyr)) => {
            if entry.contains_key("text") {
                bail!("blocks set the sung words (`lyrics`) or a label (`text`), not both");
            }
            if let Some(s) = lyr.get("style").filter(|s| s.as_str() != Some("blocks")) {
                bail!("`blocks` sets the words in toy blocks: lyrics style is 'blocks' (not {})", s.repr());
            }
            let bad = unknown(Some(lyr), &LYRIC_KEYS);
            if !bad.is_empty() {
                bail!(
                    "lyrics keys {} do not apply to style 'blocks' (it takes {}; the look, the layout and the motion are in \
                     `blocks`)",
                    sorted(bad),
                    sorted(LYRIC_KEYS)
                );
            }
            true
        }
        Some(_) => bail!("lyrics must be a table"),
    };
    let tab = match entry.get("blocks") {
        None | Some(Value::Boolean(true)) => None,
        Some(Value::Table(t)) => Some(t),
        Some(_) => bail!("blocks is true or a table"),
    };
    let odd = unknown(tab, &BLOCK_KEYS);
    if !odd.is_empty() {
        bail!("blocks: unknown keys {} (known: {})", sorted(odd), sorted(BLOCK_KEYS));
    }
    let b = Tab { tab, what: "blocks.".into() };
    let paint = match b.get("paint") {
        None => PAINT.map(String::from).to_vec(),
        Some(p) if (p.is_str() || p.is_array()) && !many(p).is_empty() => {
            many(p).iter().map(|c| colour(c, "blocks.paint")).collect::<Result<_>>()?
        }
        Some(_) => bail!("blocks.paint is a colour or a list of them, cycled over the blocks"),
    };
    let rim = b.get("rim").map_or(Some(true), Value::as_bool).ok_or_else(|| anyhow!("blocks.rim is true or false"))?;
    let known = |p: &Value| PICTURES.iter().find(|n| p.as_str() == Some(n)).copied();
    let pictures = b.get("pictures").map_or(Some(PICTURES.to_vec()), |p| many(p).iter().map(known).collect());
    let Some(pictures) = pictures.filter(|p| !p.is_empty()) else {
        bail!("blocks.pictures is a list of {}", sorted(PICTURES));
    };
    let rows = match b.get("rows") {
        None => None,
        Some(Value::String(s)) if s == "auto" => None,
        Some(Value::Integer(n)) if *n >= 1 => Some(*n as usize),
        Some(_) => bail!("blocks.rows is \"auto\" or a whole number of rows per line, at least 1"),
    };
    let view = match b.get("view") {
        None => {
            if screen {
                VIEW_SCREEN
            } else {
                [0.0; 2]
            }
        }
        Some(v) => {
            let [p, y] = pair(v).ok_or_else(|| anyhow!("blocks.view is [pitch, yaw] in degrees"))?;
            let turn = |v, what| inside(v, what, Shut(-60.0, 60.0));
            [turn(p, "blocks.view pitch")?, turn(y, "blocks.view yaw")?]
        }
    };
    let f = b.table("fall", &FALL_KEYS)?;
    let fall = Fall {
        height: match f.get("height") {
            Some(v) if v.as_str() != Some("top") => Some(inside(v, "blocks.fall.height", Open(0.0, 1000.0))?),
            _ => None,
        },
        g: f.num("g", G_EDGE, Open(0.0, 1e5))?,
        bounce: f.num("bounce", 0.35, Shut(0.0, 0.95))?,
        stagger: f.num("stagger", 0.03, Shut(0.0, 2.0))?,
        spin: f.num("spin", 25.0, Shut(0.0, 180.0))?,
        squash: f.num("squash", 0.12, Shut(0.0, 0.6))?,
    };
    let hits = match b.get("hits") {
        None => Vec::new(),
        Some(h) if h.is_table() || h.is_array() => {
            many(h).iter().enumerate().map(|(i, h)| hit_options(h, i)).collect::<Result<_>>()?
        }
        Some(_) => bail!("blocks.hits is a table or a list of tables {{lane, move, ...}}"),
    };
    let t = b.table("tumble", &TUMBLE_KEYS)?;
    let tumble = Tumble {
        kick: t.num("kick", 5.0, Shut(0.0, 100.0))?,
        pop: t.num("pop", 7.0, Shut(0.0, 100.0))?,
        spin: t.num("spin", 420.0, Shut(0.0, 7200.0))?,
        gap: t.num("gap", 0.02, Shut(0.0, 1.0))?,
        life: t.num("life", 1.2, Open(0.0, 30.0))?,
        floor: t
            .get("floor")
            .map_or(Some(!screen), Value::as_bool)
            .ok_or_else(|| anyhow!("blocks.tumble.floor is true or false"))?,
    };
    if let Some(key) = ["land", "to"].iter().find(|k| sung && b.get(k).is_some()) {
        bail!("blocks.{key} is a label's; sung words land on their onsets and go at lyrics.to");
    }
    let (align, valign) = parse_align(entry.get("align"), entry.get("valign"))?;
    let offset = match entry.get("offset") {
        None => [0.0; 2],
        Some(v) => {
            let [u, v] = pair(v).ok_or_else(|| anyhow!("offset is [u, v]"))?;
            [number(u, "offset u")?, number(v, "offset v")?]
        }
    };
    let size = entry.get("size").map(|v| number(v, "size (the edge of a block)")).transpose()?;
    if let Some(s) = size.filter(|s| !(*s > 0.0)) {
        bail!("size (the edge of a block) = {} is outside (0.0, inf]", g(s));
    }
    Ok(Options {
        paint,
        ink: b.colour("ink", INK)?,
        wood: b.colour("wood", WOOD)?,
        ground: b.colour("ground", GROUND)?,
        letter: b.choice("letter", &LETTERS)?,
        relief: b.num("relief", 0.05, Open(0.0, 0.2))?,
        round: b.num("round", 0.12, Shut(0.02, 0.3))?,
        rim,
        sides: b.choice("sides", &SIDES)?,
        pictures,
        layout: b.choice("layout", &LAYOUTS)?,
        rows,
        gap: b.num("gap", 0.06, Shut(0.0, 2.0))?,
        space: b.num("space", 0.6, Shut(0.0, 10.0))?,
        view,
        fall,
        hits,
        next: b.choice("next", &NEXTS)?,
        crash: b.get("crash").map(|v| number(v, "blocks.crash")).transpose()?,
        tumble,
        land: b.get("land").map_or(Ok(0.0), |v| number(v, "blocks.land"))?,
        to: b.get("to").map(|v| number(v, "blocks.to")).transpose()?,
        align,
        valign,
        offset,
        size,
        fit: entry.get("fit").map(|v| inside(v, "fit", Open(0.0, 1.0))).transpose()?,
    })
}

// ------------------------------------------------------------------------------------------------ the words
/// A word set in blocks: its lyric numbers (a label's: line 0, its place in the label), the lyric line it belongs to (a label
/// is one group), the label row it stands in and when its first block lands.
#[derive(Clone)]
struct Unit {
    line: i64,
    word: i64,
    group: usize,
    row: usize,
    /// Clip frame.
    land: i64,
    /// Lyric text: never printed.
    letters: Vec<char>,
}

impl fmt::Debug for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Unit({},{})", self.line, self.word)
    }
}

/// The characters of a word that get a block: its letters and digits (an apostrophe or a hyphen gets none).
fn letters_of(text: &str) -> Vec<char> {
    text.chars().filter(|c| c.is_alphanumeric()).collect()
}

/// The words of an entry, their first frame, their cut and their lines; a label's row count is not 0.
struct Words {
    units: Vec<Unit>,
    first: Option<i64>,
    cut: i64,
    lines: Vec<i64>,
    label_rows: usize,
}

fn lyric_units(lyr: &Table, tl: &serde_json::Value, fps: f64, frame0: i64) -> Result<Words> {
    let words = select(tl, lyr, fps)?;
    let at = |key: &str| lyr.get(key).map(|v| number(v, &format!("lyrics.{key}"))).transpose();
    let first = at("from")?.map(|t| cut_frame(t, fps, frame0));
    let end = words.iter().map(|w| w.voiced_end).fold(f64::NEG_INFINITY, f64::max);
    let to = at("to")?.unwrap_or(end);
    let mut lines: Vec<i64> = Vec::new();
    let unit = |w: &mk_base::text::wordtype::Word| {
        let group = lines.iter().position(|l| *l == w.line).unwrap_or_else(|| {
            lines.push(w.line);
            lines.len() - 1
        });
        let land = landing_frame(w.start, fps, first);
        Unit { line: w.line, word: w.index, group, row: 0, land, letters: letters_of(&w.text) }
    };
    let units = words.iter().map(unit).collect();
    Ok(Words { units, first, cut: cut_frame(to, fps, frame0), lines, label_rows: 0 })
}

fn label_units(text: Option<&Value>, cut: i64) -> Result<Words> {
    let rows: Option<Vec<&str>> = match text {
        Some(Value::String(s)) => Some(s.split('\n').collect()),
        Some(Value::Array(a)) => {
            a.iter().map(Value::as_str).collect::<Option<Vec<_>>>().map(|a| a.iter().flat_map(|s| s.split('\n')).collect())
        }
        _ => None,
    };
    let rows = rows.map(|r| r.into_iter().filter(|r| !r.trim().is_empty()).collect::<Vec<_>>());
    let Some(rows) = rows.filter(|r| !r.is_empty()) else {
        bail!("text is the label to set in blocks (a string; `\\n` or a list of strings for rows)");
    };
    let mut units: Vec<Unit> = Vec::new();
    for (row, text) in rows.iter().enumerate() {
        for w in text.split_whitespace() {
            let word = units.len() as i64 + 1;
            units.push(Unit { line: 0, word, group: 0, row, land: 0, letters: letters_of(w) });
        }
    }
    Ok(Words { units, first: None, cut, lines: Vec::new(), label_rows: rows.len() })
}

// --------------------------------------------------------------------------------------------------- layout
/// Turns the block world for a viewer in front of the panel (looking along -z): `pitch` degrees turns the tops toward the
/// viewer, `yaw` degrees the right-hand sides.
pub fn view_matrix(pitch: f64, yaw: f64) -> DMat3 {
    let ((sp, cp), (sy, cy)) = (pitch.to_radians().sin_cos(), (-yaw).to_radians().sin_cos());
    let rx = DMat3::from_cols(DVec3::X, DVec3::new(0.0, cp, sp), DVec3::new(0.0, -sp, cp));
    let ry = DMat3::from_cols(DVec3::new(cy, 0.0, -sy), DVec3::Y, DVec3::new(sy, 0.0, cy));
    ry * rx
}

fn word_width(n: usize, gap: f64) -> f64 {
    n as f64 + gap * (n as f64 - 1.0)
}

/// Where the blocks of rows of words stand along x: `rows` holds the block counts of each row's words; the blocks of a word
/// stand `gap` edges apart, words `space` edges apart, every row set against the widest by `align`.
pub fn place_rows(rows: &[Vec<usize>], gap: f64, space: f64, align: Align) -> Vec<Vec<Vec<f64>>> {
    let width = |r: &Vec<usize>| {
        r.iter().map(|n| word_width(*n, gap)).sum::<f64>() + space * (r.len() as f64 - 1.0)
    };
    let widths: Vec<f64> = rows.iter().map(width).collect();
    let big = widths.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let row = |(r, w): (&Vec<usize>, &f64)| {
        let mut x = match align {
            Align::Left => -0.5 * big,
            Align::Center => -0.5 * w,
            Align::Right => 0.5 * big - w,
        };
        let word = |n: &usize| {
            let xs = (0..*n).map(|j| x + 0.5 + j as f64 * (1.0 + gap)).collect();
            x += word_width(*n, gap) + space;
            xs
        };
        r.iter().map(word).collect()
    };
    rows.iter().zip(&widths).map(row).collect()
}

/// How big the blocks are on their panel and where the block world's origin goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    /// The block's edge, m.
    pub edge: f64,
    pub at: DVec3,
    /// Whether they stay inside the panel.
    pub fits: bool,
}

/// Blocks standing at `centres` (edges) turned by `r`: the largest edge at which their outline fills `fit` of the panel (at
/// most `size`; `size` alone does not shrink), the outline aligned in the panel's `fit` margin as text is, and lifted so no
/// corner pokes behind the panel.
#[allow(clippy::too_many_arguments)]
pub fn fit_blocks(
    centres: &[DVec3],
    r: &DMat3,
    panel: Option<[f64; 2]>,
    size: Option<f64>,
    fit: Option<f64>,
    align: Align,
    valign: Valign,
    offset: [f64; 2],
) -> Result<Fit> {
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for c in centres {
        for i in 0..8 {
            let half = |bit: i32| if i >> bit & 1 == 0 { -0.5 } else { 0.5 };
            let q = *r * (*c + DVec3::new(half(2), half(1), half(0)));
            (lo, hi) = (lo.min(q), hi.max(q));
        }
    }
    let [pw, ph] = panel.unwrap_or_default();
    let f = fit.unwrap_or(0.9);
    let (aw, ah) = (pw * f, ph * f);
    let mut most = f64::INFINITY;
    if aw > 0.0 {
        most = aw / (hi.x - lo.x);
    }
    if ah > 0.0 {
        most = most.min(ah / (hi.y - lo.y));
    }
    let e = match size {
        Some(s) if fit.is_none() => s,
        Some(s) => s.min(most),
        None if most.is_infinite() => {
            bail!("give `size` (the edge of a block, m) or a panel to fit the blocks in (`on`, `box` or `screen`)")
        }
        None => most,
    };
    let x = match align {
        Align::Left => -0.5 * aw - e * lo.x,
        Align::Center => -0.5 * e * (lo.x + hi.x),
        Align::Right => 0.5 * aw - e * hi.x,
    };
    let y = match valign {
        Valign::Bottom => -0.5 * ah - e * lo.y,
        Valign::Middle => -0.5 * e * (lo.y + hi.y),
        Valign::Top => 0.5 * ah - e * hi.y,
    };
    let fits = (pw <= 0.0 || e * (hi.x - lo.x) <= pw * (1.0 + 1e-9)) && (ph <= 0.0 || e * (hi.y - lo.y) <= ph * (1.0 + 1e-9));
    Ok(Fit { edge: e, at: DVec3::new(x + offset[0], y + offset[1], -e * lo.z), fits })
}

/// Rest centres (edges) of every block of every word, and the rows each line took. Rows build up from the bottom: a line's
/// first row is its lowest (the first words land first, on the floor), and with `next = "stack"` every later line stands on
/// the one before; a label reads top to bottom.
fn layout(
    units: &[Unit],
    o: &Options,
    label_rows: usize,
    r: &DMat3,
    panel: Option<[f64; 2]>,
) -> Result<(Vec<Vec<DVec3>>, Vec<usize>)> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, u) in units.iter().enumerate() {
        groups.entry(u.group).or_default().push(i);
    }
    let stand = |cen: &mut Vec<Vec<DVec3>>, rows: &[(usize, Vec<usize>)]| {
        let counts: Vec<Vec<usize>> =
            rows.iter().map(|r| r.1.iter().map(|i| units[*i].letters.len()).collect()).collect();
        for ((row, us), xs) in rows.iter().zip(place_rows(&counts, o.gap, o.space, o.align)) {
            for (i, xs) in us.iter().zip(xs) {
                cen[*i] = xs.into_iter().map(|x| DVec3::new(x, *row as f64 + 0.5, 0.5)).collect();
            }
        }
    };
    let arrange = |n_rows: usize| {
        let mut row_of = vec![0; units.len()]; // 0: the floor
        let mut base = 0;
        let mut per = Vec::with_capacity(groups.len());
        for us in groups.values() {
            let rows: Vec<usize> = if label_rows > 0 {
                us.iter().map(|i| label_rows - 1 - units[*i].row).collect()
            } else if o.layout == "stack" {
                (0..us.len()).collect()
            } else {
                let widths: Vec<f64> = us.iter().map(|i| word_width(units[*i].letters.len(), o.gap)).collect();
                wrap_rows(&widths, n_rows.min(us.len()), o.space)
            };
            let n = rows.iter().max().unwrap() + 1;
            us.iter().zip(rows).for_each(|(i, r)| row_of[*i] = base + r);
            per.push(n);
            if o.next == "stack" {
                base += n;
            }
        }
        let rows_of = |us: &mut dyn Iterator<Item = usize>| {
            let mut rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            us.for_each(|i| rows.entry(row_of[i]).or_default().push(i));
            rows.into_iter().collect::<Vec<_>>()
        };
        let mut cen = vec![Vec::new(); units.len()];
        if o.next == "tumble" && label_rows == 0 {
            // each line in the same place: x per line, not per pile
            for us in groups.values() {
                stand(&mut cen, &rows_of(&mut us.iter().copied()));
            }
        } else {
            stand(&mut cen, &rows_of(&mut (0..units.len())));
        }
        (cen, per)
    };
    if label_rows > 0 || o.layout == "stack" || o.rows.is_some() {
        return Ok(arrange(o.rows.unwrap_or(1)));
    }
    // auto: the rows that set the blocks biggest
    let mut best: Option<(f64, _)> = None;
    for n in 1..=groups.values().map(Vec::len).max().unwrap_or(1) {
        let got = arrange(n);
        let e = match panel {
            Some(_) => {
                let pts = got.0.concat();
                fit_blocks(&pts, r, panel, o.size, Some(1.0), Align::Center, Valign::Middle, [0.0; 2])?.edge
            }
            None => 1.0 / n as f64,
        };
        if best.as_ref().is_none_or(|b| e > b.0 * (1.0 + 1e-9)) {
            best = Some((e, got));
        }
    }
    Ok(best.unwrap().1)
}

// --------------------------------------------------------------------------------------------------- motion
/// A turn as a quaternion (w, x, y, z).
pub type Quat = [f64; 4];

fn quat(axis: DVec3, angle: f64) -> Quat {
    let (s, c) = (angle * 0.5).sin_cos();
    [c, axis.x * s, axis.y * s, axis.z * s]
}

fn qmul([w1, x1, y1, z1]: Quat, [w2, x2, y2, z2]: Quat) -> Quat {
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

fn qdot(a: &Quat, b: &Quat) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn qunit(q: Quat) -> Quat {
    let n = qdot(&q, &q).sqrt();
    q.map(|x| x / n)
}

/// The rows of a turn.
fn qrows([w, x, y, z]: Quat) -> [[f64; 3]; 3] {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// The turn of a rotation's rows.
fn matq(m: &[[f64; 3]; 3]) -> Quat {
    let t = m[0][0] + m[1][1] + m[2][2];
    let q = if t > 0.0 {
        let s = 2.0 * (t + 1.0).sqrt();
        [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    } else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
        let s = 2.0 * (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt();
        [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    } else if m[1][1] >= m[2][2] {
        let s = 2.0 * (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt();
        [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    } else {
        let s = 2.0 * (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt();
        [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    };
    qunit(q)
}

/// The turn that takes a cube onto itself nearest `m`.
fn nearest_cube(m: &[[f64; 3]; 3]) -> Quat {
    // the permutations, with their parity
    const PERMS: [([usize; 3], f64); 6] = [
        ([0, 1, 2], 1.0),
        ([0, 2, 1], -1.0),
        ([1, 0, 2], -1.0),
        ([1, 2, 0], 1.0),
        ([2, 0, 1], 1.0),
        ([2, 1, 0], -1.0),
    ];
    let mut best = (f64::NEG_INFINITY, [[0.0; 3]; 3]);
    for (perm, parity) in PERMS {
        for bits in 0..8 {
            let sign = [2, 1, 0].map(|b| if bits >> b & 1 == 0 { 1.0 } else { -1.0 });
            if parity * sign[0] * sign[1] * sign[2] < 0.0 {
                continue;
            }
            let near = (0..3).map(|i| sign[i] * m[i][perm[i]]).sum();
            if near > best.0 {
                let mut turn = [[0.0; 3]; 3];
                (0..3).for_each(|i| turn[i][perm[i]] = sign[i]);
                best = (near, turn);
            }
        }
    }
    matq(&best.1)
}

fn slerp(a: Quat, mut b: Quat, u: f64) -> Quat {
    let mut d = qdot(&a, &b);
    if d < 0.0 {
        (b, d) = (b.map(|x| -x), -d);
    }
    if d > 0.9995 {
        return qunit(std::array::from_fn(|i| a[i] + u * (b[i] - a[i])));
    }
    let th = d.min(1.0).acos();
    let (p, q, s) = (((1.0 - u) * th).sin(), (u * th).sin(), th.sin());
    std::array::from_fn(|i| (p * a[i] + q * b[i]) / s)
}

/// The keys of neighbouring turns on one hemisphere, so they blend the short way.
fn one_way(q: &mut [Quat]) {
    for i in 1..q.len() {
        if qdot(&q[i], &q[i - 1]) < 0.0 {
            q[i] = q[i].map(|x| -x);
        }
    }
}

/// A block knocked off its place.
#[derive(Clone, Copy, Debug)]
pub struct Thrown {
    /// Clip seconds.
    pub t: f64,
    /// edges/s
    pub v: DVec3,
    /// It turns about this axis, rad/s.
    pub axis: DVec3,
    pub omega: f64,
}

/// Half of what a turned block takes up and down.
fn half_height(q: Quat) -> f64 {
    let r = qrows(q)[1];
    0.5 * (r[0].abs() + r[1].abs() + r[2].abs())
}

/// Centres and turns of a tumbling block at clip seconds `ts` (rising, none before it is thrown): from `p0`, turned `q0`,
/// under gravity `g`. Without `floor` it falls on for ever. With it, it lands on the floor of the bottom row (y = 0: its lowest
/// corner touches it), bouncing with restitution `e`, losing speed along the floor and spin at every bounce, sliding to a stop,
/// and lies flat on its nearest face.
pub fn tumble_path(p0: DVec3, q0: Quat, by: &Thrown, g: f64, e: f64, ts: &[f64], floor: bool) -> (Vec<DVec3>, Vec<Quat>) {
    if !floor {
        let at = |t: &f64| {
            let tau = t - by.t;
            let mut p = p0 + by.v * tau;
            p.y -= 0.5 * g * tau * tau;
            (p, qmul(quat(by.axis, by.omega * tau), q0))
        };
        return ts.iter().map(at).unzip();
    }
    let dt = TUMBLE_DT;
    let v_rest = (2.0 * g * MIN_HOP).sqrt();
    let (mut p, mut v, mut q, mut w) = (p0, by.v, q0, by.axis * by.omega);
    let mut t = by.t;
    let (mut times, mut ps, mut qs) = (vec![t], vec![p], vec![q]);
    let mut settle: Option<(f64, DVec3, Quat, Quat)> = None;
    let t_end = ts.last().copied().unwrap_or(t);
    while t < t_end {
        t += dt;
        if let Some((t1, p1, q1, snap)) = settle {
            let u = smoothstep((t - t1) / SETTLE);
            q = slerp(q1, snap, u);
            p = p1;
            p.y = (p1.y + (0.5 - p1.y) * u).max(half_height(q)); // rocking onto its face
        } else {
            v.y -= g * dt;
            p += v * dt;
            let turn = w.length();
            if turn > 1e-12 {
                q = qmul(quat(w / turn, turn * dt), q);
            }
            let low = p.y - half_height(q);
            if low < 0.0 {
                // on the floor: pushed out, bouncing off it
                p.y -= low;
                if v.y < 0.0 {
                    v = DVec3::new(v.x * FLOOR_KEEP, -e * v.y, v.z * FLOOR_KEEP);
                    w *= FLOOR_KEEP;
                }
            }
            if low < 1e-3 {
                // lying on it: the slide and the spin die away
                let k = (-dt / SLIDE_TAU).exp();
                v.x *= k;
                v.z *= k;
                w *= k;
                if v.y.abs() < v_rest && v.x.hypot(v.z) < 0.3 && w.length() < 1.5 || t - by.t > 3.0 {
                    settle = Some((t, p, q, nearest_cube(&qrows(q))));
                }
            }
        }
        times.push(t);
        ps.push(p);
        qs.push(q);
    }
    one_way(&mut qs);
    let mut j = 0;
    let last = times.len() - 1;
    let at = |t: &f64| {
        while j < last && times[j + 1] <= *t {
            j += 1;
        }
        if j == last {
            return (ps[j], qunit(qs[j]));
        }
        let (gap, by) = (times[j + 1] - times[j], t - times[j]);
        let turn = std::array::from_fn(|i| (qs[j + 1][i] - qs[j][i]) / gap * by + qs[j][i]);
        ((ps[j + 1] - ps[j]) / gap * by + ps[j], qunit(turn))
    };
    ts.iter().map(at).unzip()
}

/// A stretch of a block's life off its floor.
#[derive(Clone, Copy, Debug)]
enum Seg {
    /// From a height at a speed, turning so many degrees on the way.
    Arc { t0: f64, t1: f64, y0: f64, v0: f64, turn: f64 },
    /// Up over `SLAM_PEAK` of the lead, then the plunge.
    Slam { t0: f64, t1: f64, height: f64, lead: f64 },
}

/// One block's vertical life on its floor and what follows: the fall from a height landing at `t_land`, its bounces, the hits
/// it takes while it stands, and a tumble. Times in clip seconds, heights in edges above its floor.
#[derive(Clone, Debug)]
pub struct Motion {
    fall: Fall,
    pub t_land: f64,
    pub t_start: f64,
    segs: Vec<Seg>,
    /// (t, squash, whether it is a slam's)
    impacts: Vec<(f64, f64, bool)>,
    /// When it is at rest again.
    free: f64,
    /// The hits it moved on.
    pub moves: Vec<(&'static str, f64)>,
    pub tumble: Option<Thrown>,
}

impl Motion {
    pub fn new(t_land: f64, height: f64, fall: Fall) -> Motion {
        let t_start = t_land - (2.0 * height / fall.g).sqrt();
        let segs = vec![Seg::Arc { t0: t_start, t1: t_land, y0: height, v0: 0.0, turn: 0.0 }];
        let mut m = Motion { fall, t_land, t_start, segs, impacts: Vec::new(), free: 0.0, moves: Vec::new(), tumble: None };
        let v = fall.g * (t_land - t_start);
        m.impact(t_land, v, fall.bounce, m.squash(v), false);
        m
    }

    fn squash(&self, v: f64) -> f64 {
        self.fall.squash * (v / (2.0 * self.fall.g * REF_DROP).sqrt()).min(1.0)
    }

    /// An impact at speed `v`: a squash, then bounces until they are too low to see.
    fn impact(&mut self, mut t: f64, mut v: f64, e: f64, squash: f64, slam: bool) {
        self.impacts.push((t, squash, slam));
        loop {
            v *= e;
            if v < (2.0 * self.fall.g * MIN_HOP).sqrt() {
                self.free = t;
                return;
            }
            let dur = 2.0 * v / self.fall.g;
            self.segs.push(Seg::Arc { t0: t, t1: t + dur, y0: 0.0, v0: v, turn: 0.0 });
            self.impacts.push((t + dur, self.squash(v), false));
            t += dur;
        }
    }

    /// A hop off the floor at `t` (when the block stands there), `turn` degrees about its x axis on the way.
    pub fn jump(&mut self, t: f64, height: f64, turn: f64) -> bool {
        if t < self.free - 1e-9 {
            return false;
        }
        let v = (2.0 * self.fall.g * height).sqrt();
        let dur = 2.0 * v / self.fall.g;
        self.segs.push(Seg::Arc { t0: t, t1: t + dur, y0: 0.0, v0: v, turn });
        self.impact(t + dur, v, self.fall.bounce, self.squash(v), false);
        self.moves.push(("jump", t));
        true
    }

    /// Lifted over the first part of `lead` before `t`, slammed down onto the floor on `t`.
    pub fn slam(&mut self, t: f64, height: f64, lead: f64, squash: f64) -> bool {
        if t - lead < self.free - 1e-9 {
            return false;
        }
        self.segs.push(Seg::Slam { t0: t - lead, t1: t, height, lead });
        let v = 2.0 * height / ((1.0 - SLAM_PEAK) * lead);
        self.impact(t, v, self.fall.bounce * SLAM_BOUNCE, squash, true);
        self.moves.push(("slam", t));
        true
    }

    /// (height above the floor, upward speed, turn about x in degrees) at clip second `t`.
    pub fn height(&self, t: f64) -> [f64; 3] {
        let on = |s: &&Seg| {
            let (Seg::Arc { t0, t1, .. } | Seg::Slam { t0, t1, .. }) = s;
            t >= *t0 && t < *t1
        };
        match self.segs.iter().rev().find(on) {
            None => [0.0; 3],
            Some(Seg::Arc { t0, t1, y0, v0, turn }) => {
                let tau = t - t0;
                [y0 + v0 * tau - 0.5 * self.fall.g * tau * tau, v0 - self.fall.g * tau, turn * tau / (t1 - t0)]
            }
            Some(Seg::Slam { t0, height, lead, .. }) => {
                let u = (t - t0) / lead;
                if u < SLAM_PEAK {
                    let (s, c) = (0.5 * PI * u / SLAM_PEAK).sin_cos();
                    [height * s, height * (0.5 * PI / (SLAM_PEAK * lead) * c), 0.0]
                } else {
                    let w = (u - SLAM_PEAK) / (1.0 - SLAM_PEAK);
                    [height * (1.0 - w * w), height * (-2.0 * w / ((1.0 - SLAM_PEAK) * lead)), 0.0]
                }
            }
        }
    }

    /// The squash of the block's own impacts, and of the slams, which press every block of a pile at once (the pile shortens
    /// with them: a block's floor sinks by its row times the slam's squash).
    pub fn squash_at(&self, t: f64) -> [f64; 2] {
        let mut out = [0.0; 2];
        for (at, amp, slam) in &self.impacts {
            let tau = t - at;
            if *amp > 0.0 && tau >= 0.0 {
                out[*slam as usize] += amp * (-tau / SQUASH_TAU).exp() * (2.0 * PI * tau / SQUASH_PERIOD).cos();
            }
        }
        out
    }
}

/// A block's keys, one a clip frame from `first` on: its centre (edges), its turn and its scale.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Keys {
    pub first: i64,
    pub loc: Vec<DVec3>,
    pub quat: Vec<Quat>,
    pub scale: Vec<DVec3>,
}

/// How the block world stands on its panel, for a block that falls out of the picture.
struct World {
    r: DMat3,
    edge: f64,
    y: f64,
    /// The bottom of the picture.
    bottom: Option<f64>,
}

/// The keys of a block from its first frame on screen to the last, and the clip frame it is gone from. A tumbling block lands
/// on the floor with `on_floor`; otherwise it is gone when its life is over or, in the picture's own type, when it has fallen
/// below the picture.
fn sample(b: &Block, m: &Motion, fps: f64, world: &World, spin: f64, on_floor: bool) -> (Keys, i64) {
    // its turn before any tumble: tilted as it falls, turning at a steady rate to lie flat on the impact; a hop's turn
    let orient = |t: f64, turn: f64| {
        if turn != 0.0 {
            quat(DVec3::X, turn.to_radians())
        } else if t < m.t_land && spin > 0.0 {
            let r = (m.t_land - t) / (m.t_land - m.t_start).max(1e-9);
            quat(b.fall_axis, spin.to_radians() * b.fall_share * r)
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    };
    let n = (b.off - b.on).max(0) as usize;
    let mut k = Keys { first: b.on, loc: Vec::with_capacity(n), quat: Vec::with_capacity(n), scale: Vec::with_capacity(n) };
    let time = |f: i64| f as f64 / fps;
    let thrown = m.tumble.map_or(b.off, |by| (b.on..b.off).find(|f| time(*f) >= by.t).unwrap_or(b.off));
    for f in b.on..thrown {
        let t = time(f);
        let [y, _, turn] = m.height(t);
        let [own, slam] = m.squash_at(t);
        let s = own + slam;
        let base = (b.rest.y - 0.5) * (1.0 - slam);
        k.loc.push(DVec3::new(b.rest.x, base + y + 0.5 * (1.0 - s), b.rest.z));
        k.quat.push(orient(t, turn));
        k.scale.push(DVec3::new(1.0 + 0.5 * s, 1.0 - s, 1.0 + 0.5 * s));
    }
    let mut off = b.off;
    if let Some(by) = m.tumble.filter(|_| thrown < b.off) {
        let [y, v, turn] = m.height(by.t);
        let p0 = b.rest + DVec3::new(0.0, y, 0.0);
        let by_v = Thrown { v: DVec3::new(by.v.x, v + by.v.y, by.v.z), ..by };
        let ts: Vec<f64> = (thrown..b.off).map(time).collect();
        let (mut loc, mut turns) = tumble_path(p0, orient(by.t, turn), &by_v, m.fall.g, m.fall.bounce, &ts, on_floor);
        if let Some(bottom) = world.bottom {
            // out of the picture: gone
            let top = |p: &DVec3| world.edge * world.r.row(1).dot(*p) + world.y + world.edge * REACH;
            if let Some(cut) = loc.iter().position(|p| top(p) < bottom) {
                loc.truncate(cut);
                turns.truncate(cut);
                off = thrown + cut as i64;
            }
        }
        k.scale.resize(k.loc.len() + loc.len(), DVec3::ONE);
        k.loc.extend(loc);
        k.quat.extend(turns);
    }
    one_way(&mut k.quat);
    (k, off)
}

/// The keys to keep of a channel sampled on whole frames: the first, the last and every key off the straight line through its
/// neighbours (dropping the others leaves linear keys exact on every frame).
pub fn thin(values: &[f64], tol: f64) -> Vec<usize> {
    let n = values.len();
    let off = |i: &usize| {
        *i == 0 || *i + 1 == n || (values[i - 1] - 2.0 * values[*i] + values[i + 1]).abs() > tol
    };
    (0..n).filter(off).collect()
}

/// A key of a block's channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub frame: f64,
    pub value: f64,
    /// Held to the next key; else linear.
    pub held: bool,
}

/// The keys of a block's object, straight runs dropped.
#[derive(Clone, Debug)]
pub struct Channels {
    pub location: [Vec<Key>; 3],
    /// w, x, y, z
    pub rotation: [Vec<Key>; 4],
    /// stepped from 0 to the first key, and back to 0 on the frame it is gone from
    pub scale: [Vec<Key>; 3],
}

/// The keys of block `b` on the scene's frames (`frame0`: the clip's first).
pub fn channels(b: &Block, frame0: i64) -> Channels {
    let k = &b.keys;
    let from = (frame0 + k.first) as f64;
    let moving = |values: Vec<f64>| -> Vec<Key> {
        thin(&values, TOL).into_iter().map(|i| Key { frame: from + i as f64, value: values[i], held: false }).collect()
    };
    let sized = |c: usize| {
        let values: Vec<f64> = [0.0].into_iter().chain(k.scale.iter().map(|s| s[c])).chain([0.0]).collect();
        let n = values.len();
        let mut keep = thin(&values, TOL);
        if let Err(at) = keep.binary_search(&(n - 2)) {
            keep.insert(at, n - 2);
        }
        let key = |i: usize| Key {
            frame: if i == n - 1 { (frame0 + b.off) as f64 } else { from - 1.0 + i as f64 },
            value: values[i],
            held: i == 0 || i == n - 2,
        };
        keep.into_iter().map(key).collect()
    };
    Channels {
        location: std::array::from_fn(|c| moving(k.loc.iter().map(|v| v[c]).collect())),
        rotation: std::array::from_fn(|c| moving(k.quat.iter().map(|q| q[c]).collect())),
        scale: std::array::from_fn(sized),
    }
}

// ------------------------------------------------------------------------------------------------- the plan
/// What a face shows.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Face {
    /// Lyric text: never printed.
    Glyph(String),
    Picture(&'static str),
    Plain,
}

/// What a block's six faces show, in [`FACES`]' order, and how; blocks with one letter share it.
#[derive(Clone, PartialEq)]
pub struct MeshSpec {
    pub faces: [Face; 6],
    pub printed: bool,
    pub relief: f64,
    pub round: f64,
    pub rim: bool,
}

impl fmt::Debug for MeshSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MeshSpec(printed={}, rim={})", self.printed, self.rim)
    }
}

/// One block.
#[derive(Clone, Debug)]
pub struct Block {
    /// `l<line>w<word>c<letter>`, a label's `c<k>`.
    pub tag: String,
    /// None for a label.
    pub lyric: Option<[i64; 2]>,
    /// Its place in its word, from 1.
    pub char: usize,
    /// The colours of its slots: wood, the six faces' paint, ink, then its pictures'.
    pub colors: Vec<String>,
    pub mesh: Arc<MeshSpec>,
    /// Its centre at rest, edges.
    pub rest: DVec3,
    /// Clip frame.
    pub land: i64,
    /// The lyric line it belongs to, from 0 in the selection.
    group: usize,
    /// It is on screen in the clip frames [on, off).
    pub on: i64,
    pub off: i64,
    fall_axis: DVec3,
    fall_share: f64,
    pub keys: Keys,
    pub moves: Vec<(&'static str, f64)>,
}

/// A line knocked off.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Knock {
    /// Clip seconds.
    pub t: f64,
    pub blocks: usize,
}

/// What was built, in numbers.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Summary {
    pub style: &'static str,
    pub label: bool,
    pub blocks: usize,
    pub words: usize,
    pub lines: Vec<i64>,
    pub layout: &'static str,
    pub rows: Vec<usize>,
    pub next: &'static str,
    pub edge: f64,
    pub view: [f64; 2],
    pub fits: bool,
    pub skipped: Vec<[i64; 2]>,
    /// Clip frames.
    pub first_frame: Option<i64>,
    pub last_frame: Option<i64>,
    pub cut_frame: Option<i64>,
    pub hits: BTreeMap<&'static str, usize>,
    pub moves: BTreeMap<&'static str, usize>,
    pub tumbles: Vec<Knock>,
    pub crash: Option<f64>,
    pub meshes: usize,
}

/// The blocks of an entry, the block world's place in the panel frame (edges to panel metres) and what was built.
#[derive(Clone, Debug)]
pub struct Plan {
    pub blocks: Vec<Block>,
    pub edge: f64,
    pub matrix: DMat4,
    pub summary: Summary,
}

fn neighbour(c: char, step: i64) -> String {
    let turn = |base: u8, n: i64| ((base as i64 + (c as i64 - base as i64 + step).rem_euclid(n)) as u8 as char).to_string();
    match c {
        'A'..='Z' => turn(b'A', 26),
        'a'..='z' => turn(b'a', 26),
        '0'..='9' => turn(b'0', 10),
        _ => c.to_string(),
    }
}

fn swapped(c: char) -> String {
    if c.is_uppercase() {
        c.to_lowercase().collect()
    } else if c.is_lowercase() {
        c.to_uppercase().collect()
    } else {
        c.to_string()
    }
}

/// Whether the font draws a string.
pub type Draws<'a> = dyn Fn(&str) -> bool + 'a;

/// What the faces of a block whose front shows `c` show (a face whose glyph the font cannot draw is left plain), and the
/// colours of its picture slots.
pub fn face_plan(c: char, o: &Options, draws: Option<&Draws>) -> (MeshSpec, Vec<&'static str>) {
    let code = c as usize;
    let mut extra = Vec::new();
    let what = what_on(o.sides);
    let faces = std::array::from_fn(|i| {
        let glyph = match i.checked_sub(1).map(|i| what[i]) {
            None => return Face::Glyph(c.to_string()),
            Some(What::Plain) => return Face::Plain,
            Some(What::Picture) => {
                let name = o.pictures[(code * 7 + i * 5) % o.pictures.len()];
                for (col, _) in picture(name) {
                    if !extra.contains(&col) {
                        extra.push(col);
                    }
                }
                return Face::Picture(name);
            }
            Some(What::Case) => swapped(c),
            Some(What::Step(n)) => neighbour(c, n),
            Some(What::Digit) => (code % 9 + 1).to_string(),
        };
        if draws.is_none_or(|d| d(&glyph)) { Face::Glyph(glyph) } else { Face::Plain }
    });
    let spec = MeshSpec { faces, printed: o.letter == "printed", relief: o.relief, round: o.round, rim: o.rim };
    (spec, extra)
}

fn colors(k: usize, spec: &MeshSpec, extra: &[&str], o: &Options) -> Vec<String> {
    let paint = |(f, step): (&Face, usize)| match f {
        Face::Picture(_) => o.ground.clone(),
        _ => o.paint[(k + step) % o.paint.len()].clone(),
    };
    let faces = spec.faces.iter().zip(PAINT_STEP).map(paint);
    let extra = extra.iter().map(|c| c.to_string());
    std::iter::once(o.wood.clone()).chain(faces).chain([o.ink.clone()]).chain(extra).collect()
}

/// What a build knows beside the entry.
#[derive(Clone, Copy, Default)]
pub struct Stage<'a> {
    pub fps: f64,
    pub frame0: i64,
    /// The loaded timeline (sung words).
    pub tl: Option<&'a serde_json::Value>,
    /// The entry's panel (m; frame heights for screen type); without one `size` is the edge.
    pub panel: Option<[f64; 2]>,
    /// The top and bottom of the picture in the panel frame (screen type): blocks drop in from above it and a tumbling block is
    /// gone below it; without them they start just above the panel (or 6 edges up).
    pub picture: Option<[f64; 2]>,
    /// The [audio] hits file, for `blocks.hits`.
    pub hits: Option<&'a serde_json::Map<String, serde_json::Value>>,
    /// The clip frame a label's blocks are gone from without `blocks.to` (the end of the build).
    pub end: Option<i64>,
    pub screen: bool,
    pub draws: Option<&'a Draws<'a>>,
}

/// The blocks of a `[[text]]` set in blocks, placed and keyed.
pub fn plan(entry: &Table, stage: &Stage) -> Result<Plan> {
    named(entry, |_| planned(entry, stage))
}

fn unit_vec(x: f64, y: f64, z: f64) -> DVec3 {
    let v = DVec3::new(x, y, z);
    v / v.length()
}

/// Blocks knocked off together: when, from where along x, which.
struct Knocked {
    t: f64,
    x: f64,
    blocks: Vec<usize>,
}

fn planned(entry: &Table, stage: &Stage) -> Result<Plan> {
    let o = checked(entry, stage.screen)?;
    let Stage { fps, frame0, panel, picture, .. } = *stage;
    let lyr = entry.get("lyrics").and_then(Value::as_table);
    let label = lyr.is_none();
    let words = match lyr {
        None => {
            let end = stage.end.unwrap_or(NEVER);
            label_units(entry.get("text"), o.to.map_or(end, |t| cut_frame(t, fps, frame0)))?
        }
        Some(lyr) => {
            let tl = stage.tl.ok_or_else(|| anyhow!("the sung words need the timeline"))?;
            lyric_units(lyr, tl, fps, frame0)?
        }
    };
    let Words { units, first, cut, lines, label_rows } = words;
    let (units, empty): (Vec<Unit>, Vec<Unit>) = units.into_iter().partition(|u| !u.letters.is_empty());
    if units.is_empty() {
        bail!("nothing to set in blocks: no letter or digit in the words");
    }
    if let Some(draws) = stage.draws {
        for u in &units {
            if let Some(j) = u.letters.iter().position(|c| !draws(c.encode_utf8(&mut [0; 4]))) {
                let of = if label { format!("word {} of the label", u.word) } else { format!("word ({}, {})", u.line, u.word) };
                bail!("the font draws nothing for letter {} of {of}", j + 1);
            }
        }
    }
    let r = view_matrix(o.view[0], o.view[1]);
    let (cen, rows) = layout(&units, &o, label_rows, &r, panel)?;
    let fit = fit_blocks(&cen.concat(), &r, panel, o.size, o.fit, o.align, o.valign, o.offset)?;
    let e = fit.edge;

    // every block: its landing, colours, faces and mesh
    let mut order: Vec<usize> = (0..units.len()).collect();
    if label {
        order.sort_by(|a, b| cen[*a][0].y.total_cmp(&cen[*b][0].y)); // the lowest row first
    }
    let land0 = (o.land * fps + 0.4).floor() as i64;
    let mut meshes: HashMap<char, (Arc<MeshSpec>, Vec<&str>)> = HashMap::new();
    let mut blocks: Vec<Block> = Vec::new();
    for i in order {
        let u = &units[i];
        for (j, c) in u.letters.iter().enumerate() {
            let k = blocks.len();
            let late = |n: usize| (n as f64 * o.fall.stagger * fps).round_ties_even() as i64;
            let (mesh, extra) = meshes.entry(*c).or_insert_with(|| {
                let (spec, extra) = face_plan(*c, &o, stage.draws);
                (Arc::new(spec), extra)
            });
            blocks.push(Block {
                tag: format!("l{}w{}c{}", u.line, u.word, j + 1),
                lyric: (!label).then_some([u.line, u.word]),
                char: j + 1,
                colors: colors(k, mesh, extra, &o),
                mesh: mesh.clone(),
                rest: cen[i][j],
                land: if label { land0 + late(k) } else { u.land + late(j) },
                group: u.group,
                on: 0,
                off: 0,
                fall_axis: DVec3::Z,
                fall_share: 1.0,
                keys: Keys::default(),
                moves: Vec::new(),
            });
        }
    }
    if label {
        // a label's tags in reading order, whatever order its blocks land in
        blocks.sort_by(|a, b| b.rest.y.total_cmp(&a.rest.y).then(a.rest.x.total_cmp(&b.rest.x)));
        blocks.iter_mut().enumerate().for_each(|(i, b)| b.tag = format!("c{}", i + 1));
    }

    // motion: fall, bounces, hits, tumbles
    let hash = |k: usize, n: i64| h01(&[k as i64, n]);
    let top = picture.map(|p| p[0]).or(panel.map(|p| 0.5 * p[1]));
    let up = r.row(1);
    let mut motions: Vec<Motion> = Vec::with_capacity(blocks.len());
    for (k, b) in blocks.iter_mut().enumerate() {
        // from just above the picture (screen type), the panel, or `fall.height` edges
        let height = match (o.fall.height, top) {
            (Some(h), _) => h,
            (None, None) => 6.0,
            (None, Some(top)) => {
                let rest = e * up.dot(b.rest) + fit.at.y;
                (((top - rest) / e + REACH) / up.y.max(0.2)).max(2.0)
            }
        };
        b.fall_axis = unit_vec(
            0.45 * (hash(k, 11) - 0.5),
            0.4 * (hash(k, 12) - 0.5),
            if hash(k, 13) < 0.5 { 1.0 } else { -1.0 },
        );
        b.fall_share = 0.6 + 0.4 * hash(k, 14);
        motions.push(Motion::new(b.land as f64 / fps, height, o.fall));
    }
    let pitch = 1.0 + o.gap;
    let xs: Vec<f64> = blocks.iter().map(|b| b.rest.x).collect();
    let mut knocks: Vec<Knocked> = Vec::new();
    if !label && o.next == "tumble" {
        // each line knocked off as the next one comes down
        let groups: Vec<usize> = units.iter().map(|u| u.group).collect::<BTreeSet<_>>().into_iter().collect();
        let of = |g: usize| (0..blocks.len()).filter(|k| blocks[*k].group == g).collect::<Vec<_>>();
        for w in groups.windows(2) {
            let (mine, next) = (of(w[0]), of(w[1]));
            let start = |k: &usize| motions[*k].t_start;
            let first = next.into_iter().reduce(|a, b| if start(&b) < start(&a) { b } else { a }).unwrap();
            let landed = mine.iter().map(|k| blocks[*k].land).max().unwrap() as f64 / fps + 0.05;
            knocks.push(Knocked { t: start(&first).max(landed), x: xs[first], blocks: mine });
        }
    }
    if let Some(t) = o.crash {
        knocks.push(Knocked { t, x: np::mean(&xs), blocks: (0..blocks.len()).collect() });
    }
    let knock_at = |n: &Knocked, k: usize| n.t + o.tumble.gap * (xs[k] - n.x).abs() / pitch;

    // hits: in time order, each block moves when it stands on its floor
    let mut hits = BTreeMap::new();
    if !o.hits.is_empty() {
        let Some(lanes) = stage.hits else {
            bail!(
                "blocks.hits reads the [audio] hits file and the project names none (`mk timeline hits` writes it)"
            );
        };
        let mut events: Vec<(f64, &Hit)> = Vec::new();
        for h in &o.hits {
            let ts = lanes::pick(lanes, &h.on).map_err(|e| anyhow!("blocks.hits: {e}"))?;
            let kind = if let Move::Jump { .. } = h.kind { "jump" } else { "slam" };
            *hits.entry(kind).or_insert(0) += ts.len();
            events.extend(ts.into_iter().map(|t| (t, h)));
        }
        events.sort_by(|a, b| np::order(a.0, b.0));
        let x_min = xs.iter().copied().fold(f64::INFINITY, f64::min);
        let mut gone = vec![cut as f64 / fps; blocks.len()];
        for n in &knocks {
            n.blocks.iter().for_each(|k| gone[*k] = gone[*k].min(knock_at(n, *k)));
        }
        for (t, h) in events {
            // on the hit's frame (the words' landing rule), rippling along x
            let on = landing_frame(t, fps, None) as f64 / fps;
            for (k, m) in motions.iter_mut().enumerate() {
                let t = on + h.wave * (xs[k] - x_min) / pitch;
                if t < gone[k] {
                    match h.kind {
                        Move::Jump { turn } => m.jump(t, h.height, turn),
                        Move::Slam { lead, squash } => m.slam(t, h.height, lead, squash),
                    };
                }
            }
        }
    }
    let tb = &o.tumble;
    let mut tumbles = Vec::with_capacity(knocks.len());
    for n in &knocks {
        let mut thrown = 0;
        for &k in &n.blocks {
            let t = knock_at(n, k);
            if motions[k].tumble.is_some_and(|by| by.t <= t) {
                continue;
            }
            let away = xs[k] - n.x;
            let left = xs[k] < n.x - 0.25 || !(xs[k] > n.x + 0.25) && hash(k, 21) >= 0.5;
            let side = if left { -1.0 } else { 1.0 };
            let near = 1.0 / (1.0 + 0.15 * away.abs());
            motions[k].tumble = Some(Thrown {
                t,
                v: DVec3::new(
                    side * tb.kick * (0.6 + 0.4 * hash(k, 22)) * (0.5 + 0.5 * near),
                    tb.pop * (0.7 + 0.3 * hash(k, 23)),
                    tb.kick * 0.5 * (0.3 + 0.7 * hash(k, 24)),
                ),
                axis: unit_vec(0.8 * (hash(k, 25) - 0.5), 0.6 * (hash(k, 26) - 0.5), -side),
                omega: tb.spin.to_radians() * (0.6 + 0.4 * hash(k, 27)),
            });
            thrown += 1;
        }
        tumbles.push(Knock { t: np::py_round(n.t, 4), blocks: thrown });
    }

    // frames on screen and keys
    let world = World { r, edge: e, y: fit.at.y, bottom: picture.map(|p| p[1]) };
    let every: BTreeSet<[i64; 2]> = blocks.iter().filter_map(|b| b.lyric).collect();
    let mut kept: Vec<Block> = Vec::with_capacity(blocks.len());
    for (mut b, m) in blocks.into_iter().zip(motions) {
        let on = (m.t_start * fps - 1e-6).ceil() as i64;
        b.on = first.map_or(on, |f| on.max(f));
        // flown off: gone after its life (lying on the floor: to the cut)
        let life = m.tumble.filter(|_| !tb.floor).map(|by| ((by.t + tb.life) * fps).ceil() as i64);
        b.off = life.map_or(cut, |l| cut.min(l));
        if b.off <= b.on {
            continue;
        }
        (b.keys, b.off) = sample(&b, &m, fps, &world, o.fall.spin, tb.floor);
        if b.off > b.on {
            b.moves = m.moves;
            kept.push(b);
        }
    }
    let shown: BTreeSet<[i64; 2]> = kept.iter().filter_map(|b| b.lyric).collect();
    let mut skipped = Vec::new();
    if !label {
        // words with no letter, and words none of whose blocks is ever up
        skipped.extend(empty.iter().map(|u| [u.line, u.word]));
        skipped.extend(every.difference(&shown));
    }
    let mut moves = BTreeMap::new();
    kept.iter().flat_map(|b| &b.moves).for_each(|m| *moves.entry(m.0).or_insert(0) += 1);
    let summary = Summary {
        style: "blocks",
        label,
        blocks: kept.len(),
        words: if label { units.len() } else { shown.len() },
        lines,
        layout: o.layout,
        rows,
        next: o.next,
        edge: np::py_round(e, 6),
        view: o.view,
        fits: fit.fits,
        skipped,
        first_frame: kept.iter().map(|b| b.land).min(),
        last_frame: kept.iter().map(|b| b.land).max(),
        cut_frame: (cut < NEVER).then_some(cut),
        hits,
        moves,
        tumbles,
        crash: o.crash,
        meshes: kept.iter().map(|b| Arc::as_ptr(&b.mesh)).collect::<BTreeSet<_>>().len(),
    };
    let matrix = DMat4::from_mat3_translation(r * e, fit.at);
    Ok(Plan { blocks: kept, edge: e, matrix, summary })
}

// ------------------------------------------------------------------------------------------------- geometry
/// A block's mesh in its own frame (edge 1, centred): polygons as loops, a normal per loop and a material slot per polygon (0
/// wood, 1-6 the faces' paint, 7 ink, 8 on the pictures' colours in `extra`'s order).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub v: Vec<DVec3>,
    pub loops: Vec<u32>,
    pub sizes: Vec<u32>,
    pub normals: Vec<DVec3>,
    pub mats: Vec<u32>,
    pub extra: Vec<&'static str>,
}

/// Points within 1e-7 are one: the kept points' places, in order of position, and each point's number among them.
fn weld<const N: usize>(points: impl Iterator<Item = [f64; N]>) -> (Vec<usize>, Vec<u32>) {
    let key: Vec<[i64; N]> = points.map(|p| p.map(|x| (x / 1e-7).round_ties_even() as i64)).collect();
    let mut order: Vec<usize> = (0..key.len()).collect();
    order.sort_by_key(|i| key[*i]);
    let (mut first, mut number): (Vec<usize>, _) = (Vec::new(), vec![0; key.len()]);
    for i in order {
        if first.last().is_none_or(|f| key[*f] != key[i]) {
            first.push(i);
        }
        number[i] = first.len() as u32 - 1;
    }
    (first, number)
}

/// A rounded cube.
struct Cube {
    v: Vec<DVec3>,
    n: Vec<DVec3>,
    quads: Vec<[u32; 4]>,
    /// Each quad's face when it is its flat painted square, None for the wooden round.
    face: Vec<Option<usize>>,
}

/// A unit cube, centred, with its edges and corners rounded at radius `r`.
fn rounded_cube(r: f64) -> Cube {
    let a = 0.5 - r;
    let t: Vec<f64> = (0..=ARC_STEPS).map(|i| a + r * (45.0 * i as f64 / ARC_STEPS as f64).to_radians().tan()).collect();
    let axis: Vec<f64> = t.iter().rev().map(|x| -x).chain(t.iter().copied()).collect();
    let n = axis.len();
    let (mut v, mut nrm) = (Vec::with_capacity(6 * n * n), Vec::with_capacity(6 * n * n));
    let (mut quads, mut face) = (Vec::new(), Vec::new());
    for (fi, [out, u, w]) in FRAMES.into_iter().enumerate() {
        let base = (fi * n * n) as u32;
        for x in &axis {
            for y in &axis {
                let p = out * 0.5 + *x * u + *y * w;
                let q = p.clamp(DVec3::splat(-a), DVec3::splat(a));
                let d = p - q;
                let d = d / d.length();
                v.push(q + r * d);
                nrm.push(d);
            }
        }
        let n = n as u32;
        for i in 0..n - 1 {
            for j in 0..n - 1 {
                quads.push([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1].map(|k| base + k));
                let mid = ARC_STEPS as u32; // the interval from -a to a: the painted square
                face.push((i == mid && j == mid).then_some(fi));
            }
        }
    }
    let (first, number) = weld(v.iter().map(|p| p.to_array()));
    quads.iter_mut().flatten().for_each(|i| *i = number[*i as usize]);
    Cube { v: first.iter().map(|i| v[*i]).collect(), n: first.iter().map(|i| nrm[*i]).collect(), quads, face }
}

/// A flat shape: points and counter-clockwise triangles.
#[derive(Clone, Debug, Default)]
pub struct Flat {
    pub v: Vec<DVec2>,
    pub t: Vec<[u32; 3]>,
}

/// A star-shaped polygon (about its centroid) as counter-clockwise triangles.
fn fan(mut p: Vec<DVec2>) -> Flat {
    let m = p.len();
    let area: f64 = (0..m).map(|i| p[i].perp_dot(p[(i + 1) % m])).sum();
    if area < 0.0 {
        p.reverse();
    }
    let c = p.iter().sum::<DVec2>() / m as f64;
    p.insert(0, c);
    let m = m as u32;
    Flat { v: p, t: (0..m).map(|i| [0, 1 + i, 1 + (i + 1) % m]).collect() }
}

impl Shape {
    fn flat(self) -> Flat {
        match self {
            Shape::Poly(p) => fan(p),
            Shape::Disc { at: [cx, cy], r: [rx, ry], deg } => {
                let (s, c) = deg.to_radians().sin_cos();
                let point = |a: f64| {
                    let (x, y) = (rx * a.cos(), ry * a.sin());
                    DVec2::new(cx + c * x - s * y, cy + s * x + c * y)
                };
                fan(np::linspace_open(0.0, 2.0 * PI, 24).into_iter().map(point).collect())
            }
        }
    }
}

/// A square ring (half sizes `outer` > `inner`).
fn ring(outer: f64, inner: f64) -> Flat {
    let square = |h: f64| [[-h, -h], [h, -h], [h, h], [-h, h]].map(DVec2::from);
    let t = (0..4).flat_map(|k| {
        let k1 = (k + 1) % 4;
        [[k, k1, 4 + k1], [k, 4 + k1, 4 + k]]
    });
    Flat { v: [square(outer), square(inner)].concat(), t: t.collect() }
}

/// Where a flat shape goes on a face.
struct Place {
    face: usize,
    slot: u32,
    /// How high it stands; None: printed.
    relief: Option<f64>,
    /// Further out of the face.
    lift: f64,
}

impl Mesh {
    fn polygon(&mut self, slot: u32, corners: &[u32], normal: impl Fn(u32) -> DVec3) {
        self.loops.extend_from_slice(corners);
        self.sizes.push(corners.len() as u32);
        self.normals.extend(corners.iter().map(|c| normal(*c)));
        self.mats.push(slot);
    }

    /// A flat shape on a face: printed, a skin just above it; raised, a slab standing on it, walls round its outline.
    fn slab(&mut self, flat: &Flat, at: &Place) {
        let (first, number) = weld(flat.v.iter().map(|p| p.to_array()));
        let v: Vec<DVec2> = first.iter().map(|i| flat.v[*i]).collect();
        let mut tris: Vec<[u32; 3]> = flat.t.iter().map(|t| t.map(|i| number[i as usize])).collect();
        tris.retain(|[a, b, c]| a != b && b != c && c != a);
        if tris.is_empty() {
            return;
        }
        let [out, u, w] = FRAMES[at.face];
        let base = self.v.len() as u32;
        let point = |p: DVec2, h: f64| 0.5 * out + p.x * u + p.y * w + (h + at.lift) * out;
        let height = at.relief.unwrap_or(PRINT_LIFT);
        self.v.extend(v.iter().map(|p| point(*p, height)));
        for t in &tris {
            self.polygon(at.slot, &t.map(|i| base + i), |_| out);
        }
        if at.relief.is_none() {
            return;
        }
        let edges: BTreeSet<[u32; 2]> = tris.iter().flat_map(|[a, b, c]| [[*a, *b], [*b, *c], [*c, *a]]).collect();
        let border: Vec<[u32; 2]> = edges.iter().filter(|[a, b]| !edges.contains(&[*b, *a])).copied().collect();
        let foot: BTreeSet<u32> = border.iter().flatten().copied().collect();
        let mut low = vec![0; v.len()];
        for i in foot {
            low[i as usize] = self.v.len() as u32;
            self.v.push(point(v[i as usize], -SINK));
        }
        for [a, b] in border {
            let d = v[b as usize] - v[a as usize];
            let long = d.x.hypot(d.y);
            if long < 1e-12 {
                continue;
            }
            let n = d.y / long * u + -d.x / long * w;
            self.polygon(at.slot, &[low[a as usize], low[b as usize], base + b, base + a], |_| n);
        }
    }
}

/// A glyph's outline at em size 1 scaled so a capital is `cap` edges tall (shrunk to stay inside a `within` square) and
/// centred on its own ink.
fn glyph_fit(v: &mut [DVec2], cap_ratio: f64, cap: f64, within: f64) {
    let (lo, hi) = v.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let mut s = cap / cap_ratio;
    let size = ((hi - lo) * s).max_element();
    if size > within {
        s *= within / size;
    }
    let mid = 0.5 * (lo + hi);
    v.iter_mut().for_each(|p| *p = (*p - mid) * s);
}

/// The mesh of a block (`glyph`: a string's filled outline at em size 1, or None) for a font whose capital is `cap_ratio` em
/// tall.
pub fn block_mesh(spec: &MeshSpec, glyph: &dyn Fn(&str) -> Option<Flat>, cap_ratio: f64) -> Mesh {
    let cube = rounded_cube(spec.round);
    let flat = 1.0 - 2.0 * spec.round;
    let mut m = Mesh { v: cube.v, ..Mesh::default() };
    for (q, face) in cube.quads.iter().zip(cube.face) {
        m.polygon(face.map_or(SLOT_WOOD, |f| 1 + f as u32), q, |i| cube.n[i as usize]);
    }
    let relief = (!spec.printed).then_some(spec.relief);
    for (face, content) in spec.faces.iter().enumerate() {
        match content {
            Face::Plain => (),
            Face::Glyph(c) => {
                let Some(mut g) = glyph(c) else { continue };
                let outer = 0.5 * flat - RIM_INSET;
                let inner = outer - RIM_WIDTH;
                let (within, cap) =
                    if spec.rim { (2.0 * inner - 0.06, 0.56 * flat) } else { (0.84 * flat, 0.66 * flat) };
                glyph_fit(&mut g.v, cap_ratio, cap, within);
                let at = Place { face, slot: SLOT_INK, relief, lift: 0.0 };
                m.slab(&g, &at);
                if spec.rim {
                    m.slab(&ring(outer, inner), &at);
                }
            }
            Face::Picture(name) => {
                for (i, (col, shape)) in picture(name).into_iter().enumerate() {
                    let k = m.extra.iter().position(|c| *c == col).unwrap_or_else(|| {
                        m.extra.push(col);
                        m.extra.len() - 1
                    });
                    let mut part = shape.flat();
                    part.v.iter_mut().for_each(|p| *p *= 0.8 * flat);
                    m.slab(&part, &Place { face, slot: SLOT_EXTRA + k as u32, relief: None, lift: 0.0005 * i as f64 });
                }
            }
        }
    }
    m
}
