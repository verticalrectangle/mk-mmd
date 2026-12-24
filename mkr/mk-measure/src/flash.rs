//! How many times a second a video flashes, after the general and the red flash of WCAG 2.3.1.
//!
//! The picture is judged on *spots* a ninth of its short side across, so that moving stripes and tiles do not count. A spot
//! changes when its light has gone 0.1 or more away from its last peak or valley, the darker side under 0.8. Changes of many
//! spots the same way within a twelfth of a second are one change of the picture; two opposite ones are a flash. Two areas:
//!
//! - *picture*: a quarter of the whole frame. The limit: 3 flashes in any second.
//! - *phone*: a quarter of any field of 10 degrees, as the rule has it, on a phone at 30 cm: its short side is about 12.4
//!   degrees, a spot 1.38, a field 7 x 7 spots wherever it lies, a quarter of it (0.006 sr) 11 spots.
//!
//! A *red* change is one to or from a saturated red (R / (R + G + B) of 0.8 or more in linear light) that goes over 0.2 in the
//! CIE 1976 chromaticity diagram. Black has no chromaticity: it stands at white's place, and a red so dark that
//! R - G - B is under 1/16 is no red (an encoder's noise in the dark is).

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use mk_base::colour::{luminance, srgb_to_linear};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::video::Video;
use crate::{Answer, frames, map, text, usage};

/// Flashes in a second a video may have.
pub const LIMIT: f64 = 3.0;
/// Pixels a spot is wide and high in the decoded frames.
const PX: usize = 6;
/// Spots a field of 10 degrees is wide and high, and how many of them are a quarter of it.
pub const FIELD: usize = 7;
const QUARTER: usize = 11;

const HELP: &str = "\
How many times a second the picture flashes (WCAG 2.3.1: a flash is two opposite changes of 0.1 or more in relative
luminance, the darker side under 0.8). Exit code 1 when any second has more than 3 over the whole picture.

  picture  the changes that cover a quarter of the frame: the limit
  phone    the changes that cover a quarter of some 10-degree field of a phone at 30 cm: stricter, reported only
  red      the same two for changes to or from a saturated red; over the picture it is a limit too
A second starts at `from`; `changes` are its frames, + lighter or - darker (red: + into red, - out of it).

Judge the full-size encode: a half-size one reads other numbers. Passing does not make a video safe for a photosensitive
viewer: it is a help.

Examples:
  mk video flashes out/film.mp4
  mk video flashes out/film.mp4 --at 549,1700                       # where on the picture these changes lie
  mk video flashes out/film.mp4 --map flashes.jpg --span 580:840    # the worst seconds of a stretch, drawn
";

/// how many times a second the picture flashes, and where on it
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// the encoded video, at full size
    pub video: PathBuf,
    /// where the change of light at these frames lies, spot by spot (a frame spec: 549 or 100,200:210)
    #[arg(long, value_name = "FRAMES")]
    pub at: Option<String>,
    /// draw where the worst seconds of the phone measure flash
    #[arg(long, value_name = "OUT.jpg")]
    pub map: Option<PathBuf>,
    /// the frames --map looks at (default: all)
    #[arg(long, value_name = "A:B", requires = "map")]
    pub span: Option<String>,
    /// also ask ffmpeg's own detector (1 = its limit); slower
    #[arg(long)]
    pub detector: bool,
    /// decode on the graphics card (waits for the GPU lock): the same numbers for a fifth of the processor's time
    #[arg(long)]
    pub card: bool,
    /// write every second's numbers, one a frame, to this file
    #[arg(long, value_name = "OUT.json")]
    pub windows: Option<PathBuf>,
}

/// How many frames the rule's times are at a video's frame rate.
#[derive(Clone, Copy, Debug)]
pub struct Times {
    pub second: usize,
    /// a twelfth of a second: changes within it are one
    together: usize,
}

impl Times {
    fn of(fps: f64) -> Times {
        let f = |v: f64| (v.round() as usize).max(1);
        Times { second: f(fps), together: f(fps / 12.0) }
    }

    /// The frames whose changes of spots a change of the picture at frame `f` may be made of, and the one after it.
    pub fn near(self, f: usize, n: usize) -> std::ops::Range<usize> {
        (f + 1).saturating_sub(self.together)..(f + 2).min(n)
    }
}

/// A change of light or of redness of many spots at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub frame: usize,
    /// lighter, or into red
    pub up: bool,
    /// spots that changed, of those looked at
    pub spots: usize,
}

/// What every spot did in every frame, row after row of spots.
#[derive(Default)]
pub struct Spots {
    /// spots across and down
    pub grid: [usize; 2],
    pub n: usize,
    /// relative luminance
    pub light: Vec<f64>,
    /// +1 where a spot changed to lighter in this frame, -1 to darker
    pub way: Vec<i8>,
    /// +1 where a spot changed into a saturated red, -1 out of one
    pub red: Vec<i8>,
}

/// A spot's last peak or valley, and which of the two it is.
#[derive(Clone, Copy)]
struct Light {
    end: f64,
    way: i8,
}

impl Light {
    fn step(&mut self, x: f64) -> i8 {
        let up = x - self.end >= 0.1 && self.end < 0.8 && self.way != 1;
        let down = self.end - x >= 0.1 && x < 0.8 && self.way != -1;
        let now = up as i8 - down as i8;
        if now != 0 {
            self.way = now;
        }
        if now != 0 || self.way == 1 && x > self.end || self.way == -1 && x < self.end {
            self.end = x;
        }
        now
    }
}

/// The CIE 1976 chromaticities of sRGB's red and white.
const RED: [f64; 2] = [0.450704, 0.522887];
const WHITE: [f64; 2] = [0.197840, 0.468336];

fn apart(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn chromaticity([r, g, b]: [f64; 3]) -> [f64; 2] {
    let x = 0.4124 * r + 0.3576 * g + 0.1805 * b;
    let y = luminance([r, g, b]);
    let z = 0.0193 * r + 0.1192 * g + 0.9505 * b;
    let all = x + 15.0 * y + 3.0 * z;
    if all > 0.0 { [4.0 * x / all, 9.0 * y / all] } else { WHITE }
}

/// Whether a spot stands in a saturated red, and the colour of this stay that is nearest to pure red (in it) or furthest from
/// it (out of it).
#[derive(Clone, Copy)]
struct Redness {
    inside: bool,
    end: [f64; 2],
}

impl Redness {
    fn of(c: [f64; 3]) -> Redness {
        Redness { inside: saturated(c), end: chromaticity(c) }
    }

    fn step(&mut self, c: [f64; 3]) -> i8 {
        let (at, red) = (chromaticity(c), saturated(c));
        if apart(self.end, at) > 0.2 && self.inside != red {
            *self = Redness { inside: red, end: at };
            return if red { 1 } else { -1 };
        }
        let nearer = apart(at, RED) < apart(self.end, RED);
        if if self.inside { red && nearer } else { !nearer } {
            self.end = at;
        }
        0
    }
}

fn saturated([r, g, b]: [f64; 3]) -> bool {
    r >= 0.8 * (r + g + b) && r - g - b > 1.0 / 16.0
}

/// Reads the whole video; with `detector`, `ffmpeg`'s own measure of every frame too.
pub fn read(video: &Video, detector: bool) -> Result<(Spots, Vec<f64>)> {
    let short = video.size[0].min(video.size[1]) as f64;
    let grid = video.size.map(|s| (s as f64 / short * 9.0).round() as usize);
    let size = grid.map(|g| g * PX);
    let mut pipe = if detector {
        let shrink = format!("scale={}:{}:flags=area,format=rgb24", size[0], size[1]);
        let graph = format!("[0:v:0]split[a][b];[a]{shrink}[s];[b]photosensitivity=bypass=1,metadata=print:file=pipe\\\\:2[d]");
        video.pipe(&[], &["-filter_complex", &graph, "-map", "[d]", "-f", "null", "-", "-map", "[s]"], size[0] * size[1] * 3)?
    } else {
        video.shrunk(size)?
    };
    let values: [f64; 256] = std::array::from_fn(|v| srgb_to_linear(v as f64 / 255.0));
    let m = grid[0] * grid[1];
    let mut out = Spots { grid, ..Spots::default() };
    let mut px = vec![0; size[0] * size[1] * 3];
    let mut colours = vec![[0.0; 3]; m];
    let mut state: Vec<(Light, Redness)> = Vec::new();
    while pipe.next(&mut px)? {
        colours.fill([0.0; 3]);
        for (y, row) in px.chunks_exact(size[0] * 3).enumerate() {
            for (x, run) in row.chunks_exact(PX * 3).enumerate() {
                let sum = &mut colours[y / PX * grid[0] + x];
                run.as_chunks::<3>().0.iter().for_each(|p| (0..3).for_each(|k| sum[k] += values[p[k] as usize]));
            }
        }
        colours.iter_mut().flatten().for_each(|v| *v /= (PX * PX) as f64);
        if state.is_empty() {
            state.extend(colours.iter().map(|c| (Light { end: luminance(*c), way: 0 }, Redness::of(*c))));
        }
        for (c, (l, r)) in colours.iter().zip(&mut state) {
            let x = luminance(*c);
            out.light.push(x);
            out.way.push(l.step(x));
            out.red.push(r.step(*c));
        }
        out.n += 1;
    }
    ensure!(out.n > 0, "{}: no frame could be read", video.path.display());
    if !detector {
        return Ok((out, Vec::new()));
    }
    let said = pipe.end()?.lines().filter_map(|l| l.split_once("photosensitivity.badness="));
    let badness: Vec<f64> = said.filter_map(|(_, v)| v.trim().parse().ok()).collect();
    ensure!(badness.len() == out.n, "{}: ffmpeg's detector judged {} of {} frames", video.path.display(), badness.len(), out.n);
    Ok((out, badness))
}

/// The changes of `least` or more of the spots `of` within the twelfth of a second up to a frame, neighbours always opposite.
/// Each spot's change is used once; of a cut that lifts some spots and lowers others the larger side counts.
pub fn changes(way: &[i8], width: usize, of: &[usize], least: usize, t: Times) -> Vec<Change> {
    let n = way.len() / width;
    // per frame, whether anything changed at all
    let busy: Vec<bool> = way.chunks_exact(width).map(|row| of.iter().any(|s| row[*s] != 0)).collect();
    let share = |from: usize, to: usize, up: bool| {
        let k = if up { 1 } else { -1 };
        of.iter().filter(|s| (from..=to).any(|f| way[f * width + **s] == k)).count()
    };
    let mut out: Vec<Change> = Vec::new();
    let mut free = 0;
    for i in 0..n {
        let from = free.max((i + 1).saturating_sub(t.together));
        if !busy[from..=i].contains(&true) {
            continue;
        }
        let (lighter, darker) = (share(from, i, true), share(from, i, false));
        let up = lighter >= darker;
        let spots = lighter.max(darker);
        if spots < least {
            continue;
        }
        // still growing: the next frame has it
        if i + 1 < n && share(free.max((i + 2).saturating_sub(t.together)), i + 1, up) > spots {
            continue;
        }
        if out.last().is_none_or(|c| c.up != up) {
            out.push(Change { frame: i, up, spots });
        }
        free = i + 1;
    }
    out
}

/// Flashes in the second from each frame on (a video shorter than a second is one).
fn rates(changes: &[Change], n: usize, t: Times) -> Vec<f64> {
    let mut before = vec![0usize; n + 1];
    changes.iter().for_each(|c| before[c.frame + 1] = 1);
    (0..n).for_each(|i| before[i + 1] += before[i]);
    (0..=n.saturating_sub(t.second)).map(|s| (before[(s + t.second).min(n)] - before[s]) as f64 / 2.0).collect()
}

/// The first of the largest.
pub fn worst(v: impl IntoIterator<Item = f64>) -> (usize, f64) {
    v.into_iter().enumerate().reduce(|a, b| if b.1 > a.1 { b } else { a }).unwrap_or_default()
}

/// The changes over one area and the flashes of every second.
pub struct Measured {
    /// the field's first row and column of spots
    pub at: [usize; 2],
    pub changes: Vec<Change>,
    pub rates: Vec<f64>,
}

/// A second's changes as `549- 561+`.
pub fn said(changes: &[Change], from: usize, second: usize) -> String {
    let within = changes.iter().filter(|c| c.frame >= from && c.frame < from + second);
    within.map(|c| format!("{}{}", c.frame, if c.up { '+' } else { '-' })).collect::<Vec<_>>().join(" ")
}

/// One kind of change (light or red) over the picture and over every field.
pub struct Kind {
    pub picture: Measured,
    pub fields: Vec<Measured>,
    /// the worst field of every second
    pub phone: Vec<f64>,
}

impl Kind {
    pub fn of(way: &[i8], [across, down]: [usize; 2], t: Times) -> Kind {
        let m = across * down;
        let n = way.len() / m;
        let over = |at, spots: &[usize], least| {
            let changes = changes(way, m, spots, least, t);
            Measured { at, rates: rates(&changes, n, t), changes }
        };
        let all: Vec<usize> = (0..m).collect();
        let places = (0..=down - FIELD).flat_map(|y| (0..=across - FIELD).map(move |x| [y, x])).collect::<Vec<_>>();
        let field = |[y, x]: [usize; 2]| {
            let spots: Vec<usize> = (0..FIELD * FIELD).map(|k| (y + k / FIELD) * across + x + k % FIELD).collect();
            over([y, x], &spots, QUARTER)
        };
        let (picture, fields) = rayon::join(|| over([0, 0], &all, m.div_ceil(4)), || places.into_par_iter().map(field).collect::<Vec<_>>());
        let phone = (0..picture.rates.len()).map(|s| fields.iter().map(|f| f.rates[s]).fold(0.0, f64::max)).collect();
        Kind { picture, fields, phone }
    }

    /// The field with the most flashes in the second from `s` on.
    pub fn field(&self, s: usize) -> &Measured {
        &self.fields[worst(self.fields.iter().map(|f| f.rates[s])).0]
    }

    fn report(&self, grid: [usize; 2], t: Times) -> Map<String, Value> {
        let one = |rates: &[f64], of: &dyn Fn(usize) -> Vec<(String, Value)>| {
            let (from, flashes) = worst(rates.iter().copied());
            let mut v = Map::from_iter([("worst".to_owned(), flashes.into())]);
            if flashes > 0.0 {
                v.insert("from".into(), from.into());
                v.extend(of(from));
            }
            v.insert("over".into(), over(rates, t).into());
            Value::from(v)
        };
        let picture = one(&self.picture.rates, &|s| vec![("changes".into(), said(&self.picture.changes, s, t.second).into())]);
        let phone = one(&self.phone, &|s| {
            let f = self.field(s);
            vec![("changes".into(), said(&f.changes, s, t.second).into()), ("field".into(), field(f.at, grid).into())]
        });
        Map::from_iter([("picture".to_owned(), picture), ("phone".to_owned(), phone)])
    }

    fn windows(&self) -> Value {
        let list = |m: &Measured| m.changes.iter().map(|c| json!([c.frame, c.up, c.spots])).collect::<Vec<_>>();
        let fields: Vec<_> = self.fields.iter().map(|f| json!({"at": f.at, "changes": list(f), "rates": f.rates})).collect();
        json!({"picture": self.picture.rates, "phone": self.phone, "changes": list(&self.picture), "fields": fields})
    }
}

/// Where a field lies: `rows 3-9 of 16, columns 0-6 of 9`, counted in spots from the top left.
pub fn field([y, x]: [usize; 2], [across, down]: [usize; 2]) -> String {
    format!("rows {y}-{} of {down}, columns {x}-{} of {across}", y + FIELD - 1, x + FIELD - 1)
}

/// The stretches with more than the limit, those less than half a second apart joined.
fn over(rates: &[f64], t: Times) -> Vec<Value> {
    let mut runs: Vec<[usize; 2]> = Vec::new();
    for s in (0..rates.len()).filter(|s| rates[*s] > LIMIT) {
        match runs.last_mut() {
            Some(r) if s - r[1] <= t.second / 2 => r[1] = s,
            _ => runs.push([s, s]),
        }
    }
    let one = |r: [usize; 2]| json!({"from": r[0], "to": r[1] + t.second - 1, "flashes": worst(rates[r[0]..=r[1]].iter().copied()).1});
    runs.into_iter().map(one).collect()
}

/// `ffmpeg`'s detector: 1 is its limit. Its first half second has no history to compare with.
fn detected(badness: &[f64], t: Times) -> Value {
    let from = t.second / 2;
    let mut runs: Vec<[usize; 2]> = Vec::new();
    for i in (from..badness.len()).filter(|i| badness[*i] > 1.0) {
        match runs.last_mut() {
            Some(r) if i - r[1] < t.second / 3 => r[1] = i,
            _ => runs.push([i, i]),
        }
    }
    let judged = badness.get(from..).unwrap_or_default();
    let share = judged.iter().filter(|b| **b > 1.0).count() as f64 / judged.len().max(1) as f64;
    let one = |r: &[usize; 2]| json!({"from": r[0], "to": r[1], "worst": worst(badness[r[0]..=r[1]].iter().copied()).1});
    json!({"share_over": share, "worst": worst(judged.iter().copied()).1, "over": runs.iter().map(one).collect::<Vec<_>>()})
}

impl Spots {
    /// Where the change at frame `f` lies: a row of signs a row of spots, and each spot's light before the change and at `f`.
    fn at(&self, f: usize, t: Times) -> Value {
        let [across, down] = self.grid;
        let m = across * down;
        let from = (f + 1).saturating_sub(t.together);
        let did = |s: usize, k: i8| (from..=f).any(|i| self.way[i * m + s] == k);
        let share = |k: i8| (0..m).filter(|s| did(*s, k)).count() as f64 / m as f64;
        let row = |y: usize, of: &dyn Fn(usize) -> String, gap: &str| (0..across).map(|x| of(y * across + x)).collect::<Vec<_>>().join(gap);
        let sign = |s: usize| if did(s, 1) { "+" } else if did(s, -1) { "-" } else { "." }.to_owned();
        let light = |s: usize| format!("{:.2}>{:.2}", self.light[(f.saturating_sub(t.together + 1)) * m + s], self.light[f * m + s]);
        json!({
            "frame": f,
            "lighter": share(1),
            "darker": share(-1),
            "spots": (0..down).map(|y| row(y, &sign, "")).collect::<Vec<_>>(),
            "light": (0..down).map(|y| row(y, &light, " ")).collect::<Vec<_>>(),
        })
    }
}

pub fn run(args: Args) -> Result<Answer> {
    let mut video = Video::open(&args.video)?;
    let at = args.at.as_deref().map(frames).transpose()?.unwrap_or_default();
    let span = args.span.as_deref().map(frames).transpose()?.map(|s| [s[0], s[s.len() - 1]]);
    if args.card {
        video.on_the_card()?;
    }
    let t = Times::of(video.fps);
    let (spots, badness) = read(&video, args.detector)?;
    if let Some(f) = at.iter().find(|f| **f >= spots.n) {
        return Err(usage(format_args!("frame {f}: {} has the frames 0 to {}", args.video.display(), spots.n - 1)));
    }
    let (light, red) = rayon::join(|| Kind::of(&spots.way, spots.grid, t), || Kind::of(&spots.red, spots.grid, t));
    let ok = [&light, &red].iter().all(|k| worst(k.picture.rates.iter().copied()).1 <= LIMIT);
    let mut report = json!({
        "video": text(&args.video), "size": video.size, "fps": video.fps, "frames": spots.n, "limit": LIMIT, "ok": ok,
    });
    if let Value::Object(r) = &mut report {
        r.extend(light.report(spots.grid, t));
        r.insert("red".into(), red.report(spots.grid, t).into());
        if args.detector {
            r.insert("detector".into(), detected(&badness, t));
        }
        if !at.is_empty() {
            r.insert("at".into(), at.iter().map(|f| spots.at(*f, t)).collect());
        }
        if let Some(out) = &args.map {
            r.insert("map".into(), map::draw(&video, &spots, &light, t, span.unwrap_or([0, spots.n - 1]), out)?);
        }
    }
    if let Some(out) = &args.windows {
        let all = json!({"light": light.windows(), "red": red.windows(), "spots": spots.light, "ways": spots.way, "detector": badness});
        std::fs::write(out, serde_json::to_vec(&all)?).with_context(|| format!("{}: cannot be written", out.display()))?;
        report["windows"] = text(out).into();
    }
    Ok(Answer { report, ok })
}
