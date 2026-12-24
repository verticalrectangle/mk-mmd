//! A seat's track in a clip, for a pinned sticker (docs/design.md: Pinned stickers): the picture round a point of the clip
//! (a wing's edge, a wire, a tower's top) followed over the clip's frames, as the rows a table's `pin.track` takes,
//! [video second, x, y, scale, turn], one per clip frame.
//!
//! The seat is a point (fractions of the clip's frame) on a reference frame. [`corners`] of the reference round it are
//! followed into every other frame straight from the reference ([`flow`]; starting where the frame before put them, each
//! checked by following it back), so the track does not drift; a [`Similarity`] (a move, a scale and a turn) is fitted to
//! them ([`fit`]), so corners that move otherwise (on clouds sliding past, a bird taking off) are left out.
//!
//! Grade A: the corners found, followed and kept, and every digit of the rows, are the Python's (OpenCV 5.0).

pub mod corners;
pub mod fit;
pub mod flow;
pub mod image;
pub mod mask;

use std::path::PathBuf;
use std::sync::mpsc::sync_channel;

use anyhow::{Context, Result, anyhow, bail};
use mk_base::np::{self, py_round, rint};
use mk_base::pyjson::{self, Style, g};
use mk_base::stickers::aa;
use mk_base::text::draw::Type;
use serde::Serialize;

use self::fit::Similarity;
use self::flow::Pyramid;
use self::image::{Grey, inverse};
use crate::finish::clips;
use crate::fx::run::Clip;

/// The short side the frames are followed at (px): finer detail is noise for a seat.
pub const WORK: f64 = 1080.0;
/// Corners found in the reference at most, and the weakest kept, a share of the strongest (a wing in shadow has faint
/// ones only), none nearer another than `APART` px.
const CORNERS: usize = 800;
const QUALITY: f64 = 0.001;
const APART: f64 = 4.0;
/// A corner followed back to the reference must land this near where it started (px at `WORK`).
const BACK: f32 = 0.4;
/// A corner this far from the similarity is not on the rigid thing (px at `WORK`).
const NEAR: f64 = 0.8;

/// What to follow: the seat `at` (fractions of the frame) on the frame at video second `reference` (None: `start`), over
/// the frames from second `start` to `end`. Its corners are those inside `area` (an outline, fractions) or, when that is
/// empty, within `radius` frame heights of the seat. `work`: the short side the frames are followed at.
#[derive(Clone, Debug)]
pub struct Ask {
    pub at: [f64; 2],
    pub start: f64,
    pub end: f64,
    pub reference: Option<f64>,
    pub area: Vec<[f64; 2]>,
    pub radius: f64,
    pub work: f64,
}

/// A frame's row: video second, x, y (fractions), scale, turn (degrees counter-clockwise on screen).
pub type Row = [f64; 5];

/// How a frame was fitted: the corners it kept, and their distance from the fit (clip px).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Fit {
    pub inliers: usize,
    pub rms: f64,
}

/// The scale and the turn (degrees counter-clockwise on screen) of the similarity nearest a 2 x 2 map, row by row.
pub fn similarity_of(m: [[f64; 2]; 2]) -> (f64, f64) {
    let (a, b) = (0.5 * (m[0][0] + m[1][1]), 0.5 * (m[0][1] - m[1][0]));
    (a.hypot(b), b.atan2(a).to_degrees())
}

/// The pixels of the reference (`w` x `h`, `k` times the clip's `size`) whose corners take part.
pub fn mask(w: usize, h: usize, k: f64, size: [u32; 2], ask: &Ask) -> Grey {
    let fine = |p: [f64; 2]| -> [i32; 2] { std::array::from_fn(|i| rint((p[i] * f64::from(size[i]) * k - 0.5) * 16.0) as i32) };
    if ask.area.is_empty() {
        mask::disc(w, h, fine(ask.at), rint(ask.radius * f64::from(size[1]) * k * 16.0) as i32)
    } else {
        mask::outline(w, h, &ask.area.iter().map(|&p| fine(p)).collect::<Vec<_>>())
    }
}

/// A frame of a track: the similarity from the reference's px to its own, how many corners it kept and their distance (px).
type Found = (Similarity, usize, f64);

/// The reference frame, its corners found.
pub struct Reference {
    size: [usize; 2],
    picture: Pyramid,
    pub corners: Vec<[f32; 2]>,
}

impl Reference {
    pub fn new(g: &Grey, mask: &Grey) -> Reference {
        Reference { size: [g.w, g.h], picture: Pyramid::of(g), corners: corners::corners(g, mask, CORNERS, QUALITY, APART) }
    }

    /// The similarity the corners moved by into `frame`, looked for from `guess`. None: too few were followed.
    pub fn fit(&self, frame: &Pyramid, guess: &Similarity) -> Option<Found> {
        let sought: Vec<_> = self.corners.iter().map(|&p| Some((p, guess.at(p.map(f64::from)).map(|v| v as f32)))).collect();
        let there = flow::follow(&self.picture, frame, &sought);
        let sought: Vec<_> = there.iter().zip(&self.corners).map(|(q, &p)| q.map(|q| (q, p))).collect();
        let back = flow::follow(frame, &self.picture, &sought);
        let (mut p, mut q) = (Vec::with_capacity(there.len()), Vec::with_capacity(there.len()));
        for ((from, to), back) in self.corners.iter().zip(there).zip(back) {
            let (Some(to), Some(back)) = (to, back) else { continue };
            let (dx, dy) = (back[0] - from[0], back[1] - from[1]);
            if (dx * dx + dy * dy).sqrt() < BACK {
                p.push(*from);
                q.push(to);
            }
        }
        if p.len() < 4 {
            return None;
        }
        let (s, keep) = fit::fit(&p, &q, NEAR)?;
        let (mut n, mut sum) = (0, 0.0);
        for ((p, q), _) in p.iter().zip(&q).zip(&keep).filter(|(_, k)| **k) {
            let [x, y] = s.at(p.map(f64::from));
            sum += (x - f64::from(q[0])).powi(2) + (y - f64::from(q[1])).powi(2);
            n += 1;
        }
        Some((s, n, (sum / n as f64).sqrt()))
    }

    /// As [`Reference::fit`], fitted twice: then the frame is turned back onto the reference by the first fit and the
    /// corners followed again there, where they barely move, so a scaled or turned picture is matched as precisely as a
    /// still one.
    pub fn follow(&self, frame: &Grey, guess: &Similarity) -> Option<Found> {
        let first = self.fit(&Pyramid::of(frame), guess)?;
        let [w, h] = self.size;
        // there and back again: the map the turning reads the frame by, from the one it is given
        let back = frame.turned(&inverse(&inverse(&first.0.rows())), w, h);
        match self.fit(&Pyramid::of(&back), &Similarity::NONE) {
            Some((s, n, rms)) => Some((first.0.after(&s), n, rms)),
            None => Some(first),
        }
    }
}

/// The seat's rows over the clip's frames, and how each was fitted.
pub fn track(clip: &Clip, ask: &Ask) -> Result<(Vec<Row>, Vec<Fit>)> {
    let c = &clip.opencv;
    let index = |t: f64| clip.index(0.0, t, 1.0, false);
    let (first, last) = (index(ask.start)?, index(ask.end)?);
    let reference = index(ask.reference.unwrap_or(ask.start))?;
    if !(first..=last).contains(&reference) {
        bail!("--ref {} s lies outside the frames tracked ({} .. {} s)", g(ask.reference.unwrap_or(ask.start)), g(ask.start), g(ask.end));
    }
    let k = (ask.work / f64::from(c.size[0].min(c.size[1]))).min(1.0);
    let read = |i: u32| -> Result<Grey> { Ok(Grey::of(&clips::rgb(c, i)?, c.size[0] as usize).shrunk(k)) };
    let lost = |i: u32| {
        anyhow!("frame {i} ({:.3} s): the corners were lost (fewer than 4 followed): a larger --area, or track a shorter stretch",
                f64::from(i) / c.fps)
    };
    let mut found: Vec<Option<Found>> = vec![None; (last - first + 1) as usize];
    // the clip is read in its own order, ahead of the frame followed; what lies before the reference waits for it
    std::thread::scope(|on| -> Result<()> {
        let (send, frames) = sync_channel(2);
        on.spawn(move || {
            for i in first..=last {
                let got = read(i);
                let end = got.is_err();
                if send.send((i, got)).is_err() || end {
                    break;
                }
            }
        });
        let mut before = Vec::with_capacity((reference - first) as usize);
        let mut from: Option<(Reference, Similarity)> = None;
        for (i, got) in frames {
            let frame = got?;
            let slot = (i - first) as usize;
            if i < reference {
                before.push(frame);
                continue;
            }
            let Some((r, guess)) = &mut from else {
                let r = Reference::new(&frame, &mask(frame.w, frame.h, k, c.size, ask));
                if r.corners.len() < 8 {
                    bail!("fewer than 8 corners on the reference inside the area: give an --area round more of the rigid \
                           thing the seat is part of");
                }
                found[slot] = Some((Similarity::NONE, r.corners.len(), 0.0));
                from = Some((r, Similarity::NONE));
                continue;
            };
            let s = r.follow(&frame, guess).ok_or_else(|| lost(i))?;
            (found[slot], *guess) = (Some(s), s.0);
        }
        let Some((r, _)) = from else { bail!("{}: frame {reference} was not read", c.path) };
        let mut guess = Similarity::NONE;
        for i in (first..reference).rev() {
            let Some(frame) = before.pop() else { bail!("{}: frame {i} was not read", c.path) };
            let s = r.follow(&frame, &guess).ok_or_else(|| lost(i))?;
            (found[(i - first) as usize], guess) = (Some(s), s.0);
        }
        Ok(())
    })?;
    let size = c.size.map(f64::from);
    let seat = [ask.at[0] * size[0] * k - 0.5, ask.at[1] * size[1] * k - 0.5];
    let row = |(i, (s, n, rms)): (u32, Found)| {
        let q = s.at(seat);
        let place = |j: usize| np::round((q[j] + 0.5) / k / size[j], 6);
        let (scale, turn) = similarity_of([[s.a, 0.0 - s.b], [s.b, s.a]]);
        let row = [py_round(f64::from(i) / c.fps, 5), place(0), place(1), py_round(scale, 5), py_round(turn, 4)];
        (row, Fit { inliers: n, rms: py_round(rms / k, 3) })
    };
    Ok((first..).zip(found.into_iter().flatten()).map(row).unzip())
}

/// A picture of the sheet: its side (px), how many to a row, and how far it reaches either way (frame heights).
const TILE: usize = 360;
const ACROSS: usize = 8;
const REACH: f64 = 0.12;

/// Crops round the tracked point of every `every`-th row, a crosshair on it and the outline carried with it, side by side,
/// for looking at: a point that slides shows as a crosshair leaving its spot. RGB, with its width and height.
pub fn sheet(clip: &Clip, rows: &[Row], area: &[[f64; 2]], every: usize) -> Result<(Vec<u8>, [usize; 2])> {
    const LINE: [u8; 3] = [255, 220, 90];
    const CROSS: [u8; 3] = [255, 40, 255];
    let c = &clip.opencv;
    let size = c.size.map(f64::from);
    let of = |p: [f64; 2]| [p[0] * size[0] - 0.5, p[1] * size[1] - 0.5];
    let shown = rows.iter().step_by(every.max(1));
    let n = shown.len();
    let (w, h) = (TILE * ACROSS, TILE * n.div_ceil(ACROSS));
    let mut out = vec![0; w * h * 3];
    let Some(first) = rows.first() else { return Ok((out, [w, h])) };
    let half = rint(REACH * size[1]) as i64;
    let side = 2 * half as usize;
    for (tile, r) in shown.enumerate() {
        let rgb = clips::rgb(c, clip.index(0.0, r[0], 1.0, false)?)?;
        let [x, y] = of([r[1], r[2]]);
        let corner = [rint(x) as i64 - half, rint(y) as i64 - half];
        let mut crop = vec![0; side * side * 3];
        for (row, y) in crop.chunks_exact_mut(side * 3).zip(corner[1]..) {
            if !(0..i64::from(c.size[1])).contains(&y) {
                continue;
            }
            let wide = i64::from(c.size[0]);
            let (a, b) = (corner[0].clamp(0, wide), (corner[0] + side as i64).clamp(0, wide));
            let from = ((y * wide + a) * 3) as usize;
            let len = ((b - a) * 3) as usize;
            let to = ((a - corner[0]).clamp(0, side as i64) * 3) as usize;
            row[to..to + len].copy_from_slice(&rgb[from..from + len]);
        }
        let fine = |p: [f64; 2]| -> [i32; 2] { std::array::from_fn(|i| rint((p[i] - corner[i] as f64) * 16.0) as i32) };
        let mut draw = |lines: &[Vec<[i32; 2]>], thick: i64, colour: [u8; 3]| {
            let mut plane = aa::Plane::new(side, side);
            lines.iter().for_each(|l| plane.line(l, thick));
            for (p, a) in crop.as_chunks_mut::<3>().0.iter_mut().zip(&plane.data).filter(|(_, a)| **a > 0) {
                let a = i32::from(*a);
                p.iter_mut().zip(colour).for_each(|(p, c)| *p = (i32::from(*p) + ((i32::from(c) - i32::from(*p)) * a + 127) / 255) as u8);
            }
        };
        if !area.is_empty() {
            let s = r[3] / first[3];
            let (sin, cos) = (r[4] - first[4]).to_radians().sin_cos();
            let from = of([first[1], first[2]]);
            let carried = |p: &[f64; 2]| {
                let p = of(*p);
                let (u, v) = (p[0] - from[0], p[1] - from[1]);
                fine([s * (cos * u + sin * v) + x, s * (cos * v - sin * u) + y])
            };
            draw(&[area.iter().chain(&area[..1]).map(carried).collect()], 2, LINE);
        }
        let ([cx, cy], arm) = (fine([x, y]), rint(0.12 * half as f64) as i32 * 16);
        let cross = [vec![[cx - arm, cy], [cx + arm, cy]], vec![[cx, cy - arm], [cx, cy + arm]]];
        draw(&cross, (rint(half as f64 / 180.0) as i64).max(1), CROSS);
        let small = clips::by_area(&crop, [side; 2], [TILE; 2]);
        let at = (tile / ACROSS * TILE * w + tile % ACROSS * TILE) * 3;
        for (row, small) in small.as_chunks::<{ TILE * 3 }>().0.iter().enumerate() {
            let row = &mut out[at + row * w * 3..][..TILE * 3];
            row.iter_mut().zip(small).for_each(|(o, v)| *o = v.round_ties_even() as u8);
        }
        let kind = Type::plain(18.0);
        let label = [(tile % ACROSS * TILE + 6) as f64, (tile / ACROSS * TILE + 22) as f64 - kind.metrics().0];
        kind.paint(&mut out, w, label, &format!("{:.3}", r[0]), [255; 3]);
    }
    Ok((out, [w, h]))
}

const HELP: &str = "\
A seat's track in a clip, for a pinned sticker: the picture round a point of the clip followed over its frames, as the rows
a table's `pin.track` takes, [video second, x, y, scale, turn], one per clip frame.

  --at X,Y        the seat (fractions of the clip's frame) on the frame at --ref (default --from), the reference
  --area OUTLINE  'X,Y X,Y ...' (fractions): the corners of the reference inside it are followed; without it those within
                  --radius frame heights of the seat. Give the rigid thing the seat is part of, with its edges: corners that
                  move otherwise are left out
  --sheet OUT.jpg crops of every few frames, the tracked point and the outline on them, to look at

Prints JSON: the rows; the fit per frame (`inliers`, the corners it kept, and `rms`, their distance from it in the clip's
px); and the frames whose fit is weak (fewer than --min-inliers corners or an rms over --max-rms px), which want a better
outline.";

/// follow a seat in a clip: the rows of a pinned sticker's track
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// the video (a file)
    pub clip: PathBuf,
    /// the seat X,Y (fractions of the frame) on the reference frame
    #[arg(long, value_name = "X,Y", value_parser = point, allow_hyphen_values = true)]
    pub at: [f64; 2],
    /// the first video second tracked
    #[arg(long, value_name = "S")]
    pub from: f64,
    /// the last video second tracked
    #[arg(long, value_name = "S")]
    pub to: f64,
    /// the reference frame's video second (default --from)
    #[arg(long, value_name = "S")]
    pub r#ref: Option<f64>,
    /// the outline of what takes part, 'X,Y X,Y ...' (fractions)
    #[arg(long, value_name = "OUTLINE", default_value = "", hide_default_value = true, allow_hyphen_values = true)]
    pub area: String,
    /// without --area: frame heights round the point
    #[arg(long, value_name = "R", default_value_t = 0.08)]
    pub radius: f64,
    /// a frame's fit on fewer corners is listed as weak
    #[arg(long, value_name = "N", default_value_t = 12)]
    pub min_inliers: usize,
    /// and one whose corners lie farther from it (clip px)
    #[arg(long, value_name = "PX", default_value_t = 1.0)]
    pub max_rms: f64,
    /// a JPEG of crops round the tracked point, to look at
    #[arg(long, value_name = "OUT.jpg")]
    pub sheet: Option<PathBuf>,
    /// the sheet's crops: every n-th frame
    #[arg(long, value_name = "N", default_value_t = 4)]
    pub every: usize,
}

fn point(s: &str) -> Result<[f64; 2]> {
    let of = || {
        let (x, y) = s.split_once(',')?;
        Some([x.trim().parse().ok()?, y.trim().parse().ok()?])
    };
    of().ok_or_else(|| anyhow!("'{s}': expected X,Y"))
}

#[derive(Serialize)]
struct Report<'a> {
    clip: &'a str,
    fps: f64,
    size: [u32; 2],
    rows: &'a [Row],
    fit: &'a [Fit],
    weak: Vec<(f64, Fit)>,
}

/// The command: tracks, prints what it found, and draws the sheet.
pub fn run(a: Args) -> Result<()> {
    let path = mk_base::config::expand(&a.clip);
    if !path.is_file() {
        bail!("{} does not exist", path.display());
    }
    let clip = clips::open(&path, None)?;
    let area = a.area.split_whitespace().map(point).collect::<Result<Vec<_>>>()?;
    let ask = Ask { at: a.at, start: a.from, end: a.to, reference: a.r#ref, area, radius: a.radius, work: WORK };
    let (rows, fit) = track(&clip, &ask)?;
    let weak = rows.iter().zip(&fit).filter(|(_, f)| f.inliers < a.min_inliers || f.rms > a.max_rms).map(|(r, f)| (r[0], *f)).collect();
    let c = &clip.opencv;
    let report = Report { clip: &c.path, fps: c.fps, size: c.size, rows: &rows, fit: &fit, weak };
    println!("{}", pyjson::dumps(&report, Style::PLAIN)?);
    if let Some(out) = &a.sheet {
        let (rgb, [w, h]) = sheet(&clip, &rows, &ask.area, a.every)?;
        let file = std::fs::File::create(out).with_context(|| out.display().to_string())?;
        let to = std::io::BufWriter::new(file);
        ::image::codecs::jpeg::JpegEncoder::new_with_quality(to, 88).encode(&rgb, w as u32, h as u32, ::image::ExtendedColorType::Rgb8)?;
    }
    Ok(())
}
