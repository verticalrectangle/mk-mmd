//! `mk ref matte`: a moving thing cut out of footage from a few points on it. The clip is written anew with a grey video
//! beside it that is white where the thing is (`<name>.matte.mp4`, which the `footage` effect reads).
//!
//! The thing is followed by [`super::sam`]. Its outline is then cleaned as a hand would: specks go and pin holes are
//! filled, a flicker of one frame goes, the outline is evened and drawn in by a pixel; and in a band along it the thing's
//! own colours run on outwards, so that no fringe of the old background shows.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, ensure};
use glam::DVec2;
use image::imageops::{FilterType, resize};
use mk_base::np;
use mk_base::text::draw::Type;
use mk_film::finish::clips;
use mkr_post::fx::clip::Source;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};

use super::sam::{MASK, Point, SIDE, Sam, Says, Seen, Size, Thing, stretched};
use crate::common::{OrUsage, emit, make_room, read, round, stem, text, usage};
use crate::draw::Picture;
use crate::nn::with_engine;

/// Shares of a thing below which a hole in it is filled and a speck of it dropped: a fingernail pointed at by itself is no
/// speck, and the ring of a thumb and a finger is no pin hole.
const HOLE: f64 = 0.005;
const SPECK: f64 = 0.015;
/// Pixels from the outline within which a flicker of one frame is taken out.
const NEAR: usize = 2;
/// Pixels the outline is drawn in, the blur that evens it, and the one that softens it.
const IN: usize = 1;
const EVEN: f32 = 1.2;
const SOFT: f32 = 0.8;
/// Pixels inside the outline whose colours are the inner ones run on, and how far those run.
const BAND: usize = 4;
const RUN: f32 = 5.0;
/// Frames finished at once.
const AT_ONCE: usize = 16;

#[derive(clap::Args, Debug)]
pub struct Args {
    /// the footage
    pub clip: PathBuf,
    /// a point on the thing: seconds of the clip, then across and down in shares of the frame (again for more points, in
    /// the same frame or another)
    #[arg(long, value_name = "T,X,Y", value_parser = numbers::<3>, allow_hyphen_values = true)]
    pub on: Vec<[f64; 3]>,
    /// a point that is not on it
    #[arg(long, value_name = "T,X,Y", value_parser = numbers::<3>, allow_hyphen_values = true)]
    pub off: Vec<[f64; 3]>,
    /// a box around the thing
    #[arg(long = "box", value_name = "T,X0,Y0,X1,Y1", value_parser = numbers::<5>, allow_hyphen_values = true)]
    pub around: Vec<[f64; 5]>,
    /// several things at once (cut out together): JSON, {"things": [[{"t": 1.2, "on": [[x, y]], "off": [[x, y]], "box": [x0,
    /// y0, x1, y1]}]]}
    #[arg(long, value_name = "FILE.json")]
    pub points: Option<PathBuf>,
    /// the part of the clip that is wanted, in seconds (default: all of it)
    #[arg(long)]
    pub start: Option<f64>,
    #[arg(long)]
    pub end: Option<f64>,
    /// the new clip; its matte goes beside it (default: <clip>_cut.mp4 beside the clip)
    #[arg(long, value_name = "FILE.mp4")]
    pub out: Option<PathBuf>,
    /// the network: a larger one is surer and slower
    #[arg(long, value_enum, default_value_t = Size::Large)]
    pub model: Size,
}

fn numbers<const N: usize>(said: &str) -> Result<[f64; N], String> {
    let all: Result<Vec<f64>, _> = said.split(',').map(|v| v.trim().parse()).collect();
    all.ok().and_then(|v| v.try_into().ok()).ok_or_else(|| format!("{N} numbers with commas between them"))
}

/// What is said of a thing in one frame.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hint {
    t: f64,
    #[serde(default)]
    on: Vec<[f64; 2]>,
    #[serde(default)]
    off: Vec<[f64; 2]>,
    #[serde(default, rename = "box")]
    around: Option<[f64; 4]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hints {
    things: Vec<Vec<Hint>>,
}

/// A thing's points by frame of the part that is wanted, in the frames' order.
type Asked = Vec<(usize, Vec<Point>)>;

/// The frames wanted of a clip, and the points in them.
struct Plan {
    first: usize,
    n: usize,
    things: Vec<Asked>,
}

impl Plan {
    fn of(a: &Args, s: &Source) -> Result<Plan> {
        let mut things: Vec<Vec<Hint>> = match &a.points {
            Some(p) => serde_json::from_slice::<Hints>(&read(p)?).with_context(|| text(p)).or_usage()?.things,
            None => Vec::new(),
        };
        let hint = |t: f64| Hint { t, ..Hint::default() };
        let own: Vec<Hint> = a.on.iter().map(|p| Hint { on: vec![[p[1], p[2]]], ..hint(p[0]) })
            .chain(a.off.iter().map(|p| Hint { off: vec![[p[1], p[2]]], ..hint(p[0]) }))
            .chain(a.around.iter().map(|p| Hint { around: Some([p[1], p[2], p[3], p[4]]), ..hint(p[0]) }))
            .collect();
        if !own.is_empty() {
            things.push(own);
        }
        let last = s.count as usize;
        let frame = |t: f64| (t * s.fps + 1e-6).floor().max(0.0) as usize;
        let first = a.start.map_or(0, frame);
        let end = a.end.map_or(last, |t| (t * s.fps).ceil() as usize).min(last);
        if first + 2 > end {
            return Err(usage("the part that is wanted holds less than two frames of the clip"));
        }
        let mut plan = Plan { first, n: end - first, things: Vec::new() };
        for hints in things {
            let mut asked: Asked = Vec::new();
            for h in hints {
                let f = frame(h.t);
                if !(first..end).contains(&f) {
                    return Err(usage(format!("the point at {} s is outside the part that is wanted", h.t)));
                }
                let mut say = |[x, y]: [f64; 2], says: Says| {
                    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                        return Err(usage(format!("a point at {x}, {y}: shares of the frame are 0 to 1")));
                    }
                    let at = asked.iter().position(|v| v.0 == f - first).unwrap_or_else(|| {
                        asked.push((f - first, Vec::new()));
                        asked.len() - 1
                    });
                    asked[at].1.push(Point { at: [x as f32, y as f32], says });
                    Ok(())
                };
                // A box's corners come before the points.
                if let Some([x0, y0, x1, y1]) = h.around {
                    say([x0.min(x1), y0.min(y1)], Says::TopLeft)?;
                    say([x0.max(x1), y0.max(y1)], Says::LowRight)?;
                }
                h.on.into_iter().try_for_each(|p| say(p, Says::Is))?;
                h.off.into_iter().try_for_each(|p| say(p, Says::Not))?;
            }
            asked.iter_mut().for_each(|v| v.1.sort_by_key(|p| (p.says as usize) < 2));
            asked.sort_by_key(|v| v.0);
            if !asked.iter().any(|v| v.1.iter().any(|p| p.says != Says::Not)) {
                return Err(usage("nothing says where the thing is: --on T,X,Y"));
            }
            plan.things.push(asked);
        }
        if plan.things.is_empty() {
            return Err(usage("nothing says where the thing is: --on T,X,Y (seconds, then across and down in shares of the frame)"));
        }
        Ok(plan)
    }
}

// --------------------------------------------------------------------------------------------------- following
/// Where the things are in every frame: per thing and frame, above 0 where it is ([`MASK`] x [`MASK`]).
fn followed(sam: &mut Sam, s: &Source, plan: &Plan) -> Result<Vec<Vec<Vec<f32>>>> {
    let square = |f: usize| -> Result<Vec<u8>> {
        let [w, h] = s.size;
        let im = image::RgbImage::from_raw(w, h, clips::rgb(s, (plan.first + f) as u32)?).context("a frame of another size")?;
        Ok(resize(&im, SIDE as u32, SIDE as u32, FilterType::CatmullRom).into_raw())
    };
    let mut things: Vec<Thing> = plan.things.iter().map(|_| Thing::new(plan.n)).collect();
    let mut asked: Vec<(usize, Seen)> = Vec::new();
    for (thing, points) in things.iter_mut().zip(&plan.things) {
        for (f, points) in points {
            if !asked.iter().any(|v| v.0 == *f) {
                asked.push((*f, sam.look(&square(*f)?)?));
            }
            let seen = asked.iter().find(|v| v.0 == *f).map(|v| &v.1).context("it was just looked at")?;
            thing.point(sam, *f, seen, points)?;
        }
    }
    let mut out: Vec<Vec<Vec<f32>>> = plan.things.iter().map(|_| vec![Vec::new(); plan.n]).collect();
    let starts: Vec<usize> = plan.things.iter().map(|t| t[0].0).collect();
    let (least, most) = (starts.iter().copied().fold(plan.n, usize::min), starts.iter().copied().fold(0, usize::max));
    let mut done = 0;
    for back in [false, true] {
        let order: Vec<usize> = if back { (0..most).rev().collect() } else { (least..plan.n).collect() };
        std::thread::scope(|scope| -> Result<()> {
            // The next frames are read while the network looks.
            let (give, take) = std::sync::mpsc::sync_channel::<Result<(usize, Option<Vec<u8>>)>>(3);
            let known: Vec<usize> = asked.iter().map(|v| v.0).collect();
            let square = &square;
            scope.spawn(move || {
                for f in order {
                    let one = if known.contains(&f) { Ok((f, None)) } else { square(f).map(|p| (f, Some(p))) };
                    if give.send(one).is_err() {
                        return;
                    }
                }
            });
            for one in take {
                let (f, pixels) = one?;
                let fresh;
                let seen = match pixels {
                    Some(p) => {
                        fresh = sam.look(&p)?;
                        &fresh
                    }
                    None => asked.iter().find(|v| v.0 == f).map(|v| &v.1).context("a frame pointed at is known")?,
                };
                for ((thing, start), out) in things.iter_mut().zip(&starts).zip(&mut out) {
                    if (f < *start) == back {
                        out[f] = thing.follow(sam, f, seen, back)?.to_vec();
                    }
                }
                done += 1;
                if done % 50 == 0 {
                    eprintln!("  followed through {done} frames");
                }
            }
            Ok(())
        })?;
    }
    Ok(out)
}

// --------------------------------------------------------------------------------------------------- finishing
/// Which pixels of a frame, row after row.
type Bits = Vec<bool>;

/// Turns over every patch of `is` pixels that `small` names (its pixels, and whether it reaches the frame's edge).
/// `corners`: pixels that touch by a corner are of one patch.
fn patches(m: &mut Bits, w: usize, is: bool, corners: bool, small: impl Fn(usize, bool) -> bool) {
    let h = m.len() / w;
    let mut known = vec![false; m.len()];
    for from in 0..m.len() {
        if known[from] || m[from] != is {
            continue;
        }
        known[from] = true;
        let mut patch = vec![from];
        let (mut at, mut edge) = (0, false);
        while at < patch.len() {
            let (x, y) = (patch[at] % w, patch[at] / w);
            at += 1;
            edge |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
            for (ny, nx) in (y.saturating_sub(1)..(y + 2).min(h)).flat_map(|ny| (x.saturating_sub(1)..(x + 2).min(w)).map(move |nx| (ny, nx))) {
                let i = ny * w + nx;
                if (corners || nx == x || ny == y) && !known[i] && m[i] == is {
                    known[i] = true;
                    patch.push(i);
                }
            }
        }
        if small(patch.len(), edge) {
            patch.iter().for_each(|i| m[*i] = !is);
        }
    }
}

/// Without the pixels that have one outside within `k` pixels, across, down or both.
fn drawn_in(m: &Bits, w: usize, k: usize) -> Bits {
    let h = m.len() / w;
    let mut across = m.clone();
    for (out, row) in across.chunks_exact_mut(w).zip(m.chunks_exact(w)) {
        (0..w).for_each(|x| out[x] = !row[x.saturating_sub(k)..(x + k + 1).min(w)].contains(&false));
    }
    let mut out = across.clone();
    for y in 0..h {
        for near in y.saturating_sub(k)..(y + k + 1).min(h) {
            let row = &across[near * w..][..w];
            out[y * w..][..w].iter_mut().zip(row).for_each(|(o, r)| *o &= r);
        }
    }
    out
}

fn inverted(m: &Bits) -> Bits {
    m.iter().map(|v| !v).collect()
}

/// Blurred by a bell of `sigma` pixels, `N` values a pixel, the frame mirrored at its edges.
fn blurred<const N: usize>(v: &[[f32; N]], w: usize, sigma: f32) -> Vec<[f32; N]> {
    let h = v.len() / w;
    let r = (4.0 * sigma).round().max(1.0) as isize;
    let bell: Vec<f32> = (-r..=r).map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp()).collect();
    let all: f32 = bell.iter().sum();
    let mirror = |i: isize, n: usize| -> usize {
        let last = n as isize - 1;
        let i = i.abs();
        (if i > last { 2 * last - i } else { i }).clamp(0, last) as usize
    };
    let mix = |at: &dyn Fn(isize) -> [f32; N]| {
        let mut sum = [0.0; N];
        for (k, by) in bell.iter().enumerate() {
            let p = at(k as isize - r);
            (0..N).for_each(|c| sum[c] += by * p[c]);
        }
        sum.map(|s| s / all)
    };
    let rows: Vec<[f32; N]> = (0..v.len()).map(|i| mix(&|d| v[i / w * w + mirror((i % w) as isize + d, w)])).collect();
    (0..v.len()).map(|i| mix(&|d| rows[mirror((i / w) as isize + d, h) * w + i % w])).collect()
}

/// The things' places in a frame, together, without their specks and pin holes.
fn cleaned(all: &[&[f32]], w: usize, h: usize) -> Bits {
    let area = |m: &Bits| m.iter().filter(|v| **v).count() as f64;
    let mut m = vec![false; w * h];
    for one in all.iter().filter(|m| !m.is_empty()) {
        let mut own: Bits = stretched(one, MASK, [w, h]).into_iter().map(|v| v > 0.0).collect();
        let speck = SPECK * area(&own);
        patches(&mut own, w, true, true, |n, _| (n as f64) < speck);
        m.iter_mut().zip(own).for_each(|(m, v)| *m |= v);
    }
    let hole = HOLE * area(&m);
    patches(&mut m, w, false, false, |n, edge| !edge && (n as f64) < hole);
    m
}

/// A frame without the flicker of its outline: what both frames beside it say, near its own outline only.
fn steadied(before: &Bits, m: &Bits, after: &Bits, w: usize) -> Bits {
    let (inner, outer) = (drawn_in(m, w, NEAR), drawn_in(&inverted(m), w, NEAR));
    (0..m.len()).map(|i| if inner[i] || outer[i] { m[i] } else { (before[i] as u8 + m[i] as u8 + after[i] as u8) >= 2 }).collect()
}

/// A frame's colours and its matte.
struct Cut {
    rgb: Vec<u8>,
    matte: Vec<u8>,
}

fn finished(rgb: &[u8], m: &Bits, w: usize) -> Cut {
    let h = m.len() / w;
    let mut out = Cut { rgb: vec![0; rgb.len()], matte: vec![0; m.len()] };
    let held = |i: &usize| m[*i];
    let (Some(top), Some(low)) = ((0..m.len()).find(held), (0..m.len()).rev().find(held)) else { return out };
    // Only the part around the thing: the rest is black.
    let far = (4.0 * RUN) as usize + BAND + 4;
    let cols = || (0..w).filter(|x| (top / w..=low / w).any(|y| m[y * w + x]));
    let (left, right) = (cols().next().unwrap_or(0), cols().next_back().unwrap_or(w - 1));
    let (x0, x1) = (left.saturating_sub(far), (right + far + 1).min(w));
    let (y0, y1) = ((top / w).saturating_sub(far), (low / w + far + 1).min(h));
    let pw = x1 - x0;
    let places: Vec<usize> = (y0..y1).flat_map(|y| (x0..x1).map(move |x| y * w + x)).collect();
    let part: Bits = places.iter().map(|i| m[*i]).collect();
    let grey = |m: &Bits| m.iter().map(|v| [*v as u8 as f32]).collect::<Vec<_>>();
    let part = drawn_in(&part, pw, IN);
    let part: Bits = blurred(&grey(&part), pw, EVEN).iter().map(|v| v[0] > 0.5).collect();
    let soft = blurred(&grey(&part), pw, SOFT);
    let inner = drawn_in(&part, pw, BAND);
    let own = |i: usize| [0, 1, 2].map(|c| rgb[i * 3 + c] as f32);
    let kept: Vec<[f32; 4]> = places.iter().zip(&inner).map(|(i, k)| if *k { let [r, g, b] = own(*i); [r, g, b, 1.0] } else { [0.0; 4] }).collect();
    let run = blurred(&kept, pw, RUN);
    for (k, i) in places.into_iter().enumerate() {
        let a = if soft[k][0] < 2.0 / 255.0 { 0.0 } else { soft[k][0] };
        let [r, g, b, much] = run[k];
        let colour = if a <= 0.0 && much < 0.02 {
            [0.0; 3]
        } else if (a < 0.999 || !inner[k]) && much > 1e-3 {
            [r, g, b].map(|v| v / much)
        } else {
            own(i)
        };
        (0..3).for_each(|c| out.rgb[i * 3 + c] = (colour[c] + 0.5) as u8);
        out.matte[i] = (a * 255.0 + 0.5) as u8;
    }
    out
}

/// A video being written: raw frames in, H.264 out.
struct Film {
    child: Child,
    path: PathBuf,
}

impl Film {
    fn begin(path: &Path, [w, h]: [usize; 2], fps: f64, grey: bool) -> Result<Film> {
        make_room(path)?;
        let (pixels, quality) = if grey { ("gray", "6") } else { ("rgb24", "14") };
        let child = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pixels, "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow", "-crf", quality, "-g", "12"])
            .args(["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .context("ffmpeg did not start")?;
        Ok(Film { child, path: path.into() })
    }

    fn put(&mut self, data: &[u8]) -> Result<()> {
        self.child.stdin.as_mut().context("ffmpeg takes no frames")?.write_all(data).with_context(|| text(&self.path))
    }

    fn end(mut self) -> Result<()> {
        drop(self.child.stdin.take());
        ensure!(self.child.wait()?.success(), "{}: ffmpeg could not write it", self.path.display());
        Ok(())
    }
}

/// How alike two frames' outlines are: 1 the same, 0 nothing shared.
fn alike(a: &Bits, b: &Bits) -> f64 {
    let (both, any) = a.iter().zip(b).fold((0, 0), |s, (a, b)| (s.0 + (*a && *b) as usize, s.1 + (*a || *b) as usize));
    if any == 0 { 1.0 } else { both as f64 / any as f64 }
}

/// A frame of the thing on light paper, on dark, and its matte, side by side.
fn shown(c: &Cut, w: usize, h: usize, title: &str) -> Picture {
    const PAPERS: [[f32; 3]; 2] = [[250.0, 244.0, 237.0], [87.0, 82.0, 121.0]];
    let mut row = Picture::new(3 * w, h, [0, 0, 0, 255]);
    for (i, (p, a)) in c.rgb.as_chunks::<3>().0.iter().zip(&c.matte).enumerate() {
        let (at, by) = (i / w * 3 * w + i % w, *a as f32 / 255.0);
        for (k, paper) in PAPERS.iter().enumerate() {
            let [r, g, b] = [0, 1, 2].map(|c| (p[c] as f32 * by + paper[c] * (1.0 - by)) as u8);
            row.px[at + k * w] = [r, g, b, 255];
        }
        row.px[at + 2 * w] = [*a, *a, *a, 255];
    }
    let mut small = row.resized([960, (960 * h / (3 * w)).max(1) as u32]);
    small.text(DVec2::new(5.0, 4.0), title, &Type::plain(14.0), [235, 111, 146, 255]);
    small
}

pub fn run(a: &Args) -> Result<()> {
    let clip = clips::open(&a.clip, None).or_usage()?;
    let s = &clip.opencv;
    let plan = Plan::of(a, s)?;
    let out = a.out.clone().unwrap_or_else(|| a.clip.with_file_name(format!("{}_cut.mp4", stem(&a.clip))));
    ensure!(out != a.clip, "the new clip would take the place of the old one: another --out");
    let beside = out.with_file_name(format!("{}.matte.mp4", stem(&out)));
    let begun = std::time::Instant::now();
    let masks = with_engine(true, |e| followed(&mut Sam::open(e, a.model)?, s, &plan))?;
    let following = begun.elapsed().as_secs_f64();

    let [w, h] = s.size.map(|v| v as usize);
    let clean = |f: usize| cleaned(&masks.iter().map(|t| &t[f][..]).collect::<Vec<_>>(), w, h);
    let (mut film, mut matte) = (Film::begin(&out, [w, h], s.fps, false)?, Film::begin(&beside, [w, h], s.fps, true)?);
    let looks: Vec<usize> = np::linspace(0.0, plan.n as f64 - 1.0, 12.min(plan.n)).into_iter().map(|v| v as usize).collect();
    let (mut tiles, mut same, mut gone) = (Vec::new(), Vec::new(), Vec::new());
    let mut last: Option<Bits> = None;
    for from in (0..plan.n).step_by(AT_ONCE) {
        let to = (from + AT_ONCE).min(plan.n);
        // One more on each side, to steady the outermost by.
        let (a, b) = (from.saturating_sub(1), (to + 1).min(plan.n));
        let near: Vec<Bits> = (a..b).into_par_iter().map(clean).collect();
        let frames: Vec<Vec<u8>> = (from..to).map(|f| clips::rgb(s, (plan.first + f) as u32)).collect::<Result<_>>()?;
        let done: Vec<(Bits, Cut)> = (from..to)
            .into_par_iter()
            .map(|f| {
                let m = &near[f - a];
                let m = if f == 0 || f + 1 == plan.n { m.clone() } else { steadied(&near[f - a - 1], m, &near[f - a + 1], w) };
                let cut = finished(&frames[f - from], &m, w);
                (m, cut)
            })
            .collect();
        for (f, (m, cut)) in (from..to).zip(done) {
            film.put(&cut.rgb)?;
            matte.put(&cut.matte)?;
            if looks.contains(&f) {
                tiles.push(shown(&cut, w, h, &format!("{:.2} s", (plan.first + f) as f64 / s.fps)));
            }
            if !m.contains(&true) {
                gone.push(f);
            }
            if let Some(l) = &last {
                same.push(alike(l, &m));
            }
            last = Some(m);
        }
    }
    film.end()?;
    matte.end()?;

    let check = out.with_file_name(format!("{}.check.jpg", stem(&out)));
    let (tw, th) = (tiles[0].w, tiles[0].h);
    let mut sheet = Picture::new(2 * tw, tiles.len().div_ceil(2) * th, [0, 0, 0, 255]);
    tiles.iter().enumerate().for_each(|(i, t)| sheet.paste(t, [i % 2 * tw, i / 2 * th]));
    sheet.save(&check)?;
    let time = |f: usize| round((plan.first + f) as f64 / s.fps, 3);
    let usual = np::median(&same);
    let leaps: Vec<Value> = same.iter().enumerate().filter(|v| *v.1 < usual - 0.08).map(|(i, v)| json!({"t": time(i + 1), "alike": round(*v, 3)})).collect();
    emit(&json!({
        "clip": text(&a.clip), "out": text(&out), "matte": text(&beside), "check": text(&check), "fps": round(s.fps, 3), "size": [w, h],
        "frames": plan.n, "things": plan.things.len(), "alike_median": round(usual, 3), "leaps": leaps,
        "not_in_sight_s": gone.iter().map(|f| time(*f)).collect::<Vec<_>>(), "following_s": round(following, 1),
        "seconds": round(begun.elapsed().as_secs_f64(), 1),
        "note": "look at the check picture; where the outline is wrong (`leaps` are where it changes most), point again in that frame: --on / --off T,X,Y",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 96;
    const H: usize = 80;

    /// A round thing about (48, 40).
    fn disc(r: f64) -> Bits {
        (0..W * H).map(|i| ((i % W) as f64 - 48.0).hypot((i / W) as f64 - 40.0) < r).collect()
    }

    #[test]
    fn no_fringe_of_the_old_ground_is_left_at_the_outline() {
        // red on green
        let m = disc(20.0);
        let rgb: Vec<u8> = m.iter().flat_map(|on| if *on { [200, 40, 40] } else { [30, 220, 30] }).collect();
        let cut = finished(&rgb, &m, W);
        let at = |x: usize, y: usize| (&cut.rgb[(y * W + x) * 3..][..3], cut.matte[y * W + x]);
        assert_eq!(at(48, 40), (&[200, 40, 40][..], 255));
        assert_eq!(at(2, 2), (&[0, 0, 0][..], 0));
        for x in 48..74 {
            let (p, a) = at(x, 40);
            assert!(a == 0 || (p[0] >= 198 && p[1] <= 42), "{p:?} shows at {x} with {a}");
        }
        // drawn in by a pixel, and soft
        assert!(at(64, 40).1 > 250 && at(70, 40).1 == 0);
    }

    #[test]
    fn specks_holes_and_flickers_go() {
        let whole = disc(20.0);
        let mut m = whole.clone();
        (m[5 * W + 5], m[40 * W + 48]) = (true, false);
        patches(&mut m, W, true, true, |n, _| n < 10);
        patches(&mut m, W, false, false, |n, edge| !edge && n < 10);
        assert!(m == whole);
        // A small thing beside a large one with a ring's hole: only the large one's own specks and pin holes go.
        let at = |inside: &dyn Fn(usize, usize) -> bool| -> Vec<f32> {
            (0..MASK * MASK).map(|i| if inside(i % MASK, i / MASK) { 5.0 } else { -5.0 }).collect()
        };
        let hand = at(&|x, y| (60..160).contains(&x) && (80..200).contains(&y) && !((90..102).contains(&x) && (100..112).contains(&y)) && (x, y) != (130, 150) || (x, y) == (20, 20));
        let nail = at(&|x, y| (164..170).contains(&x) && (82..92).contains(&y));
        let both = cleaned(&[&hand, &nail], MASK, MASK);
        let is = |x: usize, y: usize| both[y * MASK + x];
        assert!(is(167, 87) && !is(96, 106) && is(130, 150) && !is(20, 20));
        // One frame's outline a pixel out goes; a finger put out for one frame stays.
        let mut odd = disc(21.0);
        (30..50).for_each(|y| odd[y * W + 68..y * W + 90].fill(true));
        let calm = steadied(&whole, &odd, &whole, W);
        assert!(!calm[20 * W + 48] && odd[20 * W + 48] && calm[40 * W + 80]);
    }
}
