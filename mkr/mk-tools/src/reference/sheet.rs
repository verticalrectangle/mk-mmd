//! A set's contact sheet: a row a clip, frames chosen where something was measured (a blink, the widest shift of the gaze,
//! the mouth widest open, the head turned furthest, a gesture), with the points found drawn on them. It is made of other
//! people's pictures: it stays in the cache.

use std::path::Path;

use anyhow::{Context, Result};
use glam::DVec2;
use image::codecs::jpeg::JpegEncoder;
use mk_base::np;
use mk_base::palette::{Palette, srgb};
use mk_base::text::draw::{Align, Type};
use mk_film::finish::clips;
use mk_film::fx::run::Shot;
use serde_json::{Value, json};

use super::dsp::percentile;
use super::measure::{self, Clip};
use super::store::Set;
use super::track::{BODY, FACE, Track};
use crate::common::{make_room, round, text, usage};
use crate::draw::{Picture, Rgba};

const OVAL: [usize; 36] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58,
    132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
const LIPS: [usize; 20] = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
const EYES: [[usize; 6]; 2] = [[362, 385, 387, 263, 373, 380], [33, 160, 158, 133, 153, 144]];
const HAND: [[usize; 2]; 21] = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
    [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const ARMS: [[usize; 2]; 5] = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const TILE: [u32; 2] = [512, 288];
const GAP: usize = 6;
/// Seconds between two frames of a row.
const APART: f64 = 0.8;

/// The part of a clip's frames that shows (left, top, width, height in pixels, 16:9): around the head, the hands and the
/// shoulders all through the clip.
fn part(t: &Track) -> [f64; 4] {
    let mut all: [Vec<f64>; 2] = Default::default();
    let mut put = |p: &[f32]| {
        if p[0].is_finite() && p[1].is_finite() {
            all[0].push(p[0] as f64 * t.w);
            all[1].push(p[1] as f64 * t.h);
        }
    };
    for f in 0..t.n {
        [10, 152, 234, 454].iter().for_each(|i| put(&t.face[f * FACE + i]));
        [11, 12].iter().map(|i| &t.body[f * BODY + i]).filter(|p| p[3] > 0.5).for_each(|p| put(p));
    }
    t.hands.iter().for_each(|p| put(p));
    let most = t.w.min(t.h * 16.0 / 9.0);
    if all[0].len() < 5 {
        return [0.0, 0.0, most, most * 9.0 / 16.0];
    }
    let [x, mut y] = all.map(|v| [percentile(&v, 1.0), percentile(&v, 99.0)]);
    y[0] -= 0.15 * (y[1] - y[0]); // room above the forehead
    let size = [x, y].map(|v| (v[1] - v[0]) * 1.25);
    let w = size[0].max(size[1] * 16.0 / 9.0).max(0.3 * t.w).min(most);
    let h = w * 9.0 / 16.0;
    [((x[0] + x[1] - w) / 2.0).clamp(0.0, t.w - w), ((y[0] + y[1] - h) / 2.0).clamp(0.0, t.h - h), w, h]
}

/// The one with the most of something, the first of equals.
fn most<T>(v: impl IntoIterator<Item = T>, of: impl Fn(&T) -> f64) -> Option<T> {
    v.into_iter().filter(|x| of(x).is_finite()).reduce(|a, b| if of(&b) > of(&a) { b } else { a })
}

/// `k` frames that show what was measured, and evenly spread ones where there is not enough: the second and what it shows.
fn picks(c: &Clip, t: &Track, k: usize) -> Vec<(f64, String)> {
    let mut all: Vec<(f64, String)> = Vec::new();
    if let Some(f) = &c.face {
        all.extend(most(&f.blinks, |b| b.depth).map(|b| (b.t, format!("blink ({:.2} s)", b.fwhm_s))));
        all.extend(most(&f.shifts, |s| s.amp).map(|s| ((s.t_on + s.t_off) / 2.0, format!("gaze shift {:.0} deg", s.amp))));
        let there = || (0..t.n).filter(|i| f.ok[*i]);
        let jaw = most(there(), |i| f.jaw[*i]).filter(|i| f.jaw[*i] > 0.2);
        all.extend(jaw.map(|i| (i as f64 / t.fps, format!("mouth open {:.2}", f.jaw[i]))));
        let yaw = most(there(), |i| f.yaw[*i].abs());
        all.extend(yaw.map(|i| (i as f64 / t.fps, format!("head yaw {:+.0} deg", f.yaw[i]))));
    }
    all.extend(most(&c.gestures, |g| g.peak_hw_s).map(|g| (g.t + g.dur_s / 2.0, "hand gesture".into())));
    let end = t.n as f64 / t.fps;
    all.retain(|(at, _)| *at > 0.2 && *at < end - 0.2);
    all.extend(np::linspace(0.1 * end, 0.9 * end, 8).into_iter().map(|at| (at, "typical".into())));
    let mut out: Vec<(f64, String)> = Vec::new();
    for (at, what) in all {
        if out.len() < k && out.iter().all(|o| (o.0 - at).abs() >= APART) {
            out.push((at, what));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// The colours the drawing uses.
struct Paint<'a>(&'a Palette);

impl Paint<'_> {
    fn of(&self, slot: &str) -> Result<Rgba> {
        let hex = self.0.get(slot).with_context(|| format!("the palette has no {slot}"))?;
        let [r, g, b] = srgb(hex)?.map(|v| (v * 255.0).round() as u8);
        Ok([r, g, b, 255])
    }
}

/// Frame `f` of a clip, its part that shows, with what was found drawn on it.
fn tile(rgb: &[u8], t: &Track, c: &Clip, f: usize, part: [f64; 4], title: String, paint: &Paint) -> Result<Picture> {
    let [x0, y0, w, h] = part.map(|v| v as usize);
    let full = t.w as usize;
    let cut: Vec<u8> = rgb.chunks_exact(full * 3).skip(y0).take(h).flat_map(|r| &r[x0 * 3..(x0 + w) * 3]).copied().collect();
    let how = Shot { name: "", index: 0, entry: 0, cover: true, focus: [0.5; 2], mirror: false, nearest: false };
    let (px, _, _) = clips::fitted(&cut, [w as u32, h as u32], TILE, &how);
    let mut pic = Picture { w: TILE[0] as usize, h: TILE[1] as usize, px: px.as_chunks::<3>().0.iter().map(|p| [p[0], p[1], p[2], 255]).collect() };
    let k = TILE[0] as f64 / part[2];
    let place = |p: &[f32]| (DVec2::new(p[0] as f64 * t.w - part[0], p[1] as f64 * t.h - part[1])) * k;
    let halo = paint.of("base")?;
    // A dark rim keeps a thin line readable on any picture.
    let line = |pic: &mut Picture, a: DVec2, b: DVec2, colour: Rgba, width: f64| {
        pic.line(a, b, halo, width + 2.0);
        pic.line(a, b, colour, width);
    };
    let dot = |pic: &mut Picture, at: DVec2, r: f64, colour: Rgba| pic.polygon(&[&ring(at, r)], colour);
    let face = &t.face[f * FACE..][..FACE];
    if face[0][0].is_finite() {
        for (points, slot) in [(&OVAL[..], "iris"), (&LIPS, "rose"), (&EYES[0], "foam"), (&EYES[1], "foam")] {
            let colour = paint.of(slot)?;
            for (a, b) in points.iter().zip(points.iter().cycle().skip(1)) {
                line(&mut pic, place(&face[*a]), place(&face[*b]), colour, 1.0);
            }
        }
        dot(&mut pic, place(&face[1]), 3.0, paint.of("gold")?);
    }
    let body = &t.body[f * BODY..][..BODY];
    for [a, b] in ARMS.map(|b| b.map(|i| &body[i])) {
        if a[3] > 0.5 && b[3] > 0.5 {
            line(&mut pic, place(a), place(b), paint.of("love")?, 2.0);
        }
    }
    for hand in [0, 1].map(|k| t.hand_at(f, k)).into_iter().filter(|h| h[0][0].is_finite()) {
        for [a, b] in HAND {
            line(&mut pic, place(&hand[a]), place(&hand[b]), paint.of("pine")?, 1.0);
        }
        dot(&mut pic, place(&hand[8]), 4.0, paint.of("gold")?);
    }
    let mut lines = vec![title];
    if let Some(s) = c.face.as_ref().filter(|s| s.pitch[f].is_finite()) {
        lines.push(format!("pitch {:+.0} yaw {:+.0} roll {:+.0} deg", s.pitch[f], s.yaw[f], s.roll[f]));
        let bits: Vec<String> = [("lids", s.closure[f]), ("jaw", s.jaw[f])]
            .iter()
            .filter(|b| b.1.is_finite())
            .map(|(k, v)| format!("{k} {v:.2}"))
            .collect();
        lines.push(bits.join("  "));
    }
    let said = lines.join("\n").trim_end().to_owned();
    let kind = Type::plain(13.0);
    let [_, _, r, b] = kind.bbox_lines(&said, Align::Left);
    pic.rounded(DVec2::ZERO, DVec2::new(r + 12.0, b + 10.0), 0.0, [halo[0], halo[1], halo[2], 204]);
    pic.text(DVec2::new(6.0, 5.0), &said, &kind, paint.of("text")?);
    Ok(pic)
}

fn ring(at: DVec2, r: f64) -> [DVec2; 16] {
    std::array::from_fn(|i| at + r * DVec2::from_angle(i as f64 / 16.0 * std::f64::consts::TAU))
}

/// Writes the sheet of every clip of the set that has its track and its video; what it shows.
pub fn make(set: &Set, out: &Path, per_row: usize, palette: &Palette) -> Result<Value> {
    let paint = Paint(palette);
    let base = paint.of("base")?;
    let (mut rows, mut shown, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    for entry in set.need_clips()? {
        let id = entry["id"].as_i64().unwrap_or_default();
        let (track, video) = (set.track(id), set.video(id));
        if !track.exists() || !video.exists() {
            let why = if track.exists() { "video missing (cleaned?): `mk ref track` downloads it again" } else { "track missing" };
            skipped.push(json!({"id": id, "why": why}));
            continue;
        }
        let t = Track::read(&track)?;
        let (_, c) = measure::clip(&entry, &t);
        let part = part(&t);
        let source = clips::open(&video, None)?.opencv;
        let mut row = Picture::new(per_row * (TILE[0] as usize + GAP) - GAP, TILE[1] as usize, base);
        let picks = picks(&c, &t, per_row);
        for (k, (at, what)) in picks.iter().enumerate() {
            let f = (np::rint(at * t.fps) as usize).min(t.n - 1);
            let title = format!("{id}  {:.2} s  {what}", f as f64 / t.fps);
            let one = tile(&clips::rgb(&source, f as u32)?, &t, &c, f, part, title, &paint)?;
            row.paste(&one, [k * (TILE[0] as usize + GAP), 0]);
        }
        rows.push(row);
        let frames: Vec<Value> = picks.into_iter().map(|(at, what)| json!({"t": round(at, 2), "label": what})).collect();
        shown.push(json!({"id": id, "frames": frames}));
    }
    let Some(w) = rows.first().map(|r| r.w) else {
        return Err(usage("nothing to draw: no clip of the set has both a track and its downloaded video (`mk ref track`)"));
    };
    let step = TILE[1] as usize + GAP;
    let mut sheet = Picture::new(w, rows.len() * step - GAP, base);
    rows.iter().enumerate().for_each(|(i, r)| sheet.paste(r, [0, i * step]));
    make_room(out)?;
    let mut data = Vec::new();
    sheet.image().write_with_encoder(JpegEncoder::new_with_quality(&mut data, 88))?;
    crate::common::write(out, &data)?;
    Ok(json!({"out": text(out), "size": [sheet.w, sheet.h], "bytes": data.len(), "clips": shown, "skipped": skipped}))
}
