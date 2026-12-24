//! A red line drawn on a sheet, or on a screenshot of part of one, read back in model space.

use super::match_up::{Placed, place};
use super::sheet::in_box;
use super::BG;
use crate::picture;
use anyhow::{Context, Result, ensure};
use glam::{DVec2, DVec3};
use image::RgbImage;
use mk_base::np::{median, py_round};
use serde_json::{Value, json};
use std::path::Path;

/// The middles of the red marks in a picture.
pub fn red_pixels(im: &RgbImage) -> Vec<DVec2> {
    let red = |p: &[u8; 3]| {
        let [r, g, b] = p.map(i32::from);
        r > 150 && g < 100 && b < 100 && r - g.max(b) > 80
    };
    im.enumerate_pixels().filter(|(_, _, p)| red(&p.0)).map(|(x, y, _)| DVec2::new(x.into(), y.into())).collect()
}

/// The picture without its marks (and two pixels round them): each filled from its rim inwards.
fn unmarked(im: &RgbImage, red: &[DVec2]) -> RgbImage {
    let (w, h) = (im.width() as i32, im.height() as i32);
    let mut hole = vec![false; (w * h) as usize];
    for p in red {
        for y in (p.y as i32 - 2).max(0)..=(p.y as i32 + 2).min(h - 1) {
            for x in (p.x as i32 - 2).max(0)..=(p.x as i32 + 2).min(w - 1) {
                hole[(y * w + x) as usize] = true;
            }
        }
    }
    let mut out = im.clone();
    let mut left: Vec<(i32, i32)> = (0..w * h).filter(|i| hole[*i as usize]).map(|i| (i % w, i / w)).collect();
    while !left.is_empty() {
        let mut filled = Vec::new();
        left.retain(|&(x, y)| {
            let (mut n, mut sum) = (0, [0u32; 3]);
            for (x, y) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy))) {
                if x >= 0 && y >= 0 && x < w && y < h && !hole[(y * w + x) as usize] {
                    n += 1;
                    (0..3).for_each(|c| sum[c] += u32::from(out.get_pixel(x as u32, y as u32).0[c]));
                }
            }
            if n > 0 {
                filled.push((x, y, sum.map(|s| (s / n) as u8)));
            }
            n == 0
        });
        if filled.is_empty() {
            break; // nothing but marks
        }
        for (x, y, c) in filled {
            out.get_pixel_mut(x as u32, y as u32).0 = c;
            hole[(y * w + x) as usize] = false;
        }
    }
    out
}

/// Reads a line drawn in pure red on a sheet, or on a screenshot of part of it (scaled, with a window's borders): which cell
/// it is on, its points (m), and how far inside (+) or outside (-) of the outline each `step_mm` of it lies. The outline is
/// the sheet's cover (`mask_png`, else `<sheet>.mask.png` beside it), or guessed from the colours without one.
pub fn trace(marked: &Path, sheet_png: &Path, layout: &Value, mask_png: Option<&Path>, step_mm: f64) -> Result<Value> {
    let read = |p: &Path| Ok::<_, anyhow::Error>(picture::open(p).with_context(|| format!("cannot read {}", p.display()))?.into_rgb8());
    let (sheet, marked) = (read(sheet_png)?, read(marked)?);
    let red = red_pixels(&marked);
    ensure!(red.len() >= 5, "no red line in the marked image (draw it in pure red)");
    let Placed { map, method, score } = place(&unmarked(&marked, &red), &sheet)?;
    let points: Vec<DVec2> = red.iter().map(|p| map.at(*p)).collect();
    let mut out = trace_points(&points, sheet_png, layout, mask_png, step_mm, Some(&sheet))?;
    out["registration"] = json!({"method": method, "score": score, "scale": py_round(map.scale(), 4)});
    Ok(out)
}

/// The cell of a sheet that holds most of the points (sheet pixels), and which of them it holds.
pub fn sheet_cell<'a>(layout: &'a Value, points: &[DVec2]) -> Option<(&'a Value, Vec<bool>)> {
    let mut best: Option<(usize, &Value)> = None;
    for cell in layout["cells"].as_array()? {
        let n = points.iter().filter(|p| in_box(cell, **p)).count();
        if best.is_none_or(|b| n > b.0) {
            best = Some((n, cell));
        }
    }
    best.map(|(_, cell)| (cell, points.iter().map(|p| in_box(cell, *p)).collect()))
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().context("the sheet's layout is broken")
}

fn vec3(v: &Value) -> Result<DVec3> {
    Ok(DVec3::new(number(&v[0])?, number(&v[1])?, number(&v[2])?))
}

fn frame(cell: &Value) -> Result<[f64; 4]> {
    let b = &cell["box"];
    Ok([number(&b[0])?, number(&b[1])?, number(&b[2])?, number(&b[3])?])
}

/// Sheet pixels in model space, on the plane of the cell's view through its centre.
pub fn cell_world(cell: &Value, layout: &Value, points: &[DVec2]) -> Result<Vec<DVec3>> {
    let [x, y, w, h] = frame(cell)?;
    let scale = number(&layout["px_per_m"])?;
    let (c, r, u) = (vec3(&cell["centre"])?, vec3(&cell["right"])?, vec3(&cell["up"])?);
    Ok(points.iter().map(|p| c + (p.x - x - w / 2.0) / scale * r + (h / 2.0 - (p.y - y)) / scale * u).collect())
}

/// The covered pixels of a cell guessed from its colours: what is unlike the background, cracks closed, and what is enclosed.
fn guessed(sheet: &RgbImage, [x, y, w, h]: [usize; 4], bg: [i32; 3]) -> Vec<bool> {
    let unlike = |i: usize| {
        let p = sheet.get_pixel((x + i % w) as u32, (y + i / w) as u32).0;
        (0..3).any(|c| (i32::from(p[c]) - bg[c]).abs() > 12)
    };
    let on: Vec<bool> = (0..w * h).map(unlike).collect();
    // `set` grown by a pixel all round (the rim beyond the picture counts as `beyond`)
    let near = |on: &[bool], want: bool| -> Vec<bool> {
        let any = |i: usize| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(1)..(y + 2).min(h)).any(|y| (x.saturating_sub(1)..(x + 2).min(w)).any(|x| on[y * w + x] == want))
        };
        (0..w * h).map(any).collect()
    };
    let grown = near(&on, true);
    let closed: Vec<bool> = near(&grown, false).iter().map(|shrinks| !shrinks).collect();
    // what the corner's background does not reach is inside
    let mut outside = vec![false; w * h];
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        if closed[i] == closed[0] && !std::mem::replace(&mut outside[i], true) {
            let (x, y) = (i % w, i / w);
            stack.extend([(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten());
        }
    }
    (0..w * h).map(|i| closed[i] || !outside[i]).collect()
}

/// How far each set pixel is from the nearest one that is not, by steps of one, 1.4 (across a corner) and 2.1969 (a knight's
/// move): OpenCV's distance over 5 x 5.
fn distance(on: &[bool], w: usize, h: usize) -> Vec<f64> {
    const FAR: i64 = 1 << 40;
    let [one, across, knight] = [1.0, 1.4, 2.1969].map(|v: f64| (v * 65536.0).round() as i64);
    let steps = [(-1, 0, one), (0, -1, one), (-1, -1, across), (1, -1, across), (-2, -1, knight), (2, -1, knight), (-1, -2, knight), (1, -2, knight)];
    let mut d: Vec<i64> = on.iter().map(|on| if *on { FAR } else { 0 }).collect();
    let pass = |i: usize, sign: i64, d: &mut [i64]| {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for (dx, dy, far) in steps {
            let (x, y) = (x + sign * dx, y + sign * dy);
            if x >= 0 && y >= 0 && x < w as i64 && y < h as i64 {
                d[i] = d[i].min(d[y as usize * w + x as usize] + far);
            }
        }
    };
    (0..w * h).for_each(|i| pass(i, 1, &mut d));
    (0..w * h).rev().for_each(|i| pass(i, -1, &mut d));
    d.iter().map(|d| *d as f64 / 65536.0).collect()
}

/// A line given as sheet pixels in any order (a stroke on a review page, say): what [`trace`] finds, without placing it.
/// `sheet` is the sheet's picture when it was read already.
pub fn trace_points(points: &[DVec2], sheet_png: &Path, layout: &Value, mask_png: Option<&Path>, step_mm: f64, sheet: Option<&RgbImage>) -> Result<Value> {
    let found = sheet_cell(layout, points).filter(|(_, on)| on.iter().any(|on| *on) && 2 * on.iter().filter(|on| **on).count() >= points.len());
    let (cell, on) = found.context("the line is not on one cell of the sheet")?;
    let whole = frame(cell)?.map(|v| v as usize);
    let [x, y, w, h] = whole;
    let beside = sheet_png.with_extension("mask.png");
    let mask = mask_png.unwrap_or(&beside);
    let sil: Vec<bool> = if mask.is_file() {
        let m = picture::open(mask)?.into_luma8();
        ensure!(m.width() as usize >= x + w && m.height() as usize >= y + h, "{}: smaller than the sheet", mask.display());
        (0..w * h).map(|i| m.get_pixel((x + i % w) as u32, (y + i / w) as u32).0[0] > 127).collect()
    } else {
        let read;
        let sheet = match sheet {
            Some(s) => s,
            None => {
                read = picture::open(sheet_png).with_context(|| format!("cannot read {}", sheet_png.display()))?.into_rgb8();
                &read
            }
        };
        let bg = std::array::from_fn(|c| layout["bg"][c].as_i64().map_or(i32::from(BG[c]), |v| v as i32));
        guessed(sheet, whole, bg)
    };
    let inside = distance(&sil, w, h);
    let outside = distance(&sil.iter().map(|on| !on).collect::<Vec<_>>(), w, h);
    let px_per_m = number(&layout["px_per_m"])?;
    let mine: Vec<DVec2> = points.iter().zip(&on).filter(|(_, on)| **on).map(|(p, _)| *p).collect();
    let inset: Vec<f64> = mine
        .iter()
        .map(|p| {
            let at = |v: f64, n: usize| (v.round_ties_even().max(0.0) as usize).min(n - 1);
            let i = at(p.y - y as f64, h) * w + at(p.x - x as f64, w);
            (if sil[i] { inside[i] } else { -outside[i] }) / px_per_m * 1000.0
        })
        .collect();

    // along the stroke: the way its points spread most, running as the region's axis does
    let world = cell_world(cell, layout, &mine)?;
    let n = mine.len() as f64;
    let mid = mine.iter().sum::<DVec2>() / n;
    let (xx, yy, xy) = mine.iter().map(|p| *p - mid).fold((0.0, 0.0, 0.0), |(a, b, c), d| (a + d.x * d.x, b + d.y * d.y, c + d.x * d.y));
    let way = DVec2::from_angle(0.5 * (2.0 * xy).atan2(xx - yy));
    let mut along: Vec<f64> = mine.iter().map(|p| (*p - mid).dot(way) / px_per_m).collect();
    let (origin, axis) = (vec3(&cell["origin"])?, vec3(&cell["axis"])?);
    let ends = |along: &[f64]| {
        let pick = |s: f64| (0..along.len()).max_by(|&a, &b| (s * along[a]).total_cmp(&(s * along[b]))).unwrap_or(0);
        (pick(-1.0), pick(1.0))
    };
    let (first, last) = ends(&along);
    if (world[last] - world[first]).dot(axis) < 0.0 {
        along.iter_mut().for_each(|a| *a = -*a);
    }
    let low = along.iter().copied().fold(f64::INFINITY, f64::min);
    along.iter_mut().for_each(|a| *a -= low);
    let length = along.iter().copied().fold(0.0, f64::max);
    let step = step_mm / 1000.0;
    let mut samples = Vec::new();
    for k in 0..=(length / step) as usize {
        let at: Vec<usize> = (0..along.len()).filter(|&i| along[i] >= k as f64 * step && along[i] < (k + 1) as f64 * step).collect();
        if at.len() < 2 {
            continue;
        }
        let p = at.iter().map(|&i| world[i]).sum::<DVec3>() / at.len() as f64;
        samples.push(json!({
            "along_mm": py_round((k as f64 + 0.5) * step_mm, 1), "region_mm": py_round((p - origin).dot(axis) * 1000.0, 1),
            "inset_mm": py_round(median(&at.iter().map(|&i| inset[i]).collect::<Vec<_>>()), 2),
            "point": p.to_array().map(|v| py_round(v, 5)),
        }));
    }
    let (lo, hi) = inset.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    Ok(json!({
        "cell": cell["label"], "model": cell["model"], "pose": cell["pose"], "view": cell["view"], "points": mine.len(),
        "length_mm": py_round(length * 1000.0, 1),
        "inset_mm": {"max": py_round(hi, 2), "mean": py_round(inset.iter().sum::<f64>() / n, 2), "min": py_round(lo, 2)},
        "samples": samples,
        "note": "inset_mm > 0: the line runs inside the outline by that much (trim); < 0: outside it (add)",
    }))
}
