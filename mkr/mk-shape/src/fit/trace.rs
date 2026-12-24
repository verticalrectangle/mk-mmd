//! A photo's outline as points: what an agent builds a profile, a blade or a handle from, instead of reading places off the
//! photo by eye.
use anyhow::{Result, ensure};
use glam::DVec3;

use crate::eyes::{Look, Mask, Outline, View};

/// The lines of the outline, the longest first, as text. `area`: only what lies in that box of the photo's pixels (left,
/// top, right, bottom); `within`: pixels of the photo the lines may leave the outline; `seen`: from where the thing was
/// taken, to say where the points are on it.
pub fn trace(name: &str, mask: &Mask, area: Option<[f64; 4]>, within: f64, seen: Option<(&View, &Look)>) -> Result<String> {
    if let Some(why) = mask.unsure() {
        return Ok(format!("{name}: its outline is not sure, so none is given: {why}"));
    }
    ensure!(within > 0.0, "`within` is above zero");
    let [w, h] = mask.size.map(|s| s as f64);
    // a view a pixel to a metre: the lines come in pixels from the picture's middle
    let flat = View { height: h, ..View::side("front").expect("a side") };
    let lines = Outline::of_mask(&mask.on, mask.size, &flat).lines((within / mask.scale).max(0.05) as f32);
    let there = |p: &[f64; 2]| area.is_none_or(|[l, t, r, b]| p[0] >= l && p[0] <= r && p[1] >= t && p[1] <= b);
    let mut runs: Vec<(Vec<[f64; 2]>, bool)> = Vec::new();
    for l in lines {
        let p: Vec<[f64; 2]> = l.iter().map(|q| [(w / 2.0 + q.x) * mask.scale, (h / 2.0 - q.y) * mask.scale]).collect();
        if p.iter().all(there) {
            runs.push((p, true));
            continue;
        }
        // what the box cuts is given as open lines, beginning where the line comes in
        let Some(start) = (0..p.len()).find(|&i| there(&p[i]) && !there(&p[(i + p.len() - 1) % p.len()])) else { continue };
        let mut run = Vec::new();
        for i in 0..p.len() {
            let q = p[(start + i) % p.len()];
            if there(&q) {
                run.push(q);
            } else if !run.is_empty() {
                runs.push((std::mem::take(&mut run), false));
            }
        }
        if !run.is_empty() {
            runs.push((run, false));
        }
    }
    let long = |p: &[[f64; 2]]| p.windows(2).map(|a| (a[0][0] - a[1][0]).hypot(a[0][1] - a[1][1])).sum::<f64>();
    runs.retain(|r| r.0.len() > 1 && long(&r.0) > 6.0 * mask.scale);
    runs.sort_by(|a, b| long(&b.0).total_cmp(&long(&a.0)));
    ensure!(!runs.is_empty(), "{name}: no outline there");
    let count: usize = runs.iter().map(|r| r.0.len()).sum();
    ensure!(count <= 1500, "{name}: {count} points are too many to read: a `box` round the part you need, or a larger `within`");
    let mut out = format!("{name}: {} lines, {count} points within {within} pixels; the thing on their left\n", runs.len());
    for (p, closed) in &runs {
        let own: Vec<String> = p.iter().map(|q| format!("[{:.1}, {:.1}]", q[0], q[1])).collect();
        out += &format!("{}: [{}]\n", if *closed { "closed" } else { "open" }, own.join(", "));
        if let Some((v, look)) = seen {
            let (lo, hi) = look.frame();
            let mid = (lo + hi) / 2.0;
            // the upright plane through the thing's middle that faces the camera most
            let to = v.toward();
            let n = if to.z.abs() > 0.8 { DVec3::Z } else if to.x.abs() > to.y.abs() { DVec3::X } else { DVec3::Y };
            let k = v.height / h / mask.scale;
            let on: Vec<String> = p
                .iter()
                .map(|q| {
                    let plane = v.centre + v.right * (q[0] - w * mask.scale / 2.0) * k + v.up * (h * mask.scale / 2.0 - q[1]) * k;
                    let (from, way) = v.distance.map_or((plane, to), |d| (v.centre + to * d, v.centre + to * d - plane));
                    let at = from + way * ((mid - from).dot(n) / way.dot(n));
                    match n {
                        DVec3::Z => format!("[{:.4}, {:.4}]", at.x, at.y),
                        DVec3::X => format!("[{:.4}, {:.4}]", at.y, at.z),
                        _ => format!("[{:.4}, {:.4}]", at.x, at.z),
                    }
                })
                .collect();
            let (axes, at) = match n {
                DVec3::Z => ("x, y", format!("z = {:.4}", mid.z)),
                DVec3::X => ("y, z", format!("x = {:.4}", mid.x)),
                _ => ("x, z", format!("y = {:.4}", mid.y)),
            };
            out += &format!("  on the thing, {axes} where {at}: [{}]\n", on.join(", "));
        }
    }
    Ok(out)
}
