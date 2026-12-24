//! Where a stretch flashes by the phone measure: its worst seconds side by side, each a column of the picture at four of its
//! changes. Over every spot lies how many times that second it goes there and back within the counted changes (the redder the
//! more), and the worst 10-degree field is framed.

use std::path::Path;
use std::sync::Mutex;

use anyhow::Result;
use mk_base::text::draw::Type;
use serde_json::{Value, json};

use crate::flash::{FIELD, Kind, LIMIT, Spots, Times, field, said};
use crate::picture::{Picture, WHITE, YELLOW, need_picture};
use crate::text;
use crate::video::Video;

/// Seconds drawn at the most, and pictures of each.
const COLUMNS: usize = 6;
const ROWS: usize = 4;
/// Pixels of a still's short side: 28 a spot.
const SHORT: usize = 252;

struct Column {
    from: usize,
    /// how many times each spot goes there and back
    there: Vec<f64>,
    at: [usize; 2],
    show: Vec<usize>,
}

/// Draws the worst seconds that lie inside `span` into `out`; the report's `map`.
pub fn draw(video: &Video, spots: &Spots, light: &Kind, t: Times, span: [usize; 2], out: &Path) -> Result<Value> {
    need_picture(out)?;
    let [across, down] = spots.grid;
    let m = across * down;
    let end = (span[1] + 2).saturating_sub(t.second).min(light.phone.len());
    let mut order: Vec<usize> = (span[0]..end).filter(|s| light.phone[*s] > LIMIT).collect();
    order.sort_by(|a, b| light.phone[*b].total_cmp(&light.phone[*a]));
    let mut picks: Vec<usize> = Vec::new();
    for s in order {
        if picks.len() < COLUMNS && picks.iter().all(|p| p.abs_diff(s) * 4 >= t.second * 3) {
            picks.push(s);
        }
    }
    picks.sort_unstable();
    if picks.is_empty() {
        return Ok(json!({"out": null, "why": "no second of these frames is over 3 by the phone measure"}));
    }
    let (mut columns, mut seconds) = (Vec::new(), Vec::new());
    for from in picks {
        let f = light.field(from);
        let ev: Vec<_> = f.changes.iter().filter(|c| c.frame >= from && c.frame < from + t.second).collect();
        let mut there = vec![0.0; m];
        for c in &ev {
            let near = t.near(c.frame, spots.n);
            for (s, v) in there.iter_mut().enumerate() {
                if near.clone().any(|i| spots.way[i * m + s] == if c.up { 1 } else { -1 }) {
                    *v += 0.5;
                }
            }
        }
        let step = (ev.len() - 1) as f64 / (ROWS - 1) as f64;
        let show = (0..ROWS).map(|i| ev[(i as f64 * step).round_ties_even() as usize].frame).collect();
        seconds.push(json!({
            "from": from,
            "flashes": light.phone[from],
            "field": field(f.at, spots.grid),
            "changes": said(&f.changes, from, t.second),
        }));
        columns.push(Column { from, there, at: f.at, show });
    }
    let side = SHORT / across.min(down);
    let [w, h] = [across * side, down * side];
    let sheet = Mutex::new(Picture::new(columns.len() * (w + 6), ROWS * (h + 4) + 22));
    let place = |c: usize, r: usize| [c * (w + 6), 22 + r * (h + 4)];
    let wanted: Vec<usize> = columns.iter().flat_map(|c| c.show.iter().copied()).collect();
    video.frames(&wanted, None, [w, h], |f, px| {
        let mut sheet = sheet.lock().unwrap_or_else(|e| e.into_inner());
        for (c, column) in columns.iter().enumerate() {
            for r in (0..ROWS).filter(|r| column.show[*r] == f) {
                sheet.paste(px, w, place(c, r));
            }
        }
        Ok(())
    })?;
    let mut sheet = sheet.into_inner().unwrap_or_else(|e| e.into_inner());
    let kind = Type::plain(15.0);
    let dark = kind.clone().stroked(2.0);
    for (c, column) in columns.iter().enumerate() {
        let title = format!("second from {}: {} a second", column.from, light.phone[column.from]);
        sheet.label([c * (w + 6) + 3, 3], &title, &kind, YELLOW);
        for r in 0..ROWS {
            let [left, top] = place(c, r);
            let spot = |x: usize, y: usize, nx: usize, ny: usize| {
                [left + x * side, top + y * side, left + (x + nx) * side, top + (y + ny) * side]
            };
            for (s, k) in column.there.iter().enumerate().filter(|(_, k)| **k >= 1.0) {
                let area = spot(s % across, s / across, 1, 1);
                sheet.tint(area, [255, 0, 0], (k / 5.0).min(1.0) * 95.0 / 255.0);
                if r == 0 {
                    for (kind, colour) in [(&dark, [0; 3]), (&kind, WHITE)] {
                        sheet.label([area[0] + 4, area[1] + 5], &k.to_string(), kind, colour);
                    }
                }
            }
            sheet.frame(spot(column.at[1], column.at[0], FIELD, FIELD), YELLOW);
            for (kind, colour) in [(&dark, [0; 3]), (&kind, YELLOW)] {
                sheet.label([left + 4, top + h - 20], &format!("f{}", column.show[r]), kind, colour);
            }
        }
    }
    sheet.write(out)?;
    Ok(json!({"out": text(out), "size": [sheet.w, sheet.h], "seconds": seconds}))
}
