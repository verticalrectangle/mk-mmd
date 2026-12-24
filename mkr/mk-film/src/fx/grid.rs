//! The frame shrunk into cells, the figure in each on a chessboard of colours; new cells grow out of the old ones on the
//! hits.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use mk_base::tween::Ease;
use mkr_post::fx::mandala::Back as Painted;
use mkr_post::fx::silk::Bands;
use mkr_post::fx::{Op, grid as post};

use super::chk::{Chk, Ge, In, whole};
use super::{FrameFx, Fx, Plan, Spec, f32s};
use super::masked::{edge, shadow};
use super::parts::{Fill, self, pick, Rgb};
use super::collage::{SILK_LINE, SILK_SOFT, back_of, cutout};
use super::fields::Back;
use super::frame_of;
use super::run::round;

#[derive(Debug, Clone, Deserialize)]
pub struct Grid {
    pub cells: Vec<[i64; 2]>,
    pub divide: f64,
    pub piece: Option<Rgb>,
    pub seed: i64,
    #[serde(flatten)]
    pub figure: parts::Figure,
}

impl Spec for Grid {
    const KEYS: &'static [&'static str] = &["at", "back", "cells", "divide", "edge", "every", "fill", "height",
        "inks", "keys", "lane", "min_db", "objects", "offset", "piece", "pivot", "seed", "shadow", "shot", "times"];

    fn defaults() -> Value {
        json!({"back": "base", "fill": "picture", "edge": null, "shadow": null, "keys": null, "pivot": "base", "inks":
              null, "offset": [4.0, -3.0], "min_db": null, "every": 1, "shot": null, "at": null, "height": null,
              "cells": 3, "piece": null, "seed": 1, "divide": 0.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        parts::figure(c)?;
        let v = c.get("cells").clone();
        let one = std::slice::from_ref(&v);
        let list = v.as_array().map_or(one, Vec::as_slice);
        if list.is_empty() {
            return Err(c.fail("cells is a whole number (per side), [columns, rows], or a list of them"));
        }
        let what = c.at("cells");
        let n = |v: &Value| whole(v, &what, In(1.0, 16.0));
        let layout = |v: &Value| match v.as_array().map(Vec::as_slice) {
            Some([a, b]) => Ok([n(a)?, n(b)?]),
            Some(_) => anyhow::bail!("{what} = {}: a layout is n (n x n) or [columns, rows]", v.repr()),
            None => n(v).map(|n| [n, n]),
        };
        let cells = list.iter().map(layout).collect::<Result<Vec<_>>>()?;
        c.set("cells", json!(cells));
        c.num("divide", Ge(0.0))?;
        c.colour_opt("piece")?;
        c.seed()
    }
}

impl Plan for Grid {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let s = fx.share(cx.t(frame));
        if s <= 0.0 {
            return Ok(true);
        }
        let k = cx.step(fx, frame);
        let boxes = self.boxes(cx, fx, frame, k);
        let piece = self.piece.map(|c| (self.piece_cell(fx, k), c));
        let f = &self.figure;
        let own = |c: &[i64; 2]| pick(&f.fill, k + c[0] + c[1]);
        let flat = |c: &[i64; 2]| piece.filter(|(at, _)| at == c).map(|(_, c)| c);
        let silk = boxes.iter().any(|(_, c)| matches!(own(c), Some(Fill::Silk(_))));
        let pictured = silk || boxes.iter().any(|(_, c)| flat(c).is_none() && own(c).is_none());
        let figure = cutout(cx, fx, &f.stand, frame, pictured)?;
        let [w, h] = cx.wh();
        let (edge, mut shadow) = (edge(cx, &f.edge), shadow(cx, &f.shadow));
        let off = f.offset.map(|v| v * cx.px);
        let (mut small, mut pad, mut sc) = (cx.size, 2, 1.0);
        if let Some(([x0, y0, x1, y1], _)) = boxes.first() {
            sc = (x1 - x0).min(y1 - y0);
            small = [w, h].map(|n| round(n * sc).max(1) as u32);
            let ew = edge.as_ref().map_or(0.0, |e| e.width);
            let reach = shadow.as_ref().map_or(0.0, |s| s.offset[0].hypot(s.offset[1]) * sc + 3.0 * s.blur * sc);
            pad = (ew + reach + if silk { off[0].hypot(off[1]) } else { 0.0 }).ceil() as u32 + 2;
        }
        let (sw, sh) = (f64::from(small[0]), f64::from(small[1]));
        // the prints it takes: one for each number of inks its cells use, in the order they are met
        let mut prints: Vec<usize> = Vec::new();
        let mut cells = Vec::with_capacity(boxes.len());
        for ([x0, y0, x1, y1], c) in &boxes {
            let inks = matches!(own(c), Some(Fill::Silk(_))).then(|| pick(&f.inks, k + c[0] + c[1]));
            if let Some(i) = inks && !prints.contains(&i.len()) {
                prints.push(i.len());
            }
            let b = [round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)];
            if b[2] <= b[0] || b[3] <= b[1] {
                continue;
            }
            let at = [round((x0 + x1) * w / 2.0 - sw / 2.0) - b[0], round((y0 + y1) * h / 2.0 - sh / 2.0) - b[1]];
            let back = match pick(&f.back, k + c[0] + c[1]) {
                Some(Back::Flat(c)) => post::CellBack::Color(f32s(*c)),
                Some(Back::Pattern { .. }) => {
                    let size = [b[2].min(i64::from(cx.size[0])) - b[0], b[3].min(i64::from(cx.size[1])) - b[1]].map(|v| v as u32);
                    let Painted::Pattern(p) = back_of(cx, fx, f, frame, k + c[0] + c[1], size) else { return Ok(false) };
                    post::CellBack::Pattern(p)
                }
                _ => {
                    let from = [(-at[0]).max(0), (-at[1]).max(0)];
                    let n = [i64::from(small[0]).min(b[2] - b[0] - at[0]) - from[0], i64::from(small[1]).min(b[3] - b[1] - at[1]) - from[1]];
                    if n[0] <= 0 || n[1] <= 0 {
                        return Ok(false);
                    }
                    post::CellBack::Picture {
                        part: [from[0], from[1], n[0], n[1]].map(|v| v as u32),
                        at: [b[0] + at[0] + from[0], b[1] + at[1] + from[1]].map(|v| v as i32),
                    }
                }
            };
            let (mut fill, mut silk) = (None, None);
            match (flat(c), own(c), inks) {
                (Some(c), ..) => fill = Some(f32s(c)),
        (None, Some(Fill::Flat(c)), _) => fill = Some(f32s(*c)),
                (None, _, Some(i)) => {
                    let band = prints.iter().position(|n| *n == i.len()).unwrap_or(0);
                    silk = Some(post::SilkFill { band, inks: i.iter().map(|c| f32s(*c)).collect() });
                }
                _ => {}
            }
            cells.push(post::Cell { area: b.map(|v| v as u32), back, at: [b[0] + at[0], b[1] + at[1]].map(|v| v as i32), fill, silk });
        }
        if let Some(s) = &mut shadow {
            (s.offset, s.blur) = (s.offset.map(|v| v * sc), s.blur * sc);
        }
        let band = |n: &usize| Bands { n: *n as u32, soft: SILK_SOFT * cx.px, line: SILK_LINE * cx.px, offset: off };
        let silks = prints.iter().map(band).collect();
        out.push(Op::Grid(post::Grid { figure, small, pad, cells, silks, edge, shadow, strength: s }));
        Ok(true)
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn found_pivot(&self) -> bool {
        self.figure.stand.found_pivot()
    }
}

type Boxes = Vec<([f64; 4], [i64; 2])>;

/// Cell (i, j) of a layout, in frame fractions.
fn cell(d: [i64; 2], [i, j]: [i64; 2]) -> [f64; 4] {
    let at = |i: i64, n: i64| i as f64 / n as f64;
    [at(i, d[0]), at(j, d[1]), at(i + 1, d[0]), at(j + 1, d[1])]
}

impl Grid {
    /// The cells on `frame` after `k` hits: their boxes, and the cell of the layout whose colours each shows. On a step to
    /// more cells each grows out of the one that held its middle; to fewer, the old ones slide into the new.
    fn boxes(&self, cx: &FrameFx, fx: &Fx, frame: i64, k: i64) -> Boxes {
        let b = *pick(&self.cells, k);
        let every = |d: [i64; 2]| (0..d[1]).flat_map(move |j| (0..d[0]).map(move |i| [i, j]));
        let rest = || every(b).map(|c| (cell(b, c), c)).collect();
        if k == 0 || self.divide <= 0.0 {
            return rest();
        }
        let a = *pick(&self.cells, k - 1);
        let mut hits: Vec<i64> = cx.times(fx).iter().map(|t| frame_of(*t, cx.fps, cx.frame0)).filter(|g| *g > fx.f0).collect();
        hits.sort_unstable();
        let h = hits[k as usize - 1];
        let run = self.divide * cx.fps;
        let run = hits.iter().find(|g| **g > h).map_or(run, |n| run.min((n - h) as f64));
        let u = if run > 0.0 { (frame - h) as f64 / run } else { 1.0 };
        if a == b || u >= 1.0 {
            return rest();
        }
        let e = Ease::Out.at(u);
        let owner = |c: [i64; 2], of: [i64; 2], from: [i64; 2]| -> [i64; 2] {
            std::array::from_fn(|n| (((c[n] as f64 + 0.5) * of[n] as f64 / from[n] as f64) as i64).min(of[n] - 1))
        };
        let go = |p: [f64; 4], q: [f64; 4]| std::array::from_fn(|n| p[n] + (q[n] - p[n]) * e);
        if b[0] * b[1] >= a[0] * a[1] {
            return every(b).map(|c| (go(cell(a, owner(c, a, b)), cell(b, c)), c)).collect();
        }
        every(a)
            .map(|c| {
                let to = owner(c, b, a);
                (go(cell(a, c), cell(b, to)), to)
            })
            .collect()
    }

    /// The cell the piece stands on after `k` hits: a knight's move on each, not straight back while another is open.
    fn piece_cell(&self, fx: &Fx, k: i64) -> [i64; 2] {
        const KNIGHT: [[i64; 2]; 8] = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]];
        let mut rng = Rng::new([self.seed, fx.index as i64]);
        let (mut at, mut prev) = ([(self.cells[0][0] - 1) / 2, 0], None);
        for s in 1..=k {
            let d = *pick(&self.cells, s);
            at = [at[0].min(d[0] - 1), at[1].min(d[1] - 1)];
            let moves = KNIGHT.map(|m| [at[0] + m[0], at[1] + m[1]]);
            let moves: Vec<_> = moves.into_iter().filter(|p| (0..d[0]).contains(&p[0]) && (0..d[1]).contains(&p[1])).collect();
            let fresh: Vec<_> = moves.iter().copied().filter(|p| Some(*p) != prev).collect();
            let open = if fresh.is_empty() { &moves } else { &fresh };
            if !open.is_empty() {
                prev = Some(at);
                at = open[rng.index(open.len())];
            }
        }
        at
    }
}
