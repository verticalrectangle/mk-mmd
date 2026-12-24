//! The trail a sheet's live sticker leaves: copies of it as it lay before, some frames apart, dropped along the way it went
//! (a train) or wound round it (a spiral).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use mk_base::tween;
use mkr_post::fx::{Op, echoes as post};
use serde::Deserialize;

use super::collage::warp;
use super::parts::{Affine, BACK, carried};
use super::run::{Film, bounds, once};
use super::sheet::{Sheet, named};
use super::trails::{BLENDS, Trails, ramp};
use super::{FrameFx, Fx, f32s, tiles};

#[derive(Debug, Clone, Deserialize)]
pub struct Train {
    /// The sticker's own heights between two copies.
    pub spacing: f64,
    pub life: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Spiral {
    pub out: f64,
    pub turn: f64,
    pub widen: f64,
    pub scale: f64,
    pub near: f64,
    pub far: f64,
    pub spin: f64,
    pub phase: f64,
    pub squash: f64,
    pub breathe: f64,
    pub beat: f64,
    pub at: f64,
    pub arrive: f64,
    pub gather: f64,
}

/// Where a sticker lies on a frame: the middle of its coverage and its height, px.
#[derive(Debug, Clone, Copy)]
struct Spot {
    mid: [f64; 2],
    tall: f64,
}

/// The spots a trail has asked for, by frame.
#[derive(Default)]
pub struct Spots(Mutex<HashMap<i64, std::sync::Arc<OnceLock<Option<Spot>>>>>);

/// The trail and its sheet on an output.
struct Trail<'a, 'c> {
    cx: &'a FrameFx<'c>,
    fx: &'c Fx,
    sheet: &'c Sheet,
    spots: &'a Spots,
}

impl Trail<'_, '_> {
    fn spot(&self, g: i64) -> Result<Option<Spot>> {
        let cell = self.spots.0.lock().unwrap_or_else(|e| e.into_inner()).entry(g).or_default().clone();
        once(&cell, || self.found(g)).copied()
    }

    /// Its middle and height as the pass lays it: the figure's coverage carried, its rim grown round it.
    fn found(&self, g: i64) -> Result<Option<Spot>> {
        let Some(s) = self.sheet.sticker(self.cx, self.fx, g)? else { return Ok(None) };
        let cover = self.cx.reads.cover(self.cx.figure_name(self.fx, 0)?, g)?;
        let Some([x0, y0, x1, y1]) = bounds(&cover, 1) else { return Ok(None) };
        let (m, _) = self.sheet.lies(self.cx, self.fx, g)?;
        let width = s.edge.map_or(0.0, |e| e.width);
        let far = width + 3.0;
        let corners = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map(|p| carried(&m, p));
        let size = self.cx.wh();
        let lo: [f64; 2] = std::array::from_fn(|k| (corners.iter().fold(f64::MAX, |v, c| v.min(c[k])) - far).floor().max(0.0));
        let hi: [f64; 2] = std::array::from_fn(|k| (corners.iter().fold(f64::MIN, |v, c| v.max(c[k])) + far).ceil().min(size[k]));
        if hi[0] <= lo[0] || hi[1] <= lo[1] {
            return Ok(None);
        }
        let (w, h) = ((hi[0] - lo[0]) as usize, (hi[1] - lo[1]) as usize);
        let [[a, b, e], [c, d, f]] = m;
        let det = a * d - b * c;
        if det == 0.0 {
            return Ok(None);
        }
        let [cw, ch] = cover.size.map(|v| v as i64);
        let at = |x: i64, y: i64| if (0..cw).contains(&x) && (0..ch).contains(&y) { f64::from(cover.px[(y * cw + x) as usize]) } else { 0.0 };
        let mut cov = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (lo[0] + x as f64 - e, lo[1] + y as f64 - f);
                let (u, v) = ((d * px - b * py) / det, (a * py - c * px) / det);
                let (i, j) = (u.floor(), v.floor());
                let (fx, fy, i, j) = (u - i, v - j, i as i64, j as i64);
                let top = at(i, j) * (1.0 - fx) + at(i + 1, j) * fx;
                let low = at(i, j + 1) * (1.0 - fx) + at(i + 1, j + 1) * fx;
                cov.push(((top * (1.0 - fy) + low * fy) / 255.0) as f32);
            }
        }
        let ring = if width <= 0.0 { cov } else {
            match s.bare {
                None => tiles::grow(&cov, w, width),
                Some(bare) => {
                    let squared = |d: Vec<f32>| d.into_iter().map(|d| (d * d).round() as u32);
                    let ground: Vec<f32> = cov.iter().map(|v| f32::from(u8::from(*v < 0.5))).collect();
                    let core: Vec<f32> = squared(tiles::distance(&ground, w)).zip(&ground)
                        .map(|(d, g)| f32::from(u8::from(*g == 0.0 && d >= bare.core))).collect();
                    let open: Vec<f32> = squared(tiles::distance(&core, w)).zip(&ground)
                        .map(|(d, g)| f32::from(u8::from(*g == 0.0 && d <= bare.near))).collect();
                    tiles::grow(&open, w, width).iter().zip(&cov).map(|(a, b)| a.max(*b)).collect()
                }
            }
        };
        let (mut sum, mut sx, mut sy, mut first, mut last) = (0.0, 0.0, 0.0, None, 0);
        for (y, row) in ring.chunks_exact(w).enumerate() {
            let (mut s, mut any) = (0.0, false);
            for (x, v) in row.iter().enumerate() {
                let v = f64::from(*v);
                s += v;
                sx += v * x as f64;
                any |= v > 1.0 / 512.0;
            }
            sum += s;
            sy += s * y as f64;
            if any {
                first.get_or_insert(y);
                last = y + 1;
            }
        }
        Ok(first.filter(|_| sum >= 1e-6).map(|top| Spot { mid: [lo[0] + sx / sum, lo[1] + sy / sum], tall: (last - top) as f64 }))
    }

    /// The copies a train drops from the trail's first frame up to before `frame`: which it is along the way, and its frame.
    fn drops(&self, from: i64, frame: i64, spacing: f64) -> Result<Vec<(i64, i64)>> {
        let (mut out, mut gone, mut last) = (Vec::new(), 0.0f64, None::<[f64; 2]>);
        for g in from..frame {
            let Some(s) = self.spot(g)? else {
                last = None;
                continue;
            };
            if let Some(l) = last {
                let after = gone + (s.mid[0] - l[0]).hypot(s.mid[1] - l[1]) / (spacing * s.tall);
                if after.floor() > gone.floor() {
                    out.push((after.floor() as i64, g));
                }
                gone = after;
            }
            last = Some(s.mid);
        }
        Ok(out)
    }

    /// The map that scales the sticker of `g` about its middle and moves it.
    fn scaled(&self, g: i64, k: f64, [dx, dy]: [f64; 2]) -> Result<Option<Affine>> {
        if k == 1.0 && dx == 0.0 && dy == 0.0 {
            return Ok(None);
        }
        Ok(self.spot(g)?.map(|s| [[k, 0.0, s.mid[0] * (1.0 - k) + dx], [0.0, k, s.mid[1] * (1.0 - k) + dy]]))
    }
}

impl Spiral {
    /// Copy `j` of `count` at clip second `t`: how far from the middle it is (heights), at what angle, its scale, its opacity.
    fn place(&self, j: i64, count: i64, t: f64, [t0, t1]: [f64; 2]) -> [f64; 4] {
        const POP: f64 = 0.25;
        let mut s = (j - 1) as f64;
        let mut shown = self.near + (self.far - self.near) * (s / (count - 1).max(1) as f64);
        let born = t - (t0 + self.arrive * s);
        if born < 0.0 {
            return [0.0; 4];
        }
        let grow = tween::pop((born / POP).min(1.0), *BACK);
        shown *= (born / (0.5 * POP)).min(1.0);
        let mut g = 0.0;
        if self.gather > 0.0 && t > t1 - self.gather {
            let u = ((t - (t1 - self.gather)) / self.gather).min(1.0);
            g = u * u;
            s *= 1.0 - g;
        }
        let r = self.out * tween::pow(self.widen, s) * (1.0 - g);
        let r = r * (1.0 + self.breathe * (std::f64::consts::TAU * ((t - self.at) / self.beat + 0.25 - 0.1 * s)).sin());
        let a = self.phase + self.spin * (t - t0) + s * self.turn;
        [r, a, tween::pow(self.scale, s + 1.0) * grow * (1.0 - 0.5 * g), shown * (1.0 - g)]
    }
}

/// The ops of a trail that follows the sheet it names, at strength `s`.
pub fn draw(trails: &Trails, cx: &FrameFx, fx: &Fx, frame: i64, s: f64, out: &mut Vec<Op>) -> Result<()> {
    let Some((sheet_fx, sheet)) = trails.sheet.as_deref().and_then(|n| named(cx, n)) else {
        anyhow::bail!("{}: sheet = {:?} is not on this output", fx.what(), trails.sheet);
    };
    let Film::Any(kept) = cx.film(fx) else { anyhow::bail!("{}: not prepared", fx.what()) };
    let Some(spots) = kept.downcast_ref::<Spots>() else { anyhow::bail!("{}: not prepared", fx.what()) };
    let on = Trail { cx, fx: sheet_fx, sheet, spots };
    let t = cx.t(frame);
    let inks = &trails.colors;
    let ink = |k: i64| inks[k.rem_euclid(inks.len() as i64) as usize];
    let mut copies = Vec::new();
    let mut add = |g: i64, colour, alpha: f64, m: Option<Affine>| -> Result<()> {
        if let Some(sticker) = sheet.sticker(cx, sheet_fx, g)? {
            copies.push(post::Copy { sticker, colour: f32s(colour), alpha: alpha as f32, warp: m.map(|m| warp(&m, cx.size)) });
        }
        Ok(())
    };
    if let Some(train) = &trails.train {
        const AGE: f64 = 0.8;
        let life = train.life * cx.fps;
        let mut live = on.drops(fx.f0, frame, train.spacing)?;
        live.retain(|(_, g)| ((frame - g) as f64) < life);
        for &(k, g) in &live[live.len().saturating_sub(trails.count as usize)..] {
            let u = (frame - g) as f64 / life;
            let m = on.scaled(g, 1.0 - trails.shrink * u, [0.0; 2])?;
            add(g, ink(k), trails.fade * tween::pow(1.0 - u, AGE) * s, m)?;
        }
    } else if let Some(spiral) = &trails.spiral {
        // before its sheet in the table, the sticker's middle is the one of a frame ago
        let before = sheet_fx.index > fx.index && sheet_fx.f0 < frame;
        if let Some(here) = on.spot(frame - i64::from(before))? {
            for j in (1..=trails.count).rev() {
                let g = frame - j * trails.delay;
                let Some(own) = on.spot(g)? else { continue };
                let [r, a, k, shown] = spiral.place(j, trails.count, t, [fx.from, fx.to]);
                if shown > 0.0 {
                    let (sin, cos) = a.to_radians().sin_cos();
                    let to = [here.mid[0] + r * here.tall * spiral.squash * cos, here.mid[1] - r * here.tall * sin];
                    add(g, ink(j - 1), shown * s, Some([[k, 0.0, to[0] - k * own.mid[0]], [0.0, k, to[1] - k * own.mid[1]]]))?;
                }
            }
        }
    } else {
        let unit = f64::from(cx.size[0].min(cx.size[1]));
        let still = trails.still * unit;
        let here = if still > 0.0 { on.spot(frame)? } else { None };
        let shift = trails.shift(cx, fx, t);
        for j in (1..=trails.count).rev() {
            let (g, n) = (frame - j * trails.delay, j as f64);
            // gone where the sticker has barely moved since
            let left = match here {
                None => 1.0,
                Some(h) => on.spot(g)?.map_or(0.0, |was| ((was.mid[0] - h.mid[0]).hypot(was.mid[1] - h.mid[1]) / still - 1.0).clamp(0.0, 1.0)),
            };
            let alpha = tween::pow(trails.fade, n) * s * left;
            if alpha > 0.0 {
                let m = on.scaled(g, tween::pow(1.0 - trails.shrink, n), trails.step.map(|v| v * unit * n))?;
                add(g, ramp(inks, trails.spread * (n - 1.0) - shift), alpha, m)?;
            }
        }
    }
    let over = if sheet_fx.index < fx.index { sheet.sticker(cx, sheet_fx, frame)? } else { None };
    if !copies.is_empty() {
        let blend = BLENDS.iter().position(|b| *b == trails.blend).unwrap_or(0) as u32;
        out.push(Op::Echoes(post::Echoes { copies, blend, tint: trails.tint as f32, over }));
    }
    Ok(())
}
