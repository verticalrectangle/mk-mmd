//! zap: the live sticker of a sheet torn in slices, gone, and somewhere else on the time, streaks behind it and a ghost
//! left where it was, which breaks up in blocks and is dragged along by what moves under it (zap.ZapFx._lay_live).
//! Drawn as its sheet lays its sticker (fx/sheet.rs). A ghost goes from frame to frame: the frames since the one before its
//! zap are drawn first, in order.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::Mutex;

use anyhow::{Result, bail};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::figure::{Shadow, plane_bytes};
use super::plan::{Plan, values};
use super::plane::{self, Area};
use super::recipe::{Name, Past, Step};
use super::{Ctx, farneback, kit};

const TONE: f64 = 0.35;
const INK: f64 = 0.9;
/// The size the motion under a ghost is read at.
const SCALE: f64 = 0.25;
const MARGIN: f64 = 0.12;
/// A slice slides by a share of the sticker's height, of this share of the frame's at most.
const CAP: f64 = 0.35;
/// The farthest a ghost's block is dragged in a frame, a share of the height.
const DRAG: f64 = 0.06;
const MOVING: [f64; 2] = [0.35, 1.0];
const RESTING: f64 = 0.08;
const NOISE: f64 = 0.25;

/// The zaps on a frame that name this sheet.
#[derive(Debug, Clone, Deserialize)]
pub struct Zaps {
    /// The sheet that is drawn (its entry's index).
    pub sheet: usize,
    pub frame: i64,
    pub fps: f64,
    pub entries: Vec<Entry>,
}

/// A `zap` entry (its normalised keys) at strength `s`; `laid` its sheets with the frames each lays the figure on.
#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    #[serde(default)]
    pub index: u64,
    pub seed: u64,
    #[serde(default)]
    pub s: f64,
    #[serde(default)]
    pub laid: Vec<(usize, i64, i64)>,
    pub zaps: Vec<Jump>,
    pub land: f64,
    pub tear: Tear,
    pub ghost: Ghost,
    pub streak: Streak,
    pub burst: Burst,
}

/// One jump, in frames: torn over `lead` before each of `tries`, snapped shut over `snap` after; its ghost
/// there for `ghost` frames, or till it bursts on `touch_frame` from where it is touched.
#[derive(Debug, Clone, Deserialize)]
pub struct Jump {
    pub frame: i64,
    pub fail: bool,
    pub lead: i64,
    pub snap: i64,
    pub tries: Vec<i64>,
    pub ghost: i64,
    pub last: i64,
    #[serde(default)]
    pub touch_frame: Option<i64>,
    #[serde(default)]
    pub touch: Option<Touch>,
}

/// Where a ghost is touched, in shares of the frame (None: its own middle).
#[derive(Debug, Clone, Deserialize)]
pub struct Touch {
    #[serde(default)]
    pub at: Option<[f64; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tear {
    pub count: usize,
    pub shift: f64,
    pub share: f64,
    pub split: f64,
    pub inks: [[f32; 3]; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Ghost {
    pub ink: [f32; 3],
    pub tint: f64,
    pub alpha: f64,
    pub tear: f64,
    pub block: f64,
    pub drop: f64,
    pub jitter: f64,
    pub scatter: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Streak {
    pub frames: i64,
    pub rows: f64,
    pub width: f64,
    pub tint: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Burst {
    pub speed: f64,
    pub life: f64,
    pub ripple: f64,
}

/// Where a sticker is: its box and the middle of its coverage.
#[derive(Debug, Clone, Copy)]
struct Place {
    area: [i32; 4],
    mid: [f64; 2],
    sum: f64,
}

/// What is known of the stickers caught before their zaps (None: it was not there), by the plane that holds each.
static CAUGHT: Mutex<Option<HashMap<String, Option<Place>>>> = Mutex::new(None);

type Cut = [f64; 3];

fn rint(v: f64) -> i32 {
    v.round_ties_even() as i32
}

impl Jump {
    fn age(&self, frame: i64) -> Option<i64> {
        let a = frame - self.frame;
        (!self.fail && (0..self.ghost).contains(&a) && frame <= self.last).then_some(a)
    }

    /// How torn it is on `frame`: on which side of the jump, and how much.
    fn torn(&self, frame: i64, land: f64) -> Vec<(bool, f64)> {
        self.tries.iter().filter_map(|f| {
            let k = frame - f;
            if (-self.lead..0).contains(&k) {
                let u = (k + self.lead + 1) as f64 / self.lead as f64;
                Some((false, u * u))
            } else if (0..self.snap).contains(&k) {
                Some((true, land * ((self.snap - k) as f64 / self.snap as f64).powi(2)))
            } else {
                None
            }
        }).collect()
    }
}

impl Entry {
    fn rng(&self, more: &[u64]) -> Rng {
        Rng::new(&[&[self.seed, self.index], more].concat()[..])
    }

    fn drawer(&self, frame: i64) -> Option<usize> {
        self.laid.iter().rev().find(|l| (l.1..l.2).contains(&frame)).map(|l| l.0)
    }

    /// Whether `sheet` lays the figure before jump `z`, and after it.
    fn sides(&self, z: &Jump, sheet: usize) -> (bool, bool) {
        (self.drawer(z.frame - 1) == Some(sheet), self.drawer(z.frame) == Some(sheet))
    }

    /// Its slices from top to bottom (shares of the height) and how far each slides, shaking with the frame.
    fn slices(&self, j: u64, frame: Option<i64>) -> Vec<Cut> {
        let t = &self.tear;
        let mut rng = self.rng(&[j, 7]);
        let mut at = rng.uniforms(0.0, 1.0, t.count - 1);
        at.sort_by(f64::total_cmp);
        at.insert(0, 0.0);
        at.push(1.0);
        let mut sign = if rng.random() < 0.5 { 1.0 } else { -1.0 };
        let mut out: Vec<Cut> = at.windows(2).map(|w| {
            if rng.random() < 0.7 {
                sign = -sign;
            }
            let far = if rng.random() < t.share { rng.uniform(MOVING[0], MOVING[1]) } else { RESTING * rng.uniform(-1.0, 1.0) };
            [w[0], w[1], sign * far * t.shift]
        }).collect();
        if let Some(f) = frame {
            let shake = self.rng(&[j, f as u64, 11]).uniforms(-1.0, 1.0, t.count);
            out.iter_mut().zip(shake).for_each(|(c, w)| c[2] += NOISE * w * c[2].abs().max(RESTING * t.shift));
        }
        out
    }

    fn state(&self, j: usize, what: &str, cx: &Ctx) -> String {
        format!("zap.{}.{j}.{what} {}x{}", self.index, cx.w, cx.h)
    }
}

/// How far each cut slides (px) of a sticker in the box `b`, and the height it is measured by.
fn slides(cuts: &[Cut], amount: f64, b: [i32; 4], h: u32) -> (Vec<i32>, f64) {
    let unit = ((b[3] - b[1]) as f64).min(CAP * h as f64);
    (cuts.iter().map(|c| rint(amount * c[2] * unit)).collect(), unit)
}

/// The plane `from` (a sticker: its colours times its coverage, its coverage) cut in rows that slide apart, as `torn`; `inks`
/// colour the rows by the way they went.
fn tear(p: &mut Plan, from: &'static str, b: [i32; 4], h: u32, cuts: &[Cut], moves: &[i32], inks: Option<(f64, &[[f32; 3]; 2])>) {
    let mut rows = vec![[0f32; 4]; 2 * h as usize];
    let hh = (b[3] - b[1]) as f64;
    let most = cuts.iter().map(|c| c[2].abs()).fold(0.0, f64::max);
    for (c, m) in cuts.iter().zip(moves) {
        for y in rint(c[0] * hh)..rint(c[1] * hh) {
            let y = 2 * (y + b[1]) as usize;
            rows[y] = [*m as f32, 1.0, 0.0, 0.0];
            if let Some((amount, inks)) = inks.filter(|_| c[2].abs() > 1e-9) {
                rows[y][2] = (TONE * amount * (c[2].abs() / most).min(1.0)) as f32;
                let ink = inks[(c[2] >= 0.0) as usize];
                rows[y + 1] = [ink[0], ink[1], ink[2], 0.0];
            }
        }
    }
    p.steps.push(Step::Put { to: "rows".into(), size: [2, h], data: rows });
    p.formula("torn", None, &[from, "rows"], values([("x0", b[0] as f64), ("x1", b[2] as f64)]), format!(
        "let r = rows(vec2<i32>(0, p.y));
         let x = p.x - i32(r.x);
         if (r.y < 0.5 || x < i32(x0) || x >= i32(x1)) {{ return vec4<f32>(0.0); }}
         let c = {from}(vec2<i32>(x, p.y));
         return vec4<f32>(c.xyz + (rows(vec2<i32>(1, p.y)).xyz * c.w - c.xyz) * r.z, c.w);"));
}

/// Pieces of the plane `from` copied to other places of `on`, one over another: `to` the box covered, `by` how far it was
/// moved, `k` its opacity.
struct Piece {
    to: [i32; 4],
    by: [i32; 2],
    k: f32,
}

fn pieces(p: &mut Plan, on: &'static str, from: &'static str, list: &[Piece], [w, h]: [u32; 2]) {
    const CELL: i32 = 32;
    let (gw, gh) = ((w as i32 + CELL - 1) / CELL, (h as i32 + CELL - 1) / CELL);
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); (gw * gh) as usize];
    for (i, q) in list.iter().enumerate() {
        for y in q.to[1] / CELL..=(q.to[3] - 1) / CELL {
            for x in q.to[0] / CELL..=(q.to[2] - 1) / CELL {
                cells[(y * gw + x) as usize].push(i);
            }
        }
    }
    let (mut heads, mut items) = (Vec::with_capacity(cells.len()), Vec::new());
    for c in &cells {
        heads.push([items.len() as f32, c.len() as f32, 0.0, 0.0]);
        for i in c {
            let q = &list[*i];
            items.push(q.to.map(|v| v as f32));
            items.push([q.by[0] as f32, q.by[1] as f32, q.k, 0.0]);
        }
    }
    if items.is_empty() {
        return;
    }
    p.steps.push(Step::Put { to: "cells".into(), size: [gw as u32, gh as u32], data: heads });
    p.steps.push(Step::Put { to: "items".into(), size: [items.len() as u32, 1], data: items });
    p.formula(on, None, &[from, "cells", "items"], Vec::new(), format!(
        "let head = cells(p / {CELL});
         var c = old.xyz;
         for (var i = 0; i < i32(head.y); i += 1) {{
             let k = i32(head.x) + 2 * i;
             let to = vec4<i32>(items(vec2<i32>(k, 0)));
             if (p.x < to.x || p.y < to.y || p.x >= to.z || p.y >= to.w) {{ continue; }}
             let q = items(vec2<i32>(k + 1, 0));
             let s = {from}_or(p - vec2<i32>(q.xy)) * q.z;
             c = s.xyz + c * (1.0 - s.w);
         }}
         return vec4<f32>(c, old.w);"));
}

/// Where the sticker in plane `from` is: read back, a row at a time.
fn place(cx: &mut Ctx, from: &wgpu::Buffer) -> Result<Option<Place>> {
    let (w, h) = (cx.w, cx.h);
    let rows = cx.scratch("zap.rows", plane_bytes(1, h));
    let mut p = Plan::default();
    p.give("sticker", from.clone(), [w, h]);
    p.give("found", rows.clone(), [1, h]);
    p.formula("found", None, &["sticker"], Vec::new(),
              "var a = 1e6;
               var b = -1.0;
               var s = 0.0;
               var m = 0.0;
               for (var x = 0; x < sticker_size().x; x += 1) {
                   let c = sticker(vec2<i32>(x, p.y)).w;
                   if (c > 1.0 / 512.0) { a = min(a, f32(x)); b = f32(x); s += c; m += c * f32(x); }
               }
               return vec4<f32>(a, b, s, m);");
    p.run_aside(cx, &[], &[])?;
    let got = cx.read_back(&rows, plane_bytes(1, h))?;
    let got: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&got);
    let mut at = Place { area: [i32::MAX, i32::MAX, 0, 0], mid: [0.0; 2], sum: 0.0 };
    for (y, r) in got.iter().enumerate().filter(|(_, r)| r[1] >= 0.0) {
        let a = &mut at.area;
        *a = [a[0].min(r[0] as i32), a[1].min(y as i32), a[2].max(r[1] as i32 + 1), y as i32 + 1];
        at.sum += r[2] as f64;
        at.mid = [at.mid[0] + r[3] as f64, at.mid[1] + r[2] as f64 * y as f64];
    }
    at.mid = at.mid.map(|v| v / at.sum.max(1e-9));
    Ok((at.area[2] > 0).then_some(at))
}

impl Zaps {
    /// Whether anything of them shows, or is to be remembered, on this frame.
    pub fn on(&self) -> bool {
        self.entries.iter().any(|e| {
            let mine = e.drawer(self.frame) == Some(self.sheet);
            e.zaps.iter().any(|z| {
                let k = self.frame - z.frame;
                let (before, after) = e.sides(z, self.sheet);
                mine && z.age(self.frame).is_some() || !z.fail && k == -1 && before || !z.fail && after && (0..e.streak.frames).contains(&k)
                    || z.torn(self.frame, e.land).iter().any(|t| if t.0 { after } else { before })
            })
        })
    }

    /// The sticker (its face and its coverage with its rim, a plane) laid on `pic` with its zaps.
    pub fn lay(&self, cx: &mut Ctx, sticker: &wgpu::Buffer, shadow: Option<&Shadow>, pic: &wgpu::Buffer) -> Result<()> {
        let size = [cx.w, cx.h];
        let h = cx.h;
        let mut here = None;                                    // where the sticker is, read back once when it is asked
        let mut tears: Option<(f64, &Entry, u64)> = None;
        for e in &self.entries {
            let s = e.s.clamp(0.0, 1.0);
            if e.drawer(self.frame) == Some(self.sheet) {
                self.ghosts(cx, e, s, pic)?;
            }
            for (j, z) in e.zaps.iter().enumerate() {
                let key = e.state(j, "caught", cx);
                let (before, after) = e.sides(z, self.sheet);
                if !z.fail && self.frame == z.frame - 1 && before {
                    let (kept, _) = cx.held(&key, plane_bytes(cx.w, cx.h));
                    super::figure::copy(cx, sticker, &kept, cx.w, cx.h);
                    cx.hold(&key, self.frame);
                    let at = *here.get_or_insert(place(cx, sticker)?);
                    CAUGHT.lock().unwrap().get_or_insert_default().insert(key.clone(), at);
                }
                let k = self.frame - z.frame;
                if !z.fail && after && (0..e.streak.frames).contains(&k) && s > 0.0
                    && let (Some(from), Some(at)) = (self.caught(cx, e, j)?.1, *here.get_or_insert(place(cx, sticker)?)) {
                        self.streak(cx, e, j, k, s, sticker, at, from, pic)?;
                    }
                for (landed, amount) in z.torn(self.frame, e.land) {
                    if !(if landed { after } else { before }) {
                        continue;
                    }
                    let amount = if z.fail {
                        // (a try shakes every other frame)
                        let held = self.frame - (self.frame - z.tries[0]).rem_euclid(2);
                        z.torn(held, e.land).iter().map(|t| t.1).fold(0.0, f64::max)
                    } else {
                        amount
                    };
                    if tears.as_ref().is_none_or(|t| amount * s > t.0) {
                        tears = Some((amount * s, e, j as u64));
                    }
                }
            }
        }
        let mut p = Plan::default();
        p.give("sticker", sticker.clone(), size);
        let mut split = 0;
        let mut inks = [[0f32; 3]; 2];
        let torn = match tears.filter(|t| t.0 > 0.0) {
            Some((amount, e, j)) => match *here.get_or_insert(place(cx, sticker)?) {
                Some(at) => {
                    let cuts = e.slices(j, Some(self.frame));
                    let (moves, unit) = slides(&cuts, amount, at.area, h);
                    tear(&mut p, "sticker", at.area, h, &cuts, &moves, Some((amount, &e.tear.inks)));
                    split = rint(amount * e.tear.split * unit);
                    inks = e.tear.inks;
                    true
                }
                None => false,
            },
            None => false,
        };
        let laid = cx.scratch("zap.laid", plane_bytes(cx.w, cx.h));
        p.give("laid", laid.clone(), size);
        p.formula("laid", None, &[if torn { "torn" } else { "sticker" }], Vec::new(), if torn { "return torn(p);" } else { "return sticker(p);" });
        p.run_aside(cx, &[], &[])?;
        if let Some(s) = shadow {
            let at = Area::whole(cx.w, cx.h);
            let [cov, t1, t2] = [0, 1, 2].map(|i| cx.scratch_at("zap.cov", i, at.bytes()));
            coverage(cx, &laid, &cov);
            plane::cast(cx, pic, &cov, &t1, &t2, &at, s, 1.0);
        }
        let mut p = Plan::default();
        p.give("laid", laid, size);
        p.give("pic", pic.clone(), size);
        let [a, b] = inks.map(|c| c.map(f64::from));
        let v = values([("split", split as f64), ("r0", a[0]), ("g0", a[1]), ("b0", a[2]), ("r1", b[0]), ("g1", b[1]), ("b1", b[2]), ("ink", INK)]);
        p.formula("pic", None, &["laid"], v,
                  "var c = old.xyz;
                   if (split > 0.0) {
                       let d = vec2<i32>(i32(split), 0);
                       c = mix(c, vec3<f32>(r0, g0, b0), laid(p + d).w * ink);
                       c = mix(c, vec3<f32>(r1, g1, b1), laid(p - d).w * ink);
                   }
                   let l = laid(p);
                   return vec4<f32>(l.xyz + c * (1.0 - l.w), old.w);");
        p.run_aside(cx, &[], &[])
    }

    /// The sticker as it was the frame before zap `j`.
    fn caught(&self, cx: &Ctx, e: &Entry, j: usize) -> Result<(wgpu::Buffer, Option<Place>)> {
        let key = e.state(j, "caught", cx);
        let (b, at) = cx.held(&key, plane_bytes(cx.w, cx.h));
        let was = e.zaps[j].frame - 1;
        if at != Some(was) {
            bail!("zap {}: frame {} is asked for before frame {was}, where the figure is caught, was drawn (it holds {at:?})", e.index, self.frame);
        }
        Ok((b, CAUGHT.lock().unwrap().as_ref().and_then(|c| c.get(&key).copied()).flatten()))
    }

    /// The ghosts of `e` on this frame, each dragged on from the last.
    fn ghosts(&self, cx: &mut Ctx, e: &Entry, s: f64, pic: &wgpu::Buffer) -> Result<()> {
        let live: Vec<(usize, &Jump, i64)> = e.zaps.iter().enumerate().filter_map(|(j, z)| z.age(self.frame).map(|a| (j, z, a))).collect();
        if live.is_empty() {
            return Ok(());
        }
        let size = [cx.w, cx.h];
        let px = cx.w.min(cx.h) as f64 / 1080.0;
        let small = size.map(|v| ((v as f64 * SCALE).round_ties_even() as u32).max(8));
        let now = cx.scratch("zap.now", plane_bytes(small[0], small[1]));
        super::figure::resize_area(cx, pic, (cx.w, cx.h), &now, (small[0], small[1]));
        let ground = e.state(0, "ground", cx);
        let (before, was) = cx.held(&ground, plane_bytes(small[0], small[1]));
        let flow = cx.scratch("zap.flow", plane_bytes(small[0], small[1]));
        let mut moved = false;
        for (j, z, age) in live {
            let (caught, at) = self.caught(cx, e, j)?;
            let Some(at) = at else { continue };
            let key = e.state(j, "layer", cx);
            let (layer, held) = cx.held(&key, plane_bytes(cx.w, cx.h));
            let cuts = e.slices(j as u64, None);
            let (moves, _) = slides(&cuts, e.ghost.tear, at.area, cx.h);
            let reach = moves.iter().map(|m| m.abs()).max().unwrap_or(0) + rint(MARGIN * cx.h as f64);
            let margin = rint(MARGIN * cx.h as f64);
            let b = [(at.area[0] - reach).max(0), (at.area[1] - margin).max(0), (at.area[2] + reach).min(cx.w as i32), (at.area[3] + margin).min(cx.h as i32)];
            let mut p = Plan::default();
            p.give("layer", layer, size);
            if held == Some(self.frame) {
                // drawn already
            } else if age == 0 {
                p.give("caught", caught, size);
                tear(&mut p, "caught", at.area, cx.h, &cuts, &moves, None);
                let c = e.ghost.ink.map(f64::from);
                p.formula("layer", None, &["torn"], values([("r", c[0]), ("g", c[1]), ("b", c[2]), ("tint", e.ghost.tint)]),
                          "let c = torn(p);
                           return vec4<f32>(c.xyz + (vec3<f32>(r, g, b) * c.w - c.xyz) * tint, c.w);");
            } else {
                if held != Some(self.frame - 1) || !matches!(was, Some(f) if f == self.frame - 1 || f == self.frame) {
                    bail!("zap {}: the ghost of frame {} on frame {}: the frames between were not drawn in order (it holds {held:?})", e.index,
                          z.frame, self.frame);
                }
                if !moved {
                    farneback::flow(cx, &before, &now, (small[0], small[1]), &flow);
                    moved = true;
                }
                // each block of it goes with the mean motion under it
                let n = rint(e.ghost.block * px * SCALE).max(1);
                let grid = small.map(|v| v.div_ceil(n as u32));
                p.give("flow", flow.clone(), small);
                p.plane("drift", grid, &["flow"], values([("n", n as f64), ("scale", SCALE), ("most", DRAG * small[1] as f64 / SCALE)]),
                        "var s = vec2<f32>(0.0);
                         let k = i32(n);
                         for (var y = 0; y < k; y += 1) {
                             for (var x = 0; x < k; x += 1) { s += flow(p * k + vec2<i32>(x, y)).xy; }
                         }
                         return vec4<f32>(clamp(s / (n * n) / scale, vec2<f32>(-most), vec2<f32>(most)), 0.0, 0.0);");
                p.steps.push(Step::Copy { from: "layer".into(), to: "last".into() });
                let v = values([("full", n as f64 / SCALE), ("x0", b[0] as f64), ("y0", b[1] as f64), ("x1", b[2] as f64), ("y1", b[3] as f64)]);
                p.formula("layer", Some(b), &["last", "drift"], v,
                          "let q = vec2<f32>(p) - drift(vec2<i32>(vec2<f32>(p) / full)).xy;
                           let lo = vec2<f32>(x0, y0);
                           let hi = vec2<f32>(x1, y1);
                           let f = floor(q);
                           let t = q - f;
                           var s = vec4<f32>(0.0);
                           for (var k = 0; k < 4; k += 1) {
                               let o = vec2<f32>(f32(k & 1), f32(k >> 1u));
                               let a = f + o;
                               if (all(a >= lo) && all(a < hi)) {
                                   let w = mix(1.0 - t, t, o);
                                   s += last(vec2<i32>(a)) * (w.x * w.y);
                               }
                           }
                           return s;");
            }
            if s > 0.0 {
                p.give("pic", pic.clone(), size);
                pieces(&mut p, "pic", "layer", &self.blocks(e, j, z, age, s, at, b, size), size);
            }
            p.run_aside(cx, &[], &[])?;
            cx.hold(&key, self.frame);
        }
        super::figure::copy(cx, &now, &before, small[0], small[1]);
        cx.hold(&ground, self.frame);
        Ok(())
    }

    /// The blocks of a ghost `age` frames old in the box `b`: those still alive, each drifted, hopped or blown from its place.
    #[allow(clippy::too_many_arguments)]
    fn blocks(&self, e: &Entry, j: usize, z: &Jump, age: i64, s: f64, at: Place, b: [i32; 4], [w, h]: [u32; 2]) -> Vec<Piece> {
        let (j, g) = (j as u64, &e.ghost);
        let (wf, hf) = (w as f64, h as f64);
        let px = w.min(h) as f64 / 1080.0;
        let block = g.block * px;
        let (gh, gw) = ((hf / block).ceil() as usize + 1, (wf / block).ceil() as usize + 1);
        let n = gh * gw;
        let mut rng = e.rng(&[j, 13]);
        let (r, early) = (rng.randoms(n), rng.randoms(n));
        let mut rng = e.rng(&[j, 31]);
        let (way, far) = (rng.uniforms(0.0, TAU, n), rng.randoms(n));
        let big = ((at.area[3] - at.area[1]) as f64 / (CAP * hf)).max(1.0);
        let u = (age as f64 / z.ghost.max(1) as f64 * big.sqrt()).min(1.0);
        let mut rng = e.rng(&[j, self.frame as u64, 19]);
        let (hop, hopped) = (rng.randoms(n), rng.uniforms(-1.0, 1.0, n));
        let alpha = g.alpha * (1.0 - age as f64 / z.ghost.max(1) as f64).max(0.0).powf(1.5) * s / big.powf(0.75);
        let burst = z.touch_frame.filter(|f| self.frame >= *f).map(|f| {
            let c = z.touch.as_ref().and_then(|t| t.at).map_or(at.mid, |a| [a[0] * wf - 0.5, a[1] * hf - 0.5]);
            ((self.frame - f) as f64 / self.fps, c, e.rng(&[j, 23]).uniforms(-0.45, 0.45, n), e.rng(&[j, 29]).uniforms(0.6, 1.4, n))
        });
        let edge = |i: usize| rint(i as f64 * block);
        let (from_y, from_x) = ((b[1] as f64 / block) as usize, (b[0] as f64 / block) as usize);
        let (to_y, to_x) = ((b[3] as f64 / block).ceil() as usize, (b[2] as f64 / block).ceil() as usize);
        let mut out = Vec::new();
        for by in from_y..to_y {
            for bx in from_x..to_x {
                let i = by * gw + bx;
                let dies = if early[i] < g.drop { 0.04 + 0.96 * r[i].powf(0.7) } else { 1.0 };
                if dies <= u {
                    continue;
                }
                let reach = g.scatter * far[i].sqrt() * (age as f64 / self.fps) * hf;
                let (mut dx, mut dy) = ((reach * way[i].cos()).round_ties_even(), (reach * way[i].sin()).round_ties_even());
                if hop[i] < 0.06 + 0.3 * u {
                    dx += (hopped[i] * g.jitter * px).round_ties_even();
                }
                let mut k = alpha;
                if let Some((since, c, spin, speed)) = &burst {
                    let (x, y) = ((bx as f64 + 0.5) * block - c[0], (by as f64 + 0.5) * block - c[1]);
                    let tau = since - x.hypot(y) / hf / e.burst.ripple;
                    let v = (tau / e.burst.life).clamp(0.0, 1.0);
                    if tau > 0.0 {
                        let fly = e.burst.speed * e.burst.life * (1.0 - (1.0 - v) * (1.0 - v));
                        let a = y.atan2(x) + spin[i];
                        dx += (a.cos() * fly * speed[i] * hf).round_ties_even();
                        dy += (a.sin() * fly * speed[i] * hf).round_ties_even();
                        k *= if tau >= e.burst.life { 0.0 } else { (1.0 - v) * (1.0 - v) };
                    }
                }
                let by_ = [dx as i32, dy as i32];
                let to = [(edge(bx).max(b[0]) + by_[0]).max(0), (edge(by).max(b[1]) + by_[1]).max(0),
                          (edge(bx + 1).min(b[2]) + by_[0]).min(w as i32), (edge(by + 1).min(b[3]) + by_[1]).min(h as i32)];
                if k > 0.0 && to[2] > to[0] && to[3] > to[1] {
                    out.push(Piece { to, by: by_, k: k as f32 });
                }
            }
        }
        out
    }

    /// Streaks along the way it came from `from`, in rows of its own colours, `k` frames after zap `j`.
    #[allow(clippy::too_many_arguments)]
    fn streak(&self, cx: &mut Ctx, e: &Entry, j: usize, k: i64, s: f64, sticker: &wgpu::Buffer, at: Place, from: Place, pic: &wgpu::Buffer)
              -> Result<()> {
        let u = k as f64 / e.streak.frames as f64;
        let (reach, alpha) = (if k > 0 { 1.0 - u.powf(0.75) } else { 1.0 }, (1.0 - u).powf(0.6) * s);
        let c = at.mid;
        let d = [c[0] - from.mid[0], c[1] - from.mid[1]];
        let long = d[0].hypot(d[1]);
        if at.sum < 1.0 || alpha <= 0.0 || reach <= 0.0 || long < 4.0 {
            return Ok(());
        }
        let (ux, uy) = (d[0] / long, d[1] / long);
        let b = at.area;
        let r = (((b[2] - b[0]) as f64).hypot((b[3] - b[1]) as f64) / 2.0).ceil() + 2.0;
        let bar = [(long.ceil() + 2.0 * r) as u32, (2.0 * r) as u32];
        // the way it came laid level: the figure's middle at (long + r, r)
        let m = [ux, uy, long + r - (ux * c[0] + uy * c[1]), -uy, ux, r - (-uy * c[0] + ux * c[1])];
        let back = [ux, -uy, c[0] - (ux * (long + r) - uy * r), uy, ux, c[1] - (uy * (long + r) + ux * r)];
        let mut rng = e.rng(&[j as u64, self.frame as u64, 17]);
        let width = e.streak.width * cx.w.min(cx.h) as f64 / 1080.0;
        let (mut rows, mut flip) = (Vec::with_capacity(2 * bar[1] as usize), 0);
        while rows.len() < 2 * bar[1] as usize {
            let run = rint(width * rng.uniform(0.5, 1.5)).max(1);
            let (keep, share, late) = (rng.random() < e.streak.rows, rng.uniform(0.55, 1.0), rng.uniform(-0.08, 0.08));
            let ink = e.tear.inks[flip % 2];
            (0..run).for_each(|_| rows.extend([[keep as u8 as f32, share as f32, late as f32, 0.0], [ink[0], ink[1], ink[2], 0.0]]));
            flip += keep as usize;
        }
        rows.truncate(2 * bar[1] as usize);
        let size = [cx.w, cx.h];
        let mut p = Plan::default();
        p.give("sticker", sticker.clone(), size);
        p.give("pic", pic.clone(), size);
        let warp = |from: Name, to: Name, size, m| Step::Warp { from, to, size: Some(size), m, past: Past::Nothing };
        p.steps.push(warp("sticker".into(), "level".into(), bar, m));
        p.steps.push(Step::Put { to: "rows".into(), size: [2, bar[1]], data: rows });
        // each row's edge (its column, -1 for none) and the colour just inside it
        p.plane("rim", [1, bar[1]], &["level", "rows"], values([("tint", e.streak.tint)]),
                "let n = level_size().x;
                 var e = -1;
                 if (rows(vec2<i32>(0, p.y)).x > 0.5) {
                     for (var x = 0; x < n; x += 1) { if (level(vec2<i32>(x, p.y)).w > 0.5) { e = x; break; } }
                 }
                 if (e < 0) { return vec4<f32>(-1.0); }
                 let c = level(vec2<i32>(min(e + 3, n - 1), p.y));
                 if (c.w < 0.5) { return vec4<f32>(-1.0); }
                 let own = mix(c.xyz / c.w, rows(vec2<i32>(1, p.y)).xyz, tint);
                 return vec4<f32>(own + (1.0 - own) * 0.25, f32(e));");
        let far = 0.5 * (from.area[3] - from.area[1]) as f64;
        p.plane("tails", bar, &["rim", "rows"], values([("middle", long + r), ("reach", reach), ("way", long + far), ("alpha", alpha)]),
                "let c = rim(vec2<i32>(0, p.y));
                 let r = rows(vec2<i32>(0, p.y));
                 let tail = middle - (reach + r.z) * way;
                 let x = f32(p.x);
                 if (c.w < 0.0 || tail >= c.w || x >= c.w || x <= tail) { return vec4<f32>(0.0); }
                 let a = pow(clamp((x - tail) / max(c.w - tail, 1.0), 0.0, 1.0), 0.3) * alpha * r.y;
                 return vec4<f32>(c.xyz * a, a);");
        p.steps.push(warp("tails".into(), "swept".into(), size, back));
        p.formula("pic", None, &["swept"], Vec::new(),
                  "let c = swept(p);
                   return vec4<f32>(c.xyz + old.xyz * (1.0 - clamp(c.w, 0.0, 1.0)), old.w);");
        p.run_aside(cx, &[], &[])
    }
}

const PARTS: &str = "@group(0) @binding(0) var<uniform> P: vec4<u32>;
    @group(0) @binding(1) var<storage, read_write> cov: array<f32>;
    @group(0) @binding(2) var<storage, read_write> pic: array<vec4<f32>>;
    @group(0) @binding(3) var<uniform> B: vec4<u32>;
    @compute @workgroup_size(16, 16)
    fn coverage(@builtin(global_invocation_id) id: vec3<u32>) {
        let i = id.y * P.x + id.x;
        if (id.x < P.x && id.y < P.y) { cov[i] = pic[i].w; }
    }
    @compute @workgroup_size(16, 16)
    fn cover_in(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x < B.z && id.y < B.w) { pic[(id.y + B.y) * P.x + id.x + B.x].w = cov[id.y * B.z + id.x]; }
    }";

/// The fourth of the plane `pic` as single floats.
fn coverage(cx: &mut Ctx, pic: &wgpu::Buffer, out: &wgpu::Buffer) {
    let size = [cx.w, cx.h, 0, 0];
    kit::pass(cx, ("zap_parts", PARTS), "coverage", &size, &[(1, out), (2, pic)], (cx.w, cx.h));
}

/// The coverage `cov` over the box `at` put in the fourth of the plane `pic`.
pub fn cover_in(cx: &mut Ctx, pic: &wgpu::Buffer, cov: &wgpu::Buffer, at: &Area) {
    let (size, b) = ([cx.w, cx.h, 0, 0], cx.uniform(&[at.x0, at.y0, at.w, at.h]));
    kit::pass(cx, ("zap_parts", PARTS), "cover_in", &size, &[(1, cov), (2, pic), (3, &b)], (at.w, at.h));
}
