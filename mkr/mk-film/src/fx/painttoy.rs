//! A paint program drawn smooth, off any grid: its stickers and fills on the picture, an eraser that rubs the frame before
//! a cut away or blows it into confetti, its window and its cursor.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::sync::Mutex;

use anyhow::Result;
use mk_base::np::{self, linspace, linspace_open, rint};
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mk_base::tween::{Ease, clamp01};
use mkr_post::fx::Op;
use mkr_post::fx::columns::Hold;
use mkr_post::fx::figure::Shadow;
use mkr_post::fx::mandala::{Back, Mandala, Sticker};
use mkr_post::fx::recipe::{By, File, Form, Past, Pour, Recipe, Step};
use rayon::prelude::*;

use super::eyes;
use super::lettering::{self, Cover, shares};
use super::masked;
use super::paintapp::{ACCENTS, Eraser, Paintapp, State};
use super::paintgrid::seed;
use super::paintplan::{self as plan, Area, Item, Made, Path, SPARKLE, Stood, glide, in_force, pressed};
use super::parts::{Affine, Rgb};
use super::tiles::{self, Tile};
use super::{FrameFx, Fx, f32s, skydraw};

type P2 = [f64; 2];

/// The tools of its toolbar, in order, each with the accent of its button in hand.
const TOOLS: [(&str, &str); 6] =
    [("pencil", "gold"), ("crayon", "love"), ("stamp", "iris"), ("bucket", "foam"), ("eraser", "rose"), ("undo", "pine")];
/// px at 1080 on the short side: the ink line round a button, a panel, a swatch, an icon and the cursor.
const OUTLINE: f64 = 6.0;
/// The shadow of the cursor and the panels: across, down, blurred (px at 1080), and its opacity.
const SHADOW: [f64; 4] = [5.0, 9.0, 6.0, 0.28];
/// What a pressed cursor is wider and shorter by; how far it is down while it rubs.
const SQUASH: P2 = [0.1, 0.18];
const RUB: f64 = 0.6;

// ------------------------------------------------------------------------------------------------ where its parts lie
/// Where the parts of the window lie, px.
#[derive(Debug)]
pub struct Window {
    /// A pixel at 1080 on the short side.
    unit: f64,
    canvas: Area,
    toolbar: Area,
    buttons: Vec<(&'static str, &'static str, Area)>,
    strip: Area,
    /// Middle and radius.
    swatches: Vec<(P2, f64)>,
    /// What the stamps are spread over, and where the cursor rests at first.
    pub lay: plan::Layout,
}

impl Window {
    pub fn new(app: &Paintapp, [w, h]: P2) -> Window {
        const TALL: f64 = 1.2;
        let k = w.min(h) / 1080.0 * app.scale;
        let [margin, gap, button, spacing, pad] = [22.0, 16.0, 104.0, 12.0, 14.0].map(|v| v * k);
        let [swatch, between, round] = [58.0, 14.0, 12.0].map(|v| v * k);
        let (thick, thin) = (button + 2.0 * pad, swatch + 2.0 * round);
        let side = match app.toolbar.as_str() {
            "auto" if h > TALL * w => "bottom",
            "auto" => "left",
            s => s,
        };
        let vertical = matches!(side, "left" | "right");
        let (bar, strip, canvas) = match side {
            "left" => ([gap, gap + thick], [h - gap - thin, h - gap], [gap + thick + gap, margin, w - margin, h - gap - thin - gap]),
            "right" => ([w - gap - thick, w - gap], [h - gap - thin, h - gap], [margin, margin, w - gap - thick - gap, h - gap - thin - gap]),
            "bottom" => {
                let top = h - gap - thick;
                ([top, h - gap], [top - gap - thin, top - gap], [margin, margin, w - margin, top - gap - thin - gap])
            }
            _ => {
                let foot = gap + thick;
                ([gap, foot], [foot + gap, foot + gap + thin], [margin, foot + gap + thin + gap, w - margin, h - margin])
            }
        };
        let along = if vertical { [canvas[1], canvas[3]] } else { [canvas[0], canvas[2]] };
        let n = TOOLS.len();
        let (ends, starts, b, s) = run(along, n, button, spacing, pad);
        let mid = 0.5 * (bar[0] + bar[1]);
        let lain = |a: P2, c: P2| if vertical { [c[0], a[0], c[1], a[1]] } else { [a[0], c[0], a[1], c[1]] };
        let toolbar = lain(ends, [mid - 0.5 * thick * s, mid + 0.5 * thick * s]);
        let across = [mid - 0.5 * b, mid + 0.5 * b];
        let buttons = TOOLS.iter().zip(starts).map(|((name, accent), y)| (*name, *accent, lain([y, y + b], across))).collect();
        let (ends, starts, d, s) = run([canvas[0], canvas[2]], app.swatches.len(), swatch, between, round);
        let mid = 0.5 * (strip[0] + strip[1]);
        let strip = [ends[0], mid - 0.5 * thin * s, ends[1], mid + 0.5 * thin * s];
        let swatches = starts.iter().map(|x| ([x + 0.5 * d - 0.5, mid - 0.5], 0.5 * d)).collect();
        let home = [canvas[0] + 0.8 * (canvas[2] - canvas[0]) - 0.5, canvas[1] + 0.75 * (canvas[3] - canvas[1]) - 0.5];
        Window { unit: k, canvas, toolbar, buttons, strip, swatches, lay: plan::Layout::open([w, h], canvas, home) }
    }

    /// The middle of a tool's button.
    fn button(&self, tool: &str) -> Option<P2> {
        self.buttons.iter().find(|b| b.0 == tool).map(|(.., b)| [0.5 * (b[0] + b[2]) - 0.5, 0.5 * (b[1] + b[3]) - 0.5])
    }
}

/// `count` items along a panel in the middle of `[lo, hi]`, shrunk to fit: the panel's ends, each item's start, an item's
/// size and how much the panel is shrunk.
fn run([lo, hi]: P2, count: usize, item: f64, gap: f64, pad: f64) -> (P2, Vec<f64>, f64, f64) {
    let length = count as f64 * item + (count as f64 - 1.0) * gap + 2.0 * pad;
    let s = ((hi - lo) / length).min(1.0);
    let (a, b) = (0.5 * (lo + hi) - 0.5 * length * s, 0.5 * (lo + hi) + 0.5 * length * s);
    ([a, b], (0..count).map(|i| a + (pad + i as f64 * (item + gap)) * s).collect(), item * s, s)
}

// ------------------------------------------------------------------------------------------------ what is clicked
#[derive(Debug, Clone, Copy, PartialEq)]
enum On {
    Stamp(usize),
    Fill(usize),
    Erase(usize),
    Undo,
    Tool(&'static str),
    Swatch(usize),
    Key(usize),
}

/// The cursor's clicks in turn, the tools in hand and the swatches picked, each from its second on.
#[derive(Debug)]
pub struct Clicks {
    all: Vec<(f64, On)>,
    tools: Vec<(f64, &'static str)>,
    picked: Vec<(f64, usize)>,
}

impl Clicks {
    /// Before a tool is used it is picked on the toolbar, and a fill's colour on the strip, where there is time to.
    pub fn new(app: &Paintapp, from: f64, times: &plan::Times) -> Clicks {
        const PICK: f64 = 0.7;
        let (mut tool, mut swatch) = ("pencil", 0);
        let mut out = Clicks { all: Vec::new(), tools: vec![(f64::NEG_INFINITY, tool)], picked: vec![(f64::NEG_INFINITY, swatch)] };
        let mut before = from;
        for (t, act, j) in plan::acts(app, times) {
            let (need, on) = match act {
                plan::Act::Erase => (Some("eraser"), On::Erase(j)),
                plan::Act::Fill => (Some("bucket"), On::Fill(j)),
                plan::Act::Stamp => (Some("stamp"), On::Stamp(j)),
                plan::Act::Undo => (None, On::Undo),
            };
            let want = if matches!(on, On::Fill(_)) {
                let c = app.fill_colour(j);
                app.swatches.iter().position(|s| (0..3).all(|k| (s[k] - c[k]).abs() < 1e-4))
            } else {
                None
            };
            let mut picks = Vec::new();
            if app.ui {
                picks.extend(need.filter(|n| *n != tool).map(On::Tool));
                picks.extend(want.filter(|w| *w != swatch).map(On::Swatch));
            }
            picks.truncate(((t - before) / PICK).floor().max(0.0) as usize);
            for (i, p) in picks.iter().enumerate() {
                let at = before + (t - before) * (i + 1) as f64 / (picks.len() + 1) as f64;
                out.all.push((at, *p));
                match *p {
                    On::Tool(n) => {
                        tool = n;
                        out.tools.push((at, n));
                    }
                    On::Swatch(s) => {
                        swatch = s;
                        out.picked.push((at, s));
                    }
                    _ => {}
                }
            }
            if let Some(n) = need.filter(|n| *n != tool) {
                tool = n;
                out.tools.push((t, n));
            }
            if let Some(w) = want.filter(|w| *w != swatch) {
                swatch = w;
                out.picked.push((t, w));
            }
            out.all.push((t, on));
            before = t + if let On::Erase(k) = on { app.eraser[k].dur } else { 0.0 };
        }
        out.all.extend(app.cursor.iter().flat_map(|c| c.keys.iter().enumerate()).map(|(i, k)| (k.t, On::Key(i))));
        out.all.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }
}

// ------------------------------------------------------------------------------------------------ the frame
/// A tile and the pixel of the frame its first one is.
type Lain = (Tile, [i64; 2]);

/// The tiles of a film, under what they are made of.
#[derive(Default)]
pub struct Kept(Mutex<HashMap<String, Vec<Lain>>>);

impl Kept {
    /// Those kept as `tag`, made on the first ask. Two frames may both make them: they are the same.
    fn of(&self, tag: String, make: impl FnOnce() -> Result<Vec<Lain>>) -> Result<Vec<Lain>> {
        /// A palette on its way makes new ones on every frame.
        const MOST: usize = 256;
        let all = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = all().get(&tag) {
            return Ok(v.clone());
        }
        let v = make()?;
        let mut all = all();
        if all.len() >= MOST {
            all.clear();
        }
        all.insert(tag, v.clone());
        Ok(v)
    }
}

/// What drawing a frame reads.
#[derive(Clone, Copy)]
struct Draw<'a, 'c> {
    cx: &'a FrameFx<'c>,
    fx: &'a Fx,
    app: &'a Paintapp,
    st: &'a State,
    win: &'a Window,
    short: f64,
}

/// Its ops on `frame`: false where a frame it holds is not there to be drawn again.
pub fn draw(cx: &FrameFx, fx: &Fx, app: &Paintapp, st: &State, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
    let s = fx.share(cx.t(frame));
    if s <= 0.0 {
        return Ok(true);
    }
    let d = Draw { cx, fx, app, st, win: st.window(cx, app), short: cx.size[0].min(cx.size[1]).into() };
    let e = app.eraser.iter().find(|e| (e.frame..e.frame + e.frames).contains(&frame));
    if !app.ui && app.cursor.is_none() && e.is_none() && app.bucket.is_none() {
        d.paint(frame, s, out)?;
        return hold(&d, frame, out);
    }
    let whole = |out: &mut Vec<Op>| -> Result<()> {
        d.paint(frame, 1.0, out)?;
        hold(&d, frame, out)?;
        if let Some(e) = e {
            d.erased(e, frame, out)?;
        }
        if app.ui {
            d.window(frame, out)?;
        }
        if app.cursor.is_some() {
            d.cursor(frame, out)?;
        }
        Ok(())
    };
    if s >= 1.0 {
        whole(out)?;
    } else {
        cx.mixed(fx, s, out, whole)?;
    }
    Ok(true)
}

/// The frame an eraser is to hold is kept as it is with its paint on.
fn hold(d: &Draw, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
    let kept = d.app.eraser.iter().filter(|e| e.frame - 1 == frame);
    out.extend(kept.map(|e| Op::Hold(Hold { key: d.key(e), frame })));
    Ok(true)
}

impl Draw<'_, '_> {
    fn key(&self, e: &Eraser) -> String {
        format!("paintapp{}-{}", self.fx.index, e.frame)
    }

    fn art(&self, name: &str) -> Rgb {
        self.app.art.get(name).copied().unwrap_or_default()
    }

    // -------------------------------------------------------------------------------------------- the paint
    /// The stamps and the fills on the picture as they are on `frame`, in the order they landed.
    fn paint(&self, frame: i64, s: f64, out: &mut Vec<Op>) -> Result<()> {
        let t = self.cx.t(frame);
        let (mut tiles, mut stickers) = (Vec::new(), Vec::new());
        let mut n = 0;
        for it in &self.st.items {
            match it.kind {
                Made::Stamp => {
                    let Some(s) = self.app.stood(it, t).filter(|s| s.scale > 1e-3 && s.alpha > 0.0) else { continue };
                    self.stamp(it, t, &s, format!("paintapp-{}-{frame}-{n}", self.fx.index), &mut tiles, &mut stickers)?;
                    n += 1;
                }
                Made::Fill => {
                    let Some((spread, alpha)) = self.app.filled(it, t).filter(|(s, a)| *s > 0.0 && *a > 0.0) else { continue };
                    self.lay(&mut tiles, &mut stickers, s, out);
                    self.fill(it, spread, alpha, frame, out)?;
                }
            }
        }
        self.lay(&mut tiles, &mut stickers, s, out);
        Ok(())
    }

    /// The stamps so far as an op.
    fn lay(&self, tiles: &mut Vec<Tile>, stickers: &mut Vec<Sticker>, strength: f64, out: &mut Vec<Op>) {
        let Some(st) = self.app.stamps.as_ref().filter(|_| !stickers.is_empty()) else { return };
        out.push(Op::Mandala(Mandala {
            back: Back::Picture,
            figure: None,
            pose: None,
            tiles: std::mem::take(tiles).iter().map(Tile::file).collect(),
            stickers: std::mem::take(stickers),
            edge: st.edge.as_ref().map(|e| f32s(e.color)),
            shadow: masked::shadow(self.cx, &st.shadow),
            strength,
        }));
    }

    fn stamp(&self, it: &Item, t: f64, s: &Stood, tag: String, tiles: &mut Vec<Tile>, stickers: &mut Vec<Sticker>) -> Result<()> {
        let (Some(st), files) = (&self.app.stamps, &self.st.files) else { return Ok(()) };
        if files.is_empty() {
            return Ok(());
        }
        let (n, own) = (files.len(), [self.app.seed, self.fx.index as i64]);
        let file = &files[Rng::new([own[0], own[1], 5, (it.j / n) as i64]).permutation(n)[it.j % n]];
        let rim = st.edge.as_ref().map_or(0.0, |e| e.width * self.cx.px);
        let tile = self.st.kept.of(format!("sprite-{}", file.path), || {
            Ok(vec![(tiles::sprite(self.cx, file, st.size * self.short, rim, self.st.face.as_ref())?, [0; 2])])
        })?;
        let Some((tile, _)) = tile.first() else { return Ok(()) };
        let angle = Rng::new([own[0], own[1], 3, it.j as i64]).uniform(-1.0, 1.0) * st.angle;
        let spot = self.app.spot(&self.win.lay, it.j);
        let at = |age: f64| [0, 1].map(|i| spot[i] + st.scroll[i] * self.short * age);
        // before it lands it is where it lands, all but nothing
        let map = |t: f64| {
            let s = self.app.stood(it, t.max(it.t)).map_or((1e-3, 18.0, 0.0), |s| (s.scale.max(1e-3), s.turn, s.age));
            tiles::placed(tile.anchor, at(s.2), angle + s.1, s.0, false)
        };
        let m = map(t);
        let shadow = masked::shadow(self.cx, &st.shadow).filter(|h| h.alpha * s.alpha > 0.0);
        let area = tiles::laid(self.cx, tile.size, &m, shadow.map(|s| (s.offset, s.blur)));
        let mut covers = Vec::new();
        if let (Some(on), Some(_)) = (&tile.face, &area) {
            let swung = self.st.face.as_ref().filter(|f| f.eyes).and_then(|face| {
                let c = self.win.canvas;
                let middle = [0.5 * (c[0] + c[2]) - 0.5, 0.5 * (c[1] + c[3]) - 0.5];
                let key = [self.fx.index as i64, it.j as i64];
                eyes::pupils(face, on, t, &self.st.kicks, &key, None, map, eyes::looked_at(face, self.cx.wh(), Some(middle)))
            });
            covers = eyes::pupil_inks(on, &m, swung, self.cx.size);
        }
        if st.sparkle && s.age < SPARKLE {
            self.sparkles(it.j, s.age, st.size * self.short, at(s.age), &mut covers);
        }
        if area.is_none() && covers.is_empty() {
            return Ok(());
        }
        let inks = lettering::inks(self.cx, format_args!("{tag}"), covers)?;
        let mut sticker = Sticker { tile: None, area: [0; 4], warp: None, opacity: s.alpha, inks };
        if let Some((area, warp)) = area {
            let i = tiles.iter().position(|t| t.rgba == tile.rgba).unwrap_or_else(|| {
                tiles.push(tile.clone());
                tiles.len() - 1
            });
            (sticker.tile, sticker.area, sticker.warp) = (Some(i), area, Some(warp));
        }
        stickers.push(sticker);
        Ok(())
    }

    /// The sparkles round a stamp, each its ink line and then its fill.
    fn sparkles(&self, j: usize, age: f64, size: f64, c: P2, out: &mut Vec<Cover>) {
        let line = (1.5 * self.cx.px).max(0.8);
        for k in plan::sparkles([self.app.seed, self.fx.index as i64], j, age) {
            let r = k.size * size;
            if r < 0.5 || k.alpha <= 0.0 {
                continue;
            }
            let star: Vec<P2> = (0..8).map(|i| {
                let (a, r) = ((f64::from(i) * 45.0).to_radians(), if i % 2 == 0 { r } else { 0.3 * r });
                [r * a.cos(), -r * a.sin()]
            }).collect();
            let p: Vec<P2> = turned(&star, 90.0 * (age / SPARKLE)).into_iter().map(|p| [0, 1].map(|i| p[i] + (c[i] + k.at[i] * size))).collect();
            let pad = line + 2.0;
            let lo = [0, 1].map(|i| ((p.iter().map(|q| q[i]).fold(f64::MAX, f64::min) - pad).floor() as i64).max(0));
            let hi = [0, 1].map(|i| ((p.iter().map(|q| q[i]).fold(f64::MIN, f64::max) + pad).ceil() as i64 + 1).min(self.cx.size[i].into()));
            if hi[0] <= lo[0] || hi[1] <= lo[1] {
                continue;
            }
            let size = [0, 1].map(|i| (hi[i] - lo[i]) as usize);
            let mut q: Vec<[i32; 2]> = p.iter().map(|p| [0, 1].map(|i| lettering::q16(p[i] - lo[i] as f64))).collect();
            let mut fill = Plane::new(size[0], size[1]);
            fill.fill(&q);
            let mut round = Plane::new(size[0], size[1]);
            q.push(q[0]);
            round.line(&q, (rint(2.0 * line) as i64).max(1));
            let mut put = |plane: &Plane, color| out.push(Cover { size, px: shares(plane), at: lo, color, alpha: k.alpha });
            put(&round, self.app.ink);
            put(&fill, self.art(ACCENTS[k.accent]));
        }
    }

    /// A fill flooding the picture as it is there.
    fn fill(&self, it: &Item, spread: f64, alpha: f64, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        const FRONT: f64 = 8.0;
        const SIDE: f64 = 540.0;
        let Some(b) = &self.app.bucket else { return Ok(()) };
        let [w, h] = self.cx.wh();
        let f = (SIDE / self.short).min(1.0);
        let small = [w, h].map(|n| rint(n * f).max(1.0) as u32);
        let from = seed(self.cx, self.fx, self.app, it.j, frame)?;
        let at = [0, 1].map(|i| (from[i] + 0.5) * f64::from(small[i]) / [w, h][i] - 0.5);
        if (0..2).any(|i| !(0.0..f64::from(small[i])).contains(&rint(at[i]))) {
            return Ok(());
        }
        let phase = Rng::new([self.app.seed, self.fx.index as i64, 13, it.j as i64]).uniforms(0.0, TAU, 3);
        let front = (FRONT * self.cx.px * f64::from(small[0]) / w).max(1.0);
        let c = f32s(self.app.fill_colour(it.j));
        let values = [("r", c[0]), ("g", c[1]), ("b", c[2]), ("k", alpha as f32)].map(|(n, v)| (n.into(), v)).to_vec();
        out.push(Op::Recipe(Recipe {
            of: None,
            files: Vec::new(),
            steps: vec![
                Step::Resize { from: "in".into(), to: "small".into(), size: small, by: By::Area },
                Step::Blur { plane: "small".into(), sigma: [1.0; 2], past: Past::MirrorOnce },
                Step::Pour(Pour { of: "small".into(), to: "poured".into(), at, tolerance: b.tolerance, spread, front,
                                  phase: [phase[0], phase[1], phase[2]] }),
                Step::Resize { from: "poured".into(), to: "cover".into(), size: self.cx.size, by: By::Linear },
                Step::Formula { to: "out".into(), size: None, area: None, reads: vec!["in".into(), "cover".into()], values,
                                code: "let a = clamp(cover(p).x, 0.0, 1.0) * k;
                                       return vec4<f32>(in_(p).xyz * (1.0 - a) + vec3<f32>(r, g, b) * a, 1.0);".into() },
            ],
        }));
        Ok(())
    }

    // -------------------------------------------------------------------------------------------- the eraser
    /// What an eraser has left, on `frame`, of the frame before its cut.
    fn erased(&self, e: &Eraser, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        let g = e.frame - 1;
        let (mut files, mut steps) = (Vec::new(), Vec::new());
        if self.fx.on(g) && self.cx.first <= g {
            steps.push(Step::Kept { key: self.key(e), frame: g, to: "held".into() });
        } else {
            let (of, mut ops) = self.cx.reached(self.fx, g)?;
            let then = self.cx.entry_at(self.cx.fxs[self.fx.index], g)?;
            if let super::Body::Paintapp(app) = &*then.body {
                Draw { fx: &then, app, ..*self }.paint(g, 1.0, &mut ops)?;
            }
            files.push(File::Picture(self.cx.frame(of).ok_or_else(|| {
                super::missing(format!("frame {of}: not rendered (the eraser of fx {} on frame {frame} holds it)", self.fx.index))
            })?));
            steps.push(Step::Read { file: 0, to: "held".into() });
            if !ops.is_empty() {
                steps.push(Step::Ops { on: "held".into(), ops, first: None });
            }
        }
        let u = (frame - e.frame) as f64 / e.frames as f64;
        if e.mode == "wipe" {
            let (path, width) = self.way(e);
            steps.push(Step::Draw { to: "rubbed".into(), size: None, at: [0, 0],
                                    forms: vec![Form::Path { points: plan::upto(&path, u), closed: false, width, v: 1.0 }] });
            steps.push(Step::Formula { to: "out".into(), size: None, area: None, reads: vec!["held".into(), "in".into(), "rubbed".into()],
                                       values: Vec::new(), code: "return mix(held(p), in_(p), rubbed(p).x);".into() });
        } else {
            self.confetti(e, u, &mut files, &mut steps)?;
        }
        out.push(Op::Recipe(Recipe { files, steps, of: None }));
        Ok(())
    }

    /// The way an eraser that rubs goes, and how wide it is.
    fn way(&self, e: &Eraser) -> (Path, f64) {
        let width = e.width * self.short;
        (wipe(self.cx.wh(), width), width)
    }

    /// The held picture in pieces: those that have left are flying, the picture come in where they were.
    fn confetti(&self, e: &Eraser, u: f64, files: &mut Vec<File>, steps: &mut Vec<Step>) -> Result<()> {
        let size = self.cx.wh();
        let key = [self.app.seed, self.fx.index as i64, rint(e.at * 1000.0) as i64];
        let pieces = pieces(size, e.pieces as f64, key);
        let flights = flights(&pieces, [e.center[0] * size[0], e.center[1] * size[1]], self.short, e.dur, key);
        let boxes: Vec<[i64; 4]> = pieces.iter().map(|p| {
            let of = |i: usize| p.iter().map(move |q| q[i]);
            [of(0).fold(f64::MAX, f64::min).floor() as i64 - 1, of(1).fold(f64::MAX, f64::min).floor() as i64 - 1,
             of(0).fold(f64::MIN, f64::max).ceil() as i64 + 1, of(1).fold(f64::MIN, f64::max).ceil() as i64 + 1]
        }).collect();
        // the coverages of the pieces, side by side, four deep
        let slot = [0, 1].map(|i| boxes.iter().map(|b| b[i + 2] - b[i]).max().unwrap_or(1) as usize);
        let deep = pieces.len().div_ceil(4);
        let wide = (deep as f64).sqrt().ceil() as usize;
        let sheet = [wide * slot[0], deep.div_ceil(wide) * slot[1]];
        let place = |i: usize| [i / 4 % wide * slot[0], i / 4 / wide * slot[1]];
        let tag = format!("confetti-{key:?}-{}-{size:?}", e.pieces);
        let sheet_of = self.st.kept.of(tag.clone(), || {
        let mut cover = vec![0.0f32; sheet[0] * sheet[1] * 4];
        for (i, (p, b)) in pieces.iter().zip(&boxes).enumerate() {
            let mut plane = Plane::new((b[2] - b[0]) as usize, (b[3] - b[1]) as usize);
            plane.fill(&p.iter().map(|q| [0, 1].map(|k| lettering::q16(q[k] - (b[k] as f64 + 0.5)))).collect::<Vec<_>>());
            let [x0, y0] = place(i);
            for (j, v) in plane.data.iter().enumerate() {
                cover[((y0 + j / plane.width) * sheet[0] + x0 + j % plane.width) * 4 + i % 4] = f32::from(*v) / 255.0;
            }
        }
        Ok(vec![(Tile { rgba: self.cx.put(format_args!("{tag}"), cover)?, ring: None, size: sheet.map(|n| n as u32), anchor: [0.0; 2], face: None }, [0; 2])])
        })?;
        files.extend(sheet_of.into_iter().map(|(t, _)| File::Floats(t.rgba, t.size)));
        steps.push(Step::Read { file: files.len() - 1, to: "cut".into() });

        let now = u * e.dur;
        let left = |i: &usize| flights[*i].leaves <= now;
        let of = |i: usize| {
            let (b, [x, y]) = (boxes[i], place(i));
            [[b[0], b[1], b[2] - b[0], b[3] - b[1]].map(|v| v as f32), [x as f32, y as f32, (i % 4) as f32, 0.0]]
        };
        let gone: Vec<usize> = (0..pieces.len()).filter(left).collect();
        let mut flying = gone.clone();
        flying.sort_by(|a, b| flights[*a].leaves.total_cmp(&flights[*b].leaves));
        let mut table: Vec<[f32; 4]> = gone.iter().flat_map(|i| of(*i)).collect();
        let mut n = 0;
        for i in flying {
            let f = &flights[i];
            let Some(p) = f.at(now - f.leaves, u, self.short, e.dur) else { continue };
            let (s, c) = p.turn.to_radians().sin_cos();
            let a = [[c * p.scale[0], s * p.scale[1]], [-s * p.scale[0], c * p.scale[1]]];
            let own = [f.from[0] - boxes[i][0] as f64 - 0.5, f.from[1] - boxes[i][1] as f64 - 0.5];
            let m: Affine = [0, 1].map(|k| [a[k][0], a[k][1], p.at[k] - 0.5 - (a[k][0] * own[0] + a[k][1] * own[1])]);
            let [w, h] = [boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]].map(|v| v as f64);
            let round: Vec<P2> = [[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]].iter().map(|q| super::parts::carried(&m, *q)).collect();
            let Some(area) = super::run::around(&round, self.cx.size, 0.0) else { continue };
            let back = f32s(self.art(ACCENTS[f.back]));
            let shade = 0.8 + 0.2 * p.scale[0].abs() as f32;
            let i6 = skydraw::inverse(&m);
            table.push(area.map(|v| v as f32));
            table.push([i6[0], i6[1], i6[2], 0.0]);
            table.push([i6[3], i6[4], i6[5], 0.0]);
            table.extend(of(i));
            table.push([back[0] * shade, back[1] * shade, back[2] * shade, f32::from(u8::from(p.back))]);
            n += 1;
        }
        if table.is_empty() {
            table.push([0.0; 4]);
        }
        steps.push(Step::Put { to: "rows".into(), size: [table.len() as u32, 1], data: table });
        let values = |k: &[(&'static str, f64)]| k.iter().map(|(n, v)| ((*n).into(), *v as f32)).collect::<Vec<_>>();
        let counts = [("left", gone.len() as f64), ("flying", f64::from(n))];
        // the coverage of piece rows[at..] between its px, nothing past its box
        const CUT: &str = "n_left = i32(left); n_flying = i32(flying); return pixel(p); }
            var<private> n_left: i32; var<private> n_flying: i32;
            fn cut_one(at: i32, q: vec2<i32>) -> f32 {
                let b = rows(vec2<i32>(at, 0)); let s = rows(vec2<i32>(at + 1, 0));
                if (q.x < 0 || q.y < 0 || q.x >= i32(b.z) || q.y >= i32(b.w)) { return 0.0; }
                return cut(vec2<i32>(s.xy) + q)[u32(s.z)];
            }";
        let first = format!("{CUT}
            fn cut_between(at: i32, q: vec2<f32>) -> f32 {{
                let f = floor(q); let t = q - f; let i = vec2<i32>(f);
                return mix(mix(cut_one(at, i), cut_one(at, i + vec2<i32>(1, 0)), t.x),
                           mix(cut_one(at, i + vec2<i32>(0, 1)), cut_one(at, i + vec2<i32>(1, 1)), t.x), t.y);
            }}
            fn pixel(p: vec2<i32>) -> vec4<f32> {{
                var open = 1.0; var dark = 0.0; let q = vec2<f32>(p);
                for (var i = 0; i < n_left; i += 1) {{
                    let b = rows(vec2<i32>(2 * i, 0));
                    if (q.x < b.x || q.y < b.y || q.x >= b.x + b.z || q.y >= b.y + b.w) {{ continue; }}
                    open *= 1.0 - cut_one(2 * i, p - vec2<i32>(b.xy));
                }}
                for (var i = 0; i < n_flying; i += 1) {{
                    let at = 2 * n_left + 6 * i;
                    let b = rows(vec2<i32>(at, 0));
                    if (q.x < b.x || q.y < b.y || q.x >= b.z || q.y >= b.w) {{ continue; }}
                    let u = rows(vec2<i32>(at + 1, 0)); let v = rows(vec2<i32>(at + 2, 0));
                    dark = max(dark, cut_between(at + 3, vec2<f32>(u.x * q.x + u.y * q.y + u.z, v.x * q.x + v.y * q.y + v.z)));
                }}
                return vec4<f32>(mix(in_(p).xyz, held(p).xyz, open), clamp(dark, 0.0, 1.0));
            }}
            fn tail() {{");
        steps.push(Step::Formula { to: "under".into(), size: None, area: None, reads: ["in", "held", "cut", "rows"].map(Into::into).to_vec(),
                                   values: values(&counts), code: first.into() });
        let k = self.cx.px;
        let blur = (5.0 * k).max(0.5);
        steps.push(Step::Formula { to: "shade".into(), size: None, area: None, reads: vec!["under".into()],
                                   values: values(&[("dx", 6.0 * k), ("dy", 10.0 * k)]),
                                   code: "return vec4<f32>(under_at(vec2<f32>(p) - vec2<f32>(dx, dy)).w);".into() });
        if blur < 4.0 {
            steps.push(Step::Blur { plane: "shade".into(), sigma: [blur; 2], past: Past::MirrorOnce });
        } else {
            let half = self.cx.size.map(|n| n.div_ceil(2));
            steps.push(Step::Resize { from: "shade".into(), to: "small".into(), size: half, by: By::Area });
            steps.push(Step::Blur { plane: "small".into(), sigma: [0.5 * blur; 2], past: Past::MirrorOnce });
            steps.push(Step::Resize { from: "small".into(), to: "shade".into(), size: self.cx.size, by: By::Linear });
        }
        let ink = self.app.ink;
        let mut of = values(&counts);
        of.extend(values(&[("r", ink[0]), ("g", ink[1]), ("b", ink[2])]));
        let second = format!("ink = vec3<f32>(r, g, b); {CUT}
            var<private> ink: vec3<f32>;
            fn tile(at: i32, q: vec2<i32>) -> vec4<f32> {{
                let a = cut_one(at, q);
                if (a <= 0.0) {{ return vec4<f32>(0.0); }}
                return vec4<f32>(held(vec2<i32>(rows(vec2<i32>(at, 0)).xy) + q).xyz * a, a);
            }}
            fn pixel(p: vec2<i32>) -> vec4<f32> {{
                var c = under(p).xyz; let q = vec2<f32>(p);
                c -= (c - ink) * (shade(p).x * 0.3);
                for (var i = 0; i < n_flying; i += 1) {{
                    let at = 2 * n_left + 6 * i;
                    let b = rows(vec2<i32>(at, 0));
                    if (q.x < b.x || q.y < b.y || q.x >= b.z || q.y >= b.w) {{ continue; }}
                    let u = rows(vec2<i32>(at + 1, 0)); let v = rows(vec2<i32>(at + 2, 0));
                    let w = vec2<f32>(u.x * q.x + u.y * q.y + u.z, v.x * q.x + v.y * q.y + v.z);
                    let f = floor(w); let t = w - f; let k = vec2<i32>(f);
                    let s = mix(mix(tile(at + 3, k), tile(at + 3, k + vec2<i32>(1, 0)), t.x),
                                mix(tile(at + 3, k + vec2<i32>(0, 1)), tile(at + 3, k + vec2<i32>(1, 1)), t.x), t.y);
                    let a = clamp(s.w, 0.0, 1.0);
                    let back = rows(vec2<i32>(at + 5, 0));
                    c = c * (1.0 - a) + select(s.xyz, back.xyz * a, back.w > 0.0);
                }}
                return vec4<f32>(c, 1.0);
            }}
            fn tail() {{");
        steps.push(Step::Formula { to: "out".into(), size: None, area: None, reads: ["under", "held", "cut", "rows", "shade"].map(Into::into).to_vec(),
                                   values: of, code: second.into() });
        Ok(())
    }

    // -------------------------------------------------------------------------------------------- the window
    /// The window over the picture: what stands still of it, then each button and swatch as it is on `frame`.
    fn window(&self, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        const HELD: f64 = 0.45;
        let (t, clicks) = (self.cx.t(frame), &self.st.clicks);
        let mut on = Laid { d: self, tiles: Vec::new(), stickers: Vec::new() };
        self.still()?.into_iter().for_each(|t| on.put(t));
        let tool = in_force(&clicks.tools, t);
        for (name, accent, area) in &self.win.buttons {
            let own = |on: &On| *on == On::Tool(name) || *name == "undo" && *on == On::Undo;
            let hits: Vec<f64> = clicks.all.iter().filter(|c| own(&c.1)).map(|c| c.0).collect();
            let active = tool == Some(*name);
            let down = rint(10.0 * (pressed(&hits, t) + if active { HELD } else { 0.0 })) / 10.0;
            self.button(name, accent, *area, active, down)?.into_iter().for_each(|t| on.put(t));
        }
        let picked = in_force(&clicks.picked, t);
        // the one picked reaches over its neighbours
        let order = (0..self.win.swatches.len()).filter(|i| Some(*i) != picked).chain(picked.filter(|i| *i < self.win.swatches.len()));
        for i in order {
            self.swatch(i, picked == Some(i))?.into_iter().for_each(|t| on.put(t));
        }
        out.extend(on.op(None));
        Ok(())
    }

    /// A tile's numbers, kept under what they are made of.
    fn tile(&self, tag: String, c: Canvas) -> Result<Lain> {
        let [x0, y0, x1, y1] = c.area;
        let rgba = self.cx.put(format_args!("{tag}"), c.px.into_flattened())?;
        Ok((Tile { rgba, ring: None, size: [(x1 - x0) as u32, (y1 - y0) as u32], anchor: [0.0; 2], face: None }, [x0, y0]))
    }

    /// The border round the canvas, the shade it casts in, its line, and the two panels, in the strips of the frame that
    /// hold any of it.
    fn still(&self) -> Result<Vec<Lain>> {
        const SHADE: P2 = [7.0, 0.22];
        let app = self.app;
        let tag = format!("paintapp-still-{:?}-{:?}-{:?}-{:?}-{:?}", self.cx.size, self.win.canvas, app.border, app.panel, app.ink);
        self.st.kept.of(tag.clone(), || {
        let k = self.win.unit;
        let [w, h] = self.cx.size.map(i64::from);
        let mut c = Canvas::new([0, 0, w, h], None);
        let (edge, corner) = (edges(self.win.canvas), 30.0 * k);
        let (deep, dark) = ((SHADE[0] * k).max(1e-3), SHADE[1]);
        c.over(app.ink, |x, y| {
            let d = rounded(x, y, edge, corner);
            let s = dark as f32 * (d.min(0.0) / deep as f32).exp();
            if d < 0.0 && s >= 1.0 / 1024.0 { s } else { 0.0 }
        });
        c.over(app.border, |x, y| within(-rounded(x, y, edge, corner)));
        c.over(app.ink, |x, y| {
            let d = rounded(x, y, edge, corner);
            (within(-d) - within((7.0 * k) as f32 - d)).clamp(0.0, 1.0)
        });
        for b in [self.win.toolbar, self.win.strip] {
            let e = edges(b);
            let r = 0.28 * (e[2] - e[0]).min(e[3] - e[1]);
            let line = (OUTLINE * k) as f32;
            let (ox, oy) = ((SHADOW[0] * k) as f32, (SHADOW[1] * k) as f32);
            let sigma = (SHADOW[2] * k).max(0.5);
            // the shadow is nothing further out than it is blurred
            let reach = (OUTLINE * k + SHADOW[1] * k + 5.0 * sigma + 4.0).ceil() as i64;
            let a = [(e[0].floor() as i64 - reach).max(0), (e[1].floor() as i64 - reach).max(0),
                     (e[2].ceil() as i64 + reach).min(w), (e[3].ceil() as i64 + reach).min(h)];
            let wide = (a[2] - a[0]) as usize;
            let cast: Vec<f32> = (a[1]..a[3]).flat_map(|y| (a[0]..a[2]).map(move |x| (x, y)))
                .map(|(x, y)| within(rounded(x as f32 - ox, y as f32 - oy, e, r) - line)).collect();
            let cast = skydraw::blurred(&cast, wide, sigma);
            c.over(app.ink, |x, y| {
                let (x, y) = (x as i64, y as i64);
                if x < a[0] || y < a[1] || x >= a[2] || y >= a[3] { return 0.0; }
                SHADOW[3] as f32 * cast[(y - a[1]) as usize * wide + (x - a[0]) as usize]
            });
            c.over(app.ink, |x, y| within(rounded(x, y, e, r) - line));
            c.over(app.panel, |x, y| within(rounded(x, y, e, r)));
        }
        // inside this the shade is under a 1024th
        let m = (deep * (dark * 1024.0).ln() + 2.0).max(corner + 1.0);
        let [x0, y0, x1, y1] = self.win.canvas;
        let [x0, y0, x1, y1] = [(x0 + m).ceil() as i64, (y0 + m).ceil() as i64, (x1 - m).floor() as i64, (y1 - m).floor() as i64];
        let free = x1 > x0 && y1 > y0 && (y0..y1).all(|y| c.px[(y * w + x0) as usize..(y * w + x1) as usize].iter().all(|p| p[3] == 0.0));
        let strips = if free { vec![[0, 0, w, y0], [0, y1, w, h], [0, y0, x0, y1], [x1, y0, w, y1]] } else { vec![[0, 0, w, h]] };
        let of = |(i, s): (usize, [i64; 4])| self.tile(format!("{tag}-{i}"), c.part(s));
        strips.into_iter().filter(|s| s[2] > s[0] && s[3] > s[1]).enumerate().map(of).collect()
        })
    }

    /// A tool's button: a face over a lip, `down` 0..1 onto it, `active` in its accent; its icon on it.
    fn button(&self, name: &str, accent: &str, area: Area, active: bool, down: f64) -> Result<Vec<Lain>> {
        const LIP: f64 = 0.11;
        const ICON: f64 = 0.7;
        let app = self.app;
        let tag = format!("paintapp-button-{name}-{active}-{down}-{area:?}-{:?}-{:?}-{:?}", app.art, app.panel, app.ink);
        self.st.kept.of(tag.clone(), || {
            let k = self.win.unit;
            let mut c = Canvas::new(cell(area, 0.4 * 12.0 * k), Some(app.panel));
            let [x0, y0, x1, y1] = edges(area);
            let side = x1 - x0;
            let (lip, r) = (LIP * side, 0.22 * side);
            let face = if active { mix(self.art(accent), self.art("base"), 0.55) } else { self.art("surface") };
            let shift = lip * down.clamp(-0.5, 1.0);
            let (under, top) = ([x0, y0 + lip, x1, y1], [x0, y0 + shift, x1, y1 - lip + shift]);
            let line = (OUTLINE * k) as f32;
            c.over(app.ink, |x, y| within(rounded(x, y, under, r).min(rounded(x, y, top, r)) - line));
            c.over(mix(face, app.ink, 0.35), |x, y| within(rounded(x, y, under, r)));
            c.over(app.ink, |x, y| within(rounded(x, y, top, r) - (0.6 * OUTLINE * k) as f32));
            c.over(face, |x, y| within(rounded(x, y, top, r)));
            let icon = painted(&self.icon(name), ICON * side, 0.75 * OUTLINE * k, app.ink);
            let mid = [0.5 * (x0 + x1) - c.area[0] as f64, 0.5 * (y0 + y1 - lip) + shift - c.area[1] as f64];
            c.lay(&icon, [mid[0] - icon.from[0], mid[1] - icon.from[1]]);
            Ok(vec![self.tile(tag, c)?])
        })
    }

    /// A swatch of the strip: a blob with a gloss, larger and ringed when it is picked.
    fn swatch(&self, i: usize, picked: bool) -> Result<Vec<Lain>> {
        let (app, k) = (self.app, self.win.unit);
        let ([cx, cy], r) = self.win.swatches[i];
        let colour = app.swatches[i];
        let tag = format!("paintapp-swatch-{cx}-{cy}-{r}-{picked}-{colour:?}-{:?}", app.ink);
        self.st.kept.of(tag.clone(), || {
            let r = r * if picked { 1.14 } else { 1.0 };
            let (ring, line) = (0.5 * 14.0 * k, OUTLINE * k);
            let mut c = Canvas::new(cell([cx, cy, cx, cy], r + ring + line + 2.0), None);
            let off = |x: f32, y: f32| (x - cx as f32).hypot(y - cy as f32) - r as f32;
            if picked {
                c.over(app.ink, |x, y| within(off(x, y) - ring as f32 - line as f32));
                c.over([1.0; 3], |x, y| within(off(x, y) - ring as f32));
            }
            c.over(app.ink, |x, y| within(off(x, y) - line as f32));
            c.over(colour, |x, y| within(off(x, y)));
            let (gx, gy) = ((cx - 0.35 * r) as f32, (cy - 0.4 * r) as f32);
            c.over(mix(colour, [1.0; 3], 0.75), |x, y| 0.8 * within((((x - gx) / 0.32).hypot((y - gy) / 0.2) - r as f32) * 0.25));
            Ok(vec![self.tile(tag, c)?])
        })
    }

    // -------------------------------------------------------------------------------------------- the cursor
    /// Where a click is on `frame`; None: the cursor stays where it is.
    fn place(&self, on: On, frame: i64) -> Result<Option<P2>> {
        Ok(match on {
            On::Stamp(j) => Some(self.app.spot(&self.win.lay, j)),
            On::Fill(j) => Some(seed(self.cx, self.fx, self.app, j, frame)?),
            On::Erase(k) => {
                let e = &self.app.eraser[k];
                Some(if e.mode == "wipe" { self.way(e).0[0] } else { self.cx.place(e.center) })
            }
            On::Undo => self.win.button("undo").filter(|_| self.app.ui),
            On::Tool(n) => self.win.button(n),
            On::Swatch(i) => Some(self.win.swatches[i].0),
            On::Key(i) => self.app.cursor.as_ref().map(|c| self.cx.place(c.keys[i].at)),
        })
    }

    /// The cursor on its way between its stops, down where it clicks, a ring spreading from each click; along an
    /// eraser's way while it rubs, the block in its hand.
    fn cursor(&self, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        const RIPPLE: f64 = 0.35;
        const RING: [f64; 3] = [0.02, 0.06, 4.0];
        let Some(cur) = &self.app.cursor else { return Ok(()) };
        let (t, k, ink) = (self.cx.t(frame), self.cx.px, self.app.ink);
        let (mut stops, mut taps, mut rubs) = (vec![(self.fx.from, self.win.lay.home)], Vec::new(), None);
        for (at, on) in &self.st.clicks.all {
            let Some(p) = self.place(*on, frame)? else { continue };
            stops.push((*at, p));
            if !matches!(on, On::Key(i) if !cur.keys[*i].click) {
                taps.push((*at, p));
            }
            if let On::Erase(j) = on && self.app.eraser[*j].mode == "wipe" {
                let e = &self.app.eraser[*j];
                let (path, width) = self.way(e);
                stops.extend(path.last().map(|p| (at + e.dur, *p)));
                if (e.at..e.at + e.dur).contains(&t) {
                    rubs = Some((plan::along(&path, (t - e.at) / e.dur), width));
                }
            }
        }
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let at = rubs.map(|r| r.0).or_else(|| glide(&stops, t, cur.travel)).unwrap_or(self.win.lay.home);
        let mut on = Laid { d: self, tiles: Vec::new(), stickers: Vec::new() };
        let mut rings = Vec::new();
        for (tc, p) in taps.iter().filter(|(tc, _)| (0.0..RIPPLE).contains(&(t - tc))) {
            let u = (t - tc) / RIPPLE;
            let r = (RING[0] + (RING[1] - RING[0]) * Ease::Out.at(u)) * self.short;
            let width = RING[2] * k;
            let reach = r + width + 2.0;
            let lo = [0, 1].map(|i| ((p[i] - reach).floor() as i64).max(0));
            let hi = [0, 1].map(|i| ((p[i] + reach).ceil() as i64 + 1).min(self.cx.size[i].into()));
            if hi[0] <= lo[0] || hi[1] <= lo[1] {
                continue;
            }
            let of = |x: i64, y: i64| within((((x as f32 - p[0] as f32).hypot(y as f32 - p[1] as f32)) - r as f32).abs() - (0.5 * width) as f32);
            rings.push(Cover { size: [0, 1].map(|i| (hi[i] - lo[i]) as usize), at: lo, color: ink, alpha: (1.0 - u).powi(2),
                               px: (lo[1]..hi[1]).flat_map(|y| (lo[0]..hi[0]).map(move |x| of(x, y))).collect() });
        }
        if !rings.is_empty() {
            let inks = lettering::inks(self.cx, format_args!("paintapp-rings-{}-{frame}", self.fx.index), rings)?;
            on.stickers.push(Sticker { tile: None, area: [0; 4], warp: None, opacity: 1.0, inks });
            out.extend(on.op(None));
        }
        let shadow = |lift: f64| Shadow { color: f32s(ink), offset: [SHADOW[0] * k * lift, SHADOW[1] * k * lift], blur: SHADOW[2] * k, alpha: SHADOW[3] };
        let colours = format!("{:?}-{ink:?}", self.app.art);
        if let Some((at, width)) = rubs {
            let tile = self.drawn(format!("paintapp-block-{:.2}-{colours}", 0.8 * width), || painted(&self.icon("eraser"), 0.8 * width, OUTLINE * k, ink))?;
            let m = tiles::placed(tile.anchor, at, 0.0, 1.0, false);
            let mut on = Laid { d: self, tiles: Vec::new(), stickers: Vec::new() };
            on.lay(tile, &m, shadow(1.0));
            out.extend(on.op(Some(shadow(1.0))));
        }
        let size = cur.size * self.short;
        let tile = self.drawn(format!("paintapp-cursor-{}-{size:.2}-{colours}", cur.kind), || {
            painted(&if cur.kind == "hand" { self.hand() } else { self.pencil_cursor() }, size, OUTLINE * k, ink)
        })?;
        let down = if rubs.is_some() { RUB } else { pressed(&taps.iter().map(|t| t.0).collect::<Vec<_>>(), t) };
        let (sx, sy) = (1.0 + SQUASH[0] * down, 1.0 - SQUASH[1] * down);
        let m = [[sx, 0.0, at[0] - sx * tile.anchor[0]], [0.0, sy, at[1] - sy * tile.anchor[1]]];
        // pressed down, its shadow comes in under it
        let shadow = shadow(1.0 - 0.6 * down.max(0.0));
        let mut on = Laid { d: self, tiles: Vec::new(), stickers: Vec::new() };
        on.lay(tile, &m, shadow);
        out.extend(on.op(Some(shadow)));
        Ok(())
    }

    /// A drawing as a tile laid by a map.
    fn drawn(&self, tag: String, art: impl FnOnce() -> Art) -> Result<Tile> {
        const PAD: usize = 2;
        let made = self.st.kept.of(tag.clone(), || {
        let a = art();
        let (w, h) = (a.size[0] + 2 * PAD, a.size[1] + 2 * PAD);
        let mut px = vec![[0.0f32; 4]; w * h];
        a.px.chunks_exact(a.size[0]).enumerate().for_each(|(y, r)| px[(y + PAD) * w + PAD..][..a.size[0]].copy_from_slice(r));
        Ok(vec![(Tile { rgba: self.cx.put(format_args!("{tag}"), px.into_flattened())?, ring: None, size: [w as u32, h as u32],
                        anchor: a.from.map(|v| v + PAD as f64), face: None }, [0; 2])])
        })?;
        made.into_iter().next().map(|t| t.0).ok_or_else(|| anyhow::anyhow!("{}: no drawing", self.fx.what()))
    }

    // -------------------------------------------------------------------------------------------- its art
    fn icon(&self, name: &str) -> Vec<Part> {
        let c = |n: &str| self.art(n);
        let (ink, base) = (self.app.ink, c("base"));
        match name {
            "pencil" => self.pencil(45.0),
            "crayon" => {
                let p = axis(45.0, 0.135);
                let love = c("love");
                let (paper, deep) = (mix(love, base, 0.62), mix(love, ink, 0.15));
                let quad = |s0: f64, s1: f64| vec![p(s0, -1.0), p(s1, -1.0), p(s1, 1.0), p(s0, 1.0)];
                let tip = [[-0.28, -1.0], [-0.41, -0.42], [-0.47, -0.22], [-0.47, 0.22], [-0.41, 0.42], [-0.28, 1.0]].map(|[s, k]| p(s, k));
                vec![fill(love, quad(-0.28, 0.45)), fill(deep, tip), fill(paper, quad(-0.16, 0.33)), fill(love, quad(-0.12, -0.07)),
                     fill(love, quad(0.24, 0.29)), line(mix(paper, base, 0.5), [p(-0.12, -0.55), p(0.29, -0.55)], 0.03),
                     line(ink, [p(-0.16, -1.0), p(-0.16, 1.0)], 0.012), line(ink, [p(0.33, -1.0), p(0.33, 1.0)], 0.012)]
            }
            "stamp" => {
                let (iris, wood) = (c("iris"), mix(c("gold"), base, 0.5));
                vec![fill(mix(iris, ink, 0.25), [[-0.075, -0.2], [0.075, -0.2], [0.1, 0.03], [-0.1, 0.03]]),
                     fill(iris, ellipse([0.0, -0.29], [0.17, 0.14])), fill(mix(iris, base, 0.55), ellipse([-0.06, -0.33], [0.055, 0.035])),
                     fill(wood, round_box([-0.36, 0.0, 0.36, 0.24], 0.05)), line(mix(wood, base, 0.5), [[-0.28, 0.06], [0.22, 0.06]], 0.03),
                     fill(c("love"), round_box([-0.33, 0.22, 0.33, 0.34], 0.02))]
            }
            "bucket" => {
                let foam = c("foam");
                let (metal, label) = (c("hl_high"), mix(foam, base, 0.45));
                let bail: Vec<P2> = linspace(PI, TAU, 16).into_iter().map(|a| [0.26 * a.cos(), -0.1 + 0.3 * a.sin()]).collect();
                let turn = |p: Vec<P2>| -> Vec<P2> { turned(&p, 32.0).into_iter().map(|[x, y]| [x + 0.1, y - 0.02]).collect() };
                let can = [fill(metal, round_box([-0.24, -0.1, 0.24, 0.3], 0.05)),
                           fill(label, [[-0.225, 0.02], [0.225, 0.02], [0.21, 0.17], [-0.21, 0.17]]),
                           fill(metal, ellipse([0.0, -0.1], [0.24, 0.075])), fill(foam, ellipse([0.0, -0.095], [0.2, 0.052])), line(ink, bail, 0.03)];
                let mut out: Vec<Part> = can.into_iter().map(|p| Part { points: turn(p.points), ..p }).collect();
                let [lx, ly] = turn(vec![[-0.24, -0.1]])[0];
                let pour = smooth(&[[lx + 0.02, ly - 0.02], [lx - 0.05, ly + 0.06], [-0.33, 0.26], [-0.37, 0.4], [-0.27, 0.43], [-0.25, 0.3],
                                    [lx + 0.06, ly + 0.07]], 8);
                out.extend([fill(foam, pour), fill(mix(foam, base, 0.6), ellipse([-0.32, 0.36], [0.025, 0.035]))]);
                out
            }
            "eraser" => {
                let (rose, foam) = (c("rose"), c("foam"));
                let faces = [(rose, [[-0.42, -0.02], [0.0, -0.02], [0.0, 0.22], [-0.42, 0.22]]),
                             (mix(rose, base, 0.45), [[-0.42, -0.02], [-0.3, -0.2], [0.12, -0.2], [0.0, -0.02]]),
                             (foam, [[0.0, -0.02], [0.28, -0.02], [0.28, 0.22], [0.0, 0.22]]),
                             (mix(foam, base, 0.45), [[0.0, -0.02], [0.12, -0.2], [0.4, -0.2], [0.28, -0.02]]),
                             (mix(foam, ink, 0.22), [[0.28, -0.02], [0.4, -0.2], [0.4, 0.04], [0.28, 0.22]])];
                let mut out: Vec<Part> = faces.iter().map(|(c, p)| fill(*c, turned(p, 12.0))).collect();
                out.push(line(ink, turned(&[[0.0, -0.02], [0.0, 0.22]], 12.0), 0.012));
                out.push(line(ink, turned(&[[-0.42, -0.02], [0.28, -0.02], [0.4, -0.2]], 12.0), 0.012));
                out
            }
            _ => {
                let pine = c("pine");
                let ([cx, cy], r0, r1) = ([0.04, 0.08], 0.17, 0.31);
                let th: Vec<f64> = linspace(-35.0, 175.0, 40).into_iter().map(f64::to_radians).collect();
                let on = |r: f64, a: f64| [cx + r * a.cos(), cy - r * a.sin()];
                let ring: Vec<P2> = th.iter().map(|a| on(r1, *a)).chain(th.iter().rev().map(|a| on(r0, *a))).collect();
                let e = 175f64.to_radians();
                let (out_, way) = ([e.cos(), -e.sin()], [-e.sin(), -e.cos()]);
                let foot = [0, 1].map(|i| [cx, cy][i] + 0.5 * (r0 + r1) * out_[i]);
                let head = [[0, 1].map(|i| foot[i] + 0.27 * out_[i]), [0, 1].map(|i| foot[i] + 0.21 * way[i]), [0, 1].map(|i| foot[i] - 0.27 * out_[i])];
                vec![fill(pine, ring), fill(pine, head), line(mix(pine, base, 0.45), th[8..30].iter().map(|a| on(0.27, *a)).collect::<Vec<_>>(), 0.035)]
            }
        }
    }

    fn pencil(&self, angle: f64) -> Vec<Part> {
        let (ink, base, gold) = (self.app.ink, self.art("base"), self.art("gold"));
        let p = axis(angle, 0.12);
        let quad = |s0: f64, s1: f64, k0: f64, k1: f64| vec![p(s0, k0), p(s1, k0), p(s1, k1), p(s0, k1)];
        let mut end = vec![p(0.38, -1.0), p(0.44, -1.0)];
        end.extend(linspace(0.0, PI, 9)[1..8].iter().map(|a| p(0.44 + 0.07 * a.sin(), -a.cos())));
        end.extend([p(0.44, 1.0), p(0.38, 1.0)]);
        vec![fill(gold, quad(-0.2, 0.3, -1.0, 1.0)), fill(mix(gold, base, 0.45), quad(-0.2, 0.3, -1.0, -0.33)),
             fill(mix(gold, ink, 0.18), quad(-0.2, 0.3, 0.33, 1.0)), fill(mix(gold, base, 0.72), [p(-0.2, -1.0), p(-0.47, 0.0), p(-0.2, 1.0)]),
             fill(ink, [p(-0.38, -0.34), p(-0.47, 0.0), p(-0.38, 0.34)]), fill(self.art("rose"), end),
             fill(self.art("hl_high"), quad(0.3, 0.38, -1.05, 1.05)), line(ink, [p(0.325, -1.0), p(0.325, 1.0)], 0.014),
             line(ink, [p(0.355, -1.0), p(0.355, 1.0)], 0.014), line(ink, [p(-0.2, -0.33), p(0.3, -0.33)], 0.01),
             line(ink, [p(-0.2, 0.33), p(0.3, 0.33)], 0.01)]
    }

    /// The pencil with its point at (0, 0).
    fn pencil_cursor(&self) -> Vec<Part> {
        let a = 45f64.to_radians();
        let tip = [a.cos() * -0.47, -a.sin() * -0.47];
        let moved = |p: Part| Part { points: p.points.iter().map(|q| [0, 1].map(|i| (q[i] - tip[i]) * 1.35)).collect(), line: p.line.map(|(w, c)| (w * 1.35, c)), ..p };
        self.pencil(45.0).into_iter().map(moved).collect()
    }

    /// A glove pointing up and a little left, its fingertip at (0, 0), about 1 tall.
    fn hand(&self) -> Vec<Part> {
        let (glove, ink, rose) = (self.art("surface"), self.app.ink, self.art("rose"));
        let mut out = vec![fill(glove, stadium([-0.07, 0.52], [-0.22, 0.38], 0.07)), fill(glove, round_box([-0.12, 0.34, 0.33, 0.8], 0.13)),
                           fill(glove, stadium([0.0, 0.075], [0.0, 0.5], 0.075))];
        for (y, x1) in [(0.42, 0.29), (0.535, 0.33), (0.65, 0.31)] {
            let finger = stadium([0.1, y], [x1, y], 0.058);
            out.push(fill(glove, finger.clone()));
            out.push(Part { color: ink, points: finger, line: Some((0.018, true)) });
        }
        out.extend([line(ink, [[-0.075, 0.36], [-0.075, 0.5]], 0.016), fill(rose, round_box([-0.13, 0.79, 0.34, 0.96], 0.05)),
                    line(mix(rose, self.art("base"), 0.45), [[-0.07, 0.84], [0.28, 0.84]], 0.03)]);
        out.into_iter().map(|p| Part { points: turned(&p.points, 18.0), ..p }).collect()
    }
}

/// Tiles laid over the picture by one op.
struct Laid<'d, 'a, 'c> {
    d: &'d Draw<'a, 'c>,
    tiles: Vec<Tile>,
    stickers: Vec<Sticker>,
}

impl Laid<'_, '_, '_> {
    /// A tile whose first pixel is the frame's `at`.
    fn put(&mut self, (tile, at): Lain) {
        self.on(tile, &[[1.0, 0.0, at[0] as f64], [0.0, 1.0, at[1] as f64]], None);
    }

    fn lay(&mut self, tile: Tile, m: &Affine, shadow: Shadow) {
        self.on(tile, m, Some((shadow.offset, shadow.blur)));
    }

    fn on(&mut self, tile: Tile, m: &Affine, shadow: Option<(P2, f64)>) {
        let Some((area, warp)) = tiles::laid(self.d.cx, tile.size, m, shadow) else { return };
        self.stickers.push(Sticker { tile: Some(self.tiles.len()), area, warp: Some(warp), opacity: 1.0, inks: Vec::new() });
        self.tiles.push(tile);
    }

    fn op(self, shadow: Option<Shadow>) -> Option<Op> {
        let tiles = self.tiles.iter().map(Tile::file).collect();
        let op = Mandala { back: Back::Picture, figure: None, pose: None, tiles, stickers: self.stickers, edge: None, shadow, strength: 1.0 };
        (!op.stickers.is_empty()).then_some(Op::Mandala(op))
    }
}

// ------------------------------------------------------------------------------------------------ the eraser's ways
/// The way an eraser `width` px wide rubs a frame out: strokes along its long side, back and forth, scrubbing as it goes,
/// joined by a half turn past the edge.
fn wipe([w, h]: P2, width: f64) -> Path {
    let wide = w >= h;
    let (long, short) = if wide { (w, h) } else { (h, w) };
    let n = (short / (0.7 * width)).ceil().max(1.0);
    let (gap, wave, amp) = (short / n, 0.6 * width, 0.13 * width);
    let xs = linspace(0.0, long, ((8.0 * long / wave).ceil() as usize).max(2));
    let mut p: Path = Vec::new();
    for i in 0..n as usize {
        let mut row: Path = xs.iter().map(|x| [*x, (i as f64 + 0.5) * gap + amp * (TAU * x / wave + i as f64).sin()]).collect();
        if i % 2 == 1 {
            row.reverse();
        }
        if let Some(a) = p.last().copied() {
            let b = row[0];
            let (c, r) = ([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])], 0.5 * (b[0] - a[0]).hypot(b[1] - a[1]));
            let way = if a[0] > 0.5 * long { 1.0 } else { -1.0 };
            p.extend(linspace(0.0, PI, 12)[1..11].iter().map(|t| [c[0] + way * r * t.sin(), c[1] - r * t.cos()]));
        }
        p.extend(row);
    }
    p.into_iter().map(|[x, y]| if wide { [x - 0.5, y - 0.5] } else { [y - 0.5, x - 0.5] }).collect()
}

/// A frame cut into about `pieces` cells along its short side, their corners astray and some cut in two.
fn pieces([w, h]: P2, pieces: f64, key: [i64; 3]) -> Vec<Vec<P2>> {
    const JITTER: f64 = 0.28;
    const SPLIT: f64 = 0.35;
    let c = w.min(h) / pieces;
    let (nx, ny) = ((rint(w / c) as usize).max(1), (rint(h / c) as usize).max(1));
    let (xs, ys) = (linspace(0.0, w, nx + 1), linspace(0.0, h, ny + 1));
    let mut rng = Rng::new([key[0], 17, key[1], key[2]]);
    let off: Vec<P2> = rng.uniform_rows(-JITTER, JITTER, (nx + 1) * (ny + 1));
    let v = |j: usize, i: usize| {
        let [dx, dy] = off[j * (nx + 1) + i];
        [xs[i] + if i == 0 || i == nx { 0.0 } else { dx * (w / nx as f64) }, ys[j] + if j == 0 || j == ny { 0.0 } else { dy * (h / ny as f64) }]
    };
    let cut = rng.randoms(nx * ny);
    let way = rng.randoms(nx * ny);
    let mut out = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let [a, b, c, d] = [v(j, i), v(j, i + 1), v(j + 1, i + 1), v(j + 1, i)];
            match (cut[j * nx + i] < SPLIT, way[j * nx + i] < 0.5) {
                (false, _) => out.push(vec![a, b, c, d]),
                (true, true) => out.extend([vec![a, b, c], vec![a, c, d]]),
                (true, false) => out.extend([vec![a, b, d], vec![b, c, d]]),
            }
        }
    }
    out
}

/// How a piece flies: from its middle, the seconds after the start it leaves, px a second, degrees and radians a second, and
/// the accent of its back.
struct Flight {
    from: P2,
    leaves: f64,
    speed: P2,
    spin: f64,
    flip: f64,
    back: usize,
}

/// A flying piece: where its middle is, how it is turned and sized, and whether its back shows.
struct Pose {
    at: P2,
    turn: f64,
    scale: P2,
    back: bool,
}

/// The nearer the middle of the blow, the sooner a piece leaves.
fn flights(pieces: &[Vec<P2>], centre: P2, short: f64, dur: f64, key: [i64; 3]) -> Vec<Flight> {
    const WAVE: f64 = 0.42;
    const LAG: f64 = 0.06;
    const UP: f64 = 0.55;
    let mid: Vec<P2> = pieces.iter().map(|p| np::mean_rows(p)).collect();
    let off: Vec<P2> = mid.iter().map(|c| [c[0] - centre[0], c[1] - centre[1]]).collect();
    let far: Vec<f64> = off.iter().map(|o| o[0].hypot(o[1])).collect();
    let most = far.iter().copied().fold(1.0, f64::max);
    let n = pieces.len();
    let mut rng = Rng::new([key[0], 23, key[1], key[2]]);
    let (turn, any) = (rng.uniforms(-0.4, 0.4, n), rng.uniforms(0.0, TAU, n));
    let speed = rng.uniforms(0.9, 1.8, n);
    let lag = rng.uniforms(0.0, LAG, n);
    let spin = rng.uniforms(180.0, 540.0, n);
    let way = rng.integers_n(0, 2, n);
    let flip = rng.uniforms(5.0, 10.0, n);
    let back = rng.integers_n(0, ACCENTS.len() as i64, n);
    (0..n).map(|i| {
        let still = far[i] < 1e-6;
        let a = off[i][1].atan2(if still { 1.0 } else { off[i][0] }) + turn[i] + if still { any[i] } else { 0.0 };
        let v = speed[i] * short / dur;
        Flight {
            from: mid[i],
            leaves: (WAVE * far[i] / most + lag[i]) * dur,
            speed: [v * a.cos(), v * a.sin() - UP * v],
            spin: spin[i] * if way[i] == 0 { -1.0 } else { 1.0 },
            flip: flip[i],
            back: back[i] as usize,
        }
    }).collect()
}

impl Flight {
    /// Where it is `s` seconds after it left, `u` of the way through the eraser; None: it is gone.
    fn at(&self, s: f64, u: f64, short: f64, dur: f64) -> Option<Pose> {
        const SHRINK: f64 = 0.38;
        const LIFT: f64 = 0.18;
        const GRAVITY: f64 = 2.6;
        let g = 1.0 - Ease::In.at(clamp01((u - (1.0 - SHRINK)) / SHRINK));
        if s < 0.0 || g <= 0.0 {
            return None;
        }
        let lift = (1.0 + LIFT * Ease::Out.at((s / 0.08).min(1.0))) * g;
        let f = (self.flip * s).cos();
        Some(Pose {
            at: [self.from[0] + self.speed[0] * s, self.from[1] + self.speed[1] * s + 0.5 * GRAVITY * short / (dur * dur) * s * s],
            turn: self.spin * s,
            scale: [lift * f, lift],
            back: f < 0.0,
        })
    }
}

// ------------------------------------------------------------------------------------------------ drawing
/// A part of a drawing, in units: filled, or a line so wide (`true`: closed).
struct Part {
    color: Rgb,
    points: Vec<P2>,
    line: Option<(f64, bool)>,
}

fn fill(color: Rgb, points: impl Into<Vec<P2>>) -> Part {
    Part { color, points: points.into(), line: None }
}

fn line(color: Rgb, points: impl Into<Vec<P2>>, width: f64) -> Part {
    Part { color, points: points.into(), line: Some((width, false)) }
}

/// A drawing: its premultiplied pixels, and the px its unit (0, 0) lies on.
struct Art {
    size: [usize; 2],
    px: Vec<[f32; 4]>,
    from: P2,
}

/// `parts` painted in order, `scale` px a unit, at `SUPER` times the size and shrunk, a line `outline` px wide round the whole.
fn painted(parts: &[Part], scale: f64, outline: f64, ink: Rgb) -> Art {
    const SUPER: usize = 4;
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in parts {
        let half = p.line.map_or(0.0, |l| 0.5 * l.0);
        for i in 0..2 {
            lo[i] = p.points.iter().fold(lo[i], |m, q| m.min(q[i] - half));
            hi[i] = p.points.iter().fold(hi[i], |m, q| m.max(q[i] + half));
        }
    }
    let m = (outline + 2.0) / scale;
    let (lo, hi) = (lo.map(|v| v - m), hi.map(|v| v + m));
    let size = [0, 1].map(|i| ((hi[i] - lo[i]) * scale).ceil() as usize);
    let (w, h) = (size[0] * SUPER, size[1] * SUPER);
    let k = scale * SUPER as f64;
    let mut big = vec![[0.0f32; 4]; w * h];
    let mut cov = Plane::new(w, h);
    for p in parts {
        let mut q: Vec<[i32; 2]> = p.points.iter().map(|q| [0, 1].map(|i| lettering::q16((q[i] - lo[i]) * k))).collect();
        cov.data.fill(0);
        match p.line {
            None => cov.fill(&q),
            Some((width, closed)) => {
                if closed {
                    q.insert(0, q[q.len() - 1]);
                }
                cov.line(&q, (rint(width * k) as i64).max(1));
            }
        }
        let c = f32s(p.color);
        for (o, v) in big.iter_mut().zip(&cov.data).filter(|p| *p.1 > 0) {
            let v = f32::from(*v) / 255.0;
            (0..3).for_each(|i| o[i] = o[i] * (1.0 - v) + c[i] * v);
            o[3] += (1.0 - o[3]) * v;
        }
    }
    let share = 1.0 / (SUPER * SUPER) as f32;
    let mut px = vec![[0.0f32; 4]; size[0] * size[1]];
    for (i, v) in big.iter().enumerate() {
        let o = &mut px[i / w / SUPER * size[0] + i % w / SUPER];
        (0..4).for_each(|c| o[c] += v[c] * share);
    }
    if outline > 0.0 {
        let a: Vec<f32> = px.iter().map(|p| p[3].clamp(0.0, 1.0)).collect();
        let c = f32s(ink);
        for (p, ring) in px.iter_mut().zip(tiles::grow(&a, size[0], outline)) {
            let a = p[3].clamp(0.0, 1.0);
            (0..3).for_each(|i| p[i] += c[i] * (ring * (1.0 - a)));
            p[3] = a + ring - a * ring;
        }
    }
    for p in &mut px {
        (0..3).for_each(|i| p[i] = p[i].clamp(0.0, 1.0).min(p[3]));
    }
    Art { size, px, from: lo.map(|v| (-v * k + 0.5) / SUPER as f64 - 0.5) }
}

/// Part of the frame being painted: a premultiplied colour and its coverage a pixel.
struct Canvas {
    area: [i64; 4],
    px: Vec<[f32; 4]>,
}

impl Canvas {
    fn new(area: [i64; 4], ground: Option<Rgb>) -> Canvas {
        let c = ground.map_or([0.0; 4], |c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]);
        Canvas { area, px: vec![c; ((area[2] - area[0]) * (area[3] - area[1])) as usize] }
    }

    fn wide(&self) -> usize {
        (self.area[2] - self.area[0]) as usize
    }

    /// `color` over it where `cover` (of a pixel of the frame) is.
    fn over(&mut self, color: Rgb, cover: impl Fn(f32, f32) -> f32 + Sync) {
        let (c, w, [x0, y0, ..]) = (f32s(color), self.wide(), self.area);
        self.px.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            for (x, p) in row.iter_mut().enumerate() {
                let a = cover((x0 + x as i64) as f32, (y0 + y as i64) as f32);
                if a > 0.0 {
                    (0..3).for_each(|i| p[i] = p[i] * (1.0 - a) + c[i] * a);
                    p[3] = p[3] * (1.0 - a) + a;
                }
            }
        });
    }

    /// A drawing over it, its first pixel at `at` of its own.
    fn lay(&mut self, art: &Art, at: P2) {
        let w = self.wide();
        let [aw, ah] = art.size.map(|n| n as i64);
        let of = |x: i64, y: i64| if x < 0 || y < 0 || x >= aw || y >= ah { [0.0; 4] } else { art.px[(y * aw + x) as usize] };
        for (i, p) in self.px.iter_mut().enumerate() {
            let q = [(i % w) as f64 - at[0], (i / w) as f64 - at[1]];
            let (x, y) = (q[0].floor(), q[1].floor());
            let (u, v) = ((q[0] - x) as f32, (q[1] - y) as f32);
            let (x, y) = (x as i64, y as i64);
            let four = [of(x, y), of(x + 1, y), of(x, y + 1), of(x + 1, y + 1)];
            let s: [f32; 4] = std::array::from_fn(|c| {
                (four[0][c] * (1.0 - u) + four[1][c] * u) * (1.0 - v) + (four[2][c] * (1.0 - u) + four[3][c] * u) * v
            });
            (0..3).for_each(|c| p[c] = p[c] * (1.0 - s[3]) + s[c]);
        }
    }

    fn part(&self, [x0, y0, x1, y1]: [i64; 4]) -> Canvas {
        let w = self.wide();
        Canvas { area: [x0, y0, x1, y1], px: (y0..y1).flat_map(|y| &self.px[y as usize * w + x0 as usize..y as usize * w + x1 as usize]).copied().collect() }
    }
}

/// A box's edges, its pixels' middles at whole numbers.
fn edges(b: Area) -> Area {
    b.map(|v| v - 0.5)
}

/// The whole pixels round a box, `room` px more each way.
fn cell(b: Area, room: f64) -> [i64; 4] {
    [(b[0] - room).floor() as i64, (b[1] - room).floor() as i64, (b[2] + room).ceil() as i64 + 1, (b[3] + room).ceil() as i64 + 1]
}

/// How far a pixel is from a box with round corners, less inside.
fn rounded(x: f32, y: f32, [x0, y0, x1, y1]: Area, r: f64) -> f32 {
    let (hx, hy) = (0.5 * (x1 - x0), 0.5 * (y1 - y0));
    let r = r.min(hx).min(hy);
    let qx = (x - (0.5 * (x0 + x1)) as f32).abs() - (hx - r) as f32;
    let qy = (y - (0.5 * (y0 + y1)) as f32).abs() - (hy - r) as f32;
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r as f32
}

/// How much of a pixel `d` px out of a shape it covers.
fn within(d: f32) -> f32 {
    (0.5 - d).clamp(0.0, 1.0)
}

fn mix(a: Rgb, b: Rgb, k: f64) -> Rgb {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k)
}

/// Points turned `angle` degrees counter-clockwise on screen.
fn turned(p: &[P2], angle: f64) -> Vec<P2> {
    let (s, c) = angle.to_radians().sin_cos();
    p.iter().map(|[x, y]| [x * c + y * s, -x * s + y * c]).collect()
}

/// Places along an axis `angle` degrees counter-clockwise on screen: so far along it, so many half widths across.
fn axis(angle: f64, half: f64) -> impl Fn(f64, f64) -> P2 {
    let (s, c) = angle.to_radians().sin_cos();
    move |along, across| [along * c + across * half * s, -along * s + across * half * c]
}

fn round_box([x0, y0, x1, y1]: Area, r: f64) -> Vec<P2> {
    let r = r.min(0.5 * (x1 - x0)).min(0.5 * (y1 - y0)).max(0.0);
    let corner = |(c, from): (P2, f64)| linspace(0.0, 90.0, 8).into_iter().map(move |a| {
        let a = (from + a).to_radians();
        [c[0] + r * a.cos(), c[1] + r * a.sin()]
    });
    [([x1 - r, y0 + r], -90.0), ([x1 - r, y1 - r], 0.0), ([x0 + r, y1 - r], 90.0), ([x0 + r, y0 + r], 180.0)].into_iter().flat_map(corner).collect()
}

/// All that is `r` or less from the line between two places.
fn stadium(a: P2, b: P2, r: f64) -> Vec<P2> {
    let way = (b[1] - a[1]).atan2(b[0] - a[0]);
    let half = |c: P2, from: f64| linspace(0.0, PI, 12).into_iter().map(move |t| [c[0] + r * (from + t).cos(), c[1] + r * (from + t).sin()]);
    half(b, way - 0.5 * PI).chain(half(a, way + 0.5 * PI)).collect()
}

fn ellipse(c: P2, r: P2) -> Vec<P2> {
    linspace_open(0.0, TAU, 40).into_iter().map(|a| [c[0] + r[0] * a.cos(), c[1] + r[1] * a.sin()]).collect()
}

/// A closed curve through the points, `n` a span.
fn smooth(p: &[P2], n: usize) -> Vec<P2> {
    let k = p.len();
    let us = linspace_open(0.0, 1.0, n);
    (0..k).flat_map(|i| {
        let [a, b, c, d] = [p[(i + k - 1) % k], p[i], p[(i + 1) % k], p[(i + 2) % k]];
        us.iter().map(move |u| std::array::from_fn(|j| {
            0.5 * (2.0 * b[j] + (c[j] - a[j]) * u + (2.0 * a[j] - 5.0 * b[j] + 4.0 * c[j] - d[j]) * u * u
                   + (-a[j] + 3.0 * b[j] - 3.0 * c[j] + d[j]) * u * u * u)
        })).collect::<Vec<_>>()
    }).collect()
}
