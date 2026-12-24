//! A frame of the paint program in its pixel style: the canvas and what is painted on it, the blocks an eraser carries it
//! off in, the window round it and the glove.

use std::f64::consts::{PI, TAU};

use anyhow::Result;
use mk_base::np::rint;
use mk_base::rng::Rng;
use mk_base::tween::{Ease, clamp01};
use mkr_post::fx::{Op, paintapp as post};

use super::paintapp::{Brush, Eraser, Paintapp, Pencil, Stamps, State};
use super::paintpen::{self as art, CHECKER, Inks, Look, Mapped, PLAIN, Pen, ROWS, Xf, filled, lined};
use super::paintplan::{self as plan, Layout, Made, Path, SPARKLE, Stood, along, copies, in_force};
use super::parts::{Rgb, carried};
use super::run::round;
use super::{Center, FrameFx, Fx, f32s, sheet, tiles};

type P2 = [f64; 2];

/// Where a tool is wanted: a place, the way it goes, or nowhere (it is only in hand).
enum Place {
    At(P2),
    Way(Path),
    None,
}

/// What the glove does through a film.
pub struct Hand {
    stops: Vec<(f64, P2)>,
    ways: Vec<(f64, f64, Path)>,
    clicks: Vec<f64>,
    tools: Vec<(f64, Option<&'static str>)>,
}

/// The band an eraser that sweeps clears, short sides.
const SWEEP: f64 = 0.075;

fn known(tool: &str) -> Option<&'static str> {
    plan::TOOLS.into_iter().find(|t| *t == tool)
}

fn sweep_height(lay: &Layout) -> f64 {
    lay.cell.max(rint(SWEEP * lay.size[0].min(lay.size[1]) / lay.cell) * lay.cell)
}

fn sweep_way(lay: &Layout) -> Path {
    let [x0, y0, x1, y1] = lay.canvas;
    let h = sweep_height(lay);
    let n = (((y1 - y0) / h).ceil() as usize).max(1);
    (0..n).flat_map(|i| {
        let y = (y0 + (i as f64 + 0.5) * h).min(y1 - 0.5 * h);
        if i.is_multiple_of(2) { [[x0, y], [x1, y]] } else { [[x1, y], [x0, y]] }
    }).collect()
}

fn pencil_way(p: &Pencil, [w, h]: P2) -> Path {
    let short = w.min(h);
    if let Some(pts) = &p.points {
        let line: Path = pts.iter().map(|[x, y]| [x * w, y * h]).collect();
        return plan::wobbled(plan::dense(&line, 200), p.wobble * short, p.seed);
    }
    let line = plan::wobbled(plan::stroke(p.shape.as_deref().unwrap_or_default(), 200), p.wobble, p.seed);
    let (s, c) = p.angle.to_radians().sin_cos();
    let k = p.size * short;
    line.into_iter().map(|[x, y]| [(x * c - y * s) * k + p.at[0] * w, (x * s + y * c) * k + p.at[1] * h]).collect()
}

impl Hand {
    pub fn new(cx: &FrameFx, fx: &Fx, app: &Paintapp, st: &State, lay: &Layout) -> Result<Hand> {
        /// Seconds the glove takes to fetch a tool.
        const FETCH: f64 = 0.45;
        let size = lay.size;
        let share = |p: P2| Place::At([p[0] * size[0], p[1] * size[1]]);
        // from, to, the tool, where, whether it clicks
        let mut acts: Vec<(f64, f64, Option<&'static str>, Place, bool)> = Vec::new();
        for it in &st.items {
            acts.push(match it.kind {
                Made::Stamp => (it.t, it.t, known("stamp"), Place::At(app.spot(lay, it.j)), true),
                Made::Fill => (it.t, it.t, known("bucket"), Place::At(seed(cx, fx, app, it.j, round(it.t * cx.fps) + cx.frame0)?), true),
            });
        }
        acts.extend(st.times.undo.iter().map(|t| (*t, *t, known("undo"), Place::At(lay.tool("undo")), true)));
        for e in &app.eraser {
            let [x0, y0, x1, y1] = lay.canvas;
            match e.mode.as_str() {
                "boom" => acts.push((e.at - e.fuse, e.at - e.fuse, known("firecracker"), share(e.center), true)),
                "sweep" => acts.push((e.at, e.at + e.dur, known("eraser"), Place::Way(sweep_way(lay)), false)),
                "van" => acts.push((e.at - 0.05, e.at - 0.05, known("van"), Place::At([0.5 * (x0 + x1), 0.62 * y0 + 0.38 * y1]), true)),
                _ => {}
            }
        }
        acts.extend(app.pencil.iter().map(|p| (p.t, p.t + p.dur, known("pencil"), Place::Way(pencil_way(p, size)), false)));
        acts.extend(app.brush.iter().map(|b| (b.from, b.from, known("brush"), Place::None, false)));
        let keys = app.cursor.iter().flat_map(|c| &c.keys);
        acts.extend(keys.map(|k| (k.t, k.t, k.tool.as_deref().and_then(known), share(k.at), k.click)));
        acts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut on = Hand { stops: vec![(fx.from, lay.home)], ways: Vec::new(), clicks: Vec::new(), tools: vec![(f64::NEG_INFINITY, known("pencil"))] };
        let (mut tool, mut prev) = (known("pencil"), fx.from);
        for (a, z, need, place, click) in acts {
            if let Some(name) = need.filter(|_| need != tool) {
                let room = a - prev;
                let mut at = a;
                if room >= 0.3 && app.chrome.is_some() {
                    at = a - FETCH.min(0.5 * room);
                    on.stops.push((at, lay.tool(name)));
                    on.clicks.push(at);
                }
                on.tools.push((at, need));
                tool = need;
            }
            match place {
                Place::None => {
                    prev = prev.max(z);
                    continue;
                }
                Place::At(p) => on.stops.push((a, p)),
                Place::Way(w) => {
                    on.stops.extend([(a, along(&w, 0.0)), (z, along(&w, 1.0))]);
                    on.ways.push((a, z, w));
                }
            }
            if click {
                on.clicks.push(a);
            }
            if need == known("firecracker") {
                // lit, it is let go of
                on.stops.push((a + 0.25, lay.home));
                on.tools.push((a + 0.05, None));
                tool = None;
            }
            prev = prev.max(z);
        }
        on.stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        on.clicks.sort_by(f64::total_cmp);
        on.tools.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        Ok(on)
    }

    fn at(&self, t: f64, travel: f64) -> Option<P2> {
        let way = self.ways.iter().find(|(a, z, _)| (*a..=*z).contains(&t));
        way.map(|(a, z, w)| along(w, (t - a) / (z - a))).or_else(|| plan::glide(&self.stops, t, travel))
    }
}

/// Where the `j`th fill is poured, px.
pub fn seed(cx: &FrameFx, fx: &Fx, app: &Paintapp, j: usize, frame: i64) -> Result<P2> {
    let Some(b) = &app.bucket else { return Ok([0.0; 2]) };
    match &b.at[j % b.at.len()] {
        Center::Frame { at } => Ok(cx.place(*at)),
        Center::Point { .. } => Ok(point(cx, fx, app, &format!("b{}", j % b.at.len()), frame)?),
    }
}

/// The scene point of the entry named by `tail`, px.
fn point(cx: &FrameFx, fx: &Fx, app: &Paintapp, tail: &str, frame: i64) -> Result<P2> {
    let i = app.tails(fx).iter().position(|t| t == tail).ok_or_else(|| anyhow::anyhow!("{}: no point {tail}", fx.what()))?;
    Ok(cx.point(fx, i, frame)?.0)
}

/// What a frame is drawn with.
struct Draw<'c, 'a> {
    cx: &'c FrameFx<'a>,
    fx: &'c Fx,
    app: &'c Paintapp,
    st: &'c State,
    lay: &'c Layout,
    hand: &'c Hand,
    p: &'c Inks,
    pen: Pen,
    t: f64,
    frame: i64,
    tiles: Vec<post::TileFile>,
}

/// A disc of the frame kept clear: its middle and radius, px.
type Clear = (P2, f64);

pub fn draw(cx: &FrameFx, fx: &Fx, app: &Paintapp, st: &State, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
    let (Some((lay, hand)), Some(p)) = (st.grid(cx, fx, app)?, &app.pix) else { return Ok(false) };
    let mut d = Draw { cx, fx, app, st, lay, hand, p, pen: Pen::new(lay.cell), t: cx.t(frame), frame, tiles: Vec::new() };
    out.push(Op::Paintapp(d.draw()?));
    Ok(true)
}

impl Draw<'_, '_> {
    fn short(&self) -> f64 {
        self.lay.size[0].min(self.lay.size[1])
    }

    fn rng(&self, what: i64, e: &Eraser) -> Rng {
        Rng::new([self.app.seed, self.fx.index as i64, what, e.frame])
    }

    fn take(&mut self) -> Vec<[f32; 32]> {
        std::mem::take(&mut self.pen.out)
    }

    fn draw(&mut self) -> Result<post::Paintapp> {
        let (app, t, frame, [w, h], c) = (self.app, self.t, self.frame, self.lay.size, self.lay.cell);
        let window = app.window(t);
        let canvas = if window.is_some() { self.lay.canvas } else { [0.0, 0.0, w, h] };
        let base = self.base(app.shrunk(t), canvas);
        let fills = self.fills()?;
        if let Some(b) = &base {
            let r = b.0;
            self.pen.rect([r[0] - c, r[1] - c, r[2] + c, r[3] + c], Look { line: Some(self.p.text), ..PLAIN });
        }
        self.paint()?;
        let paint = self.take();
        let held = app.eraser.iter().rfind(|e| matches!(e.mode.as_str(), "boom" | "van" | "mixer") && (e.frame - 1..e.frame + e.frames).contains(&frame));
        let (mut under, mut over, mut rest, mut kept) = (Vec::new(), Vec::new(), None, None);
        if let Some(e) = held {
            let key = format!("paintapp{}-{}", self.fx.index, e.frame);
            let of = e.frame - 1;
            if frame >= e.frame {
                let u = (frame - e.frame) as f64 / e.frames as f64;
                let clear = self.clear(e, frame);
                rest = match e.mode.as_str() {
                    "boom" => Some(self.boom(e, u, clear)),
                    "mixer" => Some(self.mixer(e, u, clear)?),
                    _ => {
                        self.van(e, u);
                        None
                    }
                };
                *(if e.chrome { &mut over } else { &mut under }) = self.take();
                kept = Some(post::Held { key, of, hold: false, after: -2 });
            } else {
                kept = Some(post::Held { key, of, hold: true, after: if e.chrome { 2 } else { 0 } });
            }
        }
        if let Some(v) = window.filter(|v| *v > 0.0) {
            self.window(v);
        }
        let frame_of_it = self.take();
        for e in app.eraser.iter().filter(|e| e.stays > 0 && frame >= e.frame) {
            let landed = (e.frame + round((0.08 + STAY_FLY) * self.cx.fps)).min(self.fx.f1 - 1);
            let (land, now) = (self.clear(e, landed), self.clear(e, frame));
            self.stays(e, (frame - e.frame + 1) as f64 / self.cx.fps, land, now);
        }
        let blown = window.is_some_and(|v| v <= 0.0) && app.eraser.iter().any(|e| e.chrome && matches!(e.mode.as_str(), "boom" | "van") && e.at <= t);
        if !blown {
            self.glove();
        }
        let top = self.take();
        let mut layers = [paint, under, frame_of_it, over, top].map(|shapes| post::Layer { shapes, rest: None });
        if let (Some(r), Some(e)) = (rest, held) {
            layers[if e.chrome { 3 } else { 1 }].rest = Some(r);
        }
        Ok(post::Paintapp {
            cell: c as u32,
            base: base.map(|(r, canvas)| post::Base {
                rect: f32s(r),
                canvas: f32s(canvas),
                back: f32s(self.p.base),
                shadow: f32s(self.p.text),
                offset: 1.0,
            }),
            fills,
            layers: layers.into(),
            verts: std::mem::take(&mut self.pen.verts),
            tiles: std::mem::take(&mut self.tiles),
            held: kept,
        })
    }

    /// Where the picture lies, `s` times its size, on the canvas.
    fn base(&self, s: f64, canvas: [f64; 4]) -> Option<([f64; 4], [f64; 4])> {
        if s >= 0.999 {
            return None;
        }
        let ([w, h], [x0, y0, x1, y1]) = (self.lay.size, canvas);
        let fit = ((x1 - x0) / w).min((y1 - y0) / h);
        let k = clamp01((1.0 - s) / (1.0 - fit).max(1e-6));
        let mx = 0.5 * w + (0.5 * (x0 + x1) - 0.5 * w) * k;
        let my = 0.5 * h + (0.5 * (y0 + y1) - 0.5 * h) * k;
        let r = [mx - 0.5 * s * w, my - 0.5 * s * h, mx + 0.5 * s * w, my + 0.5 * s * h].map(|v| self.pen.snap(v));
        Some((r, canvas))
    }

    fn fills(&self) -> Result<Vec<post::Fill>> {
        const PATTERNS: [&str; 6] = ["flat", "checks", "stripes", "dots", "bricks", "stars"];
        let Some(b) = &self.app.bucket else { return Ok(Vec::new()) };
        let cells = self.lay.size.map(|v| (v / self.lay.cell).ceil());
        let mut out = Vec::new();
        for it in self.st.items.iter().filter(|i| i.kind == Made::Fill) {
            let Some((spread, alpha)) = self.app.filled(it, self.t).filter(|(s, a)| *s > 0.0 && *a > 0.0) else { continue };
            let at = seed(self.cx, self.fx, self.app, it.j, self.frame)?;
            out.push(post::Fill {
                seed: [0, 1].map(|i| (at[i] / self.lay.cell).floor().max(0.0).min(cells[i] - 1.0) as u32),
                tol: b.tolerance as f32,
                radius: (spread * (cells[0] + cells[1])) as f32,
                opacity: alpha as f32,
                pattern: PATTERNS.iter().position(|p| *p == b.pattern).unwrap_or(0) as u32,
                k: b.cells,
                first: f32s(self.app.fill_colour(it.j)),
                second: (b.pattern != "flat").then(|| f32s(b.ground.unwrap_or_default())),
                rounds: 6,
            });
        }
        Ok(out)
    }

    /// All that is painted on the canvas, in turn.
    fn paint(&mut self) -> Result<()> {
        enum Todo<'x> {
            Stamp(&'x plan::Item),
            Pencil(&'x Pencil),
            Sweep(&'x Eraser),
            Cracker(&'x Eraser),
        }
        let (app, t) = (self.app, self.t);
        let mut todo: Vec<(f64, Todo)> = self.st.items.iter().filter(|i| i.kind == Made::Stamp).map(|i| (i.t, Todo::Stamp(i))).collect();
        todo.extend(app.pencil.iter().map(|p| (p.t, Todo::Pencil(p))));
        for e in &app.eraser {
            match e.mode.as_str() {
                "sweep" => todo.push((e.at, Todo::Sweep(e))),
                "boom" => todo.push((e.at - e.fuse, Todo::Cracker(e))),
                _ => {}
            }
        }
        todo.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, x) in todo.into_iter().filter(|(from, _)| t >= *from) {
            match x {
                Todo::Stamp(it) => {
                    if let (Some(s), Some(st)) = (app.stood(it, t).filter(|s| s.scale > 0.001 && s.alpha > 0.0), &app.stamps) {
                        self.stamp(st, it.j, &s)?;
                    }
                }
                Todo::Pencil(p) => {
                    let gone = app.eraser.iter().any(|e| matches!(e.mode.as_str(), "boom" | "van") && p.t < e.at && e.at <= t);
                    if !gone {
                        let way = plan::upto(&pencil_way(p, self.lay.size), (t - p.t) / p.dur);
                        self.pen.line(&way, 0.5 * p.width * self.lay.cell, filled(p.color));
                    }
                }
                Todo::Sweep(e) => self.sweep(e),
                Todo::Cracker(e) if t < e.at => self.cracker(e),
                Todo::Cracker(_) => {}
            }
        }
        for (j, b) in app.brush.iter().enumerate() {
            self.brush(j, b)?;
        }
        Ok(())
    }

    fn stamp(&mut self, st: &Stamps, j: usize, s: &Stood) -> Result<()> {
        let short = self.short();
        let at = self.app.spot(self.lay, j);
        let at = [0, 1].map(|i| at[i] + st.scroll[i] * short * s.age);
        let size = st.size * short;
        let key = [self.app.seed, self.fx.index as i64];
        let own = Rng::new([key[0], key[1], 3, j as i64]).uniform(-1.0, 1.0) * st.angle;
        let turns = st.turn.as_deref().unwrap_or(&[0.0]);
        let turn = (-(own + s.turn + turns[j % turns.len()])).to_radians();
        let places = match self.st.double(self.app, self.lay).filter(|d| d.0 == j) {
            Some((_, times, how)) => self.copies(times, &how, at, size * s.scale),
            None => vec![(at, size * s.scale)],
        };
        let ink = st.color.as_ref().map_or([0.0; 3], |c| c[j % c.len()]);
        for (q, sz) in places {
            let q = q.map(|v| self.pen.snap(v));
            if let Some(names) = &st.shape {
                let name = &names[j % names.len()];
                let full = name != "arrow" || st.lit.is_none_or(|l| s.age < l);
                art::shape(&mut Xf::new(&mut self.pen, q, sz, turn), self.p, name, full.then_some(ink), s.alpha, true, j % 2 == 1);
            } else {
                self.sprite(st, j, q, sz / size, turn, s.alpha)?;
            }
        }
        let c = self.lay.cell;
        let mid = at.map(|v| self.pen.snap(v));
        for k in plan::sparkles(key, j, s.age).into_iter().filter(|_| st.sparkle) {
            let r = k.size * size;
            if r < c || k.alpha <= 0.0 {
                continue;
            }
            let q = [0, 1].map(|i| self.pen.snap(mid[i] + k.at[i] * size));
            let look = Look { alpha: k.alpha, ..filled(self.p.accent(k.accent)) };
            self.pen.cuboid(q, [r, 0.5 * c], look);
            self.pen.cuboid(q, [0.5 * c, r], look);
        }
        Ok(())
    }

    /// The copies of a stamp that doubles, each flying out of the one it is made from.
    fn copies(&self, times: &[f64], how: &plan::Doubling, spot: P2, size: f64) -> Vec<(P2, f64)> {
        let (n, fly) = copies(times, self.t);
        if self.t < times[0] - plan::FLIES {
            return vec![(spot, size)];
        }
        let [x0, y0, x1, y1] = self.lay.canvas;
        let (cw, ch) = ((x1 - x0) / how.cols as f64, (y1 - y0) / how.rows as f64);
        let last = 0.9 * cw.min(ch);
        let all = (1u64 << times.len()) as f64;
        let place = |i: usize| {
            let [a, b] = how.order[i];
            [x0 + (((a + how.first[0]) % how.cols) as f64 + 0.5) * cw, y0 + (((b + how.first[1]) % how.rows) as f64 + 0.5) * ch]
        };
        let sized = |m: usize| last.max(size.min(last * (all / m as f64).sqrt()));
        let prev = (n / 2).max(1);
        let sz = sized(prev) + (sized(n) - sized(prev)) * fly;
        let between = |a: P2, b: P2| [0, 1].map(|i| a[i] + (b[i] - a[i]) * fly);
        (0..n).map(|i| {
            let mut q = place(i);
            if i == 0 && n == 2 && self.t < times[0] {
                q = between(spot, q);
            }
            if i >= prev {
                q = between(place(i - prev), q);
            }
            (q, sz * if i >= prev { 0.6 + 0.4 * fly } else { 1.0 })
        }).collect()
    }

    fn sprite(&mut self, st: &Stamps, j: usize, at: P2, scale: f64, turn: f64, alpha: f64) -> Result<()> {
        let files = &self.st.files;
        let n = files.len();
        let order = Rng::new([self.app.seed, self.fx.index as i64, 5, (j / n) as i64]).permutation(n);
        let rim = st.edge.as_ref().map_or(0.0, |e| e.width * self.cx.px);
        let made = tiles::sprite(self.cx, &files[order[j % n]], st.size * self.short(), rim, self.st.face.as_ref())?;
        let k = self.tiles.iter().position(|t| t.rgba == made.rgba).unwrap_or(self.tiles.len());
        let first: u32 = self.tiles[..k].iter().map(|t| t.size[0] * t.size[1]).sum();
        let [tw, th] = made.size.map(f64::from);
        if k == self.tiles.len() {
            self.tiles.push(post::TileFile { rgba: made.rgba, size: made.size });
        }
        let s = scale.max(1e-3);
        let (sn, cs) = turn.sin_cos();
        let [x, y] = at;
        let map = [[cs / s, sn / s, 0.5 * tw - (cs * x + sn * y) / s], [-sn / s, cs / s, 0.5 * th - (-sn * x + cs * y) / s]];
        let r = 0.5 * tw.hypot(th) * s + 2.0 * self.lay.cell;
        self.pen.mapped(Mapped {
            kind: 4,
            map,
            of: [tw, th],
            alpha,
            line: Some(self.p.text),
            area: [x - r, y - r, x + r, y + r],
            part: [0.0; 4],
            first: f64::from(first),
        });
        Ok(())
    }

    fn sweep(&mut self, e: &Eraser) {
        let [x0, y0, x1, y1] = self.lay.canvas;
        let h = sweep_height(self.lay);
        let n = sweep_way(self.lay).len() / 2;
        let done = clamp01((self.t - e.at) / e.dur) * n as f64;
        let i = done as usize;
        let top = y0 + i as f64 * h;
        let base = filled(self.p.base);
        if i > 0 {
            self.pen.rect([x0, y0, x1, top.min(y1)], base);
        }
        if i < n {
            let f = done - i as f64;
            let (a, b) = if i.is_multiple_of(2) { (x0, x0 + f * (x1 - x0)) } else { (x1 - f * (x1 - x0), x1) };
            if b - a > 0.0 {
                self.pen.rect([self.pen.snap(a), top, self.pen.snap(b), (y0 + (i + 1) as f64 * h).min(y1)], base);
            }
        }
    }

    /// The firecracker on the canvas, its fuse burning down.
    fn cracker(&mut self, e: &Eraser) {
        const SPARKS: usize = 14;
        let (short, c, p, [w, h]) = (self.short(), self.lay.cell, self.p, self.lay.size);
        let at = [e.center[0] * w, e.center[1] * h].map(|v| self.pen.snap(v));
        let u = clamp01((self.t - (e.at - e.fuse)) / e.fuse.max(1e-6));
        let mut xf = Xf::new(&mut self.pen, at, 0.1 * short, 0.0);
        xf.over_shadow(p.text, |x| {
            x.cuboid([0.0, 0.0], [0.16, 0.5], Look { round: 0.04, ..art::paper(p) });
            x.cuboid([0.0, -0.5], [0.18, 0.05], lined(p.muted, p.text));
        });
        let fuse = plan::upto(&plan::dense(&[[0.0, -0.55], [0.06, -0.72], [0.2, -0.8], [0.3, -0.92]], 30), (1.0 - u).max(0.05));
        xf.line(&fuse, 0.0, p.text, 1.0);
        let tip = xf.p(fuse[fuse.len() - 1]);
        let mut rng = Rng::new([self.frame, 61]);
        for k in 0..SPARKS {
            let age = (k as f64 + rng.uniform(0.0, 1.0)) / SPARKS as f64 * 0.25;
            let a = rng.uniform(0.0, TAU);
            let r = age * short * rng.uniform(0.25, 0.6);
            let q = [tip[0] + r * a.cos(), tip[1] + r * a.sin() - 0.3 * r + 2.0 * short * age * age].map(|v| self.pen.snap(v));
            self.pen.cuboid(q, [0.5 * c; 2], filled([p.gold, p.love, p.rose, p.gold][k % 4]));
        }
        let q = tip.map(|v| self.pen.snap(v));
        self.pen.cuboid(q, [c; 2], filled(p.gold));
    }

    /// What a brush leaves behind it: stars, bubbles that rise, or drips.
    fn brush(&mut self, j: usize, b: &Brush) -> Result<()> {
        if self.t < b.from {
            return Ok(());
        }
        let (short, c, fps, [w, h]) = (self.short(), self.lay.cell, self.cx.fps, self.lay.size);
        let every = match b.kind.as_str() {
            "stars" => 4,
            "bubbles" => 6,
            _ => 5,
        };
        for k in (0..=(b.life * fps) as i64).rev() {
            let g = self.frame - k;
            let tg = self.cx.t(g);
            if tg < b.from || tg > b.to || g.rem_euclid(every) != 0 {
                continue;
            }
            let at = match &b.at {
                Center::Frame { at } => [at[0] * w, at[1] * h],
                Center::Point { .. } => {
                    // a frame the point is not seen on has no mark
                    let Ok(q) = point(self.cx, self.fx, self.app, &format!("w{j}"), g) else { continue };
                    match b.sheet.as_deref().and_then(|s| sheet::named(self.cx, s)) {
                        None => q,
                        Some((s, body)) => {
                            let m = body.carry(self.cx, s, g as f64, tg)?;
                            carried(&m, q)
                        }
                    }
                }
            };
            let age = k as f64 / fps;
            let u = age / b.life;
            let ink = b.color[g.div_euclid(every) as usize % b.color.len()];
            let [x, y] = at.map(|v| self.pen.snap(v));
            match b.kind.as_str() {
                "stars" => {
                    let mut xf = Xf::new(&mut self.pen, [x, y], 0.075 * short * (1.0 - 0.6 * u), 0.3 * g as f64);
                    art::shape(&mut xf, self.p, "star", Some(ink), 1.0, false, false);
                }
                "bubbles" => {
                    let r = 0.02 * short * (1.0 + 1.5 * u);
                    let y = self.pen.snap(y - 0.08 * short * age);
                    self.pen.oval([x, y], [r, r], Look { line: Some(ink), ..PLAIN });
                }
                _ => {
                    let foot = self.pen.snap(y + 0.12 * short * u * u);
                    self.pen.bar([x, y], [x, foot], 0.6 * c, filled(ink));
                    self.pen.oval([x, foot], [c, 1.4 * c], filled(ink));
                }
            }
        }
        Ok(())
    }

    /// The blocks a held picture is cut in: their side, columns and rows, and their middles.
    fn blocks(&self, e: &Eraser) -> (f64, i64, Vec<P2>) {
        let b = e.blocks as f64 * self.lay.cell;
        let [cols, rows] = self.lay.size.map(|v| (v / b).ceil() as i64);
        let mid = |i: i64| (i as f64 + 0.5) * b;
        (b, cols, (0..rows).flat_map(|y| (0..cols).map(move |x| [mid(x), mid(y)])).collect())
    }

    /// The block about `of`, `b` px wide, carried to `at`.
    fn piece(&mut self, of: P2, b: f64, at: P2, k: f64, turn: f64, line: Option<Rgb>) {
        let (sn, cs) = turn.sin_cos();
        let [x, y] = at.map(|v| self.pen.snap(v));
        let r = 0.75 * b * k + 2.0 * self.lay.cell;
        self.pen.mapped(Mapped {
            kind: 5,
            map: [[cs / k, sn / k, of[0] - (cs * x + sn * y) / k], [-sn / k, cs / k, of[1] - (-sn * x + cs * y) / k]],
            of: [k, 0.0],
            alpha: 1.0,
            line,
            area: [x - r, y - r, x + r, y + r],
            part: [of[0] - 0.5 * b, of[1] - 0.5 * b, of[0] + 0.5 * b, of[1] + 0.5 * b],
            first: 0.0,
        });
    }

    /// The disc an eraser is kept off on frame `g`.
    fn clear(&self, e: &Eraser, g: i64) -> Option<Clear> {
        let c = e.clear.as_ref()?;
        let j = self.app.eraser.iter().position(|x| x.at == e.at && x.mode == e.mode)?;
        let at = point(self.cx, self.fx, self.app, &format!("c{j}"), g).ok()?;
        Some((at, c.radius * self.lay.size[0]))
    }

    /// The picture blown apart from the firecracker, with confetti.
    fn boom(&mut self, e: &Eraser, u: f64, clear: Option<Clear>) -> post::Rest {
        const CONFETTI: usize = 90;
        const OPEN: f64 = 0.08;
        let (short, c, fps, [w, h]) = (self.short(), self.lay.cell, self.cx.fps, self.lay.size);
        let (b, cols, mids) = self.blocks(e);
        let from = [e.center[0] * w, e.center[1] * h];
        let n = mids.len();
        let mut rng = self.rng(71, e);
        let (jit, fly) = (rng.uniforms(0.0, 0.025, n), rng.uniforms(0.08, 0.16, n));
        let spin = rng.uniforms(-540.0, 540.0, n);
        let kick: Vec<f64> = rng.normals(0.0, 1.0, 2 * n).into_iter().map(|v| v * 0.4 * short).collect();
        let far: Vec<f64> = mids.iter().map(|m| (m[0] - from[0]).hypot(m[1] - from[1])).collect();
        let most = far.iter().copied().fold(1.0, f64::max);
        let a = u * e.dur + 1.0 / fps;
        let mut flags = Vec::with_capacity(n);
        let mut pieces = Vec::new();
        for (i, m) in mids.iter().enumerate() {
            let mut at = OPEN * (far[i] / most).powf(1.5) + jit[i];
            if clear.is_some_and(|(q, r)| (m[0] - q[0]).hypot(m[1] - q[1]) < r + 0.75 * b) {
                at = at.min(2.0 / fps);
            }
            flags.push(u32::from(a <= at));
            let s = (a - at) / fly[i];
            if a <= at || s >= 1.0 {
                continue;
            }
            let k = 1.0 + 0.9 * s;
            let q = [0, 1].map(|x| from[x] + (m[x] - from[x]) * k * (1.0 + 2.5 * s) + kick[2 * i + x] * s);
            let hides = |(p, r): Clear| (q[0] - p[0]).hypot(q[1] - p[1]) < r + 0.75 * b * k + 2.0 * c;
            if a >= 4.0 / fps && clear.is_some_and(hides) {
                continue;
            }
            pieces.push((k, *m, q, (spin[i] * (a - at)).to_radians()));
        }
        pieces.sort_by(|x, y| x.0.total_cmp(&y.0));
        for (k, m, q, turn) in pieces {
            self.piece(m, b, q, k, turn, Some(self.p.text));
        }
        let mut rng = self.rng(73, e);
        for q in 0..CONFETTI {
            let way = rng.uniform(0.0, TAU);
            let speed = rng.uniform(0.3, 1.3) * short;
            let life = rng.uniform(0.5, 1.0);
            let spin = rng.uniform(-12.0, 12.0);
            if u > life {
                continue;
            }
            let k = 1.0 / (1.0 - 0.8 * u);
            let r = speed * u * k;
            let at = [from[0] + r * way.cos(), from[1] + r * way.sin() + 0.3 * short * u * u].map(|v| self.pen.snap(v));
            self.pen.cuboid(at, [c * k, 0.5 * c * k], Look { turn: spin * u, ..filled(self.p.accent(q)) });
        }
        post::Rest { block: e.blocks as u32, cols: cols as u32, flags }
    }

    /// The picture drawn down into the seam in a swirl, each block trailing itself.
    fn mixer(&mut self, e: &Eraser, u: f64, clear: Option<Clear>) -> Result<post::Rest> {
        let [w, h] = self.lay.size;
        let (b, cols, mids) = self.blocks(e);
        let seam = match &e.seam {
            Center::Frame { at } => [at[0] * w, at[1] * h],
            Center::Point { .. } => {
                let j = self.app.eraser.iter().position(|x| x.at == e.at && x.mode == "mixer").unwrap_or(0);
                point(self.cx, self.fx, self.app, &format!("e{j}"), e.frame - 1)?
            }
        };
        let grow = e.grow.map_or(0.8 * e.dur, |g| g.min(e.dur));
        let late = self.rng(83, e).uniforms(0.0, 0.04 * e.dur, mids.len());
        let far: Vec<f64> = mids.iter().map(|m| (m[0] - seam[0]).hypot(m[1] - seam[1])).collect();
        let most = far.iter().copied().fold(1.0, f64::max);
        let a = u * e.dur + 1.0 / self.cx.fps;
        let mut flags = Vec::with_capacity(mids.len());
        let mut pieces = Vec::new();
        for (i, m) in mids.iter().enumerate() {
            let mut at = grow * far[i] / most + late[i];
            if clear.is_some_and(|(q, r)| (m[0] - q[0]).hypot(m[1] - q[1]) < r + 0.75 * b) {
                at = at.max(grow);
            }
            flags.push(u32::from(a <= at));
            if a <= at {
                continue;
            }
            let way = (m[1] - seam[1]).atan2(m[0] - seam[0]);
            for q in (0..=2).rev() {
                let s = (a - at) / (0.3 * e.dur) - 0.12 * f64::from(q);
                if !(0.0..1.0).contains(&s) {
                    continue;
                }
                let v = Ease::Out.at(s);
                let (r, turn) = (far[i] * (1.0 - v), way + v);
                pieces.push((-q, *m, [seam[0] + r * turn.cos(), seam[1] + r * turn.sin()], 1.0 - 0.85 * v));
            }
        }
        pieces.sort_by(|x, y| x.0.cmp(&y.0).then(y.3.total_cmp(&x.3)));
        for (_, m, q, k) in pieces {
            self.piece(m, b, q, k, 0.0, None);
        }
        Ok(post::Rest { block: e.blocks as u32, cols: cols as u32, flags })
    }

    /// The picture as the side of a van that drives off.
    fn van(&mut self, e: &Eraser, u: f64) {
        const SMALL: f64 = 0.5;
        let (c, p, [w, h]) = (self.lay.cell, self.p, self.lay.size);
        let k = 1.0 - (1.0 - SMALL) * Ease::InOut.at((u / 0.3).min(1.0));
        let side = if e.dir == "left" { -1.0 } else { 1.0 };
        let drive = Ease::In.at(clamp01((u - 0.3) / 0.7));
        let (cw, ch) = (w * k, h * k);
        let wheel = (1.0 - k) / (1.0 - SMALL);
        let x = self.pen.snap(0.5 * w + side * drive * (w + cw * 1.8));
        let bob = if (u * 24.0) as i64 % 2 != 0 && drive > 0.0 { c } else { 0.0 };
        let y = self.pen.snap(0.5 * h - wheel * 0.06 * h) + bob;
        let [x0, y0, x1, y1] = [x - 0.5 * cw, y - 0.5 * ch, x + 0.5 * cw, y + 0.5 * ch];
        if wheel > 0.0 {
            let cab = side * (0.5 + 0.17);
            let wheels = [-0.35, 0.3, cab];
            let mut xf = Xf::new(&mut self.pen, [x, y1], cw, 0.0);
            xf.over_shadow(p.text, |l| {
                l.cuboid([0.0, 0.035 * wheel], [0.55, 0.03 * wheel], lined(p.muted, p.text));
                l.cuboid([cab, -0.12 * wheel], [0.17, 0.16 * wheel], Look { round: 0.04, ..lined(p.pine, p.text) });
                l.cuboid([side * (0.5 + 0.17 + 0.06), -0.18 * wheel], [0.07, 0.06 * wheel], lined(p.foam, p.text));
                wheels.iter().for_each(|a| l.oval([*a, 0.08 * wheel], [0.09 * wheel; 2], filled(p.text)));
            });
            wheels.iter().for_each(|a| xf.oval([*a, 0.08 * wheel], [0.035 * wheel; 2], filled(p.muted)));
        }
        self.pen.mapped(Mapped {
            kind: 5,
            map: [[1.0 / k, 0.0, -x0 / k], [0.0, 1.0 / k, -y0 / k]],
            of: [k, 0.0],
            alpha: 1.0,
            line: Some(p.text),
            area: [x0 - 2.0 * c, y0 - 2.0 * c, x1 + 2.0 * c, y1 + 2.0 * c],
            part: [0.0, 0.0, w, h],
            first: 0.0,
        });
    }

    /// The stickers a blast leaves on the glass, `a` seconds after it.
    fn stays(&mut self, e: &Eraser, a: f64, land: Option<Clear>, now: Option<Clear>) {
        let (short, c, [w, h]) = (self.short(), self.lay.cell, self.lay.size);
        let half = 0.6 * STAY * short;
        let from = [e.center[0] * w, e.center[1] * h];
        for s in self.spots(e, land) {
            let u = (a - s.late) / STAY_FLY;
            if u <= 0.0 {
                continue;
            }
            let (q, k, turn);
            if u < 1.0 {
                let v = Ease::Out.at(u);
                let grown = 0.35 + 0.65 * u + 1.4 * (PI * u).sin();
                turn = s.turn + 3.0 * (1.0 - u);
                match now {
                    None => (q, k) = ([0, 1].map(|i| from[i] + (s.at[i] - from[i]) * v), grown),
                    Some((m, r)) => {
                        let wide = (r + half * 0.35) * 1.15;
                        let far = (from[0] - m[0]).hypot(from[1] - m[1]);
                        let start = if far >= wide { from } else { [0, 1].map(|i| m[i] + (from[i] - m[i]) / far.max(1e-6) * wide) };
                        q = gone(&rounding(start, s.at, m, wide, 3), v);
                        k = grown.min(((q[0] - m[0]).hypot(q[1] - m[1]) - r - 2.0 * c) / half).max(0.35);
                    }
                }
            } else {
                let g = ((u - 1.0) * STAY_FLY / 0.15).min(1.0);
                let set = 1.0 + 0.25 * (1.0 - g) * (1.5 * PI * g).cos();
                (q, turn) = (s.at, s.turn);
                k = now.map_or(set, |(m, r)| set.min(((q[0] - m[0]).hypot(q[1] - m[1]) - r - 2.0 * c) / half));
                if now.is_some() && k < 0.35 {
                    continue;
                }
            }
            let q = q.map(|v| self.pen.snap(v));
            let ink = if s.flower { self.p.love } else { self.p.gold };
            let name = if s.flower { "hanamaru" } else { "star" };
            art::shape(&mut Xf::new(&mut self.pen, q, STAY * short * k, turn), self.p, name, Some(ink), 1.0, true, false);
        }
    }

    /// Where they stick, clear of the face and of each other.
    fn spots(&self, e: &Eraser, clear: Option<Clear>) -> Vec<Stuck> {
        /// Where a face mostly is, frame fractions.
        const FACE: [f64; 4] = [0.27, 0.06, 0.73, 0.47];
        let (short, [w, h]) = (self.short(), self.lay.size);
        let mut rng = self.rng(79, e);
        let gap = 1.5 * STAY * short;
        let reach = (0.75 * STAY + 0.01) * short;
        let soft = e.clear.as_ref().map_or(1.0, |c| c.soft);
        let mut out: Vec<Stuck> = Vec::new();
        for _ in 0..4000 {
            if out.len() == e.stays {
                break;
            }
            let (x, y) = (rng.uniform(0.08, 0.84), rng.uniform(0.11, 0.74));
            let keep = rng.random();
            let at = [x * w, y * h];
            let on_it = match clear {
                None => FACE[0] - reach / w < x && x < FACE[2] + reach / w && FACE[1] - reach / h < y && y < FACE[3] + reach / h,
                Some((m, r)) => {
                    let d = (at[0] - m[0]).hypot(at[1] - m[1]) - reach;
                    d < r || d < r * soft && keep < 0.5
                }
            };
            if on_it || out.iter().any(|p| (at[0] - p.at[0]).hypot(at[1] - p.at[1]) < gap) {
                continue;
            }
            let turn = rng.uniform(-20.0, 20.0).to_radians();
            out.push(Stuck { at, flower: out.len() % 3 == 2, turn, late: rng.uniform(0.0, 0.08) });
        }
        out
    }

    /// The window round the canvas, `v` of it there.
    fn window(&mut self, v: f64) {
        let (app, lay, p, t, c) = (self.app, self.lay, self.p, self.t, self.lay.cell);
        let ([w, h], [x0, y0, x1, y1], ink) = (lay.size, lay.canvas, p.text);
        let Some(ch) = &app.chrome else { return };
        let slides = (if app.closes().is_some_and(|z| t >= z) { &ch.leave } else { &ch.enter }) == "slide";
        let off = if slides { 1.0 - v.min(1.0) } else { 0.0 };
        let pop = if slides { 1.0 } else { v.max(0.0) };
        if pop <= 0.02 && !slides {
            return;
        }
        let snap = |v: f64| rint(v / c) * c;
        let (up, down) = (snap(-off * (y0 + c)), snap(off * (h - y1)));
        let (raw_up, raw_left) = (-off * (y0 + c), if lay.left { -off * (x0 + c) } else { 0.0 });
        let back = Look { second: Some(p.base), pattern: 3, ..filled(p.overlay) };
        let checks = |c: Rgb| Look { pattern: CHECKER, ..filled(c) };
        let line = |c: Rgb| lined(c, ink);
        let pen = &mut self.pen;
        pen.rect([0.0, up, w, snap(y0 + raw_up)], back);
        pen.rect([0.0, snap(y1 + off * (h - y1)), w, h + down], back);
        pen.rect([snap(raw_left), y0, snap(x0 + raw_left), y1], back);
        pen.rect([x1, y0, w, y1], back);
        let bar = lay.bar;
        pen.rect([bar[0], bar[1] + up, bar[2], bar[3] + up - c], Look { second: Some(p.foam), pattern: ROWS, k: 2.0, ..filled(p.iris) });
        pen.rect([bar[0], bar[3] + up - c, bar[2], bar[3] + up], filled(ink));
        for (i, col) in [p.love, p.gold, p.pine].into_iter().enumerate() {
            let r = 0.32 * (bar[3] - bar[1]);
            pen.oval([snap(w - (i + 1) as f64 * 2.6 * r), snap(0.5 * (bar[1] + bar[3]) + raw_up)], [snap(r); 2], line(col));
        }
        pen.rect([x0 - c, y0 - c, x1 + c, y1 + c], Look { line: Some(ink), ..PLAIN });
        pen.rect([x0, y0, x1, y0 + 2.0 * c], checks(ink));
        pen.rect([x0, y0 + 2.0 * c, x0 + 2.0 * c, y1], checks(ink));
        let tool = in_force(&self.hand.tools, t).flatten();
        for (i, (name, b)) in lay.tools.iter().enumerate() {
            let (dx, dy) = if lay.left { (raw_left, 0.0) } else { (0.0, off * (h - b[1] + c)) };
            let g = staggered(pop, i, lay.tools.len());
            if g <= 0.02 {
                continue;
            }
            let at = [snap(0.5 * (b[0] + b[2]) + dx), snap(0.5 * (b[1] + b[3]) + dy)];
            let hw = snap(0.5 * (b[2] - b[0]) * g);
            let down = tool == Some(*name);
            button(pen, p, at, hw, down);
            let o = if down { c } else { 0.0 };
            art::icon(&mut Xf::new(pen, [at[0] + o, at[1] + o], 2.0 * hw * 0.92, 0.0), p, name);
        }
        let tr = lay.tray;
        let dy = snap(off * (h - tr[1] + c));
        pen.rect([tr[0], tr[1] + dy, tr[2], tr[3] + dy], line(p.surface));
        pen.rect([tr[0], tr[3] + dy - 2.0 * c, tr[2], tr[3] + dy], checks(p.muted));
        self.chart(dy, pop);
        let pen = &mut self.pen;
        let sp = lay.strip;
        let dy = snap(off * (h - sp[1] + c));
        pen.rect([sp[0], sp[1] + dy, sp[2], sp[3] + dy], line(p.surface));
        let picked = self.st.picked(app, t);
        for (i, b) in lay.swatches.iter().enumerate() {
            let g = staggered(pop, i, lay.swatches.len());
            if g <= 0.02 {
                continue;
            }
            let lift = if i == picked { -c } else { 0.0 };
            let at = [snap(0.5 * (b[0] + b[2])), snap(0.5 * (b[1] + b[3]) + dy) + lift];
            let half = [snap(0.5 * (b[2] - b[0]) * g), snap(0.5 * (b[3] - b[1]) * g)];
            if i == picked {
                pen.cuboid(at, half.map(|v| v + 2.0 * c), Look { second: Some(p.surface), ..checks(p.gold) });
            }
            pen.cuboid(at, half, line(app.swatches[i]));
        }
    }

    /// The sticker chart in the tray: the slots filled so far, the last landing.
    fn chart(&mut self, dy: f64, pop: f64) {
        let (lay, p, t) = (self.lay, self.p, self.t);
        let Some(ch) = &self.app.chart else { return };
        let side = lay.slot;
        for (i, [x, y]) in lay.slots.iter().enumerate() {
            let g = staggered(pop, i, lay.slots.len());
            if g <= 0.02 {
                continue;
            }
            let at = [*x, y + dy];
            let Some(from) = ch.times.get(i).filter(|from| t >= **from - 0.05) else {
                if ch.shape != "hanamaru" {
                    let mut xf = Xf::new(&mut self.pen, at, side * g, 0.0);
                    plan::outline(&ch.shape).iter().for_each(|q| xf.poly(q, Look { line: Some(p.muted), ..PLAIN }));
                }
                continue;
            };
            let k = 0.4 + 0.6 * plan::pop((t - (from - 0.05)) / 0.3);
            art::shape(&mut Xf::new(&mut self.pen, at, side * g * k, 0.0), p, &ch.shape, Some(ch.color), 1.0, true, false);
            let age = t - from;
            if (0.0..SPARKLE).contains(&age) {
                for q in 0..6 {
                    let a = TAU * q as f64 / 6.0 + 0.4 * i as f64;
                    let r = side * (0.55 + 0.6 * Ease::Out.at(age / SPARKLE));
                    let s = [at[0] + r * a.cos(), at[1] + r * a.sin()].map(|v| self.pen.snap(v));
                    self.pen.cuboid(s, [self.lay.cell; 2], Look { alpha: 1.0 - age / SPARKLE, ..filled(p.accent(q + i)) });
                }
            }
        }
    }

    fn glove(&mut self) {
        let Some(cur) = &self.app.cursor else { return };
        let Some(at) = self.hand.at(self.t, cur.travel) else { return };
        let tool = in_force(&self.hand.tools, self.t).flatten();
        let press = plan::pressed(&self.hand.clicks, self.t).max(0.0);
        let size = cur.size / 0.1 * 0.15 * self.short();
        let tip = art::tip(tool);
        let (sn, cs) = (-0.3f64).sin_cos();
        let x = self.pen.snap(at[0] - size * (tip[0] * cs - tip[1] * sn));
        let y = self.pen.snap(at[1] - size * (tip[0] * sn + tip[1] * cs) + press * self.lay.cell);
        art::glove(&mut Xf::new(&mut self.pen, [x, y], size, -0.3), self.p, press, tool);
    }
}

/// A sticker a blast leaves, short sides, and the seconds it flies.
const STAY: f64 = 0.085;
const STAY_FLY: f64 = 0.3;

struct Stuck {
    at: P2,
    flower: bool,
    turn: f64,
    late: f64,
}

/// The way from `a` to `b` round the disc about `c`.
fn rounding(a: P2, b: P2, c: P2, r: f64, depth: i32) -> Path {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let u = (((c[0] - a[0]) * ab[0] + (c[1] - a[1]) * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-9)).clamp(0.0, 1.0);
    let off = [a[0] + u * ab[0] - c[0], a[1] + u * ab[1] - c[1]];
    let far = off[0].hypot(off[1]);
    if depth == 0 || far >= r {
        return vec![a, b];
    }
    let n = if far > 1e-6 { off } else { [-ab[1], ab[0]] };
    let long = n[0].hypot(n[1]);
    let by = [0, 1].map(|i| c[i] + n[i] / long * r * 1.15);
    let mut out = rounding(a, by, c, r, depth - 1);
    out.pop();
    out.extend(rounding(by, b, c, r, depth - 1));
    out
}

/// The place `v` of the way along straight legs.
fn gone(p: &[P2], v: f64) -> P2 {
    let legs: Vec<f64> = p.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).collect();
    let mut s = v * legs.iter().sum::<f64>();
    for (i, l) in legs.iter().enumerate() {
        if s <= *l || i == legs.len() - 1 {
            let k = if *l > 0.0 { (s / l).min(1.0) } else { 1.0 };
            return [0, 1].map(|x| p[i][x] + (p[i + 1][x] - p[i][x]) * k);
        }
        s -= l;
    }
    p[p.len() - 1]
}

/// How far the `i`th of `n` parts has popped in, one after the other.
fn staggered(pop: f64, i: usize, n: usize) -> f64 {
    if pop >= 1.0 { pop } else { plan::pop((pop - 0.3 * i as f64 / n.max(1) as f64) / 0.7) }
}

fn button(pen: &mut Pen, p: &Inks, [x, y]: P2, hw: f64, down: bool) {
    let c = pen.cell;
    let checks = |ink: Rgb| Look { pattern: CHECKER, ..filled(ink) };
    pen.cuboid([x + c, y + c], [hw; 2], Look { round: 2.0 * c, ..checks(p.text) });
    pen.cuboid([x, y], [hw; 2], Look { round: 2.0 * c, ..lined(if down { p.overlay } else { p.surface }, p.text) });
    let (a, b, l, r) = (y - hw, y + hw, x - hw, x + hw);
    let edges = match down {
        true => [[l, a, r, a + 2.0 * c], [l, a, l + 2.0 * c, b]],
        false => [[l, b - 2.0 * c, r, b], [r - 2.0 * c, a, r, b]],
    };
    edges.into_iter().for_each(|e| pen.rect(e, checks(p.muted)));
}
