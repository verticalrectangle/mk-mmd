//! What a paint program has done by a clip second: its stamps, fills and undos in turn, where its window's parts lie, and
//! the ways its tools go.

use std::f64::consts::{PI, TAU};
use std::sync::LazyLock;

use mk_base::np::{gradient, interp, linspace, linspace_open, py_mod, rint, searchsorted_right};
use mk_base::rng::Rng;
use mk_base::tween::{self, Ease, clamp01};

use super::paintapp::{Chart, Eraser, Paintapp, Tool};
use super::parts::Rgb;

pub type Path = Vec<[f64; 2]>;
/// [x0, y0, x1, y1] px.
pub type Area = [f64; 4];

static OVER: LazyLock<f64> = LazyLock::new(|| tween::back_coeff(0.15).unwrap_or(0.0));

/// 0 to 1, past it and back.
pub fn pop(u: f64) -> f64 {
    let u = clamp01(u) - 1.0;
    1.0 + (*OVER + 1.0) * u.powi(3) + *OVER * u.powi(2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Made {
    Stamp,
    Fill,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    Fade,
    Erase,
    Undo,
}

/// A stamp or a fill: the `j`th of its tool, from second `t`, and how and when it goes.
#[derive(Debug, Clone)]
pub struct Item {
    pub kind: Made,
    pub j: usize,
    pub t: f64,
    pub end: Option<(f64, How)>,
}

/// The seconds the stamps, the bucket and the undo act on.
#[derive(Debug, Default)]
pub struct Times {
    pub stamps: Vec<f64>,
    pub bucket: Vec<f64>,
    pub undo: Vec<f64>,
}

/// What a tool does.
#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
pub enum Act {
    Erase,
    // by name, as they come where two fall together
    Fill,
    Stamp,
    Undo,
}

/// All that is done, in turn: when, what, and the how manieth of its tool.
pub fn acts(app: &Paintapp, times: &Times) -> Vec<(f64, Act, usize)> {
    let over = |e: &Eraser| (e.at + if e.mode == "sweep" { e.dur } else { 0.0 }, Act::Erase);
    let mut acts: Vec<(f64, Act, usize)> = app.eraser.iter().map(over).enumerate().map(|(j, (t, a))| (t, a, j)).collect();
    for (list, act) in [(&times.stamps, Act::Stamp), (&times.bucket, Act::Fill), (&times.undo, Act::Undo)] {
        acts.extend(list.iter().enumerate().map(|(j, t)| (*t, act, j)));
    }
    acts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    acts
}

/// Every stamp and fill, in turn.
pub fn history(app: &Paintapp, times: &Times) -> Vec<Item> {
    let acts = acts(app, times);
    let mut items: Vec<Item> = Vec::new();
    let mut on: Vec<(usize, Option<f64>)> = Vec::new();
    for (t, act, j) in acts {
        on.retain(|(i, life)| match life {
            Some(end) if *end <= t => {
                items[*i].end = Some((*end, How::Fade));
                false
            }
            _ => true,
        });
        match act {
            Act::Erase => on.drain(..).for_each(|(i, _)| items[i].end = Some((t, How::Erase))),
            Act::Undo => {
                if let Some((i, _)) = on.pop() {
                    items[i].end = Some((t, How::Undo));
                }
            }
            _ => {
                let (kind, tool): (Made, Option<&Tool>) = match act {
                    Act::Stamp => (Made::Stamp, app.stamps.as_ref().map(|s| &s.tool)),
                    _ => (Made::Fill, app.bucket.as_ref().map(|b| &b.tool)),
                };
                on.push((items.len(), tool.and_then(|s| s.life).map(|l| t + l)));
                items.push(Item { kind, j, t, end: None });
            }
        }
    }
    for (i, life) in on {
        items[i].end = life.map(|l| (l, How::Fade));
    }
    items
}

/// The most big changes of the picture in any second.
const FLASHES: usize = 3;

/// The first second with more fills and erasers in it than are safe to look at, and how many.
pub fn flashes(app: &Paintapp, items: &[Item]) -> Option<(usize, f64)> {
    let mut ts: Vec<f64> = app.eraser.iter().map(|e| e.at).collect();
    for it in items.iter().filter(|i| i.kind == Made::Fill) {
        ts.push(it.t);
        ts.extend(it.end.filter(|e| e.1 != How::Erase).map(|e| e.0));
    }
    ts.sort_by(f64::total_cmp);
    let within = |i: usize| ts[i..].iter().filter(|x| **x < ts[i] + 1.0).count();
    (0..ts.len()).map(|i| (within(i), ts[i])).find(|(n, _)| *n > FLASHES)
}

/// How a stamp stands: its size, its turn, its opacity and its age.
pub struct Stood {
    pub scale: f64,
    pub turn: f64,
    pub alpha: f64,
    pub age: f64,
}

impl Paintapp {
    /// How far an undo has taken what ended at `end` back, 0..1; None: it is gone.
    fn undone(&self, (end, how): (f64, How), t: f64) -> Option<f64> {
        if t < end {
            return Some(0.0);
        }
        let back = self.undo.as_ref().filter(|_| how == How::Undo)?.back;
        Some((t - end) / back).filter(|b| *b < 1.0)
    }

    pub fn stood(&self, it: &Item, t: f64) -> Option<Stood> {
        let st = self.stamps.as_ref()?;
        let age = t - it.t;
        if age < 0.0 {
            return None;
        }
        let gone = it.end.map_or(Some(0.0), |e| self.undone(e, t))?;
        let k = if it.end.is_some_and(|e| t >= e.0) { pop(1.0 - gone) } else { 1.0 };
        let u = if st.pop > 0.0 { age / st.pop } else { 1.0 };
        let alpha = match it.end {
            Some((end, How::Fade)) if st.tool.fade > 0.0 => clamp01((end - t) / st.tool.fade),
            _ => 1.0,
        };
        // it settles to its angle as it lands
        Some(Stood { scale: pop(u) * k, turn: 18.0 * (1.0 - Ease::Out.at(u)), alpha, age })
    }

    /// How far a fill has spread, 0..1, and its opacity.
    pub fn filled(&self, it: &Item, t: f64) -> Option<(f64, f64)> {
        let b = self.bucket.as_ref()?;
        let age = t - it.t;
        if age < 0.0 {
            return None;
        }
        let gone = it.end.map_or(Some(0.0), |e| self.undone(e, t))?;
        let mut spread = Ease::Out.at(age / b.grow);
        if it.end.is_some_and(|e| t >= e.0) {
            spread *= 1.0 - Ease::In.at(gone);
        }
        let alpha = match it.end {
            Some((end, How::Fade)) if t < end && b.tool.fade > 0.0 => b.opacity * clamp01((end - t) / b.tool.fade),
            _ => b.opacity,
        };
        Some((spread, alpha))
    }

    /// Where the `j`th stamp lands: its own place, or one of a row that spreads over the canvas without bunching.
    pub fn spot(&self, lay: &Layout, j: usize) -> [f64; 2] {
        let Some(st) = &self.stamps else { return lay.home };
        if let Some(at) = &st.at {
            let p = at[j % at.len()];
            return [p[0] * lay.size[0] - 0.5, p[1] * lay.size[1] - 0.5];
        }
        const STEP: [f64; 2] = [0.7548776662466927, 0.5698402909980532];
        let r = 0.5 * st.size * lay.size[0].min(lay.size[1]);
        let n = (j as i64 + 1 + 29 * self.seed) as f64;
        [0, 1].map(|i| {
            let (a, b) = (lay.canvas[i], lay.canvas[i + 2]);
            let (a, b) = if b - a > 2.0 * r { (a + r, b - r) } else { (0.5 * (a + b), 0.5 * (a + b)) };
            a + py_mod(0.5 + STEP[i] * n, 1.0) * (b - a) - 0.5
        })
    }

    /// The colour of the `j`th fill.
    pub fn fill_colour(&self, j: usize) -> Rgb {
        self.bucket.as_ref().map_or([0.0; 3], |b| b.color[j % b.color.len()])
    }

    /// How much of the app's window is there at `t`: None: it has none.
    pub fn window(&self, t: f64) -> Option<f64> {
        let ch = self.chrome.as_ref()?;
        if let Some(z) = self.closes().filter(|z| t >= *z) {
            let u = (t - z) / ch.moves;
            return Some(if ch.leave == "cut" || u >= 1.0 { 0.0 } else { 1.0 - Ease::In.at(u) });
        }
        let Some(at) = ch.comes.filter(|a| t < *a) else { return Some(1.0) };
        let u = (t - (at - ch.moves)) / ch.moves;
        Some(match ch.enter.as_str() {
            "cut" => 0.0,
            _ if u <= 0.0 => 0.0,
            "pop" => pop(u),
            _ => Ease::Out.at(u),
        })
    }

    /// When the window goes: at its own second, or with the first eraser that takes it along.
    pub fn closes(&self) -> Option<f64> {
        let taken = self.eraser.iter().filter(|e| e.chrome && matches!(e.mode.as_str(), "boom" | "van")).map(|e| e.at);
        taken.chain(self.chrome.as_ref()?.goes).reduce(f64::min)
    }

    /// How large the picture is drawn on the canvas.
    pub fn shrunk(&self, t: f64) -> f64 {
        let Some(keys) = self.picture.as_ref().filter(|k| !k.is_empty()) else { return 1.0 };
        if t <= keys[0][0] {
            return keys[0][1];
        }
        for w in keys.windows(2) {
            let ([ta, a], [tb, b]) = (w[0], w[1]);
            if t < tb {
                let d = (0.5 * (tb - ta)).min(0.25);
                return if t <= tb - d { a } else { a + (b - a) * Ease::InOut.at((t - (tb - d)) / d) };
            }
        }
        keys[keys.len() - 1][1]
    }
}

/// What is in force at `t` of a list of (since, what).
pub fn in_force<T: Copy>(list: &[(f64, T)], t: f64) -> Option<T> {
    list[1.min(list.len())..].iter().take_while(|(at, _)| *at <= t).last().or(list.first()).map(|(_, v)| *v)
}

/// A click: pressed down over a moment before it, and springing back past rest.
pub fn pressed(clicks: &[f64], t: f64) -> f64 {
    const DOWN: f64 = 0.05;
    const UP: f64 = 0.22;
    static BACK: LazyLock<f64> = LazyLock::new(|| tween::back_coeff(0.3).unwrap_or(0.0));
    clicks.iter().map(|c| t - c).fold(0.0, |p: f64, a| {
        let q = if (-DOWN..0.0).contains(&a) {
            Ease::Out.at((a + DOWN) / DOWN)
        } else if (0.0..UP).contains(&a) {
            1.0 - tween::pop(a / UP, *BACK)
        } else {
            return p;
        };
        if q.abs() > p.abs() { q } else { p }
    })
}

/// Where the cursor is on its way between stops, bowing out to one side and the other in turn.
pub fn glide(stops: &[(f64, [f64; 2])], t: f64, travel: f64) -> Option<[f64; 2]> {
    const BOW: f64 = 0.12;
    let first = stops.first()?;
    if t <= first.0 {
        return Some(first.1);
    }
    for (i, w) in stops.windows(2).enumerate() {
        let ((ta, a), (tb, b)) = (w[0], w[1]);
        if t < tb {
            let d = travel.min(0.8 * (tb - ta));
            if d <= 0.0 || t <= tb - d {
                return Some(a);
            }
            let u = Ease::InOut.at((t - (tb - d)) / d);
            let bow = if i % 2 == 0 { BOW } else { -BOW };
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let c = [0.5 * (a[0] + b[0]) - bow * dy, 0.5 * (a[1] + b[1]) + bow * dx];
            let v = 1.0 - u;
            return Some([0, 1].map(|i| v * v * a[i] + 2.0 * v * u * c[i] + u * u * b[i]));
        }
    }
    stops.last().map(|s| s.1)
}

/// The tools of the window, in order.
pub const TOOLS: [&str; 9] = ["pencil", "brush", "bucket", "stamp", "eraser", "firecracker", "van", "mixer", "undo"];

/// Where the parts of the window lie, whole canvas pixels (`cell` px each).
#[derive(Debug, Clone)]
pub struct Layout {
    pub left: bool,
    pub cell: f64,
    pub size: [f64; 2],
    pub canvas: Area,
    pub bar: Area,
    pub tools: Vec<(&'static str, Area)>,
    pub tray: Area,
    pub strip: Area,
    pub swatches: Vec<Area>,
    pub slots: Path,
    pub slot: f64,
    pub home: [f64; 2],
}

impl Layout {
    /// A frame with a canvas and no grid: where stamps land and the cursor rests is all that is read of it.
    pub fn open(size: [f64; 2], canvas: Area, home: [f64; 2]) -> Layout {
        let none = [0.0; 4];
        Layout { left: false, cell: 1.0, size, canvas, bar: none, tools: Vec::new(), tray: none, strip: none, swatches: Vec::new(),
                 slots: Vec::new(), slot: 0.0, home }
    }

    pub fn new(app: &Paintapp, size: [f64; 2], c: f64) -> Layout {
        let [w, h] = size;
        let k = w.min(h) / 1080.0;
        let snap = |v: f64| rint(v / c) * c;
        // whole canvas pixels, rounded down
        let whole = |v: f64| (v / c).trunc() * c;
        let m = Some(snap(16.0 * k)).filter(|m| *m != 0.0).unwrap_or(c);
        let bar = [0.0, 0.0, w, snap((0.09 * h - 3.0 * m).max(56.0 * k))];
        let tall = h > 1.2 * w;
        let n = TOOLS.len() as f64;
        let (strip_h, tray_h) = (snap(64.0 * k), snap(150.0 * k));
        let low = snap(0.78 * h);
        let left = app.toolbar != "bottom";
        let (canvas, tray, strip, tools): (Area, Area, Area, Vec<Area>);
        if left {
            let col = snap(150.0 * k);
            let y1 = if tall { low } else { snap(h - 2.0 * m - tray_h - strip_h - m) };
            canvas = [col + m, bar[3] + m, w - m, y1];
            tray = [canvas[0], y1 + m, w - m, y1 + m + tray_h];
            strip = [canvas[0], tray[3] + m, w - m, tray[3] + m + strip_h];
            let b = whole((col - 2.0 * m).min((h - bar[3] - 2.0 * m - (n - 1.0) * m) / n));
            let gap = whole((strip[3] - bar[3] - m - n * b) / (n - 1.0)).min(4.0 * m).max(c);
            let x0 = snap(0.5 * (col + m) - 0.5 * b);
            tools = (0..TOOLS.len()).map(|i| bar[3] + m + i as f64 * (b + gap)).map(|y| [x0, y, x0 + b, y + b]).collect();
        } else {
            let b = whole(((w - 2.0 * m - (n - 1.0) * c * 2.0) / n).min(120.0 * k));
            let gap = whole((w - 2.0 * m - n * b) / (n - 1.0)).max(2.0 * c);
            let row = [h - m - b, h - m];
            strip = [m, row[0] - m - strip_h, w - m, row[0] - m];
            let y1 = strip[1] - 2.0 * m - tray_h;
            let y1 = if tall { y1.min(low) } else { y1 };
            canvas = [m, bar[3] + m, w - m, y1];
            tray = [m, y1 + m, w - m, strip[1] - m];
            let x0 = snap(0.5 * w - 0.5 * (n * b + (n - 1.0) * gap));
            tools = (0..TOOLS.len()).map(|i| x0 + i as f64 * (b + gap)).map(|x| [x, row[0], x + b, row[1]]).collect();
        }
        let [canvas, tray, strip] = [canvas, tray, strip].map(|a| a.map(snap));
        let tools = TOOLS.into_iter().zip(tools).map(|(t, a)| (t, a.map(snap))).collect();
        let ns = app.swatches.len() as f64;
        let sw = whole(((strip[2] - strip[0] - 2.0 * m) / ns - c).min(strip_h * 1.6));
        let sx = snap(0.5 * (strip[0] + strip[2]) - 0.5 * (ns * (sw + c) - c));
        let swatches = (0..app.swatches.len()).map(|i| sx + i as f64 * (sw + c)).map(|x| [x, strip[1] + c, x + sw, strip[3] - c]).collect();
        let (mut slots, mut slot) = (Vec::new(), 0.0);
        if let Some(Chart { slots: n, .. }) = &app.chart {
            let ns = *n as f64;
            let per = ((tray[2] - tray[0] - 2.0 * m) / ns).min(tray[3] - tray[1] - 2.0 * m);
            slot = whole(per * 0.86);
            let x = 0.5 * (tray[0] + tray[2]) - 0.5 * per * (ns - 1.0);
            slots = (0..*n).map(|i| [snap(x + i as f64 * per), snap(0.5 * (tray[1] + tray[3]))]).collect();
        }
        let home = [snap(canvas[0] + 0.78 * (canvas[2] - canvas[0])), snap(canvas[1] + 0.82 * (canvas[3] - canvas[1]))];
        Layout { left, cell: c, size, canvas, bar, tools, tray, strip, swatches, slots, slot, home }
    }

    pub fn tool(&self, name: &str) -> [f64; 2] {
        let at = self.tools.iter().find(|(t, _)| *t == name).map_or(self.canvas, |(_, a)| *a);
        [0.5 * (at[0] + at[2]), 0.5 * (at[1] + at[3])]
    }
}

/// How the copies of a stamp that doubles lie: columns and rows, the order they come in and the first one's cell.
pub struct Doubling {
    pub cols: i64,
    pub rows: i64,
    pub order: Vec<[i64; 2]>,
    pub first: [i64; 2],
}

impl Doubling {
    pub fn new(times: usize, r: Area, spot: [f64; 2]) -> Doubling {
        let (w, h) = (r[2] - r[0], r[3] - r[1]);
        // the columns and rows whose cells are nearest to square
        let off = |a: usize| (w / (1 << a) as f64 / (h / (1 << (times - a)) as f64)).ln().abs();
        let a = (1..=times).fold(0, |best, a| if off(a) < off(best) { a } else { best });
        let (cols, rows) = (1i64 << a, 1i64 << (times - a));
        let (mut order, mut sx, mut sy) = (vec![[0, 0]], cols, rows);
        while order.len() < 1 << times {
            let step = if sx >= sy && sx > 1 {
                sx /= 2;
                [sx, 0]
            } else {
                sy /= 2;
                [0, sy]
            };
            let more: Vec<_> = order.iter().map(|[a, b]| [(a + step[0]) % cols, (b + step[1]) % rows]).collect();
            order.extend(more);
        }
        let cell = |p: f64, side: f64, n: i64| (p / (side / n as f64)).floor().max(0.0).min((n - 1) as f64) as i64;
        Doubling { cols, rows, order, first: [cell(spot[0] - r[0], w, cols), cell(spot[1] - r[1], h, rows)] }
    }
}

/// Seconds before each doubling in which the new copies fly out.
pub const FLIES: f64 = 0.15;

/// How many copies there are at `t`, and how far the newest have flown.
pub fn copies(times: &[f64], t: f64) -> (usize, f64) {
    let k = times.iter().filter(|x| **x <= t).count();
    match times.get(k) {
        Some(next) if t > next - FLIES => (1 << (k + 1), Ease::Out.at((t - (next - FLIES)) / FLIES)),
        _ => (1 << k, 1.0),
    }
}

/// The spot of a stamp's `i`th sparkle: from its middle, its size, which accent and its opacity.
pub struct Sparkle {
    pub at: [f64; 2],
    pub size: f64,
    pub accent: usize,
    pub alpha: f64,
}

/// Seconds a stamp's sparkles fly.
pub const SPARKLE: f64 = 0.45;

pub fn sparkles(key: [i64; 2], j: usize, age: f64) -> Vec<Sparkle> {
    const N: usize = 6;
    if !(0.0..SPARKLE).contains(&age) {
        return Vec::new();
    }
    let u = age / SPARKLE;
    let mut rng = Rng::new([key[0], key[1], 11, j as i64]);
    let from = rng.uniform(0.0, TAU);
    let (off, far, big) = (rng.uniforms(-0.3, 0.3, N), rng.uniforms(0.8, 1.2, N), rng.uniforms(0.75, 1.3, N));
    let first = rng.integers(0, 6) as usize;
    (0..N).map(|i| {
        let a = from + TAU * i as f64 / N as f64 + off[i];
        let r = (0.45 + 0.45 * Ease::Out.at(u)) * far[i];
        Sparkle {
            at: [r * a.cos(), -r * a.sin()],
            size: 0.14 * big[i] * (PI * (0.15 + u).min(1.0)).sin(),
            accent: (first + i) % 6,
            alpha: 1.0 - Ease::In.at(u),
        }
    }).collect()
}

/// How far along a way each of its points is.
fn lengths(p: &[[f64; 2]]) -> Vec<f64> {
    let mut far = 0.0;
    let ends = p.windows(2).map(|w| {
        far += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        far
    });
    std::iter::once(0.0).chain(ends).collect()
}

/// The place `u` (0..1) of the way.
pub fn along(p: &[[f64; 2]], u: f64) -> [f64; 2] {
    let cum = lengths(p);
    let s = clamp01(u) * cum[cum.len() - 1];
    let i = searchsorted_right(&cum, s).saturating_sub(1).min(p.len() - 2);
    let seg = cum[i + 1] - cum[i];
    let f = if seg <= 0.0 { 0.0 } else { (s - cum[i]) / seg };
    [0, 1].map(|k| p[i][k] + (p[i + 1][k] - p[i][k]) * f)
}

/// The way's first `u`.
pub fn upto(p: &[[f64; 2]], u: f64) -> Path {
    let cum = lengths(p);
    let s = clamp01(u) * cum[cum.len() - 1];
    let mut out: Path = p.iter().zip(&cum).filter(|(_, c)| **c < s).map(|(p, _)| *p).collect();
    if out.is_empty() {
        return vec![p[0]];
    }
    out.push(along(p, u));
    out
}

/// The line as `n` points evenly apart.
pub fn dense(p: &[[f64; 2]], n: usize) -> Path {
    let cum = lengths(p);
    let s = linspace(0.0, cum[cum.len() - 1], n);
    let of = |i: usize| interp(&s, &cum, &p.iter().map(|q| q[i]).collect::<Vec<_>>());
    of(0).into_iter().zip(of(1)).map(|(x, y)| [x, y]).collect()
}

/// A shape as one line of the pen, about 1 across.
pub fn stroke(shape: &str, n: usize) -> Path {
    let at = |r: f64, a: f64| [r * a.cos(), r * a.sin()];
    let spiral = |r: f64| linspace(0.0, 1.0, n).into_iter().map(move |u| at(r * u, u * 3.0 * 2.0 * PI));
    match shape {
        "star" => dense(&(0..6).map(|i| at(0.5, -0.5 * PI + f64::from(i) * 4.0 * PI / 5.0)).collect::<Vec<_>>(), n),
        "circle" => linspace(-0.5 * PI, 1.55 * PI, n).into_iter().map(|a| at(0.5, a)).collect(),
        "spiral" => spiral(0.5).collect(),
        "heart" => linspace(0.0, TAU, n).into_iter().map(|a| {
            let y = -(13.0 * a.cos() - 5.0 * (2.0 * a).cos() - 2.0 * (3.0 * a).cos() - (4.0 * a).cos());
            [16.0 * a.sin().powi(3) / 34.0, (y + 2.5) / 34.0]
        }).collect(),
        "check" => dense(&[[-0.45, 0.0], [-0.15, 0.35], [0.45, -0.4]], n),
        // a spiral with a flower's petals round it
        _ => {
            let last = 3.0 * 2.0 * PI;
            let petals = linspace(0.0, TAU, 2 * n).into_iter().map(|b| at(0.36 + 0.14 * (2.5 * b).sin().abs(), b + last));
            spiral(0.27).chain(petals).collect()
        }
    }
}

/// The way as a hand draws it, off by about `amount`.
pub fn wobbled(p: Path, amount: f64, seed: i64) -> Path {
    if amount <= 0.0 || p.len() < 3 {
        return p;
    }
    let mut rng = Rng::new([seed, 41]);
    let of = |i: usize| gradient(&p.iter().map(|q| q[i]).collect::<Vec<_>>(), 1.0);
    let (dx, dy) = (of(0), of(1));
    let cum = lengths(&p);
    let end = cum[cum.len() - 1].max(1e-9);
    let s: Vec<f64> = cum.iter().map(|c| c / end).collect();
    let ways = [(rng.uniform(1.5, 3.0), 1.0), (rng.uniform(5.0, 9.0), 0.45), (rng.uniform(14.0, 22.0), 0.2)];
    let mut off = vec![0.0; p.len()];
    for (f, a) in ways {
        let from = rng.uniform(0.0, TAU);
        off.iter_mut().zip(&s).for_each(|(o, s)| *o += a * (TAU * f * s + from).sin());
    }
    let (f, from) = (rng.uniform(2.0, 4.0), rng.uniform(0.0, 6.3));
    p.iter().enumerate().map(|(i, q)| {
        let long = dx[i].hypot(dy[i]).max(1e-9);
        let on = (TAU * f * s[i] + from).sin() * 0.4;
        [q[0] + amount * (off[i] * (-dy[i] / long) + on * dx[i] / long), q[1] + amount * (off[i] * (dx[i] / long) + on * dy[i] / long)]
    }).collect()
}

/// The outlines of a filled shape, about 1 across.
pub fn outline(shape: &str) -> Vec<Path> {
    match shape {
        "star" => vec![(0..10).map(|i| {
            let (a, r) = (-0.5 * PI + f64::from(i) * PI / 5.0, if i % 2 == 0 { 0.5 } else { 0.21 });
            [r * a.cos(), r * a.sin() + 0.03]
        }).collect()],
        "heart" => {
            let mut p = stroke("heart", 40);
            p.pop();
            vec![p.into_iter().map(|q| q.map(|v| v * 1.15)).collect()]
        }
        "check" => vec![vec![[-0.5, -0.02], [-0.3, -0.2], [-0.13, 0.03], [0.32, -0.5], [0.5, -0.32], [-0.13, 0.42]]],
        "arrow" => vec![vec![[-0.5, -0.14], [0.08, -0.14], [0.08, -0.4], [0.5, 0.0], [0.08, 0.4], [0.08, 0.14], [-0.5, 0.14]]],
        // a footprint
        _ => {
            let a = linspace_open(0.0, TAU, 40);
            vec![a.iter().map(|a| [0.21 * a.cos() + 0.02 * a.sin().powi(2), 0.3 * a.sin() - 0.17]).collect(),
                 a.iter().map(|a| [0.15 * a.cos(), 0.15 * a.sin() + 0.33]).collect()]
        }
    }
}
