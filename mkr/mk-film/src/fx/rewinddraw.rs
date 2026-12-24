//! What a rewind draws on a frame: the picture it is wound to, torn at the jumps, and the player's bar slapped down on it.

use anyhow::Result;
use mk_base::rng::Rng;
use mkr_post::fx::pieces::{Art, Bar, Laid, Pieces};
use mkr_post::fx::recipe::{File, Recipe, Step};
use mkr_post::fx::{Op, figure};

use super::parts::Affine;
use super::rewind::{Piece, Rewind};
use super::run::{Film, FrameFx, missing};
use super::{Fx, f32s, split};

/// How a piece is slapped down: how large it comes, for how long it falls, how it squashes as it lands (and how that dies
/// away and rings, seconds), how far it is turned (degrees) and from how high (frame heights).
const BIG: f64 = 1.55;
const FALL: f64 = 0.08;
const SQUASH: [f64; 3] = [0.14, 0.07, 0.17];
const SPIN: f64 = 9.0;
const DROP: f64 = 0.04;
/// The playhead under the finger: its squash, and the size it is held at.
const PRESS: [f64; 3] = [0.12, 0.06, 0.16];
const HELD: f64 = 0.9;
/// Frame heights: the mark's middle from the bar's left end, and the counter's from the mark's.
const MARK: [f64; 2] = [0.075, -0.062];
const COUNTER: f64 = 0.135;
/// Every so many ticks a long one.
const LONG: usize = 5;
/// The widest a counter shows: its tag is cut to it.
const WIDEST: &str = "8:88.8";

fn spring(t: f64, [a, td, tp]: [f64; 3]) -> f64 {
    if t >= 0.0 { a * (-t / td).exp() * (2.0 * std::f64::consts::PI * t / tp).cos() } else { a }
}

/// How a piece comes down: its size each way, its turn, how far it is from its place (frame heights) and its lift, 0..1.
struct Slap {
    size: [f64; 2],
    turn: f64,
    down: f64,
    lift: f64,
}

/// The map from a piece's px about its middle to the frame's, its middle at `c`.
fn about(c: [f64; 2], s: [f64; 2], degrees: f64) -> Affine {
    let (sn, cs) = degrees.to_radians().sin_cos();
    [[cs * s[0], sn * s[1], c[0]], [-sn * s[0], cs * s[1], c[1]]]
}

/// A clip second as a player counts it.
fn counted(sec: f64) -> String {
    let d = (sec.max(0.0) * 10.0 + 1e-6).floor() as i64;
    format!("{}:{:02}.{}", d / 600, d / 10 % 60, d % 10)
}

impl Rewind {
    /// The first frame of the pose on `frame`.
    fn posed(&self, frame: i64) -> i64 {
        let Some(s) = self.segment(frame) else { return frame };
        let (k, _) = self.pose(s, frame);
        if self.fps <= 0.0 {
            return s.f + k;
        }
        (s.f + (k as f64 * (self.frame_rate / self.fps) - 1e-6).ceil() as i64).max(s.f)
    }

    /// The clip second the playhead stands at: dragged steadily, and a little of the way to the second shown.
    fn placed(&self, fx: &Fx, frame: i64) -> f64 {
        let sec = self.shown(frame).0;
        if self.segment(frame).is_none() || self.snap >= 1.0 {
            return sec;
        }
        let a = self.map[0].f - 1;
        let (s0, s1) = (self.shown(a).0, self.shown(fx.f1 - 1).0);
        let u = (self.posed(frame) - a) as f64 / (self.posed(fx.f1 - 1) - a).max(1) as f64;
        let steady = s0 + (s1 - s0) * u.clamp(0.0, 1.0);
        steady + self.snap * (sec - steady)
    }

    fn slapped(&self, frame: i64, way: f64) -> Option<Slap> {
        let u = (frame - self.land_frame) as f64 / self.frame_rate;
        if u < -FALL - 1e-9 {
            return None;
        }
        if u < 0.0 {
            let q = (1.0 + u / FALL).max(0.0).powi(2);
            let s = BIG + (1.0 - BIG) * q;
            let lift = ((1.0 - q) * (BIG - 1.0) / 0.5 + 0.15).min(1.0);
            return Some(Slap { size: [s; 2], turn: SPIN * (1.0 - q) * way, down: -DROP * (1.0 - q), lift });
        }
        let q = spring(u, SQUASH);
        Some(Slap { size: [1.0 + q, 1.0 - q], turn: spring(u, [0.35 * SPIN, 2.0 * SQUASH[1], 1.6 * SQUASH[2]]) * way, down: 0.0, lift: 0.0 })
    }

    fn barred(&self, frame: i64, [w, h]: [f64; 2]) -> Option<(Affine, f64)> {
        let s = self.slapped(frame, 1.0)?;
        let b = &self.bar;
        let c = [(b.at[0] + 0.5 * b.length) * w - 0.5, b.at[1] * h - 0.5 + s.down * h];
        Some((about(c, s.size, b.tilt + s.turn), s.lift))
    }

    /// The playhead's middle on a bar laid by `m`.
    fn head_at(&self, fx: &Fx, m: &Affine, frame: i64, w: f64) -> [f64; 2] {
        let x = ((self.placed(fx, frame) / self.duration).clamp(0.0, 1.0) - 0.5) * self.bar.length * w;
        [m[0][0] * x + m[0][2], m[1][0] * x + m[1][2]]
    }

    /// Where a hand on the playhead of `fx` is, px: before the bar is down, where it lands.
    pub fn grip(&self, fx: &Fx, frame: i64, wh: [f64; 2]) -> [f64; 2] {
        let f = frame.max(fx.f0).max(self.land_frame).min(fx.f1 - 1);
        self.barred(f, wh).map_or([0.0; 2], |(m, _)| self.head_at(fx, &m, f, wh[0]))
    }

    fn mark_at(&self, [w, h]: [f64; 2]) -> [f64; 2] {
        match self.mark.as_ref().and_then(|m| m.at) {
            Some(at) => [at[0] * w - 0.5, at[1] * h - 0.5],
            None => [self.bar.at[0] * w - 0.5 + MARK[0] * h, self.bar.at[1] * h - 0.5 + MARK[1] * h],
        }
    }

    pub(super) fn wound(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        let (sec, g) = self.shown(frame);
        if let Some(s) = self.segment(frame) {
            self.picture(cx, fx, frame, g, self.ghost(s, frame), out)?;
            if let Some(tear) = &self.tear {
                let age = (frame - s.f) as f64;
                let level = tear.base.max((-age / self.frame_rate / tear.decay).exp());
                if level > 0.0 {
                    let seg = self.map.iter().filter(|m| m.f <= s.f).count() - 1;
                    let step = (age / (tear.hold * self.frame_rate) + 1e-6).floor() as i64;
                    let r = Rng::new([self.seed, fx.index as i64, seg as i64, step]);
                    let shift = tear.shift * f64::from(cx.size[0]) * level;
                    out.push(Op::Split(split::torn(cx.size[1], r, tear.bands, shift, tear.share, tear.rgb * cx.px * level)));
                }
            }
        }
        self.player(cx, fx, frame, sec, out)
    }

    /// The picture of frame `g`, and the one before the jump through it, each as it reached the entry.
    fn picture(&self, cx: &FrameFx, fx: &Fx, frame: i64, g: i64, ghost: Option<(i64, f64)>, out: &mut Vec<Op>) -> Result<()> {
        if g == frame && ghost.is_none() {
            return Ok(());
        }
        let (mut files, mut steps) = (Vec::new(), Vec::new());
        let mut plane = |g: i64, name: &'static str| -> Result<()> {
            if g == frame {
                steps.push(Step::Copy { from: "in".into(), to: name.into() });
                return Ok(());
            }
            let (of, ops) = cx.reached(fx, g)?;
            let path = cx.frame(of).ok_or_else(|| missing(format!("fx {} (rewind): the frame it scrubs back to, {of}, is not there", fx.index)))?;
            steps.push(Step::Read { file: files.len(), to: name.into() });
            files.push(File::Picture(path));
            if !ops.is_empty() {
                steps.push(Step::Ops { on: name.into(), ops, first: None });
            }
            Ok(())
        };
        plane(g, "wound")?;
        let mut reads = vec!["wound".into()];
        let (mut a, mut code) = (0.0, "return vec4<f32>(wound(p).rgb, 1.0);");
        if let Some((g, strong)) = ghost {
            plane(g, "ghost")?;
            reads.push("ghost".into());
            (a, code) = (strong, "return vec4<f32>(wound(p).rgb * (1.0 - a) + ghost(p).rgb * a, 1.0);");
        }
        steps.push(Step::Formula { to: "out".into(), size: None, area: None, reads, values: vec![("a".into(), a as f32)], code: code.into() });
        out.push(Op::Recipe(Recipe { files, steps, of: None }));
        Ok(())
    }

    /// The bar, its playhead, the mark and the counter.
    fn player(&self, cx: &FrameFx, fx: &Fx, frame: i64, sec: f64, out: &mut Vec<Op>) -> Result<()> {
        let wh = cx.wh();
        let ([w, h], px, seed) = (wh, cx.px, self.seed as u64);
        let Some((m, lift)) = self.barred(frame, wh) else { return Ok(()) };
        let shadow = |lift: f64, flat: f64| self.shadow.as_ref().map(|s| figure::Shadow {
            color: f32s(s.color),
            offset: s.offset.map(|o| o * (1.0 - 0.65 * flat) * h * (1.0 + 2.5 * lift)),
            blur: s.blur * px * (1.0 + 1.5 * lift),
            alpha: s.alpha * (1.0 - 0.3 * flat) * (1.0 - 0.35 * lift),
        });
        let (mut arts, mut laid) = (Vec::with_capacity(4), Vec::with_capacity(4));
        let mut put = |art: Art, m: &Affine, shadow, played| {
            laid.push(Laid { art: arts.len(), m: [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]], shadow, played });
            arts.push(art);
        };
        let b = &self.bar;
        let ticks = if b.ticks > 0.0 { (self.duration / b.ticks + 1e-6).floor() as usize + 1 } else { 0 };
        put(Art::Bar(Bar {
            length: b.length * w,
            height: b.height * h,
            color: f32s(b.color),
            played: b.played.map(f32s),
            ink: f32s(b.ink),
            marks: (0..ticks).map(|k| (k as f64 * b.ticks / self.duration, k % LONG == 0)).collect(),
            seed,
            px,
        }), &m, shadow(lift, 0.0), Some((self.placed(fx, frame) / self.duration).clamp(0.0, 1.0)));
        let c = self.head_at(fx, &m, frame, w);
        let u = (frame - self.press_frame) as f64 / self.frame_rate;
        let (size, flat) = if u < 0.0 { (1.0, 0.0) } else { (HELD - spring(u, PRESS), 1.0) };
        let head = Art::Head { size: self.head.size * h, color: f32s(self.head.color), rim: self.head.rim * px, seed };
        put(head, &[[m[0][0] * size, m[0][1] * size, c[0]], [m[1][0] * size, m[1][1] * size, c[1]]], shadow(lift, flat), None);
        let mark = self.mark_at(wh);
        let lay = |p: &Piece, at: [f64; 2], way: f64| {
            let s = self.slapped(frame, way)?;
            Some((about([at[0], at[1] + s.down * h], s.size, p.tilt + s.turn), s.lift))
        };
        if let Some(p) = &self.mark
            && let Some((m, lift)) = lay(p, mark, -1.0) {
                put(Art::Mark { size: p.size * h, color: f32s(p.color), ink: f32s(p.ink), seed }, &m, shadow(lift, 0.0), None);
            }
        if let (Some(p), Film::Any(font)) = (&self.counter, cx.film(fx))
            && let Some(font) = font.downcast_ref::<String>()
            && let Some((m, lift)) = lay(p, p.at.map_or([mark[0] + COUNTER * h, mark[1]], |a| [a[0] * w - 0.5, a[1] * h - 0.5]), 1.0) {
                let art = Art::Counter { text: counted(sec), widest: WIDEST.into(), cap: p.size * h, color: f32s(p.color), ink: f32s(p.ink), font: font.clone(), seed };
                put(art, &m, shadow(lift, 0.0), None);
            }
        out.push(Op::Pieces(Pieces { arts, laid, strength: 1.0 }));
        Ok(())
    }
}
