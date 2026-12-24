//! What post makes of each frame: the grade of `[post]`, and the ops mkr-post draws on the frame's picture before it, the
//! cut's effect first, then the frame effects, then a melt. Grade A; the grain and the vignette, grade C (float32 as
//! numpy and OpenCV round them, to the last bit or two).

use crate::craft::{Crafts, Slot};
use crate::cut::insert::{self, Opening, Phase, Split};
use crate::cut::layers::plate_fx;
use crate::cut::portal::{Face, LensBand, Portal, PortalKind};
use crate::cut::spans::{PostSpan, post_spans};
use crate::cut::spec::{Ring, Rgb};
use crate::cut::transition::{Centre, Page, SpinBack, slice_normal, slice_reach};
use crate::cut::{CutPlan, Effect, Glitch, Insert, Motion, Shape, Transition};
use crate::fx::chk::Map;
use crate::fx::run::{Missing, missing};
use crate::fx::tiles::{self, Tile};
use crate::fx::{At, FrameFx, Fx, Reads, Under, eyes, laid, lanes, lettering};
use anyhow::{Context, Result, bail};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use mk_base::table::{self, Table};
use mk_base::tween;
use mkr_post::fx::craft::{Craft, Laid};
use mkr_post::fx::kit::Plate;
use mkr_post::fx::vsticker::{Part, Video};
use mkr_post::fx::{Op, columns, cut as draw, figure, iris, mandala, page, peel, quad, ring, shatter, tear};
use mkr_post::job;
use rayon::prelude::*;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use toml::Value;

/// The weights of a colour's light, as post weighs it.
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

fn f32s(c: Rgb) -> [f32; 3] {
    c.map(|x| x as f32)
}

fn light(c: [f32; 3]) -> f32 {
    c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
}

/// `[post]`, or a span of it: how the finished picture is graded.
#[derive(Clone, Debug)]
pub struct Grading {
    pub saturation: f64,
    /// What the kept materials' own saturation is over that.
    pub keep_delta: f64,
    pub pivot: f64,
    pub contrast: f64,
    /// The colours the shadows and the highlights go toward, and by how much.
    pub split: Option<([f32; 3], [f32; 3], f64)>,
    /// The darkest colour, and how far above it the shadows roll off.
    pub floor: Option<([f32; 3], f64)>,
    pub vignette: f64,
    pub grain: Grain,
    pub halation: Option<Halation>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grain {
    pub amount: f64,
    /// Px a grain takes.
    pub size: f64,
    pub seed: i64,
}

/// The glow round what is bright: how strong, how far (frame heights), above which light, in which colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Halation {
    pub strength: f64,
    pub radius: f64,
    pub threshold: f64,
    pub tint: [f32; 3],
}

fn slot(t: &Table, key: &str, default: &str, pal: &Palette) -> Result<[f32; 3]> {
    let c = palette::srgb(palette::resolve(t.str(key, default)?, pal)?);
    c.map(f32s).with_context(|| format!("{} {key}", t.what()))
}

impl Grading {
    pub fn of(post: &toml::Table, pal: &Palette, what: &str) -> Result<Grading> {
        let p = Table::new(post, what);
        let none = toml::Table::new();
        let part = |k: &str| match post.get(k) {
            Some(Value::Table(t)) => Some(Table::new(t, format!("{what} {k}"))),
            _ => None,
        };
        let saturation = p.f64("saturation", 1.06)?;
        let keep = part("keep").map(|k| k.f64("saturation", 1.0)).transpose()?.unwrap_or(1.0);
        let g = part("grain").unwrap_or(Table::new(&none, format!("{what} grain")));
        let floor = match post.get("floor") {
            None => Some(palette::darkest(pal)?),
            Some(v) if table::truthy(v) => Some(palette::resolve(p.str_req("floor")?, pal)?),
            Some(_) => None,
        };
        let split = |s: Table| -> Result<_> {
            Ok((slot(&s, "shadows", "iris", pal)?, slot(&s, "highlights", "gold", pal)?, s.f64("amount", 0.06)?))
        };
        let glow = |h: Table| -> Result<Halation> {
            Ok(Halation {
                strength: h.f64("strength", 0.22)?,
                radius: h.f64("radius", 0.012)?,
                threshold: h.f64("threshold", 0.72)?,
                tint: slot(&h, "tint", "rose", pal)?,
            })
        };
        let some = |k: &str| part(k).filter(|t| !t.tab().is_empty());
        Ok(Grading {
            saturation,
            keep_delta: keep - saturation,
            pivot: p.f64("pivot", 0.6)?,
            contrast: p.f64("contrast", 1.1)?,
            split: some("split").map(split).transpose()?,
            floor: floor.map(|f| Ok::<_, anyhow::Error>((f32s(palette::srgb(f)?), p.f64("toe", 0.12)?))).transpose()?,
            vignette: p.f64("vignette", 0.12)?,
            grain: Grain {
                amount: g.f64("amount", 0.012)?,
                size: g.f64("size", 1.5)?.max(1.0),
                seed: g.f64("seed", 7.0)?.trunc() as i64,
            },
            halation: some("halation").map(glow).transpose()?,
        })
    }

    /// As mkr-post takes it.
    pub fn job(&self) -> job::Grade {
        job::Grade {
            saturation: self.saturation as f32,
            keep_delta: self.keep_delta as f32,
            pivot: self.pivot as f32,
            contrast: self.contrast as f32,
            split: self.split.map(|(shadows, highlights, amount)| job::Split {
                shadows: shadows.map(|v| v - 0.5),
                highlights: highlights.map(|v| v - 0.5),
                amount: amount as f32,
            }),
            floor: self.floor.map(|(rgb, toe)| {
                let yf = f64::from(light(rgb));
                let lim = yf + toe;
                job::Floor { rgb, yf: yf as f32, lim: lim as f32, lim_yf: (lim - yf) as f32, lo: (yf * 0.98) as f32 }
            }),
            halation: self.halation.map(|h| job::Halation { strength: h.strength, radius: h.radius, threshold: h.threshold, tint: h.tint }),
        }
    }

    /// What each pixel is multiplied by, darker toward the corners.
    pub fn vignette(&self, [w, h]: [u32; 2]) -> Vec<f32> {
        let (hw, hh) = (w as f32 / 2.0, h as f32 / 2.0);
        let row = |y: u32| {
            let dy = (y as f32 - hh) / hh;
            (0..w).map(move |x| {
                let r = f64::from(((x as f32 - hw) / hw).hypot(dy)) / std::f64::consts::SQRT_2;
                (1.0 - self.vignette * tween::pow(r.clamp(0.0, 1.0), 2.2)) as f32
            })
        };
        (0..h).flat_map(row).collect()
    }
}

/// How many pictures of grain a film goes through.
pub const GRAINS: usize = 8;

impl Grain {
    /// `GRAINS` pictures of grain, one after another: noise of `size` px, drawn out to the frame.
    pub fn pictures(&self, [w, h]: [u32; 2]) -> Vec<f32> {
        let (w, h) = (w as usize, h as usize);
        let (gw, gh) = (((w as f64 / self.size) as usize).max(2), ((h as f64 / self.size) as usize).max(2));
        // where each pixel falls between two of the noise, the ends held
        let between = |n: usize, m: usize| -> Vec<(usize, f32)> {
            let k = 1.0 / (n as f64 / m as f64);
            let one = |i: usize| {
                let x = (i as f64 + 0.5) * k - 0.5;
                let at = x.floor();
                if at < 0.0 {
                    (0, 0.0)
                } else if at as usize >= m - 1 {
                    (m - 1, 0.0)
                } else {
                    (at as usize, (x - at) as f32)
                }
            };
            (0..n).map(one).collect()
        };
        let blend = |a: f32, b: f32, f: f32| (b - a).mul_add(f, a);
        let (across, down) = (between(w, gw), between(h, gh));
        let mut rng = Rng::new(self.seed as u64);
        let noise: Vec<f32> = (0..GRAINS * gw * gh).map(|_| rng.standard_normal() as f32).collect();
        let mut wide = vec![0.0; GRAINS * gh * w];
        wide.par_chunks_mut(w).zip(noise.par_chunks(gw)).for_each(|(out, r)| {
            out.iter_mut().zip(&across).for_each(|(o, &(i, f))| *o = blend(r[i], r[(i + 1).min(gw - 1)], f));
        });
        let mut out = vec![0.0; GRAINS * h * w];
        out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            let (picture, (j, f)) = (&wide[y / h * gh * w..][..gh * w], down[y % h]);
            let (a, b) = (&picture[j * w..][..w], &picture[(j + 1).min(gh - 1) * w..][..w]);
            out.iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = blend(*a, *b, f));
        });
        out
    }
}

/// `[post]` whole: its grade, and those of its spans.
pub struct Grades {
    pub base: Grading,
    pub spans: Vec<(PostSpan, Grading)>,
    /// Screen type under the grade ("graded") or over it ("over").
    pub screen: &'static str,
    clock: (f64, i64),
}

impl Grades {
    pub fn of(data: &toml::Table, pal: &Palette, fps: f64, frame0: i64, last_frame: i64) -> Result<Grades> {
        let none = toml::Table::new();
        let post = data.get("post").and_then(Value::as_table).unwrap_or(&none);
        let screen = match post.get("screen").map(|s| s.as_str()) {
            None | Some(Some("graded")) => "graded",
            Some(Some("over")) => "over",
            _ => bail!(
                "[post] screen = {}: \"graded\" (the grade covers the screen type) or \"over\"",
                post.get("screen").repr()
            ),
        };
        let spans = post_spans(post, fps, frame0, last_frame)?;
        let spans = spans.into_iter().map(|s| Grading::of(&s.spec, pal, &s.name).map(|g| (s, g))).collect::<Result<_>>()?;
        Ok(Grades { base: Grading::of(post, pal, "[post]")?, spans, screen, clock: (fps, frame0) })
    }

    /// The span a frame is in (its place in `spans`), and how much of its grade is laid over the film's own (1: all of it).
    pub fn span(&self, frame: i64) -> Option<(usize, f64)> {
        let i = self.spans.iter().position(|(s, _)| s.from <= frame && frame < s.to)?;
        Some((i, self.spans[i].0.weight(frame, self.clock.0, self.clock.1))).filter(|(_, w)| *w > 0.0)
    }
}

/// One output's frames as mkr-post draws them.
pub struct Post<'a> {
    pub cut: &'a CutPlan,
    pub fx: &'a FrameFx<'a>,
    pub crafts: &'a Crafts,
    pub reads: &'a dyn Reads,
    /// The frame effects as they are drawn on the plates of the shots quads open on (onplate.rs `plates`).
    pub on_plates: &'a [(&'a str, FrameFx<'a>)],
    /// The [audio] hits file.
    pub hits: Option<&'a Map>,
    pub output: &'a str,
    pub size: [u32; 2],
    /// Of each entry, once asked over gaps: the first frame on which it lacks a picture (i64::MAX: none).
    pub lacks: &'a [OnceLock<i64>],
}

/// Craft type laid at one place of the chain.
type Group = (Slot, Vec<Laid>);

/// The sizes a plate's sprites are drawn at are this far apart; a sprite's shadow on the rim, shares of its size: across,
/// down, blurred, and its opacity.
const SEAT_STEP: f64 = 1.189_207_115_002_721;
const SEAT_SHADOW: [f64; 4] = [0.05, 0.07, 0.06, 0.35];

/// What a frame that the page at the clip's end turns onto is kept under.
const WRAP: &str = "wrap";

/// Shares of the frame as px (index coordinates).
fn px(p: [f64; 2], [w, h]: [f64; 2]) -> [f64; 2] {
    [p[0] * w - 0.5, p[1] * h - 0.5]
}

/// What is done where an effect lacks a layer or a frame: left out alone where that is allowed (`mk post --allow-gaps`),
/// or said.
#[derive(Default)]
pub struct Gaps {
    pub allowed: bool,
    /// How many effects were left out.
    pub left: usize,
}

impl Gaps {
    /// What `ops` puts on `out`, all of it or nothing.
    fn draw(&mut self, out: &mut Vec<Op>, ops: impl FnOnce(&mut Vec<Op>) -> Result<()>) -> Result<()> {
        let n = out.len();
        match ops(out) {
            Err(e) if self.allowed && e.is::<Missing>() => {
                out.truncate(n);
                self.left += 1;
                Ok(())
            }
            done => done,
        }
    }
}

impl Post<'_> {
    fn frame(&self) -> [f64; 2] {
        self.size.map(f64::from)
    }

    /// A length in px at 1080 on the short side, in this output's.
    fn thick(&self, width: f64) -> f64 {
        thick(width, self.size)
    }

    fn stroke(&self, r: Ring) -> draw::Stroke {
        draw::Stroke { width: self.thick(r.width), color: f32s(r.color) }
    }

    fn plate(&self, shot: &str, frame: i64) -> Result<Plate> {
        Ok(Plate { path: Some(self.reads.plate(shot, frame)?), ..Plate::default() })
    }

    fn seen(&self, key: &str, frame: i64) -> Result<([f64; 2], f64, f64)> {
        let s = self.reads.point(self.reads.slot(key), frame)?;
        Ok((px(s.p, self.frame()), s.m, s.depth))
    }

    fn entry(&self, fx: &Fx, frame: i64, out: &mut Vec<Op>, gaps: &mut Gaps) -> Result<()> {
        if gaps.allowed && frame > fx.f0 && self.broken(fx, frame) {
            gaps.left += 1;
            return Ok(());
        }
        gaps.draw(out, |out| match self.fx.ops(fx, frame, out)? {
            true => Ok(()),
            false => bail!("{} on frame {frame}: not drawn by mkr-post", fx.what()),
        })
    }

    /// Whether an entry that carries a picture from frame to frame lacked one before `frame`: it was left out there, so
    /// mkr-post holds nothing to go on from. (A mosh steps over a frame that is not there; it needs its first.)
    fn broken(&self, fx: &Fx, frame: i64) -> bool {
        let last = match fx.kind.name() {
            "mosh" => fx.f0 + 1,
            "film" | "sheet" | "trails" | "zap" => fx.f1,
            _ => return false,
        };
        let Some(known) = self.lacks.get(fx.index) else { return false };
        let first = *known.get_or_init(|| {
            let lacks = |g: &i64| self.fx.entry_at(fx, *g).and_then(|e| self.fx.ops(&e, *g, &mut Vec::new())).is_err_and(|e| e.is::<Missing>());
            (fx.f0.max(self.fx.first)..last).find(lacks).unwrap_or(i64::MAX)
        });
        first < frame
    }

    /// The entries on a frame, in table order, and the craft type laid between them.
    fn chain(&self, frame: i64) -> Result<(Vec<Cow<'_, Fx>>, Vec<Group>)> {
        let entries = self.fx.at_frame(frame).map(|fx| self.fx.entry_at(fx, frame)).collect::<Result<_>>()?;
        Ok((entries, self.crafts.groups(frame).into_iter().filter(|g| g.0 != Slot::Over).collect()))
    }

    /// `entries` with the type of `groups` laid just before the entry it is under, where that would be when it is not on
    /// this frame.
    fn draw<'e>(&self, entries: impl IntoIterator<Item = &'e Cow<'e, Fx>>, groups: Vec<Group>, frame: i64, out: &mut Vec<Op>, gaps: &mut Gaps) -> Result<()> {
        let mut groups = groups.into_iter().peekable();
        for e in entries {
            while let Some((_, laid)) = groups.next_if(|g| g.0 <= Slot::Before(e.index)) {
                out.push(Op::Craft(Craft { laid }));
            }
            self.entry(e, frame, out, gaps)?;
        }
        out.extend(groups.map(|(_, laid)| Op::Craft(Craft { laid })));
        Ok(())
    }

    /// The groups laid under an entry `which` picks, taken out of `groups`.
    fn under(&self, groups: &mut Vec<Group>, which: impl Fn(Option<Under>) -> bool) -> Vec<Group> {
        let of = |s: &Slot| if let Slot::Before(i) = s { self.fx.fxs.get(*i).map(|fx| fx.under) } else { None };
        groups.extract_if(.., |g| which(of(&g.0))).collect()
    }

    /// All that is drawn on a frame's picture before its screen type and its grade.
    pub fn ops(&self, frame: i64, gaps: &mut Gaps) -> Result<Vec<Op>> {
        let mut out = Vec::new();
        let (entries, mut groups) = self.chain(frame)?;
        match self.cut.effect(frame) {
            None => self.draw(&entries, groups, frame, &mut out, gaps)?,
            Some(effect) => {
                // an entry `under` the cut is on the picture before the transition, or on the shot coming in
                let coming = match effect {
                    Effect::Transition(t) if frame < t.cut => Some(t),
                    _ => None,
                };
                let mut plate = Vec::new();
                let comes = |e: &Fx| coming.is_some_and(|t| e.under == Under::Incoming && e.f0 >= t.first);
                let (mut new, early): (Vec<_>, Vec<_>) = entries.iter().filter(|e| e.under != Under::No).partition(|e| comes(e));
                if coming.is_some_and(|t| matches!(t.motion, Motion::Spin(_))) {
                    new.clear();
                }
                // the type under them goes where they go
                if !new.is_empty() {
                    let theirs = self.under(&mut groups, |under| under == Some(Under::Incoming));
                    self.draw(new, theirs, frame, &mut plate, gaps)?;
                }
                if !early.is_empty() {
                    let mine = self.under(&mut groups, |under| under != Some(Under::No));
                    self.draw(early, mine, frame, &mut out, gaps)?;
                }
                gaps.draw(&mut out, |out| {
                    match effect {
                        Effect::Transition(t) => out.push(self.transition(t, frame, plate)?),
                        Effect::Insert(i) => self.insert(i, frame, out)?,
                        Effect::Glitch(g) => out.push(self.glitch(g, frame)?),
                    }
                    Ok(())
                })?;
                self.draw(entries.iter().filter(|e| e.under == Under::No), groups, frame, &mut out, gaps)?;
            }
        }
        for t in &self.cut.transitions {
            let Motion::Melt(m) = &t.motion else { continue };
            let key = format!("melt.{}", t.index);
            if t.holds(frame) && let Some((width, offsets)) = t.melt_columns(frame, self.size, self.cut.frame0) {
                let mut op = columns::Columns {
                    held: None,
                    held_frame: 0,
                    incoming: None,
                    incoming_ops: Vec::new(),
                    over: m.over,
                    width,
                    offsets: offsets.into_iter().map(|o| o as i32).collect(),
                };
                if self.fx.first <= m.held && m.held < frame {
                    (op.held, op.held_frame) = (Some(key.clone()), m.held);
                    out.push(Op::Columns(op));
                } else {
                    let mut under = Vec::new();
                    if self.reads.frame(m.held).is_some() {
                        let (entries, groups) = self.chain(m.held)?;
                        self.draw(&entries, groups, m.held, &mut under, gaps)?;
                    }
                    gaps.draw(&mut out, |out| {
                        op.incoming = Some(self.reads.frame(m.held).ok_or_else(|| {
                            missing(format!("frame {}: not rendered (the melt on frame {frame} shows it)", m.held))
                        })?);
                        op.incoming_ops = under;
                        out.push(Op::Columns(op));
                        Ok(())
                    })?;
                }
            }
            if m.held == frame {
                out.push(Op::Hold(columns::Hold { key, frame }));
            }
        }
        Ok(out)
    }

    fn transition(&self, t: &Transition, frame: i64, under: Vec<Op>) -> Result<Op> {
        let size = self.frame();
        let [w, h] = size;
        let (k, n) = (frame - t.first, t.n);
        let plate = || -> Result<Plate> {
            let shot = t.plate.as_deref().unwrap_or(&t.into);
            Ok(Plate { ops: under.clone(), ..self.plate(shot, frame)? })
        };
        let point = |c: &Centre| match c {
            Centre::Frame { at } => Ok(px(*at, size)),
            Centre::Point { .. } => Ok(self.seen(&format!("t{}", t.index), t.first)?.0),
            _ => bail!("transition {}: center = \"figure\": mkr does not cut a figure out of its look", t.index),
        };
        let fps = self.cut.fps;
        Ok(match &t.motion {
            Motion::Slash(s) => {
                let diag = w.hypot(h);
                let [nx, ny] = slice_normal(s.angle);
                let normal = if s.dir == "left" { [-nx, -ny] } else { [nx, ny] };
                let extra = s.second.as_ref().map_or(0.0, |b| (b.width + b.offset.abs()) * diag);
                let reach = (nx.abs() * w + ny.abs() * h) / 2.0 + s.width * diag / 2.0 + extra;
                let pos = tween::lerp(-reach, reach, t.progress(k as f64));
                let mut bands = Vec::new();
                if let Some(b) = &s.second {
                    let half = (s.width + b.width) * diag / 2.0 + b.offset.abs() * diag;
                    bands.push((pos + if b.offset < 0.0 { -half } else { half }, b.width * diag, f32s(b.color)));
                }
                bands.push((pos, s.width * diag, f32s(s.color)));
                Op::Slash(draw::Slash { normal, pos, bands, plate: plate()? })
            }
            Motion::Whip(m) => {
                let across = matches!(m.dir, "left" | "right");
                let first = matches!(m.dir, "left" | "up");
                let span = if across { w } else { h };
                let u = t.progress(k as f64);
                let speed = (t.progress(k as f64 + 0.5) - t.progress(k as f64 - 0.5)) * span;
                let blur = mk_base::np::rint(speed.abs() * m.blur) as i64;
                Op::Whip(draw::Whip { across, first, start: if first { u } else { 1.0 - u } * span, blur, plate: plate()? })
            }
            Motion::Slice(s) => {
                let (centre, normal) = (point(&s.center)?, slice_normal(s.angle));
                let gone = slice_reach(size, centre, normal).map(|r| t.progress(k as f64) * r);
                Op::Slice(draw::Slice { centre, normal, gone, edge: s.edge.map(|e| self.stroke(e)), plate: plate()? })
            }
            Motion::Spin(s) => {
                let st = t.spin_state(frame).context("a spin off its window")?;
                let back = match s.back {
                    SpinBack::Mirror => None,
                    SpinBack::Colour(c) => Some(f32s(c)),
                };
                Op::Spin(draw::Spin { centre: point(&s.center)?, turn: st.turn, scale: st.scale, smear: st.smear, back })
            }
            Motion::Page(p) => Op::Page(self.page(p, t.progress(k as f64), plate()?)),
            Motion::Shatter(s) => Op::Shatter(shatter::Shatter {
                impact: point(&s.center)?,
                material: s.material.to_owned(),
                count: s.count as usize,
                seed: s.seed,
                crack: s.crack,
                shadow: s.shadow,
                back: f32s(s.back),
                ink: f32s(s.ink),
                k,
                n,
                fps,
                plate: plate()?,
            }),
            Motion::Peel(_) | Motion::Tear(_) => {
                let mut op = torn(t, frame, self.size, fps).context("not torn")?;
                if let Op::Peel(peel::Peel { plate: under, .. }) | Op::Tear(tear::Tear { plate: under, .. }) = &mut op {
                    *under = plate()?;
                }
                op
            }
            m => bail!("transition {} ({}): not drawn by mkr-post", t.index, m.name()),
        })
    }

    /// A page `u` of the way over what is under it.
    fn page(&self, p: &Page, u: f64, plate: Plate) -> page::Page {
        let [w, h] = self.frame();
        let a = p.angle.to_radians();
        let (bx, by) = match p.dir {
            "left" => (1.0, 0.0),
            "right" => (-1.0, 0.0),
            "up" => (0.0, 1.0),
            _ => (0.0, -1.0),
        };
        let normal = [bx * a.cos() - by * a.sin(), bx * a.sin() + by * a.cos()];
        let along = [[-0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5]].map(|[x, y]| x * normal[0] + y * normal[1]);
        let radius = p.radius * w.min(h);
        let from = along.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let to = along.into_iter().fold(f64::INFINITY, f64::min) - radius - 1.0;
        let line = tween::lerp(from, to, u);
        page::Page { normal, from, line, radius, back: f32s(p.back), through: p.through, shadow: p.shadow, plate }
    }

    /// The page at the clip's end turned over its first frame: what the finished `frame` is turned as (a job's `turn`), and
    /// the name a frame of the clip is kept under for it (a job's `kept`), where they are on it. A job counts its frames
    /// from the clip's first.
    pub fn wrap(&self, frame: i64) -> (Option<page::Page>, Option<String>) {
        let Some((t, still)) = self.cut.wrap_of().and_then(|t| Some((t, t.still()?))) else { return (None, None) };
        let turn = match &t.motion {
            Motion::Page(p) if t.holds(frame) => {
                let under = Plate { held: Some(WRAP.to_owned()), held_frame: still - self.cut.frame0, ..Plate::default() };
                Some(self.page(p, t.progress((frame - t.first) as f64), under))
            }
            _ => None,
        };
        (turn, (frame == still).then(|| WRAP.to_owned()))
    }

    /// A video in a shape of `size` px, about `focus` where their shapes differ.
    fn video(&self, ins: &Insert, v: &insert::Video, frame: i64, size: [u32; 2], focus: [f64; 2]) -> Result<Video> {
        let what = || format!("insert {}: clip {}", ins.index, v.src.repr());
        let clip = self.reads.clip(&v.src).with_context(what)?;
        let index = clip.index((frame - ins.f0) as f64 / self.cut.fps, v.start, v.rate, v.loops).with_context(what)?;
        let back = f32s(v.back);
        if v.fit == "cover" {
            return Ok(Video { part: laid::part(&clip, index, None, size, focus, v.mirror), size, at: [0; 2], back });
        }
        let own = clip.size();
        let s = (0..2).map(|i| f64::from(size[i]) / f64::from(own[i])).fold(f64::INFINITY, f64::min);
        let fitted = [0, 1].map(|i| (mk_base::np::rint(f64::from(own[i]) * s) as u32).clamp(1, size[i]));
        let part = Part { source: clip.opencv, index, crop: [0, 0, own[0], own[1]], size: fitted, cubic: s >= 1.0, mirror: v.mirror };
        Ok(Video { part, size, at: [0, 1].map(|i| (size[i] - fitted[i]) / 2), back })
    }

    fn glitch(&self, g: &Glitch, frame: i64) -> Result<Op> {
        let path = Some(self.reads.bare(&format!("g{}", g.index), frame)?);
        Ok(Op::Glitch(draw::Glitch {
            bare: Plate { path, ..Plate::default() },
            k: frame - g.f0,
            n: g.f1 - g.f0,
            seed: g.seed as u64,
            shift: g.shift,
            split: self.thick(g.split),
            colors: g.colors.map(f32s),
        }))
    }

    fn insert(&self, ins: &Insert, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        let size = self.frame();
        let anchor = || self.seen(&format!("i{}", ins.index), frame);
        // the shot inside a shape, none where a video is
        let inner = || ins.shot().map_or_else(|| Ok(Plate::default()), |s| self.plate(s, frame));
        let op = match &ins.shape {
            Shape::Split(s) => self.split(ins, s, frame, inner()?)?,
            Shape::Thought(s) => {
                let (anchor, per_metre, _) = anchor()?;
                let b = ins.bubble(frame)?.context("a thought off its window")?;
                let g = s.place_in(self.output);
                Op::Thought(draw::Thought {
                    anchor,
                    per_metre,
                    radius: s.radius,
                    size: g.size,
                    ratio: g.ratio,
                    offset: g.offset,
                    outline: self.stroke(s.outline),
                    dots: b.dots,
                    bubble: b.bubble,
                    p: (b.phase == Phase::Expand).then_some(b.p),
                    turn: s.expand.turn,
                    plate: inner()?,
                })
            }
            Shape::Iris(s) => {
                let (anchor, per_metre, _) = anchor()?;
                let st = ins.opening(frame as f64).context("an iris off its window")?;
                let c = s.circle(st, self.output, size, anchor, per_metre);
                if let Some(r) = &s.ring {
                    if s.clip.is_some() && matches!(r.kind, PortalKind::Lens { .. }) {
                        bail!("insert {} (iris): a lens round a video: it mirrors a shot alone", ins.index);
                    }
                    out.push(Op::Ring(self.ring(ins, r, frame, &c, inner()?)?));
                }
                let clip = s.clip.as_ref().map(|v| self.video(ins, v, frame, self.size, [0.5; 2])).transpose()?;
                Op::Iris(iris::Iris {
                    centre: c.centre,
                    radius: c.radius,
                    k: c.k,
                    at: c.at,
                    glint: c.glint,
                    rim: s.rim.map(|r| iris::Rim {
                        width: r.width,
                        fringe: self.thick(r.fringe),
                        dark: r.dark,
                        color: f32s(r.color),
                        light: f32s(r.light),
                    }),
                    edge: s.edge.map(|e| self.stroke(e)),
                    plate: inner()?,
                    clip,
                })
            }
            Shape::Quad(q) => {
                let mut seen = [[0.0; 3]; 4];
                for (k, s) in seen.iter_mut().enumerate() {
                    let (p, _, depth) = self.seen(&format!("i{}c{k}", ins.index), frame)?;
                    *s = [p[0], p[1], depth];
                }
                let o = q.opening(ins.index, frame, seen, size)?;
                let narrow_ops = self.on_plate(&q.shot, frame)?;
                let edge = !q.wide || narrow_ops.is_some();
                let plates = self.cut.quad_plates(ins, q, frame, &self.cut.reads);
                let path = |s: &String| self.reads.plate(s, frame);
                let narrow = plates.get(usize::from(!edge)).map(path).transpose()?;
                let wide = if edge { None } else { Some(path(&plates[0])?) };
                let key = format!("i{}f", ins.index);
                Op::Quad(quad::Quad {
                    wide,
                    narrow,
                    front: if q.front.is_empty() { None } else { Some(self.reads.figure(&key, frame)?) },
                    edge,
                    narrow_ops: narrow_ops.unwrap_or_default(),
                    h: o.h.map(|x| x as f32),
                    edges: o.edges.map(|e| e.map(|x| x as f32)),
                    centre: o.centre.map(|x| x as f32),
                    half: o.half.map(|x| x as f32),
                    s: o.s as f32,
                    shadow: o.shadow.map(|x| x as f32),
                    color: f32s(o.color),
                    narrow_full: 0.75,
                })
            }
        };
        out.push(op);
        Ok(())
    }

    /// What the frame effects on `shot`'s plate draw on it, None where it has none. One that reads other frames, or that
    /// mkr-post does not draw, is not on it: the opening shows the shot without it.
    fn on_plate(&self, shot: &str, frame: i64) -> Result<Option<Vec<Op>>> {
        let mut any = plate_fx(&self.cut.reads, shot, frame).peekable();
        if any.peek().is_none() {
            return Ok(None);
        }
        let Some((_, on)) = self.on_plates.iter().find(|(s, _)| *s == shot) else {
            bail!("the frame effects on shot {}'s plate were not planned", shot.repr());
        };
        let mut out = Vec::new();
        for r in any {
            let fx = on.fxs.iter().copied().find(|e| e.index == r.index).context("a frame effect that is not there")?;
            let fx = on.entry_at(fx, frame)?;
            let at = At { frame, frame0: on.frame0, fps: on.fps, hits: None };
            if fx.sources(&at)?.is_empty() {
                let n = out.len();
                if !on.ops(&fx, frame, &mut out)? {
                    out.truncate(n);
                }
            }
        }
        Ok(Some(out))
    }

    /// The ring round an iris at `c`, its picture inside `plate`.
    fn ring(&self, ins: &Insert, r: &Portal, frame: i64, c: &insert::Circle, plate: Plate) -> Result<ring::Ring> {
        let rgb = f32s;
        let kind = match &r.kind {
            PortalKind::Vinyl { rpm, color, label, sheen } => {
                ring::Kind::Vinyl { rpm: *rpm, color: rgb(*color), label: label.map(rgb), sheen: *sheen }
            }
            PortalKind::Plate { color, band, .. } => ring::Kind::Plate { color: rgb(*color), band: band.map(rgb) },
            PortalKind::Lens { chroma, tint, bands, .. } => {
                let tube = |b: &LensBand| ring::Tube {
                    a: b.a, b: b.b, turn: b.turn, phase: b.phase, breaks: b.breaks.clone(), zoom: b.zoom, flip: b.flip,
                };
                ring::Kind::Lens { chroma: *chroma, tint: rgb(*tint), bands: bands.iter().map(tube).collect() }
            }
        };
        Ok(ring::Ring {
            ring: ring::Look { size: r.size, light: rgb(r.light), shade: rgb(r.shade), kind },
            centre: c.centre,
            radius: c.radius,
            t: (frame - ins.f0) as f64 / self.cut.fps,
            k: c.k,
            at: c.at,
            plate,
            seated: self.seated(ins, r, frame, c)?,
        })
    }

    /// The sprites standing round a plate's rim, on soft shadows, their eyes swinging as the rim turns and grows.
    fn seated(&self, ins: &Insert, r: &Portal, frame: i64, c: &insert::Circle) -> Result<Vec<Op>> {
        let (PortalKind::Plate { count, scale, orient, turn, seed, sprites: Some(refs), face, .. }, Shape::Iris(iris)) = (&r.kind, &ins.shape) else {
            return Ok(Vec::new());
        };
        let size = scale * c.radius;
        if size < 2.0 {
            return Ok(Vec::new());
        }
        // a tile is drawn at a size near its own, a step of these apart, and scaled
        let step = SEAT_STEP.powf(mk_base::np::rint(size.log(SEAT_STEP)));
        let out = self.frame();
        let (fps, frame0) = (self.cut.fps, self.cut.frame0);
        let seat = r.seat();
        let upright = *orient != "radial";
        let place = |t: f64, j: i64, circle: &insert::Circle| {
            let turned = (360.0 * j as f64 / *count as f64 + turn * t).rem_euclid(360.0);
            let a = turned.to_radians();
            let at = seat * circle.radius;
            ([circle.centre[0] - at * a.sin(), circle.centre[1] - at * a.cos()], if upright { 0.0 } else { turned })
        };
        let found = self.reads.sprites(refs)?;
        let shown = r.shown(*seed, found.len());
        let what = || format!("insert {} (iris)", ins.index);
        let mut tiles = Vec::new();
        for s in &found {
            tiles.push(tiles::sprite(self.fx, s, step, 0.0, face.as_ref()).with_context(what)?);
        }
        let hits = face.as_ref().map_or(Ok(Vec::new()), |f| self.kicks(f)).with_context(what)?;
        let (anchor, per_metre, _) = self.seen(&format!("i{}", ins.index), frame)?;
        let circles: RefCell<HashMap<u64, insert::Circle>> = RefCell::default();
        let circle_at = |t: f64| {
            *circles.borrow_mut().entry(t.to_bits()).or_insert_with(|| {
                let shut = Opening { phase: Phase::None, open: 0.0, p: 0.0 };
                let state = ins.opening(frame0 as f64 + t * fps).unwrap_or(shut);
                iris.circle(state, self.output, out, anchor, per_metre)
            })
        };
        let [dx, dy, blur, alpha] = SEAT_SHADOW;
        let (off, blur) = ([dx * size, dy * size], blur * size);
        let shadow = figure::Shadow { color: f32s(r.shade), offset: off, blur, alpha };
        let mut stickers = Vec::new();
        for j in 0..*count {
            let i = shown[j as usize % shown.len()];
            let tile = &tiles[i];
            let (at, angle) = place((frame - ins.f0) as f64 / fps, j, c);
            let m = tiles::placed(tile.anchor, at, angle, size / step, false);
            let Some((area, warp)) = tiles::laid(self.fx, tile.size, &m, Some((off, blur))) else { continue };
            let mut inks = Vec::new();
            if let (Some(face), Some(on)) = (face, &tile.face) {
                let laid = |t: f64| {
                    let c = circle_at(t);
                    let (at, angle) = place(((frame0 - ins.f0) as f64 + t * fps) / fps, j, &c);
                    tiles::placed(tile.anchor, at, angle, (scale * c.radius).max(1e-3) / step, false)
                };
                let look = eyes::looked_at(face, out, Some(c.centre));
                let swung = eyes::pupils(face, on, (frame - frame0) as f64 / fps, &hits, &[j], None, laid, look);
                inks = lettering::inks(self.fx, format_args!("i{}-{frame}-{j}", ins.index), eyes::pupil_inks(on, &m, swung, self.size))?;
            }
            stickers.push(mandala::Sticker { tile: Some(i), area, warp: Some(warp), opacity: 1.0, inks });
        }
        let tiles = tiles.iter().map(Tile::file).collect();
        Ok(vec![Op::Mandala(mandala::Mandala { back: mandala::Back::Picture, figure: None, pose: None, tiles, stickers, edge: None, shadow: Some(shadow), strength: 1.0 })])
    }

    /// The clip seconds that kick a face's pupils: its own, or its lane's.
    fn kicks(&self, face: &Face) -> Result<Vec<f64>> {
        match (&face.times, &face.lane) {
            (Some(t), _) => Ok(t.clone()),
            (None, None) => Ok(Vec::new()),
            (None, Some(lane)) => {
                let hits = self.hits.context("eyes: a lane needs the [audio] hits file (`mk timeline hits` writes it)")?;
                let choice = lanes::Choice { lane: lane.clone(), min_db: face.min_db, every: face.every };
                lanes::pick(hits, &choice, f64::NEG_INFINITY, f64::INFINITY)
            }
        }
    }

    fn split(&self, ins: &Insert, s: &Split, frame: i64, plate: Plate) -> Result<Op> {
        let l = s.layout_in(self.output, self.size);
        let across = matches!(l.side, "left" | "right");
        let axis = usize::from(!across);
        let length = self.frame()[axis];
        let panels = ins.halves(frame).context("a split off its window")?.panels(l.share, length, l.side);
        let at = |p: &insert::Panel| {
            let focus = if p.host { l.focus.host } else { l.focus.inner };
            let at = if !p.host && s.clip.is_some() { p.start } else { insert::panel_offset(*p, focus[axis], length) };
            draw::Panel { inner: !p.host, start: p.start, size: p.size, at }
        };
        let clip = s.clip.as_ref().map(|v| {
            // a video fills its half as it rests
            let mut half = self.size;
            half[axis] = (l.share * length).ceil() as u32;
            self.video(ins, v, frame, half, l.focus.inner)
        });
        Ok(Op::SplitPanels(draw::Split {
            across,
            panels: panels.iter().map(at).collect(),
            plate,
            clip: clip.transpose()?,
            divider: s.divider.map(|d| self.stroke(d)),
            dividers: insert::split_dividers(&panels, length).collect(),
        }))
    }
}

fn thick(width: f64, [w, h]: [u32; 2]) -> f64 {
    width * f64::from(w.min(h)) / 1080.0
}

/// A peel or a tear as it stands on `frame`, over nothing yet: before its window as its first frames lead into it, after
/// it as it ended.
pub fn torn(t: &Transition, frame: i64, size: [u32; 2], fps: f64) -> Option<Op> {
    let [w, h] = size.map(f64::from);
    let (k, n) = ((frame - t.first).min(t.n - 1), t.n);
    match &t.motion {
        Motion::Peel(p) => {
            let (line, phi) = p.fold((k + 1) as f64 / n as f64, [w, h]);
            Some(Op::Peel(peel::Peel {
                normal: p.normal(),
                line,
                radius: p.radius * w.min(h),
                phi,
                back: f32s(p.back),
                ink: f32s(p.ink),
                shadow: p.shadow,
                edge: p.edge.as_ref().map(|e| peel::Edge { color: f32s(e.color), width: thick(e.width, size), round: e.round * w.min(h) }),
                plate: Plate::default(),
            }))
        }
        Motion::Tear(s) => Some(Op::Tear(tear::Tear {
            center: s.center,
            angle: s.angle,
            from: s.from.to_owned(),
            jag: s.jag,
            run: s.run,
            seed: s.seed,
            shadow: s.shadow,
            back: f32s(s.back),
            ink: f32s(s.ink),
            k,
            n,
            fps,
            plate: Plate::default(),
        })),
        _ => None,
    }
}
