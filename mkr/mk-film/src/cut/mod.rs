//! The cut of a film: which shot is on each frame, the effects between and over the shots, and the layers they need
//! drawn beside the cut's own frames. The build (which cameras to key, over which frames), the render, post, the checks
//! and the site all read this one plan, made from `mk.toml` alone. Grade A.
//!
//! A window is the run of frames an effect changes. Its frames of the other shot are *plates*.

mod effects;
pub mod insert;
pub mod layers;
pub mod look;
pub mod medium;
pub mod portal;
pub mod quad;
pub mod rings;
pub mod shots;
pub mod spans;
pub mod spec;
pub mod transition;

pub use insert::{Insert, Shape};
pub use layers::{Figure, FxReads, FxTimes, Item, Layers, OwnPoint, figure_key};
pub use look::Look;
pub use spec::{Rgb, frame_of};
pub use transition::{Motion, Transition};

use anyhow::{Result, anyhow, bail};
use insert::{Host, MIN_WINDOW, Split, Thought};
use mk_base::palette::{self, Palette};
use mk_base::project::Project;
use mk_base::pyjson::{Repr, float};
use mk_base::table::{self, Table};
use serde::Serialize;
use spec::{entries, frames, needs_colours, rgb};
use std::collections::HashSet;
use toml::Value;
use transition::{Asked, Centre, normalize_transition};

/// A shot of the cut, on frames `from .. to`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Cut {
    pub name: String,
    pub from: i64,
    pub to: i64,
}

/// `[[glitch]]`: a figure torn into slices and two coloured ghosts.
#[derive(Clone, Debug, Serialize)]
pub struct Glitch {
    pub index: usize,
    pub from: f64,
    pub to: f64,
    pub objects: Vec<String>,
    pub seed: i64,
    /// The share of the frame's width a slice may move, and the ghosts' px apart at 1080 on the short side.
    pub shift: f64,
    pub split: f64,
    pub colors: [Rgb; 2],
    pub f0: i64,
    pub f1: i64,
    pub host: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CutPlan {
    pub fps: f64,
    pub frame0: i64,
    /// The shots of the cut by their start.
    pub cuts: Vec<Cut>,
    /// The shots that are not in it: effects take frames from them.
    pub plates: Vec<String>,
    pub transitions: Vec<Transition>,
    pub inserts: Vec<Insert>,
    pub glitches: Vec<Glitch>,
    /// The frame effects, in table order, and what each reads of the cut.
    #[serde(skip)]
    pub fx: Vec<crate::fx::Fx>,
    #[serde(skip)]
    pub reads: Vec<FxReads>,
    /// The frames of the windows, for those that may not lie under one (a rewind).
    #[serde(skip)]
    pub windows: Vec<Window>,
}

/// A run of frames and the entry that changes them, as an error names it.
#[derive(Clone, Debug)]
pub struct Window {
    pub first: i64,
    pub last: i64,
    pub what: String,
}

/// The sizes of the project's outputs.
pub(crate) fn sizes(data: &toml::Table) -> Vec<[f64; 2]> {
    entries(data, "output")
        .into_iter()
        .filter_map(|o| table::vector::<2>(o.as_table()?.get("size")?, "").ok())
        .collect()
}

fn name_of(shot: &toml::Table) -> &str {
    shot.get("name").and_then(Value::as_str).unwrap_or_default()
}

/// Whether a shot is flat in an output (a silhouette or the vector look): it has a figure a transition can take.
pub fn has_figure(shot: &toml::Table, output: &str) -> bool {
    let over = shot.get("aspect").and_then(|a| a.get(output)).and_then(|o| o.get("style"));
    matches!(over.or(shot.get("style")).and_then(Value::as_str), Some("silhouette" | "vector"))
}

impl CutPlan {
    pub fn new(proj: &Project) -> Result<CutPlan> {
        CutPlan::of(&proj.data, proj.fps, proj.frame0, &palette::of(&proj.data)?)
    }

    /// The plan of a project's tables with its colours from `pal`.
    pub fn of(data: &toml::Table, fps: f64, frame0: i64, pal: &Palette) -> Result<CutPlan> {
        let shots: Vec<&toml::Table> = entries(data, "shot").into_iter().filter_map(Value::as_table).collect();
        let (mut cuts, mut plates) = (Vec::new(), Vec::new());
        for s in &shots {
            let name = name_of(s).to_owned();
            if s.get("plate").is_some_and(table::truthy) {
                plates.push(name);
                continue;
            }
            let t = Table::new(s, format!("shot {}", name.repr()));
            if !t.has("from") || !t.has("to") {
                return Err(t.fail("needs from and to (or plate = true)"));
            }
            let at = |k: &str| -> Result<i64> { Ok(frame_of(t.f64_req(k)?, fps, frame0)) };
            cuts.push(Cut { from: at("from")?, to: at("to")?, name });
        }
        cuts.sort_by_key(|c| c.from);
        let mut plan = CutPlan {
            fps,
            frame0,
            cuts,
            plates,
            transitions: Vec::new(),
            inserts: Vec::new(),
            glitches: Vec::new(),
            fx: Vec::new(),
            reads: Vec::new(),
            windows: Vec::new(),
        };
        let by_name = |name: &str| shots.iter().rev().find(|s| name_of(s) == name).copied();
        // a melt slides a finished frame, an insert's too: only those two kinds may share frames
        let (mut melts, mut inserted) = (HashSet::new(), HashSet::new());
        for (i, raw) in entries(data, "transition").into_iter().enumerate() {
            let tr = plan.transition(i, normalize_transition(raw, pal)?, data, &by_name)?;
            if matches!(tr.motion, Motion::Melt(_)) {
                melts.insert(plan.windows.len() - 1);
            }
            plan.transitions.push(tr);
        }
        for (j, raw) in entries(data, "insert").into_iter().enumerate() {
            let ins = plan.insert(j, raw, data, pal, &by_name)?;
            inserted.insert(plan.windows.len() - 1);
            plan.inserts.push(ins);
        }
        for (i, raw) in entries(data, "glitch").into_iter().enumerate() {
            let g = plan.glitch(i, raw, pal)?;
            plan.glitches.push(g);
        }
        for a in 0..plan.windows.len() {
            for b in a + 1..plan.windows.len() {
                if (melts.contains(&a) && inserted.contains(&b)) || (melts.contains(&b) && inserted.contains(&a)) {
                    continue;
                }
                let (x, y) = (&plan.windows[a], &plan.windows[b]);
                let (lo, hi) = (x.first.max(y.first), x.last.min(y.last));
                if lo <= hi {
                    bail!("{} and {} overlap in frames {lo}..{hi}", x.what, y.what);
                }
            }
        }
        let length = data.get("project").and_then(|p| p.get("duration"));
        let length = length.map(|d| table::number(d, "[project] duration")).transpose()?;
        plan.take_effects(data, pal, length.map(|d| frame0 + frames(d, fps) - 1))?;
        Ok(plan)
    }

    fn transition<'a>(
        &mut self,
        index: usize,
        asked: Asked,
        data: &toml::Table,
        by_name: &dyn Fn(&str) -> Option<&'a toml::Table>,
    ) -> Result<Transition> {
        let Asked { at, dur, mut motion } = asked;
        let (fps, frame0, kind) = (self.fps, self.frame0, motion.name());
        let what = format!("transition {index} ({kind} at {} s)", float(at));
        let cut = frame_of(at, fps, frame0);
        let mut incoming: Vec<&Cut> = self.cuts.iter().filter(|c| c.from == cut).collect();
        let mut still = None;
        if motion.wraps() && incoming.is_empty() && self.clip_end(data)? == Some(cut) {
            // the clip's end: the loop's wrap onto its first frame
            incoming.extend(self.cut_at(frame0).map(|i| &self.cuts[i]));
            still = Some(frame0);
        }
        let [into] = incoming[..] else {
            let starts: Vec<String> = self.cuts.iter().map(|c| format!("{:.2}", (c.from - frame0) as f64 / fps)).collect();
            bail!(
                "{what}: {} start at that frame (cuts at {} s{})",
                if incoming.is_empty() { "no shot" } else { "several shots" },
                starts.join(", "),
                if motion.wraps() {
                    " or at the clip's end ([project] duration), the loop's wrap onto its first frame"
                } else {
                    ""
                }
            );
        };
        let before = self.cut_at(cut - 1).map(|i| &self.cuts[i]).filter(|b| still.is_some() || b.name != into.name);
        let before = before.ok_or_else(|| anyhow!("{what}: no shot before the cut"))?;
        let n = frames(dur, fps).max(MIN_WINDOW);
        let (mut first, mut last) = (cut - n, cut - 1);
        // where the shot after the cut ends
        let end = || self.cuts.iter().map(|c| c.from).filter(|f| *f > cut).fold(into.to, i64::min);
        if matches!(motion, Motion::Melt(_)) && still.is_none() {
            // inside the film a melt begins on its cut: the last picture before it held, over the new shot's frames
            (first, last) = (cut, cut + n - 1);
            if cut + n > end() {
                bail!(
                    "{what}: the {n}-frame melt after the cut runs past the end of shot {} (it is {} frames long); shorten \
                     `dur`",
                    into.name.repr(),
                    end() - cut
                );
            }
        } else if first < before.from {
            bail!(
                "{what}: the {n}-frame window starts before shot {} does (it is {} frames long); shorten `dur`",
                before.name.repr(),
                cut - before.from
            );
        }
        if let Motion::Spin(s) = &motion {
            let after = frames(s.after, fps).max(MIN_WINDOW);
            if cut + after > end() {
                bail!(
                    "{what}: the {after}-frame spin after the cut runs past the end of shot {} (it is {} frames long); \
                     shorten `after`",
                    into.name.repr(),
                    end() - cut
                );
            }
            last = cut + after - 1;
        }
        let (out, into) = (before.name.clone(), into.name.clone());
        let (matte, plate) = match &mut motion {
            Motion::Expand(_) => (Some(out.clone()), Some(into.clone())),
            Motion::Collapse(_) => (Some(into.clone()), Some(out.clone())),
            Motion::Spin(_) => (None, None),
            Motion::Melt(m) => {
                (m.held, m.over) = (still.unwrap_or(cut - 1), still.is_none());
                (None, None)
            }
            Motion::Page(p) => {
                p.still = still;
                (None, Some(into.clone()))
            }
            Motion::Slice(s) if s.center == Centre::Figure => (Some(out.clone()), Some(into.clone())),
            _ => (None, Some(into.clone())),
        };
        if let Some(m) = &matte {
            let names: Vec<&str> =
                entries(data, "output").into_iter().filter_map(|o| o.get("name").and_then(Value::as_str)).collect();
            let flat = |o: &&str| !by_name(m).is_some_and(|s| has_figure(s, o));
            if let Some(o) = (if names.is_empty() { vec!["main"] } else { names }).into_iter().find(flat) {
                let role = if kind == "slice" {
                    "its figure's centroid holds the cut (center = \"figure\")".to_owned()
                } else {
                    format!("its figure is the shape that {kind}s")
                };
                bail!(
                    "{what}: shot {} must have a flat look (style = \"silhouette\" or \"vector\") in output {}: {role}",
                    m.repr(),
                    o.repr()
                );
            }
        }
        self.windows.push(Window { first, last, what });
        Ok(Transition { index, at, dur, cut, n: last + 1 - first, first, last, out, into, matte, plate, motion })
    }

    /// The shot a window `f0 .. f1` lies in, whole.
    fn host(&self, what: &str, f0: i64, f1: i64) -> Result<&Cut> {
        let host = self.cut_at(f0).map(|i| &self.cuts[i]).filter(|h| f0 >= h.from);
        host.filter(|_| !self.cuts.iter().any(|c| f0 < c.from && c.from < f1)).ok_or_else(|| {
            anyhow!("{what}: it must lie inside one shot of the cut (no cut between {f0} and {})", f1 - 1)
        })
    }

    fn insert<'a>(
        &mut self,
        index: usize,
        raw: &Value,
        data: &toml::Table,
        pal: &Palette,
        by_name: &dyn Fn(&str) -> Option<&'a toml::Table>,
    ) -> Result<Insert> {
        let (t, shape) = insert::shape_of(raw)?;
        let (from, to, mut shape) = match shape {
            "split" => {
                let (a, b, s) = Split::read(&t, pal)?;
                (a, b, Shape::Split(Box::new(s)))
            }
            "iris" => {
                let (a, b, s) = insert::Iris::read(&t, pal)?;
                (a, b, Shape::Iris(Box::new(s)))
            }
            "quad" => {
                let (a, b, s) = quad::Quad::read(&t, pal, data)?;
                (a, b, Shape::Quad(Box::new(s)))
            }
            _ => {
                let (a, b, s) = Thought::read(&t, pal)?;
                (a, b, Shape::Thought(Box::new(s)))
            }
        };
        let what = format!("insert {index} ({}-{} s)", float(from), float(to));
        let (f0, f1) = (frame_of(from, self.fps, self.frame0), frame_of(to, self.fps, self.frame0));
        let shot = match &shape {
            Shape::Thought(s) => Some(&s.shot),
            Shape::Split(s) => s.shot.as_ref(),
            Shape::Iris(s) => s.shot.as_ref(),
            Shape::Quad(s) => Some(&s.shot),
        };
        if let Some(s) = shot.filter(|s| by_name(s).is_none()) {
            bail!("{what}: no shot named {}", s.repr());
        }
        let host = self.host(&what, f0, f1)?;
        if shot == Some(&host.name) {
            bail!("{what}: the shot inside the shape is the host shot itself");
        }
        let place = Host { f0, f1, fps: self.fps, frame0: self.frame0, cuts: &self.cuts };
        match &mut shape {
            Shape::Thought(s) => s.place(&what, &place)?,
            Shape::Split(s) => s.place(&what, &place)?,
            Shape::Iris(s) => s.place(&what, &place)?,
            Shape::Quad(s) => s.place(&what, &place, host.from, t.tab(), data)?,
        }
        let host = host.name.clone();
        self.windows.push(Window { first: f0, last: f1 - 1, what });
        Ok(Insert { index, from, to, f0, f1, host, shape })
    }

    fn glitch(&mut self, index: usize, raw: &Value, pal: &Palette) -> Result<Glitch> {
        let Value::Table(tab) = raw else { bail!("glitch {}: expected a table", raw.repr()) };
        let say = |k: &str| tab.get(k).map_or("None".to_owned(), transition::plain);
        let t = Table::new(tab, format!("glitch {}-{}", say("from"), say("to")));
        t.only_sorted(&["from", "to", "objects", "seed", "shift", "split", "colors"])?;
        insert::needs(&t, &["from", "to", "objects"])?;
        let o = t.need("objects")?;
        let objects: Option<Vec<String>> = match o {
            Value::String(s) => Some(vec![s.clone()]),
            Value::Array(a) if !a.is_empty() => a.iter().map(|p| p.as_str().map(str::to_owned)).collect(),
            _ => None,
        };
        let Some(objects) = objects.filter(|o| o.iter().all(|p| !p.is_empty())) else {
            return Err(t.fail(format_args!(
                "objects = {}: expected object patterns (`name*`, `@collection`, `prop:key`), a list or one",
                o.repr()
            )));
        };
        let (seed, shift, split) = (t.f64("seed", 1.0)?.trunc() as i64, t.f64("shift", 0.06)?, t.f64("split", 6.0)?);
        let (from, to) = insert::window(&t)?;
        if !(0.0..=0.5).contains(&shift) {
            return Err(t.fail(format_args!("shift = {}: expected a share of the frame width in 0..0.5", float(shift))));
        }
        if split < 0.0 {
            return Err(t.fail(format_args!(
                "split = {}: expected pixels at 1080 on the short side, not negative",
                float(split)
            )));
        }
        let colours = format!("{}: colors", t.what());
        let colors = match t.get("colors").map(|v| (v, v.as_array().map(Vec::as_slice))) {
            None => needs_colours(["love", "foam"], pal, &colours)?,
            Some((_, Some([a, b]))) => [rgb(a, pal, &colours)?, rgb(b, pal, &colours)?],
            Some((v, _)) => return Err(t.fail(format_args!("colors = {}: expected the two ghosts' colours, [a, b]", v.repr()))),
        };
        let what = format!("glitch {index} ({}-{} s)", float(from), float(to));
        let (f0, f1) = (frame_of(from, self.fps, self.frame0), frame_of(to, self.fps, self.frame0));
        let host = self.host(&what, f0, f1)?.name.clone();
        if f1 - f0 < MIN_WINDOW {
            bail!("{what}: {} frames are too few (at least {MIN_WINDOW})", f1 - f0);
        }
        self.windows.push(Window { first: f0, last: f1 - 1, what });
        Ok(Glitch { index, from, to, objects, seed, shift, split, colors, f0, f1, host })
    }

    /// The frame after the clip's last, when the project says how long it is and no shot starts there.
    fn clip_end(&self, data: &toml::Table) -> Result<Option<i64>> {
        let Some(d) = data.get("project").and_then(|p| p.get("duration")) else { return Ok(None) };
        let end = self.frame0 + frames(table::number(d, "[project] duration")?, self.fps);
        Ok(Some(end).filter(|end| !self.cuts.iter().any(|c| c.from == *end)))
    }

    /// Takes what the frame effects read: each checked against the shots, one with `shots` narrowed to the frames on
    /// which the cut shows them.
    pub(crate) fn read_by(&mut self, mut reads: Vec<FxReads>) -> Result<()> {
        let known = |s: &str| self.plates.iter().any(|p| p == s) || self.cuts.iter().any(|c| c.name == s);
        for fx in &mut reads {
            fx.on_plates = (fx.f0, fx.f1);
            let what = format!("fx {} ({})", fx.index, fx.kind);
            if let Some(shots) = &fx.shots {
                if let Some(bad) = shots.iter().find(|s| !known(s)) {
                    bail!("{what}: shots: no [[shot]] named {}", bad.repr());
                }
                (fx.f0, fx.f1) = self.narrowed(shots, fx.f0, fx.f1, &what)?;
            }
            if let Some(p) = fx.plate.as_ref().filter(|p| !known(p)) {
                bail!("fx {} (key): plate = {}: there is no [[shot]] of that name", fx.index, p.repr());
            }
            let Some(shot) = &fx.shot else { continue };
            if !known(shot) {
                bail!("{what}: shot = {}: there is no [[shot]] of that name", shot.repr());
            }
            let mut inside = (fx.f0..fx.f1).filter(|f| self.in_force(shot, *f));
            if let Some(a) = inside.next() {
                bail!(
                    "{what}: shot {} is the shot in the cut on frames {a}..{} of its span: `shot` takes the figure from \
                     another view (a plate); without it the collage cuts the figure out of the cut's own frame",
                    shot.repr(),
                    inside.next_back().unwrap_or(a)
                );
            }
        }
        self.reads = reads;
        Ok(())
    }

    /// The run of `f0 .. f1` on which the cut shows one of `shots`.
    pub fn narrowed(&self, shots: &[String], f0: i64, f1: i64, what: &str) -> Result<(i64, i64)> {
        let mut run: Option<(i64, i64)> = None;
        for f in (f0..f1).filter(|f| self.cut_shot(*f).is_some_and(|s| shots.iter().any(|x| x == s))) {
            match &mut run {
                None => run = Some((f, f + 1)),
                Some(r) if r.1 == f => r.1 = f + 1,
                Some(_) => bail!(
                    "{what}: shots {}: between `from` and `to` the cut leaves them and comes back: one entry a run",
                    shots.repr()
                ),
            }
        }
        Ok(run.unwrap_or((f0, f0)))
    }

    // --------------------------------------------------------------------------------------------- what is on a frame
    /// The place in `cuts` of the shot on `frame`: the last to start by then (before the first, the first).
    pub fn cut_at(&self, frame: i64) -> Option<usize> {
        let after = self.cuts.partition_point(|c| c.from <= frame);
        (!self.cuts.is_empty()).then(|| after.saturating_sub(1))
    }

    pub fn cut_shot(&self, frame: i64) -> Option<&str> {
        self.cut_at(frame).map(|i| self.cuts[i].name.as_str())
    }

    /// Whether `shot` is the one in the cut on `frame`: the cut's own frame is then its plate.
    pub fn in_force(&self, shot: &str, frame: i64) -> bool {
        self.cut_shot(frame) == Some(shot)
    }

    pub fn has_effects(&self) -> bool {
        !(self.transitions.is_empty() && self.inserts.is_empty() && self.glitches.is_empty() && self.reads.is_empty())
    }

    /// The loop's wrap turned over the first frame: a page at the clip's end. It turns finished frames, so it is no
    /// effect of the cut's.
    pub fn wrap_of(&self) -> Option<&Transition> {
        self.transitions.iter().find(|t| t.still().is_some())
    }

    /// The cut's effect on a frame, drawn on its picture before the frame effects (a melt and the wrap come after them).
    pub fn effect(&self, frame: i64) -> Option<Effect<'_>> {
        let mid = |t: &&Transition| t.holds(frame) && t.still().is_none() && !matches!(t.motion, Motion::Melt(_));
        let tr = self.transitions.iter().find(mid).map(Effect::Transition);
        let ins = || self.inserts.iter().find(|i| i.holds(frame)).map(Effect::Insert);
        let gl = || self.glitches.iter().find(|g| g.f0 <= frame && frame < g.f1).map(Effect::Glitch);
        tr.or_else(ins).or_else(gl)
    }

    pub fn melt(&self, frame: i64) -> Option<&Transition> {
        self.transitions.iter().find(|t| t.holds(frame) && matches!(t.motion, Motion::Melt(_)))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Effect<'a> {
    Transition(&'a Transition),
    Insert(&'a Insert),
    Glitch(&'a Glitch),
}
