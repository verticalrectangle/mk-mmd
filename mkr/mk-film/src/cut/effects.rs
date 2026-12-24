//! What of the cut the frame effects read, asked of each entry of `[[fx]]`. Grade A.

use super::layers::{Figure, FxReads, FxTimes, OwnPoint, figure_key};
use super::{CutPlan, Layers};
use crate::fx::chk::Map;
use crate::fx::key::{Outline, mend_key};
use crate::fx::{At, Body, Fx, links};
use anyhow::Result;
use mk_base::palette::Palette;

fn named(f: crate::fx::Figure) -> Figure {
    Figure { key: figure_key(&f.objects, f.shot.as_deref()), objects: f.objects }
}

fn reads(fx: &Fx, fps: f64, frame0: i64) -> FxReads {
    let span = || Some((fx.f0..fx.f1).collect());
    let own_points = fx
        .own_points()
        .into_iter()
        .map(|(key, expr, shot)| {
            let frames = match &*fx.body {
                Body::Thread(t) => Some((t.looks_back(fx.f0).start..fx.f1).collect()),
                Body::Fuse(_) => span(),
                // its brushes' points are named by their number
                Body::Paintapp(p) => match key.rsplit('w').next().and_then(|j| j.parse().ok()) {
                    Some(j) => Some(p.own_frames(fx, j, fps, frame0).collect()),
                    None => span(),
                },
                _ => None,
            };
            OwnPoint { key, expr, shot, frames }
        })
        .collect();
    let mut out = FxReads {
        index: fx.index,
        kind: fx.kind.name().to_owned(),
        f0: fx.f0,
        f1: fx.f1,
        shots: fx.shots.clone(),
        shot: fx.shot.clone(),
        points: fx.points(),
        own_points,
        figure: fx.uses_figure().then(|| named(fx.figure())),
        points_before: fx.points_before(),
        on_plates: (fx.plate_f0, fx.plate_f1),
        ..FxReads::default()
    };
    match &*fx.body {
        Body::Key(k) => {
            if let Some(Outline::Other(_)) = &k.outline {
                out.outline = k.outline_figure(fx).map(named);
            }
            match k.source.as_str() {
                "plate" => out.plate = k.plate.clone(),
                "mend" => {
                    let f = fx.figure();
                    out.bare = Some(Figure { key: mend_key(&f), objects: f.objects });
                }
                _ => {}
            }
        }
        Body::Turn(_) => out.own_look = Some(fx.point_key()),
        _ => out.figures = fx.figures().into_iter().map(named).collect(),
    }
    out
}

/// The entries of a plan as they are asked for the frames they read, with the song's hits when they are at hand.
struct Entries<'a> {
    fx: &'a [Fx],
    fps: f64,
    frame0: i64,
    hits: Option<&'a Map>,
}

impl FxTimes for Entries<'_> {
    fn sources(&self, fx: usize, frame: i64) -> Result<Vec<i64>> {
        self.fx[fx].sources(&At { frame, frame0: self.frame0, fps: self.fps, hits: self.hits })
    }

    fn held(&self, fx: usize, frame: i64) -> bool {
        self.fx[fx].held(frame)
    }

    fn looks_back(&self, fx: usize, frame: i64) -> std::ops::Range<i64> {
        match &*self.fx[fx].body {
            Body::Thread(t) => t.looks_back(frame),
            _ => frame..frame,
        }
    }

    fn ghosts(&self, fx: usize, frame: i64) -> Vec<(i64, usize)> {
        match &*self.fx[fx].body {
            // the sticker its sheet laid on the frame before the jump
            Body::Zap(z) => {
                let sheet = |g: i64| z.laid.iter().find(|(_, a, b)| *a <= g && g < *b).map(|l| (g, l.0));
                z.zaps.iter().filter(|j| j.ghost_age(frame).is_some()).filter_map(|j| sheet(j.frame - 1)).collect()
            }
            _ => Vec::new(),
        }
    }
}

impl CutPlan {
    /// The frame effects of the project's tables, checked against the cut and one another.
    pub(super) fn take_effects(&mut self, data: &toml::Table, pal: &Palette, last: Option<i64>) -> Result<()> {
        let mut fxs = crate::fx::plan(data, self.fps, self.frame0, pal, last)?;
        let cuts: Vec<(&str, f64)> = self.transitions.iter().map(|t| (t.motion.name(), t.at)).collect();
        let windows: Vec<links::Window> = self
            .windows
            .iter()
            .map(|w| links::Window { first: w.first, last: w.last, what: w.what.clone() })
            .collect();
        links::link(&mut fxs, &cuts, &windows, self.fps, self.frame0)?;
        self.read_by(fxs.iter().map(|fx| reads(fx, self.fps, self.frame0)).collect())?;
        // an entry kept to some shots is on the frames the cut shows them on, and on their plates over all its span
        for (fx, r) in fxs.iter_mut().zip(&self.reads).filter(|(_, r)| r.shots.is_some()) {
            let set = |e: &mut Fx| (e.plate_f0, e.plate_f1, e.f0, e.f1) = (r.on_plates.0, r.on_plates.1, r.f0, r.f1);
            fx.aspect.iter_mut().for_each(|(_, a)| set(a));
            set(fx);
        }
        self.fx = fxs;
        Ok(())
    }

    /// The layers to render beside the cut's frames, all of them or those of `frames` (sorted).
    pub fn demands(&self, frames: Option<&[i64]>) -> Result<Layers> {
        self.demands_of(frames, &self.reads, &self.entries(None))
    }

    /// What a look at single frames draws beside them: the frames of the cut the effects on them read.
    pub fn looked_at(&self, frames: &[i64], hits: Option<&Map>) -> Result<Layers> {
        self.fx_frames(frames, &self.reads, &self.entries(hits))
    }

    fn entries<'a>(&'a self, hits: Option<&'a Map>) -> Entries<'a> {
        Entries { fx: &self.fx, fps: self.fps, frame0: self.frame0, hits }
    }
}
