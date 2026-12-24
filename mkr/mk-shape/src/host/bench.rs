//! A shape file kept warm: run, edited, run again, measured. What an edit does not reach is not run and not measured again.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use mk_base::palette::{self, Palette};
use mk_mat::cafe_colors::Colors;
use serde_json::Value as Json;

use super::source::{Home, Source};
use super::{Shape, Thing, calls};
use crate::eyes::{Eyes, Report};
use crate::lang::{Engine, Res, Value};

/// A number the file offers to be set from outside.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Knob {
    pub name: String,
    pub value: Json,
    pub lo: Option<f64>,
    pub hi: Option<f64>,
    pub note: String,
}

/// One run.
#[derive(Clone)]
pub struct Made {
    pub thing: Thing,
    pub knobs: Vec<Knob>,
    /// What the file printed.
    pub printed: String,
    /// How many of its statements ran, of how many.
    pub ran: [usize; 2],
    pub ms: f64,
}

pub struct Bench {
    engine: Engine,
    pub shape: Shape,
    eyes: Eyes,
}

impl Bench {
    pub fn new(colors: Colors, home: Home) -> Bench {
        Bench { engine: Engine::new(), shape: Shape::new(colors, home), eyes: Eyes::default() }
    }
    /// One whose file may take 10 seconds: somebody waits for the answer.
    pub fn waited_for(mut self) -> Bench {
        self.limit(10.0);
        self
    }
    /// So many seconds a run may take.
    pub fn limit(&mut self, seconds: f64) {
        self.engine.budget.time = Some(Duration::from_secs_f64(seconds));
    }
    /// Without anything kept.
    fn anew(&mut self) {
        let budget = self.engine.budget;
        self.engine = Engine::new();
        self.engine.budget = budget;
        self.shape.forget();
    }

    /// Runs a file at time t (seconds) with these of its parameters set.
    pub fn run(&mut self, text: &str, file: &str, sets: &[(String, Json)], t: f64) -> Res<Made> {
        let from = Instant::now();
        if std::mem::take(&mut self.shape.direct) {
            // what it made is in a kit that is gone
            self.anew();
        }
        let sets: Vec<(String, Value)> = sets.iter().map(|(k, v)| (k.clone(), calls::value(v))).collect();
        self.shape.t = t;
        let mut made = self.once(text, file, &sets)?;
        if !self.shape.direct && self.shape.stale() {
            self.anew();
            made = self.once(text, file, &sets)?;
        }
        made.ms = from.elapsed().as_secs_f64() * 1e3;
        Ok(made)
    }

    fn once(&mut self, text: &str, file: &str, sets: &[(String, Value)]) -> Res<Made> {
        self.shape.start();
        let run = self.engine.run(text, file, sets, &mut self.shape)?;
        self.shape.scene_end()?;
        let name = Path::new(file).file_stem().map_or_else(|| file.into(), |s| s.to_string_lossy());
        let name = name.rsplit(':').next().unwrap_or("").to_owned();
        let thing = self.shape.thing(&name, run.names.iter().map(|(n, v)| (&**n, v)));
        let knobs = run.params.iter().map(|p| Knob {
            name: p.name.to_string(), value: calls::json(&p.value).unwrap_or_default(), lo: p.low, hi: p.high, note: p.note.clone(),
        }).collect();
        let ran = run.steps.iter().filter(|s| s.ran).count();
        Ok(Made { thing, knobs, printed: run.printed.join("\n"), ran: [ran, run.steps.len()], ms: 0.0 })
    }

    /// What there is to say of it, and what changed since the last one asked for.
    pub fn report(&mut self, made: &Made) -> Report {
        let mut r = self.eyes.report(&made.thing.name, &made.thing.items());
        r.checks.clone_from(&made.thing.checks);
        r.ms += made.ms;
        r
    }
    /// Its forms measured and placed, for a comparison: what the next report says changed is not touched.
    pub fn see(&mut self, made: &Made) -> crate::eyes::Look {
        self.eyes.look(&made.thing.items())
    }
    /// The thing as it was last reported.
    pub fn look(&self) -> Option<&crate::eyes::Look> {
        self.eyes.last.as_ref()
    }
}

/// The colours of the project a file lies in (its folder's `mk.toml`, or the one above), else the default palette's.
pub fn colors_near(file: &Path) -> Result<Colors> {
    let near = file.parent().into_iter().flat_map(|p| [p.to_owned(), p.join("..")]).map(|p| p.join("mk.toml"));
    for p in near {
        if let Ok(text) = std::fs::read_to_string(&p) {
            return colors(&palette::of(&text.parse()?)?);
        }
    }
    colors(&palette::get(palette::DEFAULT, [])?)
}
fn colors(p: &Palette) -> Result<Colors> {
    Colors::new(p.slots())
}

impl Source {
    /// A bench for this file with the colours of its project.
    pub fn bench(&self) -> Result<Bench> {
        let near = self.home.0.as_ref().map_or_else(|| Path::new("x").to_owned(), |h| h.join("x"));
        Ok(Bench::new(colors_near(&near)?, self.home.clone()).waited_for())
    }
}
