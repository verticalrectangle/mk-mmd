//! The model maker's driver (`build`): the parts a spec names, made in its order, each from what the ones
//! before it tell.
//!
//! Every part is a shape file under `parts/`: a file with a function `build(ctx)` that gives a `Part` (`parts/context.shape` says
//! what `ctx` has). The files are inside the binary; a spec may have more, or its own of a name, in a folder `parts` beside it.

mod host;
mod keep;
mod plan;
mod reads;
pub mod report;
mod value;
mod words;

pub use plan::{check, needs, plan};

use anyhow::{Result, anyhow};
use mk_base::table::number;
use mk_model_core::part::Part;
use mk_model_core::proportions;
use mk_model_core::spec::Spec;
pub use mk_model_out::partcache::PartCache;
use mk_shape::lang::{Budget, Engine};
use std::fmt::Write;
use std::time::Duration;

/// The parts of a spec, in its order.
pub struct Built {
    /// With their textures, and with what their makers had to say in their notes.
    pub parts: Vec<Part>,
    /// How long each took.
    pub took: Vec<Duration>,
    /// Which were kept from a build before.
    pub cached: Vec<bool>,
    /// What concerns no part alone: keys of the spec no part read, the height it was scaled to, and what the files
    /// printed.
    pub notes: Vec<String>,
}

/// Makes the parts of `spec`: all, or those of `only` and what they need. With `[model] height` they are scaled about the
/// floor so that the top of her skull stands at it. `cache`: parts whose inputs did not change are taken from it.
pub fn build(spec: &Spec, only: &[String], cache: Option<&PartCache>) -> Result<Built> {
    let model = spec.model()?;
    let names = plan(spec, &model.parts, only)?;
    let mut set = spec.clone();
    proportions::apply(&mut set.tab)?;
    let crown = set.get("proportions.head.crown_skull").map(|v| number(v, "[proportions.head] crown_skull")).transpose()?;
    let mut source = String::from("import context\nctx = context.BuildCtx(spec, seed)\n");
    for name in &names {
        write!(source, "if not ctx.made_before({name:?}):\n    import {name}\n    ctx.end({name}.build(ctx))\n").expect("a text grows");
    }
    let mut host = host::Maker::new(spec, set, model.seed, cache);
    let mut engine = Engine::new();
    engine.budget = Budget { steps: u64::MAX, time: None, memory: 16 << 30 };
    let run = engine.run(&source, "model", &[], &mut host);
    if let Err(e) = &run {
        return Err(match (host.stopped.take(), host.at()) {
            (Some(e), _) => e,
            (None, "") => anyhow!("{e}"),
            (None, name) => anyhow!("part '{name}' failed: {e}"),
        });
    }
    let host::Maker { mut parts, took, cached, mut read, .. } = host;
    if model.height.is_some() {
        read.look(spec, "proportions.head.crown_skull");
    }
    let mut notes = reads::unread(spec, &read, (!only.is_empty()).then_some(&names));
    notes.extend(run.into_iter().flat_map(|r| r.printed));
    if let Some(height) = model.height {
        let top = crown.filter(|t| *t != 0.0);
        let top = top.ok_or_else(|| anyhow!("[model] height needs [proportions.head] crown_skull (the skull top it scales to)"))?;
        let k = height / top;
        notes.push(format!("[model] height {height:.3} m: built {top:.4} m to the skull top, scaled x{k:.4}"));
        parts.iter_mut().for_each(|p| p.scale(k));
    }
    Ok(Built { parts, took, cached, notes })
}
