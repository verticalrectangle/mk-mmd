//! The library's props and sets under their names, and the making of a build's parts, many at a time.
//!
//! What a card names is found here and nowhere else: a shape file of the project (`shapes/mug.shape`) or one of the library
//! (`mk-shape/library`).

use anyhow::{Result, anyhow};
use mk_base::pyjson::{self, Repr};
use mk_kit::{Part, Request};
use mk_shape::host::part;
use mk_shape::host::source::{self, Source};
use rayon::prelude::*;

/// The makers of sets: a `[[set]]`'s `kind`. Every other one makes a prop: `card = "library:<name>"`.
const SETS: [&str; 10] = [
    "bedroom_80s", "cafe_room", "highway", "hills", "night_sky", "paper_theatre", "photo_world", "skyline", "sweep", "test_road",
];

/// The library names of the props, or of the sets.
pub fn names(sets: bool) -> impl Iterator<Item = &'static str> {
    let mut all: Vec<&str> = source::names().filter(|n| SETS.contains(n) == sets).collect();
    all.sort_unstable();
    all.into_iter()
}

/// Whether anything here has the name a request gives.
pub fn known(r: &Request) -> bool {
    shape(r).is_ok()
}

/// The file that makes the part a request names.
fn shape(r: &Request) -> Result<Source> {
    if (r.of.ends_with(".shape") || SETS.contains(&r.of.as_str()) == r.set)
        && let Some(s) = source::find(&r.of, r.project.as_deref())?
    {
        return Ok(s);
    }
    let (what, thing) = if r.set { ("set", "set builder") } else { ("prop", "library prop") };
    Err(anyhow!("{what} {}: no {thing} {} (have {})", r.name.repr(), r.of.repr(), pyjson::sorted(names(r.set))))
}

fn run(r: &Request, s: &Source) -> Result<Part> {
    r.make(|k, slots| part::build(k, slots, s))
}

/// One part.
pub fn make(r: &Request) -> Result<Part> {
    run(r, &shape(r)?)
}

/// A build's parts, on every core, in the order asked for. Unknown names are told before anything is made.
pub fn make_all(requests: &[Request]) -> Result<Vec<Part>> {
    let shapes = requests.iter().map(shape).collect::<Result<Vec<_>>>()?;
    requests.par_iter().zip(&shapes).map(|(r, s)| run(r, s)).collect()
}
