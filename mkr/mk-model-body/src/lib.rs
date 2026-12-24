//! The body part: the skin from the neck's seam down with its hands, the standard skeleton,
//! the skin's weights, static colliders, and the skin's texture and toon ramp.
//!
//! `[body] source`: `"mesh"` (an artist's body fitted to her skeleton, [`donor`]) stands. `"procedural"` (lofted from the
//! proportions' tables) and `"pmx"` (taken from a model) are not ported yet; the hand has to be a mesh too.

pub mod donor;
mod geom;
mod hand;
mod look;
mod shape;
mod shell;
mod skin;
mod tex;
mod weights;

use anyhow::{Result, bail};
use mk_base::table::Table;
use mk_model_core::body::BodyInfo;
use mk_model_core::part::Part;
use mk_model_core::reads::Reads;
use mk_model_core::proportions;
use mk_model_core::spec::Spec;

/// The body of a character, and what it tells the parts built on it. `spec` is as loaded: the whole-figure changes of
/// `[proportions]` are made here.
pub fn build(spec: &Spec) -> Result<(Part, BodyInfo)> {
    let mut spec = spec.clone();
    proportions::apply(&mut spec.tab)?;
    let body = spec.table("body").into_owned();
    match Table::new(&body, "[body]").str("source", "procedural")? {
        "mesh" => donor::build(&spec),
        "procedural" => bail!("[body] source = \"procedural\": the body lofted from the proportions is not ported yet"),
        "pmx" => bail!("[body] source = \"pmx\": a body taken from a model is not ported yet"),
        other => bail!("[body] source must be 'procedural', 'mesh' or 'pmx', got '{other}'"),
    }
}

/// What [`build`] looks up in a spec, dotted.
#[rustfmt::skip]
const KEYS: &[&str] = &[
    "body.bust", "body.bust_tip", "body.claws", "body.claws.color", "body.claws.full", "body.claws.point",
    "body.claws.start", "body.dims", "body.hips", "body.land", "body.mesh", "body.nails", "body.neck_shadow",
    "body.neck_shadow.color", "body.neck_shadow.height", "body.neck_shadow.strength", "body.shin", "body.skin",
    "body.skin.ambient", "body.skin.base", "body.skin.blush", "body.skin.blush_knee", "body.skin.crease",
    "body.skin.flush", "body.skin.nail", "body.skin.neck_shadow", "body.skin.outline", "body.skin.shininess",
    "body.skin.specular", "body.skin.toon_edge", "body.skin.toon_shadow_multiplier", "body.skin.toon_soft",
    "body.source", "body.thigh", "body.upper_arm", "colors.accent", "colors.accent.nail_red", "colors.skin",
    "colors.skin.neck_shadow", "colors.skin.outline", "proportions.leg_extra",
];
/// The tables it goes through whole.
#[rustfmt::skip]
const TABLES: &[&str] = &[
    "body.hand", "body.skeleton", "proportions.landmarks", "proportions.sections.foot", "proportions.sections.limb",
    "proportions.sections.neck", "proportions.sections.torso",
];

/// What [`build`] reads of `spec`.
pub fn reads(spec: &Spec) -> Reads {
    let path = |k: &str| k.split('.').map(str::to_owned).collect::<Vec<_>>();
    let mut out = Reads::default();
    KEYS.iter().for_each(|k| out.look(spec, k));
    for k in TABLES {
        // a joint's name has a dot in it
        for (name, _) in spec.table(k).iter() {
            out.seen.insert(path(k).into_iter().chain([name.clone()]).collect());
        }
        out.listed.insert(path(k));
    }
    out
}
