//! The per-member tables of mk.toml (docs/design.md: Cast, Posing, Perform, Sim, Folds, Cloth): `[pose.<cast>]`,
//! `[perform.<cast>]`, `[sim.<cast>]`, `[folds.<cast>]` and `[cloth.<cast>]` are named after a cast member and hold the keys
//! their stage reads; anything else is a typo the stage would otherwise skip without a word. [`check_section`] refuses a
//! table that names nobody and a key that is in no schema, naming what there is.
//!
//! The stages read the keys; this is the list of the ones they read, so a key added to a stage is added here too. Grade A.

use anyhow::{Result, bail};
use mk_base::pyjson::Repr;
use toml::{Table, Value};

/// What is below a key.
#[derive(Clone, Copy, Debug)]
pub enum Schema {
    /// anything: numbers, strings, targets, lists of numbers
    Any,
    /// the keys of a table, or of every table in a list of tables (values of other kinds pass)
    Keys(&'static [&'static str]),
    /// the same, a schema for each key
    Tables(&'static [(&'static str, Schema)]),
}

use Schema::*;

/// A hand's keys, one of `[pose.<cast>.hands]`.
const HAND: Schema = Tables(&[
    ("at", Any),
    ("dir", Any),
    ("palm", Any),
    ("pole", Any),
    ("rest", Any),
    ("along", Any),
    ("offset", Any),
    ("lift", Any),
    ("ride", Any),
    ("fingers", Any),
    ("grip", Any),
    ("clock", Any),
    ("approach", Any),
    ("wrap", Any),
    ("edge", Any),
    ("face", Any),
    ("seeds", Any),
    ("skin_radius", Any),
    ("posture", Any),
    ("track", Any),
    ("channel", Any),
    ("fret", Any),
    ("chord", Any),
    ("press", Any),
    ("move", Any),
    ("thumb", Any),
    ("tip", Any),
    ("clear", Any),
    ("hold", Any),
    ("ik", Any),
    ("contacts", Any),
    ("curls", Any),
    (
        "keys",
        Keys(&["t", "at", "dir", "palm", "fret", "chord", "move", "fingers", "pole", "sight", "carry", "grip", "off"]),
    ),
    ("wobble", Keys(&["deg", "tau", "seed"])),
    (
        "strokes",
        Tables(&[("on", Any), ("marks", Keys(&["t", "path", "lift"])), ("lift", Any), ("follow", Any), ("reach", Any)]),
    ),
    ("steady", Any),
    ("presses", Tables(&[("down", Any), ("depth", Any), ("deg", Any), ("steps", Keys(&["fps", "from"]))])),
    ("notes", Keys(&["lane", "times", "tuning", "from", "to", "octave", "min_db", "position", "keep"])),
]);

const POSE: Schema = Tables(&[
    ("sit", Keys(&["hip", "facing", "floor_z", "pelvis_deg", "back_deg"])),
    ("sit_offset", Any),
    ("feet", Keys(&["L", "R"])),
    ("lift", Keys(&["L", "R"])),
    ("hips", Keys(&["shift", "roll", "yaw", "pitch"])),
    ("toes", Keys(&["L", "R"])),
    ("knees", Keys(&["L", "R"])),
    ("lean", Any),
    ("turn", Any),
    ("lean_share", Any),
    ("turn_share", Any),
    ("head", Keys(&["pitch", "yaw", "roll", "neck"])),
    ("fingers", Keys(&["L", "R"])),
    ("drape", Keys(&["chain", "dirs", "scale"])),
    ("hands", Tables(&[("L", HAND), ("R", HAND)])),
]);

const PERFORM: Schema = Tables(&[
    ("body", Any),
    ("look", Any),
    ("gaze", Keys(&["t", "at", "hold", "back", "rise", "blink"])),
    ("glance", Keys(&["t", "at", "dur", "pitch", "rise", "fall", "blink"])),
    ("head_share", Any),
    ("head_limits", Keys(&["yaw", "up", "down"])),
    ("neck_share", Any),
    ("eye_max", Any),
    ("breath", Keys(&["per_min", "deg"])),
    ("sway", Keys(&["deg", "period"])),
    ("nod", Keys(&["deg", "period"])),
    ("bob", Keys(&["deg", "timeline", "beats", "downbeat_accent", "from", "to"])),
    ("startle", Any),
    ("lean", Any),
    ("turn", Any),
    ("tilt", Any),
    ("head_tilt", Any),
    ("head_turn", Any),
    ("head_nod", Any),
    ("rock", Keys(&["deg", "period", "phase", "axis", "hips", "from", "to", "ease"])),
    ("head_rock", Keys(&["deg", "period", "phase", "axis", "from", "to", "ease"])),
    ("blink", Keys(&["per_min", "seed", "dur", "extra"])),
    ("lids", Any),
    ("sing", Keys(&["timeline", "lines", "words", "mouth", "lead", "voice", "hold", "steps", "ends", "open"])),
    ("expressions", Keys(&["morph", "keys"])),
    ("mouth", Any),
    ("twitch", Keys(&["bones", "family", "t", "deg", "axis", "dur", "hold"])),
    ("bounce", Keys(&["depth", "timeline", "beats", "downbeat_accent", "from", "to", "attack", "decay"])),
    ("rise", Any),
    ("crouch", Any),
    (
        "groove",
        Keys(&[
            "every",
            "shift",
            "dip",
            "light",
            "soft",
            "roll",
            "yaw",
            "still",
            "heel",
            "lean",
            "nod",
            "vary",
            "first",
            "seed",
            "ease",
            "downbeat_accent",
            "from",
            "to",
            "timeline",
            "beats",
        ]),
    ),
    (
        "kick",
        Keys(&[
            "foot",
            "height",
            "back",
            "hold",
            "timeline",
            "beats",
            "downbeat_accent",
            "from",
            "to",
            "attack",
            "decay",
        ]),
    ),
    ("legs", Keys(&["L", "R", "hips", "pelvis"])),
    (
        "air",
        Tables(&[
            ("from", Any),
            ("to", Any),
            ("tuck", Any),
            ("back", Any),
            ("first", Any),
            ("share", Any),
            ("lag", Any),
            ("rise", Any),
            ("extend", Any),
            ("point", Any),
            ("kicks", Keys(&["knee", "hip", "foot", "period", "every", "wander", "seed", "ease", "beats", "timeline"])),
        ]),
    ),
    ("step_turn", Keys(&["t", "deg", "dur", "first", "lift", "dip", "move"])),
    ("spin", Keys(&["from", "to", "deg", "foot", "spot", "windup", "overshoot", "twist", "neck", "whip", "lift"])),
    ("tumble", Keys(&["from", "to", "deg", "axis"])),
    ("squash", Keys(&["lane", "min_db", "every", "from", "to", "hits", "depth", "stretch", "attack", "rebound"])),
    (
        "walk",
        Tables(&[
            ("steps", Any),
            ("hops", Keys(&["from", "to", "move", "height"])),
            ("stride", Any),
            ("first", Any),
            ("lift", Any),
            ("dip", Any),
            ("slide", Any),
            ("roll", Any),
            ("hop", Any),
            ("arms", Any),
            ("cross", Any),
            ("sway", Any),
            ("twist", Any),
            ("list", Any),
        ]),
    ),
    (
        "strum",
        Keys(&[
            "hand",
            "prop",
            "grip",
            "timeline",
            "sigma",
            "rhythm",
            "from",
            "to",
            "accent",
            "hits",
            "seed",
            "kick",
            "windmill",
            "windmill_dur",
            "ring",
            "technique",
            "span",
            "depth",
            "lift",
            "attack",
            "lead",
            "follow",
            "approach",
            "retreat",
            "return_lift",
            "accent_gain",
            "up_scale",
            "accent_window",
            "min_gap",
            "beat_tol",
            "share",
            "ghost_lift",
            "ghost_scale",
            "swing",
            "loose",
            "human",
            "hold",
            "recover",
            "shift",
            "pause",
        ]),
    ),
    ("drum", Keys(&["hand", "fingers", "deg", "lift", "roll", "timeline", "beats", "downbeat_accent", "from", "to"])),
    (
        "sticks",
        Keys(&[
            "prop",
            "hits",
            "from",
            "to",
            "loop",
            "hold",
            "lift",
            "rise",
            "ready",
            "up",
            "drop",
            "fill",
            "long",
            "prep",
            "foot",
            "kick",
            "hat",
            "inset",
            "aim",
            "fill_lift",
            "grips",
            "targets",
        ]),
    ),
    (
        "marionette",
        Tables(&[
            ("prop", Any),
            ("from", Any),
            ("drop", Any),
            ("height", Any),
            ("lift", Any),
            ("hang", Any),
            ("lag", Any),
            ("timeline", Any),
            ("rock", Keys(&["deg", "m", "from", "to", "every", "lead", "beats", "first"])),
            ("tilt", Keys(&["deg", "m", "from", "to", "every", "lead", "beats", "first"])),
            ("turn", Keys(&["deg", "m", "from", "to", "every", "lead", "beats", "first"])),
            ("sway", Keys(&["deg", "m", "from", "to", "every", "lead", "beats", "first"])),
            ("raise", Any),
            ("hops", Keys(&["t", "height", "land"])),
            ("knees", Keys(&["t", "side", "height", "from", "to", "every", "first", "beats", "lead"])),
            ("cuts", Keys(&["t", "threads", "at", "own", "back", "hang", "give", "catch"])),
            ("slack", Keys(&["t", "up", "threads", "give", "hang", "drop", "sink", "curl", "seen"])),
            ("throw", Keys(&["t", "v", "spin"])),
            ("guitar", Any),
            ("over", Any),
            ("width", Any),
            ("lie", Any),
            ("float", Keys(&["from", "to", "bob", "period", "dips", "dip", "ease"])),
            ("kicks", Keys(&["from", "to", "period", "height", "first", "wander", "seed"])),
            ("arms", Any),
            ("reach", Keys(&["from", "to", "at", "ease"])),
            ("swim", Keys(&["from", "to", "period", "stroke", "kick", "first"])),
            ("release", Keys(&["t", "tumble", "spin", "terminal"])),
            ("land", Keys(&["t", "at", "give", "radius", "clatter", "speed", "approach"])),
            ("yank", Keys(&["t", "v", "at"])),
            ("knot", Keys(&["t", "swing", "loop"])),
            ("loop", Any),
            ("seat", Keys(&["at", "knees", "close", "part"])),
            ("gather", Keys(&["t", "dur", "side", "at"])),
            ("scissors", Keys(&["prop", "t", "dur", "side"])),
            ("snip", Keys(&["t", "let", "away", "drop"])),
            ("ascend", Keys(&["t", "height", "by", "stop", "turn"])),
            ("haul", Keys(&["t", "to", "tugs", "at", "drop", "speed", "face", "jolt"])),
            ("crossed", Any),
            ("tails", Keys(&["length", "wind", "gravity", "drag", "settle", "seed"])),
            ("crown", Any),
        ]),
    ),
]);

const SIM: Schema = Keys(&[
    "families",
    "params",
    "colliders",
    "props",
    "fingers",
    "floor",
    "wind",
    "use_masks",
    "anchor_free",
    "take",
    "substeps",
    "settle_s",
    "engine",
    "gravity",
    "loop",
]);

const FOLDS: Schema = Keys(&["enabled", "depth"]);

const CLOTH: Schema = Tables(&[
    ("enabled", Any),
    ("pieces", Any),
    ("quality", Any),
    ("mass", Any),
    ("tension", Any),
    ("shear", Any),
    ("bending", Any),
    ("air", Any),
    ("distance", Any),
    ("hold", Any),
    ("grip", Any),
    ("cache", Any),
    (
        "make",
        Tables(&[
            ("name", Any),
            ("materials", Any),
            ("collide", Any),
            ("trims", Any),
            ("inset", Any),
            ("reach", Any),
            ("thick", Any),
            ("gap", Any),
            ("pin", Keys(&["above", "fade"])),
            ("sleeves", Keys(&["hold", "collides"])),
            ("open", Keys(&["deg", "below", "fade"])),
        ]),
    ),
]);

/// The schema of a section of per-member tables.
pub fn schema(section: &str) -> Option<&'static Schema> {
    Some(match section {
        "pose" => &POSE,
        "perform" => &PERFORM,
        "sim" => &SIM,
        "folds" => &FOLDS,
        "cloth" => &CLOTH,
        _ => return None,
    })
}

impl Schema {
    fn keys(&self) -> Vec<&'static str> {
        match self {
            Any => Vec::new(),
            Keys(k) => k.to_vec(),
            Tables(t) => t.iter().map(|t| t.0).collect(),
        }
    }
}

/// Refuses a table (or a table of a list) that holds a key `schema` does not have, and likewise below it. `header` names the
/// member's table (`[pose.<cast>]`) and `inner` the place inside it (`hands.L`, `gaze[1]`) in the message. Values that are no
/// tables are not looked at.
pub fn check(value: &Value, schema: &Schema, header: &str, inner: &str) -> Result<()> {
    if matches!(schema, Any) {
        return Ok(());
    }
    let tab = match value {
        Value::Array(list) => {
            for (i, item) in list.iter().enumerate().filter(|(_, v)| v.is_table()) {
                check(item, schema, header, &format!("{inner}[{i}]"))?;
            }
            return Ok(());
        }
        Value::Table(t) => t,
        _ => return Ok(()),
    };
    let mut known = schema.keys();
    let mut odd: Vec<&String> = tab.keys().filter(|k| !known.contains(&k.as_str())).collect();
    if !odd.is_empty() {
        odd.sort_unstable();
        known.sort_unstable();
        let place = if inner.is_empty() { header.to_string() } else { format!("{header} {inner}") };
        let odd: Vec<String> = odd.iter().map(|k| k.repr()).collect();
        let many = if odd.len() > 1 { "s" } else { "" };
        bail!("{place}: unknown key{many} {} (known: {})", odd.join(", "), known.join(", "));
    }
    if let Tables(below) = schema {
        for (k, v) in tab {
            let (_, s) = below.iter().find(|b| b.0 == k).unwrap();
            check(v, s, header, &if inner.is_empty() { k.clone() } else { format!("{inner}.{k}") })?;
        }
    }
    Ok(())
}

/// The tables of `[<section>.<name>]` against the project's cast names: each is a cast member's, and holds only keys of the
/// section's schema.
pub fn check_section(section: &str, tables: Option<&Value>, cast: &[&str], schema: &Schema) -> Result<()> {
    let Some(tables) = tables else { return Ok(()) };
    let members = if cast.is_empty() { "none: the project has no [[cast]]".to_string() } else { cast.join(", ") };
    let Value::Table(tables) = tables else {
        bail!("[{section}] holds tables named after cast members, [{section}.<cast>] (cast: {members})");
    };
    for (name, table) in tables {
        let header = format!("[{section}.{name}]");
        if !table.is_table() {
            bail!(
                "[{section}] has `{name}` as a plain key: it holds tables named after cast members, [{section}.<cast>], and \
                 the keys go inside them (cast: {members})"
            );
        }
        if !cast.contains(&name.as_str()) {
            bail!("{header}: no cast member {} (cast: {members})", name.repr());
        }
        check(table, schema, &header, "")?;
    }
    Ok(())
}

/// The sections of a project that hold per-member tables, each checked against its own schema.
pub fn check_project(data: &Table, cast: &[&str]) -> Result<()> {
    for section in ["pose", "perform", "sim", "folds", "cloth"] {
        check_section(section, data.get(section), cast, schema(section).unwrap())?;
    }
    Ok(())
}

/// The height in metres of the ground a `floor` key asks for: `true` is the ground at z 0 (what the key defaults to), `false`
/// no floor (`None`), a number that height. `at` names the key.
pub fn floor_z(value: &Value, at: &str) -> Result<Option<f64>> {
    match value {
        Value::Boolean(true) => Ok(Some(0.0)),
        Value::Boolean(false) => Ok(None),
        Value::Float(x) => Ok(Some(*x)),
        Value::Integer(n) => Ok(Some(*n as f64)),
        v => bail!("{at} = {}: expected true (the ground at z 0), false (no floor) or a height in metres", v.repr()),
    }
}
