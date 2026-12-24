//! `mk grip`: how a character's hand holds a prop (pen, wheel, pinch, rest, neck), solved on the built scene's own skin
//! (docs/design.md: Grips).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use mk_base::cache::Cache;
use mk_base::config::{cache_dir, expand, resolve};
use mk_base::np::py_round;
use mk_base::npz::{Array, Data};
use mk_base::pyjson::{Repr, dumps, rounded};
use mk_build::fretting::{self as fr, Neck};
use mk_ctx::Side;
use mk_ctx::colliders::find_armature;
use mk_ctx::rig::BoneMap;
use mkr_solve::grip;
use serde_json::{Map, Value, json};

use crate::checks::context::{Context, Table};
use crate::checks::scene::{open, scene_for};
use crate::common::{CHECK_FAILED, KEPT, OrUsage, ProjectArg, emit, ended, make_room, usage, write};

const HELP: &str = "\
Solve a grip: finger rotations and the hand/prop frame for a character's hand on a prop.

The hand's rest skin and bones are read from the scene, then solved on the model's own skin until the fingers touch the
prop and nothing penetrates. The result is JSON:

  bones             {bone: [w, x, y, z]}  pose-bone rotation_quaternion for every finger joint bone (bone-local,
                    relative to rest: key them as they are, the wrist is not driven)
  target_in_wrist   4x4 grip frame in the wrist bone's rest frame at the wrist head. In a build, the wrist's world
                    matrix is  grip_frame_world @ inverse(target_in_wrist)
  report            contacts (gap_mm per finger/region), penetration_mm, finger_clash_mm, angles_deg, style numbers
  frame_world_quat  (pen with a writing posture) the grip frame's world rotation while writing

Styles and the grip frame (prop keys: a prop card's use.grip entry; unknown keys are ignored):
  pen    prop length, radius (m or a [[distance from nib, radius], ...] profile), tip, nib_offset [x, y, z]. Frame: the
         prop's own: +Z nib -> cap, +X the barrel side facing the back of the hand. Lateral tripod; with --posture
         (nib, shoulder, pole, table, ...) the hand's writing orientation is solved too.
  wheel  prop radius (ring), tube. Torus power grip: frame on the tube's centreline at the palm, x radial outward,
         y tangent, z ring axis. --approach DEG (palm side in the section plane: 0 = +x, 90 = +z), --wrap +1/-1.
  pinch  prop width (thickness between the pads). Thumb-index pad pinch: frame midway between the pads, z from the index
         pad to the thumb pad, x away from the wrist. --edge M (pads' distance inside the object's edge).
  rest   prop surface = plane. Relaxed hand lying on a plane: frame on the plane below the palm, z = the plane's
         normal, x = the hand's heading. --face palm|back.
  neck   a fretting hand on a guitar neck: --card (a prop card, or its use.grip entry of type neck, as JSON or @file) with
         --chord (power, E, A, D, G, C ... or a table) and --fret (the position fret under the index finger) make the prop;
         or --prop with the solver's own neck problem. Frame: on the board under the position fret's wire, x toward the nut,
         z out of the board, y = z cross x. The thumb behind the neck, pressing fingers arched on their strings.

A project's mk.toml names the armature (--cast); results are cached by a hash of the hand and the inputs. A build
solves the same grips from `grip = ...` in [pose.<cast>.hands.<L|R>] (docs/design.md: Grips); this command solves one
without a build. Exit codes: 0 ok, 1 the grip misses a gate (a contact gap, penetration or finger clash over its limit;
the file is still written), 2 usage error, 3 runtime error.

Examples:
  mk grip pen build/film.scene --cast rin --side R --length 0.14 --radius 0.0068 --out tracks/grip_pen.json
  mk grip wheel --cast driver --side L --radius 0.19 --tube 0.015 --approach 90 --out grips/wheel_L.json
  mk grip pinch --armature Model_arm --side R --width 0.011 --out grips/strap.json
  mk grip rest --side L --prop '{\"surface\": \"plane\"}' --face palm --out grips/rest_L.json
  mk grip neck --side L --card @card.json --chord power --fret 3 --out grips/neck_L.json
";

/// solve a hand grip on a prop (pen, wheel, pinch, rest, neck)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// what the hand holds: pen, wheel (a ring), pinch (a strap, a pick), rest (a surface), neck (a guitar neck)
    #[arg(value_parser = ["pen", "wheel", "pinch", "rest", "neck"])]
    pub style: String,
    /// a scene file (default: the project's last build)
    #[arg(value_name = "SCENE")]
    pub scene: Option<PathBuf>,
    /// cast member of the project (default: its only member)
    #[arg(long, value_name = "NAME", help_heading = "Whose hand")]
    pub cast: Option<String>,
    /// armature object (default: the scene's only MMD armature)
    #[arg(long, value_name = "NAME", help_heading = "Whose hand")]
    pub armature: Option<String>,
    /// which hand (default R)
    #[arg(long, default_value = "R", ignore_case = true, value_parser = ["L", "R"], help_heading = "Whose hand")]
    pub side: String,
    /// skin vertices within this of the wrist head are solved against (default 0.16)
    #[arg(long, default_value_t = 0.16, value_name = "M", help_heading = "Whose hand")]
    pub skin_radius: f64,
    /// frame at which the armature's world matrix is read
    #[arg(long, help_heading = "Whose hand")]
    pub frame: Option<i32>,
    /// prop geometry as JSON, or @file.json
    #[arg(long, value_name = "JSON|@FILE", help_heading = "The prop (flags override keys of --prop)")]
    pub prop: Option<String>,
    /// pen: nib to cap
    #[arg(long, value_name = "M", help_heading = "The prop (flags override keys of --prop)")]
    pub length: Option<f64>,
    /// pen: barrel radius; wheel: ring radius
    #[arg(long, value_name = "M", help_heading = "The prop (flags override keys of --prop)")]
    pub radius: Option<f64>,
    /// pen: length of the conical tip
    #[arg(long, value_name = "M", help_heading = "The prop (flags override keys of --prop)")]
    pub tip: Option<f64>,
    /// pen: nib in the prop frame
    #[arg(long, num_args = 3, value_names = ["X", "Y", "Z"], allow_negative_numbers = true, help_heading = "The prop (flags override keys of --prop)")]
    pub nib_offset: Option<Vec<f64>>,
    /// wheel: tube radius
    #[arg(long, value_name = "M", help_heading = "The prop (flags override keys of --prop)")]
    pub tube: Option<f64>,
    /// pinch: thickness between the pads
    #[arg(long, value_name = "M", help_heading = "The prop (flags override keys of --prop)")]
    pub width: Option<f64>,
    /// rest: the surface kind (plane)
    #[arg(long, help_heading = "The prop (flags override keys of --prop)")]
    pub surface: Option<String>,
    /// neck: a prop card (or its neck grip entry)
    #[arg(long, value_name = "JSON|@FILE", help_heading = "The prop (flags override keys of --prop)")]
    pub card: Option<String>,
    /// neck: a chord name (power, E, A, D, G, C, Em, Am ...) or a table as JSON
    #[arg(long, help_heading = "The prop (flags override keys of --prop)")]
    pub chord: Option<String>,
    /// neck: the position fret (under the index finger)
    #[arg(long, help_heading = "The prop (flags override keys of --prop)")]
    pub fret: Option<i64>,
    /// solver keyword arguments as JSON, or @file.json
    #[arg(long, value_name = "JSON|@FILE", help_heading = "How to solve")]
    pub params: Option<String>,
    /// pen: writing posture (nib, shoulder, pole, table, ...)
    #[arg(long, value_name = "JSON|@FILE", help_heading = "How to solve")]
    pub posture: Option<String>,
    /// wheel: direction from the tube to the palm
    #[arg(long, value_name = "DEG", allow_negative_numbers = true, help_heading = "How to solve")]
    pub approach: Option<f64>,
    /// wheel: the way the fingers wrap round the tube
    #[arg(long, value_parser = clap::value_parser!(i64).range(-1..=1), allow_negative_numbers = true, help_heading = "How to solve")]
    pub wrap: Option<i64>,
    /// pinch: pads' distance inside the object's edge
    #[arg(long, value_name = "M", help_heading = "How to solve")]
    pub edge: Option<f64>,
    /// rest: which side of the hand lies on the surface
    #[arg(long, value_parser = ["palm", "back"], help_heading = "How to solve")]
    pub face: Option<String>,
    /// parallel starts (the best wins)
    #[arg(long, help_heading = "How to solve")]
    pub seeds: Option<i64>,
    /// contact gaps (default 3)
    #[arg(long, default_value_t = 3.0, value_name = "MM", help_heading = "Gates (exit 1 when missed)")]
    pub max_gap: f64,
    /// default 1
    #[arg(long, default_value_t = 1.0, value_name = "MM", help_heading = "Gates (exit 1 when missed)")]
    pub max_penetration: f64,
    /// finger inside finger, default 1
    #[arg(long, default_value_t = 1.0, value_name = "MM", help_heading = "Gates (exit 1 when missed)")]
    pub max_clash: f64,
    /// write the result here (else it is printed)
    #[arg(long, value_name = "FILE.json")]
    pub out: Option<PathBuf>,
    /// solve again even when the same inputs were solved before
    #[arg(long)]
    pub no_cache: bool,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// A JSON object given in a flag, or in the file after its `@`; empty without the flag.
fn json_arg(text: Option<&str>, what: &str) -> Result<Table> {
    let Some(text) = text else { return Ok(Table::new()) };
    let bad = |e: &dyn std::fmt::Display| usage(format_args!("{what} is not valid JSON ({e})"));
    let raw = match text.strip_prefix('@') {
        Some(p) => std::fs::read_to_string(expand(p)).map_err(|e| bad(&e))?,
        None => text.to_owned(),
    };
    match serde_json::from_str(&raw).map_err(|e| bad(&e))? {
        Value::Object(o) => Ok(o),
        _ => Err(usage(format_args!("{what} must be a JSON object"))),
    }
}

/// The given flags of `style`; one that only other styles have is a mistake.
fn own(style: &str, flags: Vec<(&str, &[&str], Option<Value>)>) -> Result<Vec<(String, Value)>> {
    let mut out = Vec::new();
    for (flag, styles, value) in flags {
        let Some(v) = value else { continue };
        if !styles.contains(&style) {
            return Err(usage(format_args!("--{} is an option of the {} style, not {style}", flag.replace('_', "-"), styles[0])));
        }
        out.push((flag.to_owned(), v));
    }
    Ok(out)
}

impl Args {
    /// The solver's neck problem from a card, a chord and a fret.
    fn neck(&self) -> Result<Table> {
        let card = json_arg(self.card.as_deref(), "--card")?;
        let entry = match card.get("use") {
            // A whole prop card: its neck's grip entry.
            Some(u) => {
                let grips = u["grip"].as_array().into_iter().flatten().filter_map(Value::as_object);
                let neck = grips.into_iter().find(|g| g.get("type").is_some_and(|t| t == "neck"));
                neck.cloned().ok_or_else(|| usage("--card has no use.grip entry of type neck"))?
            }
            None => card,
        };
        let (Some(chord), Some(fret)) = (&self.chord, self.fret.filter(|f| *f != 0)) else {
            return Err(usage("neck needs --chord and --fret (or --prop with the solver's own neck problem)"));
        };
        (|| {
            let chord = if chord.trim_start().starts_with('{') { serde_json::from_str(chord)? } else { json!(chord) };
            let neck = Neck::read(&entry)?;
            let chord = fr::shape(&chord, neck.strings.len())?;
            Ok(fr::solver_prop(&neck, &chord, fret, fr::PRESS)?.0)
        })().map_err(|e: anyhow::Error| usage(format_args!("neck: {e:#}")))
    }

    fn prop(&self) -> Result<Table> {
        if self.style != "neck" && (self.card.is_some() || self.chord.is_some() || self.fret.is_some()) {
            return Err(usage("--card, --chord and --fret are options of the neck style"));
        }
        if self.style == "neck" && self.card.is_some() {
            return self.neck();
        }
        let mut prop = json_arg(self.prop.as_deref(), "--prop")?;
        let n = |v: Option<f64>| v.map(|v| json!(v));
        prop.extend(own(&self.style, vec![
            ("length", &["pen"], n(self.length)),
            ("radius", &["pen", "wheel"], n(self.radius)),
            ("tip", &["pen"], n(self.tip)),
            ("nib_offset", &["pen"], self.nib_offset.as_ref().map(|v| json!(v))),
            ("tube", &["wheel"], n(self.tube)),
            ("width", &["pinch"], n(self.width)),
            ("surface", &["rest"], self.surface.as_ref().map(|v| json!(v))),
        ])?);
        Ok(prop)
    }

    fn params(&self) -> Result<Table> {
        let mut params = json_arg(self.params.as_deref(), "--params")?;
        let posture = self.posture.as_deref().map(|p| json_arg(Some(p), "--posture")).transpose()?;
        params.extend(own(&self.style, vec![
            ("posture", &["pen"], posture.map(Value::Object)),
            ("approach", &["wheel"], self.approach.map(|v| json!(v))),
            ("wrap", &["wheel"], self.wrap.filter(|w| *w != 0).map(|v| json!(v))),
            ("edge", &["pinch"], self.edge.map(|v| json!(v))),
            ("face", &["rest"], self.face.as_ref().map(|v| json!(v))),
        ])?);
        if let Some(s) = self.seeds {
            params.insert("seeds".into(), json!(s));
        }
        Ok(params)
    }

    /// What a grip misses: contact gaps, penetration and finger clash over their limits.
    fn problems(&self, report: &Value) -> Vec<String> {
        let mut out = Vec::new();
        for (key, what, most) in [
            ("penetration_mm", "penetration", self.max_penetration), ("finger_clash_mm", "finger clash", self.max_clash),
        ] {
            if let Some(v) = report[key].as_f64().filter(|v| *v > most) {
                out.push(format!("{what} {} mm > {}", v.repr(), most.repr()));
            }
        }
        for (name, c) in report["contacts"].as_object().into_iter().flatten() {
            if let Some(gap) = c["gap_mm"].as_f64().filter(|g| *g > self.max_gap) {
                out.push(format!("contact {name}: gap {} mm > {}", gap.repr(), self.max_gap.repr()));
            }
        }
        out
    }
}

fn floats(a: &Array) -> &[f64] {
    match &a.data {
        Data::F64(v) => v,
        _ => &[],
    }
}

/// A solve's arrays and report as the command's JSON.
fn told((arrays, report): grip::Outcome) -> Value {
    let names: &[String] = match arrays.get("bones").map(|b| &b.data) {
        Some(Data::Text(t)) => t,
        _ => &[],
    };
    let bones: Map<String, Value> =
        names.iter().zip(floats(&arrays["quats"]).chunks_exact(4)).map(|(n, q)| (n.clone(), json!(q))).collect();
    let frame: Vec<&[f64]> = floats(&arrays["target_in_wrist"]).chunks_exact(4).collect();
    let mut out = json!({"bones": bones, "target_in_wrist": frame});
    if let (Value::Object(out), Value::Object(r)) = (&mut out, report) {
        out.extend(r);
    }
    // Seven decimals, as they are kept.
    rounded(&mut out, 7);
    out
}

pub fn run(args: Args) -> Result<()> {
    let start = Instant::now();
    let proj = args.project.find()?;
    let path = scene_for(args.scene.as_deref(), proj.as_ref()).or_usage()?.ok_or_else(|| {
        usage("no scene: pass a scene file, or run inside a project whose mk.toml sets [project] blend")
    })?;
    let side = args.side.to_uppercase();
    let armature = match (&args.armature, &args.cast, &proj) {
        (Some(a), ..) => Some(a.clone()),
        (None, Some(_), None) => return Err(usage("--cast needs a project (mk.toml); pass --armature instead")),
        (None, cast, Some(p)) if cast.is_some() || p.entries("cast").next().is_some() => {
            let own = cast.iter().map(|c| ("cast".to_owned(), json!(c))).collect();
            Some(Context::new(Some(p)).armature(&own).or_usage()?)
        }
        _ => None,
    };
    let (prop, params) = (args.prop()?, args.params()?);
    let mut sc = open(&path)?;
    let arm = find_armature(&sc, armature.as_deref().unwrap_or("")).or_usage()?;
    if let Some(f) = args.frame {
        sc.goto(f)?;
    }
    let map = BoneMap::read(&sc, arm);
    let hand = mk_ctx::hand::skin(&mut sc, arm, &map, if side == "R" { Side::R } else { Side::L }, args.skin_radius).or_usage()?;
    let cache = Cache::new(match &proj {
        Some(p) => p.mk_dir()?.join("cache"),
        None => cache_dir()?.join("cache"),
    });
    let points = |v: &[glam::DVec3]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<f64>>();
    let turns: Vec<f64> = hand.rest_rot.iter().flat_map(|r| r.to_cols_array()).collect();
    let key = mk_base::cache::Key::new("grip", grip::CODE)
        .str(&args.style).str(&side).str(&hand.names.join("\0"))
        .pod(&hand.parents).pod(&points(&hand.heads)).pod(&points(&hand.tails)).pod(&turns)
        .pod(&points(&hand.v)).pod(&hand.w).pod(&points(&hand.arm_chain))
        .json(&prop)?.json(&params)?.finish();
    let kept: Option<Value> = if args.no_cache { None } else { cache.load_json("mk_grip", &key)? };
    let cached = kept.is_some();
    let result = match kept {
        Some(r) => r,
        None => {
            let got = grip::outcome(&args.style, &hand, &Value::Object(prop), &params)
                .map_err(|e| usage(format_args!("{}: {e:#}", args.style)))?;
            let r = told(got);
            cache.save_json("mk_grip", &key, &r)?;
            r
        }
    };
    let bad = args.problems(&result["report"]);
    let mut out = json!({
        "ok": bad.is_empty(), "style": args.style, "side": side, "armature": armature, "scene": path,
        "seconds": py_round(start.elapsed().as_secs_f64(), 2), "cached": cached,
        "bones": result["bones"].as_object().map_or(0, Map::len), "target_in_wrist": result["target_in_wrist"],
        "report": result["report"],
    });
    if let Some(q) = result.get("frame_world_quat") {
        out["frame_world_quat"] = q.clone();
    }
    if !bad.is_empty() {
        out["problems"] = json!(bad);
    }
    match &args.out {
        Some(p) => {
            let p = resolve(expand(p));
            make_room(&p)?;
            write(&p, dumps(&result, KEPT)?)?;
            out["out"] = json!(p);
        }
        None => out["result"] = result,
    }
    emit(&out)?;
    ended(if bad.is_empty() { 0 } else { CHECK_FAILED })
}
