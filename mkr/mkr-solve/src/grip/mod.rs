//! Grips: where a hand's fingers go on a prop, solved on the model's own skin.
//!
//! A solve is a hand at rest ([`hand::Hand`]), a style and its prop: a least-squares problem on the joints and the
//! hand's place, its residuals the contacts, the walls (no skin in the prop, no finger in another), and the priors of a
//! natural hand. It is run from several starts side by side and the best one kept. The styles: [`pen`] (a lateral
//! tripod, and the way a writing hand holds it over the paper), [`wheel`] (a power grip on a ring), [`pinch`] (thumb and
//! index pads on a thin object), [`rest`] (a relaxed hand on a plane), [`neck`] (a fretting hand), [`pluck`] (a bass
//! player's fingers).
//!
//! `mkr-solve grip IN.npz OUT.npz [IN OUT ...]`: IN holds the hand (side, names, parents, heads, tails, rest_rot, V, W,
//! arm_chain: what the build measured) and `spec`, JSON text {"style", "prop", "params"}. OUT: `bones` (n,) names,
//! `quats` (n, 4) w x y z local rotations, `target_in_wrist` (4, 4) the grip's frame in the wrist's rest frame, `report`
//! JSON text {"style", "side", "report", "solver", ...}; a style with more poses than one adds `pose_names` (m,),
//! `pose_bones` (m, k) and `pose_quats` (m, k, 4).
//!
//! Exactness: grade B against the Python solver this replaced (the objective is its, term for term; the walk is scipy's
//! with exact derivatives), so a solve ends in the same minimum unless rounding tips a start into another one.

pub mod ad;
pub mod hand;
pub mod lsq;
mod neck;
mod pen;
mod pinch;
mod pluck;
mod rest;
mod shared;
pub mod spec;
mod wheel;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::npz::{Array, Data, read_npz, write_npz};
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use ad::{M3, Num, V3, rotvec};
use hand::{BONES, Hand, Skin};
use spec::Refusal;

/// Raised when a solve's results change: it is in the report, and the build's cache key reads this source.
pub const VERSION: i64 = 4;

/// The solvers' code, for the key a grip is kept under.
pub const CODE: u64 = mk_base::code!("ad.rs", "hand.rs", "lsq.rs", "mod.rs", "neck.rs", "pen.rs", "pinch.rs", "pluck.rs", "rest.rs", "shared.rs", "spec.rs", "wheel.rs");

/// A solved grip.
pub struct Answer {
    /// Every joint's rotation from rest, in rest axes, relative to its parent's.
    pub q: [DMat3; BONES],
    /// The grip's frame in the hand model's.
    pub r: DMat3,
    pub p: DVec3,
    pub report: Map<String, Value>,
    pub solver: Map<String, Value>,
    /// The prop's rotation in the world while writing [w, x, y, z].
    pub quat: Option<[f64; 4]>,
    /// (name, its bones' local rotations)
    pub poses: Vec<(String, Vec<(String, [f64; 4])>)>,
}

impl Answer {
    fn new(
        q: [DMat3; BONES],
        r: DMat3,
        p: DVec3,
        report: Map<String, Value>,
        cost: f64,
        seeds: i64,
        x: Option<&[f64]>,
    ) -> Answer {
        let mut solver = Map::new();
        solver.insert("version".into(), json!(VERSION));
        solver.insert("cost".into(), json!(cost));
        solver.insert("seeds".into(), json!(seeds));
        if let Some(x) = x {
            solver.insert("x".into(), json!(x));
        }
        Answer { q, r, p, report, solver, quat: None, poses: Vec::new() }
    }
}

/// The first of the cheapest runs.
fn best<T>(runs: Vec<(f64, T)>) -> (f64, T) {
    runs.into_iter().reduce(|a, b| if b.0 < a.0 { b } else { a }).expect("a solve has a start")
}

/// A start's frame moved by the unknowns `x`: a translation (mm), then a rotation vector (rad).
fn turned_start<S: Num>(start: &(DMat3, DVec3), x: &[S]) -> (M3<S>, V3<S>) {
    let r = rotvec(&V3::new(x[3], x[4], x[5])).mulm(&start.0);
    (r, V3::new(x[0] * 1e-3, x[1] * 1e-3, x[2] * 1e-3).plus(start.1))
}

/// A start's frame knocked off its design: turned by `rad`, moved by `m`, one standard deviation each.
fn jolt(start: &mut (DMat3, DVec3), rng: &mut Rng, rad: f64, m: f64) {
    let mut draw = |sd: f64| {
        let v: [f64; 3] = std::array::from_fn(|_| rng.normal(0.0, sd));
        v
    };
    start.0 = rotvec(&V3::<f64>::c(draw(rad).into())).v() * start.0;
    start.1 += DVec3::from(draw(m));
}

/// Solves one grip.
pub fn solve(style: &str, skin: &Skin, prop: &Value, params: &Map<String, Value>) -> Result<Answer> {
    let table = || prop.as_object().ok_or_else(|| anyhow!("a {style} prop is a table"));
    match style {
        "pen" => pen::solve(&Hand::new(skin)?, table()?, params),
        "wheel" | "ring" => wheel::solve(skin, prop, params),
        "pinch" => pinch::solve(&Hand::new(skin)?, prop, params),
        "rest" => rest::solve(&Hand::new(skin)?, prop, params),
        "neck" => neck::solve(&Hand::new(skin)?, prop, params),
        "pluck" => pluck::solve(skin, prop, params),
        _ => bail!("unknown grip style '{style}' (have pen, wheel, pinch, rest, neck, pluck)"),
    }
}

/// The hand and the spec of an input file.
pub fn read(path: &Path) -> Result<(Skin, Value)> {
    let a = read_npz(path)?;
    let get = |k: &str| a.get(k).ok_or_else(|| Refusal("KeyError", format!("'{k}'")));
    let text = |k: &str| -> Result<Vec<String>> {
        match &get(k)?.data {
            Data::Text(t) => Ok(t.clone()),
            _ => bail!("{k} is not text"),
        }
    };
    let points = |k: &str| -> Result<Vec<DVec3>> {
        Ok(get(k)?.rows::<3>().with_context(|| k.to_string())?.into_iter().map(DVec3::from).collect())
    };
    let one = |k: &str| -> Result<String> { text(k)?.into_iter().next().ok_or_else(|| anyhow!("{k} is empty")) };
    let side = one("side")?.to_uppercase();
    ensure!(side == "L" || side == "R", "side must be L or R, got '{side}'");
    let w = get("W")?;
    let v = points("V")?;
    ensure!(
        w.shape == [v.len(), BONES + 1],
        "hand model needs {BONES} chain entries and weights (n, {})",
        BONES + 1
    );
    let rest = get("rest_rot")?.f64()?;
    let arm_chain = match a.contains_key("arm_chain") {
        true => points("arm_chain")?.try_into().map_err(|_| anyhow!("arm_chain is (3, 3)"))?,
        false => [DVec3::NAN; 3],
    };
    let skin = Skin {
        side: side.chars().next().unwrap(),
        names: text("names")?,
        parents: get("parents")?.i64()?,
        heads: points("heads")?,
        tails: points("tails")?,
        rest_rot: rest.chunks_exact(9).map(shared::rows).collect(),
        v,
        w: w.f64()?,
        arm_chain,
    };
    Ok((skin, spec::parse(&one("spec")?)?))
}

/// A solve's arrays by name (`bones`, `quats`, `target_in_wrist`, the poses') and its report.
pub type Outcome = (BTreeMap<String, Array>, Value);

/// Solves one grip and writes it out as the module's OUT has it, the report apart.
pub fn outcome(style: &str, skin: &Skin, prop: &Value, params: &Map<String, Value>) -> Result<Outcome> {
    let t0 = Instant::now();
    let a = solve(style, skin, prop, params)?;
    let hd = Hand::new(skin)?;
    let mut solver = a.solver;
    solver.insert("seconds".into(), json!(mk_base::np::py_round(t0.elapsed().as_secs_f64(), 3)));
    let mut report = Map::new();
    report.insert("style".into(), json!(if style == "ring" { "wheel" } else { style }));
    report.insert("side".into(), json!(skin.side.to_string()));
    report.insert("report".into(), a.report.into());
    report.insert("solver".into(), solver.into());
    if let Some(q) = a.quat {
        report.insert("frame_world_quat".into(), json!(q));
    }
    let quats = hd.local_quats(&a.q);
    let target: Vec<f64> = hd.frame_in_wrist(&a.r, a.p).concat();
    let text = |shape: Vec<usize>, v: Vec<String>| Array::new(shape, Data::Text(v));
    let mut out = BTreeMap::from([
        ("bones".to_owned(), text(vec![quats.len()], quats.iter().map(|q| q.0.clone()).collect())),
        ("quats".to_owned(), Array::new(vec![quats.len(), 4], quats.iter().flat_map(|q| q.1).collect::<Vec<f64>>())),
        ("target_in_wrist".to_owned(), Array::new(vec![4, 4], target)),
    ]);
    if !a.poses.is_empty() {
        let (m, k) = (a.poses.len(), a.poses[0].1.len());
        ensure!(a.poses.iter().all(|p| p.1.len() == k), "the poses' fingers have different joints");
        let all = || a.poses.iter().flat_map(|p| &p.1);
        out.insert("pose_names".into(), text(vec![m], a.poses.iter().map(|p| p.0.clone()).collect()));
        out.insert("pose_bones".into(), text(vec![m, k], all().map(|q| q.0.clone()).collect()));
        out.insert("pose_quats".into(), Array::new(vec![m, k, 4], all().flat_map(|q| q.1).collect::<Vec<f64>>()));
    }
    Ok((out, report.into()))
}

fn solve_file(input: &Path, output: &Path) -> Result<String> {
    let (skin, spec) = read(input)?;
    let style = spec["style"].as_str().ok_or_else(|| Refusal("KeyError", "'style'".into()))?;
    let empty = json!({});
    let or_empty = |k: &str| spec.get(k).filter(|v| !v.is_null()).unwrap_or(&empty);
    let params = or_empty("params").as_object().ok_or_else(|| anyhow!("params is a table"))?;
    let (mut arrays, report) = outcome(style, &skin, or_empty("prop"), params)?;
    let line = format!("grip {} {}: {}s", report["style"].as_str().unwrap_or(style), skin.side, report["solver"]["seconds"]);
    arrays.insert("report".into(), Array::new(vec![], Data::Text(vec![serde_json::to_string(&report)?])));
    write_npz(output, arrays.iter().map(|(k, v)| (k.as_str(), v)), false)?;
    Ok(line)
}

/// `mkr-solve grip IN OUT [IN OUT ...]`: every solve side by side. A refused one says why (`grip: bad input: ValueError:
/// ...`) and leaves no OUT; the others keep theirs. Exit codes: 0 ok, 2 bad input.
pub fn main(args: &[PathBuf]) -> i32 {
    if args.is_empty() || args.len() % 2 != 0 {
        eprintln!("usage: mkr-solve grip IN.npz OUT.npz [IN.npz OUT.npz ...]");
        return 2;
    }
    let pairs: Vec<&[PathBuf]> = args.chunks(2).collect();
    let said: Vec<Result<String>> = pairs.par_iter().map(|p| solve_file(&p[0], &p[1])).collect();
    let mut code = 0;
    for r in said {
        match r {
            Ok(line) => eprintln!("{line}"),
            Err(e) => {
                let kind = e.downcast_ref::<Refusal>().map_or("ValueError", |r| r.0);
                eprintln!("grip: bad input: {kind}: {e:#}");
                code = 2;
            }
        }
    }
    code
}
