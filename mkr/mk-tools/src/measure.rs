//! `mk measure`: read measurements off a pixel map (`mk look --map`): edges, extents, gaps, points and distances in pixels
//! and centimetres.

use std::path::PathBuf;

use anyhow::Result;
use mk_base::pyjson::Repr;
use serde_json::{Value, json};

use crate::common::{OrUsage, emit, usage};
use crate::pixmap::{Map, map_path, parse_span};

const HELP: &str = "\
Read measurements off a pixel map, the <image>.map.npz `mk look --map` writes beside an image: what is at each
of its pixels (material, object, the point in the world and on the model at rest, its depth), from the scene's own
geometry seen through the image's camera. Pixels are (x, y) from the image's top left; ranges are inclusive, A:B or
A:B:STEP. Materials are named as in the scene (a comma list; `*` is any surface); a name the map lacks is an error that
lists the ones it has.

Without a question: the image size, the camera and every material seen (pixels, box).
  --at X,Y               what a pixel shows: material, object, polygon, world and rest point, depth, cm per pixel
  --edges MATS --x A:B   per column, the first and last row showing MATS (--y keeps to some rows): pixels, the size as
                         seen (seen_cm) and between the two surface points (cm in the world, cm_rest at rest), and the
                         runs (2 or more: something crosses the material)
  --extent MATS --y A:B  per row, the first and last column showing MATS (--x keeps to some columns)
  --gaps [MATS] --y A:B  per row, the runs that show no surface (or none of MATS) with one on both sides: the space
                         between an arm and the body, an opening (--x keeps to some columns)
  --dist X,Y:X,Y         centimetres between the surface points at two pixels, in the world and at rest
  --where X,Y,Z          where a world point (metres) is in the image, and whether a surface hides it

Examples:
  mk measure front_sq_00061.map.npz
  mk measure front_sq_00061.map.npz --edges セーターリブ --x 300:900:20 --y 150:500
  mk measure front_sq_00061.map.npz --gaps --y 430:600:10 --x 150:480
  mk measure front_sq_00061.map.npz --at 600,300 --dist 600,254:600,368 --where 0.098,0.006,1.286
";

/// measurements off a pixel map (mk look --map): edges, gaps, points, cm
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// a pixel map (or its image: the map beside it is read)
    #[arg(value_name = "MAP.npz")]
    pub map: PathBuf,
    /// what a pixel shows (repeatable)
    #[arg(long, value_name = "X,Y", allow_hyphen_values = true)]
    pub at: Vec<String>,
    /// first and last row of the materials per column (needs --x)
    #[arg(long, value_name = "MATS")]
    pub edges: Option<String>,
    /// first and last column of the materials per row (needs --y)
    #[arg(long, value_name = "MATS")]
    pub extent: Option<String>,
    /// runs between covered pixels per row (needs --y; MATS: what counts as covered, default any surface)
    #[arg(long, value_name = "MATS", num_args = 0..=1, default_missing_value = "*")]
    pub gaps: Option<String>,
    /// columns (inclusive)
    #[arg(long, value_name = "A:B[:STEP]", allow_hyphen_values = true)]
    pub x: Option<String>,
    /// rows (inclusive)
    #[arg(long, value_name = "A:B[:STEP]", allow_hyphen_values = true)]
    pub y: Option<String>,
    /// cm between two pixels' surface points (repeatable)
    #[arg(long, value_name = "X,Y:X,Y", allow_hyphen_values = true)]
    pub dist: Vec<String>,
    /// a world point in the image (repeatable)
    #[arg(long = "where", value_name = "X,Y,Z", allow_hyphen_values = true)]
    pub place: Vec<String>,
}

fn floats<const K: usize>(said: &str) -> Option<[f64; K]> {
    said.split(',').map(|v| v.trim().parse().ok()).collect::<Option<Vec<f64>>>()?.try_into().ok()
}

fn pixel(said: &str, what: &str) -> Result<[i64; 2]> {
    let p = floats::<2>(said).ok_or_else(|| usage(format_args!("{what} {}: want X,Y (pixels)", said.repr())))?;
    Ok(p.map(|v| v.round_ties_even() as i64))
}

pub fn run(args: Args) -> Result<()> {
    let map = args.map.extension().is_some_and(|e| e == "npz");
    let path = if map { args.map.clone() } else { map_path(&args.map) };
    let m = Map::load(&path).or_usage()?;
    let span = |s: &Option<String>, n: usize, what: &str| s.as_ref().map(|s| parse_span(s, n, what)).transpose().or_usage();
    let (xs, ys) = (span(&args.x, m.w, "--x")?, span(&args.y, m.h, "--y")?);
    let mut res = serde_json::Map::new();
    res.insert("map".into(), json!(path));
    res.insert("size".into(), json!([m.w, m.h]));
    let told = res.len();
    if !args.at.is_empty() {
        let at: Result<Vec<Value>> = args.at.iter().map(|a| m.at(pixel(a, "--at")?).or_usage()).collect();
        res.insert("at".into(), at?.into());
    }
    if let Some(names) = &args.edges {
        let xs = xs.as_ref().ok_or_else(|| usage("--edges needs --x (the columns)"))?;
        res.insert("edges".into(), json!({"materials": names, "columns": m.edges(names, xs, ys.as_deref()).or_usage()?}));
    }
    if let Some(names) = &args.extent {
        let ys = ys.as_ref().ok_or_else(|| usage("--extent needs --y (the rows)"))?;
        res.insert("extent".into(), json!({"materials": names, "rows": m.extent(names, ys, xs.as_deref()).or_usage()?}));
    }
    if let Some(names) = &args.gaps {
        let ys = ys.as_ref().ok_or_else(|| usage("--gaps needs --y (the rows)"))?;
        res.insert("gaps".into(), json!({"materials": names, "rows": m.gaps(ys, Some(names), xs.as_deref()).or_usage()?}));
    }
    if !args.dist.is_empty() {
        let one = |d: &String| {
            let (a, b) = d.split_once(':').unwrap_or((d, ""));
            m.distance(pixel(a, "--dist")?, pixel(b, "--dist")?).or_usage()
        };
        res.insert("dist".into(), args.dist.iter().map(one).collect::<Result<Vec<Value>>>()?.into());
    }
    if !args.place.is_empty() {
        let one = |w: &String| {
            let p = floats::<3>(w).ok_or_else(|| usage(format_args!("--where {}: want X,Y,Z (metres)", w.repr())))?;
            Ok(m.at_point(p))
        };
        res.insert("where".into(), args.place.iter().map(one).collect::<Result<Vec<Value>>>()?.into());
    }
    if res.len() == told {
        if let Value::Object(s) = m.summary() {
            res.extend(s);
        }
    }
    emit(&res)
}
