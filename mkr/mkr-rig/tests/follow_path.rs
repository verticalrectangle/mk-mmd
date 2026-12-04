#![cfg(feature = "follow_path")]
//! A curve's path and the Follow Path constraint against Blender's numbers (`tests/data/follow_path/*.json`, written
//! by `tests/blender/follow_path_cases.py`).
//!
//! Each family prints its largest difference from Blender and the evaluations past 2e-5 (`--nocapture`).

mod common;

use anyhow::{Context, Result};
use mkr_rig::follow_path::*;
use mkr_rig::math::{mat4_rows, DMat4, DVec3};
use serde_json::Value;

/// Blender's 32-bit floats: most evaluations agree within 2e-5 ([`TOL`]); a few within 1e-4 ([`TOL_F32`]): a frame
/// carried over many small turns or between nearly equal directions (an order 2 NURBS spline: tessellated points on
/// straight lines), a position far along a long path or past its ends (its arc length in 32 bits).
const TOL: f64 = 2e-5;
const TOL_F32: f64 = 1e-4;

fn mat(v: &Value) -> DMat4 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    mat4_rows(&a.try_into().unwrap())
}

fn v3(v: &Value) -> DVec3 {
    let a: Vec<f64> = v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    DVec3::new(a[0], a[1], a[2])
}

fn s<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or_else(|| panic!("{key}"))
}

fn f(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap_or_else(|| panic!("{key}"))
}

fn b(v: &Value, key: &str) -> bool {
    v[key].as_bool().unwrap_or_else(|| panic!("{key}"))
}

fn spline(sp: &Value) -> Result<Spline> {
    let kind = SplineType::from_name(s(sp, "type"))?;
    let points = sp["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| -> Result<ControlPoint> {
            let co: Vec<f64> = p["co"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let (hl, hr, tl, tr) = if kind == SplineType::Bezier {
                (
                    v3(&p["handle_left"]),
                    v3(&p["handle_right"]),
                    HandleType::from_name(s(p, "handle_left_type"))?,
                    HandleType::from_name(s(p, "handle_right_type"))?,
                )
            } else {
                (DVec3::ZERO, DVec3::ZERO, HandleType::Free, HandleType::Free)
            };
            Ok(ControlPoint {
                co: DVec3::new(co[0], co[1], co[2]),
                w: co.get(3).copied().unwrap_or(1.0),
                handle_left: hl,
                handle_right: hr,
                handle_left_type: tl,
                handle_right_type: tr,
                tilt: f(p, "tilt"),
                radius: f(p, "radius"),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Spline {
        kind,
        points,
        use_cyclic_u: b(sp, "use_cyclic_u"),
        resolution_u: sp["resolution_u"].as_u64().unwrap() as u32,
        order_u: sp["order_u"].as_u64().unwrap() as u32,
        use_endpoint_u: b(sp, "use_endpoint_u"),
        use_bezier_u: b(sp, "use_bezier_u"),
        tilt_interpolation: Interpolation::from_name(s(sp, "tilt_interpolation"))?,
        radius_interpolation: Interpolation::from_name(s(sp, "radius_interpolation"))?,
    })
}

fn path_of(case: &Value) -> Result<Option<Path>> {
    let cu = &case["curve"];
    let splines = case["splines"].as_array().unwrap().iter().map(spline).collect::<Result<Vec<_>>>()?;
    let settings = CurveSettings {
        twist_mode: TwistMode::from_name(s(cu, "twist_mode"))?,
        twist_smooth: f(cu, "twist_smooth"),
        is_3d: s(cu, "dimensions") == "3D",
    };
    Path::new(&splines, &settings)
}

/// Blender's tessellation (the evaluated mesh) against the path's points. The mesh of a cyclic spline may start at
/// another point than the path (a Bezier spline's path starts at its last point): the evaluations prove where the path
/// starts, this the points.
fn check_tess(case: &Value, path: Option<&Path>) -> f64 {
    let Some(path) = path else { return 0.0 };
    let sp = &case["splines"][0];
    if s(sp, "type") == "NURBS" && b(sp, "use_cyclic_u") && sp["resolution_u"].as_u64() == Some(1) {
        // Blender draws a cyclic NURBS spline of resolution 1 as its control points; its path is not those.
        return 0.0;
    }
    let mut tess: Vec<DVec3> = case["tess"].as_array().unwrap().iter().map(v3).collect();
    // The path drops a point on its predecessor.
    tess.dedup();
    // A curve of two splines tessellates both: the path is the first's.
    let m = path.points.len();
    assert!(m <= tess.len(), "{}: {} points against {}", s(case, "name"), m, tess.len());
    let rolls = if path.cyclic { m } else { 1 };
    (0..rolls)
        .map(|r| (0..m).map(|i| (path.points[i] - tess[(i + r) % m]).abs().max_element()).fold(0.0, f64::max))
        .fold(f64::INFINITY, f64::min)
}

fn run(file: &str) -> Result<(f64, f64, usize, usize)> {
    let path = format!("{}/tests/data/follow_path/{file}.json", env!("CARGO_MANIFEST_DIR"));
    let data: Value = serde_json::from_str(&common::read_to_string(&path).context(path.clone())?)?;
    let (mut worst, mut worst_tess, mut cases, mut evals, mut over) = (0.0f64, 0.0f64, 0, 0, vec![]);
    let mut fails = vec![];
    for case in data["cases"].as_array().unwrap() {
        let name = s(case, "name");
        let p = path_of(case).with_context(|| name.to_string())?;
        let dt = check_tess(case, p.as_ref());
        worst_tess = worst_tess.max(dt);
        if dt > TOL {
            fails.push(format!("{name}: tessellation {dt:.2e}"));
        }
        let cu = &case["curve"];
        let world = mat(&case["curve_world"]);
        cases += 1;
        for (i, ev) in case["evals"].as_array().unwrap().iter().enumerate() {
            let set = &ev["settings"];
            let con = FollowPath {
                use_fixed_location: b(set, "use_fixed_location"),
                offset_factor: f(set, "offset_factor"),
                offset: f(set, "offset"),
                use_curve_follow: b(set, "use_curve_follow"),
                forward_axis: ForwardAxis::from_name(s(set, "forward_axis"))?,
                up_axis: UpAxis::from_name(s(set, "up_axis"))?,
                use_curve_radius: b(set, "use_curve_radius"),
            };
            let time = PathTime {
                eval_time: f(ev, "eval_time"),
                path_duration: f(cu, "path_duration"),
                use_path_clamp: b(cu, "use_path_clamp"),
            };
            let got = follow_path(&mat(&ev["owner"]), &world, p.as_ref(), &con, &time);
            let d = (got - mat(&ev["expected"])).abs().to_cols_array().into_iter().fold(0.0, f64::max);
            worst = worst.max(d);
            evals += 1;
            if d > TOL {
                let at = p.as_ref().map(|p| factor(&con, &time, p));
                let dp = (got - mat(&ev["expected"])).w_axis.abs().max_element();
                let line = format!("{name}[{i}] {d:.2e} (position {dp:.2e}) factor {at:.4?} {set}");
                if d > TOL_F32 {
                    fails.push(line);
                } else {
                    over.push(line);
                }
            }
        }
    }
    println!(
        "{file}: {cases} curves, {evals} evaluations, largest difference {worst:.2e}, {} over {TOL:.0e} (tessellation \
         {worst_tess:.2e})",
        over.len()
    );
    for line in &over {
        println!("  {line}");
    }
    assert!(fails.is_empty(), "{file}: {} failing\n{}", fails.len(), fails.join("\n"));
    Ok((worst, worst_tess, cases, evals))
}

#[test]
fn poly() -> Result<()> {
    run("poly").map(|_| ())
}

#[test]
fn bezier() -> Result<()> {
    run("bezier").map(|_| ())
}

#[test]
fn nurbs() -> Result<()> {
    run("nurbs").map(|_| ())
}

#[test]
fn constraint() -> Result<()> {
    run("constraint").map(|_| ())
}

#[test]
fn special() -> Result<()> {
    run("special").map(|_| ())
}

#[test]
fn not_implemented() {
    assert!(TwistMode::from_name("TANGENT").is_err());
    let p = ControlPoint {
        co: DVec3::ZERO,
        w: 1.0,
        handle_left: DVec3::ZERO,
        handle_right: DVec3::ZERO,
        handle_left_type: HandleType::Free,
        handle_right_type: HandleType::Free,
        tilt: 0.0,
        radius: 1.0,
    };
    let sp = Spline {
        kind: SplineType::Poly,
        points: vec![p, ControlPoint { co: DVec3::X, ..p }],
        use_cyclic_u: false,
        resolution_u: 12,
        order_u: 4,
        use_endpoint_u: false,
        use_bezier_u: false,
        tilt_interpolation: Interpolation::Linear,
        radius_interpolation: Interpolation::Linear,
    };
    let ok = CurveSettings { twist_mode: TwistMode::Minimum, twist_smooth: 0.0, is_3d: true };
    assert!(Path::new(std::slice::from_ref(&sp), &ok).unwrap().is_some());
    assert!(Path::new(std::slice::from_ref(&sp), &CurveSettings { is_3d: false, ..ok }).is_err());
    assert!(Path::new(std::slice::from_ref(&sp), &CurveSettings { twist_smooth: 1.0, ..ok }).is_err());
    assert!(Path::new(&[], &ok).is_err());
}

