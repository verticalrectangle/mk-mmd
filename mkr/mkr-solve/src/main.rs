//! mkr-solve PLAN RESULT [PLAN RESULT ...]: step the solves planned by mkmmd/solvers/strands_gpu.py (strands),
//! mkmmd/solvers/cable_gpu.py (cords: a plan whose scalar `solver` is "cable") and mkmmd/solvers/strap_gpu.py (straps:
//! "strap") on the GPU, all at once (a workgroup each: the strands in one kernel's dispatches, then the cords in
//! another's, then the straps in a third's), and write each one's records. Exit codes: 0 ok, 2 bad input, 3 the
//! simulation went non-finite, 4 a GPU error.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use mkr_solve::cable::{self, CablePlan};
use mkr_solve::strap::{self, StrapPlan};
use mkr_solve::{Bundle, Gpu, Plan, Timing, run, write_result};

/// What a plan steps (its scalar `solver`).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Strands,
    Cord,
    Strap,
}

fn main() {
    match go() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("mkr-solve: {e:#}");
            std::process::exit(2);
        }
    }
}

fn go() -> Result<i32> {
    let mut args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let check = args.first().is_some_and(|a| a.as_os_str() == "--check");
    if check {
        args.remove(0);
    }
    if args.is_empty() || args.len() % 2 != 0 {
        eprintln!("usage: mkr-solve [--check] PLAN RESULT [PLAN RESULT ...]   (--check: read and pack, no GPU)");
        return Ok(2);
    }
    let t0 = Instant::now();
    // at: each plan's kind and its index among those of its kind
    let (mut plans, mut cords, mut straps, mut at) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for pair in args.chunks(2) {
        let what = || format!("plan {}", pair[0].display());
        let b = Bundle::read(&pair[0]).with_context(what)?;
        match b.scalars.get("solver").and_then(|v| v.as_str()) {
            Some("cable") => {
                at.push((Kind::Cord, cords.len()));
                cords.push(CablePlan::from_bundle(&b).with_context(what)?);
            }
            Some("strap") => {
                at.push((Kind::Strap, straps.len()));
                straps.push(StrapPlan::from_bundle(&b).with_context(what)?);
            }
            _ => {
                at.push((Kind::Strands, plans.len()));
                plans.push(Plan::from_bundle(&b).with_context(what)?);
            }
        }
    }
    let t_read = t0.elapsed().as_secs_f64();
    if check {
        let p = mkr_solve::pack(&plans)?;
        eprintln!(
            "mkr-solve: {} plans, {} cords and {} straps read in {t_read:.2}s: rows {:?}, {} MB of sources, {} MB of \
             records",
            plans.len(),
            cords.len(),
            straps.len(),
            p.nrows,
            16 * p.srcb.len() >> 20,
            16 * p.outv >> 20
        );
        return Ok(0);
    }
    let gpu = Gpu::new()?;
    let t_dev = t0.elapsed().as_secs_f64() - t_read;
    let mut log = |m: &str| eprintln!("{m}");
    let solved = if plans.is_empty() { None } else { Some(run(&gpu, &plans, &mut log)?) };
    let roped = if cords.is_empty() {
        None
    } else {
        match cable::run(&gpu, &cords, &mut log) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("mkr-solve: the cords: {e:#}");
                return Ok(4);
            }
        }
    };
    let banded = if straps.is_empty() {
        None
    } else {
        match strap::run(&gpu, &straps, &mut log) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("mkr-solve: the straps: {e:#}");
                return Ok(4);
            }
        }
    };
    let scalars = |solves: usize, rows: usize, timing: &Timing| {
        let mut sc = serde_json::Map::new();
        sc.insert("adapter".into(), gpu.adapter.clone().into());
        sc.insert("solves".into(), solves.into());
        sc.insert("rows".into(), rows.into());
        sc.insert(
            "seconds".into(),
            serde_json::json!({"read": t_read, "device": t_dev, "upload": timing.upload, "gpu": timing.gpu,
                               "readback": timing.readback, "submissions": timing.submissions}),
        );
        sc
    };
    let mut code = 0;
    for (i, &(kind, j)) in at.iter().enumerate() {
        let out = &args[2 * i + 1];
        if kind == Kind::Cord {
            let (s, timing) = roped.as_ref().unwrap();
            let pl = &cords[j];
            let mut sc = scalars(cords.len(), pl.rows(), timing);
            if let Some(at) = s[j].rec.iter().position(|v| !v.is_finite()) {
                let frame = at / (4 * pl.n);
                sc.insert("nonfinite_slot".into(), frame.into());
                eprintln!("mkr-solve: solve {i}: non-finite cord on frame {frame}");
                code = 3;
            }
            cable::write_result(out, pl, &s[j], sc)?;
        } else if kind == Kind::Strap {
            let (s, timing) = banded.as_ref().unwrap();
            let pl = &straps[j];
            let mut sc = scalars(straps.len(), pl.rows(), timing);
            if let Some(at) = s[j].x.iter().position(|v| !v.is_finite()) {
                let frame = at / (3 * pl.n);
                sc.insert("nonfinite_slot".into(), frame.into());
                eprintln!("mkr-solve: solve {i}: non-finite strap on frame {frame}");
                code = 3;
            }
            strap::write_result(out, pl, &s[j], sc)?;
        } else {
            let (s, timing) = solved.as_ref().unwrap();
            let pl = &plans[j];
            let mut sc = scalars(plans.len(), pl.rows().len(), timing);
            if let Some(at) = s[j].rec.iter().position(|v| !v.iter().all(|x| x.is_finite())) {
                let slot = at / (2 * pl.nb);
                sc.insert("nonfinite_slot".into(), slot.into());
                eprintln!("mkr-solve: solve {i}: non-finite state in record {slot}");
                code = 3;
            }
            write_result(out, pl, &s[j], sc)?;
        }
    }
    if let Some((_, t)) = &solved {
        eprintln!(
            "mkr-solve: {} solves on {}: upload {:.2}s, GPU {:.2}s ({} submissions), readback {:.2}s",
            plans.len(),
            gpu.adapter,
            t.upload,
            t.gpu,
            t.submissions,
            t.readback
        );
    }
    if let Some((_, t)) = &roped {
        eprintln!(
            "mkr-solve: {} cords on {}: upload {:.2}s, GPU {:.2}s ({} submissions), readback {:.2}s",
            cords.len(),
            gpu.adapter,
            t.upload,
            t.gpu,
            t.submissions,
            t.readback
        );
    }
    if let Some((_, t)) = &banded {
        eprintln!(
            "mkr-solve: {} straps on {}: upload {:.2}s, GPU {:.2}s ({} submissions), readback {:.2}s",
            straps.len(),
            gpu.adapter,
            t.upload,
            t.gpu,
            t.submissions,
            t.readback
        );
    }
    Ok(code)
}
