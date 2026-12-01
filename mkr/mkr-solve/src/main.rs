//! mkr-solve PLAN RESULT [PLAN RESULT ...]: step the strands solves planned by mkmmd/solvers/strands_gpu.py on the GPU,
//! all at once (a workgroup each), and write each one's records. Exit codes: 0 ok, 2 bad input, 3 the simulation went
//! non-finite, 4 a GPU error.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use mkr_solve::{Gpu, Plan, run, write_result};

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
    let mut plans = Vec::new();
    for pair in args.chunks(2) {
        plans.push(Plan::read(&pair[0]).with_context(|| format!("plan {}", pair[0].display()))?);
    }
    let t_read = t0.elapsed().as_secs_f64();
    if check {
        let p = mkr_solve::pack(&plans)?;
        eprintln!(
            "mkr-solve: {} plans read in {t_read:.2}s: rows {:?}, {} MB of sources, {} MB of records",
            plans.len(),
            p.nrows,
            16 * p.srcb.len() >> 20,
            16 * p.outv >> 20
        );
        return Ok(0);
    }
    let gpu = Gpu::new()?;
    let t_dev = t0.elapsed().as_secs_f64() - t_read;
    let (solved, timing) = run(&gpu, &plans, &mut |m| eprintln!("{m}"))?;
    let mut code = 0;
    for (i, (pl, s)) in plans.iter().zip(&solved).enumerate() {
        let bad = s.rec.iter().position(|v| !v.iter().all(|x| x.is_finite()));
        let mut sc = serde_json::Map::new();
        sc.insert("adapter".into(), gpu.adapter.clone().into());
        sc.insert("solves".into(), plans.len().into());
        sc.insert("rows".into(), pl.rows().len().into());
        sc.insert(
            "seconds".into(),
            serde_json::json!({"read": t_read, "device": t_dev, "upload": timing.upload, "gpu": timing.gpu,
                               "readback": timing.readback, "submissions": timing.submissions}),
        );
        if let Some(at) = bad {
            let slot = at / (2 * pl.nb);
            sc.insert("nonfinite_slot".into(), slot.into());
            eprintln!("mkr-solve: solve {i}: non-finite state in record {slot}");
            code = 3;
        }
        write_result(&args[2 * i + 1], pl, s, sc)?;
    }
    eprintln!(
        "mkr-solve: {} solves on {}: upload {:.2}s, GPU {:.2}s ({} submissions), readback {:.2}s",
        plans.len(),
        gpu.adapter,
        timing.upload,
        timing.gpu,
        timing.submissions,
        timing.readback
    );
    Ok(code)
}
