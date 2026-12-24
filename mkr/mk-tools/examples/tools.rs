//! The commands of this crate as a program of their own, to run them beside the ones they replace.

use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;
use mk_base::npz::{Array, read_npz, write_npz};
use mk_tools::{assets, bakediff, brief, common, doctor, export, gpu, inspect, mark, master, measure, play, review, round, scene_glb, site};

#[derive(Parser)]
enum Tools {
    Assets(assets::Args),
    Bakediff(bakediff::Args),
    Brief(brief::Args),
    Doctor(doctor::Args),
    Export(export::Args),
    Gpu(gpu::Args),
    Inspect(inspect::Args),
    Mark(mark::Args),
    Measure(measure::Args),
    Play(play::Args),
    Review(review::Args),
    Round(round::Args),
    Site(site::Args),
    /// scene.glb of a bake folder that has none
    Glb { bake: PathBuf },
    /// the sound `x` (samples, channels) of an .npz mastered on the hits of a .json
    Master { sound: PathBuf, hits: PathBuf, lane: String, out: PathBuf },
}

fn master(sound: PathBuf, hits: PathBuf, lane: String, out: PathBuf) -> anyhow::Result<()> {
    let x = read_npz(&sound)?.remove("x").context("no x")?.rows::<2>()?;
    let x: Vec<Vec<f64>> = (0..2).map(|c| x.iter().map(|r| r[c]).collect()).collect();
    let hits = mk_base::pyjson::read(&hits)?;
    let cfg = toml::Value::Table([("lane".to_owned(), toml::Value::String(lane))].into_iter().collect());
    let t0 = std::time::Instant::now();
    let (y, report) = master::master(&x, master::SR, hits.as_object().context("hits")?, &cfg)?;
    eprintln!("master {:.3} s", t0.elapsed().as_secs_f64());
    let flat: Vec<f64> = (0..y[0].len()).flat_map(|i| [y[0][i], y[1][i]]).collect();
    write_npz(&out, [("y", &Array::new([y[0].len(), 2], flat))], false)?;
    common::emit(&report)
}

/// The commands `mk round` starts are not this crate's: with `MK_ROUND_STAND_IN` a folder of reports (`<command>.json`,
/// `<command>.code`), they print those.
fn stand_in() -> Option<i32> {
    let folder = PathBuf::from(std::env::var_os("MK_ROUND_STAND_IN")?);
    let command = std::env::args().nth(1)?;
    let code = std::fs::read_to_string(folder.join(format!("{command}.code"))).ok()?;
    print!("{}", std::fs::read_to_string(folder.join(format!("{command}.json"))).ok()?);
    code.trim().parse().ok()
}

fn main() {
    if let Some(code) = stand_in() {
        std::process::exit(code);
    }
    std::process::exit(common::finish(match Tools::parse() {
        Tools::Assets(a) => assets::run(a),
        Tools::Bakediff(a) => bakediff::run(a),
        Tools::Brief(a) => brief::run(a),
        Tools::Doctor(a) => doctor::run(a),
        Tools::Export(a) => export::run(a),
        Tools::Gpu(a) => gpu::run(a),
        Tools::Inspect(a) => inspect::run(a),
        Tools::Mark(a) => mark::run(a),
        Tools::Measure(a) => measure::run(a),
        Tools::Play(a) => play::run(a),
        Tools::Review(a) => review::run(a),
        Tools::Round(a) => round::run(a),
        Tools::Site(a) => site::run(a),
        Tools::Glb { bake } => scene_glb::scene_glb(&bake).and_then(|p| common::emit(&p)),
        Tools::Master { sound, hits, lane, out } => master(sound, hits, lane, out),
    }));
}
