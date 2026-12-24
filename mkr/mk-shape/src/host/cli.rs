//! `mk shape FILE`: run a shape file and say what it made.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value as Json, json};

use super::bench::Made;
use super::{Bench, draw, source, words};
use crate::eyes::Report;

pub const HELP: &str = "\
mk shape FILE [options]        run a shape file and say what it made
mk shape library:NAME          the same for one of the library's
  --set NAME=VALUE             a param of the file (as often as needed)
  --at SECONDS                 the time it is run at (0)
  --limit SECONDS              how long the file may run (10): then it is stopped, and the line named
  --json                       the report as JSON
  --see OUT.png                also a quick picture
  --from SIDE                  of its picture: front, back, left, right, top, bottom, corner, or a direction x,y,z (corner)
  --size PIXELS                of its picture (640)
  --mesh OUT.obj               also its forms as they stand, each an object of its name (metres, +z up)
mk shape compare FILE --photo P   how far its outline is from photos, and where (mk shape compare --help)
mk shape trace --photo P       the outline in a photo as points (mk shape trace --help)
mk shape fit FILE --photo P    find its params from photos (mk shape fit --help)
mk shape --words               every function a file has
mk shape --list                the library's names
It ends with 1 when the file fails, a check does not hold or there is a problem.
";

/// `value` as a file would write it: a number, a flag, a list, else a text.
pub fn setting(s: &str) -> Result<(String, Json)> {
    let (k, v) = s.split_once('=').with_context(|| format!("--set takes NAME=VALUE, not {s:?}"))?;
    let v = v.trim();
    let v = match v {
        "True" => json!(true),
        "False" => json!(false),
        "None" => Json::Null,
        v => serde_json::from_str(v).unwrap_or_else(|_| json!(v)),
    };
    Ok((k.trim().to_owned(), v))
}

/// The report as an agent reads it.
pub fn text(made: &Made, r: &Report) -> String {
    let mut out = r.text().trim_end().to_owned();
    if !made.knobs.is_empty() {
        out += "\nparams";
        for k in &made.knobs {
            let range = match (k.lo, k.hi) {
                (Some(a), Some(b)) => format!(" ({a} to {b})"),
                _ => String::new(),
            };
            let note = if k.note.is_empty() { String::new() } else { format!("  {}", k.note) };
            out += &format!("\n  {} = {}{range}{note}", k.name, k.value);
        }
    }
    if !made.printed.is_empty() {
        out += &format!("\nprinted\n{}", made.printed.trim_end());
    }
    out + &format!("\nran {} of {} statements in {:.1} ms\n", made.ran[0], made.ran[1], made.ms)
}
pub fn data(made: &Made, r: &Report) -> Json {
    let mut v = r.json();
    v["params"] = json!(made.knobs);
    v["printed"] = json!(made.printed);
    v["use"] = made.thing.uses.clone().into();
    v
}

/// Every form where it stands, as an OBJ file: its points and its faces, whatever their number of corners.
fn obj(made: &Made) -> String {
    use std::fmt::Write;
    let (mut out, mut from) = (String::new(), 1);
    for f in &made.thing.forms {
        let p = f.poly();
        writeln!(out, "o {}", f.name).expect("a text grows");
        p.v.iter().for_each(|v| writeln!(out, "v {} {} {}", v.x, v.y, v.z).expect("a text grows"));
        for face in p.faces.iter() {
            out.push('f');
            face.iter().for_each(|i| write!(out, " {}", i + from).expect("a text grows"));
            out.push('\n');
        }
        from += p.v.len() as u32;
    }
    out
}

/// The command after `mk shape`; what the process ends with.
pub fn main(args: &[String]) -> Result<i32> {
    let said_as_json = args.iter().any(|a| a == "--json");
    crate::lang::on_over(move |says| {
        if said_as_json { println!("{}", json!({"error": says})) } else { eprintln!("{says}") }
        std::process::exit(1);
    });
    match args.first().map(String::as_str) {
        Some("fit") => return crate::fit::cli::run(&args[1..]),
        Some("compare") => return crate::fit::cli::compare(&args[1..]),
        Some("trace") => return crate::fit::cli::trace(&args[1..]),
        _ => {}
    }
    let (mut file, mut sets, mut at, mut as_json, mut see, mut mesh, mut from, mut size) = (None, Vec::new(), 0.0, false, None, None, "corner".to_owned(), 640);
    let mut limit = None;
    let mut i = args.iter();
    while let Some(a) = i.next() {
        let mut next = || i.next().with_context(|| format!("{a} takes a value"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(0);
            }
            "--words" => {
                print!("{}", words::text());
                return Ok(0);
            }
            "--list" => {
                source::names().for_each(|n| println!("{n}"));
                return Ok(0);
            }
            "--set" => sets.push(setting(next()?)?),
            "--at" => at = next()?.parse().context("--at takes seconds")?,
            "--limit" => {
                let s: f64 = next()?.parse().context("--limit takes seconds")?;
                if !(s > 0.0 && s < 1e6) { bail!("--limit takes seconds, not {s}") }
                limit = Some(s);
            }
            "--json" => as_json = true,
            "--see" => see = Some(next()?.clone()),
            "--mesh" => mesh = Some(next()?.clone()),
            "--from" => from = next()?.clone(),
            "--size" => size = next()?.parse().context("--size takes pixels")?,
            s if s.starts_with('-') => bail!("no option is called {s}\n{HELP}"),
            _ if file.is_some() => bail!("one file at a time: {a}"),
            _ => file = Some(a.clone()),
        }
    }
    let Some(file) = file else { bail!("which file?\n{HELP}") };
    let view = draw::view(&from)?;
    let source = source::open(&file)?;
    let mut bench: Bench = source.bench()?;
    if let Some(s) = limit {
        bench.limit(s);
    }
    let made = match bench.run(&source.text, &source.file, &sets, at) {
        Ok(m) => m,
        Err(e) => {
            if as_json { println!("{}", json!({"error": e.to_string()})) } else { eprintln!("{e}") }
            return Ok(1);
        }
    };
    let report = bench.report(&made);
    if as_json { println!("{}", data(&made, &report)) } else { print!("{}", text(&made, &report)) }
    if let Some(out) = see {
        draw::picture(&made.thing, view, [size, size]).save(Path::new(&out)).with_context(|| out.clone())?;
    }
    if let Some(out) = mesh {
        std::fs::write(&out, obj(&made)).with_context(|| out.clone())?;
    }
    Ok(i32::from(!report.good()))
}
