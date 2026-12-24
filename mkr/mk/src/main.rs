//! `mk`: videos of MMD-style characters from one `mk.toml`. The table of the commands, and how each is started: nothing is
//! read or prepared before the command is known.
//!
//! A command prints its report as JSON on stdout. The exit code: 0; 1 for a check, a gate or a verification that failed;
//! 2 for a mistake in the call or in the project; 3 for an error while it ran ([`mk_tools::common`]).

mod build;
mod film;
mod look;
mod model;
mod part;
mod post;
mod render;

use anyhow::Result;
use clap::{Arg, ArgAction, Command};
use mk_tools::common::{VERSION, finish};
use mk_tools::{assets, brief, checks, doctor, export, gpu, grip, inspect, mark, measure, play, query, reference, review, round, site, timeline};

/// What a command does with the arguments after its name.
type Run = fn(&[String]) -> Result<()>;

/// What of a photo is the thing pointed at, for shape's comparisons.
fn cut_out(photo: &std::path::Path, hints: &mk_shape::eyes::Hints) -> anyhow::Result<mk_shape::eyes::cut::Rough> {
    let on = mk_tools::reference::cutout::cutout(photo, &hints.on, &hints.off, hints.around)?;
    Ok(mk_shape::eyes::cut::Rough { size: [mk_tools::reference::sam::MASK; 2], on })
}

/// The commands: name, a line of help, what runs it.
const COMMANDS: &[(&str, &str, Run)] = &[
    ("assets", "asset registry and credits", |a| start("assets", a, assets::run)),
    ("brief", "start a video from a song and read what the person wants (the Brief tab)", |a| start("brief", a, brief::run)),
    ("build", "build the scene from mk.toml", |a| start("build", a, build::run)),
    ("check", "measure and compare against thresholds", |a| start("check", a, checks::run)),
    ("doctor", "check the environment (tools, disk, graphics card)", |a| start("doctor", a, doctor::run)),
    ("export", "the project as files to put elsewhere (web: a static page of its scene)", |a| start("export", a, export::run)),
    ("gpu", "the GPU lock: run a command holding it; who holds it, the card's memory", |a| start("gpu", a, gpu::run)),
    ("grip", "solve a hand grip on a prop (pen, wheel, pinch, rest, neck)", |a| start("grip", a, grip::run)),
    ("inspect", "describe models (rig.json) and motions", |a| start("inspect", a, inspect::run)),
    ("look", "render quick views (cut, cameras, orbits); sheets and A/B", |a| start("look", a, look::run)),
    ("mark", "draw on an image: a pixel grid, crops, a plan from a marks file, a photo beside", |a| start("mark", a, mark::run)),
    ("mcp", "a server for agents: shape files, warm", |_| {
        mk_shape::eyes::cut::with_cutter(cut_out);
        mk_shape::host::mcp::main()
    }),
    ("measure", "measurements off a pixel map (mk look --map): edges, gaps, points, cm", |a| start("measure", a, measure::run)),
    ("model", "build an original character (parts -> PMX, rig.json)", |a| start("model", a, model::run)),
    ("part", "a prop of the project packed in one file, to use elsewhere", |a| start("part", a, part::run)),
    ("pintrack", "follow a seat in a clip: the rows of a pinned sticker's track", |a| start("pintrack", a, mk_film::pintrack::run)),
    ("play", "open the encoded cut in the player of your choice (the player setting)", |a| start("play", a, play::run)),
    ("post", "grade frames and encode MP4s with audio", |a| start("post", a, post::run)),
    ("ref", "reference clips: search, track, measure, performance parameters", |a| start("ref", a, reference::cmd::run)),
    ("render", "render the cut per output (resumable)", |a| start("render", a, render::run)),
    ("q", "evaluate an expression over frames", |a| start("q", a, query::run)),
    ("review", "put decisions to a person: pictures, choices, notes and 3D models on a page", |a| start("review", a, review::run)),
    ("round", "build, render, diff against the accepted frames by shot, check, post", |a| start("round", a, round::run)),
    ("shape", "run a shape file and say what it made", |a| {
        mk_shape::eyes::cut::with_cutter(cut_out);
        mk_tools::common::ended(mk_shape::host::cli::main(a)?)
    }),
    ("site", "the project's page: brief, reviews, music, scene and checks", |a| start("site", a, site::run)),
    ("timeline", "analyse a song span (beats, loudness, note onsets, word timings)", |a| start("timeline", a, timeline::cmd::run)),
    ("video", "measures of an encoded video: flashes, a loop's join, stills and sheets, two videos compared", |a| start("video", a, video)),
];

const ABOUT: &str = "`mk`: agent-friendly MMD videos: characters, sets, light, cameras and the film, from one mk.toml.
Run `mk <command> -h` for details and examples.";

const AFTER: &str = "\
Making a video, in order: brief new, assets add, timeline analyze, build, check, look, render, post,
assets credits.
Output is JSON on stdout. Exit codes: 0 ok, 1 a check, gate or verification failed, 2 usage or
configuration error, 3 runtime error.
Docs: README.md, docs/AGENTS.md (the playbook), docs/design.md (the reference).";

/// Python's argparse, as today's scripts and habits know it: `-h` says all, an option may be cut short, a value may be a
/// negative number.
fn habits(c: Command) -> Command {
    c.disable_help_flag(true)
        .disable_help_subcommand(true)
        .infer_long_args(true)
        .max_term_width(120)
        .mut_args(|a| if a.get_action().takes_values() { a.allow_negative_numbers(true) } else { a })
        .arg(Arg::new("help").short('h').long("help").action(ArgAction::HelpLong).help("show this help message and exit"))
        .mut_subcommands(habits)
}

/// Reads `args` as the arguments of `name`; a mistake in them ends the process with 2, its help with 0.
fn read<A: clap::Args>(name: &str, args: impl Iterator<Item = String>) -> A {
    let command = habits(A::augment_args(Command::new("mk").bin_name(name)));
    let found = command.get_matches_from(std::iter::once(name.to_owned()).chain(args));
    A::from_arg_matches(&found).unwrap_or_else(|e| e.exit())
}

/// Runs a command on its arguments.
fn start<A: clap::Args>(name: &str, args: &[String], run: fn(A) -> Result<()>) -> Result<()> {
    run(read(&format!("mk {name}"), args.iter().cloned()))
}

/// `mk video`: mk-measure's report, 1 when a limit is broken.
fn video(args: mk_measure::Args) -> Result<()> {
    let said = mk_measure::run(args).map_err(|e| if e.is::<mk_measure::Usage>() { mk_tools::common::usage(format_args!("{e:#}")) } else { e })?;
    mk_tools::common::emit(&said.report)?;
    mk_tools::common::ended(i32::from(!said.ok))
}

/// `mk --help`.
fn help() -> String {
    let mut said = format!("usage: mk [-h] [--version] COMMAND ...\n\n{ABOUT}\n\ncommands:\n");
    for (name, does, _) in COMMANDS {
        said += &format!("  {name:<9} {does}\n");
    }
    said + "\noptions:\n  -h, --help  show this help message and exit\n  --version   show program's version number and exit\n\n" + AFTER
}

fn main() {
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let code = match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!("{}", help());
            0
        }
        Some("--version") => {
            println!("mk-mmd {VERSION}");
            0
        }
        Some(name) => match COMMANDS.iter().find(|c| c.0 == name) {
            Some((_, _, run)) => finish(mk_base::fault::caught(&format!("mk {name}"), || run(&args[1..]))),
            None => {
                let names: Vec<_> = COMMANDS.iter().map(|c| c.0).collect();
                eprintln!("mk: error: no command '{name}' (choose from {})", names.join(", "));
                2
            }
        },
        None => {
            eprintln!("{}", help());
            2
        }
    };
    std::process::exit(code);
}
