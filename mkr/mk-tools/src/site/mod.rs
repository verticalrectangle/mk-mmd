//! `mk site`: the project's page (its brief, its reviews, the music, the scene and its checks), served on this machine.

pub mod api;
pub mod draft;
pub mod export;
pub mod meshes;
pub mod music;
pub mod server;
pub mod show;
pub mod web;

use anyhow::Result;
use serde_json::json;

use crate::common::{ProjectArg, emit, text, usage};

const HELP: &str = "\
The project's page, served by mk on this machine (docs/design.md: The site): in Tern beside this pane,
elsewhere in the browser. One server serves every page mk opens; it stops by itself after three hours without a request.

Examples:
  mk site                       # this project's page
  mk site --tab brief           # its brief: the part of the song and what you want for each line
  mk site --tab music           # its music: the audio, beats, hits, words, shots and effects
  mk site --tab scene           # the built scene played to the music, through the shot cameras
  mk site --tab checks          # the project's checks, failing first, each at its worst moment
  mk site --where tab           # in a new Tern tab
  mk site --stop                # stop the server
";

/// the project's page: brief, reviews, music, scene and checks
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// where it opens in Tern (default: right of this pane)
    #[arg(long = "where", default_value = "right", value_parser = show::PLACES)]
    pub place: String,
    /// the tab it opens on (default: the brief when it is written but not sent, else the reviews)
    #[arg(long, value_parser = ["brief", "reviews", "music", "scene", "checks"])]
    pub tab: Option<String>,
    /// print the page's URL, open nothing
    #[arg(long)]
    pub url: bool,
    /// stop the server
    #[arg(long)]
    pub stop: bool,
    /// be the server, until it is stopped: what the first page starts
    #[arg(long, hide = true)]
    pub serve: bool,
    #[command(flatten)]
    pub project: ProjectArg,
}

pub fn run(args: Args) -> Result<()> {
    if args.serve {
        return server::main();
    }
    if args.stop {
        return emit(&json!({"stopped": server::stop()}));
    }
    let proj = args.project.need()?;
    let open = || -> Result<serde_json::Value> {
        let tab = args.tab.as_ref().map(|t| format!("&tab={t}")).unwrap_or_default();
        let url = show::page("project", &text(&proj.root))? + &tab;
        let mut out = json!({"project": proj.root, "url": url});
        if !args.url {
            let (how, at) = show::show(&url, &args.place, None)?;
            out[how] = at;
        }
        Ok(out)
    };
    emit(&open().map_err(|e| usage(format_args!("cannot open the site: {e:#}")))?)
}
