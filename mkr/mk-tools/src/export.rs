//! `mk export`: the project as files to put elsewhere. `mk export web`: its scene and music as a static page
//! ([`crate::site::export`]).

use std::path::PathBuf;

use anyhow::Result;
use clap::Subcommand;
use serde_json::json;

use crate::assets::{Entry, Registry, word};
use crate::common::{CHECK_FAILED, Failed, OrUsage, ProjectArg, emit};
use crate::credits::{credits_text, project_credits};
use crate::site::export::{self, Options};

const HELP: &str = "\
Export the project (docs/design.md: Exporting the page).

`web` writes the scene mk site shows (the bake played to the music timeline, through the shot cameras or orbiting
freely) as a folder of static files any web server can host: index.html, the page's scripts, data/ (the bake packed to a
fraction of its size, the scene's .glb with WebP textures, the music timeline, each output's video and its sound),
CREDITS.md and licences/ (each credited asset's readme files). The page shows the timeline and the output's video at
once and loads the 3D scene when asked. It runs in an iframe too: index.html?theme=light|dark|mono&view=3d|draft&maxh=PX,
and it posts its height and its clock to the host page (docs/design.md has the messages).

The scene's meshes and textures leave this machine with it, so every credited asset must have a reviewed licence and
none may forbid redistribution (`mk assets show SLUG --terms`, `mk assets set`); otherwise nothing is written (exit 1).

Examples:
  mk export web                                   # out/web/
  mk export web --out ~/site/mk-mmd/hello --outputs 9x16
  mk export web --video draft --side 960          # mk post's drafts, 960 px on the longer side
";

/// the project as files to put elsewhere (web: a static page of its scene)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(Subcommand, Debug)]
pub enum Action {
    /// the scene and music timeline as a static page
    #[command(long_about = HELP)]
    Web(Web),
}

#[derive(clap::Args, Debug)]
pub struct Web {
    /// the folder to write (default: out/web in the project)
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// comma-separated outputs to export videos of (default: all)
    #[arg(long)]
    pub outputs: Option<String>,
    /// mk post's output (its draft when there is none), its draft, or no video (default: final)
    #[arg(long, default_value = "final", value_parser = ["final", "draft", "none"])]
    pub video: String,
    /// the videos' longer side in px, at most (default: 1280)
    #[arg(long, default_value_t = 1280)]
    pub side: u32,
    /// the videos' H.264 quality, lower is better (default: 23)
    #[arg(long, default_value_t = 23)]
    pub crf: u32,
    /// the scene's textures' longer side, at most (default: 1024)
    #[arg(long, default_value_t = 1024)]
    pub texture_side: u32,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// Whether an asset's restrictions say it may not be passed on.
fn forbids(said: &str) -> bool {
    let low = said.to_lowercase();
    let starts = |at: usize| !low[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_');
    let after = |at: usize, what: &str| {
        let rest = &low[at + what.len()..];
        let rest = rest.strip_prefix("is ").unwrap_or(rest);
        ["not allowed", "forbidden", "prohibited"].iter().any(|w| rest.starts_with(w))
    };
    low.match_indices("no redistribut").any(|m| starts(m.0))
        || low.match_indices("redistribution ").any(|m| starts(m.0) && after(m.0, m.1))
}

pub fn run(args: Args) -> Result<()> {
    let Action::Web(a) = args.action;
    let proj = a.project.need()?;
    let reg = Registry::load()?;
    let (slugs, lines) = project_credits(&proj, &reg);
    let (text, mut problems) = credits_text(&reg, &slugs, &lines).or_usage()?;
    let entries: Vec<&Entry> = slugs.iter().map(|s| reg.get(s)).collect::<Result<_>>().or_usage()?;
    let slug = |e: &Entry| word(e, "slug").unwrap_or_default().to_owned();
    let bound = entries.iter().filter_map(|e| Some((e, word(e, "restrictions").filter(|r| forbids(r))?)));
    problems.extend(bound.map(|(e, r)| format!("{}: its restrictions forbid redistribution ({r})", slug(e))));
    let readmes = |e: &&Entry| -> Vec<(String, PathBuf)> {
        let all = e.get("readmes").and_then(serde_json::Value::as_array).into_iter().flatten();
        all.filter_map(|r| Some((slug(e), PathBuf::from(r.as_str()?)))).collect()
    };
    let licences: Vec<(String, PathBuf)> = entries.iter().flat_map(readmes).collect();
    if problems.is_empty() {
        let gone = licences.iter().filter(|l| !l.1.is_file());
        problems.extend(gone.map(|l| format!("readme not found: {}", l.1.display())));
    }
    if !problems.is_empty() {
        emit(&json!({"written": false, "problems": problems}))?;
        return Err(Failed(CHECK_FAILED).into());
    }
    let out = a.out.unwrap_or_else(|| proj.root.join("out").join("web"));
    let outputs = a.outputs.iter().flat_map(|o| o.split(',')).map(str::trim).filter(|o| !o.is_empty());
    let how = Options {
        outputs: outputs.map(str::to_owned).collect(),
        video: &a.video,
        side: a.side,
        crf: a.crf,
        texture_side: a.texture_side,
        credits: &format!("{text}\n"),
        licences,
    };
    let got = export::export(&proj, &out, &how).or_usage()?;
    emit(&json!({"written": true, "out": got["out"], "bytes": got["bytes"], "scene_bytes": got["scene_bytes"],
                 "videos": got["videos"], "assets": slugs, "notes": got["notes"]}))
}
