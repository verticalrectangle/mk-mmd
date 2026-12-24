//! `mk part`: a prop of the project as one packed file (mk-run makes it).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use mk_ctx::{Ctx, Options};
use mk_tools::common::{OrUsage, ProjectArg, emit};
use serde_json::json;

const HELP: &str = "\
Make one [[prop]] of the project alone and write it as a packed part: one file that holds its objects, meshes, materials,
pictures, keys, use points and colliders. Another project names it as a card (card = \"props/cup.part\"), or in a card file
({\"source\": \"props/cup.part\", ...}) whose keys win over the card inside. It is finished: its colours are those it has here,
no palette or slots change them.

Examples:
  mk part cup                      # writes cup.part
  mk part cup ../next_film/props/cup.part
";

/// write a prop of the project as one file
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// the prop's name in mk.toml
    name: String,
    /// the file to write (default: NAME.part)
    out: Option<PathBuf>,
    #[command(flatten)]
    project: ProjectArg,
}

pub fn run(args: Args) -> Result<()> {
    let options = Options { assets: mk_base::config::load()?.assets, ..Options::default() };
    let ctx = Ctx::new(Arc::new(args.project.need()?), options).or_usage()?;
    let bytes = mk_run::packed(&ctx, &args.name).or_usage()?;
    let out = args.out.unwrap_or_else(|| format!("{}.part", args.name).into());
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    }
    std::fs::write(&out, &bytes).with_context(|| out.display().to_string())?;
    emit(&json!({"part": out, "bytes": bytes.len()}))
}
