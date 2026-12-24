//! `mk play`: open the project's encoded cut in the player of your choice (the `player` setting).

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use mk_base::config;
use mk_base::project::Project;
use serde_json::json;

use crate::common::{ProjectArg, RUNTIME, code, emit, ended, shell_words, text, usage, which, write};

/// The default preset is the first of these that has videos.
const PRESETS: [&str; 3] = ["final", "preview", "draft"];

const HELP: &str = "\
Open the project's encoded videos (out/<name>_<output>[_<preset>].mp4, what mk post writes) in the player of your
choice: the `player` setting (~/.config/mk/config.toml, or MK_PLAYER), a command line run with the videos. Without it,
the system's opener (xdg-open, open) gets each video.

The command line may hold placeholders: {files} (the videos, one argument each; without it they go last), {chapters} (an
FFMETADATA file of the cut's shots as chapters, which mpv's --chapters-file and tern-video-block's --chapters read),
{frame0} (the project's number of the clip's first frame, as mk look --frames counts) and {fps}.

Players:
  player = \"tern-video-block --split right --chapters {chapters} --first-frame {frame0}\"
      Tern's video block (github.com/verticalrectangle/tern-video-block): every output side by side, beside this pane
  player = \"mpv --chapters-file={chapters}\"

Examples:
  mk play                          # the newest preset there is (final, else preview, else draft), every output
  mk play --preset draft --output 9x16
";

/// open the encoded cut in the player of your choice (the player setting)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// which videos (default: final, else preview, else draft)
    #[arg(long, value_parser = PRESETS)]
    pub preset: Option<String>,
    /// only these outputs (default: all)
    #[arg(long, value_name = "NAME")]
    pub output: Vec<String>,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// The file `mk post` writes for an output and a preset: the preset is left out of the name for `final`.
pub fn video_name(proj: &Project, output: &str, preset: &str) -> String {
    let ending = if preset == "final" { String::new() } else { format!("_{preset}") };
    format!("{}_{output}{ending}.mp4", proj.name)
}

fn videos<'a>(proj: &'a Project, preset: &str) -> Vec<(&'a str, PathBuf)> {
    let all = proj.outputs.iter().map(|o| (o.name.as_str(), proj.root.join("out").join(video_name(proj, &o.name, preset))));
    all.filter(|v| v.1.is_file()).collect()
}

/// FFMETADATA text with the shots in the cut (plates left out) as chapters, in time order.
fn chapters(proj: &Project) -> String {
    let secs = |s: &toml::Table, k: &str| crate::common::number(s.get(k));
    let shown = proj.entries("shot").filter(|s| !s.get("plate").is_some_and(mk_base::table::truthy));
    let mut shots: Vec<(f64, f64, String)> = shown
        .filter_map(|s| {
            let name = s.get("name").map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned));
            Some((secs(s, "from")?, secs(s, "to")?, name.unwrap_or_default()))
        })
        .collect();
    shots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = String::from(";FFMETADATA1\n");
    for (from, to, name) in shots {
        let ms = |t: f64| (t * 1000.0).round_ties_even() as i64;
        out += &format!("[CHAPTER]\nTIMEBASE=1/1000\nSTART={}\nEND={}\ntitle=", ms(from), ms(to));
        for c in name.chars() {
            if matches!(c, '=' | ';' | '#' | '\\' | '\n') {
                out.push('\\');
            }
            out.push(c);
        }
        out.push('\n');
    }
    out
}

/// The command line the `player` setting makes for the videos.
fn player_argv(template: &str, files: &[PathBuf], chapters: &Path, proj: &Project) -> Result<Vec<String>> {
    let words = shell_words(template)
        .map_err(|e| usage(format_args!("the player setting is not a command line ({e}): {template}")))?;
    if words.is_empty() {
        return Err(usage("the player setting is empty"));
    }
    let placed = words.iter().any(|w| w == "{files}");
    let videos = || files.iter().map(|f| text(f));
    let mut argv = Vec::new();
    for w in words {
        if w == "{files}" {
            argv.extend(videos());
            continue;
        }
        let w = w.replace("{chapters}", &text(chapters)).replace("{frame0}", &proj.frame0.to_string());
        argv.push(w.replace("{fps}", &mk_base::pyjson::g(proj.fps)));
    }
    if !placed {
        argv.extend(videos());
    }
    Ok(argv)
}

/// The system's own opener of files.
pub const OPENER: &str = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.need()?;
    let given = args.preset.as_deref();
    let preset = given.or_else(|| PRESETS.into_iter().find(|p| !videos(&proj, p).is_empty()));
    let mut items = preset.map(|p| videos(&proj, p)).unwrap_or_default();
    if !args.output.is_empty() {
        let have = || proj.outputs.iter().map(|o| o.name.as_str());
        let mut unknown: Vec<&str> = args.output.iter().map(String::as_str).filter(|o| !have().any(|h| h == *o)).collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            unknown.dedup();
            let have: Vec<&str> = have().collect();
            return Err(usage(format_args!("no output {} (have {})", unknown.join(", "), have.join(", "))));
        }
        items.retain(|i| args.output.iter().any(|o| o == i.0));
    }
    if items.is_empty() {
        let of = preset.map(|p| format!(" for preset {p}")).unwrap_or_default();
        let out = proj.root.join("out");
        return Err(usage(format_args!("no encoded video in {}{of}: run mk render and mk post first", out.display())));
    }
    let files: Vec<PathBuf> = items.into_iter().map(|i| i.1).collect();
    let setting = config::load()?.player;
    let template = setting.trim();
    let commands: Vec<Vec<String>> = if template.is_empty() {
        files.iter().map(|f| vec![OPENER.to_owned(), text(f)]).collect()
    } else {
        let to = proj.root.join(".mk").join("play").join("shots.ffmeta");
        if template.contains("{chapters}") {
            crate::common::make_room(&to)?;
            write(&to, chapters(&proj))?;
        }
        vec![player_argv(template, &files, &to, &proj)?]
    };
    let program = &commands[0][0];
    if which(program).is_none() {
        return Err(usage(format_args!(
            "{program} is not on the PATH (the player setting: ~/.config/mk/config.toml or MK_PLAYER)"
        )));
    }
    let mut codes = Vec::with_capacity(commands.len());
    for c in &commands {
        codes.push(code(Command::new(&c[0]).args(&c[1..]).status().with_context(|| c[0].clone())?));
    }
    emit(&json!({"opened": files, "preset": preset, "player": commands, "exit": codes}))?;
    ended(if codes.iter().all(|c| *c == 0) { 0 } else { RUNTIME })
}
