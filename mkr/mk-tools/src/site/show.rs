//! Opens a site page: beside the agent's pane in Tern (a browser block docked to its right, below it or in a new tab), in
//! place of a pane (the plugin opening a review file from Tern's Files pane), or in the system's browser outside Tern.
//!
//! A review's Send reaches the agent: `mk review open --wait` waiting for it returns it ([`Waiting`] tells the server it
//! waits), else the server types the answers into the Tern pane of the agent that opened the page ([`tell`]). An agent is
//! known by its shell's environment ([`AGENT_VARS`]): a page a person opens from their own shell has none, and Send only
//! saves there.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use mk_base::config::resolve;
use mk_base::pyjson::{self, Repr, Style};
use serde_json::{Value, json};

use super::server;
use crate::common::{make_room, output, read_json, sha1, text, which, write};

/// Set in the shell commands of a coding agent.
const AGENT_VARS: [&str; 3] = ["AGENT", "CLAUDECODE", "OMPCODE"];
/// Where a page opens in Tern.
pub const PLACES: [&str; 3] = ["right", "down", "tab"];

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_default()
}

/// A pane's number.
fn is_pane(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// The Tern pane of the agent running this command, or `None`: outside Tern, or a person's shell.
fn opener() -> Option<Value> {
    let pane = env("TERN_PANE");
    let agent = is_pane(&pane) && which("tern").is_some() && AGENT_VARS.iter().any(|v| !env(v).is_empty());
    agent.then(|| json!({"pane": pane, "window": env("TERN_WINDOW_KEY")}))
}

/// The URL of a page for a `review` file or a `project` folder, from the running server (started when none runs). The server
/// learns which agent opened it, to tell it when a review is sent.
pub fn page(what: &str, at: &str) -> Result<String> {
    let server = server::ensure()?;
    let (status, said) = server.post("open", &json!({what: at, "agent": opener()}), Duration::from_secs(60))?;
    match said["page"].as_str() {
        Some(p) if status == 200 => Ok(server.base() + p),
        _ => bail!("{}", said["error"].as_str().unwrap_or("the site server gave no page")),
    }
}

fn tern(args: &[&str]) -> Result<String> {
    let exe = which("tern").context("tern is not on the PATH")?;
    let r = output(Command::new(exe).args(args))?;
    let (out, err) = (String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    if !r.status.success() {
        bail!("tern {}: {}", args[0], if err.is_empty() { out.trim() } else { err.trim() });
    }
    Ok(out.into_owned())
}

/// An agent's pane, and its window when there are several.
#[derive(Clone, Debug)]
pub struct Agent {
    pub pane: String,
    pub window: String,
}

impl Agent {
    /// From what [`opener`] said.
    pub fn of(v: &Value) -> Option<Agent> {
        let said = |k: &str| v[k].as_str().map_or_else(|| if v[k].is_null() { String::new() } else { v[k].to_string() }, str::to_owned);
        let pane = said("pane");
        is_pane(&pane).then(|| Agent { pane, window: said("window") })
    }
}

/// Types one line into the agent's Tern pane and presses Enter, as if the person had sent it there.
pub fn tell(agent: &Agent, line: &str) -> Result<()> {
    let line = line.replace('\n', " ");
    for what in [["paste", line.as_str()], ["keys", "Enter"]] {
        let mut args = vec!["send"];
        if !agent.window.is_empty() {
            args.extend(["--window", &agent.window]);
        }
        args.push(&agent.pane);
        args.extend(what);
        tern(&args)?;
    }
    Ok(())
}

fn waiting_file(review: &Path) -> Result<PathBuf> {
    let key = sha1(text(&resolve(review)).as_bytes());
    Ok(server::cache()?.join("waiting").join(format!("{}.json", &key[..20])))
}

/// While it lives, the server knows that `mk review open --wait` waits for a review (a Send then tells no pane).
pub struct Waiting(PathBuf);

impl Waiting {
    pub fn new(review: &Path) -> Result<Waiting> {
        let f = waiting_file(review)?;
        make_room(&f)?;
        write(&f, pyjson::dumps(&json!({"pid": std::process::id(), "review": review}), Style::PLAIN)?)?;
        Ok(Waiting(f))
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.0));
    }
}

/// Whether a live `mk review open --wait` waits for the review.
pub fn is_waiting(review: &Path) -> bool {
    let kept = waiting_file(review).ok().and_then(|f| read_json(&f));
    kept.and_then(|k| k["pid"].as_u64()).is_some_and(|p| crate::memory::alive(p as u32))
}

/// Opens a page: in Tern beside `$TERN_PANE`, or in place of the pane `replace`; else in the system's browser. Gives how
/// (`tern` with its block, `browser` with the URL).
pub fn show(url: &str, place: &str, replace: Option<u64>) -> Result<(&'static str, Value)> {
    let pane = replace.map_or_else(|| env("TERN_PANE"), |p| p.to_string());
    if which("tern").is_none() || !is_pane(&pane) {
        let mut c = Command::new(crate::play::OPENER);
        c.arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        // a machine without a browser still prints the URL to open elsewhere
        drop(c.spawn());
        return Ok(("browser", json!(url)));
    }
    let ask = json!({"op": "open", "owner": pane.parse::<u64>()?, "url": url});
    let got = pyjson::loads(tern(&["browser", &pyjson::dumps(&ask, Style::PLAIN)?])?.as_bytes())?;
    let block = &got["ok"]["block"];
    if block.is_null() {
        bail!("tern browser open: {}", got["error"].as_str().map_or_else(|| got["error"].repr(), str::to_owned));
    }
    let id = block.as_str().map_or_else(|| block.to_string(), str::to_owned);
    if replace.is_some() {
        tern(&["dock", &id])?;
        tern(&["close", &pane])?;
    } else if place == "tab" {
        tern(&["dock", &id])?;
        tern(&["move", &id, "new-tab"])?;
    } else {
        tern(&["dock", &id, place])?;
    }
    Ok(("tern", block.clone()))
}
