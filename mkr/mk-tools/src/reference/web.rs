//! Pages and files from the web, one request at a time: `curl` does it. A server that is busy is asked again after a while.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use crate::common::{make_room, usage};
use crate::doctor::free_gb;

/// Answers that say "not now".
const BUSY: [u16; 5] = [429, 500, 502, 503, 504];
const TRIES: i32 = 5;
/// The longest single wait, in seconds.
const MOST_WAIT: f64 = 60.0;

/// Why a request came to nothing.
#[derive(Clone, Debug)]
pub enum Miss {
    /// What the server said, and how many seconds it asked to be left alone.
    Code(u16, Option<f64>),
    TooBig,
    /// The server was not reached.
    Lost(String),
}

/// What asks the web, and the clock that goes with it.
pub trait Wire {
    /// The body of an address: at most `most` bytes. `secret`: a header that must not be seen anywhere.
    fn ask(&mut self, url: &str, secret: Option<&str>, most: u64) -> Result<Vec<u8>, Miss>;
    fn wait(&mut self, seconds: f64);
    /// Seconds from some moment on.
    fn now(&self) -> f64;
}

/// The real web.
pub struct Curl {
    agent: &'static str,
    begun: Instant,
}

impl Curl {
    pub fn new(agent: &'static str) -> Curl {
        Curl { agent, begun: Instant::now() }
    }

    fn run(&self, url: &str, secret: Option<&str>, most: u64, to: &Path) -> Result<Vec<u8>, Miss> {
        let lost = |e: std::io::Error| Miss::Lost(format!("curl did not run ({e})"));
        let mut c = Command::new("curl")
            .args(["--silent", "--fail", "--location", "--connect-timeout", "30", "--speed-limit", "1", "--speed-time", "60"])
            .args(["--config", "-", "--write-out", "%{stderr}%{http_code} %header{retry-after}", "--user-agent", self.agent])
            .args(["--max-filesize", &most.to_string(), "--output"])
            .arg(to)
            .arg(url)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(lost)?;
        // By its input: what stands in a command line can be read by everyone on the machine.
        if let (Some(mut to), Some(s)) = (c.stdin.take(), secret) {
            writeln!(to, "header = \"{s}\"").map_err(lost)?;
        }
        let done = c.wait_with_output().map_err(lost)?;
        if done.status.success() {
            return Ok(done.stdout);
        }
        let said = String::from_utf8_lossy(&done.stderr);
        let (code, after) = said.trim().split_once(' ').unwrap_or((said.trim(), ""));
        Err(match (done.status.code(), code.parse::<u16>()) {
            (Some(63), _) => Miss::TooBig,
            (Some(22), Ok(code)) => Miss::Code(code, after.trim().parse().ok()),
            (ended, _) => Miss::Lost(format!("curl ended with {}", ended.unwrap_or(-1))),
        })
    }
}

impl Wire for Curl {
    fn ask(&mut self, url: &str, secret: Option<&str>, most: u64) -> Result<Vec<u8>, Miss> {
        self.run(url, secret, most, Path::new("-"))
    }

    fn wait(&mut self, seconds: f64) {
        std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
    }

    fn now(&self) -> f64 {
        self.begun.elapsed().as_secs_f64()
    }
}

/// The web asked politely.
pub struct Web<W = Curl> {
    pub wire: W,
    /// Seconds between two requests.
    gap: f64,
    last: Option<f64>,
    pub waited: f64,
    pub retries: usize,
}

impl<W: Wire> Web<W> {
    pub fn new(wire: W, gap: f64) -> Web<W> {
        Web { wire, gap, last: None, waited: 0.0, retries: 0 }
    }

    pub fn pause(&mut self, seconds: f64) {
        let seconds = seconds.clamp(0.0, MOST_WAIT);
        self.waited += seconds;
        self.wire.wait(seconds);
    }

    /// Asks until there is an answer: a busy server when it says, or after 2, 4, 8 ... s.
    fn insist(&mut self, url: &str, mut ask: impl FnMut(&mut W) -> Result<Vec<u8>, Miss>) -> Result<Vec<u8>> {
        let place = url.split('?').next().unwrap_or(url);
        let mut why = String::new();
        for turn in 1..=TRIES {
            if let Some(last) = self.last {
                let rest = self.gap - (self.wire.now() - last);
                if rest > 0.0 {
                    self.pause(rest);
                }
            }
            let got = ask(&mut self.wire);
            self.last = Some(self.wire.now());
            let after = match got {
                Ok(body) => return Ok(body),
                Err(Miss::TooBig) => bail!("{place}: it is bigger than it may be"),
                Err(Miss::Code(401, _)) => bail!("{place}: the key was refused (HTTP 401)"),
                Err(Miss::Code(404, _)) => return Err(usage(format!("not found: {place}"))),
                Err(Miss::Code(code, _)) if !BUSY.contains(&code) => bail!("GET failed (HTTP {code}): {place}"),
                Err(Miss::Code(code, after)) => {
                    why = format!("HTTP {code}");
                    after
                }
                Err(Miss::Lost(said)) => {
                    why = said;
                    None
                }
            };
            self.retries += 1;
            self.pause(after.unwrap_or(2f64.powi(turn)));
        }
        bail!("GET failed after {TRIES} tries ({why}): {place}")
    }

    pub fn get(&mut self, url: &str, secret: Option<&str>, most: u64) -> Result<Vec<u8>> {
        self.insist(url, |w| w.ask(url, secret, most))
    }
}

/// A file from the web, whole or not at all: at most `most` bytes, `size` of them if that is known. Its size.
pub fn download(url: &str, to: &Path, most: u64, size: Option<u64>) -> Result<u64> {
    let name = to.file_name().unwrap_or_default().to_string_lossy();
    if size.is_some_and(|s| s > most) {
        bail!("{name}: {} MB is over the {} MB cap", size.unwrap_or(0) / 1_000_000, most / 1_000_000);
    }
    make_room(to)?;
    room_for(to, size.unwrap_or(1_000_000), 1.5)?;
    let part = to.with_file_name(format!("{name}.part"));
    let got = Web::new(Curl::new("mk-ref/1.0"), 0.0).insist(url, |c| c.run(url, None, most, &part));
    if let Err(e) = got {
        std::fs::remove_file(&part).ok();
        return Err(e);
    }
    std::fs::rename(&part, to).with_context(|| to.display().to_string())?;
    let n = std::fs::metadata(to)?.len();
    eprintln!("  downloaded {name}: {:.1} MB", n as f64 / 1e6);
    Ok(n)
}

/// Refuses to fill the disk: `kept` GB stay free after `need` bytes more in the folder of `to`.
pub fn room_for(to: &Path, need: u64, kept: f64) -> Result<()> {
    let there = to.ancestors().skip(1).find(|p| p.exists()).unwrap_or(Path::new("/"));
    let free = free_gb(there).with_context(|| format!("{}: how much room its disk has could not be read", there.display()))?;
    if free - (need as f64 / 1e9) < kept {
        bail!("not enough room for {}: {free:.1} GB free, {kept} GB stay free (`mk ref clean --all`)", to.display());
    }
    Ok(())
}
