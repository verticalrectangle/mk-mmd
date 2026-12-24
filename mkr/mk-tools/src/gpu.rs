//! `mk gpu`: the GPU lock (one GPU job at a time) and what is on the card. The lock itself is the crate `mkr-gpulock`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{ErrorKind, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;

use anyhow::Result;
use clap::Subcommand;
use serde_json::{Value, json};

use crate::common::{emit, usage};

const HELP: &str = "\
One GPU job at a time (docs/design.md: The GPU lock). The card's memory is shared by every job on it and what does
not fit spills into system memory, which cannot be swapped; so mk render, mk post, mk look, mkr and mkr-post each
hold one lock while they draw, and the others wait their turn.

  mk gpu run [--what TEXT] -- CMD [ARG...]   run CMD holding the lock (waiting for it), for GPU work mk does not start
                                             itself: a scratch mkr build, GPU tests (cargo test)
  mk gpu status                              who holds the lock, the card's memory in use and spilled into system
                                             memory, and the processes using it (JSON)

A command run this way, and everything it starts, holds the lock until the last of them exits
(MK_GPU_LOCK_HELD=1 tells mk's own GPU commands inside it not to wait for it again).";

/// the GPU lock: run a command holding it; who holds it, the card's memory
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(Subcommand, Debug)]
pub enum Action {
    /// run a command holding the GPU lock
    Run {
        /// what the job is, for those who wait (default: the command)
        #[arg(long)]
        what: Option<String>,
        /// -- CMD [ARG...]
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// who holds the lock; the card's memory and who uses it
    Status,
}

pub fn run(args: Args) -> Result<()> {
    match args.action {
        Action::Run { what, command } => exec_holding(&command, what),
        Action::Status => emit(&status()),
    }
}

/// Lets the programs this process becomes keep the file `fd` open: the lock on it lasts until the last of them exits.
fn keep_open(fd: RawFd) -> Result<()> {
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_SETFD: i32 = 2;
    // SAFETY: `fd` is a descriptor its caller holds open, and F_SETFD takes one int and touches no memory of ours.
    if unsafe { fcntl(fd, F_SETFD, 0) } == -1 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

/// Becomes `argv` holding the GPU, waiting for it in turn.
fn exec_holding(argv: &[String], what: Option<String>) -> Result<()> {
    let Some(program) = argv.first() else {
        return Err(usage("mk gpu run -- CMD [ARG...]: no command given"));
    };
    let mut c = Command::new(program);
    c.args(&argv[1..]);
    let held: Option<File> = if std::env::var_os(mkr_gpulock::ENV_HELD).is_some_and(|v| v == "1") {
        None
    } else {
        let path = mkr_gpulock::path();
        crate::common::make_room(&path)?;
        let mut f = mkr_gpulock::acquire_in_turn(&path)?;
        f.set_len(0)?;
        f.seek(SeekFrom::Start(0))?;
        writeln!(f, "{} {}", std::process::id(), what.unwrap_or_else(|| argv.join(" ")))?;
        keep_open(f.as_raw_fd())?;
        c.env(mkr_gpulock::ENV_HELD, "1");
        Some(f)
    };
    let e = c.exec();
    drop(held);
    Err(if e.kind() == ErrorKind::NotFound { usage(format_args!("{program}: command not found")) } else { e.into() })
}

/// Who holds the GPU, as its holder wrote it (`<pid> <what>`), or `None` when nobody does.
pub fn holder() -> Option<String> {
    let f = File::open(mkr_gpulock::path()).ok()?;
    match f.try_lock_shared() {
        Err(std::fs::TryLockError::WouldBlock) => {
            let said = std::fs::read(mkr_gpulock::path()).ok()?;
            let said = String::from_utf8_lossy(&said).trim().to_owned();
            Some(if said.is_empty() { "a process that did not say".to_owned() } else { said })
        }
        _ => None,
    }
}

fn number(p: &Path) -> Option<i64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

/// The number after `key` in a table of `key: number [unit]` lines.
fn field(text: &str, key: &str) -> Option<u64> {
    let rest = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?;
    rest.split_whitespace().next()?.parse().ok()
}

/// Processes with GPU memory (the kernel's DRM fdinfo), largest first.
fn clients() -> Vec<Value> {
    let mut out: Vec<(u64, Value)> = Vec::new();
    for proc in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = proc.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        let mut mem: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for f in std::fs::read_dir(proc.path().join("fdinfo")).into_iter().flatten().flatten() {
            let Ok(text) = std::fs::read_to_string(f.path()) else { continue };
            let Some(client) = field(&text, "drm-client-id") else { continue };
            let kib = |key| field(&text, key).unwrap_or(0);
            mem.insert(client, (kib("drm-memory-vram"), kib("drm-memory-gtt")));
        }
        let (vram, gtt) = mem.values().fold((0, 0), |a, m| (a.0 + m.0, a.1 + m.1));
        if vram + gtt < 1024 {
            continue;
        }
        let Ok(cmd) = std::fs::read(proc.path().join("cmdline")) else { continue };
        let cmd = String::from_utf8_lossy(&cmd).replace('\0', " ");
        let mb = |k: u64| (k as f64 / 1024.0).round_ties_even() as u64;
        let row = json!({"pid": pid, "vram_mb": mb(vram), "gtt_mb": mb(gtt), "cmd": crate::common::head(cmd.trim(), 200)});
        out.push((mb(vram) + mb(gtt), row));
    }
    out.sort_by_key(|c| std::cmp::Reverse(c.0));
    out.into_iter().map(|c| c.1).collect()
}

fn status() -> Value {
    let mb = |p: &Path| number(p).map(|n| (n as f64 / (1u64 << 20) as f64).round_ties_even() as i64);
    let cards: Vec<Value> = crate::common::glob(Path::new("/sys/class/drm/card[0-9]*/device"))
        .iter()
        .filter(|d| d.join("mem_info_vram_total").exists())
        .map(|d| {
            json!({"card": d.parent().map(crate::common::name), "vram_used_mb": mb(&d.join("mem_info_vram_used")),
                   "vram_total_mb": mb(&d.join("mem_info_vram_total")), "spilled_mb": mb(&d.join("mem_info_gtt_used")),
                   "busy_percent": number(&d.join("gpu_busy_percent"))})
        })
        .collect();
    json!({"lock": mkr_gpulock::path(), "held_by": holder(), "cards": cards, "processes": clients()})
}
