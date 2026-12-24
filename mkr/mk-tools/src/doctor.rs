//! `mk doctor`: check that everything mk needs is installed and reachable. Blender, its extension and the Python packages mk
//! once needed are not among it: this program does their work.

use std::process::Command;

use anyhow::Result;
use mk_base::config;
use serde_json::{Value, json};

use crate::common::{CHECK_FAILED, emit, ended, output, shell_words, text, which};
use crate::play::OPENER;

const MIN_FREE_GB: f64 = 10.0;

const HELP: &str = "\
Checks ffmpeg, ffprobe, espeak-ng, the graphics card, free disk space and API keys. Exits 1 if anything required is
missing: ffmpeg, ffprobe. Optional (reported, never fail the exit code): espeak-ng (lip sync from sung words), a
graphics card (mk render, mk post and the solvers draw and reckon on it), the assets folder, 10 GB free disk, the Pexels
key (mk ref search), mk play's player (the player setting, else xdg-open / open).";

/// check the environment (tools, graphics card, disk, keys)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {}

fn item(name: &str, ok: bool, detail: impl Into<Value>, required: bool) -> Value {
    json!({"name": name, "ok": ok, "required": required, "detail": detail.into()})
}

/// Whether the desktop's keyring holds a key of the service.
fn has_secret(service: &str) -> bool {
    which("secret-tool").is_some_and(|tool| {
        let said = output(Command::new(tool).args(["lookup", "service", service, "key", "api"]));
        said.is_ok_and(|o| o.status.success() && !o.stdout.trim_ascii().is_empty())
    })
}

/// The first graphics card a program can draw on, by name.
fn card() -> Option<String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
    let real = all.into_iter().map(|a| a.get_info()).filter(|i| i.device_type != wgpu::DeviceType::Cpu);
    // a card of its own before one in the processor
    real.max_by_key(|i| i.device_type == wgpu::DeviceType::DiscreteGpu).map(|i| format!("{} ({})", i.name, i.driver_info))
}

/// Free space where a folder is, in GB, as `df` has it.
pub fn free_gb(at: &std::path::Path) -> Option<f64> {
    let said = output(Command::new("df").args(["--output=avail", "-B1"]).arg(at)).ok()?;
    let said = String::from_utf8(said.stdout).ok()?;
    said.lines().nth(1)?.trim().parse::<f64>().ok().map(|b| b / 1e9)
}

pub fn run(_: Args) -> Result<()> {
    let cfg = config::load()?;
    let mut items = Vec::new();
    for (tool, required) in [("ffmpeg", true), ("ffprobe", true), ("espeak-ng", false)] {
        let path = which(tool);
        let detail = path.as_deref().map_or_else(|| "not on PATH".to_owned(), text);
        items.push(item(tool, path.is_some(), detail, required));
    }
    let gpu = card();
    items.push(item("graphics card", gpu.is_some(), gpu.unwrap_or_else(|| "none a program can draw on".to_owned()), false));
    let there = cfg.assets.exists();
    items.push(item("assets folder", there, text(&cfg.assets), false));
    let probe = if there { cfg.assets.clone() } else { config::expand("~") };
    if let Some(free) = free_gb(&probe) {
        let said = format!("{free:.1} GB free at {} (want {MIN_FREE_GB:.0}+)", probe.display());
        items.push(item("disk", free >= MIN_FREE_GB, said, false));
    }
    items.push(item("pexels key", has_secret("pexels"), "keyring: service pexels key api", false));
    // unbalanced quotes: name the setting as it stands
    let words = shell_words(&cfg.player).unwrap_or_else(|_| vec![cfg.player.clone()]);
    let player = words.first().map_or(OPENER, String::as_str);
    let found = which(player);
    let missing = || format!("{player} not on PATH (mk play: the player setting or MK_PLAYER)");
    items.push(item("player", found.is_some(), found.as_deref().map_or_else(missing, text), false));
    let ok = items.iter().all(|i| i["ok"] == true || i["required"] == false);
    emit(&json!({"ok": ok,
                 "config": {"assets": cfg.assets, "player": cfg.player, "vaapi_device": cfg.vaapi_device},
                 "items": items}))?;
    ended(if ok { 0 } else { CHECK_FAILED })
}
