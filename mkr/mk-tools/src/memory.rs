//! Memory for worker pools and scratch files: what the system has to spare, and scratch in memory-backed folders (/tmp and
//! /dev/shm are RAM here) that outlives a run killed outright, which never reaches its own cleanup.

use std::path::Path;

/// Bytes of memory available without swapping (`MemAvailable`), or `None` where the system does not say.
pub fn available() -> Option<u64> {
    let said = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = said.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    Some(line.split_whitespace().next()?.parse::<u64>().ok()? * 1024)
}

/// The prefix of a scratch file or folder `name` makes: `<name>_<pid>_`, so [`sweep`] can tell whose it is.
pub fn scratch_prefix(name: &str) -> String {
    format!("{name}_{}_", std::process::id())
}

/// Whether process `pid` still runs (a zombie, exited but not yet reaped by its parent, does not).
pub fn alive(pid: u32) -> bool {
    let Ok(stat) = std::fs::read(format!("/proc/{pid}/stat")) else { return false };
    let after = stat.iter().rposition(|b| *b == b')').map_or(&stat[..], |i| &stat[i + 1..]);
    after.split(u8::is_ascii_whitespace).find(|f| !f.is_empty()) != Some(b"Z")
}

/// Removes the scratch `name` left in `folders` by processes that are gone (see [`scratch_prefix`]); names without a
/// process id are left alone. Gives how many were removed.
pub fn sweep<P: AsRef<Path>>(name: &str, folders: impl IntoIterator<Item = P>) -> usize {
    let head = format!("{name}_");
    let mut n = 0;
    for folder in folders {
        for e in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let file = e.file_name();
            let owner = file.to_str().and_then(|f| f.strip_prefix(&head)).and_then(|f| f.split('_').next());
            let Some(pid) = owner.and_then(|p| p.parse::<u32>().ok()) else { continue };
            if alive(pid) {
                continue;
            }
            let gone = match e.file_type() {
                Ok(t) if t.is_dir() => std::fs::remove_dir_all(e.path()),
                _ => std::fs::remove_file(e.path()),
            };
            n += gone.is_ok() as usize;
        }
    }
    n
}
