//! Files and folders made beside the ones they replace and put in their places together, once all of them are whole: a
//! job stopped half way, or a full disk, leaves what was there before.

use anyhow::{Context, Result};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// `path` with `end` after its name.
fn with(path: &Path, end: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(end);
    path.with_file_name(name)
}

/// Removes a file or a folder; that there is none is as good.
fn remove(path: &Path) -> std::io::Result<()> {
    let gone = if path.is_dir() { fs::remove_dir_all(path) } else { fs::remove_file(path) };
    gone.or_else(|e| if e.kind() == ErrorKind::NotFound { Ok(()) } else { Err(e) })
}

/// What stands beside its place so far. Dropped without [`Aside::place`], all of it is removed.
#[derive(Default)]
pub struct Aside(Vec<PathBuf>);

impl Aside {
    /// Where to write what will stand at `to`; what an earlier job left half made there is removed.
    pub fn of(&mut self, to: &Path) -> Result<PathBuf> {
        let new = with(to, ".new");
        remove(&new).with_context(|| new.display().to_string())?;
        if to.exists() {
            remove(&with(to, ".old")).with_context(|| to.display().to_string())?;
        }
        if !self.0.iter().any(|p| p == to) {
            self.0.push(to.to_owned());
        }
        Ok(new)
    }

    /// [`Aside::of`] a folder, made at once: a place that cannot be written is told before the work, not after it.
    pub fn folder(&mut self, to: &Path) -> Result<PathBuf> {
        let new = self.of(to)?;
        fs::create_dir_all(&new).with_context(|| format!("cannot write {}", new.display()))?;
        Ok(new)
    }

    /// Puts everything in its place, in the order it was asked for, then removes what stood there.
    pub fn place(mut self) -> Result<()> {
        for to in &self.0 {
            let old = with(to, ".old");
            let put = || -> std::io::Result<()> {
                // a file takes another's place in one step, a folder only an empty one's
                if to.is_dir() {
                    remove(&old)?;
                    fs::rename(to, &old)?;
                }
                fs::rename(with(to, ".new"), to)
            };
            put().with_context(|| to.display().to_string())?;
        }
        for to in std::mem::take(&mut self.0) {
            // what cannot be removed now is removed by the next one
            let _ = remove(&with(&to, ".old"));
        }
        Ok(())
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        self.0.iter().for_each(|to| {
            let _ = remove(&with(to, ".new"));
        });
    }
}

/// Whether a job stopped half way left something beside `to`.
pub fn left_over(to: &Path) -> bool {
    with(to, ".new").exists() || with(to, ".old").exists()
}

/// Brings back the folder at `to` where a job was stopped between the two steps that replace it.
pub fn recover(to: &Path) -> Result<()> {
    let old = with(to, ".old");
    if !to.exists() && old.exists() {
        fs::rename(&old, to).with_context(|| to.display().to_string())?;
    }
    Ok(())
}
