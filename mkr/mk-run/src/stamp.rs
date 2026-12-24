//! Whether a build would make what the last one left: the project's tables, the stages asked for, this program, and
//! everything the build read (`mk_base::reads`), against what the last build noted. One file, read and decided in
//! milliseconds.

use crate::short::{self, Kept};
use anyhow::{Context, Result};
use mk_base::cache::{Cache, Key};
use mk_base::project::Project;
use mk_base::reads::{Read, State, Stood, known, stand, state, still};
use mk_ctx::Stage;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
struct Note {
    key: String,
    cut: String,
    /// The files the tables were read from: the same files, the same tables.
    tables: Stood,
    reads: Vec<Read>,
    /// What the build wrote.
    left: Stood,
    report: Value,
    /// The key of everything but the project's tables.
    rest: String,
}

/// The note of the builds that save to one place.
pub struct Stamp {
    pub file: PathBuf,
    project: Arc<Project>,
    rest: String,
}

/// A build that still stands.
pub struct Last {
    /// This one would make the same.
    pub same: bool,
    pub report: Value,
    pub reads: Vec<Read>,
}

impl Stamp {
    /// Of a build of `project` to `out` with these stages, assets and cache.
    pub fn of(project: Arc<Project>, stages: &[Stage], assets: &Path, cache: &Cache, out: &Path) -> Result<Stamp> {
        let out = project.path(out);
        // this program, by the file it runs from
        let program = match std::env::current_exe().map(|p| state(&p)) {
            Ok(State::File(size, written)) => [size, written],
            _ => [0; 2],
        };
        let stages: Vec<&str> = stages.iter().map(|s| s.name()).collect();
        let rest = Key::new("build", 0).pod(&program).json(&stages)?.str(&assets.to_string_lossy()).finish();
        let place = Key::new("build", 0).str(&out.to_string_lossy()).finish();
        Ok(Stamp { file: cache.path("build", &place, "json"), project, rest })
    }

    /// The tables' key but for the effects, of which the build takes only what [`short::cut`] says.
    fn key(&self) -> Result<String> {
        let mut k = Key::new("tables", 0);
        for (name, t) in self.project.data.iter().filter(|t| t.0 != short::EFFECTS) {
            k = k.str(name).json(t)?;
        }
        Ok(k.finish())
    }

    fn cut(&self) -> Result<String> {
        Ok(short::cut_hash(&self.project, &mk_base::palette::of(&self.project.data)?))
    }

    /// The right to build to this place, held until it is dropped: one build at a time, another one waits (`wait` is told
    /// first).
    pub fn hold(&self, wait: impl FnOnce()) -> Result<File> {
        let at = self.file.with_extension("lock");
        let hold = || -> std::io::Result<File> {
            std::fs::create_dir_all(at.parent().unwrap_or(Path::new("")))?;
            let f = File::options().create(true).truncate(false).write(true).open(&at)?;
            match f.try_lock() {
                Ok(()) => {}
                Err(std::fs::TryLockError::WouldBlock) => {
                    wait();
                    f.lock()?;
                }
                Err(std::fs::TryLockError::Error(e)) => return Err(e),
            }
            Ok(f)
        };
        hold().with_context(|| format!("cannot write {}", at.display()))
    }

    /// The last build, when what it read (but the project's tables) and what it left are as they were.
    pub fn last(&self) -> Option<Last> {
        let mut note: Note = serde_json::from_slice(&std::fs::read(&self.file).ok()?).ok()?;
        if note.rest != self.rest || !stand(&note.left) {
            return None;
        }
        let mut moved = still(&mut note.reads)?;
        let as_it_was = note.tables == self.project.files;
        let same = as_it_was || self.key().is_ok_and(|k| k == note.key) && self.cut().is_ok_and(|c| c == note.cut);
        if same && !as_it_was {
            note.tables.clone_from(&self.project.files);
            moved = true;
        }
        if moved {
            // where it cannot be written, the next build reads those files again
            let _ = self.write(&note);
        }
        Some(Last { same, report: note.report, reads: note.reads })
    }

    fn write(&self, note: &Note) -> Result<()> {
        let half = self.file.with_extension("half");
        std::fs::write(&half, serde_json::to_vec(note)?)?;
        Ok(std::fs::rename(half, &self.file)?)
    }

    /// Where what the build keeps for a part made again lies.
    pub fn kept(&self) -> PathBuf {
        self.file.with_extension("kept")
    }

    pub fn load(&self) -> Option<Kept> {
        serde_json::from_slice(&std::fs::read(self.kept()).ok()?).ok()
    }

    /// Before what the last build left is replaced: half of it is nobody's.
    pub fn forget(&self) {
        // no note is as good as one removed
        let _ = std::fs::remove_file(&self.file);
        let _ = std::fs::remove_file(self.kept());
    }

    /// After a build that finished: what it read, and what the `last` one it was made on did; the folders and files it
    /// `left`.
    pub fn note(&self, reads: Stood, last: Vec<Read>, left: &[PathBuf], report: &Value, kept: Option<&Kept>) -> Result<()> {
        let mut files = Vec::new();
        for p in left {
            walk(p, &mut files)?;
        }
        let mut noted = known(reads, last);
        // a file written while the build ran: which of its contents was read, nobody knows
        if still(&mut noted) != Some(false) {
            return Ok(());
        }
        let left = files.into_iter().map(|p| { let s = state(&p); (p, s) }).collect();
        let cut = kept.and_then(Kept::cut).map_or_else(|| self.cut(), |c| Ok(c.to_owned()))?;
        let note = Note { key: self.key()?, cut, tables: self.project.files.clone(), reads: noted, left, report: report.clone(), rest: self.rest.clone() };
        if let Some(k) = kept {
            std::fs::write(self.kept(), serde_json::to_vec(k)?)?;
        }
        self.write(&note)
    }
}

/// The files under `path`, and itself; a folder counts by the names in it.
fn walk(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_dir() {
        for e in std::fs::read_dir(path)? {
            walk(&e?.path(), out)?;
        }
    }
    out.push(path.to_path_buf());
    Ok(())
}
